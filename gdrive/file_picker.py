"""
The Google Picker for the per-file ``drive:file`` level.

Uses Google's Picker flow for desktop apps: a normal Google sign-in link with
``scope=drive.file``, ``prompt=consent`` and ``trigger_onepick=true``. Google
shows the Picker after the consent screen and redirects back with
``picked_file_ids``. Nothing but the existing OAuth client is needed: no API key,
no project number, no JavaScript, and no access token ever reaches a browser.
See https://developers.google.com/workspace/drive/picker/guides/desktop-mobile-picker

The link works from any device. The redirect lands on this server's
``/oauth2callback``; when the browser cannot reach it (a headless server), the
user copies the address they were sent to and it is registered with the
``add_allowed_file`` tool instead.

A pick grants the files to the app, not to one token, so the server's stored
token can open them straight away. The short-lived token Google issues for the
pick itself is exchanged to finish the flow and then dropped.

Open picks are kept in a file in the credentials directory, as sign-in states
are, so the redirect can be finished by whichever server process receives it.
"""

import asyncio
import base64
import hashlib
import json
import logging
import os
import secrets
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
from urllib.parse import parse_qs, urlencode, urlparse

from googleapiclient.errors import HttpError

from auth.google_auth import create_oauth_flow, get_default_credentials_dir
from auth.oauth21_session_store import _lock_file_exclusive, _unlock_file
from auth.oauth_config import get_oauth_redirect_uri
from auth.scopes import DRIVE_FILE_SCOPE
from gdrive.file_allowlist import (
    ACCESS_READ,
    FOLDER_MIME_TYPE,
    AllowedFile,
    FileAllowlist,
    FileNotAllowedError,
    extract_file_id,
    get_file_allowlist,
    normalize_access,
)

logger = logging.getLogger(__name__)

PICKER_AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
# Marks a redirect as a pick, so the shared /oauth2callback can tell it from a
# sign-in before looking anything up.
PICKER_STATE_PREFIX = "filepick-"
PENDING_PICK_TTL_SECONDS = 30 * 60
# Open picks and the local page's keys, shared by every process of this server.
PICKER_STATE_FILENAME = "drive_file_picker_state.json"

FILE_FIELDS = "id,name,mimeType,webViewLink,trashed"

FOLDER_NOTE = (
    "Folders cannot be picked. Google grants access one file at a time, and "
    "picking a folder would not give access to the files inside it, so choose "
    "the files themselves."
)


@dataclass
class PendingPick:
    """A picker link this server handed out and has not seen come back."""

    state: str
    account: str
    access: str
    code_verifier: str
    redirect_uri: str
    created: float = field(default_factory=time.time)


@dataclass(frozen=True)
class PickerRedirect:
    """What Google appended to the redirect after a pick."""

    state: str
    code: str
    error: str
    file_ids: List[str]


@dataclass
class RegisterResult:
    """Files added to the allowed list, and the ones that could not be."""

    added: List[AllowedFile] = field(default_factory=list)
    failed: Dict[str, str] = field(default_factory=dict)


def update_picker_state(
    mutator: Callable[[Dict[str, Any]], Tuple[Any, bool]],
) -> Any:
    """Read, change and save the shared picker state under an exclusive lock.

    *mutator* gets the state and returns ``(result, changed)``. The file holds
    nothing lasting: a damaged one is treated as empty, which only means open
    picker links have to be requested again.
    """
    directory = get_default_credentials_dir()
    os.makedirs(directory, mode=0o700, exist_ok=True)
    path = os.path.join(directory, PICKER_STATE_FILENAME)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    with os.fdopen(fd, "r+", encoding="utf-8") as handle:
        _lock_file_exclusive(handle)
        try:
            try:
                data = json.loads(handle.read() or "{}")
            except json.JSONDecodeError:
                data = {}
            if not isinstance(data, dict):
                data = {}
            result, changed = mutator(data)
            if changed:
                handle.seek(0)
                handle.truncate()
                json.dump(data, handle)
            return result
        finally:
            _unlock_file(handle)


def _open_picks(data: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    """Return the state's open picks with the expired ones dropped."""
    picks = data.setdefault("picks", {})
    cutoff = time.time() - PENDING_PICK_TTL_SECONDS
    expired = [
        state
        for state, pick in picks.items()
        if not isinstance(pick, dict) or pick.get("created", 0) < cutoff
    ]
    for state in expired:
        del picks[state]
    return picks, bool(expired)


def _to_pick(raw: Optional[Dict[str, Any]]) -> Optional[PendingPick]:
    try:
        return PendingPick(**raw) if raw else None
    except TypeError:
        return None


def start_pick(account: str, access: str = ACCESS_READ) -> str:
    """Return a Google link that signs *account* in and opens the Picker."""
    access = normalize_access(access)
    state = PICKER_STATE_PREFIX + secrets.token_urlsafe(24)
    code_verifier = secrets.token_urlsafe(64)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(code_verifier.encode()).digest())
        .decode()
        .rstrip("=")
    )
    redirect_uri = get_oauth_redirect_uri()
    client_id = create_oauth_flow(
        scopes=[DRIVE_FILE_SCOPE], redirect_uri=redirect_uri, state=state
    ).client_config["client_id"]

    pick = PendingPick(
        state=state,
        account=account,
        access=access,
        code_verifier=code_verifier,
        redirect_uri=redirect_uri,
    )

    def store(data: Dict[str, Any]) -> Tuple[None, bool]:
        _open_picks(data)[0][state] = asdict(pick)
        return None, True

    update_picker_state(store)

    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        # Google allows only drive.file here, on its own.
        "scope": DRIVE_FILE_SCOPE,
        # No refresh token: the pick's own token is used once and dropped.
        "access_type": "online",
        "prompt": "consent",
        "trigger_onepick": "true",
        "allow_multiple": "true",
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "login_hint": account,
    }
    return f"{PICKER_AUTH_ENDPOINT}?{urlencode(params)}"


def is_picker_redirect(query: Mapping[str, Any]) -> bool:
    """Check whether a callback's query string comes from a pick, not a sign-in."""
    state = query.get("state") or ""
    return "picked_file_ids" in query or str(state).startswith(PICKER_STATE_PREFIX)


def looks_like_picker_redirect(value: str) -> bool:
    """Check whether *value* is a pasted picker redirect URL."""
    if "://" not in value:
        return False
    query = {k: v[0] for k, v in parse_qs(urlparse(value).query).items()}
    return is_picker_redirect(query)


def parse_picker_redirect(url: str) -> PickerRedirect:
    """Read the state, code, error and picked file IDs out of a redirect URL."""
    query = parse_qs(urlparse(url).query)

    def first(name: str) -> str:
        return (query.get(name) or [""])[0]

    file_ids = [
        extract_file_id(part)
        for value in query.get("picked_file_ids", [])
        for part in value.split(",")
        if part.strip()
    ]
    return PickerRedirect(
        state=first("state"),
        code=first("code"),
        error=first("error"),
        file_ids=list(dict.fromkeys(file_ids)),
    )


def find_pending_pick(state: str) -> Optional[PendingPick]:
    """Return the pick this server started with *state*, if it is still open."""

    def find(data: Dict[str, Any]) -> Tuple[Optional[PendingPick], bool]:
        picks, changed = _open_picks(data)
        return _to_pick(picks.get(state)), changed

    return update_picker_state(find)


def _exchange_code(pick: PendingPick, code: str) -> None:
    """Exchange the pick's authorization code, then drop the token."""
    # oauthlib raises when Google's granted scopes differ from the requested
    # ones unless told otherwise; the sign-in flow sets the same switch.
    os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")
    flow = create_oauth_flow(
        scopes=[DRIVE_FILE_SCOPE],
        redirect_uri=pick.redirect_uri,
        state=pick.state,
        code_verifier=pick.code_verifier,
        autogenerate_code_verifier=False,
    )
    flow.fetch_token(code=code)


async def confirm_pick(redirect: PickerRedirect) -> Optional[PendingPick]:
    """Check with Google that *redirect* ends a pick this server started.

    Returns the pick when the state is one of ours, still open, and Google
    accepts the authorization code. Each link confirms once. A redirect that
    cannot be confirmed proves nothing about what the user picked.
    """

    def take(data: Dict[str, Any]) -> Tuple[Optional[PendingPick], bool]:
        picks, changed = _open_picks(data)
        raw = picks.pop(redirect.state, None)
        return _to_pick(raw), changed or raw is not None

    pick = await asyncio.to_thread(update_picker_state, take)
    if pick is None or not redirect.code:
        return None
    try:
        await asyncio.to_thread(_exchange_code, pick, redirect.code)
    except Exception as e:
        logger.warning("Picker authorization code was not accepted: %s", e)
        return None
    return pick


def _lookup_file(service, file_id: str) -> Dict[str, Any]:
    return (
        service.files()
        .get(fileId=file_id, fields=FILE_FIELDS, supportsAllDrives=True)
        .execute()
    )


async def register_files(
    service,
    account: str,
    file_ids: List[str],
    access: str,
    *,
    picked: bool = False,
    allowlist: Optional[FileAllowlist] = None,
) -> RegisterResult:
    """Add *file_ids* to the allowed list after proving the token can open them.

    *service* is a Drive client on the server's own token. A file it cannot
    read was never granted to this app (or belongs to another account), so it
    is not added.
    """
    allowlist = allowlist or get_file_allowlist()
    access = normalize_access(access)
    result = RegisterResult()
    for file_id in file_ids:
        try:
            metadata = await asyncio.to_thread(_lookup_file, service, file_id)
        except HttpError as e:
            status = getattr(e.resp, "status", None)
            if status in (403, 404):
                result.failed[file_id] = (
                    "Google does not let this app open it. Pick it in the file "
                    f"picker first (open_file_picker), signed in as {account}."
                )
            else:
                result.failed[file_id] = f"Google returned an error ({status})."
            continue
        if metadata.get("mimeType") == FOLDER_MIME_TYPE:
            result.failed[file_id] = f'"{metadata.get("name")}" is a folder. ' + (
                FOLDER_NOTE
            )
            continue
        if metadata.get("trashed"):
            result.failed[file_id] = f'"{metadata.get("name")}" is in the trash.'
            continue
        try:
            result.added.append(
                allowlist.add(
                    account,
                    file_id=file_id,
                    name=str(metadata.get("name") or file_id),
                    mime_type=str(metadata.get("mimeType") or ""),
                    link=str(metadata.get("webViewLink") or ""),
                    access=access,
                    picked=picked,
                )
            )
        except FileNotAllowedError as e:
            result.failed[file_id] = str(e)
    return result
