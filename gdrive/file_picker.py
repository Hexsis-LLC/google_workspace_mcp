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
"""

import asyncio
import base64
import hashlib
import logging
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional
from urllib.parse import parse_qs, urlencode, urlparse

from googleapiclient.errors import HttpError

from auth.google_auth import create_oauth_flow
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
    created: float = field(default_factory=time.monotonic)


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


_pending: Dict[str, PendingPick] = {}
_pending_lock = threading.Lock()


def _drop_expired_locked() -> None:
    cutoff = time.monotonic() - PENDING_PICK_TTL_SECONDS
    for state in [s for s, pick in _pending.items() if pick.created < cutoff]:
        del _pending[state]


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

    with _pending_lock:
        _drop_expired_locked()
        _pending[state] = PendingPick(
            state=state,
            account=account,
            access=access,
            code_verifier=code_verifier,
            redirect_uri=redirect_uri,
        )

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
    with _pending_lock:
        _drop_expired_locked()
        return _pending.get(state)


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
    with _pending_lock:
        _drop_expired_locked()
        pick = _pending.pop(redirect.state, None)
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
