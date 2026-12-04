"""
The allowed-file list for the per-file ``drive:file`` permission level.

With the drive.file scope Google lets the token open only the files the user
picked in the Google Picker, plus files the app created. That grant cannot be
taken back one file at a time, so this list is the server's own, narrower gate:
a tool may open a file only while it is on the list, and may change it only when
its access is ``write``.

The list is one JSON file in the credentials directory, mode 600, keyed by
Google account. A removed file is remembered: Google still holds its grant, so it
may only come back through a new pick in the Picker.
"""

import json
import logging
import os
import re
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from auth.google_auth import get_default_credentials_dir
from core.utils import UserInputError

logger = logging.getLogger(__name__)

ALLOWLIST_FILENAME = "drive_file_allowlist.json"
ALLOWLIST_VERSION = 1

ACCESS_READ = "read"
ACCESS_WRITE = "write"
ACCESS_LEVELS = (ACCESS_READ, ACCESS_WRITE)

FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"

# Where a user takes back every file grant at once. Google has no per-file undo.
REVOKE_URL = "https://myaccount.google.com/connections"

_FILE_ID = re.compile(r"[A-Za-z0-9_-]{10,}")
_LINK_ID = re.compile(r"/(?:d|folders)/([A-Za-z0-9_-]{10,})")

_write_lock = threading.Lock()


class AllowlistError(Exception):
    """The allowed-file list could not be read or written."""


class FileNotAllowedError(UserInputError):
    """A tool asked for a file the allowed-file list does not permit."""


@dataclass(frozen=True)
class AllowedFile:
    """One file the assistant may open."""

    id: str
    name: str
    type: str
    link: str
    access: str
    added: str

    @property
    def writable(self) -> bool:
        return self.access == ACCESS_WRITE

    @property
    def is_folder(self) -> bool:
        return self.type == FOLDER_MIME_TYPE


def normalize_access(access: Optional[str]) -> str:
    """Return ``read`` or ``write``, defaulting to ``read``."""
    value = (access or ACCESS_READ).strip().lower()
    if value not in ACCESS_LEVELS:
        raise UserInputError(
            f"access must be 'read' or 'write', got {access!r}. Use 'read' unless "
            f"the file should be editable."
        )
    return value


def extract_file_id(file_id_or_link: str) -> str:
    """Return the Drive file ID in a bare ID or a Drive, Docs or Sheets link."""
    value = (file_id_or_link or "").strip()
    if _FILE_ID.fullmatch(value):
        return value
    if "://" in value:
        parsed = urlparse(value)
        match = _LINK_ID.search(parsed.path)
        if match:
            return match[1]
        for candidate in parse_qs(parsed.query).get("id", []):
            if _FILE_ID.fullmatch(candidate):
                return candidate
    raise UserInputError(
        f"Could not find a Drive file ID in {file_id_or_link!r}. Pass the file ID, "
        f"or a link such as https://docs.google.com/document/d/<id>/edit."
    )


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _account_key(account: str) -> str:
    key = (account or "").strip().lower()
    if not key:
        raise AllowlistError("The allowed-file list needs the Google account email.")
    return key


class FileAllowlist:
    """Reads and writes the allowed-file list. Every call re-reads the file."""

    def __init__(self, path: Optional[str] = None):
        self._path = path

    @property
    def path(self) -> str:
        return self._path or os.path.join(
            get_default_credentials_dir(), ALLOWLIST_FILENAME
        )

    # --- Storage ---------------------------------------------------------------

    def _load(self) -> Dict[str, Any]:
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except FileNotFoundError:
            return {"version": ALLOWLIST_VERSION, "accounts": {}}
        except (OSError, json.JSONDecodeError) as e:
            # Fail closed: an unreadable list allows nothing and is never
            # overwritten, so a damaged file cannot widen or lose access.
            raise AllowlistError(
                f"The allowed-file list at {self.path} could not be read ({e}). "
                f"Fix or delete that file; until then no file is allowed."
            ) from e
        if not isinstance(data, dict) or not isinstance(data.get("accounts"), dict):
            raise AllowlistError(
                f"The allowed-file list at {self.path} is not in the expected "
                f"format. Fix or delete that file; until then no file is allowed."
            )
        return data

    def _save(self, data: Dict[str, Any]) -> None:
        directory = os.path.dirname(self.path)
        try:
            os.makedirs(directory, mode=0o700, exist_ok=True)
            # mkstemp creates the file 0600; os.replace swaps it in atomically.
            fd, temp_path = tempfile.mkstemp(
                dir=directory, prefix=".drive_file_allowlist."
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(data, handle, indent=2, sort_keys=True)
                    handle.write("\n")
                os.chmod(temp_path, 0o600)
                os.replace(temp_path, self.path)
            except BaseException:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                raise
        except OSError as e:
            raise AllowlistError(
                f"The allowed-file list at {self.path} could not be written ({e})."
            ) from e

    @staticmethod
    def _account(data: Dict[str, Any], account: str) -> Dict[str, Any]:
        entry = data["accounts"].setdefault(_account_key(account), {})
        entry.setdefault("files", [])
        entry.setdefault("removed", {})
        return entry

    @staticmethod
    def _to_file(raw: Dict[str, Any]) -> AllowedFile:
        access = raw.get("access")
        return AllowedFile(
            id=str(raw.get("id") or ""),
            name=str(raw.get("name") or ""),
            type=str(raw.get("type") or ""),
            link=str(raw.get("link") or ""),
            # Anything but an explicit "write" is read-only.
            access=ACCESS_WRITE if access == ACCESS_WRITE else ACCESS_READ,
            added=str(raw.get("added") or ""),
        )

    # --- Reading ---------------------------------------------------------------

    def list(self, account: str) -> List[AllowedFile]:
        """Return the files *account* allows, in the order they were added."""
        entry = self._account(self._load(), account)
        return [self._to_file(raw) for raw in entry["files"] if raw.get("id")]

    def get(self, account: str, file_id: str) -> Optional[AllowedFile]:
        """Return the list entry for *file_id*, or None when it is not listed."""
        return next((f for f in self.list(account) if f.id == file_id), None)

    def removed_on(self, account: str, file_id: str) -> Optional[str]:
        """Return when *file_id* was removed from the list, if it was."""
        removed = self._account(self._load(), account)["removed"].get(file_id)
        return str(removed.get("removed") or "earlier") if removed else None

    def require(
        self, account: str, file_id: str, *, write: bool = False
    ) -> AllowedFile:
        """Return the entry for *file_id*, or raise when the list forbids the call.

        Called before every Google request for a file at the per-file levels.
        """
        entry = self.get(account, file_id)
        if entry is None:
            removed = self.removed_on(account, file_id)
            if removed:
                raise FileNotAllowedError(
                    f"File {file_id} was removed from the allowed list on "
                    f"{removed} and cannot be opened. To allow it again, pick it "
                    f"in the file picker (open_file_picker)."
                )
            raise FileNotAllowedError(
                f"File {file_id} is not on the allowed list, so it cannot be "
                f"opened. Call list_allowed_files to see what is allowed. To add "
                f"this file, the user picks it in the file picker "
                f"(open_file_picker) and it is then registered with "
                f"add_allowed_file."
            )
        if write and not entry.writable:
            raise FileNotAllowedError(
                f'"{entry.name}" ({file_id}) is on the allowed list as read-only, '
                f"so it cannot be changed. If the user wants it edited, register "
                f"it again with add_allowed_file(..., access='write')."
            )
        return entry

    # --- Writing ---------------------------------------------------------------

    def add(
        self,
        account: str,
        *,
        file_id: str,
        name: str,
        mime_type: str,
        link: str,
        access: str = ACCESS_READ,
        picked: bool = False,
    ) -> AllowedFile:
        """Add a file, or update the entry it already has.

        A file removed earlier is only accepted with ``picked=True``: the caller
        saw Google confirm a new pick of it.
        """
        access = normalize_access(access)
        with _write_lock:
            data = self._load()
            entry = self._account(data, account)
            if file_id in entry["removed"]:
                if not picked:
                    removed = entry["removed"][file_id].get("removed") or "earlier"
                    raise FileNotAllowedError(
                        f"File {file_id} was removed from the allowed list on "
                        f"{removed}. It can only be added again by picking it in "
                        f"the file picker (open_file_picker)."
                    )
                del entry["removed"][file_id]
            existing = next((f for f in entry["files"] if f.get("id") == file_id), None)
            record = {
                "id": file_id,
                "name": name,
                "type": mime_type,
                "link": link,
                "access": access,
                "added": existing.get("added") if existing else _now(),
            }
            if existing:
                existing.update(record)
            else:
                entry["files"].append(record)
            self._save(data)
        return self._to_file(record)

    def remove(self, account: str, file_id: str) -> Optional[AllowedFile]:
        """Take *file_id* off the list and remember that it was removed."""
        with _write_lock:
            data = self._load()
            entry = self._account(data, account)
            found = next((f for f in entry["files"] if f.get("id") == file_id), None)
            if found is None:
                return None
            entry["files"].remove(found)
            entry["removed"][file_id] = {
                "name": found.get("name") or "",
                "removed": _now(),
            }
            self._save(data)
        return self._to_file(found)

    def set_access(
        self, account: str, file_id: str, access: str
    ) -> Optional[AllowedFile]:
        """Change a listed file between ``read`` and ``write``."""
        access = normalize_access(access)
        with _write_lock:
            data = self._load()
            entry = self._account(data, account)
            found = next((f for f in entry["files"] if f.get("id") == file_id), None)
            if found is None:
                return None
            found["access"] = access
            self._save(data)
        return self._to_file(found)


def get_file_allowlist() -> FileAllowlist:
    """Return the allowed-file list stored in the credentials directory."""
    return FileAllowlist()


def require_allowed_file(
    account: str, file_id_or_link: str, *, write: bool = False
) -> AllowedFile:
    """Return the list entry for a file ID or link, or raise when it is not allowed."""
    return get_file_allowlist().require(
        account, extract_file_id(file_id_or_link), write=write
    )


def record_created_file(
    account: str, *, file_id: str, name: str, mime_type: str, link: str
) -> AllowedFile:
    """Put a file the app just created on the list, as ``write``."""
    return get_file_allowlist().add(
        account,
        file_id=file_id,
        name=name,
        mime_type=mime_type,
        link=link,
        access=ACCESS_WRITE,
        picked=True,
    )


def describe_file(entry: AllowedFile) -> str:
    """One line describing a list entry for a tool result."""
    access = "read and write" if entry.writable else "read only"
    return (
        f'- "{entry.name}" ({entry.type or "unknown type"}): {access}\n'
        f"  ID: {entry.id}\n"
        f"  Link: {entry.link or 'none'}\n"
        f"  Added: {entry.added}"
    )
