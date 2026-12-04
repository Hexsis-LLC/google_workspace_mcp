"""
Drive tools for the per-file ``drive:file`` permission level.

Loaded in place of the regular Drive tools with ``--permissions drive:file``.
The OAuth token then holds drive.file and no broader Drive scope, so Google
only lets it open files the user picked in the Google Picker or that this app
created.

On top of that sits the allowed-file list (``gdrive.file_allowlist``). Every
tool here that touches a file checks the list before it calls Google: a file
that is not listed is refused, and a file listed as ``read`` cannot be changed.
"""

import asyncio
import hashlib
import io
import logging
import mimetypes
import os
import re
from typing import Optional

from googleapiclient.http import MediaIoBaseUpload
from mcp.types import ToolAnnotations

from auth.oauth_callback_server import ensure_stdio_oauth_callback_available
from auth.oauth_config import get_oauth_redirect_uri
from auth.permissions import per_file_tool
from auth.scopes import DRIVE_FILE_SCOPE
from auth.service_decorator import require_google_service
from core.file_limits import (
    FileTooLargeError,
    get_max_content_chars,
    page_content_text,
)
from core.server import server
from core.utils import (
    NotARegularFileError,
    UserInputError,
    extract_office_xml_text,
    extract_pdf_text,
    handle_http_errors,
    open_validated_file,
)
from gdrive.drive_helpers import UPLOAD_CHUNK_SIZE_BYTES, _download_file_bytes
from gdrive.file_access import execute_for
from gdrive.file_allowlist import (
    ACCESS_READ,
    REVOKE_URL,
    describe_file,
    extract_file_id,
    get_file_allowlist,
    normalize_access,
    record_created_file,
    require_allowed_file,
)
from gdrive.file_picker import (
    FOLDER_NOTE,
    PENDING_PICK_TTL_SECONDS,
    confirm_pick,
    find_pending_pick,
    looks_like_picker_redirect,
    parse_picker_redirect,
    register_files,
    start_pick,
)
from gdrive.file_picker_pages import picker_page_url

logger = logging.getLogger(__name__)

GOOGLE_APPS_PREFIX = "application/vnd.google-apps."
# Google's own formats have no bytes to download; these export as text.
EXPORT_MIME_TYPES = {
    "application/vnd.google-apps.document": "text/plain",
    "application/vnd.google-apps.spreadsheet": "text/csv",
    "application/vnd.google-apps.presentation": "text/plain",
}
_FILE_FIELDS = "id,name,mimeType,webViewLink"
_UPLOAD_FIELDS = "id,name,mimeType,webViewLink,size,md5Checksum,parents"

# upload_allowed_file only writes into folders the operator lists here. The
# model cannot change this list: it is read from the environment on each call.
UPLOAD_FOLDERS_ENV = "WORKSPACE_MCP_UPLOAD_FOLDER_IDS"
UPLOAD_MAX_BYTES_ENV = "WORKSPACE_MCP_UPLOAD_MAX_BYTES"
DEFAULT_UPLOAD_MAX_BYTES = 25 * 1024 * 1024  # 25 MiB

_READ_ONLY = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=True,
)
_LIST_CHANGE = ToolAnnotations(
    readOnlyHint=False,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=True,
)
_CREATES = ToolAnnotations(
    readOnlyHint=False,
    destructiveHint=False,
    idempotentHint=False,
    openWorldHint=True,
)
_OVERWRITES = ToolAnnotations(
    readOnlyHint=False,
    destructiveHint=True,
    idempotentHint=True,
    openWorldHint=True,
)


@server.tool(title="Open File Picker", annotations=_CREATES)
@per_file_tool
@handle_http_errors("open_file_picker", service_type="drive")
@require_google_service("drive", DRIVE_FILE_SCOPE)
async def open_file_picker(
    service,
    user_google_email: str,
    access: str = ACCESS_READ,
) -> str:
    """
    Get a link the user opens to choose which Drive files the assistant may use.

    The link is Google's own file picker. It works in a browser on any device and
    does not need this server to be reachable. Picking a file is what makes
    Google let this app open it; nothing else in the user's Drive is visible.
    Send the link to the user: only they can pick.

    Args:
        user_google_email: The user's Google email address.
        access: "read" (default) or "write": what the picked files are added as.

    Returns:
        str: The picker link and what the user does after picking.
    """
    access = normalize_access(access)
    callback_ready, _ = await asyncio.to_thread(ensure_stdio_oauth_callback_available)
    pick_url = start_pick(user_google_email, access)
    lines = [
        f"File picker for {user_google_email}. Files picked through this link "
        f"are added as {access}.",
        "",
        f"1. Open this link on any device, signed in as {user_google_email}:",
        f"   {pick_url}",
        "2. Confirm on Google's screen, then choose the files (Docs and Sheets "
        f"included). {FOLDER_NOTE}",
        f"3. The browser then goes to an address starting with "
        f"{get_oauth_redirect_uri()}",
        '   - If it shows "Files the assistant may open", the files are added. '
        "Nothing more to do.",
        "   - If that page does not load (the server runs on another machine), "
        "copy the whole address from the address bar and send it to the "
        "assistant. LLM: pass that address to add_allowed_file.",
        "",
        f"The link works once, for {PENDING_PICK_TTL_SECONDS // 60} minutes.",
    ]
    if callback_ready:
        lines += [
            "",
            "To see the list, switch a file between read and write, or remove "
            "one, open this page in a browser on the machine running the server "
            "(or through an SSH tunnel to it):",
            f"   {picker_page_url(user_google_email)}",
        ]
    return "\n".join(lines)


@server.tool(title="Add Allowed File", annotations=_LIST_CHANGE)
@per_file_tool
@handle_http_errors("add_allowed_file", service_type="drive")
@require_google_service("drive", DRIVE_FILE_SCOPE)
async def add_allowed_file(
    service,
    user_google_email: str,
    file_id_or_link: str,
    access: Optional[str] = None,
) -> str:
    """
    Put a file the user picked on the allowed list, so the assistant may open it.

    Checks first that Google really lets this app open the file. It only does
    after the user picked the file in the picker (open_file_picker), so a file
    that was never picked is refused. Also used to change a listed file between
    read and write.

    Args:
        user_google_email: The user's Google email address.
        file_id_or_link: One of: the address the browser was sent to after
            picking (it contains picked_file_ids); a Drive, Docs or Sheets link;
            a file ID. Several IDs or links may be separated by spaces or commas.
        access: "read" or "write". Defaults to the access chosen when the picker
            link was made, otherwise "read".

    Returns:
        str: The files added, with name, type, access, ID and link.
    """
    value = (file_id_or_link or "").strip()
    picked = False
    if looks_like_picker_redirect(value):
        redirect = parse_picker_redirect(value)
        if redirect.error:
            raise UserInputError(
                f"Google reported '{redirect.error}' for that pick, so nothing "
                f"was picked. Call open_file_picker for a new link."
            )
        if not redirect.file_ids:
            raise UserInputError(
                "That address names no picked files. Call open_file_picker for a "
                "new link and pick at least one file."
            )
        pending = find_pending_pick(redirect.state)
        if pending and pending.account.lower() == user_google_email.lower():
            confirmed = await confirm_pick(redirect)
            picked = confirmed is not None
            if access is None and confirmed is not None:
                access = confirmed.access
        file_ids = redirect.file_ids
    else:
        file_ids = [
            extract_file_id(part) for part in re.split(r"[\s,]+", value) if part
        ]
        if not file_ids:
            raise UserInputError("file_id_or_link is empty.")

    result = await register_files(
        service,
        user_google_email,
        list(dict.fromkeys(file_ids)),
        normalize_access(access),
        picked=picked,
    )
    lines = []
    if result.added:
        lines.append(f"Added {len(result.added)} file(s) to the allowed list:")
        lines += [describe_file(entry) for entry in result.added]
    if result.failed:
        lines.append("Not added:")
        lines += [f"- {file_id}: {reason}" for file_id, reason in result.failed.items()]
    if not result.added:
        raise UserInputError("\n".join(lines))
    return "\n".join(lines)


@server.tool(title="List Allowed Files", annotations=_READ_ONLY)
@per_file_tool
@handle_http_errors("list_allowed_files", is_read_only=True, service_type="drive")
@require_google_service("drive", DRIVE_FILE_SCOPE)
async def list_allowed_files(service, user_google_email: str) -> str:
    """
    List the Drive files the assistant may open, and whether each may be changed.

    These are the only files the Drive, Docs and Sheets tools will touch.

    Args:
        user_google_email: The user's Google email address.

    Returns:
        str: Each file's name, type, access (read only, or read and write), ID,
        link and the date it was added.
    """
    files = await asyncio.to_thread(get_file_allowlist().list, user_google_email)
    if not files:
        return (
            f"No files are allowed for {user_google_email} yet. Call "
            f"open_file_picker and send the user the link so they can pick some."
        )
    lines = [f"{len(files)} allowed file(s) for {user_google_email}:"]
    lines += [describe_file(entry) for entry in files]
    lines.append(
        "\nAdd more with open_file_picker; remove one with remove_allowed_file."
    )
    return "\n".join(lines)


@server.tool(title="Remove Allowed File", annotations=_LIST_CHANGE)
@per_file_tool
@handle_http_errors("remove_allowed_file", service_type="drive")
@require_google_service("drive", DRIVE_FILE_SCOPE)
async def remove_allowed_file(service, user_google_email: str, file_id: str) -> str:
    """
    Take a file off the allowed list. The assistant is refused that file from then on.

    This does not delete the file and does not change anything at Google.

    Args:
        user_google_email: The user's Google email address.
        file_id: The file's ID, or a Drive, Docs or Sheets link to it.

    Returns:
        str: Confirmation, and how to remove the app's access at Google too.
    """
    resolved_id = extract_file_id(file_id)
    removed = await asyncio.to_thread(
        get_file_allowlist().remove, user_google_email, resolved_id
    )
    if removed is None:
        return (
            f"File {resolved_id} is not on the allowed list, so there was nothing "
            f"to remove. It cannot be opened."
        )
    return (
        f'Removed "{removed.name}" ({removed.id}) from the allowed list. This '
        f"server now refuses it, for reading and for writing.\n\n"
        f"Google still remembers that the file was picked: Google cannot undo "
        f"one file, only all of them. To take the app's access away at Google "
        f"as well, the user opens {REVOKE_URL} (Google Account > Third-party "
        f"apps & services), chooses this app and deletes its connections. "
        f"After that the assistant has to be signed in again and every file "
        f"still wanted has to be picked again.\n\n"
        f"To allow this file again later, it must be picked again in the file "
        f"picker (open_file_picker)."
    )


def _decode(file_bytes: bytes, mime_type: str) -> str:
    """Turn downloaded bytes into text, or say why they cannot be shown."""
    office_text = extract_office_xml_text(file_bytes, mime_type)
    if office_text:
        return office_text
    if mime_type == "application/pdf":
        pdf_text = extract_pdf_text(file_bytes)
        if pdf_text:
            return pdf_text
        return "[PDF with no extractable text, for example a scan.]"
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return (
            f"[Binary file ({mime_type}, {len(file_bytes):,} bytes). Its content "
            f"is not text and is not shown.]"
        )


@server.tool(title="Read Allowed File", annotations=_READ_ONLY)
@per_file_tool
@handle_http_errors("read_allowed_file", is_read_only=True, service_type="drive")
@require_google_service("drive", DRIVE_FILE_SCOPE)
async def read_allowed_file(
    service,
    user_google_email: str,
    file_id: str,
    offset: int = 0,
) -> str:
    """
    Read the content of a file on the allowed list.

    Google Docs and Slides come back as plain text and a Google Sheet as the CSV
    of its first sheet (use read_allowed_sheet_values for other sheets or
    ranges). Word, Excel, PowerPoint and PDF files have their text extracted;
    other files are shown when they are text.

    Args:
        user_google_email: The user's Google email address.
        file_id: The file's ID, or a Drive, Docs or Sheets link to it. It must be
            on the allowed list (list_allowed_files).
        offset: Character offset to read on from after a truncated result.

    Returns:
        str: A header with the file's name, type and link, then its content.
    """
    if offset < 0:
        raise UserInputError(f"offset must be >= 0, got {offset}.")
    entry = require_allowed_file(user_google_email, file_id)

    metadata = await execute_for(
        entry,
        service.files().get(
            fileId=entry.id, fields=_FILE_FIELDS, supportsAllDrives=True
        ),
    )
    mime_type = metadata.get("mimeType", "")
    export_mime_type = EXPORT_MIME_TYPES.get(mime_type)
    if mime_type.startswith(GOOGLE_APPS_PREFIX) and export_mime_type is None:
        raise UserInputError(
            f'"{entry.name}" is a {mime_type} file, which cannot be read as text.'
        )
    try:
        file_bytes = await _download_file_bytes(service, entry.id, export_mime_type)
    except FileTooLargeError as e:
        return str(e)

    text = (
        file_bytes.decode("utf-8", errors="replace")
        if export_mime_type
        else _decode(file_bytes, mime_type)
    )
    header = (
        f'File: "{metadata.get("name", entry.name)}" (ID: {entry.id}, '
        f"Type: {mime_type}, Access: {entry.access})\n"
        f"Link: {metadata.get('webViewLink', entry.link)}\n\n--- CONTENT ---\n"
    )
    return header + page_content_text(
        text, offset=offset, max_chars=get_max_content_chars()
    )


def _text_upload(content: str, mime_type: str) -> MediaIoBaseUpload:
    return MediaIoBaseUpload(
        io.BytesIO(content.encode("utf-8")), mimetype=mime_type, resumable=False
    )


@server.tool(title="Create Allowed File", annotations=_CREATES)
@per_file_tool
@handle_http_errors("create_allowed_file", service_type="drive")
@require_google_service("drive", DRIVE_FILE_SCOPE)
async def create_allowed_file(
    service,
    user_google_email: str,
    file_name: str,
    content: str,
    mime_type: str = "text/plain",
) -> str:
    """
    Create a new plain file in the user's Drive from text, and allow it as write.

    For a Google Doc use create_allowed_doc; for a Google Sheet use
    create_allowed_sheet.

    Args:
        user_google_email: The user's Google email address.
        file_name: Name for the new file, e.g. "notes.md".
        content: The file's text content.
        mime_type: The file's type, e.g. "text/plain", "text/markdown",
            "text/csv" or "application/json". Defaults to "text/plain".

    Returns:
        str: The new file's name, ID and link. It is on the allowed list as write.
    """
    if not file_name.strip():
        raise UserInputError("file_name is empty.")
    if mime_type.startswith(GOOGLE_APPS_PREFIX):
        raise UserInputError(
            "create_allowed_file makes plain files. Use create_allowed_doc for a "
            "Google Doc or create_allowed_sheet for a Google Sheet."
        )
    created = await asyncio.to_thread(
        service.files()
        .create(
            body={"name": file_name.strip(), "mimeType": mime_type},
            media_body=_text_upload(content, mime_type),
            fields=_FILE_FIELDS,
            supportsAllDrives=True,
        )
        .execute
    )
    entry = await asyncio.to_thread(
        record_created_file,
        user_google_email,
        file_id=created["id"],
        name=created.get("name", file_name),
        mime_type=created.get("mimeType", mime_type),
        link=created.get("webViewLink", ""),
    )
    return "Created a new file and added it to the allowed list:\n" + describe_file(
        entry
    )


@server.tool(title="Update Allowed File Content", annotations=_OVERWRITES)
@per_file_tool
@handle_http_errors("update_allowed_file_content", service_type="drive")
@require_google_service("drive", DRIVE_FILE_SCOPE)
async def update_allowed_file_content(
    service,
    user_google_email: str,
    file_id: str,
    content: str,
) -> str:
    """
    Replace the content of a plain file on the allowed list with new text.

    Uploads a new version; Drive keeps the earlier ones in the file's version
    history. The file must be listed as write. Google Docs and Sheets are edited
    with update_allowed_doc and update_allowed_sheet_values instead.

    Args:
        user_google_email: The user's Google email address.
        file_id: The file's ID, or a Drive link to it. It must be on the allowed
            list with write access.
        content: The file's complete new text content.

    Returns:
        str: Confirmation with the file's name, ID and link.
    """
    entry = require_allowed_file(user_google_email, file_id, write=True)
    metadata = await execute_for(
        entry,
        service.files().get(
            fileId=entry.id, fields=_FILE_FIELDS, supportsAllDrives=True
        ),
    )
    mime_type = metadata.get("mimeType", "")
    if mime_type.startswith(GOOGLE_APPS_PREFIX):
        raise UserInputError(
            f'"{entry.name}" is a Google file ({mime_type}); its content cannot be '
            f"replaced by an upload. Use update_allowed_doc for a Doc or "
            f"update_allowed_sheet_values for a Sheet."
        )
    updated = await execute_for(
        entry,
        service.files().update(
            fileId=entry.id,
            media_body=_text_upload(content, mime_type or "text/plain"),
            fields=_FILE_FIELDS,
            supportsAllDrives=True,
        ),
    )
    return (
        f'Uploaded a new version of "{updated.get("name", entry.name)}" '
        f"(ID: {entry.id}, {len(content):,} characters).\n"
        f"Link: {updated.get('webViewLink', entry.link)}"
    )


def get_upload_folder_ids() -> list[str]:
    """The folder IDs upload_allowed_file may write into, from the environment."""
    raw = os.getenv(UPLOAD_FOLDERS_ENV, "")
    return list(dict.fromkeys(part.strip() for part in raw.split(",") if part.strip()))


def get_upload_max_bytes() -> int:
    """The largest local file upload_allowed_file sends, in bytes."""
    raw = os.getenv(UPLOAD_MAX_BYTES_ENV, "").strip()
    if not raw:
        return DEFAULT_UPLOAD_MAX_BYTES
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        raise UserInputError(
            f"Invalid {UPLOAD_MAX_BYTES_ENV}={raw!r}; expected a positive integer "
            f"byte count. The server operator must fix it."
        )
    return value


def _read_upload_source(local_path: str, max_bytes: int) -> tuple[bytes, str]:
    """Read a local file for upload under the local file policy and size cap.

    ``open_validated_file`` resolves the path, keeps it inside ALLOWED_FILE_DIRS
    (and the attachment directory), refuses secrets, and checks the file it
    actually opened is a regular file there, so a symlink cannot lead out.
    """
    try:
        handle = open_validated_file(local_path)
    except FileNotFoundError:
        raise UserInputError(f"Local file not found: {local_path}") from None
    except NotARegularFileError:
        raise UserInputError(
            f"Local path is not a regular file: {local_path}"
        ) from None
    except ValueError as exc:
        raise UserInputError(str(exc)) from None
    except OSError as exc:
        raise UserInputError(
            f"Local file could not be opened ({type(exc).__name__})."
        ) from None
    with handle:
        size = os.fstat(handle.fileno()).st_size
        if size > max_bytes:
            raise UserInputError(
                f"Local file is {size:,} bytes, over the upload limit of "
                f"{max_bytes:,} bytes (set by {UPLOAD_MAX_BYTES_ENV})."
            )
        data = handle.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise UserInputError(
            f"Local file grew past the upload limit of {max_bytes:,} bytes while "
            f"it was read."
        )
    return data, os.path.basename(handle.name)


@server.tool(title="Upload Allowed File", annotations=_CREATES)
@per_file_tool
@handle_http_errors("upload_allowed_file", service_type="drive")
@require_google_service("drive", DRIVE_FILE_SCOPE)
async def upload_allowed_file(
    service,
    user_google_email: str,
    local_path: str,
    folder_id: str,
    file_name: Optional[str] = None,
    mime_type: Optional[str] = None,
) -> str:
    """
    Upload a file from the server's disk into an approved Drive folder, and allow it as write.

    For evidence such as screenshots, PDFs and CSV exports. The bytes are
    uploaded as they are; nothing is converted to a Google format. Only folders
    the server operator approved can be used, and only files in the server's
    allowed local directories, up to the server's size limit.

    Args:
        user_google_email: The user's Google email address.
        local_path: Path of the file on the machine running this server.
        folder_id: ID of the Drive folder (shared drives included) to put it in.
            Must be one of the folders the operator approved for uploads.
        file_name: Name for the file in Drive. Defaults to the local file's name.
        mime_type: The file's type, e.g. "image/png" or "application/pdf".
            Guessed from the file name when not given. Not a Google format.

    Returns:
        str: The new file's name, ID, link, size and md5Checksum, to compare
        with the local file. It is on the allowed list as write.
    """
    folder_id = (folder_id or "").strip()
    allowed_folders = get_upload_folder_ids()
    if not allowed_folders:
        raise UserInputError(
            f"Uploads are not enabled on this server: no folders are approved. "
            f"The server operator sets {UPLOAD_FOLDERS_ENV} to a comma-separated "
            f"list of folder IDs."
        )
    if folder_id not in allowed_folders:
        raise UserInputError(
            f"Folder {folder_id or '(empty)'} is not approved for uploads. "
            f"Approved folders: {', '.join(allowed_folders)}. Only the server "
            f"operator can change this list ({UPLOAD_FOLDERS_ENV})."
        )
    if mime_type and mime_type.strip().startswith(GOOGLE_APPS_PREFIX):
        raise UserInputError(
            "upload_allowed_file uploads files as they are and cannot make a "
            "Google format. Use create_allowed_doc or create_allowed_sheet."
        )

    data, local_name = await asyncio.to_thread(
        _read_upload_source, local_path, get_upload_max_bytes()
    )
    name = (file_name or "").strip() or local_name
    mime_type = (
        (mime_type or "").strip()
        or mimetypes.guess_type(name)[0]
        or mimetypes.guess_type(local_name)[0]
        or "application/octet-stream"
    )

    created = await asyncio.to_thread(
        service.files()
        .create(
            body={"name": name, "mimeType": mime_type, "parents": [folder_id]},
            media_body=MediaIoBaseUpload(
                io.BytesIO(data),
                mimetype=mime_type,
                resumable=True,
                chunksize=UPLOAD_CHUNK_SIZE_BYTES,
            ),
            fields=_UPLOAD_FIELDS,
            supportsAllDrives=True,
        )
        .execute
    )
    entry = await asyncio.to_thread(
        record_created_file,
        user_google_email,
        file_id=created["id"],
        name=created.get("name", name),
        mime_type=created.get("mimeType", mime_type),
        link=created.get("webViewLink", ""),
    )
    local_md5 = hashlib.md5(data, usedforsecurity=False).hexdigest()
    remote_md5 = created.get("md5Checksum")
    remote_size = created.get("size")
    verified = remote_md5 == local_md5 and str(remote_size) == str(len(data))
    return (
        f"Uploaded into folder {folder_id} and added the file to the allowed "
        f"list:\n"
        + describe_file(entry)
        + f"\n  Size: {remote_size or 'unknown'} bytes (local: {len(data):,})"
        + f"\n  md5Checksum: {remote_md5 or 'unknown'} (local: {local_md5})"
        + (
            "\nThe uploaded size and checksum match the local file."
            if verified
            else "\nWARNING: Drive's size or checksum does not match the local "
            "file; check the upload."
        )
    )
