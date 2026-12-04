"""Shared Google-call helper for the per-file tools."""

import asyncio
from typing import Any

from googleapiclient.errors import HttpError

from core.utils import UserInputError
from gdrive.file_allowlist import AllowedFile

_NO_PERMISSION_MARKERS = (
    "insufficientFilePermissions",
    "PERMISSION_DENIED",
    "does not have permission",
    "appNotAuthorizedToFile",
)


async def execute_for(entry: AllowedFile, request: Any) -> Any:
    """Run a Google API request for a listed file.

    Being on the list does not make Google agree: the grant may have been
    revoked, or the file deleted or unshared. Those refusals get a plain
    explanation; every other error is left to ``handle_http_errors``.
    """
    try:
        return await asyncio.to_thread(request.execute)
    except HttpError as e:
        status = getattr(e.resp, "status", None)
        refused = status == 404 or (
            status == 403 and any(marker in str(e) for marker in _NO_PERMISSION_MARKERS)
        )
        if not refused:
            raise
        raise UserInputError(
            f'"{entry.name}" ({entry.id}) is on the allowed list, but Google '
            f"refused the request (HTTP {status}). Either the app's access was "
            f"removed in the Google Account, the file was deleted or unshared, or "
            f"this Google account may not edit it. To restore access, pick the "
            f"file again with open_file_picker; to drop it, use "
            f"remove_allowed_file."
        ) from e
