"""
Google Docs tools for the per-file ``docs:file`` permission level.

Loaded in place of the regular Docs tools with ``--permissions docs:file``. They
call the Docs API on a token that holds drive.file and no Docs scope, so Google
only lets them reach documents the user picked or this app created. Each tool
checks the allowed-file list (``gdrive.file_allowlist``) before it calls Google,
and changes a document only when it is listed as ``write``.

Reading a Doc as text is ``read_allowed_file`` in ``gdrive.drive_file_tools``.
"""

import asyncio
import logging
from typing import Optional

from mcp.types import ToolAnnotations

from auth.permissions import per_file_tool
from auth.scopes import DRIVE_FILE_SCOPE
from auth.service_decorator import require_google_service
from core.server import server
from core.utils import UserInputError, handle_http_errors
from gdrive.file_access import execute_for
from gdrive.file_allowlist import (
    describe_file,
    record_created_file,
    require_allowed_file,
)

logger = logging.getLogger(__name__)

DOC_MIME_TYPE = "application/vnd.google-apps.document"
_MODES = ("append", "replace")


def _doc_link(document_id: str) -> str:
    return f"https://docs.google.com/document/d/{document_id}/edit"


@server.tool(
    title="Create Allowed Doc",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=True,
    ),
)
@per_file_tool
@handle_http_errors("create_allowed_doc", service_type="docs")
@require_google_service("docs", DRIVE_FILE_SCOPE)
async def create_allowed_doc(
    service,
    user_google_email: str,
    title: str,
    text: str = "",
) -> str:
    """
    Create a new Google Doc in the user's Drive and allow it as write.

    Args:
        user_google_email: The user's Google email address.
        title: Title of the new document.
        text: Optional plain text to put in the document.

    Returns:
        str: The new document's name, ID and link. It is on the allowed list as
        write.
    """
    if not title.strip():
        raise UserInputError("title is empty.")
    document = await asyncio.to_thread(
        service.documents().create(body={"title": title.strip()}).execute
    )
    document_id = document["documentId"]
    # List it before writing, so a failed insert still leaves it reachable.
    entry = await asyncio.to_thread(
        record_created_file,
        user_google_email,
        file_id=document_id,
        name=document.get("title", title),
        mime_type=DOC_MIME_TYPE,
        link=_doc_link(document_id),
    )
    if text:
        await execute_for(
            entry,
            service.documents().batchUpdate(
                documentId=document_id,
                body={
                    "requests": [
                        {"insertText": {"location": {"index": 1}, "text": text}}
                    ]
                },
            ),
        )
    return "Created a new Google Doc and added it to the allowed list:\n" + (
        describe_file(entry)
    )


@server.tool(
    title="Update Allowed Doc",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=False,
        openWorldHint=True,
    ),
)
@per_file_tool
@handle_http_errors("update_allowed_doc", service_type="docs")
@require_google_service("docs", DRIVE_FILE_SCOPE)
async def update_allowed_doc(
    service,
    user_google_email: str,
    file_id: str,
    text: str,
    mode: str = "append",
    find: Optional[str] = None,
) -> str:
    """
    Append text to, or replace text in, a Google Doc on the allowed list.

    The document must be listed as write. Text is inserted as plain text.

    Args:
        user_google_email: The user's Google email address.
        file_id: The document's ID, or a Docs link to it. It must be on the
            allowed list with write access.
        text: The text to add, or the replacement text.
        mode: "append" (default) adds the text at the end of the document.
            "replace" replaces the whole document body with the text, or, when
            `find` is given, replaces every occurrence of `find` with the text.
        find: Only with mode "replace": the exact text to look for
            (case-sensitive). Omit to replace the whole body.

    Returns:
        str: What was changed, with the document's link.
    """
    if mode not in _MODES:
        raise UserInputError(f"mode must be 'append' or 'replace', got {mode!r}.")
    if find is not None and mode != "replace":
        raise UserInputError("find is only used with mode='replace'.")
    if find is not None and not find:
        raise UserInputError("find is empty.")
    if mode == "append" and not text:
        raise UserInputError("text is empty: there is nothing to append.")

    entry = require_allowed_file(user_google_email, file_id, write=True)
    if entry.type and entry.type != DOC_MIME_TYPE:
        raise UserInputError(
            f'"{entry.name}" is not a Google Doc ({entry.type}). Use '
            f"update_allowed_file_content for plain files or "
            f"update_allowed_sheet_values for Sheets."
        )

    if mode == "append":
        requests = [{"insertText": {"endOfSegmentLocation": {}, "text": text}}]
        summary = f"Appended {len(text):,} characters to"
    elif find is not None:
        requests = [
            {
                "replaceAllText": {
                    "containsText": {"text": find, "matchCase": True},
                    "replaceText": text,
                }
            }
        ]
        summary = ""
    else:
        document = await execute_for(
            entry,
            service.documents().get(
                documentId=entry.id, fields="body/content(endIndex)"
            ),
        )
        content = (document.get("body") or {}).get("content") or []
        end_index = max((part.get("endIndex", 1) for part in content), default=1)
        requests = []
        # The body always ends in a newline that cannot be deleted.
        if end_index > 2:
            requests.append(
                {
                    "deleteContentRange": {
                        "range": {"startIndex": 1, "endIndex": end_index - 1}
                    }
                }
            )
        if text:
            requests.append({"insertText": {"location": {"index": 1}, "text": text}})
        summary = f"Replaced the whole body ({len(text):,} characters) of"

    response = {}
    if requests:
        response = await execute_for(
            entry,
            service.documents().batchUpdate(
                documentId=entry.id, body={"requests": requests}
            ),
        )
    if find is not None:
        replies = response.get("replies") or [{}]
        changed = (replies[0].get("replaceAllText") or {}).get("occurrencesChanged", 0)
        if not changed:
            return (
                f'No occurrence of "{find}" was found in "{entry.name}"; the '
                f"document was not changed.\nLink: {_doc_link(entry.id)}"
            )
        summary = f'Replaced {changed} occurrence(s) of "{find}" in'
    return f'{summary} "{entry.name}" (ID: {entry.id}).\nLink: {_doc_link(entry.id)}'
