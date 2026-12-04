"""
Google Sheets tools for the per-file ``sheets:file`` permission level.

Loaded in place of the regular Sheets tools with ``--permissions sheets:file``.
They call the Sheets API on a token that holds drive.file and no Sheets scope,
so Google only lets them reach spreadsheets the user picked or this app created.
Each tool checks the allowed-file list (``gdrive.file_allowlist``) before it
calls Google, and changes a spreadsheet only when it is listed as ``write``.
"""

import asyncio
import json
import logging
from typing import Any, List, Union

from mcp.types import ToolAnnotations

from auth.permissions import per_file_tool
from auth.scopes import DRIVE_FILE_SCOPE
from auth.service_decorator import require_google_service
from core.server import server
from core.utils import UserInputError, handle_http_errors
from gdrive.file_access import execute_for
from gdrive.file_allowlist import (
    AllowedFile,
    describe_file,
    record_created_file,
    require_allowed_file,
)

logger = logging.getLogger(__name__)

SHEET_MIME_TYPE = "application/vnd.google-apps.spreadsheet"
_INPUT_OPTIONS = ("USER_ENTERED", "RAW")


def _require_sheet(account: str, file_id: str, *, write: bool = False) -> AllowedFile:
    entry = require_allowed_file(account, file_id, write=write)
    if entry.type and entry.type != SHEET_MIME_TYPE:
        raise UserInputError(
            f'"{entry.name}" is not a Google Sheet ({entry.type}). Use '
            f"read_allowed_file to read it."
        )
    return entry


def _parse_values(values: Union[str, List[List[Any]]]) -> List[List[Any]]:
    """Accept a 2D list, or the same as a JSON string."""
    if isinstance(values, str):
        try:
            values = json.loads(values)
        except json.JSONDecodeError as e:
            raise UserInputError(f"values is not valid JSON: {e}") from e
    if (
        not isinstance(values, list)
        or not values
        or not all(isinstance(row, list) for row in values)
    ):
        raise UserInputError(
            "values must be a non-empty list of rows, each row a list of cells, "
            'e.g. [["Name", "Total"], ["Ada", 42]].'
        )
    return values


@server.tool(
    title="Create Allowed Sheet",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=True,
    ),
)
@per_file_tool
@handle_http_errors("create_allowed_sheet", service_type="sheets")
@require_google_service("sheets", DRIVE_FILE_SCOPE)
async def create_allowed_sheet(
    service,
    user_google_email: str,
    title: str,
) -> str:
    """
    Create a new Google Sheet in the user's Drive and allow it as write.

    Args:
        user_google_email: The user's Google email address.
        title: Title of the new spreadsheet.

    Returns:
        str: The new spreadsheet's name, ID and link. It is on the allowed list
        as write.
    """
    if not title.strip():
        raise UserInputError("title is empty.")
    spreadsheet = await asyncio.to_thread(
        service.spreadsheets()
        .create(
            body={"properties": {"title": title.strip()}},
            fields="spreadsheetId,spreadsheetUrl,properties/title",
        )
        .execute
    )
    spreadsheet_id = spreadsheet["spreadsheetId"]
    entry = await asyncio.to_thread(
        record_created_file,
        user_google_email,
        file_id=spreadsheet_id,
        name=(spreadsheet.get("properties") or {}).get("title", title),
        mime_type=SHEET_MIME_TYPE,
        link=spreadsheet.get("spreadsheetUrl")
        or f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}/edit",
    )
    return "Created a new Google Sheet and added it to the allowed list:\n" + (
        describe_file(entry)
    )


@server.tool(
    title="Read Allowed Sheet Values",
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=True,
    ),
)
@per_file_tool
@handle_http_errors(
    "read_allowed_sheet_values", is_read_only=True, service_type="sheets"
)
@require_google_service("sheets", DRIVE_FILE_SCOPE)
async def read_allowed_sheet_values(
    service,
    user_google_email: str,
    file_id: str,
    range_name: str = "A1:Z1000",
) -> str:
    """
    Read cell values from a Google Sheet on the allowed list.

    Args:
        user_google_email: The user's Google email address.
        file_id: The spreadsheet's ID, or a Sheets link to it. It must be on the
            allowed list (list_allowed_files).
        range_name: The range in A1 notation, e.g. "Sheet1!A1:D20" or "A1:D20"
            (first sheet). Defaults to "A1:Z1000".

    Returns:
        str: One line per row: the row number within the range, then its cells
        separated by tabs.
    """
    entry = _require_sheet(user_google_email, file_id)
    result = await execute_for(
        entry,
        service.spreadsheets().values().get(spreadsheetId=entry.id, range=range_name),
    )
    rows = result.get("values") or []
    returned_range = result.get("range", range_name)
    if not rows:
        return f'No values in range {returned_range} of "{entry.name}" ({entry.id}).'
    lines = [
        f'{len(rows)} row(s) from {returned_range} of "{entry.name}" '
        f"(ID: {entry.id}). Each line: row number within the range, then "
        f"tab-separated cells."
    ]
    lines += [
        f"{number}\t" + "\t".join(str(cell) for cell in row)
        for number, row in enumerate(rows, start=1)
    ]
    return "\n".join(lines)


@server.tool(
    title="Update Allowed Sheet Values",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=True,
        openWorldHint=True,
    ),
)
@per_file_tool
@handle_http_errors("update_allowed_sheet_values", service_type="sheets")
@require_google_service("sheets", DRIVE_FILE_SCOPE)
async def update_allowed_sheet_values(
    service,
    user_google_email: str,
    file_id: str,
    range_name: str,
    values: Union[str, List[List[Any]]],
    value_input_option: str = "USER_ENTERED",
) -> str:
    """
    Write values into a range of a Google Sheet on the allowed list.

    The spreadsheet must be listed as write. Existing cells in the range are
    overwritten.

    Args:
        user_google_email: The user's Google email address.
        file_id: The spreadsheet's ID, or a Sheets link to it. It must be on the
            allowed list with write access.
        range_name: Where to write, in A1 notation, e.g. "Sheet1!A1:C3" or "A1"
            (the top-left cell of the block).
        values: Rows of cells as a 2D list (or its JSON string), e.g.
            [["Name", "Total"], ["Ada", 42]].
        value_input_option: "USER_ENTERED" (default) parses values as if typed,
            so "=SUM(A1:A3)" becomes a formula; "RAW" stores them as given.

    Returns:
        str: The range and number of cells updated, with the spreadsheet's link.
    """
    if value_input_option not in _INPUT_OPTIONS:
        raise UserInputError(
            f"value_input_option must be 'USER_ENTERED' or 'RAW', got "
            f"{value_input_option!r}."
        )
    rows = _parse_values(values)
    entry = _require_sheet(user_google_email, file_id, write=True)
    result = await execute_for(
        entry,
        service.spreadsheets()
        .values()
        .update(
            spreadsheetId=entry.id,
            range=range_name,
            valueInputOption=value_input_option,
            body={"values": rows},
        ),
    )
    return (
        f"Updated {result.get('updatedCells', 0)} cell(s) in "
        f'{result.get("updatedRange", range_name)} of "{entry.name}" '
        f"(ID: {entry.id}).\nLink: {entry.link}"
    )
