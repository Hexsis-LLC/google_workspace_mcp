"""The drive:file, docs:file and sheets:file tools: every call checks the list.

Google is ``FakeGoogle``; no live calls. A test fails if a tool reaches Google
for a file the allowed list does not permit.
"""

import hashlib
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest

import gdrive.drive_file_tools as drive_tools
import gdrive.file_picker as picker
import gdrive.file_picker_pages as pages
from auth.permissions import set_permissions
from auth.scopes import DRIVE_FILE_SCOPE
from core.utils import UserInputError
from gdrive.docs_file_tools import create_allowed_doc, update_allowed_doc
from gdrive.drive_file_tools import (
    add_allowed_file,
    create_allowed_file,
    list_allowed_files,
    open_file_picker,
    read_allowed_file,
    remove_allowed_file,
    update_allowed_file_content,
    upload_allowed_file,
)
from gdrive.file_allowlist import FileNotAllowedError, get_file_allowlist
from gdrive.sheets_file_tools import (
    create_allowed_sheet,
    read_allowed_sheet_values,
    update_allowed_sheet_values,
)
from tests.gdrive.per_file_fakes import (
    DOC_ID,
    FOLDER_ID,
    OWNER,
    SHEET_ID,
    TEXT_ID,
    UNGRANTED_ID,
    FakeGoogle,
    unwrap,
)

REDIRECT_URI = "http://localhost:8000/oauth2callback"

open_picker = unwrap(open_file_picker)
add_file = unwrap(add_allowed_file)
list_files = unwrap(list_allowed_files)
remove_file = unwrap(remove_allowed_file)
read_file = unwrap(read_allowed_file)
create_file = unwrap(create_allowed_file)
update_file = unwrap(update_allowed_file_content)
upload_file = unwrap(upload_allowed_file)
create_doc = unwrap(create_allowed_doc)
update_doc = unwrap(update_allowed_doc)
create_sheet = unwrap(create_allowed_sheet)
read_sheet = unwrap(read_allowed_sheet_values)
update_sheet = unwrap(update_allowed_sheet_values)


@pytest.fixture(autouse=True)
def _per_file_level(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKSPACE_MCP_CREDENTIALS_DIR", str(tmp_path))
    monkeypatch.setattr(picker, "get_oauth_redirect_uri", lambda: REDIRECT_URI)
    monkeypatch.setattr(drive_tools, "get_oauth_redirect_uri", lambda: REDIRECT_URI)
    monkeypatch.setattr(
        picker,
        "create_oauth_flow",
        lambda **kwargs: SimpleNamespace(client_config={"client_id": "client-123"}),
    )
    monkeypatch.setattr(
        drive_tools, "ensure_stdio_oauth_callback_available", lambda: (True, "")
    )
    monkeypatch.setattr(pages, "get_oauth_base_url", lambda: "http://localhost:8000")
    set_permissions({"drive": "file", "docs": "file", "sheets": "file"})
    yield
    set_permissions(None)


@pytest.fixture
def google():
    return FakeGoogle()


@pytest.fixture
def exchanges(monkeypatch):
    seen = []
    monkeypatch.setattr(
        picker, "_exchange_code", lambda pick, code: seen.append(pick.state)
    )
    return seen


async def _allow(google, file_id, access="read"):
    await add_file(google, OWNER, file_id, access)
    google.calls.clear()


def _state(text):
    url = next(line.strip() for line in text.splitlines() if "accounts.google" in line)
    return parse_qs(urlparse(url).query)["state"][0]


def _redirect(state, *file_ids):
    return (
        f"{REDIRECT_URI}?state={state}&code=auth-code"
        f"&picked_file_ids={','.join(file_ids)}&scope={DRIVE_FILE_SCOPE}"
    )


# --- open_file_picker ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_open_file_picker_returns_the_google_link_and_the_steps(google):
    text = await open_picker(google, OWNER)

    assert "https://accounts.google.com/o/oauth2/v2/auth?" in text
    assert "trigger_onepick=true" in text
    assert "added as read" in text
    assert "copy the whole address" in text and "add_allowed_file" in text
    assert "Folders cannot be picked" in text
    assert "http://localhost:8000/picker?k=" in text
    assert google.calls == []


@pytest.mark.asyncio
async def test_open_file_picker_omits_the_local_page_when_it_cannot_be_served(
    google, monkeypatch
):
    monkeypatch.setattr(
        drive_tools, "ensure_stdio_oauth_callback_available", lambda: (False, "busy")
    )

    text = await open_picker(google, OWNER, "write")

    assert "added as write" in text
    assert "/picker?k=" not in text


@pytest.mark.asyncio
async def test_open_file_picker_rejects_an_unknown_access(google):
    with pytest.raises(UserInputError, match="'read' or 'write'"):
        await open_picker(google, OWNER, "owner")


# --- add_allowed_file ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_add_registers_a_file_whose_grant_exists(google):
    text = await add_file(google, OWNER, DOC_ID)

    assert "Added 1 file(s)" in text and '"Plan"' in text and "read only" in text
    assert DOC_ID in text and f"/d/{DOC_ID}/edit" in text
    assert get_file_allowlist().get(OWNER, DOC_ID).access == "read"
    assert google.calls == [("files.get", DOC_ID)]


@pytest.mark.asyncio
async def test_add_fails_clearly_when_the_grant_is_missing(google):
    with pytest.raises(UserInputError) as error:
        await add_file(google, OWNER, UNGRANTED_ID, "write")

    assert "Pick it in the file picker first" in str(error.value)
    assert get_file_allowlist().list(OWNER) == []


@pytest.mark.asyncio
async def test_add_accepts_a_link_and_a_list(google):
    text = await add_file(
        google,
        OWNER,
        f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/edit#gid=0, {TEXT_ID}",
        "write",
    )

    assert "Added 2 file(s)" in text
    assert {entry.id for entry in get_file_allowlist().list(OWNER)} == {
        SHEET_ID,
        TEXT_ID,
    }


@pytest.mark.asyncio
async def test_add_reports_what_it_could_not_add_beside_what_it_did(google):
    text = await add_file(google, OWNER, f"{DOC_ID} {UNGRANTED_ID} {FOLDER_ID}")

    assert "Added 1 file(s)" in text and "Not added:" in text
    assert UNGRANTED_ID in text and "is a folder" in text


@pytest.mark.asyncio
async def test_add_switches_a_listed_file_to_write(google):
    await add_file(google, OWNER, DOC_ID)

    await add_file(google, OWNER, DOC_ID, "write")

    assert get_file_allowlist().require(OWNER, DOC_ID, write=True)


@pytest.mark.asyncio
async def test_add_takes_the_pasted_picker_address(google, exchanges):
    """The headless path: the browser could not reach the server."""
    state = _state(await open_picker(google, OWNER, "write"))

    text = await add_file(google, OWNER, _redirect(state, DOC_ID, SHEET_ID))

    assert "Added 2 file(s)" in text
    assert exchanges == [state]
    # No access argument: the files take the access the link was made with.
    assert get_file_allowlist().require(OWNER, SHEET_ID, write=True)


@pytest.mark.asyncio
async def test_add_with_a_pasted_address_lets_an_explicit_access_win(google, exchanges):
    state = _state(await open_picker(google, OWNER, "write"))

    await add_file(google, OWNER, _redirect(state, DOC_ID), "read")

    assert not get_file_allowlist().get(OWNER, DOC_ID).writable


@pytest.mark.asyncio
async def test_add_with_a_cancelled_pick_adds_nothing(google):
    with pytest.raises(UserInputError, match="access_denied"):
        await add_file(
            google, OWNER, f"{REDIRECT_URI}?state=filepick-x&error=access_denied"
        )


# --- list and remove -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_shows_each_file_and_its_access(google):
    await _allow(google, DOC_ID)
    await _allow(google, SHEET_ID, "write")

    text = await list_files(google, OWNER)

    assert "2 allowed file(s)" in text
    assert '"Plan"' in text and "read only" in text
    assert '"Budget"' in text and "read and write" in text
    assert DOC_ID in text and SHEET_ID in text


@pytest.mark.asyncio
async def test_list_says_when_nothing_is_allowed(google):
    assert "No files are allowed" in await list_files(google, OWNER)


@pytest.mark.asyncio
async def test_remove_explains_that_google_still_holds_the_grant(google):
    await _allow(google, DOC_ID)

    text = await remove_file(google, OWNER, DOC_ID)

    assert 'Removed "Plan"' in text
    assert "Google still remembers" in text
    assert "myaccount.google.com/connections" in text
    assert get_file_allowlist().list(OWNER) == []


@pytest.mark.asyncio
async def test_a_removed_file_is_refused_although_google_would_allow_it(google):
    await _allow(google, DOC_ID, "write")
    await remove_file(google, OWNER, DOC_ID)

    with pytest.raises(FileNotAllowedError, match="was removed"):
        await read_file(google, OWNER, DOC_ID)
    with pytest.raises(FileNotAllowedError, match="was removed"):
        await update_doc(google, OWNER, DOC_ID, "text")

    assert google.calls == [], "Google must not be asked about a removed file"


@pytest.mark.asyncio
async def test_a_removed_file_cannot_be_added_back_by_id(google):
    await _allow(google, DOC_ID)
    await remove_file(google, OWNER, DOC_ID)

    with pytest.raises(UserInputError, match="picking it in the file picker"):
        await add_file(google, OWNER, DOC_ID)

    assert get_file_allowlist().list(OWNER) == []


@pytest.mark.asyncio
async def test_a_removed_file_comes_back_when_picked_again(google, exchanges):
    await _allow(google, DOC_ID)
    await remove_file(google, OWNER, DOC_ID)
    state = _state(await open_picker(google, OWNER))

    await add_file(google, OWNER, _redirect(state, DOC_ID))

    assert get_file_allowlist().require(OWNER, DOC_ID)


@pytest.mark.asyncio
async def test_a_forged_picker_address_does_not_bring_a_removed_file_back(google):
    """Without a pick Google confirms, a pasted address is just a list of IDs."""
    await _allow(google, DOC_ID)
    await remove_file(google, OWNER, DOC_ID)

    with pytest.raises(UserInputError, match="picking it in the file picker"):
        await add_file(google, OWNER, _redirect("filepick-forged", DOC_ID))


@pytest.mark.asyncio
async def test_remove_of_an_unlisted_file_says_so(google):
    assert "not on the allowed list" in await remove_file(google, OWNER, DOC_ID)


# --- Reading -------------------------------------------------------------------------


@pytest.fixture
def downloads(monkeypatch):
    """Serve file bytes without the media download machinery."""
    served = []

    async def download(service, file_id, export_mime_type=None):
        served.append((file_id, export_mime_type))
        return b"Line one\nLine two\n"

    monkeypatch.setattr(drive_tools, "_download_file_bytes", download)
    return served


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool, arguments",
    [
        (read_file, ()),
        (update_file, ("new",)),
        (update_doc, ("new",)),
        (read_sheet, ()),
        (update_sheet, ("A1", [["x"]])),
    ],
)
async def test_every_file_tool_refuses_an_unlisted_file(google, tool, arguments):
    with pytest.raises(FileNotAllowedError, match="not on the allowed list"):
        await tool(google, OWNER, DOC_ID, *arguments)

    assert google.calls == [], "Google must not be asked about an unlisted file"


@pytest.mark.asyncio
async def test_a_doc_is_read_as_text(google, downloads):
    await _allow(google, DOC_ID)

    text = await read_file(
        google, OWNER, f"https://docs.google.com/document/d/{DOC_ID}/edit"
    )

    assert downloads == [(DOC_ID, "text/plain")]
    assert 'File: "Plan"' in text and "Access: read" in text
    assert text.endswith("Line one\nLine two\n")


@pytest.mark.asyncio
async def test_a_sheet_is_read_as_csv_and_a_plain_file_as_is(google, downloads):
    await _allow(google, SHEET_ID)
    await _allow(google, TEXT_ID)

    await read_file(google, OWNER, SHEET_ID)
    await read_file(google, OWNER, TEXT_ID)

    assert downloads == [(SHEET_ID, "text/csv"), (TEXT_ID, None)]


@pytest.mark.asyncio
async def test_reading_a_listed_file_google_now_refuses_explains_why(google, downloads):
    await _allow(google, DOC_ID)
    del google.granted[DOC_ID]  # access removed in the Google Account

    with pytest.raises(UserInputError, match="Google refused the request"):
        await read_file(google, OWNER, DOC_ID)


# --- Writing -------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool, file_id, arguments",
    [
        (update_file, TEXT_ID, ("new",)),
        (update_doc, DOC_ID, ("new",)),
        (update_sheet, SHEET_ID, ("A1", [["x"]])),
    ],
)
async def test_every_write_tool_refuses_a_read_only_file(
    google, tool, file_id, arguments
):
    await _allow(google, file_id, "read")

    with pytest.raises(FileNotAllowedError, match="read-only"):
        await tool(google, OWNER, file_id, *arguments)

    assert google.calls == [], "Google must not be asked to change a read-only file"


@pytest.mark.asyncio
async def test_a_plain_file_gets_a_new_version(google):
    await _allow(google, TEXT_ID, "write")

    text = await update_file(google, OWNER, TEXT_ID, "# New notes")

    assert ("files.update", TEXT_ID, b"# New notes") in google.calls
    assert 'new version of "notes.md"' in text


@pytest.mark.asyncio
async def test_a_google_doc_cannot_be_overwritten_by_an_upload(google):
    await _allow(google, DOC_ID, "write")

    with pytest.raises(UserInputError, match="update_allowed_doc"):
        await update_file(google, OWNER, DOC_ID, "text")

    assert not any(call[0] == "files.update" for call in google.calls)


@pytest.mark.asyncio
async def test_text_is_appended_to_a_doc(google):
    await _allow(google, DOC_ID, "write")

    text = await update_doc(google, OWNER, DOC_ID, "More.")

    assert google.calls == [
        (
            "documents.batchUpdate",
            DOC_ID,
            [{"insertText": {"endOfSegmentLocation": {}, "text": "More."}}],
        )
    ]
    assert "Appended 5 characters" in text


@pytest.mark.asyncio
async def test_a_docs_whole_body_is_replaced(google):
    await _allow(google, DOC_ID, "write")
    google.doc_end_index = 40

    await update_doc(google, OWNER, DOC_ID, "Fresh", mode="replace")

    assert google.calls[-1] == (
        "documents.batchUpdate",
        DOC_ID,
        [
            {"deleteContentRange": {"range": {"startIndex": 1, "endIndex": 39}}},
            {"insertText": {"location": {"index": 1}, "text": "Fresh"}},
        ],
    )


@pytest.mark.asyncio
async def test_text_is_found_and_replaced_in_a_doc(google):
    await _allow(google, DOC_ID, "write")

    text = await update_doc(google, OWNER, DOC_ID, "2027", mode="replace", find="2026")

    (request,) = google.calls[-1][2]
    assert request["replaceAllText"] == {
        "containsText": {"text": "2026", "matchCase": True},
        "replaceText": "2027",
    }
    assert 'Replaced 2 occurrence(s) of "2026"' in text


@pytest.mark.asyncio
async def test_doc_tool_rejects_a_sheet_and_a_bad_mode(google):
    await _allow(google, SHEET_ID, "write")
    await _allow(google, DOC_ID, "write")

    with pytest.raises(UserInputError, match="is not a Google Doc"):
        await update_doc(google, OWNER, SHEET_ID, "text")
    with pytest.raises(UserInputError, match="mode must be"):
        await update_doc(google, OWNER, DOC_ID, "text", mode="prepend")

    assert google.calls == []


@pytest.mark.asyncio
async def test_sheet_values_are_read(google):
    await _allow(google, SHEET_ID)

    text = await read_sheet(google, OWNER, SHEET_ID, "A1:B2")

    assert google.calls == [("values.get", SHEET_ID, "A1:B2")]
    assert "2 row(s) from Sheet1!A1:B2" in text
    assert "1\tName\tTotal" in text and "2\tAda\t42" in text


@pytest.mark.asyncio
async def test_sheet_cells_are_updated(google):
    await _allow(google, SHEET_ID, "write")

    text = await update_sheet(google, OWNER, SHEET_ID, "A1:B1", '[["Name", "Total"]]')

    assert google.calls == [("values.update", SHEET_ID, "A1:B1", [["Name", "Total"]])]
    assert "Updated 2 cell(s)" in text


@pytest.mark.asyncio
async def test_sheet_update_rejects_malformed_values(google):
    await _allow(google, SHEET_ID, "write")

    for bad in ("not json", "[]", '["flat"]'):
        with pytest.raises(UserInputError):
            await update_sheet(google, OWNER, SHEET_ID, "A1", bad)

    assert google.calls == []


# --- Creating ------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_created_file_is_added_to_the_list_as_write(google):
    text = await create_file(google, OWNER, "todo.md", "- ship", "text/markdown")

    (entry,) = get_file_allowlist().list(OWNER)
    assert (entry.name, entry.type, entry.access) == (
        "todo.md",
        "text/markdown",
        "write",
    )
    assert ("files.create", "todo.md", b"- ship") in google.calls
    assert entry.id in text
    # It can be changed straight away, with no pick.
    await update_file(google, OWNER, entry.id, "- shipped")


@pytest.mark.asyncio
async def test_a_created_doc_is_added_to_the_list_as_write(google):
    await create_doc(google, OWNER, "Minutes", "Agenda")

    (entry,) = get_file_allowlist().list(OWNER)
    assert (entry.name, entry.access) == ("Minutes", "write")
    assert entry.link == f"https://docs.google.com/document/d/{entry.id}/edit"
    assert google.calls[-1][0] == "documents.batchUpdate"
    await update_doc(google, OWNER, entry.id, " Notes")


@pytest.mark.asyncio
async def test_a_created_sheet_is_added_to_the_list_as_write(google):
    await create_sheet(google, OWNER, "Ledger")

    (entry,) = get_file_allowlist().list(OWNER)
    assert (entry.name, entry.access) == ("Ledger", "write")
    await update_sheet(google, OWNER, entry.id, "A1", [["Date", "Amount"]])


@pytest.mark.asyncio
async def test_create_file_refuses_google_formats(google):
    with pytest.raises(UserInputError, match="create_allowed_doc"):
        await create_file(
            google, OWNER, "x", "y", "application/vnd.google-apps.document"
        )

    assert google.calls == []


# --- upload_allowed_file -------------------------------------------------------------

EVIDENCE_FOLDER = "1eaJ5DIX_prBkna9S0sPfkvJ1zHBfibrK"
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4


@pytest.fixture
def evidence_dir(monkeypatch, tmp_path):
    """A local directory uploads may read from, outside the credentials dir."""
    # Local file reads refuse anything under the credentials directory.
    monkeypatch.setenv("WORKSPACE_MCP_CREDENTIALS_DIR", str(tmp_path / "creds"))
    local = tmp_path / "evidence"
    local.mkdir()
    monkeypatch.setenv("ALLOWED_FILE_DIRS", str(local))
    monkeypatch.setenv(
        drive_tools.UPLOAD_FOLDERS_ENV, f" other-folder , {EVIDENCE_FOLDER} "
    )
    monkeypatch.delenv(drive_tools.UPLOAD_MAX_BYTES_ENV, raising=False)
    return local


@pytest.mark.asyncio
async def test_upload_puts_the_bytes_in_the_folder_and_allows_the_file(
    google, evidence_dir
):
    local = evidence_dir / "screenshot.png"
    local.write_bytes(PNG_BYTES)

    text = await upload_file(google, OWNER, str(local), EVIDENCE_FOLDER)

    (request,) = google.create_requests
    assert request["body"] == {
        "name": "screenshot.png",
        "mimeType": "image/png",
        "parents": [EVIDENCE_FOLDER],
    }
    assert request["supportsAllDrives"] is True
    assert "md5Checksum" in request["fields"] and "size" in request["fields"]
    assert google.calls[-1] == ("files.create", "screenshot.png", PNG_BYTES)

    (entry,) = get_file_allowlist().list(OWNER)
    assert (entry.name, entry.access, entry.type) == (
        "screenshot.png",
        "write",
        "image/png",
    )
    md5 = hashlib.md5(PNG_BYTES).hexdigest()
    assert entry.id in text and entry.link in text
    assert f"Size: {len(PNG_BYTES)} bytes" in text
    assert f"md5Checksum: {md5} (local: {md5})" in text
    assert "match the local file" in text


@pytest.mark.asyncio
async def test_upload_uses_the_given_name_and_type(google, evidence_dir):
    local = evidence_dir / "export"
    local.write_bytes(b"a,b\n1,2\n")

    await upload_file(
        google, OWNER, str(local), EVIDENCE_FOLDER, "Q3 export.csv", "text/csv"
    )

    (request,) = google.create_requests
    assert request["body"]["name"] == "Q3 export.csv"
    assert request["body"]["mimeType"] == "text/csv"


@pytest.mark.asyncio
async def test_upload_refuses_a_folder_that_is_not_approved(google, evidence_dir):
    local = evidence_dir / "report.pdf"
    local.write_bytes(b"%PDF-1.7")

    with pytest.raises(UserInputError, match="not approved for uploads"):
        await upload_file(google, OWNER, str(local), FOLDER_ID)

    assert google.calls == []
    assert get_file_allowlist().list(OWNER) == []


@pytest.mark.asyncio
async def test_upload_refuses_when_no_folders_are_approved(
    google, evidence_dir, monkeypatch
):
    monkeypatch.setenv(drive_tools.UPLOAD_FOLDERS_ENV, " , ")
    local = evidence_dir / "report.pdf"
    local.write_bytes(b"%PDF-1.7")

    with pytest.raises(UserInputError, match="no folders are approved"):
        await upload_file(google, OWNER, str(local), EVIDENCE_FOLDER)

    assert google.calls == []


@pytest.mark.asyncio
async def test_upload_refuses_a_missing_file(google, evidence_dir):
    with pytest.raises(UserInputError, match="not found"):
        await upload_file(
            google, OWNER, str(evidence_dir / "gone.png"), EVIDENCE_FOLDER
        )

    assert google.calls == []


@pytest.mark.asyncio
async def test_upload_refuses_a_directory(google, evidence_dir):
    (evidence_dir / "sub").mkdir()

    with pytest.raises(UserInputError, match="not a regular file"):
        await upload_file(google, OWNER, str(evidence_dir / "sub"), EVIDENCE_FOLDER)

    assert google.calls == []


@pytest.mark.asyncio
async def test_upload_refuses_a_symlink_that_leads_out_of_the_allowed_dirs(
    google, evidence_dir, tmp_path
):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    link = evidence_dir / "innocent.png"
    link.symlink_to(outside)

    with pytest.raises(UserInputError, match="outside permitted directories"):
        await upload_file(google, OWNER, str(link), EVIDENCE_FOLDER)

    assert google.calls == []


@pytest.mark.asyncio
async def test_upload_refuses_a_file_over_the_size_limit(
    google, evidence_dir, monkeypatch
):
    monkeypatch.setenv(drive_tools.UPLOAD_MAX_BYTES_ENV, "1024")
    local = evidence_dir / "big.png"
    local.write_bytes(b"x" * 1025)

    with pytest.raises(UserInputError, match="over the upload limit of 1,024"):
        await upload_file(google, OWNER, str(local), EVIDENCE_FOLDER)

    assert google.calls == []


def test_upload_size_limit_defaults_to_25_mib(monkeypatch):
    monkeypatch.delenv(drive_tools.UPLOAD_MAX_BYTES_ENV, raising=False)
    assert drive_tools.get_upload_max_bytes() == 25 * 1024 * 1024
    monkeypatch.setenv(drive_tools.UPLOAD_MAX_BYTES_ENV, "zero")
    with pytest.raises(UserInputError, match="positive integer"):
        drive_tools.get_upload_max_bytes()


@pytest.mark.asyncio
async def test_upload_refuses_google_formats(google, evidence_dir):
    local = evidence_dir / "notes.txt"
    local.write_text("hello")

    with pytest.raises(UserInputError, match="create_allowed_doc"):
        await upload_file(
            google,
            OWNER,
            str(local),
            EVIDENCE_FOLDER,
            None,
            "application/vnd.google-apps.document",
        )

    assert google.calls == []
