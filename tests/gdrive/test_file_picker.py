"""The Google Picker flow for drive:file: link, redirect, registration, pages.

Google is replaced throughout: the code exchange is patched and Drive is
``FakeGoogle``. No live calls.
"""

import json
import os
import stat
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

import gdrive.file_picker as picker
import gdrive.file_picker_pages as pages
from auth.permissions import set_permissions
from auth.scopes import DRIVE_FILE_SCOPE
from gdrive.file_allowlist import ALLOWLIST_FILENAME, FileAllowlist
from tests.gdrive.per_file_fakes import (
    DOC_ID,
    FOLDER_ID,
    OWNER,
    SHEET_ID,
    UNGRANTED_ID,
    FakeGoogle,
    http_error,
)

REDIRECT_URI = "http://localhost:8000/oauth2callback"


@pytest.fixture(autouse=True)
def _per_file_level(monkeypatch, tmp_path):
    """Run at drive:file with a private credentials directory and a fake client."""
    monkeypatch.setenv("WORKSPACE_MCP_CREDENTIALS_DIR", str(tmp_path))
    monkeypatch.setattr(picker, "get_oauth_redirect_uri", lambda: REDIRECT_URI)
    monkeypatch.setattr(
        picker,
        "create_oauth_flow",
        lambda **kwargs: SimpleNamespace(client_config={"client_id": "client-123"}),
    )
    pages._notices.clear()
    set_permissions({"drive": "file"})
    yield
    set_permissions(None)


@pytest.fixture
def exchanges(monkeypatch):
    """Record code exchanges instead of calling Google; all succeed."""
    seen = []
    monkeypatch.setattr(
        picker, "_exchange_code", lambda pick, code: seen.append((pick.state, code))
    )
    return seen


@pytest.fixture
def allowlist(tmp_path):
    return FileAllowlist(str(tmp_path / ALLOWLIST_FILENAME))


def _query(url):
    return {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}


def _redirect(url, file_ids, code="auth-code"):
    return f"{REDIRECT_URI}?state={_query(url)['state']}&code={code}&picked_file_ids={','.join(file_ids)}&scope={DRIVE_FILE_SCOPE}"


# --- The picker link -----------------------------------------------------------------


def test_picker_link_follows_googles_desktop_picker_flow():
    url = picker.start_pick(OWNER, "write")

    assert url.startswith("https://accounts.google.com/o/oauth2/v2/auth?")
    query = _query(url)
    # Google requires these two, and drive.file on its own.
    assert query["prompt"] == "consent"
    assert query["trigger_onepick"] == "true"
    assert query["scope"] == DRIVE_FILE_SCOPE
    assert query["client_id"] == "client-123"
    assert query["redirect_uri"] == REDIRECT_URI
    assert query["response_type"] == "code"
    assert query["allow_multiple"] == "true"
    assert query["login_hint"] == OWNER
    assert query["code_challenge_method"] == "S256"
    assert "allow_folder_selection" not in query


def test_picker_link_never_asks_for_a_refresh_token():
    """Repeated picks must not push the server's own refresh token out."""
    assert _query(picker.start_pick(OWNER))["access_type"] == "online"


def test_each_link_has_its_own_state_and_remembers_the_access():
    first, second = picker.start_pick(OWNER, "read"), picker.start_pick(OWNER, "write")

    assert _query(first)["state"] != _query(second)["state"]
    assert picker.find_pending_pick(_query(first)["state"]).access == "read"
    assert picker.find_pending_pick(_query(second)["state"]).access == "write"


def test_an_expired_link_is_forgotten(monkeypatch):
    state = _query(picker.start_pick(OWNER))["state"]
    later = picker.time.time() + picker.PENDING_PICK_TTL_SECONDS + 1
    monkeypatch.setattr(picker.time, "time", lambda: later)

    assert picker.find_pending_pick(state) is None


def test_open_links_are_shared_through_a_private_file(tmp_path):
    """Another process of this server may be the one that gets the redirect."""
    state = _query(picker.start_pick(OWNER, "write"))["state"]

    state_file = tmp_path / picker.PICKER_STATE_FILENAME
    assert stat.S_IMODE(os.stat(state_file).st_mode) == 0o600
    stored = json.loads(state_file.read_text())["picks"][state]
    assert (stored["account"], stored["access"]) == (OWNER, "write")
    assert picker.find_pending_pick(state).code_verifier == stored["code_verifier"]


def test_a_damaged_state_file_only_loses_open_links(tmp_path):
    (tmp_path / picker.PICKER_STATE_FILENAME).write_text("{broken")

    assert picker.find_pending_pick("filepick-x") is None
    state = _query(picker.start_pick(OWNER))["state"]
    assert picker.find_pending_pick(state) is not None


# --- The redirect --------------------------------------------------------------------


def test_redirect_is_parsed():
    redirect = picker.parse_picker_redirect(
        f"{REDIRECT_URI}?state=filepick-abc&code=c0de&picked_file_ids={DOC_ID},{SHEET_ID},{DOC_ID}"
    )

    assert redirect.state == "filepick-abc"
    assert redirect.code == "c0de"
    assert redirect.file_ids == [DOC_ID, SHEET_ID]
    assert redirect.error == ""


@pytest.mark.parametrize(
    "query, expected",
    [
        ({"state": "filepick-abc", "code": "x"}, True),
        ({"picked_file_ids": DOC_ID, "code": "x"}, True),
        ({"state": "0123abcd", "code": "x"}, False),
        ({}, False),
    ],
)
def test_a_pick_is_told_apart_from_a_sign_in(query, expected):
    assert picker.is_picker_redirect(query) is expected


@pytest.mark.asyncio
async def test_a_redirect_confirms_once(exchanges):
    url = picker.start_pick(OWNER, "write")
    redirect = picker.parse_picker_redirect(_redirect(url, [DOC_ID]))

    first = await picker.confirm_pick(redirect)
    second = await picker.confirm_pick(redirect)

    assert first.account == OWNER and first.access == "write"
    assert second is None
    assert exchanges == [(redirect.state, "auth-code")]


@pytest.mark.asyncio
async def test_a_redirect_google_rejects_is_not_confirmed(monkeypatch):
    def refuse(pick, code):
        raise RuntimeError("invalid_grant")

    monkeypatch.setattr(picker, "_exchange_code", refuse)
    url = picker.start_pick(OWNER)

    confirmed = await picker.confirm_pick(
        picker.parse_picker_redirect(_redirect(url, [DOC_ID]))
    )

    assert confirmed is None


@pytest.mark.asyncio
async def test_a_redirect_with_an_unknown_state_is_not_confirmed(exchanges):
    redirect = picker.parse_picker_redirect(
        f"{REDIRECT_URI}?state=filepick-forged&code=x&picked_file_ids={DOC_ID}"
    )

    assert await picker.confirm_pick(redirect) is None
    assert exchanges == []


# --- Registering files ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_granted_file_is_added_with_its_details(allowlist):
    result = await picker.register_files(
        FakeGoogle(), OWNER, [DOC_ID], "write", allowlist=allowlist
    )

    (added,) = result.added
    assert (added.id, added.name, added.access) == (DOC_ID, "Plan", "write")
    assert added.link.endswith(f"{DOC_ID}/edit")
    assert result.failed == {}
    assert allowlist.require(OWNER, DOC_ID, write=True)


@pytest.mark.asyncio
async def test_a_file_google_never_granted_is_not_added(allowlist):
    result = await picker.register_files(
        FakeGoogle(), OWNER, [UNGRANTED_ID], "read", allowlist=allowlist
    )

    assert result.added == []
    assert "Pick it in the file picker first" in result.failed[UNGRANTED_ID]
    assert allowlist.list(OWNER) == []


@pytest.mark.asyncio
async def test_a_folder_is_not_added(allowlist):
    result = await picker.register_files(
        FakeGoogle(), OWNER, [FOLDER_ID], "read", allowlist=allowlist
    )

    assert result.added == []
    assert "is a folder" in result.failed[FOLDER_ID]
    assert "would not give access to the files inside it" in result.failed[FOLDER_ID]


@pytest.mark.asyncio
async def test_other_google_errors_are_reported_per_file(allowlist):
    google = FakeGoogle()
    google._require = lambda file_id: (_ for _ in ()).throw(http_error(500))

    result = await picker.register_files(
        google, OWNER, [DOC_ID], "read", allowlist=allowlist
    )

    assert result.failed == {DOC_ID: "Google returned an error (500)."}


@pytest.mark.asyncio
async def test_one_bad_file_does_not_stop_the_others(allowlist):
    result = await picker.register_files(
        FakeGoogle(), OWNER, [UNGRANTED_ID, SHEET_ID], "read", allowlist=allowlist
    )

    assert [entry.id for entry in result.added] == [SHEET_ID]
    assert list(result.failed) == [UNGRANTED_ID]


# --- The local pages -----------------------------------------------------------------


@pytest.fixture
def client(monkeypatch, exchanges):
    google = FakeGoogle()
    monkeypatch.setattr(pages, "get_credentials", lambda account, scopes: "token")
    monkeypatch.setattr(pages, "build_google_service", lambda *args: google)
    monkeypatch.setattr(pages, "get_oauth_base_url", lambda: "http://localhost:8000")
    app = Starlette(
        routes=[
            Route("/picker", pages.picker_page, methods=["GET", "POST"]),
            Route("/oauth2callback", pages.handle_picker_callback),
        ]
    )
    return TestClient(app, base_url="http://localhost:8000", follow_redirects=False)


def _key():
    return _query(pages.picker_page_url(OWNER))["k"]


def test_page_needs_the_key(client):
    assert client.get("/picker").status_code == 403
    assert client.get("/picker?k=guess").status_code == 403
    assert (
        client.post("/picker", data={"k": "guess", "action": "start"}).status_code
        == 403
    )


def test_page_link_is_stable_for_a_day_then_replaced(client, monkeypatch):
    first = pages.picker_page_url(OWNER)
    assert pages.picker_page_url(OWNER) == first
    assert pages.picker_page_url("other@example.com") != first
    assert first.startswith("http://localhost:8000/picker?k=")

    later = pages.time.time() + pages.PAGE_KEY_TTL_SECONDS + 1
    monkeypatch.setattr(pages.time, "time", lambda: later)

    assert client.get(first.removeprefix("http://localhost:8000")).status_code == 403
    assert pages.picker_page_url(OWNER) != first


def test_page_does_not_exist_outside_the_per_file_level(client):
    key = _key()
    set_permissions({"drive": "readonly"})

    assert client.get(f"/picker?k={key}").status_code == 404


def test_page_lists_files_and_says_folders_cannot_be_picked(client, allowlist):
    allowlist.add(
        OWNER, file_id=DOC_ID, name="Plan <b>", mime_type="x/y", link="", access="write"
    )

    response = client.get(f"/picker?k={_key()}")

    assert response.status_code == 200
    assert "Plan &lt;b&gt;" in response.text and "<b>" not in response.text
    assert "read and write" in response.text
    assert "Folders cannot be picked" in response.text
    assert "myaccount.google.com/connections" in response.text
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["cache-control"] == "no-store"


def test_page_starts_a_pick_with_the_chosen_access(client):
    response = client.post(
        "/picker", data={"k": _key(), "action": "start", "access": "write"}
    )

    assert response.status_code == 303
    location = response.headers["location"]
    assert location.startswith("https://accounts.google.com/o/oauth2/v2/auth?")
    assert picker.find_pending_pick(_query(location)["state"]).access == "write"


def test_page_reports_a_pick_that_cannot_be_started(client, monkeypatch):
    def no_client(**kwargs):
        raise FileNotFoundError("OAuth client secrets file not found")

    monkeypatch.setattr(picker, "create_oauth_flow", no_client)
    key = _key()

    response = client.post("/picker", data={"k": key, "action": "start"})

    assert response.status_code == 303
    assert "OAuth client secrets file not found" in client.get(f"/picker?k={key}").text


def test_picker_files_are_not_mistaken_for_accounts(tmp_path, allowlist):
    """The credential store lists accounts from the same directory."""
    from auth.credential_store import LocalDirectoryCredentialStore

    allowlist.add(OWNER, file_id=DOC_ID, name="Plan", mime_type="x/y", link="")
    picker.start_pick(OWNER)

    assert sorted(os.listdir(tmp_path)) == [
        "drive_file_allowlist.json",
        "drive_file_picker_state.json",
    ]
    assert LocalDirectoryCredentialStore(str(tmp_path)).list_users() == []


def test_page_removes_a_file_and_switches_access(client, allowlist):
    allowlist.add(OWNER, file_id=DOC_ID, name="Plan", mime_type="x/y", link="")
    key = _key()

    client.post(
        "/picker",
        data={"k": key, "action": "access", "file_id": DOC_ID, "access": "write"},
    )
    assert allowlist.get(OWNER, DOC_ID).writable

    response = client.post(
        "/picker", data={"k": key, "action": "remove", "file_id": DOC_ID}
    )
    assert response.status_code == 303
    assert allowlist.list(OWNER) == []
    assert "Removed Plan" in client.get(f"/picker?k={key}").text


def test_callback_adds_picked_files_and_shows_them(client, allowlist, exchanges):
    url = picker.start_pick(OWNER, "write")

    response = client.get(_redirect(url, [DOC_ID, UNGRANTED_ID]))

    assert response.status_code == 303
    assert exchanges, "the authorization code must be exchanged"
    assert allowlist.require(OWNER, DOC_ID, write=True).name == "Plan"
    page = client.get(response.headers["location"]).text
    assert "Added 1 file(s) as write" in page
    assert UNGRANTED_ID in page and "Not added" in page


def test_callback_for_another_servers_link_asks_for_a_paste(client, allowlist):
    response = client.get(
        f"/oauth2callback?state=filepick-unknown&code=x&picked_file_ids={DOC_ID}"
    )

    assert response.status_code == 200
    assert "Copy this page" in response.text and "add_allowed_file" in response.text
    assert allowlist.list(OWNER) == []


def test_callback_without_a_usable_token_keeps_the_link_for_a_paste(
    client, allowlist, monkeypatch
):
    monkeypatch.setattr(pages, "get_credentials", lambda account, scopes: None)
    url = picker.start_pick(OWNER)

    response = client.get(_redirect(url, [DOC_ID]))

    assert "Copy this page" in response.text
    assert allowlist.list(OWNER) == []
    # Not consumed: the pasted address can still be confirmed by the tool.
    assert picker.find_pending_pick(_query(url)["state"]) is not None


def test_cancelling_at_google_adds_nothing(client, allowlist):
    url = picker.start_pick(OWNER)

    response = client.get(
        f"/oauth2callback?state={_query(url)['state']}&error=access_denied"
    )

    assert "Nothing was added" in response.text
    assert allowlist.list(OWNER) == []
