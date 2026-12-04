"""Headless sign-in: the user pastes the address Google redirected them to."""

import pytest

import auth.google_auth as google_auth
import core.server as core_server
from core.server import complete_google_auth

REDIRECT_URI = "http://localhost:8000/oauth2callback"
PASTED = f"{REDIRECT_URI}?state=abc123&code=4/0AbC&scope=openid"


@pytest.fixture
def callback(monkeypatch):
    """Stand in for the code exchange; records what it was given."""
    calls = []

    async def fake_handle_auth_callback(**kwargs):
        calls.append(kwargs)
        return "owner@example.com", object()

    monkeypatch.setattr(core_server, "is_oauth21_enabled", lambda: False)
    monkeypatch.setattr(core_server, "check_client_secrets", lambda: None)
    monkeypatch.setattr(
        core_server, "get_oauth_redirect_uri_for_current_mode", lambda: REDIRECT_URI
    )
    monkeypatch.setattr(core_server, "get_current_scopes", lambda: ["scope-a"])
    monkeypatch.setattr(core_server, "handle_auth_callback", fake_handle_auth_callback)
    return calls


@pytest.mark.asyncio
async def test_pasted_address_completes_the_sign_in(callback):
    result = await complete_google_auth(f"  {PASTED}\n")

    assert result.startswith("Signed in as owner@example.com")
    assert callback == [
        {
            "scopes": ["scope-a"],
            "authorization_response": PASTED,
            "redirect_uri": REDIRECT_URI,
            "session_id": None,
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pasted",
    [
        "",
        "4/0AbC",  # a bare code: the state is needed too
        f"{REDIRECT_URI}?code=4/0AbC",
        f"{REDIRECT_URI}?state=abc123",
        "localhost:8000/oauth2callback?state=abc123&code=4/0AbC",
    ],
)
async def test_an_incomplete_address_is_rejected_with_what_to_copy(callback, pasted):
    result = await complete_google_auth(pasted)

    assert "not a complete sign-in address" in result
    assert REDIRECT_URI in result
    assert callback == []


@pytest.mark.asyncio
async def test_a_denied_sign_in_is_reported(callback):
    result = await complete_google_auth(f"{REDIRECT_URI}?error=access_denied&state=x")

    assert "access_denied" in result and "start_google_auth" in result
    assert callback == []


@pytest.mark.asyncio
async def test_a_picker_address_is_sent_to_the_right_tool(callback):
    result = await complete_google_auth(
        f"{REDIRECT_URI}?state=filepick-abc&code=x&picked_file_ids=1AbCdEfGhIjKlMn"
    )

    assert "add_allowed_file" in result
    assert callback == []


@pytest.mark.asyncio
async def test_a_failed_exchange_says_to_start_again(callback, monkeypatch):
    async def failing(**kwargs):
        raise ValueError("Invalid or expired OAuth state parameter")

    monkeypatch.setattr(core_server, "handle_auth_callback", failing)

    result = await complete_google_auth(PASTED)

    assert result.startswith("**Authentication failed:** Invalid or expired")
    assert "start_google_auth" in result


@pytest.mark.asyncio
async def test_a_token_broader_than_the_permission_level_is_not_stored(
    callback, monkeypatch
):
    """The scope check in the sign-in callback applies to the pasted path too."""

    async def refusing(**kwargs):
        raise google_auth.GoogleAuthenticationError(
            "Google granted Drive access beyond drive.file"
        )

    monkeypatch.setattr(core_server, "handle_auth_callback", refusing)

    result = await complete_google_auth(PASTED)

    assert "beyond drive.file" in result
    assert "Signed in" not in result


@pytest.mark.asyncio
async def test_disabled_under_oauth21(callback, monkeypatch):
    monkeypatch.setattr(core_server, "is_oauth21_enabled", lambda: True)

    assert "disabled when OAuth 2.1" in await complete_google_auth(PASTED)
    assert callback == []


# --- The sign-in link on a machine with no browser -----------------------------------


@pytest.mark.parametrize(
    "platform, env, expected",
    [
        ("darwin", {}, True),
        ("win32", {}, True),
        ("linux", {}, False),
        ("linux", {"DISPLAY": ":0"}, True),
        ("linux", {"WAYLAND_DISPLAY": "wayland-0"}, True),
    ],
)
def test_a_browser_is_only_opened_where_one_can_be_shown(
    monkeypatch, platform, env, expected
):
    monkeypatch.setattr(google_auth.sys, "platform", platform)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert google_auth._has_local_display() is expected


def test_sign_in_message_explains_the_paste_back():
    hint = google_auth._headless_sign_in_hint(REDIRECT_URI)

    assert REDIRECT_URI in hint
    assert "complete_google_auth" in hint


# --- The whole headless path: link, paste, stored token -------------------------------

EMAIL = "owner@example.com"
PER_FILE_SCOPES = [
    "https://www.googleapis.com/auth/gmail.metadata",
    "https://www.googleapis.com/auth/calendar.readonly",
    "https://www.googleapis.com/auth/drive.file",
    "openid",
]


@pytest.fixture
def headless_server(monkeypatch, tmp_path):
    """A stdio server with no display, real state store and real credential files.

    Only Google is replaced: the code exchange returns ``granted["scopes"]``.
    """
    import os
    import stat
    import time

    from google_auth_oauthlib.flow import Flow

    from auth.credential_store import LocalDirectoryCredentialStore
    from auth.oauth21_session_store import OAuth21SessionStore
    from auth.permissions import set_permissions

    credentials_dir = tmp_path / "credentials"
    session_store = OAuth21SessionStore(
        oauth_state_file=str(credentials_dir / "oauth_states.json")
    )
    credential_store = LocalDirectoryCredentialStore(str(credentials_dir))
    granted = {"scopes": PER_FILE_SCOPES}
    exchanged = []

    def fake_fetch_token(self, **kwargs):
        exchanged.append(kwargs)
        self.oauth2session.token = {
            "access_token": "access-token",
            "refresh_token": "refresh-token",
            "scope": granted["scopes"],
            "expires_at": time.time() + 3600,
        }

    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "client-id.apps.googleusercontent.com")
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_SECRET", "client-secret")
    monkeypatch.delenv("MCP_SINGLE_USER_MODE", raising=False)
    monkeypatch.setattr(Flow, "fetch_token", fake_fetch_token)
    monkeypatch.setattr(google_auth, "get_oauth21_session_store", lambda: session_store)
    monkeypatch.setattr(google_auth, "get_credential_store", lambda: credential_store)
    monkeypatch.setattr(google_auth, "get_current_scopes", lambda: PER_FILE_SCOPES)
    monkeypatch.setattr(core_server, "get_current_scopes", lambda: PER_FILE_SCOPES)
    monkeypatch.setattr(
        google_auth, "get_user_info", lambda credentials: {"email": EMAIL}
    )
    monkeypatch.setattr(google_auth, "get_transport_mode", lambda: "stdio")
    monkeypatch.setattr(google_auth, "is_oauth21_enabled", lambda: False)
    monkeypatch.setattr(google_auth, "is_stateless_mode", lambda: False)
    monkeypatch.setattr(google_auth, "is_trust_gateway_identity", lambda: False)
    monkeypatch.setattr(google_auth, "get_fastmcp_session_id", lambda: None)
    monkeypatch.setattr(google_auth, "_has_local_display", lambda: False)
    monkeypatch.setattr(
        google_auth.webbrowser,
        "open",
        lambda url: pytest.fail("a headless server must not open a browser"),
    )
    monkeypatch.setattr(core_server, "is_oauth21_enabled", lambda: False)
    monkeypatch.setattr(core_server, "check_client_secrets", lambda: None)
    monkeypatch.setattr(
        core_server, "get_oauth_redirect_uri_for_current_mode", lambda: REDIRECT_URI
    )
    set_permissions({"gmail": "metadata", "calendar": "readonly", "drive": "file"})

    def token_file_mode():
        path = credentials_dir / f"{EMAIL}.json"
        return stat.S_IMODE(os.stat(path).st_mode) if path.exists() else None

    yield granted, exchanged, credential_store, token_file_mode
    set_permissions(None)


async def _sign_in_link():
    """Start a sign-in and return the state Google will send back."""
    from urllib.parse import parse_qs, urlparse

    message = await google_auth.start_auth_flow(
        user_google_email=EMAIL, service_name="Google Drive", redirect_uri=REDIRECT_URI
    )
    assert "complete_google_auth" in message
    url = next(
        word for word in message.split() if word.startswith("https://accounts.google")
    )
    query = parse_qs(urlparse(url).query)
    assert query["redirect_uri"] == [REDIRECT_URI]
    return query["state"][0]


@pytest.mark.asyncio
async def test_headless_sign_in_stores_a_private_token(headless_server):
    _, exchanged, credential_store, token_file_mode = headless_server
    state = await _sign_in_link()

    result = await complete_google_auth(f"{REDIRECT_URI}?state={state}&code=4/0AbC")

    assert result.startswith(f"Signed in as {EMAIL}")
    assert len(exchanged) == 1
    stored = credential_store.get_credential(EMAIL)
    assert stored.refresh_token == "refresh-token"
    assert set(stored.scopes) == set(PER_FILE_SCOPES)
    assert token_file_mode() == 0o600


@pytest.mark.asyncio
async def test_headless_sign_in_address_works_once(headless_server):
    _, exchanged, _, _ = headless_server
    state = await _sign_in_link()
    pasted = f"{REDIRECT_URI}?state={state}&code=4/0AbC"

    await complete_google_auth(pasted)
    again = await complete_google_auth(pasted)

    assert again.startswith("**Authentication failed:**")
    assert len(exchanged) == 1


@pytest.mark.asyncio
async def test_headless_sign_in_refuses_a_token_broader_than_drive_file(
    headless_server,
):
    granted, _, credential_store, token_file_mode = headless_server
    granted["scopes"] = [
        *PER_FILE_SCOPES,
        "https://www.googleapis.com/auth/drive.readonly",
    ]
    state = await _sign_in_link()

    result = await complete_google_auth(f"{REDIRECT_URI}?state={state}&code=4/0AbC")

    assert "beyond drive.file" in result
    assert credential_store.get_credential(EMAIL) is None
    assert token_file_mode() is None
