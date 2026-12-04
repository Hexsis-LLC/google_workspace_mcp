"""Under gmail:metadata a stored token with a broader Gmail scope is never used."""

from types import SimpleNamespace

import pytest
from google.oauth2.credentials import Credentials

import auth.google_auth as google_auth
from auth.google_auth import (
    GoogleAuthenticationError,
    build_google_service,
    find_overbroad_stored_tokens,
    get_authenticated_google_service,
    get_credentials,
    handle_auth_callback,
)
from auth.permissions import set_permissions
from auth.scopes import (
    CALENDAR_READONLY_SCOPE,
    GMAIL_METADATA_SCOPE,
    GMAIL_MODIFY_SCOPE,
    GMAIL_READONLY_SCOPE,
)

EMAIL = "owner@example.com"
HEADERS_ONLY = [GMAIL_METADATA_SCOPE, CALENDAR_READONLY_SCOPE, "openid"]
BROAD = [GMAIL_READONLY_SCOPE, CALENDAR_READONLY_SCOPE, "openid"]


@pytest.fixture(autouse=True)
def _permissions():
    set_permissions({"gmail": "metadata", "calendar": "readonly"})
    yield
    set_permissions(None)


class _Token(SimpleNamespace):
    """Stored credentials whose refresh would be a test failure."""

    def refresh(self, request):  # noqa: ARG002
        raise AssertionError("an over-broad token must not be refreshed")


def _token(scopes, *, valid=True) -> _Token:
    return _Token(
        valid=valid,
        expired=not valid,
        scopes=scopes,
        refresh_token="refresh-token",
        id_token=None,
        token="access-token",
    )


class _CredentialStore:
    def __init__(self, tokens):
        self.tokens = tokens
        self.saved = {}

    def list_users(self):
        return list(self.tokens)

    def get_credential(self, user_email):
        return self.tokens.get(user_email)

    def store_credential(self, user_email, credentials):
        self.saved[user_email] = credentials
        return True


class _SessionStore:
    def __init__(self, session_credentials=None):
        self._session_credentials = session_credentials
        self.stored = []

    def get_user_by_mcp_session(self, session_id):  # noqa: ARG002
        return EMAIL if self._session_credentials else None

    def get_credentials_by_mcp_session(self, session_id):  # noqa: ARG002
        return self._session_credentials

    def get_credentials(self, user_email):  # noqa: ARG002
        return self._session_credentials

    def validate_and_consume_oauth_state(self, state, session_id=None):  # noqa: ARG002
        return {"session_id": None, "code_verifier": "verifier"}

    def store_session(self, **kwargs):
        self.stored.append(kwargs)


def _patch_stores(monkeypatch, tokens, session_credentials=None):
    credential_store = _CredentialStore(tokens)
    session_store = _SessionStore(session_credentials)
    monkeypatch.delenv("MCP_SINGLE_USER_MODE", raising=False)
    monkeypatch.setattr(google_auth, "get_credential_store", lambda: credential_store)
    monkeypatch.setattr(google_auth, "get_oauth21_session_store", lambda: session_store)
    monkeypatch.setattr(google_auth, "is_stateless_mode", lambda: False)
    return credential_store, session_store


# --- Loading a stored token ------------------------------------------------------


def test_stored_headers_only_token_is_used(monkeypatch):
    token = _token(HEADERS_ONLY)
    _patch_stores(monkeypatch, {EMAIL: token})

    assert get_credentials(EMAIL, [GMAIL_METADATA_SCOPE]) is token


@pytest.mark.parametrize("valid", [True, False])
def test_stored_broader_token_is_refused_without_a_refresh(monkeypatch, caplog, valid):
    _patch_stores(monkeypatch, {EMAIL: _token(BROAD, valid=valid)})

    with caplog.at_level("WARNING"):
        result = get_credentials(EMAIL, [CALENDAR_READONLY_SCOPE])

    assert result is None
    assert "Refusing the stored Google token for owner@example.com" in caplog.text
    assert "Re-authorise" in caplog.text


def test_broader_token_in_the_session_store_is_refused(monkeypatch):
    _patch_stores(monkeypatch, {}, session_credentials=_token(BROAD))

    assert get_credentials(EMAIL, [GMAIL_METADATA_SCOPE], session_id="s-1") is None


def test_broader_token_is_refused_in_single_user_mode(monkeypatch):
    _patch_stores(monkeypatch, {EMAIL: _token([GMAIL_MODIFY_SCOPE])})
    monkeypatch.setenv("MCP_SINGLE_USER_MODE", "1")

    assert get_credentials(EMAIL, [GMAIL_METADATA_SCOPE]) is None
    assert get_credentials(None, [GMAIL_METADATA_SCOPE]) is None


def test_same_token_is_used_when_gmail_is_not_headers_only(monkeypatch):
    """The refusal belongs to gmail:metadata, not to permissions mode in general."""
    token = _token(BROAD)
    _patch_stores(monkeypatch, {EMAIL: token})
    set_permissions({"gmail": "readonly", "calendar": "readonly"})

    assert get_credentials(EMAIL, [GMAIL_READONLY_SCOPE]) is token


# --- Building a client -------------------------------------------------------------


def test_build_google_service_refuses_a_broader_token(monkeypatch):
    monkeypatch.setattr(
        google_auth, "build", lambda *args, **kwargs: pytest.fail("client built")
    )

    with pytest.raises(GoogleAuthenticationError, match="Re-authorise"):
        build_google_service("calendar", "v3", _token(BROAD))


def test_build_google_service_accepts_a_headers_only_token(monkeypatch):
    monkeypatch.setattr(google_auth, "_build_authorized_http", lambda credentials: None)
    monkeypatch.setattr(google_auth, "build", lambda *args, **kwargs: "client")

    assert build_google_service("gmail", "v1", _token(HEADERS_ONLY)) == "client"


# --- Telling the user ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_tool_call_explains_the_refusal_and_offers_reauthorisation(monkeypatch):
    _patch_stores(monkeypatch, {EMAIL: _token(BROAD)})
    monkeypatch.setattr(google_auth, "get_fastmcp_session_id", lambda: None)
    monkeypatch.setattr(google_auth, "get_fastmcp_context", None)
    monkeypatch.setattr(
        "auth.oauth_callback_server.ensure_stdio_oauth_callback_available",
        lambda: (True, None),
    )

    async def fake_start_auth_flow(**kwargs):  # noqa: ARG001
        return "ACTION REQUIRED: open https://accounts.google.com/o/oauth2/auth?fake"

    monkeypatch.setattr(google_auth, "start_auth_flow", fake_start_auth_flow)

    with pytest.raises(GoogleAuthenticationError) as error:
        await get_authenticated_google_service(
            service_name="gmail",
            version="v1",
            tool_name="list_gmail_thread_headers",
            user_google_email=EMAIL,
            required_scopes=[GMAIL_METADATA_SCOPE],
        )

    message = str(error.value)
    assert message.startswith("Refusing the stored Google token for owner@example.com")
    assert GMAIL_READONLY_SCOPE in message
    assert "ACTION REQUIRED" in message


# --- Startup check -------------------------------------------------------------------


def test_find_overbroad_stored_tokens(monkeypatch):
    _patch_stores(
        monkeypatch,
        {
            "narrow@example.com": _token(HEADERS_ONLY),
            "broad@example.com": _token([GMAIL_MODIFY_SCOPE, GMAIL_READONLY_SCOPE]),
            "unreadable@example.com": None,
        },
    )

    assert find_overbroad_stored_tokens() == {
        "broad@example.com": [GMAIL_MODIFY_SCOPE, GMAIL_READONLY_SCOPE]
    }


# --- Authorisation callback -----------------------------------------------------------


def _callback_credentials(scopes, refresh_token="new-refresh-token"):
    return Credentials(
        token="access-token",
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id="client-id",
        client_secret="client-secret",
        scopes=scopes,
    )


def _patch_callback(monkeypatch, granted, tokens=None):
    credential_store, session_store = _patch_stores(monkeypatch, tokens or {})
    flow = SimpleNamespace(credentials=granted, fetch_token=lambda **kwargs: None)
    monkeypatch.setattr(google_auth, "create_oauth_flow", lambda **kwargs: flow)
    monkeypatch.setattr(
        google_auth, "get_user_info", lambda credentials: {"email": EMAIL}
    )
    monkeypatch.setattr(google_auth, "is_trust_gateway_identity", lambda: False)
    return credential_store, session_store


async def _run_callback():
    return await handle_auth_callback(
        scopes=HEADERS_ONLY,
        authorization_response="http://localhost/oauth2callback?state=abc&code=code",
        redirect_uri="http://localhost/oauth2callback",
    )


@pytest.mark.asyncio
async def test_callback_discards_a_grant_broader_than_metadata(monkeypatch):
    credential_store, session_store = _patch_callback(
        monkeypatch, _callback_credentials(BROAD)
    )

    with pytest.raises(GoogleAuthenticationError, match="beyond gmail.metadata"):
        await _run_callback()

    assert credential_store.saved == {}
    assert session_store.stored == []


@pytest.mark.asyncio
async def test_callback_stores_a_headers_only_grant(monkeypatch):
    credential_store, _ = _patch_callback(
        monkeypatch, _callback_credentials(HEADERS_ONLY)
    )

    user_email, credentials = await _run_callback()

    assert user_email == EMAIL
    assert credential_store.saved[EMAIL] is credentials
    assert credentials.scopes == HEADERS_ONLY


@pytest.mark.asyncio
async def test_callback_never_reuses_a_broader_tokens_refresh_token(monkeypatch):
    """Google omitted the refresh token; the old, broader one must not be grafted on."""
    credential_store, _ = _patch_callback(
        monkeypatch,
        _callback_credentials(HEADERS_ONLY, refresh_token=None),
        tokens={EMAIL: _token(BROAD)},
    )

    _, credentials = await _run_callback()

    assert credentials.refresh_token is None
    assert credential_store.saved[EMAIL].refresh_token is None
