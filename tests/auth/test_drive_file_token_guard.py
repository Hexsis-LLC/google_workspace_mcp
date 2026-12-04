"""At drive:file a token with a broader Drive, Docs or Sheets scope is never used.

Mirrors test_gmail_metadata_token_guard for the per-file levels: the same guard
runs on load, at client build, in the sign-in callback and at startup.
"""

from types import SimpleNamespace

import pytest
from google.oauth2.credentials import Credentials

import auth.google_auth as google_auth
from auth.google_auth import (
    GoogleAuthenticationError,
    build_google_service,
    find_overbroad_stored_tokens,
    get_credentials,
    handle_auth_callback,
)
from auth.permissions import set_permissions
from auth.scopes import (
    CALENDAR_READONLY_SCOPE,
    DOCS_WRITE_SCOPE,
    DRIVE_FILE_SCOPE,
    DRIVE_READONLY_SCOPE,
    DRIVE_SCOPE,
    GMAIL_METADATA_SCOPE,
    SHEETS_READONLY_SCOPE,
)

EMAIL = "owner@example.com"
PER_FILE = [GMAIL_METADATA_SCOPE, CALENDAR_READONLY_SCOPE, DRIVE_FILE_SCOPE, "openid"]
# What the owner's token looked like while the server ran with drive:readonly.
BROAD = [GMAIL_METADATA_SCOPE, CALENDAR_READONLY_SCOPE, DRIVE_READONLY_SCOPE, "openid"]


@pytest.fixture(autouse=True)
def _permissions():
    set_permissions(
        {
            "gmail": "metadata",
            "calendar": "readonly",
            "drive": "file",
            "docs": "file",
            "sheets": "file",
        }
    )
    yield
    set_permissions(None)


class _Token(SimpleNamespace):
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
    def __init__(self):
        self.stored = []

    def get_user_by_mcp_session(self, session_id):  # noqa: ARG002
        return None

    def get_credentials_by_mcp_session(self, session_id):  # noqa: ARG002
        return None

    def get_credentials(self, user_email):  # noqa: ARG002
        return None

    def validate_and_consume_oauth_state(self, state, session_id=None):  # noqa: ARG002
        return {"session_id": None, "code_verifier": "verifier"}

    def store_session(self, **kwargs):
        self.stored.append(kwargs)


def _patch_stores(monkeypatch, tokens):
    credential_store = _CredentialStore(tokens)
    session_store = _SessionStore()
    monkeypatch.delenv("MCP_SINGLE_USER_MODE", raising=False)
    monkeypatch.setattr(google_auth, "get_credential_store", lambda: credential_store)
    monkeypatch.setattr(google_auth, "get_oauth21_session_store", lambda: session_store)
    monkeypatch.setattr(google_auth, "is_stateless_mode", lambda: False)
    return credential_store, session_store


def test_stored_per_file_token_is_used(monkeypatch):
    token = _token(PER_FILE)
    _patch_stores(monkeypatch, {EMAIL: token})

    assert get_credentials(EMAIL, [DRIVE_FILE_SCOPE]) is token


@pytest.mark.parametrize(
    "extra",
    [DRIVE_READONLY_SCOPE, DRIVE_SCOPE, DOCS_WRITE_SCOPE, SHEETS_READONLY_SCOPE],
)
@pytest.mark.parametrize("valid", [True, False])
def test_stored_broader_token_is_refused_without_a_refresh(
    monkeypatch, caplog, extra, valid
):
    _patch_stores(monkeypatch, {EMAIL: _token([*PER_FILE, extra], valid=valid)})

    with caplog.at_level("WARNING"):
        result = get_credentials(EMAIL, [DRIVE_FILE_SCOPE])

    assert result is None
    assert "Refusing the stored Google token for owner@example.com" in caplog.text
    assert "drive:file (picked files only)" in caplog.text
    assert extra in caplog.text


def test_broader_token_is_refused_for_every_service(monkeypatch):
    """One token serves Gmail and Calendar too, so it is refused there as well."""
    _patch_stores(monkeypatch, {EMAIL: _token(BROAD)})

    assert get_credentials(EMAIL, [CALENDAR_READONLY_SCOPE]) is None


def test_same_token_is_used_at_the_readonly_level(monkeypatch):
    token = _token(BROAD)
    _patch_stores(monkeypatch, {EMAIL: token})
    set_permissions({"gmail": "metadata", "calendar": "readonly", "drive": "readonly"})

    assert get_credentials(EMAIL, [DRIVE_READONLY_SCOPE]) is token


def test_build_google_service_refuses_a_broader_token(monkeypatch):
    monkeypatch.setattr(
        google_auth, "build", lambda *args, **kwargs: pytest.fail("client built")
    )

    with pytest.raises(GoogleAuthenticationError, match="limited to drive.file"):
        build_google_service("drive", "v3", _token(BROAD))


def test_build_google_service_accepts_a_per_file_token(monkeypatch):
    monkeypatch.setattr(google_auth, "_build_authorized_http", lambda credentials: None)
    monkeypatch.setattr(google_auth, "build", lambda *args, **kwargs: "client")

    assert build_google_service("drive", "v3", _token(PER_FILE)) == "client"


def test_find_overbroad_stored_tokens(monkeypatch):
    _patch_stores(
        monkeypatch,
        {
            "narrow@example.com": _token(PER_FILE),
            "broad@example.com": _token(BROAD),
        },
    )

    assert find_overbroad_stored_tokens() == {
        "broad@example.com": [DRIVE_READONLY_SCOPE]
    }


def _patch_callback(monkeypatch, scopes):
    credential_store, session_store = _patch_stores(monkeypatch, {})
    granted = Credentials(
        token="access-token",
        refresh_token="new-refresh-token",
        token_uri="https://oauth2.googleapis.com/token",
        client_id="client-id",
        client_secret="client-secret",
        scopes=scopes,
    )
    flow = SimpleNamespace(credentials=granted, fetch_token=lambda **kwargs: None)
    monkeypatch.setattr(google_auth, "create_oauth_flow", lambda **kwargs: flow)
    monkeypatch.setattr(
        google_auth, "get_user_info", lambda credentials: {"email": EMAIL}
    )
    monkeypatch.setattr(google_auth, "is_trust_gateway_identity", lambda: False)
    return credential_store, session_store


async def _run_callback():
    return await handle_auth_callback(
        scopes=PER_FILE,
        authorization_response="http://localhost/oauth2callback?state=abc&code=code",
        redirect_uri="http://localhost/oauth2callback",
    )


@pytest.mark.asyncio
async def test_callback_discards_a_grant_broader_than_drive_file(monkeypatch):
    credential_store, session_store = _patch_callback(monkeypatch, BROAD)

    with pytest.raises(GoogleAuthenticationError, match="beyond drive.file"):
        await _run_callback()

    assert credential_store.saved == {}
    assert session_store.stored == []


@pytest.mark.asyncio
async def test_callback_stores_a_per_file_grant(monkeypatch):
    credential_store, _ = _patch_callback(monkeypatch, PER_FILE)

    user_email, credentials = await _run_callback()

    assert user_email == EMAIL
    assert credential_store.saved[EMAIL] is credentials
    assert credentials.scopes == PER_FILE
