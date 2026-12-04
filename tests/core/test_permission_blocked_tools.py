"""Tools a permission level withholds are hidden and fail closed when called.

Covers the three layers behind ``--permissions gmail:metadata``: removal from the
tool list, a clear refusal from ``call_tool`` for a removed tool, and a refusal in
the service decorator for a tool that is still registered.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastmcp.exceptions import ToolError

import auth.service_decorator as decorators
from auth.permissions import set_permissions
from auth.scopes import (
    GMAIL_METADATA_SCOPE,
    GMAIL_READONLY_SCOPE,
    GMAIL_SEND_SCOPE,
)
from core import tool_registry
from core.server import SecureFastMCP
from core.tool_registry import filter_server_tools, get_permission_blocked_tools

REPO_ROOT = Path(__file__).resolve().parents[2]

HEADERS_ONLY_TOOLS = {
    "list_gmail_thread_headers",
    "get_gmail_thread_headers",
    "list_threads_awaiting_reply",
}


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(tool_registry, "is_oauth21_enabled", lambda: False)
    set_permissions(None)
    get_permission_blocked_tools().clear()
    yield
    set_permissions(None)
    get_permission_blocked_tools().clear()


def _server_with(**tool_scopes: list[str]) -> SecureFastMCP:
    """Build a server with one tool per name, tagged with its required scopes."""
    server = SecureFastMCP(name="test_server")
    for name, scopes in tool_scopes.items():

        async def tool_fn() -> str:
            return "ran"

        tool_fn.__name__ = name
        tool_fn._required_google_scopes = scopes
        server.tool(name=name)(tool_fn)
    return server


async def _tool_names(server: SecureFastMCP) -> set[str]:
    return {tool.name for tool in await server.list_tools()}


@pytest.mark.asyncio
async def test_metadata_level_hides_every_tool_needing_a_broader_scope():
    server = _server_with(
        list_gmail_thread_headers=[GMAIL_METADATA_SCOPE],
        search_gmail_messages=[GMAIL_READONLY_SCOPE],
        send_gmail_message=[GMAIL_READONLY_SCOPE, GMAIL_SEND_SCOPE],
    )
    set_permissions({"gmail": "metadata"})

    assert filter_server_tools(server) == 2

    assert await _tool_names(server) == {"list_gmail_thread_headers"}
    assert get_permission_blocked_tools() == {
        "search_gmail_messages": [GMAIL_READONLY_SCOPE],
        "send_gmail_message": [GMAIL_READONLY_SCOPE, GMAIL_SEND_SCOPE],
    }


@pytest.mark.asyncio
async def test_calling_a_hidden_tool_fails_closed_with_a_clear_message():
    server = _server_with(
        list_gmail_thread_headers=[GMAIL_METADATA_SCOPE],
        send_gmail_message=[GMAIL_READONLY_SCOPE, GMAIL_SEND_SCOPE],
    )
    set_permissions({"gmail": "metadata"})
    filter_server_tools(server)

    with pytest.raises(ToolError) as error:
        await server.call_tool("send_gmail_message", {})

    message = str(error.value)
    assert "send_gmail_message" in message
    assert "gmail:metadata" in message
    assert GMAIL_SEND_SCOPE in message
    assert "headers-only" in message

    allowed = await server.call_tool("list_gmail_thread_headers", {})
    assert allowed.content[0].text == "ran"


@pytest.mark.asyncio
async def test_metadata_tools_are_hidden_at_broader_gmail_levels():
    """The metadata scope is never requested above its own level."""
    server = _server_with(
        list_gmail_thread_headers=[GMAIL_METADATA_SCOPE],
        search_gmail_messages=[GMAIL_READONLY_SCOPE],
    )
    set_permissions({"gmail": "readonly"})

    filter_server_tools(server)

    assert await _tool_names(server) == {"search_gmail_messages"}


@pytest.mark.asyncio
async def test_blocked_tool_record_is_cleared_when_permissions_are_lifted():
    server = _server_with(send_gmail_message=[GMAIL_SEND_SCOPE])
    set_permissions({"gmail": "metadata"})
    filter_server_tools(server)
    assert get_permission_blocked_tools()

    set_permissions(None)
    filter_server_tools(_server_with())

    assert get_permission_blocked_tools() == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("multiple", [False, True])
async def test_decorator_refuses_a_still_registered_tool_before_any_auth(
    monkeypatch: pytest.MonkeyPatch, multiple: bool
):
    """Holds even if removal from the tool list failed: no credential is loaded."""
    auth_context = AsyncMock(side_effect=AssertionError("auth must not start"))
    monkeypatch.setattr(decorators, "_get_auth_context", auth_context)
    monkeypatch.setattr(decorators, "_authenticate_service", auth_context)
    ran = []

    if multiple:

        @decorators.require_multiple_services(
            [
                {
                    "service_type": "gmail",
                    "scopes": "gmail_read",
                    "param_name": "service",
                }
            ]
        )
        async def get_gmail_message_content(service, user_google_email: str) -> str:
            ran.append(True)
            return "body"

    else:

        @decorators.require_google_service("gmail", "gmail_read")
        async def get_gmail_message_content(service, user_google_email: str) -> str:
            ran.append(True)
            return "body"

    set_permissions({"gmail": "metadata"})

    with pytest.raises(ToolError, match="get_gmail_message_content.*is disabled"):
        await get_gmail_message_content(user_google_email="owner@example.com")

    assert ran == []
    auth_context.assert_not_called()


_STARTUP_PROBE = """
import asyncio, json, sys
import main
from auth.scopes import get_current_scopes
from core.server import server
from core.tool_registry import get_tool_components

server.run = lambda *args, **kwargs: None
before = {}
real_filter = main.filter_server_tools

def recording_filter(target):
    before["tools"] = sorted(get_tool_components(target))
    return real_filter(target)

main.filter_server_tools = recording_filter
main.main()

async def probe():
    listed = sorted(tool.name for tool in await server.list_tools())
    refusals = {}
    for name in before["tools"]:
        if name in listed:
            continue
        try:
            await server.call_tool(name, {})
            refusals[name] = None
        except Exception as error:
            refusals[name] = f"{type(error).__name__}: {error}"
    return listed, refusals

listed, refusals = asyncio.run(probe())
print("PROBE" + json.dumps({
    "registered": before["tools"],
    "listed": listed,
    "refusals": refusals,
    "scopes": sorted(get_current_scopes()),
}))
"""


def test_server_started_with_the_headers_only_flags(tmp_path: Path):
    """Run the real startup path and inspect what a client could list and call."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("WORKSPACE_MCP_", "MCP_", "GOOGLE_", "USER_GOOGLE_"))
    }
    env.update(
        HOME=str(tmp_path),
        WORKSPACE_MCP_CREDENTIALS_DIR=str(tmp_path / "credentials"),
        MCP_ENABLE_OAUTH21="false",
        WORKSPACE_MCP_STATELESS_MODE="false",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _STARTUP_PROBE,
            "--permissions",
            "gmail:metadata",
            "calendar:readonly",
            "drive:readonly",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    probe = json.loads(result.stdout.rsplit("PROBE", 1)[1])

    assert probe["scopes"] == [
        "https://www.googleapis.com/auth/calendar.readonly",
        "https://www.googleapis.com/auth/drive.readonly",
        "https://www.googleapis.com/auth/gmail.metadata",
        "https://www.googleapis.com/auth/userinfo.email",
        "https://www.googleapis.com/auth/userinfo.profile",
        "openid",
    ]

    gmail_listed = {
        name for name in probe["listed"] if "gmail" in name or "reply" in name
    }
    assert gmail_listed == HEADERS_ONLY_TOOLS

    # Every regular Gmail tool was registered, then hidden, and refuses a call.
    for name in (
        "search_gmail_messages",
        "get_gmail_message_content",
        "get_gmail_messages_content_batch",
        "get_gmail_attachment_content",
        "get_gmail_thread_content",
        "get_gmail_threads_content_batch",
        "send_gmail_message",
        "draft_gmail_message",
        "list_gmail_labels",
        "manage_gmail_label",
        "modify_gmail_message_labels",
        "batch_modify_gmail_message_labels",
        "list_gmail_filters",
        "manage_gmail_filter",
    ):
        assert name in probe["registered"]
        assert name not in probe["listed"]
        assert probe["refusals"][name].startswith(
            f"ToolError: Tool '{name}' is disabled by this server's permission levels"
        ), probe["refusals"][name]

    # Nothing that was hidden can be called.
    assert all(probe["refusals"].values())
    # Calendar and Drive keep only read tools.
    assert {"get_events", "list_calendars", "search_drive_files"} <= set(
        probe["listed"]
    )
    assert not {"manage_event", "create_drive_file", "update_drive_file"} & set(
        probe["listed"]
    )


# --- The per-file levels: drive:file, docs:file, sheets:file ---------------------------

PER_FILE_TOOLS = {
    "open_file_picker",
    "add_allowed_file",
    "list_allowed_files",
    "remove_allowed_file",
    "read_allowed_file",
    "create_allowed_file",
    "update_allowed_file_content",
    "upload_allowed_file",
    "create_allowed_doc",
    "update_allowed_doc",
    "create_allowed_sheet",
    "read_allowed_sheet_values",
    "update_allowed_sheet_values",
}


@pytest.mark.asyncio
async def test_file_level_hides_a_drive_file_tool_that_skips_the_allowed_list():
    """drive.file is granted, but only tools that check the list may use it."""
    from auth.permissions import per_file_tool
    from auth.scopes import DRIVE_FILE_SCOPE, DRIVE_READONLY_SCOPE

    server = _server_with(
        read_allowed_file=[DRIVE_FILE_SCOPE],
        create_drive_file=[DRIVE_FILE_SCOPE],
        search_drive_files=[DRIVE_READONLY_SCOPE],
    )
    per_file_tool((await server.get_tool("read_allowed_file")).fn)
    set_permissions({"drive": "file"})

    assert filter_server_tools(server) == 2

    assert await _tool_names(server) == {"read_allowed_file"}
    assert get_permission_blocked_tools() == {
        "create_drive_file": [],
        "search_drive_files": [DRIVE_READONLY_SCOPE],
    }
    with pytest.raises(ToolError) as error:
        await server.call_tool("create_drive_file", {})
    assert "does not check the allowed-file list" in str(error.value)
    assert "list_allowed_files" in str(error.value)


@pytest.mark.asyncio
async def test_regular_drive_file_tools_stay_at_the_full_level():
    """The list check belongs to the file level, not to drive.file everywhere."""
    from auth.scopes import DRIVE_FILE_SCOPE

    server = _server_with(create_drive_file=[DRIVE_FILE_SCOPE])
    set_permissions({"drive": "full"})

    assert filter_server_tools(server) == 0
    assert await _tool_names(server) == {"create_drive_file"}


def test_server_started_with_the_per_file_flags(tmp_path: Path):
    """Run the real startup path with Kazi's command and inspect the result."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("WORKSPACE_MCP_", "MCP_", "GOOGLE_", "USER_GOOGLE_"))
    }
    env.update(
        HOME=str(tmp_path),
        WORKSPACE_MCP_CREDENTIALS_DIR=str(tmp_path / "credentials"),
        MCP_ENABLE_OAUTH21="false",
        WORKSPACE_MCP_STATELESS_MODE="false",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _STARTUP_PROBE,
            "--permissions",
            "gmail:metadata",
            "calendar:readonly",
            "drive:file",
            "docs:file",
            "sheets:file",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    probe = json.loads(result.stdout.rsplit("PROBE", 1)[1])

    # Exactly gmail.metadata, calendar.readonly, drive.file and the identity
    # scopes: no drive, drive.readonly, documents or spreadsheets scope.
    assert probe["scopes"] == [
        "https://www.googleapis.com/auth/calendar.readonly",
        "https://www.googleapis.com/auth/drive.file",
        "https://www.googleapis.com/auth/gmail.metadata",
        "https://www.googleapis.com/auth/userinfo.email",
        "https://www.googleapis.com/auth/userinfo.profile",
        "openid",
    ]

    assert PER_FILE_TOOLS <= set(probe["listed"])
    # The regular Drive, Docs and Sheets tools were never loaded.
    for name in (
        "search_drive_files",
        "get_drive_file_content",
        "create_drive_file",
        "update_drive_file",
        "get_doc_content",
        "modify_doc_text",
        "read_sheet_values",
        "modify_sheet_values",
    ):
        assert name not in probe["registered"], name
    assert all(probe["refusals"].values())
