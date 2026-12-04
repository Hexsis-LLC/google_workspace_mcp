"""
Unit tests for granular per-service permission parsing and scope resolution.

Covers parse_permissions_arg() validation (format, duplicates, unknown
service/level) and cumulative scope expansion in get_scopes_for_permission().
"""

import sys
import os

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from auth.permissions import (
    get_allowed_scopes_set,
    get_overbroad_token_scopes,
    get_permission_denied_scopes,
    get_scopes_for_permission,
    get_scopes_for_union,
    get_valid_levels,
    is_action_denied,
    is_gmail_metadata_only,
    overbroad_token_message,
    parse_permissions_arg,
    permission_denied_message,
    set_permissions,
    SERVICE_PERMISSION_LEVELS,
)
from auth.scopes import (
    CALENDAR_READONLY_SCOPE,
    GMAIL_METADATA_SCOPE,
    GMAIL_SETTINGS_BASIC_SCOPE,
    GMAIL_READONLY_SCOPE,
    GMAIL_LABELS_SCOPE,
    GMAIL_MODIFY_SCOPE,
    GMAIL_COMPOSE_SCOPE,
    GMAIL_SEND_SCOPE,
    DRIVE_READONLY_SCOPE,
    DRIVE_SCOPE,
    TASKS_READONLY_SCOPE,
    TASKS_SCOPE,
    DRIVE_FILE_SCOPE,
)


class TestParsePermissionsArg:
    """Tests for parse_permissions_arg()."""

    def test_single_valid_entry(self):
        result = parse_permissions_arg(["gmail:readonly"])
        assert result == {"gmail": "readonly"}

    def test_multiple_valid_entries(self):
        result = parse_permissions_arg(["gmail:organize", "drive:full"])
        assert result == {"gmail": "organize", "drive": "full"}

    def test_all_services_at_readonly(self):
        entries = [f"{svc}:readonly" for svc in SERVICE_PERMISSION_LEVELS]
        result = parse_permissions_arg(entries)
        assert set(result.keys()) == set(SERVICE_PERMISSION_LEVELS.keys())

    def test_missing_colon_raises(self):
        with pytest.raises(ValueError, match="Invalid permission format"):
            parse_permissions_arg(["gmail_readonly"])

    def test_duplicate_service_raises(self):
        with pytest.raises(ValueError, match="Duplicate service"):
            parse_permissions_arg(["gmail:readonly", "gmail:full"])

    def test_unknown_service_raises(self):
        with pytest.raises(ValueError, match="Unknown service"):
            parse_permissions_arg(["fakesvc:readonly"])

    def test_unknown_level_raises(self):
        with pytest.raises(ValueError, match="Unknown level"):
            parse_permissions_arg(["gmail:superadmin"])

    def test_empty_list_returns_empty(self):
        assert parse_permissions_arg([]) == {}

    def test_extra_colon_in_value(self):
        """A level containing a colon should fail as unknown level."""
        with pytest.raises(ValueError, match="Unknown level"):
            parse_permissions_arg(["gmail:read:only"])

    def test_tasks_manage_is_valid_level(self):
        """tasks:manage should be accepted by parse_permissions_arg."""
        result = parse_permissions_arg(["tasks:manage"])
        assert result == {"tasks": "manage"}


class TestGetScopesForPermission:
    """Tests for get_scopes_for_permission() cumulative scope expansion."""

    def test_gmail_readonly_returns_readonly_scope(self):
        scopes = get_scopes_for_permission("gmail", "readonly")
        assert GMAIL_READONLY_SCOPE in scopes

    def test_gmail_organize_includes_readonly(self):
        """Organize level should cumulatively include readonly scopes."""
        scopes = get_scopes_for_permission("gmail", "organize")
        assert GMAIL_READONLY_SCOPE in scopes
        assert GMAIL_LABELS_SCOPE in scopes
        assert GMAIL_MODIFY_SCOPE in scopes

    def test_gmail_drafts_includes_organize_and_readonly(self):
        scopes = get_scopes_for_permission("gmail", "drafts")
        assert GMAIL_READONLY_SCOPE in scopes
        assert GMAIL_LABELS_SCOPE in scopes
        assert GMAIL_COMPOSE_SCOPE in scopes

    def test_drive_readonly_excludes_full(self):
        scopes = get_scopes_for_permission("drive", "readonly")
        assert DRIVE_READONLY_SCOPE in scopes
        assert DRIVE_SCOPE not in scopes
        assert DRIVE_FILE_SCOPE not in scopes

    def test_drive_full_includes_readonly(self):
        scopes = get_scopes_for_permission("drive", "full")
        assert DRIVE_READONLY_SCOPE in scopes
        assert DRIVE_SCOPE in scopes

    def test_sheets_full_includes_drive_file(self):
        """Without drive.file the registry filter hides create_spreadsheet."""
        scopes = get_scopes_for_permission("sheets", "full")
        assert DRIVE_FILE_SCOPE in scopes

    def test_sheets_readonly_excludes_drive_file(self):
        scopes = get_scopes_for_permission("sheets", "readonly")
        assert DRIVE_FILE_SCOPE not in scopes

    def test_unknown_service_raises(self):
        with pytest.raises(ValueError, match="Unknown service"):
            get_scopes_for_permission("nonexistent", "readonly")

    def test_unknown_level_raises(self):
        with pytest.raises(ValueError, match="Unknown permission level"):
            get_scopes_for_permission("gmail", "nonexistent")

    def test_no_duplicate_scopes(self):
        """Cumulative expansion should deduplicate scopes."""
        for service, levels in SERVICE_PERMISSION_LEVELS.items():
            for level_name, _ in levels:
                scopes = get_scopes_for_permission(service, level_name)
                assert len(scopes) == len(set(scopes)), (
                    f"Duplicate scopes for {service}:{level_name}"
                )

    def test_tasks_manage_includes_write_scope(self):
        """Manage level should cumulatively include readonly and write scopes."""
        scopes = get_scopes_for_permission("tasks", "manage")
        assert TASKS_SCOPE in scopes
        assert TASKS_READONLY_SCOPE in scopes

    def test_tasks_full_includes_write_scope(self):
        """Full level should include write and readonly scopes from lower levels."""
        scopes = get_scopes_for_permission("tasks", "full")
        assert TASKS_SCOPE in scopes
        assert TASKS_READONLY_SCOPE in scopes


@pytest.fixture(autouse=True)
def _reset_permissions_state():
    """Ensure each test starts and ends with no active permissions."""
    set_permissions(None)
    yield
    set_permissions(None)


class TestIsActionDenied:
    """Tests for is_action_denied() and SERVICE_DENIED_ACTIONS."""

    def test_no_permissions_mode_allows_all(self):
        """Without granular permissions, no action is denied."""
        set_permissions(None)
        assert is_action_denied("tasks", "delete") is False

    def test_tasks_full_allows_delete(self):
        """Full level should not deny delete."""
        set_permissions({"tasks": "full"})
        assert is_action_denied("tasks", "delete") is False

    def test_tasks_manage_denies_delete(self):
        """Manage level should deny delete."""
        set_permissions({"tasks": "manage"})
        assert is_action_denied("tasks", "delete") is True

    def test_tasks_manage_allows_create(self):
        """Manage level should allow create."""
        set_permissions({"tasks": "manage"})
        assert is_action_denied("tasks", "create") is False

    def test_tasks_manage_allows_update(self):
        """Manage level should allow update."""
        set_permissions({"tasks": "manage"})
        assert is_action_denied("tasks", "update") is False

    def test_tasks_manage_allows_move(self):
        """Manage level should allow move."""
        set_permissions({"tasks": "manage"})
        assert is_action_denied("tasks", "move") is False

    def test_tasks_manage_denies_clear_completed(self):
        """Manage level should deny clear_completed."""
        set_permissions({"tasks": "manage"})
        assert is_action_denied("tasks", "clear_completed") is True

    def test_tasks_full_allows_clear_completed(self):
        """Full level should not deny clear_completed."""
        set_permissions({"tasks": "full"})
        assert is_action_denied("tasks", "clear_completed") is False

    def test_service_not_in_permissions_allows_all(self):
        """A service not listed in permissions should allow all actions."""
        set_permissions({"gmail": "readonly"})
        assert is_action_denied("tasks", "delete") is False

    def test_service_without_denied_actions_allows_all(self):
        """A service with no SERVICE_DENIED_ACTIONS entry should allow all actions."""
        set_permissions({"gmail": "readonly"})
        assert is_action_denied("gmail", "delete") is False


class TestParsePermissionsArgUnion:
    """Tests for parse_permissions_arg() non-cumulative union syntax (level+level)."""

    def test_simple_union(self):
        result = parse_permissions_arg(["gmail:readonly+send"])
        assert result == {"gmail": "readonly+send"}

    def test_union_and_cumulative_mixed_across_services(self):
        """Different services can use different modes in the same invocation."""
        result = parse_permissions_arg(["gmail:readonly+send", "drive:full"])
        assert result == {"gmail": "readonly+send", "drive": "full"}

    def test_union_empty_component_raises(self):
        with pytest.raises(ValueError, match="Invalid union spec"):
            parse_permissions_arg(["gmail:readonly+"])

    def test_union_unknown_level_raises(self):
        with pytest.raises(ValueError, match="Unknown level 'superadmin'"):
            parse_permissions_arg(["gmail:readonly+superadmin"])


class TestGetScopesForUnion:
    """Tests for get_scopes_for_union() non-cumulative scope assembly."""

    def test_readonly_plus_send_yields_exact_two_scopes(self):
        """The canonical issue-#808 case: gmail:readonly+send -> {readonly, send}."""
        scopes = get_scopes_for_union("gmail", frozenset({"readonly", "send"}))
        assert set(scopes) == {GMAIL_READONLY_SCOPE, GMAIL_SEND_SCOPE}

    def test_send_alone_excludes_readonly(self):
        """send level on its own contributes no readonly scope."""
        scopes = get_scopes_for_union("gmail", frozenset({"send"}))
        assert GMAIL_SEND_SCOPE in scopes
        assert GMAIL_READONLY_SCOPE not in scopes

    def test_empty_union_raises(self):
        with pytest.raises(ValueError, match="Empty level set"):
            get_scopes_for_union("gmail", frozenset())

    def test_unknown_level_raises(self):
        with pytest.raises(ValueError, match="Unknown permission level"):
            get_scopes_for_union("gmail", frozenset({"readonly", "bogus"}))


class TestUnionModeIntegration:
    """End-to-end: parse, set, then resolve scopes via get_all_permission_scopes."""

    def test_gmail_read_send_grants_exactly_two_scopes(self):
        """Issue #808 acceptance: read+send must produce the exact downstream scope set."""
        perms = parse_permissions_arg(["gmail:readonly+send"])
        set_permissions(perms)
        assert get_allowed_scopes_set() == {GMAIL_READONLY_SCOPE, GMAIL_SEND_SCOPE}

    def test_mixed_union_and_cumulative_services_combine(self):
        perms = parse_permissions_arg(["gmail:readonly+send", "drive:readonly"])
        set_permissions(perms)
        allowed = get_allowed_scopes_set()
        assert GMAIL_READONLY_SCOPE in allowed
        assert GMAIL_SEND_SCOPE in allowed
        assert DRIVE_READONLY_SCOPE in allowed
        assert GMAIL_LABELS_SCOPE not in allowed
        assert DRIVE_SCOPE not in allowed


class TestIsActionDeniedUnion:
    """Tests for is_action_denied() under union-mode permissions."""

    def test_union_topped_by_denying_level_denies(self):
        """tasks:readonly+manage should still deny delete (manage's exclusion)."""
        set_permissions(parse_permissions_arg(["tasks:readonly+manage"]))
        assert is_action_denied("tasks", "delete") is True
        assert is_action_denied("tasks", "clear_completed") is True

    def test_union_without_denying_level_allows(self):
        """A union topped by a non-denying level should not deny."""
        set_permissions(parse_permissions_arg(["tasks:readonly+full"]))
        assert is_action_denied("tasks", "delete") is False

    def test_union_including_full_matches_cumulative_full(self):
        """tasks:manage+full grants tasks:full's scopes, so it must allow delete too."""
        set_permissions(parse_permissions_arg(["tasks:manage+full"]))
        assert get_allowed_scopes_set() == {TASKS_SCOPE}
        assert is_action_denied("tasks", "delete") is False
        assert is_action_denied("tasks", "clear_completed") is False


class TestGmailMetadataLevel:
    """gmail:metadata is a standalone level below readonly: headers only."""

    def test_metadata_is_the_lowest_gmail_level(self):
        assert get_valid_levels("gmail") == [
            "metadata",
            "readonly",
            "organize",
            "drafts",
            "send",
            "full",
        ]

    def test_metadata_maps_to_the_metadata_scope_only(self):
        assert get_scopes_for_permission("gmail", "metadata") == [GMAIL_METADATA_SCOPE]

    @pytest.mark.parametrize(
        "level", ["readonly", "organize", "drafts", "send", "full"]
    )
    def test_higher_levels_do_not_inherit_the_metadata_scope(self, level):
        """The scope restricts rather than adds, so it must never ride along."""
        assert GMAIL_METADATA_SCOPE not in get_scopes_for_permission("gmail", level)

    def test_readonly_scopes_are_unchanged_by_the_new_level(self):
        assert get_scopes_for_permission("gmail", "readonly") == [GMAIL_READONLY_SCOPE]

    def test_parse_accepts_metadata(self):
        assert parse_permissions_arg(["gmail:metadata"]) == {"gmail": "metadata"}

    @pytest.mark.parametrize(
        "spec",
        ["gmail:metadata+readonly", "gmail:send+metadata", "gmail:metadata+full"],
    )
    def test_metadata_cannot_be_joined_with_other_levels(self, spec):
        with pytest.raises(ValueError, match="cannot be combined"):
            parse_permissions_arg([spec])

    def test_union_helper_rejects_metadata_with_other_levels(self):
        with pytest.raises(ValueError, match="cannot be combined"):
            get_scopes_for_union("gmail", ["metadata", "readonly"])

    def test_combined_flags_allow_exactly_three_service_scopes(self):
        set_permissions(
            parse_permissions_arg(
                ["gmail:metadata", "calendar:readonly", "drive:readonly"]
            )
        )
        assert get_allowed_scopes_set() == {
            GMAIL_METADATA_SCOPE,
            CALENDAR_READONLY_SCOPE,
            DRIVE_READONLY_SCOPE,
        }

    def test_is_gmail_metadata_only(self):
        assert is_gmail_metadata_only() is False
        set_permissions({"gmail": "readonly"})
        assert is_gmail_metadata_only() is False
        set_permissions({"drive": "readonly"})
        assert is_gmail_metadata_only() is False
        set_permissions({"gmail": "metadata"})
        assert is_gmail_metadata_only() is True


class TestPermissionDeniedScopes:
    """get_permission_denied_scopes() names what the active levels withhold."""

    def test_nothing_is_denied_outside_permissions_mode(self):
        assert get_permission_denied_scopes([GMAIL_SEND_SCOPE]) == []

    def test_metadata_level_denies_every_other_gmail_scope(self):
        set_permissions({"gmail": "metadata"})
        assert get_permission_denied_scopes([GMAIL_METADATA_SCOPE]) == []
        for scope in (
            GMAIL_READONLY_SCOPE,
            GMAIL_SEND_SCOPE,
            GMAIL_COMPOSE_SCOPE,
            GMAIL_MODIFY_SCOPE,
            GMAIL_LABELS_SCOPE,
            GMAIL_SETTINGS_BASIC_SCOPE,
        ):
            assert get_permission_denied_scopes([scope]) == [scope]

    def test_no_hierarchy_expansion(self):
        """organize holds gmail.modify, but that must not unlock gmail.send."""
        set_permissions({"gmail": "organize"})
        assert get_permission_denied_scopes(
            [GMAIL_READONLY_SCOPE, GMAIL_SEND_SCOPE]
        ) == [GMAIL_SEND_SCOPE]

    def test_message_names_the_tool_the_levels_and_the_alternative(self):
        set_permissions({"gmail": "metadata", "drive": "readonly"})
        message = permission_denied_message("send_gmail_message", [GMAIL_SEND_SCOPE])
        assert "send_gmail_message" in message
        assert "drive:readonly gmail:metadata" in message
        assert GMAIL_SEND_SCOPE in message
        assert "headers-only" in message
        assert "list_threads_awaiting_reply" in message

    def test_message_omits_the_gmail_hint_at_other_levels(self):
        set_permissions({"gmail": "readonly"})
        message = permission_denied_message("send_gmail_message", [GMAIL_SEND_SCOPE])
        assert "headers-only" not in message


class TestOverbroadTokenScopes:
    """Under gmail:metadata a token may carry no other Gmail scope."""

    def test_no_check_outside_the_metadata_level(self):
        assert get_overbroad_token_scopes([GMAIL_READONLY_SCOPE]) == []
        set_permissions({"gmail": "readonly"})
        assert get_overbroad_token_scopes([GMAIL_MODIFY_SCOPE]) == []

    def test_metadata_only_token_is_accepted(self):
        set_permissions({"gmail": "metadata", "drive": "readonly"})
        assert (
            get_overbroad_token_scopes(
                [GMAIL_METADATA_SCOPE, DRIVE_READONLY_SCOPE, "openid"]
            )
            == []
        )
        assert get_overbroad_token_scopes(None) == []

    @pytest.mark.parametrize(
        "scope",
        [
            GMAIL_READONLY_SCOPE,
            GMAIL_MODIFY_SCOPE,
            GMAIL_SEND_SCOPE,
            GMAIL_COMPOSE_SCOPE,
            GMAIL_LABELS_SCOPE,
            GMAIL_SETTINGS_BASIC_SCOPE,
            "https://www.googleapis.com/auth/gmail.insert",
            "https://www.googleapis.com/auth/gmail.settings.sharing",
            "https://mail.google.com/",
            "https://mail.google.com",
        ],
    )
    def test_any_other_gmail_scope_is_overbroad(self, scope):
        set_permissions({"gmail": "metadata"})
        assert get_overbroad_token_scopes([GMAIL_METADATA_SCOPE, scope]) == [scope]

    def test_broader_scopes_of_other_services_are_not_this_checks_concern(self):
        set_permissions({"gmail": "metadata"})
        assert get_overbroad_token_scopes([GMAIL_METADATA_SCOPE, DRIVE_SCOPE]) == []

    def test_message_tells_the_user_to_reauthorise(self):
        message = overbroad_token_message("owner@example.com", [GMAIL_READONLY_SCOPE])
        assert "owner@example.com" in message
        assert GMAIL_READONLY_SCOPE in message
        assert "Re-authorise" in message


class TestFileLevels:
    """drive:file, docs:file and sheets:file request drive.file and nothing broader."""

    FILE_SERVICES = ["drive", "docs", "sheets"]

    @pytest.fixture(autouse=True)
    def _reset(self):
        set_permissions(None)
        yield
        set_permissions(None)

    @pytest.mark.parametrize("service", FILE_SERVICES)
    def test_file_is_the_lowest_level(self, service):
        assert get_valid_levels(service) == ["file", "readonly", "full"]

    @pytest.mark.parametrize("service", FILE_SERVICES)
    def test_file_maps_to_drive_file_only(self, service):
        assert get_scopes_for_permission(service, "file") == [DRIVE_FILE_SCOPE]

    @pytest.mark.parametrize("service", FILE_SERVICES)
    def test_readonly_does_not_inherit_drive_file(self, service):
        assert DRIVE_FILE_SCOPE not in get_scopes_for_permission(service, "readonly")

    def test_existing_drive_levels_are_unchanged(self):
        assert get_scopes_for_permission("drive", "readonly") == [DRIVE_READONLY_SCOPE]
        assert set(get_scopes_for_permission("drive", "full")) == {
            DRIVE_READONLY_SCOPE,
            DRIVE_SCOPE,
            DRIVE_FILE_SCOPE,
        }

    def test_the_documented_command_requests_exactly_the_per_file_scopes(self):
        set_permissions(
            parse_permissions_arg(
                [
                    "gmail:metadata",
                    "calendar:readonly",
                    "drive:file",
                    "docs:file",
                    "sheets:file",
                ]
            )
        )

        assert get_allowed_scopes_set() == {
            GMAIL_METADATA_SCOPE,
            CALENDAR_READONLY_SCOPE,
            DRIVE_FILE_SCOPE,
        }

    @pytest.mark.parametrize(
        "entry", ["drive:file+readonly", "docs:file+full", "sheets:readonly+file"]
    )
    def test_file_cannot_be_joined_with_another_level(self, entry):
        with pytest.raises(ValueError, match="standalone level"):
            parse_permissions_arg([entry])

    @pytest.mark.parametrize("service", ["docs", "sheets"])
    def test_docs_and_sheets_file_levels_need_drive_file(self, service):
        with pytest.raises(ValueError, match="needs 'drive:file'"):
            parse_permissions_arg([f"{service}:file"])
        with pytest.raises(ValueError, match="needs 'drive:file'"):
            parse_permissions_arg([f"{service}:file", "drive:readonly"])

    @pytest.mark.parametrize(
        "other",
        [
            "docs:readonly",
            "docs:full",
            "sheets:readonly",
            "sheets:full",
            "appscript:readonly",
        ],
    )
    def test_file_level_rejects_a_level_that_reaches_unpicked_files(self, other):
        with pytest.raises(ValueError, match="cannot be combined with 'drive:file'"):
            parse_permissions_arg(["drive:file", other])

    def test_file_level_combines_with_services_that_do_not_touch_drive(self):
        parsed = parse_permissions_arg(
            ["drive:file", "gmail:readonly", "calendar:full", "tasks:manage"]
        )

        assert parsed["drive"] == "file"

    def test_broader_levels_are_not_validated_as_file_levels(self):
        assert parse_permissions_arg(["drive:readonly", "sheets:full"])

    @pytest.mark.parametrize(
        "scope",
        [
            DRIVE_SCOPE,
            DRIVE_READONLY_SCOPE,
            "https://www.googleapis.com/auth/drive.metadata.readonly",
            "https://www.googleapis.com/auth/documents",
            "https://www.googleapis.com/auth/documents.readonly",
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/spreadsheets.readonly",
        ],
    )
    def test_a_token_with_a_broader_file_scope_is_overbroad(self, scope):
        set_permissions({"drive": "file"})

        assert get_overbroad_token_scopes([DRIVE_FILE_SCOPE, scope, "openid"]) == [
            scope
        ]

    def test_a_per_file_token_is_not_overbroad(self):
        set_permissions({"drive": "file", "calendar": "readonly"})

        assert (
            get_overbroad_token_scopes(
                [DRIVE_FILE_SCOPE, CALENDAR_READONLY_SCOPE, "openid"]
            )
            == []
        )

    def test_the_same_token_is_fine_at_other_drive_levels(self):
        set_permissions({"drive": "readonly"})

        assert get_overbroad_token_scopes([DRIVE_READONLY_SCOPE, DRIVE_SCOPE]) == []

    def test_gmail_and_file_limits_are_checked_together(self):
        set_permissions({"gmail": "metadata", "drive": "file"})

        overbroad = get_overbroad_token_scopes(
            [GMAIL_READONLY_SCOPE, DRIVE_READONLY_SCOPE, DRIVE_FILE_SCOPE]
        )

        assert overbroad == [DRIVE_READONLY_SCOPE, GMAIL_READONLY_SCOPE]
        message = overbroad_token_message("owner@example.com", overbroad)
        assert "gmail:metadata (headers only)" in message
        assert "drive:file (picked files only)" in message
        assert "Re-authorise" in message

    def test_refusal_message_names_the_file_level(self):
        message = overbroad_token_message("owner@example.com", [DRIVE_READONLY_SCOPE])

        assert message.startswith(
            "Refusing the stored Google token for owner@example.com"
        )
        assert "drive:file (picked files only)" in message
        assert "gmail:metadata" not in message
        assert "limited to drive.file" in message

    def test_hidden_tool_message_points_at_the_allowed_list(self):
        set_permissions({"drive": "file"})

        message = permission_denied_message(
            "search_drive_files", [DRIVE_READONLY_SCOPE]
        )

        assert "drive:file" in message
        assert "list_allowed_files" in message and "open_file_picker" in message
