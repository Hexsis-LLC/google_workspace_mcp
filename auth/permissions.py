"""
Granular per-service permission levels.

Each service has named permission levels (cumulative), mapping to a list of
OAuth scopes. The levels for a service are ordered from least to most
permissive — requesting level N implicitly includes all scopes from levels < N.

Usage:
    --permissions gmail:organize drive:readonly

Gmail levels: metadata, readonly, organize, drafts, send, full
Tasks levels: readonly, manage, full
Other services: readonly, full (extensible by adding entries to SERVICE_PERMISSION_LEVELS)

Joining levels with ``+`` (``gmail:readonly+send``) grants only the scopes each
named level adds, without the levels in between.

``gmail:metadata`` is a standalone level (see STANDALONE_LEVELS): it requests
only the gmail.metadata scope, the levels above it do not inherit that scope, and
it cannot be joined with ``+``.
"""

import logging
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

from auth.scopes import (
    GMAIL_METADATA_SCOPE,
    GMAIL_READONLY_SCOPE,
    GMAIL_LABELS_SCOPE,
    GMAIL_MODIFY_SCOPE,
    GMAIL_COMPOSE_SCOPE,
    GMAIL_SEND_SCOPE,
    GMAIL_SETTINGS_BASIC_SCOPE,
    DRIVE_READONLY_SCOPE,
    DRIVE_FILE_SCOPE,
    DRIVE_SCOPE,
    CALENDAR_READONLY_SCOPE,
    CALENDAR_EVENTS_SCOPE,
    CALENDAR_SCOPE,
    DOCS_READONLY_SCOPE,
    DOCS_WRITE_SCOPE,
    SHEETS_READONLY_SCOPE,
    SHEETS_WRITE_SCOPE,
    CHAT_READONLY_SCOPE,
    CHAT_WRITE_SCOPE,
    CHAT_SPACES_SCOPE,
    CHAT_SPACES_READONLY_SCOPE,
    CHAT_MEMBERSHIPS_READONLY_SCOPE,
    FORMS_BODY_SCOPE,
    FORMS_BODY_READONLY_SCOPE,
    FORMS_RESPONSES_READONLY_SCOPE,
    SLIDES_SCOPE,
    SLIDES_READONLY_SCOPE,
    TASKS_SCOPE,
    TASKS_READONLY_SCOPE,
    CONTACTS_SCOPE,
    CONTACTS_READONLY_SCOPE,
    CONTACTS_OTHER_READONLY_SCOPE,
    CUSTOM_SEARCH_SCOPE,
    SCRIPT_PROJECTS_SCOPE,
    SCRIPT_PROJECTS_READONLY_SCOPE,
    SCRIPT_DEPLOYMENTS_SCOPE,
    SCRIPT_DEPLOYMENTS_READONLY_SCOPE,
    SCRIPT_PROCESSES_READONLY_SCOPE,
    SCRIPT_METRICS_SCOPE,
    SCRIPT_EXTERNAL_REQUEST_SCOPE,
    SCRIPT_SCRIPTAPP_SCOPE,
    gmail_scopes_beyond_metadata,
)

logger = logging.getLogger(__name__)

# Ordered permission levels per service.
# Each entry is (level_name, [additional_scopes_at_this_level]).
# Scopes are CUMULATIVE: level N includes all scopes from levels 0..N.
SERVICE_PERMISSION_LEVELS: Dict[str, List[Tuple[str, List[str]]]] = {
    "gmail": [
        ("metadata", [GMAIL_METADATA_SCOPE]),
        ("readonly", [GMAIL_READONLY_SCOPE]),
        ("organize", [GMAIL_LABELS_SCOPE, GMAIL_MODIFY_SCOPE]),
        ("drafts", [GMAIL_COMPOSE_SCOPE]),
        ("send", [GMAIL_SEND_SCOPE]),
        ("full", [GMAIL_SETTINGS_BASIC_SCOPE]),
    ],
    "drive": [
        ("readonly", [DRIVE_READONLY_SCOPE]),
        ("full", [DRIVE_SCOPE, DRIVE_FILE_SCOPE]),
    ],
    "calendar": [
        ("readonly", [CALENDAR_READONLY_SCOPE]),
        ("full", [CALENDAR_SCOPE, CALENDAR_EVENTS_SCOPE]),
    ],
    "docs": [
        ("readonly", [DOCS_READONLY_SCOPE, DRIVE_READONLY_SCOPE]),
        ("full", [DOCS_WRITE_SCOPE, DRIVE_READONLY_SCOPE, DRIVE_FILE_SCOPE]),
    ],
    "sheets": [
        ("readonly", [SHEETS_READONLY_SCOPE, DRIVE_READONLY_SCOPE]),
        ("full", [SHEETS_WRITE_SCOPE, DRIVE_READONLY_SCOPE, DRIVE_FILE_SCOPE]),
    ],
    "chat": [
        (
            "readonly",
            [
                CHAT_READONLY_SCOPE,
                CHAT_SPACES_READONLY_SCOPE,
                CHAT_MEMBERSHIPS_READONLY_SCOPE,
                CONTACTS_READONLY_SCOPE,
            ],
        ),
        ("full", [CHAT_WRITE_SCOPE, CHAT_SPACES_SCOPE]),
    ],
    "forms": [
        ("readonly", [FORMS_BODY_READONLY_SCOPE, FORMS_RESPONSES_READONLY_SCOPE]),
        ("full", [FORMS_BODY_SCOPE, FORMS_RESPONSES_READONLY_SCOPE]),
    ],
    "slides": [
        ("readonly", [SLIDES_READONLY_SCOPE]),
        ("full", [SLIDES_SCOPE]),
    ],
    "tasks": [
        ("readonly", [TASKS_READONLY_SCOPE]),
        ("manage", [TASKS_SCOPE]),
        ("full", []),
    ],
    "contacts": [
        ("readonly", [CONTACTS_READONLY_SCOPE, CONTACTS_OTHER_READONLY_SCOPE]),
        ("full", [CONTACTS_SCOPE]),
    ],
    "search": [
        ("readonly", [CUSTOM_SEARCH_SCOPE]),
        ("full", [CUSTOM_SEARCH_SCOPE]),
    ],
    "appscript": [
        (
            "readonly",
            [
                SCRIPT_PROJECTS_READONLY_SCOPE,
                SCRIPT_DEPLOYMENTS_READONLY_SCOPE,
                SCRIPT_PROCESSES_READONLY_SCOPE,
                SCRIPT_METRICS_SCOPE,
                DRIVE_READONLY_SCOPE,
            ],
        ),
        (
            "full",
            [
                SCRIPT_PROJECTS_SCOPE,
                SCRIPT_DEPLOYMENTS_SCOPE,
                SCRIPT_PROCESSES_READONLY_SCOPE,
                SCRIPT_METRICS_SCOPE,
                SCRIPT_EXTERNAL_REQUEST_SCOPE,
                SCRIPT_SCRIPTAPP_SCOPE,
                DRIVE_SCOPE,
            ],
        ),
    ],
}

# Levels that stand apart from the cumulative ladder: their scopes are requested
# only when the level itself is named, never inherited by the levels above, and
# they cannot be joined with ``+``. gmail.metadata restricts rather than adds, so
# a token must hold it alone for Google to enforce "headers only".
STANDALONE_LEVELS: Dict[str, FrozenSet[str]] = {
    "gmail": frozenset({"metadata"}),
}

# Actions denied at specific permission levels.
# Maps service -> level -> frozenset of denied action names.
# Levels not listed here (or services without entries) deny nothing.
SERVICE_DENIED_ACTIONS: Dict[str, Dict[str, FrozenSet[str]]] = {
    "tasks": {
        "manage": frozenset({"delete", "clear_completed"}),
    },
}


def is_action_denied(service: str, action: str) -> bool:
    """Check whether *action* is denied for *service* under current permissions.

    Returns ``False`` when granular permissions mode is not active, when the
    service has no permission entry, or when the configured level does not
    deny the action. A ``+`` union uses the denials of its highest level.
    """
    if _PERMISSIONS is None:
        return False
    level = _PERMISSIONS.get(service)
    if level is None:
        return False
    if "+" in level:
        level = max(level.split("+"), key=get_valid_levels(service).index)
    denied = SERVICE_DENIED_ACTIONS.get(service, {}).get(level, frozenset())
    return action in denied


# Module-level state: parsed --permissions config
# Dict mapping service_name -> level_name, e.g. {"gmail": "organize"}
_PERMISSIONS: Optional[Dict[str, str]] = None


def set_permissions(permissions: Optional[Dict[str, str]]) -> None:
    """Set granular permissions from parsed --permissions argument."""
    global _PERMISSIONS
    _PERMISSIONS = permissions
    if permissions is not None:
        # Debug level: the startup screen lists the per-service levels.
        logger.debug("Granular permissions set: %s", permissions)


def get_permissions() -> Optional[Dict[str, str]]:
    """Return current permissions dict, or None if not using granular mode."""
    return _PERMISSIONS


def is_permissions_mode() -> bool:
    """Check if granular permissions mode is active."""
    return _PERMISSIONS is not None


def get_scopes_for_permission(service: str, level: str) -> List[str]:
    """
    Get scopes for a service at a given permission level.

    Returns all scopes up to and including the named level, or only the named
    levels' own scopes for a ``+`` union.
    Raises ValueError if service or level is unknown.
    """
    if "+" in level:
        return get_scopes_for_union(service, level.split("+"))

    levels = SERVICE_PERMISSION_LEVELS.get(service)
    if levels is None:
        raise ValueError(f"Unknown service: '{service}'")

    standalone = STANDALONE_LEVELS.get(service, frozenset())
    cumulative: List[str] = []
    found = False
    for level_name, level_scopes in levels:
        if level_name == level or level_name not in standalone:
            cumulative.extend(level_scopes)
        if level_name == level:
            found = True
            break

    if not found:
        valid = [name for name, _ in levels]
        raise ValueError(
            f"Unknown permission level '{level}' for service '{service}'. "
            f"Valid levels: {valid}"
        )

    return sorted(set(cumulative))


def get_scopes_for_union(service: str, levels: Iterable[str]) -> List[str]:
    """Get only the scopes each named level adds. Raises ValueError if any is unknown."""
    service_levels = SERVICE_PERMISSION_LEVELS.get(service)
    if service_levels is None:
        raise ValueError(f"Unknown service: '{service}'")
    requested = set(levels)
    if not requested:
        raise ValueError(f"Empty level set for service '{service}'")

    additive_scopes = dict(service_levels)
    unknown = sorted(requested.difference(additive_scopes))
    if unknown:
        raise ValueError(
            f"Unknown permission level '{unknown[0]}' for service '{service}'. "
            f"Valid levels: {list(additive_scopes)}"
        )

    standalone = sorted(requested & STANDALONE_LEVELS.get(service, frozenset()))
    if standalone and len(requested) > 1:
        raise ValueError(_standalone_union_error(service, standalone[0]))

    return sorted({scope for level in requested for scope in additive_scopes[level]})


def _standalone_union_error(service: str, level: str) -> str:
    return (
        f"Level '{level}' for service '{service}' cannot be combined with other "
        f"levels using '+': it is a standalone level that must be granted alone."
    )


def get_all_permission_scopes() -> List[str]:
    """
    Get the combined scopes for all services at their configured permission levels.

    Only meaningful when is_permissions_mode() is True.
    """
    if _PERMISSIONS is None:
        return []

    all_scopes: set[str] = set()
    for service, level in _PERMISSIONS.items():
        all_scopes.update(get_scopes_for_permission(service, level))
    return list(all_scopes)


def get_allowed_scopes_set() -> Optional[set[str]]:
    """
    Get the set of allowed scopes under permissions mode (for tool filtering).

    Returns None if permissions mode is not active.
    """
    if _PERMISSIONS is None:
        return None
    return set(get_all_permission_scopes())


def get_permission_denied_scopes(required_scopes: Iterable[str]) -> List[str]:
    """Return the scopes in *required_scopes* the active permission levels withhold.

    Empty outside permissions mode. No scope hierarchy is applied, matching the
    tool filter: a level grants exactly the scopes it lists.
    """
    allowed = get_allowed_scopes_set()
    if allowed is None:
        return []
    return sorted(set(required_scopes or []) - allowed)


def permission_denied_message(tool_name: str, denied_scopes: Iterable[str]) -> str:
    """Explain why *tool_name* is unavailable at the active permission levels."""
    levels = " ".join(
        f"{service}:{level}" for service, level in sorted((_PERMISSIONS or {}).items())
    )
    message = (
        f"Tool '{tool_name}' is disabled by this server's permission levels "
        f"({levels}): it needs {', '.join(sorted(denied_scopes))}, which the server "
        f"does not request."
    )
    if is_gmail_metadata_only():
        message += (
            " Gmail runs at the headers-only 'metadata' level, so message bodies, "
            "attachments, search queries, sending, drafts, labels and filters are "
            "unavailable. Use list_gmail_thread_headers, get_gmail_thread_headers "
            "or list_threads_awaiting_reply instead."
        )
    return message


def is_gmail_metadata_only() -> bool:
    """Check whether Gmail runs at the headers-only ``metadata`` level."""
    return _PERMISSIONS is not None and _PERMISSIONS.get("gmail") == "metadata"


def get_overbroad_token_scopes(token_scopes: Optional[Iterable[str]]) -> List[str]:
    """Return a token's Gmail scopes that exceed the ``gmail:metadata`` level.

    Empty unless Gmail runs at ``metadata``. Any other Gmail scope on the token
    means Google would not enforce "headers only", so the token must not be used.
    """
    if not is_gmail_metadata_only():
        return []
    return gmail_scopes_beyond_metadata(token_scopes)


def overbroad_token_message(
    user_email: Optional[str], overbroad_scopes: Iterable[str]
) -> str:
    """Tell the user a stored token was refused and how to replace it."""
    account = f" for {user_email}" if user_email else ""
    return (
        f"Refusing the stored Google token{account}: this server runs with "
        f"--permissions gmail:metadata (headers only), but the token also carries "
        f"{', '.join(sorted(overbroad_scopes))}. Re-authorise so a token limited "
        f"to gmail.metadata is issued; the broader token will not be used."
    )


def get_valid_levels(service: str) -> List[str]:
    """Get valid permission level names for a service."""
    levels = SERVICE_PERMISSION_LEVELS.get(service)
    if levels is None:
        return []
    return [name for name, _ in levels]


def parse_permissions_arg(permissions_list: List[str]) -> Dict[str, str]:
    """
    Parse --permissions arguments like ["gmail:organize", "drive:full"] or
    ["gmail:readonly+send"].

    Returns dict mapping service -> level.
    Raises ValueError on parse errors (unknown service, invalid level, bad format).
    """
    result: Dict[str, str] = {}
    for entry in permissions_list:
        if ":" not in entry:
            raise ValueError(
                f"Invalid permission format: '{entry}'. "
                f"Expected 'service:level' (e.g., 'gmail:organize', 'drive:readonly')"
            )
        service, level = entry.split(":", 1)
        if service in result:
            raise ValueError(f"Duplicate service in permissions: '{service}'")
        if service not in SERVICE_PERMISSION_LEVELS:
            raise ValueError(
                f"Unknown service: '{service}'. "
                f"Valid services: {sorted(SERVICE_PERMISSION_LEVELS.keys())}"
            )
        valid = get_valid_levels(service)
        parts = level.split("+")
        if len(parts) > 1 and not all(parts):
            raise ValueError(
                f"Invalid union spec for service '{service}': '{level}'. "
                f"Expected non-empty level names separated by '+' "
                f"(e.g., 'gmail:readonly+send')"
            )
        for part in parts:
            if part not in valid:
                raise ValueError(
                    f"Unknown level '{part}' for service '{service}'. "
                    f"Valid levels: {valid}"
                )
            if len(parts) > 1 and part in STANDALONE_LEVELS.get(service, ()):
                raise ValueError(_standalone_union_error(service, part))
        result[service] = level
    return result
