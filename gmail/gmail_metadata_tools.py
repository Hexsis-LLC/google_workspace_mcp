"""
Headers-only Gmail MCP tools for the ``gmail:metadata`` permission level.

Loaded only with ``--permissions gmail:metadata``, where the OAuth token holds
the gmail.metadata scope and nothing broader. Google then refuses message
bodies, attachments and the ``q`` search parameter, so these tools list threads
by label, page through them and filter on the headers locally.

Every response is projected through an allowlist (``message_headers``): only the
From, To, Cc, Subject and Date headers, label IDs, IDs and the received time
leave this module. ``snippet`` is excluded twice, by the ``fields`` mask on each
request and by the projection.
"""

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import getaddresses
from typing import Any, Callable, Dict, List, Mapping, Optional, Union

from mcp.types import ToolAnnotations
from pydantic.json_schema import SkipJsonSchema

from auth.scopes import GMAIL_METADATA_SCOPE
from auth.service_decorator import require_google_service
from core.server import server
from core.utils import StringList, UserInputError, handle_http_errors
from gmail.gmail_helpers import _fetch_with_retry, _generate_gmail_web_url

logger = logging.getLogger(__name__)

# The only headers requested from Gmail and the only ones ever returned.
HEADER_NAMES = ("From", "To", "Cc", "Subject", "Date")
_HEADER_KEYS = tuple(name.lower() for name in HEADER_NAMES)

# Partial-response masks: Gmail never sends ``snippet`` or any body part back.
THREAD_LIST_FIELDS = "nextPageToken,threads/id"
THREAD_FIELDS = "id,messages(id,threadId,labelIds,internalDate,payload/headers)"

# Drafts, trash and spam are not part of the conversation: an unsent draft reply
# must not make a thread look answered.
NON_CONVERSATION_LABELS = frozenset({"DRAFT", "TRASH", "SPAM"})

LIST_PAGE_SIZE = 50
# Gmail runs every get in a batch concurrently; larger chunks trip its per-user
# concurrency limit (see GMAIL_SEARCH_HEADER_BATCH_SIZE in gmail_tools).
THREAD_BATCH_SIZE = 10
REQUEST_DELAY = 0.1
# Upper bound on threads read per call; the response carries a page token to resume.
MAX_THREADS_SCANNED = 500

_RELATIVE_TIME = re.compile(r"(\d+)\s*([hdw])", re.IGNORECASE)
_RELATIVE_UNITS = {"h": "hours", "d": "days", "w": "weeks"}

# Keep ``None`` valid at runtime without publishing it as an ``anyOf`` branch
# (same pattern as gmail_tools._OptionalLabelIdList).
_OptionalStringList = Union[StringList, SkipJsonSchema[None]]

_READ_ONLY = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=True,
)


# --- Pure helpers (no API calls) ---------------------------------------------


def message_headers(message: Mapping[str, Any]) -> Dict[str, Any]:
    """Project a Gmail message resource onto the headers-only allowlist.

    Builds a new dict from named fields, so ``snippet``, body data, attachment
    parts and any header outside HEADER_NAMES cannot pass through, whatever the
    API returned.
    """
    headers = dict.fromkeys(_HEADER_KEYS, "")
    for header in (message.get("payload") or {}).get("headers") or []:
        key = str(header.get("name") or "").lower()
        if key in headers and not headers[key]:
            headers[key] = str(header.get("value") or "")
    try:
        internal_date_ms = int(message.get("internalDate"))
    except (TypeError, ValueError):
        internal_date_ms = 0
    return {
        "id": str(message.get("id") or ""),
        "thread_id": str(message.get("threadId") or ""),
        "label_ids": [str(label) for label in message.get("labelIds") or []],
        "internal_date_ms": internal_date_ms,
        **headers,
    }


def _addresses(header_value: str) -> List[str]:
    """Return the lowercased email addresses in a From/To/Cc header value."""
    return [address.lower() for _, address in getaddresses([header_value]) if address]


def is_from_owner(message: Mapping[str, Any], owner_email: str) -> bool:
    """Check whether the account owner sent a projected message.

    Gmail puts the SENT label on everything the account sends, including mail
    sent as an alias, which the From address alone would miss.
    """
    if "SENT" in message["label_ids"]:
        return True
    return bool(owner_email) and owner_email.lower() in _addresses(message["from"])


def summarize_thread(
    thread: Mapping[str, Any], owner_email: str
) -> Optional[Dict[str, Any]]:
    """Reduce a Gmail thread resource to its headers-only summary.

    Returns None for a thread with no conversation messages (only drafts, spam
    or trash). The top-level from/to/cc/subject/date are the latest message's.
    """
    messages = [message_headers(message) for message in thread.get("messages") or []]
    conversation = [
        message
        for message in messages
        if not NON_CONVERSATION_LABELS.intersection(message["label_ids"])
    ]
    if not conversation:
        return None
    # Latest by Gmail's received time; ties keep the API's (chronological) order.
    latest = max(
        enumerate(conversation),
        key=lambda item: (item[1]["internal_date_ms"], item[0]),
    )[1]
    return {
        "thread_id": str(thread.get("id") or latest["thread_id"]),
        "message_count": len(conversation),
        "from": latest["from"],
        "to": latest["to"],
        "cc": latest["cc"],
        "subject": latest["subject"],
        "date": latest["date"],
        "latest_internal_date_ms": latest["internal_date_ms"],
        "label_ids": sorted(
            {label for message in conversation for label in message["label_ids"]}
        ),
        "latest_from_owner": is_from_owner(latest, owner_email),
        "messages": conversation,
    }


def thread_matches(
    summary: Mapping[str, Any],
    from_contains: Optional[str] = None,
    to_contains: Optional[str] = None,
    cc_contains: Optional[str] = None,
    subject_contains: Optional[str] = None,
) -> bool:
    """Check whether one message in the thread satisfies every given filter.

    Each filter is a case-insensitive substring of the header value.
    """
    wanted = [
        (key, needle.strip().lower())
        for key, needle in (
            ("from", from_contains),
            ("to", to_contains),
            ("cc", cc_contains),
            ("subject", subject_contains),
        )
        if needle and needle.strip()
    ]
    return any(
        all(needle in message[key].lower() for key, needle in wanted)
        for message in summary["messages"]
    )


def sender_domain(from_header: str) -> str:
    """Return the lowercased domain of the first address in a From header."""
    addresses = _addresses(from_header)
    return addresses[0].rpartition("@")[2] if addresses else ""


def normalize_domains(domains: Optional[List[str]]) -> List[str]:
    """Lowercase sender domains and drop blanks and a leading ``@``."""
    return [
        cleaned
        for cleaned in (domain.strip().lower().lstrip("@") for domain in domains or [])
        if cleaned
    ]


def domain_matches(domain: str, wanted: List[str]) -> bool:
    """Check a sender domain against the wanted domains and their subdomains."""
    return any(domain == item or domain.endswith(f".{item}") for item in wanted)


def is_awaiting_reply(
    summary: Mapping[str, Any], sender_domains: Optional[List[str]] = None
) -> bool:
    """Check whether the latest message came from someone other than the owner."""
    if summary["latest_from_owner"]:
        return False
    wanted = normalize_domains(sender_domains)
    return not wanted or domain_matches(sender_domain(summary["from"]), wanted)


def parse_time(value: str, name: str, now: Optional[datetime] = None) -> datetime:
    """Parse ``since``/``until``: an ISO 8601 date or datetime, or a relative age.

    Relative ages are a number and h, d or w ("36h", "7d", "2w") before now.
    Values without a timezone are read as UTC.
    """
    text = (value or "").strip()
    relative = _RELATIVE_TIME.fullmatch(text)
    if relative:
        delta = timedelta(**{_RELATIVE_UNITS[relative[2].lower()]: int(relative[1])})
        return (now or datetime.now(timezone.utc)) - delta
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise UserInputError(
            f"Invalid '{name}' value '{value}'. Use an ISO 8601 date or datetime "
            "(2026-01-31, 2026-01-31T09:00:00Z) or a relative age (36h, 7d, 2w)."
        ) from None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def resolve_label(label: str, label_names: Mapping[str, str]) -> str:
    """Resolve a label ID or name (case-insensitive) to its label ID."""
    wanted = label.strip()
    if wanted in label_names:
        return wanted
    lowered = wanted.lower()
    for label_id, name in label_names.items():
        if lowered in (label_id.lower(), name.lower()):
            return label_id
    available = ", ".join(sorted(label_names.values(), key=str.lower))
    raise UserInputError(
        f"Unknown Gmail label '{label}'. Available labels: {available}"
    )


# --- Gmail API access ---------------------------------------------------------


async def _load_label_names(service) -> Dict[str, str]:
    """Map every label ID to its display name (labels.list works with gmail.metadata)."""
    response = await asyncio.to_thread(
        service.users().labels().list(userId="me", fields="labels(id,name)").execute
    )
    return {
        label["id"]: label.get("name") or label["id"]
        for label in (response or {}).get("labels") or []
        if label.get("id")
    }


def _thread_get_request(service, thread_id: str):
    return (
        service.users()
        .threads()
        .get(
            userId="me",
            id=thread_id,
            format="metadata",
            metadataHeaders=list(HEADER_NAMES),
            fields=THREAD_FIELDS,
        )
    )


async def _fetch_threads(
    service, thread_ids: List[str], log_prefix: str
) -> Dict[str, Optional[dict]]:
    """Fetch thread metadata in batches, retrying failures one at a time.

    A thread that still cannot be read maps to None.
    """
    threads: Dict[str, Optional[dict]] = {}
    for start in range(0, len(thread_ids), THREAD_BATCH_SIZE):
        if start:
            await asyncio.sleep(REQUEST_DELAY)
        chunk = thread_ids[start : start + THREAD_BATCH_SIZE]
        results: Dict[str, Optional[dict]] = {}

        def _callback(request_id, response, exception):
            results[request_id] = None if exception else response

        try:
            batch = service.new_batch_http_request(callback=_callback)
            for thread_id in chunk:
                batch.add(_thread_get_request(service, thread_id), request_id=thread_id)
            await asyncio.to_thread(batch.execute)
        except Exception as batch_error:
            logger.warning(
                f"[{log_prefix}] Batch thread fetch failed, retrying sequentially: {batch_error}"
            )
        for thread_id in chunk:
            threads[thread_id] = results.get(thread_id)

    for thread_id in [tid for tid in thread_ids if threads[tid] is None]:
        await asyncio.sleep(REQUEST_DELAY)
        _, thread, error = await _fetch_with_retry(
            lambda thread_id=thread_id: _thread_get_request(service, thread_id),
            thread_id,
            "thread",
            log_prefix,
        )
        if error:
            logger.warning(f"[{log_prefix}] Could not read thread {thread_id}: {error}")
        threads[thread_id] = thread
    return threads


@dataclass
class ThreadScan:
    """Threads matched by one scan, plus what the caller needs to resume it."""

    matches: List[Dict[str, Any]] = field(default_factory=list)
    scanned: int = 0
    unreadable: int = 0
    next_page_token: Optional[str] = None


async def scan_threads(
    service,
    *,
    label_ids: List[str],
    since: datetime,
    until: Optional[datetime],
    owner_email: str,
    predicate: Callable[[Mapping[str, Any]], bool],
    max_results: int,
    page_token: Optional[str],
    log_prefix: str,
) -> ThreadScan:
    """Page through threads.list by label and keep threads in the time window.

    The metadata scope has no search, so the window is applied here to each
    thread's latest message. Gmail lists threads newest first: a page whose
    threads are all older than ``since`` ends the scan. Pages are consumed whole,
    so the returned page token never skips a match.
    """
    since_ms = int(since.timestamp() * 1000)
    until_ms = int(until.timestamp() * 1000) if until else None
    scan = ThreadScan()

    while True:
        list_kwargs = {
            "userId": "me",
            "labelIds": label_ids,
            "maxResults": LIST_PAGE_SIZE,
            "fields": THREAD_LIST_FIELDS,
        }
        if page_token:
            list_kwargs["pageToken"] = page_token
        response = await asyncio.to_thread(
            service.users().threads().list(**list_kwargs).execute
        )
        response = response or {}
        thread_ids = [
            item["id"] for item in response.get("threads") or [] if item.get("id")
        ]
        page_token = response.get("nextPageToken")

        threads = await _fetch_threads(service, thread_ids, log_prefix)
        page_reached_window = False
        for thread_id in thread_ids:
            thread = threads[thread_id]
            scan.scanned += 1
            if thread is None:
                scan.unreadable += 1
                page_reached_window = True  # unknown age: do not end the scan on it
                continue
            summary = summarize_thread(thread, owner_email)
            if summary is None:
                page_reached_window = True  # drafts/spam/trash only: no usable age
                continue
            latest_ms = summary["latest_internal_date_ms"]
            if latest_ms < since_ms:
                continue
            page_reached_window = True
            if until_ms is not None and latest_ms >= until_ms:
                continue
            if predicate(summary):
                scan.matches.append(summary)

        if not page_token or not thread_ids:
            return scan
        if not page_reached_window:
            return scan  # every thread on this page predates the window
        if len(scan.matches) >= max_results or scan.scanned >= MAX_THREADS_SCANNED:
            scan.next_page_token = page_token
            return scan


# --- Output formatting --------------------------------------------------------


def _label_text(label_ids: List[str], label_names: Mapping[str, str]) -> str:
    return ", ".join(label_names.get(label, label) for label in label_ids) or "(none)"


def _format_thread(
    index: int,
    summary: Mapping[str, Any],
    label_names: Mapping[str, str],
    user_google_email: str,
) -> List[str]:
    lines = [
        f"{index}. Thread ID: {summary['thread_id']}",
        f"   Subject: {summary['subject'] or '(no subject)'}",
        f"   From: {summary['from'] or '(unknown sender)'}",
        f"   To: {summary['to'] or '(none)'}",
    ]
    if summary["cc"]:
        lines.append(f"   Cc: {summary['cc']}")
    lines.extend(
        [
            f"   Date: {summary['date'] or '(unknown date)'}",
            f"   Labels: {_label_text(summary['label_ids'], label_names)}",
            f"   Messages: {summary['message_count']}",
            f"   Latest message from you: {'yes' if summary['latest_from_owner'] else 'no'}",
            f"   Link: {_generate_gmail_web_url(summary['thread_id'], user_google_email=user_google_email)}",
            "",
        ]
    )
    return lines


def _format_scan(
    scan: ThreadScan,
    heading: str,
    label_names: Mapping[str, str],
    user_google_email: str,
    tool_name: str,
) -> str:
    lines = [f"{heading} (scanned {scan.scanned} threads):", ""]
    if not scan.matches:
        lines = [f"{heading}: none (scanned {scan.scanned} threads).", ""]
    for index, summary in enumerate(scan.matches, 1):
        lines.extend(_format_thread(index, summary, label_names, user_google_email))
    if scan.unreadable:
        lines.append(
            f"Note: {scan.unreadable} threads could not be read and were skipped."
        )
    if scan.next_page_token:
        lines.append(
            f"More threads remain. Call {tool_name} again with "
            f"page_token='{scan.next_page_token}' to continue."
        )
    return "\n".join(lines).rstrip()


def _format_window(since: datetime, until: Optional[datetime]) -> str:
    text = f"since {since.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC"
    if until:
        text += f" until {until.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC"
    return text


def _validate_max_results(max_results: int) -> None:
    if not 1 <= max_results <= MAX_THREADS_SCANNED:
        raise UserInputError(
            f"max_results must be between 1 and {MAX_THREADS_SCANNED}."
        )


# --- Tools ---------------------------------------------------------------------


@server.tool(title="List Gmail Thread Headers", annotations=_READ_ONLY)
@handle_http_errors(
    "list_gmail_thread_headers", is_read_only=True, service_type="gmail"
)
@require_google_service("gmail", GMAIL_METADATA_SCOPE)
async def list_gmail_thread_headers(
    service,
    user_google_email: str,
    since: str = "7d",
    until: Optional[str] = None,
    labels: _OptionalStringList = None,
    from_contains: Optional[str] = None,
    to_contains: Optional[str] = None,
    cc_contains: Optional[str] = None,
    subject_contains: Optional[str] = None,
    max_results: int = 25,
    page_token: Optional[str] = None,
) -> str:
    """
    Lists Gmail threads by label and date window, returning headers only.

    For servers running at the headers-only gmail:metadata permission level, where
    Gmail search queries, message bodies, snippets and attachments are unavailable.
    Threads are listed by label, newest first, then filtered here on their headers.
    A thread's date is that of its latest message, ignoring drafts, spam and trash.

    Args:
        user_google_email (str): The user's Google email address. Required.
        since (str): Start of the window: an ISO 8601 date or datetime
            (2026-01-31, 2026-01-31T09:00:00Z; UTC unless an offset is given) or a
            relative age (36h, 7d, 2w). Defaults to "7d".
        until (Optional[str]): End of the window (exclusive), same formats. Defaults to now.
        labels (Optional[List[str]]): Label IDs or names a thread must carry (all of
            them). Defaults to ["INBOX"].
        from_contains (Optional[str]): Case-insensitive text the From header must contain.
        to_contains (Optional[str]): Case-insensitive text the To header must contain.
        cc_contains (Optional[str]): Case-insensitive text the Cc header must contain.
        subject_contains (Optional[str]): Case-insensitive text the Subject must contain.
            A thread matches when one of its messages satisfies every filter given.
        max_results (int): Stop scanning once this many threads match. A page is
            always returned whole, so slightly more may come back. Defaults to 25.
        page_token (Optional[str]): Token from a previous response to continue the scan.

    Returns:
        str: Per thread: thread ID, subject, from, to, cc and date of the latest
        message, labels, message count, whether the latest message is from the
        account owner, and a Gmail link. Includes a page token if more remain.
    """
    _validate_max_results(max_results)
    since_time = parse_time(since, "since")
    until_time = parse_time(until, "until") if until else None
    label_names = await _load_label_names(service)
    label_ids = [resolve_label(label, label_names) for label in labels or ["INBOX"]]

    scan = await scan_threads(
        service,
        label_ids=label_ids,
        since=since_time,
        until=until_time,
        owner_email=user_google_email,
        predicate=lambda summary: thread_matches(
            summary, from_contains, to_contains, cc_contains, subject_contains
        ),
        max_results=max_results,
        page_token=page_token,
        log_prefix="list_gmail_thread_headers",
    )
    heading = (
        f"Found {len(scan.matches)} threads in "
        f"{_label_text(label_ids, label_names)} {_format_window(since_time, until_time)}"
    )
    return _format_scan(
        scan, heading, label_names, user_google_email, "list_gmail_thread_headers"
    )


@server.tool(title="List Threads Awaiting Reply", annotations=_READ_ONLY)
@handle_http_errors(
    "list_threads_awaiting_reply", is_read_only=True, service_type="gmail"
)
@require_google_service("gmail", GMAIL_METADATA_SCOPE)
async def list_threads_awaiting_reply(
    service,
    user_google_email: str,
    since: str,
    sender_domains: _OptionalStringList = None,
    label: Optional[str] = None,
    max_results: int = 25,
    page_token: Optional[str] = None,
) -> str:
    """
    Lists Gmail threads whose latest message is not from the account owner.

    Headers only, for servers running at the gmail:metadata permission level. A
    thread is awaiting a reply when its most recent message (ignoring drafts, spam
    and trash) was sent by someone else and arrived at or after `since`. Mail the
    owner sent carries Gmail's SENT label, so replies sent from an alias count.

    Args:
        user_google_email (str): The user's Google email address. Required.
        since (str): Only threads whose latest message arrived at or after this
            time: an ISO 8601 date or datetime (2026-01-31, 2026-01-31T09:00:00Z;
            UTC unless an offset is given) or a relative age (36h, 7d, 2w).
        sender_domains (Optional[List[str]]): Only threads whose latest message is
            from one of these domains or their subdomains, e.g. ["acme.com"].
        label (Optional[str]): Label ID or name the thread must carry. Defaults to INBOX.
        max_results (int): Stop scanning once this many threads match. A page is
            always returned whole, so slightly more may come back. Defaults to 25.
        page_token (Optional[str]): Token from a previous response to continue the scan.

    Returns:
        str: Per thread: thread ID, subject, from, to, cc and date of the latest
        message, labels, message count and a Gmail link. Includes a page token if
        more remain.
    """
    _validate_max_results(max_results)
    since_time = parse_time(since, "since")
    label_names = await _load_label_names(service)
    label_id = resolve_label(label or "INBOX", label_names)

    scan = await scan_threads(
        service,
        label_ids=[label_id],
        since=since_time,
        until=None,
        owner_email=user_google_email,
        predicate=lambda summary: is_awaiting_reply(summary, sender_domains),
        max_results=max_results,
        page_token=page_token,
        log_prefix="list_threads_awaiting_reply",
    )
    heading = (
        f"Found {len(scan.matches)} threads awaiting your reply in "
        f"{_label_text([label_id], label_names)} {_format_window(since_time, None)}"
    )
    domains = normalize_domains(sender_domains)
    if domains:
        heading += f" from {', '.join(domains)}"
    return _format_scan(
        scan, heading, label_names, user_google_email, "list_threads_awaiting_reply"
    )


@server.tool(title="Get Gmail Thread Headers", annotations=_READ_ONLY)
@handle_http_errors("get_gmail_thread_headers", is_read_only=True, service_type="gmail")
@require_google_service("gmail", GMAIL_METADATA_SCOPE)
async def get_gmail_thread_headers(
    service, thread_id: str, user_google_email: str
) -> str:
    """
    Gets the headers of every message in one Gmail thread, without bodies.

    For servers running at the headers-only gmail:metadata permission level, where
    message bodies, snippets and attachments are unavailable.

    Args:
        thread_id (str): The Gmail thread ID, as returned by list_gmail_thread_headers
            or list_threads_awaiting_reply.
        user_google_email (str): The user's Google email address. Required.

    Returns:
        str: The thread's subject, labels and message count, then per message its
        ID, from, to, cc, date, labels and whether the account owner sent it.
    """
    label_names = await _load_label_names(service)
    thread = await asyncio.to_thread(_thread_get_request(service, thread_id).execute)
    messages = [
        message_headers(message) for message in (thread or {}).get("messages") or []
    ]
    if not messages:
        return f"No messages found in thread '{thread_id}'."

    summary = summarize_thread(thread, user_google_email)
    lines = [f"Thread ID: {thread_id}"]
    if summary:
        lines.extend(
            [
                f"Subject: {summary['subject'] or '(no subject)'}",
                f"Labels: {_label_text(summary['label_ids'], label_names)}",
                f"Messages: {summary['message_count']}",
                f"Latest message from you: {'yes' if summary['latest_from_owner'] else 'no'}",
            ]
        )
    lines.extend(
        [
            f"Link: {_generate_gmail_web_url(thread_id, user_google_email=user_google_email)}",
            "",
        ]
    )
    for index, message in enumerate(messages, 1):
        status = sorted(NON_CONVERSATION_LABELS.intersection(message["label_ids"]))
        suffix = f" [{', '.join(status)}, not counted]" if status else ""
        lines.append(f"{index}. Message ID: {message['id']}{suffix}")
        lines.append(f"   From: {message['from'] or '(unknown sender)'}")
        lines.append(f"   To: {message['to'] or '(none)'}")
        if message["cc"]:
            lines.append(f"   Cc: {message['cc']}")
        lines.extend(
            [
                f"   Subject: {message['subject'] or '(no subject)'}",
                f"   Date: {message['date'] or '(unknown date)'}",
                f"   Labels: {_label_text(message['label_ids'], label_names)}",
                f"   From you: {'yes' if is_from_owner(message, user_google_email) else 'no'}",
                "",
            ]
        )
    return "\n".join(lines).rstrip()
