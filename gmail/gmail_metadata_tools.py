"""
Headers-only Gmail MCP tools for the ``gmail:metadata`` permission level.

Loaded only with ``--permissions gmail:metadata``, where the OAuth token holds
the gmail.metadata scope and nothing broader. Google then refuses message
bodies, attachments and the ``q`` search parameter, so these tools list threads
messages by label, page through them and filter on the headers locally.

Without search, every thread considered costs Gmail quota (QUOTA_UNITS), and a
user gets only 6,000 units a minute. A scan therefore reads one message per
thread before reading any thread whole, is bounded by a scan budget and a share
of the minute's quota, and returns what it found, with a token to resume, when
Gmail refuses for quota.

Every response is projected through an allowlist (``message_headers``): only the
From, To, Cc, Subject and Date headers, label IDs, IDs and the received time
leave this module. ``snippet`` is excluded twice, by the ``fields`` mask on each
request and by the projection.
"""

import asyncio
import logging
import random
import re
import ssl
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import getaddresses
from functools import partial
from typing import Any, Callable, Dict, List, Mapping, Optional, Union

from googleapiclient.errors import HttpError
from mcp.types import ToolAnnotations
from pydantic.json_schema import SkipJsonSchema

from auth.scopes import GMAIL_METADATA_SCOPE
from auth.service_decorator import require_google_service
from core.server import server
from core.utils import StringList, UserInputError, handle_http_errors
from gmail.gmail_helpers import (
    _generate_gmail_web_url,
    _http_error_status,
    _is_quota_or_rate_limit_error,
)

logger = logging.getLogger(__name__)

# The only headers requested from Gmail and the only ones ever returned.
HEADER_NAMES = ("From", "To", "Cc", "Subject", "Date")
_HEADER_KEYS = tuple(name.lower() for name in HEADER_NAMES)

# Partial-response masks: Gmail never sends ``snippet`` or any body part back.
MESSAGE_LIST_FIELDS = "nextPageToken,messages(id,threadId)"
MESSAGE_FIELDS = "id,threadId,labelIds,internalDate,payload/headers"
THREAD_FIELDS = f"id,messages({MESSAGE_FIELDS})"

# Drafts, trash and spam are not part of the conversation: an unsent draft reply
# must not make a thread look answered.
NON_CONVERSATION_LABELS = frozenset({"DRAFT", "TRASH", "SPAM"})

# Gmail's quota cost per request, for the metadata format used here, and the
# per-user limit. Checked December 2026 against
# https://developers.google.com/workspace/gmail/api/reference/quota
QUOTA_UNITS = {
    "labels.list": 1,
    "messages.list": 5,
    "messages.get": 20,
    "threads.get": 40,
}
QUOTA_UNITS_PER_MINUTE = 6000
# A call starts no new batch once it has spent half of the minute's quota, so
# two calls in a row still fit. One batch can add up to 600 units to that.
QUOTA_UNITS_PER_CALL = QUOTA_UNITS_PER_MINUTE // 2
# Spacing between batches, as quota units a second. It keeps a call from firing
# its whole share at once; the limits above bound what it spends.
QUOTA_UNITS_PER_SECOND = 500

MESSAGE_PAGE_SIZE = 100
# Gmail runs every get in a batch concurrently; larger batches trip its per-user
# concurrency limit (see GMAIL_SEARCH_HEADER_BATCH_SIZE in gmail_tools).
BATCH_SIZE = 10
# Threads considered per call: the default, and the most a caller may ask for
# (what QUOTA_UNITS_PER_CALL pays for at one message read each).
DEFAULT_SCAN_BUDGET = 100
MAX_SCAN_BUDGET = QUOTA_UNITS_PER_CALL // QUOTA_UNITS["messages.get"]
MAX_RESULTS_LIMIT = 100
# Messages in a row older than the window that end a scan. Gmail lists newest
# first; a short run tolerates the odd message out of order.
OLD_STREAK_TO_STOP = 5
# Quota refusals are retried this many times, 1-2s, 2-3s then 4-5s apart, before
# the scan stops and returns what it has. Google asks for exponential backoff.
RATE_LIMIT_RETRIES = 3
BACKOFF_BASE_SECONDS = 1.0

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


def headers_match(
    message: Mapping[str, Any],
    from_contains: Optional[str] = None,
    to_contains: Optional[str] = None,
    cc_contains: Optional[str] = None,
    subject_contains: Optional[str] = None,
) -> bool:
    """Check whether a projected message satisfies every given filter.

    Each filter is a case-insensitive substring of the header value.
    """
    return all(
        needle.strip().lower() in message[key].lower()
        for key, needle in (
            ("from", from_contains),
            ("to", to_contains),
            ("cc", cc_contains),
            ("subject", subject_contains),
        )
        if needle and needle.strip()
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


class _RateLimited(Exception):
    """Gmail kept refusing a request for quota after every retry."""


# Batch result for an item Gmail kept refusing for quota.
_RATE_LIMITED = object()


def _is_rate_limit(error: BaseException) -> bool:
    """Check for Gmail's quota refusals: 429, or 403 with a rate-limit reason."""
    if not isinstance(error, HttpError):
        return False
    status = _http_error_status(error)
    return status == 429 or (status == 403 and _is_quota_or_rate_limit_error(error))


def _is_transient(error: BaseException) -> bool:
    """Check for server-side failures worth one more try."""
    if isinstance(error, ssl.SSLError):
        return True
    status = _http_error_status(error) if isinstance(error, HttpError) else None
    return status is not None and status >= 500


def _backoff_delay(attempt: int) -> float:
    """Exponential backoff with jitter: 1-2s, 2-3s, 4-5s."""
    return BACKOFF_BASE_SECONDS * 2**attempt + random.uniform(0, BACKOFF_BASE_SECONDS)


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


class QuotaPacer:
    """Spaces one call's requests to QUOTA_UNITS_PER_SECOND and totals their cost."""

    def __init__(self) -> None:
        self.units = 0
        self._next_slot = 0.0

    async def spend(self, units: int) -> None:
        """Wait for the next slot, then reserve *units* of quota."""
        now = time.monotonic()
        if self._next_slot > now:
            await _sleep(self._next_slot - now)
        self._next_slot = max(now, self._next_slot) + units / QUOTA_UNITS_PER_SECOND
        self.units += units


async def _execute(build_request: Callable[[], Any], units: int, pacer: QuotaPacer):
    """Run one request, backing off on quota refusals and server errors.

    Raises _RateLimited when Gmail still refuses for quota after the retries.
    """
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        await pacer.spend(units)
        try:
            return await asyncio.to_thread(build_request().execute)
        except (HttpError, ssl.SSLError) as error:
            rate_limited = _is_rate_limit(error)
            if not (rate_limited or _is_transient(error)):
                raise
            if attempt == RATE_LIMIT_RETRIES:
                if rate_limited:
                    raise _RateLimited(str(error)) from error
                raise
        await _sleep(_backoff_delay(attempt))


async def _execute_batch(
    service, requests: Mapping[str, Callable[[], Any]], log_prefix: str
) -> Dict[str, tuple]:
    """Run requests as one HTTP batch. Maps each ID to (response, error)."""
    outcomes: Dict[str, tuple] = {}

    def _callback(request_id, response, exception):
        outcomes[request_id] = (response, exception)

    try:
        batch = service.new_batch_http_request(callback=_callback)
        for item_id, build_request in requests.items():
            batch.add(build_request(), request_id=item_id)
        await asyncio.to_thread(batch.execute)
    except Exception as batch_error:
        if _is_rate_limit(batch_error) or _is_transient(batch_error):
            for item_id in requests:
                outcomes.setdefault(item_id, (None, batch_error))
            return outcomes
        logger.warning(
            f"[{log_prefix}] Batch request failed, sending its requests one by one: {batch_error}"
        )
        for item_id, build_request in requests.items():
            if item_id in outcomes:
                continue
            try:
                response = await asyncio.to_thread(build_request().execute)
                outcomes[item_id] = (response, None)
            except Exception as error:
                outcomes[item_id] = (None, error)
    for item_id in requests:
        outcomes.setdefault(item_id, (None, RuntimeError("no response in batch")))
    return outcomes


async def _fetch_batch(
    service,
    requests: Mapping[str, Callable[[], Any]],
    units_each: int,
    pacer: QuotaPacer,
    log_prefix: str,
) -> Dict[str, Any]:
    """Fetch up to BATCH_SIZE items in one batch, retrying only what Gmail refused.

    Quota refusals and server errors are retried together after one shared
    backoff, never one item at a time. Each ID maps to its response, to None if
    it cannot be read, or to _RATE_LIMITED if Gmail still refused it for quota.
    """
    results: Dict[str, Any] = {}
    pending = list(requests)
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        await pacer.spend(units_each * len(pending))
        outcomes = await _execute_batch(
            service, {item_id: requests[item_id] for item_id in pending}, log_prefix
        )
        refused: Dict[str, BaseException] = {}
        for item_id in pending:
            response, error = outcomes[item_id]
            if error is None:
                results[item_id] = response
            elif _is_rate_limit(error) or _is_transient(error):
                refused[item_id] = error
            else:
                logger.warning(f"[{log_prefix}] Could not read {item_id}: {error}")
                results[item_id] = None
        if not refused:
            break
        if attempt == RATE_LIMIT_RETRIES:
            for item_id, error in refused.items():
                results[item_id] = _RATE_LIMITED if _is_rate_limit(error) else None
            break
        pending = list(refused)
        delay = _backoff_delay(attempt)
        logger.info(
            f"[{log_prefix}] Gmail refused {len(pending)} requests; retrying in {delay:.1f}s"
        )
        await _sleep(delay)
    return results


async def _load_label_names(service, pacer: QuotaPacer) -> Dict[str, str]:
    """Map every label ID to its display name (labels.list works with gmail.metadata)."""
    response = await _execute(
        lambda: service.users().labels().list(userId="me", fields="labels(id,name)"),
        QUOTA_UNITS["labels.list"],
        pacer,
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


def _message_get_request(service, message_id: str):
    return (
        service.users()
        .messages()
        .get(
            userId="me",
            id=message_id,
            format="metadata",
            metadataHeaders=list(HEADER_NAMES),
            fields=MESSAGE_FIELDS,
        )
    )


# --- Scanning -------------------------------------------------------------------

# What became of one listed message.
_MATCH = "match"
_SKIP = "skip"
_OLD = "old"  # older than the window: counts towards ending the scan
_UNREADABLE = "unreadable"
_DUPLICATE = "duplicate"  # its thread was already judged in this call

STOPPED_RATE_LIMIT = "rate_limit"
STOPPED_SCAN_BUDGET = "scan_budget"
STOPPED_QUOTA_SHARE = "quota_share"
STOPPED_MAX_RESULTS = "max_results"

_CURSOR = re.compile(r"(\d+):(.*)", re.DOTALL)


@dataclass
class ThreadScan:
    """Threads matched by one scan, plus what the caller needs to resume it."""

    matches: List[Dict[str, Any]] = field(default_factory=list)
    scanned: int = 0
    unreadable: int = 0
    # Why the scan ended before covering the window; None when it covered it.
    stopped: Optional[str] = None
    next_page_token: Optional[str] = None
    quota_units: int = 0


def _parse_cursor(page_token: Optional[str]) -> tuple:
    """Split a page token into (messages to skip on the page, Gmail's own token)."""
    match = _CURSOR.fullmatch(page_token or "")
    if match:
        return int(match[1]), match[2] or None
    return 0, page_token or None


def _cursor(
    position: int, page_size: int, gmail_token: Optional[str], next_token: Optional[str]
) -> Optional[str]:
    """Token that resumes at *position* on this page, or on the next page."""
    if position < page_size:
        return f"{position}:{gmail_token or ''}"
    return f"0:{next_token}" if next_token else None


async def scan_threads(
    service,
    *,
    label_ids: List[str],
    since: datetime,
    until: Optional[datetime],
    owner_email: str,
    message_predicate: Callable[[Mapping[str, Any]], bool],
    thread_predicate: Callable[[Mapping[str, Any]], bool],
    max_results: int,
    scan_budget: int,
    page_token: Optional[str],
    pacer: QuotaPacer,
    log_prefix: str,
) -> ThreadScan:
    """Find threads under a label, spending as little Gmail quota as possible.

    The metadata scope has no search, so every thread considered must be read.
    This lists the label's messages newest first (5 units per 100) and reads
    only the newest labelled message of each thread (20 units) to apply the
    window and ``message_predicate``. The whole thread (40 units) is read only
    for those that pass, to apply ``thread_predicate`` and build the result.
    A thread is judged once, at its newest labelled message.

    The scan ends when the window is covered (OLD_STREAK_TO_STOP messages in a
    row older than it, or the listing ends), at ``max_results`` matches, at
    ``scan_budget`` threads, at QUOTA_UNITS_PER_CALL, or when Gmail refuses for
    quota. The returned token resumes at the exact message where it stopped.
    """
    since_ms = int(since.timestamp() * 1000)
    until_ms = int(until.timestamp() * 1000) if until else None
    wanted_labels = set(label_ids)
    judged_threads: set = set()
    scan = ThreadScan()
    offset, gmail_token = _parse_cursor(page_token)
    old_streak = 0

    def finish(stopped: Optional[str] = None, token: Optional[str] = None):
        scan.stopped = stopped if token else None
        scan.next_page_token = token
        scan.quota_units = pacer.units
        return scan

    async def list_page(token: Optional[str]) -> tuple:
        kwargs = {
            "userId": "me",
            "labelIds": label_ids,
            "maxResults": MESSAGE_PAGE_SIZE,
            "fields": MESSAGE_LIST_FIELDS,
        }
        if token:
            kwargs["pageToken"] = token
        response = await _execute(
            lambda: service.users().messages().list(**kwargs),
            QUOTA_UNITS["messages.list"],
            pacer,
        )
        response = response or {}
        refs = [
            (item["id"], item.get("threadId") or item["id"])
            for item in response.get("messages") or []
            if item.get("id")
        ]
        return refs, response.get("nextPageToken")

    def judge_message(message: Mapping[str, Any]) -> Optional[tuple]:
        """Verdict for a thread's newest labelled message; None means read the thread."""
        if message["internal_date_ms"] < since_ms:
            return _OLD, None
        if until_ms is not None and message["internal_date_ms"] >= until_ms:
            return _SKIP, None
        if NON_CONVERSATION_LABELS.intersection(message["label_ids"]):
            return _SKIP, None
        return None if message_predicate(message) else (_SKIP, None)

    def judge_thread(message_id: str, thread: Mapping[str, Any]) -> tuple:
        summary = summarize_thread(thread, owner_email)
        if summary is None:
            return _SKIP, None
        labelled = [
            message
            for message in summary["messages"]
            if wanted_labels <= set(message["label_ids"])
        ]
        newest = max(
            enumerate(labelled),
            key=lambda item: (item[1]["internal_date_ms"], item[0]),
            default=(0, None),
        )[1]
        if newest is None or newest["id"] != message_id:
            return _SKIP, None  # judged at its newest labelled message instead
        return (_MATCH, summary) if thread_predicate(summary) else (_SKIP, None)

    async def evaluate(refs: List[tuple]) -> List[tuple]:
        """Judge one batch of listed messages, in order."""
        fresh = []
        for message_id, thread_id in refs:
            if thread_id not in judged_threads:
                judged_threads.add(thread_id)
                fresh.append(message_id)
        messages = await _fetch_batch(
            service,
            {
                message_id: partial(_message_get_request, service, message_id)
                for message_id in fresh
            },
            QUOTA_UNITS["messages.get"],
            pacer,
            log_prefix,
        )
        verdicts: Dict[str, tuple] = {}
        candidates = []
        for message_id in fresh:
            message = messages[message_id]
            if message is _RATE_LIMITED:
                verdicts[message_id] = (_RATE_LIMITED, None)
            elif message is None:
                verdicts[message_id] = (_UNREADABLE, None)
            else:
                verdict = judge_message(message_headers(message))
                if verdict is None:
                    candidates.append(message_id)
                else:
                    verdicts[message_id] = verdict

        thread_of = dict(refs)
        threads = await _fetch_batch(
            service,
            {
                message_id: partial(_thread_get_request, service, thread_of[message_id])
                for message_id in candidates
            },
            QUOTA_UNITS["threads.get"],
            pacer,
            log_prefix,
        )
        for message_id in candidates:
            thread = threads[message_id]
            if thread is _RATE_LIMITED:
                verdicts[message_id] = (_RATE_LIMITED, None)
            elif thread is None:
                verdicts[message_id] = (_UNREADABLE, None)
            else:
                verdicts[message_id] = judge_thread(message_id, thread)
        return [verdicts.get(message_id, (_DUPLICATE, None)) for message_id, _ in refs]

    while True:
        try:
            refs, next_token = await list_page(gmail_token)
        except _RateLimited:
            return finish(STOPPED_RATE_LIMIT, f"{offset}:{gmail_token or ''}")
        position = min(offset, len(refs))

        while position < len(refs):
            room = scan_budget - scan.scanned
            chunk = refs[position : position + min(BATCH_SIZE, room)]
            for verdict, summary in await evaluate(chunk):
                if verdict is _RATE_LIMITED:
                    return finish(STOPPED_RATE_LIMIT, f"{position}:{gmail_token or ''}")
                position += 1
                if verdict == _DUPLICATE:
                    continue
                scan.scanned += 1
                if verdict == _OLD:
                    old_streak += 1
                    continue
                if verdict == _UNREADABLE:
                    scan.unreadable += 1
                    continue
                old_streak = 0
                if verdict == _MATCH:
                    scan.matches.append(summary)
                    if len(scan.matches) >= max_results:
                        return finish(
                            STOPPED_MAX_RESULTS,
                            _cursor(position, len(refs), gmail_token, next_token),
                        )
            if old_streak >= OLD_STREAK_TO_STOP:
                return finish()
            resume = _cursor(position, len(refs), gmail_token, next_token)
            if scan.scanned >= scan_budget:
                return finish(STOPPED_SCAN_BUDGET, resume)
            if pacer.units >= QUOTA_UNITS_PER_CALL:
                return finish(STOPPED_QUOTA_SHARE, resume)

        if not next_token:
            return finish()
        offset, gmail_token = 0, next_token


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


def _stop_note(
    scan: ThreadScan, scan_budget: int, max_results: int, tool_name: str
) -> str:
    """Say why a scan ended before covering the window and how to continue it."""
    resume = f"call {tool_name} again with page_token='{scan.next_page_token}'"
    if scan.stopped == STOPPED_RATE_LIMIT:
        return (
            f"Stopped early: Gmail rate limit; {scan.scanned} of {scan_budget} "
            f"threads scanned. The results above are partial. Wait a minute, "
            f"then {resume} to continue."
        )
    if scan.stopped == STOPPED_SCAN_BUDGET:
        return (
            f"Stopped at the scan budget: {scan.scanned} threads scanned without "
            f"covering the whole window. To continue, {resume}."
        )
    if scan.stopped == STOPPED_QUOTA_SHARE:
        return (
            f"Stopped after spending half of Gmail's quota for the minute "
            f"({QUOTA_UNITS_PER_MINUTE} units): {scan.scanned} of {scan_budget} "
            f"threads scanned without covering the whole window. To continue, "
            f"{resume}."
        )
    return (
        f"Stopped at max_results={max_results}; more threads may match. "
        f"To continue, {resume}."
    )


def _format_scan(
    scan: ThreadScan,
    heading: str,
    label_names: Mapping[str, str],
    user_google_email: str,
    tool_name: str,
    scan_budget: int,
    max_results: int,
) -> str:
    cost = f"scanned {scan.scanned} threads, about {scan.quota_units} Gmail quota units"
    lines = [f"{heading} ({cost}):", ""]
    if not scan.matches:
        lines = [f"{heading}: none ({cost}).", ""]
    for index, summary in enumerate(scan.matches, 1):
        lines.extend(_format_thread(index, summary, label_names, user_google_email))
    if scan.unreadable:
        lines.append(
            f"Note: {scan.unreadable} threads could not be read and were skipped."
        )
    if scan.stopped:
        lines.append(_stop_note(scan, scan_budget, max_results, tool_name))
    return "\n".join(lines).rstrip()


def _rate_limited_before_scan(tool_name: str, scan_budget: int) -> str:
    return (
        f"Stopped early: Gmail rate limit; 0 of {scan_budget} threads scanned. "
        f"Wait a minute, then call {tool_name} again."
    )


def _format_window(since: datetime, until: Optional[datetime]) -> str:
    text = f"since {since.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC"
    if until:
        text += f" until {until.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC"
    return text


def _validate_limits(max_results: int, scan_budget: int) -> None:
    if not 1 <= max_results <= MAX_RESULTS_LIMIT:
        raise UserInputError(f"max_results must be between 1 and {MAX_RESULTS_LIMIT}.")
    if not 1 <= scan_budget <= MAX_SCAN_BUDGET:
        raise UserInputError(f"scan_budget must be between 1 and {MAX_SCAN_BUDGET}.")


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
    scan_budget: int = DEFAULT_SCAN_BUDGET,
    page_token: Optional[str] = None,
) -> str:
    """
    Lists Gmail threads by label and date window, returning headers only.

    For servers running at the headers-only gmail:metadata permission level, where
    Gmail search queries, message bodies, snippets and attachments are unavailable.
    Messages are listed by label, newest first, then filtered here on their headers.
    A thread is judged at its newest message carrying the label(s): that message
    sets the thread's date and is the one the filters are checked against.

    Every thread considered costs Gmail quota (6,000 units a minute per user, 20 to
    60 units a thread), so a call considers at most scan_budget threads and returns
    a page_token to continue. Prefer a short window or a specific label, such as
    one a Gmail filter applies to a sender, over paging through a busy inbox.

    Args:
        user_google_email (str): The user's Google email address. Required.
        since (str): Start of the window: an ISO 8601 date or datetime
            (2026-01-31, 2026-01-31T09:00:00Z; UTC unless an offset is given) or a
            relative age (36h, 7d, 2w). Defaults to "7d".
        until (Optional[str]): End of the window (exclusive), same formats. Defaults to now.
        labels (Optional[List[str]]): Label IDs or names a message must carry (all of
            them). Defaults to ["INBOX"].
        from_contains (Optional[str]): Case-insensitive text the From header must contain.
        to_contains (Optional[str]): Case-insensitive text the To header must contain.
        cc_contains (Optional[str]): Case-insensitive text the Cc header must contain.
        subject_contains (Optional[str]): Case-insensitive text the Subject must contain.
            All filters given must hold on the thread's newest labelled message.
        max_results (int): Stop once this many threads match, 1 to 100. Defaults to 25.
        scan_budget (int): Most threads to consider in this call, 1 to 150. Defaults to 100.
        page_token (Optional[str]): Token from a previous response to continue the scan.

    Returns:
        str: Per thread: thread ID, subject, from, to, cc and date of the latest
        message, labels, message count, whether the latest message is from the
        account owner, and a Gmail link. If the scan stopped early (max_results,
        scan budget, quota share or Gmail's rate limit) it says so and gives a page
        token; results found before a rate limit are still returned.
    """
    _validate_limits(max_results, scan_budget)
    since_time = parse_time(since, "since")
    until_time = parse_time(until, "until") if until else None
    pacer = QuotaPacer()
    try:
        label_names = await _load_label_names(service, pacer)
    except _RateLimited:
        return _rate_limited_before_scan("list_gmail_thread_headers", scan_budget)
    label_ids = [resolve_label(label, label_names) for label in labels or ["INBOX"]]

    scan = await scan_threads(
        service,
        label_ids=label_ids,
        since=since_time,
        until=until_time,
        owner_email=user_google_email,
        message_predicate=lambda message: headers_match(
            message, from_contains, to_contains, cc_contains, subject_contains
        ),
        thread_predicate=lambda summary: True,
        max_results=max_results,
        scan_budget=scan_budget,
        page_token=page_token,
        pacer=pacer,
        log_prefix="list_gmail_thread_headers",
    )
    heading = (
        f"Found {len(scan.matches)} threads in "
        f"{_label_text(label_ids, label_names)} {_format_window(since_time, until_time)}"
    )
    return _format_scan(
        scan,
        heading,
        label_names,
        user_google_email,
        "list_gmail_thread_headers",
        scan_budget,
        max_results,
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
    scan_budget: int = DEFAULT_SCAN_BUDGET,
    page_token: Optional[str] = None,
) -> str:
    """
    Lists Gmail threads whose latest message is not from the account owner.

    Headers only, for servers running at the gmail:metadata permission level. A
    thread is awaiting a reply when its most recent message (ignoring drafts, spam
    and trash) was sent by someone else and arrived at or after `since`. Mail the
    owner sent carries Gmail's SENT label, so replies sent from an alias count.

    Every thread considered costs Gmail quota (6,000 units a minute per user): 20
    units to read its newest labelled message, and 40 more to read the thread once
    that message is from someone else, and from sender_domains if given. A call
    considers at most scan_budget threads and returns a page_token to continue.
    For one sender in a busy inbox, a label a Gmail filter applies to that sender
    is far cheaper than paging through INBOX.

    Args:
        user_google_email (str): The user's Google email address. Required.
        since (str): Only threads whose latest message arrived at or after this
            time: an ISO 8601 date or datetime (2026-01-31, 2026-01-31T09:00:00Z;
            UTC unless an offset is given) or a relative age (36h, 7d, 2w).
        sender_domains (Optional[List[str]]): Only threads whose latest message is
            from one of these domains or their subdomains, e.g. ["acme.com"].
        label (Optional[str]): Label ID or name the thread's newest incoming message
            must carry. Defaults to INBOX.
        max_results (int): Stop once this many threads match, 1 to 100. Defaults to 25.
        scan_budget (int): Most threads to consider in this call, 1 to 150. Defaults to 100.
        page_token (Optional[str]): Token from a previous response to continue the scan.

    Returns:
        str: Per thread: thread ID, subject, from, to, cc and date of the latest
        message, labels, message count and a Gmail link. If the scan stopped early
        (max_results, scan budget, quota share or Gmail's rate limit) it says so and
        gives a page token; results found before a rate limit are still returned.
    """
    _validate_limits(max_results, scan_budget)
    since_time = parse_time(since, "since")
    domains = normalize_domains(sender_domains)
    pacer = QuotaPacer()
    try:
        label_names = await _load_label_names(service, pacer)
    except _RateLimited:
        return _rate_limited_before_scan("list_threads_awaiting_reply", scan_budget)
    label_id = resolve_label(label or "INBOX", label_names)

    def from_someone_awaited(message: Mapping[str, Any]) -> bool:
        if is_from_owner(message, user_google_email):
            return False
        return not domains or domain_matches(sender_domain(message["from"]), domains)

    scan = await scan_threads(
        service,
        label_ids=[label_id],
        since=since_time,
        until=None,
        owner_email=user_google_email,
        message_predicate=from_someone_awaited,
        thread_predicate=lambda summary: is_awaiting_reply(summary, domains),
        max_results=max_results,
        scan_budget=scan_budget,
        page_token=page_token,
        pacer=pacer,
        log_prefix="list_threads_awaiting_reply",
    )
    heading = (
        f"Found {len(scan.matches)} threads awaiting your reply in "
        f"{_label_text([label_id], label_names)} {_format_window(since_time, None)}"
    )
    if domains:
        heading += f" from {', '.join(domains)}"
    return _format_scan(
        scan,
        heading,
        label_names,
        user_google_email,
        "list_threads_awaiting_reply",
        scan_budget,
        max_results,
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
    pacer = QuotaPacer()
    try:
        label_names = await _load_label_names(service, pacer)
        thread = await _execute(
            partial(_thread_get_request, service, thread_id),
            QUOTA_UNITS["threads.get"],
            pacer,
        )
    except _RateLimited:
        return (
            f"Stopped early: Gmail rate limit; thread '{thread_id}' was not read. "
            "Wait a minute, then call get_gmail_thread_headers again."
        )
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
