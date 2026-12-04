"""Tests for the headers-only Gmail tools used at the gmail:metadata level.

All Gmail responses come from ``fixtures/metadata_threads.json``; no live calls.
Every fixture message carries a snippet, body data, an attachment part and
headers outside the allowlist, each tagged MUST-NOT-LEAK.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from auth.scopes import GMAIL_METADATA_SCOPE
from core.utils import UserInputError
from gmail import gmail_metadata_tools as tools
from gmail.gmail_metadata_tools import (
    get_gmail_thread_headers,
    is_awaiting_reply,
    list_gmail_thread_headers,
    list_threads_awaiting_reply,
    message_headers,
    parse_time,
    summarize_thread,
    thread_matches,
)

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "metadata_threads.json").read_text()
)
OWNER = FIXTURE["owner"]
SINCE = "2026-11-25"
LEAK_MARKER = "MUST-NOT-LEAK"


def _unwrap(tool):
    """Unwrap FunctionTool + decorators to the original async function."""
    fn = tool.fn if hasattr(tool, "fn") else tool
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


class _Request:
    def __init__(self, result):
        self._result = result

    def execute(self):
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


class _FakeBatch:
    def __init__(self, callback):
        self._callback = callback
        self._requests = []

    def add(self, request, request_id):
        self._requests.append((request_id, request))

    def execute(self):
        for request_id, request in self._requests:
            try:
                self._callback(request_id, request.execute(), None)
            except Exception as exc:
                self._callback(request_id, None, exc)


class FakeGmail:
    """Replays the fixture and records the arguments of every API call."""

    def __init__(self, *, thread_errors=None, batch_error=None):
        self.thread_errors = thread_errors or {}
        self.batch_error = batch_error
        self.list_calls = []
        self.get_calls = []
        self.label_calls = []

    def users(self):
        return self

    def labels(self):
        return _Labels(self)

    def threads(self):
        return _Threads(self)

    def new_batch_http_request(self, callback):
        if self.batch_error:
            raise self.batch_error
        return _FakeBatch(callback)


class _Labels:
    def __init__(self, gmail):
        self._gmail = gmail

    def list(self, **kwargs):
        self._gmail.label_calls.append(kwargs)
        return _Request(FIXTURE["labels_list"])


class _Threads:
    def __init__(self, gmail):
        self._gmail = gmail

    def list(self, **kwargs):
        self._gmail.list_calls.append(kwargs)
        return _Request(FIXTURE["threads_list"][kwargs.get("pageToken", "")])

    def get(self, **kwargs):
        self._gmail.get_calls.append(kwargs)
        thread_id = kwargs["id"]
        return _Request(
            self._gmail.thread_errors.get(thread_id)
            or FIXTURE["threads_get"][thread_id]
        )


@pytest.fixture(autouse=True)
def _no_delays(monkeypatch):
    monkeypatch.setattr(tools, "REQUEST_DELAY", 0)


def _thread(thread_id):
    return FIXTURE["threads_get"][thread_id]


def _thread_ids(output):
    return [
        line.split("Thread ID: ")[1]
        for line in output.splitlines()
        if "Thread ID: " in line
    ]


# --- Snippet and body stripping ------------------------------------------------


def test_fixture_messages_carry_the_content_that_must_be_stripped():
    message = _thread("t-invoice")["messages"][0]
    assert LEAK_MARKER in message["snippet"]
    assert message["payload"]["body"]["data"]
    assert message["payload"]["parts"][0]["body"]["attachmentId"]


def test_message_headers_keeps_only_the_allowlist():
    projected = message_headers(_thread("t-invoice")["messages"][0])

    assert projected == {
        "id": "m-inv-1",
        "thread_id": "t-invoice",
        "label_ids": ["INBOX", "Label_7"],
        "internal_date_ms": 1795878000000,
        "from": "Dana Reyes <dana@acme.example>",
        "to": "owner@example.com",
        "cc": "ap@acme.example",
        "subject": "Q4 invoice",
        "date": "Sat, 28 Nov 2026 15:00:00 +0000",
    }


def test_message_headers_never_copies_a_snippet_even_when_it_is_the_only_field():
    projected = message_headers({"id": "m1", "snippet": "secret preview"})

    assert "snippet" not in projected
    assert "secret preview" not in json.dumps(projected)


def test_summarize_thread_carries_no_snippet_body_or_extra_header():
    for thread in FIXTURE["threads_get"].values():
        summary = summarize_thread(thread, OWNER)
        assert LEAK_MARKER not in json.dumps(summary)
        assert "snippet" not in json.dumps(summary)


@pytest.mark.asyncio
async def test_tool_outputs_never_contain_snippets_bodies_or_other_headers():
    outputs = [
        await _unwrap(list_gmail_thread_headers)(
            FakeGmail(), user_google_email=OWNER, since="2026-01-01"
        ),
        await _unwrap(list_threads_awaiting_reply)(
            FakeGmail(), user_google_email=OWNER, since="2026-01-01"
        ),
        await _unwrap(get_gmail_thread_headers)(
            FakeGmail(), thread_id="t-invoice", user_google_email=OWNER
        ),
    ]

    for output in outputs:
        assert "Q4 invoice" in output  # the fixture really was read
        assert LEAK_MARKER not in output
        assert "snippet" not in output.lower()
        assert "X-Secret-Token" not in output
        assert "Received" not in output


# --- What is sent to Gmail -------------------------------------------------------


@pytest.mark.asyncio
async def test_requests_use_labels_and_metadata_format_never_a_query():
    gmail = FakeGmail()

    await _unwrap(list_gmail_thread_headers)(
        gmail, user_google_email=OWNER, since=SINCE, from_contains="dana"
    )

    assert gmail.list_calls
    for call in gmail.list_calls:
        assert "q" not in call
        assert call["labelIds"] == ["INBOX"]
        assert "snippet" not in call["fields"]
    assert gmail.get_calls
    for call in gmail.get_calls:
        assert call["format"] == "metadata"
        assert call["metadataHeaders"] == ["From", "To", "Cc", "Subject", "Date"]
        assert "snippet" not in call["fields"]
        assert "body" not in call["fields"]


def test_tools_require_only_the_metadata_scope():
    for tool in (
        list_gmail_thread_headers,
        list_threads_awaiting_reply,
        get_gmail_thread_headers,
    ):
        fn = tool.fn if hasattr(tool, "fn") else tool
        assert fn._required_google_scopes == [GMAIL_METADATA_SCOPE]


# --- Thread summary ------------------------------------------------------------------


def test_summarize_thread_reports_the_latest_message_and_counts():
    summary = summarize_thread(_thread("t-invoice"), OWNER)

    assert summary["thread_id"] == "t-invoice"
    assert summary["message_count"] == 3
    assert summary["subject"] == "Re: Q4 invoice"
    assert summary["from"] == "Dana Reyes <dana@acme.example>"
    assert summary["cc"] == "ap@acme.example"
    assert summary["label_ids"] == ["INBOX", "Label_7", "SENT", "UNREAD"]
    assert summary["latest_from_owner"] is False


def test_summarize_thread_ignores_drafts_when_finding_the_latest_message():
    summary = summarize_thread(_thread("t-contract"), OWNER)

    assert summary["message_count"] == 1
    assert summary["subject"] == "Contract draft"
    assert summary["latest_from_owner"] is False
    assert "DRAFT" not in summary["label_ids"]


def test_summarize_thread_returns_none_without_conversation_messages():
    draft_only = {"id": "t", "messages": [_thread("t-contract")["messages"][1]]}

    assert summarize_thread(draft_only, OWNER) is None


def test_latest_from_owner_uses_the_from_address_without_a_sent_label():
    thread = {
        "id": "t",
        "messages": [
            {
                "id": "m",
                "labelIds": ["INBOX"],
                "internalDate": "1",
                "payload": {
                    "headers": [{"name": "From", "value": "Me <OWNER@Example.com>"}]
                },
            }
        ],
    }

    assert summarize_thread(thread, OWNER)["latest_from_owner"] is True


# --- Local filtering -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({}, True),
        ({"from_contains": "DANA@ACME"}, True),
        ({"from_contains": "Reyes"}, True),
        ({"from_contains": "sam@friends.example"}, False),
        ({"to_contains": "dana@acme.example"}, True),
        ({"cc_contains": "ap@acme"}, True),
        ({"cc_contains": "nobody"}, False),
        ({"subject_contains": "q4 INVOICE"}, True),
        ({"subject_contains": "lunch"}, False),
        # Both filters must hold on the same message: Dana never sent to Dana.
        ({"from_contains": "dana", "to_contains": "dana"}, False),
        ({"from_contains": "dana", "cc_contains": "ap@"}, True),
        ({"from_contains": "   "}, True),
    ],
)
def test_thread_matches_filters_on_headers_locally(filters, expected):
    summary = summarize_thread(_thread("t-invoice"), OWNER)

    assert thread_matches(summary, **filters) is expected


@pytest.mark.asyncio
async def test_list_filters_by_sender_and_date_window():
    output = await _unwrap(list_gmail_thread_headers)(
        FakeGmail(), user_google_email=OWNER, since=SINCE, from_contains="acme.example"
    )

    assert _thread_ids(output) == ["t-invoice"]
    assert "Found 1 threads in INBOX since 2026-11-25 00:00 UTC" in output
    assert "Labels: INBOX, Clients/Acme, SENT, UNREAD" in output
    assert "Messages: 3" in output
    assert "Latest message from you: no" in output


@pytest.mark.asyncio
async def test_list_returns_every_thread_in_the_window_newest_first():
    output = await _unwrap(list_gmail_thread_headers)(
        FakeGmail(), user_google_email=OWNER, since=SINCE
    )

    assert _thread_ids(output) == ["t-alias", "t-contract", "t-lunch", "t-invoice"]


@pytest.mark.asyncio
async def test_until_excludes_newer_threads():
    output = await _unwrap(list_gmail_thread_headers)(
        FakeGmail(), user_google_email=OWNER, since=SINCE, until="2026-12-01"
    )

    assert _thread_ids(output) == ["t-lunch", "t-invoice"]


@pytest.mark.asyncio
async def test_scan_stops_at_the_first_page_older_than_the_window():
    gmail = FakeGmail()

    await _unwrap(list_gmail_thread_headers)(
        gmail, user_google_email=OWNER, since=SINCE
    )

    assert [call.get("pageToken") for call in gmail.list_calls] == [None, "page-2"]
    assert "t-ancient" not in [call["id"] for call in gmail.get_calls]


@pytest.mark.asyncio
async def test_max_results_returns_whole_pages_and_a_token_to_continue():
    gmail = FakeGmail()

    output = await _unwrap(list_gmail_thread_headers)(
        gmail, user_google_email=OWNER, since="2026-01-01", max_results=1
    )

    assert _thread_ids(output) == ["t-alias", "t-contract", "t-lunch", "t-invoice"]
    assert "page_token='page-2'" in output
    assert len(gmail.list_calls) == 1

    rest = await _unwrap(list_gmail_thread_headers)(
        FakeGmail(),
        user_google_email=OWNER,
        since="2026-01-01",
        page_token="page-2",
        max_results=500,
    )
    assert _thread_ids(rest) == ["t-old", "t-older", "t-ancient"]
    assert "page_token" not in rest


@pytest.mark.asyncio
async def test_label_can_be_given_by_name():
    gmail = FakeGmail()

    await _unwrap(list_gmail_thread_headers)(
        gmail, user_google_email=OWNER, since=SINCE, labels=["inbox", "clients/acme"]
    )

    assert gmail.list_calls[0]["labelIds"] == ["INBOX", "Label_7"]


@pytest.mark.asyncio
async def test_unknown_label_lists_the_available_ones():
    with pytest.raises(UserInputError, match="Unknown Gmail label 'Nope'") as error:
        await _unwrap(list_gmail_thread_headers)(
            FakeGmail(), user_google_email=OWNER, labels=["Nope"]
        )

    assert "Clients/Acme" in str(error.value)


@pytest.mark.asyncio
async def test_empty_result_says_so():
    output = await _unwrap(list_gmail_thread_headers)(
        FakeGmail(), user_google_email=OWNER, since=SINCE, subject_contains="zzz"
    )

    assert output.startswith("Found 0 threads in INBOX")
    assert "none (scanned 6 threads)" in output


# --- Awaiting reply --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("thread_id", "expected"),
    [
        ("t-invoice", True),  # they wrote last, after the owner's earlier reply
        ("t-lunch", False),  # the owner replied last
        ("t-contract", True),  # the owner only drafted a reply
        ("t-alias", False),  # the owner replied from an alias (SENT label)
    ],
)
def test_is_awaiting_reply(thread_id, expected):
    summary = summarize_thread(_thread(thread_id), OWNER)

    assert is_awaiting_reply(summary) is expected


@pytest.mark.parametrize(
    ("domains", "expected"),
    [
        (["partner.example"], True),  # subdomain of a wanted domain
        (["legal.partner.example"], True),
        (["@Partner.Example "], True),
        (["acme.example"], False),
        (["ner.example"], False),  # a suffix that is not a domain boundary
        ([], True),
        (["  "], True),
    ],
)
def test_is_awaiting_reply_limits_to_sender_domains(domains, expected):
    summary = summarize_thread(_thread("t-contract"), OWNER)

    assert is_awaiting_reply(summary, domains) is expected


@pytest.mark.asyncio
async def test_list_threads_awaiting_reply():
    gmail = FakeGmail()

    output = await _unwrap(list_threads_awaiting_reply)(
        gmail, user_google_email=OWNER, since=SINCE
    )

    assert _thread_ids(output) == ["t-contract", "t-invoice"]
    assert output.startswith(
        "Found 2 threads awaiting your reply in INBOX since 2026-11-25 00:00 UTC"
    )
    assert "Latest message from you: yes" not in output
    assert gmail.list_calls[0]["labelIds"] == ["INBOX"]
    assert all("q" not in call for call in gmail.list_calls)


@pytest.mark.asyncio
async def test_list_threads_awaiting_reply_by_domain_and_label():
    gmail = FakeGmail()

    output = await _unwrap(list_threads_awaiting_reply)(
        gmail,
        user_google_email=OWNER,
        since=SINCE,
        sender_domains=["acme.example"],
        label="Clients/Acme",
    )

    assert _thread_ids(output) == ["t-invoice"]
    assert "from acme.example" in output.splitlines()[0]
    assert gmail.list_calls[0]["labelIds"] == ["Label_7"]


@pytest.mark.asyncio
async def test_awaiting_reply_excludes_threads_older_than_since():
    output = await _unwrap(list_threads_awaiting_reply)(
        FakeGmail(), user_google_email=OWNER, since="2026-12-01T00:00:00Z"
    )

    assert _thread_ids(output) == ["t-contract"]


# --- Single thread --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_gmail_thread_headers_lists_each_message():
    output = await _unwrap(get_gmail_thread_headers)(
        FakeGmail(), thread_id="t-contract", user_google_email=OWNER
    )

    assert "Thread ID: t-contract" in output
    assert "Messages: 1" in output
    assert "1. Message ID: m-con-1" in output
    assert "2. Message ID: m-con-2 [DRAFT, not counted]" in output
    assert "From: Lee Tanaka <lee@legal.partner.example>" in output
    assert "Latest message from you: no" in output


# --- Failures --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_batch_failure_falls_back_to_sequential_fetches():
    gmail = FakeGmail(batch_error=RuntimeError("batch endpoint down"))

    output = await _unwrap(list_threads_awaiting_reply)(
        gmail, user_google_email=OWNER, since=SINCE
    )

    assert _thread_ids(output) == ["t-contract", "t-invoice"]


@pytest.mark.asyncio
async def test_unreadable_thread_is_reported_not_dropped_silently():
    gmail = FakeGmail(thread_errors={"t-invoice": ValueError("not retryable")})

    output = await _unwrap(list_threads_awaiting_reply)(
        gmail, user_google_email=OWNER, since=SINCE
    )

    assert _thread_ids(output) == ["t-contract"]
    assert "1 threads could not be read and were skipped" in output


# --- Time parsing ----------------------------------------------------------------------

NOW = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-11-25", datetime(2026, 11, 25, tzinfo=timezone.utc)),
        ("2026-11-25T09:30:00Z", datetime(2026, 11, 25, 9, 30, tzinfo=timezone.utc)),
        ("2026-11-25T09:30:00", datetime(2026, 11, 25, 9, 30, tzinfo=timezone.utc)),
        (
            "2026-11-25T09:30:00+02:00",
            datetime(2026, 11, 25, 7, 30, tzinfo=timezone.utc),
        ),
        ("36h", datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc)),
        ("7d", datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)),
        (" 2W ", datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)),
    ],
)
def test_parse_time(value, expected):
    assert parse_time(value, "since", now=NOW) == expected


@pytest.mark.parametrize("value", ["", "yesterday", "7", "newer_than:7d", "7m"])
def test_parse_time_rejects_other_formats(value):
    with pytest.raises(UserInputError, match="Invalid 'since' value"):
        parse_time(value, "since", now=NOW)


@pytest.mark.asyncio
@pytest.mark.parametrize("max_results", [0, -1, 501])
async def test_max_results_is_bounded(max_results):
    with pytest.raises(UserInputError, match="max_results must be between"):
        await _unwrap(list_gmail_thread_headers)(
            FakeGmail(), user_google_email=OWNER, max_results=max_results
        )
