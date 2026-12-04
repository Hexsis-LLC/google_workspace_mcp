"""Tests for the headers-only Gmail tools used at the gmail:metadata level.

Gmail is replaced by ``metadata_fakes.FakeGmail``; no live calls. Every fixture
message carries a snippet, body data, an attachment part and headers outside
the allowlist, each tagged MUST-NOT-LEAK.
"""

import json
import re
from datetime import datetime, timedelta, timezone

import pytest

from auth.scopes import GMAIL_METADATA_SCOPE
from core.utils import UserInputError
from gmail import gmail_metadata_tools as tools
from gmail.gmail_metadata_tools import (
    get_gmail_thread_headers,
    headers_match,
    is_awaiting_reply,
    list_gmail_thread_headers,
    list_threads_awaiting_reply,
    message_headers,
    parse_time,
    summarize_thread,
)
from tests.gmail.metadata_fakes import (
    FIXTURE,
    NOW,
    OWNER,
    FakeGmail,
    busy_inbox,
    http_error,
    rate_limit_error,
)

SINCE = "2026-11-25"
TWO_WEEKS_AGO = (NOW - timedelta(days=14)).isoformat()
LEAK_MARKER = "MUST-NOT-LEAK"
BACKOFFS = [1.25, 2.25, 4.25]


def _unwrap(tool):
    """Unwrap FunctionTool + decorators to the original async function."""
    fn = tool.fn if hasattr(tool, "fn") else tool
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


list_headers = _unwrap(list_gmail_thread_headers)
awaiting_reply = _unwrap(list_threads_awaiting_reply)
thread_headers = _unwrap(get_gmail_thread_headers)


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    """Record every sleep instead of waiting, and pin the backoff jitter.

    ``sleeps`` lists all of them; ``sleeps.backoffs`` only the retry backoffs.
    """
    recorded = _Sleeps()
    backoff_delay = tools._backoff_delay

    async def record(seconds):
        recorded.append(round(seconds, 2))

    def record_backoff(attempt):
        recorded.backoffs.append(backoff_delay(attempt))
        return recorded.backoffs[-1]

    monkeypatch.setattr(tools, "_sleep", record)
    monkeypatch.setattr(tools, "_backoff_delay", record_backoff)
    monkeypatch.setattr(tools.random, "uniform", lambda low, high: 0.25)
    return recorded


class _Sleeps(list):
    def __init__(self):
        super().__init__()
        self.backoffs = []


def _thread(thread_id):
    return FIXTURE["threads_get"][thread_id]


def _thread_ids(output):
    return [
        line.split("Thread ID: ")[1]
        for line in output.splitlines()
        if "Thread ID: " in line
    ]


def _page_token(output):
    found = re.search(r"page_token='([^']*)'", output)
    return found[1] if found else None


async def _all_pages(tool, mailbox, **kwargs):
    """Follow page tokens to the end. Returns (thread IDs, outputs, fakes)."""
    thread_ids, outputs, fakes = [], [], []
    token = None
    while True:
        gmail = FakeGmail(mailbox)
        output = await tool(gmail, user_google_email=OWNER, page_token=token, **kwargs)
        thread_ids.extend(_thread_ids(output))
        outputs.append(output)
        fakes.append(gmail)
        token = _page_token(output)
        if token is None:
            return thread_ids, outputs, fakes
        assert len(outputs) < 50, "paging does not terminate"


def _awaiting_from(mailbox, domain, since):
    """Brute-force answer: threads awaiting a reply to *domain*, newest first."""
    since_ms = since.timestamp() * 1000
    summaries = [summarize_thread(thread, OWNER) for thread in mailbox.values()]
    matches = [
        summary
        for summary in summaries
        if summary["latest_internal_date_ms"] >= since_ms
        and is_awaiting_reply(summary, [domain])
    ]
    matches.sort(key=lambda summary: summary["latest_internal_date_ms"], reverse=True)
    return [summary["thread_id"] for summary in matches]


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
        await list_headers(FakeGmail(), user_google_email=OWNER, since="2026-01-01"),
        await awaiting_reply(FakeGmail(), user_google_email=OWNER, since="2026-01-01"),
        await thread_headers(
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

    await list_headers(
        gmail, user_google_email=OWNER, since=SINCE, from_contains="dana"
    )

    assert {method for method, _ in gmail.calls} == {
        "labels.list",
        "messages.list",
        "messages.get",
        "threads.get",
    }
    for call in gmail.kwargs("messages.list"):
        assert "q" not in call
        assert call["labelIds"] == ["INBOX"]
        assert call["fields"] == "nextPageToken,messages(id,threadId)"
    for call in gmail.kwargs("messages.get") + gmail.kwargs("threads.get"):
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
        ({"to_contains": "owner@example.com"}, True),
        ({"cc_contains": "ap@acme"}, True),
        ({"cc_contains": "nobody"}, False),
        ({"subject_contains": "q4 INVOICE"}, True),
        ({"subject_contains": "lunch"}, False),
        ({"from_contains": "dana", "to_contains": "dana"}, False),
        ({"from_contains": "dana", "cc_contains": "ap@"}, True),
        ({"from_contains": "   "}, True),
    ],
)
def test_headers_match_filters_on_headers_locally(filters, expected):
    newest = message_headers(_thread("t-invoice")["messages"][2])

    assert headers_match(newest, **filters) is expected


@pytest.mark.asyncio
async def test_list_filters_by_sender_and_date_window():
    output = await list_headers(
        FakeGmail(), user_google_email=OWNER, since=SINCE, from_contains="acme.example"
    )

    assert _thread_ids(output) == ["t-invoice"]
    assert "Found 1 threads in INBOX since 2026-11-25 00:00 UTC" in output
    assert "Labels: INBOX, Clients/Acme, SENT, UNREAD" in output
    assert "Messages: 3" in output
    assert "Latest message from you: no" in output


@pytest.mark.asyncio
async def test_list_returns_every_thread_in_the_window_newest_first():
    output = await list_headers(FakeGmail(), user_google_email=OWNER, since=SINCE)

    assert _thread_ids(output) == ["t-contract", "t-alias", "t-invoice", "t-lunch"]
    assert "page_token" not in output


@pytest.mark.asyncio
async def test_until_excludes_threads_with_newer_mail():
    output = await list_headers(
        FakeGmail(), user_google_email=OWNER, since=SINCE, until="2026-12-01"
    )

    assert _thread_ids(output) == ["t-alias", "t-invoice", "t-lunch"]


@pytest.mark.asyncio
async def test_labels_can_be_given_by_name():
    gmail = FakeGmail()

    output = await list_headers(
        gmail, user_google_email=OWNER, since=SINCE, labels=["inbox", "clients/acme"]
    )

    assert gmail.kwargs("messages.list")[0]["labelIds"] == ["INBOX", "Label_7"]
    assert _thread_ids(output) == ["t-invoice"]


@pytest.mark.asyncio
async def test_unknown_label_lists_the_available_ones():
    with pytest.raises(UserInputError, match="Unknown Gmail label 'Nope'") as error:
        await list_headers(FakeGmail(), user_google_email=OWNER, labels=["Nope"])

    assert "Clients/Acme" in str(error.value)


@pytest.mark.asyncio
async def test_empty_result_says_so():
    output = await list_headers(
        FakeGmail(), user_google_email=OWNER, since=SINCE, subject_contains="zzz"
    )

    assert output.startswith("Found 0 threads in INBOX")
    assert "none (scanned 7 threads" in output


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

    output = await awaiting_reply(gmail, user_google_email=OWNER, since=SINCE)

    assert _thread_ids(output) == ["t-contract", "t-invoice"]
    assert output.startswith(
        "Found 2 threads awaiting your reply in INBOX since 2026-11-25 00:00 UTC"
    )
    assert "Latest message from you: yes" not in output
    assert gmail.kwargs("messages.list")[0]["labelIds"] == ["INBOX"]


@pytest.mark.asyncio
async def test_list_threads_awaiting_reply_by_domain_and_label():
    gmail = FakeGmail()

    output = await awaiting_reply(
        gmail,
        user_google_email=OWNER,
        since=SINCE,
        sender_domains=["acme.example"],
        label="Clients/Acme",
    )

    assert _thread_ids(output) == ["t-invoice"]
    assert "from acme.example" in output.splitlines()[0]
    assert gmail.kwargs("messages.list")[0]["labelIds"] == ["Label_7"]


@pytest.mark.asyncio
async def test_awaiting_reply_excludes_threads_older_than_since():
    output = await awaiting_reply(
        FakeGmail(), user_google_email=OWNER, since="2026-12-01T00:00:00Z"
    )

    assert _thread_ids(output) == ["t-contract"]


# --- Cheap domain filtering -----------------------------------------------------------


@pytest.mark.asyncio
async def test_domain_filter_reads_whole_threads_only_for_matching_senders():
    gmail = FakeGmail()

    output = await awaiting_reply(
        gmail, user_google_email=OWNER, since=SINCE, sender_domains=["acme.example"]
    )

    assert _thread_ids(output) == ["t-invoice"]
    # One message read per thread, newest labelled message only, never a repeat.
    assert gmail.ids("messages.get") == [
        "m-con-1",
        "m-alias-1",
        "m-inv-3",
        "m-lunch-1",
        "m-old-1",
        "m-older-1",
        "m-ancient-1",
    ]
    assert gmail.ids("threads.get") == ["t-invoice"]


@pytest.mark.asyncio
async def test_reported_quota_cost_matches_what_gmail_was_charged():
    gmail = FakeGmail()

    output = await awaiting_reply(
        gmail, user_google_email=OWNER, since=SINCE, sender_domains=["acme.example"]
    )

    # labels.list 1 + messages.list 5 + 7 message reads at 20 + 1 thread read at 40
    assert gmail.units == 186
    assert "(scanned 7 threads, about 186 Gmail quota units)" in output


@pytest.mark.asyncio
async def test_two_week_one_domain_query_on_a_busy_inbox():
    """840 threads in the window, 21 from the domain, 16 of them unanswered."""
    mailbox = busy_inbox(NOW)
    expected = _awaiting_from(mailbox, "acme.example", NOW - timedelta(days=14))
    assert len(expected) == 16

    thread_ids, outputs, fakes = await _all_pages(
        awaiting_reply,
        mailbox,
        since=TWO_WEEKS_AGO,
        sender_domains=["acme.example"],
        max_results=100,
    )

    assert thread_ids == expected
    # No call spends more than its share of the minute's quota...
    assert max(gmail.units for gmail in fakes) <= tools.QUOTA_UNITS_PER_CALL
    # ...every thread costs one message read, and only the domain's threads a
    # thread read as well.
    # (plus the five older messages that end the scan, and at most one message
    # re-read where a call resumes inside a thread).
    message_reads = sum(gmail.count("messages.get") for gmail in fakes)
    assert 845 <= message_reads <= 845 + len(outputs)
    assert 21 <= sum(gmail.count("threads.get") for gmail in fakes) <= 23
    assert len(outputs) == 9


@pytest.mark.asyncio
async def test_domain_filter_stops_at_max_results():
    mailbox = busy_inbox(NOW, domain_every=3)
    gmail = FakeGmail(mailbox)

    output = await awaiting_reply(
        gmail,
        user_google_email=OWNER,
        since=TWO_WEEKS_AGO,
        sender_domains=["acme.example"],
        max_results=2,
    )

    assert _thread_ids(output) == ["b-00003", "b-00006"]
    assert "Stopped at max_results=2" in output
    assert gmail.count("messages.get") <= 10  # the first batch, nothing after it


# --- Stopping and resuming -------------------------------------------------------------


@pytest.mark.asyncio
async def test_scan_stops_once_messages_are_older_than_since():
    mailbox = busy_inbox(NOW)
    gmail = FakeGmail(mailbox)

    output = await list_headers(
        gmail,
        user_google_email=OWNER,
        since=(NOW - timedelta(hours=8)).isoformat(),
        from_contains="nobody",
    )

    # 20 threads in the window; five older messages in a row end the scan at the
    # close of their batch.
    scanned = int(re.search(r"none \(scanned (\d+) threads", output)[1])
    assert 25 <= scanned <= 34
    assert "page_token" not in output
    assert gmail.count("messages.get") == scanned  # of 1,260 threads
    assert gmail.count("messages.list") == 1


@pytest.mark.asyncio
async def test_max_results_stops_exactly_and_the_token_resumes_without_gaps():
    thread_ids, outputs, _ = await _all_pages(
        list_headers, FIXTURE["threads_get"], since=SINCE, max_results=1
    )

    assert thread_ids == ["t-contract", "t-alias", "t-invoice", "t-lunch"]
    assert all(len(_thread_ids(output)) <= 1 for output in outputs)
    assert "Stopped at max_results=1; more threads may match." in outputs[0]


@pytest.mark.asyncio
async def test_scan_budget_bounds_a_call_and_the_token_continues():
    mailbox = busy_inbox(NOW)
    gmail = FakeGmail(mailbox)

    output = await awaiting_reply(
        gmail,
        user_google_email=OWNER,
        since=TWO_WEEKS_AGO,
        sender_domains=["acme.example"],
        scan_budget=20,
    )

    assert "Stopped at the scan budget: 20 threads scanned" in output
    assert gmail.count("messages.get") == 20
    token = _page_token(output)

    rest = await awaiting_reply(
        FakeGmail(mailbox),
        user_google_email=OWNER,
        since=TWO_WEEKS_AGO,
        sender_domains=["acme.example"],
        scan_budget=30,
        page_token=token,
    )
    # Threads 20 to 49 follow; 41 is the domain's.
    assert _thread_ids(rest) == ["b-00041"]


@pytest.mark.asyncio
async def test_default_scan_budget_is_one_hundred_threads():
    gmail = FakeGmail(busy_inbox(NOW))

    output = await awaiting_reply(
        gmail,
        user_google_email=OWNER,
        since=TWO_WEEKS_AGO,
        sender_domains=["acme.example"],
    )

    assert "Stopped at the scan budget: 100 threads scanned" in output
    assert gmail.count("messages.get") == 100


@pytest.mark.asyncio
async def test_call_stops_at_its_share_of_the_minutes_quota():
    """Every thread needs both reads here, 60 units each, and none matches."""
    gmail = FakeGmail(busy_inbox(NOW, reply_every=1))

    output = await awaiting_reply(
        gmail, user_google_email=OWNER, since=TWO_WEEKS_AGO, scan_budget=150
    )

    assert "Stopped after spending half of Gmail's quota for the minute" in output
    scanned = int(re.search(r"(\d+) of 150 threads scanned", output)[1])
    assert 50 <= scanned <= 60
    assert tools.QUOTA_UNITS_PER_CALL <= gmail.units <= tools.QUOTA_UNITS_PER_CALL + 600
    assert _page_token(output)


@pytest.mark.asyncio
async def test_thread_is_judged_once_even_when_a_resume_lands_inside_it():
    """Thread 0 has two inbox messages; the token lands between them."""
    mailbox = busy_inbox(NOW)

    thread_ids, _, _ = await _all_pages(
        list_headers,
        mailbox,
        since=(NOW - timedelta(hours=2)).isoformat(),
        max_results=1,
    )

    assert thread_ids == ["b-00000", "b-00001", "b-00002", "b-00003", "b-00004"]


# --- Rate limits -------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [403, 429])
async def test_rate_limited_read_is_retried_with_backoff_and_jitter(status, sleeps):
    gmail = FakeGmail(
        failures={
            ("messages.get", "m-inv-3"): [
                rate_limit_error(status),
                rate_limit_error(status),
            ]
        }
    )

    output = await awaiting_reply(gmail, user_google_email=OWNER, since=SINCE)

    assert _thread_ids(output) == ["t-contract", "t-invoice"]
    assert "Stopped early" not in output
    assert sleeps.backoffs == BACKOFFS[:2]
    # Only the refused message is asked for again.
    assert gmail.count("messages.get", "m-inv-3") == 3
    assert gmail.count("messages.get", "m-con-1") == 1
    assert gmail.batch_sizes[:3] == [7, 1, 1]


@pytest.mark.asyncio
async def test_rate_limit_returns_partial_results_with_a_clear_note(sleeps):
    refusals = [rate_limit_error() for _ in range(tools.RATE_LIMIT_RETRIES + 1)]
    gmail = FakeGmail(failures={("threads.get", "t-invoice"): refusals})

    output = await awaiting_reply(gmail, user_google_email=OWNER, since=SINCE)

    # t-contract was found before Gmail refused; it is returned, not discarded.
    assert _thread_ids(output) == ["t-contract"]
    assert (
        "Stopped early: Gmail rate limit; 2 of 100 threads scanned. "
        "The results above are partial." in output
    )
    assert sleeps.backoffs == BACKOFFS
    assert gmail.count("threads.get", "t-invoice") == 4

    resumed = await awaiting_reply(
        FakeGmail(),
        user_google_email=OWNER,
        since=SINCE,
        page_token=_page_token(output),
    )
    assert _thread_ids(resumed) == ["t-invoice"]


@pytest.mark.asyncio
async def test_exhausted_quota_mid_scan_keeps_what_was_found():
    mailbox = busy_inbox(NOW, domain_every=3)
    since = NOW - timedelta(days=14)
    expected = _awaiting_from(mailbox, "acme.example", since)[:20]
    gmail = FakeGmail(mailbox, quota_units=700)

    output = await awaiting_reply(
        gmail,
        user_google_email=OWNER,
        since=since.isoformat(),
        sender_domains=["acme.example"],
    )

    found = _thread_ids(output)
    assert found and found == expected[: len(found)]
    scanned = int(re.search(r"rate limit; (\d+) of 100 threads scanned", output)[1])
    assert 0 < scanned < 100

    resumed = await awaiting_reply(
        FakeGmail(mailbox),
        user_google_email=OWNER,
        since=since.isoformat(),
        sender_domains=["acme.example"],
        page_token=_page_token(output),
        max_results=20 - len(found),
    )
    assert found + _thread_ids(resumed) == expected


@pytest.mark.asyncio
async def test_rate_limited_listing_stops_with_the_note_not_an_error(sleeps):
    refusals = [rate_limit_error() for _ in range(tools.RATE_LIMIT_RETRIES + 1)]
    gmail = FakeGmail(failures={("messages.list", None): refusals})

    output = await awaiting_reply(gmail, user_google_email=OWNER, since=SINCE)

    assert "Stopped early: Gmail rate limit; 0 of 100 threads scanned." in output
    assert _page_token(output) == "0:"
    assert sleeps.backoffs == BACKOFFS


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", [list_headers, awaiting_reply])
async def test_rate_limited_label_lookup_stops_with_the_note(tool):
    refusals = [rate_limit_error() for _ in range(tools.RATE_LIMIT_RETRIES + 1)]
    gmail = FakeGmail(failures={("labels.list", None): refusals})

    output = await tool(gmail, user_google_email=OWNER, since=SINCE)

    assert output.startswith("Stopped early: Gmail rate limit; 0 of 100 threads")


@pytest.mark.asyncio
async def test_rate_limited_single_thread_read_says_so():
    refusals = [rate_limit_error() for _ in range(tools.RATE_LIMIT_RETRIES + 1)]
    gmail = FakeGmail(failures={("threads.get", "t-invoice"): refusals})

    output = await thread_headers(gmail, thread_id="t-invoice", user_google_email=OWNER)

    assert output.startswith("Stopped early: Gmail rate limit; thread 't-invoice'")


@pytest.mark.asyncio
async def test_rate_limited_batch_endpoint_stops_with_the_note(sleeps):
    gmail = FakeGmail(batch_error=rate_limit_error(429))

    output = await awaiting_reply(gmail, user_google_email=OWNER, since=SINCE)

    assert "Stopped early: Gmail rate limit; 0 of 100 threads scanned." in output
    assert sleeps.backoffs == BACKOFFS


@pytest.mark.asyncio
async def test_server_error_is_retried(sleeps):
    gmail = FakeGmail(failures={("threads.get", "t-invoice"): [http_error(503)]})

    output = await awaiting_reply(gmail, user_google_email=OWNER, since=SINCE)

    assert _thread_ids(output) == ["t-contract", "t-invoice"]
    assert sleeps.backoffs == BACKOFFS[:1]


@pytest.mark.asyncio
async def test_other_errors_are_not_mistaken_for_a_rate_limit(sleeps):
    """A 403 for the scope, or a deleted thread, is not retried."""
    gmail = FakeGmail(
        failures={
            ("threads.get", "t-invoice"): [
                http_error(403, "Metadata scope doesn't allow format FULL")
            ],
            ("messages.get", "m-lunch-1"): [http_error(404, "Not Found")],
        }
    )

    output = await awaiting_reply(gmail, user_google_email=OWNER, since=SINCE)

    assert _thread_ids(output) == ["t-contract"]
    assert "2 threads could not be read and were skipped" in output
    assert "Stopped early" not in output
    assert sleeps.backoffs == []


@pytest.mark.asyncio
async def test_broken_batch_endpoint_falls_back_to_single_requests():
    gmail = FakeGmail(batch_error=RuntimeError("batch endpoint down"))

    output = await awaiting_reply(gmail, user_google_email=OWNER, since=SINCE)

    assert _thread_ids(output) == ["t-contract", "t-invoice"]


# --- Pacing and backoff ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_pacer_spaces_requests_by_their_quota_cost(monkeypatch, sleeps):
    clock = [100.0]
    monkeypatch.setattr(tools.time, "monotonic", lambda: clock[0])
    pacer = tools.QuotaPacer()

    await pacer.spend(200)  # the first request goes straight out
    await pacer.spend(200)  # the next waits for the first one's share of a second
    clock[0] += 5
    await pacer.spend(40)  # after idling nothing is owed...
    await pacer.spend(40)  # ...but idle time is not saved up for a burst either

    assert sleeps == [0.4, 0.08]
    assert pacer.units == 480


def test_backoff_grows_exponentially_with_jitter(monkeypatch):
    monkeypatch.setattr(tools.random, "uniform", lambda low, high: high)
    assert [tools._backoff_delay(attempt) for attempt in range(3)] == [2.0, 3.0, 5.0]
    monkeypatch.setattr(tools.random, "uniform", lambda low, high: low)
    assert [tools._backoff_delay(attempt) for attempt in range(3)] == [1.0, 2.0, 4.0]


@pytest.mark.asyncio
async def test_batches_never_exceed_ten_requests():
    gmail = FakeGmail(busy_inbox(NOW))

    await awaiting_reply(gmail, user_google_email=OWNER, since=TWO_WEEKS_AGO)

    assert gmail.batch_sizes and max(gmail.batch_sizes) <= 10


# --- Single thread --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_gmail_thread_headers_lists_each_message():
    output = await thread_headers(
        FakeGmail(), thread_id="t-contract", user_google_email=OWNER
    )

    assert "Thread ID: t-contract" in output
    assert "Messages: 1" in output
    assert "1. Message ID: m-con-1" in output
    assert "2. Message ID: m-con-2 [DRAFT, not counted]" in output
    assert "From: Lee Tanaka <lee@legal.partner.example>" in output
    assert "Latest message from you: no" in output


# --- Arguments -------------------------------------------------------------------------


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
@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({"max_results": 0}, "max_results must be between 1 and 100"),
        ({"max_results": 101}, "max_results must be between 1 and 100"),
        ({"scan_budget": 0}, "scan_budget must be between 1 and 150"),
        ({"scan_budget": 151}, "scan_budget must be between 1 and 150"),
    ],
)
async def test_hard_caps_on_results_and_scan_budget(limits, message):
    for tool in (list_headers, awaiting_reply):
        with pytest.raises(UserInputError, match=message):
            await tool(FakeGmail(), user_google_email=OWNER, since=SINCE, **limits)


def test_scan_budget_cap_is_what_a_calls_quota_share_pays_for():
    assert tools.MAX_SCAN_BUDGET * tools.QUOTA_UNITS["messages.get"] == (
        tools.QUOTA_UNITS_PER_CALL
    )
    assert tools.QUOTA_UNITS_PER_CALL * 2 == tools.QUOTA_UNITS_PER_MINUTE
