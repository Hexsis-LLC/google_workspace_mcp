"""A Gmail API test double for the headers-only (gmail:metadata) tools.

Serves ``labels.list``, ``messages.list``, ``messages.get`` and ``threads.get``
from a dict of thread resources, newest first like Gmail, and records every
request with its quota cost. No network.
"""

import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path

import httplib2
from googleapiclient.errors import HttpError

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "metadata_threads.json").read_text()
)
OWNER = FIXTURE["owner"]

# Mirrors gmail_metadata_tools.QUOTA_UNITS on purpose: the tests check the
# module's accounting against an independent copy of Google's table.
UNITS = {
    "labels.list": 1,
    "messages.list": 5,
    "messages.get": 20,
    "threads.get": 40,
}

QUOTA_MESSAGE = (
    "Quota exceeded for quota metric 'Total Query Cost' and limit "
    "'Units per minute per user' of service 'gmail.googleapis.com'"
)


def rate_limit_error(status: int = 403) -> HttpError:
    """Gmail's quota refusal: 403 rateLimitExceeded, or 429."""
    body = {
        "error": {
            "code": status,
            "message": QUOTA_MESSAGE,
            "errors": [
                {
                    "message": QUOTA_MESSAGE,
                    "domain": "usageLimits",
                    "reason": "rateLimitExceeded",
                }
            ],
            "status": "RESOURCE_EXHAUSTED",
        }
    }
    return HttpError(httplib2.Response({"status": status}), json.dumps(body).encode())


def http_error(status: int, message: str = "error") -> HttpError:
    body = {"error": {"code": status, "message": message}}
    return HttpError(httplib2.Response({"status": status}), json.dumps(body).encode())


class _Request:
    def __init__(self, gmail, method, key, result):
        self._gmail, self._method, self._key, self._result = gmail, method, key, result

    def execute(self, in_batch: bool = False):
        self._gmail.charge(self._method, self._key, in_batch)
        return self._result()


class _Batch:
    def __init__(self, gmail, callback):
        self._gmail, self._callback, self._requests = gmail, callback, []

    def add(self, request, request_id):
        self._requests.append((request_id, request))

    def execute(self):
        self._gmail.round_trips += 1
        self._gmail.batch_sizes.append(len(self._requests))
        for request_id, request in self._requests:
            try:
                self._callback(request_id, request.execute(in_batch=True), None)
            except Exception as exc:
                self._callback(request_id, None, exc)


class FakeGmail:
    """Replays a mailbox and records each request's arguments and quota cost.

    failures: ``{(method, id): [error, ...]}`` raised in turn before success.
    quota_units: once this much quota is spent, every request is refused.
    batch_error: raised by ``new_batch_http_request`` itself.
    """

    def __init__(
        self, mailbox=None, *, failures=None, quota_units=None, batch_error=None
    ):
        self.mailbox = mailbox if mailbox is not None else FIXTURE["threads_get"]
        self.failures = {key: list(errors) for key, errors in (failures or {}).items()}
        self.quota_units = quota_units
        self.batch_error = batch_error
        self.calls = []  # (method, kwargs)
        self.units = 0
        self.round_trips = 0
        self.batch_sizes = []
        self._messages = {
            message["id"]: message
            for thread in self.mailbox.values()
            for message in thread["messages"]
        }

    # --- accounting ---------------------------------------------------------

    def charge(self, method, key, in_batch):
        if not in_batch:
            self.round_trips += 1
        self.units += UNITS[method]
        pending = self.failures.get((method, key))
        if pending:
            raise pending.pop(0)
        if self.quota_units is not None and self.units > self.quota_units:
            raise rate_limit_error()

    def count(self, method, key=None):
        return sum(
            1
            for called, kwargs in self.calls
            if called == method and (key is None or kwargs.get("id") == key)
        )

    def ids(self, method):
        return [kwargs["id"] for called, kwargs in self.calls if called == method]

    def kwargs(self, method):
        return [kwargs for called, kwargs in self.calls if called == method]

    # --- the googleapiclient surface the tools use -----------------------------

    def users(self):
        return self

    def labels(self):
        return _Resource(self, "labels")

    def threads(self):
        return _Resource(self, "threads")

    def messages(self):
        return _Resource(self, "messages")

    def new_batch_http_request(self, callback):
        if self.batch_error:
            raise self.batch_error
        return _Batch(self, callback)

    # --- listings -----------------------------------------------------------------

    def _page(self, items, key, kwargs):
        start = int(kwargs.get("pageToken") or 0)
        end = start + kwargs["maxResults"]
        body = {key: items[start:end]}
        if end < len(items):
            body["nextPageToken"] = str(end)
        return body

    def list_messages(self, kwargs):
        wanted = set(kwargs["labelIds"])
        messages = [
            message
            for message in self._messages.values()
            if wanted <= set(message["labelIds"])
        ]
        messages.sort(key=lambda message: int(message["internalDate"]), reverse=True)
        items = [
            {"id": message["id"], "threadId": message["threadId"]}
            for message in messages
        ]
        return self._page(items, "messages", kwargs)


class _Resource:
    def __init__(self, gmail, name):
        self._gmail, self._name = gmail, name

    def list(self, **kwargs):
        gmail, method = self._gmail, f"{self._name}.list"
        gmail.calls.append((method, kwargs))
        if self._name == "labels":
            return _Request(gmail, method, None, lambda: FIXTURE["labels_list"])
        return _Request(
            gmail, method, kwargs.get("pageToken"), lambda: gmail.list_messages(kwargs)
        )

    def get(self, **kwargs):
        gmail, method = self._gmail, f"{self._name}.get"
        gmail.calls.append((method, kwargs))
        source = gmail.mailbox if self._name == "threads" else gmail._messages
        return _Request(gmail, method, kwargs["id"], lambda: source[kwargs["id"]])


def message(mid, tid, when, sender, to, subject, labels):
    """Build a message resource with a body and snippet that must never leak."""
    return {
        "id": mid,
        "threadId": tid,
        "labelIds": labels,
        "snippet": f"SNIPPET-MUST-NOT-LEAK preview of {subject}",
        "internalDate": str(int(when.timestamp() * 1000)),
        "payload": {
            "headers": [
                {"name": "From", "value": sender},
                {"name": "To", "value": to},
                {"name": "Subject", "value": subject},
                {"name": "Date", "value": format_datetime(when)},
            ],
            "body": {"size": 4, "data": "Qk9EWQ=="},
        },
    }


def busy_inbox(
    now: datetime,
    *,
    days: int = 21,
    threads_per_day: int = 60,
    domain: str = "acme.example",
    domain_every: int = 41,
    reply_every: int = 5,
):
    """A busy inbox: evenly spaced threads, newest first, going back ``days``.

    Every ``domain_every``-th thread is from ``domain``. Every ``reply_every``-th
    thread was answered by the owner, every 7th has a second inbound message a
    few minutes before the newest, so it is listed twice by messages.list.
    """
    threads = {}
    gap = timedelta(days=1) / threads_per_day
    for index in range(days * threads_per_day):
        thread_id = f"b-{index:05d}"
        newest = now - gap * index - timedelta(minutes=1)
        sender = (
            f"Client {index} <client{index}@{domain}>"
            if index % domain_every == 0
            else f"Sender {index} <sender{index}@other{index % 9}.example>"
        )
        messages = []
        if index % 7 == 0:
            messages.append(
                message(
                    f"{thread_id}-a",
                    thread_id,
                    newest - timedelta(minutes=5),
                    sender,
                    OWNER,
                    f"Topic {index}",
                    ["INBOX"],
                )
            )
        messages.append(
            message(
                f"{thread_id}-b",
                thread_id,
                newest,
                sender,
                OWNER,
                f"Re: Topic {index}" if messages else f"Topic {index}",
                ["INBOX", "UNREAD"],
            )
        )
        if index % reply_every == 0:
            messages.append(
                message(
                    f"{thread_id}-c",
                    thread_id,
                    newest + timedelta(seconds=30),
                    f"Owner Person <{OWNER}>",
                    sender,
                    f"Re: Topic {index}",
                    ["SENT"],
                )
            )
        threads[thread_id] = {"id": thread_id, "messages": messages}
    return threads


NOW = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
