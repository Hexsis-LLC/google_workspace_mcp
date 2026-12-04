"""Test doubles for the per-file (drive:file) tools. No live Google calls."""

import hashlib
import json
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import httplib2
from googleapiclient.errors import HttpError

OWNER = "owner@example.com"

DOC_TYPE = "application/vnd.google-apps.document"
SHEET_TYPE = "application/vnd.google-apps.spreadsheet"
FOLDER_TYPE = "application/vnd.google-apps.folder"

DOC_ID = "doc-AAAAAAAAAAAAAAAAAAAA"
SHEET_ID = "sheet-BBBBBBBBBBBBBBBBBB"
TEXT_ID = "text-CCCCCCCCCCCCCCCCCCC"
FOLDER_ID = "folder-DDDDDDDDDDDDDDDD"
UNGRANTED_ID = "nogrant-EEEEEEEEEEEEEEE"

GRANTED_FILES = {
    DOC_ID: {
        "id": DOC_ID,
        "name": "Plan",
        "mimeType": DOC_TYPE,
        "webViewLink": f"https://docs.google.com/document/d/{DOC_ID}/edit",
    },
    SHEET_ID: {
        "id": SHEET_ID,
        "name": "Budget",
        "mimeType": SHEET_TYPE,
        "webViewLink": f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/edit",
    },
    TEXT_ID: {
        "id": TEXT_ID,
        "name": "notes.md",
        "mimeType": "text/markdown",
        "webViewLink": f"https://drive.google.com/file/d/{TEXT_ID}/view",
    },
    FOLDER_ID: {
        "id": FOLDER_ID,
        "name": "Projects",
        "mimeType": FOLDER_TYPE,
        "webViewLink": f"https://drive.google.com/drive/folders/{FOLDER_ID}",
    },
}


def http_error(status: int, reason: str = "notFound") -> HttpError:
    body = {"error": {"code": status, "errors": [{"reason": reason}]}}
    return HttpError(
        httplib2.Response({"status": status}), json.dumps(body).encode("utf-8")
    )


class _Request:
    def __init__(self, run: Callable[[], Any]):
        self._run = run

    def execute(self):
        return self._run()


class FakeGoogle:
    """One object standing in for the Drive, Docs and Sheets clients.

    ``files`` are the files Google lets this app open, as drive.file would:
    anything else answers 404. ``calls`` records every request made.
    """

    def __init__(self, files: Optional[Dict[str, Dict[str, Any]]] = None):
        self.granted = {k: dict(v) for k, v in (files or GRANTED_FILES).items()}
        self.calls: List[tuple] = []
        self.doc_end_index = 40
        self.replace_occurrences = 2
        self.sheet_values = [["Name", "Total"], ["Ada", 42]]
        self._created = 0
        self.create_requests: List[Dict[str, Any]] = []
        # auth.google_auth.recycling returns this connection to its pool.
        self._http = SimpleNamespace(http=object())

    # The googleapiclient resource chain: service.files().get(...).execute()
    def files(self):
        return self

    def documents(self):
        return _Docs(self)

    def spreadsheets(self):
        return _Sheets(self)

    def close(self):
        self.calls.append(("close",))

    def _require(self, file_id: str) -> Dict[str, Any]:
        if file_id not in self.granted:
            raise http_error(404)
        return self.granted[file_id]

    def get(self, fileId, **kwargs):  # noqa: N803
        self.calls.append(("files.get", fileId))
        return _Request(lambda: dict(self._require(fileId)))

    def create(self, body, media_body=None, **kwargs):
        def run():
            self._created += 1
            file_id = f"created-{self._created:016d}"
            content = media_body.getbytes(0, media_body.size()) if media_body else b""
            self.granted[file_id] = {
                "id": file_id,
                "name": body["name"],
                "mimeType": body["mimeType"],
                "webViewLink": f"https://drive.google.com/file/d/{file_id}/view",
            }
            self.calls.append(("files.create", body["name"], content))
            self.create_requests.append({"body": body, **kwargs})
            return {
                **self.granted[file_id],
                "size": str(len(content)),
                "md5Checksum": hashlib.md5(content).hexdigest(),
                "parents": body.get("parents", []),
            }

        return _Request(run)

    def update(self, fileId, media_body=None, **kwargs):  # noqa: N803
        def run():
            metadata = self._require(fileId)
            content = media_body.getbytes(0, media_body.size())
            self.calls.append(("files.update", fileId, content))
            return dict(metadata)

        return _Request(run)


class _Docs:
    def __init__(self, google: FakeGoogle):
        self._google = google

    def create(self, body):
        def run():
            google = self._google
            google._created += 1
            document_id = f"newdoc-{google._created:016d}"
            google.granted[document_id] = {
                "id": document_id,
                "name": body["title"],
                "mimeType": DOC_TYPE,
            }
            google.calls.append(("documents.create", body["title"]))
            return {"documentId": document_id, "title": body["title"]}

        return _Request(run)

    def get(self, documentId, **kwargs):  # noqa: N803
        def run():
            self._google._require(documentId)
            self._google.calls.append(("documents.get", documentId))
            return {"body": {"content": [{"endIndex": self._google.doc_end_index}]}}

        return _Request(run)

    def batchUpdate(self, documentId, body):  # noqa: N802, N803
        def run():
            self._google._require(documentId)
            self._google.calls.append(
                ("documents.batchUpdate", documentId, body["requests"])
            )
            return {
                "replies": [
                    {
                        "replaceAllText": {
                            "occurrencesChanged": self._google.replace_occurrences
                        }
                    }
                ]
            }

        return _Request(run)


class _Sheets:
    def __init__(self, google: FakeGoogle):
        self._google = google

    def values(self):
        return self

    def create(self, body, **kwargs):
        def run():
            google = self._google
            google._created += 1
            sheet_id = f"newsheet-{google._created:014d}"
            title = body["properties"]["title"]
            google.granted[sheet_id] = {
                "id": sheet_id,
                "name": title,
                "mimeType": SHEET_TYPE,
            }
            google.calls.append(("spreadsheets.create", title))
            return {
                "spreadsheetId": sheet_id,
                "spreadsheetUrl": f"https://docs.google.com/spreadsheets/d/{sheet_id}/edit",
                "properties": {"title": title},
            }

        return _Request(run)

    def get(self, spreadsheetId, range):  # noqa: A002, N803
        def run():
            self._google._require(spreadsheetId)
            self._google.calls.append(("values.get", spreadsheetId, range))
            return {"range": f"Sheet1!{range}", "values": self._google.sheet_values}

        return _Request(run)

    def update(self, spreadsheetId, range, valueInputOption, body):  # noqa: A002, N803
        def run():
            self._google._require(spreadsheetId)
            self._google.calls.append(
                ("values.update", spreadsheetId, range, body["values"])
            )
            cells = sum(len(row) for row in body["values"])
            return {"updatedCells": cells, "updatedRange": f"Sheet1!{range}"}

        return _Request(run)


def unwrap(tool):
    """Unwrap FunctionTool and decorators to the original async function."""
    fn = tool.fn if hasattr(tool, "fn") else tool
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn
