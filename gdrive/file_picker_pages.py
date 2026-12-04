"""
The local "allowed files" page and the picker's landing page.

``/picker`` shows the allowed-file list for one account, lets the user switch a
file between read and write, remove it, and start a new pick. It is served by the
same listener as ``/oauth2callback``, so it is reachable wherever that is: on the
machine running the server, or through an SSH tunnel to it.

The page changes what the assistant may touch, so it is only served to a holder
of the unguessable key in the link ``open_file_picker`` returns. The key is kept
with the open picks in the credentials directory, so the link works whichever
server process answers, and is replaced after a day.
"""

import asyncio
import logging
import secrets
import threading
import time
from html import escape
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlencode

from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response

from auth.google_auth import build_google_service, get_credentials, recycling
from auth.oauth_config import get_oauth_base_url
from auth.permissions import is_drive_file_only
from auth.scopes import DRIVE_FILE_SCOPE
from gdrive.file_allowlist import (
    ACCESS_READ,
    ACCESS_WRITE,
    REVOKE_URL,
    AllowlistError,
    extract_file_id,
    get_file_allowlist,
    normalize_access,
)
from gdrive.file_picker import (
    FOLDER_NOTE,
    RegisterResult,
    confirm_pick,
    find_pending_pick,
    parse_picker_redirect,
    register_files,
    start_pick,
    update_picker_state,
)
from core.utils import UserInputError

logger = logging.getLogger(__name__)

PICKER_PATH = "/picker"
_MAX_FORM_BYTES = 4096

PAGE_KEY_TTL_SECONDS = 24 * 60 * 60
# key -> a notice shown once on the next page load, by the process that set it.
_notices: Dict[str, str] = {}
_notices_lock = threading.Lock()

_HEADERS = {
    "Cache-Control": "no-store",
    # The key is in the page URL; never send it on as a Referer.
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; "
        "form-action 'self' https://accounts.google.com; base-uri 'none'; "
        "frame-ancestors 'none'"
    ),
}

_STYLE = """
:root { color-scheme: light dark; --fg:#1f2328; --muted:#59636e; --bg:#fff;
  --line:#d1d9e0; --accent:#0969da; --warn:#9a6700; --bad:#cf222e; --ok:#1a7f37; }
@media (prefers-color-scheme: dark) { :root { --fg:#f0f6fc; --muted:#9198a1;
  --bg:#0d1117; --line:#3d444d; --accent:#4493f8; --warn:#d29922; --bad:#f85149;
  --ok:#3fb950; } }
* { box-sizing: border-box; }
body { font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
  sans-serif; color: var(--fg); background: var(--bg); margin: 0; }
main { max-width: 860px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 32px 0 8px; }
p { margin: 8px 0; } .muted { color: var(--muted); }
.notice { border: 1px solid var(--line); border-left: 4px solid var(--accent);
  border-radius: 6px; padding: 10px 14px; margin: 16px 0; }
.notice.bad { border-left-color: var(--bad); }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--line);
  vertical-align: top; }
th { font-size: 13px; color: var(--muted); font-weight: 600; }
td.id { font: 12px ui-monospace, SFMono-Regular, Menlo, monospace;
  color: var(--muted); word-break: break-all; }
td.nowrap { white-space: nowrap; }
a { color: var(--accent); }
form { display: inline; margin: 0; }
button { font: inherit; padding: 5px 12px; border-radius: 6px; cursor: pointer;
  border: 1px solid var(--line); background: transparent; color: var(--fg); }
button.primary { background: var(--accent); border-color: var(--accent);
  color: #fff; font-weight: 600; padding: 8px 16px; }
button.danger { color: var(--bad); }
fieldset { border: 1px solid var(--line); border-radius: 6px; padding: 12px 14px;
  margin: 8px 0 12px; } legend { padding: 0 6px; font-weight: 600; }
label { display: block; margin: 4px 0; }
.write { color: var(--warn); font-weight: 600; }
code { font: 13px ui-monospace, SFMono-Regular, Menlo, monospace; }
ol { padding-left: 20px; }
"""


def _page(title: str, body: str, status_code: int = 200) -> HTMLResponse:
    html = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(title)}</title><style>{_STYLE}</style></head>"
        f"<body><main>{body}</main></body></html>"
    )
    return HTMLResponse(html, status_code=status_code, headers=_HEADERS)


def _live_keys(data: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    """Return the state's page keys (account -> key record), minus expired ones."""
    keys = data.setdefault("page_keys", {})
    cutoff = time.time() - PAGE_KEY_TTL_SECONDS
    expired = [
        account
        for account, record in keys.items()
        if not isinstance(record, dict) or record.get("created", 0) < cutoff
    ]
    for account in expired:
        del keys[account]
    return keys, bool(expired)


def _page_key(account: str) -> str:
    """Return the page key for *account*, making one when none is live."""
    account = account.strip().lower()

    def get_or_create(data: Dict[str, Any]) -> Tuple[str, bool]:
        keys, changed = _live_keys(data)
        if account not in keys:
            keys[account] = {"key": secrets.token_urlsafe(24), "created": time.time()}
            changed = True
        return keys[account]["key"], changed

    return update_picker_state(get_or_create)


def _page_path(account: str) -> str:
    """Return the keyed path of the allowed-files page for *account*."""
    return f"{PICKER_PATH}?{urlencode({'k': _page_key(account)})}"


def picker_page_url(account: str) -> str:
    """Return the keyed link to the allowed-files page for *account*."""
    return f"{get_oauth_base_url().rstrip('/')}{_page_path(account)}"


def _account_for_key(key: Optional[str]) -> Optional[str]:
    if not key:
        return None

    def find(data: Dict[str, Any]) -> Tuple[Optional[str], bool]:
        keys, changed = _live_keys(data)
        for account, record in keys.items():
            if secrets.compare_digest(str(record.get("key")), key):
                return account, changed
        return None, changed

    return update_picker_state(find)


def _set_notice(account: str, html: str) -> None:
    key = _page_key(account)
    with _notices_lock:
        _notices[key] = html


def _result_notice(result: RegisterResult, access: str) -> str:
    """Describe a finished pick as HTML."""
    parts: List[str] = []
    if result.added:
        items = "".join(
            f"<li>{escape(f.name)} <span class='muted'>({escape(f.access)})</span></li>"
            for f in result.added
        )
        parts.append(
            f"<div class='notice'><strong>Added {len(result.added)} file(s) as "
            f"{escape(access)}.</strong><ul>{items}</ul></div>"
        )
    if result.failed:
        items = "".join(
            f"<li><code>{escape(file_id)}</code>: {escape(reason)}</li>"
            for file_id, reason in result.failed.items()
        )
        parts.append(
            f"<div class='notice bad'><strong>Not added:</strong><ul>{items}</ul></div>"
        )
    if not parts:
        parts.append("<div class='notice'>No files were picked.</div>")
    return "".join(parts)


_TYPE_NAMES = {
    "application/vnd.google-apps.document": "Google Doc",
    "application/vnd.google-apps.spreadsheet": "Google Sheet",
    "application/vnd.google-apps.presentation": "Google Slides",
    "application/pdf": "PDF",
}


def _type_name(mime_type: str) -> str:
    return _TYPE_NAMES.get(mime_type, mime_type)


def _hidden(key: str, **fields: str) -> str:
    return "".join(
        f'<input type="hidden" name="{escape(name)}" value="{escape(value)}">'
        for name, value in {"k": key, **fields}.items()
    )


def render_manage_page(account: str, key: str, notice: str = "") -> HTMLResponse:
    """Render the allowed-file list with its add, access and remove controls."""
    try:
        files = get_file_allowlist().list(account)
    except AllowlistError as e:
        return _page(
            "Allowed files",
            f"<h1>Allowed files</h1><div class='notice bad'>{escape(str(e))}</div>",
            status_code=500,
        )

    rows = []
    for f in files:
        other = ACCESS_READ if f.writable else ACCESS_WRITE
        name = (
            f'<a href="{escape(f.link)}" target="_blank" rel="noreferrer noopener">'
            f"{escape(f.name)}</a>"
            if f.link.startswith("https://")
            else escape(f.name)
        )
        access = (
            "<span class='write'>read and write</span>" if f.writable else "read only"
        )
        rows.append(
            f"<tr><td>{name}<div class='muted'>{escape(_type_name(f.type))}</div></td>"
            f"<td class='id'>{escape(f.id)}</td>"
            f"<td class='nowrap'>{access}</td>"
            f"<td class='nowrap'>{escape(f.added[:10])}</td><td class='nowrap'>"
            f'<form method="post">{_hidden(key, action="access", file_id=f.id, access=other)}'
            f"<button>Make {'read only' if f.writable else 'writable'}</button></form> "
            f'<form method="post">{_hidden(key, action="remove", file_id=f.id)}'
            f"<button class='danger'>Remove</button></form></td></tr>"
        )
    table = (
        "<div class='scroll'><table><thead><tr><th>File</th><th>ID</th><th>Access</th>"
        f"<th>Added</th><th></th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        if rows
        else "<p class='muted'>No files yet. The assistant cannot open anything in "
        "Drive until you add a file.</p>"
    )
    body = f"""
<h1>Files the assistant may open</h1>
<p class="muted">Google account: {escape(account)}</p>
{notice}
<h2>Allowed files</h2>
{table}
<h2>Add files</h2>
<form method="post">{_hidden(key, action="start")}
<fieldset><legend>Access for the files you pick next</legend>
<label><input type="radio" name="access" value="read" checked> Read only</label>
<label><input type="radio" name="access" value="write"> Read and write
  <span class="muted">(the assistant may edit them)</span></label>
</fieldset>
<button class="primary">Choose files in Google Drive</button>
</form>
<p class="muted">Google asks you to confirm, then shows your Drive. Pick one or
more files, Docs and Sheets included. {escape(FOLDER_NOTE)}</p>
<h2>Removing access</h2>
<p><strong>Remove</strong> takes a file off this list straight away, and the
assistant is then refused that file. Google itself still remembers that you
picked it: Google has no way to undo a single file.</p>
<p>To take everything back at Google:</p>
<ol><li>Open <a href="{REVOKE_URL}" target="_blank" rel="noreferrer noopener">your
Google Account's third-party connections</a>.</li>
<li>Choose this app and delete its connections.</li>
<li>Sign the assistant in again, then pick the files you still want.</li></ol>
"""
    return _page("Allowed files", body)


async def picker_page(request: Request) -> Response:
    """Serve ``/picker``: show the list (GET) or act on it (POST)."""
    if not is_drive_file_only():
        return _page("Not found", "<h1>Not found</h1>", status_code=404)

    form: Dict[str, str] = {}
    if request.method == "POST":
        body = (await request.body())[:_MAX_FORM_BYTES].decode("utf-8", "replace")
        form = {name: values[0] for name, values in parse_qs(body).items()}
    key = form.get("k") or request.query_params.get("k") or ""
    account = await asyncio.to_thread(_account_for_key, key)
    if account is None:
        return _page(
            "Link expired",
            "<h1>This link is no longer valid</h1><p>Links to this page stop "
            "working after a day. Ask the assistant to open the file picker "
            "again for a new one.</p>",
            status_code=403,
        )

    if request.method != "POST":
        with _notices_lock:
            notice = _notices.pop(key, "")
        return render_manage_page(account, key, notice)

    action = str(form.get("action") or "")
    try:
        if action == "start":
            access = normalize_access(str(form.get("access") or ACCESS_READ))
            return RedirectResponse(
                start_pick(account, access), status_code=303, headers=_HEADERS
            )
        file_id = extract_file_id(str(form.get("file_id") or ""))
        allowlist = get_file_allowlist()
        if action == "remove":
            removed = await asyncio.to_thread(allowlist.remove, account, file_id)
            if removed:
                _set_notice(
                    account,
                    f"<div class='notice'>Removed {escape(removed.name)}. The "
                    "assistant can no longer open it.</div>",
                )
        elif action == "access":
            access = normalize_access(str(form.get("access") or ""))
            changed = await asyncio.to_thread(
                allowlist.set_access, account, file_id, access
            )
            if changed:
                _set_notice(
                    account,
                    f"<div class='notice'>{escape(changed.name)} is now "
                    f"{'read and write' if changed.writable else 'read only'}.</div>",
                )
    except (UserInputError, AllowlistError) as e:
        _set_notice(account, f"<div class='notice bad'>{escape(str(e))}</div>")
    except Exception as e:
        # For example no OAuth client configured: say so on the page.
        logger.error("File picker page action %r failed: %s", action, e)
        _set_notice(
            account,
            f"<div class='notice bad'>That did not work: {escape(str(e))}</div>",
        )
    return RedirectResponse(
        f"{PICKER_PATH}?{urlencode({'k': key})}", status_code=303, headers=_HEADERS
    )


def _paste_instructions(count: int) -> str:
    return (
        f"<h1>{count} file(s) picked. One step left</h1>"
        "<p>This server could not add them by itself. Copy this page's whole "
        "address from the address bar and paste it to the assistant, which adds "
        "the files with <code>add_allowed_file</code>.</p>"
    )


async def handle_picker_callback(request: Request) -> Response:
    """Finish a pick that Google redirected to this server's ``/oauth2callback``."""
    try:
        redirect = parse_picker_redirect(str(request.url))
    except UserInputError as e:
        return _page(
            "File picker", f"<h1>Nothing was added</h1><p>{escape(str(e))}</p>"
        )
    if redirect.error:
        return _page(
            "File picker",
            "<h1>Nothing was added</h1><p>Google reported: "
            f"<code>{escape(redirect.error)}</code>. If you cancelled, that is "
            "all it means. You can close this tab.</p>",
        )

    pending = find_pending_pick(redirect.state)
    if pending is None or not is_drive_file_only():
        return _page(
            "File picker",
            _paste_instructions(len(redirect.file_ids))
            + "<p class='muted'>The link you used was created by another server, "
            "or it expired or was already used. If pasting does not work, ask the "
            "assistant for a new picker link.</p>",
        )

    credentials = await asyncio.to_thread(
        get_credentials, pending.account, [DRIVE_FILE_SCOPE]
    )
    if credentials is None:
        return _page("File picker", _paste_instructions(len(redirect.file_ids)))

    confirmed = await confirm_pick(redirect)
    service = await asyncio.to_thread(build_google_service, "drive", "v3", credentials)
    try:
        with recycling(service):
            result = await register_files(
                service,
                pending.account,
                redirect.file_ids,
                pending.access,
                picked=confirmed is not None,
            )
    except AllowlistError as e:
        return _page(
            "File picker",
            f"<h1>Nothing was added</h1><div class='notice bad'>{escape(str(e))}</div>",
            status_code=500,
        )

    logger.info(
        "File picker: added %d file(s), refused %d",
        len(result.added),
        len(result.failed),
    )
    page_path = _page_path(pending.account)
    _set_notice(pending.account, _result_notice(result, pending.access))
    return RedirectResponse(page_path, status_code=303, headers=_HEADERS)
