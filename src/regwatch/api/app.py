"""The approval queue: where a person decides whether a brief goes out.

Server-rendered HTML, no JavaScript framework, no build step. The page has to
work reliably more than it has to be fashionable, and a reviewer approving a
compliance brief should not be waiting on a bundle.

**Authentication.** A shared token, checked on every route, supplied as
`?token=` once and then held in a cookie. That is genuinely weak — it is one
secret for everyone, with no per-user identity — and it is the right amount for
a single-reviewer pilot. It is not the right amount for real clients, and the
banner on the page says so rather than letting anyone assume otherwise. Real
deployment needs proper sign-in, which is why `reviewer` is recorded on every
decision: the audit trail is already shaped for it.
"""

from __future__ import annotations

import html
import os
from typing import Any

from fastapi import Cookie, FastAPI, Form, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from ..approvals import ApprovalStore, PendingBrief

TOKEN_COOKIE = "regwatch_token"


def _expected_token() -> str | None:
    return os.environ.get("REGWATCH_APPROVAL_TOKEN") or None


def create_app(store: ApprovalStore | None = None) -> FastAPI:
    app = FastAPI(title="regwatch approvals", docs_url=None, redoc_url=None)
    approvals = store or ApprovalStore(os.environ.get("REGWATCH_APPROVALS", "approvals"))

    def authorised(token: str | None, cookie: str | None) -> bool:
        expected = _expected_token()
        if expected is None:
            # No token configured: allowed, but the page says so loudly. Failing
            # closed here would make local development need a secret for nothing.
            return True
        return token == expected or cookie == expected

    def deny() -> HTMLResponse:
        return HTMLResponse(
            _page("Not authorised", "<p>Add <code>?token=…</code> to the URL.</p>"), status_code=401
        )

    @app.get("/", response_class=HTMLResponse)
    def index(
        token: str | None = Query(default=None),
        regwatch_token: str | None = Cookie(default=None),
        show: str = Query(default="pending"),
    ):
        if not authorised(token, regwatch_token):
            return deny()

        status = None if show == "all" else show
        briefs = approvals.list(status=status)  # type: ignore[arg-type]
        counts = approvals.counts()

        rows = "".join(_row(b) for b in briefs) or (
            '<tr><td colspan="4" class="empty">Nothing here. '
            "Run the agent to produce a brief.</td></tr>"
        )
        body = f"""
        <div class="counts">
          <a href="/?show=pending" class="{"on" if show == "pending" else ""}">Pending {counts["pending"]}</a>
          <a href="/?show=approved" class="{"on" if show == "approved" else ""}">Approved {counts["approved"]}</a>
          <a href="/?show=rejected" class="{"on" if show == "rejected" else ""}">Rejected {counts["rejected"]}</a>
          <a href="/?show=all" class="{"on" if show == "all" else ""}">All {counts["total"]}</a>
        </div>
        <table>
          <tr><th>Document</th><th>Why it matters</th><th>Flags</th><th></th></tr>
          {rows}
        </table>"""
        response = HTMLResponse(_page("Approval queue", body))
        if token and token == _expected_token():
            response.set_cookie(TOKEN_COOKIE, token, httponly=True, samesite="lax")
        return response

    @app.get("/brief/{brief_id}", response_class=HTMLResponse)
    def detail(
        brief_id: str,
        token: str | None = Query(default=None),
        regwatch_token: str | None = Cookie(default=None),
    ):
        if not authorised(token, regwatch_token):
            return deny()
        # A malformed id is a 404, not a 500: it arrives from the URL bar and
        # the store rejects anything that is not an id it could have issued.
        try:
            brief = approvals.get(brief_id)
        except ValueError:
            brief = None
        if brief is None:
            return HTMLResponse(_page("Not found", "<p>No such brief.</p>"), status_code=404)
        return HTMLResponse(_page(brief.document_id, _detail(brief)))

    @app.post("/brief/{brief_id}/decide")
    def decide(
        brief_id: str,
        request: Request,
        decision: str = Form(...),
        reviewer: str = Form(default="unknown"),
        note: str = Form(default=""),
        regwatch_token: str | None = Cookie(default=None),
    ):
        if not authorised(request.query_params.get("token"), regwatch_token):
            return deny()
        if decision not in {"approved", "rejected"}:
            return HTMLResponse(_page("Bad request", "<p>Unknown decision.</p>"), status_code=400)
        try:
            updated = approvals.decide(brief_id, decision, by=reviewer or "unknown", note=note)  # type: ignore[arg-type]
        except ValueError:
            updated = None
        if updated is None:
            return HTMLResponse(_page("Not found", "<p>No such brief.</p>"), status_code=404)
        return RedirectResponse("/", status_code=303)

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"ok": True, **approvals.counts()}

    return app


# ------------------------------------------------------------------- render
# Everything below escapes its input. A brief contains text fetched from a
# third-party website and passed through a language model, so treating it as
# trusted markup would be an obvious way to get HTML injected into a reviewer's
# browser.


def e(value: Any) -> str:
    return html.escape(str(value or ""))


def _row(b: PendingBrief) -> str:
    flags = []
    if b.disagreed:
        flags.append('<span class="flag warn">specialists disagreed</span>')
    if b.has_objections:
        flags.append('<span class="flag bad">critic objected</span>')
    if b.status != "pending":
        flags.append(f'<span class="flag">{e(b.status)}</span>')
    return f"""
      <tr>
        <td><a href="/brief/{e(b.id)}"><strong>{e(b.document_id)}</strong></a>
            <div class="muted">{e(b.title[:90])}</div></td>
        <td class="muted">{e(b.why[:160])}</td>
        <td>{"".join(flags)}</td>
        <td><a class="btn" href="/brief/{e(b.id)}">Review</a></td>
      </tr>"""


def _detail(b: PendingBrief) -> str:
    cites = "".join(f"<li><code>{e(c)}</code></li>" for c in b.citations) or "<li>none</li>"
    v = b.verdict or {}
    votes = ""
    if v:
        votes = f"""
        <h3>How the specialists voted</h3>
        <p>For: <strong>{e(", ".join(v.get("votes_for") or []) or "none")}</strong><br>
           Against: {e(", ".join(v.get("votes_against") or []) or "none")}<br>
           Declined as out of scope: {e(", ".join(v.get("out_of_scope") or []) or "none")}<br>
           Policy: <code>{e(v.get("policy"))}</code></p>"""

    critique = ""
    if b.critique:
        problems = "".join(f"<li>{e(p)}</li>" for p in b.critique.get("problems") or [])
        critique = f"""
        <h3>What the critic said</h3>
        <p>Sound: <strong>{e(b.critique.get("sound"))}</strong> ·
           severity <code>{e(b.critique.get("severity"))}</code></p>
        <ul>{problems or "<li>no objections</li>"}</ul>"""

    decided = ""
    if b.reviews:
        items = "".join(
            f"<li>{e(r.get('decision'))} by {e(r.get('by'))} at {e(r.get('at'))}"
            + (f" — {e(r.get('note'))}" if r.get("note") else "")
            + "</li>"
            for r in b.reviews
        )
        decided = f"<h3>Decisions</h3><ul>{items}</ul>"

    return f"""
    <p><a href="/">&larr; queue</a></p>
    <h2>{e(b.document_id)}</h2>
    <p class="muted">{e(b.title)} · published {e(b.published)} · for {e(b.company)}</p>

    <h3>Draft brief</h3>
    <blockquote>{e(b.brief)}</blockquote>

    <h3>Citations</h3>
    <ul>{cites}</ul>
    {votes}{critique}{decided}

    <p class="muted">Cost ${b.cost_usd:.5f} · {b.latency_ms:.0f} ms · created {e(b.created_at)}</p>

    <form method="post" action="/brief/{e(b.id)}/decide">
      <label>Your name <input name="reviewer" required></label>
      <label>Note (optional) <input name="note"></label>
      <button name="decision" value="approved" class="ok">Approve</button>
      <button name="decision" value="rejected" class="no">Reject</button>
    </form>"""


def _page(title: str, body: str) -> str:
    warning = (
        ""
        if _expected_token()
        else '<div class="banner">No access token is set, so this queue is '
        "open to anyone who can reach it. Set <code>REGWATCH_APPROVAL_TOKEN</code> "
        "before exposing it beyond localhost.</div>"
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)} · regwatch</title>
<style>
  :root {{ color-scheme: light dark; --line:#d6d6d0; --muted:#6b6b6b; --bg:#fff; --fg:#161616; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --line:#333; --muted:#9a9a9a; --bg:#141414; --fg:#eaeaea; }}
  }}
  body {{ font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;
          max-width:820px; margin:0 auto; padding:24px 16px; background:var(--bg); color:var(--fg); }}
  h1 {{ font-size:20px; margin:0 0 4px; }} h2 {{ font-size:18px; }} h3 {{ font-size:14px; margin:20px 0 6px; }}
  a {{ color:inherit; }} .muted {{ color:var(--muted); font-size:13px; }}
  table {{ width:100%; border-collapse:collapse; margin-top:12px; }}
  th,td {{ text-align:left; padding:9px 8px; border-bottom:1px solid var(--line); vertical-align:top; }}
  th {{ font-size:12px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); }}
  .empty {{ color:var(--muted); padding:28px 8px; text-align:center; }}
  .counts {{ display:flex; gap:14px; margin:14px 0; font-size:13px; }}
  .counts a {{ text-decoration:none; color:var(--muted); }} .counts a.on {{ color:var(--fg); font-weight:600; }}
  .flag {{ display:inline-block; font-size:11px; padding:2px 7px; border:1px solid var(--line);
           border-radius:10px; margin:0 4px 4px 0; }}
  .flag.warn {{ border-color:#b8860b; color:#b8860b; }} .flag.bad {{ border-color:#b23b3b; color:#b23b3b; }}
  .btn {{ font-size:13px; border:1px solid var(--line); padding:5px 11px; border-radius:5px;
          text-decoration:none; white-space:nowrap; }}
  blockquote {{ margin:0; padding:12px 14px; border-left:3px solid var(--line); background:rgba(127,127,127,.07); }}
  form {{ margin-top:22px; padding-top:16px; border-top:1px solid var(--line); display:flex;
          gap:10px; align-items:end; flex-wrap:wrap; }}
  label {{ display:flex; flex-direction:column; gap:4px; font-size:12px; color:var(--muted); }}
  input {{ padding:7px 9px; border:1px solid var(--line); border-radius:5px;
           background:var(--bg); color:var(--fg); font-size:14px; }}
  button {{ padding:8px 16px; border-radius:5px; border:1px solid var(--line);
            background:var(--bg); color:var(--fg); font-size:14px; cursor:pointer; }}
  button.ok {{ border-color:#2e7d47; color:#2e7d47; }} button.no {{ border-color:#b23b3b; color:#b23b3b; }}
  .banner {{ background:#fdf3d8; color:#6b5200; border:1px solid #e3cf8f; padding:9px 12px;
             border-radius:5px; font-size:13px; margin-bottom:14px; }}
  code {{ font-family:ui-monospace,Menlo,monospace; font-size:.92em; }}
</style></head>
<body>
  <h1>regwatch</h1>
  <p class="muted">Nothing is sent until someone here approves it.</p>
  {warning}
  {body}
</body></html>"""


app = create_app()
