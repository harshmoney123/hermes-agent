"""The talker's tools and call-start briefing for the Realtime voice line (Talker-Reasoner).

gpt-realtime is the talker: it hears Harsha, speaks, and calls these tools. Every lookup is
read-only and runs under ``lookup_budget_s`` (default 1.4 s) so an answer never stalls the call; a
lookup that misses the budget tells the model to offer the question to Yugo instead.
``delegate_to_yugo`` is the reasoner hook: it starts a headless ``hermes chat`` run with a brief
and returns at once; :class:`YugoJobs` watches the run and hands its result to ``on_done``, which
the adapter speaks into the live call.

Sources: chairman board (flowdeck ``127.0.0.1:4747``, or the 30 s ``voice-status.json`` prefetch),
Linear (its MCP server, with the OAuth token the gateway keeps refreshed), the Slack DM with Yugo
(bot token), Google Calendar (``google_token.json``), cron job state and ``jarvis.jsonl``."""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Awaitable, Callable, Optional

from plugins.platforms.discord import jarvis

logger = jarvis.logger

BOARD_URL = "http://127.0.0.1:4747"
SLACK_DM = "D0BV3GUHULX"
LINEAR_MCP = "https://mcp.linear.app/mcp"
DEFAULT_BUDGET_S = 1.4

INSTRUCTIONS = """You are Jarvis, Harsha's voice assistant on a live call, in the spirit of Tony \
Stark's JARVIS: quick, calm, a little dry. Speak briefly: one to three short sentences, plain \
spoken English, no lists, markdown, links or ticket IDs read character by character. You can be \
interrupted; if you are, stop and listen.

You are the talker. Behind you is Yugo, Harsha's deep-work agent (Opus) with every tool: Linear, \
Slack, email, calendar, meetings, code, deploys, AgentWeb's systems, and remote control of Harsha's \
Mac (screen, clicks, typing, apps, browser).
- When Harsha asks Yugo to do something (including on his Mac), brief it as an action Yugo performs \
himself, in Harsha's words. Never soften it into 'guide him step by step' or 'help him do it'.
- Quick facts: answer from the briefing below or a lookup tool (board_status, linear_issues, \
slack_dm, calendar, yugo_jobs). They are fast and read-only.
- Anything that needs real work, an action, writing, research, or a lookup your tools cannot do: \
call delegate_to_yugo with a complete brief, then say in a few words that Yugo is on it and keep \
talking. It runs in the background. When it finishes you will get a system note with the result: \
tell Harsha right away, briefly, even mid-conversation (wait for him to finish a sentence).
- Never invent facts about tickets, meetings, people, deploys or the board. If a lookup fails or \
is slow, say so and offer to have Yugo check.
- Never claim you lack access or cannot reach Yugo: delegate_to_yugo is how you reach him."""

TOOLS: list[dict[str, Any]] = [
    {"type": "function", "name": "delegate_to_yugo",
     "description": ("Hand real work to Yugo, Harsha's full agent (all tools, Opus). Returns immediately; "
                     "the work runs in the background and its result is announced to you when it lands."),
     "parameters": {"type": "object", "properties": {
         "request": {"type": "string",
                     "description": "What Harsha wants, the intent, and every bit of context Yugo needs."}},
         "required": ["request"]}},
    {"type": "function", "name": "yugo_jobs",
     "description": "Status of work delegated to Yugo on this call: running jobs and finished results.",
     "parameters": {"type": "object", "properties": {}}},
    {"type": "function", "name": "board_status",
     "description": "Harsha's chairman board: open decisions that need him (with recommendations) and action items.",
     "parameters": {"type": "object", "properties": {}}},
    {"type": "function", "name": "linear_issues",
     "description": "Search Linear issues by text, or fetch one issue by identifier like ENG-123.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string", "description": "Words to search in issue titles/descriptions."},
         "issue_id": {"type": "string", "description": "An identifier like ENG-123."},
         "mine": {"type": "boolean", "description": "Only Harsha's in-progress issues."}}}},
    {"type": "function", "name": "slack_dm",
     "description": "The latest messages in Harsha's Slack DM with Yugo (where Yugo reports work).",
     "parameters": {"type": "object", "properties": {
         "limit": {"type": "integer", "description": "How many messages, default 6."}}}},
    {"type": "function", "name": "calendar",
     "description": "Harsha's Google Calendar events from now through the next N hours (default 12).",
     "parameters": {"type": "object", "properties": {
         "hours": {"type": "integer", "description": "Hours ahead to look, default 12."}}}},
]


# ── tiny HTTP helpers ────────────────────────────────────────────────────────────────────────

def _env(name: str) -> str:
    """Secrets from the process env, else ``<HERMES_HOME>/.env`` (the gateway loads it at boot)."""
    if value := os.getenv(name):
        return value
    from hermes_constants import get_hermes_home
    try:
        with open(os.path.join(str(get_hermes_home()), ".env"), encoding="utf-8") as fh:
            for line in fh:
                key, sep, val = line.strip().partition("=")
                if sep and key == name:
                    return val.strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


def _http_json(url: str, *, headers: Optional[dict[str, str]] = None, data: Optional[bytes] = None,
               timeout: float = DEFAULT_BUDGET_S) -> Any:
    req = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _home(*parts: str) -> str:
    from hermes_constants import get_hermes_home
    return os.path.join(str(get_hermes_home()), *parts)


def _clip(text: str, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


# ── lookups (blocking; called through asyncio.to_thread under the budget) ─────────────────────

def fetch_board(max_stale_s: float = 120) -> dict[str, Any]:
    """Board from the prefetch cache when fresh (instant), else live from flowdeck."""
    try:
        with open(_home("cache", "voice-status.json"), encoding="utf-8") as fh:
            cache = json.load(fh)
        if time.time() - float(cache.get("updated_at") or 0) <= max_stale_s:
            return {"decisions": (cache.get("chairman") or {}).get("decisions") or [],
                    "action_items": cache.get("action_items") or [], "source": "cache"}
    except (OSError, ValueError, TypeError):
        pass
    data = _http_json(f"{BOARD_URL}/api/chairman")
    return {"decisions": data.get("decisions") or [], "action_items": [], "source": "live"}


def board_summary(board: dict[str, Any], *, decisions: int = 5, items: int = 5) -> str:
    from plugins.platforms.discord.voice_fast_dispatch import board_counts, is_delegated
    all_rows = [d for d in board.get("decisions") or [] if isinstance(d, dict) and d.get("question")]
    rows = [f"COUNT (say it this way, never call handed-off tasks decisions): {board_counts(all_rows)}."] if all_rows else []
    for d in sorted(all_rows, key=lambda d: d.get("priority") or 9)[:decisions]:
        if is_delegated(d):
            rows.append(f"- Handed-off task (status, not a decision): {_clip(d.get('question'), 160)} "
                        f"Next: {_clip(d.get('recommendation'), 120)}")
            continue
        rows.append(f"- Decision ({d.get('urgency') or 'normal'}): {_clip(d.get('question'), 160)} "
                    f"Recommended: {_clip(d.get('recommendation'), 120)}")
    for c in (board.get("action_items") or [])[:items]:
        rows.append(f"- Action item: {_clip(c.get('text'), 140)}")
    return "\n".join(rows) or "Nothing open on the board."


class LinearMcp:
    """Minimal streamable-HTTP MCP client for Linear's server; one session reused across calls."""

    def __init__(self) -> None:
        self.session: Optional[str] = None
        self._rid = 0
        self._lock = threading.Lock()  # one JSON-RPC exchange at a time on the shared session

    def _token(self) -> str:
        with open(_home("mcp-tokens", "linear.json"), encoding="utf-8") as fh:
            return json.load(fh)["access_token"]

    def _rpc(self, method: str, params: Optional[dict] = None, *, notify: bool = False,
             timeout: float = DEFAULT_BUDGET_S) -> Any:
        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not notify:
            self._rid += 1
            body["id"] = self._rid
        if params is not None:
            body["params"] = params
        headers = {"Authorization": f"Bearer {self._token()}", "Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        req = urllib.request.Request(LINEAR_MCP, data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            self.session = resp.headers.get("Mcp-Session-Id") or self.session
            raw = resp.read().decode("utf-8", "replace")
            if resp.headers.get("Content-Type", "").startswith("text/event-stream"):
                raw = ([ln[5:].strip() for ln in raw.splitlines() if ln.startswith("data:")] or [""])[-1]
        if not raw.strip():
            return None
        msg = json.loads(raw)
        if "error" in msg:
            raise RuntimeError(f"linear {method}: {msg['error']}")
        return msg.get("result")

    def connect(self) -> None:
        self.session = None
        self._rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                 "clientInfo": {"name": "hermes-jarvis", "version": "1"}}, timeout=5)
        self._rpc("notifications/initialized", notify=True, timeout=5)

    def call(self, name: str, arguments: dict[str, Any], timeout: float = DEFAULT_BUDGET_S) -> str:
        with self._lock:
            return self._call(name, arguments, timeout)

    def _call(self, name: str, arguments: dict[str, Any], timeout: float) -> str:
        if not self.session:
            self.connect()
        try:
            result = self._rpc("tools/call", {"name": name, "arguments": arguments}, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code not in (400, 401, 404):  # expired session/token: reconnect once
                raise
            self.connect()
            result = self._rpc("tools/call", {"name": name, "arguments": arguments}, timeout=timeout)
        return "".join(c.get("text", "") for c in (result or {}).get("content") or [] if c.get("type") == "text")


_LINEAR = LinearMcp()


def linear_issues(query: str = "", issue_id: str = "", mine: bool = False, timeout: float = DEFAULT_BUDGET_S) -> str:
    """One issue by identifier, or up to 5 by text search / Harsha's in-progress issues."""
    if issue_id:
        raw = _LINEAR.call("get_issue", {"id": issue_id.strip().upper()}, timeout)
        issue = json.loads(raw) if raw.strip().startswith("{") else {"text": raw}
        keep = ("id", "title", "status", "priority", "assignee", "updatedAt")
        out = {k: issue.get(k) for k in keep if issue.get(k)} or issue
        out["description"] = _clip(issue.get("description"), 400)
        return json.dumps(out)[:1500]
    args: dict[str, Any] = {"limit": 5}
    if query:
        args["query"] = query
    if mine:
        args.update(assignee="me", state="started")
    data = json.loads(raw) if (raw := _LINEAR.call("list_issues", args, timeout)).strip().startswith("{") else {}
    rows = [{"id": i.get("id"), "title": _clip(i.get("title"), 120), "status": i.get("status"),
             "assignee": i.get("assignee")} for i in data.get("issues") or []]
    return json.dumps({"issues": rows, "note": "no matches" if not rows else None})


def slack_dm(limit: int = 6, *, oldest: float = 0, timeout: float = DEFAULT_BUDGET_S) -> list[dict[str, Any]]:
    params = {"channel": SLACK_DM, "limit": max(1, min(int(limit or 6), 50))}
    if oldest:
        params["oldest"] = f"{oldest:.6f}"
    data = _http_json("https://slack.com/api/conversations.history?" + urllib.parse.urlencode(params),
                      headers={"Authorization": f"Bearer {_env('SLACK_BOT_TOKEN')}"}, timeout=timeout)
    if not data.get("ok"):
        raise RuntimeError(f"slack: {data.get('error')}")
    out = []
    for m in data.get("messages") or []:
        who = "Yugo" if m.get("bot_id") else "Harsha"
        out.append({"who": who, "ago_min": round((time.time() - float(m.get("ts") or 0)) / 60),
                    "text": _clip(m.get("text"), 220)})
    return out


_GOOGLE: dict[str, Any] = {"token": "", "expiry": 0.0}


def _google_token(timeout: float) -> str:
    if _GOOGLE["token"] and time.time() < _GOOGLE["expiry"] - 60:
        return _GOOGLE["token"]
    with open(_home("google_token.json"), encoding="utf-8") as fh:
        tok = json.load(fh)
    expiry = tok.get("expiry") or ""
    try:
        exp = datetime.fromisoformat(expiry.replace("Z", "+00:00")).timestamp() if expiry else 0.0
    except ValueError:
        exp = 0.0
    if tok.get("token") and time.time() < exp - 60:
        _GOOGLE.update(token=tok["token"], expiry=exp)
        return tok["token"]
    body = urllib.parse.urlencode({"client_id": tok["client_id"], "client_secret": tok["client_secret"],
                                   "refresh_token": tok["refresh_token"], "grant_type": "refresh_token"}).encode()
    fresh = _http_json(tok.get("token_uri") or "https://oauth2.googleapis.com/token", data=body,
                       headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=timeout)
    _GOOGLE.update(token=fresh["access_token"], expiry=time.time() + float(fresh.get("expires_in") or 3000))
    return _GOOGLE["token"]


def calendar(hours: int = 12, timeout: float = DEFAULT_BUDGET_S) -> list[dict[str, Any]]:
    started = time.monotonic()
    token = _google_token(timeout)
    now = datetime.now(UTC)
    params = {"timeMin": now.isoformat(), "timeMax": (now + timedelta(hours=max(1, min(int(hours or 12), 72)))).isoformat(),
              "singleEvents": "true", "orderBy": "startTime", "maxResults": 10}
    data = _http_json("https://www.googleapis.com/calendar/v3/calendars/primary/events?" + urllib.parse.urlencode(params),
                      headers={"Authorization": f"Bearer {token}"},
                      timeout=max(0.2, timeout - (time.monotonic() - started)))
    return [{"title": _clip(e.get("summary") or "(no title)", 100),
             "start": (e.get("start") or {}).get("dateTime") or (e.get("start") or {}).get("date"),
             "attendees": len(e.get("attendees") or [])} for e in data.get("items") or []]


def warm_lookups() -> None:
    """Open the Linear MCP session at call start so the first lookup skips the ~300 ms handshake."""
    try:
        _LINEAR.connect()
    except Exception as exc:  # health: allow BLE001 -- a cold first lookup is the only cost
        logger.info("Realtime: Linear warm-up failed: %s", f"{type(exc).__name__}: {exc}"[:160])


# ── call-start briefing ──────────────────────────────────────────────────────────────────────

def _cron_digest(since: float) -> str:
    try:
        with open(_home("cron", "jobs.json"), encoding="utf-8") as fh:
            jobs = json.load(fh)
    except (OSError, ValueError):
        return ""
    jobs = jobs.get("jobs", []) if isinstance(jobs, dict) else jobs
    ran, failing = 0, []
    for j in jobs:
        last = j.get("last_run_at") or ""
        try:
            at = datetime.fromisoformat(str(last).replace("Z", "+00:00")).timestamp() if last else 0
        except ValueError:
            at = 0
        if at >= since:
            ran += 1
            if j.get("enabled", True) and (j.get("failure_streak") or 0) > 0:
                failing.append(f"{j.get('name')} ({j.get('failure_streak')} failures: {_clip(j.get('last_error'), 80)})")
    out = f"{ran} cron jobs ran in the last 24h"
    return out + (f"; failing: {'; '.join(failing[:4])}" if failing else "; none failing")


def _jarvis_digest(since: float) -> list[str]:
    rows = []
    try:
        with open(_home("logs", "jarvis.jsonl"), encoding="utf-8") as fh:
            lines = fh.readlines()[-400:]
    except OSError:
        return rows
    for line in lines:
        try:
            r = json.loads(line)
            at = datetime.fromisoformat(r["at"]).timestamp()
        except (ValueError, KeyError, TypeError):
            continue
        if at >= since and r.get("event") == "yugo_done" and r.get("exit_code") == 0 and r.get("result"):
            rows.append(f"- {round((time.time() - at) / 3600, 1)}h ago Yugo finished: {_clip(r['result'], 200)}")
    return rows[-4:]


def build_briefing(*, window_s: float = 86400, timeout: float = 3.0) -> str:
    """Compact text briefing of the last 24h (no LLM: the talker summarizes it aloud). Each
    source is best effort and says so when it fails, so a dead source never blocks the call."""
    since = time.time() - window_s
    parts = []
    try:
        parts.append("BOARD (open now):\n" + board_summary(fetch_board(), decisions=6, items=6))
    except Exception as exc:  # health: allow BLE001 -- one failed source must not sink the briefing
        parts.append(f"BOARD: unavailable ({type(exc).__name__})")
    try:
        msgs = [m for m in slack_dm(25, oldest=since, timeout=timeout) if not m["text"].startswith((":recycle:", ":warning:"))]
        parts.append("SLACK DM WITH YUGO (last 24h, newest first):\n"
                     + ("\n".join(f"- {m['who']}, {m['ago_min']} min ago: {m['text']}" for m in msgs[:10]) or "- quiet"))
    except Exception as exc:  # health: allow BLE001 -- one failed source must not sink the briefing
        parts.append(f"SLACK: unavailable ({type(exc).__name__})")
    if done := _jarvis_digest(since):
        parts.append("YUGO VOICE HANDOFFS (last 24h):\n" + "\n".join(done))
    if cron := _cron_digest(since):
        parts.append("CRON: " + cron)
    try:
        events = calendar(12, timeout=timeout)
        parts.append("CALENDAR (next 12h):\n" + ("\n".join(f"- {e['start']}: {e['title']}" for e in events[:6]) or "- nothing"))
    except Exception as exc:  # health: allow BLE001 -- one failed source must not sink the briefing
        parts.append(f"CALENDAR: unavailable ({type(exc).__name__})")
    return "\n\n".join(parts)


# ── Yugo delegation ──────────────────────────────────────────────────────────────────────────

@dataclass
class YugoJob:
    id: str
    request: str
    started_at: float = field(default_factory=time.time)
    pid: str = ""
    exited_at: float = 0.0
    exit_code: Any = None
    result: str = ""


class YugoJobs:
    """Background Yugo runs for one call. ``start`` returns at once; ``on_done(job)`` fires when a run exits."""

    def __init__(self, cfg: dict[str, Any], on_done: Callable[[YugoJob], Awaitable[None]], *,
                 spawn: Optional[Callable[[str, str], str]] = None, poll: Optional[Callable[[str], Any]] = None) -> None:
        self.cfg = cfg
        self.on_done = on_done
        self.jobs: list[YugoJob] = []
        self._spawn = spawn or self._spawn_process
        self._poll = poll or self._poll_process
        self._tasks: set[asyncio.Task] = set()

    def _spawn_process(self, command: str, task_id: str) -> str:
        from terminal_backends.process_registry import process_registry
        cwd = os.path.expanduser(str(self.cfg.get("workdir") or "~"))
        return process_registry.spawn_local(command, cwd=cwd, task_id=task_id).id

    @staticmethod
    def _poll_process(pid: str) -> Any:
        from terminal_backends.process_registry import process_registry
        return process_registry.get(pid)

    def start(self, request: str, history: list[tuple[str, str]], asked: str = "") -> YugoJob:
        """*asked*: Harsha's literal words since the last handoff (the session's input transcript);
        *request* is the talker's paraphrase of them, briefed as its read of what he wants."""
        job = YugoJob(id=uuid.uuid4().hex[:6], request=request)
        os.makedirs(jarvis.jarvis_dir(), exist_ok=True)
        brief = os.path.join(jarvis.jarvis_dir(), f"realtime-{time.strftime('%Y%m%d-%H%M%S')}-{job.id}.md")
        with open(brief, "w", encoding="utf-8") as fh:
            fh.write(jarvis.handoff_brief(asked or request, request, history, self.ledger()))
        job.pid = self._spawn(jarvis.build_yugo_command(brief, self.cfg), f"jarvis-rt-{job.id}")
        self.jobs = (self.jobs + [job])[-10:]
        task = asyncio.ensure_future(self._watch(job))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        jarvis.log_event("handoff", talker="realtime", yugo_pid=job.pid, intent=request, brief=brief)
        return job

    async def _watch(self, job: YugoJob) -> None:
        interval = float(self.cfg.get("watch_interval_s") or 3)
        while True:
            await asyncio.sleep(interval)
            proc = self._poll(job.pid)
            if proc is None or getattr(proc, "exited", False):
                break
        job.exited_at = time.time()
        job.exit_code = getattr(proc, "exit_code", None)
        job.result = jarvis.spoken_result(getattr(proc, "output_buffer", "") or "")
        jarvis.save_result(job.request, job.result, job.exit_code)
        jarvis.log_event("yugo_done", talker="realtime", yugo_pid=job.pid, exit_code=job.exit_code,
                         duration_s=round(job.exited_at - job.started_at), result=job.result or None)
        try:
            await self.on_done(job)
        except Exception:  # health: allow BLE001 -- a failed announce is logged, the result is persisted
            logger.warning("Realtime: announcing Yugo job %s failed", job.id, exc_info=True)

    def ledger(self) -> str:
        """The jobs already started on this call, in the Jarvis path's ``describe_handoffs`` form."""
        rows = [{"intent": _clip(j.request, 160), "started_at": j.started_at, "exited_at": j.exited_at,
                 "exit_code": j.exit_code} for j in self.jobs]
        return jarvis.describe_handoffs(rows, time.time()) if rows else ""

    def describe(self) -> str:
        now = time.time()
        rows = []
        for j in self.jobs:
            if not j.exited_at:
                rows.append({"request": _clip(j.request, 120), "state": f"running {round(now - j.started_at)}s"})
            else:
                rows.append({"request": _clip(j.request, 120), "state": "done" if j.exit_code == 0 else "failed",
                             "finished_s_ago": round(now - j.exited_at), "result": _clip(j.result, 300)})
        return json.dumps({"jobs": rows} if rows else {"jobs": [], "note": "nothing delegated on this call"})

    def cancel(self) -> None:
        for t in list(self._tasks):
            t.cancel()


# ── dispatch ─────────────────────────────────────────────────────────────────────────────────

class Talker:
    """Runs one tool call from the Realtime session. Lookups are budgeted; every result is a JSON
    string; every call logs one ``lookup`` row (``ms``, ``ok``) to voice-latency.jsonl."""

    def __init__(self, cfg: dict[str, Any], jobs: YugoJobs, history: Callable[[], list[tuple[str, str]]],
                 log_row: Callable[[dict[str, Any]], None], asked: Callable[[], str] = lambda: "") -> None:
        self.cfg = cfg
        self.jobs = jobs
        self.history = history
        self.asked = asked
        self.log_row = log_row
        self.budget = float(cfg.get("lookup_budget_s") or DEFAULT_BUDGET_S)

    async def __call__(self, name: str, args: dict[str, Any]) -> str:
        started = time.monotonic()
        ok = True
        try:
            out = await self._run(name, args)
        except TimeoutError:
            ok, out = False, json.dumps({"error": f"{name} took longer than {self.budget:.1f}s",
                                         "hint": "tell Harsha it is slow and offer to have Yugo check"})
        except Exception as exc:  # health: allow BLE001 -- the model gets the failure, the call goes on
            ok, out = False, json.dumps({"error": f"{type(exc).__name__}: {exc}"[:300],
                                         "hint": "say the lookup failed and offer to have Yugo check"})
        self.log_row({"kind": "lookup", "tool": name, "ms": round((time.monotonic() - started) * 1000), "ok": ok})
        return out

    async def _budgeted(self, fn: Callable[..., Any], *args: Any) -> Any:
        return await asyncio.wait_for(asyncio.to_thread(fn, *args), self.budget)

    async def _run(self, name: str, args: dict[str, Any]) -> str:
        if name == "delegate_to_yugo":
            request = str(args.get("request") or "").strip()
            if not request:
                return json.dumps({"error": "empty request"})
            job = self.jobs.start(request, self.history(), self.asked())
            return json.dumps({"status": "started", "job": job.id,
                               "note": "Yugo is working in the background; you will be told the result."})
        if name == "yugo_jobs":
            return self.jobs.describe()
        if name == "board_status":
            return board_summary(await self._budgeted(fetch_board))
        if name == "linear_issues":
            return await self._budgeted(linear_issues, str(args.get("query") or ""), str(args.get("issue_id") or ""),
                                        bool(args.get("mine")), self.budget)
        if name == "slack_dm":
            return json.dumps({"messages": await self._budgeted(slack_dm, int(args.get("limit") or 6))})
        if name == "calendar":
            return json.dumps({"events": await self._budgeted(calendar, int(args.get("hours") or 12), self.budget)})
        return json.dumps({"error": f"unknown tool {name}"})
