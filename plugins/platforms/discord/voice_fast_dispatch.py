"""Instant voice-line fast path (``voice.fast_dispatch`` in config.yaml): regex intent, no LLM.

Status questions are answered from ``<HERMES_HOME>/cache/voice-status.json`` (kept fresh by the
``voice_status_prefetch.py`` cron script); work requests start a background ``claude -p`` process
whose completion notice is routed back into the voice session, the same contract as
``terminal(background=true, notify=true)``. With ``fast_dispatch.jobs`` on, topical checks ("check on
X") and lookups go to the parallel worker group in pipecat_dispatcher.py instead. Anything else falls
through to the regular LLM turn.
Spec: ``~/.hermes/voice-dispatch-spec.md``."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import shlex
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Optional

logger = logging.getLogger("plugins.platforms.discord.adapter")

# Whisper keeps the filler a sentence starts with; the spec's ``^`` anchors would miss "So, what's ...".
_LEAD = r"^\W*(?:(?:hey|ok(?:ay)?|so|um+|uh+|and|jarvis|hermes)\b[\s,.!]*)*"
_STATUS_RE = re.compile(_LEAD + r"what.*\b(?:status|board|going on|need to do)\b", re.IGNORECASE)
_MEETINGS_RE = re.compile(_LEAD + r"any\b.*\b(?:fathoms?|meetings?)\b", re.IGNORECASE)
_LOOKUP_RE = re.compile(
    _LEAD + r"(?:check|pull|what)\b.*\b(?:fathoms?|meetings?|decisions?|decided?|transcripts?)\b", re.IGNORECASE)
_BUILD_RE = re.compile(_LEAD + r"(?:build|implement|set up|create)\b", re.IGNORECASE)
_MIN_WORK_WORDS = 3  # "Build." alone is a fragment, not a task

STATUS, MEETINGS, LOOKUP, BUILD = "status", "meetings", "lookup", "build"
WORK_KINDS = frozenset({LOOKUP, BUILD})

WORK_ACKS = ("Starting that now, I'll ping you when it's done.", "On it, running that in the background.",
             "Got it, kicked that off. I'll let you know.")


@dataclass(frozen=True)
class FastPath:
    kind: str
    text: str


def classify(text: str) -> Optional[FastPath]:
    """Fast-path intent for *text*, or None for the regular LLM path. Order is the spec's tree."""
    text = (text or "").strip()
    if not text:
        return None
    if _STATUS_RE.search(text):
        return FastPath(STATUS, text)
    if _MEETINGS_RE.search(text):
        return FastPath(MEETINGS, text)
    if len(text.split()) >= _MIN_WORK_WORDS:
        if _LOOKUP_RE.search(text):
            return FastPath(LOOKUP, text)
        if _BUILD_RE.search(text):
            return FastPath(BUILD, text)
    return None


def status_cache_path(cfg: dict[str, Any]) -> str:
    if cfg.get("cache_path"):
        return os.path.expanduser(str(cfg["cache_path"]))
    from hermes_constants import get_hermes_home
    return os.path.join(str(get_hermes_home()), "cache", "voice-status.json")


def read_status_cache(path: str) -> dict[str, Any]:
    """The prefetched status snapshot; ``{}`` when missing or unreadable."""
    try:
        with open(path, encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


_URGENCY = {"high": 0, "medium": 1, "low": 2}


def _numbered(items: list[str]) -> str:
    words = ("One", "Two", "Three")
    return " ".join(f"{words[i]}, {item.rstrip('.?!')}." for i, item in enumerate(items[:3]))


def _spoken_date(iso_date: str, now: float) -> str:
    today = time.localtime(now)
    for offset, word in ((0, "today"), (1, "yesterday")):
        if iso_date == time.strftime("%Y-%m-%d", time.localtime(time.mktime(today) - offset * 86400)):
            return word
    return iso_date


def _age_prefix(cache: dict[str, Any], now: float, max_stale_s: float, stamp: str = "updated_at") -> str:
    age = now - float(cache.get(stamp) or 0)
    return f"As of {max(1, round(age / 60))} minutes ago. " if age > max_stale_s else ""


# Flowdeck's /api/chairman mixes two kinds of rows into "decisions": real asks for Harsha and delegated-work status
# (source "delegated": a handed-off task that failed, is stuck, or finished but was never reported). Counting both
# as "N decisions need you" overstated what needs him, so every spoken count goes through these two helpers.
_DELEGATED_PREFIX = re.compile(r"^(?:Failed|Stuck|Finished, not yet reported):", re.IGNORECASE)
_DELEGATED_STATES = (("failed", "failed", "failed"), ("stuck", "is stuck", "are stuck"),
                     ("finished", "finished but was never reported", "finished but were never reported"))


def is_delegated(d: dict[str, Any]) -> bool:
    """Delegated-work status row, not a decision (older caches lack ``source``; the question prefix decides)."""
    return d.get("source") == "delegated" or bool(_DELEGATED_PREFIX.match(str(d.get("question") or "")))


def _delegated_state(d: dict[str, Any]) -> str:
    state = str(d.get("delegatedState") or "").lower()
    if state in ("failed", "stuck", "finished"):
        return state
    q = str(d.get("question") or "").lower()
    return "failed" if q.startswith("failed") else "stuck" if q.startswith("stuck") else "finished"


def board_counts(decisions: list) -> str:
    """Spoken counts, decisions and handed-off tasks kept apart: "2 decisions need you; 1 handed-off task is stuck"."""
    rows = [d for d in decisions or [] if isinstance(d, dict) and d.get("question")]
    asks = sum(1 for d in rows if not is_delegated(d))
    parts = ["1 decision needs you" if asks == 1 else f"{asks} decisions need you" if asks else "No decisions need you"]
    for state, one, many in _DELEGATED_STATES:
        n = sum(1 for d in rows if is_delegated(d) and _delegated_state(d) == state)
        if n:
            parts.append(f"1 handed-off task {one}" if n == 1 else f"{n} handed-off tasks {many}")
    return "; ".join(parts)


def status_reply(kind: str, cache: dict[str, Any], *, now: Optional[float] = None,
                 max_stale_s: float = 300) -> Optional[str]:
    """Spoken 1-3 sentence answer for a STATUS/MEETINGS question, or None when the cache cannot
    answer it (missing source), so the caller falls through to the LLM."""
    now = time.time() if now is None else now
    if kind == MEETINGS:
        meetings = cache.get("meetings")
        if not isinstance(meetings, list):
            return None
        age = _age_prefix(cache, now, max_stale_s, "meetings_at")
        if not meetings:
            return age + "No recent Fathom meetings."
        latest = [f"{str(m.get('title') or 'Untitled').strip()}, {_spoken_date(str(m.get('date') or ''), now)}"
                  .rstrip(", ") for m in meetings[:3]]
        return age + "Latest meetings. " + _numbered(latest)
    chairman = cache.get("chairman")
    if not isinstance(chairman, dict):
        return None
    decisions = sorted((d for d in chairman.get("decisions") or [] if isinstance(d, dict) and d.get("question")),
                       key=lambda d: (d.get("priority") or 9, _URGENCY.get(str(d.get("urgency")), 3)))
    top = [d["question"] for d in decisions[:3]]
    top += [a["text"] for a in (cache.get("action_items") or [])
            if isinstance(a, dict) and a.get("text")][:3 - len(top)]
    if not top:
        return _age_prefix(cache, now, max_stale_s) + "Nothing needs you on the board right now."
    lead = f"{board_counts(decisions)}. Top three. " if len(decisions) > 3 else ""
    return _age_prefix(cache, now, max_stale_s) + lead + _numbered(top) + " Want more on any of these?"


def build_work_command(match: FastPath, cfg: dict[str, Any]) -> str:
    """Self-contained headless ``claude -p`` command for a WORK request."""
    task = (f"Harsha asked this on his hands-free voice line: {match.text!r}. Do it end to end "
            "without asking questions; assume sensible defaults. Never restart the Hermes gateway or run "
            "hermes update. End your output with one or two plain spoken sentences summarizing the result.")
    argv = [str(cfg.get("claude_bin") or "claude"), "-p", "--model", str(cfg.get("model") or "claude-opus-5-5"),
            "--dangerously-skip-permissions", task]
    return shlex.join(argv)


def spawn_background_task(command: str, *, cwd: str, session_key: str, session_id: str, chat_id: str,
                          user_id: str) -> str:
    """Start *command* as a tracked background process whose exit wakes the voice session, exactly
    like ``terminal(background=true, notify=true)`` from that session. Returns the process id."""
    from terminal_backends.process_registry import process_registry
    from tools.terminal_tool_background import _register_completion_watcher
    proc = process_registry.spawn_local(command, cwd=os.path.expanduser(cwd), task_id=f"voice-fast-{uuid.uuid4().hex[:8]}",
                                        session_key=session_key)
    proc.watcher_platform = "discord"
    proc.watcher_chat_id, proc.watcher_user_id, proc.parent_session_id = chat_id, user_id, session_id
    proc.notify_on_complete = True
    _register_completion_watcher(process_registry, proc, session_key)
    return proc.id


def _pcd():
    from plugins.platforms.discord import pipecat_dispatcher
    return pipecat_dispatcher


def _voice_job_for(transcript: str, match: Optional[FastPath], cfg: dict[str, Any]) -> Any:
    """The parallel job group takes topical checks ("check on X") and LOOKUP questions, which the
    board/meeting/backlog workers answer in seconds; plain status stays on the instant cache path."""
    if not (cfg.get("jobs") or {}).get("enabled"):
        return None
    pcd = _pcd()
    if (job := pcd.match_job(transcript)) is not None:
        return job
    return pcd.Job(match.text) if match is not None and match.kind == LOOKUP else None


class DiscordVoiceFastDispatchMixin:
    """``try_voice_fast_dispatch``: the gateway's voice handler calls it after authorization and
    before the LLM turn; True means the turn was fully handled here. ``resolve_session`` returns
    ``(session_key, session_id)`` of the voice conversation; only work requests need it."""

    _voice_text_channels: dict[int, Any]

    async def try_voice_fast_dispatch(self, guild_id: int, user_id: int, transcript: str, *,
                                      resolve_session: Callable[[], tuple[str, str]]) -> bool:
        cfg = self._voice_latency_cfg.get("fast_dispatch") or {}
        if not cfg.get("enabled"):
            return False
        started = time.monotonic()
        match = classify(transcript)
        if (job := _voice_job_for(transcript, match, cfg)) is not None:
            return await self._start_voice_job(guild_id, user_id, job, cfg, resolve_session)
        if match is None:
            return False
        chat_id = str(self._voice_text_channels.get(guild_id) or "")
        try:
            if match.kind in WORK_KINDS:
                session_key, session_id = resolve_session()
                if not session_id:
                    return False  # no session to deliver the completion notice to: let the LLM handle it
                command = build_work_command(match, cfg)
                pid = spawn_background_task(
                    command, cwd=str(cfg.get("workdir") or "~"), session_key=session_key,
                    session_id=session_id, chat_id=chat_id, user_id=str(user_id))
                reply = random.choice(WORK_ACKS)
                self._note_voice_turn(guild_id, handoff_id=pid)
                logger.info("Voice fast dispatch: started background %s (%s): %s", pid, match.kind, transcript[:100])
            else:
                cache = read_status_cache(status_cache_path(cfg))
                reply = status_reply(match.kind, cache, max_stale_s=float(cfg.get("max_stale_s", 300)))
                if reply is None:
                    if not (cfg.get("jobs") or {}).get("enabled"):
                        return False  # the cache cannot answer: let the LLM handle it
                    return await self._start_voice_job(guild_id, user_id, _pcd().Job(transcript), cfg, resolve_session)
        except Exception:
            logger.warning("Voice fast dispatch failed; using the regular path", exc_info=True)
            return False
        self._cancel_instant_ack(guild_id)
        self._mark_voice_turn(guild_id, "llm_first_text", mode=f"fast-{match.kind}")
        self._note_voice_turn(guild_id, reply=reply, route=f"fast-{match.kind}", intent=match.kind)
        logger.info("VOICE_FAST_DISPATCH kind=%s reply_ms=%.1f", match.kind, (time.monotonic() - started) * 1000)
        await self._speak_fast_reply(guild_id, chat_id, reply)
        return True

    async def _speak_fast_reply(self, guild_id: int, chat_id: str, text: str) -> None:
        """Fixed acks play from the pre-synthesized clip cache; dynamic text goes through TTS."""
        if text in WORK_ACKS or text == _pcd().JOB_ACK:
            pcm = await self._ack_pcm(text)
            if pcm and await self._play_ack_pcm(guild_id, pcm):
                return
        await self._speak_voice_only_reply(chat_id, text)

    async def _start_voice_job(self, guild_id: int, user_id: int, job: Any, cfg: dict[str, Any],
                               resolve_session: Callable[[], tuple[str, str]]) -> bool:
        """Instant ack now; the worker group runs as a task and speaks its answer when it lands, so
        the voice line keeps listening meanwhile."""
        chat_id = str(self._voice_text_channels.get(guild_id) or "")
        task = asyncio.ensure_future(self._finish_voice_job(guild_id, user_id, chat_id, job, cfg, resolve_session))
        tasks = self.__dict__.setdefault("_voice_job_tasks", set())
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        self._cancel_instant_ack(guild_id)
        self._mark_voice_turn(guild_id, "llm_first_text", mode="fast-job")
        self._note_voice_turn(guild_id, reply=_pcd().JOB_ACK, route="fast-job", intent=getattr(job, "topic", None))
        logger.info("VOICE_FAST_DISPATCH kind=job topic=%r: %s", job.topic, job.question[:100])
        await self._speak_fast_reply(guild_id, chat_id, _pcd().JOB_ACK)
        return True

    async def _finish_voice_job(self, guild_id: int, user_id: int, chat_id: str, job: Any, cfg: dict[str, Any],
                                resolve_session: Callable[[], tuple[str, str]]) -> None:
        pcd = _pcd()
        jobs_cfg = {**cfg, **(cfg.get("jobs") or {})}
        started = time.monotonic()
        try:
            answer = await asyncio.wait_for(pcd.run_job_group(job, jobs_cfg), float(jobs_cfg.get("total_timeout_s") or 20))
            if answer == pcd.ESCALATE:
                answer = self._escalate_voice_job(job, user_id, chat_id, cfg, resolve_session)
        except Exception as exc:
            logger.warning("Voice job failed: %s", exc, exc_info=not isinstance(exc, asyncio.TimeoutError))
            answer = "Sorry, that check failed. Ask me again, or I can dig in the background."
        logger.info("VOICE_JOB done in %.0fms: %s", (time.monotonic() - started) * 1000, answer[:120])
        await self._speak_voice_only_reply(chat_id, answer)

    @staticmethod
    def _escalate_voice_job(job: Any, user_id: int, chat_id: str, cfg: dict[str, Any],
                            resolve_session: Callable[[], tuple[str, str]]) -> str:
        """The workers' sources do not cover it: hand the question to the background claude worker."""
        session_key, session_id = resolve_session()
        if not session_id:
            return "I couldn't find that on the board, in meetings, or in the backlog."
        pid = spawn_background_task(
            build_work_command(FastPath(LOOKUP, job.question), cfg), cwd=str(cfg.get("workdir") or "~"),
            session_key=session_key, session_id=session_id, chat_id=chat_id, user_id=str(user_id))
        logger.info("Voice job escalated to background %s: %s", pid, job.question[:100])
        return "Nothing on the board covers that, so I'm digging into it in the background. I'll ping you."
