"""Parallel job-group dispatch for the voice line (``voice.fast_dispatch.jobs`` in config.yaml).

The shape is Pipecat's status-router + job-group pattern without the Pipecat dependency (it is not
installed, and the pattern is one ``asyncio`` fan-out): a regex router picks the intent, the caller
speaks an instant cached ack, a job group runs N LLM workers concurrently (each fetches its own
source, then a Haiku pass keeps only what bears on the question), and one Haiku synthesis turns the
collected notes into 1-3 spoken sentences. A worker that fails or times out is dropped from the
group, never blocking the rest. When the notes cannot answer, synthesis says ``ESCALATE`` and the
caller hands the question to the background ``claude -p`` worker (voice_fast_dispatch.py)."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger("plugins.platforms.discord.adapter")

JOB_ACK = "Working on it."
ESCALATE = "ESCALATE"
_NONE = "NONE"

_LEAD = r"^\W*(?:(?:hey|ok(?:ay)?|so|um+|uh+|and|jarvis|hermes)\b[\s,.!]*)*"
# "what's the status of X" / "check on X" / "how's X going" / "any update on X" / "where are we with X"
_CHECK_RE = re.compile(
    _LEAD + r"(?:what(?:'s| is)?\s+(?:the\s+)?(?:status|latest|update)\s+(?:of|on|with)"
    r"|(?:status|updates?)\s+(?:of|on)|check\s+(?:on|in on)|any\s+(?:news|updates?)\s+(?:on|about|with)"
    r"|where\s+are\s+we\s+(?:on|with)|how(?:'s| is)(?=\s+.+\s+going\b))\s+(?P<topic>.+?)[\s?.!]*$",
    re.IGNORECASE)
_GOING_TAIL = re.compile(r"\s+going$", re.IGNORECASE)
_SMALL_TALK = frozenset({"it", "that", "this", "things", "everything", "you", "life", "your day"})


@dataclass(frozen=True)
class Job:
    question: str
    topic: str = ""


def match_job(text: str) -> Optional[Job]:
    """A topical status/check question for the job group, or None."""
    m = _CHECK_RE.search((text or "").strip())
    if not m:
        return None
    topic = _GOING_TAIL.sub("", m.group("topic")).strip()
    return Job(text.strip(), topic) if topic and topic.lower() not in _SMALL_TALK else None


# ── sources ──────────────────────────────────────────────────────────────────────────────────


def _get_json(url: str, timeout: float) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.load(resp)


def _read_json(path: str) -> Any:
    try:
        with open(os.path.expanduser(path), encoding="utf-8-sig") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _cache(cfg: dict[str, Any]) -> dict[str, Any]:
    from plugins.platforms.discord.voice_fast_dispatch import read_status_cache, status_cache_path
    return read_status_cache(status_cache_path(cfg))


def format_decisions(decisions: list) -> str:
    rows = sorted((d for d in decisions if isinstance(d, dict) and d.get("question")),
                  key=lambda d: (d.get("priority") or 9, str(d.get("project") or "")))
    from plugins.platforms.discord.voice_fast_dispatch import board_counts, is_delegated
    lines = [f"P{d.get('priority') or '?'} [{d.get('project') or '-'}/{d.get('urgency') or '-'}] "
             f"{'(handed-off task status, not a decision) ' if is_delegated(d) else ''}"
             f"{d['question']} (recommended: {d.get('recommendation') or 'none'})" for d in rows]
    return "\n".join([f"Counts: {board_counts(rows)}."] + lines) if rows else ""


async def fetch_board(cfg: dict[str, Any]) -> str:
    """Live chairman board; the prefetched snapshot when the board server does not answer."""
    url = str(cfg.get("board_url") or "http://127.0.0.1:4747").rstrip("/") + "/api/chairman"
    try:
        data = await asyncio.to_thread(_get_json, url, 3)
        return format_decisions(data.get("decisions") or [])
    except Exception as exc:
        cached = (_cache(cfg).get("chairman") or {}).get("decisions")
        if not isinstance(cached, list):
            raise
        logger.info("Voice job board_fetcher: live board unreachable (%s); using the snapshot", exc)
        return format_decisions(cached)


async def fetch_meetings(cfg: dict[str, Any]) -> str:
    """Recent Fathom meetings from the prefetched snapshot (voice_status_prefetch.py refreshes it)."""
    meetings = _cache(cfg).get("meetings")
    if not isinstance(meetings, list):
        raise RuntimeError("no meeting snapshot")
    return "\n".join(f"{m.get('date') or '?'}: {str(m.get('title') or 'Untitled').strip()}"
                     for m in meetings if isinstance(m, dict))


_TAG = re.compile(r"^\s*\[[^\]]*\]\s*")
_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> frozenset:
    return frozenset(w for w in _WORD.findall(_TAG.sub("", text).lower()) if len(w) > 2)


def dedup_items(items: list[str], threshold: float = 0.6) -> list[str]:
    """Drop items whose word set overlaps an earlier one by ``threshold`` (Jaccard); keeps the first."""
    kept: list[tuple[str, frozenset]] = []
    for item in items:
        words = _tokens(item)
        if not words or any(len(words & seen) / len(words | seen) >= threshold for _, seen in kept):
            continue
        kept.append((item, words))
    return [item for item, _ in kept]


async def fetch_action_items(cfg: dict[str, Any]) -> str:
    """Open board commitments plus CEO backlog titles, near-duplicates merged."""
    items = [str(a["text"]) for a in _cache(cfg).get("action_items") or [] if isinstance(a, dict) and a.get("text")]
    if cfg.get("backlog_path"):
        backlog_path = str(cfg["backlog_path"])
    else:
        from hermes_constants import get_hermes_home
        backlog_path = os.path.join(str(get_hermes_home()), "scripts", "ceo_backlog.json")
    backlog = await asyncio.to_thread(_read_json, backlog_path)
    if isinstance(backlog, dict):
        items += [str(b["title"]) for b in backlog.get("all") or [] if isinstance(b, dict) and b.get("title")]
    if not items:
        raise RuntimeError("no action items or backlog")
    return "\n".join(dedup_items(items))


# ── workers + job group ──────────────────────────────────────────────────────────────────────


async def _llm(cfg: dict[str, Any], system: str, user: str, max_tokens: int) -> str:
    from agent.auxiliary_client import async_call_llm, extract_content_or_reasoning
    resp = await async_call_llm(
        task="voice_jobs", provider=str(cfg.get("provider") or "anthropic"),
        model=str(cfg.get("model") or "claude-haiku-4-5"), temperature=0, max_tokens=max_tokens,
        timeout=float(cfg.get("worker_timeout_s") or 8),
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return (extract_content_or_reasoning(resp) or "").strip()


@dataclass(frozen=True)
class LLMWorker:
    name: str
    describes: str
    fetch: Callable[[dict[str, Any]], Awaitable[str]]

    async def run(self, job: Job, cfg: dict[str, Any]) -> str:
        """Notes relevant to *job* from this worker's source; "" when nothing bears on it."""
        data = await self.fetch(cfg)
        if not data.strip():
            return ""
        about = f"anything about {job.topic!r}" if job.topic else "whatever bears on the question"
        system = (f"You are the {self.name} worker for a hands-free voice assistant. Your data is "
                  f"{self.describes}. List every item that mentions or relates to {about}, including "
                  f"partial name matches, keeping each item's status and priority, as at most 5 terse lines. "
                  f"If no item relates, reply exactly {_NONE}.")
        notes = await _llm(cfg, system, f"Question: {job.question}\n\nData:\n{data[:6000]}", 300)
        return "" if notes.upper().startswith(_NONE) else notes


WORKERS: tuple[LLMWorker, ...] = (
    LLMWorker("board_fetcher", "the decisions board: open decisions waiting on the user, by priority", fetch_board),
    LLMWorker("meeting_puller", "recent meeting titles with dates (Fathom)", fetch_meetings),
    LLMWorker("action_item_dedup", "open action items and backlog tasks, near-duplicates already merged",
              fetch_action_items),
)


async def _run_worker(worker: LLMWorker, job: Job, cfg: dict[str, Any]) -> Optional[str]:
    started = time.monotonic()
    try:
        notes = await asyncio.wait_for(worker.run(job, cfg), float(cfg.get("worker_timeout_s") or 8))
    except Exception as exc:  # health: allow BLE001 -- one dead source (any failure) must not sink the group
        logger.info("Voice job worker %s failed after %.0fms: %s", worker.name,
                    (time.monotonic() - started) * 1000, f"{type(exc).__name__}: {exc}"[:200])
        return None
    logger.info("Voice job worker %s done in %.0fms (%d chars)", worker.name,
                (time.monotonic() - started) * 1000, len(notes))
    return notes


async def run_job_group(job: Job, cfg: dict[str, Any], workers: tuple[LLMWorker, ...] = WORKERS) -> str:
    """Fan *job* out to every worker concurrently, then synthesize one spoken answer.
    Returns ``ESCALATE`` when the collected notes cannot answer the question."""
    results = await asyncio.gather(*(_run_worker(w, job, cfg) for w in workers))
    if all(r is None for r in results):
        return "I couldn't reach the board, meetings, or backlog just now."
    notes = "\n\n".join(f"[{w.name}]\n{r}" for w, r in zip(workers, results) if r)
    if not notes:
        return ESCALATE
    system = ("You answer Harsha's question on his hands-free voice line. Reply in 1 to 3 short spoken "
              "sentences: no markdown, lists, links, or IDs. Use only the worker notes; highest priority "
              f"first. If the notes do not answer the question, reply exactly {ESCALATE}.")
    answer = await _llm(cfg, system, f"Question: {job.question}\n\nWorker notes:\n{notes}", 200)
    return ESCALATE if not answer or answer.upper().startswith(ESCALATE) else answer
