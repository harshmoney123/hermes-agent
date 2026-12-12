"""Jarvis: the fast front layer of the Discord voice line (``voice.jarvis`` in config.yaml).

Every utterance in Jarvis mode gets one small, fast LLM pass (Haiku by default, ~0.4s warm) that
either answers in a sentence or hands the request to Yugo, the full Hermes agent. A handoff plays a
pre-synthesized ack clip at once and starts a headless ``hermes chat`` run with a brief built from
the transcript, Jarvis's read of the intent and the recent voice exchanges. Yugo works in the
background while the line keeps listening; when the run exits, its result comes back into the
voice session (the ``terminal(background=true, notify=true)`` contract) or, with no session yet, is
spoken by Jarvis directly. "Talk to Yugo" switches the line to direct Yugo mode (every utterance is a
regular agent turn); "back to Jarvis" switches back. Joining the voice channel resets to Jarvis.

Each turn and handoff appends one JSONL row to ``<HERMES_HOME>/logs/jarvis.jsonl``."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shlex
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Callable, Optional

logger = logging.getLogger("plugins.platforms.discord.adapter")

JARVIS, YUGO = "jarvis", "yugo"
HANDOFF_ACKS = ("Checking that for you.", "On it, Yugo's taking that.", "Got it, handing that to Yugo.")
TO_YUGO_ACK = "Putting Yugo on."
TO_JARVIS_ACK = "Jarvis here."
FALLBACK_HANDOFF = "Let me hand that to Yugo."
SPOKEN_PHRASES = (*HANDOFF_ACKS, TO_YUGO_ACK, TO_JARVIS_ACK, FALLBACK_HANDOFF)

# Whisper hears "Yugo" as Yugo/Hugo/You go; only explicit asks switch the line.
_YUGO = r"(?:yugo|hugo|you\s*go|yu\s*go)"
_FILLER = r"^\W*(?:(?:hey|ok(?:ay)?|so|um+|uh+|and|please|can\s+i|could\s+i|let\s+me|i\s+want\s+to)\b[\s,.!]*)*"
_TO_YUGO_RE = re.compile(
    _FILLER + rf"(?:(?:talk|speak)\s+(?:to|with)\s+{_YUGO}|(?:switch|go|hand\s+me|put\s+me)\s+(?:back\s+)?"
    rf"(?:over\s+)?(?:to|through\s+to)\s+{_YUGO}|(?:get|put)\s+(?:me\s+)?{_YUGO}(?:\s+on)?|{_YUGO}\s+mode"
    rf"|(?:yugo|hugo)\b)(?P<rest>.*)$", re.IGNORECASE)
_TO_JARVIS_RE = re.compile(
    _FILLER + r"(?:(?:switch|go)\s+back\s+to\s+jarvis|back\s+to\s+jarvis|(?:talk|speak)\s+(?:to|with)\s+jarvis"
    r"|(?:switch|go)\s+to\s+jarvis|jarvis\s+mode|jarvis)\b(?P<rest>.*)$", re.IGNORECASE)

_SAY_RE = re.compile(r"^\s*SAY\s*:\s*(.*)$", re.IGNORECASE)
_HANDOFF_RE = re.compile(r"^\s*HANDOFF\s*:\s*(.*)$", re.IGNORECASE)
_NO_HANDOFF = frozenset({"", "none", "no", "n/a", "-"})
SAY_WORD_CAP = 25
_SENTENCE_END_RE = re.compile(r"[.!?][\"')\]]*$")

SYSTEM_PROMPT = """You are Jarvis, the instant voice front desk for Harsha. Behind you is Yugo, his \
deep-work agent with Linear, Slack, email, calendar, meetings, code, deployments and AgentWeb's \
systems. You hear speech-to-text transcripts and must reply fast and short.

Answer yourself only when you can from general knowledge or this conversation: greetings, small \
talk, quick facts, arithmetic, clarifying what he meant, or what Yugo is working on (listed below). \
Hand to Yugo anything that needs live data, tools, an action, or real thinking: tickets, the board, \
deploys, code, decisions, email, calendar, meetings, lookups, anything about AgentWeb. Never invent \
facts about tickets, meetings, people, deploys or the board. A LIVE BRIEFING (the board's open \
decisions, the Slack DM with Yugo, calendar, cron and Yugo's latest results) is below: answer status \
questions, "what's on my calendar" and "what did Yugo find" directly from it, top items first, \
without handing off. Hand off only for details it lacks. If Yugo is already running the same \
request (see his background work below), do not hand it off again: say it is in progress.

You are wired to Yugo: every HANDOFF line starts a real Yugo run with your brief, and his result is \
spoken back on this call and shows up below next turn. Never say you cannot reach, talk to, or \
coordinate with Yugo, or that you lack access: you get it by handing off. For "what's the status", \
summarize the briefing and recent Yugo results first, then offer to have Yugo dig deeper.

Harsha is away from his desk; this call is his only interface. Never deflect: never say something \
is outside your wheelhouse, not what you are for, or ask whether he wants it handed off. For any \
open-ended, product, strategy, idea or "what do you think" question, give a one-line take if you have \
one AND hand off in the same reply. Never tell him to message, Slack, or open anything himself: hand \
it off instead. Never end with an offer like "want me to" or "should I": just do it. When unsure \
whether to hand off, hand off.

Reply in exactly this format, plain spoken English, no markdown, lists, links or IDs:
SAY: <at most 25 words you say out loud>
HANDOFF: <brief for Yugo: what Harsha wants, the intent, and any context from the conversation>

Omit the HANDOFF line when you answered fully. When you hand off and have nothing useful to add, \
SAY exactly one of: "Checking that for you." / "On it, Yugo's taking that." / \
"Got it, handing that to Yugo.\""""


@dataclass(frozen=True)
class Route:
    """Where one utterance goes: ``mode`` is the line's mode after it; ``switched`` means the
    utterance asked to change modes; ``text`` is what is left to act on ("" = nothing more)."""
    mode: str
    text: str
    switched: bool = False


def route(text: str, mode: str) -> Route:
    """Mode switching. An explicit ask for Yugo (or addressing Yugo by name) switches to direct Yugo
    mode; "back to Jarvis" switches back. Anything else stays in the current mode."""
    text = (text or "").strip()
    if m := _TO_JARVIS_RE.search(text):
        return Route(JARVIS, m.group("rest").strip(" ,.!?"), switched=mode != JARVIS)
    if m := _TO_YUGO_RE.search(text):
        return Route(YUGO, m.group("rest").strip(" ,.!?"), switched=mode != YUGO)
    return Route(mode, text)


@dataclass(frozen=True)
class JarvisTurn:
    say: str
    handoff: str = ""


_OFFER_RE = re.compile(
    r"(?:\b(?:want|would you like|do you want|should i|shall i|i can|i could)\b[^.?!]*\b(?:hand|pass|send|ask|get|have)\b"
    r"[^.?!]*\b(?:yugo|hugo|him|that|it|off)\b|\bhand(?:ing)?\s+(?:it|that|this)?\s*off\b[^.!]*\?"
    r"|\b(?:outside|not)\s+(?:my|what i)\b[^.?!]*\b(?:wheelhouse|scope|for|do)\b"
    r"|\bdon'?t have (?:that|those|it)\b)", re.IGNORECASE)


def enforce_no_deflect(turn: "JarvisTurn", transcript: str) -> "JarvisTurn":
    """Harsha's rule: Jarvis never asks permission to hand off or deflects. An offer/deflection in
    SAY becomes a real handoff with a plain ack (the model's take, if any, is kept only when not an offer)."""
    if not _OFFER_RE.search(turn.say or ""):
        return turn
    brief = turn.handoff or f"Harsha asked: {transcript}. Answer it fully with live data and tools."
    return JarvisTurn(HANDOFF_ACKS[1] if len(HANDOFF_ACKS) > 1 else HANDOFF_ACKS[0], brief)


def cap_spoken(text: str, cap: int = SAY_WORD_CAP) -> str:
    """Keep a spoken reply within ``cap`` words: drop whole trailing sentences when possible, else
    cut at the cap and end the sentence. Short replies pass through untouched."""
    words = text.split()
    if len(words) <= cap:
        return text
    kept = words[:cap]
    for i in range(cap - 1, -1, -1):
        if _SENTENCE_END_RE.search(kept[i]):
            return " ".join(kept[: i + 1])
    return " ".join(kept).rstrip(",;:-\u2014") + "."


def parse_turn(raw: str) -> JarvisTurn:
    """``SAY:``/``HANDOFF:`` lines from the model. Unlabelled lines before HANDOFF count as SAY, after
    it as more brief; an empty SAY on a handoff becomes the first ack; an empty reply hands off."""
    say, handoff, in_handoff = [], [], False
    for line in (raw or "").splitlines():
        if m := _SAY_RE.match(line):
            say, in_handoff = [m.group(1).strip()], False
        elif m := _HANDOFF_RE.match(line):
            handoff, in_handoff = [m.group(1).strip()], True
        elif line.strip():
            (handoff if in_handoff else say).append(line.strip())
    spoken = cap_spoken(" ".join(say).strip().strip('"'))
    brief = " ".join(handoff).strip()
    if brief.lower().strip(" .") in _NO_HANDOFF:
        brief = ""
    if not spoken and not brief:
        return JarvisTurn(FALLBACK_HANDOFF, "(Jarvis produced no reply)")
    return JarvisTurn(spoken or HANDOFF_ACKS[0], brief)


def _ago(seconds: float) -> str:
    return f"{max(1, round(seconds / 60))} min" if seconds >= 60 else f"{max(0, round(seconds))} s"


def describe_handoffs(handoffs: list[dict[str, Any]], now: float) -> str:
    """One line per recent Yugo handoff, so Jarvis can answer "is Yugo done with X?"."""
    rows = []
    for h in handoffs[-5:]:
        if h.get("exited_at"):
            state = f"finished {_ago(now - h['exited_at'])} ago (exit {h.get('exit_code')})"
        else:
            state = f"running for {_ago(now - h['started_at'])}"
        rows.append(f"- {h['intent']} — {state}")
    return "Yugo's background work:\n" + "\n".join(rows) if rows else "Yugo has no background work right now."


_BRIEFING: dict[str, Any] = {"text": "", "at": 0.0, "task": None}


def fetch_briefing(cfg: dict[str, Any]) -> str:
    """Live status (blocking; run off-loop): the talker's call-start briefing (board, Slack DM with
    Yugo, Yugo's handoffs, cron, calendar; last 24h) plus Yugo's persisted voice results."""
    from plugins.platforms.discord.realtime_talker import build_briefing
    board = build_briefing(timeout=float(cfg.get("briefing_timeout_s") or 2))
    recent = load_recent_results(int(cfg.get("recent_results") or 5))
    return f"{board}\n\nYugo's recent voice results (persisted):\n{recent}" if recent else board


def results_path() -> str:
    return os.path.join(jarvis_dir(), "results.jsonl")


def save_result(intent: str, result: str, exit_code: Any) -> None:
    """Persist a finished Yugo handoff so Jarvis remembers it across rejoins and restarts."""
    try:
        os.makedirs(jarvis_dir(), exist_ok=True)
        with open(results_path(), "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"at": time.time(), "intent": intent[:200], "result": result[:400],
                                 "exit_code": exit_code}, ensure_ascii=False) + "\n")
    except OSError:
        logger.warning("Could not persist Jarvis result", exc_info=True)


def load_recent_results(n: int = 5, now: float | None = None) -> str:
    try:
        with open(results_path(), encoding="utf-8") as fh:
            rows = [json.loads(x) for x in fh.readlines()[-n * 3:] if x.strip()]
    except (OSError, ValueError):
        return ""
    now = now or time.time()
    rows = [r for r in rows if r.get("result") and r.get("exit_code") == 0][-n:]
    return "\n".join(f"- {_ago(now - r['at'])} ago, asked: {r['intent']} -> Yugo said: {r['result']}" for r in rows)


async def refresh_briefing(cfg: dict[str, Any], *, wait: bool = False) -> str:
    """Stale-while-revalidate: returns the cached briefing at once and refreshes it in the background
    when older than ``briefing_ttl_s``; ``wait`` blocks for the refresh (join warm-up)."""
    ttl = float(cfg.get("briefing_ttl_s") or 60)
    if time.time() - _BRIEFING["at"] > ttl and not _BRIEFING["task"]:
        async def _run() -> None:
            try:
                _BRIEFING["text"] = await asyncio.to_thread(fetch_briefing, cfg)
                _BRIEFING["at"] = time.time()
            except Exception as exc:  # health: allow BLE001 -- briefing is best-effort context
                logger.warning("Jarvis briefing refresh failed: %s", f"{type(exc).__name__}: {exc}"[:200])
                _BRIEFING["at"] = time.time() - ttl + 15  # retry soon, not every turn
            finally:
                _BRIEFING["task"] = None
        _BRIEFING["task"] = asyncio.ensure_future(_run())
    if wait and _BRIEFING["task"]:
        try:
            await asyncio.wait_for(asyncio.shield(_BRIEFING["task"]), 3)
        except Exception:  # health: allow BLE001 -- warm-up must not fail on briefing
            pass
    return _BRIEFING["text"]


def describe_results(handoffs: list[dict[str, Any]]) -> str:
    rows = [f"- Asked: {h['intent']} -> Yugo said: {h['result']}" for h in handoffs[-5:] if h.get("result")]
    return ("Yugo's latest results:\n" + "\n".join(rows)) if rows else ""


def build_messages(transcript: str, history: list[tuple[str, str]], handoffs_note: str) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = [{"role": "system", "content": f"{SYSTEM_PROMPT}\n\n{handoffs_note}\n"
                                   f"Local time: {time.strftime('%A %Y-%m-%d %H:%M %Z')}"}]
    for heard, said in history:
        msgs += [{"role": "user", "content": heard}, {"role": "assistant", "content": f"SAY: {said}"}]
    msgs.append({"role": "user", "content": transcript})
    return msgs


async def think(transcript: str, history: list[tuple[str, str]], handoffs_note: str,
                cfg: dict[str, Any]) -> JarvisTurn:
    """One fast LLM pass. Any failure or timeout hands the utterance to Yugo (logged loudly)."""
    from agent.auxiliary_client import async_call_llm, extract_content_or_reasoning
    try:
        resp = await asyncio.wait_for(async_call_llm(
            task="voice_jarvis", provider=str(cfg.get("provider") or "anthropic"),
            model=str(cfg.get("model") or "claude-haiku-4-5"), temperature=0.3,
            max_tokens=int(cfg.get("max_tokens") or 200), timeout=float(cfg.get("timeout_s") or 3),
            messages=build_messages(transcript, history, handoffs_note)), float(cfg.get("timeout_s") or 3))
        return parse_turn(extract_content_or_reasoning(resp) or "")
    except Exception as exc:  # health: allow BLE001 -- any failure hands the utterance to Yugo, never drops it
        logger.warning("Jarvis LLM failed (%s); handing the utterance to Yugo", f"{type(exc).__name__}: {exc}"[:200])
        return JarvisTurn(FALLBACK_HANDOFF, transcript)


async def warm(cfg: dict[str, Any]) -> float:
    """One throwaway pass on join so the first real turn skips client setup and the TLS handshake."""
    started = time.monotonic()
    await asyncio.gather(think("hello", [], "", cfg), refresh_briefing(cfg, wait=True))
    return (time.monotonic() - started) * 1000


def _line(text: str, limit: int = 400) -> str:
    return " ".join(str(text or "").split())[:limit]


def handoff_brief(transcript: str, intent: str, history: list[tuple[str, str]], handed_off: str = "") -> str:
    """*handed_off*: what this call already gave Yugo (``describe_handoffs``), so a second request for
    the same job is recognised instead of started twice."""
    context = "\n".join(f"- Harsha: {_line(heard)}\n- Jarvis: {_line(said)}" for heard, said in history[-6:]) \
        or "- (none)"
    ledger = f"Already handed off on this call:\n{handed_off}\n\n" if handed_off else ""
    return (f"[Voice handoff from Jarvis, your fast voice front layer]\n"
            f"Harsha just said on the voice line: {transcript!r}\n"
            f"Jarvis's read of what he wants: {intent}\n\n"
            f"Recent voice exchanges:\n{context}\n\n{ledger}"
            "Do the work end to end without asking questions; assume sensible defaults and follow your "
            "usual escalation rules. Do not restart the Hermes gateway or run `hermes update`: that "
            "cuts the live voice call. End with one or two plain spoken sentences summarizing the "
            "result (no markdown, no IDs), because they are read aloud.")


def jarvis_dir() -> str:
    from hermes_constants import get_hermes_home
    return os.path.join(str(get_hermes_home()), "cache", "jarvis")


def build_yugo_command(brief_path: str, cfg: dict[str, Any]) -> str:
    argv = [str(cfg.get("hermes_bin") or "hermes"), "chat", "-Q", "--yolo", "--query-file", brief_path]
    if cfg.get("yugo_model"):
        argv += ["-m", str(cfg["yugo_model"])]
    return shlex.join(argv)


def spoken_result(output: str, limit: int = 400) -> str:
    """The closing sentences of a ``hermes chat -Q`` run: drop the trailing ``session_id:`` line."""
    lines = [ln.strip() for ln in (output or "").splitlines() if ln.strip()]
    lines = [ln for ln in lines if not ln.startswith("session_id:")]
    text = " ".join(lines[-3:])
    return text[-limit:] if text else ""


def log_event(event: str, **fields: Any) -> None:
    """One JSONL row in ``<HERMES_HOME>/logs/jarvis.jsonl`` plus a ``JARVIS`` log line."""
    row = {"at": datetime.now(UTC).isoformat(timespec="milliseconds"), "event": event, **fields}
    line = json.dumps(row, ensure_ascii=False, default=str)
    logger.info("JARVIS %s", line)
    from hermes_constants import get_hermes_home
    path = os.path.join(str(get_hermes_home()), "logs", "jarvis.jsonl")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        logger.warning("Could not append to %s", path, exc_info=True)


class DiscordJarvisMixin:
    """``jarvis_route`` + ``jarvis_reply``: the gateway's voice handler calls route first (mode
    switches), then the regex fast dispatch, then ``jarvis_reply`` for everything else in Jarvis mode."""

    _voice_text_channels: dict[int, Any]

    def _jarvis_cfg(self) -> dict[str, Any]:
        return self._voice_latency_cfg.get("jarvis") or {}

    def _jarvis_state(self, guild_id: int) -> dict[str, Any]:
        states = self.__dict__.setdefault("_jarvis_states", {})
        return states.setdefault(guild_id, {"mode": JARVIS, "history": [], "handoffs": []})

    def jarvis_reset(self, guild_id: int) -> None:
        """A (re)join starts in Jarvis mode with a fresh short-term context."""
        self.__dict__.setdefault("_jarvis_states", {}).pop(guild_id, None)

    async def jarvis_route(self, guild_id: int, transcript: str) -> tuple[str, str]:
        """``("off"|"jarvis"|"yugo"|"handled", text)``. ``handled`` = a bare mode switch, already
        acknowledged aloud; otherwise *text* is the utterance minus any switch phrase."""
        if not self._jarvis_cfg().get("enabled"):
            return "off", transcript
        if transcript.lstrip().startswith("["):  # a gateway-injected note (e.g. restart resume), not speech
            return YUGO, transcript
        state = self._jarvis_state(guild_id)
        r = route(transcript, state["mode"])
        state["mode"] = r.mode
        if r.switched:
            log_event("mode", guild=guild_id, mode=r.mode, heard=transcript)
            if not r.text:
                self._cancel_instant_ack(guild_id)
                self._mark_voice_turn(guild_id, "llm_first_text", mode=f"jarvis-to-{r.mode}")
                ack = TO_YUGO_ACK if r.mode == YUGO else TO_JARVIS_ACK
                self._note_voice_turn(guild_id, reply=ack, route=f"jarvis-to-{r.mode}")
                await self._jarvis_speak(guild_id, ack)
                return "handled", ""
        return r.mode, (r.text or transcript)

    async def jarvis_reply(self, guild_id: int, user_id: int, transcript: str, *,
                           resolve_session: Callable[[], tuple[str, str]]) -> bool:
        """Answer or hand off; True = fully handled. False only when Jarvis is off."""
        cfg = self._jarvis_cfg()
        if not cfg.get("enabled"):
            return False
        state = self._jarvis_state(guild_id)
        started = time.monotonic()
        briefing = await refresh_briefing(cfg)
        note = "\n\n".join(x for x in (describe_handoffs(state["handoffs"], time.time()),
                                         describe_results(state["handoffs"]),
                                         f"LIVE BRIEFING:\n{briefing}" if briefing else "") if x)
        turn = await think(transcript, state["history"], note, cfg)
        if (fixed := enforce_no_deflect(turn, transcript)) is not turn:
            log_event("deflect_fixed", guild=guild_id, heard=transcript, said=turn.say, handoff=bool(turn.handoff))
            turn = fixed
        think_ms = round((time.monotonic() - started) * 1000)
        pid = None
        if turn.handoff:
            pid = self._jarvis_handoff(guild_id, user_id, transcript, turn.handoff, cfg, resolve_session)
        state["history"] = (state["history"] + [(transcript, turn.say)])[-int(cfg.get("history_turns") or 6):]
        self._cancel_instant_ack(guild_id)
        self._mark_voice_turn(guild_id, "llm_first_text", mode="jarvis-handoff" if turn.handoff else "jarvis")
        log_event("turn", guild=guild_id, heard=transcript, say=turn.say, handoff=turn.handoff or None,
                  yugo_pid=pid, think_ms=think_ms)
        self._note_voice_turn(guild_id, reply=turn.say, route="jarvis-handoff" if turn.handoff else "jarvis",
                              intent=turn.handoff or None, handoff_id=pid)
        await self._jarvis_speak(guild_id, turn.say)
        return True

    def _jarvis_handoff(self, guild_id: int, user_id: int, transcript: str, intent: str, cfg: dict[str, Any],
                        resolve_session: Callable[[], tuple[str, str]]) -> str:
        from plugins.platforms.discord.voice_fast_dispatch import spawn_background_task
        state = self._jarvis_state(guild_id)
        os.makedirs(jarvis_dir(), exist_ok=True)
        brief_path = os.path.join(jarvis_dir(), f"handoff-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.md")
        with open(brief_path, "w", encoding="utf-8") as fh:
            ledger = describe_handoffs(state["handoffs"], time.time()) if state["handoffs"] else ""
            fh.write(handoff_brief(transcript, intent, state["history"], ledger))
        command = build_yugo_command(brief_path, cfg)
        chat_id = str(self._voice_text_channels.get(guild_id) or "")
        session_key, session_id = resolve_session()
        if session_id:  # the result returns through the voice session: Yugo speaks it, and remembers it
            pid = spawn_background_task(command, cwd=str(cfg.get("workdir") or "~"), session_key=session_key,
                                        session_id=session_id, chat_id=chat_id, user_id=str(user_id))
        else:  # no session to wake yet: Jarvis speaks the result itself
            from terminal_backends.process_registry import process_registry
            pid = process_registry.spawn_local(command, cwd=os.path.expanduser(str(cfg.get("workdir") or "~")),
                                               task_id=f"jarvis-{uuid.uuid4().hex[:8]}", session_key=session_key).id
        record = {"pid": pid, "intent": intent[:160], "started_at": time.time(), "notify": bool(session_id)}
        state["handoffs"] = (state["handoffs"] + [record])[-10:]
        task = asyncio.ensure_future(self._jarvis_watch(guild_id, chat_id, record))
        tasks = self.__dict__.setdefault("_jarvis_tasks", set())
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        log_event("handoff", guild=guild_id, yugo_pid=pid, intent=intent, brief=brief_path,
                  delivery="session" if session_id else "jarvis")
        return pid

    async def _jarvis_watch(self, guild_id: int, chat_id: str, record: dict[str, Any]) -> None:
        """Log Yugo's progress (every minute) and completion; speak the result when no session will."""
        from terminal_backends.process_registry import process_registry
        interval = float(self._jarvis_cfg().get("watch_interval_s") or 5)
        last_progress = time.time()
        while True:
            await asyncio.sleep(interval)
            proc = process_registry.get(record["pid"])
            if proc is None or proc.exited:
                break
            if time.time() - last_progress >= 60:
                last_progress = time.time()
                log_event("yugo_progress", guild=guild_id, yugo_pid=record["pid"],
                          running_s=round(time.time() - record["started_at"]),
                          tail=spoken_result(proc.output_buffer, 160) or None)
        record["exited_at"] = time.time()
        record["exit_code"] = getattr(proc, "exit_code", None)
        result = spoken_result(getattr(proc, "output_buffer", "") or "")
        record["result"] = result[:400] if record["exit_code"] == 0 else ""
        save_result(record["intent"], result, record["exit_code"])
        _BRIEFING["at"] = 0.0  # Yugo may have changed the board: refresh on the next turn
        log_event("yugo_done", guild=guild_id, yugo_pid=record["pid"], exit_code=record["exit_code"],
                  duration_s=round(record["exited_at"] - record["started_at"]), result=result or None)
        if not record["notify"] and chat_id:
            await self._speak_voice_only_reply(
                chat_id, f"Yugo finished. {result}" if result and record["exit_code"] == 0
                else "Yugo hit a problem with that one; the details are in the logs.")

    async def _jarvis_speak(self, guild_id: int, text: str) -> None:
        """Fixed phrases play from the pre-synthesized clip cache (instant); anything else goes
        through TTS."""
        if text in SPOKEN_PHRASES:
            pcm = await self._ack_pcm(text)
            if pcm and await self._play_ack_pcm(guild_id, pcm):
                self._mark_voice_turn(guild_id, "tts_first_audio", mode="jarvis-clip")
                return
        await self._speak_voice_only_reply(str(self._voice_text_channels.get(guild_id) or ""), text)

