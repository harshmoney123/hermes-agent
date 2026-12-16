"""OpenAI Realtime speech-to-speech for the Discord voice line (``voice.realtime`` in config.yaml).

The receiver taps every decoded 20 ms frame (48 kHz stereo s16) of an allowed speaker into
:meth:`RealtimeVoiceSession.feed_pcm48`, which downsamples to 24 kHz mono and streams it over one
persistent WebSocket. Server VAD decides turns; audio deltas are upsampled back to 48 kHz stereo
and queued on :class:`RealtimeAudioSource`, which the voice client plays continuously. Barge-in is
native: ``input_audio_buffer.speech_started`` drops queued audio at once and truncates the
assistant item to what was actually heard, so the model's context matches the user's ears.

Real work goes to the full agent through the ``ask_hermes`` tool (a headless ``claude -p`` run in
the background); its result is injected back into the conversation and spoken when it lands.

The session reconnects with backoff and replays the recent transcript as text items (Realtime has
no server-side resume). While it is not connected, :attr:`healthy` is False and the adapter routes
utterances through the existing STT -> agent -> TTS pipeline instead.

Barge-in also runs locally: while the assistant is audible, ``barge_in_ms`` of voiced mic audio
pauses playback at once (no network round trip); the server's ``speech_started`` then confirms it
(drop + truncate) or, after ``barge_in_confirm_s`` without one, playback resumes (a cough).

With ``voice.smart_turn`` enabled the reply is asked for by :mod:`realtime_turn_gate`, so a pause
mid-sentence does not start one; ``voice.realtime.smart_turn: false`` restores server-VAD turns. While
the gate is unsure the reply is already generated and held (:mod:`realtime_early_reply`).

Each turn logs one ``REALTIME_TURN`` line and appends a ``src: realtime`` row to
``<HERMES_HOME>/logs/voice-latency.jsonl``: ``total`` is mic end (last locally voiced frame) to the
first reply frame played; a turn that got a response but no audio is logged with ``silent: true``.
Barge-ins log ``kind: barge_in`` rows (``stop_ms``: voice onset to playback stopped; ``None`` when no
voiced frame was heard in the last ``_ONSET_FRESH_S``; ``audible``: whether reply audio was playing).

Echo guard (``echo_guard``): when the server's ``speech_started`` lands over a reply whose words are
known, playback is held, not dropped, until the input transcript arrives. If it matches what was just
played (word Jaccard >= 0.6) it was the caller's speaker bleeding into the mic: playback resumes and
the reply the server starts for it is cancelled (``echo: true`` row); that reply's audio is parked
meanwhile, never mixed in. A non-matching transcript or ``echo_wait_s`` commits a real barge-in.

Announcements (background results) wait for a real pause (``announce_pause_s``) and stay in a ledger
until the voice's own transcript carries 3+ of their content words. Unheard, they are resent once
after ``announce_resend_s``; cut off, the unheard sentences are re-queued once with "To finish:".
The words Harsha said since the last handoff are kept (:meth:`asked_since_handoff`) so a delegate
brief carries his literal words, not only the model's paraphrase."""
from __future__ import annotations

import array
import asyncio
import base64
import json
import logging
import math
import os
import re
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Awaitable, Callable, Optional

try:
    from .realtime_early_reply import EarlyReply
except ImportError:
    from realtime_early_reply import EarlyReply  # type: ignore

logger = logging.getLogger("plugins.platforms.discord.adapter")

DEFAULT_MODEL = "gpt-realtime-2.1"  # gpt-realtime (2025-08-28) shuts down 2027-01-20 (OpenAI), 2027-03-02 (Azure)
DEFAULT_VOICE = "marin"
DEFAULT_URL = "wss://api.openai.com/v1/realtime"
RATE = 24000                 # Realtime pcm16 rate (mono)
FRAME_48K = 3840             # 20 ms of 48 kHz stereo s16 = one discord.py AudioSource read
_REPLAY_TURNS = 12           # transcript turns replayed into a fresh session after a reconnect
_BACKOFF_S = (0.5, 1, 2, 5, 10, 30)
_FATAL_BACKOFF_S = 120       # quota/auth errors will not clear in seconds; retry so credits added later recover
_FATAL_CODES = frozenset({"insufficient_quota", "credit_balance_exhausted", "invalid_api_key",
                          "model_not_found", "unsupported_country_region_territory"})
_HANDOFF_TOOLS = frozenset({"delegate_to_yugo", "ask_hermes"})
_ASKED_MAX = 8               # utterances kept for the next handoff brief
_ECHO_JACCARD = 0.6
_WORDS_WAIT_S = 3.0        # a turn row waits this long for its transcript (it often lands after response.done)
_BYTES_PER_S_48K = 48000 * 4
_ONSET_FRESH_S = 1.0  # server VAD confirms speech well within this of his last voiced frame

DEFAULT_INSTRUCTIONS = """You are Harsha's voice assistant on a live Discord voice call. Speak \
naturally and briefly: one to three short sentences, plain spoken English, no lists or markdown. \
You can be interrupted; if you are, stop and listen.

You have two tools. voice_status returns his current board: decisions that need him and action \
items. ask_hermes hands a request to Hermes, his full agent with Linear, Slack, email, calendar, \
meetings, code and AgentWeb's systems; it runs in the background and you will be told the result \
when it lands, so say you're on it and keep talking. Use ask_hermes for anything that needs live \
data, tools, an action, or real thinking. Never invent facts about tickets, meetings, people, \
deploys or the board."""

TOOLS = [
    {"type": "function", "name": "voice_status",
     "description": "Harsha's current board: decisions that need him and his top action items.",
     "parameters": {"type": "object", "properties": {}}},
    {"type": "function", "name": "ask_hermes",
     "description": ("Hand a request to Hermes, the full agent with tools (Linear, Slack, email, calendar, "
                     "meetings, code, deploys). Runs in the background; the result arrives later."),
     "parameters": {"type": "object", "properties": {
         "request": {"type": "string", "description": "What Harsha wants, with all context needed to do it."}},
         "required": ["request"]}},
]


# ── audio ────────────────────────────────────────────────────────────────────────────────────

def _samples(pcm: bytes) -> array.array:
    a = array.array("h")
    a.frombytes(pcm)
    if sys.byteorder != "little":
        a.byteswap()
    return a


def _to_bytes(a: array.array) -> bytes:
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def pcm48_stereo_to_pcm24_mono(pcm: bytes) -> bytes:
    """Discord PCM (48 kHz stereo s16le) -> Realtime PCM (24 kHz mono s16le). Averaging each
    2x2 block (channels, then sample pairs) is the downmix and a crude anti-alias in one step."""
    usable = len(pcm) - len(pcm) % 8
    if usable <= 0:
        return b""
    a = _samples(pcm[:usable])
    return _to_bytes(array.array("h", [(a[i] + a[i + 1] + a[i + 2] + a[i + 3]) // 4 for i in range(0, len(a), 4)]))


def pcm24_mono_to_pcm48_stereo(pcm: bytes) -> bytes:
    """Realtime PCM (24 kHz mono) -> Discord PCM (48 kHz stereo): each sample becomes 2 frames x 2 channels."""
    usable = len(pcm) - len(pcm) % 2
    if usable <= 0:
        return b""
    a = _samples(pcm[:usable])
    out = array.array("h", [0]) * (len(a) * 4)
    for k in range(4):
        out[k::4] = a
    return _to_bytes(out)


def frame_rms(pcm: bytes) -> float:
    """RMS of an s16le frame (every 4th sample is plenty for a voiced/unvoiced call)."""
    usable = len(pcm) - len(pcm) % 2
    if usable <= 0:
        return 0.0
    a = _samples(pcm[:usable])[::4]
    return math.sqrt(sum(x * x for x in a) / len(a)) if a else 0.0


class RealtimeAudioSource:
    """Continuous discord.py AudioSource: queued assistant audio, silence when idle. ``read`` runs
    on discord's player thread; ``push``/``clear`` run on the loop, hence the lock."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._lock = threading.Lock()
        self.played_bytes = 0          # bytes of the current assistant item actually played
        self._prev_tail = 0            # queued bytes of the previous item still ahead of the current one
        self.paused = False            # local barge-in: hold playback (keep the queue) until confirmed
        self.on_first_audio: Optional[Callable[[], None]] = None
        self.recorder: Any = None      # call_recorder.CallRecorder: taps exactly what was played

    def push(self, pcm48: bytes) -> None:
        with self._lock:
            self._buf.extend(pcm48)

    def clear(self) -> int:
        """Drop queued audio; returns the ms of the current item that were heard."""
        with self._lock:
            self._buf.clear()
            self._prev_tail = 0
            self.paused = False
            return self.played_ms_locked()

    def pause(self) -> bool:
        """Hold playback now (any thread); True when something audible was paused."""
        with self._lock:
            if self.paused or not self._buf:
                return False
            self.paused = True
            return True

    def resume(self) -> None:
        with self._lock:
            self.paused = False

    def hold(self) -> None:
        """Pause even with nothing queued yet, so a straggler delta cannot slip out while a
        barge-in is being judged."""
        with self._lock:
            self.paused = True

    def reset_item(self) -> None:
        # A new response can start while the last one's tail is still queued: that tail is not the
        # new item's audio, so it must not fire on_first_audio (negative playback rows) or count as heard.
        with self._lock:
            self.played_bytes = 0
            self._prev_tail = len(self._buf)

    def played_ms_locked(self) -> int:
        return int(self.played_bytes / (48000 * 4) * 1000)

    @property
    def speaking(self) -> bool:
        with self._lock:
            return bool(self._buf)

    def read(self) -> bytes:
        with self._lock:
            if not self._buf or self.paused:
                rec = self.recorder
                if rec is not None:
                    rec.assistant(b"\x00" * FRAME_48K)
                return b"\x00" * FRAME_48K
            chunk = bytes(self._buf[:FRAME_48K])
            del self._buf[:FRAME_48K]
            tail = min(self._prev_tail, len(chunk))
            self._prev_tail -= tail
            first = self.played_bytes == 0 and len(chunk) > tail
            self.played_bytes += len(chunk) - tail
            cb = self.on_first_audio if first else None
        if cb is not None:
            cb()
        out = chunk + b"\x00" * (FRAME_48K - len(chunk))
        rec = self.recorder
        if rec is not None:
            rec.assistant(out)
        return out

    def is_opus(self) -> bool:
        return False

    def cleanup(self) -> None:
        with self._lock:
            self._buf.clear()
            self._prev_tail = 0


# ── config ───────────────────────────────────────────────────────────────────────────────────

def read_realtime_config() -> dict[str, Any]:
    """``voice.realtime`` from config.yaml; ``{}`` when absent."""
    try:
        from hermes_cli.config import load_config
        cfg = (load_config() or {}).get("voice") or {}
    except Exception:
        logger.warning("Realtime voice: could not read config.yaml", exc_info=True)
        return {}
    rt = cfg.get("realtime") or {}
    return rt if isinstance(rt, dict) else {}


def resolve_api_key(cfg: dict[str, Any]) -> str:
    """Secrets stay in .env: ``VOICE_TOOLS_OPENAI_KEY`` (the voice-tools key), then ``OPENAI_API_KEY``."""
    for name in (cfg.get("api_key_env") or "VOICE_TOOLS_OPENAI_KEY", "OPENAI_API_KEY"):
        if value := (os.getenv(str(name)) or "").strip():
            return value
    return ""


# ── per-turn latency ─────────────────────────────────────────────────────────────────────────

@dataclass
class _Turn:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    kind: str = "turn"           # "turn" (Harsha spoke) or "announce" (a background result)
    speech_started: float = 0.0
    mic_end: float = 0.0         # last locally voiced mic frame before the server's speech_stopped
    speech_stopped: float = 0.0
    responded: bool = False
    response_id: str = ""        # the server response answering this turn
    first_delta: float = 0.0
    first_played: float = 0.0
    done: float = 0.0
    interrupted: bool = False
    tool_call_at: float = 0.0    # the model announced a tool call (response.output_item.added)
    ack: str = ""                # "clip" = the handoff ack clip was the turn's first audio
    user_text: str = ""
    assistant_text: str = ""
    tool: str = ""
    input_item: str = ""        # the server's item id for his utterance (pairs the transcript)
    parts: dict[str, str] = field(default_factory=dict)  # item id -> words (a held turn spans several)
    eot: Optional[float] = None  # smart-turn's P(complete) when the turn gate asked for the reply
    early: int = 0               # replies generated before the gate was sure (held, then used or dropped)
    early_at: float = 0.0        # when the latest of them was asked for
    lead: Optional[float] = None  # ms of head start the one that answered this turn had
    at: str = ""                # wall clock when the turn ended (the row's timestamp)

    def ms(self, a: float, b: float) -> Optional[float]:
        return round((b - a) * 1000, 1) if a and b else None

    def add_words(self, item: str, text: str) -> None:
        self.parts[item] = text
        self.user_text = " ".join(t for t in self.parts.values() if t)

    @property
    def words_pending(self) -> bool:
        """His latest utterance has no transcript yet."""
        return not self.user_text or bool(self.input_item and self.input_item not in self.parts)

    @property
    def silent(self) -> bool:
        return self.responded and not self.first_delta and not self.interrupted


@dataclass
class _Announcement:
    text: str                    # the system note that asks for it to be spoken
    say: str = ""                # what Harsha must hear; "" = fire and forget (no ledger)
    key: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    retried: bool = False        # one resend / retell per announcement


_STOPWORDS = frozenset(
    "the and but for with are was were been its this that these those you she they his her him them "
    "your our their from not yes does did done has have had will would can could should just also into "
    "about over out there here what which who when where why how all any some more most very then than "
    "it's that's i'm".split())


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", (text or "").lower())


def content_words(text: str) -> set[str]:
    return {w for w in _words(text) if len(w) > 2 and w not in _STOPWORDS}


def was_heard(say: str, spoken: str, need: int = 3) -> bool:
    """z0live ``answer_delivery.Ledger``: said once ``need`` of its content words were spoken."""
    words = content_words(say)
    return not words or len(words & content_words(spoken)) >= min(need, len(words))


def unheard_rest(say: str, heard: str) -> str:
    """The sentences of *say* from the first one *heard* does not carry."""
    sentences = [x for x in re.split(r"(?<=[.!?])\s+", (say or "").strip()) if x]
    for i, sentence in enumerate(sentences):
        if not was_heard(sentence, heard):
            return " ".join(sentences[i:])
    return ""


def word_jaccard(a: str, b: str) -> float:
    sa, sb = set(_words(a)), set(_words(b))
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def latency_log_path() -> str:
    from hermes_constants import get_hermes_home
    return os.path.join(str(get_hermes_home()), "logs", "voice-latency.jsonl")


def append_latency_row(row: dict[str, Any]) -> None:
    """One JSONL row in ``voice-latency.jsonl`` (shared with the STT pipeline's rows)."""
    row = {"at": datetime.now(UTC).isoformat(timespec="milliseconds"), "src": "realtime", **row}
    try:
        path = latency_log_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
    except OSError:
        logger.warning("Realtime voice: could not append the latency row", exc_info=True)


# ── handoff ack: instant first audio on delegate_to_yugo ─────────────────────────────────────────
# A handoff turn used to stay silent until the model had streamed the whole brief as arguments, the tool had
# returned and a second response had started (~3.1s first audio live, 44-turn avg 2.7s). The model announces
# the call ~0.6s in (response.output_item.added), so a short clip in the talker's own voice is played right
# then and the follow-up response is skipped: one short ack, no double-talk, and the tool call is never
# dropped (asking the model to speak a preamble instead skipped the call in 1 of 5 benchmark runs).
HANDOFF_ACK = "On it, handing that to Yugo."


def ack_clip_path(voice: str, phrase: str = HANDOFF_ACK) -> str:
    from hermes_constants import get_hermes_home
    import hashlib
    key = hashlib.sha256(f"realtime|{voice}|{phrase}".encode("utf-8")).hexdigest()[:24]
    return os.path.join(str(get_hermes_home()), "cache", "voice_ack", f"realtime-{key}.pcm")


def load_ack_clip(voice: str, phrase: str = HANDOFF_ACK) -> Optional[bytes]:
    """48 kHz/stereo/s16 PCM of *phrase* in the talker's *voice*, or None when not cached yet."""
    try:
        with open(ack_clip_path(voice, phrase), "rb") as fh:
            return fh.read() or None
    except OSError:
        return None


def _reasoning(cfg: dict[str, Any]) -> dict[str, Any]:
    """``reasoning_effort`` for the gpt-realtime-2.x family (minimal|low|medium|high; the server
    default is ``low``). Sent only when configured: the 2025 gpt-realtime snapshot has no such field."""
    effort = str(cfg.get("reasoning_effort") or "").strip()
    return {"reasoning": {"effort": effort}} if effort else {}


async def synth_ack_clip(cfg: dict[str, Any], api_key: str, *, phrase: str = HANDOFF_ACK,
                         connect: Optional[Connect] = None, timeout_s: float = 20) -> Optional[bytes]:
    """Have the talker model itself say *phrase* once (same deployment and voice, so the ack is not a
    different speaker) and cache it. A separate short socket: the live conversation is untouched."""
    base, model = str(cfg.get("url") or DEFAULT_URL), str(cfg.get("model") or DEFAULT_MODEL)
    voice = str(cfg.get("voice") or DEFAULT_VOICE)
    headers = {"api-key": api_key} if "azure.com" in base else {"Authorization": f"Bearer {api_key}"}
    ws = await (connect or _default_connect)(f"{base}?model={model}", headers)
    pcm = bytearray()
    try:
        await ws.send(json.dumps({"type": "session.update", "session": {
            "type": "realtime", "model": model, "output_modalities": ["audio"],
            "instructions": "Read the user's text aloud exactly as written, in a calm, quick tone. Say nothing else.",
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": RATE}, "turn_detection": None},
                      "output": {"format": {"type": "audio/pcm", "rate": RATE}, "voice": voice}},
            **_reasoning(cfg)}}))
        await ws.send(json.dumps({"type": "conversation.item.create", "item": {
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": phrase}]}}))
        await ws.send(json.dumps({"type": "response.create"}))
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            ev = json.loads(await asyncio.wait_for(ws.recv(), max(0.1, deadline - time.monotonic())))
            if ev.get("type") in ("response.output_audio.delta", "response.audio.delta"):
                pcm += base64.b64decode(ev.get("delta") or "")
            elif ev.get("type") in ("response.done", "error"):
                break
    finally:
        await ws.close()
    if not pcm or len(pcm) > RATE * 2 * 6:  # nothing, or not a short ack (>6s): do not cache
        return None
    out = pcm24_mono_to_pcm48_stereo(bytes(pcm))
    path = ack_clip_path(voice, phrase)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as fh:
        fh.write(out)
    os.replace(path + ".tmp", path)
    return out


def _turn_row(turn: _Turn, guild_id: int, model: str) -> dict[str, Any]:
    start = turn.mic_end or turn.speech_stopped
    return {**({"at": turn.at} if turn.at else {}), "kind": turn.kind, "guild": guild_id, "turn": turn.id, "model": model,
            "total": turn.ms(start, turn.first_played), "vad": turn.ms(turn.mic_end, turn.speech_stopped),
            "first_audio": turn.ms(turn.speech_stopped, turn.first_delta),
            "playback": turn.ms(turn.first_delta, turn.first_played),
            "speech": turn.ms(turn.speech_started, turn.speech_stopped), "interrupted": turn.interrupted,
            "silent": turn.silent, "tool": turn.tool or None, "user": turn.user_text[:200],
            # voice RSI: tool_call = speech end -> model announces the call; ack = what made the first audio.
            "tool_call": turn.ms(turn.speech_stopped, turn.tool_call_at), "ack": turn.ack or None,
            "eot": round(turn.eot, 3) if turn.eot is not None else None,
            "early": turn.early or None, "lead": turn.lead,
            "assistant": turn.assistant_text[:200]}


# ── session ──────────────────────────────────────────────────────────────────────────────────

Connect = Callable[[str, dict[str, str]], Awaitable[Any]]
ToolRunner = Callable[[str, dict[str, Any]], Awaitable[str]]


async def _default_connect(url: str, headers: dict[str, str]) -> Any:
    from websockets.asyncio.client import connect
    return await connect(url, additional_headers=headers, max_size=None, ping_interval=20, open_timeout=10)


class RealtimeVoiceSession:
    """One persistent Realtime conversation per guild voice connection."""

    def __init__(self, guild_id: int, cfg: dict[str, Any], *, api_key: str, source: RealtimeAudioSource,
                 run_tool: ToolRunner, connect: Connect = _default_connect, tools: Optional[list[dict]] = None,
                 instructions: str = "", log_row: Callable[[dict[str, Any]], None] = append_latency_row) -> None:
        self.guild_id = guild_id
        self.cfg = cfg
        self.model = str(cfg.get("model") or DEFAULT_MODEL)
        self.tools = TOOLS if tools is None else tools
        self.instructions = instructions or str(cfg.get("instructions") or DEFAULT_INSTRUCTIONS)
        self.briefing = ""
        self._log_row = log_row
        self._api_key = api_key
        self._connect = connect
        self._run_tool = run_tool
        self.source = source
        source.on_first_audio = self._on_first_played
        self.recorder: Any = None
        if cfg.get("record", True):
            try:
                from .call_recorder import CallRecorder
            except ImportError:
                from call_recorder import CallRecorder  # type: ignore
            try:
                self.recorder = source.recorder = CallRecorder(guild_id)
            except Exception:
                logger.warning("Realtime: call recorder failed to start", exc_info=True)
        self._ws: Any = None
        self._ready = asyncio.Event()
        self._closed = False
        self._task: Optional[asyncio.Task] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._history: deque[tuple[str, str]] = deque(maxlen=_REPLAY_TURNS)  # (role, text)
        self._turn: Optional[_Turn] = None
        self._item_id = ""          # assistant item currently playing (for truncate)
        self._response_id = ""      # the server response currently answering
        self._cut_response = ""     # a barge-in's cancelled response: its in-flight events are dropped
        self._responding = False
        self._tool_tasks: set[asyncio.Task] = set()
        self._awaiting_words: dict[str, _Turn] = {}  # ended turns whose row waits for the transcript
        self.failures = 0
        self._fatal = ""            # last fatal API error code (switches to the long backoff)
        self._connected_at = 0.0
        self._user_speaking = False
        self._announcements: asyncio.Queue[_Announcement] = asyncio.Queue()
        self._announcer: Optional[asyncio.Task] = None
        self._announcing: Optional[_Announcement] = None  # the announcement the current response speaks
        self._unheard: dict[str, _Announcement] = {}      # ledger: queued/spoken but not yet heard
        self._announce_pause_s = float(cfg.get("announce_pause_s", 1.2))
        self._announce_resend_s = float(cfg.get("announce_resend_s", 2.5))
        self._spoken = ""           # transcript of the current response (deltas, then the final text)
        self._pushed_bytes = 0      # audio of the current response queued for playback
        self._asked: list[str] = []  # Harsha's words since the last handoff
        self._asked_wait_s = float(cfg.get("asked_wait_s", 0.8))
        # Handoff ack clip (48k stereo PCM); the adapter loads/synthesizes it. voice.realtime.handoff_ack: false = off.
        self.ack_pcm: Optional[bytes] = None
        self._handoff_ack = cfg.get("handoff_ack", True) is not False
        self._acked_calls: dict[str, _Turn] = {}  # call_id -> turn whose first audio was the ack clip
        # Echo guard: a barge-in held until its transcript shows whether it was the caller's speaker.
        self._echo_guard = bool(cfg.get("echo_guard", True))
        self._echo_wait_s = float(cfg.get("echo_wait_s", 1.5))
        self._pending_cut: Optional[dict[str, Any]] = None
        self._drop_echo_until = 0.0  # a response the server starts for an echo is cancelled
        self._ignoring = False       # ... and its events ignored until its response.done
        # Local barge-in state (written on discord's receive thread, read on the loop).
        self._bi_min_s = float(cfg.get("barge_in_ms", 120)) / 1000
        self._bi_rms = float(cfg.get("barge_in_rms", 600))
        self._bi_confirm_s = float(cfg.get("barge_in_confirm_s", 0.9))
        self._bi_onset = 0.0        # first voiced frame of the current possible barge-in
        self._bi_voiced_s = 0.0
        self._bi_paused_at = 0.0    # when local barge-in paused playback (0 = not paused)
        self._last_voiced = 0.0     # last voiced mic frame (mic end for latency)
        self._voice_onset = 0.0     # first voiced frame of his current burst, playing or not
        self._last_fed = 0.0        # last real mic frame; Discord sends nothing while a speaker is quiet
        self._pump: Optional[asyncio.Task] = None
        # End-of-turn gate (realtime_turn_gate.TurnGate), set by the adapter before start(); None = server VAD
        # starts every reply. _hold: "judging" a pause -> "asked" for the reply -> "" once it is created.
        self.turn_gate: Any = None
        self._hold = ""
        self._early = EarlyReply(self._spawn_send)
        self._late_reply = False     # he spoke on after the reply was asked for: cancel it when it appears

    # ── lifecycle ──

    @property
    def healthy(self) -> bool:
        return self._ready.is_set() and not self._closed

    async def start(self, *, wait_s: float = 8.0) -> bool:
        """Open the socket (retrying in the background). True when connected within ``wait_s``."""
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.ensure_future(self._run())
        self._announcer = asyncio.ensure_future(self._announce_loop())
        self._pump = asyncio.ensure_future(self._silence_pump())
        try:
            await asyncio.wait_for(self._ready.wait(), wait_s)
        except TimeoutError:
            logger.warning("Realtime voice: not connected after %.0fs; the STT pipeline serves meanwhile", wait_s)
        return self.healthy

    async def close(self) -> None:
        self._closed = True
        for turn in list(self._awaiting_words.values()):  # their transcripts will not come now
            self._write_turn(turn)
        self._awaiting_words.clear()
        self._release_hold()
        self._ready.clear()
        for t in [self._task, self._announcer, self._pump, *self._tool_tasks]:
            if t is not None:
                t.cancel()
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
        self.source.cleanup()
        rec, self.recorder, self.source.recorder = self.recorder, None, None
        if rec is not None:
            try:
                await asyncio.to_thread(rec.close)
            except Exception:
                logger.warning("Realtime: call recorder close failed", exc_info=True)

    async def _run(self) -> None:
        attempt = 0
        while not self._closed:
            try:
                # Azure OpenAI (cognitiveservices host) takes an api-key header, not a Bearer token.
                base = str(self.cfg.get('url') or DEFAULT_URL)
                headers = ({"api-key": self._api_key} if "azure.com" in base
                           else {"Authorization": f"Bearer {self._api_key}"})
                url = f"{self.cfg.get('url') or DEFAULT_URL}?model={self.model}"
                connected_at = time.monotonic()
                self._ws = await self._connect(url, headers)
                self._connected_at = connected_at
                await self._send({"type": "session.update", "session": self._session_config()})
                await self._replay_history()
                async for raw in self._ws:
                    await self._on_event(json.loads(raw))
                    if self._ready.is_set():
                        attempt = 0
                if not self._closed:
                    logger.warning("Realtime voice: socket closed by server (guild=%s); reconnecting", self.guild_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.failures += 1
                if any(code in str(exc) for code in _FATAL_CODES):
                    self._fatal = "fatal"
                logger.warning("Realtime voice error (guild=%s, attempt %d): %s", self.guild_id, attempt + 1,
                               f"{type(exc).__name__}: {exc}"[:300])
            self._ready.clear()
            self._responding = False
            self._release_hold()
            self._early.reset()
            self._late_reply = False
            self.source.clear()
            if self._closed:
                return
            delay = _FATAL_BACKOFF_S if self._fatal else _BACKOFF_S[min(attempt, len(_BACKOFF_S) - 1)]
            self._fatal = ""
            await asyncio.sleep(delay)
            attempt += 1

    def _session_config(self) -> dict[str, Any]:
        gate = self.turn_gate
        vad = {"type": str(self.cfg.get("turn_detection") or "server_vad"), "create_response": gate is None,
               "interrupt_response": True}
        if vad["type"] == "server_vad":
            vad.update(threshold=float(self.cfg.get("vad_threshold", 0.5)),
                       prefix_padding_ms=int(self.cfg.get("prefix_padding_ms", 300)),
                       silence_duration_ms=int(gate.first_s * 1000 if gate is not None
                                               else self.cfg.get("silence_duration_ms", 400)))
        else:
            vad["eagerness"] = str(self.cfg.get("eagerness") or "auto")
        return {
            "type": "realtime", "model": self.model, "output_modalities": ["audio"],
            "instructions": self._full_instructions(),
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": RATE}, "turn_detection": vad,
                          "transcription": {"model": str(self.cfg.get("transcription_model")
                                                         or "gpt-4o-mini-transcribe")},
                          "noise_reduction": {"type": "near_field"}},
                "output": {"format": {"type": "audio/pcm", "rate": RATE},
                           "voice": str(self.cfg.get("voice") or DEFAULT_VOICE)},
            },
            "tools": self.tools, "tool_choice": "auto",
            **_reasoning(self.cfg),
        }

    def _full_instructions(self) -> str:
        text = f"{self.instructions}\n\nLocal time: {time.strftime('%A %Y-%m-%d %H:%M %Z')}"
        return f"{text}\n\nCALL-START BRIEFING (last 24h; use it, do not read it out whole):\n{self.briefing}" \
            if self.briefing else text

    async def set_briefing(self, briefing: str, *, greet: str = "") -> None:
        """Fold the call-start briefing into the instructions (kept across reconnects); with
        ``greet``, ask for one spoken response that opens the call."""
        self.briefing = briefing
        if not self.healthy:
            return
        await self._send_quiet({"type": "session.update", "session": {"type": "realtime",
                                                                     "instructions": self._full_instructions()}})
        if greet:
            await self.announce(greet)

    def recent_history(self) -> list[tuple[str, str]]:
        """(Harsha, assistant) pairs from the spoken transcript, oldest first."""
        pairs, heard = [], ""
        for role, text in self._history:
            if role == "user":
                heard = text
            elif heard:
                pairs.append((heard, text))
                heard = ""
        return pairs

    async def _replay_history(self) -> None:
        """A fresh socket has no memory: re-seed it with the recent spoken transcript."""
        for role, text in list(self._history):
            kind = "input_text" if role == "user" else "output_text"
            await self._send({"type": "conversation.item.create",
                              "item": {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}})

    async def _send(self, event: dict[str, Any]) -> None:
        if self._ws is None:
            raise ConnectionError("Realtime socket is not open")
        await self._ws.send(json.dumps(event))

    # ── input ──

    def feed_pcm48(self, pcm: bytes) -> None:
        """Called from discord's receive thread for each decoded frame of an allowed speaker."""
        loop = self._loop
        if loop is None or loop.is_closed() or not self.healthy:
            return
        if self.recorder is not None:
            self.recorder.caller(pcm)
        self._detect_barge_in(pcm, loop)
        if self.turn_gate is not None:
            self.turn_gate.feed(pcm)
        self._last_fed = time.monotonic()
        audio = base64.b64encode(pcm48_stereo_to_pcm24_mono(pcm)).decode("ascii")
        loop.call_soon_threadsafe(self._spawn_send, {"type": "input_audio_buffer.append", "audio": audio})

    def _detect_barge_in(self, pcm: bytes, loop: asyncio.AbstractEventLoop) -> None:
        """Receive thread: ``barge_in_ms`` of voiced audio over audible assistant speech pauses
        playback immediately; the loop then waits for the server to confirm."""
        now = time.monotonic()
        voiced = frame_rms(pcm) >= self._bi_rms
        if not voiced:
            if self._bi_onset and now - self._last_voiced > 0.25:
                self._bi_onset, self._bi_voiced_s = 0.0, 0.0
            return
        if now - self._last_voiced > 0.25:
            self._voice_onset = now
        self._last_voiced = now
        if self._bi_paused_at or self._bi_min_s <= 0 or not self.source.speaking:
            return
        if not self._bi_onset:
            self._bi_onset, self._bi_voiced_s = now, 0.0
        self._bi_voiced_s += len(pcm) / (48000 * 4)
        if self._bi_voiced_s >= self._bi_min_s and self.source.pause():
            self._bi_paused_at = time.monotonic()
            loop.call_soon_threadsafe(self._spawn_confirm, self._bi_paused_at)

    def _spawn_confirm(self, paused_at: float) -> None:
        task = asyncio.ensure_future(self._confirm_barge_in(paused_at))
        self._tool_tasks.add(task)
        task.add_done_callback(self._tool_tasks.discard)

    async def _confirm_barge_in(self, paused_at: float) -> None:
        """No ``speech_started`` within ``barge_in_confirm_s``: it was a cough; resume playback."""
        await asyncio.sleep(self._bi_confirm_s)
        if self._bi_paused_at == paused_at and self.source.paused:
            self.source.resume()
            self._log_row({"kind": "barge_in", "guild": self.guild_id, "confirmed": False,
                           "stop_ms": round((paused_at - self._bi_onset) * 1000, 1) if self._bi_onset else None})
            logger.info("REALTIME_INTERRUPT guild=%s unconfirmed; resumed playback", self.guild_id)
            self._bi_paused_at = self._bi_onset = 0.0

    async def _silence_pump(self) -> None:
        """Discord stops sending packets when a speaker goes quiet, so server VAD would never hear
        the silence that ends a turn: after real audio stops, stream silence in real time for
        ``silence_pump_s`` (enough for ``silence_duration_ms``), then nothing (no idle traffic)."""
        hold = float(self.cfg.get("silence_pump_s", 1.5))
        chunk = base64.b64encode(b"\x00" * (RATE * 2 // 50)).decode("ascii")  # 20 ms at 24 kHz mono
        while not self._closed:
            await asyncio.sleep(0.02)
            gap = time.monotonic() - self._last_fed
            if self.healthy and self._last_fed and 0.06 < gap < hold:
                await self._send_quiet({"type": "input_audio_buffer.append", "audio": chunk})

    def _spawn_send(self, event: dict[str, Any]) -> None:
        if not self.healthy:
            return
        asyncio.ensure_future(self._send_quiet(event))

    async def _send_quiet(self, event: dict[str, Any]) -> None:
        try:
            await self._send(event)
        except Exception as exc:
            logger.debug("Realtime voice: send failed: %s", exc)

    # ── events ──

    async def _on_event(self, ev: dict[str, Any]) -> None:
        if self._early.takes(ev):
            return
        kind = ev.get("type", "")
        handler = _HANDLERS.get(kind)
        if handler is not None:
            await handler(self, ev)
        elif kind == "error":
            err = ev.get("error") or {}
            if {err.get("code"), err.get("type")} & _FATAL_CODES:
                self._fatal = str(err.get("code") or err.get("type"))
            if self._early.refused(str(err.get("event_id") or "")) and self._hold == "asked":
                await self._send_quiet({"type": "response.create"})
            elif self._hold == "asked":  # the reply may have been refused: do not block announcements on it
                self._hold = ""
            self._late_reply = False
            logger.warning("Realtime voice API error (guild=%s): %s", self.guild_id, json.dumps(err or ev)[:400])

    async def _session_updated(self, ev: dict[str, Any]) -> None:
        """The server accepted the config: only now does the line route speech here."""
        if not self._ready.is_set():
            self._ready.set()
            logger.info("Realtime voice connected guild=%s model=%s in %.0fms", self.guild_id, self.model,
                        (time.monotonic() - self._connected_at) * 1000)

    async def _speech_started(self, ev: dict[str, Any]) -> None:
        now = time.monotonic()
        self._user_speaking = True
        if self._pending_cut is not None:  # a second onset while one is judged: it is real
            await self._commit_barge_in()
        held = self._release_hold()
        if held and self._turn is not None:  # he only paused: same turn, no reply was started
            self._late_reply = held == "asked"
            self._bi_paused_at = self._bi_onset = 0.0
            self.source.clear()
            self._turn.parts.setdefault(self._turn.input_item, "")  # its words may still be on the way
            self._turn.input_item = str(ev.get("item_id") or "")
            return
        was_speaking = self.source.speaking
        paused_at, onset = self._bi_paused_at, self._bi_onset or self._fresh_voice_onset(now)
        self._bi_paused_at = self._bi_onset = 0.0
        cut = {"at": now, "paused_at": paused_at, "onset": onset, "turn": self._turn,
               "response": self._response_id}
        window = self._echo_window() if (self._responding or was_speaking) and self._echo_guard else ""
        cut["audible"] = was_speaking
        if window:
            self.source.hold()  # silent now; dropped or resumed once the transcript shows what it was
            self._pending_cut = {**cut, "window": window, "item_id": self._item_id,
                                 "spoken": (self._spoken, self._pushed_bytes), "parked": None}
            self._turn = None
            task = asyncio.ensure_future(self._echo_deadline(self._pending_cut))
            self._tool_tasks.add(task)
            task.add_done_callback(self._tool_tasks.discard)
        elif self._responding or was_speaking:
            self._pending_cut = cut
            await self._commit_barge_in()
        else:
            self.source.clear()
            if self._announcing is not None:  # asked for, but he spoke before it began
                self._cut_announcement(0)
            self._finish_turn()
        self._turn = _Turn(speech_started=now, input_item=str(ev.get("item_id") or ""))

    def _fresh_voice_onset(self, now: float) -> float:
        """Onset of the voice the server just detected; 0 when none was heard recently (his voice
        under ``barge_in_rms``, or a stale burst from an earlier utterance)."""
        return self._voice_onset if 0 < now - self._last_voiced < _ONSET_FRESH_S else 0.0

    def _echo_window(self) -> str:
        """Whole words of the current reply played in the last ~2 s, plus ~1 s of slack: the
        transcript only roughly tracks the audio."""
        text = self._spoken
        if not text or not self._pushed_bytes:
            return ""
        played, n = self.source.played_bytes, len(text)
        i = int(n * max(0.0, (played - 2 * _BYTES_PER_S_48K) / self._pushed_bytes))
        j = int(n * min(1.0, (played + _BYTES_PER_S_48K) / self._pushed_bytes))
        i = text.rfind(" ", 0, i) + 1
        j = n if (k := text.find(" ", j)) < 0 else k
        return text[i:j].strip()

    async def _echo_deadline(self, pending: dict[str, Any]) -> None:
        await asyncio.sleep(self._echo_wait_s)
        if self._pending_cut is pending:
            await self._commit_barge_in()

    async def _commit_barge_in(self) -> None:
        """A real barge-in: drop queued audio, trim the assistant item to what was heard (the
        server already cancelled the response: interrupt_response), re-queue an unheard update,
        then play his reply if the server had already started it (parked while judging)."""
        cut, self._pending_cut = self._pending_cut, None
        if cut is None:
            return
        heard_ms = self.source.clear()
        self._cut_response = cut["response"]
        parked = cut.get("parked")
        if "spoken" in cut:  # the cut reply's words, for the announcement ledger
            self._spoken, self._pushed_bytes = cut["spoken"]
        item_id = cut.get("item_id", self._item_id)
        now, paused_at, onset = cut["at"], cut["paused_at"], cut["onset"]
        self._log_row({"kind": "barge_in", "guild": self.guild_id, "confirmed": True, "local": bool(paused_at),
                       "audible": cut.get("audible"),
                       "stop_ms": round(((paused_at or now) - onset) * 1000, 1) if onset else None,
                       "server_ms": round((now - onset) * 1000, 1) if onset else None})
        turn = cut["turn"]
        if turn is not None:
            turn.interrupted = True
        if item_id:
            await self._send_quiet({"type": "conversation.item.truncate", "item_id": item_id,
                                    "content_index": 0, "audio_end_ms": heard_ms})
        logger.info("REALTIME_INTERRUPT guild=%s heard_ms=%d local=%s", self.guild_id, heard_ms, bool(paused_at))
        self._cut_announcement(heard_ms)
        if parked is not None:
            self._spoken, self._pushed_bytes = cut["new_spoken"], sum(len(b) for b in parked)
            self.source.reset_item()
            self.source.push(b"".join(parked))
        self._log_turn(turn)
        if turn is self._turn:
            self._turn = None

    async def _reject_echo(self, cut: dict[str, Any], heard: str, item_id: str) -> None:
        """The "speech" was the reply coming back through the caller's speaker: carry on."""
        self._pending_cut = None
        self.source.resume()
        self._turn = cut["turn"]
        self._item_id = cut["item_id"]
        self._spoken, self._pushed_bytes = cut["spoken"]
        if cut["parked"] is not None:  # the server already answered the echo: cancel that reply
            self._ignoring = True
            await self._send_quiet({"type": "response.cancel"})
        elif self._release_hold() != "judging":  # (while judging, no reply was asked for yet)
            self._drop_echo_until = time.monotonic() + 3
        if item_id:  # keep the echo out of the model's context
            await self._send_quiet({"type": "conversation.item.delete", "item_id": item_id})
        self._log_row({"kind": "barge_in", "guild": self.guild_id, "confirmed": False, "echo": True,
                       "heard": heard[:120]})
        logger.info("REALTIME_INTERRUPT guild=%s echo of its own reply; resumed playback: %r", self.guild_id, heard[:80])

    async def _speech_stopped(self, ev: dict[str, Any]) -> None:
        self._user_speaking = False
        if self._turn is None:
            self._turn = _Turn()
        self._turn.speech_stopped = time.monotonic()
        self._turn.mic_end = self._last_voiced if 0 < time.monotonic() - self._last_voiced < 3 else 0.0
        if self.turn_gate is not None:
            self._hold = "judging"
            self.turn_gate.judge(self._turn.mic_end or time.monotonic() - self.turn_gate.first_s, self._end_turn,
                                 self._reply_early)

    def _reply_early(self) -> None:
        """The gate is unsure he is done: generate the reply now, unheard, to play if he is. Skipped while
        another response is running or a barge-in is judged: the server allows one response at a time."""
        turn = self._turn
        if (turn is None or turn.early >= self.turn_gate.max_early or self._responding or self._ignoring
                or self._late_reply or self._pending_cut is not None):
            return
        turn.early, turn.early_at = turn.early + 1, time.monotonic()
        self._spawn_send(self._early.request())

    async def _end_turn(self, p: Optional[float]) -> None:
        """The turn gate's verdict: he is done, ask for the reply (``create_response`` is off)."""
        self._hold = "asked"
        if self._turn is not None:
            self._turn.speech_stopped, self._turn.eot = time.monotonic(), p  # ``vad`` = the whole wait
        held = self._early.release()
        if held is None:
            await self._send_quiet({"type": "response.create"})
            return
        if self._turn is not None:
            self._turn.lead = self._turn.ms(self._turn.early_at, time.monotonic())
        for ev in held:
            if ev.get("type") == "response.done":
                await self._first_frame_played()
            await self._on_event(ev)

    async def _first_frame_played(self) -> None:
        """A reply that finished while held ends its turn at once: let the player take its first frame
        (20 ms) before that, or the row says he never heard it."""
        turn, deadline = self._turn, time.monotonic() + 0.2
        while (turn is not None and turn.first_delta and not turn.first_played and not turn.interrupted
               and time.monotonic() < deadline):
            await asyncio.sleep(0.01)

    def _release_hold(self) -> str:
        """Stop judging the current pause; returns the state it was in ("" = nothing held)."""
        state, self._hold = self._hold, ""
        if self.turn_gate is not None:
            self.turn_gate.cancel()
        self._early.drop()
        return state

    def _cut_straggler(self, ev: dict[str, Any]) -> bool:
        """Sent by the server before it saw his barge-in: the cut reply must not resume playing,
        nor time or word his new turn (12-09: first_audio -1186 ms, the cut reply as the answer)."""
        return bool(self._cut_response) and ev.get("response_id") == self._cut_response

    async def _response_created(self, ev: dict[str, Any]) -> None:
        self._response_id = (ev.get("response") or {}).get("id") or ""
        if self._late_reply:  # asked for just before he spoke on; the server would talk over him
            self._late_reply, self._ignoring = False, True
            await self._send_quiet({"type": "response.cancel"})
            return
        if self._hold == "asked":
            self._hold = ""
        cut = self._pending_cut
        if cut is not None and cut["parked"] is None:  # a reply to his words, or to the echo: park it
            cut["parked"], cut["new_spoken"] = [], ""
            self._responding = True
            if self._turn is None:
                self._turn = _Turn(speech_stopped=time.monotonic())
            self._claim_response(ev)
            return
        if time.monotonic() < self._drop_echo_until:  # the server is answering the echo
            self._drop_echo_until = 0.0
            self._ignoring = True
            await self._send_quiet({"type": "response.cancel"})
            return
        self._responding = True
        self._spoken, self._pushed_bytes = "", 0
        self.source.reset_item()
        if self._turn is None:  # injected notices start responses on their own
            self._turn = _Turn(kind="announce", speech_stopped=time.monotonic())
        self._claim_response(ev)

    def _claim_response(self, ev: dict[str, Any]) -> None:
        self._turn.responded = True
        self._turn.response_id = (ev.get("response") or {}).get("id") or self._turn.response_id

    async def _audio_delta(self, ev: dict[str, Any]) -> None:
        if not self._responding or self._ignoring or self._cut_straggler(ev):
            return  # a cancelled response's stragglers
        cut = self._pending_cut
        if cut is not None and cut["parked"] is None:
            return  # the interrupted reply's stragglers while the barge-in is judged
        if self._turn is not None and not self._turn.first_delta:
            self._turn.first_delta = time.monotonic()
        self._item_id = ev.get("item_id") or self._item_id
        pcm = pcm24_mono_to_pcm48_stereo(base64.b64decode(ev.get("delta") or ""))
        if cut is not None:
            cut["parked"].append(pcm)
            return
        self._pushed_bytes += len(pcm)
        self.source.push(pcm)

    async def _assistant_delta(self, ev: dict[str, Any]) -> None:
        if self._cut_straggler(ev):
            return
        cut = self._pending_cut
        if cut is not None and cut["parked"] is not None:
            cut["new_spoken"] += ev.get("delta") or ""
        elif self._responding and not self._ignoring and cut is None:
            self._spoken += ev.get("delta") or ""

    def _on_first_played(self) -> None:
        loop = self._loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self._mark_played)

    def _mark_played(self) -> None:
        if self._turn is not None and not self._turn.first_played:
            self._turn.first_played = time.monotonic()

    async def _assistant_transcript(self, ev: dict[str, Any]) -> None:
        text = (ev.get("transcript") or "").strip()
        if self._ignoring:
            return
        if self._cut_straggler(ev):
            if text:
                self._history.append(("assistant", text))
            return
        cut = self._pending_cut
        if cut is not None and cut["parked"] is not None:
            cut["new_spoken"] = text or cut["new_spoken"]
        elif text and cut is None:
            self._spoken = text
        if text:
            self._history.append(("assistant", text))
            if self._turn is not None:
                self._turn.assistant_text = text

    async def _transcription_failed(self, ev: dict[str, Any]) -> None:
        """Without his words the echo guard, handoff briefs and the turn log all go blind: say so."""
        logger.warning("Realtime voice: transcription failed (guild=%s, check voice.realtime.transcription_model "
                       "names a deployment): %s", self.guild_id, json.dumps(ev.get("error") or ev)[:300])
        ended = self._awaiting_words.pop(str(ev.get("item_id") or ""), None)
        if ended is not None:
            self._write_turn(ended)

    async def _user_transcript(self, ev: dict[str, Any]) -> None:
        text = (ev.get("transcript") or "").strip()
        cut = self._pending_cut
        if cut is not None:
            if text and word_jaccard(text, cut["window"]) >= _ECHO_JACCARD:
                await self._reject_echo(cut, text, str(ev.get("item_id") or ""))
                return
            await self._commit_barge_in()
        if text:
            self._history.append(("user", text))
            self._asked = (self._asked + [text])[-_ASKED_MAX:]
            item = str(ev.get("item_id") or "")
            ended = self._awaiting_words.pop(item, None) if item else None
            if ended is not None:
                ended.add_words(item, text)
                self._write_turn(ended)
            elif self._turn is not None and (
                    item in self._turn.parts or (item and item == self._turn.input_item)
                    or (not self._turn.user_text and (not item or not self._turn.input_item))):
                self._turn.add_words(item, text)
            logger.info("Realtime voice heard (guild=%s): %s", self.guild_id, text[:120])

    def asked_since_handoff(self) -> str:
        """Harsha's literal words since the voice last handed work off (z0live ``Protocol.asked``)."""
        return " ".join(self._asked)

    async def _await_user_words(self) -> None:
        """A handoff can be called before his utterance's transcript lands: give it a moment."""
        deadline = time.monotonic() + self._asked_wait_s
        while (self._turn is not None and self._turn.speech_started and self._turn.words_pending
               and time.monotonic() < deadline):
            await asyncio.sleep(0.05)

    async def _item_added(self, ev: dict[str, Any]) -> None:
        """The model starts a tool call: for a handoff, play the ack clip now instead of after the round trip."""
        item = ev.get("item") or {}
        if item.get("type") != "function_call" or self._ignoring:
            return
        turn = self._turn
        if turn is not None and not turn.tool_call_at:
            turn.tool_call_at = time.monotonic()
        name, call_id, pcm = item.get("name") or "", item.get("call_id") or "", self.ack_pcm
        if (not self._handoff_ack or name not in _HANDOFF_TOOLS or not pcm or not call_id or turn is None
                or turn.kind != "turn" or turn.first_delta or self._pending_cut is not None or self.source.speaking):
            return
        turn.first_delta, turn.ack = time.monotonic(), "clip"
        turn.assistant_text = HANDOFF_ACK
        self._spoken = HANDOFF_ACK  # barge-in truncation and the echo guard judge against what is playing
        self._pushed_bytes += len(pcm)
        self.source.push(pcm)
        self._history.append(("assistant", HANDOFF_ACK))
        self._acked_calls[call_id] = turn

    async def _function_call(self, ev: dict[str, Any]) -> None:
        name, call_id = ev.get("name") or "", ev.get("call_id") or ""
        try:
            args = json.loads(ev.get("arguments") or "{}")
        except ValueError:
            args = {}
        if self._turn is not None:
            self._turn.tool = name
        task = asyncio.ensure_future(self._answer_tool(name, call_id, args))
        self._tool_tasks.add(task)
        task.add_done_callback(self._tool_tasks.discard)

    async def _answer_tool(self, name: str, call_id: str, args: dict[str, Any]) -> None:
        handoff = name in _HANDOFF_TOOLS
        if handoff:
            await self._await_user_words()
        consumed = len(self._asked)
        try:
            output = await self._run_tool(name, args)
            if handoff:  # those words now belong to the brief that was just sent
                del self._asked[:consumed]
        except Exception as exc:
            logger.warning("Realtime voice tool %s failed: %s", name, exc, exc_info=True)
            output = json.dumps({"error": f"{type(exc).__name__}: {exc}"[:300]})
        try:
            await self._send({"type": "conversation.item.create",
                              "item": {"type": "function_call_output", "call_id": call_id, "output": output}})
            deadline = time.monotonic() + 10
            while (self._responding or self._hold) and time.monotonic() < deadline:  # one active response at a time
                await asyncio.sleep(0.05)
            acked = self._acked_calls.pop(call_id, None)
            if acked is not None and '"error"' not in output:
                # The ack clip already answered this turn: no follow-up response (no double-talk). The result
                # is announced when Yugo finishes, as before. A tool error still gets a spoken response.
                if self._turn is acked:
                    self._finish_turn()
                return
            await self._send({"type": "response.create"})
        except Exception as exc:
            logger.warning("Realtime voice: could not return the %s result: %s", name, exc)

    async def _response_done(self, ev: dict[str, Any]) -> None:
        if self._ignoring:  # the cancelled reply to an echo
            self._ignoring = self._responding = False
            return
        cut = self._pending_cut
        if cut is not None:  # the interrupted reply (or a parked one) ended while the cut is judged
            if cut["parked"] is not None:
                await self._commit_barge_in()
            else:
                self._responding = False
                return
        rid, turn = (ev.get("response") or {}).get("id") or "", self._turn
        if turn is not None and not turn.responded:
            self._responding = False  # the cut reply's cancel, landing after his new utterance began
            return
        if turn is not None and rid and turn.response_id and rid != turn.response_id:
            return  # an older response's late done; this turn's reply is still running
        self._responding = False
        status = ((ev.get("response") or {}).get("status")) or ""
        if status == "failed":
            logger.warning("Realtime voice response failed (guild=%s): %s", self.guild_id,
                           json.dumps((ev.get("response") or {}).get("status_details"))[:300])
        if status == "cancelled" and self._turn is not None:
            self._turn.interrupted = True
        outputs = (ev.get("response") or {}).get("output") or []
        if status == "completed" and any(o.get("type") == "function_call" for o in outputs):
            return  # the turn continues in the response that carries the tool result
        self._settle_announcement()
        self._finish_turn()

    def _finish_turn(self) -> None:
        turn, self._turn = self._turn, None
        self._log_turn(turn)

    def _log_turn(self, turn: Optional[_Turn]) -> None:
        if turn is None or turn.done:
            return
        turn.done = time.monotonic()
        turn.at = datetime.now(UTC).isoformat(timespec="milliseconds")
        if not (turn.first_delta or turn.interrupted or turn.tool or turn.responded):
            return
        if turn.speech_started and turn.words_pending and turn.input_item and not self._closed:
            self._awaiting_words[turn.input_item] = turn
            task = asyncio.ensure_future(self._write_after(turn, _WORDS_WAIT_S))
            self._tool_tasks.add(task)
            task.add_done_callback(self._tool_tasks.discard)
            return
        self._write_turn(turn)

    async def _write_after(self, turn: _Turn, delay: float) -> None:
        await asyncio.sleep(delay)
        if self._awaiting_words.pop(turn.input_item, None) is turn:
            self._write_turn(turn)

    def _write_turn(self, turn: _Turn) -> None:
        row = _turn_row(turn, self.guild_id, self.model)
        logger.log(logging.WARNING if turn.silent else logging.INFO,
                   "REALTIME_TURN guild=%s turn=%s kind=%s total=%sms first_audio=%sms interrupted=%s silent=%s "
                   "tool=%s user=%r", self.guild_id, turn.id, turn.kind, row["total"], row["first_audio"],
                   turn.interrupted, turn.silent, turn.tool or "-", turn.user_text[:80])
        self._log_row(row)

    # ── out-of-band ──

    async def announce(self, text: str, *, say: str = "") -> bool:
        """Queue a background result to be spoken at the next real pause (Harsha not mid-sentence,
        no reply playing). With *say* (the words he must hear) it stays in the ledger until the
        voice's transcript carries them. False when the session is down (the caller falls back)."""
        if not self.healthy:
            return False
        ann = _Announcement(text, say.strip())
        if ann.say:
            self._unheard[ann.key] = ann
        self._announcements.put_nowait(ann)
        return True

    def _idle(self) -> bool:
        return not (self._responding or self._hold or self._user_speaking or self.source.speaking or self._bi_paused_at
                    or self._pending_cut is not None or time.monotonic() < self._drop_echo_until)

    async def _wait_for_pause(self) -> None:
        """Idle, then still idle ``announce_pause_s`` later (z0live: a people-pause, not a breath)."""
        while True:
            while not (self.healthy and self._idle()):
                await asyncio.sleep(0.1)
            await asyncio.sleep(self._announce_pause_s)
            if self.healthy and self._idle():
                return

    async def _announce_loop(self) -> None:
        while not self._closed:
            ann = await self._announcements.get()
            if ann.say and ann.key not in self._unheard:
                continue
            await self._wait_for_pause()
            try:
                await self._send({"type": "conversation.item.create", "item": {
                    "type": "message", "role": "system", "content": [{"type": "input_text", "text": ann.text}]}})
                self._announcing = ann if ann.say else None
                await self._send({"type": "response.create"})
                await asyncio.sleep(0.5)  # let response.created land before judging idle again
            except Exception as exc:  # health: allow BLE001 -- requeue on the reconnected socket
                logger.warning("Realtime voice: announce failed (%s); will retry", exc)
                self._responding = False
                self._announcing = None
                self._announcements.put_nowait(ann)
                await asyncio.sleep(1)

    def _settle_announcement(self) -> None:
        """The announcing response ended uncut: heard, or resent once after ``announce_resend_s``."""
        ann, self._announcing = self._announcing, None
        if ann is None:
            return
        if was_heard(ann.say, self._spoken):
            self._unheard.pop(ann.key, None)
            return
        logger.info("Realtime voice: announcement %s not heard (said %r); resending", ann.key, self._spoken[:80])
        self._retry_announcement(ann, ann.text, self._announce_resend_s)

    def _cut_announcement(self, heard_ms: int) -> None:
        """Barge-in over an announcement: re-queue only the sentences he did not hear, once."""
        ann, self._announcing = self._announcing, None
        if ann is None:
            return
        pushed_ms = self._pushed_bytes / _BYTES_PER_S_48K * 1000
        heard = self._spoken[:int(len(self._spoken) * min(1.0, heard_ms / pushed_ms))] if pushed_ms else ""
        rest = unheard_rest(ann.say, heard)
        if not rest:
            self._unheard.pop(ann.key, None)
            return
        text = (ann.text if not heard.strip() else
                "[You were cut off while relaying an update. When the line is free, say only the part he "
                f"did not hear, in one or two short sentences, starting with 'To finish:'] {rest}")
        logger.info("Realtime voice: announcement %s cut after %dms; re-queued the unheard rest", ann.key, heard_ms)
        self._retry_announcement(ann, text, 0.0)

    def _retry_announcement(self, ann: _Announcement, text: str, delay: float) -> None:
        if ann.retried:
            self._unheard.pop(ann.key, None)
            logger.info("Realtime voice: announcement %s dropped after one retry", ann.key)
            return
        ann.retried, ann.text = True, text
        task = asyncio.ensure_future(self._requeue(ann, delay))
        self._tool_tasks.add(task)
        task.add_done_callback(self._tool_tasks.discard)

    async def _requeue(self, ann: _Announcement, delay: float) -> None:
        await asyncio.sleep(delay)
        if not self._closed:
            self._announcements.put_nowait(ann)


# GA event names first; the beta names are accepted so a model/endpoint on either surface works.
_HANDLERS: dict[str, Callable[[RealtimeVoiceSession, dict[str, Any]], Awaitable[None]]] = {
    "session.updated": RealtimeVoiceSession._session_updated,
    "input_audio_buffer.speech_started": RealtimeVoiceSession._speech_started,
    "input_audio_buffer.speech_stopped": RealtimeVoiceSession._speech_stopped,
    "response.created": RealtimeVoiceSession._response_created,
    "response.output_audio.delta": RealtimeVoiceSession._audio_delta,
    "response.audio.delta": RealtimeVoiceSession._audio_delta,
    "response.output_audio_transcript.delta": RealtimeVoiceSession._assistant_delta,
    "response.audio_transcript.delta": RealtimeVoiceSession._assistant_delta,
    "response.output_audio_transcript.done": RealtimeVoiceSession._assistant_transcript,
    "response.audio_transcript.done": RealtimeVoiceSession._assistant_transcript,
    "conversation.item.input_audio_transcription.completed": RealtimeVoiceSession._user_transcript,
    "conversation.item.input_audio_transcription.failed": RealtimeVoiceSession._transcription_failed,
    "response.function_call_arguments.done": RealtimeVoiceSession._function_call,
    "response.output_item.added": RealtimeVoiceSession._item_added,
    "response.done": RealtimeVoiceSession._response_done,
}
