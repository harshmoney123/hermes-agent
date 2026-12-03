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

Each turn logs one ``REALTIME_TURN`` line and appends a ``src: realtime`` row to
``<HERMES_HOME>/logs/voice-latency.jsonl``: ``total`` is mic end (last locally voiced frame) to the
first reply frame played; a turn that got a response but no audio is logged with ``silent: true``.
Barge-ins log ``kind: barge_in`` rows (``stop_ms``: voice onset to playback stopped)."""
from __future__ import annotations

import array
import asyncio
import base64
import json
import logging
import math
import os
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger("plugins.platforms.discord.adapter")

DEFAULT_MODEL = "gpt-realtime"
DEFAULT_VOICE = "marin"
DEFAULT_URL = "wss://api.openai.com/v1/realtime"
RATE = 24000                 # Realtime pcm16 rate (mono)
FRAME_48K = 3840             # 20 ms of 48 kHz stereo s16 = one discord.py AudioSource read
_REPLAY_TURNS = 12           # transcript turns replayed into a fresh session after a reconnect
_BACKOFF_S = (0.5, 1, 2, 5, 10, 30)
_FATAL_BACKOFF_S = 120       # quota/auth errors will not clear in seconds; retry so credits added later recover
_FATAL_CODES = frozenset({"insufficient_quota", "credit_balance_exhausted", "invalid_api_key",
                          "model_not_found", "unsupported_country_region_territory"})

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

    def reset_item(self) -> None:
        with self._lock:
            self.played_bytes = 0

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
            first = self.played_bytes == 0
            self.played_bytes += len(chunk)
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
    first_delta: float = 0.0
    first_played: float = 0.0
    done: float = 0.0
    interrupted: bool = False
    user_text: str = ""
    assistant_text: str = ""
    tool: str = ""

    def ms(self, a: float, b: float) -> Optional[float]:
        return round((b - a) * 1000, 1) if a and b else None

    @property
    def silent(self) -> bool:
        return self.responded and not self.first_delta and not self.interrupted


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


def _turn_row(turn: _Turn, guild_id: int, model: str) -> dict[str, Any]:
    start = turn.mic_end or turn.speech_stopped
    return {"kind": turn.kind, "guild": guild_id, "turn": turn.id, "model": model,
            "total": turn.ms(start, turn.first_played), "vad": turn.ms(turn.mic_end, turn.speech_stopped),
            "first_audio": turn.ms(turn.speech_stopped, turn.first_delta),
            "playback": turn.ms(turn.first_delta, turn.first_played),
            "speech": turn.ms(turn.speech_started, turn.speech_stopped), "interrupted": turn.interrupted,
            "silent": turn.silent, "tool": turn.tool or None, "user": turn.user_text[:200],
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
        self._responding = False
        self._tool_tasks: set[asyncio.Task] = set()
        self.failures = 0
        self._fatal = ""            # last fatal API error code (switches to the long backoff)
        self._connected_at = 0.0
        self._user_speaking = False
        self._announcements: asyncio.Queue[str] = asyncio.Queue()
        self._announcer: Optional[asyncio.Task] = None
        # Local barge-in state (written on discord's receive thread, read on the loop).
        self._bi_min_s = float(cfg.get("barge_in_ms", 120)) / 1000
        self._bi_rms = float(cfg.get("barge_in_rms", 600))
        self._bi_confirm_s = float(cfg.get("barge_in_confirm_s", 0.9))
        self._bi_onset = 0.0        # first voiced frame of the current possible barge-in
        self._bi_voiced_s = 0.0
        self._bi_paused_at = 0.0    # when local barge-in paused playback (0 = not paused)
        self._last_voiced = 0.0     # last voiced mic frame (mic end for latency)
        self._last_fed = 0.0        # last real mic frame; Discord sends nothing while a speaker is quiet
        self._pump: Optional[asyncio.Task] = None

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
                headers = {"Authorization": f"Bearer {self._api_key}"}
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
            self.source.clear()
            if self._closed:
                return
            delay = _FATAL_BACKOFF_S if self._fatal else _BACKOFF_S[min(attempt, len(_BACKOFF_S) - 1)]
            self._fatal = ""
            await asyncio.sleep(delay)
            attempt += 1

    def _session_config(self) -> dict[str, Any]:
        vad = {"type": str(self.cfg.get("turn_detection") or "server_vad"), "create_response": True,
               "interrupt_response": True}
        if vad["type"] == "server_vad":
            vad.update(threshold=float(self.cfg.get("vad_threshold", 0.5)),
                       prefix_padding_ms=int(self.cfg.get("prefix_padding_ms", 300)),
                       silence_duration_ms=int(self.cfg.get("silence_duration_ms", 400)))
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
        kind = ev.get("type", "")
        handler = _HANDLERS.get(kind)
        if handler is not None:
            await handler(self, ev)
        elif kind == "error":
            err = ev.get("error") or {}
            if {err.get("code"), err.get("type")} & _FATAL_CODES:
                self._fatal = str(err.get("code") or err.get("type"))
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
        was_speaking = self.source.speaking
        heard_ms = self.source.clear()
        paused_at, onset = self._bi_paused_at, self._bi_onset
        self._bi_paused_at = self._bi_onset = 0.0
        if self._responding or was_speaking:
            self._log_row({"kind": "barge_in", "guild": self.guild_id, "confirmed": True, "local": bool(paused_at),
                           "stop_ms": round(((paused_at or now) - (onset or now)) * 1000, 1),
                           "server_ms": round((now - onset) * 1000, 1) if onset else None})
            # Barge-in: the server already cancels the response (interrupt_response); trim the
            # assistant item to what the user actually heard.
            if self._turn is not None:
                self._turn.interrupted = True
            if self._item_id:
                await self._send_quiet({"type": "conversation.item.truncate", "item_id": self._item_id,
                                        "content_index": 0, "audio_end_ms": heard_ms})
            logger.info("REALTIME_INTERRUPT guild=%s heard_ms=%d local=%s", self.guild_id, heard_ms, bool(paused_at))
        self._finish_turn()
        self._turn = _Turn(speech_started=now)

    async def _speech_stopped(self, ev: dict[str, Any]) -> None:
        self._user_speaking = False
        if self._turn is None:
            self._turn = _Turn()
        self._turn.speech_stopped = time.monotonic()
        self._turn.mic_end = self._last_voiced if 0 < time.monotonic() - self._last_voiced < 3 else 0.0

    async def _response_created(self, ev: dict[str, Any]) -> None:
        self._responding = True
        self.source.reset_item()
        if self._turn is None:  # injected notices start responses on their own
            self._turn = _Turn(kind="announce", speech_stopped=time.monotonic())
        self._turn.responded = True

    async def _audio_delta(self, ev: dict[str, Any]) -> None:
        if not self._responding:
            return  # a cancelled response's stragglers
        if self._turn is not None and not self._turn.first_delta:
            self._turn.first_delta = time.monotonic()
        self._item_id = ev.get("item_id") or self._item_id
        self.source.push(pcm24_mono_to_pcm48_stereo(base64.b64decode(ev.get("delta") or "")))

    def _on_first_played(self) -> None:
        loop = self._loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self._mark_played)

    def _mark_played(self) -> None:
        if self._turn is not None and not self._turn.first_played:
            self._turn.first_played = time.monotonic()

    async def _assistant_transcript(self, ev: dict[str, Any]) -> None:
        text = (ev.get("transcript") or "").strip()
        if text:
            self._history.append(("assistant", text))
            if self._turn is not None:
                self._turn.assistant_text = text

    async def _user_transcript(self, ev: dict[str, Any]) -> None:
        text = (ev.get("transcript") or "").strip()
        if text:
            self._history.append(("user", text))
            if self._turn is not None:
                self._turn.user_text = text
            logger.info("Realtime voice heard (guild=%s): %s", self.guild_id, text[:120])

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
        try:
            output = await self._run_tool(name, args)
        except Exception as exc:
            logger.warning("Realtime voice tool %s failed: %s", name, exc, exc_info=True)
            output = json.dumps({"error": f"{type(exc).__name__}: {exc}"[:300]})
        try:
            await self._send({"type": "conversation.item.create",
                              "item": {"type": "function_call_output", "call_id": call_id, "output": output}})
            deadline = time.monotonic() + 10
            while self._responding and time.monotonic() < deadline:  # one active response at a time
                await asyncio.sleep(0.05)
            await self._send({"type": "response.create"})
        except Exception as exc:
            logger.warning("Realtime voice: could not return the %s result: %s", name, exc)

    async def _response_done(self, ev: dict[str, Any]) -> None:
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
        self._finish_turn()

    def _finish_turn(self) -> None:
        turn, self._turn = self._turn, None
        if turn is None:
            return
        turn.done = time.monotonic()
        if not (turn.first_delta or turn.interrupted or turn.tool or turn.responded):
            return
        row = _turn_row(turn, self.guild_id, self.model)
        logger.log(logging.WARNING if turn.silent else logging.INFO,
                   "REALTIME_TURN guild=%s turn=%s kind=%s total=%sms first_audio=%sms interrupted=%s silent=%s "
                   "tool=%s user=%r", self.guild_id, turn.id, turn.kind, row["total"], row["first_audio"],
                   turn.interrupted, turn.silent, turn.tool or "-", turn.user_text[:80])
        self._log_row(row)

    # ── out-of-band ──

    async def announce(self, text: str) -> bool:
        """Queue a background result to be spoken as soon as the line is idle (Harsha not mid-
        sentence, no reply playing). False when the session is down (the caller falls back)."""
        if not self.healthy:
            return False
        self._announcements.put_nowait(text)
        return True

    def _idle(self) -> bool:
        return not (self._responding or self._user_speaking or self.source.speaking or self._bi_paused_at)

    async def _announce_loop(self) -> None:
        while not self._closed:
            text = await self._announcements.get()
            while not (self.healthy and self._idle()):
                await asyncio.sleep(0.1)
            await asyncio.sleep(0.3)  # a beat after the last word, so it never talks over a pause
            while not (self.healthy and self._idle()):
                await asyncio.sleep(0.1)
            try:
                await self._send({"type": "conversation.item.create", "item": {
                    "type": "message", "role": "system", "content": [{"type": "input_text", "text": text}]}})
                await self._send({"type": "response.create"})
                await asyncio.sleep(0.5)  # let response.created land before judging idle again
            except Exception as exc:  # health: allow BLE001 -- requeue on the reconnected socket
                logger.warning("Realtime voice: announce failed (%s); will retry", exc)
                self._responding = False
                self._announcements.put_nowait(text)
                await asyncio.sleep(1)


# GA event names first; the beta names are accepted so a model/endpoint on either surface works.
_HANDLERS: dict[str, Callable[[RealtimeVoiceSession, dict[str, Any]], Awaitable[None]]] = {
    "session.updated": RealtimeVoiceSession._session_updated,
    "input_audio_buffer.speech_started": RealtimeVoiceSession._speech_started,
    "input_audio_buffer.speech_stopped": RealtimeVoiceSession._speech_stopped,
    "response.created": RealtimeVoiceSession._response_created,
    "response.output_audio.delta": RealtimeVoiceSession._audio_delta,
    "response.audio.delta": RealtimeVoiceSession._audio_delta,
    "response.output_audio_transcript.done": RealtimeVoiceSession._assistant_transcript,
    "response.audio_transcript.done": RealtimeVoiceSession._assistant_transcript,
    "conversation.item.input_audio_transcription.completed": RealtimeVoiceSession._user_transcript,
    "response.function_call_arguments.done": RealtimeVoiceSession._function_call,
    "response.done": RealtimeVoiceSession._response_done,
}
