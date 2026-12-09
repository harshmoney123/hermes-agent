"""Discord voice-call latency knobs (``voice:`` in config.yaml) and the per-turn latency record.

One :class:`VoiceTurnTimer` per guild follows a spoken turn from end-of-speech to the first audible
reply frame and, once playback starts, appends one JSONL row to ``<HERMES_HOME>/logs/voice-latency.jsonl``
(stage durations in ms) plus a ``VOICE_LATENCY`` log line."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Optional

logger = logging.getLogger(__name__)

_DEFAULTS: dict[str, Any] = {
    "silence_threshold_s": 0.6,     # silence that ends an utterance (was a hard-coded 1.5s)
    "poll_interval_s": 0.05,        # end-of-utterance poll cadence (was 0.2s: up to 200ms dead time)
    "preload": True,                # warm STT/TTS models + ack clips when the bot joins a call
    "stream_playback": True,        # play sentence 1 while later sentences synthesize (needs a streaming TTS provider)
    "latency_log": True,            # one JSONL row per turn in <HERMES_HOME>/logs/voice-latency.jsonl
    "turn_log": True,               # transcript/reply/route row per turn in <HERMES_HOME>/logs/voice-turns.jsonl
    "record": {                     # record STT-line calls to <HERMES_HOME>/voice-recordings (voice_call_recording.py)
        "enabled": True,
        "retention_days": 14,       # older recordings are deleted when a new call starts
    },
    "smart_turn": {
        "enabled": False,           # pipecat smart-turn v3 end-of-turn model (ONNX, CPU ~30-50ms)
        "model_path": "",           # "" = <HERMES_HOME>/models/smart-turn/smart-turn-v3.2-cpu.onnx
        "min_silence_s": 0.3,       # ask the model after this much silence
        "max_silence_s": 1.5,       # "still talking" verdicts end anyway after this much silence
        "threshold": 0.5,           # P(turn complete) above which the turn ends early
        "threads": 2,
        "schedule": {               # z0live probe/step/max endpointer; off = the single verdict above
            "enabled": False,       # ships as a voice-eval `trial` (endpoint is a live-only knob)
            "probe_ms": 200,        # first verdict after this much silence
            "step_ms": 100,         # re-ask the model every step while it says "still talking"
            "max_ms": 1200,         # silence always ends the turn here
            "threshold": 0.5,
        },
    },
    "interrupt": {                  # barge-in: user speech during a reply stops playback (VAD, pre-STT)
        "enabled": True,
        "min_speech_ms": 200,       # voiced audio needed over the reply before it counts (cough filter)
        "rms_threshold": 500,       # int16 frame RMS that counts as voiced
        "resume_unheard": True,     # re-offer a cut reply's unplayed sentences after noise / "go on"
    },
    "instant_ack": {
        "enabled": False,           # speak a pre-synthesized ack when the reply is slow to start
        "delay_ms": 700,            # ... i.e. no reply text/audio this long after the transcript
    },
    "fast_dispatch": {              # regex fast path, no LLM (voice_fast_dispatch.py)
        "enabled": False,
        "cache_path": "",           # "" = <HERMES_HOME>/cache/voice-status.json (voice_status_prefetch.py)
        "max_stale_s": 300,         # older snapshots are answered with "As of N minutes ago"
        "claude_bin": "claude",     # background work runner
        "model": "claude-opus-5-5",
        "workdir": "~",
        "jobs": {                   # parallel worker group for "check on X" (pipecat_dispatcher.py)
            "enabled": False,
            "provider": "anthropic",
            "model": "claude-haiku-4-5",
            "worker_timeout_s": 8,  # a slower worker is dropped from the group
            "total_timeout_s": 20,
            "board_url": "http://127.0.0.1:4747",
            "backlog_path": "",     # "" = <HERMES_HOME>/scripts/ceo_backlog.json
        },
    },
    "jarvis": {                     # fast front layer that answers or hands off to Yugo (jarvis.py)
        "enabled": False,
        "provider": "anthropic",
        "model": "claude-haiku-4-5",
        "timeout_s": 3,             # slower than this -> the utterance goes to Yugo
        "max_tokens": 160,
        "history_turns": 6,         # Jarvis's own short-term memory per guild
        "hermes_bin": "hermes",     # Yugo runs as `hermes chat -Q --yolo --query-file <brief>`
        "yugo_model": "",           # "" = Yugo's configured default model
        "workdir": "~",
        "watch_interval_s": 5,
    },
}


def _merge(defaults: dict[str, Any], raw: Any) -> dict[str, Any]:
    out = dict(defaults)
    if not isinstance(raw, dict):
        return out
    for key, value in raw.items():
        if key not in defaults or value is None:
            continue
        out[key] = _merge(defaults[key], value) if isinstance(defaults[key], dict) else value
    return out


def read_voice_latency_config() -> dict[str, Any]:
    """The ``voice:`` section merged over safe defaults (unknown keys ignored, bad YAML -> defaults)."""
    try:
        from hermes_cli.config import read_raw_config
        raw = (read_raw_config() or {}).get("voice")
    except Exception:
        logger.debug("Could not read voice config; using defaults", exc_info=True)
        raw = None
    cfg = _merge(_DEFAULTS, raw)
    for key, floor in (("silence_threshold_s", 0.1), ("poll_interval_s", 0.01)):
        try:
            cfg[key] = max(floor, float(cfg[key]))
        except (TypeError, ValueError):
            cfg[key] = _DEFAULTS[key]
    return cfg


def latency_log_path() -> str:
    from hermes_constants import get_hermes_home
    return os.path.join(str(get_hermes_home()), "logs", "voice-latency.jsonl")


@dataclass
class VoiceTurnTimer:
    """Monotonic stage stamps for one spoken turn. ``speech_end`` is when the user stopped talking,
    i.e. the utterance emission minus the silence the endpointer waited."""

    guild_id: int
    user_id: int
    audio_s: float
    endpoint_ms: float
    utterance_at: float
    stt_done_at: float
    marks: dict[str, float] = field(default_factory=dict)
    mode: str = ""
    ack_at: Optional[float] = None
    emitted: bool = False
    # Conversation sensor (voice_turn_log.py): one voice-turns.jsonl row per turn.
    transcript: str = ""
    reply: str = ""
    route: str = ""
    intent: str = ""
    handoff_id: str = ""
    barge_in: bool = False
    correction: Optional[str] = None
    recording: str = ""             # call recording stem + utterance span in it (voice_call_recording.py)
    rec_span: Optional[list[float]] = None
    opened_wall: float = field(default_factory=time.time)
    logged: bool = False

    @property
    def speech_end(self) -> float:
        return self.utterance_at - self.endpoint_ms / 1000.0

    def mark(self, name: str, at: Optional[float] = None) -> None:
        """First stamp wins: later sentences / retries never move a stage."""
        self.marks.setdefault(name, time.monotonic() if at is None else at)

    def has(self, name: str) -> bool:
        return name in self.marks

    def record(self) -> dict[str, Any]:
        def ms(a: Optional[float], b: Optional[float]) -> Optional[int]:
            return None if a is None or b is None else round((b - a) * 1000)
        text = self.marks.get("llm_first_text")
        audio = self.marks.get("tts_first_audio")
        play = self.marks.get("playback_start")
        return {
            "at": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "src": "live", "guild": self.guild_id, "user": self.user_id, "mode": self.mode or None,
            "audio_s": round(self.audio_s, 2), "endpoint": round(self.endpoint_ms),
            "stt": ms(self.utterance_at, self.stt_done_at),
            "llm_first_text": ms(self.stt_done_at, text),
            "tts_first_audio": ms(text, audio),
            "playback_start": ms(audio, play),
            "total": ms(self.speech_end, play),
            "ack": ms(self.speech_end, self.ack_at),
        }


def emit_turn_record(turn: VoiceTurnTimer, *, log_to_file: bool) -> Optional[dict[str, Any]]:
    """Emit *turn* once (log line + optional JSONL row). Never raises."""
    if turn.emitted:
        return None
    turn.emitted = True
    row = turn.record()
    logger.info("VOICE_LATENCY %s", json.dumps(row, separators=(",", ":")))
    if log_to_file:
        try:
            path = latency_log_path()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        except OSError as exc:
            logger.debug("voice latency log write failed: %s", exc)
    return row
