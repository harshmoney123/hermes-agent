"""A live voice call's timing rows (``GrokVoiceSession(on_timing=...)``) appended to
``<HERMES_HOME>/logs/voice-latency.jsonl``, one JSON object per line.

The path is resolved when the call starts, on the event loop in the adapter's profile scope; the
rows arrive later on the session's threads, where an unbound ``get_hermes_home()`` would read the
launch profile's home.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hermes_constants import get_hermes_home
from speech.voice import gemini_realtime, openai_realtime


def _model(voice: dict[str, Any]) -> str:
    if openai_realtime.enabled(voice) and gemini_realtime.selected(voice):
        return gemini_realtime.model(voice)
    section = voice.get("realtime") if openai_realtime.enabled(voice) else voice.get("grok_live")
    model = section.get("model") if isinstance(section, dict) else None
    return str(model or (openai_realtime.DEFAULT_MODEL if openai_realtime.enabled(voice) else "grok"))


class VoiceLatencyLog:
    """One call's sink for timing rows; ``write`` is safe from any thread."""

    _lock = threading.Lock()  # one file, shared by every call in the process

    def __init__(self, path: Path, stamp: dict[str, Any]):
        self._path = path
        self._stamp = stamp

    @classmethod
    def for_call(cls, guild_id: int, voice: dict[str, Any]) -> VoiceLatencyLog:
        return cls(get_hermes_home() / "logs" / "voice-latency.jsonl",
                   {"src": "live", "guild": guild_id, "model": _model(voice)})

    def write(self, row: dict[str, Any]) -> None:
        line = json.dumps({"at": datetime.now(UTC).isoformat(timespec="milliseconds"),
                           **self._stamp, **row})
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
