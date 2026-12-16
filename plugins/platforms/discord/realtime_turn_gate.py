"""End-of-turn gate for the realtime talker: smart-turn decides when he is done, not silence alone.

Server VAD ends a turn after a fixed silence, so a mid-sentence pause starts a reply that his next
words cut before he hears it (2026-12-14 call: 45 of 54 barge-ins). With the gate the server still
detects speech, commits audio and interrupts, but ``create_response`` is off: after ``first_s`` of
silence smart-turn (voice_smart_turn.py, local CPU, ~50 ms) judges the last 8 s, again every
``step_s``, and the session asks for the reply once P(complete) > ``threshold`` or at ``max_s``. When
the first verdict is unsure the reply is generated early and held (realtime_early_reply.py), at most
``max_early`` times per turn (0 = off), so the rest of the wait overlaps the model's own latency. Below
``early_from`` he is almost surely mid-sentence: four calls (204 turn ends) simulated with a 0.74 s
model put the p90 wait for audio at 1.94 s without early replies and 1.20 s with, discarding 74
replies (207 with no floor).

Replay of five real calls (109 min, 325 pauses, 226 turn ends), fixed 500 ms vs these defaults:
split sentences 187 -> 97, end-of-turn p50 0.50 -> 0.35 s, mean 0.50 -> 0.59 s, p90 0.50 -> 1.20 s.
``semantic_vad`` was no substitute: it never ended 14 of 28 turns with our 1.5 s silence pump."""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger("plugins.platforms.discord.adapter")

_WINDOW_BYTES = 8 * 48000 * 4  # smart-turn reads the last 8 s of 48 kHz stereo s16
_FRAME_GAP_S = 0.06            # Discord sends nothing while he is quiet; longer gaps become silence
TIMING = {"min_silence_s": 0.3, "step_s": 0.1, "max_silence_s": 1.2, "threshold": 0.7,
          "max_early": 3, "early_from": 0.02}


def _silence(seconds: float) -> bytes:
    return b"\x00" * min(_WINDOW_BYTES, int(max(0.0, seconds) * 48000) * 4)


class TurnGate:
    """Judges one pause at a time. ``feed`` runs on Discord's receive thread, the rest on the loop."""

    def __init__(self, probability: Callable[[bytes], float], timing: Optional[dict[str, Any]] = None) -> None:
        t = {**TIMING, **{k: v for k, v in (timing or {}).items() if k in TIMING}}
        self.first_s, self.step_s = float(t["min_silence_s"]), max(0.02, float(t["step_s"]))
        self.max_s, self.threshold = float(t["max_silence_s"]), float(t["threshold"])
        self.max_early, self.early_from = int(t["max_early"]), float(t["early_from"])
        self._probability = probability
        self._frames: deque[bytes] = deque()
        self._size = 0
        self._fed_at = 0.0
        self._lock = threading.Lock()
        self._task: Optional[asyncio.Task] = None

    def feed(self, pcm48: bytes) -> None:
        now = time.monotonic()
        with self._lock:
            gap = now - self._fed_at if self._fed_at else 0.0
            self._fed_at = now
            for chunk in (_silence(gap) if gap > _FRAME_GAP_S else b"", pcm48):
                if chunk:
                    self._frames.append(chunk)
                    self._size += len(chunk)
            while self._size - len(self._frames[0]) >= _WINDOW_BYTES:
                self._size -= len(self._frames.popleft())

    def _window(self) -> bytes:
        with self._lock:
            audio, quiet = b"".join(self._frames), time.monotonic() - self._fed_at
        return (audio + _silence(quiet))[-_WINDOW_BYTES:]

    def judge(self, silent_since: float, respond: Callable[[Optional[float]], Awaitable[None]],
              early: Optional[Callable[[], None]] = None) -> None:
        """He went quiet at ``silent_since`` (monotonic): call ``respond(p)`` once when the turn is over,
        and ``early()`` once before that if the first verdict is unsure."""
        self.cancel()
        self._task = asyncio.ensure_future(self._judge(silent_since, respond, early))

    def cancel(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()

    async def _judge(self, silent_since: float, respond: Callable[[Optional[float]], Awaitable[None]],
                     early: Optional[Callable[[], None]]) -> None:
        deadline, p = silent_since + self.max_s, None
        while time.monotonic() < deadline:
            asked = time.monotonic()
            try:
                p = await asyncio.to_thread(self._probability, self._window())
            except Exception:  # health: allow BLE001 -- a broken model must not leave him unanswered
                logger.warning("Realtime voice: smart-turn failed; ending the turn on silence", exc_info=True)
                break
            if p > self.threshold:
                break
            if early is not None and p >= self.early_from:
                early()
            early = None
            await asyncio.sleep(max(0.0, min(asked + self.step_s, deadline) - time.monotonic()))
        self._task = None  # past the point of no return: a late cancel() must not stop the send
        await respond(p)


def build_turn_gate(voice_cfg: dict[str, Any], realtime_cfg: dict[str, Any]) -> Optional[TurnGate]:
    """A gate when ``voice.smart_turn`` is enabled and its model loads, else None (server VAD alone).
    ``voice.realtime.smart_turn: false`` turns it off; a dict there overrides :data:`TIMING`. An
    explicit ``turn_detection`` other than ``server_vad`` keeps that server mode."""
    override = realtime_cfg.get("smart_turn")
    if override is False or str(realtime_cfg.get("turn_detection") or "server_vad") != "server_vad":
        return None
    from .voice_smart_turn import load_smart_turn
    model = load_smart_turn(voice_cfg.get("smart_turn") or {})
    if model is None:
        return None
    return TurnGate(model.probability_pcm48, override if isinstance(override, dict) else None)
