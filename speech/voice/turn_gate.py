"""End of turn for an OpenAI Realtime call: smart-turn decides when the user is done, not silence alone.

Server VAD ends a turn at a fixed pause, so a pause mid-instruction starts a reply that the user's
next words cancel before any of it plays. The 2026-12-25 Azure call cancelled 10 replies in a row
over 52 s of one long request, and the user heard no reply until the hand-off. With a gate the server
still detects speech, commits the audio and interrupts, but ``create_response`` is off. From
``min_silence_s`` after the end of speech, pipecat's smart-turn v3.2 (BSD-2, about 8 MB ONNX, local
CPU; 120-180 ms a verdict on 2 threads of the WSL box) reads the last 8 s and returns P(turn complete), again every ``step_s``. The session
asks for the answer once P > ``threshold``, or at ``max_silence_s``, or at once if the model fails.
If the user speaks again first, no reply was ever requested.

Replay of five real calls on the earlier talker (109 min, 325 pauses, 226 turn ends), a fixed 500 ms
pause against these defaults: split sentences 187 -> 97; end-of-turn p50 0.50 -> 0.35 s, p90 0.50 ->
1.20 s. ``semantic_vad`` is no substitute: it never ended 14 of 28 turns.

``voice.smart_turn`` turns the gate on and names the model; the timing above is the realtime call's
own (the classic pipeline's ``voice.smart_turn`` timing is not reused), overridable by a dict at
``voice.realtime.smart_turn``.

Features are Whisper's 80-bin log-mel from faster-whisper's numpy extractor, so the gate needs no
``transformers``. Model: https://huggingface.co/pipecat-ai/smart-turn-v3 (``smart-turn-v3.2-cpu.onnx``).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Optional

from agent.memory_provider import spawn_context_thread
from utils.env import is_truthy_value

logger = logging.getLogger(__name__)

MODEL_FILE = "smart-turn-v3.2-cpu.onnx"
_RATE = 16_000
_WINDOW_S = 8
_WINDOW_BYTES = _WINDOW_S * _RATE * 2  # the session's microphone frames: 16 kHz mono int16


@dataclass(frozen=True)
class GateTiming:
    min_silence_s: float = 0.3
    max_silence_s: float = 1.2
    step_s: float = 0.1
    threshold: float = 0.7

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> GateTiming:
        base = cls()
        values = {name: float(cfg[name]) for name in ("min_silence_s", "max_silence_s", "step_s", "threshold")
                  if isinstance(cfg.get(name), (int, float)) and not isinstance(cfg.get(name), bool)}
        timing = cls(**{**base.__dict__, **values})
        return cls(timing.min_silence_s, max(timing.min_silence_s, timing.max_silence_s),
                   max(0.02, timing.step_s), timing.threshold)


class SmartTurnModel:
    """P(turn complete) for the last 8 s of 16 kHz mono int16 audio."""

    def __init__(self, model_path: str, *, threads: int = 2):
        import onnxruntime as ort
        from faster_whisper.feature_extractor import FeatureExtractor

        opts = ort.SessionOptions()
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = max(1, int(threads))
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self._features = FeatureExtractor(feature_size=80, sampling_rate=_RATE, chunk_length=_WINDOW_S)
        self._lock = threading.Lock()  # the extractor keeps per-call state

    def __call__(self, pcm16: bytes) -> float:
        import numpy as np

        n = _WINDOW_S * _RATE
        audio = np.frombuffer(pcm16[len(pcm16) % 2:], dtype="<i2").astype(np.float32) / 32768.0
        audio = audio[-n:] if len(audio) > n else np.pad(audio, (n - len(audio), 0))
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)  # WhisperFeatureExtractor do_normalize
        with self._lock:
            mel = self._features(audio, padding=0)[:, : n // 160].astype(np.float32)
            out = self._session.run(None, {"input_features": mel[None]})
        return float(np.asarray(out[0]).reshape(-1)[0])


class TurnGate:
    """Judges one pause at a time. ``feed`` runs on the microphone pump, ``judge`` and ``cancel`` on
    the socket thread; each verdict runs on its own short-lived thread."""

    def __init__(self, probability: Callable[[bytes], float], timing: GateTiming = GateTiming()):
        self.timing = timing
        self._probability = probability
        self._frames: deque[bytes] = deque()
        self._size = 0
        self._lock = threading.Lock()
        self._generation = 0

    def feed(self, frame: bytes) -> None:
        """A frame the server received (keep-alive silence included), so the window is what it heard."""
        with self._lock:
            self._frames.append(frame)
            self._size += len(frame)
            while self._frames and self._size - len(self._frames[0]) >= _WINDOW_BYTES:
                self._size -= len(self._frames.popleft())

    def _window(self) -> bytes:
        with self._lock:
            return b"".join(self._frames)[-_WINDOW_BYTES:]

    def judge(self, speech_end: float, respond: Callable[[Optional[float], float], None]) -> None:
        """The user stopped talking at ``speech_end`` (monotonic). Calls ``respond(p, waited_s)`` once
        when the turn is over, unless :meth:`cancel` runs first. ``p`` is None when the model failed."""
        with self._lock:
            self._generation += 1
            generation = self._generation
        spawn_context_thread(self._run, name="smart-turn", args=(generation, speech_end, respond)).start()

    def cancel(self) -> None:
        with self._lock:
            self._generation += 1

    def _current(self, generation: int) -> bool:
        with self._lock:
            return generation == self._generation

    def _run(self, generation: int, speech_end: float, respond: Callable[[Optional[float], float], None]) -> None:
        t = self.timing
        deadline = speech_end + t.max_silence_s
        time.sleep(max(0.0, speech_end + t.min_silence_s - time.monotonic()))
        p: Optional[float] = None
        while self._current(generation):
            asked = time.monotonic()
            try:
                p = self._probability(self._window())
            except Exception:  # health: allow BLE001 -- a broken model must not leave the user unanswered
                logger.warning("smart-turn failed; answering on silence", exc_info=True)
                p = None
                break
            if p > t.threshold or time.monotonic() >= deadline:
                break
            time.sleep(max(0.0, min(asked + t.step_s, deadline) - time.monotonic()))
        if self._current(generation):
            respond(p, time.monotonic() - speech_end)


def _model_path(cfg: dict[str, Any]) -> str:
    configured = str(cfg.get("model_path") or "").strip()
    if configured:
        return os.path.expanduser(configured)
    from hermes_constants import get_hermes_home

    return os.path.join(str(get_hermes_home()), "models", "smart-turn", MODEL_FILE)


_models: dict[tuple[str, int], SmartTurnModel] = {}
_models_lock = threading.Lock()


def _load_model(path: str, threads: int) -> Optional[SmartTurnModel]:
    """One model per file for the process: each call's gate shares it (a verdict holds its lock)."""
    with _models_lock:
        if (path, threads) not in _models:
            try:
                _models[(path, threads)] = SmartTurnModel(path, threads=threads)
            except Exception:  # health: allow BLE001 -- missing onnxruntime/faster-whisper or a bad file: answer on silence
                logger.warning("smart-turn failed to load; turns end on silence", exc_info=True)
                return None
        return _models[(path, threads)]


def load_turn_gate(voice: dict[str, Any]) -> Optional[TurnGate]:
    """The gate when ``voice.smart_turn.enabled``, or None: disabled, ``voice.realtime.smart_turn:
    false``, the model file missing or failing to load. Without a gate the server ends turns on
    silence. Timing: :class:`GateTiming`, with a ``voice.realtime.smart_turn`` dict over it."""
    raw_cfg, raw_realtime = voice.get("smart_turn"), voice.get("realtime")
    cfg: dict[str, Any] = raw_cfg if isinstance(raw_cfg, dict) else {}
    realtime: dict[str, Any] = raw_realtime if isinstance(raw_realtime, dict) else {}
    if not is_truthy_value(cfg.get("enabled"), default=False) or realtime.get("smart_turn") is False:
        return None
    path = _model_path(cfg)
    if not os.path.isfile(path):
        logger.warning("voice.smart_turn is enabled but %s is missing; turns end on silence", path)
        return None
    model = _load_model(path, int(cfg.get("threads") or 2))
    if model is None:
        return None
    override = realtime.get("smart_turn")
    return TurnGate(model, GateTiming.from_config(override if isinstance(override, dict) else {}))


__all__ = ["MODEL_FILE", "GateTiming", "SmartTurnModel", "TurnGate", "load_turn_gate"]
