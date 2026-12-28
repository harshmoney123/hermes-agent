"""End of turn for a live voice call: smart-turn decides when the user is done, not silence alone.

Server VAD ends a turn at a fixed pause, so a pause mid-instruction starts a reply that the user's
next words cancel before any of it plays. The 2026-12-25 Azure call cancelled 10 replies in a row
over 52 s of one long request, and the user heard no reply until the hand-off. With a gate the server
still detects speech, commits the audio and interrupts, but ``create_response`` is off. From
``min_silence_s`` after the end of speech, pipecat's smart-turn v3.2 (BSD-2, about 8 MB ONNX, local
CPU; 120-180 ms a verdict on 2 threads of the WSL box) reads the 8 s up to ``tail_s`` past the end of
speech and returns P(turn complete), once. The session asks for the answer at once when
P > ``threshold`` (or the model fails), else at ``max_silence_s``, or up to 0.5 s later when voice
has already been sent since the pause and the server has yet to report that he went on.

The window ends at the speech, not at the newest audio, because the model reads a long silence as
the end of a turn: a sentence cut mid-phrase ("...what the capital of") scores 0.01-0.33 with up to
0.2 s of silence after it, but 0.97+ with 0.5 s or more, about when a server's ``speech_stopped``
arrives. The whole question scores 0.91-0.94 at every tail (real model, 2026-12-27). Pipecat makes
the same cut: its VAD stops 0.2 s after speech and the turn analyzer judges that buffer once. The end
of speech is the last voiced frame at or before the end the server reports: Azure's lands 160-210 ms
late even with its silence subtracted, and judged from there the same fragment scored 0.70-0.85 and
got an answer (live, 2026-12-28); from the last voiced frame it scores 0.02. Discord sends nothing
in a pause and the session's keep-alive silence starts about 0.2 s in, so on a call the window holds
little or none of that tail.
If the user speaks again first, no reply was ever requested. On Gemini Live, which answers every
pause by itself, ``speech.voice.gemini_realtime`` holds that reply unheard until the verdict asks for it.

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
_VOICED_RMS = 300  # a frame above this level is speech (the Gemini socket's end-of-speech level)
# At the longest wait, voice already sent since the pause means he went on and the server has not
# said so yet (Gemini's ACTIVITY_START lags the onset 0.16-0.3 s): wait this much longer for it.
_ONSET_GRACE_S = 0.5
# A server's end of speech lands after the last word (Azure gpt-realtime: 160-210 ms, its silence
# already subtracted): the gate looks this far back from it for the last voiced frame. A frame
# further back is a quiet tail below _VOICED_RMS, not the end, so the server's end stands.
_END_LOOKBACK_S = 0.4


def _voiced(frame: bytes) -> bool:
    import numpy as np

    samples = np.frombuffer(frame[: len(frame) - len(frame) % 2], dtype="<i2").astype(np.float32)
    return bool(samples.size) and float(np.sqrt(np.mean(samples * samples))) > _VOICED_RMS


@dataclass(frozen=True)
class GateTiming:
    min_silence_s: float = 0.3
    max_silence_s: float = 1.2
    tail_s: float = 0.2  # silence after the speech the model hears (pipecat's VAD stop_secs)
    threshold: float = 0.7

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> GateTiming:
        base = cls()
        values = {name: float(cfg[name]) for name in ("min_silence_s", "max_silence_s", "tail_s", "threshold")
                  if isinstance(cfg.get(name), (int, float)) and not isinstance(cfg.get(name), bool)}
        timing = cls(**{**base.__dict__, **values})
        tail = max(0.0, timing.tail_s)
        floor = max(timing.min_silence_s, tail)  # the window is whole before the verdict
        return cls(floor, max(floor, timing.max_silence_s), tail, timing.threshold)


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
        self._frames: deque[tuple[float, bytes]] = deque()  # (monotonic time sent, frame)
        self._size = 0
        self._lock = threading.Lock()
        self._generation = 0

    def feed(self, frame: bytes) -> None:
        """A frame the server received (keep-alive silence included), so the window is what it heard."""
        with self._lock:
            self._frames.append((time.monotonic(), frame))
            self._size += len(frame)
            while self._frames and self._size - len(self._frames[0][1]) >= 2 * _WINDOW_BYTES:
                self._size -= len(self._frames.popleft()[1])

    def _resumed(self, since: float) -> bool:
        """Voice was sent after ``since`` (monotonic)."""
        with self._lock:
            frames = [frame for sent, frame in self._frames if sent > since]
        return any(map(_voiced, frames))

    def _voice_end(self, reported: float) -> float:
        """When the last voiced frame before ``reported`` (monotonic) was sent, or ``reported``."""
        with self._lock:
            frames = [(sent, frame) for sent, frame in self._frames if reported - _END_LOOKBACK_S <= sent <= reported]
        return next((sent for sent, frame in reversed(frames) if _voiced(frame)), reported)

    def _window(self, until: float) -> bytes:
        """The last 8 s of audio sent by ``until`` (monotonic)."""
        with self._lock:
            return b"".join(frame for sent, frame in self._frames if sent <= until)[-_WINDOW_BYTES:]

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
        speech_end = self._voice_end(speech_end)
        time.sleep(max(0.0, speech_end + t.min_silence_s - time.monotonic()))
        if not self._current(generation):
            return
        try:
            p: Optional[float] = self._probability(self._window(speech_end + t.tail_s))
        except Exception:  # health: allow BLE001 -- a broken model must not leave the user unanswered
            logger.warning("smart-turn failed; answering on silence", exc_info=True)
            p = None
        if p is not None and p <= t.threshold:  # unfinished: answer only if he stays quiet
            deadline = speech_end + t.max_silence_s
            while self._current(generation) and (
                    time.monotonic() < deadline
                    or (time.monotonic() < deadline + _ONSET_GRACE_S and self._resumed(speech_end + t.tail_s))):
                time.sleep(0.05)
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
