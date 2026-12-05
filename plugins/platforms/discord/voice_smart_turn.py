"""End-of-turn detection with pipecat's smart-turn v3 (BSD-2, ~8 MB ONNX, CPU ~30-50 ms).

Silence alone cannot tell "I'm done." from "so I was thinking that maybe..." — the model reads the
prosody of the last <=8 s and returns P(turn complete), which lets the endpointer answer after a
short pause while still waiting out a mid-sentence one. Features are Whisper's 80-bin log-mel
(faster-whisper's numpy extractor, so no ``transformers`` dependency); onnxruntime runs the model.
Model: https://huggingface.co/pipecat-ai/smart-turn-v3 (``smart-turn-v3.2-cpu.onnx``)."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_MODEL_FILE = "smart-turn-v3.2-cpu.onnx"
_WINDOW_S = 8
_RATE = 16000
_BYTES_PER_S_48K_STEREO = 48000 * 2 * 2

_cache: dict[tuple[str, int], SmartTurnModel] = {}
_cache_lock = threading.Lock()


def pcm48_stereo_to_16k_mono(pcm: bytes):
    """Discord-native 48 kHz / stereo / s16le -> float32 mono @16 kHz in [-1, 1] (3-tap box filter
    before decimation; plenty for an 8 kHz-band mel front end)."""
    import numpy as np
    usable = len(pcm) - len(pcm) % 12  # whole stereo frames, multiple of the 3x decimation
    stereo = np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32).reshape(-1, 2)
    mono = stereo.mean(axis=1) / 32768.0
    return mono.reshape(-1, 3).mean(axis=1)


class SmartTurnModel:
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
        self._lock = threading.Lock()  # the extractor mutates per-call state

    def probability(self, audio16k) -> float:
        """P(turn complete) for float32 mono 16 kHz audio (last 8 s, left zero-padded)."""
        import numpy as np
        n = _WINDOW_S * _RATE
        audio = np.asarray(audio16k, dtype=np.float32)
        audio = audio[-n:] if len(audio) > n else np.pad(audio, (n - len(audio), 0))
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)  # WhisperFeatureExtractor do_normalize
        with self._lock:
            mel = self._features(audio, padding=0)[:, : n // 160].astype(np.float32)
            out = self._session.run(None, {"input_features": mel[None]})
        return float(np.asarray(out[0]).reshape(-1)[0])

    def probability_pcm48(self, pcm: bytes) -> float:
        tail = pcm[-(_WINDOW_S * _BYTES_PER_S_48K_STEREO):]
        return self.probability(pcm48_stereo_to_16k_mono(tail))


def endpoint_schedule(cfg: dict[str, Any]) -> dict[str, float]:
    """Receiver timing for ``voice.smart_turn``. Default: one verdict at ``min_silence_s``, silence
    ends the turn at ``max_silence_s``. With ``schedule.enabled`` (z0live's Endpointer): ask at
    ``probe_ms``, again every ``step_ms``, commit on P > ``threshold``, always commit at ``max_ms``."""
    sched = cfg.get("schedule") or {}
    if sched.get("enabled"):
        return {"first_s": float(sched.get("probe_ms", 200)) / 1000, "step_s": float(sched.get("step_ms", 100)) / 1000,
                "max_s": float(sched.get("max_ms", 1200)) / 1000, "threshold": float(sched.get("threshold", 0.5))}
    return {"first_s": float(cfg.get("min_silence_s", 0.3)), "step_s": 0.0,
            "max_s": float(cfg.get("max_silence_s", 1.5)), "threshold": float(cfg.get("threshold", 0.5))}


def default_model_path() -> str:
    from hermes_constants import get_hermes_home
    return os.path.join(str(get_hermes_home()), "models", "smart-turn", DEFAULT_MODEL_FILE)


def load_smart_turn(cfg: dict[str, Any]) -> Optional[SmartTurnModel]:
    """Shared model for ``voice.smart_turn`` or None (disabled / missing file / deps) — the caller
    then ends turns on silence alone, exactly as before."""
    if not cfg.get("enabled"):
        return None
    path = os.path.expanduser(str(cfg.get("model_path") or "") or default_model_path())
    threads = int(cfg.get("threads", 2) or 2)
    with _cache_lock:
        if (path, threads) in _cache:
            return _cache[(path, threads)]
        if not os.path.isfile(path):
            logger.warning("voice.smart_turn enabled but %s is missing; using silence-only endpointing", path)
            return None
        try:
            model = SmartTurnModel(path, threads=threads)
        except Exception:
            logger.warning("smart-turn model failed to load; using silence-only endpointing", exc_info=True)
            return None
        _cache[(path, threads)] = model
        logger.info("smart-turn end-of-turn model loaded: %s", path)
        return model
