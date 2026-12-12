"""Growable speech stream for Discord voice: PCM is appended sentence by sentence while TTS is
still synthesizing, and discord.py's sender thread drains 20 ms frames from it concurrently.

:class:`StreamingSpeech` is the thread-safe buffer (any int16 mono/stereo rate in, Discord-native
48 kHz stereo out). It plays either standalone (:class:`StreamingSpeechSource`, a
``discord.AudioSource``) or layered into the voice mixer (:class:`StreamingMixerChild`, the
``MixerChild`` read interface)."""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

import discord

try:
    from .voice_mixer import FRAME_SIZE, SAMPLE_RATE, SILENCE_FRAME, _require_numpy
except ImportError:
    from voice_mixer import FRAME_SIZE, SAMPLE_RATE, SILENCE_FRAME, _require_numpy

_COMPACT_AT = 1 << 20  # drop consumed bytes once this many have been played

logger = logging.getLogger(__name__)


class LinearResampler:
    """Stateful linear-interpolation resampler for a stream fed in arbitrary chunks: the last input
    sample and the fractional read position carry across calls, so chunk seams are click-free."""

    def __init__(self, src_rate: int, dst_rate: int = SAMPLE_RATE):
        self.step = float(src_rate) / float(dst_rate)
        self._pos = 0.0
        self._prev = None

    def process(self, samples):
        np = _require_numpy()
        x = np.asarray(samples, dtype=np.float32)
        if self.step == 1.0 or not len(x):
            return x
        # Index 0 of ``buf`` is the previous chunk's last sample; ``_pos`` is in ``buf`` coordinates.
        buf = x if self._prev is None else np.concatenate(([self._prev], x))
        last = len(buf) - 1
        if self._pos > last:
            out = np.zeros(0, dtype=np.float32)
            self._pos -= last
        else:
            count = int(np.floor((last - self._pos) / self.step)) + 1
            positions = self._pos + self.step * np.arange(count)
            out = np.interp(positions, np.arange(len(buf)), buf).astype(np.float32)
            self._pos = positions[-1] + self.step - last
        self._prev = buf[-1]
        return out


def to_discord_pcm(chunk: bytes, channels: int, resampler: LinearResampler) -> bytes:
    """int16 LE PCM (mono/stereo, any rate) -> 48 kHz stereo int16 LE."""
    np = _require_numpy()
    usable = len(chunk) - len(chunk) % (2 * channels)
    samples = np.frombuffer(chunk[:usable], dtype="<i2").astype(np.float32)
    mono = samples.reshape(-1, channels).mean(axis=1) if channels > 1 else samples
    out = resampler.process(mono)
    stereo = np.repeat(np.clip(out, -32768, 32767).astype("<i2")[:, None], 2, axis=1)
    return stereo.tobytes()


class StreamingSpeech:
    """Thread-safe 48 kHz/stereo/s16 frame queue. ``read_frame`` returns a frame, ``SILENCE_FRAME``
    while waiting on the next sentence (underrun), or ``None`` once finished-and-drained or aborted."""

    def __init__(self, src_rate: int, src_channels: int = 1, *,
                 on_first_frame: Optional[Callable[[float], None]] = None):
        self._lock = threading.Lock()
        self._buf = bytearray()
        self._pos = 0
        self._finished = self._aborted = False
        self._channels = max(1, int(src_channels))
        self._resampler = LinearResampler(int(src_rate))
        self._on_first_frame = on_first_frame
        self.first_frame_at: Optional[float] = None
        self.drained = threading.Event()

    def prepend_silence(self, nbytes: int) -> None:
        """Lead-in so the voice socket's warm-up does not clip the first word."""
        with self._lock:
            self._buf += b"\x00" * (nbytes - nbytes % 4)

    def write(self, chunk: bytes) -> None:
        if not chunk:
            return
        pcm = to_discord_pcm(chunk, self._channels, self._resampler)
        with self._lock:
            if not (self._finished or self._aborted):
                self._buf += pcm

    def finish(self) -> None:
        with self._lock:
            self._finished = True

    def abort(self) -> None:
        with self._lock:
            self._aborted = True
        self.drained.set()

    @property
    def aborted(self) -> bool:
        return self._aborted

    def read_frame(self) -> Optional[bytes]:
        first = False
        with self._lock:
            if self._aborted:
                self.drained.set()
                return None
            available = len(self._buf) - self._pos
            if available >= FRAME_SIZE or (available > 0 and self._finished):
                frame = bytes(self._buf[self._pos:self._pos + FRAME_SIZE])
                self._pos += len(frame)
                if self._pos >= _COMPACT_AT:
                    del self._buf[:self._pos]
                    self._pos = 0
                frame += b"\x00" * (FRAME_SIZE - len(frame))
                if self.first_frame_at is None and any(frame):
                    self.first_frame_at = time.monotonic()
                    first = True
            elif self._finished:
                self.drained.set()
                return None
            else:
                frame = SILENCE_FRAME
        if first and self._on_first_frame is not None:
            try:
                self._on_first_frame(self.first_frame_at)
            except Exception:  # discord.py's sender thread: a timing hook must never stop the audio
                logger.debug("first-frame hook failed", exc_info=True)
        return frame


class StreamingSpeechSource(discord.AudioSource):
    """Standalone player for a :class:`StreamingSpeech` (no mixer): ``b""`` ends playback."""

    def __init__(self, speech: StreamingSpeech):
        self.speech = speech

    def is_opus(self) -> bool:  # pragma: no cover - trivial
        return False

    def read(self) -> bytes:
        return self.speech.read_frame() or b""

    def cleanup(self) -> None:
        self.speech.drained.set()


class StreamingMixerChild:
    """:class:`StreamingSpeech` behind the ``MixerChild.read_frame`` contract (float32 frame or None)."""

    def __init__(self, speech: StreamingSpeech, *, gain: float = 1.0):
        self.speech, self.gain = speech, float(gain)

    def read_frame(self):
        frame = self.speech.read_frame()
        if frame is None:
            return None
        np = _require_numpy()
        samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
        return samples * self.gain if self.gain != 1.0 else samples
