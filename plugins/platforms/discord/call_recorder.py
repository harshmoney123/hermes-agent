"""Local patch (2026-12-02): full-call recorder for Discord voice calls (realtime talker and, via
voice_call_recording.py, the STT->Jarvis line).

Two wall-clock-aligned tracks: left = caller mic (every allowed speaker frame fed to the talker),
right = exactly what Jarvis played (tapped from the player thread, so barge-in/cutoffs are real).
Raw 16 kHz mono s16 tracks stream to disk; ``close`` muxes them into one stereo .mp3 plus a
mixed-down mono .mp3 under <HERMES_HOME>/voice-recordings/. Disabled with voice.realtime.record: false
(talker) / voice.record.enabled: false (STT line). ``prune_recordings`` enforces the retention window.
"""
from __future__ import annotations

import logging
import subprocess
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)
RATE = 16000


def recordings_dir() -> Path:
    from hermes_constants import get_hermes_home
    return Path(get_hermes_home()) / "voice-recordings"


def prune_recordings(retention_days: float, rec_dir: Path | None = None) -> int:
    """Delete call recordings (muxed .mp3 and leftover .raw tracks) older than *retention_days*."""
    rec_dir = rec_dir or recordings_dir()
    if retention_days <= 0 or not rec_dir.is_dir():
        return 0
    cutoff = time.time() - retention_days * 86400
    removed = 0
    for path in rec_dir.glob("call-*"):
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
        except OSError:
            logger.debug("Call recorder: could not prune %s", path, exc_info=True)
    return removed


def _down(pcm48_stereo: bytes) -> bytes:
    """48 kHz s16 stereo -> 16 kHz s16 mono (left channel, decimate by 3)."""
    n = len(pcm48_stereo) - len(pcm48_stereo) % 4
    return memoryview(pcm48_stereo[:n]).cast("h")[::6].tobytes()


class _Track:
    def __init__(self, path: Path, t0: float) -> None:
        self.path, self.t0 = path, t0
        self.fh = open(path, "wb")
        self.samples = 0
        self.lock = threading.Lock()

    def write(self, pcm16: bytes, at: float) -> None:
        with self.lock:
            if self.fh.closed:
                return
            target = int((at - self.t0) * RATE) - len(pcm16) // 2
            gap = target - self.samples
            if gap > RATE // 50:  # >20ms behind wall clock: pad silence so tracks stay aligned
                self.fh.write(b"\x00\x00" * gap)
                self.samples += gap
            self.fh.write(pcm16)
            self.samples += len(pcm16) // 2

    def close(self) -> None:
        with self.lock:
            self.fh.close()


class CallRecorder:
    def __init__(self, guild_id: int, rec_dir: Path | None = None) -> None:
        rec_dir = rec_dir or recordings_dir()
        rec_dir.mkdir(parents=True, exist_ok=True)
        self.stem = rec_dir / time.strftime(f"call-%Y%m%d-%H%M%S-{guild_id}")
        self.t0 = t0 = time.monotonic()  # turn rows locate their audio as monotonic - t0 seconds in
        self.mic = _Track(self.stem.with_suffix(".mic.raw"), t0)
        self.bot = _Track(self.stem.with_suffix(".bot.raw"), t0)
        self.closed = False
        logger.info("Call recorder: recording to %s.*", self.stem)

    def caller(self, pcm48: bytes) -> None:
        try:
            self.mic.write(_down(pcm48), time.monotonic())
        except Exception:  # never break the call over a recording error
            pass

    def assistant(self, pcm48: bytes) -> None:
        try:
            self.bot.write(_down(pcm48), time.monotonic())
        except Exception:
            pass

    def close(self) -> str | None:
        if self.closed:
            return None
        self.closed = True
        self.mic.close()
        self.bot.close()
        # Pad the shorter track to the same length.
        n = max(self.mic.samples, self.bot.samples)
        for tr in (self.mic, self.bot):
            if tr.samples < n:
                with open(tr.path, "ab") as fh:
                    fh.write(b"\x00\x00" * (n - tr.samples))
        if n < RATE:  # under a second: nothing worth keeping
            for tr in (self.mic, self.bot):
                tr.path.unlink(missing_ok=True)
            return None
        raw = ["-f", "s16le", "-ar", str(RATE), "-ac", "1"]
        stereo, mixed = f"{self.stem}.stereo.mp3", f"{self.stem}.mp3"
        try:
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *raw, "-i", str(self.mic.path), *raw,
                            "-i", str(self.bot.path), "-filter_complex",
                            "[0:a][1:a]join=inputs=2:channel_layout=stereo[s];[0:a][1:a]amix=inputs=2:normalize=0[m]",
                            "-map", "[s]", "-b:a", "96k", stereo, "-map", "[m]", "-b:a", "64k", mixed],
                           check=True, timeout=600, capture_output=True, stdin=subprocess.DEVNULL)
            for tr in (self.mic, self.bot):
                tr.path.unlink(missing_ok=True)
            logger.info("Call recorder: saved %s (%.0fs)", mixed, n / RATE)
            return mixed
        except Exception:
            logger.warning("Call recorder: ffmpeg mux failed; raw tracks kept at %s.*", self.stem, exc_info=True)
            return None
