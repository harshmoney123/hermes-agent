"""STT-line call recording: caller + bot audio are recorded without changing what STT or playback see."""

import os
import shutil
import time
from pathlib import Path

import discord
import pytest

from plugins.platforms.discord import call_recorder
from plugins.platforms.discord.voice_call_recording import DiscordCallRecordingMixin, TappedSource

_GUILD, _HARSHA, _STRANGER = 7, 42, 99
_FRAME = b"\x10\x00" * 1920  # one 20 ms 48 kHz stereo s16 frame


class _Realtime:
    def __init__(self, session=None):
        self.session = session
        self.stopped = []

    async def _realtime_start(self, guild_id, vc):
        return self.session is not None

    async def _realtime_stop(self, guild_id):
        self.stopped.append(guild_id)

    def realtime_session(self, guild_id):
        return self.session


class _Line(DiscordCallRecordingMixin, _Realtime):
    def __init__(self, *, enabled=True, session=None, receiver=None, mixer=None):
        _Realtime.__init__(self, session)
        self._voice_latency_cfg = {"record": {"enabled": enabled, "retention_days": 14}}
        self._voice_receivers = {_GUILD: receiver} if receiver is not None else {}
        self._voice_mixers = {_GUILD: mixer} if mixer is not None else {}

    def _is_allowed_user(self, user_id, *, guild, is_dm):
        return user_id == str(_HARSHA)


class _Receiver:
    pcm_tap = None


class _VC:
    def __init__(self):
        self.played = []

    def play(self, source, after=None):
        self.played.append(source)


class _PCM(discord.AudioSource):
    def __init__(self, frames):
        self.frames = list(frames)

    def read(self):
        return self.frames.pop(0) if self.frames else b""


@pytest.mark.asyncio
async def test_stt_line_call_is_recorded_and_stt_still_gets_every_frame():
    receiver, vc = _Receiver(), _VC()
    line = _Line(receiver=receiver)
    assert await line._realtime_start(_GUILD, vc) is False  # talker down -> STT line
    rec = line.call_recorder(_GUILD)
    assert rec is not None
    # Never consumes: False means the receiver still buffers the frame for STT.
    assert receiver.pcm_tap(_HARSHA, _FRAME) is False
    assert receiver.pcm_tap(_STRANGER, _FRAME) is False
    assert rec.mic.samples == len(_FRAME) // 12  # only the allowed speaker, 48k stereo -> 16k mono
    vc.play(_PCM([_FRAME, _FRAME]))
    source = vc.played[0]
    assert isinstance(source, TappedSource)
    while source.read():
        pass
    assert rec.bot.samples >= 2 * len(_FRAME) // 12


@pytest.mark.asyncio
async def test_existing_tap_keeps_its_verdict():
    receiver = _Receiver()
    receiver.pcm_tap = lambda user, pcm: True
    line = _Line(receiver=receiver)
    await line._realtime_start(_GUILD, _VC())
    assert receiver.pcm_tap(_HARSHA, _FRAME) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", [{"enabled": False}, {"session": object()}])
async def test_no_stt_recording_when_disabled_or_the_talker_owns_the_call(kwargs):
    vc = _VC()
    original_play = vc.play
    line = _Line(receiver=_Receiver(), **kwargs)
    await line._realtime_start(_GUILD, vc)
    assert line.call_recorder(_GUILD) is None
    assert vc.play == original_play


@pytest.mark.asyncio
async def test_mixer_output_is_recorded_when_the_mixer_owns_playback():
    class _Mixer:
        def read(self):
            return _FRAME
    mixer = _Mixer()
    line = _Line(receiver=_Receiver(), mixer=mixer)
    await line._realtime_start(_GUILD, _VC())
    assert mixer.read() == _FRAME
    assert line.call_recorder(_GUILD).bot.samples >= len(_FRAME) // 12


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
async def test_leaving_the_call_saves_an_mp3_and_utterances_map_into_it():
    receiver = _Receiver()
    line = _Line(receiver=receiver)
    await line._realtime_start(_GUILD, _VC())
    rec = line.call_recorder(_GUILD)
    for _ in range(75):  # 1.5 s of caller audio
        receiver.pcm_tap(_HARSHA, _FRAME)
    stem, span = line._recording_span(_GUILD, rec.t0 + 3.0, 1.0)
    assert stem == rec.stem.name and span == [2.0, 3.0]
    await line._realtime_stop(_GUILD)
    assert line.stopped == [_GUILD] and line.call_recorder(_GUILD) is None
    mp3 = Path(f"{rec.stem}.mp3")
    assert mp3.is_file() and Path(f"{rec.stem}.stereo.mp3").is_file()
    assert not Path(f"{rec.stem}.mic.raw").exists()


def test_retention_deletes_only_recordings_past_the_window(tmp_path):
    old, new, other = tmp_path / "call-old.mp3", tmp_path / "call-new.mp3", tmp_path / "notes.txt"
    for p in (old, new, other):
        p.write_bytes(b"x")
    stale = time.time() - 15 * 86400
    os.utime(old, (stale, stale))
    os.utime(other, (stale, stale))
    assert call_recorder.prune_recordings(14, tmp_path) == 1
    assert not old.exists() and new.exists() and other.exists()
    assert call_recorder.prune_recordings(0, tmp_path) == 0
