"""Discord voice barge-in: user speech during a bot reply stops playback within 100 ms of VAD detection."""

import asyncio
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

np = pytest.importorskip("numpy")  # optional voice/audio-io extra

from gateway.config import PlatformConfig
from gateway.platforms.base import AudioFormat
from plugins.platforms.discord import voice_stream, voice_turn
from plugins.platforms.discord.adapter import DiscordAdapter, VoiceReceiver
from plugins.platforms.discord.voice_mixer import VoiceMixer
from tests.waiting import async_wait_until

_SSRC, _USER, _GUILD, _CHAT = 7, 42, 1, 700
_FRAME = 3840  # 20 ms of 48 kHz stereo s16
_LOUD = (np.full(_FRAME // 2, 4000, dtype="<i2")).tobytes()
_QUIET = (np.full(_FRAME // 2, 50, dtype="<i2")).tobytes()


def _frames(receiver: VoiceReceiver, frame: bytes, n: int, *, ssrc: int = _SSRC) -> None:
    """What ``_on_packet`` does after decrypt + Opus decode, for *n* 20 ms frames."""
    for _ in range(n):
        with receiver._lock:
            receiver._buffers[ssrc].extend(frame)
            receiver._last_packet_time[ssrc] = time.monotonic()
            receiver._note_tts_frame_locked(ssrc, frame)


def _receiver(callback=None, **kwargs) -> VoiceReceiver:
    receiver = VoiceReceiver(SimpleNamespace(), interrupt_callback=callback, **kwargs)
    receiver._ssrc_to_user[_SSRC] = _USER
    return receiver


# ── receiver VAD ────────────────────────────────────────────────────────────────────────────

def test_speech_over_the_reply_fires_the_callback_once_and_becomes_the_next_utterance():
    fired = []
    receiver = _receiver(lambda *a: fired.append(a), interrupt_min_speech_s=0.2)
    receiver.set_tts_active(True)
    _frames(receiver, _LOUD, 9)  # 180 ms: not yet
    assert receiver.check_silence() == [] and fired == []
    _frames(receiver, _LOUD, 2)
    assert receiver.check_silence() == []
    (user, detected_at, voiced), = fired
    assert user == _USER and voiced >= 0.2 and detected_at <= time.monotonic()
    _frames(receiver, _LOUD, 20)
    assert receiver.check_silence() == [] and len(fired) == 1  # once per reply
    receiver.set_tts_active(False)  # reply stopped; the barge-in audio is kept
    receiver._last_packet_time[_SSRC] = time.monotonic() - 1.0
    (user, pcm), = receiver.check_silence()
    assert user == _USER and len(pcm) == 31 * _FRAME


def test_quiet_audio_under_the_reply_never_interrupts_and_is_discarded_as_echo():
    fired = []
    receiver = _receiver(lambda *a: fired.append(a))
    receiver.set_tts_active(True)
    _frames(receiver, _QUIET, 100)  # 2 s of echo-level audio
    receiver._last_packet_time[_SSRC] = time.monotonic() - 1.0
    assert receiver.check_silence() == [] and fired == []  # nothing emitted while the bot speaks
    receiver.set_tts_active(False)
    assert receiver.check_silence() == []  # and nothing transcribed afterwards


def test_without_a_callback_the_receiver_behaves_as_before():
    receiver = _receiver(None)
    receiver.set_tts_active(True)
    _frames(receiver, _LOUD, 50)
    receiver._last_packet_time[_SSRC] = time.monotonic() - 1.0
    assert [u for u, _ in receiver.check_silence()] == [_USER]


def test_interrupt_config_defaults_on_and_is_tunable():
    with patch("hermes_cli.config.read_raw_config", return_value={"voice": {"interrupt": {"min_speech_ms": 350}}}):
        cfg = voice_turn.read_voice_latency_config()
    assert cfg["interrupt"] == {"enabled": True, "min_speech_ms": 350, "rms_threshold": 500, "resume_unheard": True}


# ── adapter: every playback path stops ─────────────────────────────────────────────────────

class _FakeVC:
    def __init__(self):
        self.played, self._playing = [], False

    def is_connected(self):
        return True

    def is_playing(self):
        return self._playing

    def play(self, source, after=None):
        self.played.append((source, after))
        self._playing = True

    def stop(self):
        self._playing = False
        for _source, after in self.played[-1:]:
            if after:
                after(None)


async def _voice_adapter(*, mixer: bool) -> tuple[DiscordAdapter, _FakeVC, VoiceReceiver]:
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    vc = _FakeVC()
    adapter._voice_clients[_GUILD] = vc
    adapter._voice_text_channels[_GUILD] = _CHAT
    adapter._voice_fx_cfg.update(lead_silence_ms=0)
    adapter.__dict__["_voice_latency_cfg_cache"] = voice_turn._merge(voice_turn._DEFAULTS, {"latency_log": False})
    adapter._reset_voice_timeout = MagicMock()
    adapter._cancel_voice_timeout = MagicMock()
    adapter._playback_timeout_for_audio = AsyncMock(return_value=5.0)
    if mixer:
        adapter._voice_mixers[_GUILD] = VoiceMixer()
    receiver = VoiceReceiver(SimpleNamespace(), **adapter._voice_interrupt_kwargs(_GUILD))
    receiver._ssrc_to_user[_SSRC] = _USER
    adapter._voice_receivers[_GUILD] = receiver
    return adapter, vc, receiver


async def _barge_in(receiver: VoiceReceiver, caplog=None) -> None:
    _frames(receiver, _LOUD, 12)
    receiver.check_silence()  # the listen loop's poll
    if caplog is not None:  # the playback-silent confirmation runs on the loop
        await async_wait_until(lambda: _latencies(caplog, "playback_silent"), timeout=2.0)


def _latencies(caplog, event: str) -> list[float]:
    return [float(r.getMessage().split("latency=")[1].split("ms")[0])
            for r in caplog.records if f"VOICE_INTERRUPT {event}" in r.getMessage()]


@pytest.mark.asyncio
async def test_mixer_reply_stops_within_100ms_and_the_rest_of_the_reply_is_skipped(caplog, tmp_path):
    caplog.set_level(logging.DEBUG, logger="plugins.platforms.discord.adapter")
    adapter, _vc, receiver = await _voice_adapter(mixer=True)
    mixer = adapter._voice_mixers[_GUILD]
    clip = tmp_path / "reply.mp3"
    clip.write_bytes(b"x")
    pcm = b"\x10\x00" * 48000 * 2 * 10  # 10 s reply
    with patch("plugins.platforms.discord.voice_mixer.decode_to_pcm", return_value=pcm):
        play = asyncio.ensure_future(adapter.play_tts(chat_id=str(_CHAT), audio_path=str(clip)))
        await async_wait_until(lambda: mixer.speech_active, timeout=2.0)
        assert receiver._tts_active
        await _barge_in(receiver, caplog)
        result = await asyncio.wait_for(play, 1.0)  # the blocking playback returned early
    assert result.success and not mixer.speech_active and not receiver._tts_active
    (abort_ms,) = _latencies(caplog, "abort_complete")
    (silent_ms,) = _latencies(caplog, "playback_silent")
    assert abort_ms < 100 and silent_ms < 100
    messages = [r.getMessage() for r in caplog.records if "VOICE_INTERRUPT" in r.getMessage()]
    for stage in ("vad_detected", "callback_fired", "abort_complete", "playback_silent"):
        assert any(stage in m for m in messages), stage

    with patch("plugins.platforms.discord.voice_mixer.decode_to_pcm", return_value=pcm) as decode:
        await adapter.play_tts(chat_id=str(_CHAT), audio_path=str(clip))  # sentence 2 of the old reply
    decode.assert_not_called()
    assert not mixer.speech_active

    now = time.monotonic()
    adapter._open_voice_turn(_GUILD, _USER, audio_s=1.0, endpoint_ms=0, utterance_at=now, stt_done_at=now)
    assert not adapter._voice_reply_interrupted(_GUILD)  # the next turn speaks again


@pytest.mark.asyncio
async def test_streamed_reply_stops_and_later_segments_are_declined():
    adapter, vc, receiver = await _voice_adapter(mixer=False)
    fmt = AudioFormat(sample_rate=24000, channels=1)
    handle = await adapter.begin_streaming_tts(str(_CHAT), fmt)
    (source, _after), = vc.played
    await adapter.write_streaming_tts(handle, (np.full(24000, 3000, dtype="<i2")).tobytes())
    assert receiver._tts_active and any(source.read())
    await _barge_in(receiver)
    assert source.read() == b"" and not vc.is_playing()
    assert await adapter.begin_streaming_tts(str(_CHAT), fmt) is None
    await async_wait_until(lambda: not receiver._tts_active, timeout=2.0)  # drained stream disarms the VAD


@pytest.mark.asyncio
async def test_one_shot_player_reply_is_stopped(tmp_path):
    adapter, vc, receiver = await _voice_adapter(mixer=False)
    clip = tmp_path / "reply.mp3"
    clip.write_bytes(b"x")
    with patch("plugins.platforms.discord.adapter.discord.FFmpegPCMAudio"), \
            patch("plugins.platforms.discord.adapter.discord.PCMVolumeTransformer"):
        play = asyncio.ensure_future(adapter.play_tts(chat_id=str(_CHAT), audio_path=str(clip)))
        await async_wait_until(vc.is_playing, timeout=2.0)
        await _barge_in(receiver)
        assert (await asyncio.wait_for(play, 1.0)).success
    assert not vc.is_playing() and not receiver._tts_active


@pytest.mark.asyncio
async def test_barge_in_writes_a_latency_row_from_voice_onset_to_silence(caplog, tmp_path, monkeypatch):
    import json
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    caplog.set_level(logging.INFO, logger="plugins.platforms.discord.adapter")
    adapter, _vc, receiver = await _voice_adapter(mixer=True)
    adapter.__dict__["_voice_latency_cfg_cache"] = voice_turn._merge(voice_turn._DEFAULTS, {"latency_log": True})
    mixer = adapter._voice_mixers[_GUILD]
    clip = tmp_path / "reply.mp3"
    clip.write_bytes(b"x")
    with patch("plugins.platforms.discord.voice_mixer.decode_to_pcm", return_value=b"\x10\x00" * 48000 * 20):
        play = asyncio.ensure_future(adapter.play_tts(chat_id=str(_CHAT), audio_path=str(clip)))
        await async_wait_until(lambda: mixer.speech_active, timeout=2.0)
        await _barge_in(receiver, caplog)
        await asyncio.wait_for(play, 1.0)
    log = tmp_path / "logs" / "voice-latency.jsonl"
    await async_wait_until(log.exists, timeout=2.0)
    (row,) = [json.loads(x) for x in log.read_text().splitlines()]
    assert row["kind"] == "barge_in" and row["stopped"] is True
    assert row["after_detect_ms"] < 100 and row["stop_ms"] >= 200          # includes the 200 ms cough filter
