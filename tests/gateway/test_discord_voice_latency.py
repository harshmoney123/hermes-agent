"""Discord voice latency: endpointing, smart-turn gating, streamed playback, instant ack, turn timing."""

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

np = pytest.importorskip("numpy")  # optional voice/audio-io extra

from gateway.config import PlatformConfig
from gateway.platforms.base import AudioFormat
from plugins.platforms.discord import voice_stream, voice_turn
from plugins.platforms.discord.adapter import DiscordAdapter, VoiceReceiver
from plugins.platforms.discord.voice_mixer import FRAME_SIZE, SILENCE_FRAME

_SSRC, _USER, _GUILD, _CHAT = 7, 42, 1, 700
_BYTES_PER_SECOND = 48000 * 2 * 2


def _receiver(**kwargs) -> VoiceReceiver:
    receiver = VoiceReceiver(SimpleNamespace(), **kwargs)
    receiver._ssrc_to_user[_SSRC] = _USER
    return receiver


def _spoke_then_silent(receiver: VoiceReceiver, *, speech_s: float, silence_s: float) -> None:
    with receiver._lock:
        receiver._buffers[_SSRC].extend(b"\x01\x00" * int(speech_s * _BYTES_PER_SECOND / 2))
        receiver._last_packet_time[_SSRC] = time.monotonic() - silence_s


# ── endpointing ─────────────────────────────────────────────────────────────────────────────

def test_default_endpoint_is_600ms_and_configurable():
    receiver = _receiver()
    _spoke_then_silent(receiver, speech_s=1.0, silence_s=0.4)
    assert receiver.check_silence() == []
    _spoke_then_silent(receiver, speech_s=0.0, silence_s=0.65)
    (user, pcm), = receiver.check_silence()
    assert user == _USER and len(pcm) == _BYTES_PER_SECOND
    assert 600 <= receiver.last_endpoint_ms[_USER] < 1000

    slow = _receiver(silence_threshold=1.5)
    _spoke_then_silent(slow, speech_s=1.0, silence_s=0.65)
    assert slow.check_silence() == []


def test_smart_turn_incomplete_waits_for_max_silence_and_judges_once():
    verdicts = []

    def still_talking(pcm: bytes) -> bool:
        verdicts.append(len(pcm))
        return False
    receiver = _receiver(silence_threshold=0.3, end_of_turn=still_talking, max_silence=1.5)
    _spoke_then_silent(receiver, speech_s=1.0, silence_s=0.4)
    assert receiver.check_silence() == [] and receiver.check_silence() == []
    assert verdicts == [_BYTES_PER_SECOND]  # one inference per silence episode
    receiver._last_packet_time[_SSRC] = time.monotonic() - 1.6
    assert [u for u, _ in receiver.check_silence()] == [_USER]


def test_smart_turn_complete_ends_turn_early_and_a_broken_model_falls_back_to_silence():
    done = _receiver(silence_threshold=0.3, end_of_turn=lambda pcm: True)
    _spoke_then_silent(done, speech_s=1.0, silence_s=0.35)
    assert [u for u, _ in done.check_silence()] == [_USER]

    def broken(pcm):
        raise RuntimeError("onnx exploded")
    flaky = _receiver(silence_threshold=0.3, end_of_turn=broken)
    _spoke_then_silent(flaky, speech_s=1.0, silence_s=0.35)
    assert [u for u, _ in flaky.check_silence()] == [_USER]


def test_smart_turn_front_end_downmixes_48k_stereo_to_16k_mono():
    from plugins.platforms.discord.voice_smart_turn import load_smart_turn, pcm48_stereo_to_16k_mono
    stereo = np.stack([np.full(4800, 16384), np.full(4800, -16384 // 2)], axis=1).astype("<i2")
    mono = pcm48_stereo_to_16k_mono(stereo.tobytes() + b"\x00")  # ragged tail is dropped
    assert len(mono) == 1600 and np.allclose(mono, (16384 - 8192) / 2 / 32768, atol=1e-4)
    assert load_smart_turn({"enabled": True, "model_path": "/nonexistent/model.onnx"}) is None
    assert load_smart_turn({"enabled": False}) is None


def test_voice_config_merges_and_clamps():
    raw = {"voice": {"silence_threshold_s": 0.0, "smart_turn": {"enabled": True}, "bogus": 1}}
    with patch("hermes_cli.config.read_raw_config", return_value=raw):
        cfg = voice_turn.read_voice_latency_config()
    assert cfg["silence_threshold_s"] == 0.1  # floor
    assert cfg["smart_turn"]["enabled"] is True and cfg["smart_turn"]["max_silence_s"] == 1.5
    assert "bogus" not in cfg and cfg["instant_ack"]["enabled"] is False


# ── streamed playback buffer ────────────────────────────────────────────────────────────────

def _pcm16(samples) -> bytes:
    return np.asarray(samples, dtype="<i2").tobytes()


def test_resampler_is_seamless_across_chunks():
    ramp = np.arange(0, 2400, dtype=np.float32)
    whole = voice_stream.LinearResampler(24000).process(ramp)
    split = voice_stream.LinearResampler(24000)
    parts = np.concatenate([split.process(ramp[:1000]), split.process(ramp[1000:1001]), split.process(ramp[1001:])])
    assert len(whole) == len(parts) == 4799
    assert np.allclose(whole, parts)
    assert np.allclose(np.diff(parts), 0.5)  # linear ramp doubles in density, no seam jumps


def test_streaming_speech_underruns_with_silence_then_drains():
    first = []
    speech = voice_stream.StreamingSpeech(24000, 1, on_first_frame=first.append)
    assert speech.read_frame() == SILENCE_FRAME  # waiting for sentence one
    speech.write(_pcm16(np.full(4800, 1000)))  # 0.2 s @ 24 kHz -> 10 frames @ 48 kHz
    frames = [speech.read_frame() for _ in range(9)]
    assert all(len(f) == FRAME_SIZE and any(f) for f in frames) and len(first) == 1
    assert speech.read_frame() == SILENCE_FRAME  # mid-reply underrun keeps the stream open
    speech.finish()
    tail = speech.read_frame()
    assert tail is not None and len(tail) == FRAME_SIZE
    assert speech.read_frame() is None and speech.drained.is_set()


def test_streaming_speech_abort_stops_immediately():
    speech = voice_stream.StreamingSpeech(48000, 2)
    speech.write(b"\x01\x00" * 48000)
    speech.abort()
    assert speech.read_frame() is None


# ── adapter: streaming contract, instant ack, turn record ───────────────────────────────────

class _FakeVC:
    def __init__(self):
        self.played, self._playing = [], False

    def is_connected(self):
        return True

    def is_playing(self):
        return self._playing

    def play(self, source, after=None):
        self.played.append((source, after))

    def stop(self):
        self._playing = False


def _voice_adapter(**voice_cfg) -> tuple[DiscordAdapter, _FakeVC]:
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    vc = _FakeVC()
    adapter._voice_clients[_GUILD] = vc
    adapter._voice_text_channels[_GUILD] = _CHAT
    adapter._voice_fx_cfg.update(lead_silence_ms=0)
    cfg = voice_turn._merge(voice_turn._DEFAULTS, voice_cfg)
    adapter.__dict__["_voice_latency_cfg_cache"] = cfg
    adapter._reset_voice_timeout = MagicMock()
    adapter._cancel_voice_timeout = MagicMock()
    return adapter, vc


@pytest.mark.asyncio
async def test_streamed_reply_plays_first_sentence_and_records_latency():
    adapter, vc = _voice_adapter()
    fmt = AudioFormat(sample_rate=24000, channels=1)
    assert adapter.supports_streaming_tts(str(_CHAT), fmt)
    assert not adapter.supports_streaming_tts("999", fmt)
    now = time.monotonic()
    adapter._open_voice_turn(_GUILD, _USER, audio_s=1.2, endpoint_ms=600, utterance_at=now - 0.5, stt_done_at=now - 0.1)
    adapter.note_streaming_tts_text(str(_CHAT))

    handle = await adapter.begin_streaming_tts(str(_CHAT), fmt)
    (source, _after), = vc.played
    assert isinstance(source, voice_stream.StreamingSpeechSource)
    await adapter.write_streaming_tts(handle, _pcm16(np.full(2400, 3000)))
    assert any(source.read())  # first sentence audible before any later text exists
    await asyncio.sleep(0)  # the first-frame stamp hops onto the loop
    await adapter.finish_streaming_tts(handle)
    while source.read():
        pass
    row = json.loads(Path(voice_turn.latency_log_path()).read_text().splitlines()[-1])
    assert row["mode"] == "stream" and row["endpoint"] == 600 and row["stt"] == 400
    for stage in ("llm_first_text", "tts_first_audio", "playback_start", "total"):
        assert isinstance(row[stage], int), stage
    assert row["total"] >= 1000


@pytest.mark.asyncio
async def test_streaming_disabled_by_config_declines():
    adapter, _vc = _voice_adapter(stream_playback=False)
    assert not adapter.supports_streaming_tts(str(_CHAT), AudioFormat())


@pytest.mark.asyncio
async def test_instant_ack_plays_cached_clip_only_while_reply_is_silent():
    adapter, vc = _voice_adapter(instant_ack={"enabled": True, "delay_ms": 0})
    adapter._voice_fx_cfg["ack_phrases"] = ["One moment."]
    with patch.object(DiscordAdapter, "_ack_cache_key", staticmethod(lambda phrase: "k")):
        adapter._voice_state("_ack_pcm_cache")["k"] = b"\x01\x00" * 3840
        now = time.monotonic()
        adapter._open_voice_turn(_GUILD, _USER, audio_s=1, endpoint_ms=600, utterance_at=now, stt_done_at=now)
        await adapter._instant_ack_after(_GUILD, 0)
        assert len(vc.played) == 1  # nothing from the agent yet -> ack

        vc.played.clear()
        adapter._voice_state("_last_ack_at").clear()
        adapter._open_voice_turn(_GUILD, _USER, audio_s=1, endpoint_ms=600, utterance_at=now, stt_done_at=now)
        adapter.note_streaming_tts_text(str(_CHAT))
        await adapter._instant_ack_after(_GUILD, 0)
        assert vc.played == []  # reply already under way -> no ack
