"""Discord voice call: replies spoken outside an agent turn (Jarvis answers, background-job results,
fast-dispatch answers) stream sentence by sentence instead of waiting for whole-reply synthesis.

Before: ``_speak_voice_only_reply`` synthesized the whole reply to one file and only then played it,
so a Jarvis turn's first audio came 2-10 s after its reply text (voice-latency.jsonl, 2026-12-01)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import StreamingTTSHandle
from plugins.platforms.discord.adapter import DiscordAdapter

_GUILD, _CHAT = 1, "700"
_REPLY = "Your next meeting is at three with the Numix team. After that the afternoon is clear."


class _FakeStreamer:
    sample_rate, channels, sample_width = 24000, 1, 2

    def __init__(self, log: list, fail_on: int | None = None):
        self.log, self.fail_on, self.calls = log, fail_on, 0

    def stream(self, text):
        self.calls += 1
        if self.fail_on == self.calls:
            raise RuntimeError("synth failed")
        self.log.append(("synth", text.strip()))
        yield b"\x01\x00" * 240


def _adapter(monkeypatch, log: list, *, streamer=None, supports=True, begin_ok=True) -> DiscordAdapter:
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    adapter._voice_text_channels[_GUILD] = int(_CHAT)
    adapter.is_in_voice_channel = lambda gid: gid == _GUILD
    adapter.supports_streaming_tts = lambda chat_id, fmt: supports

    async def begin(chat_id, fmt, metadata=None):
        return StreamingTTSHandle(chat_id=chat_id, audio_format=fmt) if begin_ok else None

    async def write(handle, chunk):
        log.append(("play", len(chunk)))

    adapter.begin_streaming_tts = begin
    adapter.write_streaming_tts = write
    adapter.finish_streaming_tts = AsyncMock()
    adapter.abort_streaming_tts = AsyncMock()
    adapter._synthesize_auto_tts = AsyncMock(return_value=([], None))
    adapter.play_tts = AsyncMock()
    monkeypatch.setattr("speech.synthesis.streaming.resolve_streaming_provider",
                        lambda cfg, preferred=None: streamer)
    monkeypatch.setattr("tools.tts_tool._load_tts_config", lambda: {"provider": "kokoro"})
    adapter._client = SimpleNamespace()
    return adapter


@pytest.mark.asyncio
async def test_reply_plays_first_sentence_before_the_next_is_synthesized(monkeypatch):
    log: list = []
    adapter = _adapter(monkeypatch, log, streamer=_FakeStreamer(log))
    await adapter._speak_voice_only_reply(_CHAT, _REPLY)
    synths = [entry for entry in log if entry[0] == "synth"]
    assert len(synths) == 2, log
    assert log.index(("synth", synths[1][1])) > next(i for i, e in enumerate(log) if e[0] == "play"), log
    adapter._synthesize_auto_tts.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_streaming_support_falls_back_to_whole_file_once(monkeypatch):
    log: list = []
    adapter = _adapter(monkeypatch, log, streamer=_FakeStreamer(log), supports=False)
    await adapter._speak_voice_only_reply(_CHAT, _REPLY)
    adapter._synthesize_auto_tts.assert_awaited_once()
    assert not [e for e in log if e[0] == "play"]


@pytest.mark.asyncio
async def test_declined_stream_falls_back_to_whole_file_once(monkeypatch):
    log: list = []
    adapter = _adapter(monkeypatch, log, streamer=_FakeStreamer(log), begin_ok=False)
    await adapter._speak_voice_only_reply(_CHAT, _REPLY)
    adapter._synthesize_auto_tts.assert_awaited_once()


@pytest.mark.asyncio
async def test_failure_after_audio_does_not_replay_the_reply(monkeypatch):
    log: list = []
    adapter = _adapter(monkeypatch, log, streamer=_FakeStreamer(log, fail_on=2))
    await adapter._speak_voice_only_reply(_CHAT, _REPLY)
    assert [e for e in log if e[0] == "play"]
    adapter._synthesize_auto_tts.assert_not_awaited()
