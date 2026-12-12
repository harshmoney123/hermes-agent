"""Kokoro configured but unusable: replies still stream, per sentence, in the Edge voice the sync
path already falls back to — never a provider swap for a user who picked another voice."""

import os
import shutil
import subprocess

import pytest

import speech.synthesis.streaming as ts
import tools.tts_tool as tt

_KOKORO = {"provider": "kokoro", "edge": {"voice": "en-GB-RyanNeural"}}


@pytest.fixture
def kokoro_missing(monkeypatch):
    monkeypatch.setattr(tt, "_check_kokoro_available", lambda: False)
    monkeypatch.setattr(ts.EdgeSentenceStreamer, "available", staticmethod(lambda: True))


def test_unusable_kokoro_streams_the_edge_fallback_voice(kokoro_missing):
    streamer = ts.resolve_streaming_provider(_KOKORO)
    assert isinstance(streamer, ts.EdgeSentenceStreamer)
    assert streamer.section == {"voice": "en-GB-RyanNeural"}


def test_edge_user_and_pinned_streamer_are_unchanged(kokoro_missing):
    assert ts.resolve_streaming_provider({"provider": "edge"}) is None
    pinned = dict(_KOKORO, streaming={"provider": "kokoro"})
    assert ts.resolve_streaming_provider(pinned) is None


def test_gateway_consumer_is_active_when_kokoro_is_missing(kokoro_missing):
    import asyncio

    from gateway.streaming_tts_consumer import StreamingTTSConsumer
    loop = asyncio.new_event_loop()
    try:
        consumer = StreamingTTSConsumer(object(), "chat", _KOKORO, loop)
    finally:
        loop.close()
    assert consumer.active
    assert consumer._audio_format.sample_rate == 24000


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_stream_decodes_edge_mp3_to_mono_pcm_and_cleans_up(monkeypatch, tmp_path):
    written = []

    def fake_edge(text, path, cfg):  # one real second of 24 kHz MP3, as Edge returns
        written.append(path)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=1",
                        "-ar", "24000", "-ac", "1", "-f", "mp3", path], check=True)

    monkeypatch.setattr(tt, "_run_edge_tts", fake_edge)
    pcm = b"".join(ts.EdgeSentenceStreamer(_KOKORO, _KOKORO["edge"]).stream("Hello there."))
    assert abs(len(pcm) - 24000 * 2) < 24000 * 2 * 0.1  # ~1 s of int16 mono at 24 kHz
    assert written and not os.path.exists(written[0])


def test_stream_raises_when_edge_fails(monkeypatch):
    def boom(text, path, cfg):
        raise RuntimeError("edge down")

    monkeypatch.setattr(tt, "_run_edge_tts", boom)
    with pytest.raises(RuntimeError, match="edge down"):
        list(ts.EdgeSentenceStreamer(_KOKORO, {}).stream("Hello."))
