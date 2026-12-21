"""A Discord call on an OpenAI Realtime endpoint (``voice.realtime``): how the shared live-voice
session is configured, authenticated, fed and made to speak there."""

from __future__ import annotations

import base64
import http
import json
import threading

import numpy as np
import pytest

from tests.waiting import wait_until

pytest.importorskip("websockets.sync.server")
from websockets.sync.server import serve

from gateway.voice_realtime.calls import voice_channel_config
from speech.voice import openai_realtime
from speech.voice.grok_live_client import GrokVoiceSession, load_surface_config

VOICE = {"greeting": False, "realtime": {
    "enabled": True, "url": "wss://acme.cognitiveservices.azure.com/openai/v1/realtime",
    "api_key_env": "ACME_VOICE_KEY", "model": "talker-deployment", "voice": "marin",
    "transcription_model": "stt-deployment", "silence_duration_ms": 450}}


def _tone(rate, seconds, hz=300):
    return (8000 * np.sin(2 * np.pi * hz * np.arange(int(rate * seconds)) / rate)).astype(np.int16)


def test_voice_realtime_turns_the_live_voice_on_for_channels_without_an_xai_setting():
    assert voice_channel_config({"realtime": {"enabled": False}}) is None
    cfg = voice_channel_config(VOICE)
    assert cfg is not None and cfg.full_duplex and cfg.idle_pause_seconds == 0


def test_the_grant_carries_the_configured_endpoint_key_and_turn_taking(monkeypatch):
    monkeypatch.setenv("ACME_VOICE_KEY", "k-123")
    grant = openai_realtime.create_session(VOICE)
    assert grant["url"] == "wss://acme.cognitiveservices.azure.com/openai/v1/realtime?model=talker-deployment"
    assert grant["token"] == "k-123"
    session = grant["session_update"]["session"]
    assert session["type"] == "realtime" and session["model"] == "talker-deployment"
    assert session["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert session["audio"]["input"]["turn_detection"]["silence_duration_ms"] == 450
    assert session["audio"]["input"]["transcription"] == {"model": "stt-deployment"}
    assert {tool["name"] for tool in session["tools"]} == {"ask_hermes", "steer_hermes", "cancel_hermes"}
    assert "reasoning" not in session  # the 2025 gpt-realtime snapshot refuses the field


@pytest.mark.parametrize(("url", "header"), [
    ("wss://acme.cognitiveservices.azure.com/openai/v1/realtime?model=m", {"api-key": "k"}),
    ("wss://api.openai.com/v1/realtime?model=m", {"Authorization": "Bearer k"}),
    ("wss://evil.example/azure.com/realtime", {"Authorization": "Bearer k"}),
])
def test_only_an_azure_host_gets_the_api_key_header(url, header):
    assert openai_realtime._auth_header(url, "k") == header


@pytest.mark.parametrize("section", [
    {"api_key_env": "UNSET_VOICE_KEY"},
    {"url": "ws://acme.example/realtime"},  # the key would travel in the clear
])
def test_a_call_that_cannot_open_ends_at_once_with_the_reason(monkeypatch, section):
    monkeypatch.setenv("ACME_VOICE_KEY", "k-123")
    monkeypatch.delenv("UNSET_VOICE_KEY", raising=False)
    voice = {**VOICE, "realtime": {**VOICE["realtime"], **section}}
    states: list[tuple[str, str]] = []
    session = GrokVoiceSession(load_surface_config(voice), on_transcript=lambda *_: None,
                               on_state=lambda state, detail: states.append((state, detail)),
                               mic_factory=lambda on_frame: _Mic(), playout_sink_factory=_Sink,
                               require_local_audio=False, **openai_realtime.session_seams())
    session.start()
    wait_until(lambda: states, what="the session state")
    session.stop()
    assert states[0][0] == "dead" and "voice.realtime" in states[0][1]


def test_microphone_audio_is_the_same_tone_at_24_khz_however_it_is_chunked():
    tone = _tone(16000, 1.0)
    for size in (800, 801, 1599):
        encode = openai_realtime.Upsample16kTo24k()
        out = np.frombuffer(b"".join(encode(tone[i:i + size].tobytes()) for i in range(0, tone.size, size)), np.int16)
        assert abs(out.size - 24000) <= 3
        expected = _tone(24000, 1.0)[:out.size]
        assert np.abs(out.astype(int) - expected).max() < 60  # under 1% of the amplitude: no seam clicks


class _Mic:
    def close(self):
        pass


class _Sink:
    def write(self, chunk):
        pass

    def close(self):
        pass


def test_a_call_authenticates_streams_24_khz_audio_and_reads_answers_aloud():
    received: list[dict] = []
    headers: list[str] = []
    sockets: list = []

    def _handle(ws):
        headers.append(ws.request.headers["Authorization"])
        sockets.append(ws)
        for raw in ws:
            received.append(json.loads(raw))

    server = serve(_handle, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    frames: list = []
    grant = {"url": f"ws://127.0.0.1:{server.socket.getsockname()[1]}/v1/realtime?model=m", "token": "k",
             "session_update": openai_realtime.build_session_update(VOICE["realtime"])}
    seams = {**openai_realtime.session_seams(), "mint_fn": lambda voice, history: grant}
    session = GrokVoiceSession(load_surface_config(VOICE), on_transcript=lambda *_: None,
                               mic_factory=lambda on_frame: frames.append(on_frame) or _Mic(),
                               playout_sink_factory=_Sink, require_local_audio=False, **seams)

    def _sent(kind):
        return [event for event in received if event["type"] == kind]

    session.start()
    session.set_armed(True)
    try:
        wait_until(lambda: received, what="the session config")
        assert headers == ["Bearer k"] and received[0]["type"] == "session.update"
        sockets[0].send(json.dumps({"type": "session.updated"}))
        frames[0](_tone(16000, 0.1).tobytes())
        wait_until(lambda: _sent("input_audio_buffer.append"), what="microphone audio")
        assert abs(len(base64.b64decode(_sent("input_audio_buffer.append")[0]["audio"])) - 4800) <= 6

        session.speak_verbatim("The build passed at 14:05.")
        wait_until(lambda: _sent("response.create"), what="the spoken answer")
        response = _sent("response.create")[0]["response"]
        assert [item["content"][0]["text"].count('"The build passed at 14:05."') for item in response["input"]] == [1]
        assert response["tools"] == []  # only the line: no chat to answer, nothing to call
        assert not [e for e in received if e.get("item", {}).get("type") == "force_message"]
    finally:
        session.stop()
        server.shutdown()


def test_a_refused_key_ends_the_call_without_retrying():
    from speech.voice.grok_live_client import GrokVoiceRejected

    server = serve(lambda ws: None, "127.0.0.1", 0, process_request=lambda conn, request: conn.respond(
        http.HTTPStatus.UNAUTHORIZED, "bad key"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with pytest.raises(GrokVoiceRejected, match="401.*bad key"):
            openai_realtime.connect(f"ws://127.0.0.1:{server.socket.getsockname()[1]}/v1/realtime", "k")
    finally:
        server.shutdown()
