"""A Discord call on Gemini Live (``voice.realtime.provider: gemini``): the shared live-voice
session talks OpenAI Realtime events to a socket that speaks BidiGenerateContent to Google."""

from __future__ import annotations

import base64
import json
import queue

import numpy as np
import pytest

from tests.waiting import wait_until

from gateway.voice_realtime.calls import _realtime_seams, voice_channel_config
from gateway.voice_realtime.latency import _model
from speech.voice import gemini_realtime, openai_realtime
from speech.voice.gemini_realtime import GeminiLiveSocket
from speech.voice.grok_live_client import GrokVoiceSession

VOICE = {"greeting": False, "realtime": {"enabled": True, "provider": "gemini",
                                         "gemini": {"voice": "Puck", "silence_duration_ms": 450}}}


class FakeGemini:
    """The BidiGenerateContent side: records what the socket sent, replays scripted messages."""

    def __init__(self):
        self.sent: list[dict] = []
        self._inbox: queue.Queue = queue.Queue()

    def send(self, text):
        self.sent.append(json.loads(text))

    def recv(self, timeout=None):
        try:
            return self._inbox.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError from None

    def push(self, *messages):
        for message in messages:
            self._inbox.put(json.dumps(message))

    def close(self):
        pass

    def kinds(self):
        return [next(iter(m)) for m in self.sent if "realtimeInput" not in m]


def _events(sock, n):
    return [json.loads(sock.recv()) for _ in range(n)]


def _frames(level, ms):
    """20 ms 16 kHz int16 frames at a constant level."""
    frame = (np.full(320, level, dtype=np.int16)).tobytes()
    return [frame] * (ms // 20)


def _append(sock, frames):
    for frame in frames:
        sock.send(json.dumps({"type": "input_audio_buffer.append",
                              "audio": base64.b64encode(frame).decode("ascii")}))


def _audio(data=b"\x01\x00" * 240):
    return {"serverContent": {"modelTurn": {"parts": [{"inlineData": {
        "mimeType": "audio/pcm;rate=24000", "data": base64.b64encode(data).decode("ascii")}}]}}}


TURN_DONE = {"serverContent": {"turnComplete": True}}


def test_provider_gemini_selects_gemini_live_for_the_call_and_its_rows():
    assert _realtime_seams(VOICE)["connect_fn"] is gemini_realtime.connect
    assert _realtime_seams({"realtime": {"enabled": True}})["connect_fn"] is openai_realtime.connect
    assert _realtime_seams({"realtime": {"enabled": False, "provider": "gemini"}}) == {}
    assert voice_channel_config(VOICE) is not None
    assert _model(VOICE) == "gemini-live-1"


def test_the_grant_carries_the_gemini_key_and_the_whole_live_setup(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-key-0123456789abcdef")
    grant = gemini_realtime.create_session(VOICE)
    assert grant["token"] == "AIza-test-key-0123456789abcdef"
    assert grant["url"].startswith("wss://generativelanguage.googleapis.com/")
    setup = grant["session_update"]["session"]["gemini_setup"]
    assert setup["model"] == "models/gemini-live-1"
    assert setup["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Puck"
    assert setup["realtimeInputConfig"]["automaticActivityDetection"]["silenceDurationMs"] == 450
    assert {d["name"] for d in setup["tools"][0]["functionDeclarations"]} == {
        "ask_hermes", "steer_hermes", "cancel_hermes"}
    assert "inputAudioTranscription" in setup and "outputAudioTranscription" in setup

    sock = GeminiLiveSocket(fake := FakeGemini())
    sock.send(json.dumps(grant["session_update"]))
    assert fake.sent == [{"setup": setup}]
    fake.push({"setupComplete": {}})
    assert _events(sock, 1) == [{"type": "session.updated"}]


def test_missing_gemini_key_is_a_missing_credential(monkeypatch):
    from speech.voice.live_policy import MissingLiveCredential

    monkeypatch.setattr(gemini_realtime, "resolve_gemini_live_api_key", lambda section=None: ("", ""))
    with pytest.raises(MissingLiveCredential):
        gemini_realtime.create_session(VOICE)


def test_end_of_speech_is_the_last_voiced_audio_not_the_detection_offset():
    sock = GeminiLiveSocket(fake := FakeGemini())
    _append(sock, _frames(0, 200) + _frames(4000, 1000) + _frames(0, 800))
    assert fake.sent[0]["realtimeInput"]["audio"]["mimeType"] == "audio/pcm;rate=16000"
    fake.push({"voiceActivity": {"type": "ACTIVITY_START", "audioOffset": "0.360s"}},
              {"serverContent": {"inputTranscription": {"text": "What is the capital of Australia?"}}},
              {"voiceActivity": {"type": "ACTIVITY_END", "audioOffset": "1.950s"}})
    started, stopped, heard = _events(sock, 3)
    assert started["type"] == "input_audio_buffer.speech_started"
    assert stopped["type"] == "input_audio_buffer.speech_stopped"
    assert stopped["audio_end_ms"] == pytest.approx(1200)  # voice ended at 1.2 s, detected at 1.95 s
    assert heard == {"type": "conversation.item.input_audio_transcription.completed",
                     "item_id": stopped["item_id"], "transcript": "What is the capital of Australia?"}


def test_a_spoken_turn_is_one_response_and_a_barge_in_cancels_it():
    sock = GeminiLiveSocket(fake := FakeGemini())
    fake.push({"serverContent": {"outputTranscription": {"text": "That would be "}}}, _audio(),
              {"serverContent": {"outputTranscription": {"text": "Canberra."}}}, TURN_DONE)
    created, said, audio, said2, done = _events(sock, 5)
    rid = created["response"]["id"]
    assert created["type"] == "response.created"
    assert (said["delta"], said2["delta"]) == ("That would be ", "Canberra.")
    assert audio["type"] == "response.output_audio.delta" and audio["response_id"] == rid
    assert done == {"type": "response.done", "response": {"id": rid, "status": "completed", "output": []}}

    fake.push(_audio(), {"voiceActivity": {"type": "ACTIVITY_START", "audioOffset": "9.0s"}},
              {"serverContent": {"interrupted": True}}, TURN_DONE)
    created, _audio_delta, started, done = _events(sock, 4)
    assert started["type"] == "input_audio_buffer.speech_started"
    assert done["response"]["status"] == "cancelled" and done["response"]["id"] == created["response"]["id"]


def test_a_tool_call_runs_once_and_its_output_is_what_the_model_answers():
    sock = GeminiLiveSocket(fake := FakeGemini())
    fake.push({"toolCall": {"functionCalls": [{"id": "c1", "name": "ask_hermes",
                                               "args": {"request": "check my email"}}]}}, TURN_DONE)
    _created, args, done = _events(sock, 3)
    assert args["type"] == "response.function_call_arguments.done"
    assert (args["call_id"], args["name"], json.loads(args["arguments"])) == (
        "c1", "ask_hermes", {"request": "check my email"})
    assert done["response"]["output"] == [{"type": "function_call", "call_id": "c1", "name": "ask_hermes",
                                           "arguments": args["arguments"], "status": "completed"}]

    sock.send(json.dumps({"type": "conversation.item.create", "item": {
        "type": "function_call_output", "call_id": "c1", "output": '{"status": "working"}'}}))
    sock.send(json.dumps({"type": "response.create"}))
    assert fake.kinds() == ["toolResponse"]  # the bare response.create sends nothing more
    assert fake.sent[-1]["toolResponse"]["functionResponses"] == [
        {"id": "c1", "name": "ask_hermes", "response": {"output": '{"status": "working"}'}}]
    fake.push(_audio(), TURN_DONE)
    assert [e["type"] for e in _events(sock, 3)] == ["response.created", "response.output_audio.delta",
                                                    "response.done"]


def test_a_call_completed_silently_keeps_the_models_reply_to_it_unheard():
    sock = GeminiLiveSocket(fake := FakeGemini())
    sock.send(json.dumps({"type": "conversation.item.create", "item": {
        "type": "function_call_output", "call_id": "c9", "output": "not addressed"}}))
    sock.send(json.dumps({"type": "response.cancel"}))
    fake.push(_audio(), {"serverContent": {"outputTranscription": {"text": "Okay!"}}}, TURN_DONE,
              {"voiceActivity": {"type": "ACTIVITY_START", "audioOffset": "3.0s"}}, _audio(), TURN_DONE)
    events = _events(sock, 4)
    assert [e["type"] for e in events] == ["input_audio_buffer.speech_started", "response.created",
                                           "response.output_audio.delta", "response.done"]


def test_exact_speech_is_a_user_turn_that_asks_for_the_line_and_cancel_ends_it_locally():
    sock = GeminiLiveSocket(fake := FakeGemini())
    sock.send(json.dumps(gemini_realtime.read_aloud("Two urgent emails, both from Matt.")))
    content = fake.sent[-1]["clientContent"]
    assert content["turnComplete"] is True
    assert '"Two urgent emails, both from Matt."' in content["turns"][0]["parts"][0]["text"]

    fake.push(_audio())
    _events(sock, 2)
    sock.send(json.dumps({"type": "response.cancel"}))
    done = json.loads(sock.recv())
    assert done["type"] == "response.done" and done["response"]["status"] == "cancelled"
    fake.push(_audio(), TURN_DONE, _audio(), TURN_DONE)  # the cut turn's rest, then a new one
    assert json.loads(sock.recv())["type"] == "response.created"


def test_context_notes_wait_until_the_voice_stops_speaking():
    sock = GeminiLiveSocket(fake := FakeGemini())
    fake.push(_audio())
    _events(sock, 2)
    note = {"type": "conversation.item.create", "item": {"type": "message", "role": "system",
                                                          "content": [{"type": "input_text", "text": "Hermes is 50% done"}]}}
    sock.send(json.dumps(note))
    assert fake.kinds() == []
    fake.push(TURN_DONE)
    _events(sock, 1)
    assert fake.sent[-1] == {"clientContent": {"turns": [{"role": "user", "parts": [
        {"text": "[context] Hermes is 50% done"}]}], "turnComplete": False}}


def test_a_call_on_gemini_hands_off_and_times_the_answer_from_the_end_of_speech(monkeypatch):
    """The shared session on this socket: a question becomes one hand-off and one timing row."""
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-key-0123456789abcdef")
    fake = FakeGemini()
    mics, calls, rows, heard = [], [], [], []

    class Sink:
        def write(self, chunk): pass
        def close(self): pass

    session = GrokVoiceSession(
        voice_channel_config(VOICE), on_transcript=lambda text, _u: heard.append(text),
        on_function_call=lambda name, call_id, args: calls.append((name, call_id, args)),
        on_timing=rows.append, mic_factory=lambda on_frame: mics.append(on_frame) or object(),
        playout_sink_factory=Sink, require_local_audio=False,
        **{**gemini_realtime.session_seams(), "connect_fn": lambda url, token: GeminiLiveSocket(fake)})
    session.start()
    try:
        session.set_armed(True)
        wait_until(lambda: fake.sent and "setup" in fake.sent[0])
        fake.push({"setupComplete": {}})
        for frame in _frames(4000, 600) + _frames(0, 400):
            mics[0](frame)
        wait_until(lambda: sum("realtimeInput" in m for m in fake.sent) >= 40)
        fake.push({"voiceActivity": {"type": "ACTIVITY_START", "audioOffset": "0.0s"}},
                  {"serverContent": {"inputTranscription": {"text": "check my email"}}},
                  {"voiceActivity": {"type": "ACTIVITY_END", "audioOffset": "0.950s"}},
                  _audio(),
                  {"toolCall": {"functionCalls": [{"id": "c1", "name": "ask_hermes",
                                                   "args": {"request": "check my email"}}]}},
                  TURN_DONE)
        wait_until(lambda: calls and rows)
        assert heard == ["check my email"]
        assert calls == [("ask_hermes", "c1", json.dumps({"request": "check my email"}))]
        row = rows[0]
        assert row["answer"] is True and row["status"] == "completed" and row["tools"] == ["ask_hermes"]
        assert row["vad_ms"] is not None and row["vad_ms"] >= 0 and row["first_audio_ms"] is not None
    finally:
        session.stop()
