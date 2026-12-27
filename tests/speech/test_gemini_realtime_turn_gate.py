"""The smart-turn gate on a Gemini Live call: Google answers every pause by itself, so the socket
holds that reply until the session asks for the answer, and drops it unheard when the user goes on.
Driven through ``GeminiLiveSocket`` over a scripted BidiGenerateContent side, and through the real
``GrokVoiceSession`` with a scripted P(turn complete)."""

from __future__ import annotations

import json
import threading
import time

from tests.waiting import wait_until

from gateway.voice_realtime.calls import voice_channel_config
from speech.voice import gemini_realtime
from speech.voice.gemini_realtime import GeminiLiveSocket
from speech.voice.grok_live_client import GrokVoiceSession
from speech.voice.turn_gate import GateTiming, TurnGate
from tests.speech.test_gemini_realtime_voice import TURN_DONE, VOICE, FakeGemini, _audio, _events, _frames

FAST = GateTiming(min_silence_s=0.05, max_silence_s=0.6, tail_s=0.05, threshold=0.5)
START = {"voiceActivity": {"type": "ACTIVITY_START", "audioOffset": "0.0s"}}
END = {"voiceActivity": {"type": "ACTIVITY_END", "audioOffset": "0.950s"}}
CREATE = json.dumps({"type": "response.create"})


def _held_socket():
    sock = GeminiLiveSocket(fake := FakeGemini())
    sock.send(json.dumps({"type": "session.update", "session": {"gemini_setup": {"model": "m"},
                                                                 "hold_replies": True}}))
    assert fake.sent == [{"setup": {"model": "m"}}], "the hold flag is the socket's, not Google's"
    return sock, fake


class _Reader:
    """The session's receive thread: everything the socket hands up, as it comes."""

    def __init__(self, sock):
        self.events: list[dict] = []
        threading.Thread(target=self._run, args=(sock,), daemon=True).start()

    def _run(self, sock):
        while True:
            self.events.append(json.loads(sock.recv()))

    def types(self, n):
        wait_until(lambda: len(self.events) >= n, what=f"{n} events")
        return [e["type"] for e in self.events[:n]]


def _settled(fake):
    """Every scripted message read, and a beat for the reader to act on the last one."""
    wait_until(lambda: fake._inbox.empty(), what="the scripted messages to be read")
    time.sleep(0.1)  # health: allow HX013 -- a negative check follows: nothing more may surface


def _types(events):
    return [e["type"] for e in events]


def test_without_a_gate_the_call_is_set_up_and_answered_exactly_as_before(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-key-0123456789abcdef")
    seams = gemini_realtime.session_seams(VOICE)  # VOICE has no smart_turn
    assert seams["turn_gate"] is None
    update = seams["mint_fn"](VOICE, None)["session_update"]
    assert update["session"]["hold_replies"] is False
    assert update["session"]["gemini_setup"]["realtimeInputConfig"] == {
        "automaticActivityDetection": {"silenceDurationMs": 450}}

    sock = GeminiLiveSocket(fake := FakeGemini())
    sock.send(json.dumps(update))
    fake.push(START, END, _audio(), TURN_DONE)
    assert _types(_events(sock, 5)) == ["input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped",
                                        "response.created", "response.output_audio.delta", "response.done"]


def test_with_a_gate_server_detection_reports_pauses_after_the_silence_the_gate_hears(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-key-0123456789abcdef")
    gate = TurnGate(lambda window: 1.0, GateTiming(min_silence_s=0.3, tail_s=0.2))
    grant = gemini_realtime.create_session(VOICE, None, gate)
    assert grant["session_update"]["session"]["hold_replies"] is True
    assert grant["session_update"]["session"]["gemini_setup"]["realtimeInputConfig"] == {
        "automaticActivityDetection": {"silenceDurationMs": 200}}


def test_the_reply_to_a_pause_is_held_until_the_session_asks_for_the_answer():
    sock, fake = _held_socket()
    reader = _Reader(sock)
    fake.push(START, END, {"serverContent": {"outputTranscription": {"text": "Canberra."}}}, _audio(), TURN_DONE)
    _settled(fake)
    assert reader.types(2) == ["input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped"]
    assert len(reader.events) == 2, "nothing of the reply reaches the session before it asks"

    sock.send(CREATE)
    reader.types(6)
    created, said, audio, done = reader.events[2:]
    assert created["type"] == "response.created"
    assert said["delta"] == "Canberra." and audio["type"] == "response.output_audio.delta"
    assert done["type"] == "response.done" and done["response"]["status"] == "completed"
    assert {e["response_id"] for e in (said, audio)} == {created["response"]["id"]}


def test_speech_resuming_drops_the_held_reply_unheard_and_the_next_pause_is_answered():
    sock, fake = _held_socket()
    fake.push(START, END, _audio(), START, {"serverContent": {"interrupted": True}}, _audio(), TURN_DONE)
    assert _types(_events(sock, 3)) == ["input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped",
                                        "input_audio_buffer.speech_started"]
    sock.send(CREATE)  # a stale verdict after he went on asks for nothing
    fake.push(END, _audio(), TURN_DONE)
    assert _types(_events(sock, 1)) == ["input_audio_buffer.speech_stopped"]
    sock.send(CREATE)
    assert _types(_events(sock, 3)) == ["response.created", "response.output_audio.delta", "response.done"]


def test_a_verdict_before_the_reply_starts_lets_it_through_as_it_comes():
    sock, fake = _held_socket()
    fake.push(START, END)
    _events(sock, 2)
    sock.send(CREATE)
    fake.push(_audio(), TURN_DONE, _audio(), TURN_DONE)
    events = _events(sock, 3)
    assert _types(events) == ["response.created", "response.output_audio.delta", "response.done"]
    # The answer was given: the model's next turn (unasked, e.g. after a tool output) is not held.
    assert _types(_events(sock, 3)) == ["response.created", "response.output_audio.delta", "response.done"]


def test_a_tool_output_bare_create_is_not_taken_for_the_answer_and_its_reply_is_not_held():
    sock, fake = _held_socket()
    sock.send(json.dumps({"type": "conversation.item.create", "item": {
        "type": "function_call_output", "call_id": "c1", "output": "done"}}))
    sock.send(CREATE)
    assert [next(iter(m)) for m in fake.sent[1:]] == ["toolResponse"]
    fake.push(_audio(), TURN_DONE)
    assert _types(_events(sock, 3)) == ["response.created", "response.output_audio.delta", "response.done"]


def test_a_held_tool_call_runs_only_once_the_answer_is_asked_for():
    sock, fake = _held_socket()
    reader = _Reader(sock)
    fake.push(START, END, {"toolCall": {"functionCalls": [{"id": "c1", "name": "ask_hermes",
                                                           "args": {"request": "check my email"}}]}})
    _settled(fake)
    assert len(reader.events) == 2
    sock.send(CREATE)
    reader.types(4)
    _created, args = reader.events[2:]
    assert args["type"] == "response.function_call_arguments.done" and args["call_id"] == "c1"


def test_a_call_with_the_gate_answers_the_finished_turn_once_and_never_the_pause(monkeypatch):
    """Real session, real socket, scripted verdicts: the mid-sentence pause is judged unfinished and
    its reply is never played; the finished turn gets one reply, timed from the end of speech."""
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-key-0123456789abcdef")
    verdicts = [0.1]
    gate = TurnGate(lambda window: verdicts[0], FAST)
    fake = FakeGemini()
    mics, rows, played = [], [], []

    class Sink:
        def write(self, chunk): played.append(chunk)
        def close(self): pass

    seams = {"mint_fn": lambda cfg, history: gemini_realtime.create_session(cfg, history, gate),
             "connect_fn": lambda url, token: GeminiLiveSocket(fake),
             "speech_event": gemini_realtime.read_aloud, "turn_gate": gate}
    session = GrokVoiceSession(
        voice_channel_config(VOICE), on_transcript=lambda text, _u: None, on_timing=rows.append,
        mic_factory=lambda on_frame: mics.append(on_frame) or object(), playout_sink_factory=Sink,
        require_local_audio=False, **seams)
    session.start()
    try:
        session.set_armed(True)
        wait_until(lambda: fake.sent and "setup" in fake.sent[0], what="the setup")
        assert fake.sent[0]["setup"]["realtimeInputConfig"]["automaticActivityDetection"]["silenceDurationMs"] == 100
        fake.push({"setupComplete": {}})
        wait_until(lambda: session._ready, what="the session config")
        for frame in _frames(4000, 600) + _frames(0, 200):
            mics[0](frame)
        wait_until(lambda: sum("realtimeInput" in m for m in fake.sent) >= 30, what="the audio")
        fake.push(START, END, _audio())  # Google answers the pause by itself
        time.sleep(0.25)  # health: allow HX013 -- the gate judges the pause unfinished at least once
        fake.push(START, {"serverContent": {"interrupted": True}}, TURN_DONE)  # he goes on
        time.sleep(0.7)  # health: allow HX013 -- a negative check: past the gate's longest wait
        assert played == [] and [r for r in rows if r.get("kind") == "turn"] == []

        verdicts[0] = 0.9
        for frame in _frames(4000, 400) + _frames(0, 200):
            mics[0](frame)
        fake.push(END, _audio(), TURN_DONE)
        wait_until(lambda: [r for r in rows if r.get("kind") == "turn"], what="the answer's row")
        turns = [r for r in rows if r.get("kind") == "turn"]
        gated = [r for r in rows if r.get("kind") == "turn_gate"]
        assert len(turns) == 1 and turns[0]["answer"] is True and turns[0]["first_audio_ms"] is not None
        assert len(gated) == 1 and gated[0]["p"] == 0.9
        assert played, "the answer is played"
    finally:
        session.stop()
