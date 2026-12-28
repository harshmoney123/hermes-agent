"""The smart-turn end-of-turn gate on a live call (``GrokVoiceSession(turn_gate=...)``): a pause the
model judges unfinished starts no reply, and every gated answer is still asked for and timed. Driven
through the local stand-in of the realtime socket with a scripted P(turn complete)."""

from __future__ import annotations

import time

import pytest

from tests.waiting import wait_until

pytest.importorskip("websockets.sync.server")

from speech.voice import openai_realtime
from speech.voice.grok_live_client import GrokVoiceSession, load_surface_config
from speech.voice.turn_gate import GateTiming, TurnGate, load_turn_gate
from tests.speech.test_grok_live_client import SESSION_UPDATE, _audio, _Mic, _Sink, _StandIn

FAST = GateTiming(min_silence_s=0.05, max_silence_s=0.6, tail_s=0.05, threshold=0.5)


@pytest.fixture
def standin():
    server = _StandIn()
    yield server
    server.close()


class _Verdicts:
    """P(turn complete) per call, the last value repeating; an exception is raised, not returned."""

    def __init__(self, *values):
        self.values = list(values)
        self.windows: list[bytes] = []

    def __call__(self, window: bytes) -> float:
        self.windows.append(window)
        value = self.values.pop(0) if len(self.values) > 1 else self.values[0]
        if isinstance(value, Exception):
            raise value
        return value


def _connected(standin, gate, rows):
    session = GrokVoiceSession(
        load_surface_config({"greeting": False}),
        mint_fn=lambda voice, history: {"url": standin.url, "token": "eph", "session_update": SESSION_UPDATE},
        on_transcript=lambda text, utterance: None, on_timing=rows.append, turn_gate=gate,
        mic_factory=_Mic, playout_sink_factory=_Sink, require_local_audio=False)
    session.start()
    session.set_armed(True)
    assert standin.connected.wait(5)
    standin.wait_for(lambda e: True)
    standin.push({"type": "session.updated"})
    wait_until(lambda: session._ready, what="the session config")
    return session


def _creates(standin):
    return [e for e in standin.received if e.get("type") == "response.create"]


def test_a_pause_judged_unfinished_starts_no_reply_and_the_finished_turn_gets_exactly_one(standin):
    rows: list[dict] = []
    verdicts = _Verdicts(0.1)
    session = _connected(standin, TurnGate(verdicts, FAST), rows)
    try:
        mic = _Mic.opened[-1]
        for _ in range(5):
            mic.on_frame(b"\x01\x00" * 1600)
        standin.wait_for(lambda e: e.get("type") == "input_audio_buffer.append")
        standin.push({"type": "input_audio_buffer.speech_started", "item_id": "u1"})
        standin.push({"type": "input_audio_buffer.speech_stopped", "item_id": "u1"})
        wait_until(lambda: verdicts.windows, what="the gate to judge the pause")
        assert verdicts.windows[0], "the gate judges the audio the server received"
        standin.push({"type": "input_audio_buffer.speech_started", "item_id": "u2"})  # he goes on
        time.sleep(0.8)  # health: allow HX013 -- a negative check: past the gate's longest wait, still no reply
        assert _creates(standin) == []

        verdicts.values = [0.9]
        standin.push({"type": "input_audio_buffer.speech_stopped", "item_id": "u2"})
        standin.wait_for(lambda e: e.get("type") == "response.create")
        time.sleep(0.3)  # health: allow HX013 -- a negative check: one answer, not one per pause
        assert len(_creates(standin)) == 1
        [gated] = [r for r in rows if r["kind"] == "turn_gate"]
        assert gated["p"] == 0.9
    finally:
        session.stop()


def test_a_gated_answer_is_timed_from_the_end_of_speech(standin):
    rows: list[dict] = []
    session = _connected(standin, TurnGate(_Verdicts(0.9), FAST), rows)
    try:
        standin.push({"type": "input_audio_buffer.speech_started", "item_id": "u1"})
        standin.push({"type": "input_audio_buffer.speech_stopped", "item_id": "u1"})
        standin.wait_for(lambda e: e.get("type") == "response.create")
        standin.push({"type": "response.created", "response": {"id": "r1"}})
        standin.push({**_audio("a1", 0.1), "response_id": "r1"})
        standin.push({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        wait_until(lambda: [r for r in rows if r["kind"] == "turn"], what="the turn row")
        [row] = [r for r in rows if r["kind"] == "turn"]
        assert row["answer"] is True
        assert row["vad_ms"] is not None and row["first_audio_ms"] is not None
        assert row["first_audio_ms"] >= row["wait_ms"] >= 50  # includes the gate's wait
    finally:
        session.stop()


def test_a_model_that_fails_still_gets_the_user_an_answer(standin):
    rows: list[dict] = []
    session = _connected(standin, TurnGate(_Verdicts(RuntimeError("onnx broke")), FAST), rows)
    try:
        standin.push({"type": "input_audio_buffer.speech_started", "item_id": "u1"})
        standin.push({"type": "input_audio_buffer.speech_stopped", "item_id": "u1"})
        standin.wait_for(lambda e: e.get("type") == "response.create", timeout=2.0)
        assert [r["p"] for r in rows if r["kind"] == "turn_gate"] == [None]
    finally:
        session.stop()


def test_an_unsure_model_still_answers_at_the_longest_wait(standin):
    rows: list[dict] = []
    session = _connected(standin, TurnGate(_Verdicts(0.2), FAST), rows)
    try:
        standin.push({"type": "input_audio_buffer.speech_started", "item_id": "u1"})
        standin.push({"type": "input_audio_buffer.speech_stopped", "item_id": "u1"})
        standin.wait_for(lambda e: e.get("type") == "response.create", timeout=2.0)
        [gated] = [r for r in rows if r["kind"] == "turn_gate"]
        assert gated["waited_ms"] >= 550
    finally:
        session.stop()


def _detection(update):
    return update["session"]["audio"]["input"]["turn_detection"]


def test_the_server_answers_by_itself_only_without_a_gate():
    section = {"silence_duration_ms": 500}
    plain = _detection(openai_realtime.build_session_update(section))
    assert plain["create_response"] is True and plain["silence_duration_ms"] == 500
    gated = _detection(openai_realtime.build_session_update(section, gate=TurnGate(_Verdicts(0.9), FAST)))
    assert gated["create_response"] is False and gated["silence_duration_ms"] == 50
    assert gated["interrupt_response"] is True


def test_a_missing_or_disabled_model_leaves_the_call_on_server_turns(tmp_path):
    missing = {"smart_turn": {"enabled": True, "model_path": str(tmp_path / "absent.onnx")}}
    assert load_turn_gate(missing) is None
    broken = tmp_path / "broken.onnx"
    broken.write_bytes(b"not a model")
    assert load_turn_gate({"smart_turn": {"enabled": True, "model_path": str(broken)}}) is None
    assert load_turn_gate({"smart_turn": {"enabled": False, "model_path": str(broken)}}) is None
    assert load_turn_gate({"smart_turn": {"enabled": True, "model_path": str(broken)},
                           "realtime": {"smart_turn": False}}) is None
    seams = openai_realtime.session_seams({**missing, "realtime": {"enabled": True}})
    assert seams["turn_gate"] is None


def test_realtime_timing_is_its_own_not_the_classic_pipelines(tmp_path, monkeypatch):
    from speech.voice import turn_gate

    model = tmp_path / "smart-turn.onnx"
    model.write_bytes(b"stand-in")
    monkeypatch.setattr(turn_gate, "SmartTurnModel", lambda path, threads: _Verdicts(0.9))
    classic = {"enabled": True, "model_path": str(model), "threshold": 0.5, "max_silence_s": 1.5}
    gate = load_turn_gate({"smart_turn": classic})
    assert gate is not None and gate.timing == GateTiming()
    assert (gate.timing.threshold, gate.timing.max_silence_s) == (0.7, 1.2)
    tuned = load_turn_gate({"smart_turn": classic, "realtime": {"smart_turn": {"max_silence_s": 0.9}}})
    assert tuned is not None and tuned.timing.max_silence_s == 0.9 and tuned.timing.threshold == 0.7


def test_the_verdict_hears_the_speech_and_tail_s_of_silence_however_late_the_pause_is_reported():
    """A long silence reads as a finished turn to the model, so the window ends ``tail_s`` after the
    speech, not at the newest audio a late ``speech_stopped`` finds sent."""
    verdicts = _Verdicts(0.2)
    gate = TurnGate(verdicts, GateTiming(min_silence_s=0.05, max_silence_s=0.3, tail_s=0.1, threshold=0.5))
    speech, quiet = b"\x10\x00" * 320, b"\x00\x00" * 320
    for _ in range(25):
        gate.feed(speech)
    speech_end = time.monotonic()
    gate.feed(quiet)  # inside the tail: heard
    time.sleep(0.2)  # health: allow HX013 -- silence sent after the tail must not reach the model
    for _ in range(40):
        gate.feed(quiet)
    answers: list = []
    gate.judge(speech_end, lambda p, waited: answers.append((p, waited)))
    wait_until(lambda: answers, what="the verdict")
    [window] = verdicts.windows
    assert window == speech * 25 + quiet, "the speech and its tail, not the silence after"
    assert answers[0][0] == 0.2 and answers[0][1] >= 0.3, "unsure: answered at the longest wait, once"


def test_at_the_longest_wait_voice_sent_since_the_pause_holds_the_answer_for_the_server():
    """He went on just before the longest wait, and the server has not said so yet: no answer goes
    out unless the server's ``speech_started`` stays away for the whole grace."""
    timing = GateTiming(min_silence_s=0.05, max_silence_s=0.2, tail_s=0.05, threshold=0.5)
    speech, quiet = b"\x10\x05" * 320, b"\x00\x00" * 320
    resumed = TurnGate(_Verdicts(0.1), timing)
    answers: list = []
    resumed.feed(speech)
    end = time.monotonic()
    resumed.judge(end, lambda p, waited: answers.append(waited))
    time.sleep(0.1)  # health: allow HX013 -- he resumes after the tail, before the longest wait
    resumed.feed(speech)
    time.sleep(0.4)  # health: allow HX013 -- the server's speech_started is late: still no answer
    assert answers == []
    resumed.cancel()  # speech_started arrives
    time.sleep(0.3)  # health: allow HX013 -- a negative check: the cancelled verdict never answers
    assert answers == []

    quiet_room = TurnGate(_Verdicts(0.1), timing)
    quiet_room.feed(speech)
    end = time.monotonic()
    quiet_room.judge(end, lambda p, waited: answers.append(waited))
    time.sleep(0.1)  # health: allow HX013 -- only silence after the pause
    quiet_room.feed(quiet)
    wait_until(lambda: answers, what="the answer at the longest wait")
    assert answers[0] < 0.45, "silence after the pause: no grace"


_LOUD, _QUIET = b"\xb8\x0b" * 320, b"\x00\x00" * 320  # 20 ms frames: voice (RMS 3000) and silence


def _judged_window(gate, verdicts, reported):
    answers: list = []
    gate.judge(reported, lambda p, waited: answers.append(p))
    wait_until(lambda: answers, what="the verdict")
    [window] = verdicts.windows
    return window


def test_a_server_end_reported_after_the_last_word_is_judged_from_the_last_word():
    """Azure's end of speech lands 160-210 ms after the last word: the window still ends ``tail_s``
    after the last voiced frame, so a sentence cut mid-phrase is not judged on extra silence."""
    verdicts = _Verdicts(0.9)
    gate = TurnGate(verdicts, GateTiming(min_silence_s=0.05, max_silence_s=0.3, tail_s=0.1, threshold=0.5))
    for _ in range(10):
        gate.feed(_LOUD)
    gate.feed(_QUIET)  # inside the tail: heard
    time.sleep(0.15)  # health: allow HX013 -- keep-alive silence after the tail, before the server's late end
    gate.feed(_QUIET)
    time.sleep(0.05)  # health: allow HX013 -- the server's end comes 0.2 s after the last word
    assert _judged_window(gate, verdicts, time.monotonic()) == _LOUD * 10 + _QUIET


def test_voice_after_the_server_end_is_not_taken_for_the_end_of_speech():
    """He went on after the reported end: the gate judges the pause the server reported, not the new words."""
    verdicts = _Verdicts(0.9)
    gate = TurnGate(verdicts, GateTiming(min_silence_s=0.05, max_silence_s=0.3, tail_s=0.05, threshold=0.5))
    for _ in range(10):
        gate.feed(_LOUD)
    time.sleep(0.1)  # health: allow HX013 -- the pause
    gate.feed(_QUIET)
    reported = time.monotonic()
    time.sleep(0.02)  # health: allow HX013 -- his next words are sent after the reported end
    gate.feed(_LOUD)
    window = _judged_window(gate, verdicts, reported)
    assert window == _LOUD * 10, "the words before the pause, not the ones after it"


def test_a_last_word_long_before_the_server_end_leaves_the_server_end_standing():
    """A voiced frame more than the lookback before the reported end is a tail too quiet to measure,
    not the end: the server's end stands and the quiet tail stays in the window."""
    verdicts = _Verdicts(0.9)
    gate = TurnGate(verdicts, GateTiming(min_silence_s=0.05, max_silence_s=0.3, tail_s=0.05, threshold=0.5))
    gate.feed(_LOUD)
    time.sleep(0.5)  # health: allow HX013 -- longer than the gate looks back from the server's end
    soft = b"\x20\x00" * 320
    gate.feed(soft)
    window = _judged_window(gate, verdicts, time.monotonic())
    assert window == _LOUD + soft
