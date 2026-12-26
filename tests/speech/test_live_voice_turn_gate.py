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

FAST = GateTiming(min_silence_s=0.05, max_silence_s=0.6, step_s=0.05, threshold=0.5)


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
