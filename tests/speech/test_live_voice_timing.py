"""Per-response timing rows from ``GrokVoiceSession`` (``on_timing``): what voice-latency.jsonl
measures, driven through the local stand-in of the realtime socket."""

from __future__ import annotations

import time

import pytest

from tests.waiting import wait_until

pytest.importorskip("websockets.sync.server")

from speech.voice.grok_live_client import GrokVoiceSession, load_surface_config
from tests.speech.test_grok_live_client import SESSION_UPDATE, _audio, _Mic, _Sink, _StandIn


@pytest.fixture
def standin():
    server = _StandIn()
    yield server
    server.close()


def _connected(standin, rows):
    session = GrokVoiceSession(
        load_surface_config({"greeting": False}),
        mint_fn=lambda voice, history: {"url": standin.url, "token": "eph", "session_update": SESSION_UPDATE},
        on_transcript=lambda text, utterance: None, on_timing=rows.append,
        mic_factory=_Mic, playout_sink_factory=_Sink, require_local_audio=False)
    session.start()
    session.set_armed(True)
    assert standin.connected.wait(5)
    standin.wait_for(lambda e: True)
    standin.push({"type": "session.updated"})
    wait_until(lambda: session._ready, what="the session config")
    return session


def _turn_rows(rows):
    return [r for r in rows if r["kind"] == "turn"]


def test_an_answer_row_times_the_wait_from_the_end_of_speech_to_its_first_audio(standin):
    rows: list[dict] = []
    session = _connected(standin, rows)
    try:
        standin.push({"type": "input_audio_buffer.speech_started", "item_id": "u1"})
        standin.push({"type": "input_audio_buffer.speech_stopped", "item_id": "u1"})
        time.sleep(0.15)  # health: allow HX013 -- the model thinking before it answers
        standin.push({"type": "response.created", "response": {"id": "r1"}})
        time.sleep(0.15)  # health: allow HX013 -- then its first audio
        standin.push({**_audio("a1", 0.1), "response_id": "r1"})
        standin.push({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        wait_until(lambda: _turn_rows(rows), what="the turn row")
        [row] = _turn_rows(rows)
        assert row["answer"] is True and row["status"] == "completed"
        assert 300 <= row["first_audio_ms"] < 2000
        assert 150 <= row["wait_ms"] <= row["first_audio_ms"]
    finally:
        session.stop()


def test_a_reply_cut_before_any_audio_reports_no_first_audio_and_the_barge_in(standin):
    rows: list[dict] = []
    session = _connected(standin, rows)
    try:
        standin.push({"type": "input_audio_buffer.speech_stopped", "item_id": "u1"})
        standin.push({"type": "response.created", "response": {"id": "r1"}})
        standin.push({"type": "input_audio_buffer.speech_started", "item_id": "u2"})  # he goes on
        standin.push({"type": "response.done", "response": {"id": "r1", "status": "cancelled"}})
        wait_until(lambda: _turn_rows(rows), what="the turn row")
        [row] = _turn_rows(rows)
        assert row["status"] == "cancelled" and row["first_audio_ms"] is None
        [barge] = [r for r in rows if r["kind"] == "barge_in"]
        assert barge["before_audio"] is True and barge["heard_ms"] == 0
    finally:
        session.stop()


def test_a_failed_response_row_names_the_servers_error_code(standin):
    rows: list[dict] = []
    session = _connected(standin, rows)
    try:
        session.speak_verbatim("The build passed.")
        standin.wait_for(lambda e: e.get("type") == "conversation.item.create")
        standin.push({"type": "response.created", "response": {"id": "r1"}})
        standin.push({"type": "response.done", "response": {"id": "r1", "status": "failed", "status_details": {
            "type": "failed", "error": {"type": "invalid_request_error", "code": "inference_rate_limit_exceeded"}}}})
        wait_until(lambda: _turn_rows(rows), what="the turn row")
        [row] = _turn_rows(rows)
        assert row == {**row, "answer": False, "status": "failed", "error": "inference_rate_limit_exceeded"}
        assert "barge_in" not in {r["kind"] for r in rows}
    finally:
        session.stop()


def test_the_end_of_speech_is_the_servers_position_less_its_end_of_turn_silence(standin):
    rows: list[dict] = []
    session = GrokVoiceSession(
        load_surface_config({"greeting": False}),
        mint_fn=lambda voice, history: {"url": standin.url, "token": "eph", "session_update": {
            "type": "session.update", "session": {"turn_detection": {"type": "server_vad", "silence_duration_ms": 300}}}},
        on_transcript=lambda text, utterance: None, on_timing=rows.append,
        mic_factory=_Mic, playout_sink_factory=_Sink, require_local_audio=False)
    session.start()
    session.set_armed(True)
    try:
        assert standin.connected.wait(5)
        standin.wait_for(lambda e: True)
        standin.push({"type": "session.updated"})
        wait_until(lambda: session._ready, what="the session config")
        mic = _Mic.opened[-1]
        for _ in range(5):  # 0.5 s of speech, sent now
            mic.on_frame(b"\x01\x00" * 1600)
        standin.wait_for(lambda e: e.get("type") == "input_audio_buffer.append")
        time.sleep(0.4)  # health: allow HX013 -- the server's end-of-turn wait before it reports the end
        # It reports the position it detected the end at: the last word plus its 300 ms of silence.
        standin.push({"type": "input_audio_buffer.speech_stopped", "item_id": "u1", "audio_end_ms": 800})
        standin.push({"type": "response.created", "response": {"id": "r1"}})
        standin.push({**_audio("a1", 0.1), "response_id": "r1"})
        standin.push({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
        wait_until(lambda: _turn_rows(rows), what="the turn row")
        [row] = _turn_rows(rows)
        # Measured from the end of the audio he sent, not from when the server reported it.
        assert 350 <= row["vad_ms"] < 2000
        assert row["first_audio_ms"] >= row["vad_ms"]
    finally:
        session.stop()
