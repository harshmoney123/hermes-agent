"""Realtime talker end-of-turn gate: a mid-sentence pause must not start a reply; a finished one must."""

import time

import pytest

from plugins.platforms.discord import realtime_turn_gate as tg
from plugins.platforms.discord import realtime_voice as rv
from tests.gateway.test_discord_realtime_voice import FakeWS, _delta
from tests.waiting import async_wait_until

FRAME = b"\x00\x10" * (rv.FRAME_48K // 2)


async def _gated(verdicts, rows, **timing):
    """A live session whose gate reads P(complete) from *verdicts* (the last one repeats)."""
    ws = FakeWS()

    async def connect(url, headers):
        return ws

    async def run_tool(name, args):
        return "{}"

    def probability(pcm):
        return verdicts.pop(0) if len(verdicts) > 1 else verdicts[0]

    session = rv.RealtimeVoiceSession(5, {"record": False}, api_key="k", source=rv.RealtimeAudioSource(),
                                      run_tool=run_tool, connect=connect, log_row=rows.append)
    session.turn_gate = tg.TurnGate(probability, {"min_silence_s": 0.05, "step_s": 0.03, "max_silence_s": 0.4, **timing})
    assert await session.start(wait_s=2)
    return session, ws


def _asks(ws) -> int:
    return ws.types().count("response.create")


async def _says(ws, item, text=""):
    await ws.push({"type": "input_audio_buffer.speech_started", "item_id": item})
    await ws.push({"type": "input_audio_buffer.speech_stopped", "item_id": item})
    if text:
        await ws.push({"type": "conversation.item.input_audio_transcription.completed", "item_id": item,
                       "transcript": text})


@pytest.mark.asyncio
async def test_finished_turn_is_answered_early_and_server_vad_no_longer_replies():
    rows: list[dict] = []
    session, ws = await _gated([0.98], rows, max_silence_s=5)
    vad = ws.sent[0]["session"]["audio"]["input"]["turn_detection"]
    assert vad["create_response"] is False and vad["interrupt_response"] is True and vad["silence_duration_ms"] == 50
    await _says(ws, "u1", "What's next?")
    await async_wait_until(lambda: _asks(ws) == 1)
    await ws.push({"type": "response.created"})
    await ws.push(_delta(b"\x10\x00" * 480))
    await ws.push({"type": "response.done", "response": {"status": "completed"}})
    await async_wait_until(lambda: rows)
    assert rows[0]["eot"] == 0.98 and rows[0]["user"] == "What's next?" and not rows[0]["interrupted"]
    await session.close()


@pytest.mark.asyncio
async def test_pause_mid_sentence_starts_no_reply_and_the_turn_keeps_all_his_words():
    rows: list[dict] = []
    session, ws = await _gated([0.01], rows, max_silence_s=5)
    await _says(ws, "u1")
    await async_wait_until(lambda: session._hold == "judging")
    assert not session._idle()  # nor may an announcement fill the pause
    session.turn_gate._probability = lambda pcm: 0.95
    await _says(ws, "u2", "and read the summary?")
    await ws.push({"type": "conversation.item.input_audio_transcription.completed", "item_id": "u1",
                   "transcript": "Can you open the report"})  # transcripts land out of order
    await async_wait_until(lambda: _asks(ws) == 1)
    await ws.push({"type": "response.created"})
    await ws.push({"type": "response.done", "response": {"status": "completed"}})
    await async_wait_until(lambda: rows)
    assert [r["kind"] for r in rows] == ["turn"]  # no phantom turn, no barge-in
    assert rows[0]["user"] == "Can you open the report and read the summary?"
    await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", [False, True])
async def test_unsure_or_broken_model_still_answers(broken):
    def probability(pcm):
        if broken:
            raise RuntimeError("onnx")
        return 0.02

    asked: list = []

    async def respond(p):
        asked.append((time.monotonic(), p))

    gate = tg.TurnGate(probability, {"step_s": 0.03, "max_silence_s": 0.3})
    start = time.monotonic()
    gate.judge(start, respond)
    await async_wait_until(lambda: asked)
    waited_out = asked[0][0] - start >= 0.28
    assert (asked[0][1], waited_out) == ((None, False) if broken else (0.02, True))


@pytest.mark.asyncio
async def test_reply_asked_for_just_before_he_speaks_on_is_cancelled_unheard():
    rows: list[dict] = []
    session, ws = await _gated([0.99], rows)
    await _says(ws, "u1")
    await async_wait_until(lambda: _asks(ws) == 1)
    session.turn_gate._probability = lambda pcm: 0.0
    await ws.push({"type": "input_audio_buffer.speech_started", "item_id": "u2"})
    await ws.push({"type": "response.created"})
    await ws.push(_delta(b"\x10\x00" * 480))
    await async_wait_until(lambda: "response.cancel" in ws.types())
    await ws.push({"type": "response.done", "response": {"status": "cancelled"}})
    await async_wait_until(lambda: not session._ignoring)
    assert not session.source.speaking and not rows
    await ws.push({"type": "input_audio_buffer.speech_stopped", "item_id": "u2"})  # his turn is still answered
    await async_wait_until(lambda: _asks(ws) == 2)
    await ws.push({"type": "response.created"})
    await ws.push(_delta(b"\x10\x00" * 480, item="item_2"))
    await async_wait_until(lambda: session.source.speaking)
    await session.close()


@pytest.mark.asyncio
async def test_echo_rejected_while_judging_asks_for_nothing_and_drops_nothing():
    session, ws = await _gated([0.0], [], max_silence_s=5)
    await ws.push({"type": "response.created"})
    await ws.push(_delta(b"\x10\x00" * 24000))
    await ws.push({"type": "response.output_audio_transcript.delta", "delta": "the weekly report is still in review"})
    await async_wait_until(lambda: session._spoken and session.source.speaking)
    await _says(ws, "e1", "the weekly report is still in review")
    await async_wait_until(lambda: "conversation.item.delete" in ws.types())
    assert session._hold == "" and session._drop_echo_until == 0.0 and _asks(ws) == 0
    await session.close()


def test_window_keeps_eight_seconds_and_fills_quiet_gaps(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(tg.time, "monotonic", lambda: now[0])
    gate = tg.TurnGate(lambda pcm: 0.0)
    gate.feed(FRAME)
    now[0] += 1.0
    gate.feed(FRAME)  # Discord sent nothing for a second
    now[0] += 0.5
    heard = gate._window()
    assert len(heard) == 2 * len(FRAME) + int(1.5 * 48000) * 4 and heard.startswith(FRAME)
    for _ in range(600):
        now[0] += 0.02
        gate.feed(FRAME)
    assert len(gate._window()) == tg._WINDOW_BYTES


@pytest.mark.parametrize("voice, realtime, gated", [
    ({"smart_turn": {"enabled": True}}, {}, True),
    ({"smart_turn": {"enabled": True}}, {"smart_turn": {"threshold": 0.9}}, True),
    ({"smart_turn": {"enabled": True}}, {"smart_turn": False}, False),
    ({"smart_turn": {"enabled": True}}, {"turn_detection": "semantic_vad"}, False),
    ({"smart_turn": {"enabled": False}}, {}, False),
])
def test_gate_follows_the_smart_turn_setting(monkeypatch, voice, realtime, gated):
    from plugins.platforms.discord import voice_smart_turn

    class Model:
        def probability_pcm48(self, pcm):
            return 0.0

    monkeypatch.setattr(voice_smart_turn, "load_smart_turn", lambda cfg: Model() if cfg.get("enabled") else None)
    gate = tg.build_turn_gate(voice, realtime)
    assert (gate is not None) is gated
    if realtime.get("smart_turn"):
        assert gate.threshold == 0.9
