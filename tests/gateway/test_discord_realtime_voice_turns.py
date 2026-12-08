"""Realtime talker turn accounting across a barge-in: the cut reply's own ``response.done``
(status ``cancelled``) lands after his new utterance began and must not close that new turn."""

import pytest

from tests.gateway.test_discord_realtime_voice import _delta, _session
from tests.waiting import async_wait_until


async def _barge_in_then_answer(ws, src, *, cancelled_done: dict) -> None:
    await ws.push({"type": "input_audio_buffer.speech_started"})
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await ws.push({"type": "response.created", "response": {"id": "resp_A"}})
    await ws.push(_delta(b"\x10\x00" * 480 * 10, item="item_A"))
    await async_wait_until(lambda: src.speaking)
    src.read()
    await ws.push({"type": "input_audio_buffer.speech_started"})     # he cuts in
    await ws.push(cancelled_done)                                     # the server's cancel of resp_A
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await ws.push({"type": "response.created", "response": {"id": "resp_B"}})
    await ws.push(_delta(b"\x20\x00" * 480, item="item_B"))
    await ws.push({"type": "response.done", "response": {"id": "resp_B", "status": "completed"}})


@pytest.mark.asyncio
@pytest.mark.parametrize("done", [
    {"type": "response.done", "response": {"id": "resp_A", "status": "cancelled"}},
    {"type": "response.done", "response": {"status": "cancelled"}},   # no id (beta surface)
])
async def test_cut_replys_cancel_does_not_close_the_new_utterance(done):
    rows: list = []
    session, src, (ws,) = await _session(rows=rows, cfg={"record": False})
    await _barge_in_then_answer(ws, src, cancelled_done=done)
    await async_wait_until(lambda: any(r.get("kind") == "turn" and r["interrupted"] is False for r in rows))
    turns = [r for r in rows if r.get("kind") in ("turn", "announce")]
    assert [(r["kind"], r["interrupted"]) for r in turns] == [("turn", True), ("turn", False)]
    answer = turns[1]
    assert answer["speech"] is not None and answer["first_audio"] is not None  # measured from his speech
    await session.close()


@pytest.mark.asyncio
async def test_no_phantom_interrupted_row_per_barge_in():
    rows: list = []
    session, src, (ws,) = await _session(rows=rows, cfg={"record": False})
    await _barge_in_then_answer(
        ws, src, cancelled_done={"type": "response.done", "response": {"id": "resp_A", "status": "cancelled"}})
    await async_wait_until(lambda: any(r.get("interrupted") is False and r.get("kind") == "turn" for r in rows))
    empty = [r for r in rows if r.get("kind") == "turn" and r["interrupted"]
             and r["speech"] is None and r["first_audio"] is None and not r["assistant"]]
    assert empty == []
    await session.close()


@pytest.mark.asyncio
async def test_cancel_of_the_turns_own_reply_still_marks_it_interrupted():
    rows: list = []
    session, _src, (ws,) = await _session(rows=rows, cfg={"record": False})
    await ws.push({"type": "input_audio_buffer.speech_started"})
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await ws.push({"type": "response.created", "response": {"id": "resp_A"}})
    await ws.push({"type": "response.done", "response": {"id": "resp_A", "status": "cancelled"}})
    await async_wait_until(lambda: any(r.get("kind") == "turn" for r in rows))
    assert [r["interrupted"] for r in rows if r.get("kind") == "turn"] == [True]
    await session.close()
