"""A realtime turn row carries Harsha's words: input transcription lands after the reply's
``response.done``, so the row waits (bounded) for the transcript of that turn's own input item."""

import asyncio

import pytest

from tests.gateway.test_discord_realtime_voice import _delta, _session
from tests.waiting import async_wait_until


async def _turn(ws, item: str, resp: str) -> None:
    await ws.push({"type": "input_audio_buffer.speech_started", "item_id": item})
    await ws.push({"type": "input_audio_buffer.speech_stopped", "item_id": item})
    await ws.push({"type": "response.created", "response": {"id": resp}})
    await ws.push(_delta(b"\x10\x00" * 480, item=f"out_{item}"))
    await ws.push({"type": "response.done", "response": {"id": resp, "status": "completed"}})


def _transcript(item: str, text: str) -> dict:
    return {"type": "conversation.item.input_audio_transcription.completed", "item_id": item, "transcript": text}


@pytest.mark.asyncio
async def test_row_carries_a_transcript_that_lands_after_response_done():
    rows: list = []
    session, _src, (ws,) = await _session(rows=rows, cfg={"record": False})
    await _turn(ws, "in_1", "resp_1")
    await ws.push(_transcript("in_1", "what's on my calendar"))
    await async_wait_until(lambda: any(r.get("kind") == "turn" for r in rows))
    turns = [r for r in rows if r.get("kind") == "turn"]
    assert len(turns) == 1 and turns[0]["user"] == "what's on my calendar"
    assert turns[0]["first_audio"] is not None
    await session.close()


@pytest.mark.asyncio
async def test_a_late_transcript_goes_to_its_own_turn_not_the_next_one():
    rows: list = []
    session, _src, (ws,) = await _session(rows=rows, cfg={"record": False})
    await _turn(ws, "in_1", "resp_1")
    await ws.push({"type": "input_audio_buffer.speech_started", "item_id": "in_2"})  # he speaks again
    await ws.push(_transcript("in_1", "first question"))
    await ws.push({"type": "input_audio_buffer.speech_stopped", "item_id": "in_2"})
    await ws.push({"type": "response.created", "response": {"id": "resp_2"}})
    await ws.push(_delta(b"\x20\x00" * 480, item="out_in_2"))
    await ws.push({"type": "response.done", "response": {"id": "resp_2", "status": "completed"}})
    await ws.push(_transcript("in_2", "second question"))
    await async_wait_until(lambda: len([r for r in rows if r.get("kind") == "turn"]) == 2)
    assert [r["user"] for r in rows if r.get("kind") == "turn"] == ["first question", "second question"]
    await session.close()


@pytest.mark.asyncio
async def test_a_missing_transcript_still_writes_the_row_after_the_wait():
    rows: list = []
    session, _src, (ws,) = await _session(rows=rows, cfg={"record": False, "transcript_wait_s": 0.2})
    await _turn(ws, "in_1", "resp_1")
    await async_wait_until(lambda: any(r.get("kind") == "turn" for r in rows), timeout=3)
    assert [r["user"] for r in rows if r.get("kind") == "turn"] == [""]
    await session.close()


@pytest.mark.asyncio
async def test_close_flushes_a_row_still_waiting_for_its_transcript():
    rows: list = []
    session, _src, (ws,) = await _session(rows=rows, cfg={"record": False, "transcript_wait_s": 60})
    await _turn(ws, "in_1", "resp_1")
    await async_wait_until(lambda: ws._inbox.empty())
    await asyncio.sleep(0.05)  # let response.done finish its handler
    await session.close()
    assert len([r for r in rows if r.get("kind") == "turn"]) == 1, rows
