"""Realtime talker after a barge-in: events the server had already sent for the cut response
(audio deltas, transcript) land after ``speech_started`` and must neither play nor be credited
to his new utterance (12-09 rows: first_audio -1186/-1308 ms, the cut reply's words as the answer)."""

import asyncio
import base64

import pytest

from plugins.platforms.discord import realtime_voice as rv
from tests.gateway.test_discord_realtime_voice import _session
from tests.waiting import async_wait_until

QUIET = b"\x00" * rv.FRAME_48K


def _delta(pcm24: bytes, *, item: str, resp: str) -> dict:
    return {"type": "response.output_audio.delta", "item_id": item, "response_id": resp,
            "delta": base64.b64encode(pcm24).decode()}


async def _cut_reply_a(ws, src) -> None:
    await ws.push({"type": "response.created", "response": {"id": "resp_A"}})
    await ws.push(_delta(b"\x10\x00" * 480 * 10, item="item_A", resp="resp_A"))
    await async_wait_until(lambda: src.speaking)
    src.read()
    await ws.push({"type": "input_audio_buffer.speech_started"})              # he cuts in
    await async_wait_until(lambda: "conversation.item.truncate" in ws.types())


@pytest.mark.asyncio
async def test_cut_replys_in_flight_audio_is_not_played_after_the_barge_in():
    session, src, (ws,) = await _session(cfg={"record": False})
    await _cut_reply_a(ws, src)
    await ws.push(_delta(b"\x30\x00" * 480 * 5, item="item_A", resp="resp_A"))  # already on the wire
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await ws.push({"type": "response.created", "response": {"id": "resp_B"}})
    await ws.push(_delta(b"\x20\x00" * 480, item="item_B", resp="resp_B"))
    await async_wait_until(lambda: src.speaking)
    assert src.read() == b"\x20\x00" * (rv.FRAME_48K // 2)                    # his answer, not the cut tail
    assert src.read() == QUIET
    await session.close()


@pytest.mark.asyncio
async def test_new_turn_is_timed_and_worded_from_its_own_reply_not_the_cut_one():
    rows: list = []
    session, src, (ws,) = await _session(rows=rows, cfg={"record": False})
    await _cut_reply_a(ws, src)
    await ws.push(_delta(b"\x30\x00" * 480 * 5, item="item_A", resp="resp_A"))
    await ws.push({"type": "response.output_audio_transcript.done", "item_id": "item_A",
                   "response_id": "resp_A", "transcript": "The cut reply."})
    await asyncio.sleep(0.05)                                                 # he is still talking
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await ws.push({"type": "response.created", "response": {"id": "resp_B"}})
    await ws.push(_delta(b"\x20\x00" * 480, item="item_B", resp="resp_B"))
    await ws.push({"type": "response.done", "response": {"id": "resp_B", "status": "completed"}})
    await async_wait_until(lambda: any(r.get("kind") == "turn" and r.get("speech") is not None for r in rows))
    answer = next(r for r in rows if r.get("kind") == "turn" and r.get("speech") is not None)
    assert answer["first_audio"] is not None and answer["first_audio"] >= 0   # 12-09: -1186 ms
    assert answer["assistant"] != "The cut reply."
    await session.close()


@pytest.mark.asyncio
async def test_a_later_reply_of_the_same_response_id_scheme_still_plays_without_a_cut():
    session, src, (ws,) = await _session(cfg={"record": False})
    await ws.push({"type": "response.created", "response": {"id": "resp_A"}})
    await ws.push(_delta(b"\x10\x00" * 480, item="item_A", resp="resp_A"))
    await async_wait_until(lambda: src.speaking)
    assert src.read() == b"\x10\x00" * (rv.FRAME_48K // 2)
    await session.close()
