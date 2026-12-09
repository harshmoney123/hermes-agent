"""A new response that starts while the previous reply's tail is still queued: the tail is not the
new item's audio (it must not stamp first-played, nor count as heard on a barge-in)."""

import asyncio

import pytest

from plugins.platforms.discord import realtime_voice as rv
from tests.gateway.test_discord_realtime_voice import _delta, _session
from tests.waiting import async_wait_until

FRAME = rv.FRAME_48K


def test_previous_items_tail_does_not_fire_first_audio_for_the_new_item():
    src = rv.RealtimeAudioSource()
    fired: list[int] = []
    src.on_first_audio = lambda: fired.append(src.played_bytes)
    src.push(b"\x01" * FRAME * 3)
    src.read()
    assert len(fired) == 1                       # the old item's own first frame
    src.reset_item()                             # next response starts; 2 old frames still queued
    src.read()
    src.read()
    assert len(fired) == 1 and src.played_ms_locked() == 0
    src.push(b"\x02" * FRAME)
    assert src.read() == b"\x02" * FRAME
    assert len(fired) == 2 and src.played_ms_locked() == 20


def test_a_frame_straddling_the_boundary_counts_only_the_new_items_bytes():
    src = rv.RealtimeAudioSource()
    src.push(b"\x01" * (FRAME // 2))
    src.reset_item()
    src.push(b"\x02" * FRAME)
    fired: list[bool] = []
    src.on_first_audio = lambda: fired.append(True)
    src.read()
    assert fired == [True] and src.played_bytes == FRAME // 2


def test_clear_forgets_the_old_tail():
    src = rv.RealtimeAudioSource()
    src.push(b"\x01" * FRAME * 2)
    src.reset_item()
    src.clear()
    src.push(b"\x02" * FRAME)
    src.read()
    assert src.played_bytes == FRAME


@pytest.mark.asyncio
async def test_announce_row_never_reports_negative_playback():
    rows: list = []
    session, src, (ws,) = await _session(rows=rows)
    await ws.push({"type": "response.created"})
    await ws.push(_delta(b"\x10\x00" * 480 * 10))                  # 200 ms reply queued
    await async_wait_until(lambda: src.speaking)
    src.read()
    await ws.push({"type": "response.done", "response": {"status": "completed"}})
    await async_wait_until(lambda: len(rows) == 1)
    await ws.push({"type": "response.created"})                     # an injected notice, old tail still queued
    await asyncio.sleep(0.05)
    for _ in range(3):
        src.read()                                                  # the old tail keeps playing
    await asyncio.sleep(0.05)
    await ws.push(_delta(b"\x20\x00" * 480))
    await asyncio.sleep(0.05)
    while src.speaking:
        src.read()
    await ws.push({"type": "response.done", "response": {"status": "completed"}})
    await async_wait_until(lambda: len(rows) == 2)
    row = rows[1]
    assert row["kind"] == "announce"
    assert row["playback"] is not None and row["playback"] >= 0
    assert row["total"] >= row["first_audio"]
    await session.close()
