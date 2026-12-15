"""Barge-in rows measure every cut: a server-only barge-in (the local detector never armed) still
reports voice onset to cut, and a cut with no heard voice says so (None, not 0)."""

import time
import types

import pytest

from plugins.platforms.discord import realtime_voice as rv
from tests.gateway.test_discord_realtime_voice import LOUD, _delta, _session
from tests.waiting import async_wait_until


@pytest.fixture
def clock(monkeypatch):
    """The session's monotonic clock, advanced by hand (asyncio keeps the real one)."""
    now = [1000.0]
    monkeypatch.setattr(rv, "time", types.SimpleNamespace(monotonic=lambda: now[0], strftime=time.strftime))
    return now


async def _barge_row(ws, rows):
    await ws.push({"type": "input_audio_buffer.speech_started"})
    await async_wait_until(lambda: any(r["kind"] == "barge_in" for r in rows))
    return next(r for r in rows if r["kind"] == "barge_in")


@pytest.mark.asyncio
async def test_voice_that_began_before_the_reply_was_audible_is_still_measured(clock):
    rows: list = []
    session, _src, (ws,) = await _session(rows=rows)
    await ws.push({"type": "response.created"})                        # reply generating, nothing audible
    await async_wait_until(lambda: session._responding)
    for _ in range(3):
        session.feed_pcm48(LOUD)                                       # he starts talking anyway
    clock[0] += 0.4                                                    # server VAD reacts 400 ms later
    barge = await _barge_row(ws, rows)
    assert barge["confirmed"] and not barge["local"]
    assert barge["stop_ms"] == pytest.approx(400, abs=1)
    assert barge["audible"] is False
    await session.close()


@pytest.mark.asyncio
async def test_barge_in_with_no_heard_voice_logs_none_not_zero(clock):
    rows: list = []
    session, src, (ws,) = await _session(rows=rows)
    await ws.push({"type": "response.created"})
    await ws.push(_delta(b"\x10\x00" * 480 * 50))
    await async_wait_until(lambda: src.speaking)
    barge = await _barge_row(ws, rows)                                 # no mic frame reached us
    assert barge["stop_ms"] is None and barge["audible"] is True
    await session.close()


@pytest.mark.asyncio
async def test_stale_voice_from_an_earlier_utterance_is_not_the_onset(clock):
    rows: list = []
    session, _src, (ws,) = await _session(rows=rows)
    session.feed_pcm48(LOUD)                                           # he spoke long before
    clock[0] += 30
    await ws.push({"type": "response.created"})
    await async_wait_until(lambda: session._responding)
    assert (await _barge_row(ws, rows))["stop_ms"] is None
    await session.close()
