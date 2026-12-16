"""Preemptive replies: generated while smart-turn is unsure, unheard and without effect until he is done."""

import pytest

from plugins.platforms.discord import realtime_turn_gate as tg
from plugins.platforms.discord import realtime_voice as rv
from tests.gateway.test_discord_realtime_voice import FakeWS, _delta
from tests.waiting import async_wait_until


class _Line:
    """A live session on a scripted socket; ``p`` is what smart-turn currently says."""

    def __init__(self) -> None:
        self.ws, self.rows, self.tools, self.p = FakeWS(), [], [], 0.2

    async def open(self, **timing):
        async def connect(url, headers):
            return self.ws

        async def run_tool(name, args):
            self.tools.append(name)
            return "{}"

        self.session = rv.RealtimeVoiceSession(5, {"record": False}, api_key="k", source=rv.RealtimeAudioSource(),
                                               run_tool=run_tool, connect=connect, log_row=self.rows.append)
        self.session.turn_gate = tg.TurnGate(lambda pcm: self.p, {"min_silence_s": 0.02, "step_s": 0.02,
                                                                  "max_silence_s": 30, **timing})
        assert await self.session.start(wait_s=2)
        return self

    def asks(self) -> list[dict]:
        return [e for e in self.ws.sent if e["type"] == "response.create"]

    def deleted(self) -> list[str]:
        return [e["item_id"] for e in self.ws.sent if e["type"] == "conversation.item.delete"]

    async def pauses(self, item: str, asks: int) -> None:
        await self.ws.push({"type": "input_audio_buffer.speech_started", "item_id": item})
        await self.ws.push({"type": "input_audio_buffer.speech_stopped", "item_id": item})
        await async_wait_until(lambda: len(self.asks()) == asks)

    async def created(self, rid: str) -> None:
        await self.ws.push({"type": "response.created", "response": {
            "id": rid, "metadata": (self.asks()[-1].get("response") or {}).get("metadata")}})

    async def replies(self, rid: str, *, tool: bool = False, status: str = "completed") -> None:
        await self.created(rid)
        await self.ws.push({"type": "response.output_item.added", "response_id": rid, "item": {"id": f"{rid}-msg"}})
        await self.ws.push({**_delta(b"\x10\x00" * 480, item=f"{rid}-msg"), "response_id": rid})
        if tool:
            await self.ws.push({"type": "response.function_call_arguments.done", "response_id": rid,
                                "name": "ask_hermes", "call_id": "c1", "arguments": "{}"})
        await self.ws.push({"type": "response.done", "response": {"id": rid, "status": status}})

    async def settled(self) -> None:
        """Everything pushed so far has been handled."""
        await async_wait_until(lambda: self.ws._inbox.empty())


@pytest.mark.asyncio
async def test_reply_generated_during_the_wait_is_unheard_then_plays_the_moment_he_is_done():
    line = await _Line().open()
    await line.pauses("u1", asks=1)
    await line.replies("r1", tool=True)
    await line.settled()
    assert line.session._hold == "judging"
    assert not line.session.source.speaking and not line.tools and not line.rows and not line.session._idle()
    line.p = 0.9
    await async_wait_until(lambda: line.rows and line.tools == ["ask_hermes"])
    assert line.session.source.speaking
    row = line.rows[0]
    assert row["early"] == 1 and row["lead"] > 0 and row["first_audio"] < row["lead"] and not row["interrupted"]
    assert not line.deleted()
    await line.session.close()


@pytest.mark.asyncio
async def test_reply_that_finished_while_held_is_logged_as_heard():
    line = await _Line().open()
    await line.pauses("u1", asks=1)
    await line.replies("r1")
    await line.settled()
    line.p = 0.9
    await async_wait_until(lambda: line.session.source.speaking)
    line.session.source.read()  # discord's player takes the first frame
    await async_wait_until(lambda: line.rows)
    assert line.rows[0]["playback"] is not None
    await line.session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("finished", [True, False])
async def test_he_speaks_on_and_the_early_reply_never_happened(finished):
    line = await _Line().open()
    await line.pauses("u1", asks=1)
    if finished:
        await line.replies("r1", tool=True)
    else:
        await line.created("r1")
        await line.ws.push({"type": "response.output_item.added", "response_id": "r1", "item": {"id": "r1-msg"}})
    await line.pauses("u2", asks=2)  # the same turn, so the same row
    if not finished:
        await line.ws.push({**_delta(b"\x10\x00" * 480), "response_id": "r1"})
        await line.ws.push({"type": "response.done", "response": {"id": "r1", "status": "cancelled"}})
    await async_wait_until(lambda: line.deleted() == ["r1-msg"])
    assert not line.session.source.speaking and not line.tools and not line.rows
    await line.replies("r2")
    line.p = 0.9
    await async_wait_until(lambda: line.rows)
    assert len(line.rows) == 1 and line.rows[0]["early"] == 2 and not line.rows[0]["interrupted"]
    assert len(line.asks()) == 2 and line.session.source.speaking
    await line.session.close()


@pytest.mark.asyncio
async def test_early_reply_dropped_before_the_server_created_it_is_cancelled_by_id():
    line = await _Line().open(max_early=1)
    await line.pauses("u1", asks=1)
    await line.ws.push({"type": "input_audio_buffer.speech_started", "item_id": "u2"})
    await line.replies("r1")
    await async_wait_until(lambda: line.deleted() == ["r1-msg"])
    assert {"type": "response.cancel", "response_id": "r1"} in line.ws.sent
    assert not line.session.source.speaking and not line.rows
    await line.session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["failed", "refused", "refused_after_he_is_done"])
async def test_early_reply_that_fails_is_asked_for_again(how):
    line = await _Line().open()
    await line.pauses("u1", asks=1)
    error = {"type": "error", "error": {"code": "x", "event_id": line.asks()[0]["event_id"]}}
    if how == "failed":
        await line.replies("r1", status="failed")
    elif how == "refused":
        await line.ws.push(error)
    await line.settled()
    line.p = 0.9
    if how == "refused_after_he_is_done":
        await async_wait_until(lambda: line.session._hold == "asked")
        await line.ws.push(error)
    await async_wait_until(lambda: len(line.asks()) == 2)
    await line.created("r2")
    await line.ws.push({**_delta(b"\x10\x00" * 480), "response_id": "r2"})
    await async_wait_until(lambda: line.session.source.speaking)
    await line.session.close()


@pytest.mark.asyncio
async def test_early_replies_are_capped_per_turn_and_can_be_off():
    line = await _Line().open(max_early=2)
    for n, asks in enumerate((1, 2, 2)):
        await line.pauses(f"u{n}", asks=asks)
        if n < 2:
            await line.created(f"r{n}")
    await async_wait_until(lambda: line.session._hold == "judging")
    line.p = 0.9
    await async_wait_until(lambda: len(line.asks()) == 3)  # the third pause waited for the verdict
    assert "response" not in line.asks()[-1]
    await line.session.close()
    off = await _Line().open(max_early=0)
    await off.pauses("u1", asks=0)
    off.p = 0.9
    await async_wait_until(lambda: len(off.asks()) == 1)
    assert "response" not in off.asks()[0]
    await off.session.close()
