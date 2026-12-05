"""Realtime talker: announcements wait for a real pause and are tracked until heard (retold once
when cut), the speaker's echo does not count as a barge-in, and the persona has no backchannels."""

import asyncio

import pytest

from plugins.platforms.discord import realtime_voice as rv
from tests.gateway.test_discord_realtime_voice import _delta, _session
from tests.waiting import async_wait_until

FAST = {"announce_pause_s": 0.05, "announce_resend_s": 0.1, "record": False}
SAY = "The deploy to staging is green. The billing migration still needs your approval."


def _announces(ws) -> list[str]:
    return [e["item"]["content"][0]["text"] for e in ws.sent
            if e["type"] == "conversation.item.create" and e["item"].get("role") == "system"]


async def _speak(ws, transcript: str, frames: int, *, done: bool = True):
    """The server answers: transcript deltas, ``frames`` x 20 ms of audio, then (optionally) done."""
    await ws.push({"type": "response.created"})
    for word in transcript.split(" "):
        await ws.push({"type": "response.output_audio_transcript.delta", "delta": word + " "})
    await ws.push(_delta(b"\x10\x00" * 480 * frames))
    if done:
        await ws.push({"type": "response.output_audio_transcript.done", "transcript": transcript})
        await ws.push({"type": "response.done", "response": {"status": "completed"}})


@pytest.mark.asyncio
async def test_cut_announcement_retells_only_the_unheard_sentence_once():
    session, src, (ws,) = await _session(cfg=FAST)
    assert await session.announce(f"[Yugo finished] {SAY}", say=SAY)
    await async_wait_until(lambda: len(_announces(ws)) == 1)
    spoken = "Deploy to staging is green. Billing migration still needs your approval."
    await _speak(ws, spoken, 100, done=False)                       # 2 s of reply queued
    await async_wait_until(lambda: src.speaking)
    for _ in range(50):                                             # first second (first sentence) heard
        src.read()
    await ws.push({"type": "input_audio_buffer.speech_started"})
    await ws.push({"type": "conversation.item.input_audio_transcription.completed", "transcript": "hold on"})
    await async_wait_until(lambda: "conversation.item.truncate" in ws.types())
    await ws.push({"type": "response.done", "response": {"status": "cancelled"}})
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await async_wait_until(lambda: len(_announces(ws)) == 2, timeout=3)
    retell = _announces(ws)[1]
    assert "To finish:" in retell and "billing migration still needs your approval" in retell
    assert "deploy to staging is green" not in retell.lower()
    await _speak(ws, "To finish: billing", 50, done=False)          # cut again: no third telling
    await async_wait_until(lambda: src.speaking)
    await ws.push({"type": "input_audio_buffer.speech_started"})
    await ws.push({"type": "conversation.item.input_audio_transcription.completed", "transcript": "stop"})
    await ws.push({"type": "response.done", "response": {"status": "cancelled"}})
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await asyncio.sleep(0.5)  # health: allow HX013 -- proving no third telling arrives
    assert len(_announces(ws)) == 2 and not session._unheard
    await session.close()


@pytest.mark.asyncio
async def test_unheard_announcement_is_resent_once_and_a_heard_one_is_not():
    session, _src, (ws,) = await _session(cfg=FAST)
    assert await session.announce("[Yugo finished] deploy", say=SAY)
    await async_wait_until(lambda: len(_announces(ws)) == 1)
    await _speak(ws, "Okay.", 0)                                     # said nothing of it
    await async_wait_until(lambda: len(_announces(ws)) == 2, timeout=3)
    await _speak(ws, "Staging deploy is green; billing migration needs your approval.", 0)
    await asyncio.sleep(0.5)  # health: allow HX013 -- proving no resend arrives
    assert len(_announces(ws)) == 2 and not session._unheard
    await session.close()


@pytest.mark.asyncio
async def test_announcement_waits_a_people_pause_after_the_line_goes_idle():
    session, _src, (ws,) = await _session(cfg={"announce_pause_s": 0.6, "record": False})
    assert await session.announce("[Yugo finished] the deploy is green")
    await asyncio.sleep(0.3)  # health: allow HX013 -- the pause is the behaviour
    assert not _announces(ws)                                        # idle, but not long enough yet
    await async_wait_until(lambda: _announces(ws), timeout=2)
    await session.close()


@pytest.mark.asyncio
async def test_speaker_echo_of_the_reply_resumes_playback_and_cancels_the_reply_to_it():
    rows: list = []
    session, src, (ws,) = await _session(cfg={"record": False}, rows=rows)
    await _speak(ws, "The deploy to staging finished and every check passed", 150, done=False)
    await async_wait_until(lambda: src.speaking)
    for _ in range(50):
        src.read()
    await ws.push({"type": "input_audio_buffer.speech_started"})     # its own voice, through his speakers
    await async_wait_until(lambda: src.paused)
    await ws.push({"type": "response.done", "response": {"status": "cancelled"}})
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await ws.push({"type": "response.created"})                     # the server answers the "speech"
    await ws.push(_delta(b"\x20\x00" * 480 * 5, item="item_2"))
    await ws.push({"type": "conversation.item.input_audio_transcription.completed", "item_id": "u1",
                   "transcript": "the deploy to staging finished and every check"})
    await async_wait_until(lambda: not src.paused)
    assert "conversation.item.truncate" not in ws.types()
    assert "response.cancel" in ws.types()
    assert {"type": "conversation.item.delete", "item_id": "u1"} in ws.sent
    assert src.read() == b"\x10\x00" * (rv.FRAME_48K // 2)          # the reply carries on, not the echo answer
    assert [r.get("echo") for r in rows if r["kind"] == "barge_in"] == [True]
    assert session.asked_since_handoff() == ""
    await session.close()


@pytest.mark.asyncio
async def test_real_barge_in_over_a_known_reply_truncates_and_plays_his_answer():
    session, src, (ws,) = await _session(cfg={"record": False})
    await _speak(ws, "The deploy to staging finished and every check passed", 150, done=False)
    await async_wait_until(lambda: src.speaking)
    for _ in range(25):
        src.read()
    await ws.push({"type": "input_audio_buffer.speech_started"})
    await ws.push({"type": "response.done", "response": {"status": "cancelled"}})
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await ws.push({"type": "response.created"})
    await ws.push(_delta(b"\x20\x00" * 480 * 5, item="item_2"))
    await ws.push({"type": "conversation.item.input_audio_transcription.completed",
                   "transcript": "what about production"})
    await async_wait_until(lambda: "conversation.item.truncate" in ws.types())
    truncate = next(e for e in ws.sent if e["type"] == "conversation.item.truncate")
    assert truncate["item_id"] == "item_1" and truncate["audio_end_ms"] == 500
    assert not src.paused and src.read() == b"\x20\x00" * (rv.FRAME_48K // 2)   # his answer, from the top
    await session.close()


@pytest.mark.asyncio
async def test_persona_has_no_backchannel_filler():
    session, _src, (ws,) = await _session(cfg={"record": False})
    instructions = ws.sent[0]["session"]["instructions"]
    assert "Mm-hm" not in instructions and "engaged listener" not in instructions
    await session.close()


def test_heard_and_unheard_rest_follow_content_words():
    assert rv.was_heard(SAY, "staging deploy is green, billing migration waits on your approval")
    assert not rv.was_heard(SAY, "okay, one sec")
    assert rv.unheard_rest(SAY, "deploy to staging is green") == "The billing migration still needs your approval."
    assert rv.unheard_rest(SAY, SAY) == ""
    assert rv.word_jaccard("the deploy finished", "The deploy finished!") == 1.0
