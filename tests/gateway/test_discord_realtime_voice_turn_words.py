"""The realtime turn row carries Harsha's words even when the transcript lands after response.done
(the voice RSI loop reads corrections and golden cases from that ``user`` field)."""

import asyncio
import logging

import pytest

from plugins.platforms.discord import realtime_voice as rv
from tests.gateway.test_discord_realtime_voice import _delta, _session
from tests.waiting import async_wait_until


async def _answered_turn(ws, src, item="u1"):
    await ws.push({"type": "input_audio_buffer.speech_started", "item_id": item})
    await ws.push({"type": "input_audio_buffer.speech_stopped", "item_id": item})
    await ws.push({"type": "response.created"})
    await ws.push(_delta(b"\x10\x00" * 480))
    await async_wait_until(lambda: src.speaking)
    src.read()
    await ws.push({"type": "response.output_audio_transcript.done", "transcript": "Done."})
    await ws.push({"type": "response.done", "response": {"status": "completed"}})


def _turns(rows):
    return [r for r in rows if r.get("kind") == "turn"]


@pytest.mark.asyncio
async def test_transcript_after_response_done_lands_in_the_turn_row():
    rows: list = []
    session, src, (ws,) = await _session(rows=rows)
    await _answered_turn(ws, src)
    await asyncio.sleep(0.05)
    assert not _turns(rows)                                          # waits for his words
    await ws.push({"type": "conversation.item.input_audio_transcription.completed", "item_id": "u1",
                   "transcript": "what's on my calendar"})
    await async_wait_until(lambda: _turns(rows))
    turn = _turns(rows)[0]
    assert turn["user"] == "what's on my calendar" and turn["assistant"] == "Done."
    assert turn["at"]                                                # stamped when the turn ended
    await session.close()


@pytest.mark.asyncio
async def test_late_transcript_of_an_old_turn_does_not_label_the_next_one():
    rows: list = []
    session, src, (ws,) = await _session(rows=rows)
    await _answered_turn(ws, src, item="u1")
    await ws.push({"type": "input_audio_buffer.speech_started", "item_id": "u2"})
    await ws.push({"type": "conversation.item.input_audio_transcription.completed", "item_id": "u1",
                   "transcript": "first question"})
    await async_wait_until(lambda: _turns(rows))
    assert _turns(rows)[0]["user"] == "first question"
    assert session._turn is not None and session._turn.user_text == ""
    await session.close()


@pytest.mark.asyncio
async def test_missing_transcript_still_writes_the_row_after_the_wait(monkeypatch):
    monkeypatch.setattr(rv, "_WORDS_WAIT_S", 0.05)
    rows: list = []
    session, src, (ws,) = await _session(rows=rows)
    await _answered_turn(ws, src)
    await async_wait_until(lambda: _turns(rows))
    assert _turns(rows)[0]["user"] == ""
    await session.close()


@pytest.mark.asyncio
async def test_failed_transcription_is_logged_loudly_and_releases_the_row(caplog):
    rows: list = []
    session, src, (ws,) = await _session(rows=rows)
    caplog.set_level(logging.WARNING, logger=rv.logger.name)
    await _answered_turn(ws, src)
    await ws.push({"type": "conversation.item.input_audio_transcription.failed", "item_id": "u1",
                   "error": {"code": "DeploymentNotFound"}})
    await async_wait_until(lambda: _turns(rows))
    assert "DeploymentNotFound" in caplog.text and "transcription_model" in caplog.text
    await session.close()


@pytest.mark.asyncio
async def test_close_flushes_rows_still_waiting_for_words():
    rows: list = []
    session, src, (ws,) = await _session(rows=rows)
    await _answered_turn(ws, src)
    await asyncio.sleep(0.05)
    await session.close()
    assert len(_turns(rows)) == 1
