"""The relay to Yugo carries Harsha's literal words, the recent call, and what was already handed off."""

import json

import pytest

from plugins.platforms.discord import jarvis
from plugins.platforms.discord import realtime_talker as rt
from plugins.platforms.discord import realtime_voice as rv
from tests.gateway.test_discord_realtime_talker import FakeProcs
from tests.gateway.test_discord_realtime_voice import FakeWS
from tests.waiting import async_wait_until


async def _live_session(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    procs, sockets, holder = FakeProcs(), [], {}

    async def connect(url, headers):
        sockets.append(FakeWS())
        return sockets[-1]

    async def on_done(job):
        return None

    jobs = rt.YugoJobs({"watch_interval_s": 60}, on_done, spawn=procs.spawn, poll=procs.poll)
    talker = rt.Talker({}, jobs, history=lambda: holder["s"].recent_history(), log_row=lambda row: None,
                       asked=lambda: holder["s"].asked_since_handoff())
    session = rv.RealtimeVoiceSession(5, {"record": False}, api_key="sk-test", source=rv.RealtimeAudioSource(),
                                      run_tool=talker, connect=connect, tools=rt.TOOLS, log_row=lambda row: None)
    holder["s"] = session
    assert await session.start(wait_s=2)
    return session, sockets[0], procs


def _brief(procs, n=-1) -> str:
    command = list(procs.procs.values())[n].command
    path = command.split("--query-file ")[1].split()[0].strip("'")
    with open(path, encoding="utf-8") as fh:
        return fh.read()


@pytest.mark.asyncio
async def test_delegate_brief_carries_the_literal_words_not_the_talkers_paraphrase(tmp_path, monkeypatch):
    session, ws, procs = await _live_session(tmp_path, monkeypatch)
    await ws.push({"type": "input_audio_buffer.speech_started"})
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await ws.push({"type": "conversation.item.input_audio_transcription.completed",
                   "transcript": "rename the plan doc to v2"})
    await async_wait_until(lambda: session.asked_since_handoff())
    await ws.push({"type": "response.function_call_arguments.done", "name": "delegate_to_yugo", "call_id": "c1",
                   "arguments": json.dumps({"request": "help him rename a doc"})})
    await async_wait_until(lambda: procs.procs)
    brief = _brief(procs)
    assert "Harsha just said on the voice line: 'rename the plan doc to v2'" in brief
    assert "Jarvis's read of what he wants: help him rename a doc" in brief
    await async_wait_until(lambda: "response.create" in ws.types())
    assert session.asked_since_handoff() == ""      # those words went with that handoff
    await session.close()


@pytest.mark.asyncio
async def test_handoff_waits_briefly_for_a_transcript_that_lands_after_the_tool_call(tmp_path, monkeypatch):
    session, ws, procs = await _live_session(tmp_path, monkeypatch)
    await ws.push({"type": "input_audio_buffer.speech_started"})
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await ws.push({"type": "response.function_call_arguments.done", "name": "delegate_to_yugo", "call_id": "c1",
                   "arguments": json.dumps({"request": "move the review"})})
    await ws.push({"type": "conversation.item.input_audio_transcription.completed",
                   "transcript": "push my 3pm review to Thursday"})
    await async_wait_until(lambda: procs.procs)
    assert "push my 3pm review to Thursday" in _brief(procs)
    await session.close()


def test_brief_keeps_six_clipped_exchanges_and_the_handoff_ledger():
    history = [(f"question {i} " + "x" * 600, f"answer {i}") for i in range(8)]
    brief = jarvis.handoff_brief("do it", "do the thing", history, "Yugo's background work:\n- fix the deploy — running")
    assert "question 1 " not in brief and "question 2 " in brief and "question 7 " in brief
    assert all(len(line) <= 420 for line in brief.splitlines())
    assert "Already handed off on this call:\nYugo's background work:\n- fix the deploy" in brief
    assert "Already handed off" not in jarvis.handoff_brief("do it", "do the thing", history)


@pytest.mark.asyncio
async def test_second_realtime_handoff_brief_lists_the_first_job(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    procs = FakeProcs()

    async def on_done(job):
        return None

    jobs = rt.YugoJobs({"watch_interval_s": 60}, on_done, spawn=procs.spawn, poll=procs.poll)
    jobs.start("check the prod deploy", [])
    assert "Already handed off" not in _brief(procs, 0)
    jobs.start("is the deploy green", [], asked="is the deploy green yet")
    brief = _brief(procs, 1)
    assert "Already handed off on this call:" in brief and "check the prod deploy" in brief
    assert "'is the deploy green yet'" in brief
    jobs.cancel()
