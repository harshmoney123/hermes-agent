"""The talker's client events, pinned exactly as the OpenAI Realtime server receives them.

Characterization for the provider seam: every byte the session sends to the server is fixed here, so
moving the wire encoding out of the session (or adding a second wire) cannot drift the OpenAI one."""

import json

import pytest

from plugins.platforms.discord import realtime_voice as rv
from tests.gateway.test_discord_realtime_voice import _delta, _session
from tests.waiting import async_wait_until

_AUDIO_OUT = {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "marin"}


def _session_update(turn_detection: dict, **extra) -> dict:
    return {"type": "session.update", "session": {
        "type": "realtime", "model": rv.DEFAULT_MODEL, "output_modalities": ["audio"],
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": turn_detection,
                            "transcription": {"model": "gpt-4o-mini-transcribe"},
                            "noise_reduction": {"type": "near_field"}},
                  "output": _AUDIO_OUT},
        "tools": rv.TOOLS, "tool_choice": "auto", **extra}}


def _without_instructions(event: dict) -> dict:
    session = dict(event["session"])
    assert session.pop("instructions").startswith(rv.DEFAULT_INSTRUCTIONS.split("\n")[0])
    return {**event, "session": session}


_SERVER_VAD = {"type": "server_vad", "create_response": True, "interrupt_response": True, "threshold": 0.5,
               "prefix_padding_ms": 300, "silence_duration_ms": 400}


@pytest.mark.asyncio
@pytest.mark.parametrize(("cfg", "turn_detection", "extra"), [
    ({}, _SERVER_VAD, {}),
    ({"reasoning_effort": "minimal", "silence_duration_ms": 250}, {**_SERVER_VAD, "silence_duration_ms": 250},
     {"reasoning": {"effort": "minimal"}}),
    ({"turn_detection": "semantic_vad", "eagerness": "high"},
     {"type": "semantic_vad", "create_response": True, "interrupt_response": True, "eagerness": "high"}, {}),
])
async def test_session_setup_is_sent_exactly(cfg, turn_detection, extra):
    session, _src, (ws,) = await _session(cfg=cfg)
    assert _without_instructions(ws.sent[0]) == _session_update(turn_detection, **extra)
    await session.close()


@pytest.mark.asyncio
async def test_a_whole_call_sends_these_events_in_this_order(monkeypatch):
    monkeypatch.setattr(rv, "_BACKOFF_S", (0.05,))

    async def tool(name, args):
        return json.dumps({"ok": name})

    session, src, sockets = await _session(tool=tool)
    ws = sockets[0]
    await ws.push({"type": "conversation.item.input_audio_transcription.completed", "transcript": "hi there"})
    await ws.push({"type": "response.created", "response": {"id": "r1"}})
    await ws.push(_delta(b"\x10\x00" * 480 * 10, item="item_9"))
    await async_wait_until(lambda: src.speaking)
    for _ in range(5):
        src.read()
    await ws.push({"type": "input_audio_buffer.speech_started"})        # he talks over the reply
    await async_wait_until(lambda: "conversation.item.truncate" in ws.types())
    await ws.push({"type": "response.done", "response": {"id": "r1", "status": "cancelled"}})
    await ws.push({"type": "response.output_audio_transcript.done", "transcript": "Hey Harsha."})
    await ws.push({"type": "response.function_call_arguments.done", "name": "voice_status", "call_id": "c7",
                   "arguments": "{}"})
    await async_wait_until(lambda: ws.types()[-1:] == ["response.create"])
    await session.set_briefing("BOARD: ship it")
    await async_wait_until(lambda: ws.types().count("session.update") == 2)

    assert ws.sent[1:] == [
        {"type": "conversation.item.truncate", "item_id": "item_9", "content_index": 0, "audio_end_ms": 100},
        {"type": "conversation.item.create",
         "item": {"type": "function_call_output", "call_id": "c7", "output": '{"ok": "voice_status"}'}},
        {"type": "response.create"},
        {"type": "session.update", "session": {"type": "realtime", "instructions": session._full_instructions()}},
    ]

    ws.drop()                                                            # reconnect replays the transcript
    await async_wait_until(lambda: len(sockets) == 2 and session.healthy)
    assert sockets[1].sent[1:] == [
        {"type": "conversation.item.create",
         "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi there"}]}},
        {"type": "conversation.item.create",
         "item": {"type": "message", "role": "assistant",
                  "content": [{"type": "output_text", "text": "Hey Harsha."}]}},
    ]
    await session.close()


@pytest.mark.asyncio
async def test_announcements_and_azure_auth_are_spelled_exactly():
    seen = []

    async def connect(url, headers):
        seen.append((url, headers))
        raise ConnectionError("no network in tests")

    src = rv.RealtimeAudioSource()
    session = rv.RealtimeVoiceSession(5, {"url": "wss://x.openai.azure.com/openai/realtime", "model": "dep"},
                                      api_key="k", source=src, run_tool=None, connect=connect)
    assert not await session.start(wait_s=0.2)
    assert seen[0] == ("wss://x.openai.azure.com/openai/realtime?model=dep", {"api-key": "k"})
    await session.close()

    session, _src, (ws,) = await _session()
    await session.announce("Yugo finished: PR is up.")
    await async_wait_until(lambda: "response.create" in ws.types())
    assert ws.sent[1:3] == [
        {"type": "conversation.item.create", "item": {
            "type": "message", "role": "system",
            "content": [{"type": "input_text", "text": "Yugo finished: PR is up."}]}},
        {"type": "response.create"},
    ]
    await session.close()
