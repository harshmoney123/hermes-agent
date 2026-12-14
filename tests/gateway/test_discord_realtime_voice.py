"""OpenAI Realtime voice session: audio in/out, native barge-in, tools, reconnect, fallback health."""

import array
import asyncio
import base64
import json

import pytest

from plugins.platforms.discord import realtime_voice as rv
from tests.waiting import async_wait_until


class FakeWS:
    """Scripted Realtime socket: the test pushes server events, the session's sends are recorded."""

    def __init__(self) -> None:
        self.sent: list[dict] = []
        self._inbox: asyncio.Queue = asyncio.Queue()

    async def send(self, raw: str) -> None:
        event = json.loads(raw)
        self.sent.append(event)
        if event["type"] == "session.update":
            await self.push({"type": "session.updated"})

    async def push(self, event: dict) -> None:
        await self._inbox.put(json.dumps(event))

    def drop(self) -> None:
        self._inbox.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self._inbox.get()
        if item is None:
            raise ConnectionError("server closed")
        return item

    async def close(self) -> None:
        self.drop()

    def types(self) -> list[str]:
        return [e["type"] for e in self.sent]


async def _session(tool=None, cfg=None, rows=None):
    sockets: list[FakeWS] = []

    async def connect(url, headers):
        assert headers["Authorization"] == "Bearer sk-test"
        sockets.append(FakeWS())
        return sockets[-1]

    async def run_tool(name, args):
        return await tool(name, args) if tool else json.dumps({"ok": True})

    src = rv.RealtimeAudioSource()
    kwargs = {"log_row": rows.append} if rows is not None else {}
    session = rv.RealtimeVoiceSession(5, cfg or {}, api_key="sk-test", source=src, run_tool=run_tool,
                                      connect=connect, **kwargs)
    assert await session.start(wait_s=2)
    return session, src, sockets


def _delta(pcm24: bytes, item="item_1") -> dict:
    return {"type": "response.output_audio.delta", "item_id": item, "delta": base64.b64encode(pcm24).decode()}


def test_audio_conversion_round_trips_rate_and_layout():
    mono24 = array.array("h", range(-240, 240)).tobytes()          # 480 samples = 20 ms at 24 kHz
    stereo48 = rv.pcm24_mono_to_pcm48_stereo(mono24)
    assert len(stereo48) == rv.FRAME_48K                            # exactly one discord frame
    assert rv.pcm48_stereo_to_pcm24_mono(stereo48) == mono24


@pytest.mark.asyncio
async def test_healthy_only_after_server_accepts_session_and_mic_audio_streams():
    session, src, (ws,) = await _session()
    update = ws.sent[0]
    assert update["type"] == "session.update"
    assert update["session"]["audio"]["input"]["turn_detection"]["interrupt_response"] is True
    assert {t["name"] for t in update["session"]["tools"]} == {"voice_status", "ask_hermes"}
    assert session.healthy

    session.feed_pcm48(b"\x01\x00" * (rv.FRAME_48K // 2))
    await async_wait_until(lambda: "input_audio_buffer.append" in ws.types())
    appended = base64.b64decode(ws.sent[-1]["audio"])
    assert len(appended) == rv.FRAME_48K // 4                        # 48k stereo -> 24k mono
    await session.close()


@pytest.mark.asyncio
async def test_reply_audio_plays_and_turn_latency_is_logged(caplog, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    session, src, (ws,) = await _session()
    caplog.set_level("INFO", logger="plugins.platforms.discord.adapter")
    await ws.push({"type": "input_audio_buffer.speech_started"})
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await ws.push({"type": "response.created"})
    await ws.push(_delta(b"\x10\x00" * 480))
    await async_wait_until(lambda: src.speaking)
    assert src.read() == b"\x10\x00" * (rv.FRAME_48K // 2)          # discord plays the reply
    assert src.read() == b"\x00" * rv.FRAME_48K                     # then silence, stream stays open
    await ws.push({"type": "response.done", "response": {"status": "completed"}})
    await async_wait_until(lambda: "REALTIME_TURN" in caplog.text)
    assert "first_audio=" in caplog.text and "interrupted=False" in caplog.text
    await session.close()


@pytest.mark.asyncio
async def test_user_speech_during_reply_drops_audio_and_truncates_to_what_was_heard():
    session, src, (ws,) = await _session()
    await ws.push({"type": "response.created"})
    await ws.push(_delta(b"\x10\x00" * 480 * 10))                    # 200 ms queued
    await async_wait_until(lambda: src.speaking)
    for _ in range(5):                                               # 100 ms actually played
        src.read()
    await ws.push({"type": "input_audio_buffer.speech_started"})
    await async_wait_until(lambda: "conversation.item.truncate" in ws.types())
    assert not src.speaking                                          # nothing more plays
    truncate = next(e for e in ws.sent if e["type"] == "conversation.item.truncate")
    assert truncate["item_id"] == "item_1" and truncate["audio_end_ms"] == 100
    await session.close()


@pytest.mark.asyncio
async def test_new_utterance_after_finished_reply_is_not_an_interrupt():
    session, src, (ws,) = await _session()
    await ws.push({"type": "response.created"})
    await ws.push(_delta(b"\x10\x00" * 480))
    await async_wait_until(lambda: src.speaking)
    src.read()
    await ws.push({"type": "response.done", "response": {"status": "completed"}})
    await ws.push({"type": "input_audio_buffer.speech_started"})
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await asyncio.sleep(0.05)
    assert "conversation.item.truncate" not in ws.types()
    await session.close()


@pytest.mark.asyncio
async def test_tool_call_result_goes_back_and_a_response_is_requested():
    calls = []

    async def tool(name, args):
        calls.append((name, args))
        return json.dumps({"status": "started"})

    session, src, (ws,) = await _session(tool=tool)
    await ws.push({"type": "response.function_call_arguments.done", "name": "ask_hermes", "call_id": "c1",
                   "arguments": json.dumps({"request": "move ENG-12 to done"})})
    await async_wait_until(lambda: ws.types()[-1:] == ["response.create"])
    assert calls == [("ask_hermes", {"request": "move ENG-12 to done"})]
    output = next(e for e in ws.sent if e["type"] == "conversation.item.create")
    assert output["item"] == {"type": "function_call_output", "call_id": "c1", "output": '{"status": "started"}'}
    await session.close()


@pytest.mark.asyncio
async def test_reconnect_replays_the_conversation_and_is_unhealthy_meanwhile(monkeypatch):
    monkeypatch.setattr(rv, "_BACKOFF_S", (0.05,))
    session, src, sockets = await _session()
    await sockets[0].push({"type": "conversation.item.input_audio_transcription.completed", "transcript": "hi there"})
    await sockets[0].push({"type": "response.output_audio_transcript.done", "transcript": "Hey Harsha."})
    await async_wait_until(lambda: len(session._history) == 2)
    sockets[0].drop()
    await async_wait_until(lambda: not session.healthy)             # adapter falls back to STT meanwhile
    await async_wait_until(lambda: len(sockets) == 2 and session.healthy)
    replayed = [e["item"] for e in sockets[1].sent if e["type"] == "conversation.item.create"]
    assert [(i["role"], i["content"][0]["text"]) for i in replayed] == [("user", "hi there"),
                                                                      ("assistant", "Hey Harsha.")]
    await session.close()


@pytest.mark.asyncio
async def test_quota_error_switches_to_long_backoff(monkeypatch):
    monkeypatch.setattr(rv, "_BACKOFF_S", (0.01,))
    monkeypatch.setattr(rv, "_FATAL_BACKOFF_S", 60)
    session, src, sockets = await _session()
    await sockets[0].push({"type": "error", "error": {"type": "insufficient_quota",
                                                      "code": "credit_balance_exhausted"}})
    sockets[0].drop()
    await asyncio.sleep(0.2)
    assert len(sockets) == 1 and not session.healthy                  # no tight reconnect loop
    await session.close()


LOUD = array.array("h", [3000, -3000] * (rv.FRAME_48K // 4)).tobytes()   # one voiced 20 ms mic frame
QUIET = b"\x00" * rv.FRAME_48K


@pytest.mark.asyncio
async def test_local_barge_in_stops_playback_before_the_server_reacts_then_server_confirms():
    rows: list = []
    session, src, (ws,) = await _session(cfg={"barge_in_ms": 100}, rows=rows)
    await ws.push({"type": "response.created"})
    await ws.push(_delta(b"\x10\x00" * 480 * 50))                     # 1 s of reply queued
    await async_wait_until(lambda: src.speaking)
    src.read()
    for _ in range(5):                                                 # 100 ms of Harsha talking over it
        session.feed_pcm48(LOUD)
    assert src.paused and src.read() == QUIET                          # silenced locally, no network hop
    await ws.push({"type": "input_audio_buffer.speech_started"})       # server VAD agrees
    await async_wait_until(lambda: "conversation.item.truncate" in ws.types())
    assert not src.speaking and not src.paused
    barge = next(r for r in rows if r["kind"] == "barge_in")
    assert barge["confirmed"] and barge["local"] and barge["stop_ms"] < 200
    await session.close()


@pytest.mark.asyncio
async def test_unconfirmed_local_barge_in_resumes_the_reply():
    rows: list = []
    session, src, (ws,) = await _session(cfg={"barge_in_ms": 60, "barge_in_confirm_s": 0.1}, rows=rows)
    await ws.push({"type": "response.created"})
    await ws.push(_delta(b"\x10\x00" * 480 * 50))
    await async_wait_until(lambda: src.speaking)
    for _ in range(3):                                                 # a cough
        session.feed_pcm48(LOUD)
    assert src.paused
    await async_wait_until(lambda: not src.paused)
    assert src.read() != QUIET                                         # the reply carries on
    assert "conversation.item.truncate" not in ws.types()
    assert [r["confirmed"] for r in rows if r["kind"] == "barge_in"] == [False]
    await session.close()


@pytest.mark.asyncio
async def test_turn_spans_a_tool_call_and_logs_mic_end_to_first_audio_once():
    rows: list = []
    session, src, (ws,) = await _session(rows=rows)
    session.feed_pcm48(LOUD)                                           # Harsha's last voiced frame
    await ws.push({"type": "input_audio_buffer.speech_started"})
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await ws.push({"type": "response.created"})
    await ws.push({"type": "response.function_call_arguments.done", "name": "board_status", "call_id": "c1",
                   "arguments": "{}"})
    await ws.push({"type": "response.done", "response": {"status": "completed",
                                                         "output": [{"type": "function_call"}]}})
    await async_wait_until(lambda: ws.types()[-1:] == ["response.create"])
    assert not [r for r in rows if r["kind"] == "turn"]               # still the same turn
    await ws.push({"type": "response.created"})
    await ws.push(_delta(b"\x10\x00" * 480))
    await async_wait_until(lambda: src.speaking)
    src.read()
    await ws.push({"type": "response.done", "response": {"status": "completed"}})
    await async_wait_until(lambda: [r for r in rows if r["kind"] == "turn"])
    (turn,) = [r for r in rows if r["kind"] == "turn"]
    assert turn["tool"] == "board_status" and not turn["silent"] and turn["total"] is not None
    assert turn["vad"] is not None and turn["total"] >= turn["vad"]
    await session.close()


@pytest.mark.asyncio
async def test_a_response_with_no_audio_is_logged_as_a_silent_turn():
    rows: list = []
    session, src, (ws,) = await _session(rows=rows)
    await ws.push({"type": "input_audio_buffer.speech_started"})
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await ws.push({"type": "response.created"})
    await ws.push({"type": "response.done", "response": {"status": "completed", "output": []}})
    await async_wait_until(lambda: rows)
    assert rows[0]["kind"] == "turn" and rows[0]["silent"] is True
    await session.close()


@pytest.mark.asyncio
async def test_announcement_waits_until_harsha_finishes_and_the_reply_ends():
    session, src, (ws,) = await _session()
    await ws.push({"type": "input_audio_buffer.speech_started"})       # Harsha is mid-sentence
    await async_wait_until(lambda: session._user_speaking)
    assert await session.announce("[Yugo finished] the deploy is green")
    await asyncio.sleep(0.5)
    assert "response.create" not in ws.types()                         # never talks over him
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await ws.push({"type": "response.created"})
    await asyncio.sleep(0.5)
    assert "response.create" not in ws.types()                         # nor over its own reply
    await ws.push({"type": "response.done", "response": {"status": "completed"}})
    await async_wait_until(lambda: "response.create" in ws.types(), timeout=3)
    note = next(e for e in ws.sent if e["type"] == "conversation.item.create")
    assert note["item"]["role"] == "system" and "deploy is green" in note["item"]["content"][0]["text"]
    await session.close()


@pytest.mark.asyncio
async def test_tool_result_waits_for_the_active_response_before_asking_for_another():
    async def tool(name, args):
        return json.dumps({"status": "started"})

    session, src, (ws,) = await _session(tool=tool)
    await ws.push({"type": "response.created"})
    await ws.push({"type": "response.function_call_arguments.done", "name": "delegate_to_yugo", "call_id": "c1",
                   "arguments": json.dumps({"request": "x"})})
    await async_wait_until(lambda: "conversation.item.create" in ws.types())
    await asyncio.sleep(0.2)
    assert "response.create" not in ws.types()                         # API allows one active response
    await ws.push({"type": "response.done", "response": {"status": "completed", "output": [{"type": "function_call"}]}})
    await async_wait_until(lambda: "response.create" in ws.types())
    await session.close()


@pytest.mark.asyncio
async def test_briefing_is_folded_into_instructions_and_survives_reconnect(monkeypatch):
    monkeypatch.setattr(rv, "_BACKOFF_S", (0.05,))
    session, src, sockets = await _session()
    await session.set_briefing("BOARD: ship the billing fix")
    await async_wait_until(lambda: len([e for e in sockets[0].sent if e["type"] == "session.update"]) == 2)
    assert "ship the billing fix" in sockets[0].sent[-1]["session"]["instructions"]
    sockets[0].drop()
    await async_wait_until(lambda: len(sockets) == 2 and session.healthy)
    assert "ship the billing fix" in sockets[1].sent[0]["session"]["instructions"]
    await session.close()


@pytest.mark.asyncio
async def test_silence_is_streamed_after_speech_so_server_vad_can_end_the_turn():
    session, src, (ws,) = await _session(cfg={"silence_pump_s": 0.5})
    session.feed_pcm48(LOUD)                                           # then Discord goes quiet
    await asyncio.sleep(0.4)
    appends = [e for e in ws.sent if e["type"] == "input_audio_buffer.append"]
    assert len(appends) >= 5 and set(appends[-1]["audio"]) <= set("A=")  # zero PCM, base64
    await asyncio.sleep(0.4)
    settled = len([e for e in ws.sent if e["type"] == "input_audio_buffer.append"])
    await asyncio.sleep(0.2)
    assert len([e for e in ws.sent if e["type"] == "input_audio_buffer.append"]) == settled  # no idle traffic
    await session.close()


# ── handoff ack: the clip is the first audio of a delegate_to_yugo turn, with no follow-up response ──────

CLIP = b"\x01\x00" * 9600  # 50 ms of 48k stereo s16


async def _handoff_turn(ws, name="delegate_to_yugo", call_id="c1"):
    await ws.push({"type": "input_audio_buffer.speech_started"})
    await ws.push({"type": "input_audio_buffer.speech_stopped"})
    await ws.push({"type": "response.created"})
    await ws.push({"type": "response.output_item.added", "item": {"type": "function_call", "name": name,
                                                                  "call_id": call_id}})


@pytest.mark.asyncio
async def test_handoff_plays_the_ack_clip_when_the_call_starts_and_skips_the_follow_up_response():
    rows: list = []
    session, src, (ws,) = await _session(rows=rows)
    session.ack_pcm = CLIP
    await _handoff_turn(ws)
    await async_wait_until(lambda: src.speaking)                       # before the arguments are even streamed
    assert session._history[-1] == ("assistant", rv.HANDOFF_ACK)  # replayed after a reconnect
    await ws.push({"type": "response.function_call_arguments.done", "name": "delegate_to_yugo", "call_id": "c1",
                   "arguments": json.dumps({"request": "check the AWS bill"})})
    await ws.push({"type": "response.done", "response": {"status": "completed", "output": [{"type": "function_call"}]}})
    await async_wait_until(lambda: [r for r in rows if r["kind"] == "turn"])
    assert "function_call_output" in [e.get("item", {}).get("type") for e in ws.sent]
    assert "response.create" not in ws.types(), "the ack already answered: no second spoken response"
    (turn,) = [r for r in rows if r["kind"] == "turn"]
    assert turn["ack"] == "clip" and turn["first_audio"] is not None and turn["tool_call"] is not None
    assert turn["tool"] == "delegate_to_yugo" and turn["assistant"] == rv.HANDOFF_ACK
    await session.close()


@pytest.mark.asyncio
async def test_without_a_clip_a_handoff_answers_the_old_way():
    rows: list = []
    session, src, (ws,) = await _session(rows=rows)
    await _handoff_turn(ws)
    await ws.push({"type": "response.function_call_arguments.done", "name": "delegate_to_yugo", "call_id": "c1",
                   "arguments": "{}"})
    await ws.push({"type": "response.done", "response": {"status": "completed", "output": [{"type": "function_call"}]}})
    await async_wait_until(lambda: ws.types()[-1:] == ["response.create"])
    assert not src.speaking
    await session.close()


@pytest.mark.asyncio
async def test_a_failed_handoff_still_gets_a_spoken_response_after_the_ack():
    async def tool(name, args):
        return json.dumps({"error": "RuntimeError: yugo spawn failed"})
    session, src, (ws,) = await _session(tool=tool)
    session.ack_pcm = CLIP
    await _handoff_turn(ws)
    await ws.push({"type": "response.function_call_arguments.done", "name": "delegate_to_yugo", "call_id": "c1",
                   "arguments": "{}"})
    await ws.push({"type": "response.done", "response": {"status": "completed", "output": [{"type": "function_call"}]}})
    await async_wait_until(lambda: ws.types()[-1:] == ["response.create"])
    await session.close()


@pytest.mark.asyncio
async def test_lookups_and_disabled_config_never_play_the_ack():
    session, src, (ws,) = await _session()
    session.ack_pcm = CLIP
    await _handoff_turn(ws, name="board_status")
    await asyncio.sleep(0.05)
    assert not src.speaking, "only handoff tools get the ack"
    await session.close()
    session, src, (ws,) = await _session(cfg={"handoff_ack": False})
    session.ack_pcm = CLIP
    await _handoff_turn(ws)
    await asyncio.sleep(0.05)
    assert not src.speaking, "voice.realtime.handoff_ack: false turns it off"
    await session.close()


class _SynthWS:
    def __init__(self, audio: bytes):
        self.sent, self.events = [], [{"type": "response.output_audio.delta", "delta": base64.b64encode(audio).decode()},
                                      {"type": "response.done"}]

    async def send(self, raw):
        self.sent.append(json.loads(raw))

    async def recv(self):
        return json.dumps(self.events.pop(0))

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_synth_ack_clip_uses_the_talker_voice_and_caches_48k_stereo(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ws = _SynthWS(b"\x10\x00" * 2400)                                  # 0.1 s of 24k mono

    async def connect(url, headers):
        assert headers == {"Authorization": "Bearer sk-test"} and "model=gpt-realtime" in url
        return ws
    pcm = await rv.synth_ack_clip({"voice": "marin"}, "sk-test", connect=connect)
    assert len(pcm) == 2400 * 2 * 4                                    # 24k mono -> 48k stereo
    assert ws.sent[0]["session"]["audio"]["output"]["voice"] == "marin"
    assert ws.sent[1]["item"]["content"][0]["text"] == rv.HANDOFF_ACK
    assert rv.load_ack_clip("marin") == pcm and rv.load_ack_clip("cedar") is None
    too_long = _SynthWS(b"\x10\x00" * 24000 * 7)

    async def connect2(url, headers):
        return too_long
    assert await rv.synth_ack_clip({"voice": "verse"}, "sk-test", connect=connect2) is None
    assert rv.load_ack_clip("verse") is None


def test_default_talker_is_the_supported_realtime_generation():
    # gpt-realtime (2025-08-28) shuts down 2027-01-20 on OpenAI and retires 2027-03-02 on Azure;
    # an unconfigured talker must not land on a model that stops answering.
    assert rv.DEFAULT_MODEL == "gpt-realtime-2.1"


@pytest.mark.asyncio
async def test_reasoning_effort_reaches_the_session_only_when_configured():
    session, _src, (ws,) = await _session(cfg={"reasoning_effort": "minimal"})
    assert ws.sent[0]["session"]["reasoning"] == {"effort": "minimal"}
    await session.close()

    session, _src, (ws,) = await _session()
    assert "reasoning" not in ws.sent[0]["session"]            # 2025 snapshot rejects unknown params
    await session.close()


@pytest.mark.asyncio
async def test_ack_clip_uses_the_configured_reasoning_effort(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ws = _SynthWS(b"\x10\x00" * 2400)

    async def connect(url, headers):
        return ws
    await rv.synth_ack_clip({"voice": "marin", "reasoning_effort": "minimal"}, "sk-test", connect=connect)
    assert ws.sent[0]["session"]["reasoning"] == {"effort": "minimal"}
