"""Talker-Reasoner: delegate_to_yugo returns at once and its result is spoken mid-call; lookups stay
inside their budget; the call-start briefing survives dead sources; the adapter routes mic audio."""

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from plugins.platforms.discord import adapter_voice_realtime as avr
from plugins.platforms.discord import realtime_talker as rt
from tests.waiting import async_wait_until


class FakeProcs:
    """process_registry stand-in: spawn records the command; ``finish`` makes the run exit."""

    def __init__(self) -> None:
        self.procs: dict[str, SimpleNamespace] = {}

    def spawn(self, command: str, task_id: str) -> str:
        pid = f"proc_{len(self.procs)}"
        self.procs[pid] = SimpleNamespace(exited=False, exit_code=None, output_buffer="", command=command)
        return pid

    def poll(self, pid: str):
        return self.procs.get(pid)

    def finish(self, pid: str, output: str, code: int = 0) -> None:
        self.procs[pid].output_buffer, self.procs[pid].exit_code, self.procs[pid].exited = output, code, True


def _talker(tmp_path, monkeypatch, *, budget=1.4):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    procs, done, rows = FakeProcs(), [], []

    async def on_done(job):
        done.append(job)

    jobs = rt.YugoJobs({"watch_interval_s": 0.02}, on_done, spawn=procs.spawn, poll=procs.poll)
    talker = rt.Talker({"lookup_budget_s": budget}, jobs, history=lambda: [("hi", "hello")], log_row=rows.append)
    return talker, procs, done, rows


@pytest.mark.asyncio
async def test_delegate_returns_immediately_and_the_result_arrives_when_yugo_exits(tmp_path, monkeypatch):
    talker, procs, done, rows = _talker(tmp_path, monkeypatch)
    started = time.monotonic()
    out = json.loads(await talker("delegate_to_yugo", {"request": "check if the prod deploy is green"}))
    assert out["status"] == "started" and time.monotonic() - started < 0.2   # never blocks the call
    (pid,) = procs.procs
    assert "--query-file" in procs.procs[pid].command
    assert json.loads(await talker("yugo_jobs", {}))["jobs"][0]["state"].startswith("running")
    procs.finish(pid, "Checked the deploy.\nProd is green, all checks pass.\nsession_id: abc")
    await async_wait_until(lambda: done)
    assert done[0].exit_code == 0 and "Prod is green" in done[0].result and "session_id" not in done[0].result
    assert json.loads(await talker("yugo_jobs", {}))["jobs"][0]["state"] == "done"
    assert (tmp_path / "cache" / "jarvis" / "results.jsonl").exists()         # remembered across calls


@pytest.mark.asyncio
async def test_slow_lookup_is_cut_at_the_budget_and_tells_the_model_to_offer_yugo(tmp_path, monkeypatch):
    talker, procs, done, rows = _talker(tmp_path, monkeypatch, budget=0.2)
    monkeypatch.setattr(rt, "fetch_board", lambda: time.sleep(2))
    started = time.monotonic()
    out = json.loads(await talker("board_status", {}))
    assert time.monotonic() - started < 0.6
    assert "longer than" in out["error"] and "Yugo" in out["hint"]
    assert rows == [{"kind": "lookup", "tool": "board_status", "ms": rows[0]["ms"], "ok": False}]


@pytest.mark.asyncio
async def test_board_lookup_reads_the_fresh_prefetch_cache(tmp_path, monkeypatch):
    talker, *_ = _talker(tmp_path, monkeypatch)
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "voice-status.json").write_text(json.dumps({
        "updated_at": time.time(), "action_items": [{"text": "Email Rui about the invoice"}],
        "chairman": {"decisions": [{"question": "Turn billing on today?", "recommendation": "Yes", "urgency": "high",
                                    "priority": 1}]}}))
    out = await talker("board_status", {})
    assert "Turn billing on today?" in out and "Recommended: Yes" in out and "Email Rui" in out


def test_briefing_keeps_working_sources_when_others_fail(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(rt, "fetch_board", lambda: {"decisions": [{"question": "Ship GROW-173?", "priority": 1}]})

    def slack_down(*a, **k):
        raise TimeoutError("slack")
    monkeypatch.setattr(rt, "slack_dm", slack_down)
    monkeypatch.setattr(rt, "calendar", lambda *a, **k: [{"start": "2026-12-01T15:00", "title": "Investor sync"}])
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "jarvis.jsonl").write_text(json.dumps({
        "at": "2099-01-01T00:00:00+00:00", "event": "yugo_done", "exit_code": 0, "result": "Fixed the cron"}) + "\n")
    text = rt.build_briefing()
    assert "Ship GROW-173?" in text and "Investor sync" in text and "SLACK: unavailable" in text
    assert "Fixed the cron" in text


class FakeSession:
    def __init__(self, healthy=True):
        self.healthy, self.fed, self.announced, self.said = healthy, [], [], []

    def feed_pcm48(self, pcm):
        self.fed.append(pcm)

    async def announce(self, text, *, say=""):
        if self.healthy:
            self.announced.append(text)
            self.said.append(say)
        return self.healthy


class FakeAdapter(avr.DiscordVoiceRealtimeMixin):
    def __init__(self, session):
        self._voice_mixers, self._voice_receivers, self._voice_text_channels = {}, {}, {7: 99}
        self._client = None
        self.__dict__["_realtime_sessions"] = {7: session}
        self.spoken = []

    def _is_allowed_user(self, user_id, guild=None, is_dm=False):
        return user_id == "42"

    def _reset_voice_timeout(self, guild_id):
        pass

    async def _speak_voice_only_reply(self, chat_id, content):
        self.spoken.append((chat_id, content))


def test_mic_frames_go_to_a_healthy_talker_and_fall_back_to_stt_when_it_is_down():
    session = FakeSession()
    tap = FakeAdapter(session)._realtime_tap(7, session)
    assert tap(42, b"pcm") is True and session.fed == [b"pcm"]      # talker consumes it
    assert tap(13, b"pcm") is False                                  # not an allowed speaker
    session.healthy = False
    assert tap(42, b"pcm") is False                                  # receiver buffers it for STT


@pytest.mark.asyncio
async def test_finished_job_is_spoken_by_the_talker_or_by_tts_when_the_talker_is_down():
    job = SimpleNamespace(request="is prod green", result="Prod is green.", exit_code=0)
    session = FakeSession()
    adapter = FakeAdapter(session)
    await adapter._realtime_job_done(7, job)
    assert "Prod is green." in session.announced[0] and adapter.spoken == []
    assert session.said == ["Prod is green."]                       # tracked until the talker says it
    session.healthy = False
    await adapter._realtime_job_done(7, job)
    assert adapter.spoken == [("99", "Yugo finished. Prod is green.")]


@pytest.mark.asyncio
async def test_join_puts_the_talker_on_the_mixer_with_a_briefing_and_leave_tears_it_down(tmp_path, monkeypatch):
    from gateway.config import PlatformConfig
    from plugins.platforms.discord import realtime_voice as rv
    from plugins.platforms.discord.adapter import DiscordAdapter

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("VOICE_TOOLS_OPENAI_KEY", "sk-test")
    sessions = []

    class FakeRealtime:
        healthy, model, guild_id = True, "gpt-realtime", 7

        def __init__(self, guild_id, cfg, *, api_key, source, run_tool, tools, instructions):
            self.source, self.tools, self.briefing, self.greet, self.closed = source, tools, "", "", False
            sessions.append(self)

        async def start(self, wait_s):
            return True

        async def set_briefing(self, text, *, greet=""):
            self.briefing, self.greet = text, greet

        async def close(self):
            self.closed = True

    monkeypatch.setattr(rv, "RealtimeVoiceSession", FakeRealtime)
    monkeypatch.setattr(rv, "append_latency_row", lambda row: None)
    monkeypatch.setattr(rt, "build_briefing", lambda **k: "BOARD: one decision")
    monkeypatch.setattr(rt, "warm_lookups", lambda: None)
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    adapter.__dict__["_realtime_cfg_cache"] = {"enabled": True}
    receiver = SimpleNamespace(pcm_tap=None)
    adapter._voice_receivers[7] = receiver
    played = []
    vc = SimpleNamespace(is_playing=lambda: False, play=lambda src, after=None: played.append(src))

    assert await adapter._realtime_start(7, vc)
    (session,) = sessions
    mixer = adapter._voice_mixers[7]
    assert played == [mixer] and mixer._stream is session.source and receiver.pcm_tap is not None
    assert {t["name"] for t in session.tools} >= {"delegate_to_yugo", "board_status", "linear_issues"}
    await async_wait_until(lambda: session.briefing)
    assert session.briefing == "BOARD: one decision" and "briefing" in session.greet
    assert adapter.realtime_healthy(7)

    await adapter._realtime_stop(7)
    assert session.closed and receiver.pcm_tap is None and mixer._stream is None
    assert not adapter.realtime_healthy(7)


@pytest.mark.asyncio
async def test_no_key_leaves_the_call_on_the_stt_pipeline(tmp_path, monkeypatch):
    from gateway.config import PlatformConfig
    from plugins.platforms.discord.adapter import DiscordAdapter

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("VOICE_TOOLS_OPENAI_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    adapter.__dict__["_realtime_cfg_cache"] = {"enabled": True}
    assert await adapter._realtime_start(7, SimpleNamespace()) is False
    assert 7 not in adapter._voice_mixers and not adapter.realtime_healthy(7)


def test_briefing_board_labels_handed_off_tasks_and_counts_them_apart():
    board = {"decisions": [{"question": "Approve the refund?", "priority": 1},
                           {"question": "Stuck: Migrate the invoices — no progress for 7h", "priority": 1,
                            "source": "delegated", "delegatedState": "stuck", "recommendation": "Ask Yugo for status"}]}
    text = rt.board_summary(board)
    assert "COUNT" in text and "1 decision needs you; 1 handed-off task is stuck" in text
    assert "- Handed-off task (status, not a decision): Stuck: Migrate the invoices" in text
    assert text.count("- Decision (") == 1


def test_greeting_tells_the_talker_to_count_separately():
    assert "counted separately" in avr.GREETING
