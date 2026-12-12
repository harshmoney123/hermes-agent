"""Discord voice job group: topical checks get an instant ack, then parallel workers + one synthesis."""

import asyncio
import json
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.discord import pipecat_dispatcher as pcd
from plugins.platforms.discord import voice_fast_dispatch as vfd
from plugins.platforms.discord import voice_turn
from plugins.platforms.discord.adapter import DiscordAdapter

_GUILD, _USER, _CHAT = 1, 42, 700
_KEY, _SID = "agent:main:discord:group:700", "sess-123"


def _adapter(tmp_path, **jobs_cfg):
    cache = tmp_path / "voice-status.json"
    cache.write_text(json.dumps({"updated_at": time.time(), "chairman": {"decisions": [
        {"question": "Gate billing on a $1 charge?", "priority": 1}]}}))
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    adapter._voice_text_channels[_GUILD] = _CHAT
    adapter.__dict__["_voice_latency_cfg_cache"] = voice_turn._merge(voice_turn._DEFAULTS, {"fast_dispatch": {
        "enabled": True, "cache_path": str(cache), "jobs": {"enabled": True, **jobs_cfg}}})
    adapter._speak_voice_only_reply = AsyncMock()
    adapter._ack_pcm = AsyncMock(return_value=None)
    return adapter


async def _drain(adapter):
    await asyncio.gather(*list(adapter.__dict__.get("_voice_job_tasks", ())))


@pytest.mark.parametrize("text,topic", [
    ("What's the status of the physics bot?", "the physics bot"),
    ("So, check on the Every invoice", "the Every invoice"),
    ("How's the Wix app going?", "the Wix app"),
    ("Any update on billing go-live", "billing go-live"),
    ("Where are we with Kevin's review", "Kevin's review"),
    ("What's the status?", None),
    ("How's it going?", None),
    ("Build a dashboard for the gym tracker", None),
    ("How tall is the Eiffel tower", None),
])
def test_match_job_routes_topical_checks_only(text, topic):
    job = pcd.match_job(text)
    assert (job.topic if job else None) == topic


def test_dedup_merges_backlog_and_board_duplicates():
    items = ["Scope AgentSuite 'Get started in Slack' onboarding",
             "[ceo:agentweb] Scope AgentSuite 'Get started in Slack' onboarding",
             "Free Mac disk space"]
    assert pcd.dedup_items(items) == [items[0], items[2]]


@pytest.mark.asyncio
async def test_workers_run_in_parallel_and_a_failing_worker_is_dropped(monkeypatch):
    entered, all_in = [], asyncio.Event()

    def gated(text):
        async def fetch(cfg):  # returns only once BOTH gated workers are running: serial dispatch times out
            entered.append(text)
            if len(entered) == 2:
                all_in.set()
            await all_in.wait()
            return text
        return fetch

    async def broken(cfg):
        raise OSError("board down")

    prompts = []

    async def fake_llm(cfg, system, user, max_tokens):
        prompts.append(user)
        return "Billing is gated on the dollar charge." if "Worker notes" in user else f"note from {user[-6:]}"

    monkeypatch.setattr(pcd, "_llm", fake_llm)
    workers = (pcd.LLMWorker("a", "x", gated("data-A")), pcd.LLMWorker("b", "x", gated("data-B")),
               pcd.LLMWorker("c", "x", broken))
    answer = await pcd.run_job_group(pcd.Job("check on billing", "billing"), {"worker_timeout_s": 5}, workers)
    assert answer == "Billing is gated on the dollar charge."
    synthesis = prompts[-1]
    assert "[a]\nnote from data-A" in synthesis and "[b]\nnote from data-B" in synthesis and "[c]" not in synthesis


@pytest.mark.asyncio
async def test_every_worker_failing_is_said_out_loud(monkeypatch):
    async def broken(cfg):
        raise OSError("down")

    llm = AsyncMock()
    monkeypatch.setattr(pcd, "_llm", llm)
    answer = await pcd.run_job_group(pcd.Job("check on billing", "billing"), {}, (pcd.LLMWorker("a", "x", broken),))
    assert answer.startswith("I couldn't reach") and not llm.await_count


@pytest.mark.asyncio
async def test_check_acks_instantly_then_speaks_the_synthesized_answer(tmp_path, monkeypatch):
    release = asyncio.Event()

    async def fake_group(job, cfg):
        await release.wait()
        assert cfg["model"] == "claude-haiku-4-5"  # jobs settings override the background-worker model
        return f"Answer about {job.topic}."

    monkeypatch.setattr(pcd, "run_job_group", fake_group)
    adapter = _adapter(tmp_path)
    started = time.perf_counter()
    assert await adapter.try_voice_fast_dispatch(_GUILD, _USER, "Check on the physics bot",
                                                 resolve_session=lambda: (_KEY, _SID))
    assert time.perf_counter() - started < 0.1
    assert adapter._speak_voice_only_reply.await_args.args == (str(_CHAT), pcd.JOB_ACK)
    release.set()
    await _drain(adapter)
    assert adapter._speak_voice_only_reply.await_args.args == (str(_CHAT), "Answer about the physics bot.")


@pytest.mark.asyncio
async def test_unanswerable_check_escalates_to_background_claude(tmp_path, monkeypatch):
    monkeypatch.setattr(pcd, "run_job_group", AsyncMock(return_value=pcd.ESCALATE))
    spawn = MagicMock(return_value="proc-1")
    monkeypatch.setattr(vfd, "spawn_background_task", spawn)
    adapter = _adapter(tmp_path)
    assert await adapter.try_voice_fast_dispatch(_GUILD, _USER, "What did we decide with Kevin about the PR",
                                                 resolve_session=lambda: (_KEY, _SID))
    await _drain(adapter)
    command = spawn.call_args.args[0]
    assert "claude-opus-5-5" in command and "What did we decide with Kevin about the PR" in command
    assert spawn.call_args.kwargs["session_id"] == _SID
    assert "background" in adapter._speak_voice_only_reply.await_args.args[1]


@pytest.mark.asyncio
async def test_plain_status_stays_on_cache_and_jobs_off_keeps_old_routing(tmp_path, monkeypatch):
    group = AsyncMock()
    monkeypatch.setattr(pcd, "run_job_group", group)
    adapter = _adapter(tmp_path)
    assert await adapter.try_voice_fast_dispatch(_GUILD, _USER, "What's the status?", resolve_session=lambda: (_KEY, _SID))
    assert "Gate billing" in adapter._speak_voice_only_reply.await_args.args[1]

    off = _adapter(tmp_path, enabled=False)
    assert not await off.try_voice_fast_dispatch(_GUILD, _USER, "Check on the physics bot",
                                                 resolve_session=lambda: (_KEY, _SID))
    await _drain(adapter)
    group.assert_not_awaited()


def test_board_worker_text_counts_decisions_and_handed_off_tasks_apart():
    text = pcd.format_decisions([{"question": "Approve the refund?", "priority": 1},
                                 {"question": "Failed: Unblock Kraj", "priority": 1, "source": "delegated", "delegatedState": "failed"}])
    assert text.splitlines()[0] == "Counts: 1 decision needs you; 1 handed-off task failed."
    assert "(handed-off task status, not a decision) Failed: Unblock Kraj" in text
    assert pcd.format_decisions([]) == ""
