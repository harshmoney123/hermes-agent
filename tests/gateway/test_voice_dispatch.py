"""Discord voice fast dispatch: regex intent, cached status answers, background work with completion routing."""

import asyncio
import json
import os
import stat
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.discord import voice_fast_dispatch as vfd
from plugins.platforms.discord import voice_turn
from plugins.platforms.discord.adapter import DiscordAdapter

_GUILD, _USER, _CHAT = 1, 42, 700
_KEY, _SID = "agent:main:discord:group:700", "sess-123"


def _SESSION():
    return _KEY, _SID


def _adapter(**fast_cfg):
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    adapter._voice_text_channels[_GUILD] = _CHAT
    cfg = voice_turn._merge(voice_turn._DEFAULTS, {"fast_dispatch": {"enabled": True, **fast_cfg}})
    adapter.__dict__["_voice_latency_cfg_cache"] = cfg
    adapter._speak_voice_only_reply = AsyncMock()
    adapter._ack_pcm = AsyncMock(return_value=None)  # no pre-synthesized clip: acks go through TTS
    return adapter


def _write_cache(path, **overrides):
    snap = {
        "updated_at": time.time(),
        "meetings_at": time.time(),
        "chairman": {"decisions": [
            {"question": "Approve the case study?", "priority": 2, "urgency": "high"},
            {"question": "Gate billing on a $1 charge?", "priority": 1, "urgency": "high"},
            {"question": "Rename the repo?", "priority": 3, "urgency": "low"},
            {"question": "Send the invoice?", "priority": 1, "urgency": "medium"},
        ]},
        "action_items": [{"text": "Follow up with Kevin"}],
        "meetings": [{"title": "Co-Marketing Checkin ", "date": time.strftime("%Y-%m-%d")}],
        **overrides,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snap))
    return path


@pytest.mark.parametrize("text,kind", [
    ("What's the status?", vfd.STATUS),
    ("So, what do I need to do today", vfd.STATUS),
    ("Hey, what's going on", vfd.STATUS),
    ("Any Fathom meetings today?", vfd.MEETINGS),
    ("Pull meetings since Monday", vfd.LOOKUP),
    ("What did we decide with Kevin about the PR", vfd.LOOKUP),
    ("Check the transcript from the Zoma call", vfd.LOOKUP),
    ("Build a dashboard for the gym tracker", vfd.BUILD),
    ("Set up the staging alarm for prod3", vfd.BUILD),
    ("How tall is the Eiffel tower", None),
    ("Build.", None),
    ("Create it", None),
    ("", None),
])
def test_classify_routes_by_spec_tree(text, kind):
    match = vfd.classify(text)
    assert (match.kind if match else None) == kind


def test_classify_is_under_10ms():
    texts = ["What's the status?", "Build a dashboard for the gym tracker", "How tall is the Eiffel tower " * 20]
    worst = 0.0
    for _ in range(200):
        for text in texts:
            started = time.perf_counter()
            vfd.classify(text)
            worst = max(worst, time.perf_counter() - started)
    assert worst < 0.010


@pytest.mark.asyncio
async def test_status_question_spoken_from_cache_under_100ms(tmp_path):
    cache = _write_cache(tmp_path / "voice-status.json")
    adapter = _adapter(cache_path=str(cache))
    started = time.perf_counter()
    handled = await adapter.try_voice_fast_dispatch(_GUILD, _USER, "What's the status?", resolve_session=_SESSION)
    elapsed = time.perf_counter() - started
    assert handled and elapsed < 0.100
    chat_id, spoken = adapter._speak_voice_only_reply.await_args.args
    assert chat_id == str(_CHAT)
    # Highest priority first, 4 decisions -> top three only, and the follow-up offer.
    assert spoken.index("Gate billing") < spoken.index("Send the invoice") < spoken.index("Approve the case study")
    assert "Rename the repo" not in spoken and spoken.endswith("Want more on any of these?")


@pytest.mark.asyncio
async def test_meetings_and_stale_snapshot(tmp_path):
    # Fathom failing for 15 minutes while the board stays fresh: the meetings answer says so.
    cache = _write_cache(tmp_path / "voice-status.json", meetings_at=time.time() - 900)
    adapter = _adapter(cache_path=str(cache))
    assert await adapter.try_voice_fast_dispatch(_GUILD, _USER, "Any meetings?", resolve_session=_SESSION)
    spoken = adapter._speak_voice_only_reply.await_args.args[1]
    assert spoken.startswith("As of 15 minutes ago.") and "Co-Marketing Checkin, today" in spoken


@pytest.mark.asyncio
async def test_missing_cache_or_plain_question_falls_through(tmp_path):
    adapter = _adapter(cache_path=str(tmp_path / "absent.json"))
    assert not await adapter.try_voice_fast_dispatch(_GUILD, _USER, "What's the status?", resolve_session=_SESSION)
    assert not await adapter.try_voice_fast_dispatch(_GUILD, _USER, "Tell me a joke", resolve_session=_SESSION)
    adapter._speak_voice_only_reply.assert_not_awaited()


@pytest.mark.asyncio
async def test_disabled_by_default():
    adapter = _adapter()
    adapter.__dict__["_voice_latency_cfg_cache"] = voice_turn._merge(voice_turn._DEFAULTS, {})
    assert not await adapter.try_voice_fast_dispatch(_GUILD, _USER, "What's the status?", resolve_session=_SESSION)


@pytest.mark.asyncio
async def test_work_request_spawns_background_claude_with_completion_route(tmp_path, monkeypatch):
    from terminal_backends.process_registry import process_registry
    # The spawn env's PATH repair probes the install layout, which may be the real hermes home;
    # the process itself still spawns for real.
    monkeypatch.setattr(process_registry, "_spawn_env", lambda env_vars: dict(os.environ))
    record = tmp_path / "argv.json"
    fake_claude = tmp_path / "claude"
    fake_claude.write_text(f"#!/usr/bin/env python3\nimport json, sys\njson.dump(sys.argv[1:], open({str(record)!r}, 'w'))\n")
    fake_claude.chmod(fake_claude.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(process_registry, "pending_watchers", [])
    adapter = _adapter(claude_bin=str(fake_claude), workdir=str(tmp_path), model="claude-test")

    started = time.perf_counter()
    handled = await adapter.try_voice_fast_dispatch(
        _GUILD, _USER, "Build a dashboard for the gym tracker", resolve_session=_SESSION)
    assert handled and time.perf_counter() - started < 0.5  # ack returns before the work runs
    assert adapter._speak_voice_only_reply.await_args.args[1] in vfd.WORK_ACKS

    deadline = time.monotonic() + 10
    while not record.exists() and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    argv = json.loads(record.read_text())
    assert argv[:4] == ["-p", "--model", "claude-test", "--dangerously-skip-permissions"]
    assert "Build a dashboard for the gym tracker" in argv[4]

    (watcher,) = process_registry.pending_watchers
    assert watcher["notify_on_complete"] is True
    assert (watcher["session_key"], watcher["platform"], watcher["chat_id"], watcher["user_id"],
            watcher["parent_session_id"]) == (_KEY, "discord", str(_CHAT), str(_USER), _SID)


@pytest.mark.asyncio
async def test_work_request_without_session_falls_through(tmp_path, monkeypatch):
    spawn = MagicMock()
    monkeypatch.setattr(vfd, "spawn_background_task", spawn)
    adapter = _adapter()
    assert not await adapter.try_voice_fast_dispatch(
        _GUILD, _USER, "Build a dashboard for the gym tracker", resolve_session=lambda: (_KEY, ""))
    spawn.assert_not_called()


# ── Decisions vs handed-off task status (Flowdeck delegated rows) are counted apart ────────────────

_ASK = lambda q, p=1: {"question": q, "priority": p, "urgency": "high"}
_DELEGATED = lambda q, state: {"question": q, "priority": 1, "source": "delegated", "delegatedState": state}


def test_board_counts_keeps_decisions_and_handed_off_tasks_apart():
    rows = [_ASK("Approve the refund?"), _ASK("Buy the Twilio number?"), _DELEGATED("Stuck: Migrate invoices", "stuck")]
    assert vfd.board_counts(rows) == "2 decisions need you; 1 handed-off task is stuck"
    rows += [_DELEGATED("Failed: Rotate keys", "failed"), _DELEGATED("Failed: Book venue", "failed")]
    assert vfd.board_counts(rows) == "2 decisions need you; 2 handed-off tasks failed; 1 handed-off task is stuck"
    assert vfd.board_counts([_DELEGATED("Finished, not yet reported: Deploy", "finished")]) == (
        "No decisions need you; 1 handed-off task finished but was never reported")
    assert vfd.board_counts([_ASK("One?")]) == "1 decision needs you"


def test_board_counts_recognizes_delegated_rows_from_an_old_cache_without_source():
    rows = [_ASK("Approve the refund?"), {"question": "Failed: Unblock Kraj", "priority": 1}]
    assert vfd.board_counts(rows) == "1 decision needs you; 1 handed-off task failed"


def test_status_reply_lead_no_longer_counts_delegated_status_as_decisions():
    rows = [_ASK("A?"), _ASK("B?"), _DELEGATED("Stuck: C", "stuck"), _DELEGATED("Failed: D", "failed")]
    reply = vfd.status_reply(vfd.STATUS, {"chairman": {"decisions": rows}, "updated_at": time.time()})
    assert reply.startswith("2 decisions need you; 1 handed-off task failed; 1 handed-off task is stuck. Top three.")
    assert "4 decisions" not in reply
