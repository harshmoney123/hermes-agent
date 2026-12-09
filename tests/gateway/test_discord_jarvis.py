"""Jarvis voice front layer: mode switching, fast answers, handoff to a background Yugo run."""

import asyncio
import json
import os
import stat
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.discord import jarvis
from plugins.platforms.discord import voice_turn
from plugins.platforms.discord.adapter import DiscordAdapter

_GUILD, _USER, _CHAT = 1, 42, 700
_KEY, _SID = "agent:main:discord:group:700", "sess-123"


def _session():
    return _KEY, _SID


def _adapter(**jarvis_cfg):
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    adapter._voice_text_channels[_GUILD] = _CHAT
    adapter.__dict__["_voice_latency_cfg_cache"] = voice_turn._merge(
        voice_turn._DEFAULTS, {"jarvis": {"enabled": True, "watch_interval_s": 0.05, **jarvis_cfg}})
    adapter._speak_voice_only_reply = AsyncMock()
    adapter._ack_pcm = AsyncMock(return_value=b"\0" * 64)
    adapter._play_ack_pcm = AsyncMock(return_value=True)
    return adapter


def _llm_reply(monkeypatch, text):
    calls = []

    async def fake_call(**kwargs):
        calls.append(kwargs)
        return text
    monkeypatch.setattr("agent.auxiliary_client.async_call_llm", fake_call)
    monkeypatch.setattr("agent.auxiliary_client.extract_content_or_reasoning", lambda resp: resp)
    return calls


@pytest.mark.parametrize("text,mode,rest,switched", [
    ("Let me talk to Yugo", jarvis.YUGO, "", True),
    ("Can I speak with Hugo", jarvis.YUGO, "", True),
    ("Switch to Yugo", jarvis.YUGO, "", True),
    ("Yugo, what's blocking the deploy?", jarvis.YUGO, "what's blocking the deploy", True),
    ("Put Yugo on", jarvis.YUGO, "", True),
    ("What time is it in Tokyo", jarvis.JARVIS, "What time is it in Tokyo", False),
    ("You go ahead and tell me the time", jarvis.JARVIS, "You go ahead and tell me the time", False),
])
def test_route_from_jarvis(text, mode, rest, switched):
    assert jarvis.route(text, jarvis.JARVIS) == jarvis.Route(mode, rest, switched)


@pytest.mark.parametrize("text,mode,rest,switched", [
    ("Back to Jarvis", jarvis.JARVIS, "", True),
    ("OK, switch back to Jarvis.", jarvis.JARVIS, "", True),
    ("Jarvis, what's two plus two", jarvis.JARVIS, "what's two plus two", True),
    ("Open a ticket for the login bug", jarvis.YUGO, "Open a ticket for the login bug", False),
])
def test_route_from_yugo(text, mode, rest, switched):
    assert jarvis.route(text, jarvis.YUGO) == jarvis.Route(mode, rest, switched)


@pytest.mark.parametrize("raw,say,handoff", [
    ("SAY: Four.", "Four.", ""),
    ("SAY: Checking that for you.\nHANDOFF: Harsha wants ENG-12's status.", "Checking that for you.",
     "Harsha wants ENG-12's status."),
    ("SAY: Sure.\nHANDOFF: none", "Sure.", ""),
    ("HANDOFF: deploy the portal\nafter staging is green", jarvis.HANDOFF_ACKS[0],
     "deploy the portal after staging is green"),
    ("Just plain text", "Just plain text", ""),
    ("", jarvis.FALLBACK_HANDOFF, "(Jarvis produced no reply)"),
])
def test_parse_turn(raw, say, handoff):
    assert jarvis.parse_turn(raw) == jarvis.JarvisTurn(say, handoff)


def test_spoken_result_drops_session_line():
    out = "Tool chatter\n\nI filed ENG-9 and assigned it.\n\nsession_id: local-abc\n"
    assert jarvis.spoken_result(out) == "Tool chatter I filed ENG-9 and assigned it."


@pytest.mark.asyncio
async def test_direct_answer_speaks_without_handoff(monkeypatch):
    calls = _llm_reply(monkeypatch, "SAY: It's four.")
    spawn = MagicMock()
    monkeypatch.setattr("plugins.platforms.discord.voice_fast_dispatch.spawn_background_task", spawn)
    adapter = _adapter()
    assert await adapter.jarvis_reply(_GUILD, _USER, "what's two plus two", resolve_session=_session)
    adapter._speak_voice_only_reply.assert_awaited_once_with(str(_CHAT), "It's four.")
    spawn.assert_not_called()
    assert calls[0]["model"] == "claude-haiku-4-5"
    # the exchange is Jarvis's short-term memory on the next turn
    await adapter.jarvis_reply(_GUILD, _USER, "and times three", resolve_session=_session)
    roles = [m["role"] for m in calls[1]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


@pytest.mark.asyncio
async def test_handoff_plays_clip_and_spawns_yugo_with_session_route(monkeypatch, tmp_path):
    _llm_reply(monkeypatch, "SAY: Checking that for you.\nHANDOFF: Status of the Numix onboarding ticket.")
    spawn = MagicMock(return_value="proc_abc")
    monkeypatch.setattr("plugins.platforms.discord.voice_fast_dispatch.spawn_background_task", spawn)
    monkeypatch.setattr("terminal_backends.process_registry.process_registry.get", lambda pid: None)
    adapter = _adapter(workdir=str(tmp_path))

    started = time.perf_counter()
    assert await adapter.jarvis_reply(_GUILD, _USER, "where are we on Numix onboarding", resolve_session=_session)
    assert time.perf_counter() - started < 0.5  # Yugo runs in the background, not on the turn
    adapter._play_ack_pcm.assert_awaited_once()  # the ack is a cached clip, not TTS
    adapter._speak_voice_only_reply.assert_not_awaited()

    command = spawn.call_args.args[0]
    assert command.startswith("hermes chat -Q --yolo --query-file ")
    assert spawn.call_args.kwargs["session_id"] == _SID
    brief = Path(command.rsplit(" ", 1)[1]).read_text(encoding="utf-8")
    assert "where are we on Numix onboarding" in brief and "Status of the Numix onboarding ticket." in brief
    assert "Do not restart the Hermes gateway" in brief


@pytest.mark.asyncio
async def test_llm_failure_hands_the_utterance_to_yugo(monkeypatch):
    async def boom(**kwargs):
        raise TimeoutError("slow")
    monkeypatch.setattr("agent.auxiliary_client.async_call_llm", boom)
    spawn = MagicMock(return_value="proc_x")
    monkeypatch.setattr("plugins.platforms.discord.voice_fast_dispatch.spawn_background_task", spawn)
    monkeypatch.setattr("terminal_backends.process_registry.process_registry.get", lambda pid: None)
    adapter = _adapter()
    assert await adapter.jarvis_reply(_GUILD, _USER, "deploy the portal", resolve_session=_session)
    spawn.assert_called_once()
    adapter._ack_pcm.assert_awaited_with(jarvis.FALLBACK_HANDOFF)


@pytest.mark.asyncio
async def test_mode_switch_is_acknowledged_and_sticks_until_rejoin(monkeypatch):
    adapter = _adapter()
    assert await adapter.jarvis_route(_GUILD, "Let me talk to Yugo") == ("handled", "")
    adapter._ack_pcm.assert_awaited_with(jarvis.TO_YUGO_ACK)
    assert await adapter.jarvis_route(_GUILD, "what's on the board") == (jarvis.YUGO, "what's on the board")
    adapter.jarvis_reset(_GUILD)
    assert await adapter.jarvis_route(_GUILD, "what's on the board") == (jarvis.JARVIS, "what's on the board")


@pytest.mark.asyncio
async def test_gateway_injected_note_goes_to_yugo_without_switching():
    note = "[The gateway just restarted while Harsha was on the voice call. Say only: 'I'm back.']"
    adapter = _adapter()
    assert await adapter.jarvis_route(_GUILD, note) == (jarvis.YUGO, note)
    assert await adapter.jarvis_route(_GUILD, "what time is it") == (jarvis.JARVIS, "what time is it")


@pytest.mark.asyncio
async def test_disabled_jarvis_is_off():
    adapter = _adapter()
    adapter.__dict__["_voice_latency_cfg_cache"] = voice_turn._merge(voice_turn._DEFAULTS, {})
    assert await adapter.jarvis_route(_GUILD, "Talk to Yugo") == ("off", "Talk to Yugo")
    assert not await adapter.jarvis_reply(_GUILD, _USER, "hi", resolve_session=_session)


@pytest.mark.asyncio
async def test_without_session_yugo_runs_for_real_and_jarvis_speaks_the_result(monkeypatch, tmp_path):
    from terminal_backends.process_registry import process_registry
    monkeypatch.setattr(process_registry, "_spawn_env", lambda env_vars: dict(os.environ))
    record = tmp_path / "argv.json"
    fake_hermes = tmp_path / "hermes"
    fake_hermes.write_text(
        "#!/usr/bin/env python3\nimport json, sys\n"
        f"json.dump(sys.argv[1:], open({str(record)!r}, 'w'))\n"
        "print('Filed ENG-77 for the login bug.')\nprint()\nprint('session_id: local-x')\n")
    fake_hermes.chmod(fake_hermes.stat().st_mode | stat.S_IEXEC)
    _llm_reply(monkeypatch, "SAY: Got it, handing that to Yugo.\nHANDOFF: File a bug for the login failure.")
    adapter = _adapter(hermes_bin=str(fake_hermes), workdir=str(tmp_path))

    assert await adapter.jarvis_reply(_GUILD, _USER, "file a bug for the login failure",
                                      resolve_session=lambda: (_KEY, ""))
    deadline = time.monotonic() + 15
    while not adapter._speak_voice_only_reply.await_count and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    assert json.loads(record.read_text())[:4] == ["chat", "-Q", "--yolo", "--query-file"]
    adapter._speak_voice_only_reply.assert_awaited_once_with(str(_CHAT), "Yugo finished. Filed ENG-77 for the login bug.")
    (handoff,) = adapter._jarvis_state(_GUILD)["handoffs"]
    assert handoff["exit_code"] == 0
    assert "finished" in jarvis.describe_handoffs([handoff], time.time())
