"""A live voice call's timing rows land in this profile's logs/voice-latency.jsonl
(``gateway/voice_realtime/latency.py``), stamped with the call they belong to."""

from __future__ import annotations

import asyncio
import json

from gateway.voice_realtime import calls as calls_mod
from gateway.voice_realtime.calls import GrokVoiceCalls
from speech.voice.grok_live_client import load_surface_config

GUILD = 111


class _Recorder:
    """Stands in for GrokVoiceSession: keeps its keyword arguments, opens nothing."""

    made: list[dict] = []

    def __init__(self, cfg, **kwargs):
        _Recorder.made.append(kwargs)
        self.alive = True

    def start(self):
        pass

    def set_armed(self, armed):
        pass


class _Transport:
    def forget(self, guild_id):
        pass


def _start(monkeypatch, tmp_path, voice):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(calls_mod, "GrokVoiceSession", _Recorder)
    _Recorder.made = []
    calls = GrokVoiceCalls(_Transport(), lambda *a: None)

    async def go():
        return calls.start(GUILD, load_surface_config(voice))

    assert asyncio.run(go()) is True
    return _Recorder.made[-1]["on_timing"]


def _rows(tmp_path):
    return [json.loads(line) for line in (tmp_path / "logs" / "voice-latency.jsonl").read_text().splitlines()]


def test_a_calls_rows_are_appended_to_the_profiles_voice_latency_log(monkeypatch, tmp_path):
    on_timing = _start(monkeypatch, tmp_path, {"realtime": {"enabled": True, "model": "gpt-realtime"}})
    on_timing({"kind": "turn", "status": "completed", "first_audio_ms": 812})
    on_timing({"kind": "barge_in", "heard_ms": 0, "before_audio": True})
    turn, barge = _rows(tmp_path)
    assert turn["kind"] == "turn" and turn["first_audio_ms"] == 812
    assert turn["guild"] == GUILD and turn["model"] == "gpt-realtime" and turn["src"] == "live"
    assert turn["at"].endswith("+00:00") and barge["kind"] == "barge_in"


def test_the_log_stays_with_the_profile_the_call_started_in(monkeypatch, tmp_path):
    on_timing = _start(monkeypatch, tmp_path / "a", {"realtime": {"enabled": True}})
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "b"))  # rows arrive later, on a session thread
    on_timing({"kind": "turn", "status": "completed"})
    assert len(_rows(tmp_path / "a")) == 1
    assert not (tmp_path / "b" / "logs" / "voice-latency.jsonl").exists()
