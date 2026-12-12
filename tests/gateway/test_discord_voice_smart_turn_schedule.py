"""End-of-turn schedule (z0live Endpointer): ask smart-turn at probe, again every step, always end
at max. Off by default: the single verdict at min_silence_s stays the behaviour."""

import time
from types import SimpleNamespace

from plugins.platforms.discord import voice_smart_turn, voice_turn
from plugins.platforms.discord.adapter import VoiceReceiver

_SSRC, _USER = 7, 42
_BYTES_PER_SECOND = 48000 * 2 * 2


def _receiver(**kwargs) -> VoiceReceiver:
    receiver = VoiceReceiver(SimpleNamespace(), **kwargs)
    receiver._ssrc_to_user[_SSRC] = _USER
    with receiver._lock:
        receiver._buffers[_SSRC].extend(b"\x01\x00" * (_BYTES_PER_SECOND // 2))
    return receiver


def _silent_for(receiver: VoiceReceiver, last: float, silence_s: float, monkeypatch) -> None:
    receiver._last_packet_time[_SSRC] = last
    monkeypatch.setattr(time, "monotonic", lambda: last + silence_s)


def test_schedule_re_asks_every_step_and_commits_when_the_model_says_done(monkeypatch):
    verdicts = []

    def model(pcm):
        verdicts.append(pcm)
        return len(verdicts) >= 3
    sched = voice_smart_turn.endpoint_schedule({"schedule": {"enabled": True}})
    assert sched == {"first_s": 0.2, "step_s": 0.1, "max_s": 1.2, "threshold": 0.5}
    receiver = _receiver(silence_threshold=sched["first_s"], end_of_turn=model, max_silence=sched["max_s"],
                         eot_step=sched["step_s"])
    real = time.monotonic()
    for silence in (0.21, 0.25):                                    # probe, then inside the step: one ask
        _silent_for(receiver, real, silence, monkeypatch)
        assert receiver.check_silence() == []
    assert len(verdicts) == 1
    _silent_for(receiver, real, 0.32, monkeypatch)
    assert receiver.check_silence() == [] and len(verdicts) == 2
    _silent_for(receiver, real, 0.43, monkeypatch)
    assert [u for u, _ in receiver.check_silence()] == [_USER] and len(verdicts) == 3


def test_schedule_always_ends_the_turn_at_max(monkeypatch):
    receiver = _receiver(silence_threshold=0.2, end_of_turn=lambda pcm: False, max_silence=1.2, eot_step=0.1)
    real = time.monotonic()
    _silent_for(receiver, real, 1.19, monkeypatch)
    assert receiver.check_silence() == []
    _silent_for(receiver, real, 1.21, monkeypatch)
    assert [u for u, _ in receiver.check_silence()] == [_USER]


def test_default_is_the_single_verdict_endpointer(monkeypatch):
    verdicts = []
    cfg = voice_turn._merge(voice_turn._DEFAULTS, {})["smart_turn"]
    assert cfg["schedule"]["enabled"] is False
    sched = voice_smart_turn.endpoint_schedule(cfg)
    assert sched == {"first_s": 0.3, "step_s": 0.0, "max_s": 1.5, "threshold": 0.5}
    receiver = _receiver(silence_threshold=sched["first_s"], end_of_turn=lambda pcm: verdicts.append(1) or False,
                         max_silence=sched["max_s"], eot_step=sched["step_s"])
    real = time.monotonic()
    for silence in (0.31, 0.6, 1.0):
        _silent_for(receiver, real, silence, monkeypatch)
        assert receiver.check_silence() == []
    assert verdicts == [1]                                           # asked once per pause, as before
