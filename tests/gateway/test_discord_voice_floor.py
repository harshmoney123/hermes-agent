"""One voice per call: the mixer's floor owner is the only source that speaks, a late ack expires
instead of playing behind a reply, and a cut STT-line reply's unheard rest is re-offered only when
the barge-in was noise or a "go on"."""

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

np = pytest.importorskip("numpy")  # optional voice/audio-io extra

from plugins.platforms.discord import adapter_voice_interrupt as avi
from plugins.platforms.discord import voice_mixer as vm

CLIP = b"\x10\x00" * (vm.FRAME_SIZE // 2) * 3   # 60 ms
ACK = b"\x20\x00" * (vm.FRAME_SIZE // 2)


def _sample(frame: bytes) -> int:
    return int(np.frombuffer(frame, dtype=np.int16)[0])


def test_only_the_floor_owner_speaks():
    mx = vm.VoiceMixer()
    mx.owner = "realtime"
    assert mx.play_speech(CLIP, fade_in_ms=0) is False             # legacy clip: dropped, not queued
    assert mx.add_speech(vm.MixerChild(CLIP)) is False
    assert not mx.speech_active and mx.read() == vm.SILENCE_FRAME
    mx.owner = "legacy"                                            # talker hung up: the STT line speaks again
    assert mx.play_speech(CLIP, fade_in_ms=0) and _sample(mx.read()) == 16


def test_an_ack_queued_behind_a_reply_expires_instead_of_playing_late(monkeypatch):
    mx = vm.VoiceMixer()
    clock = [100.0]
    monkeypatch.setattr(vm.time, "monotonic", lambda: clock[0])
    assert mx.play_speech(CLIP * 30, fade_in_ms=0)                 # 1.8 s reply playing
    assert mx.play_speech(ACK, fade_in_ms=0, ack=True)             # queued behind it
    for _ in range(90):
        assert _sample(mx.read()) == 16
    clock[0] += 1.5                                                # it would start 1.5 s late
    assert mx.read() == vm.SILENCE_FRAME and not mx.speech_active


def test_an_ack_on_an_idle_line_plays_at_once_and_is_never_cut_short(monkeypatch):
    mx = vm.VoiceMixer()
    clock = [100.0]
    monkeypatch.setattr(vm.time, "monotonic", lambda: clock[0])
    assert mx.play_speech(ACK * 3, fade_in_ms=0, ack=True)
    assert _sample(mx.read()) == 32
    clock[0] += 5
    assert _sample(mx.read()) == 32                                # started: plays to the end


# ── STT line: the unheard rest of a cut reply ─────────────────────────────────────────────

class _Line(avi.DiscordVoiceInterruptMixin):
    def __init__(self, resume=True):
        self._voice_text_channels = {1: 700}
        self._voice_latency_cfg = {"interrupt": {"resume_unheard": resume}}
        self._speak_voice_only_reply = AsyncMock()

    def _voice_state(self, name):
        return self.__dict__.setdefault(name, {})


REPLY = "Three PRs are open. The billing fix is waiting on CI. The docs PR needs your review."


def _cut_after(line: _Line, played_s: float) -> None:
    now = time.monotonic()
    turn = SimpleNamespace(reply=REPLY, marks={"playback_start": now - played_s})
    line._voice_state("_voice_unheard")[1] = (turn, now)


@pytest.mark.asyncio
@pytest.mark.parametrize("heard", ["sorry, go on", "what?", ""])
async def test_noise_or_a_continue_cue_re_offers_the_unheard_rest(heard):
    line = _Line()
    _cut_after(line, 1.5)                                          # ~22 chars: sentence one was heard
    consumed = await line._voice_resolve_unheard(1, heard)
    line._speak_voice_only_reply.assert_awaited_once_with(
        "700", "To finish what I was saying: The billing fix is waiting on CI. The docs PR needs your review.")
    assert consumed is bool(heard)                                 # a cue is not dispatched as a request
    assert not line._voice_state("_voice_reoffering")


@pytest.mark.asyncio
async def test_a_new_request_supersedes_the_unheard_rest():
    line = _Line()
    _cut_after(line, 1.5)
    assert await line._voice_resolve_unheard(1, "what's on my calendar this afternoon") is False
    line._speak_voice_only_reply.assert_not_awaited()
    assert await line._voice_resolve_unheard(1, "go on") is False  # consumed: only the next turn decides


@pytest.mark.asyncio
async def test_resume_unheard_off_keeps_the_old_drop_the_rest_behaviour():
    line = _Line(resume=False)
    _cut_after(line, 1.5)
    assert await line._voice_resolve_unheard(1, "go on") is False
    line._speak_voice_only_reply.assert_not_awaited()


def test_reoffer_is_exempt_from_the_interrupted_reply_mute():
    line = _Line()
    turn = object()
    line._voice_state("_voice_turns")[1] = turn
    line._voice_state("_voice_interrupted")[1] = (turn, time.monotonic())
    assert line._voice_reply_interrupted(1)
    line._voice_state("_voice_reoffering")[1] = True
    assert not line._voice_reply_interrupted(1)


def test_unplayed_rest_and_continue_cues():
    assert avi.unplayed_rest(REPLY, 0.5) == REPLY                  # cut inside sentence one: retell it whole
    assert avi.unplayed_rest(REPLY, 20) == ""
    assert avi.is_continue_cue("Sorry, go on.") and avi.is_continue_cue("mm-hm")
    assert not avi.is_continue_cue("go on and cancel the billing deploy")
    assert not avi.is_continue_cue("")
