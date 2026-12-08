"""scripts/voice_live_probe.py: the transcription and handoff-ack checks are deterministic.

On 2026-12-08 the probe flipped PASS->FAIL with no gateway change: it used the newest recording's first utterance
(a new two-segment delegation ask), read only the first VAD segment, and began the ack check while the second
segment was still open. These pin the three fixes: a pinned clip, overlap over every segment, settle-before-judge.
"""

import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "voice_live_probe.py"


def _load():
    spec = importlib.util.spec_from_file_location("voice_live_probe", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lp = _load()


def test_pinned_clip_reads_the_pin_and_ignores_newer_recordings(tmp_path):
    (tmp_path / "probe-clip.flac").write_bytes(b"fLaC")
    (tmp_path / "probe-clip.json").write_text(json.dumps({"audio": "probe-clip.flac", "reference": "what's the status"}))
    path, start, end, ref = lp.pinned_clip(str(tmp_path))
    assert path == str(tmp_path / "probe-clip.flac") and (start, end) == (0.0, 0.0) and ref == "what's the status"


def test_pinned_clip_missing_or_broken_falls_back(tmp_path):
    assert lp.pinned_clip(str(tmp_path)) is None
    (tmp_path / "probe-clip.json").write_text(json.dumps({"audio": "gone.flac", "reference": "x"}))
    assert lp.pinned_clip(str(tmp_path)) is None, "a pin whose audio is gone is not a pin"
    (tmp_path / "probe-clip.json").write_text("{not json")
    assert lp.pinned_clip(str(tmp_path)) is None


def test_overlap_counts_every_vad_segment_not_just_the_first():
    ref = ("Okay, did I not handle the every invoice and the intangible contract? Can you check Slack using UGO and "
           "then if it's been updated, make sure FlowDex updated with the information.")  # the 2026-12-08 clip
    first_only = lp.overlap(ref, ["Okay, did I not handle the..."])
    both = lp.overlap(ref, ["Okay, did I not handle the...", "every invoice and the intangible contract, can you check Slack using Yugo and then if it's been "
                                                         "updated make sure Flowdeck is updated with the information"])
    assert first_only < 0.4 <= both, (first_only, both)
    assert lp.overlap(ref, []) == 0


def test_follow_up_is_a_response_create_after_the_tool_output():
    probe_turn = ["conversation.item.create", "response.create"]
    assert not lp.follow_up_requested(probe_turn + ["conversation.item.create"]), "acked: tool output, no new response"
    assert lp.follow_up_requested(probe_turn + ["conversation.item.create", "response.create"])
    assert not lp.follow_up_requested(probe_turn)


def _probe(**state):
    turn = state.pop("turn", None)
    session = SimpleNamespace(_responding=state.get("responding", False), _turn=turn, _history=[])
    return SimpleNamespace(session=session, source=SimpleNamespace(speaking=state.get("speaking", False)))


def test_quiet_waits_for_an_open_vad_segment_to_close():
    assert lp.quiet(_probe())
    assert not lp.quiet(_probe(turn=SimpleNamespace(speech_started=1.0, speech_stopped=0.0))), "segment still open"
    assert lp.quiet(_probe(turn=SimpleNamespace(speech_started=1.0, speech_stopped=2.0)))
    assert not lp.quiet(_probe(responding=True)) and not lp.quiet(_probe(speaking=True))


def test_settle_restarts_the_hold_when_a_late_transcript_lands():
    p = _probe()

    async def run():
        async def late():
            await asyncio.sleep(0.15)
            p.session._history.append(("user", "late segment"))
        task = asyncio.ensure_future(late())
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        ok = await lp.settle(p, hold=0.3, timeout=3)
        await task
        return ok, loop.time() - t0

    ok, took = asyncio.run(run())
    assert ok and took >= 0.15 + 0.3 - 0.05, took


def test_settle_gives_up_when_never_quiet():
    p = _probe(responding=True)
    assert asyncio.run(lp.settle(p, hold=0.1, timeout=0.3)) is False


def test_ack_check_retries_only_a_routing_miss(monkeypatch):
    results = iter([(False, False, "tool=None ack=None (model did not call delegate_to_yugo) said='Sure'"),
                    (True, True, "tool=delegate_to_yugo ack=clip")])
    calls = []

    async def attempt(cfg):
        calls.append(1)
        return next(results)
    monkeypatch.setattr(lp, "_ack_attempt", attempt)
    lp.RESULTS.clear()
    asyncio.run(lp.ack_check({}))
    name, status, detail = lp.RESULTS[-1]
    assert (name, status, len(calls)) == ("ack_on_handoff", "PASS", 2) and "attempt 2" in detail and "Sure" in detail


def test_ack_check_never_retries_an_ack_failure(monkeypatch):
    calls = []

    async def attempt(cfg):
        calls.append(1)
        return True, False, "tool=delegate_to_yugo ack=None follow_up_response=yes"
    monkeypatch.setattr(lp, "_ack_attempt", attempt)
    lp.RESULTS.clear()
    asyncio.run(lp.ack_check({}))
    assert lp.RESULTS[-1][1] == "FAIL" and len(calls) == 1
