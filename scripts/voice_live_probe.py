#!/usr/bin/env python3
"""Synthetic live voice probe: after a gateway restart, is the Discord voice line actually working?

Run under the gateway runtime (it imports the gateway's code tree and reads its config.yaml):
    <gateway venv>/bin/python ~/.hermes/hermes-agent/scripts/voice_live_probe.py [--repo ~/.hermes/hermes-agent] [--json]
(~/.hermes/voice-eval/live_probe.py is a shim that runs this file; cron jobs call that path.)
Prints PASS/FAIL/SKIP per check; exit code 1 if any check FAILs.

Checks
  discord_connected     the RUNNING gateway (gateway_state.json): process alive, discord platform connected,
                        written by that same process.
  gateway_code_current  the running gateway's code_sha contains the voice commits (REQUIRED). FAIL = restart
                        still pending.
  realtime_talker_loads voice.realtime config + key + the tree's talker INSTRUCTIONS/TOOLS open a real realtime
                        session (session.update accepted) on the configured deployment.
  transcription         a PINNED real mic clip (~/.hermes/voice-eval/probe-clip.json + .flac: one clean utterance of
                        Harsha's, left/mic channel) is streamed through the same RealtimeVoiceSession path; after the
                        turn settles, ALL his transcribed segments must cover >=40% of the reference words. Fallback
                        when the pin is missing: the newest recording's first utterance (reported as unpinned).
  sensor_turn_words     the turn row the session writes for that utterance carries his words ("user").
  ack_on_handoff        in a FRESH session (an idle talker, as in a real call), a delegation ask makes the talker
                        call delegate_to_yugo; the cached ack clip is the turn's first audio (row ack="clip") and no
                        second spoken response is requested.

Why pinned + settled + fresh (2026-12-08): the probe flipped PASS->FAIL overnight with no gateway change. A new
recording got word timings at 03:30, so "newest recording" became a 12s two-segment delegation ask. The probe read
only the first VAD segment (22% overlap) and started the ack check while the second segment was still open; that
segment then committed mid-check as a second, un-acked delegate_to_yugo with its own spoken follow-up.
  live_rows             rows written by the running gateway since its start: realtime turn rows carry user words and
                        the new tool_call/ack fields. SKIP when no call happened since the restart.

Safety: tools are stubbed (nothing is delegated to Yugo, no Slack/Linear calls); turn rows are collected in
memory, not written to voice-latency.jsonl; the call recorder is off; Hermes state.db is not touched. Cost: two
short realtime sessions (a few cents)."""
from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime

HOME = os.path.expanduser("~/.hermes")
EVAL = os.path.join(HOME, "voice-eval")
RESULTS: list[tuple[str, str, str]] = []


def record(name: str, ok, detail: str) -> None:
    status = "SKIP" if ok is None else "PASS" if ok else "FAIL"
    RESULTS.append((name, status, detail))
    print(f"{status:4}  {name:22} {detail}", flush=True)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", (text or "").lower())


# ── running gateway ──────────────────────────────────────────────────────────────────────────

def gateway_state() -> dict:
    with open(os.path.join(HOME, "gateway_state.json"), encoding="utf-8") as fh:
        return json.load(fh)


def check_discord(st: dict) -> None:
    pid = int(st.get("pid") or 0)
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False
    d = (st.get("platforms") or {}).get("discord") or {}
    ok = alive and st.get("gateway_state") == "running" and d.get("state") == "connected" and d.get("writer_pid") == pid
    record("discord_connected", ok, f"pid={pid} alive={alive} gateway={st.get('gateway_state')} discord={d.get('state')} "
                                    f"writer_pid={d.get('writer_pid')} since={d.get('updated_at')}")


# The voice commits this probe exists to verify (turn-row words, decision/status counts, handoff ack). Checked
# by ancestry, so unrelated commits landing after the restart do not fail the check.
REQUIRED = {"d74b8d96cc": "turn rows carry his words", "ec1db5a016": "decisions vs handed-off counts",
            "a3622f7fd3": "handoff ack clip"}


def check_code(st: dict, repo: str) -> None:
    sha = str(st.get("code_sha") or "")
    if not sha:
        return record("gateway_code_current", False, "gateway_state.json has no code_sha")
    missing = [f"{c} ({why})" for c, why in REQUIRED.items()
               if subprocess.run(["git", "-C", repo, "merge-base", "--is-ancestor", c, sha]).returncode != 0]
    record("gateway_code_current", not missing, f"running {sha[:10]}"
           + (f"; not live yet: {', '.join(missing)} -> restart pending" if missing else "; all voice commits live"))


def gateway_started_at(st: dict) -> float:
    """Wall-clock start of the gateway process (from /proc), 0 if unknown."""
    try:
        return os.stat(f"/proc/{int(st['pid'])}").st_mtime
    except (OSError, KeyError, ValueError):
        return 0.0


def check_live_rows(since: float) -> None:
    rows = []
    try:
        with open(os.path.join(HOME, "logs", "voice-latency.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    if r.get("src") == "realtime" and r.get("kind") == "turn" and \
                            datetime.fromisoformat(r["at"]).timestamp() >= since:
                        rows.append(r)
                except (ValueError, KeyError):
                    continue
    except OSError:
        pass
    if not rows:
        return record("live_rows", None, "no realtime call since the gateway started")
    with_words = sum(1 for r in rows if (r.get("user") or "").strip())
    new_fields = sum(1 for r in rows if "tool_call" in r and "ack" in r)
    handoffs = [r for r in rows if r.get("tool") == "delegate_to_yugo"]
    acked = [r for r in handoffs if r.get("ack") == "clip"]
    fa = [r["first_audio"] for r in acked if r.get("first_audio") is not None]
    record("live_rows", with_words > 0 and new_fields == len(rows),
           f"{len(rows)} turns since restart, {with_words} with his words, {new_fields} with tool_call/ack; "
           f"handoffs {len(handoffs)}, acked {len(acked)}" + (f", ack first_audio avg {round(sum(fa)/len(fa))}ms" if fa else ""))


# ── realtime path (same code tree + config + deployment as the gateway) ──────────────────────

def load_config(repo: str) -> dict:
    sys.path.insert(0, repo)
    from plugins.platforms.discord import realtime_voice as rv
    cfg = dict(rv.read_realtime_config())
    env = str(cfg.get("api_key_env") or "")
    if env and not os.getenv(env):  # the gateway loads .env at boot; the probe reads it the same way
        from plugins.platforms.discord import realtime_talker as rt
        if value := rt._env(env):
            os.environ[env] = value
    return cfg


def pick_clip() -> tuple[str, float, float, str] | None:
    """Newest stereo call recording that has word timings: one 3-12s utterance with >= 6 words."""
    for path in sorted(glob.glob(os.path.join(HOME, "voice-recordings", "*.stereo.mp3")), reverse=True):
        wfile = os.path.join(HOME, "voice-eval", "rec-words", os.path.basename(path) + ".json")
        try:
            with open(wfile, encoding="utf-8") as fh:
                ws = json.load(fh)
        except (OSError, ValueError):
            continue
        utt: list = []
        for w in ws + [[1e9, 1e9, ""]]:
            if utt and (w[0] - utt[-1][1] > 1.0 or w[1] - utt[0][0] > 12):
                if len(utt) >= 6 and utt[-1][1] - utt[0][0] >= 3:
                    return path, utt[0][0], utt[-1][1], " ".join(x[2] for x in utt)
                utt = []
            utt.append(w)
    return None


def pinned_clip(eval_dir: str = EVAL) -> tuple[str, float, float, str] | None:
    """The pinned reference utterance: (audio path, 0, end, reference text), or None when not set up."""
    try:
        with open(os.path.join(eval_dir, "probe-clip.json"), encoding="utf-8") as fh:
            pin = json.load(fh)
        audio = os.path.join(eval_dir, pin["audio"])
        ref = str(pin["reference"]).strip()
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return (audio, 0.0, 0.0, ref) if ref and os.path.isfile(audio) else None


def overlap(reference: str, heard: list[str]) -> float:
    """Share of the reference's distinct words found in everything he was heard saying (all VAD segments)."""
    ref_w = set(words(reference))
    return len(ref_w & set(words(" ".join(heard)))) / max(1, len(ref_w))


def clip_pcm48(path: str, start: float, end: float) -> bytes:
    """Left channel (Harsha's mic) of [start, end] as 48 kHz stereo s16 (left duplicated), like Discord frames."""
    span = ["-ss", f"{max(0, start - 0.2):.2f}", "-to", f"{end + 0.3:.2f}"] if end > start else []  # pinned: whole file
    out = subprocess.run(["ffmpeg", "-v", "error", *span,
                          "-i", path, "-af", "pan=stereo|c0=c0|c1=c0", "-ar", "48000", "-ac", "2", "-f", "s16le", "-"],
                         capture_output=True, check=True)
    return out.stdout


class Probe:
    def __init__(self, cfg: dict):
        from plugins.platforms.discord import realtime_talker as rt, realtime_voice as rv
        self.rv, self.rows, self.tool_calls, self.sent = rv, [], [], []
        cfg = {**cfg, "record": False}

        async def run_tool(name, args):  # stub: nothing real is delegated or looked up
            self.tool_calls.append((name, args))
            return json.dumps({"status": "started", "job": "probe"} if name == "delegate_to_yugo"
                              else {"note": "probe stub, no data"})
        self.source = rv.RealtimeAudioSource()
        self.session = rv.RealtimeVoiceSession(0, cfg, api_key=rv.resolve_api_key(cfg), source=self.source,
                                               run_tool=run_tool, tools=rt.TOOLS,
                                               instructions=str(cfg.get("instructions") or rt.INSTRUCTIONS),
                                               log_row=self.rows.append)
        orig = self.session._send

        async def spy(event):
            self.sent.append(event.get("type"))
            return await orig(event)
        self.session._send = spy
        self.played = 0
        self._stop = threading.Event()
        threading.Thread(target=self._drain, daemon=True).start()  # stand-in for Discord's player thread

    def _drain(self):
        while not self._stop.is_set():
            chunk = self.source.read()
            if any(chunk[:64]):
                self.played += len(chunk)
            time.sleep(0.02)

    async def close(self):
        self._stop.set()
        await self.session.close()


def quiet(p: "Probe") -> bool:
    """Nothing in flight: no response, no audio playing, no open VAD segment (speech started, not stopped)."""
    s, turn = p.session, p.session._turn
    open_seg = turn is not None and bool(turn.speech_started) and not turn.speech_stopped
    return not s._responding and not p.source.speaking and not open_seg


async def settle(p: "Probe", hold: float = 2.0, timeout: float = 25) -> bool:
    """Wait until the session has been quiet, with no new history entry (late transcripts), for *hold* seconds."""
    end, since, n = time.monotonic() + timeout, None, -1
    while time.monotonic() < end:
        cur = len(p.session._history)
        if not quiet(p) or cur != n:
            since, n = time.monotonic(), cur
        elif time.monotonic() - since >= hold:
            return True
        await asyncio.sleep(0.05)
    return False


async def wait_for(pred, timeout: float) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        await asyncio.sleep(0.05)
    return bool(pred())


async def realtime_checks(cfg: dict) -> None:
    if not cfg.get("enabled"):
        record("realtime_talker_loads", False, "voice.realtime.enabled is false")
        return
    p = Probe(cfg)
    t = time.monotonic()
    ok = await p.session.start(wait_s=10)
    record("realtime_talker_loads", ok, f"model={p.session.model} voice={cfg.get('voice')} "
                                        f"connect+session.update {round((time.monotonic() - t) * 1000)}ms"
           + ("" if ok else f" failures={p.session.failures} fatal={p.session._fatal!r}"))
    if not ok:
        await p.close()
        for name in ("transcription", "sensor_turn_words", "ack_on_handoff"):
            record(name, False, "talker did not connect")
        return
    try:
        await transcription_check(p, cfg)
    finally:
        await p.close()
    await ack_check(cfg)


async def transcription_check(p: "Probe", cfg: dict) -> None:
    clip, pinned = pinned_clip(), True
    if clip is None:
        clip, pinned = pick_clip(), False
    if clip is None:
        record("transcription", False, "no pinned probe-clip.json and no stereo recording with rec-words timings")
        record("sensor_turn_words", False, "no clip")
        return
    path, s, e, ref = clip
    pcm = clip_pcm48(path, s, e)
    frame = p.rv.FRAME_48K

    def feed():
        for i in range(0, len(pcm) - frame + 1, frame):
            p.session.feed_pcm48(pcm[i:i + frame])
            time.sleep(0.02)
    await asyncio.to_thread(feed)
    # The silence pump closes his last segment ~0.4s after the audio ends and its transcript lands later still:
    # judge only once the session has settled, over every segment he was heard in.
    settled = await settle(p)
    said = [x for r, x in p.session._history if r == "user"]
    ov = overlap(ref, said)
    where = os.path.basename(path) + ("" if pinned else f"@{s:.1f}-{e:.1f}s (UNPINNED: newest recording)")
    record("transcription", bool(said) and ov >= 0.4,
           f"model={cfg.get('transcription_model')} clip={where} segments={len(said)} overlap={ov:.0%} "
           f"heard={' / '.join(said)[:90]!r}" + ("" if settled else " (did not settle in 25s)"))
    turn = next((r for r in p.rows if r.get("kind") == "turn"), None)
    record("sensor_turn_words", bool(turn and (turn.get("user") or "").strip()),
           f"row.user={((turn or {}).get('user') or '')[:90]!r} first_audio={(turn or {}).get('first_audio')}ms"
           if turn else "no turn row written")


ASK = "Have Yugo check what we owe AWS this month and whether the new card covers it."


def follow_up_requested(sent: list) -> bool:
    """A second spoken response: a response.create after the tool output (the 2nd conversation.item.create)."""
    creates = [i for i, x in enumerate(sent) if x == "conversation.item.create"]
    return len(creates) > 1 and "response.create" in sent[creates[1] + 1:]


async def ack_check(cfg: dict, attempts: int = 2) -> None:
    """A fresh, idle session (as when he asks in a real call), so nothing from the transcription turn can overlap.
    This checks the ack MECHANISM. Whether the model routes an ask to Yugo is the voice-RSI replay's job, so a turn
    where the model never called delegate_to_yugo (seen 1 in 9 on 2026-12-08) is retried once in a new session and
    reported; a missing clip, wrong first audio or a follow-up response is never retried."""
    misses = []
    for attempt in range(1, attempts + 1):
        res = await _ack_attempt(cfg)
        if res is None:
            return
        got, ok, detail = res
        if got or attempt == attempts:
            note = f" [attempt {attempt}; earlier: model did not call delegate_to_yugo, said {'; '.join(misses)}]" if misses else ""
            return record("ack_on_handoff", ok, detail + note)
        misses.append(repr(detail.split("said=", 1)[-1][:60]))


async def _ack_attempt(cfg: dict):
    p = Probe(cfg)
    try:
        voice = str(cfg.get("voice") or p.rv.DEFAULT_VOICE)
        p.session.ack_pcm = p.rv.load_ack_clip(voice)  # what the adapter does at join
        if not p.session.ack_pcm:
            record("ack_on_handoff", False, f"no cached ack clip for voice {voice} ({p.rv.ack_clip_path(voice)}); "
                                            "the gateway synthesizes it on the first call")
            return None
        if not await p.session.start(wait_s=10):
            record("ack_on_handoff", False, "second talker session did not connect")
            return None
        await settle(p, hold=0.5, timeout=10)
        n_rows, n_sent, played0 = len(p.rows), len(p.sent), p.played
        p.session._turn = p.rv._Turn(speech_stopped=time.monotonic())
        await p.session._send({"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": ASK}]}})
        await p.session._send({"type": "response.create"})
        got = await wait_for(lambda: any(r.get("tool") == "delegate_to_yugo" for r in p.rows[n_rows:]), 20)
        row = next((r for r in p.rows[n_rows:] if r.get("tool") == "delegate_to_yugo"), {})
        await asyncio.sleep(1.0)
        second = follow_up_requested(p.sent[n_sent:])
        ok = got and row.get("ack") == "clip" and p.played > played0 and not second
        said = next((r.get("assistant") for r in p.rows[n_rows:] if r.get("assistant")), "")
        return got, ok, (f"tool={row.get('tool')} ack={row.get('ack')} first_audio={row.get('first_audio')}ms "
                         f"tool_call={row.get('tool_call')}ms played={p.played - played0}B "
                         f"follow_up_response={'yes' if second else 'no'}"
                         + ("" if got else f" (model did not call delegate_to_yugo) said={said[:80]!r}"))
    finally:
        await p.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.join(HOME, "hermes-agent"))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    try:
        st = gateway_state()
        check_discord(st)
        check_code(st, a.repo)
        since = gateway_started_at(st)
    except (OSError, ValueError) as exc:
        record("discord_connected", False, f"gateway_state.json unreadable: {exc}")
        since = 0.0
    try:
        asyncio.run(realtime_checks(load_config(a.repo)))
    except Exception as exc:  # report, do not crash: the probe's job is a verdict per check
        record("realtime_talker_loads", False, f"{type(exc).__name__}: {str(exc)[:200]}")
    check_live_rows(since) if since else record("live_rows", None, "gateway start time unknown")
    fails = [n for n, s, _ in RESULTS if s == "FAIL"]
    print(f"\n{'FAIL' if fails else 'PASS'}: {len(RESULTS) - len(fails)}/{len(RESULTS)} not failing"
          + (f" (failed: {', '.join(fails)})" if fails else ""))
    if a.json:
        print(json.dumps([{"check": n, "status": s, "detail": d} for n, s, d in RESULTS]))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
