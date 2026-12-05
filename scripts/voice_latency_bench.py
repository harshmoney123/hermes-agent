#!/usr/bin/env python3
"""Per-stage voice latency on THIS machine: endpoint, STT, and time-to-first-audio TTS.

Run with the gateway's interpreter (it has faster-whisper / kokoro-onnx / edge-tts), from the repo root:

    <gateway-venv>/bin/python scripts/voice_latency_bench.py [--wav utterance.wav] [--runs 3]

Measures warm-model numbers (the gateway preloads on voice join):
  * convert: Discord PCM (48 kHz stereo) -> 16 kHz WAV via ffmpeg, as the adapter does
  * stt:     faster-whisper per model / beam (int8, CPU), on the utterance
  * eot:     smart-turn v3 end-of-turn inference (if the model file exists)
  * tts:     first audio for edge (whole reply, the old path), edge (first sentence) and
             kokoro (first sentence, warm in-process) + kokoro whole reply
"""
from __future__ import annotations

import argparse
import asyncio
import os
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPLY = ("Sure, I checked the calendar. You have two meetings tomorrow, the first one at nine with the "
         "design team. Want me to move anything?")
FIRST_SENTENCE = "Sure, I checked the calendar."


def _ms(fn, runs: int) -> tuple[float, object]:
    out, times = None, []
    for _ in range(runs):
        t = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times), out


def _row(stage: str, ms: float, note: str = "") -> None:
    print(f"  {stage:38s} {ms:8.0f} ms  {note}")


def _discord_pcm(wav: str) -> bytes:
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-i", wav, "-f", "s16le", "-ar", "48000",
                           "-ac", "2", "pipe:1"], capture_output=True, check=True, timeout=60).stdout


def bench_stt(wav: str, runs: int, models: list[str]) -> None:
    from faster_whisper import WhisperModel
    from plugins.platforms.discord.adapter import VoiceReceiver
    from speech.transcription.local import build_local_transcribe_kwargs
    pcm = _discord_pcm(wav)
    print(f"STT  (utterance {len(pcm) / 192000:.1f}s, warm models, int8 CPU)")
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "u.wav")
        ms, _ = _ms(lambda: VoiceReceiver.pcm_to_wav(pcm, out), runs)
        _row("convert 48k stereo -> 16k wav (ffmpeg)", ms)
        for name in models:
            t = time.perf_counter()
            model = WhisperModel(name, device="cpu", compute_type="int8")
            load_ms = (time.perf_counter() - t) * 1000
            for beam in (5, 1):
                kwargs = build_local_transcribe_kwargs({"language": "en", "local": {"beam_size": beam}})
                kwargs["language"] = "en"
                list(model.transcribe(out, **kwargs)[0])  # first-inference warm-up (preload does this)
                ms, segs = _ms(lambda: list(model.transcribe(out, **kwargs)[0]), runs)
                text = " ".join(s.text.strip() for s in segs)
                _row(f"{name} beam={beam}", ms, f"(load {load_ms:.0f}ms) {text[:48]!r}")


def bench_eot(wav: str, runs: int) -> None:
    from plugins.platforms.discord.voice_smart_turn import SmartTurnModel, default_model_path
    path = default_model_path()
    if not os.path.isfile(path):
        print(f"EOT  skipped: {path} missing")
        return
    model = SmartTurnModel(path)
    pcm = _discord_pcm(wav)
    model.probability_pcm48(pcm)
    ms, p = _ms(lambda: model.probability_pcm48(pcm), runs)
    print("EOT  (smart-turn v3.2 CPU)")
    _row("end-of-turn inference", ms, f"p_complete={p:.2f}")


def _edge_first_audio(text: str, voice: str) -> float:
    """ms until edge-tts delivers its first audio bytes (network round trip)."""
    import edge_tts

    async def run() -> float:
        t, first = time.perf_counter(), float("nan")
        async for chunk in edge_tts.Communicate(text, voice).stream():  # drain fully: clean close
            if first != first and chunk.get("type") == "audio" and chunk.get("data"):
                first = (time.perf_counter() - t) * 1000
        return first
    return asyncio.run(run())


def _edge_whole(text: str, voice: str) -> float:
    import edge_tts
    with tempfile.TemporaryDirectory() as tmp:
        t = time.perf_counter()
        asyncio.run(edge_tts.Communicate(text, voice).save(os.path.join(tmp, "r.mp3")))
        return (time.perf_counter() - t) * 1000


def bench_tts(runs: int, edge_voice: str, kokoro_cfg: dict) -> None:
    print("TTS  (time until the first audio can play)")
    try:
        ms = statistics.median(_edge_whole(REPLY, edge_voice) for _ in range(runs))
        _row("edge: whole reply (old path)", ms)
        ms = statistics.median(_edge_first_audio(FIRST_SENTENCE, edge_voice) for _ in range(runs))
        _row("edge: first sentence, first bytes", ms)
    except Exception as exc:  # health: allow BLE001 -- bench reports an unreachable provider and moves on
        print(f"  edge skipped: {exc!r}")
    from tools import tts_tool_local
    if not tts_tool_local.kokoro_model_files_present(kokoro_cfg):
        print("  kokoro skipped: model files missing")
        return
    t = time.perf_counter()
    tts_tool_local._load_kokoro_for_config(kokoro_cfg)
    load_ms = (time.perf_counter() - t) * 1000
    tts_tool_local.kokoro_synthesize_pcm16("Warm up.", kokoro_cfg)
    ms, pcm = _ms(lambda: tts_tool_local.kokoro_synthesize_pcm16(FIRST_SENTENCE, kokoro_cfg), runs)
    _row("kokoro: first sentence (warm)", ms, f"(load {load_ms:.0f}ms, {len(pcm) / 48000:.2f}s audio)")
    ms, pcm = _ms(lambda: tts_tool_local.kokoro_synthesize_pcm16(REPLY, kokoro_cfg), runs)
    _row("kokoro: whole reply (warm)", ms, f"({len(pcm) / 48000:.2f}s audio, RTF {ms / (len(pcm) / 48):.2f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav", help="utterance to transcribe (default: synthesize one with edge-tts)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--models", default="base,base.en,tiny.en,distil-small.en")
    ap.add_argument("--edge-voice", default="en-GB-RyanNeural")
    ap.add_argument("--kokoro-voice", default="af_heart")
    ap.add_argument("--silence-threshold", type=float, default=0.6)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        wav = args.wav
        if not wav:
            import edge_tts
            wav = os.path.join(tmp, "utterance.mp3")
            asyncio.run(edge_tts.Communicate("Hey, what's the weather like in Seattle tomorrow?",
                                             "en-US-AriaNeural").save(wav))
        print(f"ENDPOINT  silence threshold {args.silence_threshold * 1000:.0f} ms (+<=50 ms poll), was 1500 ms (+<=200 ms)")
        bench_stt(wav, args.runs, [m for m in args.models.split(",") if m])
        bench_eot(wav, args.runs)
        bench_tts(args.runs, args.edge_voice, {"kokoro": {"voice": args.kokoro_voice}})


if __name__ == "__main__":
    main()
