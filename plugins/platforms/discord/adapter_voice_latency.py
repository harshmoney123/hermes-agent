"""Voice-call latency for the Discord adapter: per-turn stage timing, model warm-up on join, a
pre-synthesized instant ack, and sentence-streamed reply playback (the gateway's streaming-TTS
adapter contract, #60671) so the first sentence plays while later ones synthesize."""
from __future__ import annotations

import asyncio
import functools
import hashlib
import io
import json
import logging
import os
import random
import tempfile
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Optional

from gateway.platforms.base import AudioFormat, StreamingTTSHandle
from gateway.platforms.event import MessageType

logger = logging.getLogger("plugins.platforms.discord.adapter")

_RECENT_ACK_S = 4.0         # a second ack inside this window (instant + first tool call) is noise
_IDLE_PLAYER_WAIT_S = 3.0   # how long a reply waits for an in-flight ack clip to finish
_STREAM_SPEAK_WAIT_S = 120.0  # synthesis of a whole streamed reply (playback drains on its own)
VOICE_REPLY_SPOKEN = "voice_reply_spoken"  # send() metadata: this final reply was already voiced


def _sibling(name: str):
    """Sibling module: flat import (plugin dir on sys.path) else package-relative."""
    import importlib
    try:
        return importlib.import_module(name)
    except ImportError:
        return importlib.import_module(f"plugins.platforms.discord.{name}")


@dataclass
class DiscordStreamingTTSHandle(StreamingTTSHandle):
    guild_id: int = 0
    speech: Any = None


class DiscordVoiceLatencyMixin:
    _voice_clients: dict[int, Any]
    _voice_receivers: dict[int, Any]
    _voice_text_channels: dict[int, Any]
    _voice_mixers: dict[int, Any]
    _voice_fx_cfg: dict[str, Any]

    # ── config / lookup ───────────────────────────────────────────────────────────────────

    @property
    def _voice_latency_cfg(self) -> dict[str, Any]:
        cfg = self.__dict__.get("_voice_latency_cfg_cache")
        if cfg is None:
            cfg = self.__dict__["_voice_latency_cfg_cache"] = _sibling("voice_turn").read_voice_latency_config()
        return cfg

    def _voice_state(self, name: str) -> dict:
        return self.__dict__.setdefault(name, {})

    def _voice_guild_for_chat(self, chat_id: Any) -> Optional[int]:
        return next((gid for gid, ch in list(getattr(self, "_voice_text_channels", {}).items())
                     if str(ch) == str(chat_id)), None)

    # ── per-turn latency record ───────────────────────────────────────────────────────────

    def _open_voice_turn(self, guild_id: int, user_id: int, *, audio_s: float, endpoint_ms: float,
                         utterance_at: float, stt_done_at: float, transcript: str = "") -> Any:
        turn = _sibling("voice_turn").VoiceTurnTimer(
            guild_id=guild_id, user_id=user_id, audio_s=audio_s, endpoint_ms=endpoint_ms,
            utterance_at=utterance_at, stt_done_at=stt_done_at, transcript=transcript)
        span = getattr(self, "_recording_span", lambda *a: None)(guild_id, utterance_at, audio_s)
        if span:
            turn.recording, turn.rec_span = span
        prev = self._voice_state("_voice_turns").get(guild_id)
        if prev is not None and not prev.logged:
            log = _sibling("voice_turn_log")
            if log.is_continuation(transcript, prev.transcript, prev.reply):
                prev.logged = True  # superseded by the merged turn below
            else:
                turn.correction = log.classify_correction(
                    transcript, prev.transcript, prev.reply, turn.opened_wall - prev.opened_wall)
                self._log_voice_turn(prev)
        self._voice_state("_voice_turns")[guild_id] = turn
        return turn

    def _log_voice_turn(self, turn: Any) -> None:
        """Write *turn*'s voice-turns.jsonl row once (``voice.turn_log`` in config.yaml, default on)."""
        if turn is None or turn.logged:
            return
        turn.logged = True
        if self._voice_latency_cfg.get("turn_log") and turn.transcript:
            log = _sibling("voice_turn_log")
            log.append_turn_row(log.build_turn_row(turn))

    def _flush_voice_turn(self, guild_id: int) -> None:
        self._log_voice_turn(self._voice_state("_voice_turns").get(guild_id))

    def _note_voice_turn(self, guild_id: Optional[int], *, reply: Optional[str] = None,
                         route: Optional[str] = None, intent: Optional[str] = None,
                         handoff_id: Optional[str] = None) -> None:
        """Record what answered the current turn. First route/reply wins (a later ack or progress
        line never overwrites the answer); handoff/intent fill in when known."""
        turn = self._voice_state("_voice_turns").get(guild_id) if guild_id is not None else None
        if turn is None or turn.logged:
            return
        if reply and not turn.reply:
            turn.reply = str(reply)
        if route and not turn.route:
            turn.route = route
        if intent and not turn.intent:
            turn.intent = str(intent)[:200]
        if handoff_id and not turn.handoff_id:
            turn.handoff_id = str(handoff_id)

    def _mark_voice_turn(self, guild_id: Optional[int], stage: str, *, mode: Optional[str] = None,
                         at: Optional[float] = None) -> None:
        turn = self._voice_state("_voice_turns").get(guild_id) if guild_id is not None else None
        if turn is None or turn.emitted:
            return
        if mode and not turn.mode:
            turn.mode = mode
        turn.mark(stage, at)
        if stage == "playback_start":
            _sibling("voice_turn").emit_turn_record(turn, log_to_file=bool(self._voice_latency_cfg.get("latency_log")))

    def note_streaming_tts_text(self, chat_id: str) -> None:
        """First reply text reached the streaming-TTS consumer (agent worker thread; dict writes only)."""
        self._mark_voice_turn(self._voice_guild_for_chat(chat_id), "llm_first_text")

    def _wants_auto_tts(self, event, session_key, interrupt_event, text_content, media_files) -> bool:
        # Called when the final reply is ready: on the whole-file path that is the first reply text.
        if event.message_type == MessageType.VOICE:
            gid = self._voice_guild_for_chat(event.source.chat_id)
            self._mark_voice_turn(gid, "llm_first_text")
            turn = self._voice_state("_voice_turns").get(gid)
            # Only the turn this reply answers: a slow agent reply must not land on a newer turn.
            if turn is not None and (event.text or "").strip() and (event.text or "").strip() in turn.transcript:
                self._note_voice_turn(gid, reply=text_content, route="agent")
        return super()._wants_auto_tts(event, session_key, interrupt_event, text_content, media_files)

    # ── warm-up on join ───────────────────────────────────────────────────────────────────

    def _start_voice_warmup(self) -> None:
        if not self._voice_latency_cfg.get("preload"):
            return
        task = self.__dict__.get("_voice_warmup_task")
        if task is None or task.done():
            self.__dict__["_voice_warmup_task"] = asyncio.ensure_future(self._warm_voice_models())

    async def _warm_voice_models(self) -> None:
        """STT model + one silent decode, local TTS model, and the ack clips — all before the first
        utterance so none of it lands on a live turn. Best-effort, logged."""
        started = time.monotonic()
        stt_ms = tts = None
        try:
            from speech.transcription.transcriber import warm_local_stt_model
            stt_ms = await asyncio.to_thread(warm_local_stt_model)
        except Exception:
            logger.debug("voice STT warm-up skipped", exc_info=True)
        try:
            from speech.synthesis.lifecycle import warm_tts_provider
            tts = await asyncio.to_thread(warm_tts_provider)
        except Exception:
            logger.debug("voice TTS warm-up skipped", exc_info=True)
        if (jarvis_cfg := self._voice_latency_cfg.get("jarvis") or {}).get("enabled"):
            logger.info("Jarvis warm-up done in %dms", await _sibling("jarvis").warm(jarvis_cfg))
        if ((self._voice_latency_cfg.get("instant_ack") or {}).get("enabled") or self._voice_fx_cfg.get("ack_enabled")
                or jarvis_cfg.get("enabled")):
            fast = (*_sibling("voice_fast_dispatch").WORK_ACKS, _sibling("pipecat_dispatcher").JOB_ACK) if (
                self._voice_latency_cfg.get("fast_dispatch") or {}).get("enabled") else ()
            jarvis = _sibling("jarvis").SPOKEN_PHRASES if jarvis_cfg.get("enabled") else ()
            for phrase in [*self._ack_phrases(), *self._PROGRESS_PHRASES, *fast, *jarvis]:
                await self._ack_pcm(phrase)
        logger.info("Voice warm-up done in %dms (stt=%sms, tts=%s, acks=%d)",
                    int((time.monotonic() - started) * 1000), stt_ms,
                    (tts or {}).get("action"), len(self._voice_state("_ack_pcm_cache")))

    # ── acks: pre-synthesized, cached in memory + on disk ─────────────────────────────────

    def _ack_phrases(self) -> list:
        from plugins.platforms.discord.adapter import _default_voice_ack_phrases
        return list(self._voice_fx_cfg.get("ack_phrases") or _default_voice_ack_phrases())

    @staticmethod
    def _ack_cache_key(phrase: str) -> str:
        from tools.tts_tool import _get_provider, _load_tts_config
        cfg = _load_tts_config()
        provider = _get_provider(cfg)
        ident = json.dumps({"p": provider, "cfg": cfg.get(provider), "t": phrase}, sort_keys=True, default=str)
        return hashlib.sha256(ident.encode("utf-8")).hexdigest()[:24]

    async def _ack_pcm(self, phrase: str) -> Optional[bytes]:
        """48 kHz/stereo/s16 PCM for *phrase*: memory, then disk, then synthesize once (never on a
        live turn unless the warm-up was skipped)."""
        cache = self._voice_state("_ack_pcm_cache")
        key = await asyncio.to_thread(self._ack_cache_key, phrase)
        if key in cache:
            return cache[key]
        from hermes_constants import get_hermes_home
        path = os.path.join(str(get_hermes_home()), "cache", "voice_ack", f"{key}.pcm")
        pcm = await asyncio.to_thread(self._load_or_synth_ack, phrase, path)
        if pcm:
            cache[key] = pcm
        return pcm

    @staticmethod
    def _load_or_synth_ack(phrase: str, path: str) -> Optional[bytes]:
        if os.path.isfile(path):
            with open(path, "rb") as fh:
                return fh.read() or None
        from tools.tts_tool import text_to_speech_tool
        tmp = os.path.join(tempfile.gettempdir(), "hermes_voice", f"ack_{uuid.uuid4().hex[:12]}.mp3")
        os.makedirs(os.path.dirname(tmp), exist_ok=True)
        actual = tmp
        try:
            result = json.loads(text_to_speech_tool(text=phrase, output_path=tmp))
            actual = result.get("file_path") or tmp
            if not result.get("success") or not os.path.isfile(actual):
                return None
            pcm = _sibling("voice_mixer").decode_to_pcm(actual)
            if pcm:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path + ".tmp", "wb") as fh:
                    fh.write(pcm)
                os.replace(path + ".tmp", path)
            return pcm
        finally:
            for p in {tmp, actual}:
                with suppress(OSError):
                    os.unlink(p)

    def _ack_recently_played(self, guild_id: int) -> bool:
        return time.monotonic() - self._voice_state("_last_ack_at").get(guild_id, 0.0) < _RECENT_ACK_S

    async def _play_ack_pcm(self, guild_id: int, pcm: bytes) -> bool:
        """Play a cached ack now: over the mixer when installed, else as a one-shot only when the
        player is idle (never cuts into a reply that already started)."""
        vc = self._voice_clients.get(guild_id)
        if not pcm or vc is None or not vc.is_connected():
            return False
        data = self._lead_silence_bytes() + pcm
        mixer = getattr(self, "_voice_mixers", {}).get(guild_id)
        if mixer is not None:
            if not mixer.play_speech(data, gain=float(self._voice_fx_cfg.get("speech_gain", 1.0)), ack=True):
                return False
        else:
            import discord
            if vc.is_playing():
                return False
            receiver = self._voice_receivers.get(guild_id)
            if receiver:
                receiver.pause()
            loop = asyncio.get_running_loop()

            def _after(error):
                if error:
                    logger.debug("ack playback error: %s", error)
                if receiver:
                    loop.call_soon_threadsafe(receiver.resume)
            vc.play(discord.PCMAudio(io.BytesIO(data)), after=_after)
        self._voice_state("_last_ack_at")[guild_id] = time.monotonic()
        self._reset_voice_timeout(guild_id)
        return True

    async def play_ack_in_voice(self, guild_id: int, phrase: Optional[str] = None) -> bool:
        """Speak a short ack over the ambient bed (first tool call of a turn); no-op without mixer/acks,
        or when an ack already played moments ago (the instant ack covered it)."""
        if not self._voice_fx_cfg.get("ack_enabled") or self._voice_mixers.get(guild_id) is None:
            return False
        if self._ack_recently_played(guild_id):
            return False
        pcm = await self._ack_pcm(phrase or random.choice(self._ack_phrases()))
        return await self._play_ack_pcm(guild_id, pcm) if pcm else False

    def _schedule_instant_ack(self, guild_id: int) -> None:
        ack_cfg = self._voice_latency_cfg.get("instant_ack") or {}
        if not ack_cfg.get("enabled"):
            return
        self._cancel_instant_ack(guild_id)
        delay = max(0.0, float(ack_cfg.get("delay_ms", 700) or 0) / 1000.0)
        self._voice_state("_instant_ack_tasks")[guild_id] = asyncio.ensure_future(
            self._instant_ack_after(guild_id, delay))
        hb = self._voice_state("_progress_tasks").pop(guild_id, None)
        if hb is not None and not hb.done():
            hb.cancel()
        self._voice_state("_progress_tasks")[guild_id] = asyncio.ensure_future(
            self._voice_progress_heartbeat(guild_id))

    def _cancel_instant_ack(self, guild_id: Optional[int]) -> None:
        task = self._voice_state("_instant_ack_tasks").pop(guild_id, None)
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def _instant_ack_after(self, guild_id: int, delay_s: float) -> None:
        await asyncio.sleep(delay_s)
        turn = self._voice_state("_voice_turns").get(guild_id)
        if turn is not None and (turn.has("llm_first_text") or turn.has("tts_first_audio")):
            return
        if self._ack_recently_played(guild_id):
            return
        phrases = self._ack_phrases()
        cache = self._voice_state("_ack_pcm_cache")
        # Prefer a clip already in memory: synthesizing now would defeat the point.
        random.shuffle(phrases)
        pcm = None
        for phrase in phrases:
            key = await asyncio.to_thread(self._ack_cache_key, phrase)
            if key in cache:
                pcm = cache[key]
                break
        if pcm is None:
            logger.debug("instant ack skipped: no pre-synthesized clip yet")
            return
        if await self._play_ack_pcm(guild_id, pcm) and turn is not None:
            turn.ack_at = time.monotonic()

    # Local patch (Harsha, 2026-11-30): never leave him in dead air while a turn runs.
    _PROGRESS_PHRASES = ("Still working on it.", "Still on it, almost there.",
                         "Still going. This one's taking a bit.", "Hang tight, still working.")

    def _voice_session_busy(self, guild_id: int) -> bool:
        chat_id = str(getattr(self, "_voice_text_channels", {}).get(guild_id) or "")
        return bool(chat_id) and any(chat_id in str(k) for k in list(getattr(self, "_active_sessions", {})))

    def _voice_speaking_now(self, guild_id: int) -> bool:
        mixer = getattr(self, "_voice_mixers", {}).get(guild_id)
        if mixer is not None:
            with suppress(Exception):
                return bool(mixer.speech_active)
        vc = self._voice_clients.get(guild_id)
        return bool(vc is not None and vc.is_connected() and vc.is_playing())

    async def _voice_progress_heartbeat(self, guild_id: int) -> None:
        """While the agent is still working on this voice turn, speak a short progress line
        after ``progress_after_s`` of silence (default 12s), up to ``progress_max`` times."""
        ack_cfg = self._voice_latency_cfg.get("instant_ack") or {}
        quiet_s = float(ack_cfg.get("progress_after_s", 12) or 0)
        max_n = int(ack_cfg.get("progress_max", 4) or 0)
        if quiet_s <= 0 or max_n <= 0:
            return
        last_heard, spoken = time.monotonic(), 0
        while spoken < max_n:
            await asyncio.sleep(0.5)
            vc = self._voice_clients.get(guild_id)
            if vc is None or not vc.is_connected():
                return
            if not self._voice_session_busy(guild_id):
                await asyncio.sleep(1.5)  # hand-off gap between turn end and final TTS start
                if not self._voice_session_busy(guild_id):
                    return
            if self._voice_speaking_now(guild_id):
                last_heard = time.monotonic()
                continue
            if time.monotonic() - last_heard < quiet_s:
                continue
            pcm = await self._ack_pcm(self._PROGRESS_PHRASES[spoken % len(self._PROGRESS_PHRASES)])
            if pcm and self._voice_session_busy(guild_id) and not self._voice_speaking_now(guild_id):
                await self._play_ack_pcm(guild_id, pcm)
                logger.info("Voice progress heartbeat %d played (guild=%s)", spoken + 1, guild_id)
            spoken += 1
            last_heard = time.monotonic()

    # ── a live call is voice-only ─────────────────────────────────────────────────────────

    def _in_live_call(self, chat_id: Any) -> bool:
        gid = self._voice_guild_for_chat(chat_id)
        return gid is not None and self.is_in_voice_channel(gid)

    def _should_auto_tts_for_chat(self, chat_id: str) -> bool:
        """The call's text channel always speaks, whatever ``/voice`` says for it outside the call.
        This is also the gate for the streaming-TTS consumer: with ``/voice off`` persisted on the
        channel, every call reply waited for the whole answer and then for whole-file synthesis."""
        return self._in_live_call(chat_id) or super()._should_auto_tts_for_chat(chat_id)

    async def _send_final_text(self, event, session_key, text_content, metadata, *args) -> None:
        """A voice turn's reply in a call was already spoken (streamed, or whole-file auto-TTS);
        mark it so the voice-only ``send`` hook does not speak it a second time."""
        if event.message_type == MessageType.VOICE and self._in_live_call(event.source.chat_id):
            metadata = {**(metadata or {}), VOICE_REPLY_SPOKEN: True}
        await super()._send_final_text(event, session_key, text_content, metadata, *args)

    # ── streaming TTS adapter contract (#60671) ───────────────────────────────────────────

    def supports_streaming_tts(self, chat_id: str, audio_format: AudioFormat) -> bool:
        if not self._voice_latency_cfg.get("stream_playback"):
            return False
        gid = self._voice_guild_for_chat(chat_id)
        return (gid is not None and self.is_in_voice_channel(gid)
                and audio_format.sample_width == 2 and audio_format.channels in (1, 2))

    async def _await_idle_player(self, guild_id: int) -> None:
        """Let an in-flight ack clip finish instead of talking over / cutting it."""
        vc = self._voice_clients.get(guild_id)
        mixer = getattr(self, "_voice_mixers", {}).get(guild_id)
        deadline = time.monotonic() + _IDLE_PLAYER_WAIT_S
        while time.monotonic() < deadline and (
                mixer.speech_active if mixer is not None else bool(vc and vc.is_playing())):
            await asyncio.sleep(0.02)

    async def begin_streaming_tts(self, chat_id: str, audio_format: AudioFormat,
                                  metadata: Optional[dict[str, Any]] = None) -> Optional[StreamingTTSHandle]:
        gid = self._voice_guild_for_chat(chat_id)
        vc = self._voice_clients.get(gid) if gid is not None else None
        if vc is None or not vc.is_connected():
            return None
        if self._voice_reply_interrupted(gid):
            logger.info("VOICE_INTERRUPT declined streamed reply segment (guild=%d)", gid)
            return None
        self._cancel_instant_ack(gid)
        self._mark_voice_turn(gid, "tts_first_audio", mode="stream")
        loop = asyncio.get_running_loop()
        vs = _sibling("voice_stream")
        speech = vs.StreamingSpeech(
            audio_format.sample_rate, audio_format.channels,
            on_first_frame=lambda at: loop.call_soon_threadsafe(
                functools.partial(self._mark_voice_turn, gid, "playback_start", at=at)))
        speech.prepend_silence(len(self._lead_silence_bytes()))
        await self._await_idle_player(gid)
        mixer = getattr(self, "_voice_mixers", {}).get(gid)
        if mixer is not None:
            child = vs.StreamingMixerChild(speech, gain=float(self._voice_fx_cfg.get("speech_gain", 1.0)))
            if not mixer.add_speech(child):  # another source holds the floor (the realtime talker)
                return None
            self._cancel_voice_timeout(gid)
        else:
            self._cancel_voice_timeout(gid)
            if vc.is_playing():
                vc.stop()
            receiver = self._voice_receivers.get(gid)
            if receiver:
                receiver.pause()  # echo prevention, as the whole-file path does

            def _after(error):
                if error:
                    logger.error("Streaming voice playback error: %s", error)
                if receiver:
                    loop.call_soon_threadsafe(receiver.resume)
                loop.call_soon_threadsafe(self._reset_voice_timeout, gid)
            vc.play(vs.StreamingSpeechSource(speech), after=_after)
        self._register_voice_stream(gid, speech)
        self._watch_streaming_tts_end(gid, self._voice_tts_begin(gid), speech)
        logger.info("[%s] Streaming TTS into voice channel (guild=%d, %d Hz)", self.name, gid, audio_format.sample_rate)
        return DiscordStreamingTTSHandle(chat_id=chat_id, audio_format=audio_format, guild_id=gid, speech=speech)

    async def _speak_voice_only_reply(self, chat_id: str, content: str) -> None:
        """Speak a reply with no text post (voice-only call): streamed when possible, else whole-file."""
        gid = self._voice_guild_for_chat(chat_id)
        session = self.realtime_session(gid) if gid is not None else None
        if session is not None:  # one voice per call: hand the text to the realtime talker, never a 2nd TTS
            if await session.announce(f"[Yugo update to relay briefly] {content[:600]}", say=content[:600]):
                logger.info("Realtime owns voice: relayed reply via talker (%d chars)", len(content))
            else:
                logger.info("Realtime owns voice: talker down, dropped legacy reply (%d chars)", len(content))
            return
        try:
            if await self._speak_streamed(chat_id, content):
                logger.info("[%s] Voice-only: streamed reply (%d chars)", self.name, len(content))
                return
            paths, requested = await self._synthesize_auto_tts(content)
            for path in paths:
                try:
                    await self.play_tts(chat_id=chat_id, audio_path=path)
                finally:
                    with suppress(OSError):
                        os.remove(path)
            if not paths and requested:
                with suppress(OSError):
                    os.remove(requested)
            logger.info("[%s] Voice-only: spoke unspoken final reply (%d chars)", self.name, len(content))
        except Exception as exc:  # health: allow BLE001 -- a failed spoken reply is logged, never crashes the call
            logger.warning("[%s] Voice-only: could not speak reply: %s", self.name, exc)

    async def _speak_streamed(self, chat_id: str, content: str) -> bool:
        """Speak a reply produced outside an agent turn (Jarvis, job results) sentence by sentence,
        so sentence one plays while the rest synthesize. False when nothing became audible
        (streaming off/unsupported/declined, or failed before audio): the caller speaks it whole."""
        from gateway.streaming_tts_consumer import StreamingTTSConsumer
        from tools.tts_tool import _load_tts_config
        consumer = StreamingTTSConsumer(self, chat_id, _load_tts_config(), asyncio.get_running_loop())
        if not consumer.active or not self.supports_streaming_tts(chat_id, consumer._audio_format):
            return False
        consumer.on_delta(self.prepare_tts_text(content))
        consumer.finish()
        consumer.start()
        await consumer.wait_complete(timeout=_STREAM_SPEAK_WAIT_S)
        if not consumer.done and not consumer.audible:
            consumer.abort("no audio before timeout")  # the whole-file fallback speaks it instead
        return consumer.suppress_whole_file

    async def write_streaming_tts(self, handle: StreamingTTSHandle, chunk: bytes) -> None:
        speech = getattr(handle, "speech", None)
        if speech is not None and not handle.aborted:
            speech.write(chunk)

    async def finish_streaming_tts(self, handle: StreamingTTSHandle, *, interrupted: bool = False) -> None:
        """Mark end-of-text and return: playback drains on its own (the gateway's 10s finalise wait
        must not cut a long reply)."""
        speech = getattr(handle, "speech", None)
        if speech is not None:
            speech.finish()
        if getattr(self, "_voice_mixers", {}).get(getattr(handle, "guild_id", None)) is not None:
            self._reset_voice_timeout(handle.guild_id)

    async def abort_streaming_tts(self, handle: StreamingTTSHandle, error: Optional[str] = None) -> None:
        speech = getattr(handle, "speech", None)
        handle.aborted = True
        if speech is None or speech.aborted:
            return
        speech.abort()  # the source/child returns None on its next frame -> playback stops
        logger.info("Streaming voice reply aborted (guild=%s): %s", getattr(handle, "guild_id", "?"), error)
