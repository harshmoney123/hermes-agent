"""Voice barge-in for the Discord adapter: the receiver's VAD reports speech while the bot is talking
(``VoiceReceiver.set_tts_active``), and :meth:`DiscordVoiceInterruptMixin._handle_vad_interrupt` stops
every playback path in the same call — mixer speech, a streamed reply, or the one-shot player — then
suppresses the rest of the interrupted reply. Each step logs a ``VOICE_INTERRUPT`` line with
monotonic timestamps and the latency from VAD detection."""
from __future__ import annotations

import asyncio
import functools
import logging
import time
from typing import Any, Callable, Optional

logger = logging.getLogger("plugins.platforms.discord.adapter")

_SUPPRESS_REST_S = 30.0  # an interrupted reply's later clips stay muted this long (or until a new turn)
_CONFIRM_TIMEOUT_S = 0.5


class DiscordVoiceInterruptMixin:
    _voice_clients: dict[int, Any]
    _voice_receivers: dict[int, Any]
    _voice_mixers: dict[int, Any]
    # From DiscordVoiceLatencyMixin: _voice_latency_cfg, _voice_state, _voice_speaking_now,
    # _cancel_instant_ack.

    # ── wiring ────────────────────────────────────────────────────────────────────────────

    def _voice_interrupt_kwargs(self, guild_id: int) -> dict[str, Any]:
        """``VoiceReceiver`` kwargs for barge-in (``voice.interrupt`` in config.yaml); empty = off."""
        cfg = self._voice_latency_cfg.get("interrupt") or {}
        if not cfg.get("enabled"):
            return {}
        self.__dict__["_voice_loop"] = asyncio.get_running_loop()
        return {
            "interrupt_callback": functools.partial(self._handle_vad_interrupt, guild_id),
            "interrupt_min_speech_s": float(cfg.get("min_speech_ms", 200)) / 1000.0,
            "interrupt_rms": int(cfg.get("rms_threshold", 500)),
        }

    def _voice_tts_begin(self, guild_id: int) -> int:
        """A reply clip/stream starts playing: arm the receiver's VAD. Returns a token for the end."""
        tokens = self._voice_state("_voice_tts_tokens")
        tokens[guild_id] = token = tokens.get(guild_id, 0) + 1
        receiver = self._voice_receivers.get(guild_id)
        if receiver is not None and hasattr(receiver, "set_tts_active"):
            receiver.set_tts_active(True)
        logger.debug("VOICE_INTERRUPT tts_active guild=%s token=%d t=%.3f", guild_id, token, time.monotonic())
        return token

    def _voice_tts_end(self, guild_id: int, token: int) -> None:
        """Playback for *token* ended; a newer clip that already started keeps the VAD armed."""
        if self._voice_state("_voice_tts_tokens").get(guild_id) != token:
            return
        receiver = self._voice_receivers.get(guild_id)
        if receiver is not None and hasattr(receiver, "set_tts_active"):
            receiver.set_tts_active(False)
        logger.debug("VOICE_INTERRUPT tts_inactive guild=%s token=%d t=%.3f", guild_id, token, time.monotonic())

    def _watch_streaming_tts_end(self, guild_id: int, token: int, speech: Any) -> None:
        """Disarm the VAD once a streamed reply drains (or is aborted)."""
        async def _wait() -> None:
            while not speech.drained.is_set():
                await asyncio.sleep(0.05)
            self._voice_tts_end(guild_id, token)
        self._voice_state("_voice_tts_watchers")[guild_id] = asyncio.ensure_future(_wait())

    def _voice_reply_interrupted(self, guild_id: int) -> bool:
        """True while the reply the user barged into is still trying to speak (same turn, recent)."""
        mark = self._voice_state("_voice_interrupted").get(guild_id)
        if mark is None:
            return False
        turn, at = mark
        if turn is not self._voice_state("_voice_turns").get(guild_id) or time.monotonic() - at > _SUPPRESS_REST_S:
            self._voice_state("_voice_interrupted").pop(guild_id, None)
            return False
        return True

    # ── the interrupt ─────────────────────────────────────────────────────────────────────

    def _handle_vad_interrupt(self, guild_id: int, user_id: int, detected_at: float, voiced_s: float) -> None:
        """Receiver VAD heard the user over the bot. Runs on the listen loop or a worker thread
        (smart-turn path): every stop below is thread-safe and takes effect on the next 20 ms frame."""
        fired_at = time.monotonic()
        logger.info("VOICE_INTERRUPT callback_fired guild=%s user=%s voiced=%.0fms +%.1fms t=%.3f",
                    guild_id, user_id, voiced_s * 1000, (fired_at - detected_at) * 1000, fired_at)
        stopped = []
        speech = self._voice_state("_voice_stream_speech").pop(guild_id, None)
        if speech is not None and not speech.aborted:
            speech.abort()
            stopped.append("stream")
        mixer = getattr(self, "_voice_mixers", {}).get(guild_id)
        if mixer is not None:
            if mixer.speech_active:
                mixer.stop_speech()  # the ambient bed keeps playing; only speech is dropped
                stopped.append("mixer")
        else:
            vc = self._voice_clients.get(guild_id)
            if vc is not None and vc.is_playing():
                vc.stop()
                stopped.append("player")
        interrupted_turn = self._voice_state("_voice_turns").get(guild_id)
        if interrupted_turn is not None and stopped:
            interrupted_turn.barge_in = True
        self._voice_state("_voice_interrupted")[guild_id] = (interrupted_turn, fired_at)
        self._cancel_instant_ack_threadsafe(guild_id)
        try:  # turn-taking log: every barge-in, with what Jarvis was saying when cut off
            from plugins.platforms.discord.jarvis import log_event
            hist = (self.__dict__.get("_jarvis_states", {}).get(guild_id) or {}).get("history") or []
            log_event("barge_in", guild=guild_id, user=user_id, voiced_ms=round(voiced_s * 1000),
                      stopped="+".join(stopped) or "nothing-playing",
                      cut_reply=hist[-1][1] if hist else None)
        except Exception:
            logger.debug("barge_in log failed", exc_info=True)
        done_at = time.monotonic()
        logger.info("VOICE_INTERRUPT abort_complete guild=%s stopped=%s latency=%.1fms t=%.3f",
                    guild_id, "+".join(stopped) or "nothing-playing", (done_at - detected_at) * 1000, done_at)
        self._on_voice_loop(functools.partial(self._start_playback_confirm, guild_id, detected_at, voiced_s))

    def _on_voice_loop(self, fn: Callable[[], Any]) -> None:
        loop = self.__dict__.get("_voice_loop")
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            fn()
        else:
            loop.call_soon_threadsafe(fn)

    def _cancel_instant_ack_threadsafe(self, guild_id: int) -> None:
        self._on_voice_loop(functools.partial(self._cancel_instant_ack, guild_id))

    def _start_playback_confirm(self, guild_id: int, detected_at: float, voiced_s: float = 0.0) -> None:
        self._voice_state("_voice_interrupt_confirms")[guild_id] = asyncio.ensure_future(
            self._confirm_playback_stopped(guild_id, detected_at, voiced_s))

    async def _confirm_playback_stopped(self, guild_id: int, detected_at: float, voiced_s: float = 0.0) -> None:
        """Proof the audio actually went quiet (not just that stop() was called)."""
        deadline = time.monotonic() + _CONFIRM_TIMEOUT_S
        while self._voice_speaking_now(guild_id) and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        now = time.monotonic()
        silent = not self._voice_speaking_now(guild_id)
        if not silent:
            logger.warning("VOICE_INTERRUPT playback_still_active guild=%s after=%.0fms", guild_id,
                           (now - detected_at) * 1000)
        else:
            logger.info("VOICE_INTERRUPT playback_silent guild=%s latency=%.1fms t=%.3f",
                        guild_id, (now - detected_at) * 1000, now)
        if self._voice_latency_cfg.get("latency_log"):
            from plugins.platforms.discord.realtime_voice import append_latency_row
            append_latency_row({"src": "live", "kind": "barge_in", "guild": guild_id, "confirmed": True,
                                "stop_ms": round((now - detected_at + voiced_s) * 1000, 1),
                                "after_detect_ms": round((now - detected_at) * 1000, 1), "stopped": silent})

    def _register_voice_stream(self, guild_id: int, speech: Any) -> None:
        self._voice_state("_voice_stream_speech")[guild_id] = speech
