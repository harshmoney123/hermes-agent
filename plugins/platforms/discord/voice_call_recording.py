"""Call recording on the STT->Jarvis voice line (``voice.record`` in config.yaml).

The realtime talker records its own calls (realtime_voice.py). While it is down (unfunded key) every
call runs on the STT line, so this mixin records that line with the same :class:`CallRecorder`:

- caller: a receiver ``pcm_tap`` that copies allowed speakers' frames and never consumes them
  (returns the wrapped tap's verdict, False when none), so STT sees exactly what it saw before;
- bot: everything the voice client plays. With the mixer installed its ``read`` is wrapped; otherwise
  ``vc.play`` wraps each PCM source, which covers whole-file replies, acks and streamed replies.

It hooks the realtime lifecycle seam: ``_realtime_start`` runs on every fresh join (after the receiver
and mixer exist) and ``_realtime_stop`` on every leave, so adapter.py needs no recording logic.
Each voice-turns.jsonl row then carries ``rec`` (the recording stem) and ``rec_span`` (seconds into
it) so the golden replay set (``~/.hermes/voice-eval``) can cut the user's utterance back out."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Optional

try:
    import discord
except ImportError:  # the adapter must import without discord.py (test_discord_imports)
    discord = None

logger = logging.getLogger("plugins.platforms.discord.adapter")


def _sibling(name: str):
    import importlib
    try:
        return importlib.import_module(name)
    except ImportError:
        return importlib.import_module(f"plugins.platforms.discord.{name}")


class TappedSource(discord.AudioSource if discord is not None else object):
    """Delegating ``AudioSource`` that copies every PCM frame it returns to *sink*."""

    def __init__(self, inner: Any, sink: Callable[[bytes], None]) -> None:
        self._inner, self._sink = inner, sink

    def read(self) -> bytes:
        data = self._inner.read()
        if data:
            self._sink(data)
        return data

    def is_opus(self) -> bool:
        return self._inner.is_opus()

    def cleanup(self) -> None:
        self._inner.cleanup()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class DiscordCallRecordingMixin:
    _voice_clients: dict[int, Any]
    _voice_receivers: dict[int, Any]
    _voice_mixers: dict[int, Any]

    async def _realtime_start(self, guild_id: int, vc: Any) -> bool:
        try:
            return await super()._realtime_start(guild_id, vc)  # type: ignore[misc]
        finally:
            try:
                self._start_call_recording(guild_id, vc)
            except Exception:  # health: allow BLE001 -- a recorder failure must never break the join
                logger.warning("Call recorder (STT line) failed to start", exc_info=True)

    async def _realtime_stop(self, guild_id: int) -> None:
        try:
            await super()._realtime_stop(guild_id)  # type: ignore[misc]
        finally:
            await self._stop_call_recording(guild_id)

    def call_recorder(self, guild_id: Optional[int]) -> Any:
        return self.__dict__.get("_call_recorders", {}).get(guild_id)

    def _start_call_recording(self, guild_id: int, vc: Any) -> Any:
        """Record this call on the STT line; None when disabled, already recording, or the realtime
        talker owns the call (it records itself)."""
        cfg = (self._voice_latency_cfg or {}).get("record") or {}  # type: ignore[attr-defined]
        if not cfg.get("enabled") or self.call_recorder(guild_id) is not None:
            return None
        if self.realtime_session(guild_id) is not None:  # type: ignore[attr-defined]
            return None
        cr = _sibling("call_recorder")
        removed = cr.prune_recordings(float(cfg.get("retention_days") or 0))
        if removed:
            logger.info("Call recorder: pruned %d recordings older than %s days", removed, cfg.get("retention_days"))
        rec = cr.CallRecorder(guild_id)
        self.__dict__.setdefault("_call_recorders", {})[guild_id] = rec
        receiver = self._voice_receivers.get(guild_id)
        if receiver is not None:
            receiver.pcm_tap = self._recording_tap(guild_id, rec, receiver.pcm_tap)
        mixer = (getattr(self, "_voice_mixers", None) or {}).get(guild_id)
        if mixer is not None:
            read = mixer.read

            def mixed_read() -> bytes:
                frame = read()
                rec.assistant(frame)
                return frame
            mixer.read = mixed_read
        elif callable(getattr(vc, "play", None)):
            play = vc.play

            def tapped_play(source: Any, *args: Any, **kwargs: Any) -> Any:
                if not source.is_opus():
                    source = TappedSource(source, rec.assistant)
                return play(source, *args, **kwargs)
            vc.play = tapped_play
        logger.info("Call recorder (STT line): recording guild=%s to %s.*", guild_id, rec.stem)
        return rec

    def _recording_tap(self, guild_id: int, rec: Any, inner: Optional[Callable[[int, bytes], bool]]
                       ) -> Callable[[int, bytes], bool]:
        """Receive thread: copy allowed speakers' frames into the recording, then defer to *inner*."""
        allowed: dict[int, bool] = {}

        def tap(user_id: int, pcm: bytes) -> bool:
            if user_id:
                ok = allowed.get(user_id)
                if ok is None:
                    client = getattr(self, "_client", None)
                    guild = client.get_guild(guild_id) if client is not None else None
                    ok = allowed[user_id] = bool(self._is_allowed_user(  # type: ignore[attr-defined]
                        str(user_id), guild=guild, is_dm=False))
                if ok:
                    rec.caller(pcm)
            return inner(user_id, pcm) if inner is not None else False
        return tap

    async def _stop_call_recording(self, guild_id: int) -> Optional[str]:
        rec = self.__dict__.get("_call_recorders", {}).pop(guild_id, None)
        if rec is None:
            return None
        return await asyncio.to_thread(rec.close)

    def _recording_span(self, guild_id: int, utterance_at: float, audio_s: float) -> tuple[str, list[float]] | None:
        """(recording stem name, [start_s, end_s]) of an utterance inside this call's recording."""
        rec = self.call_recorder(guild_id)
        if rec is None:
            return None
        end = utterance_at - rec.t0
        return rec.stem.name, [round(max(0.0, end - audio_s), 2), round(max(0.0, end), 2)]
