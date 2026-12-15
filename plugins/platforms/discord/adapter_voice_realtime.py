"""Talker-Reasoner voice line for Discord (``voice.realtime.enabled`` in config.yaml).

On join, a :class:`RealtimeVoiceSession` (gpt-realtime, the talker) gets every decoded mic frame of
an allowed speaker through the receiver's ``pcm_tap``, and its audio plays through the guild's
continuous :class:`VoiceMixer` as a live stream. The talker answers quick questions itself with the
read-only tools in ``realtime_talker.py`` and hands real work to Yugo with ``delegate_to_yugo``,
which returns at once; when the Yugo run exits, its result is queued on the session and spoken as
soon as the line is idle, mid-call. A call-start briefing (last 24h of board, Slack DM, Yugo
results, cron, calendar) is folded into the talker's instructions and opens the call.

While the session is down (no key, quota, reconnecting) the tap declines the audio, so the
receiver buffers it and the STT -> Jarvis/Yugo -> TTS pipeline serves the call as before."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable, Optional

logger = logging.getLogger("plugins.platforms.discord.adapter")


def _rv():
    from plugins.platforms.discord import realtime_voice
    return realtime_voice


def _gate():
    from plugins.platforms.discord import realtime_turn_gate
    return realtime_turn_gate


def _talker():
    from plugins.platforms.discord import realtime_talker
    return realtime_talker


GREETING = ("[Call started] Greet Harsha in one short sentence, then give the two or three things from the "
            "call-start briefing that most need him (decisions first, then anything Yugo finished or that "
            "failed). Use the briefing's COUNT line: decisions and handed-off tasks are counted separately, "
            "never as one number. Keep it under 25 words total, then stop and listen.")


def job_announcement(job: Any) -> str:
    if job.exit_code == 0 and job.result:
        return (f"[Yugo finished a delegated job] Harsha asked: {job.request[:300]}\nYugo's result: {job.result}\n"
                "Tell Harsha now in one or two short sentences.")
    return (f"[Yugo's delegated job failed] Harsha asked: {job.request[:300]}\n"
            f"Exit code {job.exit_code}. Tell Harsha briefly that it did not finish and offer to retry.")


class DiscordVoiceRealtimeMixin:
    _voice_mixers: dict[int, Any]
    _voice_receivers: dict[int, Any]
    _voice_text_channels: dict[int, Any]

    def _realtime_cfg(self) -> dict[str, Any]:
        cfg = self.__dict__.get("_realtime_cfg_cache")
        if cfg is None:
            cfg = self.__dict__["_realtime_cfg_cache"] = _rv().read_realtime_config()
        return cfg

    def realtime_session(self, guild_id: int) -> Any:
        return self.__dict__.get("_realtime_sessions", {}).get(guild_id)

    async def _realtime_start(self, guild_id: int, vc: Any) -> bool:
        """Start the talker for a fresh join; False (STT pipeline only) when disabled or keyless."""
        cfg = self._realtime_cfg()
        if not cfg.get("enabled"):
            return False
        rv, talker = _rv(), _talker()
        api_key = rv.resolve_api_key(cfg)
        if not api_key:
            logger.warning("Realtime voice enabled but no OpenAI key (VOICE_TOOLS_OPENAI_KEY / OPENAI_API_KEY in "
                           ".env); the STT pipeline serves this call")
            return False
        if self._voice_mixers.get(guild_id) is None:
            await self._install_voice_mixer(guild_id, vc, ambient_bed=bool(self._voice_fx_cfg.get("enabled")))
        source = rv.RealtimeAudioSource()
        self._voice_mixers[guild_id].set_stream(source)
        self._voice_mixers[guild_id].owner = "realtime"  # one voice per call: legacy clips are dropped
        sessions = self.__dict__.setdefault("_realtime_sessions", {})
        yugo_cfg = {**self._jarvis_cfg(), **(cfg.get("yugo") or {})}
        jobs = talker.YugoJobs(yugo_cfg, on_done=lambda job: self._realtime_job_done(guild_id, job))
        holder: dict[str, Any] = {}
        run_tool = talker.Talker(cfg, jobs, history=lambda: holder["s"].recent_history() if "s" in holder else [],
                                 log_row=lambda row: rv.append_latency_row({**row, "guild": guild_id}),
                                 asked=lambda: holder["s"].asked_since_handoff() if "s" in holder else "")
        session = rv.RealtimeVoiceSession(guild_id, cfg, api_key=api_key, source=source, run_tool=run_tool,
                                          tools=talker.TOOLS, instructions=str(cfg.get("instructions") or talker.INSTRUCTIONS))
        session.turn_gate = await asyncio.to_thread(
            _gate().build_turn_gate, getattr(self, "_voice_latency_cfg", None) or {}, cfg)
        holder["s"] = session
        sessions[guild_id] = session
        receiver = self._voice_receivers.get(guild_id)
        if receiver is not None:
            receiver.pcm_tap = self._realtime_tap(guild_id, session)
        if cfg.get("handoff_ack", True) is not False:  # instant ack on delegate_to_yugo (realtime_voice.HANDOFF_ACK)
            session.ack_pcm = await asyncio.to_thread(rv.load_ack_clip, str(cfg.get("voice") or rv.DEFAULT_VOICE))
        ok = await session.start(wait_s=float(cfg.get("connect_wait_s") or 5))
        if session.ack_pcm is None and cfg.get("handoff_ack", True) is not False:
            ack_task = asyncio.ensure_future(self._realtime_ack_clip(session, cfg, api_key))
            self.__dict__.setdefault("_realtime_tasks", set()).add(ack_task)
            ack_task.add_done_callback(self.__dict__["_realtime_tasks"].discard)
        task = asyncio.ensure_future(self._realtime_brief(session, cfg))
        self.__dict__.setdefault("_realtime_tasks", set()).add(task)
        task.add_done_callback(self.__dict__["_realtime_tasks"].discard)
        logger.info("Realtime talker %s for guild=%s (model=%s)", "live" if ok else "connecting", guild_id, session.model)
        return ok

    async def _realtime_ack_clip(self, session: Any, cfg: dict[str, Any], api_key: str) -> None:
        """First call with this voice: have the talker model say the handoff ack once and cache it."""
        try:
            session.ack_pcm = await _rv().synth_ack_clip(cfg, api_key)
            logger.info("Realtime: handoff ack clip %s", "cached" if session.ack_pcm else "unavailable (no audio)")
        except Exception:  # health: allow BLE001 -- without the clip handoffs just answer the old way
            logger.warning("Realtime: could not synthesize the handoff ack clip", exc_info=True)

    async def _realtime_brief(self, session: Any, cfg: dict[str, Any]) -> None:
        started = time.monotonic()
        asyncio.ensure_future(asyncio.to_thread(_talker().warm_lookups))
        try:
            text = await asyncio.to_thread(_talker().build_briefing, timeout=float(cfg.get("briefing_timeout_s") or 3))
        except Exception:  # health: allow BLE001 -- no briefing still leaves a working call
            logger.warning("Realtime: call-start briefing failed", exc_info=True)
            return
        ms = round((time.monotonic() - started) * 1000)
        _rv().append_latency_row({"kind": "briefing", "guild": session.guild_id, "ms": ms, "chars": len(text)})
        logger.info("Realtime: call-start briefing ready in %dms (%d chars)", ms, len(text))
        deadline = time.monotonic() + 15
        while not session.healthy and time.monotonic() < deadline:
            await asyncio.sleep(0.2)
        await session.set_briefing(text, greet=GREETING if cfg.get("greet", True) else "")

    def _realtime_tap(self, guild_id: int, session: Any) -> Callable[[int, bytes], bool]:
        """Receive thread: True = frame consumed by the talker (the STT pipeline never sees it)."""
        allowed: dict[int, bool] = {}

        def tap(user_id: int, pcm: bytes) -> bool:
            if not user_id or not session.healthy:
                return False
            ok = allowed.get(user_id)
            if ok is None:
                guild = self._client.get_guild(guild_id) if getattr(self, "_client", None) is not None else None
                ok = allowed[user_id] = bool(self._is_allowed_user(str(user_id), guild=guild, is_dm=False))
            if ok:
                session.feed_pcm48(pcm)
                self._reset_voice_timeout_threadsafe(guild_id)
            return ok
        return tap

    def _reset_voice_timeout_threadsafe(self, guild_id: int) -> None:
        """Speech to the talker is activity: keep the inactivity timer from disconnecting (throttled)."""
        last = self.__dict__.setdefault("_realtime_activity", {})
        now = time.monotonic()
        if now - last.get(guild_id, 0) < 5:
            return
        last[guild_id] = now
        loop = getattr(self.realtime_session(guild_id), "_loop", None)
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self._reset_voice_timeout, guild_id)

    async def _realtime_job_done(self, guild_id: int, job: Any) -> None:
        session = self.realtime_session(guild_id)
        said = job.result if job.exit_code == 0 and job.result else ""
        if session is not None and await session.announce(job_announcement(job), say=said):
            return
        chat_id = str(self._voice_text_channels.get(guild_id) or "")
        if chat_id:  # talker down: the TTS pipeline speaks it instead
            await self._speak_voice_only_reply(chat_id, f"Yugo finished. {job.result}" if job.exit_code == 0 and job.result
                                               else "Yugo hit a problem with that one; the details are in the logs.")

    async def _realtime_stop(self, guild_id: int) -> None:
        session = self.__dict__.get("_realtime_sessions", {}).pop(guild_id, None)
        if session is None:
            return
        receiver = self._voice_receivers.get(guild_id)
        if receiver is not None:
            receiver.pcm_tap = None
        mixer = self._voice_mixers.get(guild_id)
        if mixer is not None:
            mixer.set_stream(None)
            mixer.owner = "legacy"
        # Yugo jobs keep running after a hang-up; their results are persisted in jarvis results.jsonl.
        await session.close()

    def realtime_healthy(self, guild_id: Optional[int]) -> bool:
        session = self.realtime_session(guild_id) if guild_id is not None else None
        return bool(session is not None and session.healthy)
