"""Pair every delivered active-chat "Hermes is shutting down/restarting" notice with a "back up" reply.

Shutdown records each delivered active-chat notice (platform, chat, thread, notice message id,
profile) to a JSON ledger under ``<hermes_home>/run``; the next boot replies "Hermes is back up" in
the same thread and clears the ledger. Slack top-level notices are threaded under the notice itself.
Home channels are left to upstream, which already re-announces them on boot
(``run_shutdown_home_notice``), so recording them here would duplicate that message.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

BACK_UP_TEXT = "✅ Hermes is back up"
_MAX_AGE_SECS = 24 * 3600
_lock = threading.Lock()


def _ledger_path() -> Path:
    # Launch-profile home, not the (possibly profile-scoped) active one: shutdown records under a
    # served profile's scope but boot reads once from the launch gateway.
    from gateway.run import _hermes_home  # health: allow PLC0415 -- gateway.run imports the shutdown/startup mixins that import this module
    return Path(_hermes_home) / "run" / "shutdown_notices.json"


def _read(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def record_shutdown_notice(platform: str, chat_id, thread_id, message_id, profile: Optional[str]) -> None:
    path = _ledger_path()
    entry = {
        "platform": str(platform), "chat_id": str(chat_id),
        "thread_id": str(thread_id) if thread_id else None,
        "message_id": str(message_id) if message_id else None,
        "profile": profile, "ts": time.time(),
    }
    with _lock:
        rows = _read(path)
        rows.append(entry)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows), encoding="utf-8")
        os.replace(tmp, path)


def record_delivered_notice(platform: str, chat_id, metadata: Optional[dict], result: Any,
                            profile: Optional[str]) -> None:
    """Shutdown hook: remember a delivered active-chat notice. Never raises into shutdown."""
    try:
        record_shutdown_notice(platform, chat_id, (metadata or {}).get("thread_id"),
                               getattr(result, "message_id", None), profile)
    except OSError:
        logger.debug("Recording shutdown notice for back-up reply failed", exc_info=True)


def _age(row: dict) -> float:
    try:
        return time.time() - float(row.get("ts") or 0)
    except (TypeError, ValueError):
        return float("inf")


def take_pending_notices() -> list[dict]:
    """Atomically claim and clear the ledger; drops stale and duplicate rows."""
    path = _ledger_path()
    with _lock:
        rows = _read(path)
        path.unlink(missing_ok=True)
    seen, out = set(), []
    for r in rows:
        if not isinstance(r, dict) or _age(r) > _MAX_AGE_SECS:
            continue
        key = (r.get("platform"), r.get("chat_id"), r.get("thread_id") or r.get("message_id"), r.get("profile"))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def reply_thread_for(row: dict) -> Optional[str]:
    """Thread to reply in: the notice's own thread, else (Slack) the notice message itself."""
    if row.get("thread_id"):
        return row["thread_id"]
    if row.get("platform") == "slack" and row.get("message_id"):
        return row["message_id"]
    return None


async def send_back_up_notices(runner: Any) -> int:
    """Boot hook: reply "Hermes is back up" in the thread of each notice recorded at the last stop."""
    from gateway.config import Platform  # health: allow PLC0415 -- keep this module importable before gateway wiring
    from gateway.delivery import resolve_delivery_transport  # health: allow PLC0415 -- same import-order reason
    from gateway.run import _non_conversational_metadata  # health: allow PLC0415 -- gateway.run imports this module's importers
    from gateway.run_shutdown import _send_error, _send_failed  # health: allow PLC0415 -- run_shutdown imports this module
    try:
        rows = take_pending_notices()
    except OSError:
        logger.warning("Back-up notices: ledger claim failed", exc_info=True)
        return 0
    sent = 0
    for row in rows:
        try:
            platform = Platform(row["platform"])
            transport = resolve_delivery_transport(
                platform, runner.config, runner._adapters_for_profile(row.get("profile")))
            if transport is None:
                logger.info("Back-up notice skipped: no transport for %s", row["platform"])
                continue
            thread = reply_thread_for(row)
            result = await transport.send(
                platform, str(row["chat_id"]), BACK_UP_TEXT,
                metadata=_non_conversational_metadata({"thread_id": thread} if thread else None, platform=platform),
            )
        except Exception:  # health: allow BLE001 -- one bad ledger row or failed send must not stop the remaining replies; logged with traceback
            logger.warning("Back-up notice failed for %s", row, exc_info=True)
            continue
        if _send_failed(result):
            logger.warning("Back-up notice to %s:%s failed: %s", row["platform"], row["chat_id"], _send_error(result))
            continue
        sent += 1
        logger.info("Sent back-up notice to %s:%s thread=%s", row["platform"], row["chat_id"], thread)
    return sent
