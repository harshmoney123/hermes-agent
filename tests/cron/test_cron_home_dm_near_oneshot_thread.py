"""A near one-shot created from a top-level Slack home-DM message reports back into that thread.

Creation keeps the synthetic per-message thread when the first fire is within the conversation
horizon (cron/job_args.py); delivery used to drop it again as a stale key because the origin chat
is the Slack home chat, so the result landed outside the conversation the user was waiting in.
"""
from datetime import timedelta
from unittest.mock import patch

import hermes_time
from cron import scheduler_delivery as sd
from tools.cronjob_tools import _origin_from_env

HOME = "D0HOMEDM"
TS = "1755043010.123456"
_TOP_LEVEL_HOME_DM = {
    "HERMES_SESSION_PLATFORM": "slack", "HERMES_SESSION_CHAT_ID": HOME,
    "HERMES_SESSION_THREAD_ID": TS, "HERMES_SESSION_MESSAGE_ID": TS,
}


def _env(env):
    return patch("gateway.session_context.get_session_env", lambda key, default="": env.get(key, default))


def _run_at_in(minutes):
    return (hermes_time.now() + timedelta(minutes=minutes)).isoformat()


def _target(origin, monkeypatch):
    monkeypatch.setattr(sd, "_get_home_target_chat_id", lambda platform: HOME)
    targets = sd._resolve_delivery_targets({"id": "j1", "name": "line sheets", "deliver": "origin",
                                            "origin": origin})
    assert len(targets) == 1, targets
    return targets[0]


def test_near_oneshot_in_home_dm_delivers_into_its_conversation(monkeypatch):
    with _env(_TOP_LEVEL_HOME_DM):
        origin = _origin_from_env({"kind": "once", "run_at": _run_at_in(5)})
    assert origin["thread_is_conversation"] is True
    assert _target(origin, monkeypatch)["thread_id"] == TS


def test_far_oneshot_is_not_marked_and_keeps_upstream_drop():
    with _env(_TOP_LEVEL_HOME_DM):
        origin = _origin_from_env({"kind": "once", "run_at": _run_at_in(24 * 60)})
    assert origin["thread_id"] is None
    assert "thread_is_conversation" not in origin


def test_unmarked_home_dm_thread_is_still_stale(monkeypatch):
    """Old jobs and recurring jobs carry no mark: upstream's stale-key rule still applies."""
    monkeypatch.setattr(sd, "_get_home_target_chat_id", lambda platform: HOME)
    assert sd._origin_thread_is_stale({"platform": "slack", "chat_id": HOME, "thread_id": TS}) is True
    assert sd._origin_thread_is_stale(
        {"platform": "slack", "chat_id": HOME, "thread_id": TS, "thread_is_conversation": True}) is False
