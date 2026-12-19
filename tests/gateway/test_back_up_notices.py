"""Local patch: pair each delivered active-chat shutdown notice with a "back up" reply."""
import time

import pytest

from gateway import back_up_notices as bun


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "run" / "shutdown_notices.json"
    monkeypatch.setattr(bun, "_ledger_path", lambda: path)
    return path


def test_recorded_notice_is_claimed_once_and_cleared(ledger):
    bun.record_shutdown_notice("slack", "C1", None, "171.5", None)
    rows = bun.take_pending_notices()
    assert [(r["chat_id"], r["message_id"]) for r in rows] == [("C1", "171.5")]
    assert not ledger.exists()
    assert bun.take_pending_notices() == []


def test_duplicates_collapse_and_stale_rows_drop(ledger, monkeypatch):
    bun.record_shutdown_notice("slack", "C1", "T1", "m1", "default")
    bun.record_shutdown_notice("slack", "C1", "T1", "m2", "default")
    real = time.time
    monkeypatch.setattr(bun.time, "time", lambda: real() - 2 * 24 * 3600)
    bun.record_shutdown_notice("discord", "D9", None, "m3", None)
    monkeypatch.setattr(bun.time, "time", real)
    rows = bun.take_pending_notices()
    assert [(r["platform"], r["thread_id"]) for r in rows] == [("slack", "T1")]


def test_reply_thread_prefers_thread_then_slack_ts():
    assert bun.reply_thread_for({"platform": "slack", "thread_id": "T1", "message_id": "m"}) == "T1"
    assert bun.reply_thread_for({"platform": "slack", "thread_id": None, "message_id": "m"}) == "m"
    assert bun.reply_thread_for({"platform": "discord", "thread_id": None, "message_id": "m"}) is None


def test_corrupt_ledger_reads_as_empty(ledger):
    ledger.parent.mkdir(parents=True)
    ledger.write_text("{not json", encoding="utf-8")
    assert bun.take_pending_notices() == []


class _Result:
    def __init__(self, success=True, message_id="171.9", error=None):
        self.success, self.message_id, self.error = success, message_id, error


class _Transport:
    def __init__(self, results):
        self.calls, self._results = [], list(results)

    async def send(self, platform, chat_id, text, metadata=None):
        self.calls.append((platform.value, chat_id, text, (metadata or {}).get("thread_id")))
        return self._results.pop(0)


class _Runner:
    config = object()

    def _adapters_for_profile(self, profile):
        return {}


def _wire(monkeypatch, transport):
    from gateway import delivery
    from gateway import run
    monkeypatch.setattr(delivery, "resolve_delivery_transport", lambda platform, config, adapters: transport)
    monkeypatch.setattr(run, "_non_conversational_metadata", lambda metadata, platform=None: metadata)


def test_boot_hook_replies_in_each_notice_thread_and_skips_failures(ledger, monkeypatch):
    import asyncio
    bun.record_shutdown_notice("slack", "C1", None, "171.5", None)       # top-level: thread under the notice
    bun.record_shutdown_notice("slack", "C2", "170.1", "171.6", None)    # threaded: reply in that thread
    transport = _Transport([_Result(), _Result(success=False, error="channel_not_found")])
    _wire(monkeypatch, transport)
    sent = asyncio.run(bun.send_back_up_notices(_Runner()))
    assert sent == 1
    assert transport.calls == [("slack", "C1", bun.BACK_UP_TEXT, "171.5"),
                               ("slack", "C2", bun.BACK_UP_TEXT, "170.1")]
    assert not ledger.exists()


def test_boot_hook_with_no_transport_sends_nothing(ledger, monkeypatch):
    import asyncio
    bun.record_shutdown_notice("slack", "C1", None, "171.5", None)
    _wire(monkeypatch, None)
    assert asyncio.run(bun.send_back_up_notices(_Runner())) == 0


def test_delivered_shutdown_notice_hands_back_its_message_id():
    """The shutdown hook needs the sent notice's id to thread the later reply under it."""
    import asyncio
    from gateway.run_shutdown import GatewayShutdownMixin

    class _Adapter:
        def __init__(self, result):
            self.result = result

        async def send(self, chat_id, msg, **kw):
            return self.result

    ok = asyncio.run(GatewayShutdownMixin._send_notice_logged(_Adapter(_Result()), "C1", "bye", "slack", "%s%s%s"))
    assert ok and ok.message_id == "171.9"
    failed = asyncio.run(GatewayShutdownMixin._send_notice_logged(
        _Adapter(_Result(success=False)), "C1", "bye", "slack", "%s%s%s"))
    assert failed is False
