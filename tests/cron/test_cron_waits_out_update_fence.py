"""A cron fire that meets a gateway briefly fenced for an update/plugin sync
(``draining``/``starting``) must wait it out instead of failing the run.

Regression for 2026-11-20 on Atem: plugin-manager lazy syncs fence the gateway
for ~5 s; every cron fire landing in that window failed with
``GatewayUnavailableError: Gateway draining: update_paused`` (20 failed runs in
one day). The kanban worker already retries these transient owner states.
"""
import contextlib

import pytest

from cron import scheduler_authority
from hermes_cli.gateway_client import GatewayUnavailableError


class _Client:
    def __init__(self):
        self.calls = []

    async def rpc(self, name, **data):
        self.calls.append(name)
        if name == 'cron.submit':
            return {'session_id': 's1', 'admission_id': 'a1'}
        if name == 'cron.status':
            return {'status': 'terminal', 'result': [True, 'out', 'final', None]}
        raise AssertionError(name)


def _install(monkeypatch, failures, state='draining'):
    attempts = {'n': 0}
    client = _Client()

    @contextlib.asynccontextmanager
    async def fake_connect():
        attempts['n'] += 1
        if attempts['n'] <= failures:
            raise GatewayUnavailableError(f'Gateway {state}: update_paused', state)
        yield client

    monkeypatch.setattr('hermes_cli.gateway_client.connect_gateway', fake_connect)
    monkeypatch.setattr('gateway.session_cron.owner_for_home', lambda home: None)
    monkeypatch.setattr(scheduler_authority, 'TRANSIENT_GATEWAY_RETRY_SECONDS', 0, raising=False)
    return attempts, client


def _job():
    return {'id': 'job-fence', 'execution_id': None}


def test_draining_gateway_is_waited_out_and_job_succeeds(monkeypatch):
    attempts, client = _install(monkeypatch, failures=2)
    result = scheduler_authority.run_canonical_job(_job())
    assert result == (True, 'out', 'final', None)
    assert attempts['n'] == 3
    assert client.calls.count('cron.submit') == 1


def test_starting_gateway_is_also_transient(monkeypatch):
    attempts, _ = _install(monkeypatch, failures=1, state='starting')
    assert scheduler_authority.run_canonical_job(_job())[0] is True
    assert attempts['n'] == 2


def test_non_transient_state_fails_immediately(monkeypatch):
    attempts, _ = _install(monkeypatch, failures=99, state='incompatible')
    ok, _output, _, error = scheduler_authority.run_canonical_job(_job())
    assert ok is False and 'incompatible' in error
    assert attempts['n'] == 1


def test_fence_outlasting_the_budget_still_fails_loudly(monkeypatch):
    attempts, _ = _install(monkeypatch, failures=10**6)
    monkeypatch.setattr(scheduler_authority, 'TRANSIENT_GATEWAY_WAIT_SECONDS', 0.05, raising=False)
    ok, _, _, error = scheduler_authority.run_canonical_job(_job())
    assert ok is False and 'update_paused' in error
    assert attempts['n'] >= 2
