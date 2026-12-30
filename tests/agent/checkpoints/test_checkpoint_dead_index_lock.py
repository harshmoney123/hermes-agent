"""A git killed mid-snapshot must not end checkpoints for that project.

``git add`` killed while it holds ``indexes/<hash>.lock`` (a gateway restart mid-turn) leaves the
lock behind, and every later snapshot of the project failed with "File exists" (12 days on a live
install, 72 failed snapshots, rollback silently unavailable). A lock that a live process still holds
must survive.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from agent.checkpoints.manager import CheckpointManager, _project_hash, _store_path


@pytest.fixture()
def work_dir(tmp_path):
    d = tmp_path / "project"
    d.mkdir()
    (d / "main.py").write_text("print('hello')\n")
    return d


def _index_lock(work_dir: Path) -> Path:
    return _store_path() / "indexes" / f"{_project_hash(str(work_dir))}.lock"


def _next_change(mgr: CheckpointManager, work_dir: Path, text: str) -> None:
    mgr.new_turn()
    (work_dir / "main.py").write_text(text)


def test_snapshot_survives_a_lock_left_by_a_killed_git(work_dir):
    mgr = CheckpointManager(enabled=True, max_snapshots=50)
    assert mgr.ensure_checkpoint(str(work_dir), "first") is True
    lock = _index_lock(work_dir)
    lock.write_bytes(b"")  # what a killed ``git add`` leaves: an empty lock nobody holds

    _next_change(mgr, work_dir, "print('after the crash')\n")
    assert mgr.ensure_checkpoint(str(work_dir), "after crash") is True
    assert [c["reason"] for c in mgr.list_checkpoints(str(work_dir))] == ["after crash", "first"]
    assert not lock.exists()


@pytest.mark.platforms("linux")
def test_a_lock_a_live_process_holds_is_kept(work_dir):
    mgr = CheckpointManager(enabled=True, max_snapshots=50)
    assert mgr.ensure_checkpoint(str(work_dir), "first") is True
    lock = _index_lock(work_dir)
    lock.write_bytes(b"")
    holder = subprocess.Popen(
        [sys.executable, "-c", "import sys, time; f = open(sys.argv[1], 'rb'); print('ready', flush=True); time.sleep(60)",
         str(lock)],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "ready"
        _next_change(mgr, work_dir, "print('while held')\n")
        assert mgr.ensure_checkpoint(str(work_dir), "while held") is False
        assert lock.exists()
    finally:
        holder.kill()
        holder.wait()

    # Once its holder is gone, the next turn's snapshot goes through.
    _next_change(mgr, work_dir, "print('released')\n")
    assert mgr.ensure_checkpoint(str(work_dir), "released") is True
    assert not lock.exists()
