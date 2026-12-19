"""Local patch: worker scopes cap swap spill (2026-12-07 WSL VM OOM)."""
from gateway.systemd_scope import _systemd_scope_argv


def _props(argv):
    return [argv[i + 1] for i, a in enumerate(argv) if a == "--property"]


def test_worker_scope_caps_swap():
    props = _props(_systemd_scope_argv("systemd-run", "u1", "true"))
    assert "MemorySwapMax=1G" in props
    assert any(p.startswith("MemoryMax=") for p in props)


def test_foreground_scope_has_no_memory_caps():
    props = _props(_systemd_scope_argv("systemd-run", "u2", "true", memory_max=False))
    assert not any(p.startswith(("MemoryMax=", "MemorySwapMax=")) for p in props)
    assert "MemoryAccounting=yes" in props
