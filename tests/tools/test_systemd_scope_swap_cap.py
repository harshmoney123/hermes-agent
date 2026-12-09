"""Every transient scope caps its swap, so one runaway command cannot fill the host's swap.

On 2026-12-07 a 6 GiB ``tsc`` filled the WSL VM's 8 GiB swap and took the whole VM (and the
gateway with it) down: a scope's memory limit alone does not stop the spill into swap.
"""

import pytest

from gateway import systemd_scope


@pytest.mark.parametrize("memory_max", [True, False], ids=["background_worker", "foreground_command"])
def test_scope_caps_swap(monkeypatch, memory_max):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/systemd-run")

    argv = systemd_scope._build_systemd_scope_argv(["/bin/bash", "-c", "true"], unit_suffix="t",
                                                   memory_max=memory_max)

    properties = [argv[i + 1] for i, token in enumerate(argv) if token == "--property"]
    assert "MemorySwapMax=1G" in properties
    assert argv[argv.index("--") + 1:] == ["/bin/bash", "-c", "true"]
