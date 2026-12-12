"""Kokoro's SDK installs on first use, so a rebuilt env never silently degrades voice to Edge."""

import importlib
import sys
import types

import pm
from tools import tts_tool


def test_kokoro_import_installs_its_extra_on_first_use(monkeypatch):
    calls = []
    fake = types.SimpleNamespace(Kokoro=object())

    def ensure(feature):
        calls.append(feature)
        monkeypatch.setitem(sys.modules, "kokoro_onnx", fake)

    monkeypatch.delitem(sys.modules, "kokoro_onnx", raising=False)
    monkeypatch.setattr(pm, "ensure_import", ensure)
    monkeypatch.setattr(importlib, "import_module", lambda name: sys.modules[name])
    assert tts_tool._import_kokoro() is fake.Kokoro
    assert calls == ["kokoro"]
