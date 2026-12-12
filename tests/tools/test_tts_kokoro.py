"""Kokoro local TTS: whole-file synthesis, sentence streaming, and the degrade-to-Edge contract."""

import wave
from unittest.mock import MagicMock

import pytest

np = pytest.importorskip("numpy")  # optional voice/audio-io extra

from tools import tts_tool, tts_tool_local


@pytest.fixture(autouse=True)
def _clean_kokoro_cache():
    tts_tool_local._kokoro_model_cache.clear()
    yield
    tts_tool_local._kokoro_model_cache.clear()


@pytest.fixture
def fake_kokoro(monkeypatch):
    """A warm model that renders 0.5 s of a 440 Hz tone per call (24 kHz float32, like kokoro-onnx)."""
    model = MagicMock()
    tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(12000) / 24000)).astype(np.float32)
    model.create.return_value = (tone, 24000)
    monkeypatch.setattr(tts_tool_local, "_load_kokoro_for_config", lambda cfg: (model, cfg.get("kokoro") or {}))
    return model


def test_whole_file_synthesis_writes_24khz_mono_wav(tmp_path, fake_kokoro):
    out = tts_tool_local._generate_kokoro_tts("Hello there.", str(tmp_path / "reply.wav"),
                                              {"kokoro": {"voice": "am_adam", "speed": 1.1}})
    with wave.open(out) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) == (24000, 1, 2, 12000)
    kwargs = fake_kokoro.create.call_args.kwargs
    assert kwargs["voice"] == "am_adam" and kwargs["speed"] == pytest.approx(1.1)


def test_streamer_yields_int16_pcm_for_each_sentence(monkeypatch, fake_kokoro):
    from tools import tts_streaming
    monkeypatch.setattr(tts_tool, "_check_kokoro_available", lambda: True)
    streamer = tts_streaming.resolve_streaming_provider({"provider": "kokoro"})
    assert isinstance(streamer, tts_streaming.KokoroStreamer)
    assert (streamer.sample_rate, streamer.channels, streamer.sample_width) == (24000, 1, 2)
    chunks = list(streamer.stream("First sentence."))
    assert sum(len(c) for c in chunks) == 12000 * 2
    assert np.frombuffer(b"".join(chunks), dtype="<i2").max() > 10000  # real audio, not silence


def test_unready_kokoro_degrades_to_edge(monkeypatch):
    monkeypatch.setattr(tts_tool, "_check_kokoro_available", lambda: False)
    monkeypatch.setattr(tts_tool, "_import_edge_tts", lambda: object())
    assert tts_tool._select_builtin_engine("kokoro") == ("edge", None)


def test_unready_kokoro_without_edge_reports_why(monkeypatch):
    monkeypatch.setattr(tts_tool, "_check_kokoro_available", lambda: False)

    def _no_edge():
        raise ImportError("edge_tts")
    monkeypatch.setattr(tts_tool, "_import_edge_tts", _no_edge)
    engine, error = tts_tool._select_builtin_engine("kokoro")
    assert engine == "kokoro" and "kokoro" in error.lower()


def test_missing_model_files_mean_unavailable(tmp_path):
    cfg = {"kokoro": {"model_path": str(tmp_path / "nope.onnx"), "voices_path": str(tmp_path / "v.bin")}}
    assert tts_tool_local.kokoro_model_files_present(cfg) is False
    (tmp_path / "nope.onnx").write_bytes(b"x")
    (tmp_path / "v.bin").write_bytes(b"x")
    assert tts_tool_local.kokoro_model_files_present(cfg) is True


def test_stt_beam_size_is_configurable():
    from speech.transcription.local import build_local_transcribe_kwargs
    assert build_local_transcribe_kwargs({"local": {}})["beam_size"] == 5
    assert build_local_transcribe_kwargs({"local": {"beam_size": 1}})["beam_size"] == 1
