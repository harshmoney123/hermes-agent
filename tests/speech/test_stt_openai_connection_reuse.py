"""OpenAI-compatible STT: consecutive transcriptions reuse one HTTPS connection, a ``base_url``
query string (Azure OpenAI ``?api-version=``) reaches the endpoint, and credentials never bleed
between callers. Real openai SDK against a local HTTP/1.1 keep-alive server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("openai")


class _Recorder(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive, so connection reuse is observable
    seen: list = []

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.seen.append({"path": self.path, "peer": self.client_address,
                          "auth": self.headers.get("Authorization")})
        body = json.dumps({"text": "hello there"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def stt_server():
    _Recorder.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Recorder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", _Recorder.seen
    server.shutdown()
    server.server_close()


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "clip.wav"
    path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 28)
    return str(path)


def _transcribe(wav, api_key, base_url):
    from speech.transcription.transcriber import _transcribe_openai
    return _transcribe_openai(wav, "gpt-4o-mini-transcribe", api_key=api_key, base_url=base_url,
                              language="en")


def test_consecutive_transcriptions_reuse_one_connection(stt_server, wav):
    base, seen = stt_server
    url = f"{base}/v1"
    for _ in range(3):
        assert _transcribe(wav, "sk-reuse", url)["transcript"] == "hello there"
    assert len(seen) == 3
    assert len({hit["peer"] for hit in seen}) == 1, "every turn opened a new connection"


def test_base_url_query_string_reaches_the_endpoint(stt_server, wav):
    base, seen = stt_server
    url = f"{base}/openai/deployments/stt-mini?api-version=2025-03-01-preview"
    result = _transcribe(wav, "azure-key", url)
    assert result["success"] is True, result
    assert seen[0]["path"] == "/openai/deployments/stt-mini/audio/transcriptions?api-version=2025-03-01-preview"


def test_each_api_version_reaches_its_own_requests(stt_server, wav):
    base, seen = stt_server
    _transcribe(wav, "azure-key", f"{base}/openai/deployments/a?api-version=1")
    _transcribe(wav, "azure-key", f"{base}/openai/deployments/a?api-version=2")
    assert [hit["path"].rsplit("=", 1)[1] for hit in seen] == ["1", "2"]


def test_each_caller_keeps_its_own_credentials(stt_server, wav):
    base, seen = stt_server
    url = f"{base}/v1"
    for key in ("sk-alpha", "sk-beta", "sk-alpha"):
        _transcribe(wav, key, url)
    assert [hit["auth"] for hit in seen] == ["Bearer sk-alpha", "Bearer sk-beta", "Bearer sk-alpha"]
