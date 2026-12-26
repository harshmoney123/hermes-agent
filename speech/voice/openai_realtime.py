"""An OpenAI Realtime endpoint (OpenAI or Azure OpenAI) as the voice of a Discord call.

``voice.realtime.enabled: true`` runs ``/voice join`` calls on the speech-to-speech model at
``voice.realtime.url`` instead of xAI's Grok Voice. The call itself (microphone, playout, barge-in,
reconnects, the ``ask_hermes`` hand-off) is ``speech.voice.grok_live_client.GrokVoiceSession``: both
vendors speak the OpenAI Realtime protocol. :func:`session_seams` supplies the four things that differ:

* the grant: a config-named key sent as a header (``api-key`` on Azure, else a Bearer token), with
  no client secret to mint;
* ``session.update`` in the GA shape (``type``, nested ``turn_detection`` and ``noise_reduction``);
* 24 kHz input, the only PCM rate the endpoint takes (the session's microphone is 16 kHz);
* exact speech: there is no ``force_message``, so a line is a ``response.create`` of its own,
  told to perform it word for word.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from hermes_cli.version_info import hermes_user_agent
from speech.voice.live_policy import MissingLiveCredential, openai_function_tools, realtime_instructions
from speech.voice.turn_gate import TurnGate, load_turn_gate
from utils.env import is_truthy_value

DEFAULT_URL = "wss://api.openai.com/v1/realtime"
DEFAULT_MODEL = "gpt-realtime-2.1"
DEFAULT_VOICE = "marin"
DEFAULT_TRANSCRIPTION_MODEL = "gpt-4o-mini-transcribe"
DEFAULT_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_SILENCE_MS = 500
SAMPLE_RATE = 24_000

RESULT_DELIVERY = (
    "The task's result is spoken to the user automatically, word for word, as soon as it arrives; do "
    "not repeat or summarize it unless the user asks you to."
)
# Measured on Azure gpt-realtime: "read this aloud" wording answers a line that is itself a question
# ("What time is it in Oslo?" got a time, 7 of 18 lines wrong); a line of dialogue to perform, given as
# the user's message, came back word for word 45 of 45 times.
PERFORM = (
    "You are a voice actor recording one line of dialogue. The line is your character's own words, spoken "
    "TO the listener. Perform the line exactly as written, word for word, then stop. If the line is a "
    "question, ask it; never answer it, never react to it, never add or change a word."
)


def _section(voice: dict[str, Any]) -> dict[str, Any]:
    section = voice.get("realtime")
    return section if isinstance(section, dict) else {}


def enabled(voice: dict[str, Any]) -> bool:
    return is_truthy_value(_section(voice).get("enabled"), default=False)


def _setting(section: dict[str, Any], key: str, default: str) -> str:
    return str(section.get(key) or "").strip() or default


def build_session_update(section: dict[str, Any], history: Optional[list[Any]] = None,
                         gate: Optional[TurnGate] = None) -> dict[str, Any]:
    """With a turn gate the server reports each pause after the gate's shortest silence and never
    answers by itself; the session asks for the answer when the gate says the turn is over."""
    pcm = {"type": "audio/pcm", "rate": SAMPLE_RATE}
    silence_ms = (round(1000 * gate.timing.min_silence_s) if gate is not None
                  else int(section.get("silence_duration_ms") or DEFAULT_SILENCE_MS))
    session: dict[str, Any] = {
        "type": "realtime",
        "model": _setting(section, "model", DEFAULT_MODEL),
        "output_modalities": ["audio"],
        "instructions": realtime_instructions(section, RESULT_DELIVERY, history),
        "audio": {
            "input": {
                "format": pcm,
                "turn_detection": {
                    "type": "server_vad",
                    "silence_duration_ms": silence_ms,
                    "create_response": gate is None,
                    "interrupt_response": True,
                },
                "transcription": {
                    "model": _setting(section, "transcription_model", DEFAULT_TRANSCRIPTION_MODEL)},
                "noise_reduction": {"type": "near_field"},
            },
            "output": {"format": pcm, "voice": _setting(section, "voice", DEFAULT_VOICE)},
        },
        "tools": openai_function_tools(),
        "tool_choice": "auto",
    }
    # gpt-realtime-2.x only: the 2025 gpt-realtime snapshot has no such field, so never by default.
    if effort := _setting(section, "reasoning_effort", ""):
        session["reasoning"] = {"effort": effort}
    return {"type": "session.update", "session": session}


def create_session(voice: dict[str, Any], history: Optional[list[Any]] = None,
                   gate: Optional[TurnGate] = None) -> dict[str, Any]:
    """The grant ``GrokVoiceSession`` opens a call with. Raises ``MissingLiveCredential`` without a key."""
    from hermes_cli.config import get_env_value  # lazy: config pulls the whole settings stack

    section = _section(voice)
    key_env = _setting(section, "api_key_env", DEFAULT_KEY_ENV)
    token = str(get_env_value(key_env) or "").strip()
    if not token:
        raise MissingLiveCredential(f"voice.realtime needs a key: {key_env} is not set in .env")
    url = _setting(section, "url", DEFAULT_URL)
    if not url.startswith("wss://"):  # the key travels in the handshake
        raise MissingLiveCredential("voice.realtime.url must be a wss:// address")
    return {
        "token": token,
        "url": f"{url}?model={_setting(section, 'model', DEFAULT_MODEL)}",
        "session_update": build_session_update(section, history, gate),
    }


def _auth_header(url: str, token: str) -> dict[str, str]:
    """Azure OpenAI takes the resource key in ``api-key``; everything else a Bearer token."""
    host = re.sub(r"^wss?://", "", url).split("/", 1)[0].split(":", 1)[0]
    return {"api-key": token} if host.endswith(".azure.com") else {"Authorization": f"Bearer {token}"}


def connect(url: str, token: str) -> Any:
    from websockets.sync.client import connect as ws_connect  # lazy: optional voice extra

    from speech.voice.grok_live_client import refused_connection

    with refused_connection("The realtime endpoint"):
        return ws_connect(url, additional_headers={"User-Agent": hermes_user_agent("Hermes-Agent"),
                                                   **_auth_header(url, token)},
                          open_timeout=10, max_size=2**24)


def read_aloud(text: str) -> dict[str, Any]:
    """Say exactly ``text``. Its own ``input`` keeps the conversation (and its tools) out of the
    response; the spoken item still joins the conversation, so the voice knows what it said."""
    line = f'Your line is: "{text}"\nPerform it now, exactly those words.'
    return {"type": "response.create", "response": {
        "instructions": PERFORM, "tools": [], "tool_choice": "none",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": line}]}]}}


class Upsample16kTo24k:
    """Linear 2:3 resampler for the session's 16 kHz mono int16 frames; the carry keeps the output
    continuous across frames of any length."""

    def __init__(self) -> None:
        self._carry = b""

    def __call__(self, frame: bytes) -> bytes:
        import numpy as np  # lazy: optional voice extra

        data = self._carry + frame
        samples = np.frombuffer(data[: len(data) - len(data) % 2], dtype=np.int16).astype(np.float32)
        pairs = max(0, (samples.size - 1) // 2)  # each pair interpolates toward the sample after it
        self._carry = data[pairs * 4:]
        if not pairs:
            return b""
        a, b, c = samples[0:pairs * 2:2], samples[1:pairs * 2:2], samples[2:pairs * 2 + 1:2]
        out = np.empty(pairs * 3, dtype=np.float32)
        out[0::3] = a
        out[1::3] = (a + 2 * b) / 3
        out[2::3] = (2 * b + c) / 3
        return np.rint(out).astype(np.int16).tobytes()


def session_seams(voice: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """``GrokVoiceSession`` keyword arguments for one call on this endpoint, with the
    ``voice.smart_turn`` end-of-turn gate when ``voice`` enables it and its model loads."""
    gate = load_turn_gate(voice) if voice else None
    return {"mint_fn": lambda cfg, history: create_session(cfg, history, gate), "connect_fn": connect,
            "speech_event": read_aloud, "encode_frame": Upsample16kTo24k(), "turn_gate": gate}


__all__ = ["build_session_update", "connect", "create_session", "enabled", "read_aloud", "session_seams"]
