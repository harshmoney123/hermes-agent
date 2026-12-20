"""Client-event encoding for the realtime talker's socket, kept apart from the session logic.

``RealtimeVoiceSession`` decides *what* to do (open a turn, cut a reply, answer a tool). This module
owns *how* each decision is spelled on the OpenAI Realtime wire (also served by Azure OpenAI). It is
the first slice of the provider seam (``voice.realtime.provider``): a second wire, such as Gemini Live's
BidiGenerateContent or Meta Muse Realtime Voice, implements the same methods with its own framing.
Server-event decoding still lives in the session's ``_HANDLERS`` table and moves here next.

Every method is pure: it returns the event dict and never touches a socket."""
from __future__ import annotations

from typing import Any, Optional

RATE = 24000  # PCM16 mono, both directions


def _pcm() -> dict[str, Any]:
    return {"type": "audio/pcm", "rate": RATE}


def _reasoning(cfg: dict[str, Any]) -> dict[str, Any]:
    """``reasoning_effort`` for the gpt-realtime-2.x family (minimal|low|medium|high; the server
    default is ``low``). Sent only when configured: the 2025 gpt-realtime snapshot has no such field."""
    effort = str(cfg.get("reasoning_effort") or "").strip()
    return {"reasoning": {"effort": effort}} if effort else {}


def _turn_detection(cfg: dict[str, Any], gate_first_s: Optional[float]) -> dict[str, Any]:
    """Server VAD settings. With the smart-turn gate (*gate_first_s* set) the server only reports
    the pause and the gate asks for the reply, so ``create_response`` is off."""
    vad: dict[str, Any] = {"type": str(cfg.get("turn_detection") or "server_vad"),
                           "create_response": gate_first_s is None, "interrupt_response": True}
    if vad["type"] == "server_vad":
        vad.update(threshold=float(cfg.get("vad_threshold", 0.5)),
                   prefix_padding_ms=int(cfg.get("prefix_padding_ms", 300)),
                   silence_duration_ms=int(gate_first_s * 1000 if gate_first_s is not None
                                           else cfg.get("silence_duration_ms", 400)))
    else:
        vad["eagerness"] = str(cfg.get("eagerness") or "auto")
    return vad


class OpenAIRealtimeWire:
    """The OpenAI Realtime GA event set."""

    name = "openai"

    @staticmethod
    def endpoint(base: str, model: str, api_key: str) -> tuple[str, dict[str, str]]:
        """Azure OpenAI (cognitiveservices host) takes an api-key header, not a Bearer token."""
        headers = {"api-key": api_key} if "azure.com" in base else {"Authorization": f"Bearer {api_key}"}
        return f"{base}?model={model}", headers

    @staticmethod
    def session(cfg: dict[str, Any], *, model: str, instructions: str, voice: str,
                tools: list[dict[str, Any]], gate_first_s: Optional[float]) -> dict[str, Any]:
        """The full conversation setup, sent on every (re)connect."""
        return {"type": "session.update", "session": {
            "type": "realtime", "model": model, "output_modalities": ["audio"],
            "instructions": instructions,
            "audio": {
                "input": {"format": _pcm(), "turn_detection": _turn_detection(cfg, gate_first_s),
                          "transcription": {"model": str(cfg.get("transcription_model")
                                                         or "gpt-4o-mini-transcribe")},
                          "noise_reduction": {"type": "near_field"}},
                "output": {"format": _pcm(), "voice": voice},
            },
            "tools": tools, "tool_choice": "auto",
            **_reasoning(cfg),
        }}

    @staticmethod
    def read_aloud_session(cfg: dict[str, Any], *, model: str, voice: str, instructions: str) -> dict[str, Any]:
        """A one-shot socket that only speaks text it is given (no turn detection)."""
        return {"type": "session.update", "session": {
            "type": "realtime", "model": model, "output_modalities": ["audio"], "instructions": instructions,
            "audio": {"input": {"format": _pcm(), "turn_detection": None},
                      "output": {"format": _pcm(), "voice": voice}},
            **_reasoning(cfg)}}

    @staticmethod
    def instructions(text: str) -> dict[str, Any]:
        return {"type": "session.update", "session": {"type": "realtime", "instructions": text}}

    @staticmethod
    def message(role: str, text: str) -> dict[str, Any]:
        """A text turn in the conversation: Harsha's words and system notes are input, the talker's output."""
        kind = "output_text" if role == "assistant" else "input_text"
        return {"type": "conversation.item.create",
                "item": {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}}

    @staticmethod
    def tool_output(call_id: str, output: str) -> dict[str, Any]:
        return {"type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": call_id, "output": output}}

    @staticmethod
    def respond() -> dict[str, Any]:
        return {"type": "response.create"}

    @staticmethod
    def cancel() -> dict[str, Any]:
        """Stop the active response."""
        return {"type": "response.cancel"}

    @staticmethod
    def append_audio(b64_pcm: str) -> dict[str, Any]:
        return {"type": "input_audio_buffer.append", "audio": b64_pcm}

    @staticmethod
    def truncate(item_id: str, heard_ms: int) -> dict[str, Any]:
        """Cut the talker's item to what Harsha actually heard, so its memory matches his."""
        return {"type": "conversation.item.truncate", "item_id": item_id, "content_index": 0,
                "audio_end_ms": heard_ms}

    @staticmethod
    def delete_item(item_id: str) -> dict[str, Any]:
        return {"type": "conversation.item.delete", "item_id": item_id}
