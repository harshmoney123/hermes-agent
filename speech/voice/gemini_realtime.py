"""Gemini Live (``gemini-live-1``) as the voice of a Discord call.

``voice.realtime.provider: gemini`` runs ``/voice join`` calls on Google's Live API instead of an
OpenAI Realtime endpoint. The call itself (microphone, playout, barge-in, reconnects, the
``ask_hermes`` hand-off and its timing rows) stays ``speech.voice.grok_live_client.GrokVoiceSession``.
:class:`GeminiLiveSocket` is the socket that session talks to: it speaks the OpenAI Realtime events
the session sends and handles, and BidiGenerateContent to Google.

What the translation rests on (measured against gemini-live-1, 2026-12-23):

* ``voiceActivity`` ``ACTIVITY_START`` / ``ACTIVITY_END`` (with ``audioOffset`` from the
  connection's first audio) are the server VAD edges. ``ACTIVITY_END`` lands 0.7-0.8 s after the
  last voiced sample with ``silenceDurationMs: 500``, so the end of speech reported to the session
  is the last voiced frame this socket sent before that offset.
* A turn is ``serverContent`` (audio parts, ``outputTranscription``) up to ``turnComplete``; a
  barge-in is ``ACTIVITY_START`` then ``interrupted`` then ``turnComplete``.
* A ``toolCall`` ends its turn; the model waits for ``toolResponse`` and then speaks again on its
  own. A function output goes to Google at once, and the ``response.create`` that follows it is that
  reply, not a second one.
* Input and output PCM are 16 kHz in and 24 kHz out: the session's own rates.
* There is no response cancel: a cancelled response is ended locally and the rest of its turn
  is dropped.

With the ``voice.smart_turn`` gate (``speech.voice.turn_gate``) the model still answers every pause
by itself, and a client ``activityEnd`` is ignored while automatic detection is on (probed
2026-12-27: ACTIVITY_END still came at ``silenceDurationMs``). So the socket holds instead: server
detection ends a pause after the silence the gate hears, Google starts the reply, and the socket keeps
that reply to itself until the session asks for the answer (a bare ``response.create`` on the gate's
verdict). Speech resuming first makes Google interrupt the reply (``interrupted`` 0.25-0.3 s after
``ACTIVITY_START``) and the held events are dropped unheard. Server detection, barge-in and the
gate's longest wait all stay as they were; a gate that fails answers at once. The probe's split
question ("...the capital of" / 0.7 s / "Australia is...") started one reply at the pause; the
answer to the whole question came after it, with the right content.
"""

from __future__ import annotations

import base64
import json
import queue
import threading
from collections import deque
from typing import Any, Callable, Optional

from hermes_cli.version_info import hermes_user_agent
from speech.voice.gemini_live import _gemini_section, resolve_gemini_live_api_key
from speech.voice.live_policy import MissingLiveCredential, gemini_function_declarations, realtime_instructions
from speech.voice.openai_realtime import PERFORM, RESULT_DELIVERY
from speech.voice.turn_gate import TurnGate, load_turn_gate

PROVIDER = "gemini"
DEFAULT_MODEL = "gemini-live-1"
DEFAULT_VOICE = "Kore"
DEFAULT_SILENCE_MS = 500
URL = ("wss://generativelanguage.googleapis.com/ws/"
       "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent")

_BYTES_PER_MS = 32  # 16 kHz mono int16
_VOICED_RMS = 300   # a frame above this level is speech, for the end-of-speech position
_RECV_POLL_S = 0.02  # how often a blocked recv looks for locally made events (a released reply)


def _section(voice: dict[str, Any]) -> dict[str, Any]:
    realtime = voice.get("realtime")
    gemini = realtime.get("gemini") if isinstance(realtime, dict) else None
    return gemini if isinstance(gemini, dict) else {}


def selected(voice: dict[str, Any]) -> bool:
    realtime = voice.get("realtime")
    return isinstance(realtime, dict) and str(realtime.get("provider") or "").strip().lower() == PROVIDER


def model(voice: dict[str, Any]) -> str:
    return str(_section(voice).get("model") or "").strip() or DEFAULT_MODEL


def build_setup(voice: dict[str, Any], history: Optional[list[Any]] = None,
                gate: Optional[TurnGate] = None) -> dict[str, Any]:
    """With a turn gate, server detection reports each pause after the silence the gate hears
    (``tail_s``): Google's ACTIVITY_END lands about 0.55 s after the speech at 100-200 ms, 0.65-0.7 s
    at 300 ms (probed 2026-12-27), and the gate cannot judge before it."""
    section = _section(voice)
    silence_ms = (max(100, round(1000 * gate.timing.tail_s)) if gate is not None
                  else int(section.get("silence_duration_ms") or DEFAULT_SILENCE_MS))
    realtime = voice.get("realtime")
    realtime = realtime if isinstance(realtime, dict) else {}
    return {
        "model": f"models/{model(voice)}",
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {
                "voiceName": str(section.get("voice") or "").strip() or DEFAULT_VOICE}}},
        },
        "systemInstruction": {"parts": [{"text": realtime_instructions(realtime, RESULT_DELIVERY, history)}]},
        "tools": [{"functionDeclarations": gemini_function_declarations()}],
        "realtimeInputConfig": {"automaticActivityDetection": {"silenceDurationMs": silence_ms}},
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
    }


def create_session(voice: dict[str, Any], history: Optional[list[Any]] = None,
                   gate: Optional[TurnGate] = None) -> dict[str, Any]:
    """The grant ``GrokVoiceSession`` opens a call with: the profile's Gemini key (the one Gemini
    Live on the Desktop uses) and the setup, carried in the ``session.update`` the session sends
    first (with ``hold_replies`` when a turn gate decides the answer). Raises
    ``MissingLiveCredential`` without a key."""
    key, _source = resolve_gemini_live_api_key(_gemini_section(voice))
    if not key:
        raise MissingLiveCredential("voice.realtime.provider gemini needs GEMINI_API_KEY (or GOOGLE_API_KEY) in .env")
    # No turn_detection: the end-of-speech position this socket reports excludes the silence wait.
    return {"token": key, "url": URL,
            "session_update": {"type": "session.update", "session": {
                "gemini_setup": build_setup(voice, history, gate), "hold_replies": gate is not None}}}


def read_aloud(text: str) -> dict[str, Any]:
    """Say exactly ``text``: a user turn with the voice-actor framing that kept gpt-realtime word
    for word (measured on gemini-live-1 too)."""
    return {"type": "response.create", "line": f'{PERFORM}\n\nYour line is: "{text}"\nPerform it now, exactly those words.'}


def connect(url: str, token: str) -> GeminiLiveSocket:
    from websockets.sync.client import connect as ws_connect  # lazy: optional voice extra

    from speech.voice.grok_live_client import refused_connection

    with refused_connection("Gemini Live"):
        ws = ws_connect(url, additional_headers={"User-Agent": hermes_user_agent("Hermes-Agent"),
                                                 "x-goog-api-key": token},
                        open_timeout=10, max_size=2**24)
    return GeminiLiveSocket(ws)


def _rms(pcm: bytes) -> float:
    import numpy as np  # lazy: optional voice extra

    samples = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0


def _offset_ms(raw: Any) -> Optional[float]:
    """``"2.640s"`` (a protobuf Duration) in milliseconds."""
    try:
        return 1000 * float(str(raw).rstrip("s"))
    except ValueError:
        return None


class GeminiLiveSocket:
    """A BidiGenerateContent connection that looks like an OpenAI Realtime socket: ``send`` takes
    the session's events, ``recv`` returns the server's as OpenAI Realtime events. ``send`` runs on
    any session thread (under the session's send lock), ``recv`` on its receive thread."""

    def __init__(self, ws: Any):
        self._ws = ws
        self._lock = threading.Lock()
        self._out: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._sent_ms = 0.0
        self._voiced: deque[float] = deque(maxlen=3000)  # buffer ms at the end of each voiced frame
        self._utterances = 0
        self._heard: list[str] = []
        self._responses = 0
        self._response: Optional[dict[str, Any]] = None  # the turn in flight
        self._dropping = False      # the rest of a locally cancelled turn
        self._drop_next = False     # the reply to a silently completed tool call
        self._calls: dict[str, str] = {}  # call id -> function name
        self._tool_reply_due = False  # a tool output went out; the model's next turn answers it
        self._notes: list[str] = []  # context held while the model speaks (clientContent would cut it)
        # The smart-turn hold (``hold_replies``): after a pause the user is owed an answer; the
        # model's reply to it stays in ``_held`` until the session asks for it (``_released``).
        self._hold = False
        self._answer_owed = False
        self._released = False
        self._held: Optional[list[dict[str, Any]]] = None
        self._held_response: Optional[dict[str, Any]] = None

    # -- the session's side ---------------------------------------------------

    def send(self, text: str) -> None:
        event = json.loads(text)
        handler = self._SEND.get(str(event.get("type") or ""))
        if handler is not None:
            handler(self, event)

    def recv(self, timeout: Optional[float] = None) -> str:
        while True:
            try:
                return self._out.get_nowait()
            except queue.Empty:
                pass
            try:
                raw = self._ws.recv(timeout=_RECV_POLL_S)
            except TimeoutError:
                continue
            self._receive(json.loads(raw))

    def close(self) -> None:
        self._ws.close()

    def _forward(self, message: dict[str, Any]) -> None:
        self._ws.send(json.dumps(message))

    def _emit(self, event: dict[str, Any]) -> None:
        self._out.put(json.dumps(event))

    def _send_setup(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._hold = bool(event["session"].get("hold_replies"))
        self._forward({"setup": event["session"]["gemini_setup"]})

    def _emit_for(self, response: dict[str, Any], event: dict[str, Any]) -> None:
        """An event of ``response``: kept back while that response is held, else sent."""
        with self._lock:
            if self._held is not None and response is self._held_response:
                self._held.append(event)
                return
        self._emit(event)

    def _send_audio(self, event: dict[str, Any]) -> None:
        pcm = base64.b64decode(event.get("audio") or "")
        with self._lock:
            self._sent_ms += len(pcm) / _BYTES_PER_MS
            if _rms(pcm) > _VOICED_RMS:
                self._voiced.append(self._sent_ms)
        self._forward({"realtimeInput": {"audio": {"data": event.get("audio") or "",
                                                   "mimeType": "audio/pcm;rate=16000"}}})

    def _send_item(self, event: dict[str, Any]) -> None:
        item = event.get("item") or {}
        if item.get("type") == "function_call_output":
            call_id = str(item.get("call_id") or "")
            with self._lock:
                self._tool_reply_due = True
                name = self._calls.get(call_id, "")
            self._forward({"toolResponse": {"functionResponses": [
                {"id": call_id, "name": name, "response": {"output": item.get("output")}}]}})
        elif item.get("type") == "message":
            note = " ".join(str(part.get("text") or "") for part in item.get("content") or []).strip()
            with self._lock:
                speaking = self._response is not None
                if speaking:
                    self._notes.append(note)
            if note and not speaking:
                self._note(note)

    def _note(self, text: str) -> None:
        self._forward({"clientContent": {"turns": [{"role": "user", "parts": [{"text": f"[context] {text}"}]}],
                                         "turnComplete": False}})

    def _send_response_create(self, event: dict[str, Any]) -> None:
        # A bare one asks for the answer to the user (held: the gate's verdict) or to a tool
        # output, which the model gives unasked.
        if line := event.get("line"):
            self._forward({"clientContent": {"turns": [{"role": "user", "parts": [{"text": line}]}],
                                             "turnComplete": True}})
            return
        with self._lock:
            if not self._answer_owed:
                return
            held, self._held, self._held_response = self._held, None, None
            if held is None:
                self._released = True  # not started yet: the reply goes out as it comes
            else:
                self._answer_owed = False
        for queued in held or []:
            self._emit(queued)

    def _send_cancel(self, event: dict[str, Any]) -> None:
        if self._drop_held():
            return  # the session never saw it: nothing to end
        with self._lock:
            response = self._response
            if response is not None:
                self._response = None
                self._dropping = True
            elif self._tool_reply_due:
                self._drop_next = True  # the model's answer to a tool output nobody wants voiced
        if response is not None:
            self._done(response, "cancelled")

    _SEND: dict[str, Callable[[GeminiLiveSocket, dict[str, Any]], None]] = {
        "session.update": _send_setup,
        "input_audio_buffer.append": _send_audio,
        "conversation.item.create": _send_item,
        "response.create": _send_response_create,
        "response.cancel": _send_cancel,
    }

    # -- the server's side ----------------------------------------------------

    def _receive(self, message: dict[str, Any]) -> None:
        if "setupComplete" in message:
            self._emit({"type": "session.updated"})
        if activity := message.get("voiceActivity"):
            self._activity(activity)
        if calls := (message.get("toolCall") or {}).get("functionCalls"):
            self._tool_calls(calls)
        if cancelled := (message.get("toolCallCancellation") or {}).get("ids"):
            self._cancel_calls(cancelled)
        if content := message.get("serverContent"):
            self._content(content)
        if "goAway" in message:
            self._emit({"type": "error", "error": {"type": "go_away", "message": json.dumps(message["goAway"])}})

    def _utterance(self) -> str:
        return f"utterance-{self._utterances}"

    def _activity(self, activity: dict[str, Any]) -> None:
        kind = activity.get("type")
        if kind == "ACTIVITY_START":
            with self._lock:
                self._utterances += 1
                self._heard = []
                self._drop_next = False
                self._answer_owed = self._released = False
            self._drop_held()  # he went on: the reply to the pause is never heard
            self._emit({"type": "input_audio_buffer.speech_started", "item_id": self._utterance()})
        elif kind == "ACTIVITY_END":
            detected = _offset_ms(activity.get("audioOffset"))
            with self._lock:
                limit = detected if detected is not None else self._sent_ms
                voiced = [end for end in self._voiced if end <= limit]
                end = voiced[-1] if voiced else limit
                self._answer_owed = self._hold
            self._emit({"type": "input_audio_buffer.speech_stopped", "item_id": self._utterance(),
                        "audio_end_ms": end})
            self._flush_transcript()

    def _drop_held(self) -> bool:
        """Forget the held reply. One still in flight has the rest of its turn dropped (Google
        interrupts it when the user speaks); a finished one is just discarded."""
        with self._lock:
            if self._held is None:
                return False
            response, self._held, self._held_response = self._held_response, None, None
            if response is not None and response is self._response:
                self._response = None
                self._dropping = True
        return True

    def _flush_transcript(self) -> None:
        with self._lock:
            text, self._heard = "".join(self._heard).strip(), []
        if text:
            self._emit({"type": "conversation.item.input_audio_transcription.completed",
                        "item_id": self._utterance(), "transcript": text})

    def _open(self) -> Optional[dict[str, Any]]:
        """The turn in flight, opened (``response.created``) on its first output; None while the
        rest of a cancelled turn, or an unwanted reply, is being dropped."""
        with self._lock:
            if self._dropping:
                return None
            if self._response is not None:
                return self._response
            self._tool_reply_due = False
            if self._drop_next:
                self._dropping, self._drop_next = True, False
                return None
            self._responses += 1
            response = self._response = {"id": f"response-{self._responses}", "output": []}
            if self._answer_owed:
                if self._released:
                    self._answer_owed = self._released = False
                else:
                    self._held, self._held_response = [], response
        self._flush_transcript()  # what the user said lands before the reply to it
        self._emit_for(response, {"type": "response.created", "response": {"id": response["id"]}})
        return response

    def _content(self, content: dict[str, Any]) -> None:
        if heard := (content.get("inputTranscription") or {}).get("text"):
            with self._lock:
                self._heard.append(heard)
        if said := (content.get("outputTranscription") or {}).get("text"):
            if (response := self._open()) is not None:
                self._emit_for(response, {"type": "response.output_audio_transcript.delta",
                                          "response_id": response["id"], "delta": said})
        for part in (content.get("modelTurn") or {}).get("parts") or []:
            data = (part.get("inlineData") or {}).get("data")
            if data and (response := self._open()) is not None:
                self._emit_for(response, {"type": "response.output_audio.delta", "response_id": response["id"],
                                          "item_id": response["id"], "content_index": 0, "delta": data})
        if content.get("interrupted"):
            with self._lock:
                if self._response is not None:
                    self._response["status"] = "cancelled"
        if content.get("turnComplete"):
            with self._lock:
                response, self._response = self._response, None
                self._dropping = False
                notes, self._notes = self._notes, []
            if response is not None:
                self._done(response, str(response.get("status") or "completed"))
            for note in notes:
                self._note(note)

    def _tool_calls(self, calls: list[dict[str, Any]]) -> None:
        response = self._open()
        for call in calls:
            call_id, name = str(call.get("id") or ""), str(call.get("name") or "")
            with self._lock:
                self._calls[call_id] = name
            if response is None:
                continue  # part of a dropped turn: never run
            item = {"type": "function_call", "call_id": call_id, "name": name,
                    "arguments": json.dumps(call.get("args") or {}), "status": "completed"}
            with self._lock:
                response["output"].append(item)
            self._emit_for(response, {"type": "response.function_call_arguments.done", "response_id": response["id"],
                                      "call_id": call_id, "name": name, "arguments": item["arguments"]})

    def _cancel_calls(self, ids: list[Any]) -> None:
        with self._lock:
            response = self._response
            for item in (response or {}).get("output", []):
                if item.get("call_id") in {str(i) for i in ids}:
                    item["status"] = "cancelled"

    def _done(self, response: dict[str, Any], status: str) -> None:
        output = [dict(item, status=item["status"] if status == "completed" else status)
                  for item in response.get("output", [])]
        self._emit_for(response, {"type": "response.done",
                                  "response": {"id": response["id"], "status": status, "output": output}})


def session_seams(voice: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """``GrokVoiceSession`` keyword arguments for one call on Gemini Live (16 kHz input as is), with
    the ``voice.smart_turn`` end-of-turn gate when ``voice`` enables it and its model loads."""
    gate = load_turn_gate(voice) if voice else None
    return {"mint_fn": lambda cfg, history: create_session(cfg, history, gate), "connect_fn": connect,
            "speech_event": read_aloud, "turn_gate": gate}


__all__ = ["DEFAULT_MODEL", "GeminiLiveSocket", "build_setup", "connect", "create_session", "model",
           "read_aloud", "selected", "session_seams"]
