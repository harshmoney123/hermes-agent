"""Preemptive replies for the realtime talker: generate while smart-turn is still unsure he is done.

The turn gate (realtime_turn_gate.py) waits up to ``max_s`` when smart-turn is unsure, and generation
used to start only after that wait, so he heard wait + model latency. Now the reply is asked for at the
first unsure verdict and every server event of that response is parked here, unseen by the session: no
audio plays, no tool runs, nothing is logged. When the gate confirms the turn the parked events are
replayed in order; when he speaks on they are dropped and the unheard items deleted, so the model never
believes it said them. Same idea as LiveKit Agents' ``preemptive_generation`` (on by default there,
``max_retries`` 3 per turn), applied to a speech-to-speech socket.

Responses are told apart by ``metadata``, which the server echoes on ``response.created``."""
from __future__ import annotations

import uuid
from typing import Any, Callable, Optional

_TAG = "early_reply"


def _item_ids(events: list[dict[str, Any]]) -> list[str]:
    found = [(e.get("item") or {}).get("id") for e in events if e.get("type") == "response.output_item.added"]
    return [i for i in found if i]


class EarlyReply:
    """At most one parked response at a time. Loop-only; *send* queues a client event."""

    def __init__(self, send: Callable[[dict[str, Any]], None]) -> None:
        self._send = send
        self.reset()

    def reset(self) -> None:
        """A new socket: no response of the old one will ever arrive."""
        self._key = self._rid = ""
        self._used = ""                            # released before the server confirmed it exists
        self._events: list[dict[str, Any]] = []
        self._dead_keys: set[str] = set()          # dropped before response.created
        self._dead: dict[str, list[str]] = {}      # dropped response id -> its items, until response.done

    @property
    def pending(self) -> bool:
        return bool(self._key)

    def request(self) -> dict[str, Any]:
        """The ``response.create`` for a reply to park."""
        self._key, self._rid, self._used, self._events = uuid.uuid4().hex[:12], "", "", []
        return {"type": "response.create", "event_id": self._key, "response": {"metadata": {_TAG: self._key}}}

    def takes(self, ev: dict[str, Any]) -> bool:
        """True when *ev* belongs to a parked or dropped reply, so the session must not act on it."""
        response = ev.get("response") or {}
        rid = ev.get("response_id") or response.get("id") or ""
        if ev.get("type") == "response.created":
            key = (response.get("metadata") or {}).get(_TAG) or ""
            if key and key == self._key:
                self._rid = rid
            elif key in self._dead_keys:
                self._dead_keys.discard(key)
                self._dead[rid] = []
                self._send({"type": "response.cancel", "response_id": rid})
        if not rid:
            return False
        if rid == self._rid:
            self._events.append(ev)
            return True
        if rid in self._dead:
            self._dead[rid] += _item_ids([ev])
            if ev.get("type") == "response.done":
                self._delete(self._dead.pop(rid))
            return True
        return False

    def release(self) -> Optional[list[dict[str, Any]]]:
        """He is done: the events to replay, or None when a fresh reply must be asked for."""
        if not self._key:
            return None
        status = next(((e.get("response") or {}).get("status") for e in self._events
                       if e.get("type") == "response.done"), "completed")
        if status in ("failed", "cancelled"):
            self.drop()
            return None
        events, self._events = self._events, []
        self._used, self._key, self._rid = ("" if events else self._key), "", ""
        return events

    def drop(self) -> None:
        """He spoke on (the server cancels what is still running: ``interrupt_response``)."""
        if not self._key:
            return
        items = _item_ids(self._events)
        if not self._rid:
            self._dead_keys.add(self._key)
        elif any(e.get("type") == "response.done" for e in self._events):
            self._delete(items)
        else:
            self._dead[self._rid] = items
        self._key, self._rid, self._events = "", "", []

    def refused(self, event_id: str) -> bool:
        """The server rejected a request. True when that reply was already promised to the turn."""
        if not event_id:
            return False
        self._dead_keys.discard(event_id)
        if event_id == self._key:
            self._key, self._rid, self._events = "", "", []
        promised = event_id == self._used
        if promised:
            self._used = ""
        return promised

    def _delete(self, items: list[str]) -> None:
        for item in items:
            self._send({"type": "conversation.item.delete", "item_id": item})
