"""Per-turn conversation sensor for the Discord voice line (layer 1 of the voice self-improving loop).

One JSONL row per spoken turn in ``<HERMES_HOME>/logs/voice-turns.jsonl``: what the user said, what
the bot answered, which path answered (Jarvis, a handoff, the fast dispatch, the full agent), the
handoff id, whether the user barged into the reply, end-to-end latency, and a ``correction`` label
when the utterance looks like a fix of the previous turn ("no, I meant ...", a re-ask, "say that
again"). A turn's row is written when the next turn opens or the bot leaves the call, so the
barge-in flag covers the whole reply. ``~/.hermes/scripts/voice_nightly_review.py`` reads it."""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import UTC, datetime
from typing import Any, Optional

logger = logging.getLogger(__name__)

_REASK_WINDOW_S = 120.0
_REASK_SIMILARITY = 0.6
_REASK_MIN_TOKENS = 3
# A bare "no" is a correction only as the whole turn or set off by punctuation ("no, I meant"): read on
# the raw transcript, since "no problem" / "no idea" lose their comma once tokenized (z0live call_trace).
_BARE_NO = re.compile(r"^\s*(?:no|nope|nah)\s*(?:[,.!;:-]|$)")
_NEGATION = re.compile(
    r"^(?:not that|that's not|that is not|wrong|wait no)\b"
    r"|\b(?:i meant|i said|i was asking|you misheard|that's not what)\b")
_REPEAT = re.compile(r"^(?:what|sorry|pardon|huh)\??$|\b(?:say (?:that|it) again|repeat that|didn'?t (?:hear|catch))\b")
_WORD = re.compile(r"[a-z0-9']+")
# Explicit spoken feedback on the last reply ("that was wrong", "too slow", "you cut me off"). It counts
# even when the reply ended with a question: a verdict on the reply is never an answer to it.
_FEEDBACK = (
    ("cut-off", re.compile(r"\byou (?:cut me off|interrupted me|talked over me|keep interrupting)\b"
                           r"|\b(?:let me finish|stop interrupting|i wasn'?t (?:done|finished))\b")),
    ("slow", re.compile(r"\b(?:that|this|you|it)(?:'?s| was| is| are|'?re)? (?:(?:way|so|too|really) )*(?:slow|taking forever)\b"
                        r"|\btook (?:forever|too long|so long)\b|\bwhy (?:is|was) (?:this|that|it) so slow\b"
                        r"|\b(?:faster|quicker) please\b")),
    ("verbose", re.compile(r"\b(?:that'?s|that was|you'?re|too) (?:way )?too (?:long|wordy)\b|\btoo long\b(?=.*\bshort)"
                           r"|\b(?:stop rambling|keep it short(?:er)?|shorter answers?|less detail)\b")),
    ("wrong", re.compile(r"^(?:no,? )?(?:that(?:'s| was| is)|you(?:'re| are| got that| were)) (?:(?:just|totally|completely) )?"
                         r"(?:wrong|incorrect|not right|not correct)\b|\byou got (?:that|it) wrong\b"
                         r"|\bthat'?s not what i (?:asked|said|meant|wanted)\b")),
)


def voice_turns_log_path() -> str:
    from hermes_constants import get_hermes_home
    return os.path.join(str(get_hermes_home()), "logs", "voice-turns.jsonl")


def _tokens(text: str) -> list[str]:
    return _WORD.findall((text or "").lower())


def _similarity(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def classify_correction(transcript: str, prev_transcript: Optional[str], prev_reply: Optional[str],
                        gap_s: Optional[float]) -> Optional[str]:
    """``"wrong"`` | ``"slow"`` | ``"cut-off"`` | ``"verbose"`` (explicit feedback on the last reply),
    ``"negation"`` | ``"repeat"`` | ``"re-ask"`` | ``None`` for *transcript* following the previous
    turn. A leading "no" that answers the bot's own question is an answer, not a correction."""
    if not prev_transcript or gap_s is None or gap_s > _REASK_WINDOW_S:
        return None
    norm = " ".join(_tokens(transcript))
    if not norm:
        return None
    for kind, pattern in _FEEDBACK:
        if pattern.search(norm):
            return kind
    negation = _BARE_NO.search((transcript or "").lower()) or _NEGATION.search(norm)
    if negation and not (prev_reply or "").rstrip().endswith("?"):
        return "negation"
    if _REPEAT.search(norm):
        return "repeat"
    cur, prev = _tokens(transcript), _tokens(prev_transcript)
    if min(len(cur), len(prev)) >= _REASK_MIN_TOKENS and _similarity(cur, prev) >= _REASK_SIMILARITY:
        return "re-ask"
    return None


def is_continuation(transcript: str, prev_transcript: Optional[str], prev_reply: Optional[str]) -> bool:
    """The adapter merged a split utterance: the new turn's text extends a turn that got no reply."""
    return bool(prev_transcript) and not prev_reply and transcript.startswith(prev_transcript.rstrip())


def build_turn_row(turn: Any) -> dict[str, Any]:
    latency = turn.record()
    return {
        "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "guild": turn.guild_id, "user": turn.user_id,
        "transcript": turn.transcript, "reply": turn.reply or None,
        "route": turn.route or turn.mode or None, "intent": turn.intent or None,
        "handoff_id": turn.handoff_id or None, "barge_in": turn.barge_in,
        "latency_ms": latency["total"], "correction": turn.correction,
        "rec": turn.recording or None, "rec_span": turn.rec_span,
        "stages": {k: latency[k] for k in ("endpoint", "stt", "llm_first_text", "tts_first_audio", "playback_start")},
    }


def append_turn_row(row: dict[str, Any]) -> None:
    """Append *row*; a write failure is logged, never raised into the voice loop."""
    try:
        path = voice_turns_log_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.warning("voice turn log write failed: %s", exc)
