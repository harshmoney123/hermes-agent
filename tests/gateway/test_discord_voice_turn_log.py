"""Voice-line conversation sensor: one voice-turns.jsonl row per spoken turn, with correction labels."""

import json
from pathlib import Path

import pytest

from plugins.platforms.discord import voice_turn_log
from plugins.platforms.discord.adapter_voice_latency import DiscordVoiceLatencyMixin
from plugins.platforms.discord.voice_turn_log import classify_correction

_GUILD, _USER = 1, 42


class _Line(DiscordVoiceLatencyMixin):
    def __init__(self, cfg=None):
        self.__dict__["_voice_latency_cfg_cache"] = {"turn_log": True, **(cfg or {})}

    def say(self, transcript, *, at=100.0):
        turn = self._open_voice_turn(_GUILD, _USER, audio_s=1.0, endpoint_ms=400, utterance_at=at,
                                     stt_done_at=at + 0.5, transcript=transcript)
        return turn


def _rows():
    path = Path(voice_turn_log.voice_turns_log_path())
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.mark.parametrize("now, prev, reply, gap, expected", [
    ("No, I meant the Numix campaign", "pause the campaign", "Paused the Acme campaign.", 8, "negation"),
    ("what I said was the other one", "open the doc", "Opening it.", 8, "negation"),
    ("no", "pause the campaign", "Want me to pause all of them?", 8, None),  # answers the bot's question
    ("how many PRs are open right now", "how many PRs are open", "Sorry, I lost that.", 10, "re-ask"),
    ("say that again", "status", "Three PRs are open.", 5, "repeat"),
    ("No, I meant the Numix campaign", "pause the campaign", "Paused.", 600, None),  # different exchange
    ("what's on my calendar", "how many PRs are open", "Three.", 5, None),
])
def test_correction_labels(now, prev, reply, gap, expected):
    assert classify_correction(now, prev, reply, gap) == expected


def test_turn_row_written_when_next_turn_opens_with_reply_route_handoff_barge_and_latency():
    line = _Line()
    first = line.say("pause the campaign")
    line._mark_voice_turn(_GUILD, "llm_first_text")
    line._note_voice_turn(_GUILD, reply="On it.", route="jarvis-handoff", intent="pause campaign", handoff_id="proc_1")
    line._note_voice_turn(_GUILD, reply="Still working on it.", route="agent")  # later lines never overwrite
    line._mark_voice_turn(_GUILD, "tts_first_audio")
    line._mark_voice_turn(_GUILD, "playback_start")
    first.barge_in = True
    assert _rows() == []  # still open: a barge-in can arrive until the next turn

    second = line.say("no, I meant the Numix one", at=103.0)
    (row,) = _rows()
    assert row["transcript"] == "pause the campaign"
    assert (row["reply"], row["route"], row["intent"], row["handoff_id"]) == (
        "On it.", "jarvis-handoff", "pause campaign", "proc_1")
    assert row["barge_in"] is True and isinstance(row["latency_ms"], int) and row["correction"] is None
    assert second.correction == "negation"

    line._flush_voice_turn(_GUILD)  # leaving the call closes the last turn
    line._flush_voice_turn(_GUILD)
    rows = _rows()
    assert len(rows) == 2 and rows[1]["correction"] == "negation" and rows[1]["reply"] is None


def test_merged_fragment_is_not_logged_as_its_own_turn():
    line = _Line()
    line.say("check on the")
    line.say("check on the Numix deploy", at=101.0)
    line._flush_voice_turn(_GUILD)
    assert [r["transcript"] for r in _rows()] == ["check on the Numix deploy"]


def test_turn_log_off_writes_nothing():
    line = _Line({"turn_log": False})
    line.say("status")
    line._flush_voice_turn(_GUILD)
    assert _rows() == []
