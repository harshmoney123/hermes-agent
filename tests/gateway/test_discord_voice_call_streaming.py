"""Discord voice call: a live call's bound text channel streams its spoken reply, spoken once.

A persisted ``/voice off`` on the call's text channel used to gate the streaming-TTS consumer off,
so every call reply waited for the whole LLM answer and then for whole-file synthesis."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from plugins.platforms.discord.adapter import DiscordAdapter

_GUILD, _CHAT, _OTHER_CHAT = 1, "700", "800"


def _adapter(*, in_call: bool) -> DiscordAdapter:
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    adapter._voice_text_channels[_GUILD] = int(_CHAT)
    adapter.is_in_voice_channel = lambda gid: in_call and gid == _GUILD
    adapter._auto_tts_disabled_chats.add(_CHAT)  # persisted `/voice off` on the call's text channel
    adapter._speak_voice_only_reply = AsyncMock()
    adapter._client = SimpleNamespace()
    return adapter


def _event(message_type: MessageType, chat_id: str = _CHAT) -> MessageEvent:
    source = SessionSource(platform=Platform.DISCORD, chat_id=chat_id, chat_type="group", user_id="42")
    return MessageEvent(source=source, text="hi", message_type=message_type)


def test_live_call_text_channel_is_auto_tts_despite_voice_off():
    assert _adapter(in_call=True)._should_auto_tts_for_chat(_CHAT) is True


def test_voice_off_still_wins_outside_a_call_and_for_other_chats():
    assert _adapter(in_call=False)._should_auto_tts_for_chat(_CHAT) is False
    adapter = _adapter(in_call=True)
    adapter._auto_tts_disabled_chats.add(_OTHER_CHAT)
    assert adapter._should_auto_tts_for_chat(_OTHER_CHAT) is False


@pytest.mark.asyncio
async def test_voice_turn_final_reply_in_call_is_not_spoken_again_by_the_send_hook():
    adapter = _adapter(in_call=True)
    adapter.send_final_ledgered = AsyncMock(return_value=(SimpleNamespace(success=True, message_id=None), adapter))
    await adapter._send_final_text(_event(MessageType.VOICE), "k", "the answer", {"notify": True},
                                   False, 0, lambda _r: None)
    metadata = adapter.send_final_ledgered.await_args.args[3]
    await adapter.send(_CHAT, "the answer", metadata=metadata)
    adapter._speak_voice_only_reply.assert_not_awaited()


@pytest.mark.asyncio
async def test_non_voice_final_reply_in_call_is_still_spoken():
    adapter = _adapter(in_call=True)
    adapter.send_final_ledgered = AsyncMock(return_value=(SimpleNamespace(success=True, message_id=None), adapter))
    await adapter._send_final_text(_event(MessageType.TEXT), "k", "job finished", {"notify": True},
                                   False, 0, lambda _r: None)
    metadata = adapter.send_final_ledgered.await_args.args[3]
    await adapter.send(_CHAT, "job finished", metadata=metadata)
    adapter._speak_voice_only_reply.assert_awaited_once_with(_CHAT, "job finished")
