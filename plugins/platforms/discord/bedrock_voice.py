"""AWS Bedrock real-time voice integration for Discord.

Streams audio to Bedrock Converse API, gets response audio back, plays in Discord voice channel.
"""

import asyncio
import logging
import time
import io
from typing import Optional, Callable

import boto3

logger = logging.getLogger(__name__)


class BedrockVoiceClient:
    """Real-time voice client using AWS Bedrock Converse API."""

    def __init__(self, region: str = "us-west-2"):
        self.region = region
        self.bedrock_client = boto3.client("bedrock-runtime", region_name=region)
        self.model_id = "anthropic.claude-3-5-sonnet-20241022-v2:0"  # Bedrock model with audio support
        self.last_latency_ms = 0
        self.conversation_history = []
        self.max_history = 5

    async def stream_audio(
        self,
        audio_pcm: bytes,
        on_chunk: Optional[Callable[[bytes], None]] = None,
        interrupt_signal: Optional[asyncio.Event] = None,
    ) -> bytes:
        """
        Stream PCM audio to Bedrock Converse API, get response audio back.
        Supports interrupts and conversation history.
        
        Args:
            audio_pcm: Raw PCM audio bytes (16-bit, 48kHz, mono)
            on_chunk: Callback for each audio chunk received (for streaming playback)
            interrupt_signal: Event to signal interruption
            
        Returns:
            Response audio bytes (PCM format)
        """
        start = time.time()
        try:
            # Build messages with history
            messages = []
            
            # Add conversation history
            for msg in self.conversation_history[-self.max_history:]:
                messages.append(msg)
            
            # Add current audio input
            messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "audio",
                        "source": {
                            "bytes": audio_pcm,
                        },
                        "format": "pcm",
                    }
                ]
            })
            
            logger.info(f"Bedrock: streaming {len(audio_pcm)} bytes PCM audio")
            
            response_audio = io.BytesIO()
            response_text = []
            
            # Stream from Bedrock
            with self.bedrock_client.converse_stream(
                modelId=self.model_id,
                messages=messages,
                audioConfig={
                    "sampleRateHz": 48000,
                    "encoding": "PCM"
                }
            ) as stream:
                for event in stream:
                    # Check for interrupt
                    if interrupt_signal and interrupt_signal.is_set():
                        logger.info("Bedrock: interrupt signal, stopping stream")
                        break
                    
                    # Handle content block deltas
                    if "contentBlockDelta" in event:
                        delta = event["contentBlockDelta"]["delta"]
                        
                        # Audio chunk
                        if "audio" in delta:
                            audio_chunk = delta["audio"]["bytes"]
                            response_audio.write(audio_chunk)
                            logger.debug(f"Bedrock: got {len(audio_chunk)} bytes audio")
                            # Stream to caller for immediate playback
                            if on_chunk:
                                on_chunk(audio_chunk)
                        
                        # Text chunk (for logging)
                        if "text" in delta:
                            response_text.append(delta["text"])
            
            # Update history
            response_text_full = "".join(response_text) or "[Audio response]"
            self.conversation_history.append({
                "role": "user",
                "content": [{"type": "text", "text": "[User audio input]"}]
            })
            self.conversation_history.append({
                "role": "assistant",
                "content": [{"type": "text", "text": response_text_full}]
            })
            
            self.last_latency_ms = (time.time() - start) * 1000
            logger.info(f"Bedrock voice: {len(response_audio.getvalue())} bytes in {self.last_latency_ms:.0f}ms")
            
            return response_audio.getvalue()
            
        except Exception as e:
            logger.error(f"Bedrock voice error: {e}")
            raise

    async def close(self):
        """Close Bedrock session."""
        self.bedrock_client.close()


# Global Bedrock voice instance
_bedrock_voice: Optional[BedrockVoiceClient] = None


def get_bedrock_voice() -> BedrockVoiceClient:
    """Get or create global Bedrock voice client."""
    global _bedrock_voice
    if _bedrock_voice is None:
        _bedrock_voice = BedrockVoiceClient()
        logger.info("Bedrock voice client initialized")
    return _bedrock_voice
