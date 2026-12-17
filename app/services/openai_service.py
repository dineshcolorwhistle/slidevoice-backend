"""OpenAI Vision script generation & Chat Completions Audio / TTS synthesis."""

from __future__ import annotations

import base64
from functools import lru_cache
from typing import Any

from openai import AsyncOpenAI

from app.config import Settings, get_settings
from app.models.schemas import NarrateScriptRequest, VoiceItem
from app.services.prompts import build_narration_prompt

OPENAI_PRESET_VOICES: list[VoiceItem] = [
    VoiceItem(id="openai:coral", name="Coral", desc="Warm & natural (OpenAI)", isCloned=False, provider="openai"),
    VoiceItem(id="openai:alloy", name="Alloy", desc="Balanced & neutral (OpenAI)", isCloned=False, provider="openai"),
    VoiceItem(id="openai:ash", name="Ash", desc="Calm & articulate (OpenAI)", isCloned=False, provider="openai"),
    VoiceItem(id="openai:ballad", name="Ballad", desc="Expressive & smooth (OpenAI)", isCloned=False, provider="openai"),
    VoiceItem(id="openai:echo", name="Echo", desc="Clear & steady (OpenAI)", isCloned=False, provider="openai"),
    VoiceItem(id="openai:sage", name="Sage", desc="Gentle & thoughtful (OpenAI)", isCloned=False, provider="openai"),
    VoiceItem(id="openai:shimmer", name="Shimmer", desc="Light & bright (OpenAI)", isCloned=False, provider="openai"),
    VoiceItem(id="openai:verse", name="Verse", desc="Dynamic presenter (OpenAI)", isCloned=False, provider="openai"),
    VoiceItem(id="openai:marin", name="Marin", desc="Crisp & modern (OpenAI)", isCloned=False, provider="openai"),
    VoiceItem(id="openai:cedar", name="Cedar", desc="Deep & grounded (OpenAI)", isCloned=False, provider="openai"),
]

OPENAI_VOICE_NAMES = {v.id.split(":", 1)[1] for v in OPENAI_PRESET_VOICES}
LEGACY_SPEECH_MODELS = {"gpt-4o-mini-tts", "tts-1", "tts-1-hd"}


def resolve_openai_voice_name(voice_id: str) -> str | None:
    """Return bare OpenAI voice name if voice_id targets OpenAI, else None."""
    cleaned = (voice_id or "").strip()
    if cleaned.startswith("openai:"):
        candidate = cleaned.split(":", 1)[1]
        return candidate if candidate in OPENAI_VOICE_NAMES else "coral"
    if cleaned in OPENAI_VOICE_NAMES:
        return cleaned
    return None


class OpenAIService:
    """Wrapper for OpenAI Vision (script generation) and Audio output."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: AsyncOpenAI | None = None

    @property
    def client(self) -> AsyncOpenAI:
        if self._client is None:
            key = self.settings.openai_api_key.strip()
            if not key:
                raise RuntimeError("OPENAI_API_KEY is not configured on the backend.")
            self._client = AsyncOpenAI(api_key=key)
        return self._client

    async def generate_narration_script(self, req: NarrateScriptRequest) -> str:
        is_ocr = (req.mode or "").strip().lower() == "verbatim-ocr"
        prompt_text = build_narration_prompt(req)
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]

        if (is_ocr or req.includeImages) and req.imageDataUrl:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": req.imageDataUrl,
                        "detail": "high" if is_ocr else "auto",
                    },
                }
            )

        completion = await self.client.chat.completions.create(
            model=self.settings.openai_vision_model,
            temperature=0.0 if is_ocr else 0.3,
            messages=[{"role": "user", "content": content}],  # type: ignore[arg-type]
        )
        raw = (completion.choices[0].message.content or "").strip()
        if is_ocr:
            return "" if raw in {'""', "''"} else raw
        if not raw:
            raise RuntimeError("OpenAI Vision returned an empty narration script.")
        return raw

    async def synthesize_speech(
        self,
        text: str,
        voice_name: str,
        speed: float = 1.0,
    ) -> tuple[bytes, str]:
        """Generate MP3 bytes using Chat Completions Audio (or legacy /audio/speech)."""
        model = self.settings.openai_audio_model or "gpt-audio-mini"
        voice = voice_name if voice_name in OPENAI_VOICE_NAMES else "coral"

        if model in LEGACY_SPEECH_MODELS:
            kwargs: dict[str, Any] = {
                "model": model,
                "voice": voice,
                "input": text,
                "response_format": "mp3",
                "speed": max(0.5, min(2.0, float(speed))),
            }
            if model == "gpt-4o-mini-tts":
                kwargs["instructions"] = "Speak in a clear, natural, engaging presenter tone."
            audio_res = await self.client.audio.speech.create(**kwargs)
            return audio_res.read(), "audio/mpeg"

        completion = await self.client.chat.completions.create(
            model=model,
            modalities=["text", "audio"],
            audio={"voice": voice, "format": "mp3"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a professional voice narrator. Read the user's exact text aloud "
                        "verbatim, word for word, in a clear, natural presenter tone. "
                        "Do not reply conversationally, do not summarize, and do not add or omit words."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Read this narration verbatim:\n\n{text}",
                },
            ],
        )
        audio_obj = getattr(completion.choices[0].message, "audio", None)
        b64_data = getattr(audio_obj, "data", None) if audio_obj else None
        if not b64_data:
            raise RuntimeError("OpenAI Audio response did not include audio bytes.")
        return base64.b64decode(b64_data), "audio/mpeg"


@lru_cache(maxsize=1)
def get_openai_service() -> OpenAIService:
    return OpenAIService(get_settings())
