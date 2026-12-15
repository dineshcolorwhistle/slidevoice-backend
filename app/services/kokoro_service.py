"""Optional zero-cost CPU TTS adapter using Kokoro-82M (kokoro-onnx)."""

from __future__ import annotations

import asyncio
import io
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.models.schemas import VoiceItem

logger = logging.getLogger(__name__)

KOKORO_PRESET_VOICES: list[VoiceItem] = [
    VoiceItem(id="kokoro:af_heart", name="Heart (Free CPU)", desc="Warm US Female (Kokoro)", isCloned=False, provider="kokoro"),
    VoiceItem(id="kokoro:af_bella", name="Bella (Free CPU)", desc="Expressive US Female (Kokoro)", isCloned=False, provider="kokoro"),
    VoiceItem(id="kokoro:am_adam", name="Adam (Free CPU)", desc="Clear US Male (Kokoro)", isCloned=False, provider="kokoro"),
    VoiceItem(id="kokoro:am_michael", name="Michael (Free CPU)", desc="Steady US Male (Kokoro)", isCloned=False, provider="kokoro"),
    VoiceItem(id="kokoro:bf_emma", name="Emma (Free CPU)", desc="British Female (Kokoro)", isCloned=False, provider="kokoro"),
    VoiceItem(id="kokoro:bm_george", name="George (Free CPU)", desc="British Male (Kokoro)", isCloned=False, provider="kokoro"),
]


class KokoroService:
    """Lazy-loading wrapper around kokoro_onnx for optional $0 CPU voices."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._engine: Any = None

    def is_available(self) -> bool:
        if not self.settings.enable_kokoro:
            return False
        model_exists = Path(self.settings.kokoro_model_path).exists()
        voices_exists = Path(self.settings.kokoro_voices_path).exists()
        if not (model_exists and voices_exists):
            return False
        try:
            import kokoro_onnx  # noqa: F401
            import soundfile  # noqa: F401
            return True
        except ImportError:
            return False

    def _get_engine(self) -> Any:
        if self._engine is None:
            if not self.settings.enable_kokoro:
                raise RuntimeError("Kokoro CPU TTS is disabled (ENABLE_KOKORO=false).")
            try:
                from kokoro_onnx import Kokoro
            except ImportError as exc:
                raise RuntimeError(
                    "Kokoro dependencies not installed. Run: pip install -r requirements-kokoro.txt"
                ) from exc

            model_path = Path(self.settings.kokoro_model_path)
            voices_path = Path(self.settings.kokoro_voices_path)
            if not (model_path.exists() and voices_path.exists()):
                raise RuntimeError(
                    f"Kokoro model files not found at {model_path} and {voices_path}."
                )
            self._engine = Kokoro(str(model_path), str(voices_path))
        return self._engine

    def _synthesize_sync(self, text: str, voice_name: str, speed: float) -> tuple[bytes, str]:
        import soundfile as sf

        engine = self._get_engine()
        samples, sample_rate = engine.create(
            text,
            voice=voice_name,
            speed=max(0.5, min(2.0, float(speed))),
            lang="en-us",
        )
        buf = io.BytesIO()
        sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue(), "audio/wav"

    async def synthesize_speech(
        self,
        text: str,
        voice_id: str,
        speed: float = 1.0,
    ) -> tuple[bytes, str]:
        voice_name = voice_id.split(":", 1)[1] if ":" in voice_id else voice_id
        return await asyncio.to_thread(self._synthesize_sync, text, voice_name, speed)


@lru_cache(maxsize=1)
def get_kokoro_service() -> KokoroService:
    return KokoroService(get_settings())
