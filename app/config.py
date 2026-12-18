"""Application configuration loaded from environment variables / .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for SlideVoice API server."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App & Server
    app_name: str = "SlideVoice API"
    app_env: Literal["development", "staging", "production"] = "development"
    host: str = "0.0.0.0"
    port: int = 8787
    log_level: str = "INFO"

    # CORS
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    cors_allow_chrome_extensions: bool = True

    # Auth, Rate Limiting & Quotas
    auth_required: bool = False
    rate_limit_rpm: int = 60
    default_monthly_credits: int = 500
    max_cloned_voices_per_user: int = 10

    # Storage & Caching
    storage_backend: Literal["auto", "local", "supabase"] = "auto"
    local_data_dir: str = "./data"
    enable_cache: bool = True
    cache_audio_responses: bool = True

    # OpenAI
    openai_api_key: str = ""
    openai_vision_model: str = "gpt-4o-mini"
    openai_audio_model: str = "gpt-audio-mini"
    allow_local_text_fallback: bool = True

    # Kokoro-82M CPU TTS (optional)
    enable_kokoro: bool = False
    kokoro_model_path: str = "./data/models/kokoro-v1.0.onnx"
    kokoro_voices_path: str = "./data/models/voices-v1.0.bin"

    # Voice Cloning
    cloning_provider: Literal[
        "local_only",
        "colab_qwen3",
        "fish_audio",
        "fal_ai",
        "cartesia",
        "elevenlabs",
    ] = "local_only"
    cloning_server_url: str = ""
    cloning_server_api_key: str = ""

    fish_audio_api_key: str = ""
    fish_audio_model: str = "s2-pro"
    fish_audio_enhance_audio_quality: bool = True
    fish_audio_temperature: float = 0.5
    fish_audio_top_p: float = 0.7
    fish_audio_normalize: bool = True

    fal_key: str = ""
    fal_clone_model: str = "fal-ai/qwen-3-tts/clone-voice"
    fal_tts_model: str = "fal-ai/qwen-3-tts/text-to-speech/1.7b"

    cartesia_api_key: str = ""
    cartesia_api_version: str = "2025-04-16"
    cartesia_model: str = "sonic-2"

    elevenlabs_api_key: str = ""
    elevenlabs_model_id: str = "eleven_flash_v2_5"

    # Supabase
    supabase_url: str = ""
    supabase_anon_key: str = ""
    supabase_service_role_key: str = ""
    supabase_jwt_secret: str = ""
    supabase_voice_bucket: str = "voice-samples"
    supabase_audio_cache_bucket: str = "audio-cache"

    # Validation limits
    max_image_data_url_bytes: int = 8 * 1024 * 1024
    max_voice_upload_bytes: int = 15 * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def supabase_configured(self) -> bool:
        return bool(self.supabase_url.strip() and self.supabase_service_role_key.strip())

    @property
    def effective_storage_backend(self) -> Literal["local", "supabase"]:
        if self.storage_backend == "supabase":
            if not self.supabase_configured:
                raise RuntimeError(
                    "STORAGE_BACKEND=supabase requires SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY."
                )
            return "supabase"
        if self.storage_backend == "local":
            return "local"
        return "supabase" if self.supabase_configured else "local"

    @property
    def openai_configured(self) -> bool:
        return bool(self.openai_api_key.strip())

    @property
    def cloning_configured(self) -> bool:
        provider = self.cloning_provider
        if provider == "local_only":
            return True
        if provider == "colab_qwen3":
            return bool(self.cloning_server_url.strip())
        if provider == "fish_audio":
            return bool(self.fish_audio_api_key.strip())
        if provider == "fal_ai":
            return bool(self.fal_key.strip())
        if provider == "cartesia":
            return bool(self.cartesia_api_key.strip())
        if provider == "elevenlabs":
            return bool(self.elevenlabs_api_key.strip())
        return False

    @property
    def data_path(self) -> Path:
        return Path(self.local_data_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
