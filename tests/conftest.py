"""Pytest fixtures for isolated SlideVoice API contract tests."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.deps import rate_limiter
from app.main import create_app
from app.services.cache_service import CacheService, get_cache_service
from app.services.cloning_service import CloningService, get_cloning_service
from app.services.kokoro_service import KokoroService, get_kokoro_service
from app.services.openai_service import OpenAIService, get_openai_service
from app.services.storage_service import LocalStorageBackend, get_storage_backend


def make_wav_bytes(duration_sec: float = 4.0, sample_rate: int = 24000) -> bytes:
    """Generate silent PCM 16-bit mono WAV bytes for upload validation tests."""
    num_frames = int(duration_sec * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_frames)
    return buf.getvalue()


def build_test_app(tmp_path: Path, **setting_overrides: object):
    """Create an isolated FastAPI app wired to temporary local storage and cache."""
    rate_limiter.reset()
    defaults: dict[str, object] = {
        "app_env": "development",
        "auth_required": False,
        "storage_backend": "local",
        "local_data_dir": str(tmp_path),
        "openai_api_key": "",
        "allow_local_text_fallback": True,
        "cloning_provider": "local_only",
        "rate_limit_rpm": 120,
        "default_monthly_credits": 500,
    }
    defaults.update(setting_overrides)
    settings = Settings(**defaults)  # type: ignore[arg-type]

    storage = LocalStorageBackend(settings)
    cache = CacheService(settings, sb=None)
    openai_svc = OpenAIService(settings)
    kokoro_svc = KokoroService(settings)
    cloning_svc = CloningService(settings)

    get_settings.cache_clear()
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_storage_backend] = lambda: storage
    app.dependency_overrides[get_cache_service] = lambda: cache
    app.dependency_overrides[get_openai_service] = lambda: openai_svc
    app.dependency_overrides[get_kokoro_service] = lambda: kokoro_svc
    app.dependency_overrides[get_cloning_service] = lambda: cloning_svc
    return app, settings, storage, cache, openai_svc, cloning_svc


@pytest.fixture()
def client_env(tmp_path: Path):
    app, settings, storage, cache, openai_svc, cloning_svc = build_test_app(tmp_path)
    with TestClient(app) as client:
        yield {
            "client": client,
            "app": app,
            "settings": settings,
            "storage": storage,
            "cache": cache,
            "openai_svc": openai_svc,
            "cloning_svc": cloning_svc,
        }
