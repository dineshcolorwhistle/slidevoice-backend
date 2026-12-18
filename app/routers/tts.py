"""Text-to-Speech synthesis router (OpenAI Audio, Kokoro CPU, and cloned voices)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Response, status

from app.config import Settings, get_settings
from app.deps import consume_credits_or_402, get_current_user
from app.models.schemas import AuthenticatedUser, SpeakRequest
from app.services.cache_service import CacheService, build_audio_cache_key, get_cache_service
from app.services.cloning_service import CloningError, CloningService, get_cloning_service
from app.services.kokoro_service import KokoroService, get_kokoro_service
from app.services.openai_service import (
    LEGACY_SPEECH_MODELS,
    OpenAIService,
    get_openai_service,
    resolve_openai_voice_name,
)
from app.services.storage_service import StorageBackend, get_storage_backend

router = APIRouter(prefix="/api/tts", tags=["tts"])
logger = logging.getLogger(__name__)


@router.post("/speak")
async def speak_text(
    payload: SpeakRequest,
    user: AuthenticatedUser = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    storage: StorageBackend = Depends(get_storage_backend),
    cache: CacheService = Depends(get_cache_service),
    openai_svc: OpenAIService = Depends(get_openai_service),
    kokoro: KokoroService = Depends(get_kokoro_service),
    cloning: CloningService = Depends(get_cloning_service),
) -> Response:
    """Synthesize spoken audio bytes for a preset or user-cloned voice."""
    text = payload.text.strip()
    if not text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text must not be empty.",
        )

    voice_id = payload.voiceId.strip()
    openai_voice = resolve_openai_voice_name(voice_id)

    # 1. Kokoro free CPU voice
    if voice_id.startswith("kokoro:"):
        cache_key = build_audio_cache_key(
            text,
            voice_id,
            "kokoro-82m",
            "kokoro",
            speed=payload.speed,
        )
        cached = cache.get_audio(cache_key)
        if cached:
            audio_bytes, mime_type = cached
            storage.log_usage(
                user_id=user.id,
                action="tts_speak",
                provider="kokoro",
                units=len(text),
                cached=True,
            )
            return Response(
                content=audio_bytes,
                media_type=mime_type,
                headers={"X-Cache": "HIT", "X-Speed-Applied": "true"},
            )

        try:
            audio_bytes, mime_type = await kokoro.synthesize_speech(
                text=text,
                voice_id=voice_id,
                speed=payload.speed,
            )
        except Exception as exc:
            logger.exception("Kokoro TTS error for voice=%s", voice_id)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Kokoro TTS error: {exc}",
            ) from exc

        cache.set_audio(cache_key, audio_bytes, mime_type, provider="kokoro")
        storage.log_usage(
            user_id=user.id,
            action="tts_speak",
            provider="kokoro",
            units=len(text),
            cached=False,
        )
        return Response(
            content=audio_bytes,
            media_type=mime_type,
            headers={"X-Cache": "MISS", "X-Speed-Applied": "true"},
        )

    # 2. OpenAI preset voice
    if openai_voice is not None:
        if not settings.openai_configured:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OPENAI_API_KEY is not configured on the backend.",
            )

        openai_model = settings.openai_audio_model or "gpt-audio-mini"
        speed_applied = "true" if openai_model in LEGACY_SPEECH_MODELS else "false"
        cache_key = build_audio_cache_key(
            text,
            f"openai:{openai_voice}",
            openai_model,
            "openai",
            speed=payload.speed if speed_applied == "true" else 1.0,
        )
        cached = cache.get_audio(cache_key)
        if cached:
            audio_bytes, mime_type = cached
            storage.log_usage(
                user_id=user.id,
                action="tts_speak",
                provider="openai",
                units=len(text),
                cached=True,
            )
            return Response(
                content=audio_bytes,
                media_type=mime_type,
                headers={"X-Cache": "HIT", "X-Speed-Applied": speed_applied},
            )

        consume_credits_or_402(storage=storage, user=user, cost=1)

        try:
            audio_bytes, mime_type = await openai_svc.synthesize_speech(
                text=text,
                voice_name=openai_voice,
                speed=payload.speed,
            )
        except Exception as exc:
            logger.exception("OpenAI TTS failed for voice=%s", openai_voice)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"OpenAI audio synthesis failed: {exc}",
            ) from exc

        cache.set_audio(cache_key, audio_bytes, mime_type, provider="openai")
        storage.log_usage(
            user_id=user.id,
            action="tts_speak",
            provider="openai",
            units=len(text),
            cached=False,
        )
        return Response(
            content=audio_bytes,
            media_type=mime_type,
            headers={"X-Cache": "MISS", "X-Speed-Applied": speed_applied},
        )

    # 3. User-cloned voice profile
    voice_record = storage.get_voice(user.id, voice_id)
    if not voice_record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice '{voice_id}' was not found for this account.",
        )

    provider_name = str(voice_record.get("provider") or settings.cloning_provider)
    cloned_speed_applied = "true" if provider_name == "fish_audio" else "false"
    cache_model = provider_name
    if provider_name == "fish_audio":
        cache_model = (
            f"{provider_name}:{settings.fish_audio_model}:"
            f"{round(settings.fish_audio_temperature, 2)}:{round(settings.fish_audio_top_p, 2)}:"
            f"{int(settings.fish_audio_normalize)}"
        )
    cache_key = build_audio_cache_key(
        text,
        str(voice_record["id"]),
        cache_model,
        "cloned",
        speed=payload.speed if cloned_speed_applied == "true" else 1.0,
    )
    cached = cache.get_audio(cache_key)
    if cached:
        audio_bytes, mime_type = cached
        storage.log_usage(
            user_id=user.id,
            action="tts_speak",
            provider=provider_name,
            units=len(text),
            cached=True,
        )
        return Response(
            content=audio_bytes,
            media_type=mime_type,
            headers={"X-Cache": "HIT", "X-Speed-Applied": cloned_speed_applied},
        )

    consume_credits_or_402(storage=storage, user=user, cost=2)

    ref_bytes: bytes | None = None
    storage_path = voice_record.get("storage_path")
    if storage_path:
        ref_bytes = storage.get_voice_audio_bytes(str(storage_path))

    try:
        audio_bytes, mime_type = await cloning.synthesize_speech(
            text=text,
            voice_record=voice_record,
            reference_audio_bytes=ref_bytes,
            speed=payload.speed,
        )
    except CloningError as exc:
        logger.warning("Cloned TTS failed (%s, voice=%s): %s", exc.status_code, voice_id, exc)
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    cache.set_audio(cache_key, audio_bytes, mime_type, provider=provider_name)
    storage.log_usage(
        user_id=user.id,
        action="tts_speak",
        provider=provider_name,
        units=len(text),
        cached=False,
    )
    return Response(
        content=audio_bytes,
        media_type=mime_type,
        headers={"X-Cache": "MISS", "X-Speed-Applied": cloned_speed_applied},
    )
