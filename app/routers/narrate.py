"""Vision-to-script narration endpoint with SHA-256 caching."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.config import Settings, get_settings
from app.deps import consume_credits_or_402, get_current_user
from app.models.schemas import (
    AuthenticatedUser,
    NarrateScriptRequest,
    NarrateScriptResponse,
)
from app.services.cache_service import CacheService, build_script_cache_key, get_cache_service
from app.services.openai_service import OpenAIService, get_openai_service
from app.services.prompts import build_fallback_text_script
from app.services.storage_service import StorageBackend, get_storage_backend

router = APIRouter(prefix="/api/narrate", tags=["narrate"])
logger = logging.getLogger(__name__)


@router.post("/script", response_model=NarrateScriptResponse)
async def generate_narration_script(
    payload: NarrateScriptRequest,
    user: AuthenticatedUser = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    storage: StorageBackend = Depends(get_storage_backend),
    cache: CacheService = Depends(get_cache_service),
    openai_svc: OpenAIService = Depends(get_openai_service),
) -> NarrateScriptResponse:
    """Convert slide/webpage DOM text + optional screenshot into clean spoken narration."""
    if payload.imageDataUrl:
        if len(payload.imageDataUrl.encode("utf-8")) > settings.max_image_data_url_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="Screenshot payload is too large.",
            )
        if not payload.imageDataUrl.startswith("data:image/"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="imageDataUrl must be a valid data:image/* data URL.",
            )

    cache_key = build_script_cache_key(payload.model_dump(), settings.openai_vision_model)
    cached_script = cache.get_script(cache_key)
    if cached_script:
        storage.log_usage(
            user_id=user.id,
            action="narrate_script",
            provider="cache",
            units=len(cached_script),
            cached=True,
        )
        return NarrateScriptResponse(script=cached_script, cached=True, provider="cache")

    if not settings.openai_configured:
        if settings.allow_local_text_fallback:
            fallback = build_fallback_text_script(payload)
            return NarrateScriptResponse(script=fallback, cached=False, provider="fallback")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OPENAI_API_KEY is not configured on the backend.",
        )

    consume_credits_or_402(storage=storage, user=user, cost=1)

    try:
        script = await openai_svc.generate_narration_script(payload)
    except Exception as exc:
        logger.exception("Vision narration generation failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Vision narration generation failed: {exc}",
        ) from exc

    cache.set_script(cache_key, script, provider="openai")
    storage.log_usage(
        user_id=user.id,
        action="narrate_script",
        provider="openai",
        units=len(script),
        cached=False,
    )
    return NarrateScriptResponse(script=script, cached=False, provider="openai")
