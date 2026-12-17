"""Health check and authenticated user quota status endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
from app.deps import get_current_user
from app.models.schemas import AuthenticatedUser, UserStatusResponse
from app.services.kokoro_service import KokoroService, get_kokoro_service
from app.services.storage_service import StorageBackend, get_storage_backend

router = APIRouter(tags=["health"])


@router.get("/health")
@router.get("/api/health")
async def health_check(
    settings: Settings = Depends(get_settings),
    kokoro: KokoroService = Depends(get_kokoro_service),
) -> dict[str, object]:
    """Lightweight readiness/liveness endpoint for Docker, Nginx, and extension checks."""
    return {
        "ok": True,
        "service": settings.app_name,
        "env": settings.app_env,
        "storageBackend": settings.effective_storage_backend,
        "authRequired": settings.auth_required,
        "openaiConfigured": settings.openai_configured,
        "kokoroAvailable": kokoro.is_available(),
        "cloningProvider": settings.cloning_provider,
        "cloningConfigured": settings.cloning_configured,
    }


@router.get("/api/me", response_model=UserStatusResponse)
async def get_my_status(
    user: AuthenticatedUser = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    storage: StorageBackend = Depends(get_storage_backend),
) -> UserStatusResponse:
    """Return current user profile, plan, and remaining monthly credits."""
    credits = storage.get_credit_status(user.id, user.email)
    return UserStatusResponse(
        userId=user.id,
        email=user.email,
        plan=str(credits["plan"]),
        creditsUsed=int(credits["credits_used"]),
        creditsLimit=int(credits["credits_limit"]),
        creditsRemaining=int(credits["credits_remaining"]),
        authRequired=settings.auth_required,
        storageBackend=settings.effective_storage_backend,
        cloningProvider=settings.cloning_provider,
        cloningConfigured=settings.cloning_configured,
    )
