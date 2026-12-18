"""Voice catalog, custom voice cloning enrollment, and voice deletion routes."""

from __future__ import annotations

from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.config import Settings, get_settings
from app.deps import consume_credits_or_402, get_current_user
from app.models.schemas import (
    AuthenticatedUser,
    CloneVoiceResponse,
    DeleteVoiceResponse,
    VoiceItem,
    VoicesResponse,
)
from app.services.cloning_service import (
    CloningError,
    CloningService,
    get_cloning_service,
    inspect_wav_duration,
)
from app.services.kokoro_service import KOKORO_PRESET_VOICES, KokoroService, get_kokoro_service
from app.services.openai_service import OPENAI_PRESET_VOICES
from app.services.storage_service import StorageBackend, get_storage_backend

router = APIRouter(prefix="/api/voices", tags=["voices"])

MIN_VOICE_SECONDS = 3.0
MAX_VOICE_SECONDS = 120.0


def _parse_bool_form(raw: str) -> bool:
    return str(raw or "").strip().lower() in {"1", "true", "yes", "on"}


@router.get("", response_model=VoicesResponse)
async def list_voices(
    user: AuthenticatedUser = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    storage: StorageBackend = Depends(get_storage_backend),
    kokoro: KokoroService = Depends(get_kokoro_service),
) -> VoicesResponse:
    """List available preset voices (OpenAI / Kokoro) plus user's cloned voices."""
    voices: list[VoiceItem] = []

    if settings.openai_configured or not kokoro.is_available():
        voices.extend(OPENAI_PRESET_VOICES)

    if kokoro.is_available():
        voices.extend(KOKORO_PRESET_VOICES)

    cloned_rows = storage.list_voices(user.id)
    for row in cloned_rows:
        duration = row.get("duration_sec")
        dur_label = f"{float(duration):.1f}s • " if duration else ""
        voices.append(
            VoiceItem(
                id=str(row["id"]),
                name=str(row["name"]),
                desc=f"{dur_label}Cloned ({row.get('provider') or 'custom'})",
                isCloned=True,
                provider=str(row.get("provider") or "custom"),
            )
        )

    return VoicesResponse(voices=voices)


@router.post("/clone", response_model=CloneVoiceResponse)
async def clone_voice(
    name: str = Form(..., min_length=1, max_length=80),
    consentConfirmed: str = Form(...),
    consentText: str = Form(..., min_length=5, max_length=2000),
    sampleText: str = Form("", max_length=5000),
    referenceText: str = Form("", max_length=5000),
    audio: UploadFile = File(...),
    user: AuthenticatedUser = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    storage: StorageBackend = Depends(get_storage_backend),
    cloning: CloningService = Depends(get_cloning_service),
) -> CloneVoiceResponse:
    """Upload a 24kHz WAV sample with explicit consent and register a custom voice."""
    if not _parse_bool_form(consentConfirmed):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Explicit voice cloning consent confirmation is required.",
        )

    clean_name = name.strip()
    if not clean_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Voice name must not be blank.",
        )

    existing = storage.list_voices(user.id)
    if len(existing) >= settings.max_cloned_voices_per_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Maximum cloned voice limit ({settings.max_cloned_voices_per_user}) reached. "
                "Delete an unused voice profile before creating a new one."
            ),
        )

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )
    if len(audio_bytes) > settings.max_voice_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Voice sample exceeds maximum upload size (15 MB).",
        )

    duration_sec = inspect_wav_duration(audio_bytes)
    if duration_sec is not None:
        if duration_sec < MIN_VOICE_SECONDS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Voice sample is too short ({duration_sec:.1f}s). Provide at least {MIN_VOICE_SECONDS:.0f}s.",
            )
        if duration_sec > MAX_VOICE_SECONDS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Voice sample is too long ({duration_sec:.1f}s). Keep under {MAX_VOICE_SECONDS:.0f}s.",
            )

    consume_credits_or_402(storage=storage, user=user, cost=5)

    local_voice_id = f"vc_{uuid4().hex[:16]}"
    filename = audio.filename or f"{local_voice_id}.wav"

    try:
        remote_voice_id, provider_used = await cloning.register_voice(
            local_voice_id=local_voice_id,
            name=clean_name,
            consent_confirmed=True,
            consent_text=consentText.strip(),
            audio_bytes=audio_bytes,
            filename=filename,
            reference_text=(sampleText or referenceText).strip(),
        )
    except CloningError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    storage.create_voice(
        user_id=user.id,
        voice_id=local_voice_id,
        name=clean_name,
        provider=provider_used,
        remote_voice_id=remote_voice_id,
        wav_bytes=audio_bytes,
        duration_sec=duration_sec,
        consent_confirmed=True,
        consent_text=consentText.strip(),
    )

    storage.log_usage(
        user_id=user.id,
        action="voice_clone",
        provider=provider_used,
        units=int(round(duration_sec or 0)),
        cached=False,
    )

    return CloneVoiceResponse(
        voiceId=local_voice_id,
        provider=provider_used,
        name=clean_name,
        durationSec=duration_sec,
    )


@router.delete("/{voice_id}", response_model=DeleteVoiceResponse)
async def delete_voice(
    voice_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
    storage: StorageBackend = Depends(get_storage_backend),
    cloning: CloningService = Depends(get_cloning_service),
) -> DeleteVoiceResponse:
    """Delete a user's cloned voice profile from storage, DB, and remote cloning provider."""
    removed = storage.delete_voice(user.id, voice_id)
    if not removed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Voice profile not found.",
        )

    await cloning.delete_remote_voice(removed)
    storage.log_usage(
        user_id=user.id,
        action="voice_delete",
        provider=str(removed.get("provider") or "unknown"),
        units=1,
        cached=False,
    )
    return DeleteVoiceResponse(ok=True, voiceId=str(removed["id"]))
