"""Request and response schemas matching the Chrome Extension contract."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class AuthenticatedUser(BaseModel):
    """Caller identity extracted from Supabase JWT or local POC fallback."""

    id: str
    email: str = ""
    plan: str = "free"
    is_anonymous_poc: bool = False


class VoiceItem(BaseModel):
    """Voice option returned by GET /api/voices."""

    id: str
    name: str
    desc: str = ""
    isCloned: bool = False
    provider: str | None = None


class VoicesResponse(BaseModel):
    """Response wrapper for GET /api/voices."""

    voices: list[VoiceItem]


class ImageHint(BaseModel):
    """Webpage image metadata sent by page-bridge.js."""

    alt: str = ""
    caption: str = ""
    src: str = ""
    anchorIndex: int | None = None


class NarrateScriptRequest(BaseModel):
    """Payload sent by extension to POST /api/narrate/script."""

    pageType: Literal["google-slides", "webpage"] = "webpage"
    title: str = Field(default="Untitled", max_length=500)
    url: str = Field(default="", max_length=2000)
    mode: str | None = None

    # Google Slides fields
    slideId: str | None = Field(default=None, max_length=200)
    slideIndex: int | None = Field(default=1, ge=1)
    totalSlides: int | None = Field(default=None, ge=1)
    slideText: str = Field(default="", max_length=20000)
    speakerNotes: str = Field(default="", max_length=20000)
    stageRect: dict[str, Any] | None = None

    # Webpage fields
    heading: str = Field(default="", max_length=500)
    sectionIndex: int | None = Field(default=1, ge=1)
    totalSections: int | None = Field(default=None, ge=1)
    text: str = Field(default="", max_length=20000)
    imageHints: list[ImageHint] = Field(default_factory=list)

    # Common options
    imageDataUrl: str | None = None
    includeImages: bool = True
    includeNotes: bool = False
    style: str = Field(
        default="Clear, natural, engaging presenter tone",
        max_length=300,
    )


class NarrateScriptResponse(BaseModel):
    """Response returned by POST /api/narrate/script."""

    script: str
    cached: bool = False
    provider: str = "openai"


class SpeakRequest(BaseModel):
    """Payload sent by extension to POST /api/tts/speak."""

    text: str = Field(..., min_length=1, max_length=5000)
    voiceId: str = Field(default="openai:coral", min_length=1, max_length=200)
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


class CloneVoiceResponse(BaseModel):
    """Response returned by POST /api/voices/clone."""

    voiceId: str
    provider: str
    name: str
    durationSec: float | None = None


class DeleteVoiceResponse(BaseModel):
    """Response returned by DELETE /api/voices/{voiceId}."""

    ok: bool = True
    voiceId: str


class UserStatusResponse(BaseModel):
    """Current authenticated user profile and credit status."""

    userId: str
    email: str
    plan: str
    creditsUsed: int
    creditsLimit: int
    creditsRemaining: int
    authRequired: bool
    storageBackend: str
    cloningProvider: str
    cloningConfigured: bool = False
