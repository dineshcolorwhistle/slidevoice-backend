"""FastAPI application entry point for SlideVoice Backend."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.routers import health, narrate, tts, voices


def create_app() -> FastAPI:
    """Application factory configured from environment settings."""
    settings = get_settings()

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    logger = logging.getLogger(__name__)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if settings.effective_storage_backend == "local":
            settings.data_path.mkdir(parents=True, exist_ok=True)
        elif not settings.auth_required:
            logger.warning(
                "STORAGE_BACKEND=supabase with AUTH_REQUIRED=false: anonymous POC user ID "
                "requires AUTH_REQUIRED=true (a valid auth.users JWT) for Supabase DB/Storage writes."
            )
        yield

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="Backend gateway for SlideVoice Chrome Extension (Vision, TTS, Voice Cloning, Supabase).",
        lifespan=lifespan,
    )

    cors_regex = r"^chrome-extension://[a-z]{32}$" if settings.cors_allow_chrome_extensions else None
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_origin_regex=cors_regex,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Cache", "X-Speed-Applied"],
    )

    app.include_router(health.router)
    app.include_router(voices.router)
    app.include_router(narrate.router)
    app.include_router(tts.router)

    return app


app = create_app()

if __name__ == "__main__":
    cfg = get_settings()
    uvicorn.run(
        "app.main:app",
        host=cfg.host,
        port=cfg.port,
        reload=cfg.app_env == "development",
    )
