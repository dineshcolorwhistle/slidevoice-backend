"""SHA-256 content cache for narration scripts and synthesized TTS audio."""

from __future__ import annotations

import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.config import Settings, get_settings
from app.services.supabase_client import SupabaseService, get_supabase_service

logger = logging.getLogger(__name__)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_script_cache_key(payload: dict[str, Any], vision_model: str) -> str:
    """Create a deterministic SHA-256 key from slide/webpage content and options."""
    image_hash = sha256_text(payload.get("imageDataUrl") or "") if payload.get("includeImages") else ""
    canonical = {
        "v": 1,
        "model": vision_model,
        "mode": payload.get("mode") or "",
        "pageType": payload.get("pageType"),
        "title": payload.get("title"),
        "slideId": payload.get("slideId"),
        "slideIndex": payload.get("slideIndex"),
        "slideText": payload.get("slideText") or "",
        "speakerNotes": payload.get("speakerNotes") if payload.get("includeNotes") else "",
        "heading": payload.get("heading") or "",
        "text": payload.get("text") or "",
        "imageHints": payload.get("imageHints") if payload.get("includeImages") else [],
        "includeImages": bool(payload.get("includeImages")),
        "includeNotes": bool(payload.get("includeNotes")),
        "style": payload.get("style") or "",
        "imageSha256": image_hash,
    }
    return sha256_text(json.dumps(canonical, sort_keys=True, ensure_ascii=False))


def build_audio_cache_key(
    text: str,
    voice_id: str,
    model: str,
    provider: str,
    speed: float = 1.0,
) -> str:
    """Create a deterministic SHA-256 key for synthesized speech audio."""
    canonical = {
        "v": 1,
        "text": text.strip(),
        "voiceId": voice_id,
        "model": model,
        "provider": provider,
        "speed": round(float(speed), 2),
    }
    return sha256_text(json.dumps(canonical, sort_keys=True, ensure_ascii=False))


class CacheService:
    """Stores and retrieves cached scripts and audio across local disk or Supabase."""

    def __init__(self, settings: Settings, sb: SupabaseService | None = None) -> None:
        self.settings = settings
        self.sb = sb
        self.use_supabase = settings.effective_storage_backend == "supabase" and sb is not None
        self.cache_dir: Path = settings.data_path / "cache"
        self.scripts_dir = self.cache_dir / "scripts"
        self.audio_dir = self.cache_dir / "audio"
        if not self.use_supabase:
            self.scripts_dir.mkdir(parents=True, exist_ok=True)
            self.audio_dir.mkdir(parents=True, exist_ok=True)

    def get_script(self, cache_key: str) -> str | None:
        if not self.settings.enable_cache:
            return None

        if self.use_supabase and self.sb is not None:
            try:
                res = (
                    self.sb.client.table("narration_cache")
                    .select("script_text")
                    .eq("cache_key", cache_key)
                    .eq("kind", "script")
                    .limit(1)
                    .execute()
                )
                rows = res.data or []
                if rows and rows[0].get("script_text"):
                    return str(rows[0]["script_text"])
            except Exception as exc:
                logger.warning("Supabase script cache lookup failed: %s", exc)
            return None

        path = self.scripts_dir / f"{cache_key}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data.get("script")
        except Exception:
            return None

    def set_script(self, cache_key: str, script: str, provider: str) -> None:
        if not self.settings.enable_cache or not script:
            return

        if self.use_supabase and self.sb is not None:
            try:
                self.sb.client.table("narration_cache").upsert(
                    {
                        "cache_key": cache_key,
                        "kind": "script",
                        "script_text": script,
                        "provider": provider,
                    }
                ).execute()
            except Exception as exc:
                logger.warning("Supabase script cache write failed: %s", exc)
            return

        path = self.scripts_dir / f"{cache_key}.json"
        path.write_text(
            json.dumps({"script": script, "provider": provider}, ensure_ascii=False),
            encoding="utf-8",
        )

    def get_audio(self, cache_key: str) -> tuple[bytes, str] | None:
        if not (self.settings.enable_cache and self.settings.cache_audio_responses):
            return None

        if self.use_supabase and self.sb is not None:
            try:
                res = (
                    self.sb.client.table("narration_cache")
                    .select("storage_path,mime_type")
                    .eq("cache_key", cache_key)
                    .eq("kind", "audio")
                    .limit(1)
                    .execute()
                )
                rows = res.data or []
                if not rows or not rows[0].get("storage_path"):
                    return None
                audio_bytes = self.sb.client.storage.from_(
                    self.settings.supabase_audio_cache_bucket
                ).download(rows[0]["storage_path"])
                return audio_bytes, str(rows[0].get("mime_type") or "audio/mpeg")
            except Exception as exc:
                logger.warning("Supabase audio cache lookup failed: %s", exc)
            return None

        bin_path = self.audio_dir / f"{cache_key}.bin"
        meta_path = self.audio_dir / f"{cache_key}.json"
        if not (bin_path.exists() and meta_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return bin_path.read_bytes(), str(meta.get("mime_type") or "audio/mpeg")
        except Exception:
            return None

    def set_audio(
        self,
        cache_key: str,
        audio_bytes: bytes,
        mime_type: str,
        provider: str,
    ) -> None:
        if not (self.settings.enable_cache and self.settings.cache_audio_responses and audio_bytes):
            return

        if self.use_supabase and self.sb is not None:
            ext = "wav" if "wav" in mime_type else "mp3"
            storage_path = f"{cache_key}.{ext}"
            try:
                self.sb.client.storage.from_(
                    self.settings.supabase_audio_cache_bucket
                ).upload(
                    path=storage_path,
                    file=audio_bytes,
                    file_options={"content-type": mime_type, "upsert": "true"},
                )
                self.sb.client.table("narration_cache").upsert(
                    {
                        "cache_key": cache_key,
                        "kind": "audio",
                        "storage_path": storage_path,
                        "mime_type": mime_type,
                        "provider": provider,
                    }
                ).execute()
            except Exception as exc:
                logger.warning("Supabase audio cache write failed: %s", exc)
            return

        bin_path = self.audio_dir / f"{cache_key}.bin"
        meta_path = self.audio_dir / f"{cache_key}.json"
        suffix = uuid4().hex[:8]
        tmp_bin = self.audio_dir / f"{cache_key}.{suffix}.bin.tmp"
        tmp_meta = self.audio_dir / f"{cache_key}.{suffix}.json.tmp"
        tmp_bin.write_bytes(audio_bytes)
        tmp_bin.replace(bin_path)
        tmp_meta.write_text(
            json.dumps({"mime_type": mime_type, "provider": provider}),
            encoding="utf-8",
        )
        tmp_meta.replace(meta_path)


@lru_cache(maxsize=1)
def get_cache_service() -> CacheService:
    settings = get_settings()
    sb = get_supabase_service() if settings.effective_storage_backend == "supabase" else None
    return CacheService(settings, sb)
