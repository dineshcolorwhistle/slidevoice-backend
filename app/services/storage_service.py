"""Unified persistence layer supporting Supabase (production) and local disk (POC)."""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from app.config import Settings, get_settings
from app.services.supabase_client import SupabaseService, get_supabase_service

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class StorageBackend(Protocol):
    """Protocol implemented by both LocalStorageBackend and SupabaseStorageBackend."""

    def list_voices(self, user_id: str) -> list[dict[str, Any]]: ...

    def get_voice(self, user_id: str, voice_id: str) -> dict[str, Any] | None: ...

    def create_voice(
        self,
        *,
        user_id: str,
        voice_id: str,
        name: str,
        provider: str,
        remote_voice_id: str | None,
        wav_bytes: bytes,
        duration_sec: float | None,
        consent_confirmed: bool,
        consent_text: str,
    ) -> dict[str, Any]: ...

    def delete_voice(self, user_id: str, voice_id: str) -> dict[str, Any] | None: ...

    def get_voice_audio_bytes(self, storage_path: str) -> bytes | None: ...

    def get_credit_status(self, user_id: str, email: str) -> dict[str, Any]: ...

    def consume_credits(self, user_id: str, email: str, cost: int) -> tuple[bool, dict[str, Any]]: ...

    def log_usage(
        self,
        *,
        user_id: str,
        action: str,
        provider: str,
        units: int,
        cached: bool,
    ) -> None: ...


class LocalStorageBackend:
    """Thread-safe JSON + filesystem persistence for zero-setup local POC runs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.root = settings.data_path
        self.voices_dir = self.root / "voices"
        self.metadata_file = self.voices_dir / "metadata.json"
        self.credits_file = self.root / "credits.json"
        self.usage_file = self.root / "usage.jsonl"
        self._lock = threading.Lock()
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self.root.mkdir(parents=True, exist_ok=True)

    def _read_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default

    def _write_json(self, path: Path, payload: Any) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(path)

    def list_voices(self, user_id: str) -> list[dict[str, Any]]:
        with self._lock:
            records = self._read_json(self.metadata_file, [])
        filtered = [r for r in records if r.get("user_id") == user_id]
        filtered.sort(key=lambda r: r.get("created_at", ""), reverse=True)
        return filtered

    def get_voice(self, user_id: str, voice_id: str) -> dict[str, Any] | None:
        with self._lock:
            records = self._read_json(self.metadata_file, [])
        for r in records:
            if r.get("user_id") == user_id and (
                r.get("id") == voice_id or r.get("remote_voice_id") == voice_id
            ):
                return r
        return None

    def create_voice(
        self,
        *,
        user_id: str,
        voice_id: str,
        name: str,
        provider: str,
        remote_voice_id: str | None,
        wav_bytes: bytes,
        duration_sec: float | None,
        consent_confirmed: bool,
        consent_text: str,
    ) -> dict[str, Any]:
        rel_path = f"{user_id}/{voice_id}.wav"
        wav_path = self.voices_dir / rel_path
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        wav_path.write_bytes(wav_bytes)

        now = _utc_now_iso()
        record = {
            "id": voice_id,
            "user_id": user_id,
            "name": name,
            "provider": provider,
            "remote_voice_id": remote_voice_id,
            "storage_path": rel_path,
            "duration_sec": duration_sec,
            "consent_confirmed": consent_confirmed,
            "consent_text": consent_text,
            "consent_at": now,
            "created_at": now,
        }

        with self._lock:
            records = self._read_json(self.metadata_file, [])
            records.append(record)
            self._write_json(self.metadata_file, records)

        return record

    def delete_voice(self, user_id: str, voice_id: str) -> dict[str, Any] | None:
        removed: dict[str, Any] | None = None
        with self._lock:
            records = self._read_json(self.metadata_file, [])
            kept = []
            for r in records:
                if (
                    removed is None
                    and r.get("user_id") == user_id
                    and (r.get("id") == voice_id or r.get("remote_voice_id") == voice_id)
                ):
                    removed = r
                else:
                    kept.append(r)
            if removed is not None:
                self._write_json(self.metadata_file, kept)

        if removed and removed.get("storage_path"):
            wav_path = self.voices_dir / removed["storage_path"]
            wav_path.unlink(missing_ok=True)
        return removed

    def get_voice_audio_bytes(self, storage_path: str) -> bytes | None:
        wav_path = self.voices_dir / storage_path
        if not wav_path.exists():
            return None
        return wav_path.read_bytes()

    def _ensure_credit_row(self, data: dict[str, Any], user_id: str, email: str) -> dict[str, Any]:
        row = data.get(user_id)
        if not row:
            row = {
                "email": email,
                "plan": "poc" if not self.settings.auth_required else "free",
                "credits_used": 0,
                "credits_limit": self.settings.default_monthly_credits,
            }
            data[user_id] = row
        return row

    def get_credit_status(self, user_id: str, email: str) -> dict[str, Any]:
        with self._lock:
            data = self._read_json(self.credits_file, {})
            row = self._ensure_credit_row(data, user_id, email)
            self._write_json(self.credits_file, data)
        used = int(row["credits_used"])
        limit = int(row["credits_limit"])
        return {
            "plan": row["plan"],
            "credits_used": used,
            "credits_limit": limit,
            "credits_remaining": max(0, limit - used),
        }

    def consume_credits(self, user_id: str, email: str, cost: int) -> tuple[bool, dict[str, Any]]:
        with self._lock:
            data = self._read_json(self.credits_file, {})
            row = self._ensure_credit_row(data, user_id, email)
            used = int(row["credits_used"])
            limit = int(row["credits_limit"])
            if cost > 0 and used + cost > limit:
                return False, {
                    "plan": row["plan"],
                    "credits_used": used,
                    "credits_limit": limit,
                    "credits_remaining": max(0, limit - used),
                }
            row["credits_used"] = used + max(0, cost)
            self._write_json(self.credits_file, data)
            new_used = int(row["credits_used"])
            return True, {
                "plan": row["plan"],
                "credits_used": new_used,
                "credits_limit": limit,
                "credits_remaining": max(0, limit - new_used),
            }

    def log_usage(
        self,
        *,
        user_id: str,
        action: str,
        provider: str,
        units: int,
        cached: bool,
    ) -> None:
        entry = {
            "user_id": user_id,
            "action": action,
            "provider": provider,
            "units": units,
            "cached": cached,
            "created_at": _utc_now_iso(),
        }
        with self._lock:
            with self.usage_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")


class SupabaseStorageBackend:
    """Supabase Postgres + private Storage bucket implementation."""

    def __init__(self, settings: Settings, sb: SupabaseService) -> None:
        self.settings = settings
        self.sb = sb
        self.bucket = settings.supabase_voice_bucket

    def list_voices(self, user_id: str) -> list[dict[str, Any]]:
        res = (
            self.sb.client.table("voice_profiles")
            .select("*")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .execute()
        )
        return res.data or []

    def get_voice(self, user_id: str, voice_id: str) -> dict[str, Any] | None:
        res = (
            self.sb.client.table("voice_profiles")
            .select("*")
            .eq("user_id", user_id)
            .eq("id", voice_id)
            .limit(1)
            .execute()
        )
        rows = res.data or []
        if rows:
            return rows[0]

        res_remote = (
            self.sb.client.table("voice_profiles")
            .select("*")
            .eq("user_id", user_id)
            .eq("remote_voice_id", voice_id)
            .limit(1)
            .execute()
        )
        remote_rows = res_remote.data or []
        return remote_rows[0] if remote_rows else None

    def create_voice(
        self,
        *,
        user_id: str,
        voice_id: str,
        name: str,
        provider: str,
        remote_voice_id: str | None,
        wav_bytes: bytes,
        duration_sec: float | None,
        consent_confirmed: bool,
        consent_text: str,
    ) -> dict[str, Any]:
        storage_path = f"{user_id}/{voice_id}.wav"
        self.sb.client.storage.from_(self.bucket).upload(
            path=storage_path,
            file=wav_bytes,
            file_options={"content-type": "audio/wav", "upsert": "true"},
        )

        now = _utc_now_iso()
        payload = {
            "id": voice_id,
            "user_id": user_id,
            "name": name,
            "provider": provider,
            "remote_voice_id": remote_voice_id,
            "storage_path": storage_path,
            "duration_sec": duration_sec,
            "consent_confirmed": consent_confirmed,
            "consent_text": consent_text,
            "consent_at": now,
        }
        res = self.sb.client.table("voice_profiles").insert(payload).execute()
        rows = res.data or []
        return rows[0] if rows else payload

    def delete_voice(self, user_id: str, voice_id: str) -> dict[str, Any] | None:
        voice = self.get_voice(user_id, voice_id)
        if not voice:
            return None

        self.sb.client.table("voice_profiles").delete().eq("id", voice["id"]).eq(
            "user_id", user_id
        ).execute()

        storage_path = voice.get("storage_path")
        if storage_path:
            try:
                self.sb.client.storage.from_(self.bucket).remove([storage_path])
            except Exception as exc:
                logger.warning("Failed deleting Supabase storage object %s: %s", storage_path, exc)
        return voice

    def get_voice_audio_bytes(self, storage_path: str) -> bytes | None:
        try:
            return self.sb.client.storage.from_(self.bucket).download(storage_path)
        except Exception as exc:
            logger.warning("Failed downloading voice sample %s: %s", storage_path, exc)
            return None

    def get_credit_status(self, user_id: str, email: str) -> dict[str, Any]:
        ok, status = self.consume_credits(user_id, email, 0)
        _ = ok
        return status

    def consume_credits(self, user_id: str, email: str, cost: int) -> tuple[bool, dict[str, Any]]:
        res = self.sb.client.rpc(
            "consume_user_credits",
            {
                "p_user_id": user_id,
                "p_email": email,
                "p_cost": cost,
                "p_default_limit": self.settings.default_monthly_credits,
            },
        ).execute()
        rows = res.data or []
        if not rows:
            limit = self.settings.default_monthly_credits
            return True, {
                "plan": "free",
                "credits_used": 0,
                "credits_limit": limit,
                "credits_remaining": limit,
            }
        row = rows[0]
        used = int(row["credits_used"])
        limit = int(row["credits_limit"])
        return bool(row["allowed"]), {
            "plan": str(row.get("plan") or "free"),
            "credits_used": used,
            "credits_limit": limit,
            "credits_remaining": max(0, limit - used),
        }

    def log_usage(
        self,
        *,
        user_id: str,
        action: str,
        provider: str,
        units: int,
        cached: bool,
    ) -> None:
        try:
            self.sb.client.table("usage_logs").insert(
                {
                    "user_id": user_id,
                    "action": action,
                    "provider": provider,
                    "units": units,
                    "cached": cached,
                }
            ).execute()
        except Exception as exc:
            logger.warning("Failed writing usage_logs row: %s", exc)


@lru_cache(maxsize=1)
def get_storage_backend() -> StorageBackend:
    """Instantiate the active storage backend (local POC or Supabase)."""
    settings = get_settings()
    if settings.effective_storage_backend == "supabase":
        return SupabaseStorageBackend(settings, get_supabase_service())
    return LocalStorageBackend(settings)
