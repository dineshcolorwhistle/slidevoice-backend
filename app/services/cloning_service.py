"""Pluggable voice cloning adapters ("Train My Voice") + WAV audio validation."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import wave
from functools import lru_cache
from typing import Any
from weakref import WeakKeyDictionary

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_FISH_MAX_CONCURRENCY = 2
_FISH_MAX_ATTEMPTS = 3
_FISH_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


def inspect_wav_duration(audio_bytes: bytes) -> float | None:
    """Return WAV duration in seconds if audio_bytes is valid PCM WAV, else None."""
    if not audio_bytes.startswith(b"RIFF") or b"WAVE" not in audio_bytes[:16]:
        return None
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return round(frames / float(rate), 2)
    except Exception:
        return None
    return None


class CloningError(RuntimeError):
    """Raised when a cloning upstream provider fails or is misconfigured."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class CloningService:
    """Unified adapter over Colab Qwen3-TTS, Fish Audio, fal.ai, Cartesia, ElevenLabs, or local_only."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._fish_semaphores: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
            WeakKeyDictionary()
        )

    def _get_fish_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        sem = self._fish_semaphores.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(_FISH_MAX_CONCURRENCY)
            self._fish_semaphores[loop] = sem
        return sem

    async def register_voice(
        self,
        *,
        local_voice_id: str,
        name: str,
        consent_confirmed: bool,
        consent_text: str,
        audio_bytes: bytes,
        filename: str,
        reference_text: str = "",
    ) -> tuple[str | None, str]:
        """Register cloned voice with configured provider -> (remote_voice_id, provider_name)."""
        provider = self.settings.cloning_provider

        if provider == "local_only":
            return local_voice_id, "local_only"

        if provider == "colab_qwen3":
            return await self._register_colab(
                local_voice_id=local_voice_id,
                name=name,
                consent_confirmed=consent_confirmed,
                consent_text=consent_text,
                audio_bytes=audio_bytes,
                filename=filename,
            )

        if provider == "fish_audio":
            return await self._register_fish_audio(
                name=name,
                audio_bytes=audio_bytes,
                filename=filename,
                reference_text=reference_text,
            )

        if provider == "fal_ai":
            return await self._register_fal_ai(local_voice_id=local_voice_id, audio_bytes=audio_bytes)

        if provider == "cartesia":
            return await self._register_cartesia(name=name, audio_bytes=audio_bytes, filename=filename)

        if provider == "elevenlabs":
            return await self._register_elevenlabs(name=name, audio_bytes=audio_bytes, filename=filename)

        raise CloningError(f"Unsupported CLONING_PROVIDER: {provider}", status_code=400)

    async def synthesize_speech(
        self,
        *,
        text: str,
        voice_record: dict[str, Any],
        reference_audio_bytes: bytes | None,
        speed: float = 1.0,
    ) -> tuple[bytes, str]:
        """Synthesize speech in a cloned voice using the voice's provider or current adapter."""
        provider = voice_record.get("provider") or self.settings.cloning_provider
        remote_id = voice_record.get("remote_voice_id") or voice_record.get("id")

        if provider in ("local_only", "local-stored"):
            if self.settings.cloning_server_url.strip():
                provider = "colab_qwen3"
            else:
                raise CloningError(
                    "Voice sample is saved safely, but no active voice cloning inference provider is "
                    "configured on the server yet. Set CLONING_PROVIDER (colab_qwen3, fish_audio, "
                    "fal_ai, cartesia, or elevenlabs) and its API/server credentials in .env.",
                    status_code=501,
                )

        if provider == "colab_qwen3":
            return await self._speak_colab(
                text=text,
                remote_voice_id=str(remote_id),
                reference_audio_bytes=reference_audio_bytes,
                speed=speed,
            )

        if provider == "fish_audio":
            return await self._speak_fish_audio(text=text, reference_id=str(remote_id), speed=speed)

        if provider == "fal_ai":
            return await self._speak_fal_ai(
                text=text,
                remote_id=str(remote_id),
                reference_audio_bytes=reference_audio_bytes,
            )

        if provider == "cartesia":
            return await self._speak_cartesia(text=text, voice_id=str(remote_id))

        if provider == "elevenlabs":
            return await self._speak_elevenlabs(text=text, voice_id=str(remote_id))

        raise CloningError(f"Unsupported voice cloning provider: {provider}", status_code=400)

    async def delete_remote_voice(self, voice_record: dict[str, Any]) -> None:
        """Best-effort deletion of remote cloned voice asset."""
        provider = voice_record.get("provider") or ""
        remote_id = voice_record.get("remote_voice_id")
        if not remote_id:
            return

        try:
            if provider == "colab_qwen3" and self.settings.cloning_server_url.strip():
                url = f"{self.settings.cloning_server_url.rstrip('/')}/voices/{remote_id}"
                headers = self._colab_headers()
                async with httpx.AsyncClient(timeout=15.0) as http:
                    await http.delete(url, headers=headers)
            elif provider == "fish_audio" and self.settings.fish_audio_api_key.strip():
                async with httpx.AsyncClient(timeout=15.0) as http:
                    await http.delete(
                        f"https://api.fish.audio/model/{remote_id}",
                        headers={"Authorization": f"Bearer {self.settings.fish_audio_api_key.strip()}"},
                    )
            elif provider == "cartesia" and self.settings.cartesia_api_key.strip():
                async with httpx.AsyncClient(timeout=15.0) as http:
                    await http.delete(
                        f"https://api.cartesia.ai/voices/{remote_id}",
                        headers=self._cartesia_headers(),
                    )
            elif provider == "elevenlabs" and self.settings.elevenlabs_api_key.strip():
                async with httpx.AsyncClient(timeout=15.0) as http:
                    await http.delete(
                        f"https://api.elevenlabs.io/v1/voices/{remote_id}",
                        headers={"xi-api-key": self.settings.elevenlabs_api_key.strip()},
                    )
        except Exception as exc:
            logger.warning("Best-effort remote voice delete failed (%s): %s", provider, exc)

    # --- Provider: Colab / Self-hosted Qwen3-TTS ---
    def _colab_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.settings.cloning_server_api_key.strip():
            headers["Authorization"] = f"Bearer {self.settings.cloning_server_api_key.strip()}"
        return headers

    async def _register_colab(
        self,
        *,
        local_voice_id: str,
        name: str,
        consent_confirmed: bool,
        consent_text: str,
        audio_bytes: bytes,
        filename: str,
    ) -> tuple[str, str]:
        base = self.settings.cloning_server_url.strip().rstrip("/")
        if not base:
            raise CloningError("CLONING_SERVER_URL is not configured.", status_code=503)
        async with httpx.AsyncClient(timeout=60.0) as http:
            res = await http.post(
                f"{base}/clone",
                headers=self._colab_headers(),
                data={
                    "voice_id": local_voice_id,
                    "name": name,
                    "consentConfirmed": str(consent_confirmed).lower(),
                    "consentText": consent_text,
                },
                files={"audio": (filename, audio_bytes, "audio/wav")},
            )
        if res.status_code >= 400:
            raise CloningError(f"Colab cloning server error ({res.status_code}): {res.text}")
        data = res.json()
        return str(data.get("voice_id") or data.get("id") or local_voice_id), "colab_qwen3"

    async def _speak_colab(
        self,
        *,
        text: str,
        remote_voice_id: str,
        reference_audio_bytes: bytes | None,
        speed: float,
    ) -> tuple[bytes, str]:
        base = self.settings.cloning_server_url.strip().rstrip("/")
        if not base:
            raise CloningError("CLONING_SERVER_URL is not configured.", status_code=503)

        files = (
            {"reference_audio": ("reference.wav", reference_audio_bytes, "audio/wav")}
            if reference_audio_bytes
            else None
        )
        async with httpx.AsyncClient(timeout=120.0) as http:
            res = await http.post(
                f"{base}/tts",
                headers=self._colab_headers(),
                data={"text": text, "voice_id": remote_voice_id, "speed": str(speed)},
                files=files,
            )
        if res.status_code >= 400:
            raise CloningError(f"Colab TTS error ({res.status_code}): {res.text}")
        return _extract_audio_from_response(res, default_mime="audio/wav")

    # --- Provider: Fish Audio ---
    async def _register_fish_audio(
        self,
        *,
        name: str,
        audio_bytes: bytes,
        filename: str,
        reference_text: str = "",
    ) -> tuple[str, str]:
        key = self.settings.fish_audio_api_key.strip()
        if not key:
            raise CloningError("FISH_AUDIO_API_KEY is not configured.", status_code=503)

        form_data: dict[str, str] = {
            "type": "tts",
            "title": name,
            "description": "SlideVoice user-trained voice",
            "visibility": "private",
            "train_mode": "fast",
            "enhance_audio_quality": (
                "true" if self.settings.fish_audio_enhance_audio_quality else "false"
            ),
        }
        clean_ref_text = reference_text.strip()
        if clean_ref_text:
            form_data["texts"] = clean_ref_text

        async with httpx.AsyncClient(timeout=60.0) as http:
            res = await http.post(
                "https://api.fish.audio/model",
                headers={"Authorization": f"Bearer {key}"},
                data=form_data,
                files={"voices": (filename, audio_bytes, "audio/wav")},
            )
        if res.status_code >= 400:
            raise CloningError(f"Fish Audio clone error ({res.status_code}): {res.text}")
        data = res.json()
        voice_id = data.get("_id") or data.get("id")
        if not voice_id:
            raise CloningError("Fish Audio response missing model ID.")
        return str(voice_id), "fish_audio"

    async def _speak_fish_audio(
        self,
        *,
        text: str,
        reference_id: str,
        speed: float = 1.0,
    ) -> tuple[bytes, str]:
        key = self.settings.fish_audio_api_key.strip()
        if not key:
            raise CloningError("FISH_AUDIO_API_KEY is not configured.", status_code=503)

        clamped_speed = round(max(0.5, min(2.0, float(speed))), 2)
        clamped_temp = round(max(0.0, min(1.0, float(self.settings.fish_audio_temperature))), 2)
        clamped_top_p = round(max(0.0, min(1.0, float(self.settings.fish_audio_top_p))), 2)
        payload = {
            "text": text,
            "reference_id": reference_id,
            "format": "mp3",
            "normalize": self.settings.fish_audio_normalize,
            "temperature": clamped_temp,
            "top_p": clamped_top_p,
            "prosody": {"speed": clamped_speed},
        }
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "model": self.settings.fish_audio_model,
        }

        sem = self._get_fish_semaphore()
        last_status = 502
        last_detail = ""
        for attempt in range(1, _FISH_MAX_ATTEMPTS + 1):
            try:
                async with sem:
                    async with httpx.AsyncClient(timeout=90.0) as http:
                        res = await http.post(
                            "https://api.fish.audio/v1/tts",
                            headers=headers,
                            json=payload,
                        )
            except httpx.TimeoutException as exc:
                last_status = 504
                last_detail = f"Fish Audio TTS timed out ({exc})."
                logger.warning(
                    "Fish Audio TTS timeout (attempt %d/%d): %s",
                    attempt,
                    _FISH_MAX_ATTEMPTS,
                    exc,
                )
                if attempt < _FISH_MAX_ATTEMPTS:
                    await asyncio.sleep(0.8 * attempt)
                    continue
                raise CloningError(last_detail, status_code=504) from exc
            except httpx.HTTPError as exc:
                last_status = 502
                last_detail = f"Fish Audio TTS network error ({exc})."
                logger.warning(
                    "Fish Audio TTS network error (attempt %d/%d): %s",
                    attempt,
                    _FISH_MAX_ATTEMPTS,
                    exc,
                )
                if attempt < _FISH_MAX_ATTEMPTS:
                    await asyncio.sleep(0.8 * attempt)
                    continue
                raise CloningError(last_detail, status_code=502) from exc

            if res.status_code < 400:
                return res.content, "audio/mpeg"

            last_status = res.status_code
            last_detail = res.text
            if res.status_code in _FISH_RETRYABLE_STATUSES and attempt < _FISH_MAX_ATTEMPTS:
                res_headers = getattr(res, "headers", None) or {}
                retry_after_raw = res_headers.get("retry-after", "")
                try:
                    delay = min(5.0, max(0.5, float(retry_after_raw)))
                except (TypeError, ValueError):
                    delay = 1.0 * attempt
                logger.warning(
                    "Fish Audio TTS returned %d (attempt %d/%d), retrying in %.1fs: %s",
                    res.status_code,
                    attempt,
                    _FISH_MAX_ATTEMPTS,
                    delay,
                    res.text[:200],
                )
                await asyncio.sleep(delay)
                continue

            logger.error("Fish Audio TTS failed (%d): %s", res.status_code, res.text[:400])
            out_status = 429 if res.status_code == 429 else (402 if res.status_code == 402 else 502)
            raise CloningError(
                f"Fish Audio TTS error ({res.status_code}): {res.text}",
                status_code=out_status,
            )

        raise CloningError(f"Fish Audio TTS error ({last_status}): {last_detail}", status_code=502)

    # --- Provider: fal.ai (Qwen3-TTS / F5-TTS) ---
    async def _register_fal_ai(self, *, local_voice_id: str, audio_bytes: bytes) -> tuple[str, str]:
        key = self.settings.fal_key.strip()
        if not key:
            raise CloningError("FAL_KEY is not configured.", status_code=503)

        audio_data_uri = "data:audio/wav;base64," + base64.b64encode(audio_bytes).decode("ascii")
        model = self.settings.fal_clone_model.strip("/")
        async with httpx.AsyncClient(timeout=120.0) as http:
            res = await http.post(
                f"https://fal.run/{model}",
                headers={"Authorization": f"Key {key}", "Content-Type": "application/json"},
                json={"audio_url": audio_data_uri},
            )
        if res.status_code >= 400:
            raise CloningError(f"fal.ai clone error ({res.status_code}): {res.text}")
        data = res.json()
        embedding_url = (
            data.get("speaker_embedding", {}).get("url")
            or data.get("embedding_url")
            or local_voice_id
        )
        return str(embedding_url), "fal_ai"

    async def _speak_fal_ai(
        self,
        *,
        text: str,
        remote_id: str,
        reference_audio_bytes: bytes | None,
    ) -> tuple[bytes, str]:
        key = self.settings.fal_key.strip()
        if not key:
            raise CloningError("FAL_KEY is not configured.", status_code=503)

        payload: dict[str, Any] = {"text": text}
        if remote_id.startswith("http"):
            payload["speaker_embedding_url"] = remote_id
        elif reference_audio_bytes:
            payload["reference_audio_url"] = "data:audio/wav;base64," + base64.b64encode(
                reference_audio_bytes
            ).decode("ascii")

        model = self.settings.fal_tts_model.strip("/")
        async with httpx.AsyncClient(timeout=120.0) as http:
            res = await http.post(
                f"https://fal.run/{model}",
                headers={"Authorization": f"Key {key}", "Content-Type": "application/json"},
                json=payload,
            )
            if res.status_code >= 400:
                raise CloningError(f"fal.ai TTS error ({res.status_code}): {res.text}")
            data = res.json()
            audio_url = (data.get("audio") or {}).get("url") or data.get("audio_url")
            if not audio_url:
                raise CloningError("fal.ai TTS response missing audio URL.")
            audio_res = await http.get(audio_url)
            audio_res.raise_for_status()
            return audio_res.content, audio_res.headers.get("content-type", "audio/wav")

    # --- Provider: Cartesia ---
    def _cartesia_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.settings.cartesia_api_key.strip()}",
            "Cartesia-Version": self.settings.cartesia_api_version,
        }

    async def _register_cartesia(
        self,
        *,
        name: str,
        audio_bytes: bytes,
        filename: str,
    ) -> tuple[str, str]:
        if not self.settings.cartesia_api_key.strip():
            raise CloningError("CARTESIA_API_KEY is not configured.", status_code=503)

        async with httpx.AsyncClient(timeout=60.0) as http:
            res = await http.post(
                "https://api.cartesia.ai/voices/clone",
                headers=self._cartesia_headers(),
                data={"name": name, "description": "SlideVoice custom voice", "language": "en"},
                files={"clip": (filename, audio_bytes, "audio/wav")},
            )
        if res.status_code >= 400:
            raise CloningError(f"Cartesia clone error ({res.status_code}): {res.text}")
        data = res.json()
        voice_id = data.get("id")
        if not voice_id:
            raise CloningError("Cartesia response missing voice id.")
        return str(voice_id), "cartesia"

    async def _speak_cartesia(self, *, text: str, voice_id: str) -> tuple[bytes, str]:
        if not self.settings.cartesia_api_key.strip():
            raise CloningError("CARTESIA_API_KEY is not configured.", status_code=503)

        async with httpx.AsyncClient(timeout=90.0) as http:
            res = await http.post(
                "https://api.cartesia.ai/tts/bytes",
                headers={**self._cartesia_headers(), "Content-Type": "application/json"},
                json={
                    "model_id": self.settings.cartesia_model,
                    "transcript": text,
                    "voice": {"mode": "id", "id": voice_id},
                    "output_format": {
                        "container": "mp3",
                        "bit_rate": 128000,
                        "sample_rate": 44100,
                    },
                },
            )
        if res.status_code >= 400:
            raise CloningError(f"Cartesia TTS error ({res.status_code}): {res.text}")
        return res.content, "audio/mpeg"

    # --- Provider: ElevenLabs ---
    async def _register_elevenlabs(
        self,
        *,
        name: str,
        audio_bytes: bytes,
        filename: str,
    ) -> tuple[str, str]:
        key = self.settings.elevenlabs_api_key.strip()
        if not key:
            raise CloningError("ELEVENLABS_API_KEY is not configured.", status_code=503)

        async with httpx.AsyncClient(timeout=60.0) as http:
            res = await http.post(
                "https://api.elevenlabs.io/v1/voices/add",
                headers={"xi-api-key": key},
                data={"name": name, "description": "SlideVoice custom voice"},
                files={"files": (filename, audio_bytes, "audio/wav")},
            )
        if res.status_code >= 400:
            raise CloningError(f"ElevenLabs clone error ({res.status_code}): {res.text}")
        data = res.json()
        voice_id = data.get("voice_id")
        if not voice_id:
            raise CloningError("ElevenLabs response missing voice_id.")
        return str(voice_id), "elevenlabs"

    async def _speak_elevenlabs(self, *, text: str, voice_id: str) -> tuple[bytes, str]:
        key = self.settings.elevenlabs_api_key.strip()
        if not key:
            raise CloningError("ELEVENLABS_API_KEY is not configured.", status_code=503)

        async with httpx.AsyncClient(timeout=90.0) as http:
            res = await http.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=mp3_44100_128",
                headers={"xi-api-key": key, "Content-Type": "application/json"},
                json={"text": text, "model_id": self.settings.elevenlabs_model_id},
            )
        if res.status_code >= 400:
            raise CloningError(f"ElevenLabs TTS error ({res.status_code}): {res.text}")
        return res.content, "audio/mpeg"


def _extract_audio_from_response(res: httpx.Response, default_mime: str = "audio/wav") -> tuple[bytes, str]:
    content_type = res.headers.get("content-type", "")
    if "application/json" in content_type:
        data = res.json()
        b64 = data.get("audioBase64") or data.get("audio_base64")
        if not b64:
            raise CloningError("Cloning server JSON response missing audioBase64.")
        return base64.b64decode(b64), str(data.get("mimeType") or default_mime)
    return res.content, content_type.split(";")[0].strip() or default_mime


@lru_cache(maxsize=1)
def get_cloning_service() -> CloningService:
    return CloningService(get_settings())
