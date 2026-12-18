"""Unit and API contract tests matching the SlideVoice Chrome Extension."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from tests.conftest import build_test_app, make_wav_bytes


def test_health_and_voices_poc_mode(client_env) -> None:
    client: TestClient = client_env["client"]

    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["storageBackend"] == "local"

    voices_res = client.get("/api/voices")
    assert voices_res.status_code == 200
    voices = voices_res.json()["voices"]
    assert any(v["id"] == "openai:coral" and v["isCloned"] is False for v in voices)

    me_res = client.get("/api/me")
    assert me_res.status_code == 200
    assert me_res.json()["creditsLimit"] == 500


def test_narrate_script_fallback_without_openai_key(client_env) -> None:
    client: TestClient = client_env["client"]
    res = client.post(
        "/api/narrate/script",
        json={
            "pageType": "google-slides",
            "title": "Q4 Review",
            "slideIndex": 2,
            "totalSlides": 5,
            "slideText": "Revenue grew 32 percent year over year.",
            "speakerNotes": "Highlight enterprise renewals.",
            "includeImages": False,
            "includeNotes": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert "Revenue grew 32 percent" in data["script"]
    assert "Highlight enterprise renewals" in data["script"]
    assert data["provider"] == "fallback"


def test_narrate_script_vision_and_sha256_cache(tmp_path: Path) -> None:
    app, _settings, _storage, _cache, openai_svc, _cloning = build_test_app(
        tmp_path,
        openai_api_key="sk-test-fake",
    )
    openai_svc.generate_narration_script = AsyncMock(
        return_value="This chart shows steady quarterly growth reaching 32 percent."
    )

    payload = {
        "pageType": "google-slides",
        "title": "Deck",
        "slideId": "p1",
        "slideIndex": 1,
        "slideText": "Quarterly Growth",
        "imageDataUrl": "data:image/jpeg;base64,/9j/4AAQSkZJRg==",
        "includeImages": True,
    }

    with TestClient(app) as client:
        r1 = client.post("/api/narrate/script", json=payload)
        assert r1.status_code == 200
        assert r1.json()["cached"] is False
        assert r1.json()["provider"] == "openai"

        r2 = client.post("/api/narrate/script", json=payload)
        assert r2.status_code == 200
        assert r2.json()["cached"] is True
        assert r2.json()["script"] == r1.json()["script"]

    assert openai_svc.generate_narration_script.await_count == 1


def test_narrate_rejects_invalid_image_data_url(client_env) -> None:
    client: TestClient = client_env["client"]
    res = client.post(
        "/api/narrate/script",
        json={
            "pageType": "webpage",
            "title": "Article",
            "text": "Hello world",
            "imageDataUrl": "https://evil.example.com/not-a-data-url.png",
            "includeImages": True,
        },
    )
    assert res.status_code == 400


def test_tts_speak_openai_and_audio_cache(tmp_path: Path) -> None:
    app, _settings, _storage, _cache, openai_svc, _cloning = build_test_app(
        tmp_path,
        openai_api_key="sk-test-fake",
    )
    openai_svc.synthesize_speech = AsyncMock(return_value=(b"ID3-fake-mp3-bytes", "audio/mpeg"))

    with TestClient(app) as client:
        r1 = client.post(
            "/api/tts/speak",
            json={"text": "Hello slide listeners.", "voiceId": "openai:coral", "speed": 1.0},
        )
        assert r1.status_code == 200
        assert r1.content == b"ID3-fake-mp3-bytes"
        assert r1.headers["content-type"].startswith("audio/mpeg")
        assert r1.headers.get("x-cache") == "MISS"

        # Bare OpenAI voice ID should also route cleanly and hit same cache key
        r2 = client.post(
            "/api/tts/speak",
            json={"text": "Hello slide listeners.", "voiceId": "coral", "speed": 1.0},
        )
        assert r2.status_code == 200
        assert r2.content == b"ID3-fake-mp3-bytes"
        assert r2.headers.get("x-cache") == "HIT"

    assert openai_svc.synthesize_speech.await_count == 1


def test_voice_clone_lifecycle_and_validation(tmp_path: Path) -> None:
    app, _settings, _storage, _cache, _openai, cloning_svc = build_test_app(
        tmp_path,
        cloning_provider="colab_qwen3",
        cloning_server_url="http://127.0.0.1:8000",
    )
    cloning_svc.register_voice = AsyncMock(return_value=("remote_v_123", "colab_qwen3"))
    cloning_svc.synthesize_speech = AsyncMock(return_value=(b"RIFF-fake-wav", "audio/wav"))
    cloning_svc.delete_remote_voice = AsyncMock(return_value=None)

    valid_wav = make_wav_bytes(duration_sec=5.0)
    short_wav = make_wav_bytes(duration_sec=1.0)

    with TestClient(app) as client:
        # 1. Reject missing consent
        no_consent = client.post(
            "/api/voices/clone",
            data={"name": "My Voice", "consentConfirmed": "false", "consentText": "I consent."},
            files={"audio": ("sample.wav", valid_wav, "audio/wav")},
        )
        assert no_consent.status_code == 400

        # 2. Reject too-short WAV
        too_short = client.post(
            "/api/voices/clone",
            data={"name": "My Voice", "consentConfirmed": "true", "consentText": "I consent."},
            files={"audio": ("short.wav", short_wav, "audio/wav")},
        )
        assert too_short.status_code == 400

        # 3. Successful clone registration
        cloned = client.post(
            "/api/voices/clone",
            data={"name": "Presenter Alex", "consentConfirmed": "true", "consentText": "I allow SlideVoice."},
            files={"audio": ("alex.wav", valid_wav, "audio/wav")},
        )
        assert cloned.status_code == 200
        clone_data = cloned.json()
        voice_id = clone_data["voiceId"]
        assert clone_data["provider"] == "colab_qwen3"
        assert clone_data["durationSec"] == 5.0

        # 4. Appears in GET /api/voices with isCloned=true
        voices_list = client.get("/api/voices").json()["voices"]
        assert any(v["id"] == voice_id and v["isCloned"] is True for v in voices_list)

        # 5. Can synthesize speech with cloned voiceId
        speak_res = client.post(
            "/api/tts/speak",
            json={"text": "Testing my cloned voice.", "voiceId": voice_id, "speed": 1.0},
        )
        assert speak_res.status_code == 200
        assert speak_res.content == b"RIFF-fake-wav"

        # 6. Delete voice removes it cleanly
        del_res = client.delete(f"/api/voices/{voice_id}")
        assert del_res.status_code == 200
        assert del_res.json()["ok"] is True

        voices_after = client.get("/api/voices").json()["voices"]
        assert not any(v["id"] == voice_id for v in voices_after)


def test_auth_required_and_credit_exhaustion(tmp_path: Path) -> None:
    # Auth required rejects missing Bearer token
    app_auth, *_ = build_test_app(tmp_path / "auth", auth_required=True)
    with TestClient(app_auth) as client:
        res = client.get("/api/voices")
        assert res.status_code == 401

    # Credit exhaustion returns 402
    app_quota, _s, _st, _c, openai_svc, _cl = build_test_app(
        tmp_path / "quota",
        openai_api_key="sk-test-fake",
        default_monthly_credits=1,
    )
    openai_svc.synthesize_speech = AsyncMock(return_value=(b"mp3-bytes", "audio/mpeg"))

    with TestClient(app_quota) as client:
        first = client.post("/api/tts/speak", json={"text": "One", "voiceId": "openai:coral"})
        assert first.status_code == 200

        second = client.post("/api/tts/speak", json={"text": "Two", "voiceId": "openai:coral"})
        assert second.status_code == 402


def test_rate_limit_enforced(tmp_path: Path) -> None:
    app, *_ = build_test_app(tmp_path, rate_limit_rpm=2)
    with TestClient(app) as client:
        assert client.get("/api/voices").status_code == 200
        assert client.get("/api/voices").status_code == 200
        assert client.get("/api/voices").status_code == 429


def test_verbatim_ocr_mode_and_empty_slide(tmp_path: Path) -> None:
    from app.models.schemas import NarrateScriptRequest
    from app.services.prompts import build_narration_prompt

    ocr_req = NarrateScriptRequest(
        pageType="google-slides",
        mode="verbatim-ocr",
        title="Canvas Slide",
        slideIndex=1,
        imageDataUrl="data:image/jpeg;base64,/9j/4AAQSkZJRg==",
        includeImages=True,
    )
    prompt = build_narration_prompt(ocr_req)
    assert "Transcribe ONLY the text visibly displayed" in prompt

    app, _settings, _storage, _cache, openai_svc, _cloning = build_test_app(
        tmp_path,
        openai_api_key="sk-test-fake",
    )
    openai_svc.generate_narration_script = AsyncMock(return_value="")

    with TestClient(app) as client:
        res = client.post("/api/narrate/script", json=ocr_req.model_dump())
        assert res.status_code == 200
        assert res.json()["script"] == ""
        assert res.json()["provider"] == "openai"


def test_fish_audio_health_status_and_speed_cache(tmp_path: Path) -> None:
    app, _settings, _storage, _cache, _openai, cloning_svc = build_test_app(
        tmp_path,
        cloning_provider="fish_audio",
        fish_audio_api_key="fish-test-key",
    )
    cloning_svc.register_voice = AsyncMock(return_value=("fish_model_abc", "fish_audio"))
    cloning_svc.synthesize_speech = AsyncMock(return_value=(b"ID3-fish-mp3", "audio/mpeg"))

    valid_wav = make_wav_bytes(duration_sec=4.0)
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["cloningProvider"] == "fish_audio"
        assert health["cloningConfigured"] is True

        me = client.get("/api/me").json()
        assert me["cloningConfigured"] is True

        cloned = client.post(
            "/api/voices/clone",
            data={
                "name": "Client Voice",
                "consentConfirmed": "true",
                "consentText": "I consent.",
                "sampleText": "Hello, this is a longer spoken sample.",
            },
            files={"audio": ("client.wav", valid_wav, "audio/wav")},
        )
        assert cloned.status_code == 200
        cloning_svc.register_voice.assert_awaited_once()
        assert cloning_svc.register_voice.await_args.kwargs["reference_text"] == (
            "Hello, this is a longer spoken sample."
        )
        voice_id = cloned.json()["voiceId"]
        assert cloned.json()["provider"] == "fish_audio"

        s1 = client.post(
            "/api/tts/speak",
            json={"text": "Sentence one.", "voiceId": voice_id, "speed": 1.0},
        )
        assert s1.status_code == 200
        assert s1.headers.get("x-cache") == "MISS"
        assert s1.headers.get("x-speed-applied") == "true"

        s2 = client.post(
            "/api/tts/speak",
            json={"text": "Sentence one.", "voiceId": voice_id, "speed": 1.25},
        )
        assert s2.status_code == 200
        assert s2.headers.get("x-cache") == "MISS"
        assert s2.headers.get("x-speed-applied") == "true"

        s3 = client.post(
            "/api/tts/speak",
            json={"text": "Sentence one.", "voiceId": voice_id, "speed": 1.25},
        )
        assert s3.status_code == 200
        assert s3.headers.get("x-cache") == "HIT"
        assert s3.headers.get("x-speed-applied") == "true"

    assert cloning_svc.synthesize_speech.await_count == 2


def test_fish_audio_adapter_payloads(monkeypatch, tmp_path: Path) -> None:
    import asyncio
    from unittest.mock import MagicMock
    from app.config import Settings
    from app.services.cloning_service import CloningService

    captured: list[dict[str, object]] = []

    class FakeResponse:
        def __init__(self, status_code: int = 200, json_data=None, content: bytes = b"") -> None:
            self.status_code = status_code
            self._json_data = json_data
            self.content = content
            self.text = ""

        def json(self):
            return self._json_data

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, **kwargs):
            captured.append({"url": url, **kwargs})
            if url.endswith("/model"):
                return FakeResponse(200, json_data={"_id": "fish_ref_999"})
            return FakeResponse(200, content=b"ID3-fish-mp3")

    monkeypatch.setattr("app.services.cloning_service.httpx.AsyncClient", FakeAsyncClient)

    settings = Settings(
        local_data_dir=str(tmp_path),
        cloning_provider="fish_audio",
        fish_audio_api_key="fish-secret-key",
        fish_audio_model="s2-pro",
        fish_audio_enhance_audio_quality=False,
        fish_audio_temperature=0.4,
        fish_audio_top_p=0.65,
        fish_audio_normalize=True,
    )
    svc = CloningService(settings)
    wav_bytes = make_wav_bytes(duration_sec=4.0)

    remote_id, provider = asyncio.run(
        svc.register_voice(
            local_voice_id="vc_local",
            name="Client Voice",
            consent_confirmed=True,
            consent_text="I consent.",
            audio_bytes=wav_bytes,
            filename="client.wav",
            reference_text="Exact spoken sample transcript.",
        )
    )
    assert remote_id == "fish_ref_999"
    assert provider == "fish_audio"
    assert captured[0]["url"] == "https://api.fish.audio/model"
    assert captured[0]["data"]["train_mode"] == "fast"
    assert captured[0]["data"]["enhance_audio_quality"] == "false"
    assert captured[0]["data"]["texts"] == "Exact spoken sample transcript."
    assert captured[0]["files"]["voices"][0] == "client.wav"

    audio_bytes, mime = asyncio.run(
        svc.synthesize_speech(
            text="Next sentence please.",
            voice_record={"id": "vc_local", "provider": "fish_audio", "remote_voice_id": remote_id},
            reference_audio_bytes=None,
            speed=1.25,
        )
    )
    assert audio_bytes == b"ID3-fish-mp3"
    assert mime == "audio/mpeg"
    assert captured[1]["url"] == "https://api.fish.audio/v1/tts"
    assert captured[1]["headers"]["model"] == "s2-pro"
    assert captured[1]["json"]["reference_id"] == "fish_ref_999"
    assert captured[1]["json"]["normalize"] is True
    assert captured[1]["json"]["temperature"] == 0.4
    assert captured[1]["json"]["top_p"] == 0.65
    assert captured[1]["json"]["prosody"] == {"speed": 1.25}

    # Empty reference_text should omit the Fish Audio "texts" field
    asyncio.run(
        svc.register_voice(
            local_voice_id="vc_local_2",
            name="Client Voice 2",
            consent_confirmed=True,
            consent_text="I consent.",
            audio_bytes=wav_bytes,
            filename="client2.wav",
        )
    )
    assert "texts" not in captured[2]["data"]


def test_fish_audio_retries_on_429_and_limits_concurrency(monkeypatch, tmp_path: Path) -> None:
    import asyncio
    from app.config import Settings
    from app.services.cloning_service import CloningService

    active = 0
    max_active = 0
    calls = 0

    class FakeResponse:
        def __init__(self, status_code: int, content: bytes = b"", text: str = "", headers=None) -> None:
            self.status_code = status_code
            self.content = content
            self.text = text
            self.headers = headers or {}

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, **kwargs):
            nonlocal active, max_active, calls
            active += 1
            max_active = max(max_active, active)
            try:
                await asyncio.sleep(0)
                calls += 1
                if calls <= 2:
                    return FakeResponse(429, text="rate limited", headers={"retry-after": "0.5"})
                return FakeResponse(200, content=b"ID3-retried")
            finally:
                active -= 1

    monkeypatch.setattr("app.services.cloning_service.httpx.AsyncClient", FakeAsyncClient)

    async def fast_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr("app.services.cloning_service.asyncio.sleep", fast_sleep)

    settings = Settings(
        local_data_dir=str(tmp_path),
        cloning_provider="fish_audio",
        fish_audio_api_key="fish-secret-key",
        fish_audio_model="s3-pro-free",
    )
    svc = CloningService(settings)

    async def run_burst():
        return await asyncio.gather(
            *[
                svc.synthesize_speech(
                    text=f"Sentence {idx}",
                    voice_record={"id": "vc_local", "provider": "fish_audio", "remote_voice_id": "ref_1"},
                    reference_audio_bytes=None,
                )
                for idx in range(4)
            ]
        )

    results = asyncio.run(run_burst())
    assert len(results) == 4
    assert all(audio == b"ID3-retried" and mime == "audio/mpeg" for audio, mime in results)
    assert max_active <= 2


def test_fish_audio_timeout_returns_504_instead_of_500(monkeypatch, tmp_path: Path) -> None:
    import httpx
    from app.services.cloning_service import CloningService

    class TimeoutAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, **kwargs):
            raise httpx.ReadTimeout("upstream read timeout")

    monkeypatch.setattr("app.services.cloning_service.httpx.AsyncClient", TimeoutAsyncClient)

    async def fast_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr("app.services.cloning_service.asyncio.sleep", fast_sleep)

    app, settings, storage, _cache, _openai, _cloning = build_test_app(
        tmp_path,
        cloning_provider="fish_audio",
        fish_audio_api_key="fish-secret-key",
        fish_audio_model="s3-pro-free",
    )
    real_cloning = CloningService(settings)
    from app.services.cloning_service import get_cloning_service

    app.dependency_overrides[get_cloning_service] = lambda: real_cloning

    storage.create_voice(
        user_id="00000000-0000-0000-0000-000000000000",
        voice_id="vc_timeout",
        name="San1",
        provider="fish_audio",
        remote_voice_id="ref_timeout",
        wav_bytes=make_wav_bytes(duration_sec=4.0),
        duration_sec=4.0,
        consent_confirmed=True,
        consent_text="I consent.",
    )

    with TestClient(app) as client:
        res = client.post(
            "/api/tts/speak",
            json={"text": "Long multi-line test sentence.", "voiceId": "vc_timeout", "speed": 1.0},
        )
    assert res.status_code == 504
    assert "timed out" in res.json()["detail"].lower()
