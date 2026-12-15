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
