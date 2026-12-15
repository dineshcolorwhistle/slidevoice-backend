"""Standalone GPU Voice Cloning Worker for Google Colab (Free T4 GPU) or RunPod.

Implements the exact /clone and /tts endpoints expected by both:
- SlideVoice Chrome Extension (Settings -> Voice Cloning POC Endpoint)
- SlideVoice FastAPI Backend (CLONING_PROVIDER=colab_qwen3)

Usage on Google Colab (T4 GPU runtime):
  !pip install -q fastapi uvicorn python-multipart soundfile qwen-tts torch
  !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared
  # Start this server on port 8000, then expose via: ./cloudflared tunnel --url http://127.0.0.1:8000
"""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware

MODEL_ID = os.getenv("QWEN_CLONE_MODEL", "Qwen/Qwen3-TTS-12Hz-0.6B-Base")
VOICES_DIR = Path(os.getenv("COLAB_VOICES_DIR", "./colab_voices"))
VOICES_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="SlideVoice Qwen3-TTS Cloning Worker", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_model: Any = None
_prompt_cache: dict[str, Any] = {}


def get_qwen_model() -> Any:
    global _model
    if _model is None:
        from qwen_tts import Qwen3TTSModel

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        _model = Qwen3TTSModel.from_pretrained(MODEL_ID, device_map=device, dtype=dtype)
    return _model


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "model": MODEL_ID,
        "cuda": torch.cuda.is_available(),
        "cachedVoices": list(_prompt_cache.keys()),
    }


@app.post("/clone")
async def clone_voice(
    name: str = Form(...),
    consentConfirmed: str = Form("true"),
    consentText: str = Form(""),
    voice_id: str | None = Form(None),
    audio: UploadFile = File(...),
) -> dict[str, Any]:
    if consentConfirmed.strip().lower() not in {"1", "true", "yes", "on"}:
        raise HTTPException(status_code=400, detail="Consent confirmation required.")

    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio upload.")

    vid = (voice_id or f"qwen_{uuid4().hex[:12]}").strip()
    wav_path = VOICES_DIR / f"{vid}.wav"
    wav_path.write_bytes(raw)

    model = get_qwen_model()
    prompt_kwargs: dict[str, Any] = {"ref_audio": str(wav_path)}
    if consentText.strip():
        prompt_kwargs["ref_text"] = consentText.strip()
    else:
        prompt_kwargs["x_vector_only_mode"] = True

    _prompt_cache[vid] = model.create_voice_clone_prompt(**prompt_kwargs)
    return {
        "voice_id": vid,
        "id": vid,
        "name": name,
        "provider": "qwen3-tts-colab",
    }


@app.post("/tts")
async def synthesize_cloned_tts(
    text: str = Form(...),
    voice_id: str = Form(...),
    speed: float = Form(1.0),
    reference_audio: UploadFile | None = File(None),
) -> Response:
    _ = speed  # Playback rate is adjusted cleanly on the client audio element
    model = get_qwen_model()
    prompt = _prompt_cache.get(voice_id)

    if prompt is None:
        wav_path = VOICES_DIR / f"{voice_id}.wav"
        if reference_audio is not None:
            raw = await reference_audio.read()
            if raw:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(raw)
                    tmp_path = tmp.name
                try:
                    prompt = model.create_voice_clone_prompt(
                        ref_audio=tmp_path,
                        x_vector_only_mode=True,
                    )
                    _prompt_cache[voice_id] = prompt
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
        elif wav_path.exists():
            prompt = model.create_voice_clone_prompt(
                ref_audio=str(wav_path),
                x_vector_only_mode=True,
            )
            _prompt_cache[voice_id] = prompt

    if prompt is None:
        raise HTTPException(
            status_code=404,
            detail=f"Voice '{voice_id}' not found on worker and no reference_audio provided.",
        )

    wavs, sr = model.generate_voice_clone(
        text=text.strip(),
        language="English",
        voice_clone_prompt=prompt,
    )
    buf = io.BytesIO()
    sf.write(buf, wavs[0], sr, format="WAV", subtype="PCM_16")
    return Response(content=buf.getvalue(), media_type="audio/wav")


@app.delete("/voices/{voice_id}")
def delete_voice(voice_id: str) -> dict[str, Any]:
    _prompt_cache.pop(voice_id, None)
    (VOICES_DIR / f"{voice_id}.wav").unlink(missing_ok=True)
    return {"ok": True, "voice_id": voice_id}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
