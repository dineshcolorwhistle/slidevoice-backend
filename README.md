# SlideVoice Backend (FastAPI + Supabase)

Production-ready Python **FastAPI** backend for the **SlideVoice Chrome Extension** (`d:\Projects\chrome_extension`).
Keeps AI keys private on your server, handles Vision script generation, natural TTS synthesis, custom **"Train My Voice"** cloning, SHA-256 caching, rate limiting, and Supabase Auth/Postgres/Storage.

---

## API Contract (Matches Chrome Extension)

| Endpoint | Method | Purpose | Response |
| :--- | :--- | :--- | :--- |
| `/health`, `/api/health` | `GET` | Server readiness & active adapters | `{ "ok": true, ... }` |
| `/api/me` | `GET` | Authenticated user plan & monthly credits | `{ "userId": "...", "creditsRemaining": ... }` |
| `/api/voices` | `GET` | Preset voices (OpenAI / Kokoro) + user's cloned voices | `{ "voices": [{ "id", "name", "desc", "isCloned" }] }` |
| `/api/narrate/script` | `POST` | Vision AI (slide/page screenshot + DOM text → spoken script) + SHA-256 cache | `{ "script": "...", "cached": false }` |
| `/api/tts/speak` | `POST` | Text → audio (`audio/mpeg` or `audio/wav`) for preset or cloned voice + SHA-256 cache | Binary audio (`X-Cache: HIT/MISS`) |
| `/api/voices/clone` | `POST` | Multipart upload (`name`, `consentConfirmed`, `consentText`, `audio`) | `{ "voiceId": "...", "provider": "..." }` |
| `/api/voices/{voiceId}` | `DELETE` | Deletes voice from DB, Storage, and remote cloning provider | `{ "ok": true, "voiceId": "..." }` |

---

## AI Models & Voice Providers

- **Vision → Script (`POST /api/narrate/script`):** OpenAI **`gpt-4o-mini`** (configurable via `OPENAI_VISION_MODEL`). Falls back cleanly to extracted text if `OPENAI_API_KEY` is blank and `ALLOW_LOCAL_TEXT_FALLBACK=true`.
- **Natural Preset Voices (`POST /api/tts/speak`):** OpenAI **`gpt-audio-mini`** (or `gpt-4o-audio-preview`) via Chat Completions Audio (`modalities=["text", "audio"]`, MP3 output) — avoiding legacy `/v1/audio/speech` retirement on Jan 6, 2027.
- **Optional Free CPU Voices:** **`Kokoro-82M`** (`kokoro-onnx`) when `ENABLE_KOKORO=true` and `requirements-kokoro.txt` + model files are installed.
- **Voice Cloning (`CLONING_PROVIDER`):** Pluggable adapter supporting:
  - `local_only` — stores 24kHz WAV + consent metadata locally or in Supabase without external cloning calls yet.
  - `colab_qwen3` — forwards to `colab/qwen3_cloning_server.py` (e.g., Google Colab Free T4 GPU + Cloudflare Tunnel).
  - `fish_audio` — Fish Audio REST API (`POST /model` + `POST /v1/tts`).
  - `fal_ai` — Serverless GPU `Qwen3-TTS` / `F5-TTS` on fal.ai.
  - `cartesia` — Cartesia Instant Voice Cloning + Sonic TTS.
  - `elevenlabs` — ElevenLabs Instant Voice Cloning + Flash TTS.

---

## Project Structure

```text
d:\Projects\slidevoice-backend\
├── app/
│   ├── main.py                      # FastAPI app factory, CORS, router mounting
│   ├── config.py                    # Pydantic Settings loaded from .env
│   ├── deps.py                      # Supabase JWT auth, RPM rate limiter, credit checks
│   ├── models/schemas.py            # Request/response contracts
│   ├── routers/
│   │   ├── health.py                # /health, /api/health, /api/me
│   │   ├── voices.py                # /api/voices, /api/voices/clone, DELETE /api/voices/{id}
│   │   ├── narrate.py               # /api/narrate/script
│   │   └── tts.py                   # /api/tts/speak
│   └── services/
│       ├── prompts.py               # Slide & Webpage Vision prompt builders
│       ├── openai_service.py        # OpenAI Vision + Chat Completions Audio
│       ├── kokoro_service.py        # Optional $0 Kokoro-82M CPU TTS
│       ├── cloning_service.py       # Colab Qwen3 / Fish / fal.ai / Cartesia / ElevenLabs
│       ├── storage_service.py       # Unified Supabase (Postgres+Storage) & local POC store
│       ├── cache_service.py         # SHA-256 script & audio cache
│       └── supabase_client.py       # Supabase SDK + JWT verification
├── colab/qwen3_cloning_server.py    # Free Colab T4 GPU cloning worker (/clone, /tts)
├── supabase/schema.sql              # Tables, RLS policies, credit RPC, Storage buckets
├── deploy/
│   ├── nginx.conf                   # Hostinger VPS Nginx reverse proxy
│   └── Caddyfile                    # Hostinger VPS Caddy auto-HTTPS alternative
├── tests/
│   ├── conftest.py
│   └── test_api_contract.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-kokoro.txt
└── .env.example
```

---

## 1. Local POC Setup (Windows PowerShell)

Requires **Python 3.11+**.

```powershell
cd d:\Projects\slidevoice-backend

# Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Configure environment
Copy-Item .env.example .env
# Edit .env and add your OPENAI_API_KEY (leave AUTH_REQUIRED=false and STORAGE_BACKEND=auto for local POC)

# Start server on http://localhost:8787 (matches extension default)
uvicorn app.main:app --host 0.0.0.0 --port 8787 --reload
```

Verify in Chrome Extension (`d:\Projects\chrome_extension`):
1. Open the SlideVoice Side Panel → **⚙ Settings**.
2. Confirm **Backend API URL** is `http://localhost:8787` and click **Connect & Sync**.
3. Switch **Narrator Mode** to **SlideVoice Backend** and test sentence-by-sentence playback + **Train My Voice**.

---

## 2. Supabase Setup (Production Auth, DB & Storage)

1. Open your Supabase project → **SQL Editor** and run [`supabase/schema.sql`](supabase/schema.sql).
   - Creates `profiles`, `voice_profiles`, `narration_cache`, `usage_logs`, the atomic `consume_user_credits` RPC, and private buckets `voice-samples` & `audio-cache`.
2. In `.env`, fill in:
   - `SUPABASE_URL`
   - `SUPABASE_ANON_KEY`
   - `SUPABASE_SERVICE_ROLE_KEY`
   - `SUPABASE_JWT_SECRET` (optional if using asymmetric JWKS, recommended if project uses HS256)
   - Set `STORAGE_BACKEND=supabase` and `AUTH_REQUIRED=true` for public users.

---

## 3. Free GPU Voice Cloning Worker (Optional POC)

To test **"Train My Voice"** at $0 with `Qwen3-TTS`:
1. Open a Google Colab notebook with a **T4 GPU** runtime and run [`colab/qwen3_cloning_server.py`](colab/qwen3_cloning_server.py) behind a tunnel (e.g. `cloudflared tunnel --url http://127.0.0.1:8000`).
2. In `.env`, set:
   ```env
   CLONING_PROVIDER=colab_qwen3
   CLONING_SERVER_URL=https://your-tunnel.trycloudflare.com
   ```

---

## 4. Deploy to Hostinger VPS

```bash
# On your Hostinger VPS
git clone <your-repo-url> slidevoice-backend
cd slidevoice-backend
cp .env.example .env
# Fill production OPENAI_API_KEY, SUPABASE_*, AUTH_REQUIRED=true, CLONING_PROVIDER, etc.

docker compose up -d --build
```

Then configure HTTPS reverse proxy using [`deploy/nginx.conf`](deploy/nginx.conf) (with Certbot) or [`deploy/Caddyfile`](deploy/Caddyfile) so the extension connects to `https://api.yourdomain.com`.

---

## 5. Run Tests

```powershell
pytest -v
```
