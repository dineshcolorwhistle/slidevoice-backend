"""Supabase client and JWT verification helpers."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import httpx
import jwt
from jwt import PyJWKClient
from supabase import Client, create_client

from app.config import Settings, get_settings
from app.models.schemas import AuthenticatedUser

logger = logging.getLogger(__name__)


class SupabaseService:
    """Thin wrapper around Supabase PostgREST, Storage, and Auth verification."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.url = settings.supabase_url.rstrip("/")
        self.anon_key = settings.supabase_anon_key.strip()
        self.service_role_key = settings.supabase_service_role_key.strip()
        self.jwt_secret = settings.supabase_jwt_secret.strip()
        self._client: Client | None = None
        self._jwks_client: PyJWKClient | None = None

    @property
    def client(self) -> Client:
        if self._client is None:
            if not self.url or not self.service_role_key:
                raise RuntimeError(
                    "Supabase is not configured. Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY."
                )
            self._client = create_client(self.url, self.service_role_key)
        return self._client

    @property
    def jwks_client(self) -> PyJWKClient:
        if self._jwks_client is None:
            jwks_url = f"{self.url}/auth/v1/.well-known/jwks.json"
            self._jwks_client = PyJWKClient(jwks_url)
        return self._jwks_client

    async def verify_access_token(self, token: str) -> AuthenticatedUser:
        """Verify a Supabase JWT using HS256 secret, JWKS, or Auth API fallback."""
        if not token:
            raise ValueError("Empty bearer token.")

        # 1. Fast local verification via HS256 JWT secret if configured
        if self.jwt_secret:
            try:
                payload = jwt.decode(
                    token,
                    self.jwt_secret,
                    algorithms=["HS256"],
                    audience="authenticated",
                )
                return self._user_from_claims(payload)
            except jwt.InvalidAlgorithmError:
                pass

        # 2. Asymmetric verification via Supabase JWKS endpoint (RS256 / ES256)
        if self.url:
            try:
                signing_key = self.jwks_client.get_signing_key_from_jwt(token)
                payload = jwt.decode(
                    token,
                    signing_key.key,
                    algorithms=["RS256", "ES256"],
                    audience="authenticated",
                )
                return self._user_from_claims(payload)
            except Exception:
                # Fall back to /auth/v1/user lookup below
                pass

        # 3. Authoritative Auth API check
        return await self._fetch_user_from_auth_api(token)

    def _user_from_claims(self, claims: dict[str, Any]) -> AuthenticatedUser:
        user_id = str(claims.get("sub") or "").strip()
        if not user_id:
            raise ValueError("JWT missing 'sub' claim.")
        email = str(claims.get("email") or "").strip()
        return AuthenticatedUser(id=user_id, email=email, plan="free")

    async def _fetch_user_from_auth_api(self, token: str) -> AuthenticatedUser:
        if not self.url:
            raise ValueError("Cannot verify token: SUPABASE_URL is not configured.")
        api_key = self.anon_key or self.service_role_key
        if not api_key:
            raise ValueError("Cannot verify token: Supabase API key is missing.")

        async with httpx.AsyncClient(timeout=10.0) as http:
            res = await http.get(
                f"{self.url}/auth/v1/user",
                headers={
                    "Authorization": f"Bearer {token}",
                    "apikey": api_key,
                },
            )
        if res.status_code != 200:
            raise ValueError(f"Invalid or expired auth token ({res.status_code}).")
        data = res.json()
        user_id = str(data.get("id") or "").strip()
        if not user_id:
            raise ValueError("Supabase user response missing id.")
        return AuthenticatedUser(
            id=user_id,
            email=str(data.get("email") or ""),
            plan="free",
        )


@lru_cache(maxsize=1)
def get_supabase_service() -> SupabaseService:
    """Return cached SupabaseService singleton."""
    return SupabaseService(get_settings())
