"""FastAPI dependencies for authentication, rate limiting, and credit quotas."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import Settings, get_settings
from app.models.schemas import AuthenticatedUser
from app.services.storage_service import StorageBackend
from app.services.supabase_client import get_supabase_service

POC_USER_ID = "00000000-0000-0000-0000-000000000000"
_bearer_scheme = HTTPBearer(auto_error=False)


class SlidingWindowRateLimiter:
    """Thread-safe in-memory RPM rate limiter keyed by user ID or client IP."""

    def __init__(self) -> None:
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit_rpm: int) -> None:
        if limit_rpm <= 0:
            return
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._buckets[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= limit_rpm:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"Rate limit exceeded ({limit_rpm} requests/min). Please wait a moment.",
                )
            q.append(now)

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


rate_limiter = SlidingWindowRateLimiter()


async def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> AuthenticatedUser:
    """Resolve authenticated user via Supabase JWT, or POC user when AUTH_REQUIRED=false."""
    token = credentials.credentials.strip() if credentials and credentials.credentials else ""

    if token and (settings.auth_required or settings.supabase_configured):
        try:
            sb = get_supabase_service()
            user = await sb.verify_access_token(token)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Authentication failed: {exc}",
            ) from exc
    elif settings.auth_required:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authorization Bearer token is required.",
        )
    else:
        user = AuthenticatedUser(
            id=POC_USER_ID,
            email="poc@local.dev",
            plan="poc",
            is_anonymous_poc=True,
        )

    client_host = request.client.host if request.client else "unknown"
    rate_key = user.id if not user.is_anonymous_poc else f"ip:{client_host}"
    rate_limiter.check(rate_key, settings.rate_limit_rpm)
    return user


def consume_credits_or_402(
    *,
    storage: StorageBackend,
    user: AuthenticatedUser,
    cost: int,
) -> dict[str, int | str]:
    """Check and deduct monthly user credits atomically, raising 402 if exhausted."""
    allowed, info = storage.consume_credits(user.id, user.email, cost)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=(
                f"Monthly credit limit reached ({info['credits_used']}/{info['credits_limit']}). "
                "Upgrade plan or wait for monthly reset."
            ),
        )
    return info
