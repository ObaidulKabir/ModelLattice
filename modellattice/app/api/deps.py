"""Shared FastAPI dependencies: DB session and a minimal API-key check for
write endpoints (Decision C9/C11; real auth is a post-MVP item, Section 17).
There is no default key: with none configured, writes are refused."""
import hmac

from fastapi import Header, HTTPException, status

from app.config import get_settings


def require_write_key(x_api_key: str | None = Header(default=None)) -> str:
    keys = get_settings().write_keys
    if not keys:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="writes are disabled on this server: no API_WRITE_KEYS is set "
                   "(the example key from .env.example works only with ENVIRONMENT=development)",
        )
    if not x_api_key or not any(hmac.compare_digest(x_api_key.encode(), key.encode()) for key in keys):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="missing or invalid X-API-Key")
    return x_api_key
