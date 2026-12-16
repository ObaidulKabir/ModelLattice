"""Login for the admin pages (/admin/*). Standard library only.

- One shared password from the ADMIN_PASSWORD env var. If it is unset,
  every /admin route returns 404 - the admin surface simply doesn't exist.
- The session is an HMAC-signed cookie "<expiry>.<signature>", keyed from
  the password itself, so changing the password logs everyone out. It is
  HttpOnly, SameSite=Strict and Secure outside development.
- Every state-changing form carries a CSRF token derived from the session.
- One shared password means no individual identities: jobs record the
  requesting IP, not a person. Named as a limitation in the README.
"""
import hashlib
import hmac
import time

from fastapi import HTTPException, Request, status

from app.config import get_settings

COOKIE = "ml_admin"
SESSION_SECONDS = 12 * 3600
FAILED_LOGIN_DELAY_S = 1.0


def admin_enabled() -> bool:
    return bool(get_settings().admin_password)


def _key() -> bytes:
    return hashlib.sha256(b"modellattice-admin-session:" + get_settings().admin_password.encode("utf-8")).digest()


def _sign(message: str) -> str:
    return hmac.new(_key(), message.encode("utf-8"), hashlib.sha256).hexdigest()


def check_password(candidate: str) -> bool:
    ok = hmac.compare_digest(candidate.encode("utf-8"), get_settings().admin_password.encode("utf-8"))
    if not ok:
        time.sleep(FAILED_LOGIN_DELAY_S)  # slow down guessing
    return ok


def new_session(now: float | None = None) -> str:
    expiry = int((now or time.time()) + SESSION_SECONDS)
    return f"{expiry}.{_sign(str(expiry))}"


def session_valid(cookie: str | None, now: float | None = None) -> bool:
    if not cookie or "." not in cookie or not admin_enabled():
        return False
    expiry, sig = cookie.split(".", 1)
    if not expiry.isdigit() or not hmac.compare_digest(sig, _sign(expiry)):
        return False
    return int(expiry) > (now or time.time())


def csrf_token(cookie: str) -> str:
    return _sign(f"csrf:{cookie}")[:32]


def csrf_valid(cookie: str | None, token: str | None) -> bool:
    return bool(cookie and token) and hmac.compare_digest(csrf_token(cookie), token)


def cookie_kwargs() -> dict:
    return {
        "httponly": True, "samesite": "strict", "max_age": SESSION_SECONDS, "path": "/admin",
        "secure": get_settings().environment != "development",
    }


def require_admin(request: Request) -> str:
    """FastAPI dependency: the session cookie, or 404 (admin disabled) /
    303 to the login page (not logged in)."""
    if not admin_enabled():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    cookie = request.cookies.get(COOKIE)
    if not session_valid(cookie):
        raise HTTPException(status_code=status.HTTP_303_SEE_OTHER, headers={"Location": "/admin/login"})
    return cookie
