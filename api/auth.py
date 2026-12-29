"""Password auth and role checks for the API.

Two roles. `viewer` is the default and can do everything the public page does:
search companies and read briefs. `analyst` can additionally work the review
queue, approving or correcting briefs that were flagged for human review.

Reading is deliberately left open, so the only thing a login protects is the
ability to change a brief. That keeps the threat model honest: this stops a
casual viewer approving something, it is not a defence against a determined
attacker, and the API is served over plain HTTP in development.

Passwords are bcrypt-hashed. Sessions are stateless JWTs signed with
JWT_SECRET, which has no default -- a fallback secret would make every
deployment forgeable by anyone who read the source.
"""

import datetime as dt
import logging

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from collector.db import get_connection
from collector.settings import settings

log = logging.getLogger(__name__)

ALGORITHM = "HS256"
ROLES = ("viewer", "analyst")

# auto_error=False so a missing header reaches our own handler and produces a
# consistent 401 body, rather than FastAPI's default 403.
_bearer = HTTPBearer(auto_error=False)


# ---------------------------------------------------------------------------
# Passwords
# ---------------------------------------------------------------------------


def hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode(), bcrypt.gensalt()).decode()


def verify_password(plain: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(plain.encode(), hashed.encode())
    except (ValueError, TypeError):
        # A malformed stored hash must read as "wrong password", never as an
        # error the caller might treat as success.
        return False


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------


def create_user(email: str, password: str, role: str = "viewer") -> int:
    """Create a user and return its id. Raises ValueError on a bad role."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    email = email.strip().lower()
    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO app_users (email, password_hash, role)
                       VALUES (%s, %s, %s) RETURNING id""",
                    (email, hash_password(password), role),
                )
                return cur.fetchone()[0]
    finally:
        conn.close()


def get_user(email: str) -> dict | None:
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT id, email, password_hash, role, is_active
                   FROM app_users WHERE email = %s""",
                (email.strip().lower(),),
            )
            row = cur.fetchone()
    finally:
        conn.close()
    if not row:
        return None
    return {
        "id": row[0], "email": row[1], "password_hash": row[2],
        "role": row[3], "is_active": row[4],
    }


def authenticate(email: str, password: str) -> dict | None:
    """Return the user on a correct password, else None.

    The password is verified even when the user does not exist, so the
    response time does not reveal which emails are registered.
    """
    user = get_user(email)
    if user is None:
        verify_password(password, "$2b$12$" + "x" * 53)  # dummy work
        return None
    if not user["is_active"]:
        return None
    if not verify_password(password, user["password_hash"]):
        return None
    return user


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------


def issue_token(user: dict) -> tuple[str, int]:
    """Return (jwt, seconds_until_expiry)."""
    settings.require("auth")
    ttl = dt.timedelta(hours=settings.JWT_TTL_HOURS)
    now = dt.datetime.now(dt.timezone.utc)
    payload = {
        "sub": user["email"],
        "role": user["role"],
        "iat": now,
        "exp": now + ttl,
    }
    return jwt.encode(payload, settings.JWT_SECRET, algorithm=ALGORITHM), int(
        ttl.total_seconds()
    )


def decode_token(token: str) -> dict:
    settings.require("auth")
    return jwt.decode(token, settings.JWT_SECRET, algorithms=[ALGORITHM])


# ---------------------------------------------------------------------------
# FastAPI dependencies
# ---------------------------------------------------------------------------


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> dict:
    """Resolve the caller from the bearer token, or raise 401."""
    if creds is None:
        raise _unauthorized("Not authenticated")
    try:
        claims = decode_token(creds.credentials)
    except jwt.ExpiredSignatureError:
        raise _unauthorized("Session expired, sign in again")
    except jwt.InvalidTokenError:
        raise _unauthorized("Invalid token")
    return {"email": claims.get("sub"), "role": claims.get("role", "viewer")}


def require_analyst(user: dict = Depends(current_user)) -> dict:
    """Gate an endpoint to analysts.

    403 rather than 401: the caller proved who they are, they simply are not
    allowed, and signing in again would not help.
    """
    if user.get("role") != "analyst":
        log.warning("analyst-only endpoint refused for %s", user.get("email"))
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This action requires the analyst role",
        )
    return user
