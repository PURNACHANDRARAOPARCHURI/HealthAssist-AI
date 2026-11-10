import hashlib
import secrets
import uuid
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError

from app.core.config import settings

# Argon2id (OWASP-recommended; memory-hard, stronger than bcrypt against GPU cracking)
_hasher = PasswordHasher()


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except VerifyMismatchError:
        return False


def create_access_token(user_id: uuid.UUID, role: str) -> str:
    now = datetime.now(UTC)
    payload = {
        "sub": str(user_id),
        "role": role,
        "type": "access",
        "iat": now,
        "exp": now + timedelta(minutes=settings.access_token_ttl_min),
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(payload, settings.jwt_secret.get_secret_value(), algorithm=settings.jwt_alg)


def decode_access_token(token: str) -> dict:
    payload = jwt.decode(token, settings.jwt_secret.get_secret_value(), algorithms=[settings.jwt_alg])
    if payload.get("type") != "access":
        raise jwt.InvalidTokenError("wrong token type")
    return payload


def new_refresh_token() -> tuple[str, str]:
    """Return (opaque token for the client, sha256 digest to store server-side)."""
    token = secrets.token_urlsafe(48)
    return token, hashlib.sha256(token.encode()).hexdigest()


def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# ---------------------------------------------------------------------------
# RBAC: least privilege. Researchers get aggregates and the knowledge base, never raw PHI.
# ---------------------------------------------------------------------------
PERMISSIONS: dict[str, set[str]] = {
    "patient": {"records:read_own", "chat:use", "documents:upload_own"},
    "clinician": {"records:read", "records:write", "chat:use", "documents:upload", "images:upload",
                  "analytics:read"},
    "radiologist": {"records:read", "chat:use", "images:upload", "images:review", "analytics:read"},
    "researcher": {"chat:use", "analytics:read", "knowledge:read"},
    "admin": {"*"},
}


def has_permission(role: str, perm: str) -> bool:
    perms = PERMISSIONS.get(role, set())
    return "*" in perms or perm in perms
