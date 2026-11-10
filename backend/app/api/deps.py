import time
import uuid

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import or_, select, true
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.redis import get_redis
from app.core.security import decode_access_token, has_permission
from app.db.models import CareTeam, Patient, Role, User
from app.db.session import get_db

_bearer = HTTPBearer(auto_error=False)


async def current_user(creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
                       db: AsyncSession = Depends(get_db)) -> User:
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated",
                            headers={"WWW-Authenticate": "Bearer"})
    try:
        payload = decode_access_token(creds.credentials)
    except jwt.PyJWTError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token") from exc
    user = await db.get(User, uuid.UUID(payload["sub"]))
    if user is None or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "User inactive")
    return user


def require(perm: str):
    async def _dep(user: User = Depends(current_user)) -> User:
        if not has_permission(user.role.value, perm):
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Missing permission: {perm}")
        return user

    return _dep


async def rate_limit(request: Request, user: User = Depends(current_user)) -> User:
    """Fixed-window limiter in Redis, shared by every API replica."""
    window = int(time.time() // 60)
    key = f"rl:{user.id}:{window}"
    redis = get_redis()
    async with redis.pipeline(transaction=True) as p:
        count, _ = await p.incr(key).expire(key, 70).execute()
    if count > settings.rate_limit_per_min:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Rate limit exceeded",
                            headers={"Retry-After": str(60 - int(time.time()) % 60)})
    return user


async def accessible_patient_ids(db: AsyncSession, user: User) -> list[uuid.UUID] | None:
    """None = unrestricted. An empty list = knowledge base only."""
    if user.role == Role.admin:
        return None
    if user.role == Role.researcher:
        return []
    if user.role == Role.patient:
        rows = await db.execute(select(Patient.id).where(Patient.owner_user_id == user.id))
    else:
        rows = await db.execute(select(CareTeam.patient_id).where(CareTeam.user_id == user.id))
    return list(rows.scalars().all())


async def ensure_patient_access(db: AsyncSession, user: User, patient_id: uuid.UUID) -> Patient:
    patient = await db.get(Patient, patient_id)
    if patient is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Patient not found")
    scope = await accessible_patient_ids(db, user)
    if scope is not None and patient_id not in scope:
        # 404 rather than 403, so the endpoint does not reveal that the record exists.
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Patient not found")
    return patient


def patient_scope_filter(column, scope: list[uuid.UUID] | None, include_kb: bool = False):
    if scope is None:
        return true()
    return or_(column.in_(scope), column.is_(None)) if include_kb else column.in_(scope)


def client_ip(request: Request) -> str | None:
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else None)
