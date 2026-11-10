import uuid

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import client_ip, current_user
from app.core.config import settings
from app.core.redis import get_redis
from app.core.security import create_access_token, digest, hash_password, new_refresh_token, verify_password
from app.db.models import Role, User
from app.db.session import get_db
from app.schemas import LoginIn, RegisterIn, TokenOut, UserOut
from app.services.audit import audit

router = APIRouter()
REFRESH_COOKIE = "ha_refresh"
_DUMMY_HASH = hash_password("timing-equaliser-not-a-real-password")


async def _issue(response: Response, user: User) -> TokenOut:
    token, token_digest = new_refresh_token()
    ttl = settings.refresh_token_ttl_days * 86400
    await get_redis().set(f"rt:{token_digest}", str(user.id), ex=ttl)
    response.set_cookie(REFRESH_COOKIE, token, max_age=ttl, httponly=True, secure=settings.cookie_secure,
                        samesite="strict", path=f"{settings.api_prefix}/auth")
    return TokenOut(access_token=create_access_token(user.id, user.role.value),
                    expires_in=settings.access_token_ttl_min * 60)


@router.post("/register", response_model=UserOut, status_code=201)
async def register(body: RegisterIn, db: AsyncSession = Depends(get_db)):
    # Privileged roles should be verified out-of-band (credential check) before activation in prod.
    user = User(email=body.email.lower(), password_hash=hash_password(body.password),
                full_name=body.full_name, role=Role(body.role))
    db.add(user)
    try:
        await db.commit()
    except IntegrityError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, "Email already registered") from exc
    await db.refresh(user)
    return user


@router.post("/login", response_model=TokenOut)
async def login(body: LoginIn, request: Request, response: Response, db: AsyncSession = Depends(get_db)):
    ip = client_ip(request) or "unknown"
    redis = get_redis()
    lock_key = f"login_fail:{body.email.lower()}"
    if int(await redis.get(lock_key) or 0) >= 5:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many attempts; try again in 15 minutes")

    user = (await db.execute(select(User).where(User.email == body.email.lower()))).scalar_one_or_none()
    # Verify against a dummy hash when the user is missing, so timing does not reveal which emails exist.
    ok = verify_password(body.password, user.password_hash if user else _DUMMY_HASH)
    if not user or not ok or not user.is_active:
        await redis.incr(lock_key)
        await redis.expire(lock_key, 900)
        await audit(db, user.id if user else None, "login_failed", "user", ip=ip)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid credentials")
    await redis.delete(lock_key)
    await audit(db, user.id, "login", "user", user.id, ip=ip)
    return await _issue(response, user)


@router.post("/refresh", response_model=TokenOut)
async def refresh(response: Response, db: AsyncSession = Depends(get_db),
                  ha_refresh: str | None = Cookie(default=None)):
    if not ha_refresh:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "No refresh token")
    # Rotation: each refresh token can be used exactly once (GETDEL is atomic).
    user_id = await get_redis().getdel(f"rt:{digest(ha_refresh)}")
    if not user_id:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Refresh token invalid or reused")
    user = await db.get(User, uuid.UUID(user_id))
    if not user or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "User inactive")
    return await _issue(response, user)


@router.post("/logout", status_code=204)
async def logout(response: Response, ha_refresh: str | None = Cookie(default=None)):
    if ha_refresh:
        await get_redis().delete(f"rt:{digest(ha_refresh)}")
    response.delete_cookie(REFRESH_COOKIE, path=f"{settings.api_prefix}/auth")


@router.get("/me", response_model=UserOut)
async def me(user: User = Depends(current_user)):
    return user
