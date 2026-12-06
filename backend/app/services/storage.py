"""Object storage for uploaded files. PHI files never get public URLs; they stream through the
authenticated, audited API instead.

STORAGE_BACKEND=s3 (default) uses any S3-compatible store. STORAGE_BACKEND=postgres keeps files in
the `blobs` table, for small single-service deployments that have no object store.
"""

from collections.abc import AsyncIterator

import aioboto3
from botocore.config import Config
from sqlalchemy import text

from app.core.config import settings
from app.db.session import engine

_session = aioboto3.Session()
_cfg = Config(retries={"max_attempts": 4, "mode": "adaptive"}, s3={"addressing_style": "path"})


def _pg() -> bool:
    return settings.storage_backend == "postgres"


def _client():
    return _session.client(
        "s3",
        endpoint_url=settings.s3_endpoint,
        aws_access_key_id=settings.s3_access_key.get_secret_value(),
        aws_secret_access_key=settings.s3_secret_key.get_secret_value(),
        region_name=settings.s3_region,
        config=_cfg,
    )


async def ensure_bucket() -> None:
    if _pg():
        return  # the blobs table is created by migration 0002
    async with _client() as s3:
        try:
            await s3.head_bucket(Bucket=settings.s3_bucket)
        except Exception:
            await s3.create_bucket(Bucket=settings.s3_bucket)


async def put_object(key: str, data: bytes, content_type: str) -> None:
    if _pg():
        async with engine.begin() as conn:
            await conn.execute(text(
                "INSERT INTO blobs (key, content_type, data) VALUES (:key, :ct, :data) "
                "ON CONFLICT (key) DO UPDATE SET content_type = EXCLUDED.content_type, data = EXCLUDED.data"),
                {"key": key, "ct": content_type, "data": data})
        return
    extra = {"ServerSideEncryption": settings.s3_sse} if settings.s3_sse else {}
    async with _client() as s3:
        await s3.put_object(Bucket=settings.s3_bucket, Key=key, Body=data, ContentType=content_type, **extra)


async def get_object(key: str) -> bytes:
    if _pg():
        async with engine.connect() as conn:
            data = (await conn.execute(text("SELECT data FROM blobs WHERE key = :key"), {"key": key})).scalar()
        if data is None:
            raise FileNotFoundError(key)
        return bytes(data)
    async with _client() as s3:
        obj = await s3.get_object(Bucket=settings.s3_bucket, Key=key)
        return await obj["Body"].read()


async def delete_object(key: str) -> None:
    if _pg():
        async with engine.begin() as conn:
            await conn.execute(text("DELETE FROM blobs WHERE key = :key"), {"key": key})
        return
    async with _client() as s3:
        await s3.delete_object(Bucket=settings.s3_bucket, Key=key)


async def stream_object(key: str, chunk_size: int = 1 << 16) -> AsyncIterator[bytes]:
    if _pg():
        data = await get_object(key)
        for i in range(0, len(data), chunk_size):
            yield data[i : i + chunk_size]
        return
    async with _client() as s3:
        obj = await s3.get_object(Bucket=settings.s3_bucket, Key=key)
        async for chunk in obj["Body"].iter_chunks(chunk_size):
            yield chunk
