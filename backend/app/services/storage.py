"""S3-compatible object storage. PHI files never get public URLs; they stream through the
authenticated, audited API instead."""

from collections.abc import AsyncIterator

import aioboto3
from botocore.config import Config

from app.core.config import settings

_session = aioboto3.Session()
_cfg = Config(retries={"max_attempts": 4, "mode": "adaptive"}, s3={"addressing_style": "path"})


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
    async with _client() as s3:
        try:
            await s3.head_bucket(Bucket=settings.s3_bucket)
        except Exception:
            await s3.create_bucket(Bucket=settings.s3_bucket)


async def put_object(key: str, data: bytes, content_type: str) -> None:
    extra = {"ServerSideEncryption": settings.s3_sse} if settings.s3_sse else {}
    async with _client() as s3:
        await s3.put_object(Bucket=settings.s3_bucket, Key=key, Body=data, ContentType=content_type, **extra)


async def get_object(key: str) -> bytes:
    async with _client() as s3:
        obj = await s3.get_object(Bucket=settings.s3_bucket, Key=key)
        return await obj["Body"].read()


async def delete_object(key: str) -> None:
    async with _client() as s3:
        await s3.delete_object(Bucket=settings.s3_bucket, Key=key)


async def stream_object(key: str, chunk_size: int = 1 << 16) -> AsyncIterator[bytes]:
    async with _client() as s3:
        obj = await s3.get_object(Bucket=settings.s3_bucket, Key=key)
        async for chunk in obj["Body"].iter_chunks(chunk_size):
            yield chunk
