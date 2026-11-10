from arq import create_pool
from arq.connections import ArqRedis, RedisSettings

from app.core.config import settings

_pool: ArqRedis | None = None


async def get_queue() -> ArqRedis:
    global _pool
    if _pool is None:
        _pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    return _pool


async def enqueue(task: str, *args, job_id: str | None = None) -> None:
    # A deterministic job_id makes enqueueing idempotent: duplicate submissions are no-ops.
    await (await get_queue()).enqueue_job(task, *args, _job_id=job_id)
