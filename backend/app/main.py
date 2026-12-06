import asyncio
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import ORJSONResponse
from sqlalchemy import text

from app.api.v1 import router as v1
from app.core.config import settings
from app.core.logging import configure_logging, log, request_id_var
from app.core.redis import close_redis, get_redis
from app.core.telemetry import setup_telemetry
from app.db.session import engine
from app.services import storage
from app.services.model_clients import close_http


@asynccontextmanager
async def lifespan(_: FastAPI):
    configure_logging(settings.log_level)
    await storage.ensure_bucket()
    worker = None
    if settings.inline_worker:
        # Hosts without background workers: process the arq queue inside the API process.
        from arq.worker import create_worker

        from app.workers.main import WorkerSettings

        worker = create_worker(WorkerSettings, max_jobs=settings.inline_worker_max_jobs, handle_signals=False)
        worker_task = asyncio.create_task(worker.async_run())
    log.info("startup", env=settings.env, inline_worker=settings.inline_worker)
    yield
    if worker is not None:
        await worker.close()
        worker_task.cancel()
    await close_http()
    await close_redis()
    await engine.dispose()


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    default_response_class=ORJSONResponse,
    lifespan=lifespan,
    docs_url="/api/docs" if settings.env != "prod" else None,
    openapi_url="/api/openapi.json" if settings.env != "prod" else None,
)
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex
    request_id_var.set(rid)
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
    if not request.url.path.endswith("/stream"):
        log.info("http", method=request.method, path=request.url.path, status=response.status_code,
                 ms=round((time.perf_counter() - t0) * 1000, 1))
    return response


@app.get("/healthz", include_in_schema=False)
async def healthz():
    return {"status": "ok"}


@app.get("/readyz", include_in_schema=False)
async def readyz():
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
    await get_redis().ping()
    return {"status": "ready"}


app.include_router(v1, prefix=settings.api_prefix)
setup_telemetry(app)
