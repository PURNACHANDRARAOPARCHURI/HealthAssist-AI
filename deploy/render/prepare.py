"""Render start-up tasks in one process, so the heavy imports are paid once on a 0.1-CPU instance:
apply migrations, create the admin (ADMIN_EMAIL / ADMIN_PASSWORD) and, unless DEMO_SEED=false,
create the public demo clinician and queue the synthetic demo patients for indexing. Documents that
are already indexed are skipped, so restarts are cheap.
"""

import asyncio
import os
import sys

from alembic import command
from alembic.config import Config

BACKEND, EVAL = "/app/backend", "/app/eval"


def migrate() -> None:
    os.chdir(BACKEND)
    command.upgrade(Config(f"{BACKEND}/alembic.ini"), "head")


async def accounts() -> None:
    from app.cli import ensure_admin, ensure_user
    from app.core.config import settings
    from app.db.models import Role
    from app.db.session import engine

    try:
        if settings.admin_email and settings.admin_password and settings.admin_password.get_secret_value():
            print("admin:", await ensure_admin(settings.admin_email, settings.admin_password.get_secret_value()))
        if os.getenv("DEMO_SEED", "true") == "true":
            email = os.getenv("DEMO_EMAIL", "demo@example.com")
            password = os.getenv("DEMO_PASSWORD", "HealthAssist-demo")
            print("demo clinician:", await ensure_user(email, password, "Demo Clinician", Role.clinician))
    finally:
        await engine.dispose()  # the seed step runs in a new event loop


async def seed_and_backfill(seed_corpus) -> None:
    """Queue the demo documents, then re-queue any indexed earlier without an AI summary (for example
    because the Gemini quota ran out), so summaries fill in over time."""
    import uuid

    from sqlalchemy import select

    from app.db.models import Document, JobStatus, User
    from app.db.session import SessionLocal, engine
    from app.services.queue import enqueue

    await seed_corpus.main()
    async with SessionLocal() as db:
        missing = (await db.execute(
            select(Document.id).join(User, User.id == Document.uploaded_by).where(
                User.email == seed_corpus.SERVICE_EMAIL, Document.status == JobStatus.completed,
                Document.summary.is_(None)))).scalars().all()
    for doc_id in missing:
        await enqueue("process_document", str(doc_id), job_id=f"doc:{doc_id}:{uuid.uuid4().hex[:6]}")
    if missing:
        print(f"{len(missing)} demo documents re-queued for their AI summary")
    await engine.dispose()


def seed() -> None:
    if os.getenv("DEMO_SEED", "true") != "true":
        return
    sys.path.insert(0, EVAL)
    import build_datasets
    import seed_corpus

    sys.argv = ["build_datasets.py", "--only", "corpus"]
    build_datasets.main()
    sys.argv = ["seed_corpus.py", "--share-with", os.getenv("DEMO_EMAIL", "demo@example.com"), "--no-wait"]
    asyncio.run(seed_and_backfill(seed_corpus))


def main() -> None:
    migrate()
    asyncio.run(accounts())
    try:
        seed()
    except Exception as exc:  # demo data is optional: never block the app from starting
        print(f"demo seed failed: {exc!r}")


if __name__ == "__main__":
    main()
