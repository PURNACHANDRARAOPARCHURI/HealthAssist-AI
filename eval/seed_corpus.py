"""Load the synthetic evaluation records into the running stack, through the same pipeline as a
real upload (object storage -> worker: text extraction, chunking, embedding, clinical extraction).

    docker compose run --rm api python /eval/seed_corpus.py
    docker compose run --rm api python /eval/seed_corpus.py --share-with you@example.com

The patients get MRNs EVAL-1001..EVAL-1012 and double as demo data. Admins see them straight away;
`--share-with` adds a clinician or radiologist account to every care team. Re-running is safe:
existing patients and documents are reused.
"""

import argparse
import asyncio
import hashlib
import json
import secrets
import sys
import uuid
from datetime import date
from pathlib import Path

from sqlalchemy import func, select

from app.core.security import hash_password
from app.db.models import CareTeam, Document, JobStatus, Patient, Role, User
from app.db.session import SessionLocal, engine
from app.services import storage
from app.services.queue import enqueue

DATA = Path(__file__).parent / "datasets"
SERVICE_EMAIL = "eval-loader@healthassist.invalid"  # owns the uploads; nobody can log in as it


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--share-with", action="append", default=[], metavar="EMAIL")
    ap.add_argument("--timeout", type=int, default=900, help="seconds to wait for indexing")
    ap.add_argument("--no-wait", action="store_true", help="queue the documents and return without waiting")
    args = ap.parse_args()

    manifest_path = DATA / "corpus.json"
    if not manifest_path.exists():
        print("Run build_datasets.py first: datasets/corpus.json is missing.")
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    await storage.ensure_bucket()

    queued: list[uuid.UUID] = []
    async with SessionLocal() as db:
        loader = (await db.execute(select(User).where(User.email == SERVICE_EMAIL))).scalar_one_or_none()
        if loader is None:
            loader = User(email=SERVICE_EMAIL, full_name="Evaluation loader", role=Role.clinician,
                          password_hash=hash_password(secrets.token_urlsafe(32)), is_active=False)
            db.add(loader)
            await db.flush()
        members = [loader]
        for email in args.share_with:
            u = (await db.execute(select(User).where(User.email == email.lower()))).scalar_one_or_none()
            if u is None or u.role not in (Role.clinician, Role.radiologist):
                print(f"--share-with {email}: no clinician or radiologist account with that email")
                return 1
            members.append(u)

        for entry in manifest:
            patient = (await db.execute(select(Patient).where(Patient.mrn == entry["mrn"]))).scalar_one_or_none()
            if patient is None:
                patient = Patient(mrn=entry["mrn"], full_name=entry["full_name"], sex=entry["sex"],
                                  dob=date.fromisoformat(entry["dob"]))
                db.add(patient)
                await db.flush()
            for m in members:
                await db.merge(CareTeam(patient_id=patient.id, user_id=m.id))
            for rel in entry["documents"]:
                data = (DATA / rel).read_bytes()
                sha = hashlib.sha256(data).hexdigest()
                doc = (await db.execute(select(Document).where(
                    Document.patient_id == patient.id, Document.sha256 == sha))).scalar_one_or_none()
                if doc is None:
                    doc_id = uuid.uuid4()
                    key = f"documents/{patient.id}/{doc_id}"
                    await storage.put_object(key, data, "text/plain")
                    doc = Document(id=doc_id, patient_id=patient.id, uploaded_by=loader.id,
                                   filename=Path(rel).name, content_type="text/plain", storage_key=key,
                                   sha256=sha, status=JobStatus.queued)
                    db.add(doc)
                if doc.status != JobStatus.completed:
                    doc.status = JobStatus.queued
                    queued.append(doc.id)
        await db.commit()

    for doc_id in queued:
        await enqueue("process_document", str(doc_id), job_id=f"doc:{doc_id}:{uuid.uuid4().hex[:6]}")
    print(f"{len(manifest)} patients ready, {len(queued)} documents queued for indexing")
    if args.no_wait:
        await engine.dispose()
        return 0

    waited = 0
    while queued and waited < args.timeout:
        await asyncio.sleep(5)
        waited += 5
        async with SessionLocal() as db:
            rows = dict((await db.execute(
                select(Document.status, func.count()).where(Document.id.in_(queued))
                .group_by(Document.status))).all())
        done, failed = rows.get(JobStatus.completed, 0), rows.get(JobStatus.failed, 0)
        print(f"  indexed {done}/{len(queued)}" + (f", failed {failed}" if failed else ""), flush=True)
        if done + failed == len(queued):
            break
    else:
        if queued:
            print("Timed out waiting for the workers. Is the worker service running?")
            await engine.dispose()
            return 1

    async with SessionLocal() as db:
        failed_docs = (await db.execute(select(Document.filename, Document.error).where(
            Document.id.in_(queued), Document.status == JobStatus.failed))).all() if queued else []
        missing = (await db.execute(select(func.count()).select_from(Document).where(
            Document.uploaded_by == loader.id, Document.summary.is_(None)))).scalar()
    for name, err in failed_docs:
        print(f"  FAILED {name}: {err}")
    if missing:
        print(f"  note: {missing} documents were indexed without an AI summary (extraction call failed)")
    await engine.dispose()
    return 1 if failed_docs else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
