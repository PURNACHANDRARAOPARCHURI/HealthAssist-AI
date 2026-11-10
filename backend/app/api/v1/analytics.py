from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import accessible_patient_ids, require
from app.db.models import Role, User
from app.db.session import get_db

router = APIRouter()


@router.get("/overview")
async def overview(user: User = Depends(require("analytics:read")), db: AsyncSession = Depends(get_db)):
    """Aggregate-only metrics: no row-level PHI is returned, so researchers may use this endpoint."""
    scope = await accessible_patient_ids(db, user)
    unrestricted = scope is None or user.role == Role.researcher
    pf = "TRUE" if unrestricted else "patient_id = ANY(:pids)"
    params = {} if unrestricted else {"pids": scope}

    docs = (await db.execute(text(
        f"SELECT status::text, count(*) FROM documents WHERE {pf} GROUP BY status"), params)).all()
    imgs = (await db.execute(text(
        f"SELECT status::text, count(*) FROM medical_images WHERE {pf} GROUP BY status"), params)).all()
    patients = (await db.execute(text(
        f"SELECT count(*) FROM patients WHERE {'TRUE' if unrestricted else 'id = ANY(:pids)'}"), params)).scalar()
    findings = (await db.execute(text(f"""
        SELECT f->>'label' AS label, count(*) AS n
        FROM predictions p JOIN medical_images i ON i.id = p.image_id,
             jsonb_array_elements(p.findings) f
        WHERE (f->>'positive')::boolean AND {pf.replace('patient_id', 'i.patient_id')}
        GROUP BY 1 ORDER BY 2 DESC LIMIT 10"""), params)).all()
    conv_filter = "TRUE" if user.role == Role.admin else "c.user_id = :uid"
    latency = (await db.execute(text(f"""
        SELECT count(*) AS n,
               percentile_cont(0.5) WITHIN GROUP (ORDER BY (m.meta->>'latency_ms')::float) AS p50,
               percentile_cont(0.95) WITHIN GROUP (ORDER BY (m.meta->>'latency_ms')::float) AS p95,
               percentile_cont(0.5) WITHIN GROUP (ORDER BY (m.meta->'timings'->>'ttft')::float) AS ttft_p50,
               avg(CASE WHEN (m.meta->'validation'->>'passed')::boolean THEN 1.0 ELSE 0.0 END) AS pass_rate,
               avg((m.meta->'validation'->>'grounded_score')::float) AS grounded
        FROM messages m JOIN conversations c ON c.id = m.conversation_id
        WHERE m.role = 'assistant' AND m.created_at > now() - interval '7 days' AND {conv_filter}"""),
        {} if user.role == Role.admin else {"uid": user.id})).one()
    daily = (await db.execute(text(f"""
        SELECT date_trunc('day', created_at)::date AS day, count(*) FROM documents
        WHERE created_at > now() - interval '14 days' AND {pf} GROUP BY 1 ORDER BY 1"""), params)).all()

    def r(v):
        return round(float(v), 3) if v is not None else None

    return {
        "patients": patients,
        "documents": {s: n for s, n in docs},
        "images": {s: n for s, n in imgs},
        "top_findings": [{"label": label, "count": n} for label, n in findings],
        "chat": {"answers_7d": latency.n, "latency_p50_ms": r(latency.p50), "latency_p95_ms": r(latency.p95),
                 "ttft_p50_ms": r(latency.ttft_p50), "validation_pass_rate": r(latency.pass_rate),
                 "grounded_score": r(latency.grounded)},
        "documents_daily": [{"day": d.isoformat(), "count": n} for d, n in daily],
    }
