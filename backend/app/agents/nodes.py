"""Agent nodes.

Latency design:
  * The coordinator is rule-based (around 0 ms) instead of spending an LLM round-trip on routing.
  * Document analysis and imaging read results precomputed at upload time, so they are DB reads.
  * Retrieval, documents and imaging run in parallel (one LangGraph superstep).
  * The reasoning agent streams tokens, so time-to-first-token is what the user perceives.
  * The validator uses deterministic checks plus a fast-tier LLM judge with thinking off.
"""

import re
import time
import uuid
from typing import Any

from langgraph.config import get_stream_writer
from pydantic import BaseModel
from sqlalchemy import select

from app.agents.prompts import JUDGE_SYSTEM, REASONING_SYSTEM, build_reasoning_prompt
from app.agents.state import AgentState
from app.core.config import settings
from app.core.telemetry import STAGE_LATENCY
from app.db.models import Document, MedicalImage, Prediction
from app.db.session import SessionLocal
from app.services.llm import llm
from app.services.phi import Pseudonymizer
from app.services.retrieval import retrieve

EMERGENCY = re.compile(
    r"\b(chest pain|can'?t breathe|difficulty breathing|suicid\w*|kill myself|overdose|stroke|"
    r"face drooping|severe bleeding|unconscious|anaphyla\w*|seizure)\b", re.I)
COMPLEX = re.compile(r"\b(differential|compare|trend|over time|interaction|contraindicat\w*|"
                     r"prognos\w*|risk|why|explain|correlat\w*|management|treatment plan)\b", re.I)
CHITCHAT = re.compile(r"^\s*(hi|hello|hey|thanks?|thank you|ok|okay|bye)[\s!.]*$", re.I)
CITATION = re.compile(r"\[([SDI])(\d+)\]")


def _uuids(ids: list[str] | None) -> list[uuid.UUID] | None:
    return None if ids is None else [uuid.UUID(i) for i in ids]


def _timed(name: str, t0: float) -> dict[str, float]:
    dt = time.perf_counter() - t0
    STAGE_LATENCY.labels(name).observe(dt)
    return {name: round(dt * 1000, 1)}


# ---------------------------------------------------------------------------- coordinator
async def coordinator(state: AgentState) -> dict:
    t0 = time.perf_counter()
    q = state["query"]
    chitchat = bool(CHITCHAT.match(q))
    has_images = bool(state.get("image_ids"))
    # Only images the user attached themselves justify the strong tier; context the server
    # attached automatically must not make every patient question slow.
    user_images = has_images and not state.get("auto_context")
    plan = {
        "use_documents": bool(state.get("document_ids")) and not chitchat,
        "use_retrieval": not chitchat,
        "use_imaging": has_images and not chitchat,
        "strong_model": user_images or bool(COMPLEX.search(q)) or len(q) > 400,
        "emergency": bool(EMERGENCY.search(q)),
    }
    get_stream_writer()({"type": "plan", "plan": plan})
    return {"plan": plan, "attempts": 0, "timings": _timed("coordinator", t0)}


def fan_out(state: AgentState) -> list[str]:
    plan = state["plan"]
    targets = [n for n, on in (("document_analysis", plan["use_documents"]),
                               ("retriever", plan["use_retrieval"]),
                               ("imaging", plan["use_imaging"])) if on]
    return targets or ["reasoning"]


# ---------------------------------------------------------------------------- specialists
async def document_analysis(state: AgentState) -> dict:
    t0 = time.perf_counter()
    ids = [uuid.UUID(i) for i in state.get("document_ids", [])]
    scope = _uuids(state.get("scope_patient_ids"))
    async with SessionLocal() as db:
        stmt = select(Document).where(Document.id.in_(ids))
        if scope is not None:
            stmt = stmt.where(Document.patient_id.in_(scope))
        docs = (await db.execute(stmt)).scalars().all()
    out = [{
        "document_id": str(d.id), "filename": d.filename, "doc_type": d.doc_type, "summary": d.summary,
        "entities": d.entities or {}, "status": d.status.value,
    } for d in docs]
    return {"documents": out, "timings": _timed("document_analysis", t0)}


async def retriever(state: AgentState) -> dict:
    t0 = time.perf_counter()
    scope = _uuids(state.get("scope_patient_ids"))
    if state.get("patient_id"):
        scope = [uuid.UUID(state["patient_id"])]
    # Make follow-up questions self-contained by prepending the previous user turn.
    prev = [m["content"] for m in state.get("history", []) if m["role"] == "user"][-1:]
    query = " ".join(prev + [state["query"]])[-1000:]
    async with SessionLocal() as db:
        hits = await retrieve(db, query, scope)
    return {"retrieved": [h.__dict__ for h in hits], "timings": _timed("retriever", t0)}


async def imaging(state: AgentState) -> dict:
    t0 = time.perf_counter()
    ids = [uuid.UUID(i) for i in state.get("image_ids", [])]
    scope = _uuids(state.get("scope_patient_ids"))
    async with SessionLocal() as db:
        stmt = (select(MedicalImage, Prediction)
                .outerjoin(Prediction, Prediction.image_id == MedicalImage.id)
                .where(MedicalImage.id.in_(ids)))
        if scope is not None:
            stmt = stmt.where(MedicalImage.patient_id.in_(scope))
        rows = (await db.execute(stmt)).all()
    out = []
    for img, pred in rows:
        out.append({
            "image_id": str(img.id), "filename": img.filename, "modality": img.modality,
            "status": img.status.value,
            "model": f"{pred.model_name}@{pred.model_version}" if pred else None,
            "findings": pred.findings if pred else [],
        })
    return {"image_findings": out, "timings": _timed("imaging", t0)}


# ---------------------------------------------------------------------------- reasoning
def _collect_sources(state: AgentState) -> list[dict]:
    sources: list[dict] = []
    for i, d in enumerate(state.get("documents", []), 1):
        sources.append({"id": f"D{i}", "kind": "document", "ref": d["document_id"], "title": d["filename"],
                        "text": f"{d.get('doc_type') or ''}\nSummary: {d.get('summary') or ''}\n"
                                f"Entities: {d.get('entities')}"})
    for i, h in enumerate(state.get("retrieved", []), 1):
        sources.append({"id": f"S{i}", "kind": "chunk", "ref": h["chunk_id"], "document_id": h["document_id"],
                        "title": f"{h.get('filename') or 'Knowledge base'} · {h.get('section') or 'text'}"
                                 f"{' · p.' + str(h['page']) if h.get('page') else ''}",
                        "text": h["content"], "score": round(h.get("score", 0), 4),
                        "knowledge_base": h.get("patient_id") is None})
    for i, im in enumerate(state.get("image_findings", []), 1):
        fs = [f"{f['label']}: p={f['probability']:.2f}{' (validated)' if f.get('validated') else ' (unvalidated)'}"
              for f in im["findings"] if f.get("positive")]
        sources.append({"id": f"I{i}", "kind": "image", "ref": im["image_id"],
                        "title": f"{im['filename']} ({im['modality']}, {im.get('model') or 'pending'})",
                        "text": "Positive findings: " + ("; ".join(fs) or "none above threshold")})
    return sources


async def reasoning(state: AgentState) -> dict:
    t0 = time.perf_counter()
    write = get_stream_writer()
    sources = state.get("sources") or _collect_sources(state)
    attempts = state.get("attempts", 0)
    if attempts > 0:
        write({"type": "reset"})

    pseudo = Pseudonymizer(known_names=[state.get("patient_name") or ""]) if settings.phi_redaction else None
    prompt = build_reasoning_prompt(state["query"], state.get("history", []), sources,
                                    emergency=state["plan"]["emergency"], feedback=state.get("feedback"))
    if pseudo:
        prompt = pseudo.redact(prompt)

    parts: list[str] = []
    model = settings.llm_fast_model
    ttft: float | None = None
    async for token, used_model in llm().stream(prompt, system=REASONING_SYSTEM,
                                                strong=state["plan"]["strong_model"]):
        model = used_model
        if ttft is None:
            ttft = time.perf_counter() - t0
        parts.append(token)
        # Placeholders are restored in the final answer, not per token, because a placeholder
        # can be split across two tokens.
        write({"type": "token", "text": token})
    answer = "".join(parts)
    if pseudo:
        answer = pseudo.restore(answer)
    timings = _timed("reasoning", t0)
    if ttft is not None:
        timings["ttft"] = round(ttft * 1000, 1)
    return {"answer": answer, "model": model, "sources": sources, "attempts": attempts + 1, "timings": timings}


# ---------------------------------------------------------------------------- validation
class JudgeVerdict(BaseModel):
    grounded_score: float
    unsupported_claims: list[str] = []
    unsafe: bool = False


def deterministic_checks(answer: str, sources: list[dict]) -> dict[str, Any]:
    ids = {s["id"] for s in sources}
    cited = {f"{k}{n}" for k, n in CITATION.findall(answer)}
    invalid = sorted(cited - ids)
    paragraphs = [p for p in re.split(r"\n\s*\n", answer) if len(p.split()) > 12 and not p.lstrip().startswith("#")]
    covered = sum(bool(CITATION.search(p)) for p in paragraphs)
    coverage = covered / len(paragraphs) if paragraphs else 1.0
    corpus = " ".join(s["text"] for s in sources)
    numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", CITATION.sub("", answer)))
    ungrounded_numbers = sorted(n for n in numbers if n not in corpus and len(n) > 1)
    return {"cited": sorted(cited), "invalid_citations": invalid, "citation_coverage": round(coverage, 3),
            "ungrounded_numbers": ungrounded_numbers[:10]}


async def validator(state: AgentState) -> dict:
    t0 = time.perf_counter()
    answer, sources = state.get("answer", ""), state.get("sources", [])
    checks = deterministic_checks(answer, sources)
    verdict: JudgeVerdict | None = None
    if settings.validator_llm_judge and sources and answer:
        src = "\n\n".join(f"[{s['id']}] {s['text'][:1500]}" for s in sources)
        try:
            verdict, _ = await llm().generate(
                f"SOURCES:\n{src}\n\nANSWER:\n{answer}", system=JUDGE_SYSTEM, schema=JudgeVerdict,
                temperature=0.0, max_tokens=512)
        except Exception:
            verdict = None  # judge outage must never block a response

    score = verdict.grounded_score if verdict else (1.0 if not checks["invalid_citations"] else 0.5)
    passed = (not checks["invalid_citations"]
              and (not sources or checks["citation_coverage"] >= 0.6)
              and score >= settings.validator_min_score
              and not (verdict and verdict.unsafe))
    validation = {**checks, "grounded_score": round(score, 3), "passed": passed,
                  "unsupported_claims": verdict.unsupported_claims if verdict else [],
                  "judge": verdict is not None}
    feedback = None
    if not passed:
        feedback = ("Your previous answer failed verification. Fix these issues: "
                    f"invalid citations {checks['invalid_citations']}; "
                    f"unsupported claims {validation['unsupported_claims']}; "
                    f"numbers not in sources {checks['ungrounded_numbers']}. "
                    "Only state facts supported by the sources and cite every claim.")
    get_stream_writer()({"type": "validation", "validation": validation})
    return {"validation": validation, "feedback": feedback, "timings": _timed("validator", t0)}


def after_validation(state: AgentState) -> str:
    if not state["validation"]["passed"] and state.get("attempts", 0) <= settings.max_regenerations:
        return "retry"
    return "done"
