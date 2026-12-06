"""Streaming chat endpoint (Server-Sent Events).

Event types sent to the client:
  plan        the coordinator's routing decision
  agent       a specialist agent finished (drives the live agent-progress UI)
  token       an answer token from the reasoning agent
  reset       the validator rejected the draft and regeneration started
  validation  grounding and safety verdict
  done        final payload with citations, timings and message id
  error       the run failed
"""

import time
import uuid

import orjson
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sse_starlette.sse import EventSourceResponse

from app.agents.graph import build_graph
from app.api.deps import accessible_patient_ids, client_ip, ensure_patient_access, rate_limit, require
from app.core.config import settings
from app.core.logging import log
from app.core.telemetry import STAGE_LATENCY
from app.db.models import Conversation, Document, JobStatus, MedicalImage, Message, User
from app.db.session import SessionLocal, get_db
from app.schemas import ChatIn, ConversationOut, MessageOut
from app.services.audit import audit

router = APIRouter()
DISCLAIMER = ("AI-generated clinical decision support. Verify with a qualified clinician before acting.")


def _ev(event: str, data: dict) -> dict:
    return {"event": event, "data": orjson.dumps(data).decode()}


@router.post("/chat/stream")
async def chat_stream(body: ChatIn, request: Request, user: User = Depends(require("chat:use")),
                      _: User = Depends(rate_limit), db: AsyncSession = Depends(get_db)):
    scope = await accessible_patient_ids(db, user)
    patient_name = None
    if body.patient_id:
        patient_name = (await ensure_patient_access(db, user, body.patient_id)).full_name

    if body.conversation_id:
        conv = await db.get(Conversation, body.conversation_id)
        if conv is None or conv.user_id != user.id:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    else:
        conv = Conversation(user_id=user.id, patient_id=body.patient_id, title=body.message[:80])
        db.add(conv)
        await db.flush()

    # A patient-scoped question with nothing attached still gets that patient's latest structured
    # results (document summaries, lab flags, imaging findings), not only retrieved text chunks.
    document_ids, image_ids = list(body.document_ids), list(body.image_ids)
    auto_context = bool(body.patient_id) and not document_ids and not image_ids
    if auto_context:
        document_ids = list((await db.execute(
            select(Document.id).where(Document.patient_id == body.patient_id,
                                      Document.status == JobStatus.completed)
            .order_by(Document.created_at.desc()).limit(5))).scalars().all())
        image_ids = list((await db.execute(
            select(MedicalImage.id).where(MedicalImage.patient_id == body.patient_id,
                                          MedicalImage.status == JobStatus.completed)
            .order_by(MedicalImage.created_at.desc()).limit(3))).scalars().all())

    history_rows = (await db.execute(
        select(Message).where(Message.conversation_id == conv.id)
        .order_by(Message.created_at.desc()).limit(settings.history_turns * 2))).scalars().all()
    history = [{"role": m.role, "content": m.content} for m in reversed(history_rows)]
    db.add(Message(conversation_id=conv.id, role="user", content=body.message,
                   meta={"document_ids": [str(d) for d in body.document_ids],
                         "image_ids": [str(i) for i in body.image_ids]}))
    await audit(db, user.id, "chat", "conversation", conv.id, ip=client_ip(request),
                meta={"patient_id": str(body.patient_id) if body.patient_id else None}, commit=False)
    await db.commit()

    state = {
        "query": body.message,
        "history": history,
        "patient_id": str(body.patient_id) if body.patient_id else None,
        "patient_name": patient_name,
        "scope_patient_ids": None if scope is None else [str(p) for p in scope],
        "document_ids": [str(d) for d in document_ids],
        "image_ids": [str(i) for i in image_ids],
        "auto_context": auto_context,
    }
    conv_id = conv.id

    async def events():
        t0 = time.perf_counter()
        final: dict = {}
        yield _ev("meta", {"conversation_id": str(conv_id)})
        try:
            async for mode, chunk in build_graph().astream(state, stream_mode=["custom", "updates"]):
                if await request.is_disconnected():
                    log.info("chat.client_disconnected", conversation_id=str(conv_id))
                    return
                if mode == "custom":
                    yield _ev(chunk["type"], chunk)
                else:
                    for node, update in chunk.items():
                        if update:
                            final.update({k: v for k, v in update.items() if k != "timings"})
                            final.setdefault("timings", {}).update(update.get("timings", {}))
                        yield _ev("agent", {"node": node, "timing_ms": (update or {}).get("timings", {})})
        except Exception as exc:
            log.exception("chat.failed", error=str(exc))
            yield _ev("error", {"message": "The assistant is temporarily unavailable. Please retry."})
            return

        total_ms = round((time.perf_counter() - t0) * 1000, 1)
        STAGE_LATENCY.labels("chat_total").observe(total_ms / 1000)
        sources = final.get("sources", [])
        cited = set(final.get("validation", {}).get("cited", []))
        citations = [{k: s.get(k) for k in ("id", "kind", "ref", "document_id", "title", "score", "knowledge_base")}
                     | {"snippet": s["text"][:400]} for s in sources if s["id"] in cited]
        meta = {"model": final.get("model"), "latency_ms": total_ms, "timings": final.get("timings", {}),
                "validation": final.get("validation"), "plan": final.get("plan"), "disclaimer": DISCLAIMER}
        async with SessionLocal() as s:
            msg = Message(conversation_id=conv_id, role="assistant", content=final.get("answer", ""),
                          citations=citations, meta=meta)
            s.add(msg)
            await s.commit()
            msg_id = str(msg.id)
        yield _ev("done", {"message_id": msg_id, "answer": final.get("answer", ""),
                           "citations": citations, **meta})

    return EventSourceResponse(events(), ping=15, headers={"X-Accel-Buffering": "no"})


@router.get("/conversations", response_model=list[ConversationOut])
async def conversations(user: User = Depends(rate_limit), db: AsyncSession = Depends(get_db)):
    stmt = (select(Conversation).where(Conversation.user_id == user.id)
            .order_by(Conversation.created_at.desc()).limit(50))
    return (await db.execute(stmt)).scalars().all()


@router.get("/conversations/{conv_id}/messages", response_model=list[MessageOut])
async def messages(conv_id: uuid.UUID, user: User = Depends(rate_limit), db: AsyncSession = Depends(get_db)):
    conv = await db.get(Conversation, conv_id)
    if conv is None or conv.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    stmt = select(Message).where(Message.conversation_id == conv_id).order_by(Message.created_at)
    return (await db.execute(stmt)).scalars().all()


@router.delete("/conversations/{conv_id}", status_code=204)
async def delete_conversation(conv_id: uuid.UUID, user: User = Depends(rate_limit),
                              db: AsyncSession = Depends(get_db)):
    conv = await db.get(Conversation, conv_id)
    if conv is None or conv.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    await db.delete(conv)
    await db.commit()
