import operator
from typing import Annotated, Any, TypedDict


def merge_dicts(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


class Plan(TypedDict):
    use_documents: bool
    use_retrieval: bool
    use_imaging: bool
    strong_model: bool
    emergency: bool


class AgentState(TypedDict, total=False):
    # --- inputs ---
    query: str
    history: list[dict]  # [{role, content}]
    patient_id: str | None
    patient_name: str | None
    scope_patient_ids: list[str] | None  # None = unrestricted (admin)
    document_ids: list[str]
    image_ids: list[str]
    auto_context: bool  # documents/images were attached by the server, not chosen by the user
    # --- coordinator ---
    plan: Plan
    # --- parallel specialist outputs (reducers allow concurrent writes) ---
    documents: Annotated[list[dict], operator.add]
    retrieved: Annotated[list[dict], operator.add]
    image_findings: Annotated[list[dict], operator.add]
    # --- reasoning / validation ---
    sources: list[dict]
    answer: str
    model: str
    attempts: int
    feedback: str | None
    validation: dict[str, Any]
    timings: Annotated[dict[str, float], merge_dicts]
