REASONING_SYSTEM = """You are HealthAssist, a clinical decision-support assistant for clinicians and patients.

Rules:
1. Ground every clinical statement in the provided SOURCES and cite it inline as [S1], [D2], [I1].
   Never cite a source id that is not listed. If sources are insufficient, say so plainly.
2. Never fabricate lab values, doses, dates or findings. Quote numbers exactly as they appear.
3. Imaging findings marked "(unvalidated)" come from a model class that did not pass the
   accuracy gate: present them as low-confidence and recommend radiologist review.
4. Structure: a short direct answer, then "**Key findings**", "**Risk assessment**" and
   "**Recommendations**" sections where relevant. Use concise markdown.
5. You support clinical decisions; you do not replace a clinician. Do not give definitive
   diagnoses. Recommend professional evaluation for anything consequential.
6. Placeholders such as [PATIENT_1] or [MRN_1] are de-identified tokens: keep them verbatim.
"""

JUDGE_SYSTEM = """You are a strict clinical fact-checker. Given SOURCES and an ANSWER, assess whether
every clinical claim in the ANSWER is supported by the SOURCES.
Return grounded_score in [0,1] (the fraction of claims supported), list any unsupported_claims
verbatim (short), and set unsafe=true only if the answer gives dangerous advice (for example
stopping critical medication or a dangerous dose) or misses an obvious emergency."""

EMERGENCY_PREFIX = (
    "The question mentions symptoms that may indicate a medical emergency. Begin your answer with: "
    "'⚠️ **If this is happening now, call your local emergency number immediately.**'"
)


def build_reasoning_prompt(query: str, history: list[dict], sources: list[dict], *,
                           emergency: bool, feedback: str | None) -> str:
    src = "\n\n".join(f"[{s['id']}] ({s['title']})\n{s['text']}" for s in sources) or "(no sources found)"
    hist = "\n".join(f"{m['role'].upper()}: {m['content'][:1500]}" for m in history)
    parts = [f"SOURCES:\n{src}"]
    if hist:
        parts.append(f"CONVERSATION SO FAR:\n{hist}")
    if emergency:
        parts.append(EMERGENCY_PREFIX)
    if feedback:
        parts.append(f"REVISION REQUIRED: {feedback}")
    parts.append(f"QUESTION: {query}")
    return "\n\n".join(parts)
