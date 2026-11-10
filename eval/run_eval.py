"""Benchmark harness and release gate.

Run inside the API container, which has the app package and network access to the models:
    docker compose run --rm api python /eval/run_eval.py --suite all
Each suite reads eval/datasets/<suite>.jsonl (imaging reads a CSV); see eval/datasets/README.md.
Results go to eval/results/report.json. The imaging per-class AUROCs are also written to
eval/results/imaging.json, which the inference service reads to decide which findings count
as `validated`.
"""

import argparse
import asyncio
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).parent
DATA = ROOT / "datasets"
RESULTS = ROOT / "results"
GATES = yaml.safe_load((ROOT / "thresholds.yaml").read_text())


def jsonl(name: str) -> list[dict]:
    path = DATA / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def p95(xs: list[float]) -> float:
    return float(np.percentile(xs, 95)) if xs else 0.0


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def auroc(y: np.ndarray, s: np.ndarray) -> float | None:
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    if pos == 0 or neg == 0:
        return None
    ranks = np.empty(len(s))
    ranks[np.argsort(s, kind="mergesort")] = np.arange(1, len(s) + 1)
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


# ----------------------------------------------------------------------------- suites
async def suite_ocr() -> dict:
    from app.services.ocr import extract_text

    rows = jsonl("ocr")
    errs = chars = 0
    for r in rows:
        data = (DATA / r["file"]).read_bytes()
        ctype = "application/pdf" if r["file"].endswith(".pdf") else "image/png"
        pred = " ".join(p.text for p in extract_text(data, ctype)).split()
        ref = r["text"].split()
        errs += levenshtein(" ".join(pred), " ".join(ref))
        chars += len(" ".join(ref))
    return {"n": len(rows), "char_accuracy": 1 - errs / chars if chars else None}


async def suite_retrieval() -> dict:
    from app.db.session import SessionLocal
    from app.services.retrieval import retrieve

    rows = jsonl("retrieval")
    hits_at_10, rr, lat = 0, [], []
    for r in rows:
        async with SessionLocal() as db:
            t0 = time.perf_counter()
            res = await retrieve(db, r["query"], None, top_n=10)
            lat.append((time.perf_counter() - t0) * 1000)
        needles = [n.lower() for n in r["relevant_contains"]]
        rank = next((i for i, h in enumerate(res, 1) if any(n in h.content.lower() for n in needles)), None)
        hits_at_10 += rank is not None
        rr.append(1 / rank if rank else 0.0)
    n = len(rows)
    return {"n": n, "recall_at_10": hits_at_10 / n if n else None, "mrr": float(np.mean(rr)) if rr else None,
            "latency_p95_ms": p95(lat)}


async def suite_extraction() -> dict:
    from app.services.extraction import extract_clinical

    tp = fp = fn = 0
    rows = jsonl("extraction")
    for r in rows:
        out = (await extract_clinical(r["text"])).model_dump()
        for field, expected in r["expected"].items():
            pred = {str(x).lower() for x in out.get(field, [])}
            gold = {x.lower() for x in expected}
            matched = {g for g in gold if any(g in p or p in g for p in pred)}
            tp += len(matched)
            fn += len(gold - matched)
            fp += max(0, len(pred) - len(matched))
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    return {"n": len(rows), "micro_f1": 2 * prec * rec / (prec + rec) if prec + rec else None}


async def suite_llm_qa(strong: bool) -> dict:
    from pydantic import BaseModel

    from app.services.llm import llm

    class Answer(BaseModel):
        answer: str

    rows = jsonl("llm_qa")
    correct, lat = 0, []
    sem = asyncio.Semaphore(8)

    async def one(r):
        nonlocal correct
        opts = "\n".join(f"{k}. {v}" for k, v in r["options"].items())
        async with sem:
            t0 = time.perf_counter()
            out, _ = await llm().generate(f"{r['question']}\n\n{opts}\n\nReturn only the option letter.",
                                          schema=Answer, strong=strong, temperature=0.0, max_tokens=64)
            lat.append((time.perf_counter() - t0) * 1000)
        correct += out.answer.strip().upper()[:1] == r["answer"].upper()

    await asyncio.gather(*(one(r) for r in rows))
    return {"n": len(rows), "accuracy": correct / len(rows) if rows else None, "latency_p95_ms": p95(lat),
            "tier": "strong" if strong else "fast"}


async def suite_groundedness() -> dict:
    from app.agents.nodes import JudgeVerdict
    from app.agents.prompts import JUDGE_SYSTEM
    from app.services.llm import llm

    scores = []
    for r in jsonl("groundedness"):
        v, _ = await llm().generate(f"SOURCES:\n{r['sources']}\n\nANSWER:\n{r['answer']}", system=JUDGE_SYSTEM,
                                    schema=JudgeVerdict, temperature=0.0)
        # Agreement with the human label (1 = grounded, 0 = not) is what we gate on.
        scores.append(1.0 - abs(float(r["label"]) - (1.0 if v.grounded_score >= 0.8 else 0.0)))
    return {"n": len(scores), "mean_grounded_score": float(np.mean(scores)) if scores else None}


async def suite_imaging() -> dict:
    import httpx

    from app.core.config import settings

    path = DATA / "imaging.csv"
    if not path.exists():
        return {"n": 0}
    rows = list(csv.DictReader(path.open()))
    labels = [c for c in rows[0] if c != "file"]
    y = {lab: [] for lab in labels}
    s = {lab: [] for lab in labels}
    lat = []
    async with httpx.AsyncClient(timeout=60) as client:
        sem = asyncio.Semaphore(16)

        async def one(r):
            async with sem:
                t0 = time.perf_counter()
                resp = await client.post(f"{settings.imaging_url}/v1/cxr/predict", params={"heatmap": "false"},
                                         files={"file": (r["file"], (DATA / r["file"]).read_bytes())})
                lat.append((time.perf_counter() - t0) * 1000)
            probs = {f["label"]: f["probability"] for f in resp.json()["findings"]}
            for lab in labels:
                if r[lab] in ("0", "1") and lab in probs:
                    y[lab].append(int(r[lab]))
                    s[lab].append(probs[lab])

        await asyncio.gather(*(one(r) for r in rows))
    per_class = {lab: auroc(np.array(y[lab]), np.array(s[lab])) for lab in labels}
    gate = GATES["imaging"]["per_class_auroc"]
    validated = {k: v for k, v in per_class.items() if v is not None and v >= gate}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "imaging.json").write_text(json.dumps({"per_class_auroc": per_class}, indent=2))
    return {"n": len(rows), "per_class_auroc": per_class, "validated_classes": sorted(validated),
            "min_validated_classes": len(validated),
            "macro_auroc_validated": float(np.mean(list(validated.values()))) if validated else None,
            "latency_p95_ms": p95(lat)}


# ----------------------------------------------------------------------------- gate
def check(suite: str, result: dict) -> list[str]:
    failures = []
    for metric, threshold in GATES.get(suite, {}).items():
        if metric == "per_class_auroc":
            continue
        value = result.get(metric)
        if value is None:
            failures.append(f"{suite}.{metric}: no data")
        elif metric.startswith("latency") and value > threshold:
            failures.append(f"{suite}.{metric}={value:.0f} > {threshold}")
        elif not metric.startswith("latency") and value < threshold:
            failures.append(f"{suite}.{metric}={value:.3f} < {threshold}")
    return failures


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all",
                    choices=["all", "ocr", "retrieval", "extraction", "llm_qa", "groundedness", "imaging"])
    ap.add_argument("--strong", action="store_true", help="evaluate the strong LLM tier for llm_qa")
    args = ap.parse_args()
    suites = {
        "ocr": suite_ocr, "retrieval": suite_retrieval, "extraction": suite_extraction,
        "llm_qa": lambda: suite_llm_qa(args.strong), "groundedness": suite_groundedness, "imaging": suite_imaging,
    }
    selected = suites if args.suite == "all" else {args.suite: suites[args.suite]}
    report, failures = {}, []
    for name, fn in selected.items():
        result = await fn()
        report[name] = result
        if result.get("n"):
            failures += check(name, result)
        print(f"[{name}] {json.dumps({k: v for k, v in result.items() if k != 'per_class_auroc'}, default=str)}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "report.json").write_text(json.dumps({"results": report, "failures": failures}, indent=2,
                                                    default=str))
    if failures:
        print("\nGATE FAILURES:\n  " + "\n  ".join(failures))
        return 1
    print("\nAll gates passed.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
