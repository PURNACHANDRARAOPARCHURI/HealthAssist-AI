"""Chest X-ray inference service: DenseNet121 (TorchXRayVision `densenet121-res224-all`).

Production design:
  * Dynamic micro-batching: requests that arrive within BATCH_WINDOW_MS are stacked into one
    forward pass, which raises GPU/CPU throughput several-fold at a cost of a few ms of latency.
  * Accuracy gate: only pathologies whose AUROC on our held-out validation set is >= 0.90
    (eval/results/imaging.json, produced by eval/run_eval.py) are marked `validated`. Other
    classes are still returned, but flagged so that the UI and the LLM treat them as low-confidence.
  * Explainability: Grad-CAM on the last dense block for the top positive finding.
  * The model's outputs are already calibrated to an operating point of 0.5 (op_threshs).
"""

import asyncio
import base64
import io
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchxrayvision as xrv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image

MODEL_WEIGHTS = os.getenv("MODEL_WEIGHTS", "densenet121-res224-all")
BATCH_WINDOW_MS = float(os.getenv("BATCH_WINDOW_MS", "8"))
MAX_BATCH = int(os.getenv("MAX_BATCH", "16"))
GATE = float(os.getenv("AUROC_GATE", "0.90"))
VALIDATION_FILE = Path(os.getenv("VALIDATION_FILE", "/app/eval/imaging.json"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = xrv.models.DenseNet(weights=MODEL_WEIGHTS).to(DEVICE).eval()
LABELS = [p for p in model.pathologies]


_validated: tuple[float, set[str]] = (-1.0, set())


def validated_labels() -> set[str]:
    """Classes that passed the AUROC gate. Re-read when the benchmark file changes, so a new
    evaluation run takes effect without restarting the service."""
    global _validated
    try:
        mtime = VALIDATION_FILE.stat().st_mtime
    except OSError:
        return set()
    if mtime != _validated[0]:
        try:
            aurocs = json.loads(VALIDATION_FILE.read_text()).get("per_class_auroc", {})
            _validated = (mtime, {k for k, v in aurocs.items() if v is not None and v >= GATE})
        except ValueError:
            pass  # file is mid-write; keep the previous set
    return _validated[1]


app = FastAPI(title="HealthAssist Imaging Inference", version="1.0.0")


# ----------------------------------------------------------------------------- preprocessing
def preprocess(data: bytes) -> np.ndarray:
    if len(data) > 132 and data[128:132] == b"DICM":
        import pydicom

        ds = pydicom.dcmread(io.BytesIO(data))
        arr = ds.pixel_array.astype(np.float32)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = arr.max() - arr
        arr = (arr - arr.min()) / max(float(arr.max() - arr.min()), 1e-6) * 255.0
    else:
        arr = np.asarray(Image.open(io.BytesIO(data)).convert("L"), dtype=np.float32)
    img = xrv.datasets.normalize(arr, 255)[None, ...]  # [-1024, 1024], shape (1, H, W)
    img = xrv.datasets.XRayCenterCrop()(img)
    img = xrv.datasets.XRayResizer(224, engine="cv2")(img)
    return img.astype(np.float32)


# ----------------------------------------------------------------------------- micro-batcher
@dataclass
class _Job:
    tensor: np.ndarray
    future: asyncio.Future = field(default_factory=lambda: asyncio.get_running_loop().create_future())


_queue: asyncio.Queue[_Job] | None = None


def _forward(batch: torch.Tensor) -> np.ndarray:
    # Grad mode is thread-local, so inference_mode must be entered inside the worker thread.
    with torch.inference_mode():
        return model(batch).cpu().numpy()


async def _batch_loop() -> None:
    assert _queue is not None
    while True:
        jobs = [await _queue.get()]
        deadline = time.perf_counter() + BATCH_WINDOW_MS / 1000
        while len(jobs) < MAX_BATCH and (remaining := deadline - time.perf_counter()) > 0:
            try:
                jobs.append(await asyncio.wait_for(_queue.get(), remaining))
            except TimeoutError:
                break
        try:
            batch = torch.from_numpy(np.stack([j.tensor for j in jobs])).to(DEVICE)
            probs = await asyncio.to_thread(_forward, batch)
            for j, p in zip(jobs, probs, strict=True):
                j.future.set_result(p)
        except Exception as exc:  # propagate to every waiter
            for j in jobs:
                if not j.future.done():
                    j.future.set_exception(exc)


@app.on_event("startup")
async def _startup() -> None:
    global _queue
    _queue = asyncio.Queue(maxsize=1024)
    app.state.batcher = asyncio.create_task(_batch_loop())
    # Warm-up: avoids first-request latency from lazy CUDA/MKL kernel initialisation.
    await asyncio.to_thread(_forward, torch.zeros(1, 1, 224, 224, device=DEVICE))


# ----------------------------------------------------------------------------- Grad-CAM
def grad_cam(tensor: np.ndarray, class_idx: int) -> bytes:
    acts: dict[str, torch.Tensor] = {}

    def hook(_, __, out):
        out.retain_grad()
        acts["a"] = out

    h = model.features.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            x = torch.from_numpy(tensor[None]).to(DEVICE).requires_grad_(True)
            out = model(x)
            out[0, class_idx].backward()
            a, g = acts["a"], acts["a"].grad
            weights = g.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * a).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    finally:
        h.remove()
    cam_np = cam.detach().cpu().numpy()
    base = ((tensor[0] + 1024) / 2048 * 255).clip(0, 255).astype(np.uint8)
    heat = np.zeros((224, 224, 4), dtype=np.uint8)  # RGBA overlay: red = high attention
    heat[..., 0] = 255
    heat[..., 1] = (cam_np * 120).astype(np.uint8)
    heat[..., 3] = (cam_np * 170).astype(np.uint8)
    canvas = Image.fromarray(base).convert("RGBA")
    canvas.alpha_composite(Image.fromarray(heat))
    buf = io.BytesIO()
    canvas.convert("RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


# ----------------------------------------------------------------------------- API
@app.get("/healthz")
async def healthz():
    return {"status": "ok", "device": DEVICE, "model": MODEL_WEIGHTS,
            "validated_labels": sorted(validated_labels())}


@app.post("/v1/cxr/predict")
async def predict(file: UploadFile = File(...), heatmap: bool = Query(True)):
    t0 = time.perf_counter()
    try:
        tensor = await asyncio.to_thread(preprocess, await file.read())
    except Exception as exc:
        raise HTTPException(422, f"Could not decode image: {exc}") from exc
    assert _queue is not None
    job = _Job(tensor)
    try:
        _queue.put_nowait(job)
    except asyncio.QueueFull as exc:
        raise HTTPException(503, "Inference queue full", headers={"Retry-After": "1"}) from exc
    probs = await job.future

    findings = []
    validated = validated_labels()
    for idx, label in enumerate(LABELS):
        if not label:
            continue  # the "all" weights carry unused output slots with empty labels
        p = float(probs[idx])
        findings.append({"label": label, "probability": round(p, 4), "positive": p >= 0.5,
                         "validated": label in validated})
    findings.sort(key=lambda f: f["probability"], reverse=True)

    heatmap_b64 = None
    if heatmap and findings and findings[0]["positive"]:
        top_idx = LABELS.index(findings[0]["label"])
        heatmap_b64 = base64.b64encode(await asyncio.to_thread(grad_cam, tensor[0:1], top_idx)).decode()

    return {"model": "densenet121-cxr", "version": MODEL_WEIGHTS, "findings": findings,
            "heatmap_png_b64": heatmap_b64, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
