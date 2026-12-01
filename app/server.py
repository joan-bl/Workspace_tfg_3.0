"""Servidor local de Havers Analysis 3.0.

Arranque: iniciar_app.bat  (o  .venv\\Scripts\\python.exe -m uvicorn app.server:app --port 8765)
Abre http://127.0.0.1:8765
"""
from __future__ import annotations

import json
import re
import shutil
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from havers import config, pipeline, webexport

STATIC = Path(__file__).parent / "static"
config.OUTPUTS_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Havers Analysis 3.0")


@app.middleware("http")
async def no_cache_ui(request, call_next):
    """La interfaz y los JSON se revalidan siempre (cambian al recalcular); las teselas sí se cachean."""
    resp = await call_next(request)
    p = request.url.path
    if p == "/" or p.startswith("/static/") or p.endswith(".json") or p.endswith(".png"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/data", StaticFiles(directory=config.OUTPUTS_DIR), name="data")

_models: dict = {}
_models_lock = threading.Lock()
_gpu = ThreadPoolExecutor(max_workers=1)  # una sola tarea de GPU a la vez
_jobs: dict[str, dict] = {}


def _get_models():
    with _models_lock:
        if not _models:
            from havers import contours, detect
            _models["yolo"] = detect.load_model()
            _models["sam"] = contours.load_sam()
        return _models


def _safe_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip())[:40].strip("_")
    if not name:
        raise HTTPException(400, "Nombre de muestra no válido")
    return name


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    return {"mode": "local", "default_um_per_px": config.UM_PER_PX}


@app.get("/api/samples")
def samples():
    return {"samples": webexport.write_index()}


def _read_scale_from_tif(path: Path) -> float | None:
    """Escala µm/px de los metadatos ImageJ de un TIF, si existe."""
    try:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            tags = getattr(im, "tag_v2", {})
            desc = str(tags.get(270, ""))
            res = tags.get(282)
            if res and "unit=micron" in desc:
                return 1.0 / float(res)
    except Exception:
        pass
    return None


def _run_job(job_id: str, src: Path, name: str, um_per_px: float):
    job = _jobs[job_id]

    def log(msg):
        job["log"].append(msg)

    try:
        job["state"] = "running"
        if src.suffix.lower() in (".tif", ".tiff"):
            log("Leyendo TIF")
            scale = _read_scale_from_tif(src)
            if scale and job.get("scale_from_user") is None:
                um_per_px = scale
                log(f"Escala leída de los metadatos ImageJ: {scale:.4f} µm/px")
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("No se puede leer la imagen")
        dst = config.MOSAICS_DIR / f"{name}.jpg"
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        del img
        src.unlink(missing_ok=True)
        log("Cargando modelos (YOLO + SAM)")
        models = _get_models()
        pipeline.analyze(dst, config.OUTPUTS_DIR / name, models, um_per_px=um_per_px, log=log)
        webexport.export_sample(name, tiles=True, log=log)
        webexport.write_index()
        job["state"] = "done"
        log("Terminado")
    except Exception as e:  # noqa: BLE001
        job["state"] = "error"
        job["error"] = str(e)
        log(traceback.format_exc(limit=3))


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...), name: str = Form(...), um_per_px: str = Form("")):
    name = _safe_name(name)
    if (config.OUTPUTS_DIR / name).exists():
        raise HTTPException(409, f"Ya existe una muestra llamada {name}")
    tmp_dir = config.DATA_DIR / "uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    src = tmp_dir / f"{name}{Path(file.filename or 'x.jpg').suffix.lower()}"
    with src.open("wb") as f:
        shutil.copyfileobj(file.file, f, length=16 * 1024 * 1024)
    user_scale = float(um_per_px) if um_per_px.strip() else None
    job_id = uuid.uuid4().hex[:10]
    _jobs[job_id] = {"id": job_id, "sample": name, "state": "queued", "log": [], "scale_from_user": user_scale}
    _gpu.submit(_run_job, job_id, src, name, user_scale or config.UM_PER_PX)
    return {"job": job_id, "sample": name}


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404)
    return _jobs[job_id]


def _sample_dir(sample: str) -> Path:
    d = config.OUTPUTS_DIR / _safe_name(sample)
    if not (d / "summary.json").exists():
        raise HTTPException(404, "Muestra no encontrada")
    return d


@app.post("/api/samples/{sample}/cortex")
def set_cortex(sample: str, mask: UploadFile = File(...)):
    """Guarda una corrección manual de la corteza (PNG, blanco = corteza) y recalcula todo."""
    d = _sample_dir(sample)
    data = np.frombuffer(mask.file.read(), np.uint8)
    m = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    ref = np.load(d / "maps.npz")["cortex"]
    if m is None or m.shape != ref.shape:
        raise HTTPException(400, f"La máscara debe medir {ref.shape[1]}×{ref.shape[0]} px")
    cv2.imwrite(str(d / "cortex_override.png"), ((m > 127) * 255).astype(np.uint8))
    s = pipeline.recompute(sample, log=lambda *_: None)
    webexport.export_layers(sample)
    return JSONResponse(json.loads(json.dumps(s, default=float)))


@app.delete("/api/samples/{sample}/cortex")
def reset_cortex(sample: str):
    d = _sample_dir(sample)
    (d / "cortex_override.png").unlink(missing_ok=True)
    s = pipeline.recompute(sample, log=lambda *_: None)
    webexport.export_layers(sample)
    return JSONResponse(json.loads(json.dumps(s, default=float)))
