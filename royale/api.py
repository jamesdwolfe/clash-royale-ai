from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
import io
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import threading
import time
import zipfile

import cv2
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from royale.contracts import DECK
from royale.data import list_prepared
from royale.emulator import Controller, adb_path
from royale.jobs import Jobs
from royale.learning import TrainConfig, list_runs
from royale.sources import catalog
from royale.store import (ROOT, WORKSPACE, atomic_json, contained, event, init_workspace,
                          read_json, tail_events, utc)
from royale.vision import Profile, save_templates

TOKEN = secrets.token_urlsafe(32)
jobs = Jobs()
controller = Controller()
_diagnostics = {}
_diagnostics_time = 0
_diagnostics_lock = threading.Lock()
frozen = None


def diagnostics():
    global _diagnostics, _diagnostics_time
    with _diagnostics_lock:
        if time.monotonic() - _diagnostics_time < 10:
            return _diagnostics
        import torch
        gpu = None
        try:
            output = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu",
                 "--format=csv,noheader,nounits"], capture_output=True, timeout=3,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0, check=True)
            values = output.stdout.decode().splitlines()[0].split(",")
            gpu = {"name": values[0].strip(), "total_mb": int(values[1]), "used_mb": int(values[2]),
                   "utilization": float(values[3]), "temperature": round(float(values[4]), 1)}
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
        _diagnostics = {"python": sys.version.split()[0], "torch": str(torch.__version__),
                        "cuda_available": torch.cuda.is_available(), "cuda_version": torch.version.cuda,
                        "gpu": gpu, "disk_free_gb": round(shutil.disk_usage(WORKSPACE).free / 1024**3, 1),
                        "adb_path": adb_path(), "workspace": str(WORKSPACE), "checked_at": utc()}
        _diagnostics_time = time.monotonic()
        return _diagnostics


@asynccontextmanager
async def lifespan(app):
    init_workspace()
    event("system", "Studio started on loopback. Input execution is disarmed.")
    yield
    controller.stop("Studio closing")
    controller.shutdown.set()
    for job_id, process in jobs.processes.items():
        if process.poll() is None:
            jobs.cancel(job_id)


app = FastAPI(title="Royale Oracle", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def local_boundary(request: Request, call_next):
    if request.url.hostname not in ("localhost", "127.0.0.1"):
        return JSONResponse({"detail": "Loopback host required"}, status_code=403)
    origin = request.headers.get("origin")
    if origin and origin != f"{request.url.scheme}://{request.url.netloc}":
        return JSONResponse({"detail": "Cross-origin access denied"}, status_code=403)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        if not secrets.compare_digest(request.headers.get("x-studio-token", ""), TOKEN):
            return JSONResponse({"detail": "Invalid local session token; reload Studio"}, status_code=403)
    try:
        response = await call_next(request)
    except Exception:
        raise
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' blob: data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(ValueError)
async def value_error(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.exception_handler(FileNotFoundError)
async def file_error(request, exc):
    return JSONResponse({"detail": "Requested workspace file does not exist"}, status_code=404)


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "royale/web/index.html").read_text(encoding="utf-8").replace("__TOKEN__", TOKEN)


@app.get("/api/state")
def state():
    init_workspace()
    return {"diagnostics": diagnostics(), "controller": controller.status(), "datasets": list_prepared(),
            "sources": catalog(), "runs": list_runs(), "jobs": jobs.list(), "events": tail_events(),
            "deck": list(DECK), "promoted": read_json(WORKSPACE / "promoted.json"),
            "profiles": [{"id": p.parent.name, "profile": read_json(p),
                          "validation": read_json(p.parent / "validation.json")}
                         for p in (WORKSPACE / "profiles").glob("*/profile.json")],
            "sessions": [read_json(p) for p in sorted((WORKSPACE / "sessions").glob("*/session.json"),
                                                    reverse=True)]}


class DownloadRequest(BaseModel):
    source_id: str


@app.post("/api/download")
def download(body: DownloadRequest):
    return jobs.launch("download", body.model_dump())


class PrepareRequest(BaseModel):
    source_ids: list[str] = Field(default_factory=lambda: ["cochon"], min_length=1, max_length=20)


@app.post("/api/prepare")
def prepare(body: PrepareRequest):
    return jobs.launch("prepare", body.model_dump())


class ImportRequest(BaseModel):
    path: str
    revision: str = Field(min_length=1, max_length=200)
    license: str = Field(min_length=2, max_length=200)
    usage_review: str = Field(min_length=20, max_length=2000)


@app.post("/api/import")
def import_data(body: ImportRequest):
    return jobs.launch("import", body.model_dump())


@app.post("/api/train")
def start_train(config: TrainConfig):
    config.validate()
    if controller.armed:
        raise ValueError("Disarm live input before training to avoid resource contention")
    return jobs.launch("train", asdict(config))


class ReferenceRequest(BaseModel):
    reference: str


@app.post("/api/evaluate")
def evaluate(body: ReferenceRequest):
    return jobs.launch("evaluate", {"reference": body.reference, "split": "test"})


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str):
    return jobs.cancel(job_id)


@app.get("/api/devices")
def devices():
    try:
        return controller.adapter.devices()
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError(f"ADB device discovery failed: {exc}") from exc


class ConnectRequest(BaseModel):
    serial: str


@app.post("/api/connect")
def connect(body: ConnectRequest):
    controller.connect(body.serial)
    return controller.status()


@app.get("/api/frame")
def frame():
    with controller.lock:
        if not controller.frame:
            return Response(status_code=204)
        current = controller.frame
        image = current.image.copy()
    success, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not success:
        raise ValueError("Frame encoding failed")
    return Response(data.tobytes(), media_type="image/jpeg",
                    headers={"X-Frame-Id": str(current.id)})


@app.post("/api/freeze")
def freeze():
    global frozen
    controller.stop("Calibration freeze; disarmed")
    with controller.lock:
        if not controller.frame:
            raise ValueError("Connect MuMu and capture a frame first")
        f = controller.frame
        frozen = {"id": f.id, "image": f.image.copy(), "serial": controller.adapter.serial}
    return {"frame_id": frozen["id"], "width": frozen["image"].shape[1],
            "height": frozen["image"].shape[0], "serial": frozen["serial"]}


@app.get("/api/frozen-frame")
def frozen_frame():
    if not frozen:
        raise ValueError("No frozen calibration frame")
    success, image = cv2.imencode(".png", frozen["image"])
    if not success:
        raise ValueError("Frame encoding failed")
    return Response(image.tobytes(), media_type="image/png")


class CalibrationRequest(BaseModel):
    frame_id: int
    profile: Profile


@app.post("/api/calibrate")
def calibrate(body: CalibrationRequest):
    from royale.store import identifier
    if not frozen or frozen["id"] != body.frame_id or frozen["serial"] != body.profile.serial:
        raise ValueError("Freeze a frame from the selected device before calibration")
    if frozen["image"].shape[:2] != (body.profile.height, body.profile.width):
        raise ValueError("Frozen frame dimensions do not match profile")
    controller.stop("Calibration saved; disarmed")
    directory = WORKSPACE / "profiles" / identifier("profile")
    save_templates(frozen["image"], body.profile, directory)
    atomic_json(directory / "profile.json", body.profile.model_dump())
    controller.load_profile(directory.name)
    return {"id": directory.name, "input_enabled": False, "reason": "Real held-out vision validation required"}


@app.post("/api/profiles/{profile_id}/load")
def profile_load(profile_id: str):
    controller.load_profile(profile_id)
    return controller.status()


@app.post("/api/model/load")
def model_load(body: ReferenceRequest):
    controller.load_model(body.reference)
    return controller.status()


class PromotionRequest(ReferenceRequest):
    review: str = Field(min_length=20, max_length=2000)


@app.post("/api/model/promote")
def promote(body: PromotionRequest):
    from royale.learning import checkpoint_path, load_checkpoint
    from royale.store import sha256
    path = checkpoint_path(body.reference)
    _, checkpoint = load_checkpoint(body.reference)
    report = read_json(path.parent / "evaluation-test.json")
    if not report or report["checkpoint_sha256"] != sha256(path):
        raise ValueError("Evaluate this exact checkpoint on the locked test split first")
    if report["metrics"]["play_recall"] == 0:
        raise ValueError("Wait-only checkpoint cannot be promoted")
    controller.stop("Research model selection changed; disarmed")
    record = {"reference": body.reference, "sha256": sha256(path), "review": body.review,
              "time": utc(), "scope": "research-dry-run-only", "release_gate_a": False}
    atomic_json(WORKSPACE / "promoted.json", record)
    return record


@app.post("/api/agent/start")
def agent_start():
    return controller.start()


@app.post("/api/agent/step")
def agent_step():
    return controller.step()


@app.post("/api/agent/stop")
def agent_stop():
    return controller.stop()


@app.post("/api/agent/pause")
def agent_pause():
    controller.stop("Paused; explicit dry-run restart required")
    with controller.lock:
        controller.state = "paused"
    return controller.status()


class ArmRequest(BaseModel):
    authorization: str = Field(min_length=20, max_length=2000)


@app.post("/api/agent/arm")
def agent_arm(body: ArmRequest):
    if any(p.poll() is None for p in jobs.processes.values()):
        raise ValueError("Wait for the active worker before arming live execution")
    return controller.arm(body.authorization)


@app.get("/api/runs/{run_id}/export")
def export_run(run_id: str):
    directory = contained(WORKSPACE / "runs", run_id)
    if not (directory / "run.json").exists():
        raise ValueError("Unknown run")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
        for path in directory.iterdir():
            if path.suffix in (".json", ".csv"):
                z.write(path, path.name)
    return Response(output.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{directory.name}-report.zip"'})


@app.get("/api/sessions/{session_id}/export")
def export_session(session_id: str):
    directory = contained(WORKSPACE / "sessions", session_id)
    if not directory.exists():
        raise ValueError("Unknown session")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
        for path in directory.iterdir():
            if path.suffix == ".json" or path.suffix == ".jsonl":
                z.write(path, path.name)
    return Response(output.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{directory.name}.zip"'})


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):
    if controller.session_id == session_id:
        raise ValueError("Cannot delete the current session")
    directory = contained(WORKSPACE / "sessions", session_id)
    shutil.rmtree(directory)
    return {"deleted": session_id}


app.mount("/static", StaticFiles(directory=ROOT / "royale/web", check_dir=False), name="static")
