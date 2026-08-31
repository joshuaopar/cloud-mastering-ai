"""
MasterAI Cloud API
FastAPI backend for intelligent audio mastering.
"""
import os
import io
import json
import time
import uuid
import shutil
import tempfile
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np
import soundfile as sf
import librosa
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from mastering_engine import MasteringEngine

app = FastAPI(
    title="MasterAI Cloud",
    description="Intelligent cloud mastering engine. Analyzes your track and applies context-aware processing.",
    version="1.1.0",
)

_allowed_origins = os.environ.get("ALLOWED_ORIGINS", "*")
ALLOWED_ORIGINS = [o.strip() for o in _allowed_origins.split(",")] if _allowed_origins != "*" else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = MasteringEngine()

MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", "50"))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)

# On a 512MB instance (Render's Free and even paid Starter tier are both 512MB — only
# Standard and above give more), the mastering chain's memory scales with track length.
# Reject anything too long to safely process rather than crashing the whole container
# mid-job. Raise this via env var on a bigger instance (e.g. Render Standard, 2GB RAM).
MAX_DURATION_SECONDS = float(os.environ.get("MAX_DURATION_SECONDS", "100"))

JOBS_DIR = os.path.join(tempfile.gettempdir(), "masterai_jobs")
os.makedirs(JOBS_DIR, exist_ok=True)

jobs = {}
jobs_lock = threading.Lock()
executor = ThreadPoolExecutor(max_workers=int(os.environ.get("WORKER_THREADS", "2")))


def _job_dir(job_id: str) -> str:
    d = os.path.join(JOBS_DIR, job_id)
    os.makedirs(d, exist_ok=True)
    return d


def _set_job(job_id: str, **fields):
    with jobs_lock:
        jobs[job_id].update(fields)


def _get_job(job_id: str) -> dict:
    with jobs_lock:
        job = jobs.get(job_id)
        return dict(job) if job else None


class JobStatus(BaseModel):
    job_id: str
    status: str
    progress: int
    message: str
    kind: str


class AnalysisResponse(BaseModel):
    features: dict
    detected_styles: list
    suggested_params: dict
    target_loudness: float


def _round_dict(d: dict) -> dict:
    return {k: round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v for k, v in d.items()}


def _load_audio(path: str):
    """Load audio with librosa (handles mp3, wav, flac via ffmpeg/audioread)."""
    y, sr = librosa.load(path, sr=None, mono=False)
    if y.ndim == 1:
        y = np.vstack([y, y])
    elif y.shape[0] != 2 and y.shape[1] == 2:
        y = y.T
    return y, sr


def _cleanup(*paths):
    for p in paths:
        try:
            if p and os.path.exists(p):
                os.remove(p)
        except Exception:
            pass


async def _save_upload(file: UploadFile, dest_path: str):
    """Stream the upload to disk while enforcing MAX_UPLOAD_BYTES."""
    size = 0
    with open(dest_path, "wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                out.close()
                _cleanup(dest_path)
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds the {MAX_UPLOAD_MB:.0f}MB upload limit.",
                )
            out.write(chunk)
    if size == 0:
        _cleanup(dest_path)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")


def _validate_audio_upload(file: UploadFile):
    if not file.content_type or not (
        file.content_type.startswith("audio/") or file.content_type == "application/octet-stream"
    ):
        raise HTTPException(status_code=400, detail="File must be an audio file.")


def _run_master_job(job_id: str, in_path: str, kind: str, custom_params: Optional[dict]):
    """Runs in a worker thread. Updates the shared job dict as it progresses so
    clients polling GET /jobs/{job_id} see real state, not a simulated timer."""
    out_wav = os.path.join(_job_dir(job_id), "mastered.wav")
    try:
        _set_job(job_id, status="analyzing", progress=10, message="Loading & analyzing audio…")
        y, sr = _load_audio(in_path)

        duration_s = y.shape[-1] / sr
        if duration_s > MAX_DURATION_SECONDS:
            _set_job(job_id, status="error", progress=0,
                      message=(f"Track is {duration_s:.0f}s long, which exceeds this server's "
                                f"{MAX_DURATION_SECONDS:.0f}s safe limit on its current instance size. "
                                f"Try a shorter clip, or upgrade the instance for longer tracks."))
            return

        _set_job(job_id, status="mastering", progress=35, message="Running mastering chain…")
        y_mastered, features, styles, params = engine.master(y, sr)

        if custom_params:
            params.update(custom_params)
            _set_job(job_id, progress=60, message="Re-applying with custom parameters…")
            y_mastered, features, styles, params = engine.master(y, sr)

        _set_job(job_id, progress=85, message="Encoding output…")
        sf.write(out_wav, y_mastered, sr, subtype="PCM_16", format="WAV")

        result = {
            "features": _round_dict(features),
            "detected_styles": styles,
            "applied_params": _round_dict(params),
        }

        if kind == "master_with_analysis":
            zip_path = os.path.join(_job_dir(job_id), "masterai_package.zip")
            json_path = os.path.join(_job_dir(job_id), "mastering_report.json")
            with open(json_path, "w") as f:
                json.dump({"service": "MasterAI Cloud", "analysis": result["features"],
                           "detected_styles": styles, "applied_params": result["applied_params"]}, f, indent=2)
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.write(out_wav, arcname="mastered.wav")
                zf.write(json_path, arcname="mastering_report.json")
            _set_job(job_id, result_path=zip_path, result_filename="masterai_package.zip",
                     result_media_type="application/zip")
        else:
            _set_job(job_id, result_path=out_wav, result_filename="mastered.wav", result_media_type="audio/wav")

        _set_job(job_id, status="done", progress=100, message="Mastering complete.", result=result)
    except Exception as e:
        _set_job(job_id, status="error", progress=0, message=f"Mastering failed: {str(e)}")
    finally:
        _cleanup(in_path)


@app.get("/")
def root():
    return {"service": "MasterAI Cloud", "version": "1.1.0", "status": "online"}


@app.get("/health")
def health():
    return {"status": "healthy", "engine": "ready"}


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze(file: UploadFile = File(...)):
    """Kept synchronous — analysis alone is fast (no heavy DSP chain)."""
    _validate_audio_upload(file)
    tmp_in = tempfile.mktemp(suffix=".wav")
    try:
        await _save_upload(file, tmp_in)
        y, sr = _load_audio(tmp_in)
        features = engine.analyze(y, sr)
        styles = engine.classify(features)
        params = engine.generate_params(features, styles)

        return {
            "features": _round_dict(features),
            "detected_styles": styles,
            "suggested_params": _round_dict(params),
            "target_loudness": -14.0,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
    finally:
        _cleanup(tmp_in)


@app.post("/jobs", response_model=JobStatus)
async def create_job(
    file: UploadFile = File(...),
    kind: str = Form("master"),
    custom_params: Optional[str] = Form(None),
):
    """Start an async mastering job. Returns immediately with a job_id;
    poll GET /jobs/{job_id} for real progress, then GET /jobs/{job_id}/download when done."""
    if kind not in ("master", "master_with_analysis"):
        raise HTTPException(status_code=400, detail="kind must be 'master' or 'master_with_analysis'.")
    _validate_audio_upload(file)

    job_id = uuid.uuid4().hex
    tmp_in = os.path.join(_job_dir(job_id), "input")
    await _save_upload(file, tmp_in)

    parsed_params = None
    if custom_params:
        try:
            parsed_params = json.loads(custom_params)
        except Exception:
            raise HTTPException(status_code=400, detail="custom_params must be valid JSON.")

    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id, "status": "queued", "progress": 0,
            "message": "Queued…", "kind": kind, "created": time.time(),
        }

    executor.submit(_run_master_job, job_id, tmp_in, kind, parsed_params)
    return _get_job(job_id)


@app.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: str):
    job = _get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {k: job[k] for k in ("job_id", "status", "progress", "message", "kind")}


@app.get("/jobs/{job_id}/result")
def get_job_result(job_id: str):
    job = _get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "done":
        raise HTTPException(status_code=409, detail=f"Job not finished (status: {job['status']}).")
    return job["result"]


@app.get("/jobs/{job_id}/download")
def download_job(job_id: str):
    job = _get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "done":
        raise HTTPException(status_code=409, detail=f"Job not finished (status: {job['status']}).")
    return FileResponse(job["result_path"], media_type=job["result_media_type"], filename=job["result_filename"])


@app.post("/master")
async def master(file: UploadFile = File(...), custom_params: Optional[str] = Form(None)):
    _validate_audio_upload(file)
    tmp_in = tempfile.mktemp(suffix="_in.wav")
    tmp_out = tempfile.mktemp(suffix="_mastered.wav")
    try:
        await _save_upload(file, tmp_in)
        y, sr = _load_audio(tmp_in)
        duration_s = y.shape[-1] / sr
        if duration_s > MAX_DURATION_SECONDS:
            raise HTTPException(status_code=413, detail=(
                f"Track is {duration_s:.0f}s long, which exceeds this server's "
                f"{MAX_DURATION_SECONDS:.0f}s safe limit on its current instance size."))
        y_mastered, features, styles, params = engine.master(y, sr)

        if custom_params:
            try:
                overrides = json.loads(custom_params)
                params.update(overrides)
                y_mastered, features, styles, params = engine.master(y, sr)
            except Exception:
                pass

        sf.write(tmp_out, y_mastered, sr, subtype="PCM_16", format="WAV")
        return FileResponse(tmp_out, media_type="audio/wav", filename="mastered.wav",
                             background=lambda: _cleanup(tmp_out))
    except HTTPException:
        raise
    except Exception as e:
        _cleanup(tmp_out)
        raise HTTPException(status_code=500, detail=f"Mastering failed: {str(e)}")
    finally:
        _cleanup(tmp_in)


@app.post("/master-with-analysis")
async def master_with_analysis(file: UploadFile = File(...)):
    _validate_audio_upload(file)
    tmp_in = tempfile.mktemp(suffix="_in.wav")
    tmp_out = tempfile.mktemp(suffix="_mastered.wav")
    tmp_zip = tempfile.mktemp(suffix=".zip")
    tmp_json = tempfile.mktemp(suffix="_report.json")
    try:
        await _save_upload(file, tmp_in)
        y, sr = _load_audio(tmp_in)
        duration_s = y.shape[-1] / sr
        if duration_s > MAX_DURATION_SECONDS:
            raise HTTPException(status_code=413, detail=(
                f"Track is {duration_s:.0f}s long, which exceeds this server's "
                f"{MAX_DURATION_SECONDS:.0f}s safe limit on its current instance size."))
        y_mastered, features, styles, params = engine.master(y, sr)
        sf.write(tmp_out, y_mastered, sr, subtype="PCM_16", format="WAV")

        report = {
            "service": "MasterAI Cloud",
            "analysis": _round_dict(features),
            "detected_styles": styles,
            "applied_params": _round_dict(params),
        }
        with open(tmp_json, "w") as f:
            json.dump(report, f, indent=2)

        with zipfile.ZipFile(tmp_zip, "w") as zf:
            zf.write(tmp_out, arcname="mastered.wav")
            zf.write(tmp_json, arcname="mastering_report.json")

        return FileResponse(tmp_zip, media_type="application/zip", filename="masterai_package.zip",
                             background=lambda: _cleanup(tmp_zip, tmp_json, tmp_out))
    except HTTPException:
        raise
    except Exception as e:
        _cleanup(tmp_zip, tmp_json, tmp_out)
        raise HTTPException(status_code=500, detail=f"Mastering failed: {str(e)}")
    finally:
        _cleanup(tmp_in)


def _purge_old_jobs(max_age_seconds: int = 3600):
    """Background sweep so job files/dirs don't accumulate forever on disk."""
    while True:
        time.sleep(600)
        cutoff = time.time() - max_age_seconds
        with jobs_lock:
            stale = [jid for jid, j in jobs.items() if j.get("created", time.time()) < cutoff]
            for jid in stale:
                jobs.pop(jid, None)
        for jid in stale:
            shutil.rmtree(os.path.join(JOBS_DIR, jid), ignore_errors=True)


threading.Thread(target=_purge_old_jobs, daemon=True).start()
        
