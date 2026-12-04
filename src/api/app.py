"""
FastAPI backend for the Hybrid Deepfake Detector pipeline.

Exposes:
  GET  /health            - lightweight liveness endpoint
  GET  /status            - checkpoint readiness & architecture metadata
  GET  /metrics           - saved evaluation and ablation reports
  POST /predict           - synchronous hybrid inference pipeline
  POST /predict/jobs      - async video analysis job creation
  GET  /predict/jobs/{id} - async video analysis job status & result polling
"""

import json
import logging
import math
import os
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.jobs import (
    MAX_UPLOAD_BYTES as JOB_MAX_UPLOAD_BYTES,
    InvalidVideoError,
    JobQueueManager,
    validate_upload_metadata,
)
from src.config import load_config, resolve_path

logging.basicConfig(level=logging.INFO)
_inference_jobs = JobQueueManager()


def _sanitize_json(obj):
    """Replace non-finite float values (NaN/Inf) with None for RFC-compliant JSON serialization."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _current_device_label() -> str:
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        return "cuda"
    return "cpu"


def get_pipeline_status(config_path=None):
    """Inspect local model checkpoint availability."""
    if os.getenv("RENDER") and os.getenv("USE_LOCAL_INFERENCE", "").strip().lower() not in {"1", "true", "yes"}:
        return {
            "ready": False,
            "stages": {"semantic": False, "temporal": False, "fusion": False},
            "paths": {},
            "missing_artifacts": [],
        }

    cfg = load_config(config_path)
    models_cfg = cfg.get("models", {})
    paths = {
        "semantic": resolve_path(
            models_cfg.get("semantic", {}).get("weights_path", "saved_models/semantic_checkpoint.pth")
        ),
        "temporal": resolve_path(
            models_cfg.get("temporal", {}).get("weights_path", "saved_models/temporal_checkpoint.pth")
        ),
        "fusion": resolve_path(
            models_cfg.get("fusion", {}).get("model_path", "models/fusion_classifier/fusion_model.pkl")
        ),
    }
    stages = {name: os.path.isfile(path) for name, path in paths.items()}
    missing = [paths[name] for name, exists in stages.items() if not exists]
    return {
        "ready": len(missing) == 0,
        "stages": stages,
        "paths": paths,
        "missing_artifacts": missing,
    }


ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
_UPLOAD_CHUNK_BYTES = 1024 * 1024

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DIST_DIR = _REPO_ROOT / "frontend" / "dist"
_INDEX_HTML = _DIST_DIR / "index.html"

app = FastAPI(title="Hybrid Deepfake Detector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if (_DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=_DIST_DIR / "assets"), name="assets")


@app.get("/health")
def health():
    """Lightweight health check endpoint."""
    return {"status": "ok"}


@app.get("/status")
def status():
    """Report artifact readiness and architecture metadata."""
    cfg = load_config()
    artifact_status = get_pipeline_status()
    temp_cfg = cfg.get("models", {}).get("temporal", {})
    fusion_cfg = cfg.get("models", {}).get("fusion", {})

    ready = artifact_status["ready"]
    stages = artifact_status["stages"]
    missing = artifact_status.get("missing_artifacts", [])

    if ready:
        message = "All trained checkpoints and fusion artifacts are present and ready for inference."
        error_code = None
    else:
        missing_stages = [name for name, present in stages.items() if not present]
        message = (
            f"Model artifact file(s) missing for stage(s): {', '.join(missing_stages)}. "
            "Check the configured checkpoint paths before running inference."
        )
        error_code = "MODEL_ARTIFACT_MISSING"

    return {
        "ready": ready,
        "error_code": error_code,
        "stages": stages,
        "missing_artifacts": missing,
        "device": _current_device_label(),
        "version": cfg.get("project", {}).get("version", "1.0.0"),
        "architecture": {
            "semantic": f"EfficientNet-B0 ({cfg.get('models', {}).get('semantic', {}).get('features_dim', 256)}-D)",
            "temporal": (
                f"ResNet-18 + {temp_cfg.get('lstm_num_layers', 1)}-layer "
                f"{'BiLSTM' if temp_cfg.get('bidirectional', False) else 'LSTM'} "
                f"({temp_cfg.get('features_dim', 256)}-D)"
            ),
            "forensic": f"Handcrafted SRM + LBP/Texture + Landmark Motion + rPPG ({cfg.get('models', {}).get('forensic', {}).get('total_dim', 63)}-D)",
            "fusion": (
                f"{fusion_cfg.get('expected_base_dim', 575)}-D base + 1-D Ledoit-Wolf Mahalanobis -> "
                f"{fusion_cfg.get('expected_fused_dim', 576)}-D RBF-SVM"
            ),
        },
        "message": message,
    }


@app.get("/metrics")
def metrics():
    """Return saved held-out evaluation and ablation reports without fabricating fallbacks."""
    cfg = load_config()
    eval_cfg = cfg.get("evaluation", {})
    eval_path = resolve_path(
        eval_cfg.get("evaluation_report_path", "saved_models/test_fusion_evaluation_report.json")
    )
    ablation_path = resolve_path(
        eval_cfg.get("ablation_report_path", "saved_models/ablation_report.json")
    )

    report = None
    if os.path.isfile(eval_path):
        with open(eval_path, "r", encoding="utf-8") as f:
            report = json.load(f)

    ablation = None
    if os.path.isfile(ablation_path):
        with open(ablation_path, "r", encoding="utf-8") as f:
            ablation = json.load(f)

    if report is None:
        return {
            "ready": False,
            "error_code": "METRICS_NOT_AVAILABLE",
            "report": None,
            "ablation": ablation,
            "message": (
                f"No saved evaluation report found at {eval_path}. "
                "Run `python -m src.modeling.test_fusion` to generate real evaluation metrics."
            ),
        }

    return {
        "ready": True,
        "error_code": None,
        "report": report,
        "ablation": ablation,
        "message": None,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Upload a video clip and run the hybrid research inference pipeline."""
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail={
                "error_code": "UNSUPPORTED_FILE_TYPE",
                "detail": (
                    f"Unsupported file type '{ext or '(none)'}'. "
                    f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
                ),
            },
        )

    artifact_status = get_pipeline_status()
    if not artifact_status["ready"]:
        return JSONResponse(
            status_code=503,
            content={
                "error_code": "MODEL_ARTIFACT_MISSING",
                "detail": (
                    "Missing required trained model artifact(s): "
                    + ", ".join(artifact_status.get("missing_artifacts", []))
                ),
                "missing_artifacts": artifact_status.get("missing_artifacts", []),
                "stages": artifact_status["stages"],
            },
        )

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp_path = tmp.name
            size = 0
            while chunk := await file.read(_UPLOAD_CHUNK_BYTES):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail={
                            "error_code": "FILE_TOO_LARGE",
                            "detail": f"File exceeds limit of {MAX_UPLOAD_BYTES // (1024 * 1024)}MB.",
                        },
                    )
                tmp.write(chunk)

        if size == 0:
            raise HTTPException(
                status_code=400,
                detail={"error_code": "EMPTY_FILE", "detail": "Uploaded file is empty."},
            )

        from src.api.inference import predict_video
        from src.modeling.checkpoint_loader import (
            CheckpointCompatibilityError,
            ModelArtifactMissingError,
        )

        try:
            result = predict_video(tmp_path)
        except ModelArtifactMissingError as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "error_code": exc.error_code,
                    "detail": str(exc),
                    "missing_artifacts": exc.missing_artifacts,
                    "stages": exc.stages,
                },
            )
        except CheckpointCompatibilityError as exc:
            return JSONResponse(
                status_code=500,
                content={
                    "error_code": exc.error_code,
                    "detail": str(exc),
                },
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(
                status_code=400,
                detail={"error_code": "INVALID_VIDEO", "detail": str(exc)},
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={"error_code": "INFERENCE_FAILED", "detail": f"Inference failed: {exc}"},
            )

        return JSONResponse(_sanitize_json(result))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


async def _save_validated_upload(file: UploadFile) -> str:
    """Validate extension, MIME type, and size, writing to a temporary file."""
    try:
        ext = validate_upload_metadata(file.filename, file.content_type)
    except InvalidVideoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp_path = tmp.name
            size = 0
            while chunk := await file.read(_UPLOAD_CHUNK_BYTES):
                size += len(chunk)
                if size > JOB_MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File too large (limit is {JOB_MAX_UPLOAD_BYTES // (1024 * 1024)}MB).",
                    )
                tmp.write(chunk)

        if size == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        return tmp_path
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


@app.post("/predict/jobs")
async def create_prediction_job(file: UploadFile = File(...)):
    """Start async video analysis and return a job_id for frontend polling."""
    tmp_path = await _save_validated_upload(file)
    job_id = _inference_jobs.create_job(tmp_path=tmp_path, filename=file.filename)
    return JSONResponse({"job_id": job_id, "status": "queued"}, status_code=202)


@app.get("/predict/jobs/{job_id}")
def get_prediction_job(job_id: str):
    """Poll status, progress, and classification result for an analysis job."""
    job = _inference_jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Prediction job not found or expired.")
    return JSONResponse(job)


@app.get("/{full_path:path}")
def spa_fallback(full_path: str):
    """Serve built React SPA index.html for client-side routes."""
    if not _INDEX_HTML.exists():
        raise HTTPException(
            status_code=503,
            detail="Frontend build not found at frontend/dist/index.html. Run `npm run build` in frontend/.",
        )
    return FileResponse(_INDEX_HTML)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
