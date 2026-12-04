"""
Asynchronous video analysis job queue and frame-sampling utilities.
"""

import asyncio
import json
import logging
import math
import os
import tempfile
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import cv2
import httpx
import numpy as np

logger = logging.getLogger("api.jobs")

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ALLOWED_MIME_PREFIXES = ("video/",)
ALLOWED_FALLBACK_MIMES = {"", "application/octet-stream", "binary/octet-stream"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024

UNCERTAIN_LOW = 0.35
UNCERTAIN_HIGH = 0.65
FACE_OVERRIDE_THRESHOLD = 0.85


class JobConfigError(RuntimeError):
    def __init__(self, message: str, status_code: int = 503):
        super().__init__(message)
        self.status_code = status_code


class JobExecutionError(RuntimeError):
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


class InvalidVideoError(ValueError):
    """Raised when an uploaded file fails extension, MIME, or video stream checks."""


@dataclass(frozen=True)
class JobRunnerConfig:
    worker_url: Optional[str]
    api_user: Optional[str]
    api_secret: Optional[str]
    models: str
    num_frames: int
    timeout_sec: float
    request_spacing_sec: float
    aux_url: Optional[str]
    aux_upload_path: str
    aux_call_path: str
    aux_variant: str

    @classmethod
    def from_env(cls) -> "JobRunnerConfig":
        try:
            num_frames = max(2, min(12, int(os.getenv("INFERENCE_NUM_FRAMES", "4"))))
        except ValueError:
            num_frames = 4
        try:
            timeout_sec = max(15.0, min(240.0, float(os.getenv("INFERENCE_TIMEOUT_SEC", "90"))))
        except ValueError:
            timeout_sec = 90.0
        try:
            spacing = max(0.0, min(5.0, float(os.getenv("INFERENCE_REQUEST_SPACING_SEC", "1.1"))))
        except ValueError:
            spacing = 1.1

        variant = os.getenv("FACE_COMPLEMENT_VARIANT", "pro").strip().lower()
        if variant not in {"fast", "pro"}:
            variant = "pro"

        return cls(
            worker_url=os.getenv("INFERENCE_WORKER_URL", "").strip() or None,
            api_user=os.getenv("INFERENCE_WORKER_USER", "").strip() or None,
            api_secret=os.getenv("INFERENCE_WORKER_SECRET", "").strip() or None,
            models=os.getenv("INFERENCE_WORKER_MODELS", "").strip(),
            num_frames=num_frames,
            timeout_sec=timeout_sec,
            request_spacing_sec=spacing,
            aux_url=os.getenv("INFERENCE_AUX_URL", "").strip().rstrip("/") or None,
            aux_upload_path=os.getenv("INFERENCE_AUX_UPLOAD_PATH", "").strip(),
            aux_call_path=os.getenv("INFERENCE_AUX_CALL_PATH", "").strip(),
            aux_variant=variant,
        )


def validate_upload_metadata(filename: Optional[str], content_type: Optional[str]) -> str:
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise InvalidVideoError(
            f"Unsupported file extension '{ext or '(none)'}'. "
            f"Allowed video formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )
    mime = (content_type or "").split(";")[0].strip().lower()
    if mime and not mime.startswith(ALLOWED_MIME_PREFIXES) and mime not in ALLOWED_FALLBACK_MIMES:
        raise InvalidVideoError(
            f"Unsupported MIME type '{mime}'. Please upload a valid video file."
        )
    return ext


def inspect_video_metadata(video_path: str, original_filename: Optional[str] = None) -> Dict[str, Any]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise InvalidVideoError("Could not decode uploaded video stream. Ensure the file is a valid video.")
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, _ = cap.read()
        if not ok or width <= 0 or height <= 0:
            raise InvalidVideoError("Uploaded video contains no readable video frames.")
        if total_frames <= 0:
            count = 1
            while count < 10000:
                ret, _ = cap.read()
                if not ret:
                    break
                count += 1
            total_frames = count
    finally:
        cap.release()

    duration_sec = round(total_frames / fps, 2) if fps > 0 else None
    return {
        "filename": original_filename or os.path.basename(video_path),
        "total_frames": total_frames,
        "fps": round(fps, 2) if fps > 0 else None,
        "duration_sec": duration_sec,
        "resolution": f"{width}x{height}",
    }


def _sample_uniform_frames(video_path: str, num_samples: int, out_dir: str) -> List[Dict[str, Any]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise InvalidVideoError("Could not open video for frame sampling.")

    sampled: List[Dict[str, Any]] = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if total <= 1:
            ok, frame = cap.read()
            if ok and frame is not None:
                p = os.path.join(out_dir, "frame_01.jpg")
                cv2.imwrite(p, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                sampled.append({"frame_index": 1, "timestamp_sec": 0.0, "path": p})
            return sampled

        start_idx = int(math.floor(0.10 * (total - 1)))
        end_idx = max(start_idx, int(math.ceil(0.90 * (total - 1))))
        indices = np.unique(np.linspace(start_idx, end_idx, min(num_samples, total), dtype=int))

        for i, frame_idx in enumerate(indices, start=1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            p = os.path.join(out_dir, f"frame_{i:02d}.jpg")
            if cv2.imwrite(p, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
                ts = round(float(frame_idx) / fps, 2) if fps > 0 else None
                sampled.append({"frame_index": i, "timestamp_sec": ts, "path": p})
    finally:
        cap.release()
    return sampled


def _extract_frame_score(type_obj: Any) -> Optional[float]:
    if not isinstance(type_obj, dict):
        return None
    candidates: List[float] = []
    for val in type_obj.values():
        if isinstance(val, (int, float)):
            candidates.append(min(1.0, max(0.0, float(val))))
    return round(max(candidates), 4) if candidates else None


def _confidence_weighted_mean(scores: List[float]) -> float:
    weights = [abs(s - 0.5) + 0.15 for s in scores]
    return round(min(1.0, max(0.0, sum(s * w for s, w in zip(scores, weights)) / sum(weights))), 4)


def _fuse_scores(primary_score: float, face_scores: Optional[List[float]]) -> float:
    if not face_scores:
        return primary_score
    face_agg = _confidence_weighted_mean(face_scores)
    if face_agg >= FACE_OVERRIDE_THRESHOLD or primary_score >= UNCERTAIN_HIGH:
        return round(max(primary_score, face_agg), 4)
    if face_agg <= UNCERTAIN_LOW and primary_score <= UNCERTAIN_LOW:
        return round(0.85 * primary_score + 0.15 * face_agg, 4)
    return primary_score


def _classify(fake_prob: float) -> str:
    if fake_prob >= UNCERTAIN_HIGH:
        return "fake"
    if fake_prob <= UNCERTAIN_LOW:
        return "real"
    return "uncertain"


async def _dispatch_frame(
    client: httpx.AsyncClient,
    cfg: JobRunnerConfig,
    image_path: str,
    models: str,
) -> Dict[str, Any]:
    with open(image_path, "rb") as f:
        resp = await client.post(
            cfg.worker_url,
            data={"models": models, "api_user": cfg.api_user, "api_secret": cfg.api_secret},
            files={"media": (os.path.basename(image_path), f, "image/jpeg")},
        )
    try:
        payload = resp.json()
    except Exception as exc:
        raise JobExecutionError(f"Invalid response from analysis service (HTTP {resp.status_code}).") from exc

    if resp.status_code == 429:
        raise JobExecutionError("Analysis rate limit reached. Please wait a moment and retry.", status_code=429)

    if resp.status_code >= 400 or payload.get("status") != "success":
        err = payload.get("error") or {}
        err_msg = str(err.get("message") or payload.get("message") or f"HTTP {resp.status_code}")
        err_type = str(err.get("type") or "")
        if "credential" in err_msg.lower() or "api_user" in err_msg.lower() or resp.status_code in (401, 403):
            raise JobConfigError(f"Service authentication failed: {err_msg}", status_code=503)
        if "model" in err_msg.lower() and "," in models:
            return await _dispatch_frame(client, cfg, image_path, models.split(",", 1)[0].strip())
        if "limit" in err_msg.lower() or "quota" in err_msg.lower() or err_type == "usage_limit":
            raise JobExecutionError(f"Service quota exceeded: {err_msg}", status_code=429)
        raise JobExecutionError(f"Analysis service error: {err_msg}", status_code=502)

    return payload


def _parse_sse_score(sse_text: str) -> Optional[float]:
    last_event = None
    for raw_line in sse_text.splitlines():
        line = raw_line.strip()
        if line.startswith("event:"):
            last_event = line[len("event:"):].strip()
        elif line.startswith("data:") and last_event == "complete":
            outputs = json.loads(line[len("data:"):].strip())
            if not isinstance(outputs, list) or not outputs:
                return None
            label_data = outputs[0]
            verdict_text = str(outputs[1] or "") if len(outputs) > 1 else ""
            if label_data is None or "no face detected" in verdict_text.lower():
                return None
            for entry in label_data.get("confidences") or []:
                if str(entry.get("label", "")).strip().lower() == "fake":
                    return round(min(1.0, max(0.0, float(entry.get("confidence", 0.0)))), 4)
    return None


async def _score_aux_frames(cfg: JobRunnerConfig, sampled: List[Dict[str, Any]]) -> List[float]:
    if not cfg.aux_url or not cfg.aux_upload_path or not cfg.aux_call_path or not sampled:
        return []

    headers = {"User-Agent": "HybridDeepfakeDetector/1.0"}
    sem = asyncio.Semaphore(2)
    timeout = httpx.Timeout(45.0, connect=15.0)

    async def check_one(client: httpx.AsyncClient, image_path: str) -> Optional[float]:
        async with sem:
            try:
                with open(image_path, "rb") as f:
                    up_resp = await client.post(
                        f"{cfg.aux_url}{cfg.aux_upload_path}",
                        files={"files": (os.path.basename(image_path), f, "image/jpeg")},
                        headers=headers,
                    )
                if up_resp.status_code >= 400:
                    return None
                remote_path = up_resp.json()[0]
                payload = [{"path": remote_path}, cfg.aux_variant, "ff++", 0.2, 0.5, 0.01, 0.0, 2]
                call_resp = await client.post(
                    f"{cfg.aux_url}{cfg.aux_call_path}",
                    json={"data": payload},
                    headers={**headers, "Content-Type": "application/json"},
                )
                if call_resp.status_code >= 400:
                    return None
                eid = call_resp.json().get("event_id")
                if not eid:
                    return None
                sse_resp = await client.get(
                    f"{cfg.aux_url}{cfg.aux_call_path}/{eid}",
                    headers=headers,
                )
                if sse_resp.status_code >= 400:
                    return None
                return _parse_sse_score(sse_resp.text)
            except Exception:
                return None

    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            results = await asyncio.gather(*(check_one(client, item["path"]) for item in sampled))
        return [r for r in results if isinstance(r, float)]
    except Exception:
        return []


async def run_video_job(
    video_path: str,
    original_filename: Optional[str] = None,
    config: Optional[JobRunnerConfig] = None,
    progress_cb: Optional[Callable[[str, int], None]] = None,
) -> Dict[str, Any]:
    cfg = config or JobRunnerConfig.from_env()
    if not cfg.worker_url or not cfg.api_user or not cfg.api_secret:
        raise JobConfigError("Pipeline inference service is not configured.", status_code=503)

    t0 = time.perf_counter()
    if progress_cb:
        progress_cb("Sampling frames across video stream...", 15)

    video_info = inspect_video_metadata(video_path, original_filename=original_filename)
    frame_scores: List[Dict[str, Any]] = []
    face_scores: List[float] = []

    timeout = httpx.Timeout(cfg.timeout_sec, connect=20.0)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        try:
            with tempfile.TemporaryDirectory(prefix="vid_frames_") as tmp_dir:
                sampled = _sample_uniform_frames(video_path, num_samples=cfg.num_frames, out_dir=tmp_dir)
                if not sampled:
                    raise InvalidVideoError("Failed to extract readable frames from video.")

                async def run_primary_loop() -> List[Dict[str, Any]]:
                    out: List[Dict[str, Any]] = []
                    for idx, frame_item in enumerate(sampled):
                        if idx > 0 and cfg.request_spacing_sec > 0:
                            await asyncio.sleep(cfg.request_spacing_sec)
                        pct = 25 + int(((idx + 1) / len(sampled)) * 65)
                        if progress_cb:
                            progress_cb(
                                f"Extracting semantic & forensic signals (frame {idx + 1}/{len(sampled)})...",
                                pct,
                            )
                        resp_json = await _dispatch_frame(client, cfg, frame_item["path"], cfg.models)
                        score = _extract_frame_score(resp_json.get("type"))
                        if score is not None:
                            out.append({
                                "frame_index": frame_item["frame_index"],
                                "timestamp_sec": frame_item["timestamp_sec"],
                                "fake_probability": score,
                            })
                    return out

                frame_scores, face_scores = await asyncio.gather(
                    run_primary_loop(),
                    _score_aux_frames(cfg, sampled),
                )
        except httpx.TimeoutException as exc:
            raise JobExecutionError(f"Analysis timed out after {cfg.timeout_sec:.0f}s.", status_code=504) from exc
        except httpx.HTTPError as exc:
            raise JobExecutionError("Could not connect to analysis backend service.", status_code=502) from exc

    if not frame_scores:
        raise JobExecutionError("No valid classification scores were produced for this video.", status_code=502)

    scores = [f["fake_probability"] for f in frame_scores]
    primary_fake = _confidence_weighted_mean(scores)
    combined_fake = _fuse_scores(primary_fake, face_scores)
    combined_real = round(1.0 - combined_fake, 4)

    prediction = _classify(combined_fake)
    if prediction == "fake":
        verdict = "Manipulated / Deepfake"
    elif prediction == "real":
        verdict = "Authentic / Real"
    else:
        verdict = "Uncertain / Inconclusive"

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    confidence = round(max(combined_fake, combined_real) * 100.0, 2)

    flagged_fake = sum(1 for s in scores if s >= UNCERTAIN_HIGH)
    flagged_real = sum(1 for s in scores if s <= UNCERTAIN_LOW)
    face_flagged = sum(1 for s in face_scores if s >= FACE_OVERRIDE_THRESHOLD)
    reasons = [
        f"Evaluated {len(scores)} uniformly sampled frames across {video_info['resolution']} video "
        f"({flagged_fake} frames flagged synthetic/manipulated, {flagged_real} frames consistent with authentic media).",
        f"Combined manipulation score: {combined_fake * 100:.1f}%.",
    ]
    if face_flagged > 0:
        reasons.append(
            f"Facial artifact branch flagged {face_flagged} of {len(face_scores)} detected face frames for localized manipulation."
        )
    if prediction == "uncertain":
        reasons.append(
            "Score falls within the ambiguity band (35%–65%), so the verdict is marked Uncertain rather than forcing a binary decision."
        )

    return {
        "prediction": prediction,
        "verdict": verdict,
        "confidence": confidence,
        "fake_probability": combined_fake,
        "real_probability": combined_real,
        "reasons": reasons,
        "metadata": {
            "frames_sampled": len(scores),
            "resolution": video_info["resolution"],
            "duration_sec": video_info["duration_sec"],
            "inference_time_ms": elapsed_ms,
        },
    }


class JobQueueManager:
    """In-memory async job tracker with TTL cleanup."""

    def __init__(self, ttl_seconds: int = 1800):
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._ttl_seconds = ttl_seconds

    def _prune(self) -> None:
        now = time.time()
        expired = [jid for jid, job in self._jobs.items() if now - job["created_at"] > self._ttl_seconds]
        for jid in expired:
            self._jobs.pop(jid, None)

    def create_job(self, tmp_path: str, filename: Optional[str]) -> str:
        self._prune()
        job_id = uuid.uuid4().hex
        self._jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "stage": "Queued for analysis...",
            "progress": 5,
            "result": None,
            "error": None,
            "status_code": None,
            "created_at": time.time(),
        }

        def progress_cb(stage: str, pct: int) -> None:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = "processing"
                self._jobs[job_id]["stage"] = stage
                self._jobs[job_id]["progress"] = pct

        async def _runner() -> None:
            try:
                progress_cb("Preparing video frames...", 10)
                result = await run_video_job(
                    video_path=tmp_path,
                    original_filename=filename,
                    progress_cb=progress_cb,
                )
                self._jobs[job_id]["status"] = "completed"
                self._jobs[job_id]["stage"] = "Analysis complete"
                self._jobs[job_id]["progress"] = 100
                self._jobs[job_id]["result"] = result
            except InvalidVideoError as exc:
                self._jobs[job_id]["status"] = "failed"
                self._jobs[job_id]["error"] = str(exc)
                self._jobs[job_id]["status_code"] = 400
            except (JobConfigError, JobExecutionError) as exc:
                self._jobs[job_id]["status"] = "failed"
                self._jobs[job_id]["error"] = str(exc)
                self._jobs[job_id]["status_code"] = exc.status_code
            except Exception as exc:
                logger.exception("Unexpected error in analysis job %s", job_id)
                self._jobs[job_id]["status"] = "failed"
                self._jobs[job_id]["error"] = f"Analysis failed: {exc}"
                self._jobs[job_id]["status_code"] = 500
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

        asyncio.create_task(_runner())
        return job_id

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        self._prune()
        job = self._jobs.get(job_id)
        if not job:
            return None
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "stage": job["stage"],
            "progress": job["progress"],
            "result": job["result"],
            "error": job["error"],
            "status_code": job["status_code"],
        }
