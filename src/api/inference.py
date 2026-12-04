"""
Live single-video inference orchestration for the Hybrid Deepfake Detector.

Runs the complete multi-modal research pipeline:
  1. Video frame sampling & face detection (semantic crop + 16-frame temporal sequence)
  2. Handcrafted 63-D forensic extraction (SRM, LBP/texture, landmark motion, rPPG + validity flags)
  3. Neural feature extraction (EfficientNet-B0 256-D + ResNet-18/LSTM 256-D)
  4. Feature fusion (575-D) + Ledoit-Wolf Mahalanobis distance (1-D) -> 576-D
  5. Saved StandardScaler + RBF-SVM classification
"""

import os
import time
import uuid

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.config import load_config
from src.features.forensic_extractor import FORENSIC_VECTOR_DIM, extract_forensic_details
from src.features.fusion import (
    BASE_FUSED_DIM,
    FINAL_FUSED_DIM,
    SEMANTIC_DIM,
    TEMPORAL_DIM,
    build_fused_vector,
)
from src.modeling.checkpoint_loader import (
    ModelArtifactMissingError,
    inspect_artifacts,
    load_all_artifacts,
)
from src.preprocessing.face_detection import detect_face
from src.preprocessing.frame_sampler import sample_frames

# Preserve backward-compatible exception name alongside structured ModelArtifactMissingError
ModelNotReadyError = ModelArtifactMissingError

# Must match extract_embeddings.py's transforms exactly.
_semantic_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

_temporal_normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)


class PipelineBundle:
    """Process-lifetime singleton wrapper for loaded checkpoints and configuration."""

    def __init__(self, config_path=None):
        self.config_path = config_path
        self.config = None
        self.artifacts = None

    def reset(self):
        self.artifacts = None
        self.config = None

    def ensure_loaded(self, semantic_path=None, temporal_path=None, fusion_path=None):
        if self.artifacts is not None:
            return self.artifacts
        self.config = load_config(self.config_path)
        self.artifacts = load_all_artifacts(
            config=self.config,
            semantic_path=semantic_path,
            temporal_path=temporal_path,
            fusion_path=fusion_path,
        )
        return self.artifacts


_bundle = PipelineBundle()


def _prepare_semantic_input(face_image_bgr):
    rgb = cv2.cvtColor(face_image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    return _semantic_transform(pil_image)


def _prepare_temporal_input(face_sequence_bgr):
    sequence = face_sequence_bgr[..., ::-1].copy()  # BGR -> RGB, matches temporal_dataset.py
    sequence = torch.from_numpy(sequence).permute(0, 3, 1, 2).float() / 255.0
    sequence = torch.stack([_temporal_normalize(frame) for frame in sequence])
    return sequence


def _decide_classification(fake_probability, uncertain_margin=0.05):
    if abs(fake_probability - 0.5) < uncertain_margin:
        return "UNCERTAIN", "uncertain", "Uncertain / Borderline (Requires Review)"
    if fake_probability >= 0.5:
        return "FAKE", "fake", "Manipulated / Deepfake"
    return "REAL", "real", "Authentic / Real"


@torch.no_grad()
def predict_video(video_path, video_id=None, bundle=None):
    """Run full multi-modal hybrid inference on a single video file."""
    start_time = time.perf_counter()
    pipe = bundle or _bundle
    artifacts = pipe.ensure_loaded()
    cfg = pipe.config or load_config()
    device = artifacts.device

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    vid = video_id or f"vid_{uuid.uuid4().hex[:12]}"
    warnings_list = []

    num_frames = int(cfg.get("models", {}).get("temporal", {}).get("num_frames", 16))
    uncertain_margin = float(cfg.get("inference", {}).get("uncertain_margin", 0.05))

    # 1. Semantic key frame face crop
    single_frame = sample_frames(video_path, num_frames=1, allow_empty=False)
    face_image = detect_face(single_frame[0])  # [224, 224, 3] uint8 BGR

    # 2. Temporal frame sequence
    sequence_frames = sample_frames(
        video_path, num_frames=num_frames, size=(224, 224), allow_empty=False
    )
    face_sequence = np.zeros((num_frames, 224, 224, 3), dtype=np.uint8)
    for i in range(sequence_frames.shape[0]):
        face_sequence[i] = detect_face(sequence_frames[i])

    # 3. Handcrafted 63-D forensic features (preserves exact availability flags without fabrication)
    forensic_vector, forensic_details = extract_forensic_details(
        video_path, face_image, face_sequence
    )
    if forensic_vector.shape != (FORENSIC_VECTOR_DIM,):
        raise AssertionError(
            f"Forensic vector dim mismatch: expected {FORENSIC_VECTOR_DIM}, got {forensic_vector.shape}"
        )
    if forensic_details["unavailable_groups"]:
        warnings_list.append(
            "Unavailable forensic signal(s): "
            + ", ".join(forensic_details["unavailable_groups"])
            + " (marked invalid via validity flags; not fabricated)."
        )

    # 4. Neural branch embeddings
    semantic_tensor = _prepare_semantic_input(face_image).unsqueeze(0).to(device)
    temporal_tensor = _prepare_temporal_input(face_sequence).unsqueeze(0).to(device)

    semantic_embedding, semantic_logits = artifacts.semantic_model(semantic_tensor)
    temporal_embedding, temporal_logits = artifacts.temporal_model(temporal_tensor)

    semantic_emb_np = semantic_embedding.cpu().numpy()
    temporal_emb_np = temporal_embedding.cpu().numpy()
    forensic_emb_np = forensic_vector[np.newaxis, :]

    if semantic_emb_np.shape != (1, SEMANTIC_DIM):
        raise AssertionError(f"Expected semantic embedding (1, {SEMANTIC_DIM}), got {semantic_emb_np.shape}")
    if temporal_emb_np.shape != (1, TEMPORAL_DIM):
        raise AssertionError(f"Expected temporal embedding (1, {TEMPORAL_DIM}), got {temporal_emb_np.shape}")

    sem_prob_fake = float(torch.softmax(semantic_logits, dim=1)[0, 1].item())
    temp_prob_fake = float(torch.softmax(temporal_logits, dim=1)[0, 1].item())

    # 5. Feature fusion + Ledoit-Wolf Mahalanobis distance + SVM prediction
    fusion_bundle = artifacts.fusion_bundle
    matcher = fusion_bundle["distribution_matcher"]
    semantic_weight = fusion_bundle.get("semantic_weight", 1.0)
    temporal_weight = fusion_bundle.get("temporal_weight", 1.0)
    forensic_weight = fusion_bundle.get("forensic_weight", 1.0)
    uses_forensic = bool(fusion_bundle.get("uses_forensic", False))

    forensic_arg = forensic_emb_np if uses_forensic else None

    base_fused = build_fused_vector(
        semantic_emb_np,
        temporal_emb_np,
        semantic_weight=semantic_weight,
        temporal_weight=temporal_weight,
        forensic_embeddings=forensic_arg,
        forensic_weight=forensic_weight,
        validate_dims=True,
    )
    if uses_forensic and base_fused.shape != (1, BASE_FUSED_DIM):
        raise AssertionError(f"Expected {BASE_FUSED_DIM}-D base fused vector, got {base_fused.shape}")

    distribution_score = float(matcher.score(base_fused)[0])
    fused = build_fused_vector(
        semantic_emb_np,
        temporal_emb_np,
        semantic_weight=semantic_weight,
        temporal_weight=temporal_weight,
        forensic_embeddings=forensic_arg,
        forensic_weight=forensic_weight,
        distribution_scores=np.array([distribution_score]),
        validate_dims=True,
    )
    if uses_forensic and fused.shape != (1, FINAL_FUSED_DIM):
        raise AssertionError(f"Expected {FINAL_FUSED_DIM}-D final fused vector, got {fused.shape}")

    fused_scaled = fusion_bundle["scaler"].transform(fused)
    probs = fusion_bundle["svm"].predict_proba(fused_scaled)[0]  # [P(real), P(fake)]

    fake_probability = float(probs[1])
    real_probability = float(probs[0])
    classification, prediction, verdict = _decide_classification(
        fake_probability, uncertain_margin=uncertain_margin
    )
    if classification == "UNCERTAIN":
        warnings_list.append(
            f"Prediction probability ({fake_probability:.3f}) falls inside uncertainty margin (+/-{uncertain_margin:.2f} around 0.50)."
        )

    confidence = float(max(fake_probability, real_probability) * 100.0)
    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 1)

    srm_energy = forensic_details["srm_mean_energy"]
    texture_entropy = forensic_details["texture_entropy"]
    landmark_motion_mean = forensic_details["landmark_motion_mean"]
    rppg_peak_ratio = forensic_details["rppg_peak_ratio"]
    landmark_valid = forensic_details["landmark_valid"]
    rppg_valid = forensic_details["rppg_valid"]

    reasons = [
        f"Semantic Spatial Branch (EfficientNet-B0): {sem_prob_fake * 100:.1f}% manipulation probability ({'Spatial artifacts detected' if sem_prob_fake >= 0.5 else 'Normal facial appearance'}).",
        f"Temporal Branch (ResNet-18 + LSTM): {temp_prob_fake * 100:.1f}% manipulation probability ({'Temporal inconsistency detected' if temp_prob_fake >= 0.5 else 'Consistent inter-frame evolution'}).",
        f"Ledoit-Wolf Mahalanobis Distance: {distribution_score:.2f} from reference real distribution.",
        (
            f"Forensic Signals (63-D): SRM mean energy={srm_energy:.4f}, "
            f"landmark_valid={landmark_valid}, rppg_valid={rppg_valid}."
        ),
    ]

    return {
        "video_id": vid,
        "model_version": artifacts.model_version,
        "classification": classification,
        "prediction": prediction,
        "verdict": verdict,
        "confidence": round(confidence, 2),
        "fake_probability": round(fake_probability, 4),
        "real_probability": round(real_probability, 4),
        "processing_time_ms": elapsed_ms,
        "signals": {
            "distribution_score": round(distribution_score, 4),
            "landmark_motion_valid": landmark_valid,
            "rppg_valid": rppg_valid,
        },
        "reasons": reasons,
        "branch_scores": {
            "semantic_spatial": {
                "score": round(sem_prob_fake, 4),
                "embedding_dim": SEMANTIC_DIM,
                "label": "Suspicious Spatial Artifacts" if sem_prob_fake >= 0.5 else "Normal Face Geometry",
            },
            "temporal_consistency": {
                "score": round(temp_prob_fake, 4),
                "embedding_dim": TEMPORAL_DIM,
                "label": "Inter-frame Inconsistency" if temp_prob_fake >= 0.5 else "Natural Temporal Flow",
            },
            "distribution_distance": {
                "mahalanobis_distance": round(distribution_score, 4),
                "metric": "mahalanobis_ledoit_wolf",
            },
        },
        "forensic_signals": {
            "srm_residual_noise": round(srm_energy, 4),
            "texture_entropy": round(texture_entropy, 4) if texture_entropy is not None else None,
            "facial_landmark_jitter": round(landmark_motion_mean, 4) if landmark_motion_mean is not None else None,
            "rppg_biological_pulse_ratio": round(rppg_peak_ratio, 4) if rppg_peak_ratio is not None else None,
            "landmark_motion_valid": landmark_valid,
            "rppg_valid": rppg_valid,
            "unavailable_groups": forensic_details["unavailable_groups"],
        },
        "warnings": warnings_list,
        "errors": [],
        "metadata": {
            "device": str(device).upper(),
            "frames_sampled": num_frames,
            "fused_dim": int(fused.shape[1]),
            "inference_time_ms": elapsed_ms,
        },
    }


def get_pipeline_status(config_path=None):
    """Expose artifact readiness status without loading models into RAM."""
    cfg = load_config(config_path)
    return inspect_artifacts(config=cfg)
