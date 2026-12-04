"""
Centralized storage path resolution and cache validation helpers.

Ensures consistent directory conventions across raw videos, metadata, splits,
face crops, temporal sequences, optional optical flow, forensic features,
fused embeddings, model artifacts, and evaluation outputs without duplicating
large raw video files.
"""

import os

import cv2
import numpy as np

from src.config import load_config, resolve_path


def get_storage_paths(config=None, root=None):
    """Return resolved absolute paths for every pipeline storage stage."""
    cfg = config if config is not None else load_config()
    data_cfg = cfg.get("data", {})
    cache_cfg = data_cfg.get("cache", {})
    models_cfg = cfg.get("models", {})
    eval_cfg = cfg.get("evaluation", {})

    return {
        "raw_dir": resolve_path(data_cfg.get("raw_dir", "data/raw"), root=root),
        "processed_dir": resolve_path(data_cfg.get("processed_dir", "data/processed"), root=root),
        "metadata_dir": resolve_path(data_cfg.get("metadata_dir", "data/metadata"), root=root),
        "metadata_path": resolve_path(data_cfg.get("metadata_path", "data/metadata/metadata.csv"), root=root),
        "validation_report_path": resolve_path(
            data_cfg.get("validation_report_path", "data/metadata/validation_report.json"),
            root=root,
        ),
        "splits_dir": resolve_path(data_cfg.get("splits_dir", "data/splits"), root=root),
        "semantic_cache_dir": resolve_path(cache_cfg.get("semantic_dir", "data/processed/semantic"), root=root),
        "temporal_cache_dir": resolve_path(cache_cfg.get("temporal_dir", "data/processed/temporal"), root=root),
        "optical_flow_cache_dir": resolve_path(
            cache_cfg.get("optical_flow_dir", "data/processed/optical_flow"), root=root
        ),
        "forensic_cache_dir": resolve_path(cache_cfg.get("forensic_dir", "data/processed/forensic"), root=root),
        "fusion_cache_dir": resolve_path(cache_cfg.get("fusion_dir", "data/processed/fusion"), root=root),
        "semantic_checkpoint": resolve_path(
            models_cfg.get("semantic", {}).get("weights_path", "saved_models/semantic_checkpoint.pth"),
            root=root,
        ),
        "temporal_checkpoint": resolve_path(
            models_cfg.get("temporal", {}).get("weights_path", "saved_models/temporal_checkpoint.pth"),
            root=root,
        ),
        "fusion_model": resolve_path(
            models_cfg.get("fusion", {}).get("model_path", "models/fusion_classifier/fusion_model.pkl"),
            root=root,
        ),
        "evaluation_report": resolve_path(
            eval_cfg.get("evaluation_report_path", "saved_models/test_fusion_evaluation_report.json"),
            root=root,
        ),
        "ablation_report": resolve_path(
            eval_cfg.get("ablation_report_path", "saved_models/ablation_report.json"),
            root=root,
        ),
        "outputs_dir": resolve_path(eval_cfg.get("outputs_dir", "saved_models"), root=root),
    }


def is_cache_stale(cache_path, source_path):
    """Return True if cache_path is missing or older than source_path."""
    if not os.path.exists(cache_path):
        return True
    if not source_path or not os.path.exists(source_path):
        return False
    return os.path.getmtime(cache_path) < os.path.getmtime(source_path)


def validate_cached_face_image(cache_path, expected_size=(224, 224), source_path=None):
    """Validate a cached semantic face image (.jpg). Returns (valid, reason)."""
    if not os.path.exists(cache_path):
        return False, "missing"
    if source_path and is_cache_stale(cache_path, source_path):
        return False, "stale"
    img = cv2.imread(cache_path)
    if img is None:
        return False, "unreadable"
    expected_shape = (expected_size[0], expected_size[1], 3)
    if img.shape != expected_shape:
        return False, f"unexpected_shape:{img.shape}"
    return True, "ok"


def validate_cached_npy(cache_path, expected_shape=None, source_path=None):
    """Validate a cached .npy array for readability, shape, and finite values."""
    if not os.path.exists(cache_path):
        return False, "missing"
    if source_path and is_cache_stale(cache_path, source_path):
        return False, "stale"
    try:
        arr = np.load(cache_path)
    except Exception as exc:
        return False, f"corrupt:{exc}"
    if expected_shape is not None and tuple(arr.shape) != tuple(expected_shape):
        return False, f"unexpected_shape:{arr.shape}"
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        return False, "non_finite"
    return True, "ok"
