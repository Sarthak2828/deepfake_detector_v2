"""
Centralized configuration loader for Hybrid Deepfake Detector.

Reads config/config.yaml relative to the repository root (or an explicit path)
so every module in src/ and scripts at the root share the exact same paths,
dataset flags, model hyperparameters, and feature dimension contracts.
"""

import copy
import os
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(REPO_ROOT, "config", "config.yaml")

DEFAULT_CONFIG = {
    "project": {
        "name": "hybrid-deepfake-detector",
        "version": "1.0.0",
    },
    "data": {
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
        "metadata_dir": "data/metadata",
        "metadata_path": "data/metadata/metadata.csv",
        "validation_report_path": "data/metadata/validation_report.json",
        "splits_dir": "data/splits",
        "image_size": 224,
        "cache": {
            "semantic_dir": "data/processed/semantic",
            "temporal_dir": "data/processed/temporal",
            "optical_flow_dir": "data/processed/optical_flow",
            "forensic_dir": "data/processed/forensic",
            "fusion_dir": "data/processed/fusion",
        },
    },
    "datasets": {
        "celebdf": True,
        "dfd": True,
        "dfdc": False,
        "faceforensics": False,
        "fakeavceleb": False,
        "genvidbench": False,
        "custom": False,
    },
    "preprocessing": {
        "face_detection": {"threshold": 0.9},
        "semantic": {"num_frames": 1, "max_stride": 3},
        "temporal": {
            "sequence_input_type": "rgb_face_crops",
            "optical_flow_method": "farneback",
            "optical_flow_enabled": False,
            "num_frames": 16,
            "max_stride": 3,
        },
        "forensic": {
            "srm_dim": 24,
            "texture_dim": 21,
            "landmark_motion_dim": 12,
            "rppg_dim": 4,
            "validity_flags_dim": 2,
            "total_dim": 63,
            "rppg_window_seconds": 5.0,
            "rppg_max_frames": 150,
        },
    },
    "models": {
        "semantic": {
            "architecture": "efficientnet_b0",
            "input_size": 224,
            "weights_path": "saved_models/semantic_checkpoint.pth",
            "features_dim": 256,
            "num_classes": 2,
        },
        "temporal": {
            "architecture": "resnet18_lstm",
            "input_size": 224,
            "weights_path": "saved_models/temporal_checkpoint.pth",
            "features_dim": 256,
            "cnn_feature_dim": 512,
            "num_frames": 16,
            "lstm_hidden_size": 256,
            "lstm_num_layers": 1,
            "bidirectional": False,
            "num_classes": 2,
        },
        "forensic": {
            "total_dim": 63,
        },
        "fusion": {
            "classifier_type": "svm",
            "model_path": "models/fusion_classifier/fusion_model.pkl",
            "embeddings_dir": "data/processed/fusion",
            "distribution_matching": "mahalanobis_ledoit_wolf",
            "mmd_extension_enabled": False,
            "expected_base_dim": 575,
            "expected_fused_dim": 576,
            "semantic_weight": 1.0,
            "temporal_weight": 1.0,
            "forensic_weight": 1.0,
            "svm": {
                "kernel": "rbf",
                "C_grid": [0.1, 1, 10, 100],
            },
        },
    },
    "inference": {
        "device": "auto",
        "uncertain_margin": 0.05,
    },
    "evaluation": {
        "evaluation_report_path": "saved_models/test_fusion_evaluation_report.json",
        "ablation_report_path": "saved_models/ablation_report.json",
        "train_fusion_report_path": "saved_models/train_fusion_report.json",
        "outputs_dir": "saved_models",
        "seed": 42,
    },
    "training": {
        "batch_size": 16,
        "learning_rate": 0.001,
        "epochs": 10,
        "device": "cuda",
        "seed": 42,
    },
}


def _deep_merge(base, override):
    merged = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(config_path=None):
    """Load config.yaml merged on top of documented defaults."""
    path = config_path or os.environ.get("HDD_CONFIG_PATH") or DEFAULT_CONFIG_PATH
    if not os.path.isabs(path):
        candidate = os.path.join(REPO_ROOT, path)
        if os.path.exists(candidate):
            path = candidate

    if not os.path.exists(path):
        return copy.deepcopy(DEFAULT_CONFIG)

    with open(path, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}

    return _deep_merge(DEFAULT_CONFIG, loaded)


def resolve_path(path, root=None):
    """Resolve a repo-relative path against REPO_ROOT (or a custom root)."""
    if path is None:
        return None
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(root or REPO_ROOT, path))
