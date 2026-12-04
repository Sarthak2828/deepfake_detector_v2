"""
Centralized model checkpoint loading, compatibility verification, and device selection.

All inference and evaluation scripts should load saved artifacts through this module
so missing checkpoints raise structured MODEL_ARTIFACT_MISSING errors (never falling
back to random weights) and architecture mismatches fail loudly with clear diagnostics.
"""

from dataclasses import dataclass
import logging
import os

import joblib
import torch

from src.config import load_config, resolve_path
from src.features.fusion import (
    BASE_FUSED_DIM,
    FINAL_FUSED_DIM,
    FORENSIC_DIM,
    SEMANTIC_DIM,
    TEMPORAL_DIM,
)
from src.features.semantic_extractor import SemanticClassifier
from src.features.temporal_extractor import TemporalClassifier

logger = logging.getLogger(__name__)


class ModelArtifactMissingError(FileNotFoundError):
    """Raised when one or more required trained model artifacts do not exist."""

    error_code = "MODEL_ARTIFACT_MISSING"

    def __init__(self, missing_artifacts, stages=None, message=None):
        self.missing_artifacts = list(missing_artifacts)
        self.stages = dict(stages or {})
        if message is None:
            message = (
                "Missing required trained model artifact(s): "
                + ", ".join(self.missing_artifacts)
                + ". Verify the configured artifact paths in config/config.yaml."
            )
        super().__init__(message)


class CheckpointCompatibilityError(RuntimeError):
    """Raised when a checkpoint exists on disk but fails architecture validation."""

    error_code = "CHECKPOINT_INCOMPATIBLE"


@dataclass
class LoadedArtifacts:
    device: torch.device
    semantic_model: SemanticClassifier
    temporal_model: TemporalClassifier
    fusion_bundle: dict
    model_version: str
    artifact_paths: dict


def select_device(requested="auto"):
    """Select CUDA when requested/auto and available; otherwise fall back to CPU."""
    req = str(requested or "auto").lower()
    if req in ("auto", "cuda", "gpu") and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        if req == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested in config but unavailable; falling back to CPU.")
        device = torch.device("cpu")
    return device


def _resolve_artifact_paths(config=None, semantic_path=None, temporal_path=None, fusion_path=None):
    cfg = config if config is not None else load_config()
    models_cfg = cfg.get("models", {})
    sem = semantic_path or models_cfg.get("semantic", {}).get(
        "weights_path", "saved_models/semantic_checkpoint.pth"
    )
    temp = temporal_path or models_cfg.get("temporal", {}).get(
        "weights_path", "saved_models/temporal_checkpoint.pth"
    )
    fus = fusion_path or models_cfg.get("fusion", {}).get(
        "model_path", "models/fusion_classifier/fusion_model.pkl"
    )
    return {
        "semantic": resolve_path(sem),
        "temporal": resolve_path(temp),
        "fusion": resolve_path(fus),
    }


def inspect_artifacts(config=None, semantic_path=None, temporal_path=None, fusion_path=None):
    """Inspect whether required model artifacts exist without loading weights into RAM."""
    paths = _resolve_artifact_paths(
        config=config,
        semantic_path=semantic_path,
        temporal_path=temporal_path,
        fusion_path=fusion_path,
    )
    stages = {name: os.path.isfile(path) for name, path in paths.items()}
    missing = [paths[name] for name, exists in stages.items() if not exists]
    return {
        "ready": len(missing) == 0,
        "stages": stages,
        "paths": paths,
        "missing_artifacts": missing,
    }


def _extract_state_dict(checkpoint, checkpoint_path):
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"], checkpoint
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"], checkpoint
        if all(isinstance(k, str) for k in checkpoint.keys()):
            return checkpoint, {}
    raise CheckpointCompatibilityError(
        f"Unrecognized PyTorch checkpoint format at {checkpoint_path}."
    )


def load_semantic_model(path=None, device=None, config=None):
    """Load and verify the semantic EfficientNet-B0 checkpoint."""
    cfg = config if config is not None else load_config()
    sem_cfg = cfg.get("models", {}).get("semantic", {})
    paths = _resolve_artifact_paths(config=cfg, semantic_path=path)
    sem_path = paths["semantic"]

    if not os.path.isfile(sem_path):
        raise ModelArtifactMissingError([sem_path], {"semantic": False})

    dev = device or select_device(cfg.get("inference", {}).get("device", "auto"))
    checkpoint = torch.load(sem_path, map_location=dev, weights_only=False)
    state_dict, meta = _extract_state_dict(checkpoint, sem_path)

    expected_dim = int(sem_cfg.get("features_dim", SEMANTIC_DIM))
    num_classes = int(sem_cfg.get("num_classes", 2))
    input_size = int(sem_cfg.get("input_size", 224))

    emb_weight = state_dict.get("embedding_head.1.weight")
    if emb_weight is not None and int(emb_weight.shape[0]) != expected_dim:
        raise CheckpointCompatibilityError(
            f"Semantic checkpoint embedding_dim={int(emb_weight.shape[0])} does not match configured features_dim={expected_dim}."
        )

    model = SemanticClassifier(
        num_classes=num_classes,
        embedding_dim=expected_dim,
        input_size=input_size,
        pretrained=False,
    ).to(dev)
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise CheckpointCompatibilityError(
            f"Failed to load semantic checkpoint {sem_path}: {exc}"
        ) from exc

    model.eval()
    logger.info(
        "Loaded semantic checkpoint from %s (epoch=%s, device=%s)",
        sem_path,
        meta.get("epoch", "?"),
        dev,
    )
    return model, meta


def _infer_lstm_topology(state_dict):
    layer_indices = []
    for key in state_dict:
        if key.startswith("lstm.weight_ih_l"):
            suffix = key[len("lstm.weight_ih_l"):].split("_")[0]
            if suffix.isdigit():
                layer_indices.append(int(suffix))
    num_layers = max(layer_indices) + 1 if layer_indices else 1
    bidirectional = any("_reverse" in key for key in state_dict)
    w_hh = state_dict.get("lstm.weight_hh_l0")
    hidden_size = int(w_hh.shape[1]) if w_hh is not None else 256
    return num_layers, hidden_size, bidirectional


def load_temporal_model(path=None, device=None, config=None):
    """Load and verify the temporal ResNet-18 + LSTM checkpoint."""
    cfg = config if config is not None else load_config()
    temp_cfg = cfg.get("models", {}).get("temporal", {})
    paths = _resolve_artifact_paths(config=cfg, temporal_path=path)
    temp_path = paths["temporal"]

    if not os.path.isfile(temp_path):
        raise ModelArtifactMissingError([temp_path], {"temporal": False})

    dev = device or select_device(cfg.get("inference", {}).get("device", "auto"))
    checkpoint = torch.load(temp_path, map_location=dev, weights_only=False)
    state_dict, meta = _extract_state_dict(checkpoint, temp_path)

    ckpt_layers, ckpt_hidden, ckpt_bidir = _infer_lstm_topology(state_dict)
    cfg_layers = int(temp_cfg.get("lstm_num_layers", 1))
    cfg_hidden = int(temp_cfg.get("lstm_hidden_size", 256))
    cfg_bidir = bool(temp_cfg.get("bidirectional", False))

    if (ckpt_layers, ckpt_hidden, ckpt_bidir) != (cfg_layers, cfg_hidden, cfg_bidir):
        raise CheckpointCompatibilityError(
            "Temporal checkpoint topology mismatch: "
            f"checkpoint=(layers={ckpt_layers}, hidden={ckpt_hidden}, bidirectional={ckpt_bidir}) "
            f"vs config=(layers={cfg_layers}, hidden={cfg_hidden}, bidirectional={cfg_bidir})."
        )

    model = TemporalClassifier(
        cnn_feature_dim=int(temp_cfg.get("cnn_feature_dim", 512)),
        embedding_dim=int(temp_cfg.get("features_dim", TEMPORAL_DIM)),
        hidden_size=cfg_hidden,
        lstm_layers=cfg_layers,
        bidirectional=cfg_bidir,
        num_classes=int(temp_cfg.get("num_classes", 2)),
        pretrained=False,
    ).to(dev)
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise CheckpointCompatibilityError(
            f"Failed to load temporal checkpoint {temp_path}: {exc}"
        ) from exc

    model.eval()
    logger.info(
        "Loaded temporal checkpoint from %s (epoch=%s, layers=%d, bidirectional=%s, device=%s)",
        temp_path,
        meta.get("epoch", "?"),
        cfg_layers,
        cfg_bidir,
        dev,
    )
    return model, meta


def load_fusion_bundle(path=None, config=None):
    """Load and validate the saved fusion SVM + StandardScaler + DistributionMatcher bundle."""
    cfg = config if config is not None else load_config()
    fusion_cfg = cfg.get("models", {}).get("fusion", {})
    paths = _resolve_artifact_paths(config=cfg, fusion_path=path)
    fus_path = paths["fusion"]

    if not os.path.isfile(fus_path):
        raise ModelArtifactMissingError([fus_path], {"fusion": False})

    bundle = joblib.load(fus_path)
    if not isinstance(bundle, dict):
        raise CheckpointCompatibilityError(f"Fusion bundle at {fus_path} is not a dict.")

    required_keys = {"svm", "scaler", "distribution_matcher"}
    missing_keys = sorted(required_keys - set(bundle.keys()))
    if missing_keys:
        raise CheckpointCompatibilityError(
            f"Fusion bundle {fus_path} missing required keys: {missing_keys}"
        )

    uses_forensic = bool(bundle.get("uses_forensic", False))
    expected_base = int(fusion_cfg.get("expected_base_dim", BASE_FUSED_DIM)) if uses_forensic else (SEMANTIC_DIM + TEMPORAL_DIM)
    expected_fused = expected_base + 1

    matcher = bundle["distribution_matcher"]
    scaler = bundle["scaler"]
    svm = bundle["svm"]

    if getattr(matcher, "mean_", None) is None or int(matcher.mean_.shape[0]) != expected_base:
        actual = None if getattr(matcher, "mean_", None) is None else int(matcher.mean_.shape[0])
        raise CheckpointCompatibilityError(
            f"DistributionMatcher dim mismatch: expected {expected_base}, got {actual}."
        )
    if getattr(scaler, "n_features_in_", None) != expected_fused:
        raise CheckpointCompatibilityError(
            f"StandardScaler n_features_in_ mismatch: expected {expected_fused}, got {getattr(scaler, 'n_features_in_', None)}."
        )
    if getattr(svm, "n_features_in_", None) != expected_fused:
        raise CheckpointCompatibilityError(
            f"SVM n_features_in_ mismatch: expected {expected_fused}, got {getattr(svm, 'n_features_in_', None)}."
        )

    logger.info(
        "Loaded fusion bundle from %s (uses_forensic=%s, fused_dim=%d)",
        fus_path,
        uses_forensic,
        expected_fused,
    )
    return bundle


def load_all_artifacts(
    config=None,
    semantic_path=None,
    temporal_path=None,
    fusion_path=None,
    device=None,
):
    """Inspect all artifacts, verify existence together, load and validate compatibility."""
    cfg = config if config is not None else load_config()
    status = inspect_artifacts(
        config=cfg,
        semantic_path=semantic_path,
        temporal_path=temporal_path,
        fusion_path=fusion_path,
    )
    if not status["ready"]:
        raise ModelArtifactMissingError(
            status["missing_artifacts"],
            stages=status["stages"],
        )

    dev = device or select_device(cfg.get("inference", {}).get("device", "auto"))
    sem_model, sem_meta = load_semantic_model(
        path=status["paths"]["semantic"], device=dev, config=cfg
    )
    temp_model, temp_meta = load_temporal_model(
        path=status["paths"]["temporal"], device=dev, config=cfg
    )
    fusion_bundle = load_fusion_bundle(path=status["paths"]["fusion"], config=cfg)

    version = (
        f"{cfg.get('project', {}).get('version', '1.0.0')}"
        f"-s{sem_meta.get('epoch', 'x')}-t{temp_meta.get('epoch', 'x')}"
    )
    return LoadedArtifacts(
        device=dev,
        semantic_model=sem_model,
        temporal_model=temp_model,
        fusion_bundle=fusion_bundle,
        model_version=version,
        artifact_paths=status["paths"],
    )
