import os
import pytest
import torch
from fastapi.testclient import TestClient

import src.api.app as app_module
from src.features.temporal_extractor import TemporalClassifier
from src.modeling.checkpoint_loader import (
    CheckpointCompatibilityError,
    ModelArtifactMissingError,
    inspect_artifacts,
    load_all_artifacts,
    load_temporal_model,
)


def test_missing_checkpoints_raise_explicit_error(tmp_path):
    cfg = {
        "models": {
            "semantic": {"weights_path": str(tmp_path / "missing_sem.pth")},
            "temporal": {"weights_path": str(tmp_path / "missing_temp.pth")},
            "fusion": {"model_path": str(tmp_path / "missing_fus.pkl")},
        }
    }
    status = inspect_artifacts(config=cfg)
    assert status["ready"] is False
    assert len(status["missing_artifacts"]) == 3

    with pytest.raises(ModelArtifactMissingError) as exc_info:
        load_all_artifacts(config=cfg)
    assert exc_info.value.error_code == "MODEL_ARTIFACT_MISSING"
    assert len(exc_info.value.missing_artifacts) == 3


def test_temporal_checkpoint_compatibility_mismatch(tmp_path):
    # Save a 1-layer unidirectional state dict, but configure loader to expect bidirectional=True
    model = TemporalClassifier(lstm_layers=1, bidirectional=False, pretrained=False)
    ckpt_path = tmp_path / "temporal_uni.pth"
    torch.save({"model_state_dict": model.state_dict(), "epoch": 1}, ckpt_path)

    bad_cfg = {
        "models": {
            "temporal": {
                "weights_path": str(ckpt_path),
                "lstm_num_layers": 1,
                "lstm_hidden_size": 256,
                "bidirectional": True,
                "features_dim": 256,
                "cnn_feature_dim": 512,
                "num_classes": 2,
            }
        }
    }
    with pytest.raises(CheckpointCompatibilityError):
        load_temporal_model(path=str(ckpt_path), device=torch.device("cpu"), config=bad_cfg)


def test_api_health_status_metrics_and_missing_artifacts(monkeypatch, tmp_path):
    client = TestClient(app_module.app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # When artifacts are missing -> /status must say ready=False and /predict must return 503 MODEL_ARTIFACT_MISSING
    monkeypatch.setattr(
        app_module,
        "get_pipeline_status",
        lambda: {
            "ready": False,
            "stages": {"semantic": False, "temporal": False, "fusion": False},
            "missing_artifacts": ["saved_models/semantic_checkpoint.pth"],
        },
    )
    r_status = client.get("/status")
    assert r_status.status_code == 200
    assert r_status.json()["ready"] is False
    assert r_status.json()["error_code"] == "MODEL_ARTIFACT_MISSING"

    r_pred = client.post("/predict", files={"file": ("clip.mp4", b"fakebytes", "video/mp4")})
    assert r_pred.status_code == 503
    assert r_pred.json()["error_code"] == "MODEL_ARTIFACT_MISSING"

    # Invalid file extension returns 400
    r_bad_ext = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r_bad_ext.status_code == 400

    # When evaluation report is missing -> /metrics must NOT fabricate numbers
    monkeypatch.setattr(
        app_module,
        "load_config",
        lambda: {
            "project": {"version": "1.0.0"},
            "evaluation": {
                "evaluation_report_path": str(tmp_path / "no_eval.json"),
                "ablation_report_path": str(tmp_path / "no_ablation.json"),
            },
        },
    )
    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    body = r_metrics.json()
    assert body["ready"] is False
    assert body["report"] is None
    assert body["error_code"] == "METRICS_NOT_AVAILABLE"

    # Simulated random /predict/demo route must not exist
    r_demo = client.post("/predict/demo", files={"file": ("clip.mp4", b"fakebytes", "video/mp4")})
    assert r_demo.status_code in (404, 405)


def test_real_saved_artifacts_load_compatibly_if_present():
    status = inspect_artifacts()
    if not status["ready"]:
        pytest.skip("Saved checkpoints not present in this checkout; skipping disk-artifact load verification.")
    loaded = load_all_artifacts()
    assert loaded.semantic_model is not None
    assert loaded.temporal_model is not None
    assert loaded.fusion_bundle["svm"] is not None
    assert loaded.fusion_bundle["scaler"].n_features_in_ == 576
