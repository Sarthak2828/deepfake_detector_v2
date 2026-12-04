import numpy as np
import pytest
import torch

from src.features.forensic_extractor import FORENSIC_VECTOR_DIM, extract_forensic_details
from src.features.fusion import (
    BASE_FUSED_DIM,
    FINAL_FUSED_DIM,
    DistributionMatcher,
    MaximumMeanDiscrepancyExtension,
    build_fused_vector,
    validate_feature_dimensions,
)
from src.features.semantic_extractor import SemanticClassifier
from src.features.temporal_extractor import TemporalClassifier
from src.modeling.evaluation_utils import compute_classification_metrics, export_evaluation_artifacts
from src.modeling.run_ablation import MODEL_DEFS


def test_semantic_and_temporal_model_shapes():
    sem = SemanticClassifier(num_classes=2, embedding_dim=256, pretrained=False)
    x_sem = torch.randn(2, 3, 224, 224)
    emb_s, logits_s = sem(x_sem)
    assert tuple(emb_s.shape) == (2, 256)
    assert tuple(logits_s.shape) == (2, 2)

    # Default 1-layer unidirectional LSTM (matches config + saved checkpoint)
    temp_uni = TemporalClassifier(lstm_layers=1, bidirectional=False, pretrained=False)
    x_temp = torch.randn(2, 4, 3, 224, 224)
    emb_t, logits_t = temp_uni(x_temp)
    assert tuple(emb_t.shape) == (2, 256)
    assert tuple(logits_t.shape) == (2, 2)
    assert temp_uni.projection is None

    # Configurable bidirectional 2-layer LSTM also projects cleanly to 256-D
    temp_bi = TemporalClassifier(lstm_layers=2, bidirectional=True, pretrained=False)
    emb_b, logits_b = temp_bi(x_temp)
    assert tuple(emb_b.shape) == (2, 256)
    assert tuple(logits_b.shape) == (2, 2)


def test_forensic_dimensions_and_fusion_contract(tmp_path):
    face_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    face_seq = np.random.randint(0, 255, (4, 224, 224, 3), dtype=np.uint8)
    # Missing/non-existent video yields rppg_valid=False (not fabricated) and full 63-D vector
    vec, details = extract_forensic_details(str(tmp_path / "does_not_exist.mp4"), face_img, face_seq)
    assert vec.shape == (FORENSIC_VECTOR_DIM,) == (63,)
    assert np.all(np.isfinite(vec))
    assert np.isfinite(details["srm_mean_energy"])
    assert details["rppg_valid"] is False
    assert details["rppg_peak_ratio"] is None
    assert "rppg" in details["unavailable_groups"]

    # Flat uniform image must not produce NaNs in SRM/texture moments
    flat_img = np.full((224, 224, 3), 128, dtype=np.uint8)
    flat_vec, flat_details = extract_forensic_details(str(tmp_path / "does_not_exist.mp4"), flat_img, face_seq)
    assert np.all(np.isfinite(flat_vec))
    assert np.isfinite(flat_details["srm_mean_energy"])
    assert np.isfinite(flat_details["texture_entropy"])

    sem_emb = np.random.randn(6, 256).astype(np.float32)
    temp_emb = np.random.randn(6, 256).astype(np.float32)
    for_emb = np.random.randn(6, 63).astype(np.float32)

    base = build_fused_vector(sem_emb, temp_emb, forensic_embeddings=for_emb, validate_dims=True)
    assert base.shape == (6, BASE_FUSED_DIM)

    matcher = DistributionMatcher().fit(base[:3])
    dist = matcher.score(base)
    fused = build_fused_vector(
        sem_emb, temp_emb, forensic_embeddings=for_emb, distribution_scores=dist, validate_dims=True
    )
    assert fused.shape == (6, FINAL_FUSED_DIM)
    _, verified_dim = validate_feature_dimensions(sem_emb, temp_emb, for_emb, dist, require_full=True)
    assert verified_dim == 576

    with pytest.raises(ValueError):
        build_fused_vector(np.zeros((2, 128)), temp_emb, validate_dims=True)

    mmd = MaximumMeanDiscrepancyExtension()
    with pytest.raises(NotImplementedError):
        mmd.fit(base)


def test_evaluation_utils_and_ablation_defs(tmp_path):
    assert len(MODEL_DEFS) >= 8
    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 1, 1, 1, 0])
    y_prob = np.array([0.1, 0.6, 0.9, 0.8, 0.4])
    report = compute_classification_metrics(y_true, y_pred, y_prob)
    assert report["equal_error_rate"] is not None
    assert "real" in report["per_class"] and "fake" in report["per_class"]

    out_json = tmp_path / "eval.json"
    artifacts = export_evaluation_artifacts(report, str(out_json))
    assert (tmp_path / "eval.json").exists()
    assert (tmp_path / "eval_metrics.csv").exists()
    assert artifacts["confusion_matrix_png"].endswith(".png")
