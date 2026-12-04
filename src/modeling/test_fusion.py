"""
Fusion (hybrid) branch — final, one-time test-set evaluation.

Loads the SVM + StandardScaler + DistributionMatcher bundle via checkpoint_loader
and evaluates it on data/processed/fusion/test.npz without leaking test samples into
fitting or model selection.
"""

import argparse
import os

import numpy as np

from src.features.fusion import build_fused_vector
from src.modeling.checkpoint_loader import load_fusion_bundle
from src.modeling.evaluation_utils import (
    CLASS_NAMES,
    compute_classification_metrics,
    export_evaluation_artifacts,
)

EMBEDDINGS_ROOT = "data/processed/fusion"
MODEL_PATH = "models/fusion_classifier/fusion_model.pkl"
REPORT_PATH = "saved_models/test_fusion_evaluation_report.json"


def _fuse_with_bundle(semantic_emb, temporal_emb, forensic_emb, bundle):
    matcher = bundle["distribution_matcher"]
    semantic_weight = bundle["semantic_weight"]
    temporal_weight = bundle["temporal_weight"]
    forensic_weight = bundle.get("forensic_weight", 1.0)
    uses_forensic = bundle.get("uses_forensic", False)

    forensic_arg = forensic_emb if uses_forensic else None

    base = build_fused_vector(
        semantic_emb,
        temporal_emb,
        semantic_weight=semantic_weight,
        temporal_weight=temporal_weight,
        forensic_embeddings=forensic_arg,
        forensic_weight=forensic_weight,
        validate_dims=uses_forensic,
    )
    distribution_scores = matcher.score(base)
    return build_fused_vector(
        semantic_emb,
        temporal_emb,
        semantic_weight=semantic_weight,
        temporal_weight=temporal_weight,
        forensic_embeddings=forensic_arg,
        forensic_weight=forensic_weight,
        distribution_scores=distribution_scores,
        validate_dims=uses_forensic,
    )


def evaluate_fusion(embeddings_root=EMBEDDINGS_ROOT, model_path=MODEL_PATH, report_path=REPORT_PATH):
    test_path = os.path.join(embeddings_root, "test.npz")
    if not os.path.exists(test_path):
        raise FileNotFoundError(
            f"{test_path} not found. Run `python -m src.modeling.extract_embeddings` first."
        )

    bundle = load_fusion_bundle(path=model_path)
    data = np.load(test_path, allow_pickle=True)
    semantic_emb, temporal_emb, labels = (
        data["semantic_embeddings"],
        data["temporal_embeddings"],
        data["labels"],
    )
    forensic_emb = data["forensic_embeddings"] if "forensic_embeddings" in data.files else None

    fused = _fuse_with_bundle(semantic_emb, temporal_emb, forensic_emb, bundle)
    fused_scaled = bundle["scaler"].transform(fused)

    preds = bundle["svm"].predict(fused_scaled)
    probs = bundle["svm"].predict_proba(fused_scaled)[:, 1]  # P(fake)

    metrics = compute_classification_metrics(labels, preds, probs)
    metrics["fused_dim"] = int(fused.shape[1])

    print("\n" + "=" * 55)
    print("FUSION (HYBRID) BRANCH — FINAL TEST SET EVALUATION")
    print("=" * 55)
    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Precision (fake):  {metrics['precision']:.4f}")
    print(f"Recall (fake):     {metrics['recall']:.4f}")
    print(f"F1 (fake):         {metrics['f1_score']:.4f}")
    print(f"Macro-F1:          {metrics['macro_f1']:.4f}")
    print(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"ROC-AUC:           {metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "ROC-AUC:           N/A")
    print(
        f"Equal Error Rate:  {metrics['equal_error_rate']:.4f}"
        if metrics["equal_error_rate"] is not None
        else "Equal Error Rate:  N/A"
    )
    print(f"\nConfusion Matrix (rows=true, cols=pred) {CLASS_NAMES}:")
    print(np.array(metrics["confusion_matrix"]))

    artifacts = export_evaluation_artifacts(
        metrics,
        report_path,
        title="Hybrid Fusion Confusion Matrix",
    )
    print(f"\nSaved evaluation artifacts: {artifacts}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-root", default=EMBEDDINGS_ROOT)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--report-path", default=REPORT_PATH)
    args = parser.parse_args()
    evaluate_fusion(args.embeddings_root, args.model_path, args.report_path)


if __name__ == "__main__":
    main()
