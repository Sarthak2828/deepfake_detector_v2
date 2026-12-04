"""
Systematic ablation study across all branch combinations and Ledoit-Wolf
distribution-matching configurations.

Strictly fits DistributionMatcher (real-only), StandardScaler, and SVM
GridSearchCV on the TRAIN split, selects C cleanly without touching TEST,
and reports metrics (Accuracy, Macro-F1, Balanced Accuracy, ROC-AUC, EER)
into JSON + CSV outputs.
"""

import argparse
import csv
import json
import os

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.features.fusion import DistributionMatcher, build_fused_vector
from src.modeling.evaluation_utils import compute_classification_metrics

EMBEDDINGS_ROOT = "data/processed/fusion"
REPORT_PATH = "saved_models/ablation_report.json"

MODEL_DEFS = {
    "Semantic only (256-D)": {"use_semantic": True, "use_temporal": False, "use_forensic": False, "use_distribution": False},
    "Semantic + Distribution (257-D)": {"use_semantic": True, "use_temporal": False, "use_forensic": False, "use_distribution": True},
    "Temporal only (256-D)": {"use_semantic": False, "use_temporal": True, "use_forensic": False, "use_distribution": False},
    "Forensic only (63-D)": {"use_semantic": False, "use_temporal": False, "use_forensic": True, "use_distribution": False},
    "Semantic + Temporal (512-D)": {"use_semantic": True, "use_temporal": True, "use_forensic": False, "use_distribution": False},
    "Semantic + Temporal + Distribution (513-D)": {"use_semantic": True, "use_temporal": True, "use_forensic": False, "use_distribution": True},
    "Semantic + Forensic (319-D)": {"use_semantic": True, "use_temporal": False, "use_forensic": True, "use_distribution": False},
    "Temporal + Forensic (319-D)": {"use_semantic": False, "use_temporal": True, "use_forensic": True, "use_distribution": False},
    "Semantic + Temporal + Forensic (575-D, no dist.)": {"use_semantic": True, "use_temporal": True, "use_forensic": True, "use_distribution": False},
    "Full Hybrid (576-D)": {"use_semantic": True, "use_temporal": True, "use_forensic": True, "use_distribution": True},
}


def _load_split(split_name, embeddings_root):
    path = os.path.join(embeddings_root, f"{split_name}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.modeling.extract_embeddings` first."
        )
    data = np.load(path, allow_pickle=True)
    forensic = data["forensic_embeddings"] if "forensic_embeddings" in data.files else None
    return data["semantic_embeddings"], data["temporal_embeddings"], forensic, data["labels"]


def _fuse(sem, temp, forensic, use_semantic, use_temporal, use_forensic, matcher=None):
    n = sem.shape[0]
    sem_arg = sem if use_semantic else np.zeros((n, 0), dtype=np.float32)
    temp_arg = temp if use_temporal else np.zeros((n, 0), dtype=np.float32)
    forensic_arg = forensic if (use_forensic and forensic is not None) else None

    base = build_fused_vector(
        semantic_embeddings=sem_arg,
        temporal_embeddings=temp_arg,
        forensic_embeddings=forensic_arg,
    )
    if matcher is None:
        return base, None
    distribution_scores = matcher.score(base)
    fused = build_fused_vector(
        semantic_embeddings=sem_arg,
        temporal_embeddings=temp_arg,
        forensic_embeddings=forensic_arg,
        distribution_scores=distribution_scores,
    )
    return fused, distribution_scores


def _run_one_model(name, cfg, train, val, test, c_grid):
    train_sem, train_temp, train_forensic, train_labels = train
    val_sem, val_temp, val_forensic, val_labels = val
    test_sem, test_temp, test_forensic, test_labels = test

    use_semantic = cfg["use_semantic"]
    use_temporal = cfg["use_temporal"]
    use_forensic = cfg["use_forensic"] and train_forensic is not None
    use_distribution = cfg["use_distribution"]

    if cfg["use_forensic"] and train_forensic is None:
        raise ValueError(
            f"Ablation configuration '{name}' requires forensic_embeddings in .npz files."
        )

    matcher = None
    if use_distribution:
        base_train, _ = _fuse(train_sem, train_temp, train_forensic, use_semantic, use_temporal, use_forensic)
        real_mask = train_labels == 0
        if real_mask.sum() < 2:
            raise RuntimeError(f"[{name}] Need at least 2 'real' samples in train to fit DistributionMatcher.")
        matcher = DistributionMatcher().fit(base_train[real_mask])

    train_fused, _ = _fuse(train_sem, train_temp, train_forensic, use_semantic, use_temporal, use_forensic, matcher)
    val_fused, _ = _fuse(val_sem, val_temp, val_forensic, use_semantic, use_temporal, use_forensic, matcher)
    test_fused, _ = _fuse(test_sem, test_temp, test_forensic, use_semantic, use_temporal, use_forensic, matcher)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_fused)
    val_scaled = scaler.transform(val_fused)
    test_scaled = scaler.transform(test_fused)

    n_splits = max(2, min(3, int(np.bincount(train_labels).min())))
    search = GridSearchCV(
        SVC(probability=True, class_weight="balanced"),
        {"C": c_grid, "kernel": ["rbf"], "gamma": ["scale"]},
        scoring="f1_macro",
        cv=n_splits,
        n_jobs=-1,
    )
    search.fit(train_scaled, train_labels)
    best_svm = search.best_estimator_

    val_preds = best_svm.predict(val_scaled)
    val_macro_f1 = f1_score(val_labels, val_preds, average="macro", zero_division=0)

    test_preds = best_svm.predict(test_scaled)
    test_probs = best_svm.predict_proba(test_scaled)[:, 1]
    test_metrics = compute_classification_metrics(test_labels, test_preds, test_probs)

    return {
        "model": name,
        "fused_dim": int(train_fused.shape[1]),
        "best_C": search.best_params_["C"],
        "val_macro_f1": float(val_macro_f1),
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
        "test_roc_auc": test_metrics["roc_auc"],
        "test_equal_error_rate": test_metrics["equal_error_rate"],
    }


def run_ablation(embeddings_root=EMBEDDINGS_ROOT, report_path=REPORT_PATH, c_grid=None):
    c_grid = c_grid or [0.1, 1, 10, 100]
    train = _load_split("train", embeddings_root)
    val = _load_split("val", embeddings_root)
    test = _load_split("test", embeddings_root)

    has_forensic = train[2] is not None
    results = []
    for name, cfg in MODEL_DEFS.items():
        if cfg["use_forensic"] and not has_forensic:
            print(f"[skip] {name} (forensic_embeddings absent from .npz)")
            continue
        print(f"--- Running {name} ---")
        results.append(_run_one_model(name, cfg, train, val, test, c_grid))

    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    csv_path = os.path.splitext(report_path)[0] + ".csv"
    if results:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    print(f"\nAblation report saved to {report_path} and {csv_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-root", default=EMBEDDINGS_ROOT)
    parser.add_argument("--report-path", default=REPORT_PATH)
    parser.add_argument("--c-grid", nargs="+", type=float, default=[0.1, 1, 10, 100])
    args = parser.parse_args()
    run_ablation(args.embeddings_root, args.report_path, args.c_grid)


if __name__ == "__main__":
    main()
