"""
Shared evaluation metric calculation and artifact export utilities.

Note: This module only implements offline evaluation calculations and report
writers (JSON, CSV, confusion-matrix PNG). It must never leak test labels into
training, scaling, or threshold fitting.
"""

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

CLASS_NAMES = ["real", "fake"]


def compute_equal_error_rate(y_true, y_scores):
    """Compute Equal Error Rate (EER) where FPR == FNR (= 1 - TPR). Returns None if single-class."""
    y_true = np.asarray(y_true)
    if y_scores is None or len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, np.asarray(y_scores))
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def compute_classification_metrics(y_true, y_pred, y_prob=None):
    """Compute binary classification metrics, per-class breakdown, ROC-AUC, EER, and CM."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    accuracy = float(accuracy_score(y_true, y_pred))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred))
    precision_pos = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    recall_pos = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_pos = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    per_class = {}
    for label_idx, name in enumerate(CLASS_NAMES):
        per_class[name] = {
            "precision": float(precision_score(y_true, y_pred, pos_label=label_idx, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, pos_label=label_idx, zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, pos_label=label_idx, zero_division=0)),
            "support": int((y_true == label_idx).sum()),
        }

    roc_auc = None
    eer = None
    if y_prob is not None and len(np.unique(y_true)) == 2:
        y_prob_arr = np.asarray(y_prob, dtype=np.float64)
        roc_auc = float(roc_auc_score(y_true, y_prob_arr))
        eer = compute_equal_error_rate(y_true, y_prob_arr)

    text_report = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES, zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision": precision_pos,
        "recall": recall_pos,
        "f1_score": f1_pos,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc,
        "roc_auc": roc_auc,
        "equal_error_rate": eer,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": text_report,
        "num_real_test": int((y_true == 0).sum()),
        "num_fake_test": int((y_true == 1).sum()),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
    }


def save_confusion_matrix_plot(cm, out_path, title="Confusion Matrix"):
    """Save a readable confusion matrix PNG image."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(
                j,
                i,
                f"{cm_arr[i, j]}",
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def export_evaluation_artifacts(report, report_path, csv_path=None, cm_image_path=None, title="Confusion Matrix"):
    """Persist JSON report alongside optional CSV summary and confusion matrix PNG."""
    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    stem, _ = os.path.splitext(report_path)
    csv_target = csv_path or f"{stem}_metrics.csv"
    with open(csv_target, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key in (
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1_score",
            "macro_f1",
            "roc_auc",
            "equal_error_rate",
            "num_real_test",
            "num_fake_test",
            "false_positives",
            "false_negatives",
        ):
            if key in report:
                writer.writerow([key, report[key]])

    cm_target = cm_image_path or f"{stem}_confusion_matrix.png"
    if "confusion_matrix" in report:
        save_confusion_matrix_plot(report["confusion_matrix"], cm_target, title=title)
    return {"json": report_path, "csv": csv_target, "confusion_matrix_png": cm_target}
