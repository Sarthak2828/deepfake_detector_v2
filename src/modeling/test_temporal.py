"""Temporal branch (ResNet-18 + LSTM) — final, one-time test-set evaluation."""

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from src.modeling.checkpoint_loader import load_temporal_model, select_device
from src.modeling.evaluation_utils import (
    compute_classification_metrics,
    export_evaluation_artifacts,
)
from src.preprocessing.temporal_dataset import get_dataloaders

CHECKPOINT_PATH = "saved_models/temporal_checkpoint.pth"
REPORT_PATH = "saved_models/test_temporal_evaluation_report.json"


def load_model(device):
    model, checkpoint = load_temporal_model(path=CHECKPOINT_PATH, device=device)
    print(
        f"Loaded checkpoint from epoch {checkpoint.get('epoch', '?')} "
        f"(selected on Val Macro-F1: {checkpoint.get('val_macro_f1', float('nan')):.4f}, "
        f"Val Acc: {checkpoint.get('val_accuracy', float('nan')):.4f})"
    )
    return model


@torch.no_grad()
def run_inference(model, loader, device):
    all_preds = []
    all_labels = []
    all_fake_probs = []

    for sequences, labels in loader:
        sequences = sequences.to(device)
        _, logits = model(sequences)

        probs = F.softmax(logits, dim=1)
        fake_probs = probs[:, 1].cpu().numpy()
        preds = torch.argmax(logits, dim=1).cpu().numpy()

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.numpy().tolist())
        all_fake_probs.extend(fake_probs.tolist())

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_fake_probs),
    )


def evaluate_temporal(checkpoint_path=CHECKPOINT_PATH, report_path=REPORT_PATH, batch_size=8):
    device = select_device("auto")
    _, _, test_loader = get_dataloaders(batch_size=batch_size)
    model, checkpoint = load_temporal_model(path=checkpoint_path, device=device)
    print(f"Loaded temporal checkpoint epoch {checkpoint.get('epoch', '?')} on {device}")

    all_labels, all_preds, all_fake_probs = run_inference(model, test_loader, device)
    metrics = compute_classification_metrics(all_labels, all_preds, all_fake_probs)

    print("\n" + "=" * 55)
    print("TEMPORAL BRANCH — FINAL TEST SET EVALUATION")
    print("=" * 55)
    print(f"Accuracy:  {metrics['accuracy']:.4f} | ROC-AUC: {metrics['roc_auc']}")
    export_evaluation_artifacts(metrics, report_path, title="Temporal Branch Confusion Matrix")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", default=CHECKPOINT_PATH)
    parser.add_argument("--report-path", default=REPORT_PATH)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    evaluate_temporal(args.checkpoint_path, args.report_path, args.batch_size)


if __name__ == "__main__":
    main()
