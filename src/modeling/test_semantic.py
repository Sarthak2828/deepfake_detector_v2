import json
import os

import numpy as np
import torch
from src.modeling.checkpoint_loader import load_semantic_model, select_device
from src.modeling.evaluation_utils import (
    CLASS_NAMES,
    compute_classification_metrics,
    export_evaluation_artifacts,
)
from src.preprocessing.image_loader import get_dataloaders

CHECKPOINT_PATH = "saved_models/semantic_checkpoint.pth"
REPORT_PATH = "saved_models/test_evaluation_report.json"


def load_model(device):
    model, checkpoint = load_semantic_model(path=CHECKPOINT_PATH, device=device)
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
    all_probs = []

    for images, labels in loader:
        images = images.to(device)
        _, logits = model(images)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        preds = torch.argmax(logits, dim=1).cpu().numpy()

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.numpy().tolist())
        all_probs.extend(probs.tolist())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def main():
    device = select_device("auto")
    _, _, test_loader = get_dataloaders(batch_size=16)
    model = load_model(device)

    all_labels, all_preds, all_probs = run_inference(model, test_loader, device)
    metrics = compute_classification_metrics(all_labels, all_preds, all_probs)

    print("\n" + "=" * 55)
    print("FINAL TEST SET EVALUATION (Semantic Branch)")
    print("=" * 55)
    print(f"Accuracy:  {metrics['accuracy']:.4f} | ROC-AUC: {metrics['roc_auc']}")
    export_evaluation_artifacts(metrics, REPORT_PATH, title="Semantic Branch Confusion Matrix")


if __name__ == "__main__":
    main()
