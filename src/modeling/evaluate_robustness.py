"""
Compression robustness evaluation utilities (implementation only — no experiments run here).

Supports:
  1. Stratifying saved evaluation predictions across dataset compression tags
     such as FaceForensics++ (`raw`, `c23`, `c40`) recorded in metadata.csv.
  2. Generating controlled re-encoded clips (`high`, `medium`, `low` bitrate/scale presets)
     for offline robustness sweeps without mutating source dataset files.
"""

import argparse
import json
import os
import tempfile

import cv2
import numpy as np
import pandas as pd

from src.modeling.checkpoint_loader import load_fusion_bundle
from src.modeling.evaluation_utils import compute_classification_metrics
from src.modeling.test_fusion import _fuse_with_bundle

COMPRESSION_PRESETS = {
    "high_quality": {"scale": 1.0, "fps_factor": 1.0, "fourcc": "mp4v"},
    "medium_compression": {"scale": 0.75, "fps_factor": 1.0, "fourcc": "mp4v"},
    "heavy_compression": {"scale": 0.5, "fps_factor": 0.5, "fourcc": "mp4v"},
}


def transcode_video_preset(src_path, dst_path, preset="medium_compression"):
    """Write a re-encoded copy of `src_path` to `dst_path` using a compression preset."""
    if preset not in COMPRESSION_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {sorted(COMPRESSION_PRESETS)}")
    cfg = COMPRESSION_PRESETS[preset]

    cap = cv2.VideoCapture(src_path)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open source video: {src_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 224)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 224)
    target_w = max(64, int(width * cfg["scale"]))
    target_h = max(64, int(height * cfg["scale"]))
    out_fps = max(5.0, float(fps) * cfg["fps_factor"])

    os.makedirs(os.path.dirname(dst_path) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*cfg["fourcc"])
    writer = cv2.VideoWriter(dst_path, fourcc, out_fps, (target_w, target_h))

    frame_idx = 0
    step = 2 if cfg["fps_factor"] <= 0.5 else 1
    written = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            resized = cv2.resize(frame, (target_w, target_h))
            writer.write(resized)
            written += 1
        frame_idx += 1

    cap.release()
    writer.release()
    if written == 0:
        raise ValueError(f"No frames written when transcoding {src_path}.")
    return dst_path


def evaluate_by_compression_level(
    embeddings_npz,
    metadata_csv="data/metadata/metadata.csv",
    model_path=None,
    report_path="saved_models/compression_robustness_report.json",
):
    """Group test-set metrics by `compression_level` recorded in metadata.csv."""
    if not os.path.exists(embeddings_npz):
        raise FileNotFoundError(f"Test embeddings not found at {embeddings_npz}.")
    if not os.path.exists(metadata_csv):
        raise FileNotFoundError(f"Metadata CSV not found at {metadata_csv}.")

    data = np.load(embeddings_npz, allow_pickle=True)
    meta_df = pd.read_csv(metadata_csv)
    if "compression_level" not in meta_df.columns:
        raise ValueError("metadata.csv does not contain a 'compression_level' column.")

    meta_df["_key"] = meta_df["dataset"].astype(str) + "/" + meta_df["video_path"].astype(str)
    comp_map = dict(zip(meta_df["_key"], meta_df["compression_level"].fillna("unspecified")))

    bundle = load_fusion_bundle(path=model_path)
    sem = data["semantic_embeddings"]
    temp = data["temporal_embeddings"]
    forensic = data["forensic_embeddings"] if "forensic_embeddings" in data.files else None
    labels = data["labels"]
    video_keys = [str(v) for v in data["video_paths"]]

    fused = _fuse_with_bundle(sem, temp, forensic, bundle)
    scaled = bundle["scaler"].transform(fused)
    preds = bundle["svm"].predict(scaled)
    probs = bundle["svm"].predict_proba(scaled)[:, 1]

    levels = np.array([comp_map.get(k, "unknown") for k in video_keys], dtype=object)
    results = {}
    for level in sorted(set(levels.tolist())):
        mask = levels == level
        results[str(level)] = compute_classification_metrics(labels[mask], preds[mask], probs[mask])

    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def evaluate_simulated_compression_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-npz", default="data/processed/fusion/test.npz")
    parser.add_argument("--metadata-csv", default="data/metadata/metadata.csv")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--report-path", default="saved_models/compression_robustness_report.json")
    args = parser.parse_args()
    evaluate_by_compression_level(
        args.embeddings_npz,
        metadata_csv=args.metadata_csv,
        model_path=args.model_path,
        report_path=args.report_path,
    )


if __name__ == "__main__":
    evaluate_simulated_compression_cli()
