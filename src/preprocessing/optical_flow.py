"""
Farneback dense optical flow extraction and optional caching utility.

Clarification on temporal architecture:
The primary TemporalClassifier (src/features/temporal_extractor.py) consumes ordered
RGB face-crop sequences of shape [T, 3, 224, 224] directly via ResNet-18 + LSTM.
This module provides dense Farneback optical-flow computation across adjacent frames
for optional motion analysis, preprocessing experimentation, and standalone research
extensions without silently substituting flow tensors into the RGB ResNet-18 checkpoint.
"""

import os

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.preprocessing.frame_sampler import sample_frames

METADATA_PATH = "data/metadata/metadata.csv"
RAW_ROOT = "data/raw"
SAVE_ROOT = "data/processed/optical_flow"


def compute_farneback_flow(
    prev_bgr,
    next_bgr,
    pyr_scale=0.5,
    levels=3,
    winsize=15,
    iterations=3,
    poly_n=5,
    poly_sigma=1.2,
):
    """Compute dense Farneback optical flow [H, W, 2] float32 (dx, dy) between two BGR frames."""
    prev_gray = cv2.cvtColor(np.asarray(prev_bgr, dtype=np.uint8), cv2.COLOR_BGR2GRAY)
    next_gray = cv2.cvtColor(np.asarray(next_bgr, dtype=np.uint8), cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        next_gray,
        None,
        pyr_scale,
        levels,
        winsize,
        iterations,
        poly_n,
        poly_sigma,
        0,
    )
    return flow.astype(np.float32)


def extract_optical_flow_sequence(frames_bgr):
    """
    Compute Farneback flow across a [T, H, W, 3] uint8 BGR frame sequence.

    Returns:
      flows: float32 numpy array of shape [max(T - 1, 0), H, W, 2]
      summary: dict containing mean_magnitude, max_magnitude, flow_variance
    """
    arr = np.asarray(frames_bgr)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"Expected frame sequence [T, H, W, 3], got shape {arr.shape}.")

    num_frames = arr.shape[0]
    if num_frames < 2:
        h, w = arr.shape[1], arr.shape[2]
        return np.zeros((0, h, w, 2), dtype=np.float32), {
            "num_pairs": 0,
            "mean_magnitude": 0.0,
            "max_magnitude": 0.0,
            "flow_variance": 0.0,
        }

    flows = [compute_farneback_flow(arr[i], arr[i + 1]) for i in range(num_frames - 1)]
    stacked = np.stack(flows, axis=0).astype(np.float32)
    magnitudes = np.linalg.norm(stacked, axis=-1)

    return stacked, {
        "num_pairs": int(stacked.shape[0]),
        "mean_magnitude": float(np.mean(magnitudes)),
        "max_magnitude": float(np.max(magnitudes)),
        "flow_variance": float(np.var(magnitudes)),
    }


def precompute_all(
    metadata_path=METADATA_PATH,
    raw_root=RAW_ROOT,
    save_root=SAVE_ROOT,
    num_frames=16,
    size=(224, 224),
):
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(
            f"{metadata_path} not found. Run `python -m src.data.metadata` first."
        )

    df = pd.read_csv(metadata_path)
    stats = {"done": 0, "cached": 0, "skipped": 0}

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Precomputing Farneback optical flow"):
        dataset = row["dataset"]
        video_rel_path = row["video_path"]
        video_abs_path = os.path.join(raw_root, dataset, video_rel_path)
        save_path = os.path.join(save_root, dataset, video_rel_path.replace(".mp4", ".npy"))

        if os.path.exists(save_path):
            stats["cached"] += 1
            continue

        if not os.path.exists(video_abs_path):
            stats["skipped"] += 1
            continue

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        try:
            frames_t = sample_frames(video_abs_path, num_frames=num_frames, size=size)
            frames_bgr = (frames_t.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
            flows, _ = extract_optical_flow_sequence(frames_bgr)
            np.save(save_path, flows)
            stats["done"] += 1
        except Exception as e:
            stats["skipped"] += 1
            print(f"  [skip] {dataset}/{video_rel_path}: {e}")

    print(f"Optical flow precomputation finished: {stats}")
    return stats


if __name__ == "__main__":
    precompute_all()
