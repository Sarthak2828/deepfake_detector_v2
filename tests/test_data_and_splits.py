import json
import os
import cv2
import numpy as np
import pandas as pd

from src.data.adapters.celebdf import CelebDFAdapter
from src.data.adapters.dfd import DFDAdapter
from src.data.validate import validate
from src.preprocessing.create_cross_dataset_splits import create_cross_dataset_splits
from src.preprocessing.create_splits import create_splits, detect_identity_overlap
from src.preprocessing.frame_sampler import sample_frames
from src.preprocessing.optical_flow import extract_optical_flow_sequence


def _write_dummy_video(path, num_frames=12, width=128, height=128):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 15.0, (width, height))
    for i in range(num_frames):
        frame = np.full((height, width, 3), (i * 15) % 255, dtype=np.uint8)
        cv2.circle(frame, (64 + i, 64), 20, (0, 255, 0), -1)
        writer.write(frame)
    writer.release()


def test_adapters_and_validation_fixture(tmp_path):
    raw_root = tmp_path / "raw"
    _write_dummy_video(raw_root / "celebdf" / "real" / "id0_0001.mp4")
    _write_dummy_video(raw_root / "celebdf" / "fake" / "id0_id1_0002.mp4")
    _write_dummy_video(raw_root / "dfd" / "01__walk.mp4")
    _write_dummy_video(raw_root / "dfd" / "01_02__walk_abc.mp4")

    celeb_records = list(CelebDFAdapter(raw_root=str(raw_root)).list_videos())
    dfd_records = list(DFDAdapter(raw_root=str(raw_root)).list_videos())
    assert len(celeb_records) == 2
    assert len(dfd_records) == 2
    assert {r.identity for r in celeb_records} == {"id0", "id0,id1"}
    assert {r.identity for r in dfd_records} == {"dfd_01", "dfd_01,dfd_02"}

    rows = [r.as_dict() for r in celeb_records + dfd_records]
    meta_path = tmp_path / "metadata.csv"
    report_path = tmp_path / "validation_report.json"
    pd.DataFrame(rows).to_csv(meta_path, index=False)

    summary = validate(metadata_path=str(meta_path), raw_root=str(raw_root), report_path=str(report_path))
    assert summary["total_videos_checked"] == 4
    assert summary["total_blocking_issues"] == 0

    # Inject invalid label + missing file
    rows[0]["label"] = 99
    rows.append({"dataset": "celebdf", "video_path": "real/missing.mp4", "label": 0, "number_of_frames": 10, "fps": 15, "duration": 1.0, "resolution": "128x128"})
    pd.DataFrame(rows).to_csv(meta_path, index=False)
    bad_summary = validate(metadata_path=str(meta_path), raw_root=str(raw_root), report_path=str(report_path))
    assert bad_summary["issue_counts"]["incorrect_labels"] == 1
    assert bad_summary["issue_counts"]["missing_files"] == 1


def test_identity_aware_and_cross_dataset_splits(tmp_path):
    rows = []
    # 12 distinct identity groups balanced across classes so 10-fold StratifiedGroupKFold works cleanly
    for gid in range(12):
        rows.append({"dataset": "celebdf", "video_path": f"real/id{gid}_a.mp4", "identity": f"id{gid}", "label": 0})
        rows.append({"dataset": "celebdf", "video_path": f"fake/id{gid}_id{gid+100}_b.mp4", "identity": f"id{gid},id{gid+100}", "label": 1})
    # Add unknown identity rows
    rows.append({"dataset": "custom", "video_path": "real/u1.mp4", "identity": None, "label": 0})
    rows.append({"dataset": "custom", "video_path": "fake/u2.mp4", "identity": "", "label": 1})

    meta_path = tmp_path / "metadata.csv"
    pd.DataFrame(rows).to_csv(meta_path, index=False)
    splits_dir = tmp_path / "splits"
    manifest = create_splits(metadata_path=str(meta_path), splits_dir=str(splits_dir), seed=42)
    assert manifest["overlap_report"]["overlap_detected"] is False
    assert os.path.isfile(splits_dir / "split_manifest.json")

    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "val.csv")
    test_df = pd.read_csv(splits_dir / "test.csv")
    ov = detect_identity_overlap({"train": train_df, "val": val_df, "test": test_df})
    assert ov["overlap_detected"] is False

    # Cross-dataset fixture
    cross_rows = list(rows)
    for d in range(12):
        cross_rows.append({"dataset": "dfd", "video_path": f"{d:02d}__r.mp4", "identity": f"dfd_{d}", "label": 0})
        cross_rows.append({"dataset": "dfd", "video_path": f"{d:02d}_99__f.mp4", "identity": f"dfd_{d},dfd_99", "label": 1})
    pd.DataFrame(cross_rows).to_csv(meta_path, index=False)
    cross_dir = tmp_path / "splits_cross"
    cross_manifest = create_cross_dataset_splits("dfd", "celebdf", str(cross_dir), metadata_path=str(meta_path))
    assert cross_manifest["test_dataset"] == "celebdf"
    assert set(pd.read_csv(cross_dir / "test.csv")["dataset"].unique()) == {"celebdf"}
    assert "celebdf" not in set(pd.read_csv(cross_dir / "train.csv")["dataset"].unique())


def test_frame_sampler_and_optical_flow(tmp_path):
    vid_path = tmp_path / "clip.mp4"
    _write_dummy_video(vid_path, num_frames=10, width=96, height=96)
    frames_t = sample_frames(str(vid_path), num_frames=6, size=(96, 96), allow_empty=False)
    assert tuple(frames_t.shape) == (6, 3, 96, 96)

    frames_bgr = (frames_t.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
    flows, summary = extract_optical_flow_sequence(frames_bgr)
    assert flows.shape == (5, 96, 96, 2)
    assert summary["num_pairs"] == 5
    assert summary["mean_magnitude"] >= 0.0
