"""
Validates data/metadata/metadata.csv before any preprocessing runs.
Produces a human-readable report and a machine-readable JSON summary at
data/metadata/validation_report.json.
"""

import json
import os

import pandas as pd

from src.config import load_config
from src.data.metadata import compute_dataset_statistics

METADATA_PATH = "data/metadata/metadata.csv"
REPORT_PATH = "data/metadata/validation_report.json"
CONFIG_PATH = "config/config.yaml"


def _resolve_abs_path(row, raw_root):
    return os.path.join(raw_root, str(row["dataset"]), str(row["video_path"]))


def validate(metadata_path=METADATA_PATH, raw_root=None, report_path=REPORT_PATH):
    if raw_root is None:
        config = load_config(CONFIG_PATH if os.path.exists(CONFIG_PATH) else None)
        raw_root = config.get("data", {}).get("raw_dir", "data/raw")

    if not os.path.exists(metadata_path):
        raise FileNotFoundError(
            f"{metadata_path} not found. Run `python -m src.data.metadata` first."
        )

    df = pd.read_csv(metadata_path)
    issues = {
        "missing_files": [],
        "invalid_paths": [],
        "incorrect_labels": [],
        "invalid_frame_counts": [],
        "corrupted_videos": [],
        "missing_metadata": [],
        "duplicate_video_rows": [],
        "duplicate_filenames": [],
    }

    if len(df) > 0:
        # --- missing metadata: required fields blank ---
        required_cols = ["dataset", "video_path", "label"]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Metadata CSV missing required column '{col}'.")

        missing_meta_mask = df[required_cols].isna().any(axis=1)
        issues["missing_metadata"] = df.loc[missing_meta_mask, required_cols].to_dict("records")

        # --- invalid paths (empty strings or path traversal) ---
        vp_str = df["video_path"].fillna("").astype(str)
        bad_path_mask = (vp_str.str.strip() == "") | vp_str.str.contains(r"(?:^|[\\/])\.\.(?:[\\/]|$)", regex=True)
        issues["invalid_paths"] = df.loc[bad_path_mask, ["dataset", "video_path"]].to_dict("records")

        # --- missing files ---
        df["_abs_path"] = df.apply(lambda r: _resolve_abs_path(r, raw_root), axis=1)
        missing_mask = (~missing_meta_mask) & (~bad_path_mask) & (~df["_abs_path"].apply(os.path.exists))
        issues["missing_files"] = df.loc[missing_mask, ["dataset", "video_path"]].to_dict("records")

        # --- incorrect labels ---
        bad_label_mask = ~df["label"].isin([0, 1])
        issues["incorrect_labels"] = df.loc[bad_label_mask, ["dataset", "video_path", "label"]].to_dict("records")

        # --- invalid frame counts ---
        if "number_of_frames" in df.columns:
            invalid_frames_mask = df["number_of_frames"].isna() | (df["number_of_frames"].fillna(0) <= 0)
            issues["invalid_frame_counts"] = df.loc[
                invalid_frames_mask & ~missing_mask & ~bad_path_mask,
                ["dataset", "video_path", "number_of_frames"],
            ].to_dict("records")

        # --- corrupted videos ---
        probe_cols = [c for c in ("fps", "duration", "resolution") if c in df.columns]
        if probe_cols:
            corrupted_mask = (~missing_mask) & (~bad_path_mask) & df[probe_cols].isna().all(axis=1)
            issues["corrupted_videos"] = df.loc[corrupted_mask, ["dataset", "video_path"]].to_dict("records")

        # --- duplicate (dataset, video_path) rows ---
        dup_rows_mask = df.duplicated(subset=["dataset", "video_path"], keep=False)
        issues["duplicate_video_rows"] = df.loc[dup_rows_mask, ["dataset", "video_path"]].to_dict("records")

        # --- duplicate filenames (informational) ---
        df["_filename"] = vp_str.apply(os.path.basename)
        dup_fname_mask = df.duplicated(subset=["_filename"], keep=False)
        issues["duplicate_filenames"] = (
            df.loc[dup_fname_mask, ["dataset", "video_path", "_filename"]].to_dict("records")
        )

    total_issues = sum(len(v) for k, v in issues.items() if k != "duplicate_filenames")
    stats = compute_dataset_statistics(df)

    summary = {
        "total_videos_checked": len(df),
        "total_blocking_issues": total_issues,
        "issue_counts": {k: len(v) for k, v in issues.items()},
        "dataset_statistics": stats,
        "details": issues,
    }

    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print("=" * 55)
    print("DATASET VALIDATION REPORT")
    print("=" * 55)
    print(f"Total videos checked: {len(df)}")
    for check_name, records in issues.items():
        flag = "  " if check_name == "duplicate_filenames" else "! "
        print(f"{flag}{check_name}: {len(records)}")
    print(f"\nFull report saved to {report_path}")

    if total_issues > 0:
        print(
            "\nBlocking issues found (everything above except duplicate_filenames). "
            f"Review {report_path} before preprocessing."
        )
    else:
        print("\nNo blocking issues found. Safe to proceed to preprocessing.")

    return summary


if __name__ == "__main__":
    validate()
