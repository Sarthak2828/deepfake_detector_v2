"""
Generates data/metadata/metadata.csv by calling list_videos() on every
dataset enabled in config.yaml. This file becomes the single source of
truth every downstream module reads from.
"""

import os

import pandas as pd

from src.config import load_config as _load_central_config
from src.data.registry import get_enabled_adapters

CONFIG_PATH = "config/config.yaml"
METADATA_PATH = "data/metadata/metadata.csv"


def load_config(config_path=CONFIG_PATH):
    return _load_central_config(config_path)


def compute_dataset_statistics(df):
    """Return structured per-dataset and global statistics for a metadata DataFrame."""
    if df is None or len(df) == 0:
        return {
            "total_videos": 0,
            "datasets": {},
            "label_counts": {},
            "known_identity_videos": 0,
            "unknown_identity_videos": 0,
        }

    identity_present = df["identity"].notna() & (df["identity"].astype(str).str.strip() != "") if "identity" in df.columns else pd.Series(False, index=df.index)
    per_dataset = {}
    for ds_name, sub in df.groupby("dataset"):
        ds_id_present = sub["identity"].notna() & (sub["identity"].astype(str).str.strip() != "") if "identity" in sub.columns else pd.Series(False, index=sub.index)
        per_dataset[str(ds_name)] = {
            "total": int(len(sub)),
            "real": int((sub["label"] == 0).sum()),
            "fake": int((sub["label"] == 1).sum()),
            "known_identity_videos": int(ds_id_present.sum()),
            "unknown_identity_videos": int((~ds_id_present).sum()),
        }

    return {
        "total_videos": int(len(df)),
        "datasets": per_dataset,
        "label_counts": {str(int(k)): int(v) for k, v in df["label"].value_counts().items()},
        "known_identity_videos": int(identity_present.sum()),
        "unknown_identity_videos": int((~identity_present).sum()),
    }


def generate_metadata(config=None, output_path=METADATA_PATH):
    if config is None:
        config = load_config()

    adapters = get_enabled_adapters(config)

    if not adapters:
        raise RuntimeError(
            "No datasets are enabled in config.yaml's `datasets` section. "
            "Enable at least one (e.g. `celebdf: true`) before generating metadata."
        )

    all_records = []

    for adapter in adapters:
        if not adapter.is_available():
            print(
                f"[{adapter.name}] No raw videos found at "
                f"{adapter.dataset_root} — skipping. Run its download step "
                f"first if you want it included."
            )
            continue

        print(f"[{adapter.name}] Scanning videos...")
        count = 0
        for record in adapter.list_videos():
            all_records.append(record.as_dict())
            count += 1
        print(f"[{adapter.name}] {count} videos found.")

    if not all_records:
        raise RuntimeError(
            "No videos found across any enabled dataset. Check that "
            "download steps have actually been run and raw videos exist "
            "under data/raw/<dataset>/."
        )

    df = pd.DataFrame(all_records)

    dupes = df.duplicated(subset=["dataset", "video_path"], keep=False)
    if dupes.any():
        print(
            f"WARNING: {dupes.sum()} duplicate (dataset, video_path) rows "
            f"found — keeping only the first occurrence of each. Run "
            f"`python -m src.data.validate` after this for full details."
        )
        df = df.drop_duplicates(subset=["dataset", "video_path"], keep="first")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)

    stats = compute_dataset_statistics(df)
    print(f"\nMetadata written to {output_path}")
    print(f"Total videos: {stats['total_videos']}")
    print("Per-dataset counts:")
    print(df["dataset"].value_counts().to_string())
    print("Per-label counts:")
    print(df["label"].value_counts().to_string())
    print(
        f"Identity metadata: {stats['known_identity_videos']} known, "
        f"{stats['unknown_identity_videos']} unknown/missing"
    )

    return df


if __name__ == "__main__":
    generate_metadata()
