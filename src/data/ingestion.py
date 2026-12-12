"""Leakage-safe manifest and split utilities."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import hashlib
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "configs" / "config.yaml"


def _get_default_class_names():
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            return cfg.get("data", {}).get("class_names", None)
    return None


def build_manifest(root_dir, class_names=None):
    root = Path(root_dir)
    names = list(class_names or _get_default_class_names() or sorted(p.name for p in root.iterdir() if p.is_dir()))
    rows = []
    for label, class_name in enumerate(names):
        class_dir = root / class_name
        if not class_dir.is_dir():
            continue
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append({"filepath": str(path), "label": label, "class_name": class_name})
    return pd.DataFrame(rows, columns=["filepath", "label", "class_name"])


def remove_duplicate_conflicts(manifest):
    """Remove contradictory byte-identical files and collapse same-label copies."""
    groups = {}
    for index, filepath in manifest["filepath"].items():
        digest = hashlib.sha1(Path(filepath).read_bytes()).hexdigest()
        groups.setdefault(digest, []).append(index)
    keep = []
    for indices in groups.values():
        labels = manifest.loc[indices, "label"].unique()
        if len(labels) == 1:
            keep.append(indices[0])
    return manifest.loc[sorted(keep)].reset_index(drop=True)


def compute_class_weights(manifest):
    counts = manifest["label"].value_counts().sort_index()
    total = len(manifest)
    return {int(label): float(total / (len(counts) * count)) for label, count in counts.items()}


def stratified_split(manifest, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1")
    train, remainder = train_test_split(
        manifest, test_size=val_ratio + test_ratio, stratify=manifest["label"], random_state=seed
    )
    relative_test = test_ratio / (val_ratio + test_ratio)
    val, test = train_test_split(
        remainder, test_size=relative_test, stratify=remainder["label"], random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


if __name__ == "__main__":
    print(build_manifest("DATA").groupby("class_name").size())