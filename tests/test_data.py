import os
import pytest
import yaml
import pandas as pd
import torch
from src.data.ingestion import build_manifest, compute_class_weights, stratified_split
from src.training.trainer import get_model

CONFIG_PATH = "configs/config.yaml"
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

DATA_DIR = cfg["data"]["root_dir"]
CLASS_NAMES = cfg["data"]["class_names"]


class TestBuildManifest:
    def test_returns_dataframe(self):
        df = build_manifest(DATA_DIR, CLASS_NAMES)
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_has_required_columns(self):
        df = build_manifest(DATA_DIR, CLASS_NAMES)
        assert "filepath" in df.columns
        assert "label" in df.columns
        assert "class_name" in df.columns

    def test_all_classes_present(self):
        df = build_manifest(DATA_DIR, CLASS_NAMES)
        found_classes = set(df["class_name"].unique())
        expected = set(CLASS_NAMES)
        assert found_classes == expected, f"Missing: {expected - found_classes}"

    def test_labels_are_integers(self):
        df = build_manifest(DATA_DIR, CLASS_NAMES)
        assert df["label"].dtype in [int, "int64"]


class TestClassWeights:
    def test_weights_computed(self):
        df = build_manifest(DATA_DIR, CLASS_NAMES)
        weights = compute_class_weights(df)
        assert isinstance(weights, dict)
        assert len(weights) == len(CLASS_NAMES)

    def test_minority_class_has_higher_weight(self):
        df = build_manifest(DATA_DIR, CLASS_NAMES)
        weights = compute_class_weights(df)
        colitis_idx = CLASS_NAMES.index("Colitis")
        erosive_idx = CLASS_NAMES.index("Erosive Antral Gastritis")
        assert weights[colitis_idx] > weights[erosive_idx]


class TestStratifiedSplit:
    def test_split_sizes(self):
        df = build_manifest(DATA_DIR, CLASS_NAMES)
        train, val, test = stratified_split(df, 0.7, 0.15, 0.15)
        total = len(train) + len(val) + len(test)
        assert total == len(df)

    def test_no_overlap(self):
        df = build_manifest(DATA_DIR, CLASS_NAMES)
        train, val, test = stratified_split(df, 0.7, 0.15, 0.15)
        train_files = set(train["filepath"])
        val_files = set(val["filepath"])
        test_files = set(test["filepath"])
        assert len(train_files & val_files) == 0
        assert len(train_files & test_files) == 0
        assert len(val_files & test_files) == 0

    def test_stratification(self):
        """Check each class appears in all splits."""
        df = build_manifest(DATA_DIR, CLASS_NAMES)
        train, val, test = stratified_split(df, 0.7, 0.15, 0.15)
        for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
            classes = set(split_df["class_name"].unique())
            assert classes == set(CLASS_NAMES), f"{split_name} missing classes: {set(CLASS_NAMES) - classes}"
