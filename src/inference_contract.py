"""Shared inference contract for the trained nine-class model."""

from pathlib import Path
from typing import Any

import yaml


EXPECTED_NUM_CLASSES = 9
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_inference_contract() -> tuple[list[str], int, dict[str, Any]]:
    """Load and validate the class order used by dataset creation and inference."""
    with CONFIG_PATH.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    class_names = config["data"]["class_names"]
    num_classes = config["model"]["num_classes"]
    if not isinstance(class_names, list) or len(class_names) != EXPECTED_NUM_CLASSES:
        raise ValueError(
            f"Expected exactly {EXPECTED_NUM_CLASSES} configured disease classes, got {class_names!r}"
        )
    if len(set(class_names)) != EXPECTED_NUM_CLASSES or any(
        not isinstance(name, str) or not name.strip() for name in class_names
    ):
        raise ValueError("Configured disease classes must be unique, non-empty strings")
    if num_classes != EXPECTED_NUM_CLASSES or num_classes != len(class_names):
        raise ValueError(
            f"Model output classes ({num_classes}) do not match the class mapping ({len(class_names)})"
        )

    dataset_root = PROJECT_ROOT / config["data"]["root_dir"]
    dataset_classes = sorted(path.name for path in dataset_root.iterdir() if path.is_dir())
    if set(dataset_classes) != set(class_names):
        raise ValueError(
            f"Dataset directories {dataset_classes!r} do not match configured classes {class_names!r}"
        )

    return class_names, num_classes, config


def class_mapping(class_names: list[str]) -> dict[int, str]:
    """Return the direct model-index-to-disease mapping."""
    return dict(enumerate(class_names))
