"""Configuration-backed registry for the Phase 1 datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class DatasetSpec:
    """Describe how one Hugging Face dataset is acquired and inventoried."""

    name: str
    repository_id: str
    config_name: str | None
    text_column: str
    label_column: str
    inventory_splits: tuple[str, ...]


def load_project_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and minimally validate the project YAML configuration."""
    with config_path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")
    if config.get("random_seed") != 42:
        raise ValueError("Phase 1 requires random_seed to be 42.")
    if not isinstance(config.get("datasets"), dict):
        raise ValueError("Configuration must contain a 'datasets' mapping.")
    return config


def load_dataset_specs(config_path: Path = DEFAULT_CONFIG_PATH) -> tuple[DatasetSpec, ...]:
    """Return validated dataset specifications in configuration order."""
    config = load_project_config(config_path)
    specs: list[DatasetSpec] = []

    for name, values in config["datasets"].items():
        missing = {
            key
            for key in (
                "repository_id",
                "text_column",
                "label_column",
                "inventory_splits",
            )
            if key not in values
        }
        if missing:
            raise ValueError(f"Dataset '{name}' is missing fields: {sorted(missing)}")

        specs.append(
            DatasetSpec(
                name=name,
                repository_id=str(values["repository_id"]),
                config_name=values.get("config_name"),
                text_column=str(values["text_column"]),
                label_column=str(values["label_column"]),
                inventory_splits=tuple(values["inventory_splits"]),
            )
        )

    return tuple(specs)
