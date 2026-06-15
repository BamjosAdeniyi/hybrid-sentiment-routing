"""Reusable integrity checks and descriptive dataset inventory functions."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict, load_from_disk

from src.data.dataset_registry import DatasetSpec


INVENTORY_COLUMNS = (
    "dataset_name",
    "split",
    "num_samples",
    "num_classes",
    "class_distribution",
    "average_text_length",
    "median_text_length",
    "maximum_text_length",
    "minimum_text_length",
)


def load_local_dataset(dataset_path: Path) -> DatasetDict:
    """Load a frozen dataset and normalize a single Dataset to DatasetDict."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Local dataset does not exist: {dataset_path}")

    loaded = load_from_disk(str(dataset_path))
    if isinstance(loaded, Dataset):
        return DatasetDict({"train": loaded})
    if not isinstance(loaded, DatasetDict):
        raise TypeError(f"Unsupported dataset object at {dataset_path}: {type(loaded)}")
    return loaded


def verify_dataset_integrity(dataset: DatasetDict, spec: DatasetSpec) -> None:
    """Validate required splits, columns, and non-empty records."""
    missing_splits = set(spec.inventory_splits).difference(dataset.keys())
    if missing_splits:
        raise ValueError(
            f"{spec.name} is missing configured splits: {sorted(missing_splits)}"
        )

    for split_name in spec.inventory_splits:
        split = dataset[split_name]
        missing_columns = {
            spec.text_column,
            spec.label_column,
        }.difference(split.column_names)
        if missing_columns:
            raise ValueError(
                f"{spec.name}/{split_name} is missing columns: "
                f"{sorted(missing_columns)}"
            )
        if len(split) == 0:
            raise ValueError(f"{spec.name}/{split_name} contains no records.")


def dataset_num_classes(dataset: DatasetDict, spec: DatasetSpec) -> int:
    """Count distinct non-negative source labels in configured splits."""
    labels: set[Any] = set()
    for split_name in spec.inventory_splits:
        labels.update(dataset[split_name].unique(spec.label_column))
    labels.discard(None)
    labels = {label for label in labels if not _is_negative_numeric(label)}
    return len(labels)


def build_metadata_record(
    dataset: DatasetDict,
    spec: DatasetSpec,
    download_timestamp: str,
) -> dict[str, Any]:
    """Build the required acquisition metadata row for one dataset."""
    return {
        "dataset_name": spec.name,
        "num_splits": len(dataset),
        "train_size": _split_size(dataset, "train"),
        "validation_size": _split_size(dataset, "validation"),
        "test_size": _split_size(dataset, "test"),
        "num_classes": dataset_num_classes(dataset, spec),
        "download_timestamp": download_timestamp,
    }


def inventory_dataset(dataset: DatasetDict, spec: DatasetSpec) -> pd.DataFrame:
    """Compute split-level and aggregate descriptive inventory statistics."""
    verify_dataset_integrity(dataset, spec)
    rows = [
        _inventory_row(
            dataset_name=spec.name,
            split_name=split_name,
            text_values=dataset[split_name][spec.text_column],
            label_values=dataset[split_name][spec.label_column],
        )
        for split_name in spec.inventory_splits
    ]

    rows.append(
        _inventory_row(
            dataset_name=spec.name,
            split_name="all",
            text_values=_iter_column(dataset, spec.inventory_splits, spec.text_column),
            label_values=_iter_column(dataset, spec.inventory_splits, spec.label_column),
        )
    )
    return pd.DataFrame(rows, columns=INVENTORY_COLUMNS)


def sample_records(
    dataset: DatasetDict,
    spec: DatasetSpec,
    records_per_split: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    """Return deterministic leading records for notebook inspection."""
    return {
        split_name: dataset[split_name].select(
            range(min(records_per_split, len(dataset[split_name])))
        ).to_list()
        for split_name in spec.inventory_splits
    }


def _inventory_row(
    dataset_name: str,
    split_name: str,
    text_values: Iterable[Any],
    label_values: Iterable[Any],
) -> dict[str, Any]:
    lengths = np.fromiter(
        (len(str(value)) if value is not None else 0 for value in text_values),
        dtype=np.int64,
    )
    if lengths.size == 0:
        raise ValueError(f"{dataset_name}/{split_name} contains no text values.")

    class_counts = Counter(
        value
        for value in label_values
        if value is not None and not _is_negative_numeric(value)
    )
    ordered_counts = {
        str(label): int(count)
        for label, count in sorted(class_counts.items(), key=lambda item: str(item[0]))
    }

    return {
        "dataset_name": dataset_name,
        "split": split_name,
        "num_samples": int(lengths.size),
        "num_classes": len(ordered_counts),
        "class_distribution": json.dumps(ordered_counts, sort_keys=True),
        "average_text_length": float(lengths.mean()),
        "median_text_length": float(np.median(lengths)),
        "maximum_text_length": int(lengths.max()),
        "minimum_text_length": int(lengths.min()),
    }


def _iter_column(
    dataset: DatasetDict,
    split_names: tuple[str, ...],
    column_name: str,
) -> Iterator[Any]:
    for split_name in split_names:
        yield from dataset[split_name][column_name]


def _split_size(dataset: DatasetDict, split_name: str) -> int:
    return len(dataset[split_name]) if split_name in dataset else 0


def _is_negative_numeric(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and value < 0
