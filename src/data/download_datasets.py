"""Download and freeze all Phase 1 datasets in Hugging Face native format."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_registry import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    DatasetSpec,
    load_dataset_specs,
)
from src.data.inventory import (  # noqa: E402
    build_metadata_record,
    load_local_dataset,
    verify_dataset_integrity,
)


LOGGER = logging.getLogger(__name__)
DEFAULT_DATASETS_DIR = PROJECT_ROOT / "datasets"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "outputs" / "tables" / "dataset_metadata.csv"
METADATA_COLUMNS = (
    "dataset_name",
    "num_splits",
    "train_size",
    "validation_size",
    "test_size",
    "num_classes",
    "download_timestamp",
)


def configure_logging(verbose: bool = False) -> None:
    """Configure concise console logging for the acquisition run."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def download_and_freeze_dataset(
    spec: DatasetSpec,
    datasets_dir: Path,
) -> tuple[DatasetDict, str]:
    """Download one dataset or load its existing valid frozen copy."""
    destination = datasets_dir / spec.name
    if destination.exists():
        try:
            dataset = load_local_dataset(destination)
            verify_dataset_integrity(dataset, spec)
            LOGGER.info("Skipping %s; valid local dataset exists.", spec.name)
            return dataset, _directory_timestamp(destination)
        except (FileNotFoundError, TypeError, ValueError, OSError):
            if any(destination.iterdir()):
                raise RuntimeError(
                    "Refusing to overwrite non-empty invalid dataset directory: "
                    f"{destination}"
                )
            destination.rmdir()

    LOGGER.info(
        "Downloading %s from %s%s.",
        spec.name,
        spec.repository_id,
        f" ({spec.config_name})" if spec.config_name else "",
    )
    load_kwargs: dict[str, Any] = {}
    if spec.config_name is not None:
        load_kwargs["name"] = spec.config_name

    downloaded = load_dataset(spec.repository_id, **load_kwargs)
    dataset = _as_dataset_dict(downloaded)
    verify_dataset_integrity(dataset, spec)

    temporary_path = datasets_dir / f".{spec.name}.incomplete"
    if temporary_path.exists():
        raise RuntimeError(
            f"Incomplete acquisition path already exists: {temporary_path}. "
            "Inspect and remove it before retrying."
        )

    try:
        dataset.save_to_disk(str(temporary_path))
        os.replace(temporary_path, destination)
    except Exception:
        if temporary_path.exists():
            shutil.rmtree(temporary_path)
        raise
    timestamp = datetime.now(timezone.utc).isoformat()
    LOGGER.info("Saved %s to %s.", spec.name, destination)
    return dataset, timestamp


def acquire_all_datasets(
    config_path: Path = DEFAULT_CONFIG_PATH,
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> tuple[pd.DataFrame, list[str]]:
    """Acquire every configured dataset and write successful metadata rows."""
    datasets_dir.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    previous_timestamps = _read_previous_timestamps(metadata_path)

    records: list[dict[str, Any]] = []
    failures: list[str] = []
    for spec in load_dataset_specs(config_path):
        try:
            dataset, timestamp = download_and_freeze_dataset(spec, datasets_dir)
            timestamp = previous_timestamps.get(spec.name, timestamp)
            records.append(build_metadata_record(dataset, spec, timestamp))
        except Exception as error:  # Continue so independent datasets can finish.
            LOGGER.exception("Failed to acquire %s: %s", spec.name, error)
            failures.append(spec.name)

    metadata = pd.DataFrame(records, columns=METADATA_COLUMNS)
    metadata.to_csv(metadata_path, index=False)
    LOGGER.info("Wrote metadata for %d dataset(s) to %s.", len(metadata), metadata_path)
    return metadata, failures


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    """Run dataset acquisition and return a process status code."""
    args = parse_args()
    configure_logging(args.verbose)
    _, failures = acquire_all_datasets(
        config_path=args.config.resolve(),
        datasets_dir=args.datasets_dir.resolve(),
        metadata_path=args.metadata_path.resolve(),
    )
    if failures:
        LOGGER.error("Acquisition failed for: %s", ", ".join(failures))
        return 1
    LOGGER.info("All Phase 1 datasets are available locally.")
    return 0


def _as_dataset_dict(dataset: Dataset | DatasetDict) -> DatasetDict:
    if isinstance(dataset, DatasetDict):
        return dataset
    if isinstance(dataset, Dataset):
        return DatasetDict({"train": dataset})
    raise TypeError(f"Unsupported downloaded dataset type: {type(dataset)}")


def _directory_timestamp(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()


def _read_previous_timestamps(metadata_path: Path) -> dict[str, str]:
    if not metadata_path.exists() or metadata_path.stat().st_size == 0:
        return {}
    try:
        previous = pd.read_csv(metadata_path)
        return dict(
            zip(
                previous["dataset_name"],
                previous["download_timestamp"],
                strict=False,
            )
        )
    except (KeyError, pd.errors.EmptyDataError, pd.errors.ParserError):
        LOGGER.warning("Ignoring malformed prior metadata file: %s", metadata_path)
        return {}


if __name__ == "__main__":
    raise SystemExit(main())
