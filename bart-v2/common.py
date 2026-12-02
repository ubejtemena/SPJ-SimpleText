"""Shared data and metric helpers for the BART-large experiment."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "baseline"))

from baseline import (  # noqa: E402
    calculate_metrics,
    default_data_file,
    read_records,
    set_seed,
    sha256_file,
    write_predictions,
)

DEFAULT_MODEL = "facebook/bart-large"
TASK_LENGTHS = {
    "sentence": (512, 128),
    "document": (1024, 256),
}


def load_records(
    task: str, split: str, path: Path | None, limit: int
) -> list[dict[str, str]]:
    records = read_records(path or default_data_file(task, split), task)
    if limit < 0:
        raise ValueError("record limit must be zero or a positive integer")
    return records[:limit] if limit else records
