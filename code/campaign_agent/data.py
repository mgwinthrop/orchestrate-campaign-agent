"""Read-only access to the kickoff dataset (request CSVs and SQLite reports)."""

from __future__ import annotations

import csv
import os
import sqlite3
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = REPO_ROOT / "dataset"

# Each SQLite file holds one table with the same name as the file.
TABLES = (
    "case_scopes",
    "delivery_report",
    "ads",
    "outcome_reports",
    "secondary_reports",
    "ad_limits",
    "ab_tests",
    "video_segment_metrics",
)

REQUEST_FILES = ("marketing_requests.csv", "sample_marketing_requests.csv")


def dataset_dir(path: str | os.PathLike | None = None) -> Path:
    if path is not None:
        return Path(path)
    return Path(os.environ.get("ORCHESTRATE_DATASET", DEFAULT_DATASET_DIR))


def open_dataset(data_dir: Path) -> sqlite3.Connection:
    """One in-memory connection with every dataset file attached read-only.

    Tables are addressed as ``<table>.<table>`` (schema name == table name).
    """
    conn = sqlite3.connect("file::memory:", uri=True)
    conn.row_factory = sqlite3.Row
    for table in TABLES:
        db_path = (data_dir / f"{table}.sqlite").resolve()
        if not db_path.exists():
            raise FileNotFoundError(f"Missing dataset file: {db_path}")
        conn.execute("ATTACH DATABASE ? AS " + table, (f"file:{db_path}?mode=ro",))
    return conn


def load_request(data_dir: Path, case_id: str) -> dict:
    """Find a request row by case_id in the scored or sample request files."""
    for name in REQUEST_FILES:
        path = data_dir / name
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["case_id"] == case_id:
                    row["_source_file"] = name
                    return row
    raise KeyError(f"{case_id} not found in {', '.join(REQUEST_FILES)}")


def load_brief(data_dir: Path, campaign_id: str) -> str | None:
    """The campaign brief whose text names this campaign ID."""
    for path in sorted((data_dir / "campaign_briefs").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if f"`{campaign_id}`" in text:
            return text
    return None
