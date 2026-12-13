"""Which case-specific evals apply to a request, decided by request identity, never by case ID alone.

Each eval in code/evals/*.py declares the request it was written for:

    APPLIES_TO = {"requests_file": "sample_marketing_requests.csv", "case_id": "case_03",
                  "request_sha256": "<sha256 of the request row>"}

An eval applies only when the run's request row comes from that requests file, has that
case ID, and hashes to that fingerprint (every column, values as written in the CSV). A
scored request that reuses a sample's case ID therefore never inherits the sample's rule.
An eval without APPLIES_TO never applies.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parents[1] / "evals"
REQUEST_FILES = ("marketing_requests.csv", "sample_marketing_requests.csv")


def request_sha256(row: dict) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def read_requests(path: Path) -> dict[str, dict]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return {r["case_id"]: dict(r) for r in csv.DictReader(fh)}


def resolve_request(case_id: str, data_dir: Path, requests_csv: Path | None = None) -> dict | None:
    """The request row a run is judged against, with the file it came from.

    With requests_csv, only that file is used. Otherwise the scored file is searched before
    the sample file, the same order the agent and verifier use.
    """
    paths = [Path(requests_csv)] if requests_csv else [Path(data_dir) / n for n in REQUEST_FILES]
    for p in paths:
        if p.is_file():
            row = read_requests(p).get(case_id)
            if row is not None:
                return {"requests_file": p.name, "case_id": case_id, "row": row, "request_sha256": request_sha256(row)}
    return None


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"case_eval_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def all_evals() -> list:
    return [_load(p) for p in sorted(EVALS_DIR.glob("*.py")) if not p.name.startswith("_")]


def applies(module, request: dict | None) -> bool:
    spec = getattr(module, "APPLIES_TO", None)
    return bool(spec and request
                and spec.get("requests_file") == request["requests_file"]
                and spec.get("case_id") == request["case_id"]
                and spec.get("request_sha256") == request["request_sha256"])


def applicable(request: dict | None) -> list:
    return [m for m in all_evals() if applies(m, request)]


def run(request: dict | None, row: dict, data_dir=None) -> list[dict]:
    """Checks from every applicable eval, each tagged with the eval it came from."""
    out = []
    for m in applicable(request):
        for c in m.evaluate(row, data_dir):
            out.append({"eval": Path(m.__file__).name, **c})
    return out
