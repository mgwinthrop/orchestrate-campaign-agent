"""Run ledger: which attempts belong to a run, and which attempt is final for each request.

Layout of one run (for example the scored 500-case run):

    <run_root>/run.json                       {"run_id", "kind", "requests", "requests_sha256", "created_at"}
    <run_root>/selection.json                 {"run_id", "kind", "requests", "final": {case_id: attempt path}}
    <run_root>/<case_id>/attempt_NN/          one directory per attempt, never reused
        attempt.json                          {"run_id", "case_id", "attempt", "status", "started_at", "finished_at", "error"}
        trace.jsonl                           every model call with the provider's raw usage
        usage.json                            totals for the attempt, written even when it fails
        plan.json, plan.csv                   only when the attempt produced a plan

Every attempt directory carries the run_id, so membership is explicit. Retries and
superseded attempts stay in the run and in its usage, and directories from another run, a
sample, or an experiment are never counted. selection.json is updated only by select_final,
so the final attempt for each request is an explicit, recorded choice.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

_SELECTION_LOCK = threading.Lock()


def solution_fingerprint() -> str:
    """sha256 over the agent's code and prompt (campaign_agent/*.py), so attempts made by
    different solution versions can be told apart."""
    h = hashlib.sha256()
    for f in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _write(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class RunLedger:
    def __init__(self, root: Path, run_id: str, kind: str = "scored", requests: Path | None = None,
                 extra: dict | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        meta_path = self.root / "run.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta["run_id"] != run_id:
                raise ValueError(f"{self.root} belongs to run {meta['run_id']}, not {run_id}")
        else:
            rel = None
            sha = None
            if requests:
                requests = Path(requests).resolve()
                rel = str(Path(_relpath(requests, self.root)))
                sha = hashlib.sha256(requests.read_bytes()).hexdigest()
            meta = {"run_id": run_id, "kind": kind, "requests": rel, "requests_sha256": sha, "created_at": _now(),
                    **(extra or {})}
            _write(meta_path, meta)
            _write(self.root / "selection.json", {"run_id": run_id, "kind": kind, "requests": rel, "final": {}})
        self.meta = meta
        self.run_id = meta["run_id"]

    def check_input(self, requests: Path) -> None:
        """A resume must answer the same requests file the run started with."""
        sha = hashlib.sha256(Path(requests).read_bytes()).hexdigest()
        if self.meta.get("requests_sha256") != sha:
            raise ValueError(f"run {self.run_id} started with requests sha256 {self.meta.get('requests_sha256')}, "
                             f"but {requests} now hashes to {sha}; refusing to resume against changed input")

    def new_attempt(self, case_id: str) -> Path:
        """A new numbered attempt directory; attempt.json records the solution fingerprint."""
        case_dir = self.root / case_id
        case_dir.mkdir(exist_ok=True)
        n = 1 + max((int(p.name.split("_")[1]) for p in case_dir.glob("attempt_*") if p.name.split("_")[1].isdigit()),
                    default=0)
        d = case_dir / f"attempt_{n:02d}"
        d.mkdir()
        _write(d / "attempt.json", {"run_id": self.run_id, "case_id": case_id, "attempt": n, "status": "running",
                                    "started_at": _now(), "finished_at": None, "error": None,
                                    "solution_sha256": solution_fingerprint()})
        return d

    @staticmethod
    def annotate_attempt(attempt_dir: Path, **fields) -> None:
        """Add fields to attempt.json (route, prices, timing, usage summary)."""
        meta = json.loads((Path(attempt_dir) / "attempt.json").read_text(encoding="utf-8"))
        meta.update(fields)
        _write(Path(attempt_dir) / "attempt.json", meta)

    @staticmethod
    def finish_attempt(attempt_dir: Path, status: str, error: str | None = None) -> None:
        meta = json.loads((attempt_dir / "attempt.json").read_text(encoding="utf-8"))
        meta.update(status=status, finished_at=_now(), error=error)
        _write(attempt_dir / "attempt.json", meta)

    def select_final(self, case_id: str, attempt_dir: Path) -> None:
        meta = json.loads((Path(attempt_dir) / "attempt.json").read_text(encoding="utf-8"))
        if meta["run_id"] != self.run_id or meta["case_id"] != case_id:
            raise ValueError(f"{attempt_dir} is not an attempt of {case_id} in run {self.run_id}")
        sel_path = self.root / "selection.json"
        with _SELECTION_LOCK:  # workers on different cases share one selection file
            sel = json.loads(sel_path.read_text(encoding="utf-8"))
            sel["final"][case_id] = str(Path(attempt_dir).resolve().relative_to(self.root.resolve()))
            _write(sel_path, sel)


def _relpath(target: Path, start: Path) -> str:
    import os
    return os.path.relpath(target, start.resolve())


def attempt_members(root: Path, run_id: str) -> tuple[list[Path], list[dict]]:
    """Attempt directories under root that belong to run_id, and the ones that do not."""
    members, excluded = [], []
    for meta_path in sorted(Path(root).rglob("attempt.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            excluded.append({"dir": str(meta_path.parent), "why": "attempt.json unreadable"})
            continue
        if meta.get("run_id") == run_id:
            members.append(meta_path.parent.resolve())
        else:
            excluded.append({"dir": str(meta_path.parent), "why": f"run_id {meta.get('run_id')!r} is another run"})
    return members, excluded
