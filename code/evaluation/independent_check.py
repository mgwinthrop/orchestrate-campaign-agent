"""A second, independent implementation of the plan's hard contract rules. Offline.

The agent's submit-time check and ``campaign_agent/verify.py`` share one implementation
(``verify_row``), so a pass on those checks is not a second opinion. This module re-derives
the core rules straight from the request CSV, the SQLite files and the media headers. It imports
nothing from ``campaign_agent`` (no evidence builder, no verifier, no media helper, no ffmpeg), and
the agent never sees it, so a plan cannot be tuned against it.

Rules (each from problem_statement.md / dataset/output_json.md):
  R1  allocations + unallocated = budget_usd (to the cent), unallocated >= 0
  R2  every allocation line is a positive amount
  R3  the scope is one of this case's scopes and eligible = 1
  R4  per scope, total allocation <= the scope's max_spend_usd
  R5  the ad is a campaign ad of this request's campaign_id
  R6  the ad has at least one delivery in that scope dated on or before as_of
  R7  the latest dollar ad limit reported by as_of for (scope, ad) is respected
  R8  every delivery for (ad, scope) has a confirmed success_event count at as_of (latest
      snapshot on or before as_of, count not NULL)
  R9  the pooled secondary rate is confirmed at as_of and meets the request's operator and limit
  R10 every cited source ID exists, was reported on or before as_of, and belongs to this case or is
      a peer record (it never belongs to another client's case)
  R11 for cost_per_outcome rows, the reported primary value equals pooled spend / pooled count
  R12 every creative timestamp lies inside the video, by the MP4 header's own duration. A timestamp
      is compared with the duration rounded to its own precision: MM:SS cannot express 11.97 s, so
      00:12 is the end of an 11.97 s video, while 00:12.1 is past it. (verify.py is stricter: any
      time above the exact duration fails, so 00:12 fails there. Its result was kept for blocking.)

Not re-implemented here (still checked only by verify.py): figure-matching inside evidence details,
net_value unit economics and comparison designs.
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
import struct
from collections import defaultdict
from pathlib import Path

DATASET = Path(__file__).resolve().parents[2] / "dataset"
TOL = 0.005
_DBS = ("case_scopes", "ads", "ad_limits", "delivery_report", "outcome_reports", "secondary_reports",
        "video_segment_metrics", "ab_tests")
_TS = re.compile(r"\b(\d{1,2}):([0-5]\d)(?:\.(\d))?")


def _db(root: Path) -> sqlite3.Connection:
    conn = sqlite3.connect("file::memory:", uri=True)  # uri=True so ATTACH opens each file read-only
    conn.row_factory = sqlite3.Row
    for name in _DBS:
        conn.execute(f"ATTACH DATABASE ? AS {name}", (f"file:{root / (name + '.sqlite')}?mode=ro",))
    return conn


def _requests(root: Path) -> dict:
    out = {}
    for name in ("marketing_requests.csv", "sample_marketing_requests.csv"):
        p = root / name
        if p.is_file():
            with p.open(newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    out.setdefault(r["case_id"], r)
    return out


def mp4_duration_s(path: Path) -> float | None:
    """Duration from the MP4 'moov/mvhd' box (timescale and duration), without any decoder."""
    data = path.read_bytes()

    def boxes(start, end):
        i = start
        while i + 8 <= end:
            size, kind = struct.unpack(">I4s", data[i:i + 8])
            head = 8
            if size == 1:
                size, head = struct.unpack(">Q", data[i + 8:i + 16])[0], 16
            elif size == 0:
                size = end - i
            if size < head:
                return
            yield kind, i + head, i + size
            i += size

    for kind, s, e in boxes(0, len(data)):
        if kind == b"moov":
            for k2, s2, _ in boxes(s, e):
                if k2 == b"mvhd":
                    version = data[s2]
                    if version == 1:
                        timescale, duration = struct.unpack(">IQ", data[s2 + 20:s2 + 32])
                    else:
                        timescale, duration = struct.unpack(">II", data[s2 + 12:s2 + 20])
                    return duration / timescale if timescale else None
    return None


def _latest(rows, as_of):
    seen = [r for r in rows if r["reported_on"] <= as_of]
    return max(seen, key=lambda r: r["reported_on"]) if seen else None


def check_row(row: dict, root: Path = DATASET, requests: dict | None = None) -> list[dict]:
    """Independent rule results for one output row (JSON cells already parsed)."""
    rq = (requests or _requests(root))[row["case_id"]]
    as_of, case = rq["as_of"], row["case_id"]
    budget = float(rq["budget_usd"])
    out = []

    def rule(code, ok, detail=""):
        out.append({"rule": code, "ok": bool(ok), "detail": detail})

    allocs = row["allocations_json"]
    unalloc = float(row["unallocated_budget_usd"])
    total = sum(float(a["allocation_usd"]) for a in allocs)
    rule("R1", abs(total + unalloc - budget) < TOL and unalloc >= -TOL,
         f"{total:.2f} + {unalloc:.2f} vs {budget:.2f}")
    conn = _db(root)
    try:
        scopes = {r["scope_id"]: r for r in conn.execute(
            "SELECT scope_id, eligible, max_spend_usd FROM case_scopes.case_scopes WHERE case_id=?", (case,))}
        per_scope = defaultdict(float)
        for a in allocs:
            ad, sid, amt = a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])
            tag = f"{ad}@{sid}"
            per_scope[sid] += amt
            rule("R2", amt > 0, f"{tag} ${amt:g}")
            s = scopes.get(sid)
            rule("R3", s is not None and s["eligible"] == 1, f"{tag}: {'not a scope of this case' if s is None else 'eligible=' + str(s['eligible'])}")
            ad_row = conn.execute("SELECT campaign_id, ad_source FROM ads.ads WHERE ad_id=?", (ad,)).fetchone()
            rule("R5", ad_row is not None and ad_row["ad_source"] == "campaign" and ad_row["campaign_id"] == rq["campaign_id"], tag)
            dels = conn.execute("SELECT delivery_id, spend_usd FROM delivery_report.delivery_report "
                                "WHERE ad_id=? AND scope_id=? AND delivery_date<=?", (ad, sid, as_of)).fetchall()
            rule("R6", bool(dels), f"{tag}: {len(dels)} deliveries by {as_of}")
            lim = _latest(conn.execute("SELECT * FROM ad_limits.ad_limits WHERE scope_id=? AND ad_id=?",
                                       (sid, ad)).fetchall(), as_of)
            if lim is not None and lim["max_spend_usd"] is not None:
                rule("R7", amt <= lim["max_spend_usd"] + TOL, f"{tag}: ${amt:g} vs {lim['limit_id']} ${lim['max_spend_usd']:g}")
            if not dels:
                continue
            counts, nums, dens = [], [], []
            for d in dels:
                o = _latest(conn.execute("SELECT * FROM outcome_reports.outcome_reports WHERE delivery_id=? AND event=?",
                                         (d["delivery_id"], rq["success_event"])).fetchall(), as_of)
                counts.append(None if o is None else o["count"])
                s2 = _latest(conn.execute("SELECT * FROM secondary_reports.secondary_reports WHERE delivery_id=? AND metric=?",
                                          (d["delivery_id"], rq["secondary_metric"])).fetchall(), as_of)
                nums.append(None if s2 is None else s2["numerator"])
                dens.append(None if s2 is None else s2["denominator"])
            rule("R8", None not in counts, f"{tag}: counts {counts}")
            rate = None
            if None not in nums and None not in dens and sum(dens) > 0:
                rate = 100.0 * sum(nums) / sum(dens)
            lim_pct, op = float(rq["secondary_limit_pct"]), rq["secondary_operator"]
            meets = rate is not None and (rate <= lim_pct + 1e-9 if op == "<=" else rate >= lim_pct - 1e-9)
            rule("R9", meets, f"{tag}: rate {None if rate is None else round(rate, 2)} {op} {lim_pct}")
        for sid, amt in per_scope.items():
            cap = scopes.get(sid)["max_spend_usd"] if sid in scopes else None
            rule("R4", cap is None or amt <= cap + TOL, f"{sid}: ${amt:g} vs cap {cap}")

        for ref in row["evidence_refs_json"]:
            src = ref["source_id"]
            if src == case:
                continue
            ok, why = _cited(conn, src, case, as_of)
            rule("R10", ok, f"{src}: {why}")

        if rq["objective"] == "cost_per_outcome":
            for m in row["decision_metrics_json"]:
                if m.get("primary", {}).get("status") != "confirmed":
                    continue
                ad, sid = m["ad_variant_id"], m["scope"]["scope_id"]
                dels = conn.execute("SELECT delivery_id, spend_usd FROM delivery_report.delivery_report "
                                    "WHERE ad_id=? AND scope_id=? AND delivery_date<=?", (ad, sid, as_of)).fetchall()
                counts = [(_latest(conn.execute("SELECT * FROM outcome_reports.outcome_reports WHERE delivery_id=? AND event=?",
                                                (d["delivery_id"], rq["success_event"])).fetchall(), as_of) or {"count": None})["count"]
                          for d in dels]
                want = None
                if dels and None not in counts and sum(counts) > 0:
                    want = sum(d["spend_usd"] for d in dels) / sum(counts)
                got = m["primary"]["value"]
                rule("R11", want is not None and got is not None and abs(float(got) - want) <= 0.01,
                     f"{ad}@{sid}: reported {got}, records {None if want is None else round(want, 4)}")

        for i, c in enumerate(row["creative_recommendations_json"]):
            times = [(int(a) * 60 + int(b) + (int(f) / 10 if f else 0), 1 if f else 0)
                     for a, b, f in _TS.findall(c.get("reference") or "")]
            r = conn.execute("SELECT media_path FROM ads.ads WHERE ad_id=?", (c.get("ad_variant_id"),)).fetchone()
            if not times or r is None or not (r["media_path"] or "").lower().endswith(".mp4"):
                continue
            p = root / r["media_path"] if (root / r["media_path"]).is_file() else root / "media" / r["media_path"]
            dur = mp4_duration_s(p) if p.is_file() else None
            rule("R12", dur is not None and all(0 <= t <= round(dur, digits) + 1e-9 for t, digits in times),
                 f"creative[{i}] {c.get('reference')!r} vs duration {None if dur is None else round(dur, 2)}s")
    finally:
        conn.close()
    return out


_KIND = {
    "outcome-report": ("SELECT o.reported_on, d.scope_id FROM outcome_reports.outcome_reports o "
                       "JOIN delivery_report.delivery_report d USING (delivery_id) WHERE o.report_id=?"),
    "secondary-report": ("SELECT s.reported_on, d.scope_id FROM secondary_reports.secondary_reports s "
                         "JOIN delivery_report.delivery_report d USING (delivery_id) WHERE s.report_id=?"),
    "video-segment": ("SELECT v.reported_on, d.scope_id FROM video_segment_metrics.video_segment_metrics v "
                      "JOIN delivery_report.delivery_report d USING (delivery_id) WHERE v.segment_report_id=?"),
    "delivery": "SELECT delivery_date AS reported_on, scope_id FROM delivery_report.delivery_report WHERE delivery_id=?",
    "ad-limit": "SELECT reported_on, scope_id FROM ad_limits.ad_limits WHERE limit_id=?",
    "scope": "SELECT '' AS reported_on, scope_id FROM case_scopes.case_scopes WHERE scope_id=?",
    "ab-test": ("SELECT MAX(a.reported_on) AS reported_on, MIN(d.scope_id) AS scope_id FROM ab_tests.ab_tests a "
                "JOIN delivery_report.delivery_report d USING (delivery_id) WHERE a.comparison_id=? HAVING COUNT(*)>0"),
}


def _cited(conn, src: str, case: str, as_of: str) -> tuple[bool, str]:
    kind = src.rsplit("_", 1)[0]
    if kind == "ad":
        return conn.execute("SELECT 1 FROM ads.ads WHERE ad_id=?", (src,)).fetchone() is not None, "ad"
    if kind == "case":
        return False, "cites another case"
    sql = _KIND.get(kind)
    if sql is None:
        return False, "unknown source kind"
    r = conn.execute(sql, (src,)).fetchone()
    if r is None:
        return False, "no such record"
    if r["reported_on"] and r["reported_on"] > as_of:
        return False, f"reported {r['reported_on']} after as_of {as_of}"
    owner = conn.execute("SELECT case_id FROM case_scopes.case_scopes WHERE scope_id=?", (r["scope_id"],)).fetchone()
    if owner is not None and owner["case_id"] not in (None, case):
        return False, f"belongs to {owner['case_id']}"
    return True, "ok"


def check_selection(selection: Path, root: Path = DATASET) -> dict:
    """Independent rules on every selected plan of a run, with agreement against verify.py."""
    sel = json.loads(Path(selection).read_text(encoding="utf-8"))
    run_root = Path(selection).parent
    requests = _requests(root)
    out = {}
    for case, rel in sel.get("final", {}).items():
        out[case] = check_plan_csv(run_root / rel / "plan.csv", root, requests)
    return out


def check_plan_csv(path: Path, root: Path = DATASET, requests: dict | None = None) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    for k in ("allocations_json", "decision_metrics_json", "creative_recommendations_json",
              "comparisons_json", "evidence_refs_json"):
        row[k] = json.loads(row[k])
    return check_row(row, root, requests)


if __name__ == "__main__":
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="Independent hard-rule check of a run's selected plans")
    ap.add_argument("selection", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    res = check_selection(a.selection)
    bad = {c: [r for r in rules if not r["ok"]] for c, rules in res.items()}
    bad = {c: v for c, v in bad.items() if v}
    print(f"{len(res)} plans; {sum(len(v) for v in res.values())} rule results; {len(bad)} plans with failures")
    for c, v in sorted(bad.items()):
        print(c, "; ".join(f"{r['rule']} {r['detail']}" for r in v)[:400])
    if a.json:
        a.json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    sys.exit(1 if bad else 0)
