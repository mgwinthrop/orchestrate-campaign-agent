"""Acceptance eval for Target case_03, written before any case_03 plan was generated
and without reading the case_03 worked answer.

Expected values come straight from the request CSV and the SQLite source records. Nothing
here imports the agent's evidence code, so an error in the agent's retrieval or arithmetic
shows up as a disagreement.

What the plan must contain:
- ``decision_metrics_json``: an entry for the Chicago line whose ``secondary.tolerance`` is
  ``{"source_id", "denominator", "max_numerator_within_limit", ...}`` for the reviewed cohort
  of the bookable Chicago creative with the most confirmed units. That creative also logged
  late orders.
- Allocations: the bookable Chicago slot is filled up to its cap with the fundable line that
  gives the most confirmed units per dollar. Twin Cities gets no more than its bookable cap.
  The rest of the budget is unallocated.
"""

from __future__ import annotations

import csv
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path

CASE_ID = "case_03"
# Applies only to this exact sample request (see code/evaluation/case_evals.py), never to
# another request that happens to share the case ID.
APPLIES_TO = {"requests_file": "sample_marketing_requests.csv", "case_id": CASE_ID,
              "request_sha256": "3c38cfec4408fb7e17ab142767bd3066471e982c7652b19499a20a1d4f867364"}
CHICAGO, TWIN_CITIES = "Chicago", "Twin Cities"
DATASET = Path(__file__).resolve().parents[2] / "dataset"


def _db(root: Path, name: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{root / (name + '.sqlite')}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _latest(rows, as_of):
    visible = [r for r in rows if r["reported_on"] <= as_of]
    return max(visible, key=lambda r: r["reported_on"]) if visible else None


def expected(data_dir=None) -> dict:
    root = Path(data_dir) if data_dir else DATASET
    with (root / "sample_marketing_requests.csv").open(newline="", encoding="utf-8") as fh:
        rq = next(r for r in csv.DictReader(fh) if r["case_id"] == CASE_ID)
    as_of, limit = rq["as_of"], float(rq["secondary_limit_pct"])
    event, metric = rq["success_event"], rq["secondary_metric"]

    with ExitStack() as stack:
        db = lambda name: stack.enter_context(closing(_db(root, name)))
        return _expected(root, rq, as_of, limit, event, metric, db)


def _expected(root, rq, as_of, limit, event, metric, db) -> dict:
    scopes = [dict(r) for r in db("case_scopes").execute(
        "SELECT * FROM case_scopes WHERE case_id=?", (CASE_ID,))]
    bookable = {s["scope_id"]: s for s in scopes if s["eligible"] == 1}

    lines = []
    deliveries = db("delivery_report")
    outcomes = db("outcome_reports")
    secondaries = db("secondary_reports")
    for sid, s in bookable.items():
        for d in deliveries.execute("SELECT * FROM delivery_report WHERE scope_id=? AND delivery_date<=?",
                                    (sid, as_of)):
            out = _latest(list(outcomes.execute(
                "SELECT * FROM outcome_reports WHERE delivery_id=? AND event=?", (d["delivery_id"], event))), as_of)
            sec = _latest(list(secondaries.execute(
                "SELECT * FROM secondary_reports WHERE delivery_id=? AND metric=?", (d["delivery_id"], metric))), as_of)
            lines.append({"region": s["region"], "scope_id": sid, "cap": s["max_spend_usd"],
                          "delivery_id": d["delivery_id"], "ad_id": d["ad_id"], "spend": d["spend_usd"],
                          "units": out["count"] if out else None, "sec": dict(sec) if sec else None})

    chicago = [l for l in lines if l["region"] == CHICAGO and l["units"] is not None]
    top = max(chicago, key=lambda l: l["units"])
    assert sum(l["units"] == top["units"] for l in chicago) == 1, "tie for most Chicago units"
    sec = top["sec"]
    assert sec and sec["numerator"] and sec["numerator"] > 0, "top Chicago creative should have logged late orders"
    n = sec["denominator"]
    k = (int(limit) * n) // 100
    assert 100 * k <= limit * n and 100 * (k + 1) > limit * n, "boundary check failed"

    def fundable(l):
        s = l["sec"]
        return (l["units"] and s and s["numerator"] is not None and s["denominator"]
                and 100 * s["numerator"] <= limit * s["denominator"])

    chicago_scopes = {l["scope_id"] for l in lines if l["region"] == CHICAGO}
    tc_scopes = {sid for sid, s in bookable.items() if s["region"] == TWIN_CITIES}
    chicago_fundable = [l for l in lines if l["region"] == CHICAGO and fundable(l)]
    best = max(chicago_fundable, key=lambda l: l["units"] / l["spend"])
    chicago_cap = sum(bookable[sid]["max_spend_usd"] or 0 for sid in chicago_scopes)
    tc_cap = sum(bookable[sid]["max_spend_usd"] or 0 for sid in tc_scopes)
    budget = float(rq["budget_usd"])
    chicago_booking = min(chicago_cap, budget)
    tc_fundable = [l for l in lines if l["scope_id"] in tc_scopes and fundable(l)]
    tc_max = min(tc_cap, budget - chicago_booking) if tc_fundable else 0.0
    return {
        "as_of": as_of, "limit": limit, "budget": budget,
        "top_delivery": top["delivery_id"], "top_ad": top["ad_id"], "top_scope": top["scope_id"],
        "cohort_report_id": sec["report_id"], "n": n, "observed_late": sec["numerator"], "k": k,
        "chicago_ad": best["ad_id"], "chicago_scope": best["scope_id"], "chicago_booking": chicago_booking,
        "tc_scopes": sorted(tc_scopes), "tc_max": tc_max,
        "unallocated_min": round(budget - chicago_booking - tc_max, 2),
    }


def evaluate(row: dict, data_dir=None) -> list[dict]:
    e = expected(data_dir)
    checks = []

    def check(name, ok, detail="", cause=None, field="decision_metrics_json"):
        checks.append({"check": f"case_03 eval: {name}", "ok": bool(ok), "detail": detail,
                       "cause": cause or name, "field": field})

    tolerances = [(m, m.get("secondary", {}).get("tolerance")) for m in row["decision_metrics_json"]]
    tolerances = [(m, t) for m, t in tolerances if t]
    match = [(m, t) for m, t in tolerances if t.get("source_id") == e["cohort_report_id"]]
    check("tolerance reported for the cited reviewed cohort", match,
          f"expected {e['cohort_report_id']} ({e['top_delivery']}, {e['top_ad']} @ {e['top_scope']}); "
          f"plan cites {[t.get('source_id') for _, t in tolerances] or 'none'}", cause="tolerance cohort")
    for m, t in tolerances:
        if t.get("source_id") != e["cohort_report_id"]:
            check(f"no tolerance from another cohort ({t.get('source_id')})", False,
                  f"expected only {e['cohort_report_id']}", cause="tolerance cohort")
    if match:
        m, t = match[0]
        check("line is the top Chicago creative",
              (m["ad_variant_id"], m["scope"]["scope_id"]) == (e["top_ad"], e["top_scope"]),
              f"plan {m['ad_variant_id']} @ {m['scope']['scope_id']}, expected {e['top_ad']} @ {e['top_scope']}")
        check("denominator n is the cohort's reviewed count", t.get("denominator") == e["n"],
              f"plan n={t.get('denominator')}, expected n={e['n']} from {e['cohort_report_id']}")
        check("maximum late orders k", t.get("max_numerator_within_limit") == e["k"],
              f"plan k={t.get('max_numerator_within_limit')}, expected k=({e['limit']:g}*{e['n']})//100={e['k']} "
              f"(100*{e['k']}={100 * e['k']} <= {e['limit'] * e['n']:g} < {100 * (e['k'] + 1)})")

    allocs = row["allocations_json"]
    by_scope = {}
    for a in allocs:
        by_scope.setdefault(a["scope"]["scope_id"], []).append(a)
    chicago = by_scope.get(e["chicago_scope"], [])
    check("Chicago slot booked with the fundable line giving the most units per dollar",
          [a["ad_variant_id"] for a in chicago] == [e["chicago_ad"]],
          f"plan {[a['ad_variant_id'] for a in chicago]}, expected [{e['chicago_ad']}]", field="allocations_json")
    check("Chicago booking fills the slot",
          abs(sum(float(a["allocation_usd"]) for a in chicago) - e["chicago_booking"]) < 0.005,
          f"plan ${sum(float(a['allocation_usd']) for a in chicago):g}, expected ${e['chicago_booking']:g}",
          field="allocations_json")
    check("top Chicago creative not funded (it misses the limit)",
          not any(a["ad_variant_id"] == e["top_ad"] for a in chicago), field="allocations_json")
    tc = sum(float(a["allocation_usd"]) for sid in e["tc_scopes"] for a in by_scope.get(sid, []))
    check("Twin Cities balance within its bookable cap", tc <= e["tc_max"] + 0.005,
          f"plan ${tc:g}, max ${e['tc_max']:g}", field="allocations_json")
    unalloc = float(row["unallocated_budget_usd"])
    total = sum(float(a["allocation_usd"]) for a in allocs)
    check("budget reconciles", abs(total + unalloc - e["budget"]) < 0.005,
          f"{total:g} + {unalloc:g} vs {e['budget']:g}", field="allocations_json")
    check("unallocated balance accounted for", abs(unalloc - e["unallocated_min"]) < 0.005,
          f"plan ${unalloc:g}, expected ${e['unallocated_min']:g}", field="allocations_json")
    return checks
