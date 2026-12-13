"""Model routing for future runs: an opt-in, explainable policy.

Policies
--------
``opus-only``  Every attempt uses the baseline model (claude-opus-5-5). This is the default,
               and the policy of the completed scored run (scored-2026-12).
``tiered``     A lower-cost model (claude-sonnet-5-5) answers a case only when every signal
               below says the case is straightforward. Any signal, or any doubt, keeps Opus.
               If a lower-cost attempt fails (an error, no plan, or a plan still failing the
               blocking pre-submit checks after the correction limit), the next attempt for
               that case escalates to Opus.

A case is straightforward only when all of these hold (``signals`` lists the ones that fail):
  - the objective is standard (cost_per_outcome or max_confirmed_outcomes);
  - no unusual economics: no outcome value or incentive columns, and the question names no
    contribution, margin, credit, quote, projection or similar term;
  - no media inspection: no campaign ad in the case carries a video, and the question asks
    nothing about creative, copy, frames, images or timestamps;
  - no completed A/B comparison is visible at as_of, and the question asks for no test;
  - settled evidence: every bookable placement's primary outcome and secondary rate are
    confirmed at as_of, and no report for those deliveries was pending or revised in an
    earlier snapshot;
  - no conflicting limits: every ad limit visible at as_of is current and in effect;
  - no peer benchmark or extra terms: the question cites no delivery or past campaign, and
    states no dollar amount, percentage or date beyond the request's own fields.

The decision is computed from records and the request only. No model is consulted to route.
"""

from __future__ import annotations

import re

from . import data

BASELINE_MODEL = "claude-opus-5-5"
LOWER_COST_MODEL = "claude-sonnet-5-5"
EFFORT = "high"
POLICIES = ("opus-only", "tiered")

# "credit" as a verb ("credit one household") and "project" as a noun ("working projects") describe
# outcomes, not economics, so only their economic senses count here.
_ECONOMICS = re.compile(r"contribution|margin|(?:offer|order|per-order|first-order|signup|sign-up) credit|"
                        r"credits? (?:of|worth) \$|incentive|quote|projected|projection|project (?:the|whole|"
                        r"outcomes)|round(?:ing)? (?:the \w+ )?(?:count )?down|per dollar|pay(?:s)? (?:back|for itself)|"
                        r"payback|reservation price|economics|profit|(?:unit|order|stated) value|value per", re.I)
# Whole words only: "edit" must not match inside "credit", nor "cue" inside "rescue".
_CREATIVE = re.compile(r"\b(?:creatives?|videos?|clips?|frames?|timestamps?|images?|copy|captions?|headlines?|"
                       r"cuts?|edit(?:s|ed|ing)?|thumbnails?|opening|visuals?|footage|scenes?|cues?|assets?|"
                       r"languages?)\b", re.I)
_TEST = re.compile(r"\b(?:tests?|experiments?|a/b|ab|comparisons?|arms?|variants?)\b", re.I)
_PEER = re.compile(r"delivery_\d+|past campaign|benchmark|peer|reference extract|another client", re.I)
_MONEY = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
_PCT = re.compile(r"(\d+(?:\.\d+)?)\s?%")
_DATE = re.compile(r"\b20\d\d-\d\d-\d\d\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}\b", re.I)


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def signals(evidence: dict, data_dir=None) -> list[str]:
    """Reasons this case is not straightforward; empty means it qualifies for the lower-cost model."""
    rq = evidence["request"]
    q = rq["question"]
    out = []
    if rq["objective"] not in ("cost_per_outcome", "max_confirmed_outcomes"):
        out.append(f"objective {rq['objective']} is not a standard objective")
    if rq.get("outcome_value_usd") is not None or rq.get("incentive_cost_usd") is not None:
        out.append("request carries outcome value or incentive terms")
    if _ECONOMICS.search(q):
        out.append(f"question names economic terms ({_ECONOMICS.search(q).group(0)!r})")
    campaign = [d for d in evidence["deliveries"] if d["ad_source"] == "campaign"]
    if any((d["creative"].get("media_path") or "").lower().endswith((".mp4", ".mov", ".webm", ".m4v"))
           for d in campaign):
        out.append("a campaign ad in the case is a video")
    if _CREATIVE.search(q):
        out.append(f"question asks about creative ({_CREATIVE.search(q).group(0)!r})")
    if evidence["comparisons"]:
        out.append(f"{len(evidence['comparisons'])} completed A/B comparison(s) visible at as_of")
    if _TEST.search(q):
        out.append(f"question involves a test or comparison ({_TEST.search(q).group(0)!r})")
    bookable = [p for p in evidence["placements"] if p["bookable"]]
    unsettled = [f"{p['ad_id']}@{p['scope_id']}" for p in bookable
                 if p["primary_outcome"]["status"] != "confirmed" or p["secondary"]["status"] != "confirmed"]
    if unsettled:
        out.append(f"evidence not settled at as_of for {unsettled}")
    revised = _revised_reports(evidence, data_dir)
    if revised:
        out.append(f"reports pending or revised in earlier snapshots: {revised}")
    odd_limits = [l["limit_id"] for l in evidence["ad_limits"] if not (l["current"] and l["in_effect_at_as_of"])]
    if odd_limits:
        out.append(f"superseded or not-yet-effective ad limits: {odd_limits}")
    if _PEER.search(q):
        out.append(f"question cites a peer or past result ({_PEER.search(q).group(0)!r})")
    own_money = {rq["budget_usd"]} - {None}
    extra_money = [m for m in _MONEY.findall(q) if _num(m) not in own_money]
    if extra_money:
        out.append(f"question states extra dollar terms {extra_money}")
    extra_pct = [p for p in _PCT.findall(q) if float(p) != (rq.get("secondary_limit_pct") or -1)]
    if extra_pct:
        out.append(f"question states extra percentages {extra_pct}")
    dates = [d for d in _DATE.findall(q) if d not in (rq["as_of"], rq.get("decision_deadline"))]
    if dates:
        out.append(f"question states dates {dates}")
    return out


def _revised_reports(evidence: dict, data_dir) -> list[str]:
    """Bookable deliveries whose outcome or secondary reports were pending or changed before the latest snapshot."""
    ids = sorted({d for p in evidence["placements"] if p["bookable"] for d in p["delivery_ids"]})
    if not ids:
        return []
    as_of = evidence["request"]["as_of"]
    marks = ",".join("?" * len(ids))
    conn = data.open_dataset(data.dataset_dir(data_dir))
    try:
        out = set()
        for table, value in (("outcome_reports.outcome_reports", "count"),
                             ("secondary_reports.secondary_reports", "numerator")):
            key = "event" if table.startswith("outcome") else "metric"
            rows = conn.execute(f"SELECT delivery_id, {key} AS k, {value} AS v, reported_on FROM {table} "
                                f"WHERE delivery_id IN ({marks}) AND reported_on <= ? ORDER BY reported_on",
                                [*ids, as_of]).fetchall()
            seen = {}
            for r in rows:
                seen.setdefault((r["delivery_id"], r["k"]), []).append(r["v"])
            out |= {f"{d}:{k}" for (d, k), vals in seen.items() if len(vals) > 1 and (None in vals or len(set(vals)) > 1)}
        return sorted(out)
    finally:
        conn.close()


def route(evidence: dict, policy: str, prior_attempts: list[dict] | None = None, data_dir=None) -> dict:
    """The model for the next attempt of this case, with the reason.

    ``prior_attempts`` are this case's earlier attempt.json records in the same run.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown model policy {policy!r}; choose from {POLICIES}")
    if policy == "opus-only":
        return {"policy": policy, "model": BASELINE_MODEL, "effort": EFFORT, "tier": "baseline",
                "reason": "opus-only policy", "signals": []}
    failed_cheap = [a for a in prior_attempts or []
                    if (a.get("route") or {}).get("tier") == "lower-cost" and a.get("status") != "completed"]
    if failed_cheap:
        last = failed_cheap[-1]
        return {"policy": policy, "model": BASELINE_MODEL, "effort": EFFORT, "tier": "escalated",
                "reason": f"escalated: lower-cost attempt {last.get('attempt')} ended {last.get('status')} "
                          f"({(last.get('error') or '')[:120]})", "signals": []}
    sig = signals(evidence, data_dir)
    if sig:
        return {"policy": policy, "model": BASELINE_MODEL, "effort": EFFORT, "tier": "baseline",
                "reason": "kept on Opus: " + "; ".join(sig[:3]) + (" ..." if len(sig) > 3 else ""), "signals": sig}
    return {"policy": policy, "model": LOWER_COST_MODEL, "effort": EFFORT, "tier": "lower-cost",
            "reason": "straightforward: standard objective, settled evidence, no media, comparison, "
                      "peer or extra economic terms", "signals": []}
