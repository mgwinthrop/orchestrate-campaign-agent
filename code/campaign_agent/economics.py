"""Net value for objective ``net_value``: observed contribution minus observed spend.

    net_value = qualifying_outcomes x (value_per_outcome - incentive_per_outcome) - spend_usd

This matches the worked samples (sample case_12: 19 x $26 - $58 = $436). The per-outcome
value and incentive can come from the request columns, from the question text, or from a
signed ad-limit record, so the agent reports them in ``unit_economics`` with the source it
read. The code computes the metric and checks each figure against that source; the model
never writes the metric itself.

Request-specific projections (for example, projected outcomes for a reservation price) are
part of the agent's reasoning, not this observed metric.
"""

from __future__ import annotations

import re

_NUM = re.compile(r"(?<![\w.])\$?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?")


def _numbers(text: str) -> set[float]:
    out = set()
    for whole, frac in _NUM.findall(text or ""):
        out.add(float(whole.replace(",", "") + (f".{frac}" if frac else "")))
    return out


def _close(a, b) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) < 0.005


def source_text(evidence: dict, source_id: str, ad_id: str) -> tuple[str | None, str]:
    """Text a unit-economics figure may come from, or (None, why not)."""
    rq = evidence["request"]
    if source_id == rq["case_id"]:
        return rq["question"], ""
    lim = next((l for l in evidence["ad_limits"] if l["limit_id"] == source_id), None)
    if lim is None:
        return None, f"{source_id} is not the request or an ad-limit record visible at as_of"
    if lim.get("ad_id") and lim["ad_id"] != ad_id:
        return None, f"{source_id} is for {lim['ad_id']}, not {ad_id}"
    if not lim.get("in_effect_at_as_of"):
        return None, f"{source_id} takes effect {lim['effective_on']}, after as_of"
    return lim.get("reason") or "", ""


def check_entry(evidence: dict, e: dict) -> list[str]:
    """Problems with one unit_economics entry (empty when its figures come from its source)."""
    rq = evidence["request"]
    ad, sid = e.get("ad_variant_id"), e.get("source_id")
    text, why = source_text(evidence, sid, ad)
    if text is None:
        return [why]
    errs = []
    nums = _numbers(text)
    for key, column in (("value_per_outcome_usd", "outcome_value_usd"),
                        ("incentive_per_outcome_usd", "incentive_cost_usd")):
        v = e.get(key)
        if v is None or (key == "incentive_per_outcome_usd" and _close(v, 0)):
            continue
        if _close(v, rq.get(column)):
            continue  # the request's own column
        if not any(_close(v, n) for n in nums):
            errs.append(f"{ad}: {key}={v:g} does not appear in {sid}")
    return errs


def unit_values(evidence: dict, entries: list[dict] | None, ad_id: str, scope_id: str) -> dict | None:
    """Per-outcome value and incentive for one placement: the agent's entry, else the request columns."""
    rq = evidence["request"]
    for e in entries or []:
        if e.get("ad_variant_id") == ad_id and e.get("scope_id") in (None, "", scope_id):
            inc = e.get("incentive_per_outcome_usd")
            return {"value_per_outcome_usd": e["value_per_outcome_usd"],
                    "incentive_per_outcome_usd": rq.get("incentive_cost_usd") or 0.0 if inc is None else inc,
                    "source_id": e["source_id"]}
    if rq.get("outcome_value_usd") is not None:
        return {"value_per_outcome_usd": rq["outcome_value_usd"],
                "incentive_per_outcome_usd": rq.get("incentive_cost_usd") or 0.0, "source_id": rq["case_id"]}
    return None


def net_value(count, spend, unit: dict | None):
    if count is None or spend is None or unit is None:
        return None
    return round(count * (unit["value_per_outcome_usd"] - unit["incentive_per_outcome_usd"]) - spend, 2)
