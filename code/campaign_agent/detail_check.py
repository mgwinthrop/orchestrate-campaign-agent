"""Check the figures written in evidence_refs detail text against the cited record.

Every number and date in a ``detail`` must appear in, or be computed from,
the record named by that entry's ``source_id``. A figure that only appears in
some *other* record is reported as unsupported, with the records where it
does appear, because the citation then points to the wrong source.

Context everyone may quote: the request's secondary limit, as_of and decision
deadline. Record IDs are stripped before numbers are read, and MM:SS
timestamps are checked only against video-segment bounds.
"""

from __future__ import annotations

import math
import re
from datetime import date
from fractions import Fraction

_ID = re.compile(r"\b[a-z]+(?:[-_][a-z]+)*_\d+\b", re.I)
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_MONTH_DATE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|"
    r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+(\d{1,2})(?:,?\s+(\d{4}))?\b")
_TIMESTAMP = re.compile(r"\b(\d{1,2}):(\d{2})(?:\.(\d))?\b")
_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?")


def parse_figures(text: str, year: int) -> tuple[list[tuple[float, int, str]], list[str], list[float]]:
    """Return (numbers as (value, decimals, raw), ISO dates, timestamps in seconds)."""
    text = _ID.sub(" ", text)
    dates = []
    for y, m, d in _ISO.findall(text):
        dates.append(f"{y}-{m}-{d}")
    text = _ISO.sub(" ", text)
    for mon, day, yr in _MONTH_DATE.findall(text):
        try:
            dates.append(date(int(yr) if yr else year, _MONTHS[mon[:3].lower()], int(day)).isoformat())
        except ValueError:
            dates.append(f"invalid:{mon} {day}")
    text = _MONTH_DATE.sub(" ", text)
    stamps = [int(m) * 60 + int(s) + (int(f) / 10 if f else 0) for m, s, f in _TIMESTAMP.findall(text)]
    text = _TIMESTAMP.sub(" ", text)
    numbers = []
    for whole, frac in _NUMBER.findall(text):
        raw = whole + (f".{frac}" if frac else "")
        numbers.append((float(raw.replace(",", "")), len(frac), raw))
    return numbers, dates, stamps


def _matches(value: float, decimals: int, supported: set[float]) -> bool:
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    return any(abs(value - s) <= tol for s in supported)


def _pct(num, den):
    return None if num is None or not den else 100.0 * num / den


def _max_within_limit(denominator, operator, limit_pct):
    """Largest whole count k with k/denominator within the request's limit (exact arithmetic).

    Only upper limits ("<=", "<") have a maximum; anything else returns None.
    """
    if not denominator or limit_pct is None or operator not in ("<=", "<"):
        return None
    bound = Fraction(str(limit_pct)) * denominator / 100
    k = math.floor(bound)
    if operator == "<" and k == bound:
        k -= 1
    return max(k, 0)


def _ratio(a, b):
    return None if a is None or not b else a / b


class RecordFacts:
    """Numbers and dates each source record supports, built once per case."""

    def __init__(self, conn, evidence: dict, brief: str | None):
        self.conn = conn
        self.ev = evidence
        rq = evidence["request"]
        self.year = int(rq["as_of"][:4])
        self.context_numbers = {rq["secondary_limit_pct"]} - {None}
        self.context_dates = {rq["as_of"], rq["decision_deadline"]} - {None}
        self.brief = brief or ""
        self._cache: dict[str, tuple[set, set, tuple | None]] = {}

    def facts(self, source_id: str) -> tuple[set[float], set[str], tuple | None] | None:
        """(numbers, dates, segment bounds in seconds) or None for an unknown ID."""
        if source_id not in self._cache:
            self._cache[source_id] = self._build(source_id)
        return self._cache[source_id]

    def _one(self, sql: str, *args):
        return self.conn.execute(sql, args).fetchone()

    def _build(self, sid: str):
        nums: set[float] = set()
        dates: set[str] = set()
        bounds = None
        add = lambda *vals: nums.update(v for v in vals if v is not None)
        rq = self.ev["request"]

        if sid == rq["case_id"]:
            add(rq["budget_usd"], rq["secondary_limit_pct"], rq["outcome_value_usd"], rq["incentive_cost_usd"])
            for text in (rq["question"], self.brief):
                n, d, _ = parse_figures(text, self.year)
                add(*(v for v, _, _ in n))
                dates.update(d)
            dates.update(self.context_dates)
            return nums, dates, bounds

        if r := self._one("SELECT * FROM outcome_reports.outcome_reports WHERE report_id=?", sid):
            d = self._one("SELECT * FROM delivery_report.delivery_report WHERE delivery_id=?", r["delivery_id"])
            add(r["count"], d["spend_usd"], _ratio(d["spend_usd"], r["count"]))
            dates.update(x for x in (r["reported_on"], r["settles_on"], d["delivery_date"]) if x)
            return nums, dates, bounds

        if r := self._one("SELECT * FROM secondary_reports.secondary_reports WHERE report_id=?", sid):
            add(r["numerator"], r["denominator"], r["window_days"], _pct(r["numerator"], r["denominator"]),
                _max_within_limit(r["denominator"], rq["secondary_operator"], rq["secondary_limit_pct"]))
            dates.update(x for x in (r["reported_on"], r["settles_on"]) if x)
            return nums, dates, bounds

        if r := self._one("SELECT * FROM delivery_report.delivery_report WHERE delivery_id=?", sid):
            add(r["spend_usd"], r["impressions"], r["clicks"], r["interactions"], r["video_starts"],
                _pct(r["clicks"], r["impressions"]), _ratio(r["spend_usd"], r["clicks"]))
            dates.add(r["delivery_date"])
            return nums, dates, bounds

        if r := self._one("SELECT * FROM ad_limits.ad_limits WHERE limit_id=?", sid):
            add(r["max_spend_usd"], r["remaining_capacity"])
            dates.update((r["effective_on"], r["reported_on"]))
            return nums, dates, bounds

        if r := self._one("SELECT * FROM video_segment_metrics.video_segment_metrics WHERE segment_report_id=?", sid):
            start, end = r["segment_start_ms"] / 1000, r["segment_end_ms"] / 1000
            a, b = r["playbacks_at_start"], r["playbacks_at_end"]
            add(start, end, end - start, a, b, a - b, r["cta_clicks"], _pct(b, a), _pct(a - b, a),
                _ratio(r["cta_clicks"], end - start), _pct(r["cta_clicks"], a))
            dates.add(r["reported_on"])
            return nums, dates, (start, end)

        if r := self._one("SELECT * FROM case_scopes.case_scopes WHERE scope_id=?", sid):
            add(r["max_spend_usd"])
            n, _, _ = parse_figures(" ".join(str(r[k] or "") for k in ("age_band", "audience", "region")), self.year)
            add(*(v for v, _, _ in n))
            return nums, dates, bounds

        comp = next((c for c in self.ev["comparisons"] if c["comparison_id"] == sid), None)
        if comp is not None:
            for arm in comp["arms"]:
                sec = arm["secondary"] or {}
                cpo = arm["cost_per_outcome"] or {}
                add(arm["spend_usd"], arm["qualifying_outcomes"], cpo.get("value"),
                    sec.get("numerator"), sec.get("denominator"), sec.get("value"))
                dates.add(arm["reported_on"])
                for text in (arm["changed_element"], arm["held_fixed"], arm["assignment_method"]):
                    n, d, _ = parse_figures(text, self.year)
                    add(*(v for v, _, _ in n))
                    dates.update(d)
            # Differences between the two arms are commonly quoted.
            if len(comp["arms"]) == 2:
                a, b = comp["arms"]
                for key in ("qualifying_outcomes",):
                    if a[key] is not None and b[key] is not None:
                        add(abs(a[key] - b[key]))
            return nums, dates, bounds

        if r := self._one("SELECT * FROM ads.ads WHERE ad_id=?", sid):
            n, _, _ = parse_figures(" ".join(str(r[k] or "") for k in ("ad_copy", "cta")), self.year)
            add(*(v for v, _, _ in n))
            return nums, dates, bounds

        return None

    def where_else(self, value: float, decimals: int, exclude: str) -> list[str]:
        """Other records in the case whose facts contain this number (to help resolve a mismatch)."""
        ids = {self.ev["request"]["case_id"]} | {s["scope_id"] for s in self.ev["scopes"]}
        ids |= {l["limit_id"] for l in self.ev["ad_limits"]} | {c["comparison_id"] for c in self.ev["comparisons"]}
        for d in self.ev["deliveries"]:
            ids.add(d["delivery_id"])
            ids.update(s["segment_report_id"] for s in d["video_segments"])
            # Include every report for the delivery visible at the cutoff, cited or not.
            for row in self.conn.execute(
                    "SELECT report_id, reported_on FROM outcome_reports.outcome_reports WHERE delivery_id=? "
                    "UNION ALL SELECT report_id, reported_on FROM secondary_reports.secondary_reports "
                    "WHERE delivery_id=?", (d["delivery_id"], d["delivery_id"])):
                if row["reported_on"] <= self.ev["request"]["as_of"]:
                    ids.add(row["report_id"])
        hits = []
        for sid in sorted(ids - {exclude}):
            f = self.facts(sid)
            if f and _matches(value, decimals, f[0]):
                hits.append(sid)
        return hits


_LIMIT_WORD = r"(?:limit|cap|maximum|max|threshold|ceiling)"


def _limit_phrases(detail: str, limit: float) -> int:
    """How many times ``limit`` is written as a percentage next to a limit word.

    Accepts "limit is 10%", "limit of 10%", "at or below 10%", "<= 10%", "the 10% limit",
    "10% uninstall limit", "10% maximum". A comma or other punctuation breaks the phrase,
    so "rate 10%, within the limit" is not a limit statement.
    """
    text = _ID.sub(" ", detail)
    num = re.escape(f"{limit:g}") + r"(?:\.0+)?"
    pct = r"\s*(?:%|percent\b)"
    before = (rf"(?:\b{_LIMIT_WORD}\b(?:\s+(?:is|of|at|was|set\s+at))?:?|\bat\s+or\s+below|\bno\s+more\s+than"
              rf"|\bup\s+to|\bwithin(?:\s+the)?|<=|≤)\s*{num}{pct}")
    after = rf"(?<![\d.]){num}{pct}\s+(?:[\w-]+\s+){{0,2}}{_LIMIT_WORD}\b"
    return len(re.findall(before, text, re.I)) + len(re.findall(after, text, re.I))


def check_detail(facts: RecordFacts, source_id: str, detail: str) -> tuple[bool, str]:
    """(ok, explanation) for one evidence_refs entry."""
    f = facts.facts(source_id)
    if f is None:
        return False, "unknown source_id"
    nums, dates, bounds = f
    numbers, ds, stamps = parse_figures(detail, facts.year)
    # The request's limit vouches for a figure only where the text states it as a limit.
    limit_phrases = sum(_limit_phrases(detail, v) for v in facts.context_numbers)
    problems = []
    for value, decimals, raw in numbers:
        if _matches(value, decimals, nums):
            continue
        if limit_phrases and _matches(value, decimals, facts.context_numbers):
            limit_phrases -= 1
            continue
        if bounds and _matches(value, decimals, {bounds[0], bounds[1]}):
            continue
        elsewhere = facts.where_else(value, decimals, source_id)
        problems.append(f"{raw} not in {source_id}" + (f" (appears in {', '.join(elsewhere)})" if elsewhere else ""))
    for d in ds:
        if d not in dates | facts.context_dates:
            problems.append(f"date {d} not in {source_id}")
    if stamps and bounds:
        for t in stamps:
            if not (bounds[0] - 0.05 <= t <= bounds[1] + 0.05):
                problems.append(f"timestamp {t:g}s outside {source_id} window {bounds[0]:g}–{bounds[1]:g}s")
    return not problems, "; ".join(problems)
