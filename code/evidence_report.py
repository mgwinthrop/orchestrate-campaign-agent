"""Print the cutoff-filtered evidence for one request.

    python3 code/evidence_report.py case_02 [--check-sample] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from campaign_agent.evidence import build_case_evidence  # noqa: E402
from campaign_agent.sample_check import compare, load_sample_plan  # noqa: E402


def _fmt(v, prefix=""):
    if v is None:
        return "null"
    if isinstance(v, float):
        return f"{prefix}{v:,.2f}"
    return f"{prefix}{v}"


def render(ev: dict) -> str:
    rq = ev["request"]
    out = []
    w = out.append
    w(f"REQUEST {rq['case_id']} ({rq['request_file']})  campaign={rq['campaign_id']}")
    w(f"  as_of={rq['as_of']}  deadline={rq['decision_deadline']}  budget=${rq['budget_usd']:,.2f}")
    w(f"  objective={rq['objective']}  success_event={rq['success_event']}")
    w(f"  secondary: {rq['secondary_metric']} {rq['secondary_operator']} {rq['secondary_limit_pct']}%")
    w("")
    w("SCOPES (eligibility source = the scope row itself)")
    w(f"  {'scope':<10}{'region':<16}{'audience':<34}{'age':<7}{'os':<9}{'bookable':<10}{'cap':>7}")
    for s in ev["scopes"]:
        w(f"  {s['scope_id']:<10}{(s['region'] or ''):<16}{s['audience'][:33]:<34}{(s['age_band'] or ''):<7}"
          f"{(s['os'] or ''):<9}{str(s['bookable']):<10}{_fmt(s['max_spend_usd']):>7}")
    w("")
    w("DELIVERIES at cutoff (outcome = success_event; secondary = latest report <= as_of)")
    w(f"  {'delivery':<13}{'scope':<10}{'region':<15}{'age':<7}{'ad':<7}{'spend':>7}"
      f"{'outc':>6} {'outcome src':<19}{'CPO':>7}  {'sec n/d':<9}{'sec %':>7} {'status':<10}{'sec src':<21}{'bookable'}")
    for d in ev["deliveries"]:
        o, c, s = d["primary_outcome"], d["cost_per_outcome"], d["secondary"]
        nd = f"{_fmt(s['numerator'])}/{_fmt(s['denominator'])}"
        w(f"  {d['delivery_id']:<13}{d['scope_id']:<10}{(d['audience']['region'] or '')[:14]:<15}"
          f"{(d['audience']['age_band'] or ''):<7}{d['ad_id']:<7}{d['spend_usd']:>7.2f}"
          f"{_fmt(o['count']):>6} {(o['report_id'] or o['status']):<19}{_fmt(c['value']):>7}  "
          f"{nd:<9}{_fmt(s['value']):>7} {s['status']:<10}{(s['report_id'] or '-'):<21}"
          f"{d['bookable']} ({d['eligibility_source_id']})")
        if s["status"] == "pending":
            w(f"  {'':<13}^ secondary pending, settles {s['settles_on']}; later reports hidden: {s['hidden_after_cutoff']}")
    w("")

    # Regions that hold both bookable and non-bookable scopes: a city-only join is ambiguous here.
    by_region = defaultdict(list)
    for s in ev["scopes"]:
        by_region[(s["country"], s["region"])].append(s)
    mixed = {k: v for k, v in by_region.items() if len({s["bookable"] for s in v}) > 1}
    if mixed:
        w("REGIONS WITH MIXED ELIGIBILITY (city name alone cannot decide bookability)")
        for (country, region), ss in mixed.items():
            for s in ss:
                w(f"  {region}, {country}: {s['scope_id']} audience='{s['audience']}' age={s['age_band']} "
                  f"bookable={s['bookable']}")
            blocked = [d for d in ev["deliveries"]
                       if d["scope_id"] in {s["scope_id"] for s in ss if not s["bookable"]}]
            blocked.sort(key=lambda d: -(d["primary_outcome"]["count"] or -1))
            for d in blocked:
                w(f"    non-bookable: {d['delivery_id']} {d['ad_id']} outcomes={_fmt(d['primary_outcome']['count'])} "
                  f"({d['primary_outcome']['report_id']}) rejection={_fmt(d['secondary']['value'])}% "
                  f"-> excluded, see {d['eligibility_source_id']}")
        w("")

    w("ELIGIBLE CHOICES (pooled by ad+scope; fundable = confirmed cost and secondary meets limit)")
    cap = ev["capacity"]
    for p in cap["per_scope"]:
        w(f"  {p['scope_id']} {p['region']} ({p['audience']}, {p['age_band']}) cap={_fmt(p['max_spend_usd'], '$')}"
          f"  best={p['best_fundable_ad']}  supports={_fmt(p['supportable_usd'], '$')}")
        for o in p["options"]:
            flag = "FUNDABLE" if o["fundable"] else "blocked "
            pct = "" if o["secondary_value"] is None else "%"
            w(f"      {flag} {o['ad_id']:<7} CPO={_fmt(o['cost_per_outcome'], '$'):>7}  "
              f"{ev['request']['secondary_metric']}={_fmt(o['secondary_value'])}{pct} ({o['secondary_status']}, "
              f"meets={o['meets_limit']})" + (f" ad_limit={o['ad_limit_id']}" if o["ad_limit_id"] else ""))
    w(f"  supportable=${_fmt(cap['supportable_usd'])} of ${cap['budget_usd']:,.2f}; "
      f"left unallocated=${_fmt(cap['left_unallocated_usd'])}"
      + (f"; uncapped scopes need judgement: {cap['uncapped_scopes']}" if cap["uncapped_scopes"] else ""))
    w("")
    w("AD LIMITS: " + (", ".join(f"{l['limit_id']}({l['scope_id']}/{l['ad_id']} ${l['max_spend_usd']})"
                                  for l in ev["ad_limits"]) or "none reported by as_of"))
    w("EXCLUDED BY CUTOFF: " + (", ".join(f"{x['source_id']} [{x['reason']}]"
                                         for x in ev["excluded_after_cutoff"]) or "none"))
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case_id")
    ap.add_argument("--json", action="store_true", help="print the raw evidence as JSON")
    ap.add_argument("--check-sample", action="store_true",
                    help="after computing, compare with dataset/sample_output.csv")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args(argv)

    ev = build_case_evidence(args.case_id, args.data_dir)
    print(json.dumps(ev, indent=2, default=str) if args.json else render(ev))

    if args.check_sample:
        plan = load_sample_plan(args.case_id, args.data_dir)
        if plan is None:
            print(f"\nNo worked sample for {args.case_id}.")
            return 0
        checks = compare(ev, plan)
        bad = [c for c in checks if not c["ok"]]
        print(f"\nSAMPLE CHECK: {len(checks) - len(bad)}/{len(checks)} match")
        for c in bad:
            print(f"  MISMATCH {c['check']}: ours={c['ours']} sample={c['sample']}")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
