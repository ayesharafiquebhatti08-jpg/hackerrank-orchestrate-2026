"""Planning engine: evidence -> interpretation -> candidates -> allocation -> plan.

    plan = plan_case(case_id, request_file="sample")

The returned plan holds the fields the output contract needs that the
planner can decide on its own (allocations, unallocated budget, decision
metrics, evidence references), plus the test feasibility estimate, the
interpretation, the candidate table, the decision trace and invariant
checks. Creative recommendations, comparison write-ups and the rationale are
left for the next phase (they need media inspection and wording).
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "planner"

from tools.evidence import gather_case_evidence  # noqa: E402
from tools.status import CONFIRMED, PROJECTED  # noqa: E402

from .allocator import _clean, allocate_flexible, allocate_single_block  # noqa: E402
from .candidates import Candidate, build_candidates  # noqa: E402
from .interpretation import Interpreter, RequestInterpretation  # noqa: E402
from .rule_interpreter import RuleBasedInterpreter  # noqa: E402
from .test_budget import assess_test  # noqa: E402
from .trace import DecisionTrace  # noqa: E402


def plan_case(case_id: str, request_file: str | None = None, interpreter: Interpreter | None = None,
              evidence: dict | None = None, clearance=None) -> dict:
    """``clearance`` (optional) is an object with ``apply(evidence, interp) -> list[dict]`` that
    fills ``satisfied`` on each creative condition (see agent/clearance.py). Without it every
    mandatory condition stays unverified and the affected options are not funded."""
    evidence = evidence or gather_case_evidence(case_id, request_file)
    req = evidence["request"]
    budget = float(req["budget_usd"] or 0)
    trace = DecisionTrace(case_id)
    trace.step("request", f"{req['objective']} with ${budget:g}; {req['secondary_metric']} {req['secondary_operator']} "
               f"{req['secondary_limit_pct']}%; evidence cutoff {req['as_of']}", as_of=req["as_of"], budget=budget)

    interp: RequestInterpretation = (interpreter or RuleBasedInterpreter()).interpret(evidence)
    trace.step("interpret", f"booking_mode={interp.booking_mode}, blocks={len(interp.blocks)}, "
               f"unit_values={len(interp.unit_values)}, shared_caps={len(interp.shared_caps)}, "
               f"min_outcomes={interp.min_confirmed_outcomes}, tests={len(interp.test_options)}, "
               f"creative_conditions={len(interp.creative_conditions)}", interpreter=interp.interpreter,
               unresolved=list(interp.unresolved))

    if interp.creative_conditions:
        verdicts = clearance.apply(evidence, interp) if clearance is not None else []
        for v in verdicts:
            trace.step("clearance", f"{v['ad_id']}: {v['cleared']} - {v['condition'][:90]}", **v)
        if clearance is None:
            trace.step("clearance", f"{len(interp.creative_conditions)} clearance condition(s) not verified "
                       "(no verifier); affected options cannot be funded")

    candidates = build_candidates(evidence, interp)
    for c in candidates:
        trace.step("candidate", f"{c.ad_id}@{c.scope_id}: {c.status} - {c.reason}", ad=c.ad_id, scope=c.scope_id,
                   status=c.status, score=c.score)

    if budget <= 0:
        allocations = []
        trace.step("no_budget", "budget is $0; nothing to allocate")
    elif interp.booking_mode == "single_block":
        allocations = allocate_single_block(candidates, budget, interp, req["objective"], trace)
    else:
        allocations = allocate_flexible(candidates, budget, interp, trace)

    rollout = round(sum(a["allocation_usd"] for a in allocations), 2)
    unallocated = _clean(budget - rollout)
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}

    tests = [assess_test(o, budget, rollout) for o in interp.test_options]
    for t in tests:
        trace.step("test_budget", f"test '{t['option']}': cost {t['estimated_cost_usd']} vs available "
                   f"{t['available_for_test_usd']} -> fits_budget={t['fits_budget']}"
                   + (f", fits_deadline={t.get('fits_deadline')}" if "fits_deadline" in t else ""), **t)

    plan = {
        "case_id": case_id,
        "allocations": allocations,
        "unallocated_budget_usd": unallocated,
        "decision_metrics": decision_metrics(candidates, req, interp),
        "evidence_refs": evidence_refs(evidence, candidates, funded, interp),
        "test_feasibility": tests,
        "analyzed_comparison_ids": [c["comparison_id"] for c in evidence["comparisons"]],
        "interpretation": interp.to_dict(),
        "candidates": [c.summary() for c in candidates],
    }
    plan["checks"] = check_plan(plan, evidence, candidates, interp)
    for v in plan["checks"]:
        trace.step("violation", v)
    trace.step("result", f"funded ${rollout:g} in {len(allocations)} placement(s); ${unallocated} unallocated",
               rollout=rollout, unallocated=unallocated)
    plan["trace"] = trace.to_dict()
    return plan


# ------------------------------------------------------------------ outputs

def _limit_value(x):
    return int(x) if x is not None and float(x).is_integer() else x


def decision_metrics(candidates: list[Candidate], req: dict, interp: RequestInterpretation) -> list[dict]:
    """One record per (ad, eligible scope) -- the options the decision chose between."""
    rows = []
    for c in candidates:
        if c.status == "scope_ineligible":
            continue
        primary = dict(c.primary)
        if req["objective"] == "net_value":
            observed = None if c.margin_usd is None or c.outcomes is None else round(c.outcomes * c.margin_usd - c.spend_usd, 2)
            primary = {"name": "net_value", "value": observed, "unit": "USD",
                       "status": c.primary["status"] if observed is None else
                       (CONFIRMED if c.primary["status"] in (CONFIRMED, "unavailable") else c.primary["status"])}
            if observed is None:
                primary["status"] = "unavailable" if c.primary["status"] == CONFIRMED else c.primary["status"]
        sec = c.secondary
        row = {
            "ad_variant_id": c.ad_id,
            "scope": {"scope_id": c.scope_id},
            "spend_usd": c.spend_usd,
            "qualifying_outcomes": c.outcomes,
            "primary": primary,
            "secondary": {"name": sec["name"], "value": sec["value"], "unit": "percent", "status": sec["status"],
                          "operator": sec["operator"], "limit": _limit_value(sec["limit"]), "meets_limit": sec["meets_limit"]},
        }
        if c.block_price_usd is not None:
            row["projection"] = {"block_price_usd": c.block_price_usd, "projected_outcomes": c.projected_outcomes,
                                 "projected_net_usd": c.projected_net_usd, "rounding": interp.projection_rounding,
                                 "status": PROJECTED}
        rows.append(row)
    return rows


def evidence_refs(evidence, candidates, funded, interp) -> list[dict]:
    req = evidence["request"]
    refs = [{"source_id": req["case_id"], "detail": f"${req['budget_usd']:g} budget; {req['secondary_metric']} "
             f"{req['secondary_operator']} {req['secondary_limit_pct']:g}%; cutoff {req['as_of']}"}]
    seen = {req["case_id"]}

    def add(sid, detail):
        if sid and sid not in seen:
            seen.add(sid)
            refs.append({"source_id": sid, "detail": detail})

    by_key = {c.key: c for c in candidates}
    best_funded_score = {}
    for key in funded:
        c = by_key[key]
        best_funded_score[c.scope_id] = max(best_funded_score.get(c.scope_id, -1e18), c.score or -1e18)
    for key in sorted(funded):
        c = by_key[key]
        m = c.metric_record
        add(c.scope_id, f"eligible scope; cap {'none recorded' if c.scope_cap_usd is None else f'${c.scope_cap_usd:g}'}")
        if c.ad_limit_id:
            add(c.ad_limit_id, f"{c.ad_id} limit ${c.ad_limit_usd:g} in {c.scope_id}")
        for d in m["delivery_ids"]:
            add(d, f"{c.ad_id} in {c.scope_id}: ${c.spend_usd:g} spend")
        for rid in m["source_ids"]["outcome_reports"]:
            add(rid, f"{c.ad_id}@{c.scope_id}: {c.outcomes} qualifying outcomes")
        for rid in m["source_ids"]["secondary_reports"]:
            sec = c.secondary
            add(rid, f"{c.ad_id}@{c.scope_id}: {sec['name']} {sec['numerator']}/{sec['denominator']} = {sec['value']}%")
    # Better-scoring options that were rejected explain *why* the funded one won.
    for c in candidates:
        if c.key in funded or c.status in ("scope_ineligible", "fundable") or c.score is None:
            continue
        if c.score > best_funded_score.get(c.scope_id, -1e18) or c.scope_id not in best_funded_score:
            if c.status in ("creative_not_cleared", "creative_unverified"):
                src = next((ck["source"].split(":", 1)[1] for ck in c.creative_checks
                            if ck["satisfied"] is not True and (ck["source"] or "").startswith("ad_limit:")), c.ad_id)
                add(src, f"{c.ad_id}@{c.scope_id} not funded: {c.reason}")
            elif c.status.startswith("secondary") or c.status in ("ad_limit_zero", "below_min_outcomes", "not_economic"):
                rid = (c.metric_record["source_ids"]["secondary_reports"] or [c.ad_limit_id])[0]
                add(rid or c.ad_id, f"{c.ad_id}@{c.scope_id} not funded: {c.reason}")
    for src_list in interp.provenance.values():
        for s in src_list:
            if s.origin.startswith("ad_limit:"):
                add(s.origin.split(":", 1)[1], f"signed term used: {(s.text or '')[:120]}")
    for cap in interp.shared_caps:
        add(f"{req['case_id']}:shared_cap", f"shared cap ${cap.amount_usd:g} over {', '.join(cap.ad_ids)} (effective {cap.effective_on})")
    for comp in evidence["comparisons"]:
        add(comp["comparison_id"], "completed comparison visible at cutoff")
    return refs


# --------------------------------------------------------------- invariants

def check_plan(plan: dict, evidence: dict, candidates: list[Candidate], interp: RequestInterpretation) -> list[str]:
    """Hard rules every plan must satisfy. Returns human-readable violations."""
    v = []
    req = evidence["request"]
    budget = float(req["budget_usd"] or 0)
    allocs = plan["allocations"]
    total = round(sum(a["allocation_usd"] for a in allocs), 2)
    if abs(total + float(plan["unallocated_budget_usd"]) - budget) > 0.011:
        v.append(f"budget does not reconcile: {total} + {plan['unallocated_budget_usd']} != {budget}")
    if total - budget > 0.005:
        v.append(f"over budget: {total} > {budget}")
    by_key = {c.key: c for c in candidates}
    scope_spend, shared_spend = {}, {}
    for a in allocs:
        key = (a["ad_variant_id"], a["scope"]["scope_id"])
        c = by_key.get(key)
        amt = a["allocation_usd"]
        if c is None:
            v.append(f"{key} funded without evidence")
            continue
        if amt <= 0:
            v.append(f"{key} non-positive allocation")
        if c.status != "fundable":
            v.append(f"{key} funded but status {c.status}")
        if c.secondary["status"] != CONFIRMED or c.secondary["meets_limit"] is not True:
            v.append(f"{key} funded without a confirmed passing secondary metric")
        if any(ck["satisfied"] is not True for ck in c.creative_checks):
            v.append(f"{key} funded with an unverified or failed creative clearance condition")
        if c.ad_limit_usd is not None and amt - c.ad_limit_usd > 0.005:
            v.append(f"{key} exceeds ad limit {c.ad_limit_usd}")
        if c.capacity_usd is not None and amt - c.capacity_usd > 0.005:
            v.append(f"{key} exceeds unit capacity (${c.capacity_usd})")
        if interp.booking_mode == "single_block" and c.block_price_usd is not None and abs(amt - c.block_price_usd) > 0.005:
            v.append(f"{key} partially funds a block ({amt} of {c.block_price_usd})")
        scope_spend[c.scope_id] = scope_spend.get(c.scope_id, 0) + amt
        for i, cap in enumerate(interp.shared_caps):
            if c.ad_id in cap.ad_ids:
                shared_spend[i] = shared_spend.get(i, 0) + amt
    for sid, spent in scope_spend.items():
        cap = next(c.scope_cap_usd for c in candidates if c.scope_id == sid)
        if cap is not None and spent - cap > 0.005:
            v.append(f"scope {sid} over cap: {spent} > {cap}")
    for i, spent in shared_spend.items():
        if spent - interp.shared_caps[i].amount_usd > 0.005:
            v.append(f"shared cap {interp.shared_caps[i].ad_ids} exceeded: {spent}")
    if interp.booking_mode == "single_block" and len(allocs) > 1:
        v.append(f"{len(allocs)} blocks funded; at most one allowed")
    return v


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Plan one case and print the result.")
    ap.add_argument("case_id")
    ap.add_argument("--file", choices=["scored", "sample"])
    ap.add_argument("--full", action="store_true", help="include interpretation, candidates and trace")
    args = ap.parse_args()
    p = plan_case(args.case_id, args.file)
    if not args.full:
        p = {k: p[k] for k in ("case_id", "allocations", "unallocated_budget_usd", "test_feasibility", "checks")} | {
            "unresolved": p["interpretation"]["unresolved"],
            "trace": [s["message"] for s in p["trace"]["steps"] if s["kind"] not in ("candidate",)]}
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(p, indent=2, ensure_ascii=False, default=str))
