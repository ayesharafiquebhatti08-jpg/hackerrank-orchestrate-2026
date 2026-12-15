"""Run the planner over every scored request and look for trouble.

Reports crashes, invariant violations (budget, caps, partial blocks,
unconfirmed secondary metrics), and distributions that deserve a human look
(fully unallocated plans, unresolved interpretation notes, funded options
with unverified creative conditions, scopes with no recorded cap).

Passing this script means "no rule we know of was broken" -- it does NOT
mean the plans are correct. Correctness is judged against worked samples
and, later, by the evaluator.

Run:  python code/tests/stress_planner.py [--traces DIR]
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planner.engine import plan_case  # noqa: E402
from tools.requests_tool import load_requests  # noqa: E402


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    trace_dir = Path(sys.argv[sys.argv.index("--traces") + 1]) if "--traces" in sys.argv else None
    if trace_dir:
        trace_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    c, crashes, violations, examples = Counter(), [], [], {}
    for req in load_requests("scored"):
        cid = req["case_id"]
        try:
            plan = plan_case(cid, "scored")
        except Exception:
            crashes.append((cid, traceback.format_exc(limit=3)))
            continue
        c["planned"] += 1
        it = plan["interpretation"]
        c[f"objective:{req['objective']}"] += 1
        c[f"mode:{it['booking_mode']}"] += 1
        if plan["checks"]:
            violations.append((cid, plan["checks"]))
        if not plan["allocations"]:
            c["fully_unallocated"] += 1
            examples.setdefault("fully_unallocated", []).append(cid)
        if it["unresolved"]:
            c["has_unresolved_notes"] += 1
        if it["creative_conditions"]:
            c["has_creative_conditions"] += 1
        if it["shared_caps"]:
            c["shared_caps"] += 1
        if it["unit_values"]:
            c["per_ad_unit_values"] += 1
        if it["min_confirmed_outcomes"] is not None:
            c["min_outcomes_rule"] += 1
        if it["test_options"]:
            c["test_assessed"] += 1
            fits = plan["test_feasibility"][0]["fits_budget"]
            c[f"test_fits_budget:{fits}"] += 1
            if "fits_deadline" in plan["test_feasibility"][0]:
                c[f"test_fits_deadline:{plan['test_feasibility'][0]['fits_deadline']}"] += 1
        if req["objective"] == "net_value" and not it["unit_values"] and it["default_unit_value_usd"] is None:
            c["net_value_without_any_value"] += 1
            examples.setdefault("net_value_without_any_value", []).append(cid)
        funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in plan["allocations"]}
        for cand in plan["candidates"]:
            if (cand["ad_id"], cand["scope_id"]) in funded:
                if cand["creative_conditions"]:
                    c["funded_with_unverified_creative_condition"] += 1
                if cand["scope_cap_usd"] is None:
                    c["funded_in_scope_without_cap"] += 1
            c[f"candidate:{cand['status']}"] += 1
        if trace_dir:
            (trace_dir / f"{cid}.json").write_text(json.dumps(plan, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(dict(sorted(c.items())), indent=2))
    print(f"\ncrashes: {len(crashes)}")
    for cid, tb in crashes[:5]:
        print(" ", cid, tb)
    print(f"cases with invariant violations: {len(violations)}")
    for cid, v in violations[:10]:
        print(" ", cid, v)
    for k, ids in examples.items():
        print(f"{k}: {len(ids)} e.g. {ids[:12]}")
    print(f"seconds: {time.time() - t0:.1f}")
    return 1 if crashes or violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
