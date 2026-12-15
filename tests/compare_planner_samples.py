"""Compare planner allocations with the 37 worked sample plans.

For each sample case we report:
  exact      same set of (ad, scope, amount) and same unallocated budget
  same_set   same (ad, scope) pairs but different amounts
  mismatch   different placements
plus budget/constraint violations from the planner's own invariant checks,
test-feasibility agreement where the worked plan states one, and the
planner's first divergence reason for each mismatch.

Run:  python code/tests/compare_planner_samples.py [--json out.json]
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planner.engine import plan_case  # noqa: E402
from tools.db import dataset_dir  # noqa: E402


def norm_allocs(allocs):
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2)) for a in allocs)


def explain(plan, expected):
    """Point at the candidates involved in a disagreement."""
    cands = {(c["ad_id"], c["scope_id"]): c for c in plan["candidates"]}
    notes = []
    for ad, scope, amt in expected:
        c = cands.get((ad, scope))
        mine = next((a for a in plan["allocations"] if (a["ad_variant_id"], a["scope"]["scope_id"]) == (ad, scope)), None)
        if mine is None:
            notes.append(f"worked funds {ad}@{scope} ${amt}; planner status={c and c['status']} ({c and c['reason']})")
        elif round(float(mine["allocation_usd"]), 2) != amt:
            notes.append(f"{ad}@{scope}: planner ${mine['allocation_usd']} vs worked ${amt}")
    for a in plan["allocations"]:
        key = (a["ad_variant_id"], a["scope"]["scope_id"])
        if key not in {(x[0], x[1]) for x in expected}:
            notes.append(f"planner also funds {key[0]}@{key[1]} ${a['allocation_usd']} (worked does not)")
    return notes


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    with open(dataset_dir() / "sample_output.csv", encoding="utf-8", newline="") as f:
        worked = {r["case_id"]: r for r in csv.DictReader(f)}
    rows, tally = [], {"exact": 0, "same_set": 0, "mismatch": 0, "unallocated_match": 0,
                       "violations": 0, "test_checked": 0, "test_match": 0}
    for case_id, w in worked.items():
        plan = plan_case(case_id, "sample")
        exp = norm_allocs(json.loads(w["allocations_json"]))
        got = norm_allocs(plan["allocations"])
        exp_un, got_un = float(w["unallocated_budget_usd"]), float(plan["unallocated_budget_usd"])
        if got == exp and abs(exp_un - got_un) < 0.01:
            verdict = "exact"
        elif [x[:2] for x in got] == [x[:2] for x in exp]:
            verdict = "same_set"
        else:
            verdict = "mismatch"
        tally[verdict] += 1
        tally["unallocated_match"] += abs(exp_un - got_un) < 0.01
        tally["violations"] += len(plan["checks"])
        # Decision-metric rows: same (ad, scope) coverage and same values/statuses?
        exp_dm = {(d["ad_variant_id"], d["scope"]["scope_id"]): d for d in json.loads(w["decision_metrics_json"])}
        got_dm = {(d["ad_variant_id"], d["scope"]["scope_id"]): d for d in plan["decision_metrics"]}
        tally["dm_rows_expected"] = tally.get("dm_rows_expected", 0) + len(exp_dm)
        tally["dm_rows_present"] = tally.get("dm_rows_present", 0) + len(exp_dm.keys() & got_dm.keys())
        tally["dm_rows_extra"] = tally.get("dm_rows_extra", 0) + len(got_dm.keys() - exp_dm.keys())
        for k in exp_dm.keys() & got_dm.keys():
            same = all(exp_dm[k][s].get("value") == got_dm[k][s].get("value")
                       and exp_dm[k][s].get("status") == got_dm[k][s].get("status")
                       and exp_dm[k][s].get("meets_limit") == got_dm[k][s].get("meets_limit") for s in ("primary", "secondary"))
            tally["dm_values_match"] = tally.get("dm_values_match", 0) + same
        test_note = None
        for comp in json.loads(w["comparisons_json"]):
            if "fits_budget" in comp:
                tally["test_checked"] += 1
                mine = plan["test_feasibility"][0] if plan["test_feasibility"] else {}
                ok = (mine.get("estimated_cost_usd") == comp.get("estimated_cost_usd")
                      and mine.get("available_for_test_usd") == comp.get("available_for_test_usd")
                      and mine.get("fits_budget") == comp.get("fits_budget"))
                tally["test_match"] += ok
                test_note = f"test: planner {mine} vs worked cost={comp.get('estimated_cost_usd')} " \
                            f"avail={comp.get('available_for_test_usd')} fits={comp.get('fits_budget')}"
        rows.append({"case_id": case_id, "verdict": verdict, "expected": exp, "got": got,
                     "expected_unallocated": exp_un, "got_unallocated": got_un, "violations": plan["checks"],
                     "notes": [] if verdict == "exact" else explain(plan, exp), "test": test_note,
                     "unresolved": plan["interpretation"]["unresolved"]})
    print(json.dumps(tally, indent=2))
    for r in rows:
        if r["verdict"] != "exact" or r["violations"] or r["test"]:
            print(f"\n{r['case_id']}: {r['verdict']}  unallocated planner={r['got_unallocated']} worked={r['expected_unallocated']}")
            for n in r["notes"]:
                print("   -", n)
            if r["violations"]:
                print("   violations:", r["violations"])
            if r["test"]:
                print("   ", r["test"])
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
