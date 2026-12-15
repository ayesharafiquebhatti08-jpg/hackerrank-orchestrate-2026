"""Compare our computed metrics with the worked sample plans (sample_output.csv).

This is a development check, not part of the agent. For every metric row the
worked samples report, we look up our own (ad, scope) record and compare the
primary/secondary value and status. Disagreements are printed so we can see
which retrieval rules still need work.

Run:  python code/tests/check_against_samples.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.db import dataset_dir  # noqa: E402
from tools.evidence import gather_case_evidence  # noqa: E402


def close(a, b, tol=0.01):
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= tol


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    with open(dataset_dir() / "sample_output.csv", encoding="utf-8", newline="") as f:
        worked = list(csv.DictReader(f))
    tally, problems = Counter(), []
    for row in worked:
        case_id = row["case_id"]
        bundle = gather_case_evidence(case_id, "sample")
        ours = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in bundle["metrics"]}
        for exp in json.loads(row["decision_metrics_json"]):
            key = (exp["ad_variant_id"], exp["scope"]["scope_id"])
            got = ours.get(key)
            if got is None:
                tally["missing_record"] += 1
                problems.append(f"{case_id} {key}: no record retrieved")
                continue
            for side in ("primary", "secondary"):
                e, g = exp[side], got[side]
                if e["name"] != g["name"]:
                    # net_value cases with per-ad values from question text are expected to differ
                    tally[f"{side}_name_diff"] += 1
                    problems.append(f"{case_id} {key} {side}: name {g['name']} vs worked {e['name']}")
                    continue
                ok_val = close(e.get("value"), g.get("value"))
                ok_status = e.get("status") == g.get("status")
                tally[f"{side}_value_{'ok' if ok_val else 'diff'}"] += 1
                tally[f"{side}_status_{'ok' if ok_status else 'diff'}"] += 1
                if not (ok_val and ok_status):
                    problems.append(f"{case_id} {key} {side}: ours {g.get('value')} ({g.get('status')}) "
                                    f"vs worked {e.get('value')} ({e.get('status')})")
    print(json.dumps(dict(sorted(tally.items())), indent=2))
    print(f"\n{len(problems)} disagreements")
    for p in problems[:60]:
        print(" -", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
