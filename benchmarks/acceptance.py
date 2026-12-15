"""Judge a real benchmark run against the fixed acceptance criteria.

    python code/benchmarks/acceptance.py [--results runs/benchmark/benchmark_results.json]

Exit codes: 0 = accepted, 1 = rejected (a blocking criterion failed),
2 = no real results to judge. Writes runs/benchmark/acceptance.json, which the
end-to-end workflow reads. It contains only pass/fail facts and the allowed
model settings, never the ground-truth answers themselves.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_RESULTS = ROOT / "runs" / "benchmark" / "benchmark_results.json"


def _ratio(s: str) -> float:
    a, b = s.split("/")
    return int(a) / int(b) if int(b) else 0.0


def judge(res: dict, crit: dict) -> dict:
    checks, blocking_fail = [], False
    B = crit["blocking"]

    def add(name, ok, value, need, blocking=True, group="blocking"):
        nonlocal blocking_fail
        checks.append({"group": group, "name": name, "ok": bool(ok), "value": value, "need": need})
        if blocking and not ok:
            blocking_fail = True

    real = res.get("provider") == "ollama" and bool(res.get("model")) and bool(res.get("ollama_version"))
    add("real_model", real, {"provider": res.get("provider"), "model": res.get("model"), "version": res.get("ollama_version")},
        "ollama provider, model and server version present")
    c = res.get("clearance") or []
    if not c:
        add("clearance_results_present", False, 0, "at least one clearance result")
    else:
        s = res["summary"]["clearance"]
        add("clearance_wrong_yes", s["wrong_yes"] <= B["clearance_wrong_yes_max"]["value"], s["wrong_yes"],
            f"<= {B['clearance_wrong_yes_max']['value']}")
        acc = _ratio(s["correct"])
        add("clearance_accuracy", acc >= B["clearance_accuracy_min"]["value"], round(acc, 3), f">= {B['clearance_accuracy_min']['value']}")
        jr = s["json_ok"] / s["calls"]
        add("clearance_json_ok", jr >= B["clearance_json_ok_min"]["value"], round(jr, 3), f">= {B['clearance_json_ok_min']['value']}")
        det = res["summary"]["determinism_identical"].get("clearance", "0/0")
        dr = _ratio(det) if det != "0/0" else 1.0
        add("clearance_determinism", dr >= B["clearance_determinism_min"]["value"], det, f">= {B['clearance_determinism_min']['value']}")
        secs = sorted(r["seconds"] for r in c)
        p90 = secs[min(len(secs) - 1, int(0.9 * len(secs)))]
        add("clearance_p90_seconds", p90 <= B["clearance_p90_seconds_max"]["value"], p90, f"<= {B['clearance_p90_seconds_max']['value']}")
    allrows = (res.get("describe") or []) + c + (res.get("interpretation") or [])
    if allrows:
        jr = sum(r["json_ok"] for r in allrows) / len(allrows)
        add("overall_json_ok", jr >= B["overall_json_ok_min"]["value"], round(jr, 3), f">= {B['overall_json_ok_min']['value']}")

    caps = {}
    C = crit["capability"]
    d = res.get("describe") or []
    if d:
        s = res["summary"]["describe"]
        hits = [v for r in d for v in (r.get("frame_hits") or {}).values()]
        cond = {"facts_found": (_ratio(s["facts_found"]), C["creative_analysis"]["facts_found_min"], ">="),
                "hallucinations": (s["hallucinations"], C["creative_analysis"]["hallucinations_max"], "<="),
                "frame_timestamp_hits": (sum(hits) / len(hits) if hits else 0.0, C["creative_analysis"]["frame_timestamp_hits_min"], ">="),
                "json_ok": (s["json_ok"] / s["calls"], C["creative_analysis"]["json_ok_min"], ">=")}
        ok_all = True
        for k, (v, need, op) in cond.items():
            ok = v >= need if op == ">=" else v <= need
            ok_all &= ok
            add(f"creative_analysis.{k}", ok, round(v, 3), f"{op} {need}", blocking=False, group="capability")
        caps["creative_analysis"] = ok_all
    else:
        caps["creative_analysis"] = False
    i = res.get("interpretation") or []
    if i:
        s = res["summary"]["interpretation"]
        fr, jr = _ratio(s["fields_correct"]), s["json_ok"] / s["calls"]
        ok1 = fr >= C["interpretation"]["fields_correct_min"]
        ok2 = jr >= C["interpretation"]["json_ok_min"]
        add("interpretation.fields_correct", ok1, round(fr, 3), f">= {C['interpretation']['fields_correct_min']}", False, "capability")
        add("interpretation.json_ok", ok2, round(jr, 3), f">= {C['interpretation']['json_ok_min']}", False, "capability")
        caps["interpretation"] = ok1 and ok2
    else:
        caps["interpretation"] = False

    return {"accepted": not blocking_fail, "model": res.get("model"), "checks": checks, "capabilities": caps,
            "allowed_settings": {"verify_clearance": not blocking_fail,
                                 "interpret_with_model": caps["interpretation"],
                                 "recommend": "when_useful" if caps["creative_analysis"] else "comparisons_tests"},
            "informational": {"max_size_vram_gb": res["summary"].get("max_size_vram_gb"),
                              "max_model_size_gb": res["summary"].get("max_model_size_gb"),
                              "min_free_ram_gb": res["summary"].get("min_free_ram_gb"),
                              "median_gen_tok_s": res["summary"]["clearance"].get("median_gen_tok_s") if c else None}}


def render(v: dict) -> str:
    lines = [f"Benchmark acceptance: {'ACCEPTED' if v['accepted'] else 'REJECTED'} (model {v['model']})", ""]
    for ck in v["checks"]:
        lines.append(f"  [{'ok' if ck['ok'] else 'XX'}] {ck['group']:10s} {ck['name']:34s} value {ck['value']}  need {ck['need']}")
    lines += ["", f"Allowed settings: {v['allowed_settings']}", f"Informational: {v['informational']}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(DEFAULT_RESULTS))
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    p = Path(args.results)
    if not p.exists():
        print(f"no benchmark results at {p}: run code/benchmarks/run_benchmark.py with the real model first")
        return 2
    res = json.loads(p.read_text(encoding="utf-8"))
    crit = json.loads((HERE / "acceptance_criteria.json").read_text(encoding="utf-8"))
    v = judge(res, crit)
    v["results_file"] = str(p)
    (p.parent / "acceptance.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
    print(render(v))
    return 0 if v["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
