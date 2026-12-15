"""Evaluator: audits every output row against the raw dataset and the agent trace.

    python code/evaluation/main.py --requests sample --output runs/sample.csv \
        --traces code/evaluation/traces/sample_run --report runs/sample_evaluation.md

The evaluator deliberately does NOT reuse the planner's metric code. It
re-derives what it needs with its own SQL over the read-only dataset, so a
bug in the agent cannot hide itself. Checks per case:

  structure    header, one row per request, JSON arrays of objects, required keys
  evidence     every cited source id exists, belongs to this case/campaign, was
               published by as_of
  cutoff       no confirmed metric relies on a report published after as_of
  calculation  spend, outcomes and secondary rates recomputed independently
  eligibility  funded scopes belong to the case, are eligible and open
  budget       allocations + unallocated = budget; scope caps; ad limits in effect
  secondary    every funded option has a confirmed value meeting the limit
  clearance    funded options with clearance conditions were verified by a real
               (non-mock) model; unverified conditions never funded
  comparisons  analyzed ids exist, were visible, use this case's deliveries and the
               recorded arms; proposed tests carry cost fields consistent with the
               rollout when the request prices a test
  citations    each funded option's delivery and report ids are cited; creative
               recommendation sources are cited and real
  sample       (sample file only) allocations equal the worked plan
  interpretation  rule reader vs model reader: every disagreement, and every constraint
               only the model found, is flagged REVIEW with both values (neither side is
               assumed correct)

Verdicts: PASS (no issues), REVIEW (only soft issues, e.g. template-based
wording or unverified clearance left unfunded), FAIL (any hard issue).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from tools.db import dataset_dir, query  # noqa: E402  (read-only connection helper only)

HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
REQUIRED = {
    "allocations_json": ["ad_variant_id", "scope", "allocation_usd"],
    "decision_metrics_json": ["ad_variant_id", "scope", "primary", "secondary"],
    "creative_recommendations_json": ["ad_variant_id", "element", "proposed_change"],
    "comparisons_json": ["status", "comparison_id", "arms", "varied", "held_fixed"],
    "evidence_refs_json": ["source_id", "detail"],
}
EPS = 0.011


def _d(s):
    return date.fromisoformat(s) if s else None


def _vis(published, as_of):
    return published is not None and published <= as_of


# ------------------------------------------------------------- raw indexes

class Dataset:
    def __init__(self):
        q = query
        self.scopes = {r["scope_id"]: r for r in q("case_scopes", "SELECT * FROM case_scopes")}
        self.ads = {r["ad_id"]: r for r in q("ads", "SELECT * FROM ads")}
        self.deliveries = {r["delivery_id"]: r for r in q("delivery_report", "SELECT * FROM delivery_report")}
        self.outcomes = {r["report_id"]: r for r in q("outcome_reports", "SELECT * FROM outcome_reports")}
        self.secondary = {r["report_id"]: r for r in q("secondary_reports", "SELECT * FROM secondary_reports")}
        self.limits = {r["limit_id"]: r for r in q("ad_limits", "SELECT * FROM ad_limits")}
        self.segments = {r["segment_report_id"]: r for r in q("video_segment_metrics", "SELECT * FROM video_segment_metrics")}
        self.ab = {}
        for r in q("ab_tests", "SELECT * FROM ab_tests"):
            self.ab.setdefault(r["comparison_id"], []).append(r)
        self.out_by_delivery, self.sec_by_delivery = {}, {}
        for r in self.outcomes.values():
            self.out_by_delivery.setdefault(r["delivery_id"], []).append(r)
        for r in self.secondary.values():
            self.sec_by_delivery.setdefault(r["delivery_id"], []).append(r)

    @staticmethod
    def _latest(rows, as_of):
        vis = [r for r in rows if _vis(r["reported_on"], as_of)]
        return max(vis, key=lambda r: (r["reported_on"], int(r["report_id"].rsplit("_", 1)[1]))) if vis else None

    def recompute(self, ad, scope, req):
        """Independent metric derivation for one (ad, scope)."""
        as_of = req["as_of"]
        dels = [d for d in self.deliveries.values() if d["ad_id"] == ad and d["scope_id"] == scope
                and _vis(d["delivery_date"], as_of)]
        spend = round(sum(d["spend_usd"] for d in dels), 2)
        outs, o_status, num, den, s_status, rids = 0, "confirmed", 0, 0, "confirmed", set()
        for d in dels:
            o = self._latest([r for r in self.out_by_delivery.get(d["delivery_id"], []) if r["event"] == req["success_event"]], as_of)
            if o is None:
                o_status = "unavailable" if o_status == "confirmed" else o_status
            elif o["count"] is None:
                o_status = "pending"
                rids.add(o["report_id"])
            else:
                outs += o["count"]
                rids.add(o["report_id"])
            s = self._latest([r for r in self.sec_by_delivery.get(d["delivery_id"], []) if r["metric"] == req["secondary_metric"]], as_of)
            if s is None:
                s_status = "unavailable" if s_status == "confirmed" else s_status
            elif s["numerator"] is None:
                s_status = "pending"
                rids.add(s["report_id"])
            else:
                rids.add(s["report_id"])
                if _d(s["reported_on"]) < _d(d["delivery_date"]) + timedelta(days=s["window_days"] or 0) and s_status == "confirmed":
                    s_status = "partial_window"
                num += s["numerator"]
                den += s["denominator"]
        if not dels:
            o_status = s_status = "unavailable"
        rate = round(num / den * 100, 2) if den and s_status in ("confirmed", "partial_window") else None
        if rate is None and s_status == "confirmed":
            s_status = "unavailable"
        return {"deliveries": [d["delivery_id"] for d in dels], "spend": spend,
                "outcomes": outs if o_status == "confirmed" else None, "outcome_status": o_status,
                "rate": rate, "secondary_status": s_status, "report_ids": rids}

    def current_limit(self, ad, scope, as_of):
        rows = [r for r in self.limits.values() if r["ad_id"] == ad and r["scope_id"] == scope
                and _vis(r["reported_on"], as_of) and _vis(r["effective_on"], as_of)]
        return max(rows, key=lambda r: (r["effective_on"], r["reported_on"])) if rows else None

    def kind(self, sid):
        for name, idx in (("scope", self.scopes), ("ad", self.ads), ("delivery", self.deliveries),
                          ("outcome", self.outcomes), ("secondary", self.secondary), ("limit", self.limits),
                          ("segment", self.segments), ("comparison", self.ab)):
            if sid in idx:
                return name
        return None


def _meets(v, op, lim):
    return v <= lim + 1e-9 if op == "<=" else v >= lim - 1e-9


# ------------------------------------------------------------------ checks

class CaseReport:
    def __init__(self, case_id):
        self.case_id, self.hard, self.soft, self.passed = case_id, [], [], Counter()

    def fail(self, area, msg):
        self.hard.append(f"[{area}] {msg}")

    def warn(self, area, msg):
        self.soft.append(f"[{area}] {msg}")

    def ok(self, area):
        self.passed[area] += 1

    @property
    def verdict(self):
        return "FAIL" if self.hard else "REVIEW" if self.soft else "PASS"

    # The three review stages from the problem statement, and the check areas behind each.
    STAGES = {"Evidence": ("structure", "evidence", "cutoff", "trace"),
              "Reasoning": ("calculation", "comparisons", "clearance", "interpretation", "reasoning", "citations"),
              "Decision": ("budget", "eligibility", "secondary", "decision", "integrity", "sample")}

    def steps(self) -> str:
        """One line per stage: which areas were checked and how each came out."""
        out = []
        for stage, areas in self.STAGES.items():
            parts = []
            for a in areas:
                h = sum(i.startswith(f"[{a}]") for i in self.hard)
                s = sum(i.startswith(f"[{a}]") for i in self.soft)
                if h:
                    parts.append(f"{a} FAIL")
                elif s:
                    parts.append(f"{a} review")
                elif self.passed.get(a):
                    parts.append(f"{a} ok")
            out.append(f"{stage}: {', '.join(parts) or 'n/a'}")
        return "; ".join(out)


def evaluate_case(row: dict, req: dict, ds: Dataset, trace: dict | None, worked: dict | None) -> CaseReport:
    cid, as_of = req["case_id"], req["as_of"]
    rep = CaseReport(cid)
    parsed = {}
    # structure ----------------------------------------------------------
    for col, keys in REQUIRED.items():
        raw = row.get(col, "")
        if "\n" in raw:
            rep.fail("structure", f"{col} is not single-line JSON")
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            rep.fail("structure", f"{col} is not valid JSON")
            parsed[col] = []
            continue
        if not isinstance(val, list) or not all(isinstance(x, dict) for x in val):
            rep.fail("structure", f"{col} is not an array of objects")
            val = [x for x in val if isinstance(x, dict)] if isinstance(val, list) else []
        for x in val:
            missing = [k for k in keys if k not in x]
            if missing:
                rep.fail("structure", f"{col} entry missing {missing}")
        parsed[col] = val
    try:
        unalloc = float(row["unallocated_budget_usd"])
    except (TypeError, ValueError):
        rep.fail("structure", "unallocated_budget_usd is not a number")
        unalloc = math.nan
    if not (row.get("rationale") or "").strip():
        rep.fail("structure", "rationale is empty")
    rep.ok("structure")

    allocs, dms = parsed["allocations_json"], parsed["decision_metrics_json"]
    refs = parsed["evidence_refs_json"]
    cited = {r.get("source_id") for r in refs}
    case_scopes = {s for s, r in ds.scopes.items() if r["case_id"] == cid}
    campaign = req["campaign_id"]

    # evidence + cutoff ----------------------------------------------------
    for r in refs:
        sid = r.get("source_id")
        if sid == cid or (isinstance(sid, str) and sid.startswith(cid + ":")) or sid == f"campaign_brief:{campaign}":
            continue
        k = ds.kind(sid)
        if k is None:
            rep.fail("evidence", f"cited source {sid} does not exist in the dataset")
            continue
        if k == "scope" and sid not in case_scopes:
            rep.fail("evidence", f"cited scope {sid} belongs to another case")
        if k == "ad" and ds.ads[sid]["campaign_id"] != campaign:
            rep.fail("evidence", f"cited ad {sid} belongs to another campaign")
        pub = {"delivery": lambda: ds.deliveries[sid]["delivery_date"], "outcome": lambda: ds.outcomes[sid]["reported_on"],
               "secondary": lambda: ds.secondary[sid]["reported_on"], "limit": lambda: ds.limits[sid]["reported_on"],
               "segment": lambda: ds.segments[sid]["reported_on"],
               "comparison": lambda: max(a["reported_on"] for a in ds.ab[sid])}.get(k)
        if pub and not _vis(pub(), as_of):
            rep.fail("cutoff", f"cited {sid} was published {pub()} after the {as_of} cutoff")
        if k in ("delivery", "outcome", "secondary", "segment"):
            did = sid if k == "delivery" else (ds.outcomes.get(sid) or ds.secondary.get(sid) or ds.segments.get(sid))["delivery_id"]
            d = ds.deliveries.get(did)
            if d and d["scope_id"] not in case_scopes and ds.ads.get(d["ad_id"], {}).get("campaign_id") != campaign:
                rep.fail("evidence", f"cited {sid} comes from a delivery outside this case")
    rep.ok("evidence")

    # calculation + secondary ---------------------------------------------
    dm_by_key = {}
    for m in dms:
        key = (m.get("ad_variant_id"), (m.get("scope") or {}).get("scope_id"))
        dm_by_key[key] = m
        ind = ds.recompute(*key, req)
        sec = m.get("secondary") or {}
        if sec.get("status") != ind["secondary_status"]:
            rep.fail("calculation", f"{key} secondary status {sec.get('status')} but records give {ind['secondary_status']}")
        elif ind["rate"] is not None and (sec.get("value") is None or abs(sec["value"] - ind["rate"]) > EPS):
            rep.fail("calculation", f"{key} secondary value {sec.get('value')} but records give {ind['rate']}")
        if sec.get("status") == "confirmed" and sec.get("value") is not None:
            exp = _meets(sec["value"], req["secondary_operator"], req["secondary_limit_pct"])
            if sec.get("meets_limit") is not exp:
                rep.fail("calculation", f"{key} meets_limit {sec.get('meets_limit')} but {sec['value']} vs {req['secondary_operator']} {req['secondary_limit_pct']}")
        elif sec.get("meets_limit") is not None:
            rep.fail("calculation", f"{key} meets_limit should be null when the secondary is {sec.get('status')}")
        if "spend_usd" in m and abs((m["spend_usd"] or 0) - ind["spend"]) > EPS:
            rep.fail("calculation", f"{key} spend {m['spend_usd']} but deliveries by cutoff sum to {ind['spend']}")
        if "qualifying_outcomes" in m and ind["outcome_status"] == "confirmed" and m["qualifying_outcomes"] != ind["outcomes"]:
            rep.fail("calculation", f"{key} outcomes {m['qualifying_outcomes']} but latest visible reports give {ind['outcomes']}")
        prim = m.get("primary") or {}
        if prim.get("name") == "cost_per_outcome" and ind["outcomes"]:
            if prim.get("value") is None or abs(prim["value"] - round(ind["spend"] / ind["outcomes"], 2)) > EPS:
                rep.fail("calculation", f"{key} cost per outcome {prim.get('value')} but records give {round(ind['spend'] / ind['outcomes'], 2)}")
        if prim.get("status") == "confirmed" and ind["outcome_status"] in ("pending", "unavailable") and prim.get("name") != "net_value":
            rep.fail("cutoff", f"{key} primary marked confirmed but outcomes are {ind['outcome_status']} at cutoff")
    rep.ok("calculation")

    # eligibility, budget, limits, secondary gate, citations -------------------
    budget = float(req["budget_usd"] or 0)
    total = round(sum(float(a.get("allocation_usd") or 0) for a in allocs), 2)
    if abs(total + unalloc - budget) > EPS:
        rep.fail("budget", f"allocations {total} + unallocated {unalloc} != budget {budget}")
    if total - budget > EPS:
        rep.fail("budget", f"over budget: {total} > {budget}")
    per_scope = Counter()
    for a in allocs:
        ad, sid, amt = a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])
        sc = ds.scopes.get(sid)
        if sc is None or sc["case_id"] != cid:
            rep.fail("eligibility", f"{ad}@{sid}: scope not part of this case")
            continue
        if not sc["eligible"]:
            rep.fail("eligibility", f"{ad}@{sid}: scope not eligible")
        if ds.ads.get(ad, {}).get("campaign_id") != campaign:
            rep.fail("eligibility", f"{ad} is not an ad of {campaign}")
        if amt <= 0:
            rep.fail("budget", f"{ad}@{sid}: non-positive allocation")
        per_scope[sid] += amt
        lim = ds.current_limit(ad, sid, as_of)
        if lim and lim["max_spend_usd"] is not None and amt - lim["max_spend_usd"] > EPS:
            rep.fail("budget", f"{ad}@{sid}: ${amt} exceeds ad limit {lim['limit_id']} (${lim['max_spend_usd']})")
        ind = ds.recompute(ad, sid, req)
        if ind["secondary_status"] != "confirmed" or ind["rate"] is None or not _meets(ind["rate"], req["secondary_operator"], req["secondary_limit_pct"]):
            rep.fail("secondary", f"{ad}@{sid} funded but its secondary is {ind['secondary_status']} {ind['rate']}")
        if ind["outcome_status"] != "confirmed" or not ind["outcomes"]:
            rep.fail("decision", f"{ad}@{sid} funded without confirmed qualifying outcomes")
        if (ad, sid) not in dm_by_key:
            rep.fail("structure", f"{ad}@{sid} funded but has no decision_metrics entry")
        missing = [x for x in ind["deliveries"] + sorted(ind["report_ids"]) if x not in cited]
        if missing:
            rep.fail("citations", f"{ad}@{sid}: supporting records not cited: {missing[:4]}")
    for sid, spent in per_scope.items():
        cap = ds.scopes[sid]["max_spend_usd"]
        if cap is not None and spent - cap > EPS:
            rep.fail("budget", f"scope {sid} gets ${spent} over its ${cap} cap")
    rep.ok("budget")

    # clearance -------------------------------------------------------------
    if trace is None:
        rep.warn("trace", "no agent trace found for this case")
    else:
        funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocs}
        for c in trace.get("candidates", []):
            checks = c.get("creative_checks") or []
            if (c["ad_id"], c["scope_id"]) in funded:
                for ck in checks:
                    if ck["satisfied"] is not True:
                        rep.fail("clearance", f"{c['ad_id']}@{c['scope_id']} funded with clearance '{ck['text'][:60]}' = {ck['satisfied']}")
                    elif not ck.get("verified_by") or ck["verified_by"].startswith("mock"):
                        rep.fail("clearance", f"{c['ad_id']}@{c['scope_id']} clearance verified by {ck.get('verified_by')}, not a real model")
            elif c["status"] == "creative_unverified":
                rep.warn("clearance", f"{c['ad_id']}@{c['scope_id']} left unfunded: clearance not verified")
        # Rule reader vs model reader: neither is assumed correct. Every difference is surfaced
        # for review with both values, whichever side the planner used.
        for note in (trace.get("interpretation") or {}).get("unresolved", []):
            if note.startswith("llm disagrees"):
                rep.warn("interpretation", f"rule and model disagree: {note}")
            elif note.startswith("llm filled"):
                rep.warn("interpretation", f"model supplied a constraint the rules missed: {note}")
        if trace.get("model", {}).get("is_mock"):
            rep.fail("integrity", "row produced with a mock model client")
        if trace.get("invariant_violations"):
            rep.fail("decision", f"planner invariant violations: {trace['invariant_violations']}")
        rb = (trace.get("recommendation") or {}).get("basis")
        if rb == "rule" and (parsed["creative_recommendations_json"] or any(c.get("status") == "proposed" for c in parsed["comparisons_json"])):
            rep.warn("reasoning", "creative/test wording is rule-based (no model suggestion)")
    rep.ok("clearance")

    # comparisons -----------------------------------------------------------
    for comp in parsed["comparisons_json"]:
        if comp.get("status") == "analyzed":
            arms = ds.ab.get(comp.get("comparison_id"))
            if not arms:
                rep.fail("comparisons", f"analyzed comparison {comp.get('comparison_id')} does not exist")
                continue
            if any(not _vis(a["reported_on"], as_of) for a in arms):
                rep.fail("cutoff", f"{comp['comparison_id']} was not reported by {as_of}")
            if sorted({a["arm_id"] for a in arms}) != sorted(comp.get("arms") or []):
                rep.fail("comparisons", f"{comp['comparison_id']} arms {comp.get('arms')} differ from recorded arms")
            if not any(ds.deliveries[a["delivery_id"]]["scope_id"] in case_scopes for a in arms if a["delivery_id"] in ds.deliveries):
                rep.fail("comparisons", f"{comp['comparison_id']} uses no delivery from this case")
            if not comp.get("finding"):
                rep.fail("comparisons", f"{comp['comparison_id']} has no finding")
            if comp["comparison_id"] not in cited:
                rep.fail("citations", f"{comp['comparison_id']} analyzed but not cited")
        elif comp.get("status") == "proposed":
            if comp.get("comparison_id") is not None:
                rep.fail("comparisons", "proposed test must have a null comparison_id")
            if not comp.get("decision_rule"):
                rep.fail("comparisons", "proposed test has no decision_rule")
            if "estimated_cost_usd" in comp:
                if comp.get("available_for_test_usd") is None or abs(comp["available_for_test_usd"] - unalloc) > EPS:
                    rep.fail("comparisons", f"available_for_test_usd {comp.get('available_for_test_usd')} != unallocated {unalloc}")
                elif comp.get("fits_budget") is not (comp["estimated_cost_usd"] <= comp["available_for_test_usd"] + 1e-9):
                    rep.fail("comparisons", "fits_budget disagrees with cost vs available")
            if comp.get("design_basis") == "rule":
                rep.warn("reasoning", "proposed test design is a template (needs model or analyst wording)")
        else:
            rep.fail("structure", f"comparison status {comp.get('status')!r} is not analyzed/proposed")
    rep.ok("comparisons")

    for r in parsed["creative_recommendations_json"]:
        sid = r.get("source_id")
        if sid and ds.kind(sid) is None:
            rep.fail("citations", f"creative recommendation cites unknown source {sid}")
        elif sid and sid not in cited:
            rep.fail("citations", f"creative recommendation source {sid} not in evidence_refs")
        if r.get("ad_variant_id") and ds.ads.get(r["ad_variant_id"], {}).get("campaign_id") != campaign:
            rep.fail("evidence", f"creative recommendation for {r['ad_variant_id']} outside the campaign")

    # sample comparison -------------------------------------------------------
    if worked is not None:
        exp = sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in json.loads(worked["allocations_json"]))
        got = sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in allocs)
        if exp != got:
            rep.fail("sample", f"allocations differ from worked plan: expected {exp}, got {got}")
        else:
            rep.ok("sample")
    return rep


# ------------------------------------------------------------------- driver

def load_requests_csv(which):
    name = {"scored": "marketing_requests.csv", "sample": "sample_marketing_requests.csv"}[which]
    with open(dataset_dir() / name, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("budget_usd", "secondary_limit_pct"):
            r[k] = float(r[k]) if r[k] else None
    return rows


def evaluate(request_file: str, output_csv: Path, traces_dir: Path | None) -> dict:
    ds = Dataset()
    reqs = {r["case_id"]: r for r in load_requests_csv(request_file)}
    raw = Path(output_csv).read_bytes()
    file_issues = []
    if b"\r\n" in raw:
        file_issues.append("file uses CRLF line endings (LF required)")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {"file_issues": ["file is not UTF-8"], "cases": []}
    reader = csv.DictReader(text.splitlines(), )
    if reader.fieldnames != HEADER:
        file_issues.append(f"header {reader.fieldnames} != {HEADER}")
    rows = list(reader)
    ids = [r["case_id"] for r in rows]
    dup = [k for k, v in Counter(ids).items() if v > 1]
    if dup:
        file_issues.append(f"duplicate case_ids: {dup[:5]}")
    missing = sorted(set(reqs) - set(ids))
    extra = sorted(set(ids) - set(reqs))
    if missing:
        file_issues.append(f"{len(missing)} requests have no row, e.g. {missing[:5]}")
    if extra:
        file_issues.append(f"{len(extra)} rows are not in the request file, e.g. {extra[:5]}")
    worked = {}
    if request_file == "sample":
        with open(dataset_dir() / "sample_output.csv", encoding="utf-8", newline="") as f:
            worked = {r["case_id"]: r for r in csv.DictReader(f)}
    reports = []
    for row in rows:
        if row["case_id"] not in reqs:
            continue
        trace = None
        if traces_dir and (Path(traces_dir) / f"{row['case_id']}.json").exists():
            trace = json.loads((Path(traces_dir) / f"{row['case_id']}.json").read_text(encoding="utf-8"))
        reports.append(evaluate_case(row, reqs[row["case_id"]], ds, trace, worked.get(row["case_id"])))
    for cid in missing:
        r = CaseReport(cid)
        r.fail("structure", "no output row")
        reports.append(r)
    return {"file_issues": file_issues, "cases": reports}


def render_markdown(result: dict, request_file: str, output_csv: Path, run_note: str = "") -> str:
    cases = result["cases"]
    tally = Counter(c.verdict for c in cases)
    areas = Counter(i.split("]")[0][1:] for c in cases for i in c.hard)
    soft = Counter(i.split("]")[0][1:] for c in cases for i in c.soft)
    lines = ["# Evaluation report", "", f"Request file: `{request_file}`; output evaluated: `{Path(output_csv).name}`.",
             run_note, "", f"**Verdicts:** PASS {tally['PASS']} · REVIEW {tally['REVIEW']} · FAIL {tally['FAIL']} "
             f"(of {len(cases)} cases)", ""]
    lines += ["File-level checks: " + ("all passed" if not result["file_issues"] else "; ".join(result["file_issues"])), ""]
    if areas:
        lines += ["Hard issues by area: " + ", ".join(f"{k} {v}" for k, v in areas.most_common()), ""]
    if soft:
        lines += ["Soft issues by area: " + ", ".join(f"{k} {v}" for k, v in soft.most_common()), ""]
    lines += ["| case_id | verdict | reason | steps checked |", "| --- | --- | --- | --- |"]
    for c in sorted(cases, key=lambda c: int(c.case_id.split("_")[1])):
        reason = "; ".join((c.hard + c.soft)[:3]) or "all checks passed"
        if len(c.hard + c.soft) > 3:
            reason += f"; (+{len(c.hard + c.soft) - 3} more)"
        lines.append(f"| {c.case_id} | {c.verdict} | {reason.replace('|', '/')} | {c.steps().replace('|', '/')} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate an output.csv against the dataset and agent traces")
    ap.add_argument("--requests", choices=["scored", "sample"], default="scored")
    ap.add_argument("--output", required=True)
    ap.add_argument("--traces")
    ap.add_argument("--report", help="markdown report path (default: print summary only)")
    ap.add_argument("--json", help="also write machine-readable results")
    ap.add_argument("--note", default="")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    res = evaluate(args.requests, Path(args.output), Path(args.traces) if args.traces else None)
    tally = Counter(c.verdict for c in res["cases"])
    print(json.dumps({"file_issues": res["file_issues"], "verdicts": dict(tally),
                      "hard_by_area": Counter(i.split("]")[0][1:] for c in res["cases"] for i in c.hard),
                      "soft_by_area": Counter(i.split("]")[0][1:] for c in res["cases"] for i in c.soft)}, indent=2))
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(render_markdown(res, args.requests, Path(args.output), args.note), encoding="utf-8", newline="\n")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({
            "verdicts": dict(tally), "file_issues": res["file_issues"],
            "cases": [{"case_id": c.case_id, "verdict": c.verdict, "hard": c.hard, "soft": c.soft, "steps": c.steps()}
                      for c in res["cases"]]}, indent=1), encoding="utf-8")
    return 0 if not res["file_issues"] and not tally["FAIL"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
