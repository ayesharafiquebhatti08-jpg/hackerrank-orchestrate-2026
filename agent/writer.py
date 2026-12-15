"""Build the eight output.csv columns from a plan and its evidence.

Division of labour:
* allocations, unallocated budget, decision metrics, evidence refs and test
  feasibility come straight from the deterministic planner;
* analyzed comparisons are written deterministically from the recorded arms
  (numbers from the dataset, "varied" from the recorded change cross-checked
  with an ad-catalog diff, "held fixed" from the recorded design text);
* creative recommendations and the proposed test design use the model's
  suggestion when a real model produced one; otherwise a deterministic,
  evidence-grounded fallback (video segment engagement, clearance
  requirements) is used and labeled ``basis: "rule"``;
* the rationale is a deterministic template over the plan's own facts.

Every id a model suggests is checked against the evidence before it is kept.
"""

from __future__ import annotations

import json
import re

OUTPUT_COLUMNS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
                  "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


def _money(x) -> str:
    return f"${x:,.2f}".replace(".00", "") if x is not None else "n/a"


def _num(x):
    return int(x) if isinstance(x, float) and x.is_integer() else x


# ------------------------------------------------------------ comparisons

_SKIP = ("This is", "The caption opens", "The button", "The ad has no", "Arm B contains", "Use the ")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.”])\s+(?=[A-Z“])", text or "") if s.strip()]


def _held_fixed(text: str) -> list[str]:
    for s in _sentences(text):
        m = (re.search(r"Both arms shared (.+?)\.?$", s) or re.match(r"Same (.+?)\.?$", s)
             or re.search(r"(?:settings|controls)[^:]*:\s*(.+?)\.?$", s))
        if m:
            parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(1))
            return [p.strip() for p in parts if p.strip()]
    return []


def _ad_diff(ads: list[dict]) -> list[str]:
    """What actually differs between the arms' catalog ads."""
    if len(ads) < 2 or any(a is None for a in ads):
        return []
    a, b = ads[0], ads[1]
    out = []
    if (a.get("ad_copy") or "") != (b.get("ad_copy") or ""):
        out.append("ad copy")
    if (a.get("cta") or "") != (b.get("cta") or ""):
        out.append(f"CTA label ({a.get('cta') or 'none'} versus {b.get('cta') or 'none'})")
    if [m["path"] for m in a.get("media", [])] != [m["path"] for m in b.get("media", [])]:
        out.append("media" if a.get("format") == b.get("format") else f"format ({a.get('format')} versus {b.get('format')})")
    return out


def _varied(arms: list[dict], ads: dict) -> list[str]:
    declared = []
    for arm in arms[1:] or arms:
        for s in _sentences(arm.get("changed_element", "")):
            if not s.startswith(_SKIP) and "planned comparison changed the presentation" not in s:
                declared.append(s.rstrip("."))
    arm_ads = [ads.get(arm["ad_ids"][0]) if arm.get("ad_ids") else None for arm in arms]
    diff = _ad_diff(arm_ads)
    seen, out = set(), []
    for v in declared + [f"catalog difference: {d}" for d in diff]:
        if v.lower() not in seen:
            seen.add(v.lower())
            out.append(v)
    return out or ["not identified from the records"]


def analyzed_comparison(comp: dict, req: dict, ads: dict) -> tuple[dict, list[dict]]:
    op, lim, metric = req["secondary_operator"], req["secondary_limit_pct"], req["secondary_metric"]
    parts, refs, passing, pending = [], [], [], []
    for arm in comp["arms"]:
        p = arm["pooled"]
        label = f"{arm['arm_id']} ({', '.join(arm['ad_ids'])})"
        out_s = p["outcome_status"]
        if out_s == "confirmed" and p.get("qualifying_outcomes") is not None:
            prim = f"{p['qualifying_outcomes']} outcomes on {_money(p['spend_usd'])}"
            if p.get("cost_per_outcome_usd") is not None:
                prim += f" ({_money(p['cost_per_outcome_usd'])} each)"
        else:
            prim = f"outcomes {out_s}"
            pending.append(arm["arm_id"])
        if p.get("secondary_status") == "confirmed" and p.get("secondary_value_pct") is not None:
            sec = (f"{metric} {p['secondary_value_pct']:g}% ({p['secondary_numerator']}/{p['secondary_denominator']}) "
                   f"{'meets' if p.get('meets_limit') else 'misses'} {op} {lim:g}%")
            if p.get("meets_limit"):
                passing.append(arm["arm_id"])
        else:
            sec = f"{metric} {p.get('secondary_status')}"
            if arm["arm_id"] not in pending:
                pending.append(arm["arm_id"])
        pooled = f" pooled over {', '.join(arm['delivery_ids'])}" if len(arm["delivery_ids"]) > 1 else ""
        parts.append(f"{label}: {prim}; {sec}{pooled}.")
        for d in arm["per_delivery"]:
            for kind in ("outcome", "secondary"):
                rec = d.get(kind) or {}
                if rec.get("source_id"):
                    refs.append({"source_id": rec["source_id"],
                                 "detail": f"{comp['comparison_id']} {arm['arm_id']} {kind} for {d['delivery_id']}"})
    finding = " ".join(parts)
    finding += f" Meeting the limit: {', '.join(passing) or 'none'}." + (f" Pending: {', '.join(pending)}." if pending else "")
    arms = comp["arms"]
    obj = {"status": "analyzed", "comparison_id": comp["comparison_id"], "arms": [a["arm_id"] for a in arms],
           "varied": _varied(arms, ads), "held_fixed": _held_fixed(comp.get("held_fixed", "")), "finding": finding,
           "arm_results": [{"arm_id": a["arm_id"], "ad_ids": a["ad_ids"], "delivery_ids": a["delivery_ids"],
                            "spend_usd": a["pooled"]["spend_usd"], "qualifying_outcomes": a["pooled"]["qualifying_outcomes"],
                            "outcome_status": a["pooled"]["outcome_status"],
                            "cost_per_outcome_usd": a["pooled"].get("cost_per_outcome_usd"),
                            "secondary_value_pct": a["pooled"].get("secondary_value_pct"),
                            "secondary_status": a["pooled"].get("secondary_status"),
                            "meets_limit": a["pooled"].get("meets_limit")} for a in arms]}
    return obj, refs


def isolation(varied: list[str]) -> tuple[bool, str]:
    """One declared change (not 'both X and Y') isolates one element. Catalog differences only
    restate the declared change, so they are used only when no change was declared."""
    declared = [v for v in varied if not v.startswith("catalog difference") and "not identified" not in v]
    if not declared and any("not identified" in v for v in varied) and not any(v.startswith("catalog difference") for v in varied):
        return False, "the changed element is not identified in the records, so no element gets credit"
    if declared:
        multi = len(declared) > 1 or re.search(r"\bboth\b|\bas well as\b|\balso\b", declared[0], re.I)
        return (not multi), f"declared change: {'; '.join(declared)}"
    diffs = [v for v in varied if v.startswith("catalog difference")]
    return len(diffs) == 1, "catalog differences: " + ("; ".join(diffs) or "none found")


def comparison_effect(obj: dict, plan: dict) -> str:
    """Does the completed comparison support, or change, today's allocation? From records only."""
    def eff(r):
        if r.get("cost_per_outcome_usd") is not None:
            return -r["cost_per_outcome_usd"]
        return (r["qualifying_outcomes"] or 0) / r["spend_usd"] if r.get("spend_usd") else None
    ok = [r for r in obj["arm_results"] if r["outcome_status"] == "confirmed" and r.get("meets_limit")
          and r.get("secondary_status") == "confirmed" and eff(r) is not None]
    if not ok:
        return "no arm has confirmed outcomes and a confirmed, passing secondary metric, so the result does not change the plan"
    best = max(ok, key=eff)
    funded = {a["ad_variant_id"] for a in plan["allocations"]}
    credit = "the single varied element" if obj["isolates_single_element"] else "the full ad (several elements varied)"
    if funded & set(best["ad_ids"]):
        return f"{best['arm_id']} performs best among passing arms and its ad is funded; credit goes to {credit}"
    reasons = {c["ad_id"]: c["reason"] for c in plan["candidates"] if c["ad_id"] in best["ad_ids"] and c["status"] != "fundable"}
    why = "; ".join(f"{k}: {v}" for k, v in sorted(reasons.items())) or "other options rank higher today"
    return f"{best['arm_id']} performs best among passing arms but is not funded ({why}); credit goes to {credit}"


def proposed_comparison(test: dict, design: dict | None, req: dict, funded_ads: list[str]) -> dict:
    lim = f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']:g}%"
    base_ad = funded_ads[0] if funded_ads else "the current ad"
    obj = {"status": "proposed", "comparison_id": None}
    if design:
        obj |= {"arms": design["arms"], "varied": design["varied"], "held_fixed": design["held_fixed"],
                "decision_rule": design["decision_rule"], "design_basis": design.get("basis", "model")}
    else:
        obj |= {"arms": [f"A: {base_ad} as it runs now", f"B: {base_ad} with the requested change"],
                "varied": ["the creative element named in the request"],
                "held_fixed": ["audience", "placement", "offer", "dates", "spend per arm"],
                "decision_rule": f"Switch to B only if it improves {req['objective'].replace('_', ' ')} once both arms "
                                 f"settle and {lim} holds; otherwise keep A.",
                "design_basis": "rule"}
    for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "shortfall_usd"):
        if k in test:
            obj[k] = test[k]
    if test.get("result_deadline") or "fits_deadline" in test:
        obj["fits_deadline"] = test.get("fits_deadline")
        for k in ("start_date", "delivery_days", "review_days", "result_date", "result_deadline", "sample_feasible"):
            if test.get(k) is not None:
                obj[k] = test[k]
    return obj


# --------------------------------------------------------- creative recs

def rule_creative_recommendations(plan: dict, evidence: dict) -> tuple[list[dict], list[dict]]:
    """Evidence-grounded fallback used when no real model suggestion exists."""
    recs, refs = [], []
    funded = [a["ad_variant_id"] for a in plan["allocations"]]
    ad_of = {d["delivery_id"]: d["ad_id"] for d in evidence["deliveries"]}
    # 1) Clearance requirements that a model verified for a funded ad: keep them.
    for c in plan["candidates"]:
        if c["ad_id"] in funded:
            for ck in c.get("creative_checks", []):
                if ck["satisfied"] is True and ck.get("reference"):
                    recs.append({"ad_variant_id": c["ad_id"], "element": "cleared creative detail", "action": "keep",
                                 "proposed_change": f"Keep as shipped: {ck['text']}", "reference": ck["reference"],
                                 "reason": ck.get("evidence") or "required for placement clearance",
                                 "source_id": (ck.get("source") or "").split(":", 1)[-1] or c["ad_id"], "basis": "model_verified"})
    # 2) Video segment with the most CTA clicks per playback for a funded video ad.
    best = None
    for did, segs in evidence.get("video_segments", {}).items():
        ad = ad_of.get(did)
        if ad not in funded or len(segs) < 2:
            continue
        for s in segs:
            if s["playbacks_at_start"] and s["segment_start_ms"] > 0:
                rate = s["cta_clicks"] / s["playbacks_at_start"]
                if best is None or rate > best[0]:
                    best = (rate, ad, s)
    if best:
        _, ad, s = best
        recs.append({"ad_variant_id": ad, "element": "video opening", "action": "test",
                     "proposed_change": f"Test a cut that opens with the {s['window']} segment.",
                     "reference": s["window"],
                     "reason": f"{s['cta_clicks']} CTA clicks from {s['playbacks_at_start']} playbacks in that window, "
                               "the highest click rate after the opening; fund the cut only if qualifying outcomes improve.",
                     "source_id": s["source_id"], "basis": "rule"})
        refs.append({"source_id": s["source_id"], "detail": f"{ad} {s['window']}: {s['cta_clicks']} CTA clicks, "
                                                             f"{s['playbacks_at_start']}->{s['playbacks_at_end']} playbacks"})
    return recs, refs


def validate_model_recommendations(raw: dict, evidence: dict, known_ids: set) -> tuple[list[dict], dict | None, list[str]]:
    """Keep only suggestions that cite ads/sources that exist. Returns (recs, design, problems)."""
    ads = {a["ad_id"] for a in evidence["campaign_ads"]}
    recs, problems = [], []
    for r in raw.get("creative_recommendations") or []:
        if r.get("ad_variant_id") not in ads and r.get("ad_variant_id") is not None:
            problems.append(f"dropped recommendation for unknown ad {r.get('ad_variant_id')}")
            continue
        if r.get("source_id") not in known_ids:
            problems.append(f"dropped recommendation citing unknown source {r.get('source_id')}")
            continue
        recs.append({k: r.get(k) for k in ("ad_variant_id", "element", "proposed_change", "reference", "reason", "source_id")}
                    | {"basis": "model"})
    design = raw.get("proposed_test")
    if design and not all(isinstance(design.get(k), list) and design.get(k) for k in ("arms", "varied", "held_fixed")):
        problems.append("dropped proposed test with missing arms/varied/held_fixed")
        design = None
    if design and not isinstance(design.get("decision_rule"), str):
        problems.append("dropped proposed test without a decision rule")
        design = None
    if design:
        design = {k: design[k] for k in ("arms", "varied", "held_fixed", "decision_rule")} | {"basis": "model"}
    return recs, design, problems


def validate_comparison_findings(raw: dict, evidence: dict) -> tuple[dict, list[str]]:
    """comparison_id -> model interpretation, only for comparisons that exist in this case."""
    known = {c["comparison_id"] for c in evidence["comparisons"]}
    out, problems = {}, []
    for f in raw.get("comparison_findings") or []:
        cid = f.get("comparison_id")
        if cid not in known:
            problems.append(f"dropped interpretation of unknown comparison {cid}")
        elif isinstance(f.get("interpretation"), str) and f["interpretation"].strip():
            out[cid] = {"interpretation": f["interpretation"].strip(),
                        "isolates_single_element": f.get("isolates_single_element")}
    return out, problems


# -------------------------------------------------------------- rationale

def rationale(plan: dict, req: dict) -> str:
    lim = f"{req['secondary_metric'].replace('_', ' ')} {req['secondary_operator']} {req['secondary_limit_pct']:g}%"
    cands = {(c["ad_id"], c["scope_id"]): c for c in plan["candidates"]}
    bits = []
    if plan["allocations"]:
        funded = []
        for a in plan["allocations"]:
            c = cands[(a["ad_variant_id"], a["scope"]["scope_id"])]
            p = c["primary"]
            pv = f"{_money(p['value'])} per outcome" if p["name"] == "cost_per_outcome" and p["value"] is not None else \
                 f"{c['outcomes']} outcomes on {_money(c['spend_usd'])}"
            funded.append(f"{a['ad_variant_id']} in {a['scope']['scope_id']} ({_money(a['allocation_usd'])}; {pv}; "
                          f"{c['secondary']['value']:g}% passes)")
        bits.append(f"Fund {'; '.join(funded)} for {req['objective'].replace('_', ' ')} while keeping {lim}.")
    else:
        bits.append(f"No option is fundable for {req['objective'].replace('_', ' ')} within {lim} at the {req['as_of']} cutoff.")
    rejected = [c for c in plan["candidates"] if c["status"] not in ("fundable", "scope_ineligible")]
    for c in rejected[:3]:
        bits.append(f"{c['ad_id']} in {c['scope_id']} is not funded: {c['reason']}.")
    if plan["unallocated_budget_usd"]:
        if (plan.get("interpretation") or {}).get("booking_mode") == "single_block":
            why = "bookings are indivisible blocks and no further block fits the money left"
        else:
            why = "no further option has confirmed, passing evidence and room under its caps"
        bits.append(f"{_money(plan['unallocated_budget_usd'])} stays unallocated because {why}.")
    # What would change the plan: only statuses that new evidence could flip.
    changes = []
    st = {c["status"] for c in plan["candidates"]}
    if st & {"primary_pending", "secondary_pending", "secondary_partial_window"}:
        changes.append("pending results settle as confirmed and passing")
    if "creative_unverified" in st:
        changes.append("the required creative detail is verified in the media")
    if st & {"below_min_outcomes", "primary_unavailable", "secondary_unavailable"}:
        changes.append("more confirmed outcomes are reported")
    if changes:
        bits.append("The plan would change if " + "; or ".join(changes) + ".")
    for t in plan["test_feasibility"]:
        bits.append(f"The proposed test costs {_money(t['estimated_cost_usd'])} against {_money(t['available_for_test_usd'])} "
                    f"left after rollout ({'fits' if t['fits_budget'] else 'does not fit'})"
                    + ("" if "fits_deadline" not in t else
                       f" and {'can' if t['fits_deadline'] else 'cannot' if t['fits_deadline'] is False else 'may not'} "
                       f"report by {t.get('result_deadline')}") + ".")
    return " ".join(bits)


# ------------------------------------------------------------- row build

def build_row(plan: dict, evidence: dict, model_recs: list[dict] | None = None, model_design: dict | None = None,
              model_findings: dict | None = None) -> dict:
    req = evidence["request"]
    ads = {a["ad_id"]: a for a in evidence["campaign_ads"]}
    refs = list(plan["evidence_refs"])
    comparisons = []
    for comp in evidence["comparisons"]:
        obj, crefs = analyzed_comparison(comp, req, ads)
        obj["isolates_single_element"], obj["isolation_basis"] = isolation(obj["varied"])
        obj["effect_on_plan"] = comparison_effect(obj, plan)
        mf = (model_findings or {}).get(comp["comparison_id"])
        if mf:          # numbers stay in "finding"; the model adds the reading of what they mean
            obj["interpretation"] = mf["interpretation"]
            iso = mf.get("isolates_single_element")
            if iso is not None and iso != obj["isolates_single_element"]:
                obj["model_isolation_note"] = (f"model read isolates_single_element={iso}; kept the record-based value "
                                               f"{obj['isolates_single_element']} ({len(obj['varied'])} varied element(s))")
        comparisons.append(obj)
        refs += crefs
    funded_ads = [a["ad_variant_id"] for a in plan["allocations"]]
    for t in plan["test_feasibility"]:
        comparisons.append(proposed_comparison(t, model_design, req, funded_ads))
    if model_design and not plan["test_feasibility"]:
        comparisons.append(proposed_comparison({}, model_design, req, funded_ads))
    rule_recs, rrefs = rule_creative_recommendations(plan, evidence)
    recs = model_recs if model_recs else rule_recs
    refs += rrefs
    for r in recs:
        if r.get("source_id") and r["source_id"] in ads:
            refs.append({"source_id": r["source_id"], "detail": f"creative {r['source_id']}: {r.get('reference') or r['element']}"})
    seen, dedup = set(), []
    for r in refs:
        if r["source_id"] not in seen:
            seen.add(r["source_id"])
            dedup.append(r)
    clean_alloc = [{"ad_variant_id": a["ad_variant_id"], "scope": {"scope_id": a["scope"]["scope_id"]},
                    "allocation_usd": _num(a["allocation_usd"])} for a in plan["allocations"]]
    return {
        "case_id": plan["case_id"],
        "allocations_json": clean_alloc,
        "unallocated_budget_usd": _num(plan["unallocated_budget_usd"]),
        "decision_metrics_json": plan["decision_metrics"],
        "creative_recommendations_json": recs,
        "comparisons_json": comparisons,
        "evidence_refs_json": dedup,
        "rationale": rationale(plan, req),
    }


def serialize_row(row: dict) -> dict:
    """Compact single-line JSON cells, UTF-8 text kept as is."""
    out = {}
    for col in OUTPUT_COLUMNS:
        v = row[col]
        out[col] = json.dumps(v, ensure_ascii=False, separators=(",", ":")) if col.endswith("_json") else v
    return out
