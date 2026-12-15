"""Deadline-aware execution planning for the model work.

Model work is split into priority tiers. Higher tiers protect the decision
itself; lower tiers only improve wording. When time is short, the run drops
tiers from the bottom, never from the top.

  T1 clearance        mandatory creative clearance checks (unverified => not funded)
  T2 interpretation   model cross-check of complex natural-language constraints
  T3 comparisons      recommendation calls for cases with completed comparisons or priced tests
  T4 creative         recommendation calls for creative/testing questions and cleared funded ads
                      (plus the per-file creative analysis those calls use)

``plan_workload`` lists every work item for a request file with its tier and
whether its answer is already cached. ``estimate`` turns that into time using
MEASURED per-call seconds (from a usage ledger or the benchmark results); when
a purpose has no measurement the estimate says "unknown" instead of guessing.
``choose_tiers`` picks the largest set of tiers, in priority order, that fits
before a deadline with a safety margin.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from planner.engine import plan_case
from planner.interpretation import LLMInterpreter
from planner.rule_interpreter import RuleBasedInterpreter
from tools.evidence import gather_case_evidence
from tools.requests_tool import load_requests

from . import prompts
from .cache import JsonCache, make_key
from .clearance import segments_by_ad
from .creative import CreativeService
from .interpret import is_complex

TIERS = ["clearance", "interpretation", "comparisons", "creative"]
PURPOSE_OF_TIER = {"clearance": "clearance", "interpretation": "interpretation",
                   "comparisons": "recommendation", "creative": "recommendation"}
# recommendation level each tier set implies (see AgentConfig.recommend)
RECOMMEND_LEVEL = {0: "off", 1: "off", 2: "off", 3: "comparisons_tests", 4: "when_useful"}


@dataclass
class WorkItem:
    tier: str
    purpose: str
    case_id: str
    key: str | None          # cache key when it can be known in advance
    cached: bool
    detail: str = ""


def plan_workload(request_file: str, svc: CreativeService, cache_root: Path, case_ids=None) -> list[WorkItem]:
    from .api import recommendation_useful    # local import: api imports this module's users
    items: list[WorkItem] = []
    seen_clearance, seen_files = set(), set()
    interp_cache = JsonCache(cache_root, "interpretation")
    model = svc.model_name
    for r in load_requests(request_file):
        cid = r["case_id"]
        if case_ids and cid not in case_ids:
            continue
        ev = gather_case_evidence(cid, request_file)
        base = RuleBasedInterpreter().interpret(ev)
        # T1: clearance -- one item per unique (condition, ad, media) answer
        ads = {a["ad_id"]: a for a in ev["campaign_ads"]}
        eligible = {s["scope_id"] for s in ev["scopes"] if s["eligible"]}
        cand_ads = sorted({m["ad_variant_id"] for m in ev["metrics"] if m["scope"]["scope_id"] in eligible})
        for cc in base.creative_conditions:
            for ad_id in ([cc.ad_id] if cc.ad_id else cand_ads):
                ad = ads.get(ad_id)
                if not ad:
                    continue
                key = make_key("clearance", cc.text, ad.get("ad_copy"), ad.get("cta"), svc._media_fingerprint(ad),
                               model, prompts.PROMPT_VERSION, svc.frames)
                if key in seen_clearance:
                    continue
                seen_clearance.add(key)
                items.append(WorkItem("clearance", "clearance", cid, key, key in svc.verdict_cache, f"{ad_id}: {cc.text[:60]}"))
        # T2: interpretation of complex requests
        if is_complex(ev, base):
            prompt = LLMInterpreter(lambda p: "", RuleBasedInterpreter()).build_prompt(ev)
            key = make_key("interpret", prompt, model, prompts.PROMPT_VERSION)
            items.append(WorkItem("interpretation", "interpretation", cid, key, key in interp_cache))
        # T3/T4: recommendation calls (cache key depends on the final plan, so not known in advance)
        plan = plan_case(cid, evidence=ev)
        useful, why = recommendation_useful(plan, ev)
        if useful:
            tier = "comparisons" if why in ("completed comparison to interpret", "priced test to design") else "creative"
            items.append(WorkItem(tier, "recommendation", cid, None, False, why))
            segs = segments_by_ad(ev)
            for ad_id in cand_ads:                       # media analysis feeding the recommendation
                for m in (ads.get(ad_id) or {}).get("media", []):
                    if m["path"] not in seen_files:
                        seen_files.add(m["path"])
                        items.append(WorkItem(tier, "creative_analysis", cid, None, False, m["path"]))
    return items


# ------------------------------------------------------------ measurements

def measured_seconds(ledger_paths=(), benchmark_json: Path | None = None) -> dict[str, dict]:
    """Median and p90 seconds per purpose from real calls. Cache hits and mocks are ignored."""
    samples: dict[str, list[float]] = {}
    for p in ledger_paths:
        p = Path(p)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r["cache_hit"] and not r["is_mock"] and r["ok"]:
                samples.setdefault(r["purpose"], []).append(r["seconds"])
    if benchmark_json and Path(benchmark_json).exists():
        b = json.loads(Path(benchmark_json).read_text(encoding="utf-8"))
        for purpose, key in (("creative_analysis", "describe"), ("clearance", "clearance"), ("interpretation", "interpretation")):
            samples.setdefault(purpose, []).extend(r["seconds"] for r in b.get(key, []) if r.get("json_ok"))
    out = {}
    for purpose, s in samples.items():
        s = sorted(s)
        out[purpose] = {"n": len(s), "median_s": round(statistics.median(s), 2),
                        "p90_s": round(s[min(len(s) - 1, int(0.9 * len(s)))], 2)}
    return out


def estimate(items: list[WorkItem], speeds: dict[str, dict], use_p90: bool = True) -> dict:
    """Seconds of remaining (uncached) model work per tier, or None where speed is unmeasured."""
    per_tier = {}
    for t in TIERS:
        todo = [i for i in items if i.tier == t and not i.cached]
        secs, unknown = 0.0, []
        for purpose in sorted({i.purpose for i in todo}):
            n = sum(i.purpose == purpose for i in todo)
            sp = speeds.get(purpose)
            if sp is None:
                unknown.append(purpose)
                continue
            secs += n * (sp["p90_s"] if use_p90 else sp["median_s"])
        per_tier[t] = {"items": sum(i.tier == t for i in items), "cached": sum(i.tier == t and i.cached for i in items),
                       "todo": len(todo), "seconds": None if unknown else round(secs, 1), "unmeasured": unknown,
                       "by_purpose": {p: sum(i.purpose == p for i in todo) for p in sorted({i.purpose for i in todo})}}
    return per_tier


def choose_tiers(per_tier: dict, deadline: datetime | None, margin: float = 0.25, fixed_overhead_s: float = 120.0,
                 now: datetime | None = None) -> dict:
    """Largest prefix of TIERS whose estimated time (plus margin) fits before the deadline."""
    now = now or datetime.now(timezone.utc).astimezone()
    available = None if deadline is None else (deadline - now).total_seconds()
    chosen, total = [], fixed_overhead_s
    for t in TIERS:
        s = per_tier[t]["seconds"]
        if s is None:
            reason = f"tier '{t}' speed not measured yet ({', '.join(per_tier[t]['unmeasured'])})"
            break
        if available is not None and (total + s) * (1 + margin) > available:
            reason = f"tier '{t}' would not fit before the deadline"
            break
        chosen.append(t)
        total += s
    else:
        reason = "all tiers fit" if available is not None else "no deadline given"
    return {"tiers": chosen, "estimated_seconds": round(total, 1), "available_seconds": available,
            "recommend_level": RECOMMEND_LEVEL[len(chosen)], "interpret_with_model": "interpretation" in chosen,
            "verify_clearance": "clearance" in chosen, "stopped_because": reason}


def render_plan(per_tier: dict, choice: dict, speeds: dict) -> str:
    lines = ["Model workload by priority tier (cached items need no call):", ""]
    for t in TIERS:
        x = per_tier[t]
        eta = "unknown (speed not measured)" if x["seconds"] is None else f"{x['seconds'] / 60:.1f} min"
        lines.append(f"  {t:15s} items {x['items']:4d}  cached {x['cached']:4d}  to do {x['todo']:4d}  est. {eta}  {x['by_purpose']}")
    lines += ["", "Measured speeds: " + (json.dumps(speeds) if speeds else "none yet"), "",
              f"Chosen tiers: {choice['tiers'] or 'none'} ({choice['stopped_because']})",
              f"Estimated model time incl. overhead: {choice['estimated_seconds'] / 60:.1f} min"
              + ("" if choice["available_seconds"] is None else f"; available {choice['available_seconds'] / 60:.1f} min"),
              f"Run with: --recommend {choice['recommend_level']}" + ("" if choice["interpret_with_model"] else " --no-interpret-model")]
    return "\n".join(lines)


class LiveETA:
    """Rolling estimate during a run, from this run's own measured pace."""

    def __init__(self, total: int):
        self.total, self.done = total, 0
        self.t0 = datetime.now().timestamp()

    def tick(self, n: int = 1) -> str:
        self.done += n
        el = datetime.now().timestamp() - self.t0
        rate = el / self.done if self.done else 0
        left = rate * (self.total - self.done)
        return f"{self.done}/{self.total} done, {el / 60:.1f} min elapsed, ~{left / 60:.1f} min left at this run's pace"
