"""The solution's programmatic API.

    from agent.api import AgentConfig, Agent
    agent = Agent(AgentConfig(model="qwen3-vl:4b-instruct"))
    row, trace = agent.plan_request(case_id, "sample")        # one case
    summary = agent.run("scored", "output.csv")               # whole file

``Agent.run`` is what ``code/main.py`` calls to produce output.csv.

Safety rails:
* A mock client is accepted only with ``AgentConfig(allow_mock=True)`` and a
  run that uses one refuses to write ``output.csv`` at the repository root.
* If the vision model is not available, the agent still runs: clearance
  conditions stay unverified (so those options are not funded) and the
  creative recommendations fall back to evidence-based rules. The trace and
  usage report say so explicitly.
"""

from __future__ import annotations

import csv
import hashlib
import time
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, field
from pathlib import Path

from planner.engine import plan_case
from tools.db import REPO_ROOT
from tools.evidence import gather_case_evidence
from tools.requests_tool import load_requests

from . import prompts, traces, usage_report
from .cache import DEFAULT_CACHE_DIR, JsonCache, make_key
from .clearance import ClearanceVerifier, segments_by_ad
from .creative import CreativeService
from .llm import DEFAULT_VISION_MODEL, ModelUnavailable, OllamaClient, UsageLedger, usage_of
from planner.rule_interpreter import RuleBasedInterpreter

from .interpret import ModelCheckedInterpreter
from .schedule import LiveETA
from .writer import (OUTPUT_COLUMNS, analyzed_comparison, build_row, serialize_row, validate_comparison_findings,
                     validate_model_recommendations)

_CREATIVE_WORDS = ("creative", "copy", "caption", "video", "image", "opening", "headline", "test", "variant",
                   "artwork", "cut", "brief", "what to keep", "edit")


def recommendation_useful(plan: dict, evidence: dict) -> tuple[bool, str]:
    """Call the model for wording only where it adds something the rules cannot."""
    q = (evidence["request"]["question"] or "").lower()
    if evidence["comparisons"]:
        return True, "completed comparison to interpret"
    if plan["test_feasibility"]:
        return True, "priced test to design"
    if any(w in q for w in _CREATIVE_WORDS):
        return True, "question asks about creative or testing"
    funded = {a["ad_variant_id"] for a in plan["allocations"]}
    if any(ck for c in plan["candidates"] if c["ad_id"] in funded for ck in c.get("creative_checks", [])):
        return True, "funded ad has clearance requirements"
    return False, "allocation-only question"

CODE_DIR = Path(__file__).resolve().parents[1]


@dataclass
class AgentConfig:
    model: str | None = DEFAULT_VISION_MODEL      # None -> deterministic only, no model calls
    host: str | None = None
    # Optional wording calls, cheapest first: "off" | "comparisons_tests" | "when_useful" | "always"
    recommend: str = "when_useful"
    interpret_with_model: bool = True             # cross-check complex requests with the model
    verify_clearance: bool = True                 # mandatory tier; turning it off leaves conditions unverified
    analyze_creatives: bool = True                # describe media before recommending
    cache_dir: Path = DEFAULT_CACHE_DIR
    traces_dir: Path | None = None
    usage_path: Path | None = None
    run_label: str = "dev"
    allow_mock: bool = False
    client: object | None = field(default=None, repr=False)   # inject a client (tests)


class Agent:
    def __init__(self, config: AgentConfig | None = None):
        self.config = config or AgentConfig()
        c = self.config
        if c.client is not None:
            if getattr(c.client, "provider", "") == "mock" and not c.allow_mock:
                raise ValueError("mock client supplied without allow_mock=True")
            self.client = c.client
        elif c.model:
            self.client = OllamaClient(c.model, **({"host": c.host} if c.host else {}))
        else:
            self.client = None
        self.ledger = UsageLedger(c.usage_path)
        self.creative = CreativeService(self.client, c.cache_dir, self.ledger)
        self.rec_cache = JsonCache(c.cache_dir, "recommendation")
        self.model_ready = self.creative.available()
        self.is_mock = getattr(self.client, "provider", "") == "mock"
        self.interpreter = (ModelCheckedInterpreter(self.client, JsonCache(c.cache_dir, "interpretation"), self.ledger)
                            if self.model_ready and c.interpret_with_model and (not self.is_mock or c.allow_mock) else None)

    # ------------------------------------------------------------- one case
    def plan_request(self, case_id: str, request_file: str = "scored") -> tuple[dict, dict]:
        t0 = time.perf_counter()
        evidence = gather_case_evidence(case_id, request_file)
        verifier = ClearanceVerifier(self.creative if self.config.verify_clearance else CreativeService(None),
                                     allow_mock=self.config.allow_mock)
        plan = plan_case(case_id, request_file, interpreter=self.interpreter, evidence=evidence, clearance=verifier)
        interp_info = dict(self.interpreter.last_info) if self.interpreter else {"model_used": False, "why": "no model"}
        model_recs, design, findings, rec_info = self._recommend(plan, evidence)
        row = build_row(plan, evidence, model_recs, design, findings)
        calls = [asdict(r) for r in self.ledger.records if r.case_id == case_id]
        trace = {
            "case_id": case_id, "request_file": request_file, "run_label": self.config.run_label,
            "model": {"provider": self.creative.provider, "name": self.creative.model_name,
                      "available": self.model_ready, "is_mock": self.is_mock},
            "seconds": round(time.perf_counter() - t0, 3),
            "planner_trace": plan["trace"], "interpretation": plan["interpretation"],
            "candidates": plan["candidates"], "invariant_violations": plan["checks"],
            "clearance_verdicts": verifier.verdicts, "recommendation": rec_info, "interpretation_model": interp_info,
            "model_calls": calls, "output_row": row,
        }
        return row, trace

    # ------------------------------------------------ model recommendations
    def _facts(self, plan: dict, evidence: dict) -> tuple[dict, set]:
        req = evidence["request"]
        segs = segments_by_ad(evidence)
        eligible = {s["scope_id"] for s in evidence["scopes"] if s["eligible"]}
        cand_ads = sorted({c["ad_id"] for c in plan["candidates"] if c["scope_id"] in eligible})
        ads = {a["ad_id"]: a for a in evidence["campaign_ads"]}
        ad_facts = []
        for ad_id in cand_ads:
            ad = ads.get(ad_id)
            if not ad:
                continue
            f = {"ad_id": ad_id, "format": ad["format"], "copy": ad.get("ad_copy"), "cta": ad.get("cta")}
            if self.config.analyze_creatives and ad.get("media"):
                an = self.creative.analyze_ad(ad, segs.get(ad_id), req["case_id"])
                f["media_observations"] = [x.get("result", {}).get("summary") for x in an["files"] if x.get("status") == "ok"]
            ad_facts.append(f)
        ad_of = {d["delivery_id"]: d["ad_id"] for d in evidence["deliveries"]}
        seg_facts = [{"source_id": s["source_id"], "ad_id": ad_of.get(did), "window": s["window"],
                      "playbacks_start": s["playbacks_at_start"], "playbacks_end": s["playbacks_at_end"],
                      "cta_clicks": s["cta_clicks"]}
                     for did, ss in evidence.get("video_segments", {}).items() for s in ss if ad_of.get(did) in cand_ads]
        facts = {
            "question": req["question"], "objective": req["objective"], "as_of": req["as_of"],
            "secondary_limit": f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}",
            "funded": plan["allocations"],
            "not_funded": [{"ad_id": c["ad_id"], "scope_id": c["scope_id"], "reason": c["reason"]}
                           for c in plan["candidates"] if c["status"] not in ("fundable", "scope_ineligible")][:6],
            "ads": ad_facts, "video_segments": seg_facts[:12],
            "completed_comparisons": [
                {k: v for k, v in analyzed_comparison(c, req, ads)[0].items() if k in ("comparison_id", "arms", "varied", "held_fixed", "finding")}
                for c in evidence["comparisons"]],
            "test_budget": plan["test_feasibility"],
        }
        known = {req["case_id"]} | set(ads) | {s["source_id"] for s in seg_facts} | \
                {c["comparison_id"] for c in evidence["comparisons"]} | {r["source_id"] for r in plan["evidence_refs"]}
        return facts, known

    def _recommend(self, plan: dict, evidence: dict):
        if self.config.recommend == "off" or not self.model_ready:
            return None, None, None, {"basis": "rule", "why": "no model available" if not self.model_ready else "disabled"}
        if self.is_mock and not self.config.allow_mock:
            return None, None, None, {"basis": "rule", "why": "mock client not allowed"}
        useful, why = recommendation_useful(plan, evidence)
        level = self.config.recommend
        if level == "comparisons_tests" and why not in ("completed comparison to interpret", "priced test to design"):
            return None, None, None, {"basis": "rule", "why": f"skipped at recommend level {level}: {why}"}
        if level in ("when_useful", "comparisons_tests") and not useful:
            return None, None, None, {"basis": "rule", "why": f"model not needed: {why}"}
        facts, known = self._facts(plan, evidence)
        key = make_key("recommend", facts, self.creative.model_name, prompts.PROMPT_VERSION)
        cached = self.rec_cache.get(key)
        case_id = evidence["request"]["case_id"]
        if cached is not None:
            self.ledger.record_cache_hit("recommendation", cached["provider"], cached["model"], case_id, cached["is_mock"],
                                         key, cached.get("usage"))
            raw, provider, is_mock = cached["raw"], cached["provider"], cached["is_mock"]
        else:
            try:
                reply = self.client.chat(prompts.RECOMMENDATION_SYSTEM, prompts.recommendation_prompt(facts), None,
                                         prompts.RECOMMENDATION_SCHEMA, 1200)
            except ModelUnavailable as e:
                return None, None, None, {"basis": "rule", "why": f"model call failed: {e}"}
            try:
                raw = reply.json()
                ok = True
            except ValueError:
                raw, ok = {}, False
            self.ledger.record_reply(reply, "recommendation", case_id, ok, key=key)
            provider, is_mock = reply.provider, reply.is_mock
            if ok:
                self.rec_cache.put(key, {"raw": raw, "provider": provider, "model": reply.model, "is_mock": is_mock,
                                         "usage": usage_of(reply)})
        recs, design, problems = validate_model_recommendations(raw, evidence, known)
        findings, fproblems = validate_comparison_findings(raw, evidence)
        return recs or None, design, findings, {
            "basis": "model" if (recs or design or findings) else "rule", "why": why, "provider": provider,
            "is_mock": is_mock, "problems": problems + fproblems}

    # --------------------------------------------------------- whole run
    def prefetch(self, request_file: str = "scored", case_ids: list[str] | None = None, progress=print,
                 tiers=("clearance", "interpretation"), deadline=None, now=None, hard_deadline=None) -> dict:
        """Fill model caches tier by tier, highest priority first. Resumable: every answer is cached
        the moment it arrives, so an interrupted prefetch continues where it stopped. Run it again with
        lower tiers (``comparisons``, ``creative``) when time allows.

        ``deadline`` (aware datetime) is a cutoff for the OPTIONAL tiers only. Before each request of an
        optional tier, the prefetch stops if the time left is less than a reserve (1.5 x the slowest
        request seen in that tier, at least 60 s); that tier and every lower tier are reported as not
        complete, so the final run can leave them off instead of calling the model live. The clearance
        tier is mandatory and is not cut by ``deadline``; only ``hard_deadline`` (the absolute end of model
        work) can stop it, and then clearance is reported incomplete so the caller stops the run instead
        of producing output with unverified clearance it was supposed to check."""
        now = now or (lambda: datetime.now(timezone.utc))
        requests = [r for r in load_requests(request_file) if not case_ids or r["case_id"] in case_ids]
        done_by_tier, complete, cut = {}, [], None
        for tier in tiers:
            if cut:
                break
            eta = LiveETA(len(requests))
            slowest, processed = 0.0, 0
            for r in requests:
                limit = hard_deadline if tier == "clearance" else deadline
                if tier != "clearance" and hard_deadline is not None and (limit is None or hard_deadline < limit):
                    limit = hard_deadline
                if limit is not None:
                    reserve = max(60.0, 1.5 * slowest)
                    if (limit - now()).total_seconds() < reserve:
                        cut = {"tier": tier, "done": processed, "of": len(requests),
                               "reason": f"less than {reserve:.0f}s left before the deadline {limit.isoformat()}"}
                        if progress:
                            progress(f"[prefetch {tier}] deadline cutoff after {processed}/{len(requests)}; "
                                     "this tier and lower tiers stay off in the final run")
                        break
                t_case = time.perf_counter()
                cid = r["case_id"]
                ev = gather_case_evidence(cid, request_file)
                if tier == "clearance":
                    interp = RuleBasedInterpreter().interpret(ev)
                    if interp.creative_conditions:
                        ClearanceVerifier(self.creative, allow_mock=self.config.allow_mock).apply(ev, interp)
                elif tier == "interpretation" and self.interpreter:
                    self.interpreter.interpret(ev)
                elif tier in ("comparisons", "creative"):
                    saved = self.config.recommend
                    self.config.recommend = "comparisons_tests" if tier == "comparisons" else "when_useful"
                    try:
                        self.plan_request(cid, request_file)
                    finally:
                        self.config.recommend = saved
                slowest = max(slowest, time.perf_counter() - t_case)
                processed += 1
                msg = eta.tick()
                if progress and (eta.done % 25 == 0 or eta.done == eta.total):
                    progress(f"[prefetch {tier}] {msg}")
            done_by_tier[tier] = processed
            if not cut:
                complete.append(tier)
        if deadline is not None and "clearance" in complete and now() > deadline:
            if progress:
                progress("[prefetch clearance] finished after the optional-tier deadline (allowed up to the hard deadline)")
        return {"tiers": done_by_tier, "complete": complete, "cut": cut, "ledger": self.ledger.summary()}

    def run(self, request_file: str, output_path: Path, case_ids: list[str] | None = None,
            usage_report_path: Path | None = None, progress=print) -> dict:
        output_path = Path(output_path)
        if self.is_mock and output_path.resolve() == (REPO_ROOT / "output.csv").resolve():
            raise RuntimeError("refusing to write a mock run to the submission output.csv")
        t0 = time.perf_counter()
        traces_dir = self.config.traces_dir
        rows, failures = [], []
        requests = [r for r in load_requests(request_file) if not case_ids or r["case_id"] in case_ids]
        eta = LiveETA(len(requests))
        for i, r in enumerate(requests, 1):
            try:
                row, trace = self.plan_request(r["case_id"], request_file)
            except Exception as e:                       # one bad case must not stop the run
                failures.append({"case_id": r["case_id"], "error": repr(e)})
                continue
            rows.append(serialize_row(row))
            if traces_dir:
                traces.write_case_trace(traces_dir, r["case_id"], trace)
            msg = eta.tick()
            if progress and (i % (5 if self.model_ready else 50) == 0 or i == len(requests)):
                s = self.ledger.summary()
                progress(f"[run] {msg}; model calls so far {s['total_calls']}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        wall = time.perf_counter() - t0
        info = {"run_label": self.config.run_label, "request_file": request_file, "requests": len(requests),
                "rows_written": len(rows), "failures": failures, "seconds": round(wall, 1),
                "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
                "config": {"recommend": self.config.recommend, "interpret_with_model": self.config.interpret_with_model,
                           "verify_clearance": self.config.verify_clearance, "case_filter": bool(case_ids)},
                "model": self.creative.model_name, "provider": self.creative.provider, "model_available": self.model_ready,
                "is_mock": self.is_mock, "usage": self.ledger.summary(), "output": str(output_path)}
        if traces_dir:
            traces.run_manifest(traces_dir, info)
        if usage_report_path:
            usage_report.write(usage_report_path, self.ledger, len(requests), wall, self.config.run_label)
        return info
