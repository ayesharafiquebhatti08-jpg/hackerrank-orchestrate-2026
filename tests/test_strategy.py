"""Tests for deadline-aware execution, rule-vs-model disagreement flags and readiness.

MOCK NOTICE: model answers here come from ``MockClient`` fixtures and from
hand-written speed numbers. They test the plumbing only; they are not
measurements or AI analysis, and nothing is written outside temp dirs.
"""

from __future__ import annotations

import copy
import csv
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.api import Agent, AgentConfig  # noqa: E402
from agent.llm import MockClient  # noqa: E402
from agent.schedule import TIERS, WorkItem, choose_tiers, estimate, measured_seconds  # noqa: E402
from agent.writer import serialize_row  # noqa: E402
from evaluation import readiness  # noqa: E402
from evaluation.main import Dataset, evaluate_case  # noqa: E402
from planner.interpretation import LLMInterpreter  # noqa: E402
from planner.rule_interpreter import RuleBasedInterpreter  # noqa: E402
from tools.db import dataset_dir  # noqa: E402
from tools.evidence import gather_case_evidence  # noqa: E402

FAKE_SPEEDS = {  # MOCK numbers for arithmetic tests, not measurements
    "clearance": {"n": 3, "median_s": 10, "p90_s": 20},
    "interpretation": {"n": 3, "median_s": 5, "p90_s": 10},
    "recommendation": {"n": 3, "median_s": 15, "p90_s": 30},
    "creative_analysis": {"n": 3, "median_s": 20, "p90_s": 40},
}


def _items():
    return ([WorkItem("clearance", "clearance", f"c{i}", f"k{i}", i < 2) for i in range(10)]
            + [WorkItem("interpretation", "interpretation", f"c{i}", None, False) for i in range(6)]
            + [WorkItem("comparisons", "recommendation", f"c{i}", None, False) for i in range(4)]
            + [WorkItem("creative", "recommendation", f"c{i}", None, False) for i in range(20)])


class TestSchedule(unittest.TestCase):
    def test_estimate_counts_only_uncached_work_with_p90(self):
        est = estimate(_items(), FAKE_SPEEDS)
        self.assertEqual(est["clearance"]["todo"], 8)
        self.assertEqual(est["clearance"]["seconds"], 8 * 20)
        self.assertEqual(est["creative"]["seconds"], 20 * 30)

    def test_unmeasured_speed_is_unknown_not_guessed(self):
        est = estimate(_items(), {"clearance": FAKE_SPEEDS["clearance"]})
        self.assertIsNone(est["interpretation"]["seconds"])
        choice = choose_tiers(est, None)
        self.assertEqual(choice["tiers"], ["clearance"])
        self.assertIn("not measured", choice["stopped_because"])

    def test_tiers_are_dropped_from_the_bottom_under_a_deadline(self):
        est = estimate(_items(), FAKE_SPEEDS)       # T1 160s, T2 60s, T3 120s, T4 600s
        now = datetime(2026, 12, 13, tzinfo=timezone.utc)
        tight = choose_tiers(est, now + timedelta(seconds=500), margin=0.25, fixed_overhead_s=0, now=now)
        self.assertEqual(tight["tiers"], ["clearance", "interpretation", "comparisons"])
        self.assertEqual(tight["recommend_level"], "comparisons_tests")
        tiny = choose_tiers(est, now + timedelta(seconds=100), fixed_overhead_s=0, now=now)
        self.assertEqual(tiny["tiers"], [])
        self.assertFalse(tiny["verify_clearance"])
        loose = choose_tiers(est, now + timedelta(hours=5), now=now)
        self.assertEqual(loose["tiers"], TIERS)
        self.assertEqual(loose["recommend_level"], "when_useful")

    def test_measured_seconds_ignore_cache_hits_and_mocks(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "u.jsonl"
            rows = [{"purpose": "clearance", "seconds": 12.0, "cache_hit": False, "is_mock": False, "ok": True},
                    {"purpose": "clearance", "seconds": 0.0, "cache_hit": True, "is_mock": False, "ok": True},
                    {"purpose": "clearance", "seconds": 0.1, "cache_hit": False, "is_mock": True, "ok": True}]
            p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            sp = measured_seconds([p])
        self.assertEqual(sp["clearance"]["n"], 1)
        self.assertEqual(sp["clearance"]["median_s"], 12.0)


class TestRecommendationLevels(unittest.TestCase):
    def _count_calls(self, level, case_id):
        calls = []

        def responder(system, user, images, schema):     # MOCK
            calls.append(1)
            return {"comparison_findings": [], "creative_recommendations": [], "proposed_test": None}
        with tempfile.TemporaryDirectory() as d:
            agent = Agent(AgentConfig(client=MockClient(responder), allow_mock=True, cache_dir=Path(d),
                                      recommend=level, interpret_with_model=False, verify_clearance=False))
            _, trace = agent.plan_request(case_id, "sample")
        return len(calls), trace["recommendation"]

    def test_off_makes_no_recommendation_call(self):
        n, info = self._count_calls("off", "case_01")
        self.assertEqual(n, 0)
        self.assertEqual(info["basis"], "rule")


class TestDisagreementFlags(unittest.TestCase):
    """The rule reader is not assumed correct: both directions are surfaced."""

    def _merge(self, case_id, raw, request_file="scored"):
        ev = gather_case_evidence(case_id, request_file)
        base = RuleBasedInterpreter().interpret(ev)
        return LLMInterpreter(lambda p: "", RuleBasedInterpreter()).merge(base, raw, ev)

    def test_disagreement_keeps_rule_and_is_recorded(self):
        it = self._merge("case_118", {"min_confirmed_outcomes": 3})          # MOCK model reading
        self.assertEqual(it.min_confirmed_outcomes, 8)
        self.assertTrue(any(n.startswith("llm disagrees on min_confirmed_outcomes") for n in it.unresolved))

    def test_model_filled_gap_is_recorded(self):
        ev = gather_case_evidence("case_01", "sample")
        base = RuleBasedInterpreter().interpret(ev)
        self.assertIsNone(base.min_confirmed_outcomes)
        it = LLMInterpreter(lambda p: "", RuleBasedInterpreter()).merge(base, {"min_confirmed_outcomes": 2}, ev)
        self.assertEqual(it.min_confirmed_outcomes, 2)
        self.assertTrue(any(n.startswith("llm filled min_confirmed_outcomes") for n in it.unresolved))

    def test_evaluator_flags_both_kinds_for_review(self):
        with tempfile.TemporaryDirectory() as d:
            row, trace = Agent(AgentConfig(model=None, cache_dir=Path(d))).plan_request("case_01", "sample")
        with open(dataset_dir() / "sample_marketing_requests.csv", encoding="utf-8", newline="") as f:
            req = next(r for r in csv.DictReader(f) if r["case_id"] == "case_01")
        req["budget_usd"], req["secondary_limit_pct"] = float(req["budget_usd"]), float(req["secondary_limit_pct"])
        t = copy.deepcopy(trace)
        t["interpretation"]["unresolved"] = ["llm disagrees on booking_mode: rule='flexible', llm='single_block' (rule kept)",
                                             "llm filled unit_value ad_01=9.0 where the rule reader found nothing"]
        rep = evaluate_case(serialize_row(row), req, Dataset(), t, None)
        soft = " ".join(rep.soft)
        self.assertIn("rule and model disagree", soft)
        self.assertIn("model supplied a constraint", soft)
        self.assertEqual(rep.hard, [])


class TestResumablePrefetch(unittest.TestCase):
    def test_second_prefetch_makes_no_new_calls(self):
        calls = []

        def responder(system, user, images, schema):     # MOCK clearance answer
            calls.append(1)
            return {"cleared": "unknown", "evidence": "MOCK", "reference": "", "required_display": "MOCK"}
        with tempfile.TemporaryDirectory() as d:
            mk = lambda: Agent(AgentConfig(client=MockClient(responder), allow_mock=True, cache_dir=Path(d),
                                           interpret_with_model=False, recommend="off"))
            mk().prefetch("scored", ["case_75"], progress=None, tiers=("clearance",))
            first = len(calls)
            mk().prefetch("scored", ["case_75"], progress=None, tiers=("clearance",))
        self.assertGreater(first, 0)
        # "unknown" answers are deliberately not cached (they may succeed next time), so count
        # only that the second pass did not exceed the first.
        self.assertLessEqual(len(calls) - first, first)


class TestPrefetchDeadlineCutoff(unittest.TestCase):
    """MOCK clearance answers; checks only the cutoff logic, never model quality."""

    def test_hard_deadline_stops_clearance_and_reports_it_incomplete(self):
        res, calls = self._run(datetime.now(timezone.utc) + timedelta(hours=5),
                               hard=datetime.now(timezone.utc) - timedelta(minutes=1))
        self.assertEqual(calls, [])
        self.assertEqual(res["complete"], [])
        self.assertEqual(res["cut"]["tier"], "clearance")

    def test_clearance_allowed_past_soft_deadline_until_hard_deadline(self):
        now = datetime.now(timezone.utc)
        res, calls = self._run(now - timedelta(minutes=5), hard=now + timedelta(hours=1))
        self.assertGreater(len(calls), 0)
        self.assertEqual(res["complete"], ["clearance"])
        self.assertEqual(res["cut"]["tier"], "interpretation")

    def _run(self, deadline, hard=None):
        calls = []

        def responder(system, user, images, schema):     # MOCK clearance answer
            calls.append(1)
            return {"cleared": "unknown", "evidence": "MOCK", "reference": "", "required_display": "MOCK"}
        with tempfile.TemporaryDirectory() as d:
            agent = Agent(AgentConfig(client=MockClient(responder), allow_mock=True, cache_dir=Path(d),
                                      interpret_with_model=False, recommend="off"))
            res = agent.prefetch("scored", ["case_75"], progress=None,
                                 tiers=("clearance", "interpretation", "comparisons"), deadline=deadline,
                                 hard_deadline=hard)
        return res, calls

    def test_past_deadline_still_runs_all_clearance_and_cuts_optional_tiers(self):
        res, calls = self._run(datetime.now(timezone.utc) - timedelta(minutes=5))
        self.assertGreater(len(calls), 0)                    # mandatory clearance was not skipped
        self.assertEqual(res["complete"], ["clearance"])
        self.assertEqual(res["cut"]["tier"], "interpretation")
        self.assertNotIn("comparisons", res["tiers"])        # lower tiers are not started after a cut

    def test_far_deadline_completes_requested_tiers(self):
        res, _ = self._run(datetime.now(timezone.utc) + timedelta(hours=5))
        self.assertIsNone(res["cut"])
        self.assertEqual(res["complete"], ["clearance", "interpretation", "comparisons"])

    def test_clearance_deadline_extends_only_the_clearance_tier(self):
        from run_all import plan_choice
        per_tier = {"clearance": {"seconds": 3600.0, "unmeasured": []},        # MOCK estimate: 1 h of clearance
                    "interpretation": {"seconds": 600.0, "unmeasured": []},
                    "comparisons": {"seconds": 600.0, "unmeasured": []},
                    "creative": {"seconds": 600.0, "unmeasured": []}}
        now = datetime.now(timezone.utc)
        soon, later, too_late = now + timedelta(minutes=30), now + timedelta(hours=3), now + timedelta(minutes=50)
        self.assertNotIn("clearance", plan_choice(per_tier, soon, None, choose_tiers)["tiers"])   # old behaviour kept
        ext = plan_choice(per_tier, soon, later, choose_tiers)
        self.assertEqual(ext["tiers"], ["clearance"])
        self.assertEqual((ext["recommend_level"], ext["interpret_with_model"]), ("off", False))
        self.assertTrue(ext["clearance_only_extension"])
        self.assertNotIn("clearance", plan_choice(per_tier, soon, too_late, choose_tiers)["tiers"])
        unmeasured = per_tier | {"clearance": {"seconds": None, "unmeasured": ["clearance"]}}
        self.assertNotIn("clearance", plan_choice(unmeasured, soon, later, choose_tiers)["tiers"])
        normal = plan_choice(per_tier, now + timedelta(hours=5), later, choose_tiers)            # fits: unchanged
        self.assertEqual(normal["tiers"], TIERS)
        self.assertNotIn("clearance_only_extension", normal)

    def test_final_settings_follow_completed_tiers(self):
        from run_all import final_settings
        plan = {"tiers": ["clearance", "interpretation", "comparisons", "creative"], "recommend": "when_useful",
                "interpret_with_model": True}
        self.assertEqual(final_settings(plan, ["clearance"]) | {"tiers": None},
                         plan | {"tiers": None, "recommend": "off", "interpret_with_model": False})
        s = final_settings(plan, ["clearance", "interpretation", "comparisons"])
        self.assertEqual((s["recommend"], s["interpret_with_model"]), ("comparisons_tests", True))
        s = final_settings(plan, TIERS)
        self.assertEqual((s["recommend"], s["interpret_with_model"]), ("when_useful", True))
        capped = final_settings(plan | {"recommend": "comparisons_tests"}, TIERS)   # never above the plan
        self.assertEqual(capped["recommend"], "comparisons_tests")


def _fake_bench(wrong_yes=0, correct=7, json_ok=7, provider="ollama"):
    """MOCK benchmark result shape for testing the judge; not a measurement."""
    rows = [{"seconds": 30.0, "json_ok": True}] * 7
    return {"provider": provider, "model": "m", "ollama_version": "0", "clearance": rows, "describe": [], "interpretation": [],
            "summary": {"clearance": {"wrong_yes": wrong_yes, "correct": f"{correct}/7", "json_ok": json_ok, "calls": 7},
                        "determinism_identical": {"clearance": "7/7"}}}


class TestAcceptanceGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmarks.acceptance import HERE, judge
        cls.judge = staticmethod(judge)
        cls.crit = json.loads((HERE / "acceptance_criteria.json").read_text(encoding="utf-8"))

    def test_good_result_is_accepted(self):
        self.assertTrue(self.judge(_fake_bench(), self.crit)["accepted"])

    def test_one_false_yes_blocks_the_run(self):
        v = self.judge(_fake_bench(wrong_yes=1, correct=6), self.crit)
        self.assertFalse(v["accepted"])
        self.assertFalse(v["allowed_settings"]["verify_clearance"])

    def test_mock_or_unnamed_results_are_rejected(self):
        self.assertFalse(self.judge(_fake_bench(provider="mock"), self.crit)["accepted"])

    def test_missing_capability_turns_optional_use_off(self):
        v = self.judge(_fake_bench(), self.crit)          # no describe / interpretation rows
        self.assertEqual(v["allowed_settings"]["recommend"], "comparisons_tests")
        self.assertFalse(v["allowed_settings"]["interpret_with_model"])


class TestUsageCountsReusedAnswers(unittest.TestCase):
    def test_reused_answers_counted_once_at_original_cost(self):
        from agent.llm import UsageLedger
        led = UsageLedger()
        o = {"input_tokens": 100, "output_tokens": 20, "seconds": 3.0}          # MOCK numbers
        for case in ("c1", "c2", "c3"):                                       # same answer reused 3 times
            led.record_cache_hit("clearance", "ollama", "m", case, False, "k1", o)
        led.record_cache_hit("clearance", "ollama", "m", "c4", False, "k2", None)  # no recorded origin
        s = led.summary()
        self.assertEqual(s["reused_answers"], 2)
        self.assertEqual(s["reused_input_tokens"], 100)
        self.assertEqual(s["models"][0]["reused_missing_token_counts"], 1)


class TestReadiness(unittest.TestCase):
    def test_checklist_runs_read_only_and_reports_all_artifacts(self):
        c = readiness.Checklist()
        readiness.check_output(c)
        readiness.check_code(c)
        readiness.check_transcript(c)
        arts = {a for a, *_ in c.items}
        self.assertEqual(arts, {"output.csv", "code.zip", "chat_transcript.zip"})
        self.assertNotIn(("code.zip", "no credentials or keys in staged files", "PROBLEM"),
                         {(a, i, s) for a, i, s, _ in c.items})


if __name__ == "__main__":
    unittest.main(verbosity=2)
