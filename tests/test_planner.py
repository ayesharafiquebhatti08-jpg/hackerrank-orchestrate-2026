"""Tests for the Phase 2 planning engine (standard-library unittest).

Expected allocations for sample cases come from dataset/sample_output.csv.
Expected values for scored cases were worked out by hand from the dataset
records (the arithmetic is written next to each assertion); they are test
fixtures only -- the planner contains no case-specific logic.

Run:  python -m unittest discover -s code/tests -v
"""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planner.engine import plan_case  # noqa: E402
from planner.interpretation import LLMInterpreter, RequestInterpretation, UnitValue, validate_interpretation  # noqa: E402
from planner.rule_interpreter import RuleBasedInterpreter, resolve_date  # noqa: E402
from tools.evidence import gather_case_evidence  # noqa: E402


def allocs(plan):
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in plan["allocations"])


class TestSampleBehaviours(unittest.TestCase):
    def test_case01_ad_limit_and_scope_cap(self):
        p = plan_case("case_01", "sample")
        self.assertEqual(allocs(p), [("ad_12", "scope_110", 55), ("ad_13", "scope_29", 110)])
        self.assertEqual(p["unallocated_budget_usd"], 15)
        self.assertEqual(p["checks"], [])

    def test_case16_two_ads_share_one_scope_cap(self):
        # London: ad_69 capped at $30 by stock, ad_70 takes the remaining $45 of the $75 scope cap.
        p = plan_case("case_16", "sample")
        self.assertEqual(allocs(p), [("ad_69", "scope_93", 30), ("ad_70", "scope_121", 89), ("ad_70", "scope_93", 45)])

    def test_case25_greater_equal_passes_exactly_at_floor(self):
        p = plan_case("case_25", "sample")  # 94.0% vs ">= 94" -> passes
        self.assertEqual(allocs(p), [("ad_113", "scope_94", 65)])

    def test_case13_nothing_settled_means_nothing_funded(self):
        p = plan_case("case_13", "sample")
        self.assertEqual(p["allocations"], [])
        self.assertEqual(p["unallocated_budget_usd"], 200)

    def test_case637_test_shortfall_is_separate_from_rollout(self):
        p = plan_case("case_637", "sample")
        self.assertEqual(p["unallocated_budget_usd"], 30)          # rollout only
        t = p["test_feasibility"][0]
        self.assertEqual((t["estimated_cost_usd"], t["available_for_test_usd"], t["fits_budget"], t["shortfall_usd"]),
                         (50, 30, False, 20))

    def test_case27_net_value_metric(self):
        p = plan_case("case_27", "sample")
        row = next(d for d in p["decision_metrics"] if d["ad_variant_id"] == "ad_126" and d["scope"]["scope_id"] == "scope_26")
        self.assertEqual(row["primary"]["value"], 727.0)   # 19 x $42 - $71

    def test_funded_options_always_have_confirmed_passing_secondary(self):
        for cid in ["case_01", "case_02", "case_03", "case_11", "case_14", "case_24"]:
            p = plan_case(cid, "sample")
            cands = {(c["ad_id"], c["scope_id"]): c for c in p["candidates"]}
            for a in p["allocations"]:
                sec = cands[(a["ad_variant_id"], a["scope"]["scope_id"])]["secondary"]
                self.assertEqual((sec["status"], sec["meets_limit"]), ("confirmed", True), cid)


class TestScoredFamilies(unittest.TestCase):
    def test_single_block_max_outcomes(self):
        # ad_41 block $150: floor(150*108/1453.08)=11; ad_42 block $71: floor(71*156/1453.08)=7.
        p = plan_case("case_54", "scored")
        self.assertEqual(allocs(p), [("ad_41", "scope_336", 150)])
        self.assertEqual(p["unallocated_budget_usd"], 10)

    def test_block_that_does_not_fit_is_never_partially_funded(self):
        ev = gather_case_evidence("case_54", "scored")
        ev = copy.deepcopy(ev)
        ev["request"]["budget_usd"] = 100.0     # the $150 block no longer fits
        p = plan_case("case_54", evidence=ev)
        self.assertEqual(allocs(p), [("ad_42", "scope_336", 71)])
        rejected = next(c for c in p["candidates"] if c["ad_id"] == "ad_41")
        self.assertEqual(rejected["status"], "block_does_not_fit")

    def test_net_value_block_with_incentive(self):
        # ad_92: floor(125*221/1480.87)=18 -> 18*(28-2)-125 = 343; ad_93: 24*(18-2)-125 = 259.
        p = plan_case("case_145", "scored")
        self.assertEqual(allocs(p), [("ad_92", "scope_389", 125)])
        proj = {d["ad_variant_id"]: d["projection"] for d in p["decision_metrics"] if "projection" in d}
        self.assertEqual((proj["ad_92"]["projected_net_usd"], proj["ad_92"]["status"]), (343.0, "projected"))

    def test_negative_net_blocks_leave_budget_unallocated(self):
        p = plan_case("case_470", "scored")
        self.assertEqual(p["allocations"], [])
        self.assertEqual(p["unallocated_budget_usd"], 135)

    def test_shared_cap_uses_latest_effective_amount(self):
        # $133 (effective 09-29) replaced by $110 (effective 10-05 <= as_of 10-06): 72 + 38 = 110.
        p = plan_case("case_82", "scored")
        self.assertEqual(allocs(p), [("ad_135", "scope_1381", 72), ("ad_136", "scope_1382", 38)])
        self.assertEqual(p["interpretation"]["shared_caps"][0]["amount_usd"], 110.0)

    def test_minimum_outcomes_rule_is_read(self):
        p = plan_case("case_118", "scored")
        self.assertEqual(p["interpretation"]["min_confirmed_outcomes"], 8)
        self.assertEqual(allocs(p), [("ad_38", "scope_376", 77)])

    def test_test_deadline_from_signed_quote(self):
        # Start Jan 28 (day zero) + ceil(15/18)=1 delivery day + 2 review days = Jan 31.
        t = plan_case("case_88", "scored")["test_feasibility"][0]
        self.assertEqual((t["result_date"], t["fits_deadline"], t["estimated_cost_usd"]), ("2026-01-31", True, 50))


class TestInterpretationInterface(unittest.TestCase):
    def test_validation_drops_unknown_ads(self):
        ev = gather_case_evidence("case_01", "sample")
        it = RequestInterpretation("case_01", unit_values=[UnitValue("ad_999", 5.0)])
        problems = validate_interpretation(it, ev)
        self.assertEqual(it.unit_values, [])
        self.assertTrue(problems)

    def test_llm_adapter_merges_and_validates(self):
        def fake_llm(prompt: str) -> str:
            self.assertIn("as_of", prompt)
            return json.dumps({"min_confirmed_outcomes": 9, "excluded_ads": {"ad_13": "creative names wrong store",
                                                                              "ad_777": "hallucinated"}})
        ev = gather_case_evidence("case_01", "sample")
        p = plan_case("case_01", interpreter=LLMInterpreter(fake_llm, RuleBasedInterpreter()), evidence=ev)
        self.assertEqual(p["interpretation"]["min_confirmed_outcomes"], 9)
        self.assertNotIn("ad_777", p["interpretation"]["excluded_ads"])     # unknown ad rejected
        self.assertNotIn("ad_13", [a["ad_variant_id"] for a in p["allocations"]])
        self.assertEqual(p["checks"], [])

    def test_llm_cannot_override_rules_or_clear_conditions(self):
        # MOCK model answer: tries to change a rule-read value and to mark a condition as satisfied.
        def fake_llm(prompt: str) -> str:
            return json.dumps({"min_confirmed_outcomes": 1, "booking_mode": "single_block",
                               "creative_conditions": [{"text": "MOCK: logo must be visible", "satisfied": True}]})
        ev = gather_case_evidence("case_118", "scored")          # rule reader finds "at least 8"
        p = plan_case("case_118", interpreter=LLMInterpreter(fake_llm, RuleBasedInterpreter()), evidence=ev)
        it = p["interpretation"]
        self.assertEqual(it["min_confirmed_outcomes"], 8)
        self.assertTrue(any("disagrees on min_confirmed_outcomes" in u for u in it["unresolved"]))
        added = [c for c in it["creative_conditions"] if c["text"].startswith("MOCK")]
        self.assertTrue(added and all(c["satisfied"] is None for c in added))
        self.assertEqual(p["allocations"], [])                       # unverified condition blocks funding

    def test_resolve_month_day_dates(self):
        self.assertEqual(resolve_date("January 31", "2026-01-27"), "2026-01-31")
        self.assertEqual(resolve_date("January 3", "2026-12-20"), "2027-01-03")
        self.assertEqual(resolve_date("2026-12-13", "2026-12-09"), "2026-12-13")


if __name__ == "__main__":
    unittest.main(verbosity=2)
