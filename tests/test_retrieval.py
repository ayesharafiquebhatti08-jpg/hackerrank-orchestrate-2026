"""Tests for the evidence retrieval tools, using three sample requests.

Uses only the standard library (``unittest``), so no extra installs.
Run from the repository root:

    python -m unittest discover -s code/tests -v

The expected numbers come from the published worked samples
(dataset/sample_output.csv). They are test fixtures, not agent logic: the
tools themselves contain no case-specific values.

Cases chosen to cover different situations:
  case_01  Starbucks  cost_per_outcome, A/B test, video segments, pending report, ad limit
  case_27  Bose       net_value objective with an outcome value per order
  case_03  Target     max_confirmed_outcomes with pending secondary results
"""

from __future__ import annotations

import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import status  # noqa: E402
from tools.ab_tests import get_case_comparisons  # noqa: E402
from tools.briefs import get_brief, list_briefs  # noqa: E402
from tools.creatives import get_ads, get_video_segments  # noqa: E402
from tools.db import _connect  # noqa: E402
from tools.delivery import get_case_deliveries  # noqa: E402
from tools.evidence import gather_case_evidence  # noqa: E402
from tools.outcomes import get_outcomes, resolve_snapshot  # noqa: E402
from tools.requests_tool import get_request, load_requests  # noqa: E402
from tools.scopes import get_ad_limits, get_eligible_scopes  # noqa: E402
from tools.secondary import get_secondary, resolve_secondary  # noqa: E402


def metric(bundle, ad, scope):
    return next(m for m in bundle["metrics"] if m["ad_variant_id"] == ad and m["scope"]["scope_id"] == scope)


class TestRequestsAndBriefs(unittest.TestCase):
    def test_request_files_load(self):
        self.assertEqual(len(load_requests("scored")), 500)
        self.assertEqual(len(load_requests("sample")), 37)

    def test_get_request_parses_numbers(self):
        r = get_request("case_01", "sample")
        self.assertEqual(r["as_of"], "2026-06-05")
        self.assertEqual(r["budget_usd"], 180.0)
        self.assertEqual(r["secondary_limit_pct"], 10.0)

    def test_every_campaign_has_a_brief(self):
        campaigns = {r["campaign_id"] for r in load_requests("scored")}
        self.assertTrue(campaigns <= set(list_briefs()))

    def test_brief_fields(self):
        b = get_brief("campaign_03")
        self.assertEqual(b["total_budget_usd"], 580.0)
        self.assertEqual(b["testing_allowance_usd"], 280.0)
        self.assertIn("first fulfilled in-app order", b["primary_metric"])


class TestCase01Starbucks(unittest.TestCase):
    """Cost per outcome, completed A/B test, video segments and a pending report."""

    @classmethod
    def setUpClass(cls):
        cls.b = gather_case_evidence("case_01", "sample")

    def test_eligible_scopes_and_caps(self):
        caps = {s["scope_id"]: s["max_spend_usd"] for s in get_eligible_scopes("case_01")}
        self.assertEqual(caps, {"scope_29": 110.0, "scope_110": 70.0})

    def test_ad_limit_visible_at_cutoff(self):
        lim = {(l["scope_id"], l["ad_id"]): l for l in get_ad_limits(["scope_110"], "2026-06-05")}
        self.assertEqual(lim[("scope_110", "ad_12")]["max_spend_usd"], 55.0)
        # One day before it was reported, the limit must not be visible.
        self.assertEqual(get_ad_limits(["scope_110"], "2026-06-04"), [])

    def test_metrics_match_worked_sample(self):
        m = metric(self.b, "ad_13", "scope_110")
        self.assertEqual((m["primary"]["value"], m["primary"]["status"]), (6.0, "confirmed"))
        self.assertEqual((m["secondary"]["value"], m["secondary"]["meets_limit"]), (12.0, False))
        m = metric(self.b, "ad_12", "scope_110")
        self.assertEqual((m["primary"]["value"], m["secondary"]["value"]), (9.0, 4.0))

    def test_pending_secondary_hides_future_report(self):
        # Seattle text: a pending row (settles 2026-06-08) is visible at the cutoff;
        # the settled row is reported on 2026-06-08 and must stay hidden.
        m = metric(self.b, "ad_12", "scope_29")
        self.assertEqual(m["secondary"]["status"], "pending")
        self.assertIsNone(m["secondary"]["value"])
        self.assertIsNone(m["secondary"]["meets_limit"])
        self.assertIn("2026-06-08", m["settles_on"])
        later = gather_case_evidence("case_01", "sample")  # same as_of -> same answer (deterministic)
        self.assertEqual(metric(later, "ad_12", "scope_29")["secondary"]["status"], "pending")

    def test_same_delivery_confirmed_after_it_settles(self):
        deliveries = [d for d in get_case_deliveries("case_01", "2026-06-09") if d["delivery_id"] == "delivery_04"]
        sec = get_secondary(deliveries, "2026-06-09", "seven_day_uninstall_rate")["delivery_04"]
        self.assertEqual((sec["status"], sec["value"]), ("confirmed", 0.0))  # a measured zero stays 0

    def test_ab_comparison_both_arms(self):
        comps = {c["comparison_id"]: c for c in self.b["comparisons"]}
        arms = {a["arm_id"]: a["pooled"] for a in comps["ab-test_01"]["arms"]}
        self.assertEqual(arms["arm_01"]["qualifying_outcomes"], 12)
        self.assertEqual(arms["arm_01"]["secondary_value_pct"], 12.0)
        self.assertEqual(arms["arm_02"]["cost_per_outcome_usd"], 9.0)
        self.assertTrue(arms["arm_02"]["meets_limit"])

    def test_ab_comparison_hidden_before_report_date(self):
        ids = [d["delivery_id"] for d in self.b["deliveries"]]
        self.assertEqual(get_case_comparisons(ids, "2026-06-02", "first_fulfilled_attributed_app_order",
                                              "seven_day_uninstall_rate"), [])

    def test_video_segment_timestamps(self):
        segs = get_video_segments(["delivery_03"], "2026-06-05")["delivery_03"]
        seg = next(s for s in segs if s["source_id"] == "video-segment_02")
        self.assertEqual(seg["window"], "00:03–00:04")
        self.assertEqual(seg["cta_clicks"], 36)

    def test_creative_formats(self):
        ads = get_ads(["ad_12", "ad_13"])
        self.assertEqual(ads["ad_13"]["format"], "video")
        self.assertEqual(ads["ad_12"]["format"], "text_only")


class TestCase27BoseNetValue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = gather_case_evidence("case_27", "sample")

    def test_net_value_formula(self):
        m = metric(self.b, "ad_126", "scope_26")
        # 19 orders * $42 - $71 spend = $727 (worked sample value)
        self.assertEqual((m["qualifying_outcomes"], m["spend_usd"]), (19, 71.0))
        self.assertEqual(m["primary"], {"name": "net_value", "value": 727.0, "unit": "USD", "status": "confirmed"})
        self.assertEqual(m["secondary"]["value"], 17.39)
        self.assertFalse(m["secondary"]["meets_limit"])

    def test_ineligible_history_is_labelled(self):
        flags = {m["scope"]["scope_id"]: m["scope_eligible"] for m in self.b["metrics"]}
        self.assertTrue(flags["scope_26"])
        self.assertFalse(flags["scope_120"])  # history only: no new money may go there


class TestCase03TargetMaxOutcomes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = gather_case_evidence("case_03", "sample")

    def test_outcome_count_metric(self):
        m = metric(self.b, "ad_08", "scope_50")
        self.assertEqual(m["primary"], {"name": "max_confirmed_outcomes", "value": 26, "unit": "count", "status": "confirmed"})

    def test_pending_secondary_has_no_limit_verdict(self):
        m = metric(self.b, "ad_11", "scope_115")
        self.assertEqual(m["secondary"]["status"], "pending")
        self.assertIsNone(m["secondary"]["meets_limit"])

    def test_nothing_after_cutoff(self):
        as_of = status.to_date(self.b["as_of"])
        for d in self.b["deliveries"]:
            self.assertLessEqual(status.to_date(d["delivery_date"]), as_of)
            for ev in d["funnel"].values():
                self.assertLessEqual(status.to_date(ev["reported_on"]), as_of)


class TestStatusRules(unittest.TestCase):
    """Synthetic rows exercise every status, including ones the samples rarely show."""

    def test_outcome_statuses(self):
        snaps = [
            {"report_id": "r1", "count": None, "reported_on": "2026-01-05", "settles_on": "2026-01-09",
             "stage": "outcome", "measurement_definition": None},
            {"report_id": "r2", "count": 7, "reported_on": "2026-01-09", "settles_on": None,
             "stage": "outcome", "measurement_definition": None},
        ]
        self.assertEqual(resolve_snapshot(snaps, "2026-01-04")["status"], "unavailable")
        self.assertEqual(resolve_snapshot(snaps, "2026-01-06")["status"], "pending")
        got = resolve_snapshot(snaps, "2026-01-10")
        self.assertEqual((got["status"], got["count"], got["superseded_ids"]), ("confirmed", 7, ["r1"]))

    def test_secondary_partial_window_and_zero_denominator(self):
        partial = [{"report_id": "s1", "numerator": 1, "denominator": 20, "window_days": 7,
                    "reported_on": "2026-01-04", "settles_on": None}]
        self.assertEqual(resolve_secondary(partial, "2026-01-01", "2026-01-05")["status"], "partial_window")
        zero = [{**partial[0], "numerator": 0, "denominator": 0, "reported_on": "2026-01-10"}]
        got = resolve_secondary(zero, "2026-01-01", "2026-01-10")
        self.assertEqual((got["status"], got["value"]), ("unavailable", None))

    def test_projected_is_labelled(self):
        self.assertEqual(status.projected(12.5, "linear forecast")["status"], "projected")

    def test_weakest_status_wins(self):
        self.assertEqual(status.weakest(["confirmed", "pending"]), "pending")
        self.assertEqual(status.weakest(["confirmed", "partial_window"]), "partial_window")

    def test_success_event_missing_is_unavailable(self):
        out = get_outcomes(["delivery_01"], "2026-06-05", "event_that_does_not_exist")
        self.assertEqual(out["delivery_01"]["success"]["status"], "unavailable")


class TestDatasetIsReadOnly(unittest.TestCase):
    def test_write_is_refused(self):
        with self.assertRaises(sqlite3.OperationalError):
            _connect("ads").execute("UPDATE ads SET cta = cta WHERE 0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
