"""Tests for the Phase 3B infrastructure.

MOCK NOTICE: tests that need model answers use ``MockClient`` with canned
JSON. Those answers are test fixtures, not AI analysis. They exercise the
plumbing (caching, gating, validation, refusal rules) and are never written to
the repository's cache, traces or output.csv (everything goes to temp dirs).

Run:  python -m unittest discover -s code/tests -v
"""

from __future__ import annotations

import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import prompts  # noqa: E402
from agent.api import Agent, AgentConfig  # noqa: E402
from agent.cache import JsonCache, make_key  # noqa: E402
from agent.clearance import ClearanceVerifier  # noqa: E402
from agent.creative import CreativeService  # noqa: E402
from agent.llm import MockClient, OllamaClient, UsageLedger, parse_json_reply  # noqa: E402
from agent.media import ffmpeg_available, label, mp4_duration, plan_timestamps  # noqa: E402
from agent.usage_report import render  # noqa: E402
from agent.writer import OUTPUT_COLUMNS, analyzed_comparison, serialize_row  # noqa: E402
from evaluation.main import Dataset, evaluate, evaluate_case  # noqa: E402
from planner.engine import plan_case  # noqa: E402
from tools.db import REPO_ROOT, dataset_dir  # noqa: E402
from tools.evidence import gather_case_evidence  # noqa: E402

CLEARANCE_CASE = "case_75"     # two ads, each with a signed "artwork must show ..." condition


def mock_clearance(answer: str):
    """MOCK: always answers the clearance question with ``answer``."""
    def responder(system, user, images, schema):
        return {"cleared": answer, "evidence": f"MOCK fixture says {answer}", "reference": "image 1",
                "required_display": "MOCK"}
    return MockClient(responder)


class NoMedia(CreativeService):
    """Skips frame extraction so clearance tests do not depend on FFmpeg."""
    def media_inputs(self, ad, segments_ms=None):
        return []


class TestLLMPlumbing(unittest.TestCase):
    def test_parse_json_reply_tolerates_fences(self):
        self.assertEqual(parse_json_reply('```json\n{"cleared": "yes"}\n```'), {"cleared": "yes"})
        with self.assertRaises(ValueError):
            parse_json_reply("no json here")

    def test_ollama_unreachable_is_reported_not_raised(self):
        client = OllamaClient("qwen3-vl:4b-instruct", host="http://127.0.0.1:9")
        self.assertFalse(client.is_available())
        self.assertIsNone(client.server_version())

    def test_mock_usage_has_no_invented_tokens(self):
        led = UsageLedger()
        reply = mock_clearance("yes").chat("s", "u")
        led.record_reply(reply, "clearance", "case_x")
        s = led.summary()
        self.assertTrue(s["any_mock"])
        self.assertEqual(s["models"][0]["calls_missing_token_counts"], 1)
        self.assertEqual(s["total_input_tokens"], 0)
        self.assertIn("MOCK RUN", render(led, 1, 1.0, "test"))

    def test_schemas_are_valid_json(self):
        for sch in (prompts.CREATIVE_ANALYSIS_SCHEMA, prompts.CLEARANCE_SCHEMA, prompts.RECOMMENDATION_SCHEMA):
            json.dumps(sch)


class TestCacheAndMedia(unittest.TestCase):
    def test_cache_roundtrip_and_key_sensitivity(self):
        with tempfile.TemporaryDirectory() as d:
            c = JsonCache(Path(d), "t")
            k1, k2 = make_key("a", "model", "p1"), make_key("a", "model", "p2")
            self.assertNotEqual(k1, k2)
            self.assertIsNone(c.get(k1))
            c.put(k1, {"x": 1})
            self.assertEqual(c.get(k1), {"x": 1})
            self.assertEqual((c.hits, c.misses), (1, 1))

    def test_timestamps_cover_segment_windows_and_are_capped(self):
        ts = plan_timestamps(20.0, [(0, 3000), (3000, 4000)], every_s=3.0, max_frames=6)
        self.assertLessEqual(len(ts), 6)
        self.assertTrue(any(3.0 <= t <= 4.0 for t in ts))          # inside 00:03-00:04
        self.assertEqual(label(3.5), "00:03.5")
        self.assertEqual(label(63), "01:03")

    def test_mp4_duration_without_ffmpeg(self):
        video = next(p for p in (dataset_dir() / "media").rglob("*.mp4"))
        dur = mp4_duration(video)
        self.assertTrue(dur and 0 < dur < 120)

    @unittest.skipUnless(ffmpeg_available(), "FFmpeg not installed yet")
    def test_extract_frames(self):
        from agent.media import extract_frames
        video = next(p for p in (dataset_dir() / "media").rglob("*.mp4"))
        with tempfile.TemporaryDirectory() as d:
            frames = extract_frames(video, [0.5, 1.0], Path(d))
            self.assertEqual([f["ref"] for f in frames], ["00:00.5", "00:01"])
            self.assertTrue(all(f["path"].stat().st_size > 0 for f in frames))


class TestClearanceGate(unittest.TestCase):
    def _plan(self, client=None, allow_mock=True):
        with tempfile.TemporaryDirectory() as d:
            ev = gather_case_evidence(CLEARANCE_CASE, "scored")
            if client is None:
                return plan_case(CLEARANCE_CASE, evidence=ev)
            svc = NoMedia(client, Path(d), UsageLedger())
            return plan_case(CLEARANCE_CASE, evidence=ev, clearance=ClearanceVerifier(svc, allow_mock=allow_mock))

    def test_unverified_condition_is_not_funded(self):
        p = self._plan()
        statuses = {c["status"] for c in p["candidates"] if c["creative_checks"]}
        self.assertEqual(statuses, {"creative_unverified"})
        self.assertEqual(p["allocations"], [])
        self.assertEqual(p["checks"], [])

    def test_mock_yes_unlocks_only_when_mocks_are_allowed(self):
        p = self._plan(mock_clearance("yes"), allow_mock=True)          # MOCK verdicts
        self.assertTrue(p["allocations"])
        self.assertEqual(p["checks"], [])
        p2 = self._plan(mock_clearance("yes"), allow_mock=False)        # mock refused
        self.assertEqual(p2["allocations"], [])

    def test_mock_no_and_unknown_never_pass(self):
        for ans, status in (("no", "creative_not_cleared"), ("unknown", "creative_unverified")):
            p = self._plan(mock_clearance(ans))
            self.assertEqual({c["status"] for c in p["candidates"] if c["creative_checks"]}, {status})
            self.assertEqual(p["allocations"], [])

    def test_verdicts_are_cached(self):
        with tempfile.TemporaryDirectory() as d:
            client = mock_clearance("yes")
            ev = gather_case_evidence(CLEARANCE_CASE, "scored")
            for _ in range(2):
                svc = NoMedia(client, Path(d), UsageLedger())
                plan_case(CLEARANCE_CASE, evidence=copy.deepcopy(ev), clearance=ClearanceVerifier(svc, allow_mock=True))
            first_run_calls = len(client.calls)
            self.assertGreater(first_run_calls, 0)
            svc = NoMedia(client, Path(d), UsageLedger())
            plan_case(CLEARANCE_CASE, evidence=copy.deepcopy(ev), clearance=ClearanceVerifier(svc, allow_mock=True))
            self.assertEqual(len(client.calls), first_run_calls)          # third run: all cache hits


class TestAgentAndWriter(unittest.TestCase):
    def test_mock_requires_explicit_permission(self):
        with self.assertRaises(ValueError):
            Agent(AgentConfig(client=mock_clearance("yes")))

    def test_mock_run_cannot_write_submission_file(self):
        with tempfile.TemporaryDirectory() as d:
            agent = Agent(AgentConfig(client=mock_clearance("yes"), allow_mock=True, cache_dir=Path(d)))
            with self.assertRaises(RuntimeError):
                agent.run("sample", REPO_ROOT / "output.csv", ["case_01"])

    def test_no_model_row_has_contract_columns_and_compact_json(self):
        with tempfile.TemporaryDirectory() as d:
            agent = Agent(AgentConfig(model=None, cache_dir=Path(d)))
            row, trace = agent.plan_request("case_01", "sample")
            ser = serialize_row(row)
            self.assertEqual(list(ser), OUTPUT_COLUMNS)
            for col in OUTPUT_COLUMNS:
                if col.endswith("_json"):
                    self.assertNotIn("\n", ser[col])
                    self.assertIsInstance(json.loads(ser[col]), list)
            self.assertEqual(trace["recommendation"]["basis"], "rule")
            self.assertFalse(trace["model"]["available"])

    def test_mock_recommendations_are_validated_and_labeled(self):
        """MOCK: one valid suggestion, one citing an unknown ad, one citing an unknown source."""
        def responder(system, user, images, schema):
            if "creative_recommendations" in json.dumps(schema or {}):
                return {"creative_recommendations": [
                    {"ad_variant_id": "ad_13", "element": "video opening", "proposed_change": "MOCK open on phone shot",
                     "reference": "00:03", "reason": "MOCK", "source_id": "video-segment_02"},
                    {"ad_variant_id": "ad_999", "element": "x", "proposed_change": "MOCK", "reason": "MOCK", "source_id": "ad_13"},
                    {"ad_variant_id": "ad_12", "element": "x", "proposed_change": "MOCK", "reason": "MOCK", "source_id": "made-up_1"}],
                    "proposed_test": {"arms": ["A", "B"], "varied": ["opening"], "held_fixed": ["audience"],
                                      "decision_rule": "MOCK rule"}}
            return {"frames": [], "summary": "MOCK description"}
        with tempfile.TemporaryDirectory() as d:
            agent = Agent(AgentConfig(client=MockClient(responder), allow_mock=True, cache_dir=Path(d)))
            row, trace = agent.plan_request("case_01", "sample")
        self.assertEqual([r["ad_variant_id"] for r in row["creative_recommendations_json"]], ["ad_13"])
        self.assertEqual(len(trace["recommendation"]["problems"]), 2)
        self.assertTrue(trace["recommendation"]["is_mock"])
        self.assertTrue(trace["model"]["is_mock"])                       # evaluator will FAIL such rows

    def test_analyzed_comparison_numbers_come_from_records(self):
        ev = gather_case_evidence("case_01", "sample")
        ads = {a["ad_id"]: a for a in ev["campaign_ads"]}
        comp, refs = analyzed_comparison(ev["comparisons"][0], ev["request"], ads)
        self.assertEqual(comp["arms"], ["arm_01", "arm_02"])
        self.assertIn("$6 each", comp["finding"])
        self.assertIn("12% (3/25) misses", comp["finding"])
        self.assertIn("audience", comp["held_fixed"])
        self.assertIn("secondary-report_02", {r["source_id"] for r in refs})


class TestEvaluatorCatchesErrors(unittest.TestCase):
    """Mutation tests: a correct row passes; deliberately broken rows fail."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        agent = Agent(AgentConfig(model=None, cache_dir=Path(cls.tmp.name)))
        cls.row, cls.trace = agent.plan_request("case_01", "sample")
        with open(dataset_dir() / "sample_marketing_requests.csv", encoding="utf-8", newline="") as f:
            cls.req = next(r for r in csv.DictReader(f) if r["case_id"] == "case_01")
        cls.req["budget_usd"] = float(cls.req["budget_usd"])
        cls.req["secondary_limit_pct"] = float(cls.req["secondary_limit_pct"])
        cls.ds = Dataset()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _eval(self, row, trace=None):
        return evaluate_case(serialize_row(row), self.req, self.ds, trace or self.trace, None)

    def test_correct_row_has_no_hard_issues(self):
        self.assertEqual(self._eval(self.row).hard, [])

    def test_over_budget_fails(self):
        r = copy.deepcopy(self.row)
        r["allocations_json"][0]["allocation_usd"] += 500
        self.assertTrue(any("[budget]" in h for h in self._eval(r).hard))

    def test_citing_a_future_report_fails(self):
        r = copy.deepcopy(self.row)
        future = next(x for x in self.ds.outcomes.values() if x["reported_on"] > self.req["as_of"])
        r["evidence_refs_json"].append({"source_id": future["report_id"], "detail": "MUTATION"})
        self.assertTrue(any("[cutoff]" in h or "[evidence]" in h for h in self._eval(r).hard))

    def test_wrong_secondary_value_fails(self):
        r = copy.deepcopy(self.row)
        r["decision_metrics_json"][0]["secondary"]["value"] += 1.5
        self.assertTrue(any("[calculation]" in h for h in self._eval(r).hard))

    def test_scope_from_another_case_fails(self):
        r = copy.deepcopy(self.row)
        bad = next(s for s, x in self.ds.scopes.items() if x["case_id"] not in (None, "case_01"))
        r["allocations_json"][0]["scope"]["scope_id"] = bad
        self.assertTrue(any("[eligibility]" in h for h in self._eval(r).hard))

    def test_mock_trace_fails_integrity(self):
        t = copy.deepcopy(self.trace)
        t["model"]["is_mock"] = True
        self.assertTrue(any("[integrity]" in h for h in self._eval(self.row, t).hard))

    def test_funded_unverified_clearance_fails(self):
        t = copy.deepcopy(self.trace)
        a = self.row["allocations_json"][0]
        cand = next(c for c in t["candidates"] if (c["ad_id"], c["scope_id"]) == (a["ad_variant_id"], a["scope"]["scope_id"]))
        cand["creative_checks"] = [{"text": "MUTATION condition", "satisfied": None, "verified_by": None}]
        self.assertTrue(any("[clearance]" in h for h in self._eval(self.row, t).hard))

    def test_file_level_checks(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "out.csv"
            with p.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
                w.writeheader()
                w.writerow(serialize_row(self.row))
            res = evaluate("sample", p, None)
            self.assertTrue(any("36 requests have no row" in i for i in res["file_issues"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
