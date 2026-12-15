"""Guards that keep benchmark answers and mocks out of production decisions.

* No production module (agent/, planner/, tools/, main.py, evaluation/main.py)
  may reference the benchmark package or its ground-truth file.
* The benchmark writes model answers only to a temporary cache, never to the
  production cache that the scored run reads.
* No production module may import the mock client except through the
  explicit ``allow_mock`` path (tests only).
* Planner / agent code contains no hardcoded case IDs.
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
PRODUCTION = [p for d in ("agent", "planner", "tools") for p in (CODE / d).rglob("*.py")] + \
             [CODE / "main.py", CODE / "evaluation" / "main.py"]


class TestSeparation(unittest.TestCase):
    def test_production_never_reads_benchmark_answers(self):
        for p in PRODUCTION:
            text = p.read_text(encoding="utf-8")
            for bad in ("ground_truth", "benchmarks"):
                self.assertNotIn(bad, text, f"{p.relative_to(CODE)} references {bad}")

    def test_workflow_reads_only_the_acceptance_verdict(self):
        src = (CODE / "run_all.py").read_text(encoding="utf-8")
        self.assertNotIn("ground_truth", src)
        self.assertNotIn("MockClient", src)
        acc = (CODE / "benchmarks" / "acceptance.py").read_text(encoding="utf-8")
        self.assertNotIn("ground_truth", acc)          # judges summary numbers, never re-reads the answers

    def test_dev_transcript_and_scored_traces_stay_apart(self):
        from submit.package import _excluded
        for p in ("log.txt", "agent-trace/claude-code/s.jsonl", "cache/x.json", "runs/a/traces/case_1.json",
                  "output.csv", "x.zip"):
            self.assertTrue(_excluded(Path(p)), p)
        self.assertFalse(_excluded(Path("evaluation/traces/case_1.json")))
        self.assertFalse(_excluded(Path("evaluation/traces/_usage.jsonl")))

    def test_benchmark_uses_a_temporary_cache(self):
        src = (CODE / "benchmarks" / "run_benchmark.py").read_text(encoding="utf-8")
        self.assertIn("tempfile.TemporaryDirectory()", src)
        self.assertNotIn("DEFAULT_CACHE_DIR", src)

    def test_no_hardcoded_case_ids_in_decision_code(self):
        pat = re.compile(r"[\"']case_\d+[\"']")
        for p in PRODUCTION:
            if p.parent.name in ("agent", "planner") or p.name == "main.py":
                hits = pat.findall(p.read_text(encoding="utf-8"))
                self.assertEqual(hits, [], f"{p.relative_to(CODE)} hardcodes {hits}")

    def test_mock_client_only_reachable_with_allow_mock(self):
        for p in PRODUCTION:
            text = p.read_text(encoding="utf-8")
            if p.name != "llm.py":
                self.assertNotIn("MockClient(", text, f"{p.relative_to(CODE)} constructs a mock client")


if __name__ == "__main__":
    unittest.main(verbosity=2)
