"""One command, resumable, end to end. It stops and reports instead of guessing.

    python code/run_all.py --deadline 2026-12-14T12:00+05:00             # everything up to the approval stop
    python code/run_all.py --deadline ... --approve-final                 # also the final scored run
    python code/run_all.py --approve-final --package                      # then build the upload files (no upload)

Stages (state in runs/workflow/state.json, report in runs/workflow/report.md):

  1 preflight   Python, dataset files, FFmpeg, Ollama server, model installed
  2 tests       full unit-test suite
  3 benchmark   real model on hand-annotated assets (skipped if a current result exists)
  4 acceptance  fixed criteria (benchmarks/acceptance_criteria.json). REJECTED -> STOP
  5 sample      37 sample requests with the real model (recommendation wording off), evaluated. Any FAIL -> STOP.
                Also measures real recommendation-call speed for the estimate.
  6 plan        deadline-aware choice of model tiers from measured speeds
  7 prefetch    fill caches tier by tier (clearance first). Resumable. The deadline cuts optional tiers only;
                the final run then uses just the tiers that completed (clearance is never cut)
  8 approval    STOP here unless --approve-final was given by the person running it
  9 final       python code/main.py --submission -> output.csv, traces, usage_report.md
 10 evaluate    evaluator over the scored output -> code/evaluation/evaluation.md
 11 readiness   read-only submission checklist
 12 package     (only with --package) build code.zip and chat_transcript.zip locally; never uploads

There is no mock path: every model stage talks to the real Ollama client, and a
missing or failing model stops the workflow with the reason. Rerunning the
command resumes: finished stages are skipped and model answers come from cache.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

STATE_DIR = ROOT / "runs" / "workflow"
STATE = STATE_DIR / "state.json"
REPORT = STATE_DIR / "report.md"
BENCH = ROOT / "runs" / "benchmark"
LEVELS = ["off", "comparisons_tests", "when_useful", "always"]
PY = [sys.executable, "-X", "utf8"]


class Stop(Exception):
    """A stage found a problem the person must look at."""


def plan_choice(per_tier: dict, deadline, clearance_deadline, chooser) -> dict:
    """Tier choice for the run. If even the mandatory clearance tier does not fit before ``deadline``
    but does fit before the later ``clearance_deadline``, run clearance alone (every optional tier
    off). Otherwise the normal choice is returned (and the caller stops if clearance is missing)."""
    choice = chooser(per_tier, deadline)
    if "clearance" in choice["tiers"] or clearance_deadline is None:
        return choice
    ext = chooser({t: per_tier[t] if t == "clearance" else {"seconds": None, "unmeasured": ["skipped"]}
                   for t in per_tier}, clearance_deadline)
    if "clearance" not in ext["tiers"]:
        return choice | {"stopped_because": f"{choice['stopped_because']}; also not before the clearance "
                                            f"deadline ({ext['stopped_because']})"}
    return ext | {"tiers": ["clearance"], "recommend_level": "off", "interpret_with_model": False,
                  "clearance_only_extension": True,
                  "stopped_because": f"{choice['stopped_because']}; clearance alone fits before the clearance deadline"}


def final_settings(plan_settings: dict, complete: list[str]) -> dict:
    """Final-run settings limited to the tiers the prefetch actually completed.

    interpretation complete -> model cross-check on; comparisons complete -> comparisons_tests;
    creative complete as well -> when_useful. Never raises a level above the plan's choice."""
    level = "off"
    if "comparisons" in complete:
        level = "when_useful" if "creative" in complete else "comparisons_tests"
    level = LEVELS[min(LEVELS.index(level), LEVELS.index(plan_settings["recommend"]))]
    return plan_settings | {"recommend": level,
                            "interpret_with_model": plan_settings["interpret_with_model"] and "interpretation" in complete}


class Workflow:
    def __init__(self, args):
        self.args = args
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        self.state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() and not args.restart else {}
        self.log: list[str] = []

    # ------------------------------------------------------------ helpers
    def say(self, msg: str):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.log.append(line)

    def save(self):
        STATE.write_text(json.dumps(self.state, indent=1, default=str), encoding="utf-8")

    def done(self, stage: str) -> bool:
        return self.state.get(stage, {}).get("status") == "done"

    def mark(self, stage: str, status: str, **info):
        self.state[stage] = {"status": status, "at": datetime.now().isoformat(timespec="seconds")} | info
        self.save()

    def run(self, cmd: list[str], timeout: float | None = None) -> int:
        self.say("$ " + " ".join(str(c) for c in cmd[2:] if c))
        return subprocess.run([str(c) for c in cmd], cwd=ROOT, timeout=timeout).returncode

    # ------------------------------------------------------------- stages
    def preflight(self):
        from main import check
        from tools.db import dataset_dir
        need = ["marketing_requests.csv", "sample_marketing_requests.csv", "ads.sqlite", "delivery_report.sqlite",
                "outcome_reports.sqlite", "secondary_reports.sqlite", "case_scopes.sqlite", "ad_limits.sqlite",
                "ab_tests.sqlite", "video_segment_metrics.sqlite", "media", "campaign_briefs"]
        missing = [n for n in need if not (dataset_dir() / n).exists()]
        if missing:
            raise Stop(f"dataset files missing: {missing}")
        c = check(self.args.model)
        self.say(f"ollama server={c['ollama_server']} version={c['ollama_version']} model_installed={c['model_installed']} "
                 f"ffmpeg_ready={c['ffmpeg_ready']}")
        if c["ollama_server"] is not True:
            raise Stop("Ollama server is not reachable. Start Ollama, then rerun.")
        if not c["model_installed"]:
            raise Stop(f"model {self.args.model} is not installed. Run: ollama pull {self.args.model}")
        if not c["ffmpeg_ready"]:
            raise Stop("FFmpeg is not available; video frames cannot be extracted.")
        self.mark("preflight", "done", check=c)

    def tests(self):
        if self.run(PY + ["-m", "unittest", "discover", "-s", "code/tests"]) != 0:
            raise Stop("unit tests failed; fix them before any model run")
        self.mark("tests", "done")

    def benchmark(self):
        res = BENCH / "benchmark_results.json"
        current = False
        if res.exists() and not self.args.rebenchmark:
            r = json.loads(res.read_text(encoding="utf-8"))
            current = r.get("model") == self.args.model and r.get("provider") == "ollama"
        if current:
            self.say(f"benchmark: using existing real results {res}")
        elif self.run(PY + ["code/benchmarks/run_benchmark.py", "--model", self.args.model]) != 0:
            raise Stop("benchmark could not run (see output above)")
        self.mark("benchmark", "done")

    def acceptance(self):
        rc = self.run(PY + ["code/benchmarks/acceptance.py"])
        acc = BENCH / "acceptance.json"
        if rc == 2 or not acc.exists():
            raise Stop("no real benchmark results to judge")
        v = json.loads(acc.read_text(encoding="utf-8"))
        if not v["accepted"]:
            failed = [c["name"] for c in v["checks"] if c["group"] == "blocking" and not c["ok"]]
            self.mark("acceptance", "rejected", failed=failed)
            raise Stop(f"benchmark REJECTED on {failed}. The final run is blocked. Options: improve prompts/frames, "
                       "or ask for approval to try the larger model.")
        self.mark("acceptance", "done", allowed=v["allowed_settings"], capabilities=v["capabilities"])

    def allowed(self) -> dict:
        return self.state["acceptance"]["allowed"]

    def sample(self):
        a = self.allowed()
        out = ROOT / "runs" / "sample_model" / "output.csv"
        # Optional recommendation wording is off here (approved 2026-12-13): the samples contain no
        # clearance items, and the frame-heavy creative calls would use the time the mandatory scored
        # clearance tier needs. The samples still exercise the model interpreter and the full contract.
        cmd = PY + ["code/main.py", "--requests", "sample", "--label", "sample_model", "--output", out,
                    "--model", self.args.model, "--recommend", "off"]
        if not a["interpret_with_model"]:
            cmd.append("--no-interpret-model")
        if self.run(cmd) != 0:
            raise Stop("sample run with the model had failed cases")
        js = ROOT / "runs" / "sample_model" / "evaluation.json"
        self.run(PY + ["code/evaluation/main.py", "--requests", "sample", "--output", out,
                       "--traces", ROOT / "runs" / "sample_model" / "traces",
                       "--report", ROOT / "runs" / "sample_model" / "evaluation.md", "--json", js])
        ev = json.loads(js.read_text(encoding="utf-8"))
        counts = ev.get("verdicts") or ev.get("counts") or {}
        self.say(f"sample evaluation: {counts}")
        if counts.get("FAIL", 0):
            raise Stop(f"{counts['FAIL']} sample cases FAIL with the model; see runs/sample_model/evaluation.md")
        self.mark("sample", "done", verdicts=counts)

    def plan(self):
        from agent.cache import DEFAULT_CACHE_DIR
        from agent.creative import CreativeService
        from agent.schedule import choose_tiers, estimate, measured_seconds, plan_workload, render_plan

        class NameOnly:
            provider, model = "ollama", self.args.model

            def is_available(self):
                return False

        items = plan_workload("scored", CreativeService(NameOnly(), DEFAULT_CACHE_DIR), DEFAULT_CACHE_DIR)
        ledgers = [p for p in (ROOT / "runs" / "sample_model" / "traces" / "_usage.jsonl",
                               ROOT / "runs" / "prefetch" / "_usage.jsonl") if p.exists()]
        speeds = measured_seconds(ledgers, BENCH / "benchmark_results.json")
        per_tier = estimate(items, speeds)
        deadline = datetime.fromisoformat(self.args.deadline) if self.args.deadline else None
        cl_deadline = datetime.fromisoformat(self.args.clearance_deadline) if self.args.clearance_deadline else None
        choice = plan_choice(per_tier, deadline, cl_deadline, choose_tiers)
        self.say("\n" + render_plan(per_tier, choice, speeds))
        if choice.get("clearance_only_extension"):
            self.say(f"clearance does not fit before {self.args.deadline}; running ONLY the mandatory clearance tier, "
                     f"which fits before the clearance deadline {self.args.clearance_deadline}")
        if "clearance" not in choice["tiers"]:
            raise Stop(f"the mandatory clearance tier does not fit or is unmeasured ({choice['stopped_because']}). "
                       "Move the deadline or reduce scope; the workflow will not skip clearance silently.")
        a = self.allowed()
        recommend = LEVELS[min(LEVELS.index(choice["recommend_level"]), LEVELS.index(a["recommend"]))]
        settings = {"tiers": choice["tiers"], "recommend": recommend,
                    "interpret_with_model": choice["interpret_with_model"] and a["interpret_with_model"],
                    "estimated_minutes": round(choice["estimated_seconds"] / 60, 1)}
        self.mark("plan", "done", settings=settings, per_tier=per_tier, speeds=speeds)

    def prefetch(self):
        s = self.state["plan"]["settings"]
        tiers = [t for t in s["tiers"] if t != "interpretation" or s["interpret_with_model"]]
        cmd = PY + ["code/main.py", "--prefetch", "--requests", "scored", "--model", self.args.model,
                    "--tiers", ",".join(tiers), "--recommend", s["recommend"]]
        if not s["interpret_with_model"]:
            cmd.append("--no-interpret-model")
        if self.args.deadline:
            cmd += ["--deadline", self.args.deadline]     # cuts optional tiers only
        if self.args.clearance_deadline:
            cmd += ["--hard-deadline", self.args.clearance_deadline]   # absolute end of model work, clearance included
        res_path = ROOT / "runs" / "prefetch" / "_result.json"
        res_path.unlink(missing_ok=True)
        if self.run(cmd) != 0:
            raise Stop("prefetch stopped with an error; rerun the command to resume from the cache")
        res = json.loads(res_path.read_text(encoding="utf-8"))
        if "clearance" not in res.get("complete", []):
            cut = res.get("cut") or {}
            self.mark("prefetch", "clearance_incomplete", cut=cut)
            raise Stop(f"the mandatory clearance tier did not finish before the hard model deadline "
                       f"({cut.get('done')}/{cut.get('of')} requests checked; {cut.get('reason')}). No output.csv was "
                       "made. Answers so far are cached. Options: the rule-only fallback in runs/fallback-rule-only/ "
                       "(not AI), or a later --clearance-deadline if time remains.")
        final = final_settings(s, res["complete"])
        if res.get("cut"):
            self.say(f"prefetch deadline cutoff: {res['cut']}; final run settings reduced to {final}")
        self.mark("prefetch", "done", tiers=tiers, complete=res["complete"], cut=res.get("cut"), final_settings=final)

    def approval(self):
        if not self.args.approve_final:
            s = self.state["plan"]["settings"]
            raise Stop("READY FOR REVIEW. Benchmark accepted, sample run evaluated, caches filled. "
                       f"Final run settings: {s}. Review runs/benchmark/ and runs/sample_model/evaluation.md, "
                       "then rerun with --approve-final to make output.csv.")
        self.mark("approval", "done", approved_by_flag=True)

    def final(self):
        # settings after the prefetch: a tier cut by the deadline is left off, so nothing runs live
        s = self.state["prefetch"].get("final_settings") or self.state["plan"]["settings"]
        cmd = PY + ["code/main.py", "--submission", "--output", "output.csv", "--model", self.args.model,
                    "--recommend", s["recommend"]]
        if not s["interpret_with_model"]:
            cmd.append("--no-interpret-model")
        rc = self.run(cmd)
        if rc != 0:
            raise Stop(f"final run exited with {rc}; output.csv must not be patched. Fix the cause and rerun.")
        self.mark("final", "done")

    def evaluate(self):
        js = ROOT / "runs" / "workflow" / "scored_evaluation.json"
        self.run(PY + ["code/evaluation/main.py", "--requests", "scored", "--output", "output.csv",
                       "--traces", "code/evaluation/traces", "--report", "code/evaluation/evaluation.md", "--json", js])
        ev = json.loads(js.read_text(encoding="utf-8"))
        counts = ev.get("verdicts") or ev.get("counts") or {}
        self.say(f"scored evaluation: {counts}")
        self.mark("evaluate", "done", verdicts=counts)
        if counts.get("FAIL", 0):
            raise Stop(f"{counts['FAIL']} scored cases FAIL; review code/evaluation/evaluation.md before packaging")

    def readiness(self):
        rc = self.run(PY + ["code/evaluation/readiness.py", "--report", STATE_DIR / "readiness.md"])
        self.mark("readiness", "done" if rc == 0 else "incomplete")

    def package(self):
        rc = self.run(PY + ["code/submit/package.py", "--all"])
        self.mark("package", "done" if rc == 0 else "problems")
        if rc != 0:
            raise Stop("packaging reported problems (see above); nothing was uploaded")

    # -------------------------------------------------------------- driver
    def go(self) -> int:
        order = [("preflight", True), ("tests", True), ("benchmark", False), ("acceptance", True),
                 ("sample", False), ("plan", True), ("prefetch", False), ("approval", True),
                 ("final", False), ("evaluate", False), ("readiness", True)]
        if self.args.package:
            order.append(("package", True))
        t0 = time.perf_counter()
        status = 0
        try:
            for stage, always in order:
                if not always and self.done(stage):
                    self.say(f"== {stage}: already done (resume)")
                    continue
                self.say(f"== {stage}")
                getattr(self, stage)()
            self.say("workflow complete. Nothing was uploaded.")
        except Stop as e:
            self.say(f"STOPPED: {e}")
            status = 1 if "READY FOR REVIEW" not in str(e) else 0
        finally:
            self.write_report(time.perf_counter() - t0)
        return status

    def write_report(self, secs: float):
        lines = ["# Workflow report", "", f"Run at {datetime.now().isoformat(timespec='seconds')}, {secs / 60:.1f} min.", "",
                 "| Stage | Status | When |", "| --- | --- | --- |"]
        for k, v in self.state.items():
            lines.append(f"| {k} | {v.get('status')} | {v.get('at')} |")
        lines += ["", "## Log", "", "```text", *self.log, "```", ""]
        REPORT.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main(argv=None) -> int:
    from agent.llm import DEFAULT_VISION_MODEL
    ap = argparse.ArgumentParser(description="Resumable end-to-end workflow (stops for review before the final run)")
    ap.add_argument("--model", default=DEFAULT_VISION_MODEL)
    ap.add_argument("--deadline", help="ISO time the model work must finish by")
    ap.add_argument("--clearance-deadline",
                    help="hard end of ALL model work (clearance included). If clearance does not fit before --deadline, "
                         "clearance runs ALONE if it fits by this; if it does not finish by this, the run stops")
    ap.add_argument("--approve-final", action="store_true", help="the person running this approves the final scored run")
    ap.add_argument("--package", action="store_true", help="build code.zip and chat_transcript.zip locally (no upload)")
    ap.add_argument("--rebenchmark", action="store_true")
    ap.add_argument("--restart", action="store_true", help="forget stage state (caches are kept)")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    return Workflow(args).go()


if __name__ == "__main__":
    raise SystemExit(main())
