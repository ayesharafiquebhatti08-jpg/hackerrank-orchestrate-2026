"""Entry point: produce output.csv for the marketing requests.

Reproduce the submission (from the repository root):

    python code/main.py --submission --output output.csv

(--submission = full scored run with the model; traces and usage_report.md are
written to code/evaluation/. Without it, runs write traces to runs/<label>/.)

Other useful commands:

    python code/main.py --check                       # is Ollama / the model / FFmpeg ready?
    python code/main.py --prefetch --requests scored  # fill the creative cache first (resumable)
    python code/main.py --requests sample --output runs/sample_output.csv --no-model

Options:
    --model NAME     Ollama vision model (default qwen3-vl:4b-instruct, or $CAMPAIGN_VISION_MODEL)
    --no-model       deterministic planner only: no model calls; clearance conditions stay
                     unverified, so options that need them are not funded
    --cases a,b      only these case IDs
    --label NAME     run label for traces (default: derived from request file)

Mock clients are deliberately not reachable from this command line.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.api import CODE_DIR, Agent, AgentConfig  # noqa: E402
from agent.llm import DEFAULT_VISION_MODEL, OllamaClient  # noqa: E402
from agent.media import ffmpeg_available, find_tool  # noqa: E402


def check(model: str) -> dict:
    client = OllamaClient(model)
    try:
        installed = client.installed_models()
        server = True
    except Exception as e:  # noqa: BLE001
        installed, server = [], f"not reachable ({e.__class__.__name__})"
    return {"ollama_server": server, "ollama_version": client.server_version(), "model": model,
            "model_installed": client.is_available(), "installed_models": installed,
            "ffmpeg": find_tool("ffmpeg"), "ffprobe": find_tool("ffprobe"), "ffmpeg_ready": ffmpeg_available()}


def plan_run(args) -> int:
    """Print the tiered workload and a deadline-aware choice; makes no model calls."""
    from datetime import datetime

    from agent.cache import DEFAULT_CACHE_DIR
    from agent.creative import CreativeService
    from agent.schedule import choose_tiers, estimate, measured_seconds, plan_workload, render_plan

    class _NameOnly:                       # carries the model name for cache keys; never called
        provider, model = "ollama", args.model

        def is_available(self):
            return False

    svc = CreativeService(_NameOnly(), DEFAULT_CACHE_DIR)
    items = plan_workload(args.requests, svc, DEFAULT_CACHE_DIR, args.cases.split(",") if args.cases else None)
    ledgers = [p for p in args.speeds if p.endswith(".jsonl")]
    bench = next((p for p in args.speeds if p.endswith(".json")), None)
    speeds = measured_seconds(ledgers, bench)
    per_tier = estimate(items, speeds)
    deadline = datetime.fromisoformat(args.deadline) if args.deadline else None
    choice = choose_tiers(per_tier, deadline)
    print(render_plan(per_tier, choice, speeds))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Campaign budget agent")
    ap.add_argument("--requests", choices=["scored", "sample"], default="scored")
    ap.add_argument("--output", default="output.csv")
    ap.add_argument("--model", default=DEFAULT_VISION_MODEL)
    ap.add_argument("--no-model", action="store_true")
    ap.add_argument("--cases")
    ap.add_argument("--label")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--prefetch", action="store_true")
    ap.add_argument("--submission", action="store_true",
                    help="final scored run: traces + usage report go to code/evaluation/")
    ap.add_argument("--recommend", choices=["off", "comparisons_tests", "when_useful", "always"], default="when_useful",
                    help="optional model wording calls (clearance checks are not optional)")
    ap.add_argument("--no-interpret-model", action="store_true", help="skip the model cross-check of complex requests")
    ap.add_argument("--tiers", default="clearance,interpretation",
                    help="prefetch tiers in priority order: clearance,interpretation,comparisons,creative")
    ap.add_argument("--plan-run", action="store_true", help="list model work by tier and estimate time; no model calls")
    ap.add_argument("--deadline", help="ISO time the run must finish by, e.g. 2026-12-13T20:00+05:00")
    ap.add_argument("--hard-deadline", help="prefetch only: absolute end of model work; can stop the clearance tier too")
    ap.add_argument("--speeds", action="append", default=[],
                    help="usage ledger (_usage.jsonl) or benchmark_results.json with measured call times")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    if args.check:
        print(json.dumps(check(args.model), indent=2))
        return 0
    if args.plan_run:
        return plan_run(args)
    label = args.label or ("submission" if args.submission else f"{args.requests}_dev")
    if args.submission and (args.requests != "scored" or args.cases or args.no_model):
        ap.error("--submission is for the full scored run with the model")
    # Dev runs write traces under <repo>/runs/; only the submission run writes into code/evaluation/.
    run_dir = CODE_DIR / "evaluation" if args.submission else CODE_DIR.parent / "runs" / label
    traces_dir = run_dir / "traces"
    cfg = AgentConfig(model=None if args.no_model else args.model, run_label=label,
                      traces_dir=traces_dir, usage_path=traces_dir / "_usage.jsonl",
                      recommend=args.recommend, interpret_with_model=not args.no_interpret_model)
    if args.prefetch:                                # prefetch keeps its own ledger, apart from scored runs
        cfg.usage_path = CODE_DIR.parent / "runs" / "prefetch" / "_usage.jsonl"
        cfg.traces_dir = CODE_DIR.parent / "runs" / "prefetch" / "traces"
    elif cfg.usage_path.exists():
        cfg.usage_path.unlink()                      # the ledger describes this run only
    agent = Agent(cfg)
    if args.submission and not agent.model_ready:
        print(f"STOP: model {args.model} is not available. The submission run needs the real model; "
              "no output was written.", file=sys.stderr)
        return 3
    if not args.no_model and not agent.model_ready:
        print(f"WARNING: model {args.model} is not available; clearance checks stay unverified and "
              "recommendations use rule-based fallbacks.", file=sys.stderr)
    cases = args.cases.split(",") if args.cases else None
    if args.prefetch:
        from datetime import datetime
        tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
        deadline = datetime.fromisoformat(args.deadline) if args.deadline else None
        hard = datetime.fromisoformat(args.hard_deadline) if args.hard_deadline else None
        result = agent.prefetch(args.requests, cases, tiers=tiers, deadline=deadline, hard_deadline=hard)
        result |= {"requested_tiers": tiers, "deadline": args.deadline, "hard_deadline": args.hard_deadline}
        out = CODE_DIR.parent / "runs" / "prefetch" / "_result.json"   # read by run_all.py's final stage
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
        print(json.dumps(result, indent=2, default=str))
        return 0
    usage_path = run_dir / "usage_report.md"
    info = agent.run(args.requests, Path(args.output), cases, usage_report_path=usage_path)
    print(json.dumps({k: v for k, v in info.items() if k != "usage"} | {"usage_report": str(usage_path)}, indent=2, default=str))
    return 1 if info["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
