"""Per-case scored-agent traces: one JSON file per case per run.

A trace holds everything needed to audit a decision without rerunning it:
the run configuration, the planner's step-by-step trace, every clearance
verdict (with who produced it), the model calls charged to the case, the
basis of the creative recommendations, timings and the final output row.
"""

from __future__ import annotations

import json
import time
from pathlib import Path


def write_case_trace(traces_dir: Path, case_id: str, payload: dict) -> Path:
    traces_dir = Path(traces_dir)
    traces_dir.mkdir(parents=True, exist_ok=True)
    path = traces_dir / f"{case_id}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8", newline="\n")
    tmp.replace(path)
    return path


def run_manifest(traces_dir: Path, info: dict) -> Path:
    path = Path(traces_dir) / "_run.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info | {"written": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1, default=str),
                    encoding="utf-8", newline="\n")
    return path
