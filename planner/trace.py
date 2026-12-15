"""Structured decision trace: an ordered log of what the planner did and why.

The evaluator (next phases) reads these traces instead of re-running the
planner, so each step is plain data: a kind, a sentence, and key fields.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone


class DecisionTrace:
    def __init__(self, case_id: str):
        self.case_id = case_id
        self.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.steps: list[dict] = []

    def step(self, kind: str, message: str, **data) -> None:
        self.steps.append({"n": len(self.steps) + 1, "kind": kind, "message": message, **data})

    def to_dict(self) -> dict:
        return {"case_id": self.case_id, "started_at": self.started_at, "steps": self.steps}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, default=str)
