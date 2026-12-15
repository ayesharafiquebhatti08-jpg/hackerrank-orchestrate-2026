"""Marketing requests: the question, budget, cutoff and metric rules per case.

Named ``requests_tool`` (not ``requests``) so it never clashes with the
popular ``requests`` HTTP library.
"""

from __future__ import annotations

import csv
from functools import lru_cache

from .db import dataset_dir

REQUEST_FILES = {
    "scored": "marketing_requests.csv",
    "sample": "sample_marketing_requests.csv",
}

_NUMBER_FIELDS = ("budget_usd", "outcome_value_usd", "incentive_cost_usd", "secondary_limit_pct")


def _clean(row: dict) -> dict:
    """Turn numeric text into floats and blank cells into None."""
    out = {k: (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
    for field in _NUMBER_FIELDS:
        out[field] = float(out[field]) if out.get(field) not in (None, "") else None
    for field in ("as_of", "decision_deadline"):
        out[field] = out[field] or None
    return out


@lru_cache(maxsize=None)
def load_requests(which: str = "scored") -> tuple[dict, ...]:
    """Load every request from the scored (500) or sample (37) file."""
    path = dataset_dir() / REQUEST_FILES[which]
    with open(path, encoding="utf-8", newline="") as f:
        return tuple(_clean(r) for r in csv.DictReader(f))


def get_request(case_id: str, which: str | None = None) -> dict:
    """Find one request by case_id. Searches scored then sample if ``which`` is None."""
    for source in ([which] if which else ["scored", "sample"]):
        for row in load_requests(source):
            if row["case_id"] == case_id:
                return {**row, "request_file": source}
    raise KeyError(f"Unknown case_id: {case_id}")
