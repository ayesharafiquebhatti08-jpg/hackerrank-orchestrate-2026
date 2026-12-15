"""Render evaluation/usage_report.md from the run's usage ledger.

Only measured numbers are written. Token counts come from the model server's
own response fields; calls without counts are listed as such, never filled in.
Local Ollama inference has no per-token price, so its API cost is reported as
$0.00 with that basis stated (hardware and electricity are not priced).
"""

from __future__ import annotations

from pathlib import Path

from .llm import UsageLedger

# USD per 1M tokens (input, output). Local models have no per-token charge.
PRICES = {"ollama": (0.0, 0.0)}


def render(ledger: UsageLedger, n_requests: int, wall_seconds: float, run_label: str) -> str:
    s = ledger.summary()
    lines = [f"# Token usage and cost report", "", f"Run: `{run_label}`. Requests in run: **{n_requests}**. "
             f"Wall-clock time: {wall_seconds / 60:.1f} min.", ""]
    if s["any_mock"]:
        lines += ["> **MOCK RUN.** At least one call used the mock client. These figures are test plumbing, "
                  "not model usage, and must not be submitted.", ""]
    if not s["models"]:
        lines += ["No model calls were made in this run (deterministic planner only).", ""]
    lines += ["| Provider | Model | Calls | Cache hits | Failed | Input tokens | Output tokens | Calls without token counts | Model seconds | Est. cost (USD) |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    total_cost = 0.0
    for m in s["models"]:
        pin, pout = PRICES.get(m["provider"], (None, None))
        cost = None if pin is None else (m["input_tokens"] * pin + m["output_tokens"] * pout) / 1e6
        total_cost += cost or 0.0
        lines.append(f"| {m['provider']} | {m['model']} | {m['calls']} | {m['cache_hits']} | {m['failed_calls']} | "
                     f"{m['input_tokens']:,} | {m['output_tokens']:,} | {m['calls_missing_token_counts']} | "
                     f"{m['seconds']:.0f} | {'unknown' if cost is None else f'{cost:.2f}'} |")
    if s["reused_answers"]:
        lines += ["", "Answers reused from the cache. They were made earlier by the prefetch step with the same model and "
                  "prompt version, and are counted once each at their original measured cost:", "",
                  "| Provider | Model | Unique reused answers | Input tokens | Output tokens | Without token counts | Model seconds | Est. cost (USD) |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for m in s["models"]:
            if not m["reused_answers"]:
                continue
            pin, pout = PRICES.get(m["provider"], (None, None))
            cost = None if pin is None else (m["reused_input_tokens"] * pin + m["reused_output_tokens"] * pout) / 1e6
            total_cost += cost or 0.0
            lines.append(f"| {m['provider']} | {m['model']} | {m['reused_answers']} | {m['reused_input_tokens']:,} | "
                         f"{m['reused_output_tokens']:,} | {m['reused_missing_token_counts']} | {m['reused_seconds']:.0f} | "
                         f"{'unknown' if cost is None else f'{cost:.2f}'} |")
    fresh = s["total_input_tokens"] + s["total_output_tokens"]
    reused = s["reused_input_tokens"] + s["reused_output_tokens"]
    tot_in = s["total_input_tokens"] + s["reused_input_tokens"]
    tot_out = s["total_output_tokens"] + s["reused_output_tokens"]
    tot_tokens = fresh + reused
    lines += ["", f"- Total model calls: {s['total_calls'] + s['reused_answers']} "
                  f"({s['total_calls']} fresh in this run + {s['reused_answers']} unique answers reused from the cache)",
              f"- Total tokens: {tot_tokens:,} (input {tot_in:,}, output {tot_out:,}; fresh {fresh:,}, reused {reused:,})",
              f"- Average tokens per request: {tot_tokens / n_requests:,.1f}" if n_requests else "- Average tokens per request: n/a",
              f"- Estimated total cost: ${total_cost:.2f}; per request: ${total_cost / n_requests:.4f}" if n_requests else "",
              "", "Per purpose:", ""]
    for m in s["models"]:
        for purpose in sorted(set(m["by_purpose"]) | set(m["reused_by_purpose"])):
            lines.append(f"- {m['provider']}/{m['model']} - {purpose}: {m['by_purpose'].get(purpose, 0)} fresh calls, "
                         f"{m['reused_by_purpose'].get(purpose, 0)} reused answers")
    lines += ["", "Cost basis: local Ollama inference has no per-token API charge; hardware and electricity are not "
              "priced. Token counts are the model server's own counts (prompt_eval_count / eval_count)."]
    return "\n".join(l for l in lines if l is not None) + "\n"


def write(path: Path, ledger: UsageLedger, n_requests: int, wall_seconds: float, run_label: str) -> Path:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(render(ledger, n_requests, wall_seconds, run_label), encoding="utf-8", newline="\n")
    return Path(path)
