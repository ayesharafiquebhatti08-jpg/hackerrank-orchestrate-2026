"""Submission-readiness checklist for the three required uploads.

    python code/evaluation/readiness.py [--report runs/readiness.md]

Read-only: it inspects files and archives and never edits or creates
submission artifacts. Each item is OK, MISSING or PROBLEM, so the checklist
can run at any stage of the project and show what is left.

Artifacts (SUBMISSION.md):
  1. output.csv           produced by the --submission run, unedited, contract-shaped
  2. code.zip             runnable code, prompts, README, deps, evaluation.md,
                          usage_report.md, scored traces; no secrets, caches, dataset
  3. chat_transcript.zip  log.txt + agent-trace.zip at its root
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
SECRET = re.compile(r"(sk-[A-Za-z0-9]{16,}|api[_-]?key\s*[:=]\s*['\"][^'\"]{8,}|BEGIN [A-Z ]*PRIVATE KEY|"
                    r"Authorization:\s*Bearer\s+[A-Za-z0-9._-]{12,}|aws_secret_access_key)", re.I)
EXCLUDE_PARTS = {"cache", "runs", "__pycache__", ".git", "node_modules", ".venv", "venv", "dataset", "submission-stage"}


class Checklist:
    def __init__(self):
        self.items: list[tuple[str, str, str, str]] = []

    def add(self, artifact, item, status, detail=""):
        self.items.append((artifact, item, status, detail))

    def ok(self, a, i, d=""):
        self.add(a, i, "OK", d)

    def missing(self, a, i, d=""):
        self.add(a, i, "MISSING", d)

    def problem(self, a, i, d=""):
        self.add(a, i, "PROBLEM", d)

    def render(self) -> str:
        icon = {"OK": "[x]", "MISSING": "[ ]", "PROBLEM": "[!]"}
        lines = ["# Submission readiness", ""]
        for art in ("output.csv", "code.zip", "chat_transcript.zip"):
            lines.append(f"## {art}")
            for a, i, s, d in self.items:
                if a == art:
                    lines.append(f"- {icon[s]} **{s}** {i}" + (f" — {d}" if d else ""))
            lines.append("")
        n = {s: sum(x[2] == s for x in self.items) for s in ("OK", "MISSING", "PROBLEM")}
        lines.append(f"Totals: OK {n['OK']}, MISSING {n['MISSING']}, PROBLEM {n['PROBLEM']}")
        return "\n".join(lines) + "\n"


def scored_ids() -> list[str]:
    from tools.requests_tool import load_requests
    return [r["case_id"] for r in load_requests("scored")]


# ------------------------------------------------------------------ output.csv

def check_output(c: Checklist):
    A = "output.csv"
    p = ROOT / "output.csv"
    if not p.exists():
        c.missing(A, "output.csv at the repository root", "generate with: python code/main.py --submission --output output.csv")
        return
    raw = p.read_bytes()
    (c.problem if b"\r\n" in raw else c.ok)(A, "LF line endings")
    try:
        text = raw.decode("utf-8")
        c.ok(A, "UTF-8")
    except UnicodeDecodeError:
        c.problem(A, "UTF-8", "file is not valid UTF-8")
        return
    reader = csv.DictReader(io.StringIO(text))
    (c.ok if reader.fieldnames == HEADER else c.problem)(A, "header matches the output contract exactly", str(reader.fieldnames))
    rows = list(reader)
    ids = [r["case_id"] for r in rows]
    want = scored_ids()
    (c.ok if len(rows) == len(want) else c.problem)(A, f"one record per scored request ({len(want)})", f"found {len(rows)}")
    missing, extra, dup = set(want) - set(ids), set(ids) - set(want), len(ids) - len(set(ids))
    (c.ok if not (missing or extra or dup) else c.problem)(A, "case_id coverage", f"missing {len(missing)}, extra {len(extra)}, duplicates {dup}")
    bad = 0
    for r in rows:
        for col in HEADER:
            if col.endswith("_json"):
                v = r.get(col) or ""
                try:
                    val = json.loads(v)
                    if "\n" in v or not isinstance(val, list) or not all(isinstance(x, dict) for x in val):
                        bad += 1
                except json.JSONDecodeError:
                    bad += 1
    (c.ok if not bad else c.problem)(A, "every _json cell is compact single-line JSON array of objects", f"{bad} bad cells")
    man = CODE / "evaluation" / "traces" / "_run.json"
    if not man.exists():
        c.missing(A, "produced by the --submission run (manifest code/evaluation/traces/_run.json)")
        return
    m = json.loads(man.read_text(encoding="utf-8"))
    (c.ok if m.get("run_label") == "submission" else c.problem)(A, "manifest is from the submission run", m.get("run_label"))
    (c.ok if not m.get("is_mock") else c.problem)(A, "run used a real model client, not a mock")
    (c.ok if m.get("model_available") else c.problem)(A, "vision model was available during the run", m.get("model"))
    (c.ok if not m.get("failures") else c.problem)(A, "no failed cases in the run", f"{len(m.get('failures') or [])} failures")
    sha = hashlib.sha256(raw).hexdigest()
    (c.ok if m.get("output_sha256") == sha else c.problem)(
        A, "output.csv is byte-identical to what the run wrote (not edited afterwards)")


# -------------------------------------------------------------------- code.zip

def _code_files() -> list[Path]:
    return [p for p in CODE.rglob("*") if p.is_file() and not (set(p.relative_to(CODE).parts) & EXCLUDE_PARTS)
            and p.suffix not in (".pyc", ".tmp")]


def check_code(c: Checklist):
    A = "code.zip"
    ev = CODE / "evaluation"
    readme = CODE / "README.md"
    rtext = readme.read_text(encoding="utf-8") if readme.exists() else ""
    (c.ok if "main.py --submission" in rtext else c.problem)(A, "README has setup and the one reproduce command")
    for f in ("main.py", "requirements.txt", "agent/prompts.py", "evaluation/main.py"):
        (c.ok if (CODE / f).exists() else c.missing)(A, f"{f} present")
    want = set(scored_ids())
    em = ev / "evaluation.md"
    etext = em.read_text(encoding="utf-8") if em.exists() else ""
    verdict_ids = set(re.findall(r"^\| (case_\d+) \| (?:PASS|REVIEW|FAIL) \|", etext, re.M))
    if not etext.strip():
        c.missing(A, "evaluation/evaluation.md with one verdict per scored case", "run evaluation/main.py --report after the submission run")
    else:
        (c.ok if verdict_ids >= want else c.problem)(A, "evaluation.md has one verdict per scored case", f"{len(verdict_ids & want)}/{len(want)}")
    um = ev / "usage_report.md"
    utext = um.read_text(encoding="utf-8") if um.exists() else ""
    if not utext.strip():
        c.missing(A, "evaluation/usage_report.md from the final full run")
    else:
        (c.problem if "MOCK RUN" in utext else c.ok)(A, "usage report is not from a mock run")
        (c.ok if "Requests in run: **500**" in utext else c.problem)(A, "usage report covers the full 500-request run")
        (c.problem if "Total model calls: 0" in utext else c.ok)(A, "usage report lists real model calls")
    traces = [p for p in (ev / "traces").glob("case_*.json")] if (ev / "traces").exists() else []
    tids = {p.stem for p in traces}
    if not traces:
        c.missing(A, "scored agent traces in evaluation/traces/")
    else:
        (c.ok if tids >= want else c.problem)(A, "one scored trace per case", f"{len(tids & want)}/{len(want)}")
    files = _code_files()
    secrets = [str(p.relative_to(CODE)) for p in files if p.resolve() != Path(__file__).resolve() and p.suffix in (".py", ".md", ".json", ".txt", ".jsonl", ".toml", ".yaml", ".yml", ".env")
               and SECRET.search(p.read_text(encoding="utf-8", errors="ignore"))]
    (c.ok if not secrets else c.problem)(A, "no credentials or keys in staged files", ", ".join(secrets[:5]))
    personal = [str(p.relative_to(CODE)) for p in files if p.suffix in (".json", ".jsonl", ".md")
                and re.search(r"C:\\\\Users\\\\[^\\\\]+|/Users/[^/]+/|/home/[^/]+/", p.read_text(encoding="utf-8", errors="ignore"))]
    (c.ok if not personal else c.problem)(A, "no personal home-directory paths in traces/reports", f"{len(personal)} files, e.g. {personal[:3]}")
    envs = [p for p in files if p.name.startswith(".env") or p.suffix in (".pem", ".key")]
    (c.ok if not envs else c.problem)(A, "no .env or key files", ", ".join(map(str, envs[:5])))
    z = ROOT / "code.zip"
    if not z.exists():
        c.missing(A, "code.zip built from a clean submission-stage/ directory",
                  "python code/submit/package.py --code (after the approved final run and evaluation)")
        return
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        bad_member = zf.testzip()
    (c.ok if bad_member is None else c.problem)(A, "code.zip integrity", bad_member or "")
    (c.ok if "main.py" in names and "README.md" in names else c.problem)(A, "solution files at the zip root (main.py, README.md)")
    nested = [n for n in names if n.lower().endswith((".zip", ".7z", ".tar", ".gz"))]
    (c.ok if not nested else c.problem)(A, "no nested archives", ", ".join(nested[:3]))
    junk = [n for n in names if set(Path(n).parts) & EXCLUDE_PARTS or n.endswith(".pyc") or Path(n).name == "output.csv"]
    (c.ok if not junk else c.problem)(A, "no caches, dataset, dev runs or generated submissions inside", ", ".join(junk[:3]))
    for need in ("evaluation/evaluation.md", "evaluation/usage_report.md"):
        (c.ok if need in names else c.problem)(A, f"{need} inside code.zip")


# ---------------------------------------------------------- chat_transcript.zip

def check_transcript(c: Checklist):
    A = "chat_transcript.zip"
    log = ROOT / "log.txt"
    if not log.exists():
        c.missing(A, "log.txt beside AGENTS.md")
    else:
        raw = log.read_bytes()
        t = raw.decode("utf-8", errors="replace")
        (c.ok if b"\r\n" not in raw else c.problem)(A, "log.txt uses LF line endings")
        (c.ok if "SESSION START" in t else c.problem)(A, "log.txt has a session-start entry")
        turns = len(re.findall(r"^## \[[^\]]+\] (?!SESSION START)", t, re.M))
        complete = all(t.count(lbl) >= turns for lbl in ("User Prompt:", "Agent Response Summary:", "Actions:", "Context:"))
        (c.ok if turns and complete else c.problem)(A, "every turn entry has the four labeled sections", f"{turns} turn entries")
        (c.ok if not re.search(r"<(actual request|what you did|relevant tool call|coding harness|runtime model identifier)", t)
         else c.problem)(A, "no template placeholders left in log.txt")
    staged = ROOT / "agent-trace"
    tz = ROOT / "agent-trace.zip"
    if tz.exists():
        with zipfile.ZipFile(tz) as zf:
            names = zf.namelist()
            ok = zf.testzip() is None
        (c.ok if ok else c.problem)(A, "agent-trace.zip integrity")
        (c.ok if any(n.startswith("agent-trace/claude-code/") and n.endswith(".jsonl") for n in names) else c.problem)(
            A, "agent-trace.zip holds Claude Code session JSONL under agent-trace/claude-code/")
    elif staged.exists():
        c.missing(A, "agent-trace.zip", "staged folder exists; zip it after the coding session is closed")
    else:
        c.missing(A, "agent-trace/ staging and agent-trace.zip",
                  "after closing the coding session: python code/submit/package.py --stage-traces, review, then --transcript")
    cz = ROOT / "chat_transcript.zip"
    if not cz.exists():
        c.missing(A, "chat_transcript.zip with log.txt and agent-trace.zip at its root",
                  "python code/submit/package.py --transcript")
    else:
        with zipfile.ZipFile(cz) as zf:
            names = sorted(zf.namelist())
        (c.ok if names == ["agent-trace.zip", "log.txt"] else c.problem)(A, "exactly log.txt and agent-trace.zip at the root", str(names))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Submission readiness checklist (read-only)")
    ap.add_argument("--report")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    c = Checklist()
    check_output(c)
    check_code(c)
    check_transcript(c)
    md = c.render()
    print(md)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(md, encoding="utf-8", newline="\n")
    return 0 if all(s == "OK" for _, _, s, _ in c.items) else 1


if __name__ == "__main__":
    raise SystemExit(main())
