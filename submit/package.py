"""Build and validate the three upload files locally. Never uploads anything.

    python code/submit/package.py --check-output              # validate output.csv only
    python code/submit/package.py --code                      # submission-stage/ -> code.zip, then verify it
    python code/submit/package.py --code --dry-run            # same, into runs/package-dryrun/ (allowed before the final run)
    python code/submit/package.py --stage-traces              # copy Claude Code session JSONL -> agent-trace/claude-code/ (redacted)
    python code/submit/package.py --transcript                # agent-trace.zip + chat_transcript.zip
    python code/submit/package.py --all                       # check-output, code, transcript

Separation of the two kinds of traces:
  * development transcript = log.txt + coding-assistant session JSONL -> chat_transcript.zip only
  * scored agent traces    = code/evaluation/traces/*.json (written by the --submission run) -> code.zip only
The code stager refuses log.txt, agent-trace/ and session JSONL; the transcript
builder takes nothing from code/.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

from evaluation import readiness  # noqa: E402

EXCLUDE_DIRS = {"cache", "runs", "__pycache__", ".git", "node_modules", ".venv", "venv", "dataset",
                "submission-stage", "agent-trace", ".idea", ".vscode", ".pytest_cache"}
EXCLUDE_FILES = {"output.csv", "log.txt", "code.zip", "chat_transcript.zip", "agent-trace.zip", ".DS_Store", "Thumbs.db"}
EXCLUDE_SUFFIX = {".pyc", ".pyo", ".tmp", ".log", ".zip", ".7z", ".tar", ".gz", ".swp"}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


class Problems(list):
    def add(self, msg):
        self.append(msg)
        print(f"  PROBLEM: {msg}")


def note(msg):
    print(f"  {msg}")


def move_aside(p: Path):
    if p.exists():
        dest = p.with_name(f"{p.stem}.prev-{time.strftime('%Y%m%d-%H%M%S')}{p.suffix}")
        p.rename(dest)
        note(f"moved earlier {p.name} aside to {dest.name}")


def _excluded(rel: Path) -> bool:
    return (bool(set(rel.parts) & EXCLUDE_DIRS) or rel.name in EXCLUDE_FILES or rel.suffix in EXCLUDE_SUFFIX
            or (rel.suffix == ".jsonl" and "traces" not in rel.parts))


# ------------------------------------------------------------- output.csv

def check_output() -> Problems:
    print("output.csv")
    probs = Problems()
    c = readiness.Checklist()
    readiness.check_output(c)
    for _, item, status, detail in c.items:
        if status != "OK":
            probs.add(f"{item}" + (f" ({detail})" if detail else ""))
        else:
            note(f"ok: {item}")
    return probs


# --------------------------------------------------------------- code.zip

def build_code(dry_run: bool) -> Problems:
    print("code.zip" + (" (dry run)" if dry_run else ""))
    probs = Problems()
    ev = CODE / "evaluation"
    if not dry_run:
        for need, what in ((ev / "evaluation.md", "evaluation.md"), (ev / "usage_report.md", "usage_report.md")):
            if not need.exists() or not need.read_text(encoding="utf-8").strip():
                probs.add(f"{what} is empty: run the approved final run and the evaluator first")
        if not list((ev / "traces").glob("case_*.json")) if (ev / "traces").exists() else True:
            probs.add("no scored traces in code/evaluation/traces")
        if probs:
            return probs
    out_dir = ROOT / "runs" / "package-dryrun" if dry_run else ROOT
    stage = out_dir / "submission-stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    copied = 0
    for p in sorted(CODE.rglob("*")):
        rel = p.relative_to(CODE)
        if p.is_dir() or _excluded(rel):
            continue
        dest = stage / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        copied += 1
    note(f"staged {copied} files in {stage.relative_to(ROOT)}")
    home = Path.home().name
    for p in stage.rglob("*"):
        if p.is_file() and p.suffix in (".py", ".md", ".json", ".jsonl", ".txt", ".csv"):
            t = p.read_text(encoding="utf-8", errors="ignore")
            if p.name != "readiness.py" and readiness.SECRET.search(t):
                probs.add(f"possible credential in {p.relative_to(stage)}")
            if EMAIL.search(t) and "@" in t and not p.name.endswith(".py"):
                probs.add(f"e-mail address in {p.relative_to(stage)}")
            if home and re.search(rf"[\\/]{re.escape(home)}[\\/]", t):
                probs.add(f"home-directory path in {p.relative_to(stage)}")
    zpath = out_dir / "code.zip"
    move_aside(zpath)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(stage).as_posix())
    probs.extend(verify_code_zip(zpath))
    return probs


def verify_code_zip(zpath: Path) -> Problems:
    probs = Problems()
    with zipfile.ZipFile(zpath) as zf:
        bad = zf.testzip()
        names = zf.namelist()
        if bad:
            probs.add(f"corrupt member {bad}")
        for need in ("README.md", "main.py", "requirements.txt", "agent/prompts.py", "evaluation/main.py"):
            if need not in names:
                probs.add(f"{need} missing at the zip root")
        for n in names:
            if Path(n).suffix in (".zip", ".7z", ".tar", ".gz"):
                probs.add(f"nested archive {n}")
            if set(Path(n).parts) & {"cache", "runs", "dataset", "__pycache__", "agent-trace"} or Path(n).name in ("log.txt", "output.csv"):
                probs.add(f"must not be in code.zip: {n}")
        note(f"{len(names)} members, {zpath.stat().st_size / 1e6:.1f} MB")
        with tempfile.TemporaryDirectory() as d:
            x = Path(d) / "code"
            zf.extractall(x)
            env = dict(os.environ, DATASET_DIR=str(ROOT / "dataset"))
            out = Path(d) / "check.csv"
            r = subprocess.run([sys.executable, "-X", "utf8", "main.py", "--requests", "sample", "--no-model",
                                "--output", str(out)], cwd=x, env=env, capture_output=True, text=True)
            if r.returncode != 0 or not out.exists():
                probs.add(f"extracted code could not run main.py (exit {r.returncode}): {r.stderr[-300:]}")
            else:
                rows = out.read_text(encoding="utf-8").count("\n") - 1
                note(f"extracted copy ran main.py (no-model sample check): {rows} rows")
                if rows != 37:
                    probs.add(f"extracted copy wrote {rows} sample rows, expected 37")
    return probs


# ------------------------------------------------------ chat_transcript.zip

def project_history_dir() -> Path | None:
    base = Path.home() / ".claude" / "projects"
    want = re.sub(r"[^A-Za-z0-9]", "-", str(ROOT))
    for d in base.glob("*") if base.exists() else []:
        if d.is_dir() and d.name.lower() == want.lower():
            return d
    return None


def stage_traces() -> Problems:
    print("agent-trace staging")
    probs = Problems()
    src = project_history_dir()
    if not src:
        probs.add("Claude Code project history folder for this checkout was not found")
        return probs
    dest = ROOT / "agent-trace" / "claude-code"
    dest.mkdir(parents=True, exist_ok=True)
    home = Path.home().name
    newest = max((p.stat().st_mtime for p in src.rglob("*.jsonl")), default=0)
    if time.time() - newest < 120:
        note("WARNING: a session file changed in the last 2 minutes. Close the coding session first, "
             "then stage again so its final messages are included.")
    n = red = 0
    for p in src.rglob("*.jsonl"):
        rel = p.relative_to(src)
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        t = p.read_text(encoding="utf-8", errors="replace")
        t2, k1 = EMAIL.subn("<redacted-email>", t)
        t2, k2 = re.subn(rf"(?i)(Users[\\/]+){re.escape(home)}(?=[\\/\"-])", r"\1<redacted-user>", t2) if home else (t2, 0)
        t2, k3 = re.subn(rf"(?i)(C--Users-){re.escape(home)}(?=-)", r"\1redacted-user", t2) if home else (t2, 0)
        out.write_text(t2, encoding="utf-8", newline="")
        n += 1
        red += k1 + k2 + k3
        if readiness.SECRET.search(t2):
            probs.add(f"possible credential pattern in {rel}; inspect and redact before zipping")
    note(f"staged {n} session files into agent-trace/claude-code/ with {red} redactions (e-mail, user name in paths)")
    note("record these redactions in log.txt, as agent_trace_instructions.md asks")
    return probs


def build_transcript() -> Problems:
    print("chat_transcript.zip")
    probs = Problems()
    log = ROOT / "log.txt"
    if not log.exists():
        probs.add("log.txt missing")
        return probs
    c = readiness.Checklist()
    readiness.check_transcript(c)
    for _, item, status, detail in c.items:
        if status == "PROBLEM":
            probs.add(item + (f" ({detail})" if detail else ""))
    staged = ROOT / "agent-trace"
    if not any(staged.rglob("*.jsonl")) if staged.exists() else True:
        probs.add("agent-trace/ has no staged session files: run --stage-traces after closing the session")
        return probs
    tz = ROOT / "agent-trace.zip"
    move_aside(tz)
    with zipfile.ZipFile(tz, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(staged.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(ROOT).as_posix())
    cz = ROOT / "chat_transcript.zip"
    move_aside(cz)
    with zipfile.ZipFile(cz, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(log, "log.txt")
        zf.write(tz, "agent-trace.zip")
    with zipfile.ZipFile(cz) as zf:
        names = sorted(zf.namelist())
        if names != ["agent-trace.zip", "log.txt"] or zf.testzip():
            probs.add(f"chat_transcript.zip root is {names}")
    with zipfile.ZipFile(tz) as zf:
        if zf.testzip():
            probs.add("agent-trace.zip failed its integrity check")
        note(f"agent-trace.zip: {len(zf.namelist())} files")
    return probs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build and validate submission files locally (no upload)")
    ap.add_argument("--check-output", action="store_true")
    ap.add_argument("--code", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stage-traces", action="store_true")
    ap.add_argument("--transcript", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    probs = []
    if a.check_output or a.all:
        probs += check_output()
    if a.code or a.all:
        probs += build_code(a.dry_run)
    if a.stage_traces:
        probs += stage_traces()
    if a.transcript or a.all:
        probs += build_transcript()
    print(f"\n{len(probs)} problem(s). Nothing was uploaded.")
    return 1 if probs else 0


if __name__ == "__main__":
    raise SystemExit(main())
