"""Benchmark the local vision model on hand-annotated assets.

    python code/benchmarks/run_benchmark.py [--model qwen3-vl:4b-instruct] [--repeats 2]

Measures, for real model calls only (no mocks, nothing invented):
  * visual accuracy      required facts found / hallucinated facts (ground_truth.json)
  * clearance accuracy   yes/no/unknown vs the reviewer's expected answer
  * interpretation       structured fields vs hand-checked expectations
  * JSON reliability     replies that parse and satisfy the schema's required keys/enums
  * determinism          identical answers on repeated calls (temperature 0, fixed seed)
  * speed                wall seconds, prompt and generation tokens/s (Ollama's own timings)
  * memory               model size and the share resident in GPU memory (/api/ps),
                         Ollama process working set, free system RAM
  * GPU                  /api/ps size_vram and the Ollama server log's compute lines

A fresh temporary cache is used so every timing is a real first call.
Results: runs/benchmark/benchmark_results.json and benchmark.md.
"""

from __future__ import annotations

import argparse
import ctypes
import csv
import io
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from agent import prompts  # noqa: E402
from agent.creative import CreativeService  # noqa: E402
from agent.llm import OllamaClient, UsageLedger  # noqa: E402
from planner.interpretation import INTERPRETATION_JSON_SCHEMA, LLMInterpreter  # noqa: E402
from planner.rule_interpreter import RuleBasedInterpreter  # noqa: E402
from tools.creatives import get_ads  # noqa: E402
from tools.evidence import gather_case_evidence  # noqa: E402

OUT = CODE.parent / "runs" / "benchmark"


# ----------------------------------------------------------- system probes

def free_ram_gb() -> float:
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return round(m.ullAvailPhys / 2**30, 2)


def ollama_process_mb() -> float:
    out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
    total = 0.0
    for row in csv.reader(io.StringIO(out)):
        if row and "ollama" in row[0].lower():
            total += float(row[4].replace(",", "").replace(" K", "").replace("K", "").strip() or 0) / 1024
    return round(total, 1)


def ollama_ps(host: str) -> list[dict]:
    with urllib.request.urlopen(host + "/api/ps", timeout=5) as r:
        return json.loads(r.read().decode()).get("models", [])


def server_log_gpu_lines() -> list[str]:
    log = Path(os.environ.get("LOCALAPPDATA", "")) / "Ollama" / "server.log"
    if not log.exists():
        return [f"server log not found at {log}"]
    keys = ("inference compute", "vulkan", "gpu", "library=", "offload", "no compatible")
    return [l.strip()[:220] for l in log.read_text(encoding="utf-8", errors="replace").splitlines()
            if any(k in l.lower() for k in keys)][-25:]


def timing(reply) -> dict:
    r = reply.raw or {}
    ev, pe = r.get("eval_duration") or 0, r.get("prompt_eval_duration") or 0
    return {"seconds": reply.seconds, "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
            "load_s": round((r.get("load_duration") or 0) / 1e9, 2),
            "prompt_tok_s": round(reply.input_tokens / (pe / 1e9), 1) if pe and reply.input_tokens else None,
            "gen_tok_s": round(reply.output_tokens / (ev / 1e9), 1) if ev and reply.output_tokens else None}


def schema_ok(data: dict, schema: dict) -> bool:
    if not isinstance(data, dict):
        return False
    for k in schema.get("required", []):
        if k not in data:
            return False
    for k, spec in schema.get("properties", {}).items():
        if k in data and "enum" in spec and data[k] not in spec["enum"]:
            return False
    return True


# --------------------------------------------------------------- tasks

def run_describe(svc: CreativeService, client: OllamaClient, item: dict) -> dict:
    ad = get_ads([item["ad_id"]])[item["ad_id"]]
    imgs = svc.media_inputs(ad, [tuple(s) for s in item.get("segments_ms", [])])[:8]
    kind = item["kind"]
    reply = client.chat(prompts.CREATIVE_ANALYSIS_SYSTEM, prompts.creative_analysis_prompt(kind, [i["ref"] for i in imgs]),
                        [i["path"] for i in imgs], prompts.CREATIVE_ANALYSIS_SCHEMA, 900)
    try:
        data, ok = reply.json(), True
    except ValueError:
        data, ok = {}, False
    text = json.dumps(data, ensure_ascii=False).lower()
    found = [t for t in item["must_mention"] if t.lower() in text]
    halluc = [t for t in item["must_not_mention"] if t.lower() in text]
    frame_hits = {}
    for ref, fact in (item.get("frame_facts") or {}).items():
        frames = [f for f in data.get("frames", []) if str(f.get("ref", "")).startswith(ref)]
        frame_hits[ref] = any(fact.lower().split()[0] in json.dumps(f, ensure_ascii=False).lower() for f in frames)
    return {"id": item["id"], "images": len(imgs), "refs": [i["ref"] for i in imgs], "json_ok": ok,
            "schema_ok": ok and schema_ok(data, prompts.CREATIVE_ANALYSIS_SCHEMA), "found": found,
            "missed": [t for t in item["must_mention"] if t not in found], "hallucinated": halluc,
            "frame_hits": frame_hits, "answer": data, "raw_text": reply.text if not ok else None} | timing(reply)


def run_clearance(svc: CreativeService, client: OllamaClient, item: dict) -> dict:
    ad = get_ads([item["ad_id"]])[item["ad_id"]]
    imgs = svc.media_inputs(ad)[:8]
    reply = client.chat(prompts.CLEARANCE_SYSTEM, prompts.clearance_prompt(item["condition"], ad, [i["ref"] for i in imgs], None),
                        [i["path"] for i in imgs], prompts.CLEARANCE_SCHEMA, 300)
    try:
        data, ok = reply.json(), True
    except ValueError:
        data, ok = {}, False
    return {"id": item["id"], "ad_id": item["ad_id"], "expected": item["expected"], "got": data.get("cleared"),
            "correct": data.get("cleared") == item["expected"], "json_ok": ok,
            "schema_ok": ok and schema_ok(data, prompts.CLEARANCE_SCHEMA), "evidence": data.get("evidence"),
            "reference": data.get("reference")} | timing(reply)


def score_interp(raw: dict, expect: dict, as_of: str) -> dict:
    res = {}
    for k in ("booking_mode", "block_price_usd", "min_confirmed_outcomes"):
        if k in expect:
            v = raw.get(k)
            res[k] = (v == expect[k]) if not isinstance(expect[k], float) else (v is not None and abs(float(v) - expect[k]) < 0.01)
    if "unit_values" in expect:
        got = {}
        for uv in raw.get("unit_values") or []:
            if not uv.get("effective_on") or str(uv["effective_on"]) <= as_of:
                got[uv.get("ad_id")] = uv.get("value_usd")
        res["unit_values"] = all(got.get(ad) is not None and abs(float(got[ad]) - val) < 0.01 for ad, val in expect["unit_values"])
    if "shared_caps" in expect:
        caps = [c for c in raw.get("shared_caps") or [] if not c.get("effective_on") or str(c["effective_on"]) <= as_of]
        latest = max(caps, key=lambda c: str(c.get("effective_on") or "")) if caps else None
        (ads, amt), = expect["shared_caps"]
        res["shared_caps"] = bool(latest and sorted(latest.get("ad_ids", [])) == sorted(ads) and abs(float(latest["amount_usd"]) - amt) < 0.01)
    return res


def run_interpretation(client: OllamaClient, case: dict) -> dict:
    ev = gather_case_evidence(case["case_id"], "scored")
    li = LLMInterpreter(lambda p: "", RuleBasedInterpreter())
    reply = client.chat(prompts.INTERPRETATION_SYSTEM, li.build_prompt(ev), None, INTERPRETATION_JSON_SCHEMA, 800)
    try:
        raw, ok = reply.json(), True
    except ValueError:
        raw, ok = {}, False
    fields = score_interp(raw, case["expect"], ev["request"]["as_of"]) if ok else {k: False for k in case["expect"]}
    return {"case_id": case["case_id"], "json_ok": ok, "fields": fields, "correct": sum(fields.values()),
            "total": len(fields), "answer": raw} | timing(reply)


# ----------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-vl:4b-instruct")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--only", choices=["describe", "clearance", "interpretation"])
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    gt = json.loads((Path(__file__).parent / "ground_truth.json").read_text(encoding="utf-8"))
    client = OllamaClient(args.model, num_ctx=16384)
    if not client.is_available():
        try:
            have = client.installed_models()
        except Exception as e:  # noqa: BLE001
            have = f"server not reachable ({e.__class__.__name__})"
        print(f"model {args.model} not available; installed: {have}")
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"provider": client.provider, "model": args.model, "ollama_version": client.server_version(),
           "free_ram_gb_before": free_ram_gb(),
           "describe": [], "clearance": [], "interpretation": [], "memory_samples": []}
    with tempfile.TemporaryDirectory() as tmp:
        svc = CreativeService(client, Path(tmp), UsageLedger())

        def sample(tag):
            ps = ollama_ps(client.host)
            res["memory_samples"].append({"after": tag, "ollama_process_mb": ollama_process_mb(), "free_ram_gb": free_ram_gb(),
                                          "ps": [{"name": m["name"], "size_gb": round(m["size"] / 2**30, 2),
                                                  "size_vram_gb": round(m.get("size_vram", 0) / 2**30, 2),
                                                  "context": m.get("context_length")} for m in ps]})

        t0 = time.perf_counter()
        for rep in range(args.repeats):
            if args.only in (None, "describe"):
                for item in gt["describe"]:
                    r = run_describe(svc, client, item) | {"repeat": rep}
                    res["describe"].append(r)
                    print(f"describe {r['id']} rep{rep}: {r['seconds']}s found {len(r['found'])}/{len(item['must_mention'])} "
                          f"halluc {r['hallucinated']} json {r['json_ok']}", flush=True)
                    sample(r["id"])
            if args.only in (None, "clearance"):
                for item in gt["clearance"]:
                    r = run_clearance(svc, client, item) | {"repeat": rep}
                    res["clearance"].append(r)
                    print(f"clearance {r['id']} rep{rep}: expected {r['expected']} got {r['got']} {r['seconds']}s", flush=True)
                    sample(r["id"])
        if args.only in (None, "interpretation"):
            for case in gt["interpretation"]["cases"]:
                r = run_interpretation(client, case)
                res["interpretation"].append(r)
                print(f"interpret {r['case_id']}: {r['correct']}/{r['total']} {r['fields']} {r['seconds']}s", flush=True)
                sample(r["case_id"])
        res["wall_seconds"] = round(time.perf_counter() - t0, 1)
    res["server_log_gpu"] = server_log_gpu_lines()
    res["summary"] = summarize(res)
    (OUT / "benchmark_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(res["summary"], indent=2))
    return 0


def summarize(res: dict) -> dict:
    def stats(rows):
        s = [r["seconds"] for r in rows]
        g = [r["gen_tok_s"] for r in rows if r.get("gen_tok_s")]
        p = [r["prompt_tok_s"] for r in rows if r.get("prompt_tok_s")]
        return {"calls": len(rows), "median_s": round(statistics.median(s), 1) if s else None, "max_s": max(s) if s else None,
                "median_gen_tok_s": round(statistics.median(g), 1) if g else None,
                "median_prompt_tok_s": round(statistics.median(p), 1) if p else None,
                "median_in_tokens": statistics.median([r["input_tokens"] or 0 for r in rows]) if rows else None,
                "median_out_tokens": statistics.median([r["output_tokens"] or 0 for r in rows]) if rows else None,
                "json_ok": sum(r["json_ok"] for r in rows)}
    d, c, i = res["describe"], res["clearance"], res["interpretation"]
    det = {}
    for kind, rows, key in (("describe", d, "answer"), ("clearance", c, "got")):
        by = {}
        for r in rows:
            by.setdefault(r["id"], []).append(json.dumps(r[key], sort_keys=True))
        det[kind] = f"{sum(len(set(v)) == 1 for v in by.values() if len(v) > 1)}/{sum(len(v) > 1 for v in by.values())}"
    gpu = [m for s in res["memory_samples"] for m in s["ps"]]
    return {
        "describe": stats(d) | {"facts_found": f"{sum(len(r['found']) for r in d)}/{sum(len(r['found']) + len(r['missed']) for r in d)}",
                                "hallucinations": sum(len(r["hallucinated"]) for r in d)},
        "clearance": stats(c) | {"correct": f"{sum(r['correct'] for r in c)}/{len(c)}",
                                 "unknown": sum(r["got"] == "unknown" for r in c),
                                 "wrong_yes": sum(r["got"] == "yes" and r["expected"] == "no" for r in c)},
        "interpretation": stats(i) | {"fields_correct": f"{sum(r['correct'] for r in i)}/{sum(r['total'] for r in i)}"},
        "determinism_identical": det,
        "max_model_size_gb": max((m["size_gb"] for m in gpu), default=None),
        "max_size_vram_gb": max((m["size_vram_gb"] for m in gpu), default=None),
        "max_ollama_process_mb": max((s["ollama_process_mb"] for s in res["memory_samples"]), default=None),
        "min_free_ram_gb": min((s["free_ram_gb"] for s in res["memory_samples"]), default=None),
    }


if __name__ == "__main__":
    raise SystemExit(main())
