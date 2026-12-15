"""Phase 3: AI integration around the deterministic planner.

    llm.py        model clients (Ollama over HTTP, a labeled mock for tests) + usage ledger
    prompts.py    versioned prompt templates and JSON schemas
    cache.py      content-addressed JSON cache (resumable work)
    media.py      FFmpeg frame extraction with timestamp references
    creative.py   per-file creative analysis and clearance-condition verification
    clearance.py  plugs verified clearance verdicts into the planner
    writer.py     builds the eight output.csv columns from plan + evidence
    api.py        plan_request() / run() -- the solution's programmatic API
    traces.py     per-case scored-agent trace files

The planner remains the decision maker. Models only *observe* (what a creative
shows, what a sentence means) and *word* things; every number in the output
comes from the dataset through deterministic code.
"""
