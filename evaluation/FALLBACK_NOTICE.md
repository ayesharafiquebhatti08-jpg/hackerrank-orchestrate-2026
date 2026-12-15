# RULE-ONLY FALLBACK - not an AI-powered run

These evaluation files, traces and the usage report come from the deterministic planner run with
`--no-model` (run label `fallback-rule-only`). No AI model was called: the model download did not
finish in time. Creative clearance conditions are unverified, so the options that need them are not
funded (54 of 500 requests, $7,445 left unallocated). Reproduce with:

    python code/main.py --no-model --requests scored --label fallback-rule-only --output output.csv
