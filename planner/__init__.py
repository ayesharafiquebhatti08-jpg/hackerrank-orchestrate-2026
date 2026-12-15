"""Phase 2 planning engine.

    from planner.engine import plan_case
    plan = plan_case(case_id, request_file="sample")

Modules (in the order a plan is built):
  interpretation.py   typed constraints + validation + LLM adapter interface
  rule_interpreter.py rule-based filler for that structure (no AI model)
  candidates.py       (ad, scope) options with gate checks and reasons
  economics.py        efficiency, projections, net value
  allocator.py        flexible greedy fill or single indivisible block
  test_budget.py      proposed A/B test cost and timing (separate from rollout)
  trace.py            structured decision trace
  engine.py           orchestration, output fields, invariant checks
"""
