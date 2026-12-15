"""Evidence retrieval tools for the "Are the Campaigns Working?" agent.

Every public function here is deterministic (no AI model calls) and read-only.
They take an ``as_of`` date and never return evidence published after it.

Quick start::

    from tools.evidence import gather_case_evidence
    bundle = gather_case_evidence("case_01", request_file="sample")

Modules, roughly in the order the agent uses them:

- ``requests_tool``  -> the marketing request (budget, metric rules, as_of)
- ``briefs``         -> the campaign brief markdown, parsed into fields
- ``scopes``         -> eligible markets/placements, scope caps, ad limits
- ``delivery``       -> what each ad spent and delivered per scope
- ``outcomes``       -> qualifying outcomes and funnel counts (with status)
- ``secondary``      -> the protected secondary metric (with status)
- ``ab_tests``       -> completed A/B comparisons and their arms
- ``creatives``      -> ad copy, CTA, media files, peer ads, video segments
- ``metrics``        -> combine the above into per ad+scope decision metrics
- ``evidence``       -> one call that gathers everything for a case
"""
