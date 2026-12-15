# The project explained (for beginners)

This guide explains what the campaign agent does, how it is built, and why it was built this way. It assumes no background in marketing or machine learning.

---

## 1. The problem in one paragraph

An agency manages ad campaigns for 30 clients. Each request says: "Here is my budget, here is the result I care about (for example, cheaper orders), and here is a second number I must not break (for example, returns at or below 8%). Where should my money go?" Our agent answers 500 such requests.

For each request it decides:

- which ads to fund;
- in which market or placement (a "scope");
- how many dollars each gets.

It can also suggest a creative change or an A/B test. Any money it cannot justify stays unallocated, and it explains why. The answers go into `output.csv`, one row per request.

## 2. Key words

| Word | Meaning |
| --- | --- |
| **Ad / ad variant** | One version of an ad (its text, image or video). |
| **Scope** | Where an ad can run: a country, audience and placement. Each has an eligibility flag and a spend cap. |
| **Primary metric** | The result the client wants more of, or cheaper: outcomes, cost per outcome, or net value. |
| **Secondary metric / limit** | A number the client must protect, e.g. "uninstall rate ≤ 10%". |
| **`as_of`** | The decision date. Data published after it must be ignored, like deciding on Monday without Tuesday's newspaper. |
| **Status** | Every number is `confirmed`, `pending` (still settling), `unavailable` or `partial_window`. Only confirmed numbers can justify spending. |
| **A/B comparison** | A completed experiment that ran two versions (arms) side by side. |
| **Creative clearance** | A rule such as "the artwork must show the Nashik store address". Someone has to look at the image to check it. |

## 3. The big picture

```text
marketing_requests.csv ──► tools/ (read the data) ──► planner/ (decide) ──► agent/writer.py ──► output.csv
                                  │                       ▲    ▲
                                  │      vision model ────┘    │  (looks at images/videos; words suggestions)
                                  └──► evaluation/ (re-checks every answer independently) ──► evaluation.md
```

There are three layers, and each one is kept small and testable on its own:

1. **Tools: "what does the data say?"** They read the SQLite files read-only and drop anything published after `as_of`. They return plain Python dictionaries, and every record keeps its source ID so it can be cited.
2. **Planner: "what should we do?"** Pure rules and arithmetic. Given the same evidence, it always gives the same plan.
3. **Agent: "add what only a model can do."** It asks a local vision model to look at creatives, double-check tricky wording, and write suggestions. It then turns everything into the output format.

## 4. File structure

```text
code/
├── main.py                 the command you run
├── run_all.py              the safe step-by-step workflow (stops for your approval)
├── tools/                  data retrieval (one file per data source)
├── planner/                the decision rules
├── agent/                  model client, prompts, cache, frames, clearance, output writer
├── evaluation/             the evaluator and the submission checklist
├── benchmarks/             tests of the model against answers checked by hand
├── submit/                 builds the zip files locally (never uploads)
└── tests/                  automated tests
```

## 5. How one request is answered, step by step

Take a request like: "Budget $500. Maximise app installs. Keep 7-day uninstall rate ≤ 10%."

**Step 1: gather evidence** (`tools/evidence.py`). The agent collects:

- the request and the campaign brief;
- the scopes (which are eligible, and each one's cap);
- ad limits in effect on `as_of`;
- every delivery report, outcome report and secondary report published by `as_of`;
- completed A/B tests;
- the ads' text, images, videos and video-segment engagement.

**Step 2: read the request** (`planner/rule_interpreter.py`). The words are turned into typed settings:

- Is the booking flexible, or "one indivisible $125 block"?
- Is there a per-ad value, a shared cap, or a minimum of 8 confirmed outcomes?
- Is there a creative condition?

Each setting remembers where it came from (a CSV column, a signed limit record, or a sentence in the question).

**Step 3: check every option against gates** (`planner/candidates.py`). An option is one ad in one scope. It must pass every gate, in order:

1. The scope is eligible.
2. The cap is above $0.
3. The ad limit is above $0.
4. The ad is not excluded.
5. The primary result is confirmed.
6. There are enough confirmed outcomes.
7. The secondary metric is confirmed and meets the limit.
8. Any creative condition has been verified by looking at the media.
9. A value can be computed, and it is profitable.

The first gate that fails becomes the option's reason (for example, "uninstall rate 12% breaks ≤ 10%"). This is why the plan can always explain itself.

**Step 4: rank and allocate** (`planner/economics.py`, `planner/allocator.py`).

- Passing options are sorted by efficiency: outcomes per dollar, or net profit per dollar.
- *Flexible* booking: the best option gets as much as its caps allow, then the next, and so on.
- *Block* booking: exactly one whole block is bought, or none.
- Whatever cannot be justified stays **unallocated**. Spending money without evidence would be worse than not spending it.

**Step 5: test budget** (`planner/test_budget.py`). If the request prices a test:

- cost = arms × price + one-time fees;
- this is compared with the money left after the rollout;
- if a date is given, the agent checks that delivery plus reporting finishes in time.

**Step 6: safety checks** (`planner/engine.py`). These invariants are checked on every plan:

- the money adds up;
- no cap is exceeded;
- nothing is funded with a pending or failing metric, or with an unverified creative condition.

**Step 7: write the row** (`agent/writer.py`). It produces the 8 columns:

- allocations and unallocated money;
- the decision metrics;
- creative recommendations;
- comparisons;
- evidence references;
- a rationale that also says what would change the plan.

## 6. Where AI is used, and where it is not

**Design rule: the model observes and words; code calculates.** Language models can misread numbers. So every dollar, rate and count comes from code, and the model is used only for things code cannot do:

| Use | Why a model | Safety net |
| --- | --- | --- |
| **Creative clearance** ("does the image show the Nashik address?") | Requires looking at pixels | Answer is `yes`, `no` or `unknown`; only `yes` passes. Benchmarked first |
| **Cross-checking complex wording** (blocks, dated caps) | Free text is varied | Can only fill gaps; disagreements are recorded and the rule's value is kept |
| **Reading A/B results** | Explaining what a result means | Numbers stay deterministic; the model adds one sentence |
| **Creative and test ideas** | Writing a brief | Suggestions citing unknown ads or sources are dropped |

The model is `qwen3-vl:4b-instruct`, a small vision-language model that runs **locally** through Ollama.

- **No cloud API:** no keys, no per-token cost, and no data leaves the laptop.
- **Small size:** a 4B model fits easily in 31 GB of RAM.
- **Videos:** the agent can't send a video directly, so FFmpeg extracts frames (for example at 00:00, 00:03.5 and 00:09). Each frame is labeled with its timestamp, so findings can be cited ("at 00:03 the screen says 'Order ahead in the app'").

### Caching and resuming

Every model answer is saved under a fingerprint of everything that affects it: the image bytes, the question, the model name and the prompt version. Asking the same thing again reads the saved answer instead of calling the model. Because of this:

- an interrupted run continues where it stopped;
- reruns give identical results;
- the final run is fast if the cache was filled earlier.

### Priorities when time is short

Model work is split into four tiers:

1. Clearance checks (mandatory).
2. Wording cross-checks.
3. A/B readings and test designs.
4. Creative ideas.

`--plan-run` uses **measured** call speeds to work out which tiers fit before a deadline. It drops tiers from the bottom and never skips clearance silently.

## 7. Testing the model before trusting it

Before the real run, `benchmarks/run_benchmark.py` tests the model on assets whose correct answers were written down by hand after viewing them:

- 4 description tasks: a product image, a text-heavy image, a carousel and a video;
- 7 clearance checks, including real traps (an Amul ad for a Nashik store that shows a Sambhajinagar address);
- 6 tricky requests to interpret.

`benchmarks/acceptance.py` then applies criteria that were **fixed before any result existed**:

- **Zero false "yes" clearance answers.** A false yes would fund an ad that breaks a client's rule.
- At least 70% clearance accuracy.
- 100% valid JSON on clearance replies.
- Consistent answers on repeated calls.
- A speed limit per call.

If a blocking criterion fails, the workflow stops. If only an optional capability fails, the model is switched off for that use and rules are used instead.

The hand-written answers are **never** used for real decisions. A test fails if production code even mentions the answer file.

## 8. The evaluator: checking our own work

`evaluation/main.py` is a separate program. It recomputes spend, outcomes and rates **with its own SQL**, without reusing the planner's code, so a bug in one is unlikely to hide in the other. For each case it checks three stages, matching the problem statement:

- **Evidence:** right records, right scope, nothing after `as_of`.
- **Reasoning:**
  - metrics recomputed correctly;
  - comparisons describe both arms and what varied;
  - clearance verified by a real model;
  - model and rule readings agree, or the disagreement is flagged.
- **Decision:** within budget, caps and eligibility; the secondary limit is respected; the objective is followed.

Verdicts:

- **PASS:** everything checked out.
- **REVIEW:** something a human should look at, e.g. wording written by rules, or a rule-vs-model disagreement.
- **FAIL:** a real error.

"Mutation tests" break a correct row on purpose and confirm that the evaluator catches it.

## 9. Important design decisions (and why)

| Decision | Reason |
| --- | --- |
| Deterministic planner, model only for perception and wording | Numbers must be exact and repeatable; small models make arithmetic mistakes |
| Unverified = not funded | Safer to leave money unspent than to break a client's signed rule |
| A local model, not a cloud API | Free, private, reproducible; no keys to leak |
| Read-only data access | The supplied dataset must never change |
| Every value remembers its source | Answers can be cited and audited |
| Content-addressed cache | Resumable, repeatable runs |
| Criteria fixed before results | Prevents moving the goalposts |
| Stop-and-report instead of fallbacks | Problems are visible; nothing is silently mocked |
| Evaluator with independent SQL | Catches planner bugs instead of repeating them |
| A comparison credits one element only if one was changed | The problem statement requires it; otherwise credit goes to the full ad |

## 10. Limitations (be honest about these)

- **The real model has not run yet.** Its accuracy and speed are unknown until the benchmark runs.
- **The benchmark is small:** 4 + 7 + 6 items. Passing it is necessary, not proof of accuracy on all 500 requests.
- **A 4B model is small.** It may miss small text in images, which is why "unknown" is allowed and is treated as not cleared.
- **Rule-based wording reader:** unusual phrasing may be missed. The model cross-check and the evaluator's disagreement flags reduce that risk, but don't remove it.
- **Element credit in comparisons** comes from the declared change text and may be wrong when two changes are described as one.
- **Reproducibility across machines:** temperature 0 is used, but GPU maths can differ slightly. The cache makes reruns identical on the same machine.

## 11. How to run it

```bash
python code/main.py --check                                    # is everything installed?
python -m unittest discover -s code/tests                      # all tests
python code/run_all.py --deadline 2026-12-14T12:00+05:00       # safe workflow, stops before the final run
python code/run_all.py --deadline 2026-12-14T12:00+05:00 --approve-final
python code/evaluation/readiness.py                            # what is still missing for submission?
```

## 12. Likely interview questions, with short answers

- **Why not let the model decide the budget?** The numbers must be exact and auditable. The model observes images and words suggestions; code calculates.
- **What happens when data is pending?** It cannot justify spending. The option is rejected with the reason "pending", and the rationale says the plan would change once the result settles.
- **How do you avoid using future data?** Every query filters on `as_of`, and the evaluator independently fails any citation published after it.
- **How do you know the evaluator works?** Mutation tests break correct rows on purpose (over budget, a future citation, a wrong secondary value, a mock trace), and each must FAIL.
- **What if the model is wrong about an image?** "Unknown" counts as not cleared. The benchmark blocks the run on any false "yes". Every verdict is saved with its evidence and frame reference for review.
- **How is cost reported?** From Ollama's own token counts. Reused cached answers are counted once at their original cost, and the dollar cost is $0 because inference is local.
