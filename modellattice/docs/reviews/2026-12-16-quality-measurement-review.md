# ModelLattice: measuring model quality

Dec 16, 2026 · @Obaidul

> Saved verbatim from the review as received. An implementation log with
> what was confirmed, what changed and what remains open is at the end
> ("Implementation status").

## Summary and recommendation

ModelLattice already measures quality per task type, but its published scores look more certain than they are. On 16 December 2026, 69 of 525 active offerings had a quality score for structured-extraction@1.

Five problems limit how far Agent OS can rely on these scores:

- Intervals built from 3 to 5 tasks often show a perfect score with no uncertainty.
- Those small samples are rated maturity S3.
- A task type with no data is answered with another task type's score.
- Free variants rank first at a cost of $0.00.
- The results shown were 20 days old, while the design plans weekly runs.

Fix these first. Then grow the evaluations to the scale the MVP design sets: about 50 tasks per profile, 3 repeats, weekly. After that, add Agent OS's candidate models, a tier per task type and feedback from Agent OS quality gates.

## Current state

Quality measurement is designed and running, at a smaller scale than the MVP design sets. The live catalog holds 586 offerings, with 307 evaluation runs, 1,079 results and 4,898 measurements.

| Area | Live, 16 December 2026 | MVP design (v0.2, section 9) |
|---|---|---|
| Task profiles | Task banks for 5 profiles in code | 5 profiles |
| Tasks per profile | About 3 to 5 | About 50, each run at least 3 times |
| Offerings scored | 69 of 525 on structured-extraction@1 | 40 to 60 priority offerings on every profile |
| Result age | 20.2 days on the top recommendations | Weekly runs |

Claude Haiku 5.5 and Claude Sonnet 5.5, likely Agent OS candidates, have no score. Model lines such as Haiku, Sonnet and Opus are linked as relationships, but no tier is published per task type.

## Findings

Seven findings, checked against the live API and the source code at commit 793a906. The first three can mislead a consumer today; the last is not yet confirmed.

| Finding | Evidence | Effect on model choice |
|---|---|---|
| Intervals overstate certainty | A normal approximation over 3 to 5 task scores (app/evals/stats.py). 46 of the 69 scores have a zero-width interval | A model passing 3 of 3 tasks looks as proven as one passing 300 of 300 |
| Maturity is overstated | All 69 scores are rated S3, though built from 3 to 5 tasks | A quick check cannot be told apart from a full evaluation |
| Another task type's score is returned | The lookup falls back to any task profile's measurement (app/services/ranking.py, line 108). An unknown profile, no-such-profile@1, returns 69 S3 scores | A score measured on one kind of task is presented as another's |
| Free variants rank first | 13 offerings are :free variants. The top quality-first result costs $0.00 | Free variants usually carry rate limits, and their cost skews comparisons |
| Results are stale | The top recommendations show results 20.2 days old | Model and price changes in that time are not reflected |
| Agent OS candidates are unscored | Claude Haiku 5.5 and Claude Sonnet 5.5 have no score on structured-extraction@1 | Agent OS cannot compare them on quality |
| Failures may be scored as zero | 23 offerings score exactly 0.0 on structured-extraction@1. Not yet confirmed | If failed calls count as 0, the design rule that missing evidence is never a zero is broken |

## Recommended changes

Six fixes come first, in this order, because they correct what is published today. Five additions follow.

### Fixes

| # | Change | Where | Finding |
|---|---|---|---|
| 1 | Compute intervals with the Wilson score method for pass or fail results, and a bootstrap for graded scores. Return the task count | app/evals/stats.py | Intervals |
| 2 | Set a minimum sample size for each maturity level, for example S3 only from 30 tasks | Maturity assignment | Maturity |
| 3 | Return not_evaluated when the requested task profile has no measurement, and refuse unknown profiles | latest_measurement, app/services/ranking.py | Wrong task type |
| 4 | Flag free variants and leave them out of rankings unless asked for | Recommender | Free variants |
| 5 | Run evaluations weekly, and mark results older than 14 days as stale | Scheduler, freshness | Stale results |
| 6 | Check how failed calls are scored; record them as failed runs, not zeros | Evaluation runner | Zero scores |

### Additions

| # | Change | Purpose |
|---|---|---|
| 7 | Grow each task bank to about 50 tasks, run 3 times each | Reach the sample size the design sets |
| 8 | Add Agent OS's candidate models to the priority evaluation list | Score the models Agent OS chooses between |
| 9 | Map Agent OS capabilities to existing profiles, such as research to rag_qa and brief writing to summarization; add a profile only where none fits | Reuse existing task banks |
| 10 | Publish a tier per task profile, derived from score lower bounds, in /v1/compare and /v1/recommend | Replace the hand-set tiers Agent OS uses today |
| 11 | Accept Agent OS gate results through /v1/feedback: offering, task profile, verdict and cost, without prompts or responses | Update scores from production outcomes |

## Scoring and selection method

Rank offerings by a lower confidence bound that stays honest for small samples, then choose by cost per accepted result. Judging follows the design: code checks where possible, otherwise a judge model from another developer, calibrated against human labels.

### Confidence bound

For pass or fail results, the 95% Wilson score interval gives these lower bounds for a perfect result. The current method gives 100% in every row.

| Tasks passed | Wilson lower bound |
|---|---|
| 3 of 3 | 44% |
| 5 of 5 | 57% |
| 30 of 30 | 89% |
| 50 of 50 | 93% |

Graded scores, such as 0.8, need a pass threshold per task profile before they give a pass rate.

### Selection rule

First remove offerings whose lower bound is below the task's minimum. Then choose the lowest cost per accepted result: (call cost + checking cost) ÷ pass rate.

Illustrative figures, with checking at $0.010 per attempt:

| Offering | Call cost (USD) | Pass rate | Cost per accepted result (USD) |
|---|---|---|---|
| Better | 0.020 | 95% | 0.0316 |
| Cheap | 0.005 | 40% | 0.0375 |

The cheap offering's call costs a quarter as much, yet each accepted result costs 19% more. The formula assumes retries are independent and checks are reliable, and leaves out delay.

## Delivery plan, risks and open decisions

### Phases

1. **Correct the published scores.** Fixes 1 to 6. Done when unknown task profiles return no score and every interval reflects its sample size.
2. **Reach the designed scale.** Additions 7 and 8. Done when priority offerings, including Agent OS's candidates, hold S3 scores under the new thresholds.
3. **Serve Agent OS.** Additions 9 and 10. Done when Agent OS selects using published quality instead of hand-set tiers.
4. **Learn from production.** Addition 11. Done when scores update from Agent OS gate results. This depends on Agent OS quality gates, which are not running yet.

### Risks

| Risk | Response |
|---|---|
| Evaluation spend grows: 50 tasks × 3 repeats × 60 offerings is 9,000 calls per profile each week | Keep the weekly spend cap; evaluate priority offerings first |
| Stricter intervals make most offerings look unproven at first | Show sample size and maturity so users see why |
| A judge model favours certain styles | Use a judge from another developer; calibrate against human labels |
| Models have seen the test examples | Keep task banks private and refresh them |
| One tenant's feedback misleads others | Keep tenant feedback separate unless sharing is agreed |

### Open decisions

- [ ] Which Agent OS capabilities map to existing task profiles, and which need new ones?
- [ ] What minimum pass rate does each task profile need?
- [ ] What sample size should each maturity level require?
- [ ] Should free variants appear in recommendations at all?
- [ ] What weekly evaluation spend cap applies?
- [ ] Should catalog reads require a key? They are open today, and the deployment reports itself as development.

## Sources

- ModelLattice overview: live catalog and evaluation counts, read 16 December 2026
- ModelLattice API description, with responses from /v1/recommend, /v1/compare and /v1/offerings/{id}/regression
- ModelLattice evidence page
- ModelLattice Concept and MVP v0.2 and AI Model Intelligence Platform: Concept and Architecture Decisions v0.1, project documents
- ModelLattice source code at commit 793a906: app/evals/stats.py and app/services/ranking.py

---

## Implementation status

### Verification of the findings (2026-12-16, production + code at 793a906)

All seven findings were confirmed. The seventh, marked "not yet confirmed",
was the largest:

| | Production measurements |
|---|---|
| Built entirely from failed provider calls, published as 0.0 / S3 | 108 |
| Some failed calls averaged in as zeros | 18 |
| Clean | 181 (56 distinct offerings) |

The failures were HTTP 402 (out of credits), 429 (free-tier daily quota),
404 (no endpoint, including `:batch` slugs) and timeouts, almost all from
batch runs before the OpenRouter account had credits. Two problems not in
the review were also found:

- The batch target picker selected `:batch` slugs, which 404 on chat
  completions.
- Substitution relationships were inferred from pairs of these 0.0 scores,
  so two models that were both rate-limited looked like substitutes.

### Phase 1 (fixes 1-6): implemented

| # | Status | Where | Notes |
|---|---|---|---|
| 1 | Done | `app/evals/stats.py` | Wilson for pass/fail and for graded means (conservative for [0,1] scores). A bootstrap was not used: on 3 identical scores it collapses to zero width. Values now carry `n`, `pass_rate`, `pass_ci`, `failed_calls` |
| 2 | Done | `app/evals/stats.py::maturity_for` | S3 ≥ 30 scored tasks, S2 ≥ 1. All current runs become S2 |
| 3 | Done | `app/services/ranking.py::latest_measurement`, `app/task_profiles.py` | No cross-profile fallback; unknown profiles get 422 (REST) or an error (MCP) |
| 4 | Done | `app/services/recommender.py`, `app/services/variants.py` | `:free` excluded from `/v1/recommend` unless `include_free_variants`; `is_free_variant` on every result |
| 5 | Partly done | `app/services/recommender.py` | `eval_stale` past 14 days. Weekly runs NOT scheduled: evals spend money and stay a deliberate action until decided |
| 6 | Done | `app/evals/runner.py` | Failed calls and judge failures recorded with `score=None`; nothing published if nothing was scored |

Correcting what was already published: `scripts/recompute_eval_scores.py`
recomputes every platform-eval measurement from its `EvalResult` rows. It
withdraws (status `not_evaluated`) the ones with no scored task, keeps the
original value under `value.previous`, and removes and rebuilds substitution
edges derived from changed scores.

Found while rolling the correction out to production: relationship
inference (`app/relationships/infer.py`) had been failing on every
scheduler run since 2026-11-26 with `MultipleResultsFound`, which the
scheduler logged and swallowed. The upsert keyed substitution edges on the
offering pair alone, although they are per task profile. It is now keyed
on the task profile as well, and each insert is flushed.

Once that fix deployed, the scheduler's first successful run in three
weeks wrote 2,660 substitution edges (3,150 in total). 2,165 of them rested
on two models that both scored perfectly on 3-5 tasks. Substitution
inference now requires both scores to be S3 (30+ scored tasks), and each
run retires edges it wrote earlier that current evidence no longer
supports, including 156 that pointed to deleted measurements. With today's
task banks this leaves no evidence-derived substitution edges until
addition 7 lands. Fix 4 was also widened: any offering with a known $0
price counts as free, which catches OpenRouter's "Free Models Router"
(no `:free` suffix).

### Phase 2 (additions 7 and 8): built, not yet run in production

- Five private `@2` banks of 50 tasks each, authored outside git and
  uploaded to the `task_profile` table. All pass the upload validator: for
  code-edit, every bug is proven to fail its tests and every fix to pass.
- Repeats (n stays the task count), truncation handling for reasoning
  models, text-output and tool-calling filters, and the `agent-os`
  priority set (GPT-6 luna, sol, astra).

Local live check, `openai/gpt-6-luna`, one attempt per task, about $0.11
in total:

| Profile | n | Mean | 95% interval | Maturity |
|---|---|---|---|---|
| structured-extraction@2 | 50 | 0.996 | 0.92–1.00 | S3 |
| tool-use-agent@2 | 50 | 1.000 | 0.93–1.00 | S3 |
| code-edit@2 | 50 | 1.000 | 0.93–1.00 | S3 |
| rag-qa@2 | 50 | 0.970 | 0.88–0.99 | S3 |
| summarization@2 | 50 | 0.941 | 0.84–0.98 | S3 |

These are the first S3 scores ModelLattice has produced. Two
structured-extraction misses turned out to be a scorer strictness issue (a
trailing full stop) and an ambiguous date in the bank. Both are fixed.

The cheapest candidate is at or near the ceiling on three profiles, so
these banks may not separate luna, sol and astra. That still supports a
decision ("all pass; the lower bound is ~0.93; choose the cheapest"), but
a harder tier would be needed to rank them on quality.

### Banks hardened, and an admin page for running evaluations

- Each v2 bank is now 25 standard + 25 hard tasks, and scores report
  `by_difficulty`. Calibration on `gpt-6-luna` after hardening:

  | Profile | Standard pass | Hard pass |
  |---|---|---|
  | structured-extraction@2 | 100% | 100% |
  | tool-use-agent@2 | 100% | 88% |
  | code-edit@2 | 100% | 96% |
  | rag-qa@2 | 100% | 96% |
  | summarization@2 | 80% | 76% |

  The hard tier barely separates GPT-6-class models. `gpt-6.2-sol` also
  scored 100% on tool use. Summarization's misses are all word-limit
  overruns. Until harder banks exist, these profiles answer "is this model
  good enough?", and cost decides between models that pass.
- `/admin/evals` (login, CSRF, 404 unless `ADMIN_PASSWORD` is set) queues
  jobs, previews cost, and shows credit, banks, coverage and job history.
  The scheduler service runs the jobs, and has an optional schedule that is
  off by default. Verified locally:
  - a real queued job ran in the worker (`gpt-6.2-sol`, tool use: 1.00,
    S3, $0.057 against a $0.048 estimate) and was served by `/v1/compare`
    immediately;
  - a real cancel stopped a running job after 7 attempts ($0.007) with no
    partial score published.

### Corrections after the first production pilot (2026-12-17)

- **Wrong candidate list.** The `agent-os` set was GPT-6 luna, 6.2-sol and
  6.3-astra. Agent OS's own `model-selection.json` lists six models, and
  only luna was on both. The set now mirrors that file. The first pilot was
  cancelled at 418 of 2,250 attempts, after spending $0.57.
- **The judge's developer wasn't checked.** Only self-judging was blocked,
  and the `same_provider_as_candidate` flag compared the host, so it was
  true for every OpenRouter pair. The runner now refuses a judge from the
  candidate's own developer, and batch selection skips such candidates with
  a reason. The default judge is `qwen/qwen4-max`, from a developer none of
  the six candidates come from.
- **Queueing from the page.** A spend-confirmation checkbox kept being lost:
  Preview and refusals reset it, along with the cap. It's replaced by a
  server-side confirmation step that keeps the form values and refuses a cap
  above the remaining credit.

### Still open

- The open decisions listed above. Phase 1 uses the review's suggested
  values as defaults: S3 at 30, free variants excluded, stale after 14 days.
- Ranking by the lower confidence bound and choosing by cost per accepted
  result ("Scoring and selection method"). Not part of fixes 1-6; best done
  together with addition 10.
- Additions 7-11 (Phases 2-4).
