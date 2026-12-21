# ModelLattice

Explainable, evidence-backed AI model decision intelligence. Give it a task
and your constraints; get ranked, explainable model recommendations with
cost estimates, fallbacks and links to the evidence behind each answer.

This is the week 1-4 foundation described in
`../ModelLattice_Concept_and_MVP_v0.2.docx` (Section 12, "12-Week Delivery
Plan"): the identity spine, attribute registry, pricing, a first UMNE v0
decision engine, UMFR v0 feedback ingest, and both the REST API and the MCP
server that expose them.

## What's here

```
app/
  models/        SQLAlchemy models: identity spine, UMIM measurements,
                  pricing, UMRG relationships, task profiles/policies,
                  eval runs, UMFR feedback, the recommendation audit log.
  schemas/        Pydantic request/response contracts.
  services/
    cost.py        Cost-per-1k-tasks estimation from current pricing.
                    PricePoint.state (app/models/types.py::PriceState) makes
                    pricing an explicit state, not a number that might be a
                    sentinel: "known" (a real, trustworthy amount) or
                    "variable" (OpenRouter's documented convention for its
                    auto-routers - e.g. openrouter/auto reports -1 per
                    token, meaning "depends on the routed model", which
                    this project used to store literally as -$1,000,000 per
                    1M tokens and treat as a real negative price). A
                    variable row's amount is always null - never the
                    sentinel number - set once, in app/connectors/base.py::
                    upsert_price, the one place every connector's prices
                    pass through. _is_known_price() gates every cost
                    calculation (estimate_cost_per_1k_tasks, ranking.py's
                    catalog-wide cost dimension, the eval runner's real-
                    money budget tracking) on BOTH state and a sane amount -
                    defense in depth for any row not written through
                    upsert_price (seed data, a migration backfill). $0
                    stays a valid "known" price (real free tiers). More
                    states (negotiated, not_applicable) are data to add
                    once a real source needs one, not speculative design
                    for sources this project doesn't ingest yet.
                    pricing_freshness() reports verification age, not last-
                    changed age: PricePoint.last_verified_at is bumped on
                    every connector run that re-confirms a price (even
                    unchanged ones, which write no new row by design),
                    while effective_from only moves when the amount
                    actually changes. Before this, the dashboard's
                    freshness figure read ~5% even right after a full
                    connector refresh, since most prices don't change
                    between runs. Measured per active (non-deprecated/
                    retired) offering, against the stalest of its current
                    rows. Falls back to effective_from for rows written
                    before this column existed - never credits a
                    verification that wasn't recorded.
    recommender.py UMNE v0: hard filters -> Pareto ranking -> policy order.
  api/            FastAPI routers: catalog, recommend, feedback, dashboard.
  templates/      Server-rendered Jinja2 templates for the internal
                  dashboard below - no SPA, no build step.
  static/         icon.svg (favicon / app-icon, navy rounded-square
                  backdrop) and logo-mark.svg (the same triangular-
                  lattice glyph, transparent, for the dashboard header
                  where it sits directly on the navy header bar) - hand-
                  authored SVG, no image-generation tool used. Mounted
                  at /static in app/main.py.
  main.py         App entrypoint.
  version.py      Build versioning policy: the human-managed release
                  version from pyproject.toml, combined with a build
                  timestamp the Dockerfile stamps into the image at
                  build time (never git-SHA-based - .dockerignore
                  deliberately excludes .git). Updates automatically on
                  every build, zero manual bump effort. Shown in the
                  FastAPI `version` field (visible on /docs), GET
                  /health, and the dashboard footer on every page.
                  Falls back to "dev" for an un-dockerized local run.
mcp_server/
  server.py       MCP tools (find_models, recommend_model, compare_models,
                  estimate_cost, get_alternatives, report_outcome,
                  check_regression), calling the same service layer as
                  the REST API.
app/monitoring/regression.py  Latency and error-rate regression
  detection (v0.2 Section 12, week 10) from two real evidence sources
  (eval history, UMFR feedback), kept as independent axes - a judge
  scoring a candidate poorly is a quality result, never counted as a
  reliability error. GET /v1/offerings/{id}/regression. Returns
  insufficient_data rather than a verdict when either window is too thin.
app/attribute_registry.py  The governed UMIM attribute registry (v0.1
  Section 3, "metadata-driven design"): a new capability is a data row
  here, not a schema migration. Single source of truth for both
  scripts/seed.py and app/connectors/registry.py, which calls it at the
  start of every connector run so an attribute added after initial
  seeding is never silently used without being registered.
app/connectors/
  base.py         Shared pipeline: identity resolution, price history
                  (never overwritten - old row closed, new row opened),
                  evidence-backed attribute measurements, change detection
                  (a model dropped from a run is marked deprecated, not
                  deleted; reappearing reactivates it). Third-party
                  benchmark indices (see openrouter.py below) get their
                  own EvidenceSource row (type=third_party), separate from
                  the connector's own official_doc catalog evidence - the
                  two provenances are never conflated under one row.
  openrouter.py   Real connector: OpenRouter's public, keyless /models API
                  (~470 offerings across ~60 developers, with live pricing
                  and feature flags). No API key to manage. Also extracts,
                  where the catalog has them: media modality flags beyond
                  vision (audio in/out, video in), and OpenRouter's own
                  bundled third-party Artificial Analysis benchmark scores
                  (intelligence_index D03, coding_index D04, agentic_index
                  D06) - real relative-capability scores at zero extra
                  cost, since this data rides along with the same catalog
                  fetch already used for pricing/identity. Coverage is
                  partial and never padded: ~96/468 offerings have
                  intelligence_index, ~166 coding_index, ~136 agentic_index
                  as of this writing; absent means the source genuinely
                  has no score for that model, never guessed as 0.
  developer_map.py  Id-prefix -> developer display name (governed data).
  openai_pricing.py, anthropic_pricing.py, google_pricing.py  Direct-
                    from-provider pricing - real web sources, not APIs:
                    each fetches the provider's own pricing page
                    directly over plain HTTP (no browser needed in any
                    of the three, though each page turned out to embed
                    its data completely differently - compact JSON
                    arrays, a plain HTML table, and HTML-escaped tables
                    inside a markdown page, respectively - Google moved
                    to that from a markdown-template format in 2026-12) and
                    cross-checks it against OpenRouter's resale pricing
                    for the same models. A page that loads but yields
                    no rows (its layout changed) is reported as a
                    FAILED connector run, never as a quiet success.
                    Every parsing rule was empirically confirmed against
                    models already priced via OpenRouter before being
                    trusted (7 for Anthropic, 5 for Google, 4 for
                    OpenAI, all exact matches) - richer rows/cells this
                    session couldn't confidently map are skipped, never
                    guessed, since a wrong guess under the high-trust
                    "official_doc" label is worse than no data. None of
                    the three invents a Model from a raw provider slug
                    or display name - each only attaches a new Offering
                    to a Model it can already find via the existing
                    OpenRouter offering, so none of them can repeat the
                    free/batch duplicate-identity bug fixed earlier in
                    this project. An unmatched model is skipped and
                    counted, not guessed. One genuine discrepancy found
                    this way and kept, not corrected away: OpenRouter
                    prices Gemini 3.8 Flash about 10% above Google's own
                    direct price (confirmed on both sides) - every other
                    cross-checked model across all three providers
                    matched exactly. google_pricing.py also parses real
                    UMIM D11 governance evidence from the same already-
                    fetched page ("Used to improve our products", Paid
                    Tier column): all 19 matched Google offerings show
                    `no_training_on_inputs = true`, written as both a
                    Measurement and `offering.api_features` (what the
                    recommender's hard-constraint filter actually reads)
                    - verified live that `/v1/recommend` with
                    `no_training_on_inputs: true` now includes all 19,
                    which was impossible before this. OpenAI's and
                    Anthropic's pricing pages have no equivalent row;
                    their data-usage policy more likely lives on a
                    separate privacy/enterprise page, not yet checked.
  epoch_ai.py       The first UMIM D01 (Identity & Architecture) connector:
                    Epoch AI's "Notable AI models" dataset
                    (epoch.ai/data/all_ai_models.csv) - a free, CC-BY
                    research dataset, plain CSV over HTTP, no auth, no
                    JS rendering. Writes MODEL-level (not Offering-level)
                    measurements - parameter_count, training_compute_flop,
                    open_weights, model_accessibility - since these are
                    properties of the canonical model regardless of which
                    host serves it, plus sets Model.release_date directly
                    (a column that existed since v0.2 but had no real data
                    source until now). Matched by Model.family, normalized
                    (hyphens/dots/underscores/spaces collapsed to one
                    space, case-folded) since the two sources format names
                    differently ("GLM 5.3" vs Epoch's "GLM-5.3") - still a
                    full structural match, never fuzzy; recovered 48 real
                    matches (106 -> 154) over a naive exact-string
                    comparison, verified by eye. Also requires the two
                    sides' developer names to overlap as substrings
                    ("Z.ai (Zhipu AI)" vs our "Zhipu AI", "Google
                    DeepMind" vs our "Google") before attaching, so a
                    same-named model under a genuinely different developer
                    is skipped, never guessed. Deliberately honest about
                    sparsity: closed frontier models (Claude Opus 5.5,
                    GPT-5.5, Gemini 3.1 Pro) correctly show no
                    parameter_count/training_compute_flop (undisclosed by
                    the labs), while open-weight models (GLM, Gemma)
                    correctly do - confirmed live, never backfilled.
                    `app/connectors/base.py`'s write helpers gained an
                    optional `subject_type` parameter for this (default
                    Offering, unchanged for every other caller) rather
                    than duplicating the append-only/idempotent-rewrite
                    logic for Model-level attributes.
  epoch_benchmarks.py  Epoch AI's Benchmarking Hub archive
                    (epoch.ai/data/benchmark_data.zip, CC BY 4.0): Epoch's
                    own runs of GPQA Diamond and OTIS Mock AIME 2024-2025,
                    stored on the Model as the `science` and `mathematics`
                    domain scores. A run attaches only by exact id (setting
                    suffix removed; a snapshot date too when Epoch ran one
                    dated snapshot), with matching developers. The best
                    setting is kept and named in the measurement's context.
                    A missing file or column fails the run rather than
                    withdrawing scores that are still published.
app/relationships/infer.py  UMRG v0 relationship inference: naming-
  convention tiers (Pro/Mini/Nano/Lite suffix, Anthropic's Haiku/Sonnet/
  Opus line), version lineage (same family name with a trailing bare
  numeric version - "Claude Opus 4.5" -> "Claude Opus 5" -> "Claude Opus
  5.5" - chained into Model.lineage_parent_id plus a LINEAGE edge per
  adjacent pair), and evidence-derived substitution (two offerings
  evaluated on the same task profile with close scores). All three
  upsert by (type, source_id, target_id), so re-runs update rather than
  duplicate. Lineage is deliberately conservative: a family whose
  "versions" mix date codes (e.g. "2407") with small semantic numbers
  (e.g. "4") is skipped entirely - the two numbering schemes aren't
  comparable, and sorting them together would misrepresent release
  order - and codenamed releases (GPT-5.6 "Luna", Gemini "Carbon") are
  never ordered, since there's no public codename-to-sequence mapping to
  go on. Against the real catalog this writes 36 lineage edges across 13
  genuine version chains (Claude Fable/Haiku/Opus/Sonnet, GPT, GLM, Grok,
  Aion, Mistral Large/Medium/Small, Muse Spark, Pareto) - verified
  correct both by direct SQL (Claude Opus's full 4.1->4.5->...->5.5 chain)
  and by loading a real offering page in the dashboard. This module
  deliberately does NOT invent cross-developer "A substitutes B" claims
  with no evaluation behind them.
app/services/alternatives.py  Bidirectional relationship traversal
  (v0.1 Section 6.3), shared by GET /v1/alternatives and the MCP
  get_alternatives tool - an edge A->B is traversable from B's side too,
  using the independently-worded reverse_profile.
app/services/ranking.py  Ranks offerings by any numeric UMIM capability
  dimension (intelligence_index, coding_index, agentic_index,
  parameter_count, training_compute_flop, max_context_tokens,
  p95_latency_ms, task_quality_score, plus cost_per_1k_tasks_usd), in two
  modes shared by GET /v1/compare, POST /v1/recommend (policy
  `capability_weighted`) and the dashboard's offerings list:
  - relative: min-max within the set being compared (generalizes the
    `balanced` policy's cost/quality math). Scores only mean something
    inside that set - "best of these 3".
  - absolute: PERCENTILE RANK against the whole catalog ("top 7% of all
    models"), comparable across queries. Percentile rather than min-max
    against the catalog range because several dimensions span orders of
    magnitude (training compute 9.6e22 to 9.4e26 - linear scoring would put
    the median model at ~0.4%); relative mode log-transforms those too.
  The catalog reference set uses only the LATEST measurement per subject
  (measurements are append-only history), one value per model (OpenRouter
  lists :free/:batch/multi-host variants of the same model), and skips
  deprecated/retired offerings. Unknown is not unsupported: a missing
  value is null, never 0, and never drops the candidate. Because averaging
  only known dimensions would let a sparsely-evidenced model beat a well-
  evidenced one, every result carries `coverage` (known weight / requested
  weight) and full-coverage candidates sort first - e.g. Claude Opus 5.5
  (top reasoning score, no published parameter count) ranks below GLM 5.3
  when both reasoning and parameter_count are requested. Examples:
    GET /v1/compare?offering=<id>&offering=<id>&dimension=intelligence_index&dimension=coding_index&weight=2&weight=1&mode=absolute
    POST /v1/recommend {"policy":"capability_weighted","mode":"absolute",
      "dimensions":[{"attribute_key":"intelligence_index","weight":2},
                    {"attribute_key":"cost_per_1k_tasks_usd"}]}
    /dashboard/offerings?dim=training_compute_flop&mode=absolute
  Without `dimension`/`dimensions` every existing endpoint behaves exactly
  as before. `capability_weighted` deliberately does not require quality
  evaluations (cost and quality are opt-in dimensions), so it works on a
  catalog where nothing has been evaluated yet. Not yet exposed through the
  MCP tools.
scripts/derive_relationships.py  CLI to run both inference methods.
scripts/repair_model_identity.py  One-time (idempotent) cleanup for a real
  data bug found after the first live connector runs: OpenRouter's
  ":free"/":batch" commercial-tier variants (100 of 468 offerings) had
  each gotten their OWN Model row instead of being a second Offering of
  the existing Model - see the file's docstring and
  tests/test_openrouter_identity.py. Fixed going forward in
  app/connectors/openrouter.py; this script merges what was already
  ingested before the fix (run once if you seeded a catalog before this
  commit; a clean run_connectors afterward creates no duplicates).
migrations/       Alembic migrations (Postgres is the system of record).
app/api/dashboard.py + app/templates/  Internal dashboard (v0.2 Section
  12, week 4 "internal dashboard" / week 10 "savings and quality
  dashboard") - server-rendered, not a SPA: an overview (catalog counts,
  pricing freshness, recent connector/eval activity), a filterable/
  searchable offerings browser, and a per-offering detail page (prices,
  measurements, relationships, eval history, a live regression check).
  Every number comes from the same service functions the REST API and
  MCP server use - nothing is duplicated or precomputed separately.
app/evals/
  tasks/            Real task banks, one module per profile:
                    structured_extraction_v1.py (5 JSON-extraction tasks),
                    code_edit_v1.py (3 genuinely buggy Python files + real
                    pytest tests from app/evals/data/code_edit_v1/),
                    tool_use_agent_v1.py (3 function-calling tasks with a
                    real OpenAI-compatible `tools` schema),
                    rag_qa_v1.py / summarization_v1.py (judge-scored;
                    each also builds its own judge rubric prompt).
  scorers.py        Deterministic scoring for the first three profiles:
                    JSON schema + field-level F1, an actual pytest
                    subprocess run (sandboxed temp dir, timeout, isolated
                    Python), and an exact/synonym/commutative-aware check
                    of the real function call emitted. Plus
                    score_via_judge() for the other two, which only
                    parses an already-obtained judge completion - the
                    HTTP call itself lives in model_client.py.
  model_client.py   Real OpenRouter chat-completions client (text and,
                    for tool-use-agent, function-calling). Refuses to run
                    (NoLiveKeyError) rather than reuse an unrelated API
                    key already present in the environment.
  stats.py          95% Wilson interval over an eval run's scores, and
                    maturity thresholds (S3 needs 30 scored tasks).
  runner.py         Ties it together per profile kind (text/code/tools/
                    judge): weekly + per-run budget caps (covering BOTH
                    the candidate's and, where used, the judge's call
                    cost), EvalRun/EvalResult writes, aggregate
                    task_quality_score Measurement with CI and S2/S3
                    maturity. Raises JudgeRequiredError rather than let a
                    judge-scored profile fall back to self-grading.
app/connectors/registry.py  The one list of registered connectors, and
  run_connector()/run_all_connectors() - fetch+ingest with the error
  captured in the result rather than raised, so one connector's failure
  (network, provider outage, a changed page format) never blocks the
  others. Shared by the CLI and the scheduler below; adding a new
  connector (e.g. a future direct-from-provider one) is one dict entry.
app/scheduler.py  Periodic refresh: runs every registered connector,
  then re-derives relationships, on a fixed interval
  (CONNECTOR_REFRESH_INTERVAL_HOURS, default 6). Also the worker for
  evaluation jobs: it runs only jobs queued on /admin/evals, plus the
  scheduled job once an admin turns the schedule on (off by default).
app/evals/jobs.py  The one code path for a batch of evaluations - CLI,
  admin page and schedule all use run_eval_job - plus preview/cost
  estimate, the OpenRouter credit check, the queue and restart recovery.
app/api/admin.py, app/admin_auth.py  The /admin/evals page and its login
  (404 unless ADMIN_PASSWORD is set).
scripts/
  seed.py           Illustrative dev data: 3 providers, 4 offerings,
                    pricing, one eval per offering, relationships.
  run_connectors.py  CLI to run a connector once and print an ingest summary.
  scheduler_daemon.py  Long-running process wrapping app/scheduler.py -
                    run it as its own service, separate from the web app.
  run_eval.py        CLI to run a REAL evaluation against a live offering.
  recompute_eval_scores.py  One-off correction of scores published before
                    the 2026-12-16 fixes (dry run unless --apply).
docs/reviews/     Design reviews and their implementation status.
tests/            pytest suite against an in-memory SQLite DB (278 tests).
Dockerfile, .dockerignore, docker-compose.yml  Containerizes the app
  itself (postgres was already containerized) - an `app` service
  (migrations then uvicorn) and a profile-gated `scheduler` service, so
  a plain `docker compose up` never runs the periodic refresh
  unattended. See "Running fully in Docker" below.
```

## Quickstart

```bash
docker compose up -d postgres              # Postgres on localhost:5455
python3 -m venv .venv
./.venv/Scripts/python.exe -m pip install -e ".[dev]"
cp .env.example .env                       # adjust DATABASE_URL if needed

./.venv/Scripts/python.exe -m alembic upgrade head
./.venv/Scripts/python.exe -m scripts.seed

# Real catalog data from a public, keyless API - no credentials needed:
./.venv/Scripts/python.exe -m scripts.run_connectors openrouter

# Independent, direct-from-provider real sources, each fetched directly
# (not via OpenRouter) and cross-checked against its resale pricing:
./.venv/Scripts/python.exe -m scripts.run_connectors openai_pricing anthropic_pricing google_pricing

# Independent third-party research data (UMIM D01 - parameter count,
# training compute, open-weights status, release date), not from any provider:
./.venv/Scripts/python.exe -m scripts.run_connectors epoch_ai

./.venv/Scripts/python.exe -m uvicorn app.main:app --reload --port 8008
# -> http://127.0.0.1:8008/docs       (REST API, OpenAPI docs)
# -> http://127.0.0.1:8008/dashboard  (internal dashboard - browse everything above)
```

Re-running `scripts.run_connectors` is safe and idempotent: unchanged
offerings/prices/measurements write nothing new, changed prices close the
old `price_point` row and open a new one (full history preserved), and any
offering that disappears from the listing is marked `deprecated` (not
deleted) - reappearing later reactivates it. See `tests/test_connectors.py`
for the behavior this guarantees. For measurements, a run also:

- sets `last_verified_at` on a value it found unchanged, so "still true
  today" and "last checked in March" look different;
- withdraws a benchmark score its source has stopped publishing: a new row
  with status `unknown`, the old value kept as history (OpenRouter dropped
  `coding_index` and `agentic_index` for every model);
- writes status `conflicting`, naming the other source and its value, when
  two sources disagree. Readers treat that as unknown until they agree. A
  source that hasn't repeated its value for 7 days no longer counts.

The OpenRouter run also reads every listing's endpoints, except `:batch`
listings (about 390 requests, 8 at a time; one to two minutes on
2026-12-21). Each endpoint is a `deployment` row with a
`route`, and its prices are `price_point` rows with a `deployment_id`; they
follow the same history rules. An endpoint that stops being listed gets
`retired_at` (kept, never deleted) and comes back if it is listed again. If
a listing's endpoints can't be read, the ones on file are kept as they are
(`endpoint_reads_failed` in the run summary). An offering whose endpoints
are all retired or listed with a status other than the normal one is
excluded ("no endpoint available"), not recommended on the listing's price.

### Running fully in Docker

No Python/venv setup needed - the API and dashboard run in a container too:

```bash
cp .env.example .env                       # adjust if needed; real secrets (OPENROUTER_API_KEY) go here, never in docker-compose.yml
docker compose up -d                       # postgres + app; app runs migrations, then serves on :8008
docker compose exec app python -m scripts.seed                                  # illustrative dev data, OR:
docker compose exec app python -m scripts.run_connectors openrouter epoch_ai    # real catalog data
```

The `Dockerfile`'s own CMD is `alembic upgrade head && uvicorn ... --port
${PORT:-8008}` - migrations run automatically on every start (idempotent,
schema-only, no data decisions), and the port is read from `$PORT` when a
host provides one (falls back to 8008 locally) - deliberately in the
Dockerfile itself, not only in docker-compose.yml, since a PaaS host
builds straight from the Dockerfile and never reads compose files (see
"Deploying to Railway" below). Seeding and the connectors stay manual/
explicit, same as the native workflow above. The periodic scheduler
(`app/scheduler.py`) is its own container, profile-gated so a plain
`docker compose up` never starts it unattended: `docker compose
--profile scheduler up -d scheduler`. The evaluation runner is never
containerized as a long-running service - it spends real money per call
and stays a one-off: `docker compose run --rm app python -m
scripts.run_eval ...`.

### Deploying to Railway

Railway builds a service straight from its `Dockerfile` - it does not read
`docker-compose.yml` (multiple compose services don't become multiple
Railway services automatically; set each one up as its own Railway
service pointed at the same repo if you want `scheduler` running there
too). Two things this repo's layout requires you to set explicitly:

- **Root Directory**: this repo's actual app lives in a `modellattice/`
  subfolder (the two `.docx` concept documents live alongside it at the
  real repo root) - set the service's Root Directory to `modellattice`
  in Railway's Settings -> Source, or Railway won't find a `Dockerfile`
  to build at all.
- **Add a Postgres database** (Railway's own Postgres plugin, or any
  reachable one) and set this service's `DATABASE_URL` variable to
  Railway's own reference, exactly as its "Connect" dialog gives it:
  `${{ Postgres.DATABASE_PRIVATE_URL }}`. That value comes back as a bare
  `postgresql://...` with no driver suffix - `app/config.py`'s
  `Settings.database_url` validator normalizes it (and the legacy
  `postgres://` scheme some hosts still use) to `postgresql+psycopg://`
  automatically, so the host's own reference variable can be used as-is,
  no manual rewriting needed. Nothing else needs setting - `$PORT` is
  supplied by Railway automatically and the Dockerfile already reads it.

  A deployment that builds successfully and then crashes a few seconds
  later, with a traceback ending in `connection to server at "127.0.0.1",
  port 5432 failed: Connection refused`, means this variable isn't set
  at all (that's the local-dev-only fallback in `Settings.database_url`,
  which doesn't exist inside the container) - check the service's
  Variables tab.

### Running a real evaluation

```bash
# Requires OPENROUTER_API_KEY in .env - the runner refuses to run without
# one rather than fabricate a quality score (see app/evals/model_client.py).
./.venv/Scripts/python.exe -m scripts.run_eval \
  --task-profile structured-extraction --provider-model-name "openai/gpt-6.1-terra"

./.venv/Scripts/python.exe -m scripts.run_eval \
  --task-profile code-edit --provider-model-name "anthropic/claude-fable-5.2"
```

Both task profiles are scored deterministically (no LLM judge, no
subjective "looks right" call): structured-extraction by JSON-schema
validity + field-level F1 against a gold answer, code-edit by actually
running the candidate's corrected file against a real pytest suite in an
isolated temp directory. Every call is weighed against a per-run budget
cap (`EVAL_MAX_RUN_BUDGET_USD`, default $2) and a rolling 7-day cap
(`EVAL_WEEKLY_BUDGET_USD`, default $250) computed from `eval_run.spent_usd`
- the run is refused outright if it could exceed either, before any model
is called. Deliberately never reuses `OPENAI_API_KEY` or any other key
that happens to be set in a shared environment; it looks only for
`OPENROUTER_API_KEY`, since OpenRouter is the one connector this MVP has.

`scripts.run_eval` only works against `OpenRouter`-hosted offerings. All
six task profiles are implemented:

| Profile | Scoring | Needs a judge? |
|---|---|---|
| `structured-extraction` | JSON schema + field-level F1 | No |
| `code-edit` | Real pytest subprocess execution | No |
| `tool-use-agent` | Deterministic check of the actual function call emitted (OpenAI-compatible `tools`) | No |
| `rag-qa` | Correctness + groundedness | Yes - a separate model, never the candidate |
| `summarization` | Coverage/faithfulness/concision rubric | Yes - a separate model, never the candidate |
| `translation-en-bn` | English to Bangla: meaning, natural Bangla, names/numbers/layout | Yes - only `qwen/qwen4-max` |

`rag-qa` and `summarization` require `--judge-provider-model-name` (or
`--judge-offering`): a second offering, in keeping with v0.2 Section 9
("judge models come from a different provider than the candidate where
possible"). `run_evaluation()` refuses with `JudgeRequiredError` if a
judge-scored profile is requested without one - it never lets a model
grade itself.

All five were run live against real free-tier OpenRouter models while
building this (not just the fixture-client tests): `tool-use-agent`
emitted exactly the expected function call and arguments; `rag-qa`'s
candidate answered all three questions correctly and the judge's
reasoning matched; `code-edit`/`structured-extraction` results are in
the PR history. Several free-tier `429`/`403` responses were hit along
the way - all correctly caught and recorded as evidence rather than
crashing or being misread as a model failure.

**A real limitation found live, not a bug**: one reasoning-enabled free
model returned an EMPTY summarization answer after 7-10 seconds of
latency - it spent its entire `max_tokens` budget on internal reasoning
before ever emitting visible text. The judge correctly still scored it
(no unsupported claims, trivially concise, but zero coverage) rather
than erroring. Worth knowing before trusting a low score from a
reasoning-capable model: raising `max_tokens` or disabling that model's
reasoning mode (where the provider supports it) is the fix, not yet
wired into `model_client.py`.

### Closing the real coverage gap: a budget-gated batch eval runner

The actual bottleneck in this platform's recommendation accuracy was
never the ranking math - it's that `scripts/run_eval.py` evaluates
exactly one offering at a time, by hand, so closing real coverage over
546 offerings x 5 task profiles (2,730 combinations, of which only ~8
ever carried genuine live-evaluation evidence) would mean hundreds of
manual invocations. `scripts/run_eval_batch.py` is a second, still-manual
command - it changes nothing about the standing rule that evals are a
deliberate action and never an automatic background one
(`app/config.py`) - that spends one approved budget across many
offerings in a single run:

```bash
./.venv/Scripts/python.exe -m scripts.run_eval_batch \
  --task-profile structured-extraction --max-total-budget-usd 0.20 --limit 5 [--dry-run]
```

All 5 task profiles are now supported (judge-scored `rag-qa`/
`summarization` included - see below); OpenRouter-evaluable offerings
only (matching what `app/evals/model_client.py` can call live today;
non-OpenRouter providers stay single-invocation via `scripts/run_eval.py`).
Selection (`app/evals/batch.py::select_targets`)
picks offerings with **zero** `task_quality_score` evidence for the exact
requested profile@version - breadth over depth, since one new data point
moves the near-zero coverage number further than a second data point on
an already-evaluated offering - ordered **cheapest known price first**
(via `app/services/cost.py`'s existing price-validity rules; unknown/
variable prices sort last, never guessed at). `run_batch()` reuses
`app/evals/runner.py::run_evaluation` exactly as-is per offering - no
duplicated eval logic, no bypassed budget check - and stops the whole
batch cleanly (reporting what already completed) the moment either
`--max-total-budget-usd` or the existing weekly cap would be exceeded.

Verified live against the real local catalog: `--dry-run` selected 10
real zero-coverage free-tier offerings at $0.00 projected cost; a real
run (`--max-total-budget-usd 0.20 --limit 5`) evaluated all 5 selected
offerings for real (`baidu/ernie-5.5-flash-preview:free`,
`liquid/lfm-3-1.7b:free`, `recursive/flint-v1.0:free`,
`particle-ai/particle-1:free`, `nvidia/nemotron-3.5-super-vl:free`),
genuinely moving `structured-extraction@1` coverage from **4 to 9
offerings** for **$0.00** spent (all free-tier); re-running the identical
command immediately after correctly selected the next 5 candidates, with
the just-evaluated ones excluded. Still just a few dozen of the ~2,455
OpenRouter combinations - a human deliberately choosing a larger
`--max-total-budget-usd` is how the rest gets closed, not anything this
change runs automatically.

**Judge-scored profiles (`rag-qa`/`summarization`)** work the same way,
with one required addition - `--judge-provider-model-name` (or
`--judge-offering`): ONE judge, explicitly chosen by you, reused for
every candidate in the batch. Picking a good judge is a quality
decision this project has never auto-decided anywhere (the single-run
`scripts/run_eval.py` has always required one too); batching doesn't
change that. A real, pre-existing gap was found and fixed while adding
this: `run_evaluation` only ever checked that *some* judge was supplied,
never that it differed from the candidate - nothing stopped a model from
judging itself. Fixed at the source (`app/evals/runner.py`, one check),
so both the single-run and batch paths are protected; `select_targets`
also excludes the judge's own offering from selection as defense in
depth, verified live: naming the current cheapest candidate as its own
judge correctly dropped it from the selected list. The `--dry-run`/
selection price preview is candidate-cost only - it does not add the
judge's own call cost, which depends on actual response length rather
than a fixed per-call estimate; said plainly in the CLI's own output.

**A real external constraint found live, not a code issue**: verifying
a full judge-scored *success* end-to-end was blocked by the OpenRouter
account configured in this environment having no purchased credits -
its free-tier daily quota was exhausted (`429:
free-models-per-day`) and every paid model returned `402: Insufficient
credits`. **Correction (2026-12-16):** this paragraph originally called
recording those failures as "score 0.0" correct. It was not: a call that
never reached the model is missing evidence, and averaging it in as a
zero broke the project's own rule that missing evidence is never a zero
score. 108 of the 307 published production scores turned out to be
exactly that. Fixed, and the affected scores corrected - see
"Publishing only as much certainty as the evidence supports" below. The
judge-exclusion logic itself was unaffected. The actual judge-grading mechanics
(prompt construction, score parsing, `same_provider_as_candidate`) are
unchanged, pre-existing code, already verified live in an earlier
session; what's new here (self-judging guard, batch judge-threading,
judge exclusion from selection) is covered by 9 new tests with a
controlled fixture judge, including a full simulated judge-scored batch
run.

### Publishing only as much certainty as the evidence supports

A review on 2026-12-16 ([docs/reviews/2026-12-16-quality-measurement-review.md](docs/reviews/2026-12-16-quality-measurement-review.md))
found that published quality scores looked far more certain than their
evidence. Checked against production, every finding held, and the one it
marked "not yet confirmed" turned out to be the largest: **108 of 307
published `task_quality_score` values were 0.0 scores built entirely from
failed provider calls** (HTTP 402 out of credits, 429 rate limits, 404 on
`:batch` slugs), rated S3. Phase 1 of the review (fixes 1-6) is now in place:

- **Failed calls are failures, not zeros** (`app/evals/runner.py`). A
  provider error, timeout or judge failure is recorded as an `EvalResult`
  with `score=None` and `infrastructure_failure`/`judge_failure` in `raw`,
  and left out of the sample. If nothing was scored, no measurement is
  published at all. A model that was reached and answered badly (invalid
  JSON, failing tests, wrong tool) still scores 0 - that is evidence.
- **Wilson intervals** (`app/evals/stats.py`). 3 of 3 now publishes
  [0.44, 1.0] instead of [1.0, 1.0]; 30 of 30 gives [0.89, 1.0]. Graded
  scores use the same formula on the mean, which is conservative for any
  [0, 1]-bounded score (variance can't exceed p(1-p)). The review
  suggested a bootstrap there; a bootstrap of three identical scores
  collapses to zero width, the exact failure being fixed. Each value now
  also carries `n`, `pass_rate`, `pass_ci` and `failed_calls`.
- **Maturity thresholds**: S3 needs 30 scored tasks, S2 at least 1. Every
  current 3-5 task run is therefore S2 until the task banks grow
  (review addition 7).
- **No cross-profile fallback** (`app/services/ranking.py::latest_measurement`):
  quality for a profile with no measurement is `not_evaluated`, never
  another profile's score. Unknown profiles are refused with 422 by
  `/v1/recommend` and `/v1/compare`, and with an error by the MCP tools
  (`app/task_profiles.py`).
- **Free variants** (`:free` slugs, and any offering with a known $0
  price such as OpenRouter's "Free Models Router") are left out of
  `/v1/recommend` - listed under `excluded` with the reason - unless
  `include_free_variants: true`. A variable or unknown price is never
  read as $0.
  Every recommendation carries `is_free_variant`.
- **Stale results**: `freshness.eval_stale` is true past 14 days, with a
  line in `why`. Weekly re-evaluation itself is NOT scheduled: evals spend
  real money and stay a deliberate action (see the scheduler note above).
  Whether to automate them is an open decision in the review.
- Quality now always says how much stands behind it: `quality.sample_size`
  and `quality.status` (`evaluated` / `not_evaluated`), and a `why` line
  for any score below S3.
- The batch runner no longer picks `:batch` slugs (they 404 on chat
  completions) or `:free` slugs, and a withdrawn score doesn't count as
  coverage.

**Correcting scores already published.** `scripts/recompute_eval_scores.py`
recomputes every platform-eval measurement from its own `EvalResult`
rows under the rules above. A measurement with no scored task is
withdrawn: status `not_evaluated`, `raw` null. Substitution edges
inferred from a changed score are removed and rebuilt from corrected data
(`--reinfer`). The value as originally published is kept under
`value.previous`. It's a dry run by default:

```
python -m scripts.recompute_eval_scores                    # report only
python -m scripts.recompute_eval_scores --apply --reinfer  # write
```

Locally it withdrew 24 of 39 scores and corrected 3 more that mixed in
failed calls. It skipped the 3 `seed.py` demo fixtures, which aren't
platform evals.

### Phase 2: private 50-task banks, repeats and priority sets

Phase 1 made scores honest. They still couldn't support a choice: every
score was S2 because the banks hold 3-5 tasks. Phase 2 (review additions
7 and 8) adds the machinery to reach S3, plus five new banks:

- **Private v2 banks** (`app/evals/banks.py`). This repository is public,
  and a model trained on the test set scores itself. So the ~50-task `@2`
  banks are authored outside git (`evals_private/`, ignored by both git and
  Docker) and uploaded into the `task_profile` table, which nothing in the
  API, MCP server or dashboard reads. Every score's evidence records the
  bank's content hash, so results trace to the exact bank without
  publishing it. The `@1` banks stay public as worked samples.
- **Upload with proof** (`scripts/upload_task_bank.py`, dry run unless
  `--apply`). It checks ids, required fields and minimum size. For
  code-edit it runs the real scorer to prove every buggy file fails its
  tests and every reference fix passes. The reference fix is never sent to
  a model.
- **Repeats with honest n.** `run_evaluation(..., repeats=3)` runs each
  task three times. A task scores the mean of its attempts and passes on a
  majority. The interval's `n` is still the number of tasks, never
  attempts. Repeats measure stability (`consistency`), not extra evidence.
- **Reasoning models.** The client records `finish_reason`. An empty
  completion cut off at the token limit is a `truncated` failure, not a
  wrong answer, and v2 banks allow 4,096 tokens.
- **Capability filters.** Batch selection skips offerings that can't
  produce text (OpenRouter `output_modalities`, now stored in
  `api_features`; this is how two music-generation models got text scores)
  and, for tool use, offerings without tool calling.
- **Priority sets** (`app/evals/priority.py`): offerings a consumer
  actually chooses between. `agent-os` mirrors Agent OS's own
  `model-selection.json`: GPT-6 Luna, Gemini 3.8 Flash and Claude Haiku 5.5
  (standard), GPT-6.1 Sol and Claude Sonnet 5.5 (advanced), and Claude
  Opus 5.5 (premium). A
  priority target is skipped only if it already holds a fresh S3 score on
  that profile and version.
- **No-tool tasks.** `score_tool_use` accepts `expected_tool=None`: the
  task passes only if no tool is called. Calling a tool anyway is the
  classic agent failure.
- **Difficulty tiers.** Each v2 bank is 25 standard and 25 hard tasks
  (`difficulty` on each task), and every score reports
  `value.by_difficulty` with the per-tier pass rate and interval. A first
  draft of the banks was too easy: the cheapest GPT-6 scored 94-100% on all
  five, so they couldn't separate it from the pricier models. Hard tasks
  need arithmetic or date calculations (extraction), a conversion or world
  knowledge to fill an argument (tool use), subtle or multiple bugs (code),
  two-fact reasoning and corrections (RAG), and tight limits with late
  corrections or two opposing sides (summarization).

```
python -m scripts.upload_task_bank evals_private/code_edit_v2.json --apply
python -m scripts.run_eval_batch --priority agent-os --all-profiles --version 2 --repeats 3 \
    --judge-provider-model-name qwen/qwen4-max --max-run-budget-usd 10 --max-total-budget-usd 20 [--dry-run]
```

**The judge must come from a different developer than the candidate.**
`run_evaluation` refuses a same-developer judge, and batch selection skips
such candidates with the reason shown. Each judged result records
`same_developer_as_candidate`. That replaces `same_provider_as_candidate`,
which compared the host (OpenRouter on both sides) and so was true for every
pair. The default judge is `qwen/qwen4-max` (Alibaba), a developer none of
Agent OS's candidates come from. That also keeps it apart from Claude, which
drafted the banks. Agent OS must
request `…@2` profiles explicitly; `@1` scores remain as history.

### English-to-Bangla translation

`translation-en-bn` is the first profile for one language, and the first whose
judge was checked against a person. `qwen/qwen4-max` agreed with one Bangla
reader on 38 of 40 translations and caught all 30 planted mistakes
(`../research-engine/DESIGN.md`, section 11). That proof covers one judge with
one set of instructions, so `run_evaluation` refuses any other judge, and a
test fails if the instructions change. Treat the judge as provisional: only
one person has checked it.

The judge thinks before it answers, so this profile gives it 12,000 tokens and
10 minutes a call (`app/evals/banks.py`). Other profiles keep the defaults.

The private `@2` bank has 30 tasks, the minimum for S3. One task that never
gets a score makes the result S2. Upload it with a lower minimum, then choose
the `translation` model list on the admin page:

```
python -m scripts.upload_task_bank evals_private/translation-pilot/translation_en_bn_v2.json --min-tasks 30 [--apply]
python -m scripts.run_eval_batch --priority translation --task-profile translation-en-bn --version 2 \
    --judge-provider-model-name qwen/qwen4-max --max-run-budget-usd 1 --max-total-budget-usd 3 [--dry-run]
```

`--all-profiles` and the default job leave this profile out.

### Running evaluations from the admin page

`/admin/evals` starts, watches, cancels and schedules evaluation jobs. It
exists only when `ADMIN_PASSWORD` is set; otherwise every `/admin` route
returns 404.

- **The page never runs an evaluation.** "Queue job" writes an `eval_job`
  row. The scheduler service picks it up within a minute and runs it,
  through the same `run_eval_job` the CLI uses, writing scores straight
  into the database the API serves. A redeploy of the web service can't
  kill a run.
- **What it shows:** remaining OpenRouter credit, spend this week against
  the cap, which bank versions are loaded (content hash and task count,
  never content), a coverage matrix for the priority set (score, interval,
  maturity, age, stale), job history with live progress and results, and
  the schedule.
- **Queueing takes two steps.** "Queue job…" shows a confirmation panel at
  the top of the page: exactly what will run, the cap and the remaining
  credit. Nothing is queued until you click "Confirm and queue". A cap above
  the remaining credit is refused right there. The form keeps your values
  after any refusal. The default cap is $20.
- **Preview** shows which models would run, which are skipped and why,
  and an estimated cost, spending $0. The estimate leaves out reasoning
  tokens; the caps are what's enforced.
- **Guardrails:**
  - credit is checked before every job, and a job is refused if credit is
    below its total cap;
  - per-run and per-job caps, plus the weekly cap inside the runner;
  - one job at a time;
  - Cancel stops after the current attempt, keeping completed runs and
    publishing no partial score;
  - a job a redeploy interrupted is marked `interrupted` and can be
    re-run, which skips targets that already have a fresh S3 score;
  - spending is saved after every call, so a job that crashes or is
    interrupted still counts against the weekly cap and shows what it
    spent. Only the cost of the call in progress can be lost;
  - the schedule is off until an admin turns it on, and never stacks a
    run on top of an active job.
- **Login:** one shared password, an HMAC-signed `HttpOnly`,
  `SameSite=Strict` cookie (12 hours), and CSRF tokens on every form.
  There are no individual accounts; jobs record the requesting IP.
- **The scheduler service needs the OpenRouter key too.** On Railway, add
  it to `modellattice-scheduler` as a reference to the web service's
  variable.
- **Banks are still uploaded from the command line**
  (`scripts/upload_task_bank.py`), so private task content never passes
  through a web form.

### Keeping the MCP server honest about what it can do

`mcp_server/server.py`'s own module docstring states the design goal:
"Tools call the same service layer as the REST API directly ... so
behavior never drifts between the two surfaces." That had quietly
stopped being true: `recommend_model` and `compare_models` had no
`dimensions`/`mode` parameters at all, so the `capability_weighted`
policy and dimension-ranked `/v1/compare` (both shipped earlier in this
project) were simply unreachable from the MCP surface - an agent calling
`recommend_model(policy="capability_weighted")` would just hit
`build_recommendation`'s missing-dimensions error with no way to supply
any. Fixed by adding the same `dimensions`/`mode` parameters REST
already has (a list of `{"attribute_key", "weight"}`), wired into the
exact same `rank_offerings`/`build_recommendation` functions - no new
ranking logic, no risk of the two surfaces disagreeing. Every offering-
bearing tool (`find_models`, `recommend_model`, `compare_models`,
`get_connection_info`) now also carries the same `connection` field as
the REST API. 6 new tests (`tests/test_mcp_server.py`, the project's
first MCP-level tests) exercise the tools directly against an isolated
DB, verified against the real local catalog alongside the rest of the
suite.

### Connecting to a recommended model (connection info, never a proxy)

`GET /v1/offerings`, `GET /v1/recommend`, and the MCP `find_models`/
`recommend_model`/`get_connection_info` tools now carry a `connection`
field: `{api_base_url, model_id, auth_scheme, docs_url}` - exactly what
an agent needs to call that offering's provider **directly**, using its
**own** API key. This was a deliberate scope decision (see
`app/connection_registry.py`'s docstring): ModelLattice never proxies or
executes the real model call itself, never holds or asks for the
caller's key, and never meters/bills third-party usage - that would be
a fundamentally different product (a production LLM gateway like
OpenRouter/Portkey/Helicone), and this project has no tenant/billing
infrastructure to support it safely. `connection` is `null` for any
offering whose provider has no entry in the small, hand-maintained
`CONNECTION_INFO` map (currently OpenRouter, OpenAI, Anthropic, Google)
- never a guessed URL - and for `:batch` listings, which accept batch
jobs only and answer ordinary chat requests with a 404 (they are also
never recommended).

When a request sets `constraints.data_residency`, `connection` is the
provider's **regional** address, or `null` if none is on file. For Google
that is Vertex AI, the service the region evidence is about, with one URL
per matching region in `region_base_urls` (put your own Google Cloud
project in place of `YOUR_PROJECT_ID`). The general Gemini API address has
no region in it. Two limits, both stated in `why`: a region listing shows
where a model can run, not a contractual guarantee, and the price on file
is the Gemini API's. The no-training statement on file is also the Gemini
API's, so asking for `no_training_on_inputs` and `data_residency` together
excludes Google.

The same facts are also written into
`Provider.urls` (a column that already existed and was unused
everywhere else in this codebase) by `seed_provider_urls()`, called
every connector run alongside the existing `ensure_attribute_definitions()`
- so they're inspectable in the database like everything else, not
hidden in code. The dashboard's offering detail page shows the same
block under "Connect to this model." `GET /v1/compare`'s legacy
(no-`dimension`) response deliberately does NOT get this field, to
protect its existing byte-identical-response guarantee.

Verified live against the real local catalog: a real OpenAI offering's
`/v1/offerings` and `/v1/recommend` entries both carry
`https://api.openai.com/v1` + its real `provider_model_name`; an
offering from a provider not in the map correctly returns
`connection: null`.

### Keeping the catalog fresh automatically

```bash
./.venv/Scripts/python.exe -m scripts.scheduler_daemon
```

Runs until stopped (Ctrl+C): refreshes every registered connector, then
re-derives relationships, every `CONNECTOR_REFRESH_INTERVAL_HOURS`
(default 6; set in `.env`). Runs once immediately on start by default
(`SCHEDULER_RUN_IMMEDIATELY_ON_START=false` to disable that). One
connector failing - a network error, a provider outage, a page that
changed shape - is logged and skipped; it never stops the others or
crashes the process. Verified live: a real run against the current
OpenRouter catalog picked up a genuine price change since the last
manual run and logged it correctly (see git history).

This is a separate, long-running process from the web app (`app.main`)
on purpose - so scaling API workers never risks the same refresh job
firing twice at once. For production, run it as its own systemd unit,
Windows Task Scheduler entry, or container; not built here, since this
MVP runs everything from one dev machine.

**Evaluations are different**: they spend real money, so the scheduler
never starts one on its own initiative. It runs only jobs a person queued
on `/admin/evals`, and the scheduled job once an admin has turned the
schedule on there. See "Running evaluations from the admin page" below.

### Checking for regressions

```bash
curl "http://127.0.0.1:8008/v1/offerings/<id>/regression?task_profile=structured-extraction@1&window_minutes=60"
```

Compares the most recent window of real evidence (eval history and/or
UMFR feedback, `source=eval|feedback|both`) against the window
immediately before it, on two independent axes: mean latency (D08) and
error rate (D09 - an operational failure, never a low quality score).
With fewer than 3 real samples in either window it reports
`insufficient_data: true` rather than asserting a regression or its
absence. Verified against the real nemotron-3.5-lightning:free eval
history from this session's live runs (see git history) - a genuine,
correctly-computed result once the comparison window was positioned
over the actual data.

### Deriving relationships

```bash
./.venv/Scripts/python.exe -m scripts.derive_relationships
```

Run this after the connector (new offerings may complete a tier family or
a version chain) or after an eval run (new quality measurements may
reveal a close-score pair). Against the real catalog this currently
writes real tier edges (e.g. GPT-5 <-> GPT-5 Mini <-> GPT-5 Nano, GPT-5
<-> GPT-5 Pro, Claude Haiku <-> Sonnet <-> Opus per version) at
confidence 0.6, real version-lineage edges (e.g. Claude Opus's full
4.1->4.5->4.6->4.7->4.8->5->5.5 chain) at confidence 0.65 - both naming
heuristics, not provider confirmations - plus substitution edges wherever
two offerings have real measured scores within 0.10 of each other on the
same task profile **and both scores are S3** (30+ scored tasks), at a
confidence that scales with how close the scores are. Two models that
each passed 3 of 3 tasks (Wilson intervals [0.44, 1.0]) are not evidence
of interchangeability, so no edge is written for them; edges written
earlier that current evidence no longer supports are retired on every
run. With today's 3-5 task banks that means no evidence-derived
substitution edges until the banks grow (review addition 7). Edges are
per task profile - keying them on the offering pair alone made every
run since 2026-11-26 fail with `MultipleResultsFound`, swallowed by the
scheduler, until fixed on 2026-12-16. `GET /v1/alternatives/{id}`
(and the MCP `get_alternatives` tool) surface these from either side of
the edge correctly - the direction and wording differ (forward vs
reverse), never assumed symmetric.

### D11 governance evidence (training-data policy)

```bash
./.venv/Scripts/python.exe -m scripts.run_connectors openai_governance anthropic_governance
```

Two new connectors, each a plain-HTTP fetch of one official page, never
a new Model or Offering - they only attach evidence to already-known
provider-direct Offerings (created by `openai_pricing.py`/
`anthropic_pricing.py`), exactly like `google_pricing.py`'s existing D11
column:

- `app/connectors/openai_governance.py` fetches
  `https://openai.com/enterprise-privacy/` and looks for the literal
  sentence "By default, we do not use your business data for training
  our models." - a single, uninterrupted string in the raw HTML.
- `app/connectors/anthropic_governance.py` fetches
  `https://privacy.claude.com/en/articles/7996868-is-my-data-used-for-model-training`
  and looks for "By default, we will not use your inputs or outputs
  from our commercial products (e.g. Claude for Work, Anthropic API,
  Claude Gov, etc.) to train our models." - confirmed live that this
  sentence is split in the raw HTML by an `<i>(e.g. ...)</i>` tag around
  the parenthetical, so the connector strips HTML tags to whitespace
  first and searches the cleaned text, rather than guessing at a regex
  gap (the same lesson `anthropic_pricing.py` already learned for its
  pricing table).

Both statements are blanket, company-wide claims, not per-model - unlike
Google's page, OpenAI and Anthropic don't publish a per-model training
policy - so a found statement is applied identically to every
provider-direct Offering already in the catalog. If the expected
sentence isn't found (a wording change, a page restructure), nothing is
written and the run is reported as failed (`ok: false` with the reason), so
the scheduler's log says the statement is gone; absence is never read as
the opposite claim. A reader whose offerings aren't on file yet fails the
same way. Verified against
the real live pages (not just the test fixtures) in this session: both
currently resolve to `no_training_on_inputs = True`. Run against the
real local catalog: 16 OpenAI-direct and 15 Anthropic-direct offerings
got the `no_training_on_inputs_attr` Measurement (type `official_doc`)
and the matching `offering.api_features["no_training_on_inputs"]` flag
- confirmed on `GET /dashboard/offerings/<id>` for a real OpenAI
offering, and confirmed `POST /v1/recommend`'s
`constraints.no_training_on_inputs` hard constraint sees it. Re-running
either connector is idempotent: an unchanged statement writes no new
Measurement history row.

### D12 deployment evidence (region availability)

```bash
./.venv/Scripts/python.exe -m scripts.run_connectors google_deployment
```

Fetches Google Cloud's Vertex AI region-availability docs and writes
real `Deployment` rows (`region`, a coarse `data_residency` bucket,
`source_evidence_id`) for already-known Google-direct offerings - see
`app/connectors/google_deployment.py`'s docstring for the exact table
structure and the honest, deliberately narrow region-to-residency
mapping. Run against the real local catalog: 19 of 20 Google-direct
offerings matched, 108 `Deployment` rows written. This is the first
real data `app/services/recommender.py`'s `constraints.data_residency`
hard constraint has ever had to filter by - confirmed live:
`POST /v1/recommend` with `"data_residency": ["EU"]` now actually
narrows the candidate set instead of rejecting every offering for lack
of any deployment information on file. Re-running is idempotent (no
duplicate rows; `source_evidence_id` moves to the latest confirming
run).

London (`europe-west2`) and Zurich (`europe-west6`) are named `europe-*`
but are not in the EU, so they get a region and no residency bucket. Rows
written before this rule are corrected by the next run of the connector.

Run the MCP server (stdio) instead of/alongside the REST API:

```bash
./.venv/Scripts/python.exe -m mcp_server.server
```

Run tests (no Postgres/Docker required - uses in-memory SQLite):

```bash
./.venv/Scripts/python.exe -m pytest
```

## Try it

```bash
curl -s -X POST http://127.0.0.1:8008/v1/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "task_profile": "structured-extraction@1",
    "policy": "balanced",
    "constraints": {
      "max_cost_per_1k_tasks_usd": 4.00,
      "data_residency": ["EU"],
      "no_training_on_inputs": true,
      "requires": ["json_schema_output"]
    }
  }'
```

This is the exact example from the concept document (Section 8.2). Against
the seed data it excludes the three ineligible offerings with specific
reasons (cost, residency, missing feature) and returns the one eligible
offering, ranked, with cost, quality and evidence links.

### Choosing a model: the selection contract

`POST /v1/select` (MCP: `select_models`) is the contract agents should use.
It is specified in `docs/specs/agent-selection-contract-v1.md`. Describe the
job instead of naming one evaluation:

```bash
curl -s -X POST http://127.0.0.1:8008/v1/select \
  -H "Content-Type: application/json" \
  -d '{
    "task": "Extract fields from scanned invoices",
    "requirements": {"input_modalities": ["text", "image", "file"],
                     "capabilities": ["information_extraction", "structured_output"]},
    "constraints": {"max_cost_per_task_usd": 0.05, "min_context_tokens": 32000},
    "workload": {"avg_input_tokens": 6000, "avg_output_tokens": 400},
    "preferences": {"quality": 2, "cost": 1}
  }'
```

The answer has ranked model and provider pairs. Each comes with the evidence
for every requested capability (origin, source, dates, freshness), a cost
per task, its trade-off against the top choice, and a connection. Measured
scores are ranked on the lower end of their interval. `GET /v1/capabilities`
(MCP: `list_capabilities`) lists what can be asked for. It holds only
capabilities with evidence behind them.

Knowledge domains go in `requirements.domains`: `mathematics`, `science`
(physics, chemistry and biology as one score), `engineering`, `medicine`,
`law`, `finance`, `economics` and `business_operations`. Each ranks on one
published score of the model, at the best setting its source tested:
Epoch AI's own runs of OTIS Mock AIME and GPQA Diamond
(`app/connectors/epoch_benchmarks.py`), and Artificial Analysis's domain
indexes from OpenRouter's catalog. A high score in a field is not evidence
that a model is fit to make decisions in it.

### What a recommendation promises

Limits you can set in `constraints`: `max_cost_per_1k_tasks_usd`,
`max_p95_latency_ms`, `min_context_tokens`, `input_modalities` (`text`,
`image`, `audio`, `video`, or `file` for documents such as PDF),
`output_modalities`, `data_residency`, `no_training_on_inputs`, `requires`
(`tool_calling`, `json_schema_output`), `excluded_providers`, and per
endpoint `min_uptime_percent` (over the last day) and
`min_quantization_bits` (`4`, `6`, `8`, `16` or `32`).

- **Nothing is ignored.** An unknown field, feature, modality or policy is
  a 422 that names it. The MCP tools refuse unknown arguments the same way.
- **A known failure excludes**, with the reason under `excluded`.
- **A limit that couldn't be checked is named**, in that recommendation's
  `unverified_constraints` and first in `why`. Such candidates rank below
  those whose limits were all checked. Residency, no-training and
  `requires` are stricter: without confirmation the offering is excluded.
- **Costs use your task size.** Pass `"workload": {"avg_input_tokens":
  100000, "avg_output_tokens": 500}`; the default is 500/300. The response
  repeats what was used in `cost_assumptions`. An offering whose context
  window can't hold one request of the task is excluded.
- **Every published charge is counted.** The workload can also give
  `avg_reasoning_tokens`, `cached_input_share`, `avg_audio_input_tokens`,
  `avg_audio_output_tokens`, `requests_per_task` and
  `web_searches_per_task`. OpenRouter's prices for cache reads and writes,
  reasoning, audio, per request and per web search are stored, and so are
  its long-context tiers (`price_point.min_prompt_tokens`: the price for a
  request whose prompt is over that size). Each answer has a `cost_breakdown`
  and says which tier applied. A charge the task needs with no price on
  file makes the cost unknown, never smaller. Image, video and file inputs
  aren't costed (their size in tokens isn't published per model), so a
  cost ceiling for such a task is reported unverified.
- **Quality belongs to the model; price and limits to the offering.** A
  third-party score (Artificial Analysis indexes) is stored once on the
  model and applies to every offering of it. A ModelLattice evaluation is
  stored on the offering it ran through; an offering not evaluated itself
  is ranked on the same model's best evaluation through another offering.
  `quality.scope` says which (`this_offering`, `same_model`, or `model`),
  `quality.same_model_evaluation` names the offering it was measured on,
  and `why` says that a host can serve a model differently (e.g.
  quantized).
- **One listing, several companies.** An OpenRouter listing is often served
  by several companies (endpoints), each with its own price, context
  window, quantization and features. The connector reads them
  (`/api/v1/models/{id}/endpoints`, keyless) and each one is checked on its
  own: a request that needs tool calling is costed on the cheapest endpoint
  that has it, not the listing's headline price. `endpoints` lists the ones
  that qualify, and `connection.request_options` is the request body that
  keeps the call on them (`provider.order`, `allow_fallbacks: false`).
- **Each capability score carries `status` and `last_verified_at`.**
- **Every fact names its source:** `source` on quality and capability
  scores, `pricing_source` on cost, each with an `id` for
  `GET /v1/evidence/{id}`.

To follow a fact back: `GET /v1/models/{id}` (scores about the model, its
evaluations and where each was measured, its offerings),
`GET /v1/offerings/{id}` (prices, facts, endpoints with their prices) and
`GET /v1/evidence/{id}`. MCP: `get_model`, `get_offering`, `get_evidence`.

### Connection health

- **Uptime** is OpenRouter's published share of successful requests per
  endpoint over the last day, read on every connector run
  (`endpoints[].uptime_1d_percent`, `uptime_checked_at`). Only the day's
  figure is kept: the 5- and 30-minute ones would be hours old whenever they
  were read.
- **Latency** (`p95_latency_ms`, with `latency_source`) is the p95 of
  ModelLattice's own evaluation calls that got a response over the last 30
  days, per task profile and over all calls, with at least 20 calls
  (`app/monitoring/latency.py`, run after each scheduled refresh). Fewer is
  unknown, and a figure whose calls have aged out is withdrawn. Before this,
  nothing measured latency, so every latency limit came back unchecked.
  Calls use the host's default routing. Latency reported through
  `/v1/feedback` isn't used: its `consent` field has no defined meaning yet.
- **Quantization** limits use bits (`8` accepts fp8, int8 and 16-bit). A
  quantization name ModelLattice doesn't know counts as unpublished.

Other endpoints: `GET /v1/models`, `GET /v1/offerings`, `GET /v1/compare`,
`GET /v1/alternatives/{offering_id}`, `POST /v1/estimate-cost`,
`POST /v1/feedback`.

- **Alternatives** give each target's cost and `quality_by_task`: every
  task it has a quality score for, with `scope` (`this_offering`, or
  `same_model` when the score was measured through another offering of
  the same model). Pass `?task_profile=` to also get `quality_score` for
  that one task. Quality is measured per task, so without one
  `quality_score` is null. The MCP `get_alternatives` tool takes the same
  `task_profile`.
- **Feedback** needs an `X-API-Key` header holding one of the keys in
  `API_WRITE_KEYS`. The server has no default key: until one is set, writes
  get 503. The example key in `.env.example` is accepted only with
  `ENVIRONMENT=development`.
- **Policies.** `cost_first` and `quality_first` put every candidate with
  both cost and quality first. The rest follow, in the same policy's order
  (cheapest, or best quality, first), with missing values last.

## Design decisions carried over from the concept doc

- **Unknown is not unsupported.** Every `Measurement` has a `status`
  (`supported|unsupported|unknown|not_evaluated|not_applicable|conflicting`).
  A candidate with no quality measurement on file is still recommended,
  never silently scored zero (see `test_unknown_quality_does_not_exclude_candidate`).
- **Hard constraints are never rescued by a high score.** `_check_hard_constraints`
  runs before any ranking; see `recommender.py`.
- **Forward/reverse relationship profiles are independent columns** on
  `Relationship` - substitution A->B is never assumed to hold B->A.
- **PostgreSQL only, for now** (Decision C10). `app/db.py` tolerates SQLite
  for the test suite, but production config must use `postgresql+psycopg`.
- **Metadata-only feedback by default** (Decision C9). `FeedbackIn` has no
  field for raw prompts/responses.
- **Every recommendation is logged** (`RecommendationLog`), including from
  the MCP server, so bias toward any one customer or provider is auditable.

## What's deliberately NOT here yet

Per the MVP scope in the concept doc (Section 5.2): no survey engine, no
blind pairwise comparisons, no multi-hop path traversal, no hysteresis/
switching-cost modelling, no cross-tenant aggregation, and no auth beyond a single shared API key
(plus one shared admin password for `/admin/evals` - no individual
accounts). These are the
weeks 9-12 and post-MVP items in Section 12 of the concept document.

**UMIM D12 (Deployment & Accessibility) now has real rows for Google's
direct offerings, via the `Deployment` table that already existed for
this.** `app/models/catalog.py`'s `Deployment` table
(`offering_id`/`region`/`data_residency`/`quantization`/`endpoint_class`)
predates this work and `app/services/recommender.py`'s
`constraints.data_residency` hard constraint already read it - it just
always rejected every candidate ("no deployment residency information
on file") because the table had zero real rows anywhere in the catalog.
`app/connectors/google_deployment.py` fixes that for Google: it fetches
Google Cloud's Vertex AI region-availability docs
(`cloud.google.com/vertex-ai/generative-ai/docs/learn/locations`), a
real, static, per-model, per-region HTML table (confirmed live: a
`<h3>region group</h3><table>` per geography, one `<tr>` per model, one
`<td class="compare-yes">` per supported region - genuine variance
confirmed, not a parsing artifact: brand-new preview models show zero
supported regions, established ones show several). It added a
`source_evidence_id` column to `Deployment` first (it had no evidence
link at all, unlike `PricePoint`) via a small migration, then matched by
raw slug against already-known Google-direct offerings exactly like
`google_pricing.py` - never inventing a Model or Offering. `region` is
the real GCP code; `data_residency` is a small, deliberately narrow,
documented prefix map (`us-* -> "US"`, `europe-*`/`"eu" -> "EU"`,
`asia-*`/`australia-* -> "APAC"`) - anything else (Middle East, Canada,
Brazil, "global") still gets its real region recorded but no residency
bucket, rather than guessing one. Verified against the real local
catalog: 19 of 20 Google-direct offerings matched, 108 real `Deployment`
rows written, and `POST /v1/recommend`'s `data_residency` constraint now
genuinely filters by them instead of rejecting everything.

**Still open for D12**: OpenAI and Anthropic aren't covered.
Anthropic's own "supported regions" page looked promising on a first
pass (200, text present) but turned out on closer inspection to be a
JS-rendered app shell - the raw HTML is just an i18n string dump with no
real content, not usable as-is (a correction to what an earlier pass of
this README claimed). Microsoft's Azure AI Foundry models page is real
static HTML but is a category index linking to per-model-family
sub-pages (e.g. `models-sold-directly-by-azure#gpt-4o-and-gpt-4-turbo`)
- a real candidate, not yet verified in depth. Multi-cloud/marketplace
resale (is this model also available via AWS Bedrock, Azure, GCP Vertex)
is a materially different and larger question than Google's own region
footprint, and is not attempted here.

**UMIM D11 (Security & Governance, training-data policy) now covers
every direct offering from all three hosts with their own pricing
connector.** `app/connectors/google_pricing.py` already carried it for
Google's 20 matched offerings (from its pricing table's "Used to
improve our products" column). This session added
`app/connectors/openai_governance.py` (OpenAI's Enterprise Privacy
page, 16 offerings) and `app/connectors/anthropic_governance.py`
(Anthropic's "Is my data used for model training?" support article, 15
offerings) - see "D11 governance evidence" below. Still missing for any
offering that only exists as an OpenRouter resale (no matching
provider-direct connector), and for any provider without a pricing
connector at all.

**Speed as a capability attribute**: confirmed there is no such field
anywhere in OpenRouter's catalog JSON (checked both top-level keys and
`top_provider`). Artificial Analysis's own provider leaderboard
(artificialanalysis.ai/leaderboards/providers) does have real per-
(provider, model)-endpoint speed data (time-per-task, first-token
latency) at exactly the granularity this catalog needs - but unlike the
pricing pages above, the data loads client-side in a Next.js app rather
than being present in the server-rendered HTML, so scraping it needs
either their internal data endpoint or a headless-browser fetch per
connector run - a meaningfully bigger lift than the four connectors
here. Documented as a real, scoped follow-up, not built.

**Version lineage** (Model.lineage_parent_id / UMRG LINEAGE edges) is
real but necessarily partial: only developers whose model names end in
a bare numeric version get a chain at all (see app/relationships/infer.py
above) - no lineage is inferred for Google's Gemini line (ids almost
always carry a tier word like "Flash"/"Pro" instead of a bare version)
or for codenamed OpenAI/GPT releases from 5.6 onward.

No live evaluation has actually been run in this environment - no
OPENROUTER_API_KEY is configured here, and the runner is built to refuse
rather than guess. The task banks, scorers and aggregation are verified
by `tests/test_scorers.py` and `tests/test_eval_runner.py` using a
fixture model client, not a real provider call.
