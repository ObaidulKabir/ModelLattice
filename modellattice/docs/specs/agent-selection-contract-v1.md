# Agent selection contract, version 1

How an agent describes a job and gets back a model and provider it can use,
with the evidence, cost, trade-offs and connection for each choice.

- **REST:** `POST /v1/select`, and `GET /v1/capabilities` for the capability list
- **MCP:** `select_models` and `list_capabilities`
- **Lookups:** `GET /v1/models/{id}`, `GET /v1/offerings/{id}` and
  `GET /v1/evidence/{id}` (MCP `get_model`, `get_offering`, `get_evidence`), to
  follow any fact back to its source
- **Code:** `app/schemas/select.py` (contract), `app/capabilities.py` (capability list),
  `app/services/selector.py` (engine), `tests/test_select.py`

`/v1/recommend` keeps working unchanged. New integrations should use this contract.

## Principles

1. **Nothing is ignored.** A field, capability, domain, modality or region the
   contract doesn't know is refused with a 422 that names it and says what is
   allowed. MCP tools refuse unknown arguments the same way.
2. **Unknown is never "met".** A limit with no evidence to check it is listed
   on the candidate in `unverified_constraints`. That candidate ranks below
   those whose limits were all checked.
3. **Every piece of evidence says where it came from:** its origin, source,
   when it was observed, when it was last confirmed, and whether it is still
   current.
4. **No universal best.** Candidates are ranked for the stated job and
   weights, and the trade-off (Pareto) front is returned with them.
5. **The capability list only holds what can be evidenced.** Asking for a
   capability must never just return "unknown" for every model.
6. **Quality belongs to the model; price, limits and availability to the
   offering.** The agent chooses a model and a way to reach it, and each
   piece of evidence says which of the two it describes (`scope`).

## Request

| Field | Meaning |
|---|---|
| `contract_version` | `"1"`, the default. Any other value is refused. |
| `task` | Free text, up to 500 characters. Recorded with the selection, never interpreted. |
| `requirements.input_modalities` | Every type you will send: `text`, `image`, `audio`, `video`, `file` (documents such as PDF). |
| `requirements.output_modalities` | Every type the model must produce: `text`, `image`, `audio`, `video`. |
| `requirements.capabilities` | Ids from the capability list below. |
| `requirements.domains` | Knowledge domains from the capability list. Each is graded like a capability: candidates are ranked on its score, and one without a score is kept and shown as not evaluated. |
| `constraints.max_cost_per_task_usd` | Highest acceptable cost of one task of the stated size. |
| `constraints.max_p95_latency_ms` | Highest acceptable p95 latency, as ModelLattice measured it on its own evaluation calls. |
| `constraints.min_context_tokens` | Smallest acceptable context window. |
| `constraints.data_residency` | `EU`, `US` and/or `APAC`. |
| `constraints.no_training_on_inputs` | The provider must confirm it doesn't train on your inputs. |
| `constraints.excluded_providers` | Providers to leave out. |
| `constraints.min_uptime_percent` | Per endpoint: the lowest acceptable share of requests that succeeded over the last day, as the host last published it. |
| `constraints.min_quantization_bits` | Per endpoint: `4`, `6`, `8`, `16` or `32`. `8` accepts fp8, int8 and 16-bit; `16` accepts fp16, bf16 and fp32. |
| `constraints.require_capability_evidence` | Exclude candidates with no evidence for a requested graded capability. Off by default. |
| `workload.avg_input_tokens`, `avg_output_tokens` | Size of a typical task (default 500 and 300). Used for every cost. |
| `workload.avg_reasoning_tokens` | Hidden reasoning tokens per task (default 0), at the reasoning price, or the output price when none is published. |
| `workload.cached_input_share` | Share of input read from the provider's prompt cache, 0 to 1 (default 0), at the cache-read price, or the input price when none is published. |
| `workload.avg_audio_input_tokens`, `avg_audio_output_tokens` | Audio per task in the model's audio tokens (default 0). With no audio price on file the cost is unknown. |
| `workload.requests_per_task` | Model calls per task (default 1). A per-request fee applies to each; the task's tokens are spread over them, and the context window must hold one request. |
| `workload.web_searches_per_task` | Web searches per task (default 0). With no search price on file the cost is unknown. |
| `preferences.quality`, `cost`, `latency` | Relative weights of the objectives (default 1, 1, 0). At least one must be above 0. |
| `include_free_variants` | Include $0 listings, which are usually rate-limited. Off by default. |
| `limit` | How many candidates to return, 1 to 50 (default 10). |

## Capability list, version 2

Each capability is a separate label. A request can combine several, and each
is checked or scored on its own evidence.

- **Required:** a yes/no fact. A candidate without it is excluded.
- **Graded:** a score. Candidates are ranked on it. One without evidence is
  kept, shown as not evaluated, and ranked lower.

| Id | Kind | Evidence | Origin |
|---|---|---|---|
| `tool_calling` | required | The provider lists function calling. Says nothing about how well. | provider declared |
| `structured_output` | required | The provider lists JSON-schema-constrained output. | provider declared |
| `information_extraction` | graded | ModelLattice evaluation `structured-extraction` | measured by ModelLattice |
| `code_editing` | graded | ModelLattice evaluation `code-edit`: the returned file is run against tests | measured by ModelLattice |
| `tool_selection` | graded | ModelLattice evaluation `tool-use-agent`: the first tool call only, not multi-step work | measured by ModelLattice |
| `grounded_question_answering` | graded | ModelLattice evaluation `rag-qa`: a judge rates correctness and grounding | measured by ModelLattice |
| `summarization` | graded | ModelLattice evaluation `summarization` | measured by ModelLattice |
| `translation_en_bn` | graded | ModelLattice evaluation `translation-en-bn`: a judge checked against a person | measured by ModelLattice |
| `general_reasoning` | graded | Artificial Analysis Intelligence Index, as listed by OpenRouter | measured by a third party |

Not listed, on purpose:

- **Coding and agentic indexes:** their source stopped publishing them.
- **Computer science, the humanities and the social sciences:** no published
  source scores them yet. `code_editing` covers one part of computer science.
- **Vision, audio and so on:** what a model accepts or produces is a modality,
  not a capability.

### Knowledge domains

Asked for in `requirements.domains`. Each is a graded score of the model,
published by a third party, and is the model's best result across the
settings its source tested: at its default setting it may score lower. A
high score in a field is not evidence that a model is fit to make
decisions in it.

| Id | Evidence | Scale |
|---|---|---|
| `mathematics` | OTIS Mock AIME 2024-2025, run by Epoch AI: competition problems with exact answers. Many strong models solve nearly all of it, so it separates them little. The evidence names the run and its setting. | share solved, 0-1 |
| `science` | GPQA Diamond, run by Epoch AI: 198 expert-written questions in physics, chemistry and biology, one score for the three. Guessing scores 0.25. | share correct, 0-1 |
| `engineering` | Artificial Analysis Engineering Index | 0-100 |
| `medicine` | Artificial Analysis Healthcare & Medical Index | 0-100 |
| `law` | Artificial Analysis Legal Index | 0-100 |
| `finance` | Artificial Analysis Finance & Accounting Index | 0-100 |
| `economics` | Artificial Analysis Economics Index | 0-100 |
| `business_operations` | Artificial Analysis Strategy & Ops Index: operations, HR, marketing, sales and support | 0-100 |

Each Artificial Analysis index weights benchmarks by how often a skill comes
up in that field's work: knowledge of the field, agentic work, reasoning,
long documents, tool use and avoiding made-up answers. They come with
OpenRouter's catalog. Credit: Artificial Analysis (artificialanalysis.ai)
via OpenRouter (openrouter.ai/rankings); Epoch AI (epoch.ai/benchmarks),
CC BY 4.0.

Epoch AI's runs attach to a model only by exact id, ignoring case and
punctuation, once the setting suffix is removed. A trailing snapshot date may
also be removed, but only when Epoch ran one dated snapshot of that model.
The developer must match too. Self-hosted, quantized or third-party-hosted
runs don't attach.

### Origins

Every piece of evidence has one of four origins:

- `provider_declared`: the provider or host says so.
- `third_party_measured`: someone else tested it.
- `modellattice_measured`: ModelLattice called the model and scored it.
- `modellattice_inferred`: ModelLattice derived it from other evidence.

## How a selection is made

1. **Interpret.** Each requested capability is mapped to its evidence, and
   the answer says how (`interpretation`). For a measured capability, one
   evaluation version is used for every candidate: the version with the most
   offerings evaluated. Versions are never mixed.
2. **Filter.** These are the same hard constraints as `/v1/recommend`:
   - modalities and required capabilities;
   - context window, cost and latency;
   - residency and no-training;
   - excluded providers;
   - not deprecated, retired or batch-only, and not a free variant unless
     asked for.

   **Endpoints.** One offering can be served by several companies, each
   with its own price, limits, quantization and features (an OpenRouter
   listing's endpoints). When ModelLattice has read them, each endpoint is
   checked on its own and the offering qualifies through the endpoints that
   pass. Only endpoints still listed, with the normal status, are used; when
   a listing has standard-tier endpoints, the flex and priority tiers are left
   out. Uptime and quantization are known only per endpoint, so without
   endpoint data those two limits are listed in `unverified_constraints`, as
   is an endpoint that doesn't publish them. A quantization name ModelLattice
   doesn't know is treated as unpublished, never guessed.

   **A provider's own API.** An offering read from a provider's own pricing
   page (OpenAI, Anthropic, Google's Gemini API) has no endpoint list of its
   own. A feature it doesn't state is taken from OpenRouter's listing of
   that provider's own API among the same model's endpoints (OpenRouter
   names Google's Gemini API "Google AI Studio"; its "Google" endpoint is
   Vertex AI, a different service), only when every such endpoint agrees.
   The offering's own facts always win. `why` and the capability's
   `evidence` and `source` say the feature came from that endpoint.

   **Latency** is the p95 of ModelLattice's own evaluation calls that got a
   response, over the last 30 days, with at least 20 calls; fewer is
   unknown. It is measured per task profile, and over all calls for a
   request without one (as here). Calls use the host's default routing, so
   for a listing served by several endpoints it is a mix of them. An offering whose endpoints all fail is excluded with
   `no endpoint meets the request` and a count per reason.
3. **Gather evidence** for each candidate and capability:
   - a third-party score (for example an Artificial Analysis index) is a
     fact about the model and applies to every offering of it
     (`scope: model`);
   - a ModelLattice evaluation belongs to the offering it was run through
     (`scope: this_offering`). An offering not evaluated itself uses the
     same model's best evaluation of the same version through another
     offering, and is ranked on it (`scope: same_model`). The answer names
     that offering in `same_model_evaluation` and says in `why` that a host
     can serve a model differently. An offering's own evaluation always
     wins over another's.
4. **Cost** each candidate for the stated task size. With endpoints, this
   is the cheapest qualifying endpoint's price, and its context window and
   features are the ones checked.
5. **Rank.** The objectives are the graded capabilities (they share the
   quality weight equally), cost and latency. Each is normalized from 0 to 1
   among the eligible candidates; cost and latency use a log scale. The
   order is:
   1. candidates whose hard limits were all checked;
   2. then evidence for every objective, then for some, then for none;
   3. then the weighted score.

   A measured score is ranked on the **lower end of its 95% interval**, so a
   perfect score on 3 tasks doesn't beat 49 out of 50.
6. **Explain and connect.** Each candidate gets reasons (`why`), its
   trade-off against the top choice when it is on the Pareto front, and a
   `connection`. With `data_residency` the connection is the regional
   address, or none if there isn't one. With endpoints,
   `connection.request_options` holds the extra request body that keeps the
   call on the qualifying endpoints, cheapest first, with fallbacks to other
   endpoints turned off (for OpenRouter, `provider.order` and
   `allow_fallbacks: false`).
7. **Log.** Every selection is stored with its inputs, answer and
   exclusions. Its `selection_id` works with
   `POST /v1/recommend/{id}/accept`.

## Response

| Field | Meaning |
|---|---|
| `contract_version`, `capability_list_version` | What answered. |
| `selection_id` | The logged selection. |
| `interpretation` | Hard requirements applied, what each objective was scored on (with weight and how many candidates had evidence), the ordering rule, and notes. |
| `cost_assumptions` | The task size used for every cost. |
| `eligible_count` | Candidates that passed every hard constraint, before `limit`. |
| `candidates[]` | See below. |
| `pareto_front` | Candidates on the trade-off front, best first. |
| `fallback_chain` | The next two candidates after the first. |
| `excluded_by_reason`, `excluded[]` | Every excluded offering, with its reason, and counts per reason. |

Each candidate has:

- **Identity:** `rank`, `model` (id, name, developer) and `offering` (id,
  provider, provider's model name, lifecycle).
- **Score:** `score` (0 to 1) and `coverage`, the share of the requested
  weight that had evidence.
- **Trade-off:** `pareto_optimal`, which is null when an objective is
  unknown for it.
- **Evidence:** `capabilities[]`, one entry per requested capability:
  - `status`: `supported`, `not_evaluated`, `withdrawn` or `conflicting`;
  - `value`, the interval, and `ranked_on`;
  - sample size and maturity;
  - the evaluation used, `origin` and `source`;
  - `scope`: `model`, `this_offering`, `same_model` or null (no evidence);
  - `observed_at`, `last_verified_at` and `freshness`;
  - `same_model_evaluation`: where it was measured, when `scope` is
    `same_model`.
- **Operations:** `cost` (per task and per 1,000 tasks, price age,
  `breakdown` per 1,000 tasks by charge, and `long_context_tier`, the
  prompt size over which the prices used apply, when a tier applied),
  `pricing_source`, `p95_latency_ms`, `latency_source` and `context_tokens`.
  Image, video and file inputs and image or video outputs aren't costed:
  how many tokens they take isn't published per model. When the request
  needs one of them, `why` says the cost leaves it out, and a
  `max_cost_per_task_usd` under which the rest of the task falls is listed
  in `unverified_constraints`. Over the ceiling still excludes.
- **Endpoints:** `endpoints[]`, the qualifying endpoints, cheapest first:
  route, host, quantization, service tier, context, output limit, cost per
  1,000 tasks, price age, `uptime_1d_percent` with `uptime_checked_at`, and
  unverified limits. Empty when ModelLattice has no endpoint data for the
  offering.
- **Explanation:** `unverified_constraints`, `is_free_variant` and `why`.
- **Connection:** `connection`, to call the provider directly with your own
  key. ModelLattice never makes the call.

A `source` is `{id, type, origin, uri, method, collected_at}`. `id` works
with `GET /v1/evidence/{id}`.

### Freshness

- `current`: the source confirmed it recently enough. That means 14 days for
  a ModelLattice evaluation, and 7 days for anything a connector re-reads
  every 6 hours.
- `outdated`: not confirmed within that time.
- `conflicting`: sources disagree, so it is not used.
- `withdrawn`: the source stopped publishing it.
- `unknown`: no dated record.

## Versioning

- **Additive changes keep version 1:** a new capability, a new optional
  field, or a new response field. Each new capability raises
  `capability_list_version`.
- **Version 2:** renaming or removing anything, or changing a default or a
  ranking rule.

## Changes

- **2026-12-21.** Quality attached to the model, per-provider endpoints, and
  sources in every endpoint. New response fields: `scope`, `source.id`,
  `source.origin`, `source.collected_at`, `pricing_source`, `endpoints[]` and
  `connection.request_options`. One ranking rule changed inside version 1:
  an offering with no evaluation of its own is now ranked on the same
  model's evaluation through another offering, where before that score was
  shown but not ranked on. The rule above says that needs version 2; it was
  made in version 1 because version 1 had only just been published and no
  client depended on the old rule. From here on the versioning rule holds.
- **2026-12-21, later.** Connection health, all additive:
  `constraints.min_uptime_percent`, `constraints.min_quantization_bits`,
  `latency_source`, and `uptime_1d_percent` and `uptime_checked_at` on each
  endpoint. `p95_latency_ms` now has values: before, nothing measured it.
- **2026-12-21, modalities.** Costs count every published charge, all
  additive: the `workload` fields `avg_reasoning_tokens`,
  `cached_input_share`, `avg_audio_input_tokens`,
  `avg_audio_output_tokens`, `requests_per_task` and
  `web_searches_per_task`, and `cost.breakdown` and
  `cost.long_context_tier`. A listing priced per request is no longer
  costed at $0, and a long prompt is costed at the long-context price.
  `max_cost_per_task_usd` is now unverified when the request needs media
  the cost leaves out.
- **2026-12-21, domains.** Knowledge domains, all additive:
  `requirements.domains` now accepts the eight domains above (before, every
  value was refused), the capability list gained `domains` entries, and
  `capability_list_version` is 2.
- **2026-12-21, fixes.** A request needing a feature (such as
  `tool_calling`) and `no_training_on_inputs` together could not be met:
  the feature was known only for OpenRouter listings and the training
  policy only for providers' own APIs. A provider's own API now takes the
  feature from OpenRouter's listing of that API (see Endpoints above). No
  field changed.

## Not in version 1

These come in the next steps of the plan:

- ModelLattice's own domain evaluations. Domains rank on published scores
  until then;
- costs of image, video and file inputs and image or video outputs;
- live connection health. Uptime is the host's daily figure, read every 6
  hours, and latency comes from ModelLattice's evaluation calls only.
  OpenRouter doesn't publish per-endpoint latency, and latency that clients
  report through `/v1/feedback` isn't used until its consent flags are
  defined.

A managed gateway that makes the calls itself stays out of scope.
