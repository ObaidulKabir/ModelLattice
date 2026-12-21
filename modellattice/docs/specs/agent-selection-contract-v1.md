# Agent selection contract, version 1

How an agent describes a job and gets back a model and provider it can use,
with the evidence, cost, trade-offs and connection for each choice.

- **REST:** `POST /v1/select`, and `GET /v1/capabilities` for the capability list
- **MCP:** `select_models` and `list_capabilities`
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

## Request

| Field | Meaning |
|---|---|
| `contract_version` | `"1"`, the default. Any other value is refused. |
| `task` | Free text, up to 500 characters. Recorded with the selection, never interpreted. |
| `requirements.input_modalities` | Every type you will send: `text`, `image`, `audio`, `video`, `file` (documents such as PDF). |
| `requirements.output_modalities` | Every type the model must produce: `text`, `image`, `audio`, `video`. |
| `requirements.capabilities` | Ids from the capability list below. |
| `requirements.domains` | Knowledge domains. None has evidence yet, so any value is refused. |
| `constraints.max_cost_per_task_usd` | Highest acceptable cost of one task of the stated size. |
| `constraints.max_p95_latency_ms` | Highest acceptable p95 latency. |
| `constraints.min_context_tokens` | Smallest acceptable context window. |
| `constraints.data_residency` | `EU`, `US` and/or `APAC`. |
| `constraints.no_training_on_inputs` | The provider must confirm it doesn't train on your inputs. |
| `constraints.excluded_providers` | Providers to leave out. |
| `constraints.require_capability_evidence` | Exclude candidates with no evidence for a requested graded capability. Off by default. |
| `workload.avg_input_tokens`, `avg_output_tokens` | Size of a typical task (default 500 and 300). Used for every cost, and the context window must hold it. |
| `preferences.quality`, `cost`, `latency` | Relative weights of the objectives (default 1, 1, 0). At least one must be above 0. |
| `include_free_variants` | Include $0 listings, which are usually rate-limited. Off by default. |
| `limit` | How many candidates to return, 1 to 50 (default 10). |

## Capability list, version 1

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
- **Knowledge domains:** no evaluation exists yet.
- **Vision, audio and so on:** what a model accepts or produces is a modality,
  not a capability.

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
3. **Gather evidence** for each candidate and capability.
4. **Cost** each candidate for the stated task size.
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
   address, or none if there isn't one.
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
  - the evaluation used, `origin` and `source` (type, uri, method);
  - `observed_at`, `last_verified_at` and `freshness`;
  - the same model's score on another provider, shown but never ranked on.
- **Operations:** `cost` (per task and per 1,000 tasks, price age),
  `p95_latency_ms` and `context_tokens`.
- **Explanation:** `unverified_constraints`, `is_free_variant` and `why`.
- **Connection:** `connection`, to call the provider directly with your own
  key. ModelLattice never makes the call.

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

## Not in version 1

These come in the next steps of the plan:

- quality attached to the model as well as the offering;
- per-provider endpoints;
- sources in the other endpoints;
- domain evaluations;
- more modalities;
- connection health.

A managed gateway that makes the calls itself stays out of scope.
