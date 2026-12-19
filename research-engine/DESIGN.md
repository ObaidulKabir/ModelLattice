# ModelLattice research engine: design and Bangla translation pilot

Status: **approved 2026-12-19.** Changed the same day to a cheaper judge and test reviewer. Stage A (section 9) is built. See [README.md](README.md) for how to run it.

## 1. Summary

The engine fills gaps in ModelLattice's capability matrix. Agents, run by AgentOS, research facts and write tests. ModelLattice's existing test runner measures the models. A person approves everything before it is published.

The first use is a pilot that answers two questions:

1. Which of four models is good enough at English-to-Bangla translation, and which of those costs least?
2. Can an AI judge be trusted to score Bangla translations?

Expected cost is about **$0.95**, with spending limits that add up to **$5**. A person who reads Bangla has to check 30 tests and score 48 translations.

## 2. Principles

| Principle | What it means here |
|---|---|
| Agents propose, code measures | No agent ever sets a score. |
| A person approves | Tests, facts and judges are all approved by a person before use. |
| Unknown stays unknown | A failed call or missing source never becomes a score or a fact. |
| Independent checks | The author, the judge and the models being tested come from different developers, except that the judge's model also reviews the tests (section 8). |
| Products stay separate | AgentOS gets no ModelLattice-specific code. ModelLattice works without the engine. |

## 3. Where everything lives

| Item | Location |
|---|---|
| Agent app, settings examples, scripts, this design | `research-engine/` in the ModelLattice repository |
| Test runner, scoring, published scores | `modellattice/`, as now |
| Draft and approved tests, translations, human scores | `modellattice/evals_private/`, which Git already ignores |
| Agent run history | AgentOS's own database, or memory only for local runs |
| Keys | Environment variables only |

Both repositories are public. Nothing produced by a run may be written under `research-engine/`, because Git does not ignore that folder.

**The pilot's agents and judge check run on your PC. The official scoring runs through ModelLattice's test runner against the live database.** A later version can run on Railway as a separate service, once AgentOS has a Docker setup.

## 4. How the pilot works

| Step | Done by | Result |
|---|---|---|
| 1. Write 30 tests | Author and reviewer agents | Draft test file |
| 2. Approve the 10 trial tests | Person | Approved trial tests |
| 3. Make 40 trial translations (10 tests, 4 models) | Script | Translations with model names hidden |
| 4. Score them, plus 8 deliberately damaged ones | Person | Human scores |
| 5. Score the same 48 | AI judge | Judge scores |
| 6. Compare the two | Script | Judge accepted or rejected |
| 7. Run all 30 tests on 4 models | ModelLattice runner | Published scores |

If the judge passes step 6, the person approves the other 20 tests before step 7. If no judge passes, they are never needed. All 30 must be approved before the official run (agreed 2026-12-19).

Step 7 happens only if the judge passes step 6. This order matters because the runner publishes a score as soon as a run finishes.

### 4.1 Writing tests

One agent run writes 5 tests, and a script runs it 6 times with a different brief each time. AgentOS cannot loop over a list, and small runs also make a failure cheap.

- **Author:** `mistralai/mistral-large-2512`, which has no thinking mode. Batches 1, 2, 3 and 5 were written by `mistralai/mistral-large-4-0`. On the other two it used all 16,000 tokens before finishing, and its provider refused requests with thinking turned off.
- **Reviewer:** `qwen/qwen3.5-35b-a3b`, used as the AgentOS quality gate, with at most one revision

If the review rejects a batch or does not finish, its last draft can still go to the person for approval, marked as not approved by the AI reviewer (agreed 2026-12-19). The person's check is the one that counts. Batches 4 and 6 were added this way.

The six briefs cover:

1. everyday prose
2. idioms
3. names, numbers and dates
4. business and formal writing
5. several paragraphs
6. technical text with English terms

Half of the tests are standard and half are hard. Each test is 60 to 200 words of newly written English, so no copyrighted text is used.

```json
{
  "id": "enbn_014",
  "difficulty": "hard",
  "source": "English text...",
  "must_convey": ["The meeting moved from Tuesday to Thursday"],
  "traps": ["'broke the ice' must not be translated literally"],
  "paragraphs": 2
}
```

There is no model answer, because good translations differ. The judge checks each translation against `must_convey` and `traps`.

### 4.2 Scoring

The person and the judge use the same scale:

| Part | Share | Zero when |
|---|---|---|
| Meaning | 50% | Something important is wrong or missing |
| Natural Bangla | 30% | It reads as word-for-word translation |
| Names, numbers and layout | 20% | Any are changed, or paragraphs are split or joined |

A translation passes at 0.7, the runner's existing pass mark. A serious meaning error caps the score at 0.5, so it always fails.

### 4.3 Checking the judge

The 8 damaged translations have a known fault, such as a missing paragraph, a changed number or a reversed meaning. They show whether the judge notices errors, which agreement alone can hide when most translations are good.

The judge is accepted only if both are true:

- it agrees with the person on pass or fail for **at least 32 of the 40** real translations (80%, the same minimum AgentOS uses for its own judges)
- it fails **at least 7 of the 8** damaged ones

If a damaged copy turns out not to contain a real mistake, it is left out, and the judge must catch all 7 of the others (agreed 2026-12-20). In the pilot this happened to one copy: removing "না" from "কি না" did not change the meaning. The script no longer makes that change.

If it fails, the fallback judge `qwen/qwen4-max` scores the same 48 translations, for about $0.43. The person's scores are reused. Two judges have two chances to pass by luck, so there is no third try with the same translations.

**Result, 2026-12-20: both judges were rejected.** Each caught 6 of the 7 remaining damaged copies. Section 11 describes the second check.

If both fail, the official run does not happen. You still have 40 human-scored translations, 10 for each model, which is enough to spot a clearly weak model but not to publish a score.

### 4.4 Models

| Role | Model |
|---|---|
| Tested | `deepseek/deepseek-v4.1-flash-1214` |
| Tested | `google/gemini-3.8-flash` |
| Tested | `openai/gpt-6-luna` |
| Tested | `anthropic/claude-haiku-5.5` |
| Judge | `qwen/qwen3.5-35b-a3b` |
| Fallback judge | `qwen/qwen4-max` |

Claude Sonnet 5.5 is left out of the pilot. Including it in both the trial and the official run would add about $1.10, including judging.

Qwen3.5 35B was chosen for its price: all its judging costs about $0.75, against about $1.51 for Qwen4 Max. (The first estimate was $0.21. It thinks longer than expected: at a limit of 4,096 tokens, 26 of its first 48 answers were cut off, so the limit was raised to 12,000 on 2026-12-20.) It scores 86 on the multilingual index OpenRouter publishes, which does not prove it can judge Bangla. Section 4.3 tests that.

### 4.5 Reading the result

A model is **good enough** when the lower end of its 95% pass-rate range is at least 0.70. With 30 tests, that means passing at least 26. Among those, the cheapest wins.

Thirty tests cannot rank close models. For example, 27 passes against 29 is not a real difference, and the result must not be presented as one.

## 5. Budget

Prices are from OpenRouter data collected for this design. "High" assumes models spend far more on thinking.

| Step | Expected | High | Limit |
|---|---|---|---|
| Write and review tests | $0.15 | $0.15 | $0.90 |
| Trial translations | $0.15 | $0.41 | } $1.10 |
| Judge check | $0.25 | $0.38 | } |
| Official translations | $0.45 | $1.23 | } $3.00 |
| Official judging | $0.50 | $1.14 | } |
| **Total** | **$1.50** | **$3.31** | **$5.00** |

If the fallback judge is needed, the total is about $2.50, or $5.76 in the high case, where the limits would stop the work before it finishes.

The limits are enforced in two places:

- **On your PC:** a separate OpenRouter key with a **$2 credit limit**. This is the real safeguard, because OpenRouter enforces it even if a script is wrong.
- **In ModelLattice:** a **$3** job limit. The runner checks this after each call, so it can go over by one call. It also counts a failed or timed-out call as $0, even if the provider charged for it.

The four models run one after another. If the $3 limit is reached, the model in progress is scored on fewer than 30 tests, so it gets a lower evidence level (S2, not S3), and any remaining models are not scored.

## 6. Changes needed in ModelLattice

| # | Change | Why |
|---|---|---|
| 1 | Add the task type `translation-en-bn`: required fields, prompt, judge instructions, and a small public sample version | The runner only knows five task types. |
| 2 | Let a task type set the judge's answer limit, and use 12,000 tokens here, with a longer time limit than the runner's 60 seconds | The judge is limited to 1,024 tokens today. A thinking judge could be cut off, and that test would go unscored. |
| 3 | Add a `translation` model list, and choose the list on the admin page | The existing list lacks DeepSeek and includes costlier models. |
| 4 | Upload this test file with a minimum of 30 tests | The upload command's default is 40. It already has an option for this. |

**Changes 1 to 3 are built and tested (2026-12-20), but not live.** Besides the table: only the proven judge, Qwen4 Max, may score this task type; a test fails if the judge's instructions change; default jobs, saved schedules and `--all-profiles` leave this task type out. Change 4 was tried on a throwaway database only.

There is no database change. Naming the language pair in the task type is enough for a pilot. If more languages follow, language should become its own field in the matrix, which is a separate design decision.

**AgentOS needs no changes for the pilot.**

## 7. After the pilot: researched facts

The same engine can then research facts such as data retention, licences and retirement dates. One agent finds each fact and another developer's model checks it against the source.

The output is a proposal file, never a direct write:

```json
{
  "subject": "provider/model-name",
  "attribute": "data_retention_days",
  "value": 30,
  "source_url": "https://...",
  "source_says": "Short summary of the supporting text",
  "collected_at": "2026-12-19",
  "checked_by": "qwen/qwen3.5-35b-a3b"
}
```

A new ModelLattice import command would:

- refuse unknown attributes, missing sources and facts a person has not approved
- save accepted facts as "advertised" (S1), never as measured
- show a conflict with an existing value instead of overwriting it

This stage needs new attributes in the matrix, so it gets its own review.

## 8. Risks and limits

| Risk | Response |
|---|---|
| The judge also reviewed the tests | It sees tests, not translations, at that point. The human check in step 4 is the safeguard. |
| One person's scores reflect one person's taste | Accepted for a pilot. Use two people before relying on the scores more widely. |
| Scores may not match the Translator app exactly | The runner uses each model's default thinking level. The app uses DeepSeek on low thinking and its fastest provider. |
| A slow model hits the runner's 60-second limit | The test is recorded as failed to run, not as a wrong answer. Short test texts make this less likely. |
| Tests leak and models train on them | Tests stay out of Git. They are still sent to the model providers, so replace them from time to time. |

## 9. Build order

| Stage | Work | Finished when | Model cost |
|---|---|---|---|
| A | Agent app and scripts, tested with recorded answers | A full practice run works offline | $0 |
| B | ModelLattice changes 1 to 3, with tests | Its test suite passes | $0 |
| C | Write the 30 tests, then approve the 10 trial tests | The trial tests are saved | about $0.15 |
| D | Judge check | Accepted or rejected under section 4.3 | about $0.40, plus $0.43 with the fallback |
| E | Official run | Scores appear in `/v1/compare` | about $0.85 |

Each paid stage is started by you. Stop after any stage and the earlier results remain useful.

## 10. Decisions, approved as recommended

| # | Decision | Approved |
|---|---|---|
| 1 | Who checks 30 tests and scores 48 translations? | You, or someone who reads Bangla well |
| 2 | Which models to test? | The four in section 4.4 |
| 3 | What counts as good enough? | At least 26 of 30 passes |
| 4 | Spending limit | $5 in total: $2 on your PC and $3 in ModelLattice |

## 11. A second judge check

Status: **approved 2026-12-20.** Steps are in `second_check.py`.

**Result, 2026-12-20: Qwen4 Max was accepted.** It agreed with the person on 38 of 40 translations, and missed none of the 30 damaged copies, 12 of them reversals. The person confirmed all 30 as real mistakes. The judging cost $0.29. The judge is provisional (11.6), and proven only with these instructions.

### 11.1 Why

Both judges were rejected under section 4.3, so the official run does not happen as the design stands.

| Check | Needed | Qwen3.5 35B | Qwen4 Max |
|---|---|---|---|
| Agrees with the person | 32 of 40 | 36 | 38 |
| Catches damaged copies | 7 of 7 | 6 | 6 |

Both missed the same copy, the only real one with a reversed meaning. Qwen4 Max noticed that "না" was gone, but treated it as a grammar fault. This points to two problems:

- **The judge's instructions** do not say that a lost "না" is a change of meaning.
- **The check was too small.** One reversal cannot show whether a judge notices reversals, and one miss in seven decided the result.

### 11.2 What changes

| | Section 4.3 | Second check |
|---|---|---|
| Judge | Qwen3.5, then Qwen4 Max | Qwen4 Max only |
| Instructions | Serious errors listed in general | Also: compare every negative with the English. A lost or added "না", "নেই" or "নয়" that changes the meaning is always a serious error, never only a grammar fault. |
| Damaged copies | 8, from the 10 trial tests | 30 new ones, from the other 20 tests |
| Reversed meanings | 2, one of them faulty | 12, by removing a negative or adding one |
| Who checks that the damage is real | Nobody, before the judging | A person, before the judging |
| Agreement needed | 32 of 40 | 36 of 40 |

The other 18 copies are 6 with a missing part, 6 with a changed number, 3 with a sentence from another text and 3 with a sentence left in English.

Negatives have to be added as well as removed because few translations contain one to remove: only 4 of the 40 so far have a sentence that ends in "না" or "নেই".

### 11.3 Steps

| Step | Who | Model cost |
|---|---|---|
| 1. Build and test the changes offline | Claude | $0 |
| 2. Approve the other 20 English tests | Person | $0 |
| 3. Translate them with DeepSeek, GPT-6 Luna and Claude Haiku, to have texts to damage | Script | about $0.03 |
| 4. Confirm each damaged copy: "real mistake" or "not a mistake", seeing the sentence before and after | Person | $0 |
| 5. Score the 30 damaged copies and the 40 real translations with the new instructions | Qwen4 Max | about $0.32 |
| 6. Compare | Script | $0 |

Nobody scores translations again: step 6 reuses the person's 40 scores. Gemini is left out of step 3 because it made up most of the first translations' cost, and these translations are only raw material.

### 11.4 The rule, fixed before any result

The judge is accepted only if all three are true:

- it agrees with the person on **at least 36 of the 40** real translations. It had 38 with the old instructions, so this shows whether the new ones make it fail good translations.
- it misses **at most 1 in 10** damaged copies: 3 of 30, or 2 if fewer remain
- it misses **at most 1 reversed meaning**

Copies the person marks "not a mistake" are left out before judging. At least 25 copies, with at least 10 reversals, must remain, or new ones are made. No answer counts as a miss. Nothing is left out after the judge has scored.

**This is the last attempt with these tests.** If it fails, the pilot ends without an official run.

### 11.5 Cost

About $0.35 is expected. The trial limit of $1.10 stays as it is: $0.55 of it is counted as spent, so at most $0.55 more can be spent.

If the judge is accepted, the official run costs about $0.75, going by the pilot's real cost per call: $0.22 for translations and about $0.50 for judging. The admin page's preview rounds up, to about $0.85. It stays inside its $3.00 limit.

### 11.6 What it still will not show

- **This is a third chance to pass.** New damaged copies and a stricter agreement rule make a lucky pass less likely, but do not rule it out.
- **27 of 30 is not certainty.** It fits a true catch rate anywhere from about 74% to 97%.
- **Planted mistakes are plainer than natural ones.** The only evidence on natural mistakes is the agreement with one person, who also passed 3 of the 7 real damaged copies. The judge should be called provisional until a second person has scored some translations.

### 11.7 If it fails

The pilot ends here, and the person's 40 scores are kept as a private result.
