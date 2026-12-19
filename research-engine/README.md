# Research engine

Writes tests and checks judges for ModelLattice's capability matrix. Agents, run by [AgentOS](https://github.com/ObaidulKabir/AgentOS), draft the tests. Code does the measuring, and a person approves everything. [DESIGN.md](DESIGN.md) explains why.

Its first use is the English-to-Bangla translation pilot. This folder covers the pilot up to accepting or rejecting the AI judge. The judge was accepted on 2026-12-20. Official scoring happens in ModelLattice: it is built, but has not been run yet. See "English-to-Bangla translation" in [its README](../modellattice/README.md).

## What you need

- ModelLattice's Python environment in `modellattice/.venv`
- The .NET 10 SDK, and AgentOS in a folder beside this repository (or its path in `AGENTOS_HOME`)
- An OpenRouter key made only for this pilot, with a **$2 credit limit**

The paid steps refuse a key with a higher limit or none. They ask for the key with hidden typing, or read it from `RESEARCH_ENGINE_KEY`. Never put it in a file.

## Practise first

This runs every step with made-up answers. It calls no model and costs nothing.

```powershell
..\modellattice\.venv\Scripts\python.exe practice.py
```

## Run the pilot

Run these from this folder, in order. If a step stops, run it again: it carries on from where it was.

| Step | Command | Paid |
|---|---|---|
| 1. Draft 30 tests | `..\modellattice\.venv\Scripts\python.exe pilot.py write-tests` | Yes |
| 2. Save the 10 trial tests you approved | `..\modellattice\.venv\Scripts\python.exe pilot.py approve-tests <saved file>` | |
| 3. Translate them with 4 models | `..\modellattice\.venv\Scripts\python.exe pilot.py translate` | Yes |
| 4. Let the AI judge score the translations | `..\modellattice\.venv\Scripts\python.exe pilot.py judge` | Yes |
| 5. Compare the judge with your scores | `..\modellattice\.venv\Scripts\python.exe pilot.py compare <saved file>` | |

If step 5 accepts the judge, it makes a page with the other 20 tests. Approve them, and run step 2 again with the new file. That completes the set of 30 for the official run.

If step 5 rejects the judge, try the stronger one on the same translations. You don't score anything again:

```powershell
..\modellattice\.venv\Scripts\python.exe pilot.py judge --fallback
```

```powershell
..\modellattice\.venv\Scripts\python.exe pilot.py compare --fallback <saved file>
```

If both judges are rejected, `compare --fallback` makes the page with the other 20 tests. Approve them with step 2, then run the second check ([DESIGN.md](DESIGN.md), section 11). You don't score translations again, but you confirm that each planted mistake is real:

| Step | Command | Paid |
|---|---|---|
| 1. Translate the 20 tests and plant 30 mistakes | `..\modellattice\.venv\Scripts\python.exe second_check.py plant` | Yes |
| 2. Save which mistakes are real | `..\modellattice\.venv\Scripts\python.exe second_check.py confirm <saved file>` | |
| 3. Let the judge score everything | `..\modellattice\.venv\Scripts\python.exe second_check.py judge` | Yes |
| 4. Accept or reject the judge | `..\modellattice\.venv\Scripts\python.exe second_check.py compare` | |

In the pilot, steps 1 and 3 each make a page to open in your browser. The first is for approving tests, the second for scoring translations. Each has a Save button, and the saved file goes to the next step that needs it.

If a batch fails but its draft was saved, you can check it yourself instead of paying again. It appears on the page marked as not approved by the AI reviewer:

```powershell
..\modellattice\.venv\Scripts\python.exe pilot.py use-draft <unusable-tests file>
```

To replace one whole batch of drafts, use `write-tests --again 3`. Approvals already made on the old page are then lost.

Score before you read the judge's scores. Don't open `items.json`, `translations.json` or a `judge-...json` file until you have finished: they show which model wrote what, or what the judge thought.

## Where results go

Everything is saved in `modellattice/evals_private/translation-pilot/`, which Git ignores. This repository is public, and a published test stops being a fair one. Never copy results into this folder.

## Change it

- Models, prices, limits and themes are in `pilot.json`.
- The author and reviewer models are in `app/providers.json`, and the agents' instructions in `app/TestWriter.aol`.
- The translation and judging instructions are in `modellattice/app/evals/tasks/translation_en_bn_v1.py`. The judge is only proven for the instructions it was checked with, so check it again after changing them.

## Test it

```powershell
..\modellattice\.venv\Scripts\python.exe -m pytest tests
```
