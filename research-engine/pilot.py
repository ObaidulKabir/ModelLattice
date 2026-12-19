"""Runs the Bangla translation pilot (DESIGN.md), one step at a time.

    write-tests     agents draft 30 tests, for you to approve on a page               (paid)
    use-draft       puts a saved draft on that page when its AI review failed
    approve-tests   saves the tests you approved: 10 for the trial first, the other 20 once a judge is accepted
    translate       four models translate 10 of the tests, for you to score on a page (paid)
    judge           the AI judge scores the same translations                         (paid)
    compare         compares the judge with your scores, and accepts or rejects it

If the judge is rejected, `judge --fallback` and `compare --fallback` try a stronger one on the same translations,
with the scores you already gave.

Every step keeps what it finished: run it again to carry on after a failure. Results go to
modellattice/evals_private/, which Git ignores, because both repositories are public.
"""
import argparse
import concurrent.futures
import contextlib
import ctypes
import datetime as dt
import getpass
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import threading
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELLATTICE = HERE.parent / "modellattice"
sys.path[:0] = [str(MODELLATTICE), str(HERE)]

from app.evals import scorers  # noqa: E402
from app.evals.model_client import OpenRouterClient  # noqa: E402
from app.evals.tasks import translation_en_bn_v1 as profile  # noqa: E402

import httpx  # noqa: E402
import pages  # noqa: E402

CONFIG = json.loads((HERE / "pilot.json").read_text(encoding="utf-8"))
TESTS_PER_BATCH = 5
CALL_TIMEOUT_S = 600.0  # a judge that uses its whole answer limit needs several minutes


class StepError(RuntimeError):
    """Something the person has to act on. Shown without a traceback."""


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value) -> None:
    """Replaces the file in one move, so an interrupted run can't leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".new")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


class Ledger:
    """What this pilot may have spent. The worst case is written down before a call and replaced by its real cost
    after it, so a call that is cut off, or never says what it used, stays counted at its worst case."""

    def __init__(self, path: Path):
        self.path, self.lock = path, threading.Lock()
        self.entries: dict = read(path) if path.exists() else {}

    def spent(self, step: str) -> float:
        return sum(e["usd"] for e in self.entries.values() if e["step"] == step)

    def reserve(self, step: str, what: str, worst: float) -> str:
        limit = CONFIG["limits_usd"][step]
        with self.lock:
            spent = self.spent(step)
            if spent + worst > limit + 1e-9:
                raise StepError(
                    f"Stopped before spending more: the '{step}' limit is ${limit:.2f}, ${spent:.2f} is already counted, "
                    f"and the next call could cost up to ${worst:.3f}. Finished work is saved. The limit is in pilot.json.")
            entry = uuid.uuid4().hex
            self.entries[entry] = {"step": step, "what": what, "usd": worst, "settled": False}
            write(self.path, self.entries)
            return entry

    def settle(self, entry: str, usd: float) -> None:
        with self.lock:
            self.entries[entry].update(usd=round(usd, 6), settled=True)
            write(self.path, self.entries)


class Pilot:
    def __init__(self, folder: Path, client_for=None, agentos=None, key_usage=None):
        """`client_for`, `agentos` and `key_usage` are replaced in a practice run, so that it calls no model."""
        self.folder = folder
        self.ledger = Ledger(folder / "spending.json")
        self._client_for = client_for or (lambda model: OpenRouterClient(provider_key(), model))
        self._agentos = agentos or run_agentos
        self._key_usage = key_usage or key_usage_usd

    # ---- Tests -----------------------------------------------------------------------------------------------

    def write_tests(self, again: int | None = None) -> Path:
        briefs, failures = CONFIG["briefs"], []
        if again is not None:
            if not 1 <= again <= len(briefs):
                raise StepError(f"There are batches 1 to {len(briefs)}.")
            old = self._draft(again)
            if old.exists():
                old.replace(old.with_name(f"replaced-{again}-{uuid.uuid4().hex[:6]}.json"))
        missing = [n for n in range(1, len(briefs) + 1) if not self._draft(n).exists()]
        used = self._key_usage() if missing else 0.0
        unseen: list[str] = []  # batches whose cost the provider has not shown yet
        failed_in_a_row = 0
        for number in missing:
            brief = briefs[number - 1]
            print(f"Writing batch {number} of {len(briefs)}: {brief['theme']}. This can take a few minutes.", flush=True)
            text = f"Theme: {brief['theme']}. Write {brief['standard']} standard and {brief['hard']} hard texts."
            entry = self.ledger.reserve("write", f"batch {number}", CONFIG["write_batch_ceiling_usd"])
            execution = f"tests-{number}-{uuid.uuid4().hex[:6]}"
            output, problem = self._agentos(text, execution)
            if problem is None:
                tests, problem = parse_batch(output, number, brief)
            # Saved before anything else can fail: this was paid for, and AgentOS keeps no copy of a local run.
            if problem is None:
                write(self._draft(number), tests)
                failed_in_a_row = 0
            else:
                kept = self.folder / "drafts" / f"unusable-{execution}.txt"
                kept.parent.mkdir(parents=True, exist_ok=True)
                kept.write_text(output, encoding="utf-8")
                failures.append(f"batch {number}: {problem}\n  Everything it wrote is kept in {kept}.")
                print("  Not usable. " + failures[-1], flush=True)
                failed_in_a_row += 1
            if problem and was_refused(output):
                self.ledger.settle(entry, 0.0)  # turned down before any work was done
            else:
                unseen.append(entry)
            before, used = used, self._key_usage()
            if used > before and unseen:  # otherwise the provider hasn't caught up, and the batch stays at its ceiling for now
                for earlier in unseen[:-1]:
                    self.ledger.settle(earlier, 0.0)  # its cost is in this rise too
                self.ledger.settle(unseen[-1], used - before)
                unseen.clear()
            if failed_in_a_row == 2:
                raise StepError("Stopped after two unusable batches in a row, so that no more is spent before someone looks at why.\n"
                                "If a kept file holds a draft, use-draft puts it on your approval page, without the AI review.")
        if failures:
            raise StepError(f"{len(failures)} of the batches could not be used; the reasons are above. Run write-tests again to retry only those.\n"
                            "If a kept file holds a draft, use-draft puts it on your approval page instead, without the AI review.")
        return self.approval_page()

    def use_draft(self, report: Path) -> Path | None:
        """Takes the draft out of a saved failure report, for a person to check without the AI review. Returns the page
        when no batch is missing."""
        named = re.fullmatch(r"unusable-tests-(\d+)-\w+\.txt", report.name)
        if not named or not 1 <= int(named.group(1)) <= len(CONFIG["briefs"]):
            raise StepError("Give one of the unusable-tests-....txt files in the drafts folder.")
        number = int(named.group(1))
        if self._draft(number).exists():
            raise StepError(f"Batch {number} already has tests.")
        text = report.read_text(encoding="utf-8")
        draft = re.search(r"^aos: last draft of 'write', not published:\n(.*?)\naos: cost so far", text, re.S | re.M)
        if not draft:
            raise StepError("There is no draft in that file.")
        tests, problem = parse_batch(draft.group(1), number, CONFIG["briefs"][number - 1])
        if problem:
            raise StepError("That draft can't be used: " + problem)
        said = re.search(r"^aos: quality check 'TestQuality': \w+ \((.*?)\)\naos: ", text, re.S | re.M)
        note = "Not approved by the AI reviewer" + (f", which said of this batch: {said.group(1)}" if said else ": its review of this draft did not finish.")
        write(self._draft(number), [{**t, "review_note": note} for t in tests])
        return self.approval_page() if all(self._draft(n).exists() for n in range(1, len(CONFIG["briefs"]) + 1)) else None

    # The person approves the trial's tests first. The others are needed only once a judge was accepted, or once both
    # were rejected and the second check (second_check.py) needs new texts.

    def tests_to_approve(self) -> list[dict]:
        drafts = self._drafts()
        if not self.trial_is_over():
            return pick_trial_tests(drafts, CONFIG["trial_tests"])
        trial = {t["id"] for t in self.trial_tests()}
        return [t for t in drafts if t["id"] not in trial]

    def judge_accepted(self) -> bool:
        return any(read(p)["accepted"] for p in self.folder.glob("result-*.json"))

    def trial_is_over(self) -> bool:
        return self.judge_accepted() or all(self._file("result", judge_of(f)).exists() for f in (False, True))

    def approval_page(self) -> Path:
        tests = self.tests_to_approve()
        page = self.folder / "approve-tests.html"
        page.write_text(pages.review_page(digest(tests), tests), encoding="utf-8")
        return page

    def approve_tests(self, answers: Path) -> list[dict]:
        """Saves the approved tests. The second part completes the bank that ModelLattice's runner uses."""
        given, second = read(answers), self.trial_is_over()
        if given.get("sheet") != digest(self.tests_to_approve()):
            raise StepError("That file belongs to another set of tests. Save it again from the newest approve-tests.html.")
        if (self.folder / ("second-translations.json" if second else "translations.json")).exists():
            raise StepError("Translations were already made from these tests, so they can't change now.")
        earlier = self.trial_tests() if second else []
        problems, tests = [], []
        for t in given["tests"]:
            if not t["approved"]:
                problems.append(f"{t['id']} is not approved")
                continue
            test = make_test(t["id"], t)
            problems += check_test(test)
            tests.append(test)
        everything = sorted(earlier + tests, key=lambda t: t["id"])
        if len(everything) != len({t["source"] for t in everything}):
            problems.append("two tests have the same English text")
        if problems:
            raise StepError("Nothing was saved. Correct these on the page, then save it again:\n- " + "\n- ".join(problems))
        if second:
            write(self._bank(), {
                "key": profile.TASK_PROFILE_KEY, "version": 2, "label": "English to Bangla translation",
                "system_prompt": profile.SYSTEM_PROMPT, "max_tokens": profile.MAX_TOKENS, "tasks": everything,
            })
        else:
            write(self.folder / "approved-trial.json", tests)
        return tests

    def _bank(self) -> Path:
        return self.folder / "translation_en_bn_v2.json"

    def other_tests(self) -> list[dict]:
        if not self._bank().exists():
            raise StepError("The other 20 tests are not approved yet. Approve them on the page, then run approve-tests.")
        trial = {t["id"] for t in self.trial_tests()}
        return [t for t in read(self._bank())["tasks"] if t["id"] not in trial]

    def trial_tests(self) -> list[dict]:
        path = self.folder / "approved-trial.json"
        if not path.exists():
            raise StepError("There are no approved tests yet. Run write-tests, approve them, then run approve-tests.")
        return read(path)

    def _draft(self, number: int) -> Path:
        return self.folder / "drafts" / f"batch-{number}.json"

    def _drafts(self) -> list[dict]:
        paths = [self._draft(n) for n in range(1, len(CONFIG["briefs"]) + 1)]
        if not all(p.exists() for p in paths):
            raise StepError("The draft tests are not complete yet. Run write-tests first.")
        return [t for p in paths for t in read(p)]

    # ---- Translations and judging ----------------------------------------------------------------------------

    def translate(self) -> Path:
        tests = self.trial_tests()
        calls = [(f"{c['model']}|{t['id']}", c, profile.SYSTEM_PROMPT, t["source"]) for t in tests for c in CONFIG["candidates"]]
        done = self._call_all("translate", self.folder / "translations.json", calls, lambda text: text.strip() or None, profile.MAX_TOKENS)
        items_path = self.folder / "items.json"
        if not items_path.exists():
            write(items_path, build_items(tests, done, CONFIG["damaged"]))
        sheet = read(items_path)
        page = self.folder / "score-translations.html"
        rows = [{k: i[k] for k in ("id", "source", "translation")} for i in sheet["items"]]
        page.write_text(pages.scoring_page(sheet["sheet"], rows), encoding="utf-8")
        return page

    def judge(self, fallback: bool = False) -> dict:
        judge = judge_of(fallback)
        if fallback:
            first = self._file("result", judge_of(False))
            if not first.exists():
                raise StepError("The fallback judge costs more. Run judge and compare with the first judge before it.")
            if read(first)["accepted"]:
                raise StepError("The first judge was accepted, so the fallback judge isn't needed.")
        tests = {t["id"]: t for t in self.trial_tests()}
        calls = [
            (i["id"], judge, scorers.JUDGE_SYSTEM_PROMPT, profile.build_judge_prompt(tests[i["test"]], i["translation"]))
            for i in self._sheet()["items"]
        ]

        return self.score_all(self._file("judge", judge), calls)

    def score_all(self, path: Path, calls: list) -> dict:
        def score(text):
            result = scorers.score_via_judge(text)
            return None if result.detail.get("error") else {"score": result.score, "reasoning": result.detail.get("reasoning")}

        return self._call_all("judge", path, calls, score, profile.JUDGE_MAX_TOKENS)

    def _file(self, kind: str, judge: dict) -> Path:
        """Named after the judge, so that two judges' answers are never mixed."""
        return self.folder / f"{kind}-{re.sub(r'[^a-z0-9.]+', '-', judge['model'].lower())}.json"

    def _left_out(self) -> dict:
        """Planted mistakes a person found not to be mistakes, with the reason for each: {"S01": "..."}. Real
        translations can't be left out."""
        path = self.folder / "left-out.json"
        left_out = read(path) if path.exists() else {}
        planted = {i["id"] for i in self._sheet()["items"] if i["damage"]}
        if not set(left_out) <= planted:
            raise StepError("Only damaged copies can be left out: " + ", ".join(sorted(set(left_out) - planted)))
        return left_out

    def _sheet(self) -> dict:
        path = self.folder / "items.json"
        if not path.exists():
            raise StepError("There are no translations to score yet. Run translate first.")
        return read(path)

    def _call_all(self, verb: str, path: Path, calls: list, accept, max_tokens: int) -> dict:
        """Makes the calls not yet answered, four at a time, saving after each. Both kinds share the 'trial' limit."""
        done = read(path) if path.exists() else {}
        waiting, lock, failures, stopped = [c for c in calls if c[0] not in done], threading.Lock(), [], []
        running, finished = [0], threading.Condition()
        print(f"{verb}: {len(calls) - len(waiting)} of {len(calls)} already done.", flush=True)
        if waiting:
            self._key_usage()
        clients = {model: self._client_for(model) for model in {c[1]["model"] for c in waiting}}

        def one(call):
            name, model, system, user = call
            if stopped:
                return
            worst = cost(model, len((system + user).encode("utf-8")) // 2 + 100, max_tokens)
            with finished:
                while True:
                    try:
                        entry = self.ledger.reserve("trial", f"{verb} {name}", worst)
                        running[0] += 1
                        break
                    except StepError as e:
                        if not running[0]:
                            stopped.append(str(e))
                            return
                        finished.wait()  # a running call will cost less than its worst case, which may leave room
            try:
                answer = clients[model["model"]].complete(system, user, max_tokens=max_tokens, timeout=CALL_TIMEOUT_S)
                settle(entry, model, answer)
            finally:
                with finished:
                    running[0] -= 1
                    finished.notify_all()
            value = None if answer.error else accept(answer.text)
            with lock:
                if value is None:
                    failures.append(f"{name}: {answer.error or f'no usable answer ({answer.finish_reason})'}")
                else:
                    done[name] = value
                    write(path, done)
                    print(f"  {len(done)} of {len(calls)}", flush=True)

        def settle(entry, model, answer):
            if answer.prompt_tokens is not None and answer.completion_tokens is not None:
                self.ledger.settle(entry, cost(model, answer.prompt_tokens, answer.completion_tokens))
            elif answer.error and answer.error.startswith("http 4"):
                self.ledger.settle(entry, 0.0)  # refused before any work was done

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(one, waiting))
        if stopped:
            raise StepError(stopped[0])
        if failures:
            raise StepError(f"{len(failures)} call(s) failed. Run {verb} again to retry only those.\n- " + "\n- ".join(sorted(failures)))
        return done

    # ---- The decision ----------------------------------------------------------------------------------------

    def compare(self, answers: Path, fallback: bool = False) -> dict:
        judge = judge_of(fallback)
        sheet, given = self._sheet(), read(answers)
        if given.get("sheet") != sheet["sheet"]:
            raise StepError("That file belongs to another set of translations. Save it again from score-translations.html.")
        judge_path = self._file("judge", judge)
        judged = read(judge_path) if judge_path.exists() else {}
        ids = [i["id"] for i in sheet["items"]]
        if any(i not in judged for i in ids):
            raise StepError(f"The judge has not scored every translation yet. Run judge{' --fallback' if fallback else ''} first.")
        unscored = [n for n, i in enumerate(ids, start=1) if not is_scored(given["scores"].get(i))]
        if unscored:
            raise StepError("You have not scored these translations yet: " + ", ".join(map(str, unscored)))
        human = {i: human_score(given["scores"][i]) for i in ids}
        left_out = self._left_out()
        items = [i for i in sheet["items"] if i["id"] not in left_out]
        result = decide(items, human, {i: judged[i]["score"] for i in ids}, judge["model"])
        result["left_out"] = left_out
        result["spent_usd"] = {step: round(self.ledger.spent(step), 3) for step in CONFIG["limits_usd"]}
        result["trial_tests"] = digest(self.trial_tests())
        write(self.folder / "human-scores.json", given)
        write(self._file("result", judge), result)
        self._file("report", judge).with_suffix(".md").write_text(report(result, items, human, judged), encoding="utf-8")
        result["report"] = str(self._file("report", judge).with_suffix(".md"))
        return result


# ---- Tests ------------------------------------------------------------------------------------------------------


def cost(model: dict, input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * model["input"] + output_tokens * model["output"]) / 1e6


def paragraphs_of(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def make_test(test_id: str, given: dict) -> dict:
    paragraphs = paragraphs_of(given["source"])
    if not isinstance(given["must_convey"], list) or not isinstance(given["traps"], list):
        raise TypeError("must_convey and traps must be lists")
    return {
        "id": test_id, "difficulty": given["difficulty"], "source": "\n\n".join(paragraphs),
        "must_convey": [str(f) for f in given["must_convey"]], "traps": [str(t) for t in given["traps"]],
        "paragraphs": len(paragraphs),  # counted here, never taken from a model
    }


def check_test(test: dict) -> list[str]:
    problems, words = [], len(test["source"].split())
    if test["difficulty"] not in ("standard", "hard"):
        problems.append("difficulty must be standard or hard")
    if not 50 <= words <= 220:
        problems.append(f"the text has {words} words; it needs about 60 to 200")
    if len(test["must_convey"]) < 2:
        problems.append("it needs at least 2 facts to convey")
    if test["difficulty"] == "hard" and not test["traps"]:
        problems.append("a hard text needs a trap")
    return [f"{test['id']}: {p}" for p in problems]


def parse_batch(output: str, number: int, brief: dict) -> tuple[list[dict], str | None]:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", output.strip())
    try:
        raw = json.loads(text)
        tests = [make_test(f"enbn_{(number - 1) * TESTS_PER_BATCH + i:03}", t) for i, t in enumerate(raw, start=1)]
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        return [], f"the answer was not the list of tests asked for ({type(e).__name__}: {e})."
    if len(tests) != TESTS_PER_BATCH:
        return [], f"the answer had {len(tests)} tests, not {TESTS_PER_BATCH}."
    problems = [p for t in tests for p in check_test(t)]
    hard = sum(t["difficulty"] == "hard" for t in tests)
    if hard != brief["hard"]:
        problems.append(f"it had {hard} hard texts, not {brief['hard']}")
    return ([], "; ".join(problems) + ".") if problems else (tests, None)


def pick_trial_tests(tests: list[dict], count: int) -> list[dict]:
    """Takes turns through the themes, and through standard and hard, so that the trial covers both evenly."""
    batches = [tests[i:i + TESTS_PER_BATCH] for i in range(0, len(tests), TESTS_PER_BATCH)]
    picked, turn = [], 0
    while len(picked) < min(count, len(tests)):
        wanted = "standard" if (turn + turn // len(batches)) % 2 == 0 else "hard"
        left = [t for t in batches[turn % len(batches)] if t not in picked]
        if left:
            picked.append(next((t for t in left if t["difficulty"] == wanted), left[0]))
        turn += 1
    return picked


# ---- The translations to score, and the damaged copies ------------------------------------------------------------

DAMAGE_KINDS = ("missing", "number", "reversed", "foreign", "english")
_DIGITS = "0123456789০১২৩৪৫৬৭৮৯"


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.findall(r"[^।?!\n]+[।?!]", text) if s.strip()]


def damage(kind: str, text: str, source: str, other: str) -> str | None:
    """A copy with one known serious error, or None when this kind doesn't fit the text."""
    sentences = _sentences(text)
    if kind == "missing":
        paragraphs = paragraphs_of(text)
        if len(paragraphs) > 1:
            return "\n\n".join(paragraphs[:-1])
        return re.sub(" {2,}", " ", text.replace(max(sentences, key=len), "", 1)).strip() if len(sentences) > 1 else None
    if kind == "number":
        found = re.search(f"[{_DIGITS}]", text)
        if not found:
            return None
        at = _DIGITS.index(found.group())
        return text[:found.start()] + _DIGITS[at // 10 * 10 + (at % 10 + 3) % 10] + text[found.end():]
    if kind == "reversed":
        # Not after "কি": "তৈরি কি না" (ready or not) means the same without its "না".
        for negative, positive in ((r"(?<!কি) না।", "।"), (r" নেই।", " আছে।")):
            broken, count = re.subn(negative, positive, text, count=1)
            if count:
                return broken
        return None
    if kind == "foreign":
        theirs = _sentences(other)
        return text.replace(max(sentences, key=len), max(theirs, key=len), 1) if sentences and theirs else None
    if kind == "english":
        english = re.findall(r"[^.?!]+[.?!]", source)
        return text.replace(sentences[-1], english[-1].strip(), 1) if sentences and english else None
    raise ValueError(kind)


def build_items(tests: list[dict], translations: dict, damaged: int) -> dict:
    """The real translations and the damaged copies, shuffled, under ids that say nothing about either."""
    shuffle = random.Random()
    sources = {t["id"]: t["source"] for t in tests}
    items = []
    for name, text in translations.items():
        model, test = name.split("|")
        items.append({"model": model, "test": test, "source": sources[test], "translation": text, "damage": None})
    pool, copies, turn, misses = items[:], [], 0, 0
    shuffle.shuffle(pool)
    while len(copies) < damaged:
        kind = DAMAGE_KINDS[turn % len(DAMAGE_KINDS)]
        turn += 1
        for item in pool:
            other = next(i["translation"] for i in items if i["test"] != item["test"])
            broken = damage(kind, item["translation"], item["source"], other)
            if broken and broken != item["translation"]:
                copies.append({**item, "translation": broken, "damage": kind})
                pool.remove(item)
                misses = 0
                break
        else:
            misses += 1
            if misses >= len(DAMAGE_KINDS):
                raise StepError("Too few of the translations could be damaged to check the judge.")
    items += copies
    shuffle.shuffle(items)
    items = [{"id": f"S{n:02}", **i} for n, i in enumerate(items, start=1)]
    return {"sheet": digest(items), "items": items}


# ---- Scores and the decision --------------------------------------------------------------------------------------


def is_scored(answer: dict | None) -> bool:
    return bool(answer) and all(str(answer.get(k, "")) != "" for k in ("meaning", "natural", "details"))


def human_score(answer: dict) -> float:
    """The weights and the cap that the judge is given (translation_en_bn_v1.build_judge_prompt)."""
    score = 0.5 * float(answer["meaning"]) + 0.3 * float(answer["natural"]) + 0.2 * float(answer["details"])
    return round(min(score, 0.5) if answer["serious"] else score, 4)


def judge_of(fallback: bool) -> dict:
    return CONFIG["fallback_judge" if fallback else "judge"]


def decide(items: list[dict], human: dict, judge: dict, judge_model: str) -> dict:
    mark = CONFIG["pass_mark"]
    real, broken = [i for i in items if not i["damage"]], [i for i in items if i["damage"]]
    agreed = sum((human[i["id"]] >= mark) == (judge[i["id"]] >= mark) for i in real)
    caught = sum(judge[i["id"]] < mark for i in broken)
    caught_needed = min(CONFIG["min_damaged_caught"], len(broken))  # with one left out, all the others
    needed = -(-len(real) * round(CONFIG["min_agreement"] * 100) // 100)  # rounded up
    models = {}
    for i in real:
        m = models.setdefault(i["model"], {"tests": 0, "human_passes": 0, "judge_passes": 0, "human_mean": 0.0})
        m["tests"] += 1
        m["human_passes"] += human[i["id"]] >= mark
        m["judge_passes"] += judge[i["id"]] >= mark
        m["human_mean"] += human[i["id"]]
    for m in models.values():
        m["human_mean"] = round(m["human_mean"] / m["tests"], 3)
    return {
        "accepted": agreed >= needed and caught >= caught_needed,
        "judge": judge_model, "agreed": agreed, "real": len(real), "agreement_needed": needed,
        "caught": caught, "damaged": len(broken), "caught_needed": caught_needed,
        "human_missed_damage": [i["id"] for i in broken if human[i["id"]] >= mark],
        "models": models, "decided_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }


def report(result: dict, items: list[dict], human: dict, judged: dict) -> str:
    mark = CONFIG["pass_mark"]
    lines = [
        "# Judge check: English to Bangla", "",
        f"**The judge {result['judge']} is {'ACCEPTED' if result['accepted'] else 'REJECTED'}.**", "",
        f"- Agreed with the person on pass or fail: {result['agreed']} of {result['real']} (needed {result['agreement_needed']})",
        f"- Damaged translations caught: {result['caught']} of {result['damaged']} (needed {result['caught_needed']})",
        "- Counted spending, at most: " + ", ".join(f"{k} ${v:.2f}" for k, v in result["spent_usd"].items()), "",
        "## The models, as the person scored them", "",
        "This few tests can show a clearly weak model. They can't rank close ones.", "",
        "| Model | Passed | Average score | Passed by the judge |", "|---|---|---|---|",
    ]
    for name, m in sorted(result["models"].items(), key=lambda x: (-x[1]["human_passes"], -x[1]["human_mean"])):
        lines.append(f"| {name} | {m['human_passes']} of {m['tests']} | {m['human_mean']:.2f} | {m['judge_passes']} of {m['tests']} |")
    lines += ["", "## Where the judge differed, or missed damage", ""]
    differ = [i for i in items if (judged[i["id"]]["score"] >= mark) != (human[i["id"]] >= mark and not i["damage"])]
    for i in differ:
        what = f"damaged ({i['damage']})" if i["damage"] else i["model"]
        reason = " ".join(str(judged[i["id"]].get("reasoning")).split())
        lines.append(f"- {i['id']}, test {i['test']}, {what}: person {human[i['id']]:.2f}, judge {judged[i['id']]['score']:.2f}. Judge: {reason}")
    if not differ:
        lines.append("Nowhere.")
    for name, why in result["left_out"].items():
        lines += ["", f"Left out of the check: {name}. {why}"]
    if result["human_missed_damage"]:
        lines += ["", "The person also passed these damaged translations, so check whether the damage really mattered: "
                  + ", ".join(result["human_missed_damage"]) + "."]
    return "\n".join(lines) + "\n"


# ---- The outside world --------------------------------------------------------------------------------------------


def provider_key() -> str:
    """From the environment, or typed. Never printed or saved."""
    name = CONFIG["key_variable"]
    if not os.environ.get(name):
        if not sys.stdin.isatty():
            raise StepError(f"Set the environment variable {name} first: there is no keyboard here to ask for the key.")
        print(f"{name} is not set. Paste the OpenRouter key made for this pilot, the one with a $2 credit limit.\n"
              "It stays hidden, and is forgotten when this step ends.")
        key = getpass.getpass("Key: ").strip()
        if not key:
            raise StepError("No key was given, so nothing was run.")
        os.environ[name] = key
    return os.environ[name]


def key_usage_usd() -> float:
    """What the key has spent so far. Refuses a key with no credit limit, because that limit is the one safeguard
    that holds even if this script is wrong."""
    try:
        answer = httpx.get("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {provider_key()}"}, timeout=30.0)
    except httpx.HTTPError as e:
        raise StepError(f"OpenRouter could not be reached to check the key ({type(e).__name__}). Try again.") from None
    if answer.status_code != 200:
        raise StepError(f"OpenRouter did not accept the key (HTTP {answer.status_code}). Check it, or make a new one.")
    status = answer.json()["data"]
    most = sum(CONFIG["limits_usd"].values())
    if status.get("limit") is None or status["limit"] > most + 0.005:
        raise StepError(f"This key can spend more than ${most:.2f}. Make a key for this pilot with a ${most:.2f} credit limit at openrouter.ai/keys.")
    return float(status["usage"])


_app_path: str | None = None


def agentos_app() -> str:
    """Builds AgentOS once. It is expected beside this repository; AGENTOS_HOME names another place."""
    global _app_path
    if _app_path is None:
        home = Path(os.environ.get("AGENTOS_HOME") or HERE.parent.parent / "AgentOS")
        project = home / "src" / "AgentOS.Cli"
        if not project.exists():
            raise StepError(f"AgentOS was not found at {home}. Set AGENTOS_HOME to its folder.")
        built = subprocess.run(
            ["dotnet", "build", str(project), "--nologo", "-v", "q", "-getProperty:TargetPath", "-t:Build"],
            capture_output=True, text=True, encoding="utf-8")
        if built.returncode != 0:
            raise StepError("AgentOS could not be built:\n" + (built.stdout + built.stderr)[-2000:])
        _app_path = built.stdout.strip()
    return _app_path


@contextlib.contextmanager
def utf8_console():
    """Makes a .NET program started from this console write UTF-8. Windows otherwise gives it an old code page, which
    has no Bangla and turns signs such as a degree sign into bytes that are not UTF-8."""
    if sys.platform != "win32":
        yield
        return
    console = ctypes.windll.kernel32
    before = console.GetConsoleOutputCP()
    console.SetConsoleOutputCP(65001)
    try:
        yield
    finally:
        if before:
            console.SetConsoleOutputCP(before)


def why_it_failed(stderr: str) -> str:
    """The lines of AgentOS's report that say why, without the draft, which is saved in full."""
    told = [line.removeprefix("aos: ")[:900] for line in stderr.splitlines()
            if re.match(r"aos: (quality check|its last model call|cost so far|run failed)", line)]
    return "AgentOS did not publish the tests." + "".join(f"\n  {line}" for line in told)


def was_refused(report: str) -> bool:
    """Whether the provider turned the only call down, so that it cost nothing."""
    return bool(re.search(r"for 0 answered model calls; 1 failed attempt ", report) and re.search(r"the provider answered 4\d\d", report))


def run_agentos(brief: str, execution: str, turns: Path | None = None) -> tuple[str, str | None]:
    """Runs the test-writing agents on one brief. Returns their output and None, or the whole failure report
    and why it failed. `turns` is a file of recorded answers to use instead of real models."""
    if turns is None:
        provider_key()
    app = HERE / "app"
    models = ["--turns", str(turns)] if turns else ["--providers", str(app / "providers.json")]
    program = agentos_app()
    with utf8_console():
        ran = subprocess.run(
            ["dotnet", program, "run", "--local", str(app / "TestWriter.aol"), "--offering", "author", "--input", brief,
             *models, "--quality", str(app / "quality.json"), "--execution", execution],
            capture_output=True, text=True, encoding="utf-8", errors="replace")  # a bad byte must not lose the rest
    if ran.returncode != 0:
        return ran.stderr + "\n" + ran.stdout, why_it_failed(ran.stderr)
    found = re.search(r"work write by TestAuthor\noffering [^\n]*\n(.*?)\nevent 1 Execution\.Started", ran.stdout, re.S)
    return (found.group(1), None) if found else (ran.stdout, "the tests were not found in AgentOS's output.")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("write-tests", help="draft the tests (paid)").add_argument(
        "--again", type=int, metavar="BATCH", help="replace one batch, 1 to 6")
    steps.add_parser("use-draft", help="check a draft yourself when its AI review failed").add_argument("file", type=Path)
    steps.add_parser("approve-tests", help="save the tests you approved").add_argument("file", type=Path)
    steps.add_parser("translate", help="make the trial translations (paid)")
    judge = steps.add_parser("judge", help="let the AI judge score them (paid)")
    compare = steps.add_parser("compare", help="accept or reject the judge")
    compare.add_argument("file", type=Path)
    for step in (judge, compare):
        step.add_argument("--fallback", action="store_true", help="use the stronger judge, after the first was rejected")
    args = parser.parse_args(argv)
    try:
        pilot = Pilot(MODELLATTICE / "evals_private" / "translation-pilot")
        if getattr(args, "file", None) and not args.file.exists():
            raise StepError(f"There is no file {args.file}.")
        if args.step == "write-tests":
            print(f"\nOpen this page to approve the tests, and save them there:\n{pilot.write_tests(args.again)}\n"
                  "Then run approve-tests with the saved file.")
        elif args.step == "use-draft":
            page = pilot.use_draft(args.file)
            print(f"\nOpen this page to approve the tests, and save them there:\n{page}" if page
                  else "Added. Other batches are still missing: run write-tests or use-draft for them.")
        elif args.step == "approve-tests":
            count = len(pilot.approve_tests(args.file))
            print(f"Saved {count} approved tests. " + (
                "All the tests are approved now, and ready for the official run." if pilot.judge_accepted()
                else "Next: second_check.py plant." if pilot.trial_is_over() else "Next: translate."))
        elif args.step == "translate":
            print(f"\nOpen this page to score the translations, and save the scores there:\n{pilot.translate()}\n"
                  "The next steps are judge, and then compare with the saved file.")
        elif args.step == "judge":
            print(f"The judge has scored {len(pilot.judge(args.fallback))} translations. Next: compare, with your saved scores.")
        else:
            result = pilot.compare(args.file, args.fallback)
            print(Path(result["report"]).read_text(encoding="utf-8"))
            if result["accepted"]:
                print(f"Open this page to approve the other tests, and save them there:\n{pilot.approval_page()}\n"
                      "Then run approve-tests with the saved file.")
            elif args.fallback:
                print(f"Both judges were rejected. For the second check, approve the other tests on this page:\n{pilot.approval_page()}")
            else:
                print("To try the stronger judge on the same translations, run judge --fallback and then compare --fallback "
                      "with the same scores.")
            return 0 if result["accepted"] else 2
    except StepError as e:
        print(f"\n{e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
