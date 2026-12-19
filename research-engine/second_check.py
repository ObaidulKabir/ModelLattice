"""The second judge check (DESIGN.md, section 11), one step at a time. It follows pilot.py, once both judges were rejected
and the other 20 tests are approved.

    plant      three models translate the 20 tests, and 30 mistakes are put in, for you to confirm on a page (paid)
    confirm    saves which of them are real mistakes
    judge      the AI judge scores them, and your 40 translations again                                      (paid)
    compare    accepts or rejects the judge

Every step keeps what it finished: run it again to carry on after a failure.
"""
import argparse
import collections
import datetime as dt
import random
import re
import sys
from pathlib import Path

import pages
import pilot
from pilot import CONFIG, MODELLATTICE, StepError, profile, read, scorers, write

RULES = CONFIG["second_check"]
KINDS = {
    "reversed": "the meaning was reversed", "missing": "a part was taken out", "number": "a number was changed",
    "foreign": "a sentence was swapped for one from another text", "english": "a sentence was left in English",
}

# ---- Planting mistakes ------------------------------------------------------------------------------------------
#
# Each function lists the changes that fit a text, as (start, end, new text). A person confirms every change that is
# used, so these rules only have to be right most of the time.

_YA = "(?:\u09af\u09bc|\u09df)"  # the letter in "হয়", which Unicode can write in two ways
_QUOTES = re.compile("[\"'“”‘’]")

# A negative at the end of a sentence, and the same sentence without it. "কি না" (whether or not) is left alone.
_REMOVE = [(re.compile(p + "(?=।)"), new) for p, new in (
    (r"(?<!কি) না", ""), (f" ন{_YA}", ""), (r"(?<= )নেই", "আছে"), (f"(?<= )হ{_YA}নি", "হয়েছে"),
    (r"করেননি", "করেছেন"), (r"করেনি", "করেছে"),
)]
# A verb at the end of a sentence, and its negative.
_ADD = [(re.compile("(?<= )" + p + "(?=।)"), new) for p, new in (
    (f"হ{_YA}েছে", "হয়নি"), (f"হ{_YA}েছিল", "হয়নি"), (f"হ{_YA}েছেন", "হননি"), (f"(?:র{_YA}েছে|আছে|আছেন)", "নেই"),
    (r"(করে|বলে|দেখে)(?:ছেন|ছিলেন)", r"\1ননি"), (r"(করে|বলে|দেখে)(?:ছে|ছিল)", r"\1নি"),
    (f"(\\S*(?:বেন|বে|তেন|চ্ছেন|চ্ছে)|[^ ।]*(?:করছেন|করছে|করলেন|বললেন|দিলেন|নিলেন)|ছিলেন|ছিল|করেন|করে|পারেন|পারে|থাকেন|থাকে|"
     f"বলেন|দেন|নেন|চান|হ{_YA}|যা{_YA}|দে{_YA}|নে{_YA}|চা{_YA}|করল|বলল|দিল|নিল|গেল|হলো|হল)", r"\1 না"),
)]


def _spans(text: str) -> list[tuple[int, int]]:
    """Whole Bangla sentences outside quotations, of at least four words."""
    return [m.span() for m in re.finditer(r"[^।?!\n]+।", text) if len(m.group().split()) >= 4 and not _QUOTES.search(m.group())]


def changes(kind: str, text: str, source: str, others: list[str]) -> list[tuple[int, int, str]]:
    spans = _spans(text)
    if kind == "reversed":
        for rules, skip in ((_REMOVE, None), (_ADD, re.compile(f"(?:(?<= )(?:না|নেই|ন{_YA})|(?<!তি)(?<!যি)(?<!উ)(?<!ই)নি)(?=[ ।,])"))):
            found = [(a + m.start(), a + m.end(), m.expand(new)) for a, b in spans for p, new in rules
                     for m in p.finditer(text[a:b]) if not (skip and skip.search(text[a:b]))]
            if found:
                return found
        return []
    if kind == "missing":
        paragraph = text.rfind("\n\n")
        alone = [(a, b) for a, b in spans if text[text.rfind("\n", 0, a) + 1:b].strip() == text[a:b].strip()
                 and text[b:b + 1] in ("", "\n")]
        return [(a, b, "") for a, b in spans if (a, b) not in alone] + ([(paragraph, len(text), "")] if paragraph > 0 else [])
    if kind == "number":
        found = []
        for m in re.finditer("[0-9০-৯]+", text):
            if m.start() == 0 or text[m.start() - 1] == "\n":
                continue  # the number of a list item
            at = pilot._DIGITS.index(m.group()[0])
            new = (at % 10 + 3) % 10 or 4
            found.append((m.start(), m.start() + 1, pilot._DIGITS[at // 10 * 10 + new]))
        return found
    if kind == "foreign":
        theirs = [t[a:b].strip() for t in others for a, b in (m.span() for m in re.finditer(r"[^।?!\n]+।", t))
                  if len(t[a:b].split()) >= 3 and not _QUOTES.search(t[a:b]) and t[a:b].strip() not in text]
        return [(a, b, " " * (text[a] == " ") + random.choice(theirs)) for a, b in spans] if theirs else []
    if kind == "english":
        last = re.split(r"(?<!Mr\.)(?<!Ms\.)(?<!Dr\.)(?<!Mrs\.)(?<!Ltd\.)(?<=[.?!])\s+", source.strip())[-1]
        if len(last.split()) < 5 or not last.endswith(".") or _QUOTES.search(last) or not spans or spans[-1][1] != len(text.rstrip()):
            return []
        a, b = spans[-1]
        return [(a, b, " " * (text[a] == " ") + last)]
    raise ValueError(kind)


def make_change(text: str, change: tuple[int, int, str]) -> dict:
    """The changed text, with the part that changed before and after, for a person to compare."""
    start, end, new = change
    left = max(text.rfind(c, 0, start) for c in "।?!\n") + 1
    right = min([i for i in (text.find(c, max(end - 1, start)) for c in "।?!\n") if i >= 0] or [len(text) - 1]) + 1
    right = max(right, end)
    changed = re.sub(r"(^|\n) +", r"\1", text[:start] + new + text[end:]).strip()
    after = (text[left:start] + new + text[end:right]).strip()
    return {"translation": changed, "before": text[left:right].strip(), "after": after or "(left out)"}


def choose(wanted: dict, tests: list[dict], translations: dict, earlier: list[dict]) -> list[dict]:
    """One change in each translation at most, spread over as many tests as possible."""
    sources = {t["id"]: t["source"] for t in tests}
    used, chosen = {(i["model"], i["test"]) for i in earlier}, []
    for kind, count in wanted.items():
        for _ in range(count):
            pool = [tuple(name.split("|")) for name in translations if tuple(name.split("|")) not in used]
            random.shuffle(pool)
            same = collections.Counter(i["test"] for i in earlier + chosen if i["kind"] == kind)
            every = collections.Counter(i["test"] for i in earlier + chosen)
            for model, test in sorted(pool, key=lambda p: (same[p[1]], every[p[1]])):
                text = translations[f"{model}|{test}"]
                fits = changes(kind, text, sources[test], [v for k, v in translations.items() if not k.endswith("|" + test)])
                if fits:
                    used.add((model, test))
                    chosen.append({"id": f"P{len(earlier) + len(chosen) + 1:02}", "kind": kind, "model": model, "test": test,
                                   "source": sources[test], **make_change(text, random.choice(fits)), "real": None})
                    break
            else:
                raise StepError(f"Too few translations fit a mistake of the kind '{kind}'.")
    return chosen


# ---- The steps --------------------------------------------------------------------------------------------------


class SecondCheck:
    def __init__(self, run: pilot.Pilot):
        self.run, self.judge_model = run, pilot.judge_of(True)
        self.planted_path = run.folder / "second-planted.json"
        self.judged_path = run._file("judge-second", self.judge_model)

    def plant(self) -> Path:
        if not self.run.trial_is_over() or any(read(self.run._file("result", pilot.judge_of(f)))["accepted"] for f in (False, True)
                                               if self.run._file("result", pilot.judge_of(f)).exists()):
            raise StepError("The second check is only for when both judges of the first check were rejected.")
        tests = self.run.other_tests()
        models = [c for c in CONFIG["candidates"] if c["model"] in RULES["translators"]]
        calls = [(f"{m['model']}|{t['id']}", m, profile.SYSTEM_PROMPT, t["source"]) for t in tests for m in models]
        path = self._translations()
        # The translations are only texts to put mistakes in, so a few that failed are not worth another paid run.
        enough = lambda: path.exists() and len(read(path)) >= 0.9 * len(calls)  # noqa: E731
        if not enough():
            try:
                self.run._call_all("translate", path, calls, lambda text: text.strip() or None, profile.MAX_TOKENS)
            except StepError:
                if not enough():
                    raise
        done = read(path)
        if not self.planted_path.exists():
            write(self.planted_path, choose(RULES["planted"], tests, done, []))
        return self._page()

    def confirm(self, answers: Path) -> Path | None:
        """Saves the person's decisions. Returns a page with replacements if too few real mistakes are left."""
        if self.judged_path.exists():
            raise StepError("The judge has already scored these, so they can't change now.")
        items, given = self._planted(), read(answers)
        waiting = [i for i in items if i["real"] is None]
        if not waiting or given.get("sheet") != pilot.digest(waiting):
            raise StepError("That file belongs to another page. Save it again from the newest confirm-mistakes.html.")
        for i in waiting:
            if given["answers"].get(i["id"]) not in (True, False):
                raise StepError(f"{i['id']} is not decided yet.")
            i["real"] = given["answers"][i["id"]]
        if not self._enough(items):
            kept = collections.Counter(i["kind"] for i in items if i["real"])
            short = {kind: count - kept[kind] for kind, count in RULES["planted"].items() if count > kept[kind]}
            items += choose(short, self.run.other_tests(), read(self._translations()), items)
        write(self.planted_path, items)
        return self._page() if any(i["real"] is None for i in items) else None

    def judge(self) -> dict:
        items = self._ready()
        tests = {t["id"]: t for t in self.run.trial_tests() + self.run.other_tests()}
        calls = [(i["id"], self.judge_model, scorers.JUDGE_SYSTEM_PROMPT, profile.build_judge_prompt(tests[i["test"]], i["translation"]))
                 for i in self._real() + items]
        return self.run.score_all(self.judged_path, calls)

    def compare(self, count_unanswered: bool = False) -> dict:
        planted, real = self._ready(), self._real()
        judged = read(self.judged_path) if self.judged_path.exists() else {}
        unanswered = [i["id"] for i in real + planted if i["id"] not in judged]
        if unanswered and not (count_unanswered and judged):
            raise StepError("The judge has not scored these yet: " + ", ".join(unanswered) + ". Run judge again. If it still can't, "
                            "compare --count-unanswered counts each as a miss.")
        given = read(self.run.folder / "human-scores.json")["scores"]
        human = {i["id"]: pilot.human_score(given[i["id"]]) for i in real}
        result = decide(real, planted, human, {k: v["score"] for k, v in judged.items()})
        result |= {"judge": self.judge_model["model"], "spent_usd": round(self.run.ledger.spent("trial"), 3),
                   "judge_prompt": pilot.digest(profile.build_judge_prompt(profile.TASKS[0], "")),
                   "decided_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        write(self.run._file("result-second", self.judge_model), result)
        path = self.run._file("report-second", self.judge_model).with_suffix(".md")
        path.write_text(report(result, real, planted, human, judged), encoding="utf-8")
        return {**result, "report": str(path)}

    def _translations(self) -> Path:
        return self.run.folder / "second-translations.json"

    def _planted(self) -> list[dict]:
        if not self.planted_path.exists():
            raise StepError("No mistakes are planted yet. Run plant first.")
        return read(self.planted_path)

    def _real(self) -> list[dict]:
        return [i for i in self.run._sheet()["items"] if not i["damage"]]

    def _enough(self, items: list[dict]) -> bool:
        real = [i["kind"] for i in items if i["real"]]
        return len(real) >= RULES["min_planted"] and real.count("reversed") >= RULES["min_reversed"]

    def _ready(self) -> list[dict]:
        items = self._planted()
        if any(i["real"] is None for i in items) or not self._enough(items):
            raise StepError("The planted mistakes are not all confirmed yet. Decide them on confirm-mistakes.html, then run confirm.")
        return [i for i in items if i["real"]]

    def _page(self) -> Path:
        waiting = [i for i in self._planted() if i["real"] is None]
        if not waiting:
            raise StepError("Every planted mistake is already decided. Next: judge.")
        page = self.run.folder / "confirm-mistakes.html"
        rows = [{**{k: i[k] for k in ("id", "before", "after", "source")}, "what": KINDS[i["kind"]]} for i in waiting]
        page.write_text(pages.confirm_page(pilot.digest(waiting), rows), encoding="utf-8")
        return page


def decide(real: list[dict], planted: list[dict], human: dict, judge: dict) -> dict:
    """The rule in DESIGN.md 11.4. A missing answer counts as a disagreement or a miss."""
    mark = CONFIG["pass_mark"]
    agreed = sum(i["id"] in judge and (human[i["id"]] >= mark) == (judge[i["id"]] >= mark) for i in real)
    missed = [i for i in planted if judge.get(i["id"], 1.0) >= mark]
    reversed_missed = sum(i["kind"] == "reversed" for i in missed)
    needed = -(-len(real) * round(RULES["min_agreement"] * 100) // 100)
    allowed = len(planted) // 10
    return {
        "accepted": agreed >= needed and len(missed) <= allowed and reversed_missed <= RULES["max_reversed_missed"],
        "agreed": agreed, "real": len(real), "agreement_needed": needed,
        "planted": len(planted), "missed": [i["id"] for i in missed], "missed_allowed": allowed,
        "reversed": sum(i["kind"] == "reversed" for i in planted), "reversed_missed": reversed_missed,
        "reversed_missed_allowed": RULES["max_reversed_missed"],
    }


def report(result: dict, real: list[dict], planted: list[dict], human: dict, judged: dict) -> str:
    mark = CONFIG["pass_mark"]

    def said(i):
        answer = judged.get(i["id"])
        return f"{answer['score']:.2f}. Judge: {' '.join(str(answer.get('reasoning')).split())}" if answer else "no answer"

    lines = [
        "# Second judge check: English to Bangla", "",
        f"**The judge {result['judge']} is {'ACCEPTED' if result['accepted'] else 'REJECTED'}.**", "",
        f"- Agreed with the person on pass or fail: {result['agreed']} of {result['real']} (needed {result['agreement_needed']})",
        f"- Planted mistakes missed: {len(result['missed'])} of {result['planted']} (allowed {result['missed_allowed']})",
        f"- Reversed meanings missed: {result['reversed_missed']} of {result['reversed']} (allowed {result['reversed_missed_allowed']})",
        f"- Counted trial spending, at most: ${result['spent_usd']:.2f}", "",
        "## Planted mistakes it missed", "",
    ]
    lines += [f"- {i['id']}, {KINDS[i['kind']]}: {said(i)}" for i in planted if i["id"] in result["missed"]] or ["None."]
    lines += ["", "## Where it disagreed with the person", ""]
    differ = [i for i in real if i["id"] not in judged or (judged[i["id"]]["score"] >= mark) != (human[i["id"]] >= mark)]
    lines += [f"- {i['id']}, test {i['test']}, {i['model']}: person {human[i['id']]:.2f}, judge {said(i)}" for i in differ] or ["Nowhere."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("plant", help="translate the other tests and plant mistakes (paid)")
    steps.add_parser("confirm", help="save which mistakes are real").add_argument("file", type=Path)
    steps.add_parser("judge", help="let the AI judge score everything (paid)")
    steps.add_parser("compare", help="accept or reject the judge").add_argument(
        "--count-unanswered", action="store_true", help="count each translation the judge can't score as a miss")
    args = parser.parse_args(argv)
    check = SecondCheck(pilot.Pilot(MODELLATTICE / "evals_private" / "translation-pilot"))
    try:
        if args.step == "plant":
            print(f"\nOpen this page to confirm the mistakes, and save your answers there:\n{check.plant()}\nThen run confirm with the saved file.")
        elif args.step == "confirm":
            if not args.file.exists():
                raise StepError(f"There is no file {args.file}.")
            page = check.confirm(args.file)
            print(f"Saved. Too few real mistakes are left, so new ones were planted. Decide them here:\n{page}" if page else "Saved. Next: judge.")
        elif args.step == "judge":
            print(f"The judge has scored {len(check.judge())} translations. Next: compare.")
        else:
            result = check.compare(args.count_unanswered)
            print(Path(result["report"]).read_text(encoding="utf-8"))
            return 0 if result["accepted"] else 2
    except StepError as e:
        print(f"\n{e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
