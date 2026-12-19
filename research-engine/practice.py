"""A full practice run of the pilot: no model is called and nothing is spent.

AgentOS really runs the test-writing app, from recorded answers. The translations, the judge and the person are
made up, so the result says nothing about any model. It shows that every step works, and leaves the two pages to look at.
"""
import json
import sys
import tempfile
from pathlib import Path

import pilot
from app.evals.model_client import CompletionResult

FILLER = (
    "The small shop near the station opens before sunrise, and the owner greets every traveller by name. People stop for "
    "tea, share the news and then hurry to their trains. On quiet days the owner sits outside and reads. "
)
# Bangla with a number, a negative and two paragraphs, so that every kind of damage can be made.
BANGLA = "দোকানটি {n}টায় খোলে। মালিক প্রতিটি যাত্রীকে নাম ধরে ডাকেন।\n\nআজ ভিড় ছিল না। তিনি বাইরে বসে পড়ছিলেন।"


def practice_test(number: int, hard: bool) -> dict:
    return {
        "difficulty": "hard" if hard else "standard",
        "source": f"This is practice text number {number}. The shop opens at {number} o'clock. {FILLER}\n\nToday it was not crowded.",
        "must_convey": [f"The shop opens at {number} o'clock", "It was not crowded today"],
        "traps": ["'not crowded' must stay negative", "'by name' means personally"] if hard else [],
        "paragraphs": 2,
    }


def recorded_agentos(folder: Path):
    """Runs the real app with one recorded author answer and one recorded review for each batch."""
    def run(brief: str, execution: str):
        number = int(execution.split("-")[1])
        hard = pilot.CONFIG["briefs"][number - 1]["hard"]
        tests = [practice_test((number - 1) * 5 + i + 1, i >= 5 - hard) for i in range(5)]
        turns = folder / "recorded" / f"turns-{number}.json"
        pilot.write(turns, {"workItems": {
            "write": [{"content": json.dumps(tests, ensure_ascii=False)}],
            "write#gate:TestQuality:1": [{"content": json.dumps({"score": 0.9, "confidence": 0.9, "rationale": "Practice."})}],
        }})
        return pilot.run_agentos(brief, execution, turns)
    return run


class PracticeClient:
    """Translates every text the same way, and as a judge passes only an undamaged translation."""

    def __init__(self, model: str):
        self.model = model

    def complete(self, system, user, max_tokens=1024, timeout=60.0):
        if self.model in (pilot.judge_of(False)["model"], pilot.judge_of(True)["model"]):
            answer = user.split("Candidate translation to grade:\n")[1].split("\n\nGrading rubric")[0]
            good = answer in {BANGLA.format(n=n) for n in range(1, 31)} and f"at {answer.split('টি ')[1].split('টায়')[0]} o'clock" in user
            text = json.dumps({"score": 0.9 if good else 0.3, "reasoning": "Practice."})
        else:
            text = BANGLA.format(n=user.split("number ")[1].split(".")[0])
        return CompletionResult(text=text, prompt_tokens=800, completion_tokens=900, latency_ms=1, finish_reason="stop")


def approve_all(run: pilot.Pilot) -> Path:
    tests = run.tests_to_approve()
    path = run.folder / "practice-approved.json"
    pilot.write(path, {"sheet": pilot.digest(tests), "tests": [{**t, "approved": True} for t in tests]})
    return path


def score_all(run: pilot.Pilot) -> Path:
    sheet = pilot.read(run.folder / "items.json")
    path = run.folder / "practice-scores.json"
    pilot.write(path, {"sheet": sheet["sheet"], "scores": {
        i["id"]: {"meaning": "1", "natural": "0.75", "details": "1", "serious": bool(i["damage"])} for i in sheet["items"]}})
    return path


def new_practice(folder: Path) -> pilot.Pilot:
    return pilot.Pilot(folder, client_for=PracticeClient, agentos=recorded_agentos(folder), key_usage=lambda: 0.0)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    folder = Path(tempfile.mkdtemp(prefix="translation-practice-"))
    run = new_practice(folder)
    run.write_tests()
    run.approve_tests(approve_all(run))
    run.translate()
    run.judge()
    result = run.compare(score_all(run))
    run.approval_page()
    run.approve_tests(approve_all(run))
    print("\nPRACTICE: the numbers below are made up, and nothing was spent.\n")
    print(Path(result["report"]).read_text(encoding="utf-8"))
    print(f"The two pages, with practice texts, are in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
