"""No test here calls a model or spends anything."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pilot  # noqa: E402
import practice  # noqa: E402
import second_check  # noqa: E402
from app.evals.model_client import CompletionResult  # noqa: E402
from test_pilot import run, translated  # noqa: E402,F401


class Lenient(practice.PracticeClient):
    """A judge that passes everything, so that the first check rejects it."""

    def complete(self, system, user, max_tokens=1024, timeout=60.0):
        return CompletionResult('{"score": 1.0, "reasoning": ""}', 800, 900, 1, finish_reason="stop")


@pytest.fixture()
def check(translated):  # noqa: F811
    translated._client_for = Lenient
    for fallback in (False, True):
        translated.judge(fallback)
        assert not translated.compare(practice.score_all(translated), fallback)["accepted"]
    translated._client_for = practice.PracticeClient
    return second_check.SecondCheck(translated)


@pytest.fixture()
def planted(check):
    check.run.approve_tests(practice.approve_all(check.run))
    check.plant()
    return check


def decide_all(check, not_mistakes=()):
    waiting = [i for i in check._planted() if i["real"] is None]
    path = check.run.folder / "answers.json"
    pilot.write(path, {"sheet": pilot.digest(waiting), "answers": {i["id"]: i["id"] not in not_mistakes for i in waiting}})
    return path


def test_the_whole_second_check_accepts_a_good_judge(planted):
    items = planted._planted()
    assert len(items) == 30 and len({(i["model"], i["test"]) for i in items}) == 30
    assert not {i["test"] for i in items} & {t["id"] for t in planted.run.trial_tests()}
    assert planted.confirm(decide_all(planted)) is None
    assert len(planted.judge()) == 70
    result = planted.compare()
    assert result["accepted"] and (result["agreed"], result["missed"], result["reversed"]) == (40, [], 12)
    assert planted.run.judge_accepted()


def test_it_waits_for_the_other_tests_and_for_two_rejections(check, run, tmp_path):  # noqa: F811
    assert len(check.run.tests_to_approve()) == 20
    with pytest.raises(pilot.StepError, match="not approved yet"):
        check.plant()
    (check.run._file("result", pilot.judge_of(True))).unlink()
    with pytest.raises(pilot.StepError, match="both judges"):
        check.plant()


def test_the_tests_cannot_change_once_they_are_translated(planted):
    with pytest.raises(pilot.StepError, match="can't change"):
        planted.run.approve_tests(practice.approve_all(planted.run))


def test_a_lenient_judge_is_rejected_again(planted):
    planted.confirm(decide_all(planted))
    planted.run._client_for = Lenient
    planted.judge()
    assert not planted.compare()["accepted"]


def test_changes_that_are_not_mistakes_are_replaced_and_never_judged(planted):
    wrong = [i["id"] for i in planted._planted() if i["kind"] == "reversed"][:3]
    assert planted.confirm(decide_all(planted, wrong)) is not None  # 27 left, but only 9 reversals
    with pytest.raises(pilot.StepError, match="not all confirmed"):
        planted.judge()
    assert planted.confirm(decide_all(planted)) is None
    ready = planted._ready()
    assert len(ready) == 30 and not set(wrong) & {i["id"] for i in ready}
    planted.judge()
    with pytest.raises(pilot.StepError, match="already scored"):
        planted.confirm(decide_all(planted))


def test_a_few_rejected_changes_need_no_replacement(planted):
    assert planted.confirm(decide_all(planted, [planted._planted()[0]["id"]])) is None
    assert len(planted._ready()) == 29


def test_an_old_page_is_refused(planted):
    old = pilot.read(decide_all(planted)) | {"sheet": "old"}
    path = planted.run.folder / "old.json"
    pilot.write(path, old)
    with pytest.raises(pilot.StepError, match="another page"):
        planted.confirm(path)


def test_a_missing_answer_stops_the_comparison_or_counts_as_a_miss(planted):
    planted.confirm(decide_all(planted))
    planted.judge()
    judged = pilot.read(planted.judged_path)
    del judged["P01"], judged[planted._real()[0]["id"]]
    pilot.write(planted.judged_path, judged)
    with pytest.raises(pilot.StepError, match="P01"):
        planted.compare()
    result = planted.compare(count_unanswered=True)
    assert result["missed"] == ["P01"] and result["agreed"] == 39


@pytest.mark.parametrize("agree,missed,missed_reversed,total,accepted", [
    (36, 3, 1, 30, True), (35, 0, 0, 30, False), (40, 4, 0, 30, False), (40, 2, 2, 30, False),
    (40, 2, 1, 29, True), (40, 3, 0, 29, False)])
def test_the_rule(agree, missed, missed_reversed, total, accepted):
    real = [{"id": f"S{i}"} for i in range(40)]
    planted = [{"id": f"P{i}", "kind": "reversed" if i < 12 else "number"} for i in range(total)]
    wrong = {f"P{i}" for i in range(missed_reversed)} | {f"P{12 + i}" for i in range(missed - missed_reversed)}
    judge = {f"S{i}": 0.9 if i < agree else 0.1 for i in range(40)} | {i["id"]: 0.9 if i["id"] in wrong else 0.2 for i in planted}
    assert second_check.decide(real, planted, {f"S{i}": 0.9 for i in range(40)}, judge)["accepted"] is accepted


@pytest.mark.parametrize("before,after", [
    ("তিনি কাল সকালে এখানে আসবেন।", "তিনি কাল সকালে এখানে আসবেন না।"),
    ("তিনি কাল সকালে এখানে আসবেন না।", "তিনি কাল সকালে এখানে আসবেন।"),
    ("এই কাজের জন্য টাকা দেওয়া হয়েছে।", "এই কাজের জন্য টাকা দেওয়া হয়নি।"),
    ("তিনি গতকাল সব কাজ শেষ করেছেন।", "তিনি গতকাল সব কাজ শেষ করেননি।"),
    ("তার কাছে এখন কোনো টাকা নেই।", "তার কাছে এখন কোনো টাকা আছে।")])
def test_reversals(before, after):
    found = second_check.changes("reversed", before, "x.", [])
    assert [second_check.make_change(before, c)["translation"] for c in found] == [after]


@pytest.mark.parametrize("text", ["সে জানতে চাইল রাতের রান্না হয়েছে কি না।", "তিনি বললেন, “আমি কাল সকালে আসব না।”"])
def test_whether_or_not_and_quotations_are_left_alone(text):
    assert second_check.changes("reversed", text, "x.", []) == []


def test_a_list_number_is_not_changed_and_titles_do_not_split_a_sentence():
    assert second_check.changes("number", "তালিকা\n1. প্রথম কাজ", "x.", []) == []
    text = "তিনি কাল সকালে এখানে আসবেন।"
    assert second_check.changes("english", text, "Hello there. Then Mr. Karim came here late.", [])[0][2] == "Then Mr. Karim came here late."


def test_the_confirm_page_shows_only_what_is_needed(planted):
    page = (planted.run.folder / "confirm-mistakes.html").read_text(encoding="utf-8")
    assert page.count('"before"') == 30 and '"model"' not in page


def test_a_call_waits_for_room_under_the_limit_instead_of_stopping(planted, monkeypatch):
    planted.confirm(decide_all(planted))
    spent = planted.run.ledger.spent("trial")
    each = pilot.cost(pilot.judge_of(True), 800, 900)
    # Room for the true cost of all 70 and one worst case, but not for four worst cases at once.
    monkeypatch.setitem(pilot.CONFIG["limits_usd"], "trial", spent + 70 * each + 0.06)
    assert len(planted.judge()) == 70
    assert planted.run.ledger.spent("trial") <= pilot.CONFIG["limits_usd"]["trial"]


def test_the_judge_is_told_about_lost_negatives():
    assert "never treat it as only a grammar fault" in pilot.profile.build_judge_prompt(pilot.profile.TASKS[0], "x").lower()


@pytest.mark.parametrize("failing,planted_anyway", [(1, True), (20, False)])
def test_a_few_failed_translations_do_not_stop_the_planting(check, failing, planted_anyway):
    check.run.approve_tests(practice.approve_all(check.run))
    left = [failing]

    class Cut(practice.PracticeClient):
        def complete(self, system, user, max_tokens=1024, timeout=60.0):
            left[0] -= 1
            if left[0] >= 0:
                return CompletionResult("", 800, max_tokens, 1, finish_reason="length")
            return super().complete(system, user, max_tokens, timeout)

    check.run._client_for = Cut
    if planted_anyway:
        check.plant()
        assert len(check._planted()) == 30
    else:
        with pytest.raises(pilot.StepError, match="failed"):
            check.plant()
        assert not check.planted_path.exists()
