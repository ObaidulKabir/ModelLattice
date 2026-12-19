"""No test here calls a model or spends anything."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pilot  # noqa: E402
import practice  # noqa: E402
from app.evals.model_client import CompletionResult  # noqa: E402


def fake_agentos(brief, execution):
    number = int(execution.split("-")[1])
    hard = pilot.CONFIG["briefs"][number - 1]["hard"]
    return json.dumps([practice.practice_test((number - 1) * 5 + i + 1, i >= 5 - hard) for i in range(5)]), None


@pytest.fixture()
def run(tmp_path):
    return pilot.Pilot(tmp_path, client_for=practice.PracticeClient, agentos=fake_agentos, key_usage=lambda: 0.0)


@pytest.fixture()
def translated(run):
    run.write_tests()
    run.approve_tests(practice.approve_all(run))
    run.translate()
    return run


def test_the_whole_pilot_accepts_a_judge_that_agrees(translated):
    translated.judge()
    result = translated.compare(practice.score_all(translated))
    assert result["accepted"] and (result["agreed"], result["real"], result["caught"], result["damaged"]) == (40, 40, 8, 8)
    assert not (translated.folder / "translation_en_bn_v2.json").exists()
    assert len(translated.approve_tests(practice.approve_all(translated))) == 20
    bank = pilot.read(translated.folder / "translation_en_bn_v2.json")["tasks"]
    assert [t["id"] for t in bank] == [f"enbn_{n:03}" for n in range(1, 31)]


def test_agentos_really_runs_the_app_with_recorded_answers(tmp_path):
    output, problem = practice.recorded_agentos(tmp_path)("theme", "tests-1-x")
    assert problem is None
    assert pilot.parse_batch(output, 1, pilot.CONFIG["briefs"][0])[1] is None


def test_the_scoring_page_hides_the_models_and_the_damage(translated):
    page = (translated.folder / "score-translations.html").read_text(encoding="utf-8")
    for model in pilot.CONFIG["candidates"]:
        assert model["model"] not in page and model["model"].split("/")[1] not in page
    assert '"damage"' not in page and '"model"' not in page


def test_the_trial_is_balanced(translated):
    picked = translated.trial_tests()
    assert len({t["id"] for t in picked}) == 10
    assert sum(t["difficulty"] == "hard" for t in picked) == 5
    assert {(int(t["id"][-3:]) - 1) // 5 for t in picked} == set(range(6))


@pytest.mark.parametrize("agree,caught,accepted", [(32, 7, True), (31, 8, False), (40, 6, False)])
def test_the_judge_needs_both_agreement_and_caught_damage(agree, caught, accepted):
    items = [{"id": f"r{i}", "model": "m", "test": "t", "damage": None} for i in range(40)]
    items += [{"id": f"d{i}", "model": "m", "test": "t", "damage": "number"} for i in range(8)]
    human = {i["id"]: 0.4 if i["damage"] else 0.9 for i in items}
    judge = {f"r{i}": 0.9 if i < agree else 0.2 for i in range(40)} | {f"d{i}": 0.2 if i < caught else 0.9 for i in range(8)}
    result = pilot.decide(items, human, judge, "j")
    assert (result["agreed"], result["caught"], result["accepted"]) == (agree, caught, accepted)


def test_the_pass_mark_itself_passes_and_a_serious_error_always_fails():
    answer = {"meaning": "0.75", "natural": "0.75", "details": "0.5", "serious": False}
    assert pilot.human_score({"meaning": "1", "natural": "0", "details": "1", "serious": False}) >= pilot.CONFIG["pass_mark"]
    assert pilot.human_score(answer) == 0.7 >= pilot.CONFIG["pass_mark"]
    assert pilot.human_score({"meaning": "1", "natural": "1", "details": "1", "serious": True}) == 0.5


@pytest.mark.parametrize("kind", pilot.DAMAGE_KINDS)
def test_every_kind_of_damage_changes_the_text(kind):
    text = practice.BANGLA.format(n=7)
    broken = pilot.damage(kind, text, "First. Last one here.", "অন্য একটি অনেক বড় বাক্য এখানে আছে।")
    assert broken and broken != text
    assert pilot.damage("number", "কোনো সংখ্যা নেই।", "x.", "y") is None


def test_a_reversed_copy_loses_its_negative():
    assert pilot.damage("reversed", "সে যায় না।", "He does not go.", "") == "সে যায়।"


def test_spending_stops_at_the_limit_and_finished_work_is_kept(translated, monkeypatch):
    monkeypatch.setitem(pilot.CONFIG["limits_usd"], "trial", translated.ledger.spent("trial") + 0.01)
    with pytest.raises(pilot.StepError, match="Stopped before spending more"):
        translated.judge()
    done = len(pilot.read(translated._file("judge", pilot.judge_of(False))))
    assert 0 < done < 48
    assert translated.ledger.spent("trial") <= pilot.CONFIG["limits_usd"]["trial"]
    monkeypatch.setitem(pilot.CONFIG["limits_usd"], "trial", 5.0)
    assert len(translated.judge()) == 48


def test_a_failed_call_is_retried_alone_and_stays_counted(run):
    run.write_tests()
    run.approve_tests(practice.approve_all(run))
    made, broken = [], [True]

    class Flaky(practice.PracticeClient):
        def complete(self, system, user, **options):
            made.append(self.model)
            if broken and "gemini" in self.model:
                broken.clear()
                return CompletionResult("", None, None, 1, error="timed out")
            return super().complete(system, user, **options)

    run._client_for = Flaky
    with pytest.raises(pilot.StepError, match="1 call"):
        run.translate()
    unsettled = [e for e in run.ledger.entries.values() if e["step"] == "trial" and not e["settled"]]
    assert len(unsettled) == 1 and unsettled[0]["usd"] > 0.015
    run.translate()
    assert len(made) == 41


def test_the_fallback_judge_runs_only_after_the_first_is_rejected_and_reuses_the_scores(translated):
    first, second = pilot.judge_of(False)["model"], pilot.judge_of(True)["model"]

    class FirstPassesEverything(practice.PracticeClient):
        def complete(self, system, user, **options):
            if self.model == first:
                return CompletionResult('{"score": 1.0, "reasoning": "Fine."}', 900, 100, 1)
            return super().complete(system, user, **options)

    translated._client_for = FirstPassesEverything
    scores = practice.score_all(translated)
    with pytest.raises(pilot.StepError, match="before it"):
        translated.judge(fallback=True)
    translated.judge()
    rejected = translated.compare(scores)
    assert (rejected["accepted"], rejected["judge"], rejected["caught"]) == (False, first, 0)
    with pytest.raises(pilot.StepError, match="judge --fallback first"):
        translated.compare(scores, fallback=True)
    translated.judge(fallback=True)
    accepted = translated.compare(scores, fallback=True)
    assert (accepted["accepted"], accepted["judge"], accepted["caught"]) == (True, second, 8)
    assert pilot.read(translated._file("result", pilot.judge_of(False)))["accepted"] is False


def test_the_fallback_judge_is_refused_when_the_first_was_accepted(translated):
    translated.judge()
    translated.compare(practice.score_all(translated))
    with pytest.raises(pilot.StepError, match="isn't needed"):
        translated.judge(fallback=True)


def test_no_judge_or_author_shares_a_developer_with_a_tested_model():
    tested = {c["model"].split("/")[0] for c in pilot.CONFIG["candidates"]}
    app = json.loads((pilot.HERE / "app" / "providers.json").read_text(encoding="utf-8"))["offerings"]
    others = [pilot.judge_of(False)["model"], pilot.judge_of(True)["model"], app["author"]["modelId"], app["reviewer"]["modelId"]]
    assert not tested & {o.split("/")[0] for o in others}


def test_counted_spending_survives_a_restart(translated):
    assert pilot.Ledger(translated.folder / "spending.json").spent("trial") == translated.ledger.spent("trial") > 0


def test_a_batch_is_counted_at_its_real_cost_when_the_key_shows_it(tmp_path):
    usage = iter([1.0, 1.04, 1.08, 1.08, 1.2, 1.25, 1.3])
    run = pilot.Pilot(tmp_path, agentos=fake_agentos, key_usage=lambda: next(usage))
    run.write_tests()
    assert run.ledger.spent("write") == pytest.approx(0.30)  # the third showed nothing at first: it is in the fourth's rise
    late = pilot.Pilot(tmp_path / "late", agentos=fake_agentos, key_usage=lambda: 1.0)
    late.write_tests()
    assert late.ledger.spent("write") == pytest.approx(0.90)  # nothing ever showed, so every batch keeps its ceiling


def test_a_refused_batch_costs_nothing_but_a_cut_off_one_stays_counted(tmp_path):
    refused = ("aos: its last model call failed 1 time: the provider answered 400: no.\n"
               "aos: cost so far: 0 USD for 0 answered model calls; 1 failed attempt not included")
    for number, (report, counted) in enumerate([(refused, 0.0), (refused.replace("the provider answered 400", "cut off"), 0.30)]):
        run = pilot.Pilot(tmp_path / str(number), agentos=lambda *_: (report, "it failed"), key_usage=lambda: 1.0)
        with pytest.raises(pilot.StepError, match="two unusable"):
            run.write_tests()
        assert run.ledger.spent("write") == pytest.approx(counted)


def test_an_unusable_batch_is_the_only_one_written_again(tmp_path):
    asked, bad = [], [True]

    def agentos(brief, execution):
        asked.append(execution.split("-")[1])
        if execution.startswith("tests-2-") and bad:
            bad.clear()
            return "Here are your tests!", None
        return fake_agentos(brief, execution)

    run = pilot.Pilot(tmp_path, agentos=agentos, key_usage=iter(range(1, 99)).__next__)
    run.ledger.settle = lambda entry, usd: None
    pilot.CONFIG["limits_usd"], old = {**pilot.CONFIG["limits_usd"], "write": 2.0}, pilot.CONFIG["limits_usd"]
    try:
        with pytest.raises(pilot.StepError, match="1 of the batches"):
            run.write_tests()
        run.write_tests()
    finally:
        pilot.CONFIG["limits_usd"] = old
    assert asked == ["1", "2", "3", "4", "5", "6", "2"]


def recorded(tmp_path, text, score):
    turns = tmp_path / "turns.json"
    review = {"content": json.dumps({"score": score, "confidence": 0.9, "rationale": "Text 3 is 5\u00b0 too vague."})}
    pilot.write(turns, {"workItems": {
        "write": [{"content": text}, {"content": text}], "write#gate:TestQuality:1": [review], "write#gate:TestQuality:2": [review]}})
    return turns


def test_special_characters_survive_agentos_whether_it_publishes_or_not(tmp_path):
    text = "Keep it at 5\u00b0C \u2014 \u201cnot more\u201d. \u09a8\u09be\u0964"
    assert pilot.run_agentos("theme", "x", recorded(tmp_path, text, 0.9)) == (text, None)
    output, problem = pilot.run_agentos("theme", "y", recorded(tmp_path, text, 0.3))
    assert text in output
    assert "Text 3 is 5\u00b0 too vague." in problem and "run failed" in problem and text not in problem


def test_a_draft_whose_review_failed_can_be_checked_by_a_person(tmp_path):
    draft, _ = fake_agentos("", "tests-2-x")
    rejected, _ = pilot.run_agentos("theme", "x", recorded(tmp_path, draft, 0.3))
    run = pilot.Pilot(tmp_path, agentos=lambda b, e: (rejected, "no") if e.startswith("tests-2-") else fake_agentos(b, e), key_usage=lambda: 0.0)
    with pytest.raises(pilot.StepError, match="1 of the batches"):
        run.write_tests()
    report = next((tmp_path / "drafts").glob("unusable-tests-2-*.txt"))
    page = run.use_draft(report).read_text(encoding="utf-8")
    assert page.count('"review_note"') == sum("review_note" in t for t in run.tests_to_approve()) > 0 and "too vague" in page
    assert len(run.approve_tests(practice.approve_all(run))) == 10
    assert "review_note" not in (tmp_path / "approved-trial.json").read_text(encoding="utf-8")
    with pytest.raises(pilot.StepError, match="already has tests"):
        run.use_draft(report)
    empty = tmp_path / "unusable-tests-3-x.txt"
    empty.write_text("nothing", encoding="utf-8")
    run._draft(3).unlink()
    with pytest.raises(pilot.StepError, match="no draft"):
        run.use_draft(empty)


def test_two_unusable_batches_in_a_row_stop_the_spending_and_are_kept(tmp_path, capsys):
    asked = []

    def agentos(brief, execution):
        asked.append(execution)
        return "a rejected draft", "the reviewer said no"

    run = pilot.Pilot(tmp_path, agentos=agentos, key_usage=lambda: 0.0)
    with pytest.raises(pilot.StepError, match="two unusable"):
        run.write_tests()
    assert len(asked) == 2
    assert [p.read_text(encoding="utf-8") for p in (tmp_path / "drafts").glob("unusable-*.txt")] == ["a rejected draft"] * 2
    assert "the reviewer said no" in capsys.readouterr().out


def test_nothing_is_saved_until_every_test_is_approved(run):
    run.write_tests()
    path = practice.approve_all(run)
    answers = pilot.read(path)
    answers["tests"][3]["approved"] = False
    pilot.write(path, answers)
    with pytest.raises(pilot.StepError, match="is not approved"):
        run.approve_tests(path)
    with pytest.raises(pilot.StepError, match="no approved tests"):
        run.translate()


def test_the_other_tests_wait_until_a_judge_is_accepted(translated):
    first = practice.approve_all(translated)
    assert len(pilot.read(first)["tests"]) == 10
    translated._client_for = lambda model: type("Lenient", (), {
        "complete": lambda *a, **k: CompletionResult('{"score": 1.0, "reasoning": ""}', 1, 1, 1)})()
    translated.judge()
    assert not translated.compare(practice.score_all(translated))["accepted"]
    assert len(translated.tests_to_approve()) == 10


def test_approvals_from_the_first_page_are_refused_for_the_second(translated):
    old = practice.approve_all(translated)
    kept = old.rename(old.with_name("old.json"))
    translated.judge()
    translated.compare(practice.score_all(translated))
    with pytest.raises(pilot.StepError, match="another set"):
        translated.approve_tests(kept)


def test_tests_cannot_change_after_they_were_translated(translated):
    with pytest.raises(pilot.StepError, match="can't change now"):
        translated.approve_tests(practice.approve_all(translated))


def test_scores_for_another_sheet_or_unfinished_scores_are_refused(translated):
    translated.judge()
    path = practice.score_all(translated)
    answers = pilot.read(path)
    answers["scores"]["S05"]["natural"] = ""
    pilot.write(path, answers)
    with pytest.raises(pilot.StepError, match="not scored these translations yet: 5"):
        translated.compare(path)
    pilot.write(path, {**answers, "sheet": "other"})
    with pytest.raises(pilot.StepError, match="another set"):
        translated.compare(path)


@pytest.mark.parametrize("status,body,refused", [
    (200, {"data": {"limit": 2, "usage": 0.5}}, None),
    (200, {"data": {"limit": None, "usage": 0.5}}, "can spend more"),
    (200, {"data": {"limit": 50, "usage": 0.5}}, "can spend more"),
    (401, {}, "did not accept"),
])
def test_a_key_without_a_small_limit_is_refused(monkeypatch, status, body, refused):
    monkeypatch.setenv(pilot.CONFIG["key_variable"], "test-value")
    monkeypatch.setattr(pilot.httpx, "get", lambda *a, **k: pilot.httpx.Response(status, json=body))
    if refused:
        with pytest.raises(pilot.StepError, match=refused) as e:
            pilot.key_usage_usd()
        assert "test-value" not in str(e.value)
    else:
        assert pilot.key_usage_usd() == 0.5


def test_text_in_the_data_cannot_break_out_of_the_page():
    page = pilot.pages.scoring_page("s", [{"id": "S01", "source": "</script><b>x", "translation": "__SCRIPT__"}])
    assert "</script><b>x" not in page and page.count("</script>") == 1


def test_the_judge_gets_more_room_to_think_than_the_translators(translated):
    limits = set()

    class Recorder(practice.PracticeClient):
        def complete(self, system, user, max_tokens=1024, timeout=60.0):
            limits.add(max_tokens)
            return super().complete(system, user, max_tokens, timeout)

    translated._client_for = Recorder
    translated.judge()
    assert limits == {12000}
    (translated.folder / "translations.json").unlink()
    limits.clear()
    translated.translate()
    assert limits == {4096}


def test_a_second_judge_run_asks_only_for_the_cut_off_answers(translated):
    asked = []

    class CutOff(practice.PracticeClient):
        def complete(self, system, user, max_tokens=1024, timeout=60.0):
            asked.append(user)
            answer = super().complete(system, user, max_tokens, timeout)
            return CompletionResult("", 800, max_tokens, 1, finish_reason="length") if len(asked) % 2 else answer

    translated._client_for = CutOff
    with pytest.raises(pilot.StepError, match="retry only those"):
        translated.judge()
    path = translated._file("judge", pilot.judge_of(False))
    kept = pilot.read(path)
    asked.clear()
    translated._client_for = lambda model: type("All", (practice.PracticeClient,), {
        "complete": lambda self, *a, **k: asked.append(1) or practice.PracticeClient.complete(self, *a, **k)})(model)
    done = translated.judge()
    assert len(asked) == 48 - len(kept)
    assert all(done[k] == v for k, v in kept.items())


def test_whether_or_not_is_never_reversed():
    assert pilot.damage("reversed", "সে জানতে চাইল রান্না হয়েছে কি না।", "x.", "") is None
    assert pilot.damage("reversed", "রান্না হয়েছে কি না। সে যায় না।", "x.", "") == "রান্না হয়েছে কি না। সে যায়।"


def test_with_a_faulty_copy_left_out_all_the_others_must_be_caught(translated):
    planted = [i["id"] for i in translated._sheet()["items"] if i["damage"]]
    pilot.write(translated.folder / "left-out.json", {planted[0]: "Not a mistake."})
    translated.judge()
    result = translated.compare(practice.score_all(translated))
    assert result["accepted"] and (result["caught"], result["damaged"], result["caught_needed"]) == (7, 7, 7)
    assert "Not a mistake." in pilot.Path(result["report"]).read_text(encoding="utf-8")
    path = translated._file("judge", pilot.judge_of(False))
    judged = pilot.read(path)
    judged[planted[1]]["score"] = 0.9
    pilot.write(path, judged)
    assert not translated.compare(practice.score_all(translated))["accepted"]


def test_real_translations_cannot_be_left_out(translated):
    real = next(i["id"] for i in translated._sheet()["items"] if not i["damage"])
    pilot.write(translated.folder / "left-out.json", {real: "The judge got it wrong."})
    translated.judge()
    with pytest.raises(pilot.StepError, match="Only damaged"):
        translated.compare(practice.score_all(translated))
