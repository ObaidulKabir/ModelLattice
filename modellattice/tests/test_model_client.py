"""OpenRouterClient's handling of replies that arrive with HTTP 200 but hold
no answer. Each must come back as a failed call, never as an exception: an
exception here ends a paid run. No network: httpx.post is replaced.
"""
import httpx
import pytest

from app.evals import model_client
from app.evals.model_client import OpenRouterClient

USAGE = {"prompt_tokens": 11, "completion_tokens": 7}


def _reply_with(monkeypatch, **body):
    request = httpx.Request("POST", OpenRouterClient.BASE_URL)
    monkeypatch.setattr(model_client.httpx, "post", lambda *a, **k: httpx.Response(200, request=request, **body))


def _both_calls():
    client = OpenRouterClient("not-a-real-key", "test/model")
    return client.complete("s", "u"), client.complete_with_tools("s", "u", tools=[])


@pytest.mark.parametrize(("reply", "expected"), [
    ({"error": {"code": 502, "message": "upstream is down"}}, "upstream is down"),
    ({"choices": [{"finish_reason": "error", "error": {"message": "cut off"}, "message": {"content": "half an ans"}}]}, "cut off"),
    ({"choices": []}, "holds no answer"),
    ({"choices": None}, "holds no answer"),
    ({"choices": [{"finish_reason": "stop", "message": None}]}, "holds no answer"),
    ({}, "holds no answer"),
    (["unexpected"], "not a JSON object"),
])
def test_a_200_reply_without_an_answer_is_a_failed_call(monkeypatch, reply, expected):
    _reply_with(monkeypatch, json=reply)
    for result in _both_calls():
        assert result.error and expected in result.error
        assert result.text == "" and result.prompt_tokens is None  # nothing to score, and no cost is made up


def test_a_200_reply_that_is_not_json_is_a_failed_call(monkeypatch):
    _reply_with(monkeypatch, text="<html>Bad gateway</html>")
    for result in _both_calls():
        assert result.error and result.text == ""


def test_a_failed_reply_keeps_the_tokens_it_was_billed_for(monkeypatch):
    _reply_with(monkeypatch, json={"error": {"message": "failed late"}, "usage": USAGE})
    for result in _both_calls():
        assert result.error and (result.prompt_tokens, result.completion_tokens) == (11, 7)


def test_a_normal_reply_is_unchanged(monkeypatch):
    _reply_with(monkeypatch, json={"choices": [{"finish_reason": "stop", "message": {"content": "hello"}}], "usage": USAGE})
    for result in _both_calls():
        assert result.error is None and result.text == "hello" and result.finish_reason == "stop"
        assert (result.prompt_tokens, result.completion_tokens) == (11, 7)
