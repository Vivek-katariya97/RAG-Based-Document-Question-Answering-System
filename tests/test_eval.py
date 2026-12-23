import pytest

from eval.evaluate_answers import is_daily_limit, is_refusal


@pytest.mark.parametrize("text", [
    "I don't know based on the provided documents.",
    "I don\u2019t know.",
    "The context does not mention when it happened.",
    "The passage doesn't specify a date.",
    "There is no information about that.",
    "That is not stated in the context.",
])
def test_refusals_are_recognized(text):
    assert is_refusal(text)


@pytest.mark.parametrize("text", [
    "Guido van Rossum created Python [1].",
    "The Normans settled in France in the 10th century.",
])
def test_answers_are_not_refusals(text):
    assert not is_refusal(text)


def test_daily_limit_detection():
    assert is_daily_limit(Exception("Rate limit reached on requests per day (RPD)"))
    assert not is_daily_limit(Exception("Rate limit reached on tokens per minute (TPM)"))
