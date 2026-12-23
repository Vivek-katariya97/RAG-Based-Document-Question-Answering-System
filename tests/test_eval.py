import pytest

from eval.evaluate_answers import contains_answer, is_daily_limit, is_refusal, score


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


@pytest.mark.parametrize("text, gold, expected", [
    ("roughly **3,600\u202fcubic metres**", "3600", True),
    ("About **61.1\u202f%** of people", "61.1%", True),
    ("by **Richard\u202fHarbison** in 1985", "Richard Harbison", True),
    ("O\u2082 (dioxygen)", "O2", True),
    ("It was 1250 people", "25", False),
])
def test_answer_matching(text, gold, expected):
    assert contains_answer(text, [gold]) is expected


def test_score_counts_both_kinds_of_error():
    idk = "I don't know based on the provided documents."
    records = [
        {"gold": ["Paris"], "naive": "Paris.", "grounded": idk},
        {"gold": [], "naive": "It was 1905.", "grounded": idk},
    ]
    stats = score(records)
    assert stats["naive"]["correct"] == 1 and stats["naive"]["refused"] == 0
    assert stats["grounded"]["wrongly_refused"] == 1 and stats["grounded"]["refused"] == 1
