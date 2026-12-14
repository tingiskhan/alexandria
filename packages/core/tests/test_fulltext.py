import pytest

from alexandria_core.fulltext import fulltext_query


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("How do I tell if my Sharpe ratio is real?", "tell or sharpe or ratio or real"),
        ("Vad säger Tsay om GARCH och stokastisk volatilitet?", "säger or tsay or garch or stokastisk or volatilitet"),
        ("XK-4471", "xk-4471"),
        ("ratio, Ratio and RATIO", "ratio"),
        ("GARCH(1,1) or EGARCH", "garch(1,1 or egarch"),
    ],
)
def test_natural_queries_become_content_words_ored(text: str, expected: str) -> None:
    assert fulltext_query(text) == expected


@pytest.mark.parametrize("text", ['"deflated Sharpe ratio" Bailey', "alpha -beta", "-beta alpha"])
def test_websearch_syntax_is_passed_on_unchanged(text: str) -> None:
    assert fulltext_query(text) == text


@pytest.mark.parametrize("text", ["what is it?", "a", ""])
def test_queries_without_content_words_are_passed_on_unchanged(text: str) -> None:
    assert fulltext_query(text) == text
