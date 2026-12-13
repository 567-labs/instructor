"""Exact, approximate and multi-document citations."""

import pytest
import regex
from hypothesis import example, given, settings, strategies as st
from pydantic import ValidationError

from instructor import CitationMixin

text = st.text(max_size=32)


class Answer(CitationMixin): ...


@given(text, text, text)
def test_exact_quote_is_first_literal_span(quote: str, before: str, after: str) -> None:
    """d9aa592a, 0e885f2b. Metacharacters are literal and empty quotes are ignored."""
    context = before + quote + after + quote
    offset = context.index(quote)
    expected = [(offset, offset + len(quote))] if quote else []
    assert list(CitationMixin(substring_quotes=[quote]).get_spans(context)) == expected


@settings(max_examples=350)
@given(st.text("a.b[]é\n", max_size=15), st.text("a.b[]é\n", max_size=16), st.integers(-1, 6))
@example("abc.defghi", "zzabc.defgZZ", 3)
def test_fuzzy_span_matches_original_search(quote: str, context: str, budget: int) -> None:
    """0e885f2b. Preserve the smallest edit budget and regex tie breaking."""
    limits = range(1 + max(0, min(budget, len(quote) // 3)))
    pattern = regex.escape(quote)
    matches = (regex.search(f"({pattern}){{e<={k}}}", context) for k in limits)
    first = next(filter(None, matches), None) if quote and context else None
    expected = [first.span()] if first else []
    assert list(CitationMixin(substring_quotes=[])._get_span(quote, context, budget)) == expected


@given(st.lists(text, max_size=4), st.lists(text, max_size=4))
@example(["abcdefgh", "ijklmnop"], ["abcdefghijklmnop"])
@example(["", "50% (approx)", "house [cat]"], ["cat", "50% (aprox)", "", "zebra"])
def test_citations_stay_in_their_source(chunks, quotes):
    """01469b69. Neither concatenating nor splitting documents may invent quotations."""
    data = {"substring_quotes": quotes}
    for context in (None, {"request_id": "id"}):
        assert Answer.model_validate(data, context=context).substring_quotes == quotes

    def extract(source):
        return Answer.model_validate(data, context={"context": source}).substring_quotes

    expected = [item for chunk in chunks for item in extract(chunk)]
    assert extract(tuple(chunks)) == extract(chunks) == expected
    assert all(item and any(item in s for s in chunks) for item in expected)


@pytest.mark.parametrize("context", [{"nested": "dict"}, 42, ["source", 42]])
def test_reject_non_text_source(context):
    with pytest.raises(ValidationError, match="Citation context must be text"):
        Answer.model_validate({"substring_quotes": ["unverified quote"]}, context={"context": context})


def test_edit_budget_and_literal_metacharacters():
    quotes = ["50% (aprox)", "0123456ZZZ", "0123ZZZZZZ", "cat", "at", "dog", "1999", ""]
    sources = ["50% (approx)", "0123456789", "cut", "ax", "", "Revenue grew in 2021."]
    answer = Answer.model_validate({"substring_quotes": quotes}, context={"context": sources})
    assert answer.substring_quotes == ["50% (approx)", "0123456789", "cut"]


def test_corrected_quote_retains_the_original_source_offsets():
    text = "Betty was a student. Jason is 20 years old."
    data = {"substring_quotes": ["Jaxon is 20 years old", "not in the text"]}
    result = Answer.model_validate(data, context={"context": text})
    assert result.substring_quotes == ["Jason is 20 years old"]
    assert list(result.get_spans(text)) == [(21, 42)]
