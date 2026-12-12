from examples.product_fact_provenance import FactStatus, ProductExtraction, ProductFact
from hypothesis import example, given, strategies as st


@given(st.lists(st.sampled_from(["match", "invented", "missing"]), max_size=12))
@example(["match"])
@example(["match", "missing"])
@example(["invented"])
def test_only_source_backed_quotes_count_towards_confidence(kinds):
    text = "Material: 304 STAINLESS steel."
    evidence = [
        {
            "source_id": "absent" if kind == "missing" else "sheet",
            "quote": "304 stainless steel" if kind == "invented" else text,
            "verified": True,
        }
        for kind in kinds
    ]
    data = dict(field_name="material", value="304 stainless  steel", evidence=evidence, status="verified", confidence=1)
    extracted = ProductExtraction.model_validate({"facts": [data]}, context={"sources": {"sheet": text}})
    # Reusing a model instance must not carry verified flags across contexts or change the original.
    for value in (extracted, extracted.model_dump()):
        [unchecked] = ProductExtraction.model_validate(value).facts
        assert unchecked.confidence == 0 and unchecked.status is FactStatus.UNVERIFIED
        assert not any(e.verified for e in unchecked.evidence)
    [fact] = extracted.facts
    assert [e.verified for e in fact.evidence] == [k == "match" for k in kinds]
    assert fact.confidence == (kinds.count("match") / len(kinds) if kinds else 0)
    assert (fact.status is FactStatus.VERIFIED) == (fact.confidence == 1)


@given(st.integers(0, 999), st.sampled_from(["7", "-", "+", "−", "1.", "0,", "_"]))
@example(50, "7")
def test_shortened_numbers_and_blank_values_never_verify(quantity, prefix):
    value = f"{quantity} ml"
    source = f"Capacity: {prefix}{value}."
    for quote, expected in ((source, value), (value, value), (source, " "), ("", None)):
        data = {"field_name": "capacity", "value": expected, "evidence": [{"source_id": "photo", "quote": quote}]}
        fact = ProductFact.model_validate(data, context={"sources": {"photo": source}})
        assert fact.confidence == 0 and fact.status is FactStatus.UNVERIFIED


def test_claim_extraction_checks_quotes_without_creating_a_client(monkeypatch):
    import runpy
    from pathlib import Path

    import pytest
    from pydantic import ValidationError

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    example = Path(__file__).resolve().parents[1] / "examples" / "claim-extraction" / "run.py"
    claims = runpy.run_path(str(example))["ClaimList"]
    source = "The Vega bottle holds 750 mL. Its finish is beautiful."
    data = {
        "claims": [
            {"text": "The bottle holds 750 mL.", "quote": "holds 750 mL", "is_verifiable": True},
            {"text": "The finish is beautiful.", "quote": "finish is beautiful", "is_verifiable": False},
        ]
    }
    result = claims.model_validate(data, context={"source": source})
    assert [item.is_verifiable for item in result.claims] == [True, False]
    with pytest.raises(ValidationError, match="original text"):
        claims.model_validate(data)
    data["claims"][0]["quote"] = "holds 1 litre"
    with pytest.raises(ValidationError, match="exact quote"):
        claims.model_validate(data, context={"source": source})
