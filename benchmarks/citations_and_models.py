"""Run with PYTHONPATH pointing at the checkout under test. No LLM is invoked."""

import gc
import json
import statistics
import time
from collections.abc import Callable
from functools import partial

from pydantic import BaseModel, create_model

from instructor.v2.dsl.citation import CitationMixin
from instructor.v2.dsl.partial import Partial


def sample(work: Callable[[], None]) -> dict:
    work()
    times = []
    for _ in range(7):
        gc.collect()
        start = time.process_time_ns()
        work()
        times.append((time.process_time_ns() - start) / 1e6)
    return {"median_ms": statistics.median(times), "cpu_ms": times}


def citations(pairs: list[tuple[str, str, list[str]]]) -> None:
    for quote, source, expected in pairs:
        result = CitationMixin.model_validate(
            {"substring_quotes": [quote]}, context={"context": source}
        )
        assert result.substring_quotes == expected


def tree(depth: int) -> type[BaseModel]:
    node = create_model("Leaf", value=(int, ...))
    for level in range(depth):
        node = create_model(f"Level{level}", left=(node, ...), right=(node, ...))
    return node


def wrap(model: type[BaseModel]) -> None:
    partial = Partial[model]
    assert partial.model_fields.keys() == model.model_fields.keys()


def main() -> None:
    quotes = [
        f"Section {n} (revised) lists the exceptions to the standard procedure."
        for n in range(640)
    ]
    exact = [(q, f"Preface. {q} Footnotes.", [q]) for q in quotes]
    absent = [(q, "An unrelated chapter on medicine. " * 10, []) for q in quotes[:32]]
    fuzzy = [("0123456ZZZ", "0123456789", ["0123456789"])] * 640
    results = {}
    for name, pairs in [
        ("exact_distinct", exact),
        ("exact_repeated", exact[:1] * 640),
        ("absent", absent),
        ("fuzzy_repeated", fuzzy),
    ]:
        results[name] = sample(partial(citations, pairs))
    for depth in (0, 4, 10):
        model = tree(depth)
        results[f"partial_depth_{depth}"] = sample(partial(wrap, model))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
