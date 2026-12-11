"""Exercise the examples without credentials, network requests or persistent databases."""

import json
import re
import sys
from contextlib import nullcontext
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from examples.task_planner.task_planner_topological_sort import Task, TaskPlan
from hypothesis import example, given, strategies as st
from pydantic import ValidationError
from pytest_examples import find_examples

from instructor.models import _EXAMPLES
from tests.openai_http import chat_reply, connected


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_batch_example_prepares_local_rows(provider, monkeypatch, capsys):
    script = "examples/batch_api/in_memory_batch_example.py"
    monkeypatch.setattr(sys, "argv", [script, "--model", _EXAMPLES[provider]])
    run_path(script, run_name="__main__")
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["custom_id"] for row in rows] == ["mina", "omar"]


async def test_cache_example_sends_one_request():
    example = run_path("examples/caching/run.py")
    calls = []
    user = example["UserDetail"](name="Mina", age=32)
    async with connected("https://example.invalid", False, chat_reply(calls, user)) as sdk:
        result = example["extract_twice"](sdk)
        assert isinstance(result, type(user)) and result.model_dump() == user.model_dump()
    assert len(calls) == 1


async def test_citation_example_keeps_source_text_and_treats_patterns_literally(monkeypatch):
    example = run_path("examples/citation_with_extraction/citation_fuzzy_match.py")
    ask = example["ask_ai"]
    question, source = "Where did Mina study?", "Mina studied at Waterloo."
    generated = example["QuestionAnswer"](
        question=question,
        answer=[
            {"statement": "at Waterloo", "substring_quotes": ["Waterlo0"]},
            {"statement": "elsewhere", "substring_quotes": [".*"]},
        ],
    )
    async with connected("https://example.invalid", False, chat_reply([], generated)) as sdk:
        monkeypatch.setitem(ask.__globals__, "OpenAI", lambda: nullcontext(sdk))
        assert ask(question, source).model_dump()["answer"] == [
            {"statement": "at Waterloo", "substring_quotes": ["Waterloo"]}
        ]


async def test_language_comparison_sends_the_same_ten_passages(monkeypatch):
    monkeypatch.setitem(sys.modules, "langdetect", SimpleNamespace(detect=lambda _: "test"))
    demo = run_path("examples/match_language/run.py")
    baseline = demo["Summary"](summary="Example")
    extended = demo["MultilingualSummary"](summary="Example", detected_language="test")
    inputs = []
    for result in (baseline, extended):
        calls = []
        async with connected("https://example.invalid", True, chat_reply(calls, result)) as sdk:
            monkeypatch.setitem(demo["main"].__globals__, "AsyncOpenAI", lambda sdk=sdk: nullcontext(sdk))
            await demo["main"](result is baseline)
        inputs.append([c["messages"][-1]["content"] for c in calls])
    assert inputs[0] == inputs[1]
    assert len(inputs[0]) == len(set(inputs[0])) == 10
    assert all(p.strip() for p in inputs[0])


@given(st.text(), st.integers(-2, 20), st.integers(-2, 20))
def test_passages_cover_the_document_without_a_redundant_final_request(text, size, overlap):
    from examples.situate_context.run import chunking_function

    if not 0 <= overlap < size:
        with pytest.raises(ValueError):
            chunking_function(text, size, overlap)
        return
    parts = chunking_function(text, size, overlap)
    if not text:
        assert not parts
        return
    assert len(parts) == max(1, (len(text) - overlap - 1) // (size - overlap) + 1)
    assert all(len(p) == size for p in parts[:-1])
    assert len(parts) == 1 or len(parts[-1]) > overlap
    assert parts[0] + "".join(p[overlap:] for p in parts[1:]) == text


@given(st.lists(st.integers(0, 10), min_size=1, max_size=12))
def test_reranker_requires_original_ids_and_preserves_input_order_for_ties(scores):
    from examples.reranker.run import RerankedResults

    labels = [dict(chunk_id=str(i), relevancy=v, reason="sample") for i, v in enumerate(scores)]
    context = {"chunks": [{"id": str(i)} for i in range(len(scores))]}
    results = RerankedResults.model_validate({"labels": labels[::-1]}, context=context)
    assert [int(item.chunk_id) for item in results.labels] == sorted(range(len(scores)), key=lambda i: -scores[i])
    for wrong in (labels[:-1], [*labels, labels[0]], [*labels[:-1], {**labels[-1], "chunk_id": "extra"}]):
        with pytest.raises(ValidationError, match="exactly once"):
            RerankedResults.model_validate({"labels": wrong}, context=context)


@given(st.lists(st.integers(0, 255), min_size=1, max_size=8))
@example([0, 1, 1, 6])
async def test_planner_executes_shared_prerequisites_once(masks):
    tasks = tuple(
        Task(id=i, task=str(i), subtasks=tuple(j for j in range(i) if mask & (1 << j))) for i, mask in enumerate(masks)
    )
    plan = TaskPlan(task_graph=tasks[::-1])
    seen: set[int] = set()

    async def solve(task: Task, deps: dict[int, int]) -> int:
        assert task.id not in seen and seen.issuperset(deps)
        assert deps == {i: i for i in task.subtasks}
        seen.add(task.id)
        return task.id

    assert await plan.execute(solve) == {task.id: task.id for task in tasks}


@pytest.mark.parametrize("edges", [[], [(0, []), (0, [])], [(0, [1])], [(0, [1]), (1, [0])]])
def test_planner_rejects_invalid_dependencies_during_validation(edges):
    with pytest.raises(ValidationError):
        TaskPlan.model_validate({"task_graph": [dict(id=i, task=str(i), subtasks=deps) for i, deps in edges]})


async def test_planner_reads_the_validated_schedule(monkeypatch):
    from examples.task_planner import task_planner_topological_sort as planner

    tasks = (Task(id=2, task="Combine", subtasks=(1,)), Task(id=1, task="Look up"))
    async with connected("https://example.invalid", False, chat_reply([], TaskPlan(task_graph=tasks))) as sdk:
        monkeypatch.setattr(planner, "OpenAI", lambda: nullcontext(sdk))
        assert list(planner.task_planner("Compare").stages()) == [(tasks[1],), (tasks[0],)]


@given(st.integers(-(10**6), 10**6), st.integers(-(10**6), 10**6), st.integers(1, 10**6))
def test_arithmetic_operations_have_exact_inverses(start, offset, divisor):
    from examples.calculation.run import Calculation

    steps = [("add", offset), ("divide", divisor), ("multiply", divisor), ("subtract", offset)]
    data = {"start": start, "steps": [dict(op=op, value=n) for op, n in steps]}
    assert Calculation.model_validate(data).evaluate() == start


@pytest.mark.parametrize(("page", "answer"), [("program_of_thought", 300), ("faithful_cot", 7)])
async def test_arithmetic_examples_accept_only_bounded_operations(page, answer, monkeypatch):
    from examples.calculation import run

    source = Path("docs/prompting/decomposition", page + ".md").read_text()
    (data,) = re.findall(r"```json\n(.*?)\n```", source, re.S)
    plan = run.Calculation.model_validate_json(data)
    async with connected("https://example.invalid", False, chat_reply([], plan)) as sdk:
        monkeypatch.setattr(run, "OpenAI", lambda: nullcontext(sdk))
        assert run.translate("Calculate").evaluate() == answer
    for steps in (
        [{"op": "divide", "value": 0}],
        [{"op": "exec", "value": 1}],
        [{"op": "add", "value": "1"}],
        [{"op": "add", "value": 10**6 + 1}],
        [{"op": "add", "value": 1}] * 17,
    ):
        with pytest.raises(ValidationError):
            run.Calculation.model_validate({"start": 1, "steps": steps})


def test_sql_example_keeps_database_id_out_of_the_prompt():
    pytest.importorskip("sqlmodel")
    _, customer, database, _ = find_examples("docs/examples/sqlmodel.md")
    scope: dict[str, Any] = {"__name__": "sqlmodel_guide"}
    for block in (customer, database):
        exec(compile(block.source, str(block.path), "exec"), scope)
    with pytest.raises(ValidationError):
        scope["Customer"](name="Mina", email="@example.org")
    assert "id" not in scope["Hero"].model_json_schema()["properties"]
    assert scope["stored"].name == "Nova" and scope["hero_id"] == 1


def guide(name, monkeypatch=None, module=None, **exports):
    """Load one documented example, substituting only its optional integration."""
    if monkeypatch is not None:
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**exports))
    (example,) = find_examples(Path("docs/examples", name + ".md"))
    result = {"__name__": name}
    exec(compile(example.source, str(example.path), "exec"), result)
    return result


@given(st.text(max_size=80), st.integers(1, 5))
@example("intro\ntext\n", 2)
def test_document_sections_preserve_every_line(text, size):
    doc = guide("document_segmentation")["StructuredDocument"]
    lines = text.split("\n")
    n = len(lines)
    sections = [dict(title="", start_index=i, end_index=min(i + size, n) - 1) for i in range(0, n, size)]
    result = doc.model_validate({"sections": sections}, context={"count": n})
    assert "\n".join(s.text(lines) for s in result.sections) == text
    with pytest.raises(ValidationError):
        doc.model_validate({"sections": sections[:-1]}, context={"count": n})


def test_decimal_prices_and_receipt_totals():
    price = guide("using_decimals")["Receipt"]
    assert str(price(item="stamp", price="0.1000").price) == "0.1000"
    with pytest.raises(ValidationError):
        price(item="stamp", price="$0.10")
    receipt = guide("extracting_receipts")["Receipt"]
    items = [dict(name="stamp", price="0.10", quantity=3)]
    assert str(receipt(items=items, total="0.30").total) == "0.30"
    with pytest.raises(ValidationError):
        receipt(items=items, total="0.31")


def test_scrubbing_keeps_the_longest_literal_and_does_not_rescan_labels():
    data = [dict(data_type="name", pii_value=v) for v in ("Mina", "Mina H.", "name", "", "Mina")]
    assert guide("pii")["PIIDataExtraction"](private_data=data).scrub_data("Mina H. Mina Ha") == "<name_1> <name_0> Ha"


def test_entity_labels_escape_all_model_text(monkeypatch):
    scope = guide("entity_resolution", monkeypatch, "graphviz", Digraph=Mock())
    prop = dict(key="<&>", value="", resolved_absolute_value="<&>")
    entity = scope["Entity"](id=1, entity_title="<&>", subquote_string=[], properties=[prop], dependencies=[])
    assert scope["generate_html_label"](entity).count("&lt;&amp;&gt;") == 3


async def test_tracing_binds_the_original_async_client(monkeypatch):
    wrap = Mock(side_effect=lambda client: client)
    scope = guide("batch_classification_langsmith", monkeypatch, "langsmith.wrappers", wrap_openai=wrap)
    labels = scope["Labels"](topics=["email"])
    calls = []
    async with connected("https://example.invalid", True, chat_reply(calls, labels)) as sdk:
        scope["AsyncOpenAI"] = lambda: nullcontext(sdk)
        (result,) = await scope["classify"](["Find mail"])
        assert isinstance(result, type(labels)) and result.topics == ["email"]
        wrap.assert_called_once_with(sdk)
    assert len(calls) == 1


def test_clip_indices_are_bounded_by_the_supplied_transcript(monkeypatch):
    scope = guide("youtube_clips", monkeypatch, "youtube_transcript_api", YouTubeTranscriptApi=Mock())
    clip = scope["Clip"]
    data = {"title": "Introduction", "first": 0, "last": 2}
    assert clip.model_validate(data, context={"count": 3}).last == 2
    with pytest.raises(ValidationError, match="caption"):
        clip.model_validate(data, context={"count": 2})


@given(st.lists(st.text(max_size=12), min_size=1, max_size=10))
def test_vision_examples_validate_shape_and_references(labels):
    from examples.vision.run_table import Table
    from examples.vision.slides import Competitor

    assert Table(caption="", columns=labels, rows=[labels]).rows == [labels]
    with pytest.raises(ValidationError, match="one cell per column"):
        Table(caption="", columns=labels, rows=[labels[:-1]])
    count = len(labels)
    entry = dict(name="A", features=labels, slides=[count])
    assert Competitor.model_validate(entry, context={"count": count}).slides == [count]
    with pytest.raises(ValidationError, match="supplied deck"):
        Competitor.model_validate(entry, context={"count": count - 1})


async def test_ad_drafts_only_receive_their_own_product(monkeypatch):
    from examples.vision import image_to_ad_copy as ads

    product = ads.Product(name="Book", description=None, key_features=["red cover"])
    copy = ads.AdCopy(headline="Red", ad_copy="A red book.")
    answers = iter([ads.IdentifiedProduct(products=[product]), copy, ads.IdentifiedProduct(products=[])])
    calls = []
    url = "https://example.invalid/book.jpg"
    async with connected("https://example.invalid", False, lambda req: chat_reply(calls, next(answers))(req)) as sdk:
        monkeypatch.setattr(ads, "OpenAI", lambda: nullcontext(sdk))
        assert ads.run([]) == ([], []) and not calls
        products, [draft] = ads.run([url])
        assert products == [product] and draft.model_dump() == copy.model_dump()
        assert ads.run([url]) == ([], [])
    assert len(calls) == 3 and calls[0]["messages"][-1]["content"][-1]["image_url"]["url"] == url
    assert calls[1]["messages"][-1]["content"] == product.model_dump_json()


@given(st.text(max_size=128))
@example("' OR 1=1 --")
def test_lookup_values_cannot_change_sql(text):
    import sqlite3
    from contextlib import closing

    from examples.safer_sql_example.safe_sql import SQL

    query = SQL(field="name", value=text)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE users (id INTEGER, name TEXT)")
        db.executemany("INSERT INTO users VALUES (?, ?)", [(1, text), (2, text + "x")])
        assert db.execute(*query.to_sql()).fetchall() == [(1, text)]
