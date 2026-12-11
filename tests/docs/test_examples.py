"""Discover Python blocks once. Formatting never calls a provider."""

import ast
import json
import re
import shlex
from collections.abc import Iterator
from itertools import groupby
from pathlib import Path
from textwrap import dedent

import pytest
from pytest_examples import CodeExample, EvalExample, find_examples

import instructor
from instructor._factory import split_model
from instructor.decisions.client import _ENDPOINTS
from instructor.v2 import dsl
from instructor.v2.core.mode import DEPRECATED_TO_CORE, Mode
from instructor.v2.core.provider_specs import ALIAS_TO_PROVIDER, FACTORIES, PROVIDER_SPECS
from instructor.v2.core.registry import require_mode

# A new guide gets offline checks automatically. Live execution requires explicit opt-in.
LIVE_CONCEPTS = {
    Path("docs/concepts", f"{name}.md")
    for name in (
        "citation decisions dictionary_operations enums fastapi fields iterable lists logging maybe models "
        "parallel partial philosophy prompting typeddicts types unions validation"
    ).split()
}
EXAMPLES = sorted(
    find_examples("README.md", "README.zh.md", "docs", *Path("examples").rglob("*.md")),
    key=lambda block: (block.path, block.start_line),
)
FACTORY_NAMES = {*FACTORIES, "from_provider"}
DEPRECATED_PYDANTIC = frozenset(
    "validator root_validator BaseSettings FieldValidationInfo parse_obj_as parse_file_as parse_raw_as".split()
)
RETIRED_APIS = frozenset(
    "apatch from_gemini from_vertexai PartialLiteralMixin verify_no_unions update_gemini_kwargs".split()
)
RETIRED_MODELS = frozenset(
    "mixtral-8x7b-32768 gemini-pro gemini-2.5-flash command-r-plus grok-beta "
    "deepseek-v4-flash deepseek-reasoner palmyra-x4 palmyra-x5".split()
)


def resolve_snippet(block: CodeExample) -> CodeExample:
    """Lint the Python file that MkDocs renders, preserving the include in the guide."""
    if not block.source.startswith("--8<-- "):
        return block
    _, name = shlex.split(block.source)
    path = Path(name)
    assert path.suffix == ".py" and path.resolve().is_relative_to(Path("examples").resolve()), path
    return CodeExample.create(path.read_text(encoding="utf-8"), path=block.path)


def test_guide_imports() -> None:
    # Later snippets often reuse a model or client imported earlier on the page.
    common = set(
        "List Set Tuple Dict Optional Union Sequence Literal Annotated Type TypedDict Field BaseModel "
        "OpenAI AsyncOpenAI Anthropic AsyncAnthropic Instructor instructor".split()
    )
    for path, blocks in groupby(EXAMPLES, key=lambda block: block.path):
        if "blog" in path.parts:
            continue
        nodes = [node for block in blocks for node in ast.walk(ast.parse(resolve_snippet(block).source))]
        imports = {node.asname or node.name.partition(".")[0] for node in nodes if isinstance(node, ast.alias)}
        names = {node.id for node in nodes if isinstance(node, ast.Name)} & common
        assert names <= imports, f"{path} uses {sorted(names - imports)} without an import"


def check_example_api(node: ast.AST, path: Path) -> None:
    match node:
        case ast.Call(func=ast.Attribute(attr="from_openai"), args=[], keywords=[]):
            pytest.fail(f"{path} must pass an SDK client to from_openai")
        case ast.ImportFrom(module="pydantic", names=names):
            assert DEPRECATED_PYDANTIC.isdisjoint(name.name for name in names), path
        case ast.Call(func=ast.Name(id="Field"), keywords=keywords):
            old = {"min_items", "max_items", "example", "allow_mutation", "regex"}
            assert not old.intersection(k.arg for k in keywords), path
        case ast.Attribute(
            attr="applymap" | "parse_obj" | "parse_raw" | "schema_json" | "__fields__" | "utcnow" | "utcfromtimestamp"
        ):
            pytest.fail(f"{path} uses {node.attr}")
        case ast.Constant(value=str(value)) if value.rsplit("/", 1)[-1] in RETIRED_MODELS:
            pytest.fail(f"{path} recommends an obsolete model ID {value}")
        case ast.Attribute(value=ast.Name(id="asyncio"), attr="iscoroutinefunction"):
            pytest.fail(f"{path} should use inspect.iscoroutinefunction")
        case ast.Attribute(value=ast.Name(id="YouTubeTranscriptApi"), attr="get_transcript" | "list_transcripts"):
            pytest.fail(f"{path} should use YouTubeTranscriptApi().fetch() or .list()")
        case ast.Call(func=ast.Name(id="eval" | "exec")):
            pytest.fail(f"{path} must not execute generated code")
        case ast.FunctionDef():
            check_validators(node, path)


def check_validators(node: ast.FunctionDef, path: Path) -> None:
    for call in node.decorator_list:
        if not isinstance(call, ast.Call):
            continue
        name = ast.unparse(call.func).rsplit(".", 1)[-1]
        if name in {"field_validator", "model_validator"}:
            assert node.name != "model_validate", (path, node.name)
        if name == "model_validator" and any(
            k.arg == "mode" and isinstance(k.value, ast.Constant) and k.value.value == "after" for k in call.keywords
        ):
            assert node.args.args[0].arg != "cls", (path, node.name)


def example_sources(*, blog: bool = False) -> Iterator[tuple[Path, str]]:
    yield from ((b.path, resolve_snippet(b).source) for b in EXAMPLES if blog or "blog" not in b.path.parts)
    yield from ((p, p.read_text(encoding="utf-8")) for p in Path("examples").rglob("*.py"))
    for path in Path("docs/tutorials").glob("*.ipynb"):
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            text = "".join(cell["source"])
            if cell["cell_type"] == "code":
                yield path, "\n".join(line for line in text.splitlines() if not line.startswith(("!", "%")))
            elif cell["cell_type"] == "markdown":
                for code in re.findall(r"^[ \t]*```(?:python|py)\b[^\n]*\n(.*?)^[ \t]*```", text, re.M | re.S):
                    yield path, dedent(code)


def check_provider(call: ast.Call, factory: str, path: Path) -> None:
    options = {k.arg: k.value for k in call.keywords}
    match call.args[0] if call.args else options.get("model"):
        case _ if factory in FACTORIES:
            prefix, name = FACTORIES[factory].aliases[0], ""
        case ast.Constant(value=str(model)) | ast.JoinedStr(values=[ast.Constant(value=str(model))]):
            prefix, name = split_model(model)
        case (
            ast.JoinedStr(values=[ast.Constant(value=str(start)), *_])
            | ast.BinOp(left=ast.Constant(value=str(start)), op=ast.Add())
        ) if "/" in start:
            prefix, name = split_model(start + "<dynamic>")
        case _:
            return
    mode = call.args[3] if len(call.args) > 3 else options.get("mode")
    assert not isinstance(mode, ast.Constant) or mode.value is None, f"{path} must pass a Mode member"
    selected = None
    if isinstance(mode, ast.Attribute) and ast.unparse(mode.value).split(".")[-1] == "Mode":
        selected = Mode[mode.attr]
    if selected is Mode.DECISIONS:
        assert prefix in _ENDPOINTS and factory in ("from_provider", "from_openai"), (path, prefix, selected)
        return
    assert prefix in ALIAS_TO_PROVIDER, (path, prefix)
    if prefix == "openai" and "base_url" in options:
        assert "api_key" in options, f"{path} could send OPENAI_API_KEY to a custom host"
    spec = PROVIDER_SPECS[ALIAS_TO_PROVIDER[prefix]]
    effective = selected or spec.default_mode(name)
    if "blog" in path.parts:
        effective = spec.legacy_modes.get(effective, effective)
    require_mode(spec.provider, effective)


def test_documented_providers_and_modes(capsys):
    for path, source in example_sources(blog=True):
        if path.name == "error_handling.md" and "invalid-format" in source:
            exec(compile(source, str(path), "exec"), {})
            errors = capsys.readouterr().out
            assert "provider/model-name" in errors and "perplexity" in errors
            continue
        for node in ast.walk(ast.parse(source)):
            match node:
                case ast.Call(func=ast.Name(id=name) | ast.Attribute(attr=name)) if name in FACTORY_NAMES:
                    check_provider(node, name, path)


def test_current_examples_avoid_retired_apis():
    legacy = {m.name for m in DEPRECATED_TO_CORE if m is not Mode.TOOLS_STRICT}  # Still native on Bedrock.
    public = {
        "instructor": {*instructor.__all__, *FACTORIES, "__version__", *(p.stem for p in Path("instructor").iterdir())}
        - RETIRED_APIS,
        "dsl": set(dsl.__all__),
        "instructor.dsl": set(dsl.__all__),
    }
    imports = {"instructor.exceptions", "instructor.hooks", "vertexai.generative_models", "google.generativeai"}
    retired = imports | RETIRED_APIS
    for path, source in example_sources():
        for node in ast.walk(ast.parse(source, filename=str(path), feature_version=(3, 10))):
            check_example_api(node, path)
            if isinstance(node, ast.Attribute):
                owner = ast.unparse(node.value)
                if owner in ("Mode", "instructor.Mode"):
                    assert node.attr not in legacy, (path, node.attr)
                if owner in public:
                    assert node.attr in public[owner], (path, node.attr)
                if owner == "openai":
                    assert node.attr not in {"ChatCompletion", "Completion", "Embedding"}, (path, node.attr)
            elif isinstance(node, ast.ImportFrom):
                assert node.module not in imports, (path, node.module)
            elif isinstance(node, ast.alias):
                assert node.name not in retired, (path, node.name)
            elif isinstance(node, ast.keyword):
                assert node.arg != "validation_context", path


def test_generated_endpoint_matches_the_checked_example():
    from runpy import run_path

    root = Path("examples/codegen-from-schema")
    render = run_path(str(root / "create_fastapi_app.py"))["render_app"]
    code = render(
        "api/v1/extract_person",
        "extract_person",
        "ExtractPerson",
        "Extract the person from the following: {{biography}}",
    )
    assert ast.dump(ast.parse(code)) == ast.dump(ast.parse((root / "run.py").read_text()))
    with pytest.raises(ValueError, match="identifier"):
        render("/x", "class", "Record", "")


@pytest.mark.parametrize("example", EXAMPLES, ids=str)
def test_documented_python(example: CodeExample, eval_example: EvalExample, pytestconfig: pytest.Config) -> None:
    expanded = resolve_snippet(example)
    # Fragments can share imports across a page. An included script must stand alone.
    eval_example.set_config(
        target_version="py38" if "blog" in example.path.parts else "py310",
        ruff_ignore=["F821"] if expanded is example else [],
    )
    if expanded is not example:
        # A guide update must never replace a snippet directive with a copy of the file.
        eval_example.lint(expanded)
        return
    ast.parse(example.source, filename=str(example), feature_version=(3, 10))
    if eval_example.update_examples:
        eval_example.format(example)
    else:
        eval_example.lint(example)
    if example.path in LIVE_CONCEPTS and pytestconfig.getoption("run_doc_examples"):
        if eval_example.update_examples:
            eval_example.run_print_update(example)
        else:
            eval_example.run(example)


def test_standalone_examples_defer_provider_setup():
    factories = FACTORY_NAMES | {"OpenAI", "AsyncOpenAI", "Anthropic", "AsyncAnthropic", "Groq"}
    for path in Path("examples").rglob("*.py"):
        for stmt in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == "__name__ == '__main__'":
                continue
            for node in ast.walk(stmt):
                if isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] in factories:
                    pytest.fail(f"{path}:{node.lineno} sets up a provider at import time")
