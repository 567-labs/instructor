"""Discover Python blocks once. Formatting never calls a provider."""

import ast
import json
import re
import shlex
from collections.abc import Iterable, Iterator, Mapping
from inspect import signature
from itertools import groupby
from pathlib import Path
from runpy import run_path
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
SCRIPTS = sorted(Path("examples").rglob("*.py"))
PYTHON_BLOCK = re.compile(r"^[ \t]*```(?:python|py)\b[^\n]*\n(.*?)^[ \t]*```", re.M | re.S)
RETIRED_APIS = set("apatch from_gemini from_vertexai PartialLiteralMixin verify_no_unions update_gemini_kwargs".split())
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
    assert path.suffix == ".py", path
    assert path.resolve().is_relative_to(Path("examples").resolve()), path
    return CodeExample.create(path.read_text(encoding="utf-8"), path=block.path)


def example_sources(*, blog: bool = False, scripts: Iterable[Path] = SCRIPTS) -> Iterator[tuple[Path, str]]:
    yield from ((b.path, resolve_snippet(b).source) for b in EXAMPLES if blog or "blog" not in b.path.parts)
    yield from ((p, p.read_text(encoding="utf-8")) for p in scripts)
    notebooks = Path("docs/tutorials").glob("*.ipynb")
    cells = ((path, cell) for path in notebooks for cell in json.loads(path.read_bytes())["cells"])
    for path, cell in cells:
        text = "".join(cell["source"])
        match cell["cell_type"]:
            case "code":
                yield path, "\n".join(line for line in text.splitlines() if not line.startswith(("!", "%")))
            case "markdown":
                yield from ((path, dedent(code)) for code in PYTHON_BLOCK.findall(text))


def current_nodes(*, scripts: Iterable[Path] = SCRIPTS) -> Iterator[tuple[Path, ast.AST]]:
    for path, source in example_sources(scripts=scripts):
        tree = ast.parse(source, filename=str(path), feature_version=(3, 10))
        yield from ((path, node) for node in ast.walk(tree))


def test_guide_imports() -> None:
    # Later snippets often reuse a model or client imported earlier on the page.
    common = set(
        "List Set Tuple Dict Optional Union Sequence Literal Annotated Type TypedDict Field BaseModel "
        "OpenAI AsyncOpenAI Anthropic AsyncAnthropic Instructor instructor".split()
    )
    for path, page in groupby(current_nodes(scripts=()), key=lambda entry: entry[0]):
        nodes = [node for _, node in page]
        imports = {node.asname or node.name.partition(".")[0] for node in nodes if isinstance(node, ast.alias)}
        names = {node.id for node in nodes if isinstance(node, ast.Name)} & common
        assert names <= imports, f"{path} uses {sorted(names - imports)} without an import"


def named_calls(nodes: Iterable[ast.AST], names: set[str]) -> Iterator[tuple[ast.Call, str]]:
    for node in nodes:
        match node:
            case ast.Call(func=ast.Name(id=name) | ast.Attribute(attr=name)) if name in names:
                yield node, name


def check_validators(node: ast.FunctionDef, path: Path) -> None:
    for call, name in named_calls(node.decorator_list, {"field_validator", "model_validator"}):
        assert node.name != "model_validate", (path, node.name)
        options = {kw.arg: kw.value for kw in call.keywords}
        if (name, getattr(options.get("mode"), "value", None)) == ("model_validator", "after"):
            assert node.args.args[0].arg != "cls", (path, node.name)


def example_route(call: ast.Call, factory: str) -> tuple[str, str, Mapping[str, object]] | None:
    """Bind the example to the public signature and resolve any visible provider prefix."""
    target = signature(instructor.from_provider if factory == "from_provider" else getattr(instructor.v2, factory))
    options = {k.arg: k.value for k in call.keywords if k.arg is not None}
    # An unnamed keyword (**kwargs) may supply required arguments at runtime.
    bind = target.bind if len(options) == len(call.keywords) else target.bind_partial
    options.update(bind(*call.args, **options).arguments)
    if factory in FACTORIES:
        return FACTORIES[factory].aliases[0], "", options
    match options.get("model"):
        case ast.Constant(value=str(model)) | ast.JoinedStr(values=[ast.Constant(value=str(model))]):
            return *split_model(model), options
        case (
            ast.JoinedStr(values=[ast.Constant(value=str(start)), *_])
            | ast.BinOp(left=ast.Constant(value=str(start)), op=ast.Add())
        ) if "/" in start:
            return *split_model(start + "<dynamic>"), options
    return None


def check_provider(call: ast.Call, factory: str, path: Path) -> None:
    if (route := example_route(call, factory)) is None:
        return
    prefix, name, options = route
    assert prefix != "openai" or "base_url" not in options or "api_key" in options, f"{path} may expose OPENAI_API_KEY"
    selected = None
    match options.get("mode"):
        case ast.Attribute(value=ast.Name(id="Mode") | ast.Attribute(attr="Mode"), attr=member):
            selected = Mode[member]
        case ast.Constant(value=value):
            assert value is None, f"{path} must pass a Mode member"
    if selected is Mode.DECISIONS:
        assert prefix in _ENDPOINTS, (path, prefix)
        assert factory in ("from_provider", "from_openai"), (path, factory)
        return
    assert prefix in ALIAS_TO_PROVIDER, (path, prefix)
    spec = PROVIDER_SPECS[ALIAS_TO_PROVIDER[prefix]]
    effective = selected or spec.default_mode(name)
    if "blog" in path.parts:
        effective = spec.legacy_modes.get(effective, effective)
    require_mode(spec.provider, effective)


def test_documented_providers_and_modes(capsys):
    errors = ""
    for path, source in example_sources(blog=True):
        if path == Path("docs/concepts/error_handling.md") and "invalid-format" in source:
            exec(compile(source, str(path), "exec"), {})
            errors = capsys.readouterr().out
            assert "provider/model-name" in errors
            assert "perplexity" in errors
            continue
        for call, name in named_calls(ast.walk(ast.parse(source, filename=str(path))), FACTORY_NAMES):
            check_provider(call, name, path)
    assert errors, "Missing configuration error example in docs/concepts/error_handling.md"


def check_syntax(node: ast.AST, path: Path) -> None:
    match node:
        case ast.keyword(arg="validation_context"):
            pytest.fail(f"{path} should pass context instead of validation_context")
        case ast.Constant(value=str(value)) if value.rsplit("/", 1)[-1] in RETIRED_MODELS:
            pytest.fail(f"{path} recommends an obsolete model ID {value}")
        case ast.FunctionDef():
            check_validators(node, path)
        case ast.Call(func=ast.Name(id="eval" | "exec")):
            pytest.fail(f"{path} must not execute generated code")
        case ast.Call(func=ast.Name(id="Field"), keywords=options):
            old = {"min_items", "max_items", "example", "allow_mutation", "regex"}
            assert old.isdisjoint(k.arg for k in options), path


def test_current_examples_avoid_retired_apis():
    retired = RETIRED_APIS.union(
        "asyncio.iscoroutinefunction google.generativeai vertexai.generative_models "
        "instructor.distil instructor.Instructions instructor.FinetuneFormat instructor.exceptions "
        "instructor.hooks instructor.cli.jobs openai.ChatCompletion openai.Completion openai.Embedding "
        "pydantic.validator pydantic.root_validator pydantic.BaseSettings pydantic.FieldValidationInfo "
        "pydantic.parse_obj_as pydantic.parse_file_as pydantic.parse_raw_as "
        "YouTubeTranscriptApi.get_transcript YouTubeTranscriptApi.list_transcripts".split()
    )
    legacy = DEPRECATED_TO_CORE.keys() - {Mode.TOOLS_STRICT}  # Still native on Bedrock.
    retired.update(f"{api}.{mode.name}" for mode in legacy for api in ("Mode", "instructor.Mode"))
    attributes = {"applymap", "parse_obj", "parse_raw", "schema_json", "__fields__", "utcnow", "utcfromtimestamp"}
    public = {
        "instructor": {*instructor.__all__, *FACTORIES, "__version__", *(p.stem for p in Path("instructor").iterdir())}
        - RETIRED_APIS,
        "dsl": dsl.__all__,
        "instructor.dsl": dsl.__all__,
    }
    for path, node in current_nodes():
        match node:
            case ast.Attribute(value=value, attr=name):
                owner = ast.unparse(value)
                assert name not in attributes, (path, name)
                assert f"{owner}.{name}" not in retired, (path, owner, name)
                assert owner not in public or name in public[owner], (path, owner, name)
            case ast.ImportFrom(module=str(module), names=names):
                banned = retired & {module, *(f"{module}.{n.name}" for n in names)}
                assert not banned, (path, banned)
            case ast.alias(name=name):
                assert name not in retired, (path, name)
            case _:
                check_syntax(node, path)


def test_generated_endpoint_matches_the_checked_example():
    root = Path("examples/codegen-from-schema")
    render = run_path(str(root / "create_fastapi_app.py"))["render_app"]
    prompt = "Extract the person from the following: {{biography}}"
    code = render("api/v1/extract_person", "extract_person", "ExtractPerson", prompt)
    assert ast.dump(ast.parse(code)) == ast.dump(ast.parse((root / "run.py").read_text()))
    with pytest.raises(ValueError, match="identifier"):
        render("/x", "class", "Record", "")


@pytest.mark.parametrize("example", EXAMPLES, ids=str)
def test_documented_python(example: CodeExample, eval_example: EvalExample, pytestconfig: pytest.Config) -> None:
    expanded = resolve_snippet(example)
    # Fragments can share imports across a page. An included script must stand alone.
    target = "py38" if "blog" in example.path.parts else "py310"
    eval_example.set_config(target_version=target, ruff_ignore=["F821"] if expanded is example else [])
    ast.parse(expanded.source, filename=str(example), feature_version=(3, 10))
    # Snippet directives are read-only and never run, even on a live concepts page.
    if expanded is not example:
        return eval_example.lint(expanded)
    check, run = eval_example.lint, eval_example.run
    if eval_example.update_examples:
        check, run = eval_example.format, eval_example.run_print_update
    check(example)
    if example.path in LIVE_CONCEPTS and pytestconfig.getoption("run_doc_examples"):
        run(example)


@pytest.mark.parametrize("path", SCRIPTS, ids=str)
def test_standalone_examples_defer_provider_setup(path: Path):
    factories = FACTORY_NAMES | {"OpenAI", "AsyncOpenAI", "Anthropic", "AsyncAnthropic", "Groq"}
    for stmt in ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body:
        guarded = isinstance(stmt, ast.If) and ast.unparse(stmt.test) == "__name__ == '__main__'"
        if guarded or isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        eager = [(call.lineno, name) for call, name in named_calls(ast.walk(stmt), factories)]
        assert not eager, f"{path} sets up a provider at import time: {eager}"
