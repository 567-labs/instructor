import re
from importlib.metadata import metadata
from pathlib import Path

import pytest
from pytest_examples import CodeExample, EvalExample, find_examples

from tests.docs._examples import format_or_lint


@pytest.mark.parametrize("example", list(find_examples("README.md", "docs/index.md")), ids=str)
def test_readme(example: CodeExample, eval_example: EvalExample):
    format_or_lint(example, eval_example)


def test_install_commands_refer_to_published_extras():
    extras = set(metadata("instructor").get_all("Provides-Extra") or ())
    paths = [*Path(".").glob("README*.md"), Path("docs/llms.txt"), *Path("docs").rglob("*.md")]
    for path in paths:
        if path.parts[1:2] in (("blog",), ("templates",)):
            continue
        for group in re.findall(r"instructor\[([\w,-]+)\]", path.read_text()):
            assert set(group.replace("_", "-").split(",")) <= extras, (path, group)


def test_documented_commands_parse_without_running_them():
    import shlex

    from typer.main import get_command

    from instructor.cli.cli import app

    root = get_command(app)
    for path in (*Path("docs/cli").glob("*.md"), Path("docs/concepts/batch.md")):
        for example in re.findall(r"^instructor (.+)$", path.read_text(), re.M):
            command, args = root, shlex.split(example)
            while args and args[0] in (children := getattr(command, "commands", {})):
                command = children[args.pop(0)]
            if args == ["--help"]:
                continue
            assert not hasattr(command, "commands"), (path, example)
            with command.make_context(command.name, args) as ctx:
                assert not ctx.args, (path, example)


def test_architecture_walkthrough_runs_offline(eval_example: EvalExample):
    (example,) = find_examples("docs/architecture.md")
    format_or_lint(example, eval_example)
    exec(compile(example.source, "docs/architecture.md", "exec"), {})
