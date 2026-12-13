import re
import sys
from importlib.metadata import metadata
from pathlib import Path

import pytest
from pytest_examples import find_examples

from scripts.check_docs import main


@pytest.mark.parametrize("kind", ["headings", "metadata", "links"])
def test_markdown_sources_are_consistent(monkeypatch, kind):
    monkeypatch.setattr(sys, "argv", ["check_docs", kind, "--strict"])
    main()


@pytest.mark.parametrize(("kind", "line"), [("headings", 11), ("links", 12)])
def test_fenced_examples_preserve_diagnostic_line_numbers(tmp_path, monkeypatch, capsys, kind, line):
    source = tmp_path / "guide.md"
    source.write_text(
        "---\ndescription: example\n---\n# Guide\n~~~~md\n~~~\n"
        "# Repeated\n[example](absent.md)\n~~~\n~~~~\n### Skipped\n[broken](missing.md)\n"
    )
    monkeypatch.setattr(sys, "argv", ["check_docs", kind, "--strict", "--file", str(source)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert re.findall(r"Line (\d+):", capsys.readouterr().out) == [str(line)]


def test_install_commands_refer_to_published_extras():
    extras = set(metadata("instructor").get_all("Provides-Extra") or ())
    guides = (p for p in Path("docs").rglob("*.md") if p.parts[1] not in {"blog", "templates"})
    for path in (*Path(".").glob("README*.md"), Path("docs/llms.txt"), *guides):
        groups = re.findall(r"instructor\[([\w,-]+)\]", path.read_text())
        requested = {name.replace("_", "-") for group in groups for name in group.split(",")}
        assert requested <= extras, (path, requested - extras)


@pytest.mark.parametrize("path", [*sorted(Path("docs/cli").glob("*.md")), Path("docs/concepts/batch.md")], ids=str)
def test_documented_commands_parse_without_running_them(path: Path):
    import shlex

    from typer.main import get_command

    from instructor.cli.cli import app

    root = get_command(app)
    for example in re.findall(r"^instructor (.+)$", path.read_text(), re.M):
        command, args = root, shlex.split(example)
        while args and args[0] in (children := getattr(command, "commands", {})):
            command = children[args.pop(0)]
        if args == ["--help"]:
            continue
        assert not hasattr(command, "commands"), (path, example)
        with command.make_context(command.name, args) as ctx:
            assert not ctx.args, (path, example)


def test_architecture_walkthrough_runs_offline():
    (example,) = find_examples("docs/architecture.md")
    exec(compile(example.source, "docs/architecture.md", "exec"), {})
