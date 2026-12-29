"""``parse_from_file`` reads a JSONL results file line by line.

It used to read the whole file and hand the text to ``parse_from_string``, which
kept the file, the stripped copy and the list of lines alive at once: a 32 MiB
results file peaked at about 98 MiB. The file is now iterated, and
``parse_from_string`` keeps its behaviour for callers that already hold a string.
"""

import json
import tracemalloc

import pytest
from pydantic import BaseModel

from instructor.batch import BatchJob


class Person(BaseModel):
    name: str
    age: int


def _line(name: str, age: int) -> str:
    body = {"choices": [{"message": {"content": json.dumps({"name": name, "age": age})}}]}
    return json.dumps({"custom_id": name, "response": {"body": body}}) + "\n"


def test_parse_from_file_returns_every_row(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text(_line("Ada", 30) + "\n" + _line("Grace", 40), encoding="utf-8")

    ok, errors = BatchJob.parse_from_file(str(path), Person)

    assert errors == []
    assert [(p.name, p.age) for p in ok] == [("Ada", 30), ("Grace", 40)]


def test_parse_from_file_does_not_delegate_to_parse_from_string(tmp_path, monkeypatch):
    path = tmp_path / "results.jsonl"
    path.write_text(_line("Ada", 30), encoding="utf-8")

    def _fail(*_args, **_kwargs):
        raise AssertionError("parse_from_file must not build the whole file as a string")

    monkeypatch.setattr(BatchJob, "parse_from_string", classmethod(lambda cls, *a, **k: _fail()))

    ok, errors = BatchJob.parse_from_file(str(path), Person)

    assert errors == []
    assert [p.name for p in ok] == ["Ada"]


def test_parse_from_string_still_parses_a_string():
    ok, errors = BatchJob.parse_from_string(_line("Ada", 30) + _line("Grace", 40), Person)

    assert errors == []
    assert [p.name for p in ok] == ["Ada", "Grace"]


def test_parse_from_file_does_not_hold_the_whole_file(tmp_path):
    """Peak memory stays near one row, not the file's size times three."""
    path = tmp_path / "results.jsonl"
    body = {"choices": [{"message": {"content": json.dumps({"name": "Ada", "age": 30})}}]}
    row = json.dumps({"custom_id": "row", "response": {"body": body}, "pad": "x" * 8192}) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for _ in range(512):
            handle.write(row)

    size = path.stat().st_size
    tracemalloc.start()
    try:
        ok, errors = BatchJob.parse_from_file(str(path), Person)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert errors == []
    assert len(ok) == 512
    assert peak < 2 * size, f"peak {peak / 2**20:.1f} MiB for a {size / 2**20:.1f} MiB file"
