"""MkDocs silently omits a snippet if its markers disappear."""

import re
from pathlib import Path


def test_published_contributor_sections_have_matching_source_markers():
    page = Path("docs/contributing.md").read_text()
    source = Path("CONTRIBUTING.md").read_text()
    sections = re.findall(r'--8<-- "CONTRIBUTING.md:([^"]+)"', page)
    assert sections and len(sections) == len(set(sections))
    for name in sections:
        start, end = f"[start:{name}]", f"[end:{name}]"
        assert source.count(start) == source.count(end) == 1
        assert source.index(start) < source.index(end)


def test_async_call_table_matches_the_python_api():
    from inspect import isasyncgenfunction, iscoroutinefunction

    from instructor.core.client import AsyncInstructor, AsyncResponse, Instructor, Response

    page = Path("docs/api.md").read_text()
    table = dict(re.findall(r"^\| `(create\w*)` \| .+ \| `(await|async for)` \|$", page, re.M))
    for client in (Instructor, AsyncInstructor, Response, AsyncResponse):
        members = page.split(f"::: instructor.core.client.{client.__name__}\n")[1].split("members: [")[1].split("]")[0]
        assert table.keys() == {n for n in dir(client) if n.startswith("create")} <= set(members.split(", "))
    for method, call in table.items():
        check = iscoroutinefunction if call == "await" else isasyncgenfunction
        assert check(getattr(AsyncInstructor, method))
        assert iscoroutinefunction(getattr(AsyncResponse, method)) == (call == "await" or method == "create_iterable")
    assert "await client.responses.create_iterable(" in page
