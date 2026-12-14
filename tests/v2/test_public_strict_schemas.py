from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

import instructor
from instructor import Mode
from instructor.batch import BatchProcessor
from tests import openai_http as httpx
from tests.coverage._streams import resolve
from tests.v2._answers import wire_schema


class Contact(BaseModel):
    name: str
    nickname: str | None = None


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.JSON_SCHEMA])
async def test_wire_strictness_is_request_local(asynchronous, mode):
    requests: list[dict[str, Any]] = []
    transport = httpx.chat_reply(requests, Contact(name="Ada"))
    required = {True: ["name", "nickname"], False: ["name"]}
    async with httpx.connected("https://openai.invalid/v1", asynchronous, transport) as sdk:
        client = instructor.from_openai(sdk, mode=mode)
        for options, strict in (({"strict": True}, True), ({}, mode is Mode.JSON_SCHEMA), ({"strict": False}, False)):
            result = await resolve(client.create(Contact, [], model="test", **options), asynchronous)
            assert result.name == "Ada"
            [body] = requests
            requests.clear()
            spec, fields = wire_schema(mode, body)
            assert spec.get("strict", False) is strict
            assert fields["required"] == required[strict]
            assert ("additionalProperties" in fields) is strict
            assert fields.get("additionalProperties", False) is False


@pytest.mark.parametrize("write_file", [False, True])
def test_permissive_batch_preserves_mapping_schema(tmp_path: Path, write_file: bool) -> None:
    class Stock(BaseModel):
        counts: dict[str, int]

    batch = BatchProcessor("openai/test", Stock)
    path = str(tmp_path / "batch.jsonl") if write_file else None
    output = batch.create_batch_from_messages([[]], path, strict=False)
    text = output.getvalue() if isinstance(output, io.BytesIO) else Path(output).read_bytes()
    definition = json.loads(text)["body"]["response_format"]["json_schema"]
    assert definition["strict"] is False
    assert definition["schema"]["properties"]["counts"]["additionalProperties"] == {"type": "integer"}
