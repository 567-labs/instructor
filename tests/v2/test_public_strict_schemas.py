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


class Contact(BaseModel):
    name: str
    nickname: str | None = None


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.JSON_SCHEMA])
async def test_wire_strictness_is_request_local(asynchronous, mode):
    requests: list[dict[str, Any]] = []
    transport = httpx.chat_reply(requests, Contact(name="Ada"))
    async with httpx.connected("https://openai.invalid/v1", asynchronous, transport) as sdk:
        client = instructor.from_openai(sdk, mode=mode)
        for explicit in (True, None, False):
            options: dict[str, Any] = {} if explicit is None else {"strict": explicit}
            result = await resolve(client.create(Contact, [], model="test", **options), asynchronous)
            assert result.name == "Ada"
            [body] = requests
            requests.clear()
            assert "strict" not in body
            strict = (mode is Mode.JSON_SCHEMA) if explicit is None else explicit
            schema = body["tools"][0]["function"] if mode is Mode.TOOLS else body["response_format"]["json_schema"]
            assert schema.get("strict", False) is strict
            fields = schema.get("parameters", schema.get("schema"))
            assert fields["required"] == (["name", "nickname"] if strict else ["name"])
            if strict:
                assert fields["additionalProperties"] is False
            else:
                assert "additionalProperties" not in fields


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
