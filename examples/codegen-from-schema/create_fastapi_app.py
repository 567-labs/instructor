"""Generate an extraction endpoint from a trusted local schema and prompt."""

import json
import keyword
from pathlib import Path

from jinja2 import Environment, meta


def render_app(api_path: str, task_name: str, title: str, prompt: str) -> str:
    variables = sorted(meta.find_undeclared_variables(Environment().parse(prompt)))
    for name in (task_name, title, *variables):
        if not name.isidentifier() or keyword.iskeyword(name) or name.startswith("_"):
            raise ValueError(f"Expected a public Python identifier, got {name!r}")
    fields = "\n".join(f"    {name}: str" for name in variables) or "    pass"
    path = "/" + api_path.lstrip("/")
    return f"""from contextlib import asynccontextmanager

from fastapi import FastAPI
from jinja2 import Template
from models import {title}
from openai import AsyncOpenAI
from pydantic import BaseModel

import instructor


class TemplateVariables(BaseModel):
{fields}


class RequestSchema(BaseModel):
    template_variables: TemplateVariables
    model: str
    temperature: float | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncOpenAI() as sdk:
        app.state.client = instructor.from_openai(sdk)
        yield


app = FastAPI(lifespan=lifespan)
prompt = Template({prompt!r})


@app.post({path!r}, response_model={title})
async def {task_name}(request: RequestSchema) -> {title}:
    message = prompt.render(**request.template_variables.model_dump())
    return await app.state.client.create(
        response_model={title},
        messages=[{{"role": "user", "content": message}}],
        **request.model_dump(exclude={{"template_variables"}}, exclude_none=True),
    )
"""


def create_app(
    api_path: str, task_name: str, json_schema_path: str, prompt_template: str
) -> str:
    from datamodel_code_generator import (
        DataModelType,
        Formatter,
        InputFileType,
        generate,
    )

    source = Path(json_schema_path)
    title = json.loads(source.read_text(encoding="utf-8"))["title"]
    app = render_app(api_path, task_name, title, prompt_template)
    generate(
        input_=source,
        input_file_type=InputFileType.JsonSchema,
        output_model_type=DataModelType.PydanticV2BaseModel,
        output=Path("models.py"),
        formatters=[Formatter.BUILTIN],
        disable_timestamp=True,
    )
    return app


if __name__ == "__main__":
    app = create_app(
        "/api/v1/extract_person",
        "extract_person",
        str(Path(__file__).with_name("input.json")),
        "Extract the person from the following: {{biography}}",
    )
    Path("run.py").write_text(app, encoding="utf-8")
