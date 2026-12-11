from contextlib import asynccontextmanager

from fastapi import FastAPI
from jinja2 import Template
from models import ExtractPerson
from openai import AsyncOpenAI
from pydantic import BaseModel

import instructor


class TemplateVariables(BaseModel):
    biography: str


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
prompt = Template("Extract the person from the following: {{biography}}")


@app.post("/api/v1/extract_person", response_model=ExtractPerson)
async def extract_person(request: RequestSchema) -> ExtractPerson:
    message = prompt.render(**request.template_variables.model_dump())
    return await app.state.client.create(
        response_model=ExtractPerson,
        messages=[{"role": "user", "content": message}],
        **request.model_dump(exclude={"template_variables"}, exclude_none=True),
    )
