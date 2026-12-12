# Generate a FastAPI extraction endpoint

Install `uv pip install "instructor[openai,templates]" fastapi uvicorn`.
Set `OPENAI_API_KEY` and run `uvicorn run:app` from this directory.
The sample accepts a model ID and `template_variables.biography` at
`POST /api/v1/extract_person`. Leave out `temperature` to use the model
default. Each request makes a provider call.

To generate your own app, install `datamodel-code-generator>=0.108`. Use a
trusted JSON Schema and prompt. The schema title and task name must be
Python identifiers. Run the generator in an empty directory because it
writes `models.py` and `run.py` in the current directory.

```bash
mkdir output && cd output
python ../create_fastapi_app.py
```

The `create_app` helper generates the models and returns the endpoint
source. Generation does not require credentials or call an LLM.
