---
title: Prepare and process batches
description: Prepare typed requests offline, submit one batch job and validate successful and failed rows by ID.
---

# Batch processing

Use `BatchProcessor` for independent requests that can wait for a
provider's batch service. Preparing rows and parsing saved results are
local operations. Submission sends the inputs to the provider and can
incur charges. Check model availability, pricing and completion windows
before submitting.

## Supported providers

Batches use the same [first-slash format](from_provider.md#provider-string-format)
as ordinary requests. The batch API has its own set of supported
providers. Install the [extra](../installation.md) for your provider
before submitting a job.

| Prefix | Example | SDK extra | Credentials |
| --- | --- | --- | --- |
| `openai/` | `openai/gpt-6-luna` | `openai` | `OPENAI_API_KEY` |
| `anthropic/` | `anthropic/claude-haiku-5-5` | `anthropic` | `ANTHROPIC_API_KEY` |
| `mistral/` | `mistral/mistral-small-latest` | `mistral` | `MISTRAL_API_KEY` |

Google GenAI and Vertex AI are currently outside `BatchProcessor`.

## Basic usage

Prepare two rows in memory. Running this example makes no provider
requests.

```python
from instructor.batch import BatchProcessor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


processor = BatchProcessor("openai/gpt-6-luna", User)
requests = processor.create_batch_from_messages(
    [
        [{"role": "user", "content": "John is 30 years old."}],
        [{"role": "user", "content": "Mina is 32 years old."}],
    ],
    custom_ids=["row-1", "row-2"],
    temperature=None,
)
print(requests.getvalue().decode())
```

The example prints the request contents for inspection. Keep private
inputs out of logs. Pass `file_path="requests.jsonl"` to write the rows
to a file and receive its path instead of a buffer.

### Custom IDs

The defaults are `request-0`, `request-1` and so on. If you supply
`custom_ids`, provide one unique ID per conversation in the same order.
Anthropic IDs must match `[a-zA-Z0-9_-]{1,64}`. Identify a result by
`custom_id` because providers can return rows in a different order.

## Provider setup

- **OpenAI** uses [model-specific endpoint defaults](../integrations/model-selection.md#openai-request-defaults).
  Use the same model for preparation and submission so the job and rows
  target the same endpoint. Responses rows omit temperature and map
  `max_tokens` to `max_output_tokens`. See [Batch availability](https://developers.openai.com/api/docs/guides/batch).
- **Anthropic** sends a native tool schema. The provider ignores job metadata.
- **Mistral** sets the model on the whole job. Use a separate job for
  each model.

OpenAI uses strict schemas by default. Every named field is required
in the output, including fields with defaults. Nullable fields allow
`null`. Use a list of key/value records for arbitrary keys in strict
schemas. If the endpoint supports it, you can pass `strict=False`
to `create_batch_from_messages()`.

## Submit and check a job

After inspecting the rows, use `batch_id = processor.submit_batch(requests)`
to submit the buffer or file path **once**. Save the returned ID. When
checking progress, reuse that ID.

`processor.get_batch_status(batch_id)["status"]` returns the provider's
own status. A job that has finished can contain both successful and
failed rows.

| Provider | When to retrieve results |
| --- | --- |
| OpenAI | `completed`, `expired` or `cancelled`. Retrieval reads the available output and error files. |
| Anthropic | `ended`. A batch can contain only errors. |
| Mistral | `SUCCESS`. Retrieval requires an output file. |

If you poll, set a delay and a deadline. An application timeout can
leave the remote job running. Check its status before resubmitting.

## Processing results

Pass the processor, job ID and destination path to this function to
download and check the results of a finished job.

```python
from instructor.batch import BatchError, BatchProcessor


def report(processor: BatchProcessor, batch_id: str, path: str) -> None:
    for row in processor.iter_results(batch_id, path):
        if isinstance(row, BatchError):
            print(row.custom_id, row.error_type)
        else:
            print(row.custom_id, row.usage)
```

### Process a large result file

`iter_results` downloads on first iteration and validates one row at a
time. `processor.get_results(batch_id, "results.jsonl")` uses that same
single download and returns a list parsed from the saved file. Built-in
providers replace an existing file only after a successful transfer. Use
a private path. OpenAI and Mistral SDKs may buffer the download internally.

### In-memory processing

`processor.retrieve_results(batch_id)` returns all results without
writing a local file. For already downloaded JSONL, pass the **contents**
to `processor.parse_results(content)` to avoid another download.
The [in-memory example](../examples/batch_in_memory.md) also shows how to
build a request buffer.

### Inspect failures

A `BatchSuccess` contains the validated `result` and any reported
`usage`. A `BatchError` contains `error_type`, `error_message` and
the original record in `raw_data` when available. Output cut off by a
token limit produces `error_type="incomplete_output"` even when part
of the answer parses successfully.

Both `BatchProcessor` and `BatchJob` validate the JSON value `null`.
For example, `RootModel[int | None]` accepts it and returns a model
whose `.root` is `None`. In `BatchProcessor`, a model that rejects
`null` produces a `parsing_error`. Missing content produces an
`extraction_error` unless the provider reported a more specific error.
For older Chat Completions files, `BatchJob` reads the matching tool
arguments when the message text is empty or contains only whitespace.

For a materialized collection, `get_results_by_custom_id()` indexes
rows, `filter_errors()` and `filter_successful()` keep matching rows,
and `extract_results()` returns just the successful values. Import these
helpers from `instructor.batch`. Inspect failures before deciding which
rows to resubmit.

## CLI commands

Install `cli` alongside your provider extra. See the [batch CLI](../cli/batch.md)
for preparing a file, checking job status and downloading results.
