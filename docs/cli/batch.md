---
title: Run batch jobs from the command line
description: Prepare JSONL requests, submit and monitor batch jobs, and save or validate results from OpenAI, Anthropic and Mistral.
---

# Run batch jobs from the command line

## Supported Providers

Install the `cli` extra with the SDK for your provider and set that
provider's credentials. For the OpenAI example, use
`uv add "instructor[cli,openai]"` and set `OPENAI_API_KEY`.

## Creating a Batch Job

Make a Python module named `records` importable in the same environment.

```python
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int
```

Save one conversation per line in `messages.jsonl`.

```jsonl
[{"role":"user","content":"Jason is 25."}]
[{"role":"user","content":"Noor is 31."}]
```

Build the request file locally. Only use a response class from a trusted
module, because importing it runs Python code.

```bash
instructor batch create --model openai/gpt-6-luna --messages-file messages.jsonl --response-model records.User --output-file requests.jsonl
```

If generation fails, `batch create` exits with status 1 and leaves any
existing output file untouched. Submit the file only after a successful exit.

### Create From File with Metadata Support

Inspect the request file before submitting it. Submission sends your data to
the provider and can incur charges. Reuse the same model ID so the endpoint
matches the requests. OpenAI supports an optional description.

```bash
instructor batch create-from-file --file-path requests.jsonl --model openai/gpt-6-luna --description "Extract users"
```

### List Jobs with Enhanced Display

```bash
instructor batch list --provider openai --full-id
```

Use `--live --poll 10` to refresh every ten seconds. Stop monitoring
with Ctrl+C. Set `BATCH_ID` to the job ID for the examples below.

## Job Management Operations

### Retrieving Batch Results

Download the provider's JSONL results. For an OpenAI job, the download
includes both successful and failed requests when the files are available.

```bash
instructor batch results --model openai/gpt-6-luna --batch-id "$BATCH_ID" --output-file results.jsonl
```

Use [BatchProcessor](../concepts/batch.md#processing-results) in Python to
validate the records and inspect errors. Match results by `custom_id`.

### Downloading Raw Files (Legacy)

The older download command selects a provider directly.

```bash
instructor batch download-file --provider openai --batch-id "$BATCH_ID" --download-file-path results.jsonl
```

### Cancelling a Batch Job

Request cancellation for an active job. Completed work may still be billed.

```bash
instructor batch cancel --provider openai --batch-id "$BATCH_ID"
```

### Deleting a Batch Job

The Mistral integration can delete a job if the installed SDK supports it.
Check the provider and job ID carefully before deleting anything.

## Provider Support Matrix

| Provider | SDK extra | List, create, cancel and download | Delete through Instructor |
| --- | --- | --- | --- |
| OpenAI | `openai` | Yes | No |
| Anthropic | `anthropic` | Yes | No |
| Mistral | `mistral` | Yes | Requires an SDK with the delete endpoint |

## Enhanced Features

Use `instructor batch --help` for subcommands. Older scripts using
`--use-anthropic` can switch to `--provider anthropic` or a model ID
with the `anthropic/` prefix, according to the command.
