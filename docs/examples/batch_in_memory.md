---
title: Prepare a batch in memory
description: Build and inspect JSONL locally, then submit and retrieve results with the same model.
---

# Prepare a batch in memory

`BatchProcessor.create_batch_from_messages()` returns a `BytesIO` buffer
when you omit `file_path`. You can prepare and inspect the requests without
contacting a provider. Pass a file path for larger inputs to avoid keeping the
entire batch in memory.

## Quick Start

The [runnable example](https://github.com/567-labs/instructor/blob/main/examples/batch_api/in_memory_batch_example.py)
prints two JSONL rows. Use a unique custom ID for every input. An ID makes it
possible to match a result to a request when results arrive out of order.

```python
--8<-- "examples/batch_api/in_memory_batch_example.py"
```

## Provider support

You can prepare OpenAI Chat and Anthropic requests with the base installation.
For Mistral, install `instructor[mistral]` to generate the provider's schema.
To submit a job, install the matching [SDK extra](../installation.md), set the
provider credential and check that the model supports batch processing.
Google Gen AI has no Instructor batch adapter.

## Submit once

Review the data before you submit it. Submission creates a remote job and
may incur charges. Use the same model to prepare and submit each request.

```python
model = "openai/gpt-6-luna"
processor = BatchProcessor(model, User)
with prepare(model) as requests:
    batch_id = processor.submit_batch(requests)
```

Save the batch ID. If your process restarts, look up the job by ID before
submitting another copy. You can check its status with
`processor.get_batch_status(batch_id)` or the [batch CLI](../cli/batch.md).

## Read the results

After the job finishes, retrieve validated records and handle failed requests
separately. Avoid logging sensitive raw provider responses.

```python
from instructor.batch import BatchError

for row in processor.retrieve_results(batch_id):
    if isinstance(row, BatchError):
        print(row.custom_id, row.error_type)
    else:
        print(row.custom_id, row.result.name)
```

See [batch processing](../concepts/batch.md#processing-results) to stream
large results from a file, and the [OpenAI batch tutorial](batch_job_oai.md)
for a file-based example.
