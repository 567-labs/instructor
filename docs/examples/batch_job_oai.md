---
title: Generate question and answer pairs with OpenAI Batch
description: Prepare a request file offline, submit it once and validate each result against its source passage.
---

# Bulk generation of synthetic data

For a retrieval evaluation, generate one question and answer per passage.
Ask for a verbatim quote so you can check each result against its source.
Use the [OpenAI Batch API](../concepts/batch.md) when you can wait for
results. Check the [current pricing](https://openai.com/api/pricing/)
and model availability for your project.

## Getting started

The base install can prepare OpenAI Chat Completions requests locally.
Save this example as `questions.py`. Use a private working directory.
Running the script creates a file only if the path is unused.

```python
from instructor.batch import BatchProcessor
from pydantic import BaseModel


class QuestionAnswerPair(BaseModel):
    question: str
    answer: str
    quote: str


passages = {
    "ferry": "The last ferry leaves at 18:00.",
    "museum": "The museum closes on Tuesdays.",
}
processor = BatchProcessor("openai/gpt-6-luna", QuestionAnswerPair)


if __name__ == "__main__":
    messages = [
        [
            {
                "role": "system",
                "content": "Write one question, answer it and quote the source exactly.",
            },
            {"role": "user", "content": text},
        ]
        for text in passages.values()
    ]
    requests = processor.create_batch_from_messages(
        messages, custom_ids=list(passages), temperature=None
    )
    with open("requests.jsonl", "xb") as file:
        file.write(requests.getvalue())
```

## Submit the file

Install `instructor[cli,openai]` and set `OPENAI_API_KEY`. Review the
file first. The next command uploads it and starts a billable job.

```sh
instructor batch create-from-file --file-path requests.jsonl --model openai/gpt-6-luna
```

Save the job ID as `BATCH_ID`. Use the [batch CLI](../cli/batch.md) to
check its status. Once it finishes, download results to an unused path.

```sh
instructor batch results --model openai/gpt-6-luna --batch-id "$BATCH_ID" --output-file results.jsonl
```

## Parsing the generated response

Results may arrive out of order. Match each row to its passage by
`custom_id`. Run this next to `questions.py`.

```python
from pathlib import Path

from instructor.batch import BatchError
from questions import passages, processor

for row in processor.parse_results(Path("results.jsonl").read_text(encoding="utf-8")):
    if isinstance(row, BatchError):
        print(row.custom_id, row.error_type)
        continue
    quote = row.result.quote
    if not quote.strip() or quote not in passages[row.custom_id]:
        print(row.custom_id, "missing source quote")
        continue
    print(row.custom_id, row.result.question, row.result.answer)
```

The check confirms that the quote occurs in the correct passage.
Review whether it actually supports the answer before using the pair
in an evaluation. Keep the original ID-to-passage mapping with the job
ID and retry only the rows that need attention.
