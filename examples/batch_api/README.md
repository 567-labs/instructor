# Prepare a batch offline

From the repository root, run the example with the appropriate dependencies.

```bash
uv run python examples/batch_api/in_memory_batch_example.py
uv run python examples/batch_api/in_memory_batch_example.py --model anthropic/claude-haiku-5-5
uv run --extra mistral python examples/batch_api/in_memory_batch_example.py --model mistral/mistral-small-latest
```

Each command prints two requests as JSONL with stable custom IDs. It needs no
credentials, writes no files and submits no jobs. Check that the selected model
supports batch processing before submitting a request.

For remote operations, use the [batch CLI](../../docs/cli/batch.md) or
[BatchProcessor](../../docs/concepts/batch.md). These replace the old
`run_batch_test.py` demo. Google GenAI supports interactive extraction,
but Instructor has no Google batch adapter.
