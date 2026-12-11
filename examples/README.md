# Instructor examples

Start with the [installation guide](../docs/installation.md) and the
[example index](../docs/examples/index.md). The base install works without a
provider SDK. To make requests, install the extras for the providers you use.
Live examples send data to a service and may incur charges.

## Runnable examples

- [Extract tables](vision/run_table.py), [trace competitors to slides](vision/slides.py),
  [draft ads](vision/image_to_ad_copy.py), or [check circle coordinates](vision/run.py).
  The circle example additionally requires Pillow.
- [Prepare batch requests](batch_api/README.md) without a provider call.
- [Cache a response](caching/run.py) in memory, [on disk](caching/example_diskcache.py)
  or [in Redis](caching/example_redis.py).
- [Save validated fields to SQLite](sqlmodel/run.py) and let the database assign the ID.
- [Generate a program](gpt-engineer/generate.py) or [propose a change](gpt-engineer/refactor.py).
  Both print untrusted model output for review. Neither writes or executes it.
- [Bind a search value to a fixed SQL query](safer_sql_example/safe_sql.py).
- [Build a FastAPI endpoint](codegen-from-schema/readme.md) from an OpenAPI document.
- [Check source quotes](citation_with_extraction/README.md) or stream them from a local FastAPI app.
- [Trace a FastAPI app](logfire-fastapi/Readme.md) with one shared async client.
- [Calculate with validated arithmetic](calculation/run.py) without executing generated code.
- [Rank search results](reranker/run.py) and [generate context for overlapping passages](situate_context/run.py).

## Where earlier examples moved

The guides below replace standalone copies that used older models, retried live
requests or duplicated the library's CLI. The guide code is checked with
`uv run --extra dev --extra sqlmodel pytest tests/docs`. The repository keeps the original
fixtures, images and example results.

| Earlier example | Maintained example |
| --- | --- |
| `query_planner_execution` and planner diagram scripts | [Validate a task plan](../docs/examples/planning-tasks.md) and [execute shared prerequisites once](task_planner/task_planner_topological_sort.py). |
| Citation deployment and diagram scripts | [Quote validation](../docs/examples/exact_citations.md) and [local app](citation_with_extraction/README.md) |
| `fastapi_app/script.py`, `logfire-fastapi/test.py` | Run [main.py](fastapi_app/main.py) to print the schema. Use the [local HTTP example](logfire-fastapi/Readme.md) for streaming. |
| `match_language/run_v1.py`, `match_language/run_v2.py` | Install `instructor[openai]` and `langdetect`. Run [run.py](match_language/run.py) with or without `--baseline` against the same passages. |
| `evals/streamlit.py` | Run `streamlit run examples/evals/dashboard.py` to explore the [bundled data](evals/dashboard.py). |
| `simple-extraction`, `automodel`, `patching` | [First extraction](../docs/getting-started.md), [client setup](../docs/concepts/from_provider.md), [parallel tools](../docs/concepts/parallel.md) |
| `batch_api/run_batch_test.py` | [Batch CLI](../docs/cli/batch.md) and [processing results](../docs/concepts/batch.md) |
| `caching_prototype`, `caching/lru.py` | [Caching and isolation](../docs/concepts/caching.md) |
| `asyncio-benchmarks`, `tenacity-benchmarks` | [Async clients](../docs/concepts/from_provider.md#async-clients), [retry policies](../docs/concepts/retrying.md), [offline benchmarks](../benchmarks/instructor_2.py) |
| `open_source_examples`, `avail/run_mixtral.py`, `proscons` | [Compatible endpoints](../docs/examples/open_source.md), [availability](avail/run.py), [Ollama](../docs/examples/ollama.md) |
| `cohere`, `watsonx` | [Cohere](../docs/integrations/cohere.md), [Watsonx](../docs/examples/watsonx.md) |
| `auto-ticketer`, `knowledge-graph`, `resolving-complex-entities` | [Action items](../docs/examples/action_items.md), [knowledge graphs](../docs/examples/knowledge_graph.md), [entity resolution](../docs/examples/entity_resolution.md) |
| `classification`, `validated-multiclass`, `batch-classification` | [Classification](../docs/examples/classification.md), [bulk classification](../docs/examples/bulk_classification.md), [LangSmith](../docs/examples/batch_classification_langsmith.md) |
| `groq/groq_example2.py` | [Groq integration](../docs/integrations/groq.md) |
| `logging`, `retry` and `logfire` | [Logging](../docs/concepts/logging.md), [retry policies](../docs/concepts/retrying.md) and [local tracing](logfire-fastapi/Readme.md) |
| `iterables`, `partial_streaming` | [Stream items](../docs/concepts/iterable.md), [stream partial fields](../docs/concepts/partial.md) and [measure offline](../benchmarks/README.md) |
| `parallel`, `union` and `fizzbuzz` | [Parallel tools](../docs/concepts/parallel.md), [unions](../docs/concepts/unions.md) and [validated arithmetic](calculation/run.py) |
| `vision/run_raw.py` | [Product images](../docs/examples/image_to_ad_copy.md) and [search queries](../docs/examples/search.md) |
| `extract-table`, `extracting-pii`, `decimals` | [Tables](../docs/examples/tables_from_vision.md), [receipts](../docs/examples/extracting_receipts.md), [personal information](../docs/examples/pii.md), [decimals](../docs/examples/using_decimals.md) |
| `validators`, `citations`, `hooks` | [Validation](../docs/concepts/validation.md), [citations](../docs/concepts/citation.md), [hooks](../docs/concepts/hooks.md) |
| `synethic-data`, `youtube-clips` | [Synthetic examples](../docs/examples/examples.md), [YouTube clips](../docs/examples/youtube_clips.md) |
