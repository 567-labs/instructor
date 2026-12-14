# Live provider tests

[Extraction, streaming and media tests](test_extraction.py) share [capabilities](shared_config.py) and use the registered [SDK modes](../../instructor/v2/core/provider_specs.py). Add a case for the behavior you want to check. Parametrize `provider` with the routes that support it. Keep payload or failure simulations in the [offline suite](../v2/README.md).

```bash
uv sync --locked --group live-tests --extra google-genai
uv run --no-sync pytest --collect-only -q -m "llm(provider='google')" tests/llm
```

Collection sends no requests. Remove `--collect-only` to run the selected cases. Local tests skip if the matching credentials or SDK are missing. Provider calls may incur charges.

| Route | Selection |
| --- | --- |
| Google and OpenRouter | A key runs the documented model. Set `GOOGLE_GENAI_MODEL` or `OPENROUTER_MODEL` to enable the full suite. Keep nested model IDs such as `google/gemini-3.8-flash` intact. |
| DeepSeek, Groq and Together | A key runs the documented model only. |
| Other API keys | Run the shared contracts for supported features. Cohere accepts `CO_API_KEY` or `COHERE_API_KEY`. |
| Azure, Bedrock and Vertex | Local runs require [account settings](shared_config.py). Set `GOOGLE_CLOUD_LOCATION=global` for Vertex models that require the global endpoint. |
| [Decisions](test_decisions/test_live_decisions.py) | Set the matching API key and pass `--run-decisions-live` to `pytest tests/llm/test_decisions`. Model overrides use `OPENAI_DECISIONS_MODEL`, `OPENROUTER_DECISIONS_MODEL` or `TYPESAFE_DECISIONS_MODEL`. |

[CI](../../.github/workflows/test.yml) runs each selected route with a configured key in its own job. Only the test step receives that route’s key. Repository model variables take precedence over secrets. Paid Decisions jobs require `INSTRUCTOR_RUN_DECISIONS_LIVE=true`.

A full job requires the documented case and both sync and async factory calls to pass. Decisions requires both calls. CI checks the required cases before setup, treats missing SDKs as errors and stops the job on its first failure. Instructor and SDK request retries still apply.
