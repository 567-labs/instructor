# Live provider contracts

Each selected case makes a real provider request. SDK and validation retries can add calls.
Use the [offline suite](../../../CONTRIBUTING.md#testing) for development.

Collect the cases and their provider IDs without sending requests.

```bash
uv run --no-sync pytest --collect-only -q tests/llm/test_core_providers
```

With a configured account, select one provider and contract.

```bash
uv run --no-sync pytest -m "llm(provider='google')" -rs tests/llm/test_core_providers/test_basic_extraction.py
```

Configure the matching provider SDK and API key. The core Google and OpenRouter
runs also require `GOOGLE_GENAI_MODEL` and `OPENROUTER_MODEL`, respectively.
OpenRouter accepts a nested ID with or without the outer `openrouter/` prefix.
The [documented model checks](../test_current_doc_models.py) use the model catalog
directly, including DeepSeek and Together. The [Decisions contracts](../test_decisions/) require a separate paid opt-in.

[Azure](../test_azure/) and [Bedrock](../test_bedrock/)
have separate tests that need a configured deployment or AWS account. To limit
paid calls, CI checks only the documented Groq model when a key is available.
You can run more Groq cases in the [factory](test_basic_extraction.py)
and [explicit mode](../../v2/test_provider_modes.py) suites. The
[Google suite](../test_genai/) includes separate cases for Vertex AI.

## Adding coverage

- Use `core_client` for shared contracts. [Provider specs](../../../instructor/v2/core/provider_specs.py) supply the initial mode and [shared_config.py](../shared_config.py) selects the live scenarios.
- Add a model-specific exception to the shared matrix only when needed. Missing credentials and excluded capabilities appear as skips before client setup.
- Each fully configured primary core job requires the documented case and both factory calls to pass. For Google and OpenRouter without a model setting, only the documented case can run.
- Use [public client tests](test_public_clients.py) to compare a factory-created client with a wrapper around its SDK.
- Force failures and count attempts [offline](../../v2/README.md). For example, the [factory test](../../coverage/test_auto_client_coverage.py) checks the Anthropic token limit on the wire and simulates a truncated reply in both clients.
