# Testing the Instructor runtime

For a focused OpenAI or Anthropic check, install the development extra and
the lint group. No API keys are required.

```bash
uv sync --locked --extra dev --group lint
uv run --no-sync pytest -m "not llm" tests/v2/test_registry.py tests/v2/test_responses_sdk_contract.py
uv run --no-sync ruff check instructor tests
```

For the full offline suite and type checks, follow the
[CI commands](../../CONTRIBUTING.md#testing).

## Choosing a test

Find the relevant code and a prior PR in the
[guide to recurring bugs](UNIFICATION_OPPORTUNITIES.md).

- [Provider specs](test_provider_specs.py) check the registry against the declared modes. [Handler tests](test_handlers_parametrized.py) check every binding. Providers sharing the OpenAI or Google adapter must bind the same functions to the same instance. Each shared mode then runs one set of request, parsing, retry and token-limit tests. A provider with its own handler module gets its own cases.
- [Request isolation](test_retry_isolation_contract.py) and [stream ownership](test_request_local_streaming.py) exercise concurrent calls.
- [Budget tests](test_retry_budget.py) and [wire contracts](test_responses_sdk_contract.py) cover retry decisions and payloads.
- [Guide tests](../docs/test_current_provider_guides.py) check model names and execute introductory examples against mocked SDK transports.
- [Install checks](../packaging/check_package.sh) build a wheel and exercise isolated dependency profiles.

See the [invariant evidence](../../benchmarks/invariants.md) for generated
tests, proof assumptions and known counterexamples. Tests marked `llm`
can send live requests and incur charges.
