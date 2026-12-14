# Where to fix recurring bugs

Start with the invariant that failed. The reference PRs describe real
regressions. A new counterexample belongs at the narrowest boundary that
covers all affected callers.

| Symptom | Shared implementation | Offline check | Example PRs |
| --- | --- | --- | --- |
| An explicit setting disappears or leaks into a completion | [SDK options](../../instructor/v2/auto_client.py) and [tool choice](../../instructor/v2/providers/openai/schema.py) | [Gateway wire test](test_gateway_clients.py) and [all handlers](test_handlers_parametrized.py) | [#2950](https://github.com/567-labs/instructor/pull/2950), [#2963](https://github.com/567-labs/instructor/pull/2963), [#2883](https://github.com/567-labs/instructor/pull/2883) |
| The provider signals a limit but extraction succeeds | [Completion and stream handling](../../instructor/v2/core/streaming.py) | [Token limits](test_token_limit_contract.py) | [#2923](https://github.com/567-labs/instructor/pull/2923), [#2991](https://github.com/567-labs/instructor/pull/2991) |
| Interleaved tools or split JSON produce false items | [Chat events](../../instructor/v2/providers/_chat.py) and [item boundaries](../../instructor/v2/dsl/iterable.py) | [Generated fragment cases](../coverage/test_provider_boundary_properties.py) | [#2927](https://github.com/567-labs/instructor/pull/2927), [#2948](https://github.com/567-labs/instructor/pull/2948) |
| An unrelated tool supplies a valid record | [Tool names and stream slots](../../instructor/v2/core/tools.py) | [Conflicting calls](test_tool_selection.py) | [#3179](https://github.com/567-labs/instructor/pull/3179) |
| A tool schema differs between immediate and batch requests | [Wire schema](../../instructor/v2/core/wire_schema.py) and [strict OpenAI conversion](../../instructor/v2/providers/openai/schema.py) | [Public schema contracts](test_public_strict_schemas.py) | [#2930](https://github.com/567-labs/instructor/pull/2930) |
| A failed download replaces a good file | [Atomic batch writer](../../instructor/batch/providers/base.py) | [Batch retrieval](test_batch_result_retrieval.py) | [#2881](https://github.com/567-labs/instructor/pull/2881), [#2942](https://github.com/567-labs/instructor/pull/2942) |
| Concurrent calls share history or state | [Retry](../../instructor/v2/core/retry.py) and [response cache](../../instructor/v2/core/cache_response.py) | [Retry isolation](test_retry_isolation_contract.py) and [cache round trip](test_cache_response_round_trip.py) | [#2925](https://github.com/567-labs/instructor/pull/2925), [#2947](https://github.com/567-labs/instructor/pull/2947) |

Provider-specific adapters own wire formats, event names and SDK type checks.
Shared code owns default precedence, validation, retries and cleanup. Keep
the expected wire example independent of the registry under test.
