# Instructor 2.0 runtime

Start with the [architecture guide](../../docs/architecture.md) to follow a
request from a response annotation through validation. The
[model guide](../../docs/integrations/model-selection.md) lists the choices
made for specific models.

## Ownership rules

| Change | Start here |
| --- | --- |
| Public factory, typing or optional dependencies | [Public API](../__init__.py), [type exports](../__init__.pyi), [extras](../../pyproject.toml) |
| Prefixes, SDK extras and initial modes | [Provider specs](core/provider_specs.py), [SDK constructors](auto_client.py) |
| Binding an SDK and looking up handlers | [Shared SDK bindings](providers/_clients.py), [registry](core/registry.py) |
| Client defaults and endpoint selection | [Client](core/client.py), [OpenAI routes](core/openai_endpoints.py), [Claude tool choices](providers/claude.py) |
| Request preparation, validation retries or cost limits | [Patch](core/patch.py), [retry](core/retry.py), [budget](core/budget.py) |
| Model compilation and incremental parsing | [Response types](core/response_model.py), [schema copies](core/wire_schema.py), [stream ownership](dsl/_stream.py) |
| SDK payloads, corrections and streaming events | [Provider adapters](providers/) |

Keep the older import paths and `ResponseSchema.parse_*` methods as
delegates. Put changes to the wire format in the owning adapter.
A patched call retains the same handlers across its retries. New
registrations apply to subsequent calls.

## Adding a Chat-compatible gateway

1. Add an enum member to [Provider](core/providers.py) and an
   `OpenAIEndpoint` entry in [the endpoint map](core/openai_endpoints.py).
   Supply its exact base URL, key variables, supported modes and default.
   Add a Markdown reference link for the prefix in the
   [gateway guide](../../docs/integrations/openai-compatible-gateways.md).
2. Add an independent expected host, key and default to
   [the gateway cases](../../tests/v2/test_gateway_clients.py). Check them
   against the provider reference. A gateway must never fall back to another
   provider’s credentials.
3. Refresh the generated exports and tables, then run the offline tests.

```bash
uv run --no-sync python -m scripts.provider_reference --write
uv run --no-sync pytest -q tests/v2/test_gateway_clients.py tests/v2/test_handlers_parametrized.py
```

The declaration supplies the SDK binding, lazy registration, typed
`from_<provider>` export and entries in the compatibility guide. No
provider-specific wrapper is necessary for the existing Chat wire format.
If the wire format differs, follow the native checklist below.

## Adding a new provider

1. Establish which endpoints, models, modes and SDK versions you can verify.
   For an OpenAI-compatible gateway, check the existing
   [endpoint declarations](core/openai_endpoints.py) and
   [client factories](providers/openai/client.py) first.
2. Give a native SDK its own extra and a lazy factory. Declare its prefixes,
   modes and public bindings in the [manifest](core/provider_specs.py).
   The [factory](auto_client.py) selects the constructor by SDK module.
   Add a constructor only if the SDK needs special setup. Test that the prefix
   and a caller-owned client select the same provider and mode without a request.
3. Implement the [handler contract](core/handler.py). Use
   [stream routing](core/streaming.py) when applicable. Built-in modules
   publish handlers through `_publish`. External extensions can use
   `register_mode_handler` or `ModeRegistry.register_lazy`.
4. Test payloads, parsing, correction messages, rejected options and cleanup
   with local transports. Check both sync and async calls. Confirm that
   importing Instructor leaves unrelated SDKs unloaded.
5. Add the example ID to the [typed model suggestions](../models.py).
   Update the model guide and provider page together. Run the
   [offline checks](../../tests/v2/README.md) and test your extra in isolation.

See [contributing](../../CONTRIBUTING.md) for setup and release checks.
