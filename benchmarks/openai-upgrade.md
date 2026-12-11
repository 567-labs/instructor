# OpenAI compatibility in Instructor 2.0

Reviewed 2026-12-10 against [openai-python 3.66.0](https://github.com/openai/openai-python/releases/tag/v3.66.0)
and the [API changelog](https://developers.openai.com/api/docs/changelog).
The branch keeps the structured extraction API and adds support for current OpenAI endpoints.
Install providers separately. Capture request bodies using the real SDK and mock transports.
No live endpoints, customer records or credentials are needed for these tests.

## Stages

| Stage | Implementation | Checks |
|---|---|---|
| 1. SDK compatibility | Locked OpenAI 3.66.0 with LiteLLM 1.112.1. The OpenAI extra continues to accept 2.x. | Installed wheel checks cover isolated provider profiles, the minimum SDK and both HTTP transports. |
| 2. Online extraction | Retained the public modes and existing extraction call patterns. Selected native structured text or function calls from the model ID and the requested endpoint. | On OpenAI 2.x, all 5,851 applicable offline tests from main passed with the same 49 skips. The 19 retired cases cover removed functionality. The V2 suite also runs with 3.66.0. |
| 3. Other OpenAI endpoints | Matched batch uploads and job endpoints. Forwarded Decisions cache and safety options. Added organization usage and retained project reports. Corrected the CLI, model and installation guides. | Mock HTTP tests cover both SDKs. The eight main quick starts execute with mock transport. Examples are checked against the CLI parser, published extras and model rules. |

The stages are local changes on the development branch. Model IDs passed by callers stay intact.
The [model guide](docs/integrations/model-selection.md) documents request and example defaults.

## Workloads and decisions

| Topic | Scope and decision |
|---|---|
| Model selection and instruction files | Use the supplied model ID. Preserve model choices, existing user prompts and repository instructions. |
| Chat Completions | Keep the Chat contract. For known Responses-only models on an OpenAI host, route default structured requests to Responses with storage disabled unless explicitly enabled. |
| Responses | Use the existing `.responses.create()` for native structured text. Preserve explicit `Mode.RESPONSES_TOOLS`. Route each operation through the supplied OpenAI client. Keep raw passthrough available. |
| Structured outputs | Use strict text.format for plain records. Preserve the tool protocol for existing integrations. |
| Streaming | Use SSE through the SDK for both partial records and iterables. Handle commentary, refusals, failures, truncation and cleanup. |
| WebSockets | The wrapper handles discrete extraction calls. No connection pool or agent session is added. Callers retain access to their SDK. |
| Privacy, Zero Data Retention and residency | The SDK user selects the endpoint, organization and storage controls. Account-level policies are unknown. No request flag guarantees Zero Data Retention. |
| Processing tiers | Keep caller options such as service_tier. No automatic paid routing. |
| Prompt caching | Preserve caller keys, retention, breakpoints and diagnostics. Include reported cache reads and writes in usage details without charging them twice. |
| State and instruction persistence | Keep previous_response_id or conversation when supplied. Keep top-level instructions during retries. A new call must resend its instructions. |
| Reasoning | Preserve encrypted items, effort, context and summaries. Keep opaque tool preambles and signed history intact. |
| Verbosity and output limits | Preserve native options. Translate Chat aliases for Responses. For structured Chat calls on known modern models, map max_tokens to max_completion_tokens. An explicit native limit wins. |
| Assistant phases | Preserve phases on replay. Ignore commentary when extracting a final record. |
| Compaction | Forward context_management and native compacted items. Truncation and thresholds belong to the application. |
| Tool choice and parallel calls | Responses preserves additional tools and selects the structured result. Structured Chat supplies the extraction tools. Both respect an explicit choice. |
| Tool search, additional tools, programmatic calls and interfaces | Forward native items. Instructor validates extraction and does not execute caller tools or own an agent loop. |
| Fine-tuning | Removed job management, dataset capture and dispatch. Inference still accepts caller-supplied model IDs. No provider resources were changed. |
| Other providers | Keep routing separate. A gateway accepting chat inputs need not implement Responses. Check Azure deployments for feature and model support. |

## Reference

- [Migration from Chat Completions](https://developers.openai.com/api/docs/guides/migrate-to-responses)
- [Chat parameters](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- [OpenAI deprecation schedule](https://developers.openai.com/api/docs/deprecations)
- [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
- [Function calls](https://developers.openai.com/api/docs/guides/function-calling)
- [Streaming](https://developers.openai.com/api/docs/guides/streaming-responses)
- [Reasoning](https://developers.openai.com/api/docs/guides/reasoning)
- [Prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching)
- [Batch](https://developers.openai.com/api/docs/guides/batch)
- [Decisions](https://developers.openai.com/api/docs/guides/decisions)
