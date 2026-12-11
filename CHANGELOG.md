# Changelog

All notable changes to instructor are documented here.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
Versioning: [Semantic Versioning](https://semver.org/spec/v2.0.0.html)

---

## [Unreleased]

### Provider matching and request behavior

- Sync and async partial streams skip empty fragments, reduce intermediate updates after 8,192 characters and reject input beyond 1,048,576 characters. The last update still flushes at the end of the stream. ([#3185](https://github.com/567-labs/instructor/issues/3185))
- The [factory guide](docs/concepts/from_provider.md) lists the SDK extra and initial mode for each prefix. Instructor matches the exact prefix before the first slash, preserves the rest of the model ID and rejects unsupported modes before constructing a client. Databricks keeps its provider identity and LiteLLM rejects the SDK-only Responses endpoint. ([#3179](https://github.com/567-labs/instructor/pull/3179))
- Clients created for OpenRouter, Azure and other named OpenAI-compatible endpoints omit ambient OpenAI account settings and custom headers. Pass them explicitly if required. Caller-owned clients keep their settings. The default destination for `HUBRIS_API_KEY` is now `api.hubris.pro`. An explicit `api.hubris.pw` URL still works.
- Google accepts `enterprise=` for Vertex AI, preserves `system=` followed by history instructions, and runs JSON validation once with the caller’s context. The raw SDK response’s `.parsed` field may be a dictionary. Use Instructor’s returned object for the validated model. ([#3154](https://github.com/567-labs/instructor/issues/3154))
- Google and Bedrock tool arguments use JSON validation, including for strict dates and UUIDs. A wrapped Bedrock client with a model now uses the same default mode as `bedrock/`. A wrapped Anthropic client defaults to 4,096 output tokens. Explicit settings take precedence.
- Empty parallel tool replies raise a retryable parsing error. OpenRouter schema corrections request JSON. Native xAI renders context templates and supports response caching while keeping its single attempt for non-parallel modes. ([#3203](https://github.com/567-labs/instructor/issues/3203), [#3139](https://github.com/567-labs/instructor/issues/3139))
- `BatchProcessor.get_results(id, file_path)` downloads once and parses the saved snapshot. It no longer fetches a second copy.

### Fixed
- Batch parsers validate JSON `null` for nullable root models and still reject missing data (#3217). `BatchJob` accepts matching tool arguments when the message text is blank. ([#3213](https://github.com/567-labs/instructor/pull/3213))
- `instructor batch create` exits with status 1 on generation errors and preserves any existing file. ([#3216](https://github.com/567-labs/instructor/pull/3216))
- Chat, Mistral and Writer pair each replayed tool call with its correction. They omit undeclared calls and keep text-only retries free of unanswered calls. Provider extensions can call the parent handler's `handle_reask` directly.
- Response caching skips opaque credentials and malformed Unicode. The standalone `make_cache_key` helper raises `UnicodeError` on literal surrogates. Existing hashes for valid text remain stable.
- **CLI**: `instructor files download` uses `files.content` and writes raw bytes. `files list` reads every page, and `files delete` exits nonzero on failure. ([#2979](https://github.com/567-labs/instructor/issues/2979), [#2984](https://github.com/567-labs/instructor/issues/2984))
- **CLI (Anthropic batch)**: `batch download-file` and `batch results` keep the existing file when the result stream fails.
- **Batch (OpenAI)**: Result downloads replace the destination atomically, in-memory uploads are named `batch.jsonl`, cancelled batches return partial results, and stopped batches with no finished requests return immediately. ([#3008](https://github.com/567-labs/instructor/issues/3008), [#2996](https://github.com/567-labs/instructor/issues/2996))
- **Batch (legacy)**: `BatchJob.parse_from_string` rejects OpenAI `length` and Anthropic `max_tokens` records even when their JSON validates.
- **Iterable streaming**: OpenAI Chat, OpenAI Responses, Gemini/Vertex AI, Cohere and Mistral raise `IncompleteOutputException` when the token limit hits between items.
- **Token limits**: Bedrock and Writer JSON modes reject token-limited completions.
- **JSON/MD_JSON system prompts**: OpenAI, Writer, Mistral and xAI append the schema instruction to a text part of list-form system messages instead of crashing on empty or image-first lists. ([#3049](https://github.com/567-labs/instructor/issues/3049))
- **create_with_completion**: `response_model=None` returns the raw completion instead of raising `AttributeError`. ([#3047](https://github.com/567-labs/instructor/issues/3047))
- **Anthropic**: `Mode.JSON_SCHEMA` sends native `output_config.format` on SDKs that support it instead of falling back to prompt instructions. JSON, JSON_SCHEMA and TOOLS accept `BetaMessage` responses, and forced `tool_choice` uses the declared tool name for custom schema titles.
- **Anthropic Iterable**: `process_response` routes non-streaming Iterable responses through the given provider.
- **Templating**: Anthropic and Bedrock string `system` prompts render with context.
- **GenAI**: Requests without a response model keep generation options, `thinking_config` and `safety_settings`. Tool streams skip thought parts and empty chunks. `gs://` images decode base64 data, and PDF uploads stop polling when processing fails.
- **OpenAI Responses**: Structured streams ignore commentary-phase message text.
- **Mistral**: Responses with thinking and text chunks parse in JSON_SCHEMA and MD_JSON modes, and streams skip `None` deltas.
- **Partial**: Snapshots keep declared defaults for missing nested models, build models inside tuple fields, and async streams close the source when the consumer stops.
- **Iterable**: Streams ignore sibling keys after a `tasks` wrapper array closes.
- **Errors**: Instructor exceptions survive pickling.
- **Multimodal**: `Audio.from_path` accepts platform FLAC, M4A and AAC MIME aliases. `convert_messages` keeps legacy assistant `function_call` turns.
- **Ollama**: `from_provider("ollama/...")` forwards a caller `api_key`.
- Anthropic Iterable streams report a `max_tokens` stop between complete items as `IncompleteOutputException` instead of returning a silently truncated list.
- Gemini and Vertex AI reject completions stopped at the token limit. Google and Mistral streaming handlers skip empty metadata chunks, and GenAI JSON mode aliases are classified consistently.
- Validation errors retain user input and custom messages that contain Pydantic documentation URLs.
- Mistral batch jobs support structured requests, lifecycle operations, result parsing, and provider-specific errors through the batch processor and CLI.
- Cached responses accept both field names and validation aliases across supported Pydantic versions. Public cache keys include extra request-body options, and uncacheable list or scalar results emit a warning.
- Explicit async validation visits set and frozenset items and reports validation failures from every item in a container.
- Partial streams construct nested mapping and sequence values as models and defer data-aware default factories until their containing object is complete.
- The OpenAI batch tutorial generates request files with `BatchProcessor.create_batch_from_messages`.
- Iterable streams scan each chunk once, preserve interleaved tool-call boundaries, report truncated items, and close the provider stream. Markdown streams prefer fenced JSON and retain all bare objects when no fence appears.
- File-backed batch requests replace the destination after all records serialize. Failed writes preserve the previous batch.
- OpenAI batch request failures preserve string error messages and report HTTP status codes when an error body is missing.
- OpenAI and Anthropic batch results that hit the token limit return an incomplete-output error, even when the partial JSON validates.
- Batch job listings handle nullable OpenAI metadata and request counts, expose job validation errors, and recognize Anthropic cancellation requests.
- Anthropic batch requests omit an unset temperature and preserve explicit numeric values, including zero.
- Anthropic tool mode uses automatic choice for requested thinking and models that reject forced tool use.
- OpenAI-compatible provider clients share endpoint, credential, and mode handling for ZhipuAI, Z.ai, Hubris, Atlas Cloud, Requesty, Sarvam, OrcaRouter, MiniMax, and Manifest.
- OpenAI and OpenRouter structured outputs normalize nested object schemas consistently. OpenAI batch callers can select permissive schemas for arbitrary mapping fields with `strict=False`.
- Message templating now renders Bedrock Converse text, Anthropic system blocks and OpenAI Responses input text.
- Template rendering raises on undefined variables and preserves explicit Jinja raw blocks. Consecutive plain-text messages are joined once per role run.
- Sync and async response helpers now log raw provider responses only when DEBUG is enabled and `INSTRUCTOR_LOG_RAW_RESPONSES=1` is set.
- Image, PDF and audio data URIs accept case-insensitive media types and optional parameters. Audio MIME aliases are normalized consistently across input sources.
- Media probes retry unsupported HEAD requests with a streamed GET. Missing local paths fall back to text, Bedrock PDF names are normalized, and assistant tool-call turns preserve missing or null content.
- Request preparation logs only the mode and response model, keeping provider credentials and custom authentication headers out of debug records.
- OpenAI batch retrieval can download available records from expired batches, and the file commands stop when uploaded files fail processing.
- Parallel tools dispatch by their declared provider names and reject ambiguous names before sending a request.
- Handler registration preserves constructor errors, opaque hook callbacks can run without a signature, and shallow client copies rebind their response helpers.
- Gemini MD_JSON now prepares requests without changing the caller’s messages or nested content lists. ([#2716](https://github.com/567-labs/instructor/issues/2716))
- Gemini retries preserve validation feedback when a response is blocked, empty, or contains prose instead of a tool call.
- Bedrock tool modes honor explicit tool choice and select automatic tool use for Claude models or thinking settings that require it.
- Bedrock Converse accepts reasoning and tool history, converts raw Markdown JSON requests, and supports per-client bearer tokens.
- OpenAI RESPONSES_TOOLS now preserves caller tools (e.g. code interpreter, web search) and avoids forcing tool choice when additional tools are provided. ([#2713](https://github.com/567-labs/instructor/issues/2713))
- OpenAI-compatible and Cohere JSON modes join text blocks while ignoring reasoning blocks. Responses API token counts contribute to retry totals, and fenced JSON validates through the compatibility parser.
- Reserved TypedDict keys survive schema and cache round trips. Collection response types and Iterable scalar items return native values. Response-schema wrappers are reused without keeping dynamic input models alive.
- Check OpenAI 2.x and 3.x installs separately.

### Changed

- The LiteLLM extras accept 1.x releases and exclude the compromised 1.82.7 and 1.82.8 versions.

### Tests / CI

- Update the pinned checkout, artifact, setup-uv, and Codex actions.

## [2.0.0.dev1] - 2026-12-11

### Instructor 2.0 development

- Chat and Messages validate the requested tool even when another tool has the same fields. Duplicate matching calls are ambiguous for a single record. Explicit refusals, Google prompt blocks, provider interruptions and content filters stop extraction. Streamed fragments retain their original tool identity.
- Deprecated aliases report the calling line. The [migration guide](docs/integrations/deprecations.md) lists the replacements.
- DeepSeek selects tools automatically when thinking is enabled. Tool retries return the previous assistant message with its provider-supplied reasoning. Explicit choices take precedence. Azure examples now use a deployment placeholder, and the live Azure tests require `AZURE_OPENAI_DEPLOYMENT`.
- Together now defaults to `https://api.together.ai/v1`. Explicit URLs, including the previous `.xyz` endpoint, still work. Model suggestions and examples use `together/Qwen/Qwen3.8-Flash` and `writer/palmyra-x6`. Explicit model IDs pass through unchanged.
- The migration guide documents the client factories and patch API that remain available. Runnable examples share their source with the guides, use supported model IDs and avoid retired pandas and Logfire APIs. The SQL example accepts only typed filters and uses bound values.
- The [example index](examples/README.md) maps retired demo scripts to current guides. The batch demo prepares requests offline. Use the batch CLI for remote operations. Code-generation demos print their output without writing files.
- Cohere partial streams accept Markdown fences split across events and preserve backticks inside field values.
- Anthropic `Mode.JSON_SCHEMA` always uses `output_config.format` on supported SDKs. An old `output_format` keyword warns and is replaced by the response schema. Use `Mode.JSON` to request prompt-based JSON. An obsolete SDK without a schema transformer now raises an import error.
- The dated Azure factory now uses `2024-10-21` by default. Pass `api_version` or set `OPENAI_API_VERSION` to override it. An explicit credential takes precedence over both Azure credential variables. Passing conflicting credentials now raises an error.
- `llm_validator` now inherits the bound model and sampling options. An unbound OpenAI client still uses `gpt-6-luna`. For other unbound clients, specify a model. Pass `temperature=0` for the previous sampling setting if your model accepts it.
- Chat-compatible and Anthropic tool modes now preserve an explicit `tool_choice`, including for parallel calls. Omitting it keeps the model default.
- Cohere, xAI and Vertex AI parallel tools raise `IncompleteOutputException` on token limits even if a partial response has valid JSON. An xAI iterable yields completed items before raising. Partial streams retain their latest snapshot.

- **Breaking change.** Instructor no longer provides `instructor jobs`, `instructor.cli.jobs`, `instructor.distil`, `Instructions`, or `FinetuneFormat`. This includes the `distil(mode="dispatch")` shortcut. Use the normal structured inference API with your model ID. [File uploads](docs/cli/files.md) default to `user_data` and reject the training purpose. This change does not modify existing provider resources.
- The OpenAI client uses the current Responses API for supported models that require it, including in batch jobs. Explicit settings take precedence. Extracted results exclude model commentary and unrelated tools.
- Anthropic, Bedrock and batch jobs share tool defaults for current Claude families. The [model guide](docs/integrations/model-selection.md), type suggestions and test fixtures use the same model IDs.
- A token budget stops validation retries when reported usage contradicts known input and output counts. Strict schema conversion rejects cyclic Python wrappers and preserves recursive references.
- Decisions reuses the SDK or an available HTTPX transport. Anthropic-only installs omit the unused XML parser. OpenAI 3 installs do not need a second HTTPX generation.
- Scaled decision scores stay inside narrow floating-point bounds. Oversized integer scores and bounds raise validation errors.
- **Breaking change.** The Fireworks 0.x adapter is gone. Optional SDK minimums are Fireworks 1.2, Cohere 5.14, Cerebras 1.13, Groq 0.13 and xAI 1.0. The CLI requires Typer 0.16.1 and Decisions requires HTTPX 0.27.2.
- Connection settings stay on the SDK client. Cerebras connects on the first request unless `warm_tcp_connection=True`. A missing native client class produces an upgrade hint. Missing transports retain their original import error.
- Streamed records accept metadata before the `tasks` key, including escaped JSON keys. xAI supports both `outputs` and the older `choices` field.
- `create_with_completion` can return the latest raw completion alongside scalars and parallel iterators.
- `validation_feedback="compact"` limits retry corrections to schema fields and built-in error codes. Full feedback remains the default.
- Patched functions infer scalar and collection results as well as models. Async stream extractors expose generators directly.
- Native Groq and beta Anthropic usage count toward retry budgets. OpenRouter upstream costs accumulate, batch results expose per-row `usage`, and listeners receive independent snapshots.
- The first OpenAI Chat response seeds token totals. Retry totals and usage hooks keep independent copies of nested SDK records and metadata.
- CLI batch refreshes keep the selected provider. OpenAI batch downloads now use the same atomic export and error files as the Python API. Upload polling stops checking files as soon as they finish.
- Batch writers compile one schema per batch and stream rows to the destination. `BatchProcessor.iter_results` downloads one copy and yields typed successes or errors.
- Provider adapters validate parallel calls before exposing results. Cohere V1 preserves native history, and Anthropic avoids rebuilding a validator for each successful tool response.
- Shared JSON prompts keep the full schema and shorten the instructions around it.
- The core install has no provider SDK. Choose `instructor[openai]`, `instructor[anthropic]` or both. `instructor[legacy]` restores the previous default dependencies.
- CLI, remote media, templates, fuzzy citations and direct HTTP decision clients are optional. See the [installation guide](docs/installation.md).
- xAI iterable streams yield each completed record immediately, close the source on early exit and report an unfinished record. Native streaming validation receives the request context.
- Bedrock's asynchronous wrapper runs blocking boto3 calls in a worker thread.
- Loading the public factory defers provider setup. Chat, Responses and Messages usage accounting runs without importing an unrelated SDK.

## [1.18.0] - 2026-09-26

### Added
- **OpenAI Decisions**: Reuse typed decision models with `openai/gpt-6-luna` in `Mode.DECISIONS`, including predicate probabilities, choices, and scaled scores. Preserve the original OpenAI response and reject refusals or malformed answers. Wrap an existing `OpenAI` or `AsyncOpenAI` client, or use `from_provider`. Supply text, native JSON, or image content parts as decision input.
- **Decisions**: Evaluate typed Choice, Noul, and Score questions with Jev through TypeSafe or OpenRouter.
- **Decision clients**: Preserve provider response metadata, borrowed-client timeouts, alias-disabled models, reusable examples, and finite score scaling.
- **Batch custom IDs**: Accept optional request IDs with count, uniqueness, and Anthropic format checks before writing a batch file or buffer. Preserve generated IDs when the option is omitted. ([#2691](https://github.com/567-labs/instructor/pull/2691))

### Fixed
- **Batch parsing**: Validate complete result payloads so Pydantic root models can wrap objects with a field named `root`, including empty objects with model defaults. ([#2743](https://github.com/567-labs/instructor/pull/2743))
- **Batch failure details**: Reject absent Anthropic tool input instead of inventing an empty result. Preserve request IDs and original records when non-object payloads fail model validation.
- **Batch retrieval**: Read both OpenAI success and error files, including completed batches where every request failed. Retrieve Anthropic ended batches with only errors, preserving request IDs, provider error details and raw records.
- **OpenAI batch schemas**: Require every declared field in strict schemas, including defaulted and nullable nested fields. Normalize compositions and references without mutating caller-owned schemas or discarding field metadata. Preserve recursive back-references without creating cyclic dictionaries or infinitely expanding described fields. Reject arbitrary-key mappings instead of silently erasing their value schema.
- **Anthropic batch errors**: Preserve provider error types and messages from `errored` results, while retaining request IDs and raw records. ([#2758](https://github.com/567-labs/instructor/pull/2758))
- **TypedDict response models**: Preserve underscore-prefixed keys in request schemas, validation, and alias-based serialization, including required and optional keys. ([#2757](https://github.com/567-labs/instructor/pull/2757))
- **TypedDict caching**: Preserve original keys and omitted optional fields when generated TypedDict models are serialized for cache round trips.
- **Documentation**: Correct logging setup and replace unsupported `Maybe` examples with the public model factory. ([#2764](https://github.com/567-labs/instructor/pull/2764), [#2765](https://github.com/567-labs/instructor/pull/2765))
- **Provider result handling**: Share identical result finalization across OpenAI, Anthropic, Mistral and xAI while preserving SDK-specific parsing, lazy parallel results and original response metadata.
- **Hook dispatch**: Preserve callback order when handlers register or unregister callbacks during emission. Registration changes take effect on the next emission. ([#2634](https://github.com/567-labs/instructor/pull/2634))
- **Citations**: Resolve quotes against lists or tuples of source text without combining independent sources. Reject unsupported source types rather than retaining unchecked quotes. Revises [#2699](https://github.com/567-labs/instructor/pull/2699).
- **Examples**: Correct query-planner dependency field names and a generation prompt typo. ([#2697](https://github.com/567-labs/instructor/pull/2697))
- **Cached models**: Serialize cached responses in round-trip mode so `Json` fields and computed fields remain valid on cache reads, including strict and extra-forbid models. ([#2688](https://github.com/567-labs/instructor/pull/2688))
- **Batch encoding**: Read and write batch request/result files as UTF-8 instead of depending on the platform locale. ([#2667](https://github.com/567-labs/instructor/pull/2667))
- **GenAI retries**: Preserve native model parts and thought signatures, then append validation feedback as a user turn without mutating caller history. ([#2632](https://github.com/567-labs/instructor/pull/2632))
- **Response types**: Distinguish unsupported custom classes from union types while preserving Pydantic-supported scalars, dataclasses, annotated models and iterable types, including Python 3.9. ([#2629](https://github.com/567-labs/instructor/pull/2629))
- **Parallel tools**: Dispatch by declared tool names across OpenAI, Anthropic, Mistral and xAI; retain VertexAI's class-name declarations. Reject unknown calls and validate non-streaming results inside the retry boundary rather than silently dropping calls or returning unchecked iterators. Consolidates [#2675](https://github.com/567-labs/instructor/pull/2675) and [#2698](https://github.com/567-labs/instructor/pull/2698).
- **Incomplete Responses**: Reject incomplete OpenAI Responses before model validation or caching, even when defaults could produce a valid model. Preserve the original response and incomplete reason on the exception. ([#2705](https://github.com/567-labs/instructor/issues/2705))
- **Retry isolation**: Preserve caller-owned request lists through public sync/async retry and reask helpers. ([#2646](https://github.com/567-labs/instructor/pull/2646))

### Security
- **IPv6 remote media**: Reject transition addresses carrying non-public IPv4 destinations, including well-known NAT64, mapped/compatible addresses, 6to4 and Teredo. Reject the local-use NAT64 prefix entirely because its translation layout is network-specific; retain public-address checks on both the wrapper and known embedded destinations. Revises [#2673](https://github.com/567-labs/instructor/pull/2673).
- **Streaming JSON bounds**: Enforce the existing 1 MiB character and 128-level nesting limits symmetrically on sync/async streams, including an over-depth opener at EOF. Preserve incremental emission and multiple-object behavior. Revises [#2638](https://github.com/567-labs/instructor/pull/2638).

### Upgrade Notes
- Completed batch retrieval includes failed requests as `BatchError` records instead of rejecting an all-failed batch or returning only successful requests. OpenAI retrieval waits for the files indicated by request counts; unfinished jobs remain unavailable.
- OpenAI batch schemas use strict structured outputs: every named property is required, including fields with model defaults. Use nullable fields when the output may be null. Arbitrary-key mappings are unsupported in this path; use named model fields or a list of key/value objects. Anthropic mapping schemas are unchanged.
- Decision mode is opt-in; existing chat modes are unchanged. TypeSafe and OpenRouter use the same typed questions but require their own credentials and model IDs. Retries, caching, streaming, and completion hooks are not supported in decision mode.
- Citation context may be a string or a list/tuple of strings. Other supplied source types raise a validation error; missing context retains the existing no-validation behavior.
- Unknown parallel tool calls now raise `ResponseParsingError` and follow the configured retry policy instead of being silently omitted. Native SDK and wire formats remain provider-specific; live provider compatibility is not established by offline tests.
- Incomplete non-streaming Responses raise `IncompleteOutputException` even when their arguments satisfy model defaults. Increase the output budget or handle the exception; incomplete responses are not cached.
- Streaming JSON exceeding the input or nesting limit raises `ValueError`. IPv6 transition URLs targeting private networks are rejected even if a platform classifies the outer address as public.

## [1.17.1] - 2026-09-09

### Upgrade Notes
- GenAI tools and JSON requests now raise `IncompleteOutputException` for non-streaming output marked `MAX_TOKENS`, even if the partial payload fits schema defaults. Increase the output-token budget or handle incomplete output explicitly.
- Ordinary dictionaries containing non-string keys, including nested dictionaries, bypass caching. Pydantic models use their JSON-serialized representation for cache identity, which does not preserve every distinction between original Python key types.

### Fixed
- **CLI installation**: Declare `tqdm` directly for OpenAI 3 installations. Construct file and job clients lazily so help works without credentials, while delete and cancel commands still fail when credentials are missing. ([#2622](https://github.com/567-labs/instructor/pull/2622))
- **Anthropic retry usage**: Accumulate thinking-token counts when older SDKs retain `output_tokens_details` as a dictionary, preserving SDK response types and unknown/null metadata. ([#2620](https://github.com/567-labs/instructor/pull/2620))
- **Streaming request isolation**: Honor explicit streaming flags across OpenAI-compatible, Anthropic, Mistral and xAI mode handlers when requests reuse a model. Preserve sequential direct-handler inference when `stream` is omitted. ([#2626](https://github.com/567-labs/instructor/pull/2626))
- **Retry hooks**: Do not report a custom retry-policy error as terminal before the policy has finished deciding whether to retry. ([#2625](https://github.com/567-labs/instructor/pull/2625))
- **Partial streaming**: Preserve model instances inside nullable list fields in sync and async streams, while retaining validation context and final validation. ([#2600](https://github.com/567-labs/instructor/pull/2600))
- **GenAI truncation**: Raise `IncompleteOutputException` for non-streaming tools and JSON responses ending with `MAX_TOKENS`, instead of accepting schema defaults for missing output. ([#2601](https://github.com/567-labs/instructor/pull/2601))
- **GenAI templating**: Preserve text-part metadata, including thought flags and signatures, without modifying caller-owned conversation history. ([#2607](https://github.com/567-labs/instructor/issues/2607), [#2608](https://github.com/567-labs/instructor/pull/2608))
- **Documentation links**: Repair context-validation, quick-start and example links, and use the correct relative API link in the provider documentation template. Consolidates [#2599](https://github.com/567-labs/instructor/pull/2599), [#2609](https://github.com/567-labs/instructor/pull/2609), [#2610](https://github.com/567-labs/instructor/pull/2610) and [#2611](https://github.com/567-labs/instructor/pull/2611).

### Security
- **Cache identity**: Bypass caching for ordinary dictionaries containing non-string keys, including nested dictionaries, to prevent key collisions before serialization. ([#2614](https://github.com/567-labs/instructor/pull/2614))

### Changed
- Consolidate duplicate helpers and utility tests while preserving public compatibility, and separate token-budget policy from retry execution without changing budget arithmetic or retry behavior. ([#2616](https://github.com/567-labs/instructor/pull/2616), [#2617](https://github.com/567-labs/instructor/pull/2617))
- Move Bedrock SDK construction and GenAI request configuration into their provider modules, and separate cache response serialization from cache storage while retaining compatibility entry points. ([#2618](https://github.com/567-labs/instructor/pull/2618), [#2619](https://github.com/567-labs/instructor/pull/2619), [#2621](https://github.com/567-labs/instructor/pull/2621))

### Validation and Documentation
- Add installed-distribution compatibility checks and make provider CI execution and skips visible; a skipped provider job is not evidence of live API compatibility. ([#2622](https://github.com/567-labs/instructor/pull/2622), [#2623](https://github.com/567-labs/instructor/pull/2623))
- Add reproducible offline benchmarks and distinguish response-model allocations from retained objects. These tools do not claim a speedup or a fixed unbounded leak. ([#2624](https://github.com/567-labs/instructor/pull/2624), [#2627](https://github.com/567-labs/instructor/pull/2627))
- Document provider-specific usage accounting and its streaming, cache, batch and legacy CLI-estimate limitations, together with retry and streaming contracts. ([#2620](https://github.com/567-labs/instructor/pull/2620), [#2625](https://github.com/567-labs/instructor/pull/2625), [#2626](https://github.com/567-labs/instructor/pull/2626))

## [1.17.0] - 2026-09-04

Includes the fixes previously planned for 1.16.1, which was not published. The
previous published version is 1.16.0.

### Upgrade Notes
- Cached responses use new keys and isolated per-client namespaces. Existing cache entries will miss. Set the same explicit `cache_namespace` only when clients are intended to share results; keep accounts, endpoints, and tenants isolated.
- Response models with Instructor async-validator decorators are rejected before provider calls or cache lookup, including nested models. Use Pydantic validators or explicitly await application-level validation after extraction; automatic async-validator execution is deferred.
- Remote media URLs must resolve to public addresses and cannot contain credentials. Redirects and connected peers are checked, and downloads have size limits.

### Fixed
- **Cache isolation**: Include provider identity and prepared generation settings, including nested GenAI and Bedrock configuration; reuse the lookup key when storing after retries. Cache hits preserve current validation context and strictness. Clients have separate namespaces by default; use an explicit `cache_namespace` for intentional reuse across instances. Requests with unsupported opaque values bypass caching rather than using ambiguous identities. ([#2585](https://github.com/567-labs/instructor/issues/2585), [#2586](https://github.com/567-labs/instructor/pull/2586))
- **GenAI cached content**: Omit conflicting system instructions and tool declarations after resolving cached-content configuration, including plain responses, and preserve caller-owned configuration. Consolidates [#2581](https://github.com/567-labs/instructor/pull/2581), [#2582](https://github.com/567-labs/instructor/pull/2582), and [#2591](https://github.com/567-labs/instructor/pull/2591) for [#2580](https://github.com/567-labs/instructor/issues/2580).
- **GenAI request configuration**: Preserve caller-owned `generation_config` dictionaries when preparing tools and JSON requests, so repeated requests retain their sampling settings and token limits. ([#2596](https://github.com/567-labs/instructor/pull/2596))
- **OpenAI SDK compatibility**: Support OpenAI 3.x and its HTTPX2 transport when constructing sync and async clients through `from_provider`, while retaining OpenAI 2.x support on Python 3.9. ([#2553](https://github.com/567-labs/instructor/issues/2553))
- **Async validation policy**: Fail closed for `@async_field_validator` and `@async_model_validator` response models instead of silently skipping policy checks. The proposed automatic execution in [#2588](https://github.com/567-labs/instructor/pull/2588) is deferred in favor of main's security fix for [#2528](https://github.com/567-labs/instructor/issues/2528).

- **Anthropic local PDFs**: Read local PDF sources from disk instead of trying to fetch them over HTTP. ([#2577](https://github.com/567-labs/instructor/pull/2577))

### Security
- Route Anthropic PDF downloads through the bounded public-network fetcher and pin each media connection to a validated IP before sending HTTP.
- Key cached responses by the complete prepared request, provider, validation context and strictness. Clients have isolated cache namespaces by default; `cache_namespace` explicitly enables sharing and must identify the endpoint and tenant. Revalidate cache hits with the current context and strictness.
- Reject response models containing unsupported async-validator markers, including nested models, instead of silently skipping their policy checks.
- Bound JSON extraction to 1 MiB of characters and 128 nesting levels, and avoid repeatedly scanning malformed suffixes.

### Changed
- **Current model examples**: Refresh 16 provider guides, including GPT-5.6 Luna, Sonnet 5, Gemini 3.8 Flash, and current hosted model IDs. Correct Luna tool-call parameters, Sonnet adaptive thinking, and audio transcription guidance; add real model-ID smoke tests and code-block lint checks. Normalize Google test model overrides and default to Gemini 3.8 Flash.
- **Documentation examples**: Explain OpenAI-compatible JSON endpoints; correct typos, malformed client calls, missing imports, and code-block formatting across concepts and blog examples. Label displayed output separately from executable Python. ([#2578](https://github.com/567-labs/instructor/pull/2578), [#2579](https://github.com/567-labs/instructor/pull/2579), [#2584](https://github.com/567-labs/instructor/pull/2584), [#2587](https://github.com/567-labs/instructor/pull/2587), [#2593](https://github.com/567-labs/instructor/pull/2593))
- **CLI cost metadata**: Add an explicit mapping annotation to the model-cost table so static analysis preserves its nested numeric value shape. ([#2521](https://github.com/567-labs/instructor/pull/2521))
- **Provider documentation**: Correct the Mistral installation extra and xAI Python requirement, document Cerebras request-parameter forwarding with a runnable example, repair the Langfuse tracing examples, and clean up extraction typos. ([#2550](https://github.com/567-labs/instructor/pull/2550), [#2554](https://github.com/567-labs/instructor/pull/2554), [#2556](https://github.com/567-labs/instructor/pull/2556), [#2561](https://github.com/567-labs/instructor/pull/2561), [#2562](https://github.com/567-labs/instructor/pull/2562))
- **Live-provider CI signal**: Retry only failed tests once in the mixed-provider and auto-client lanes so transient API failures do not obscure deterministic regressions, while setup, collection, repeated, and other failures remain red.

### Security
- **Remote multimodal fetching**: Block non-public and credential-bearing media URLs, revalidate redirects and connected peers, disable ambient proxy credentials, cap image, audio, and PDF downloads, and avoid caching decoded media payloads in process memory.
- **Supply-chain hardening**: Require a patched `urllib3` release and pin GitHub Actions to reviewed commit SHAs, including secret-bearing scheduled workflows.
- **Release workflow hardening**: Avoid persisting checkout credentials, disable dependency-cache restoration in the PyPI publishing job, and pass release metadata to shell steps through environment variables instead of direct expression interpolation.

### Additional Fixes
- **Anthropic batch messages**: Preserve every system instruction when converting batch requests instead of keeping only the final system message. ([#2552](https://github.com/567-labs/instructor/pull/2552))
- **Anthropic batch accounting**: Include canceled and expired requests in reported batch totals. ([#2529](https://github.com/567-labs/instructor/pull/2529))
- **Bedrock request safety**: Reject unsupported numerical, string-length, and `minItems > 1` constraints locally for native structured outputs, and preserve caller-owned nested inference configuration while normalizing requests. ([#2530](https://github.com/567-labs/instructor/pull/2530), [#2532](https://github.com/567-labs/instructor/pull/2532))
- **Cache key isolation**: Include provider-hoisted system prompts in sync and async cache keys so requests with different instructions cannot share a cached response. ([#2524](https://github.com/567-labs/instructor/pull/2524))
- **Gemini safety settings**: Copy caller-provided safety mappings before applying default thresholds so request preparation cannot mutate reusable application configuration. ([#2551](https://github.com/567-labs/instructor/pull/2551))
- **Google GenAI validation retries**: Use the supported user role for function-response turns so Gemini can process correction requests. ([#2557](https://github.com/567-labs/instructor/pull/2557))
- **TypedDict response models**: Preserve `total=False`, `Required`, and `NotRequired` key semantics for single and iterable response models so valid partial outputs do not trigger retries. ([#2567](https://github.com/567-labs/instructor/issues/2567), [#2568](https://github.com/567-labs/instructor/pull/2568))
- **Provider initialization**: Reject provider strings with an empty provider or model component before client construction. ([#2522](https://github.com/567-labs/instructor/pull/2522))
- **Remote multimodal media types**: Accept valid case-insensitive HTTP `Content-Type` values with optional parameters when loading images, audio, and PDFs. ([#2525](https://github.com/567-labs/instructor/pull/2525))
- **Message history**: Preserve tool-call and other protocol fields when normalizing consecutive messages, and keep protocol messages as separate turns. ([#2527](https://github.com/567-labs/instructor/pull/2527))
- **v2 mode registry**: Keep lazily loaded modes registered while their handlers initialize, preventing concurrent first calls from failing spuriously. ([#2536](https://github.com/567-labs/instructor/pull/2536), [#2535](https://github.com/567-labs/instructor/issues/2535))

## [1.16.0] - 2026-08-09

### Added
- **Bedrock native structured outputs**: Add explicit `Mode.JSON_SCHEMA` and `Mode.TOOLS_STRICT` support through Converse `outputConfig.textFormat` and strict tool schemas, with recursive schema normalization and a boto3 `1.42.42` minimum. Model selection remains caller-controlled. ([#2515](https://github.com/567-labs/instructor/pull/2515), [#2084](https://github.com/567-labs/instructor/issues/2084), [#2086](https://github.com/567-labs/instructor/pull/2086))
- **Validation retry budgets**: Add positive cumulative `token_budget` limits for structured non-streaming retries, immutable `completion:usage` snapshots, sync/async cutoff parity, and stable cumulative usage metadata. Valid responses still win after crossing the budget. When a budget is configured, a failed attempt with unavailable usage stops before another provider call. ([#2512](https://github.com/567-labs/instructor/pull/2512), [#2391](https://github.com/567-labs/instructor/issues/2391), [#2392](https://github.com/567-labs/instructor/pull/2392))

### Changed
- **Contributor workflow**: Align contributor setup and dependency management around locked `uv sync` environments, `uv run` commands, and `uv add` only for intentional project metadata changes. ([#2516](https://github.com/567-labs/instructor/pull/2516), [#2354](https://github.com/567-labs/instructor/pull/2354))

### Fixed
- **Mistral SDK compatibility**: Support the `mistralai` 2.x client export on Python 3.10+ while retaining the compatible 1.x fallback required by Python 3.9. ([#2513](https://github.com/567-labs/instructor/pull/2513), [#2298](https://github.com/567-labs/instructor/pull/2298), [#2365](https://github.com/567-labs/instructor/issues/2365))
- **Bedrock reasoning JSON**: Parse the final complete JSON value after reasoning text or `<think>` blocks, preserve JSON escape sequences, and keep caller-owned messages unchanged during Bedrock request preparation and retries. ([#2514](https://github.com/567-labs/instructor/pull/2514), [#2076](https://github.com/567-labs/instructor/issues/2076), [#2287](https://github.com/567-labs/instructor/pull/2287))
- **Remote multimodal fetches**: Apply the existing 30-second request timeout to image, audio, and PDF downloads so an unresponsive URL cannot block a caller indefinitely. ([#2507](https://github.com/567-labs/instructor/pull/2507))
- **OpenAI streaming retries**: Keep TOOLS, JSON, JSON_SCHEMA, and MD_JSON retries on the streaming parser after the one-shot model marker is consumed, allowing corrected streamed responses to validate successfully. ([#2508](https://github.com/567-labs/instructor/pull/2508))
- **Iterable streaming unions**: Parse PEP 604 unions (`create_iterable(response_model=Weather | GoogleSearch)`, `Iterable[Weather | GoogleSearch]`) member by member instead of calling `model_validate_json` on `types.UnionType`. ([#2509](https://github.com/567-labs/instructor/pull/2509))
- **Package metadata**: Point the published distribution's repository URL at the current `567-labs/instructor` organization and validate it before release.
- **Retry usage accounting**: Accumulate nested and newly added numeric usage fields across OpenAI and Anthropic retries, including prediction, cache-write, cache-creation, and server-tool counters, without treating boolean metadata as billable usage. ([#2493](https://github.com/567-labs/instructor/issues/2493), [#2500](https://github.com/567-labs/instructor/pull/2500))
- **OpenAI Responses reask**: Add a fallback correction message when a `RESPONSES_TOOLS` response contains no tool calls (e.g. reasoning-only output), so retries carry validation feedback instead of resending the identical request. ([#2498](https://github.com/567-labs/instructor/pull/2498))
- **v2 parallel tools**: Preserve raw iterable type hints through the sync and async patch wrappers so parallel tool schemas and results retain every requested model type. ([#2501](https://github.com/567-labs/instructor/pull/2501))
- **Credential redaction**: Hide common OAuth and Google API credential aliases in nested v2 debug logging while preserving non-secret token configuration. ([#2490](https://github.com/567-labs/instructor/issues/2490), [#2491](https://github.com/567-labs/instructor/pull/2491))
- **Retry and message integrity**: Preserve cache keys and caller-owned retry messages, retain empty-content legacy function calls, return Anthropic tool results for every parallel tool call, and handle missing OpenAI/Mistral tool calls as retryable parse failures. ([#2454](https://github.com/567-labs/instructor/issues/2454), [#2455](https://github.com/567-labs/instructor/pull/2455), [#2464](https://github.com/567-labs/instructor/issues/2464), [#2484](https://github.com/567-labs/instructor/pull/2484), [#2485](https://github.com/567-labs/instructor/issues/2485), [#2486](https://github.com/567-labs/instructor/pull/2486), [#2448](https://github.com/567-labs/instructor/pull/2448), [#2453](https://github.com/567-labs/instructor/pull/2453))
- **Streaming and DSL correctness**: Isolate partial-model recursion guards, preserve partial nested models and explicit nulls, harden citation matching, derive useful Iterable union names, and continue scanning JSON streams after non-JSON or multiple balanced values. ([#2422](https://github.com/567-labs/instructor/issues/2422), [#2430](https://github.com/567-labs/instructor/pull/2430), [#2431](https://github.com/567-labs/instructor/issues/2431), [#2452](https://github.com/567-labs/instructor/pull/2452), [#2456](https://github.com/567-labs/instructor/pull/2456), [#2461](https://github.com/567-labs/instructor/issues/2461), [#2463](https://github.com/567-labs/instructor/pull/2463), [#2476](https://github.com/567-labs/instructor/pull/2476), [#2487](https://github.com/567-labs/instructor/pull/2487), [#2489](https://github.com/567-labs/instructor/pull/2489))
- **Provider request handling**: Avoid mutating Gemini generation config and cached OpenAI schemas, disable Anthropic parallel calls for forced single-tool requests, forward Bedrock default models, and label OpenAI audio as WAV or MP3 without misrepresenting unsupported formats. ([#2450](https://github.com/567-labs/instructor/issues/2450), [#2451](https://github.com/567-labs/instructor/pull/2451), [#2465](https://github.com/567-labs/instructor/issues/2465), [#2467](https://github.com/567-labs/instructor/pull/2467), [#2477](https://github.com/567-labs/instructor/issues/2477), [#2478](https://github.com/567-labs/instructor/pull/2478), [#2447](https://github.com/567-labs/instructor/pull/2447), [#2415](https://github.com/567-labs/instructor/pull/2415))
- **Batch, CLI, and citation runtime**: Accept valid empty batch objects, use typed OpenAI file attributes in the CLI, normalize `None` message content, and install `regex` as the direct dependency required by `CitationMixin`. ([#2473](https://github.com/567-labs/instructor/pull/2473), [#2441](https://github.com/567-labs/instructor/pull/2441), [#2440](https://github.com/567-labs/instructor/pull/2440), [#2443](https://github.com/567-labs/instructor/pull/2443))
- **Provider documentation**: Refresh retired Cerebras model IDs, clarify current and deprecated Google provider prefixes, and fix the Vertex Google GenAI example so its default model is passed to `from_genai()`. ([#2494](https://github.com/567-labs/instructor/pull/2494), [#2289](https://github.com/567-labs/instructor/issues/2289), [#2343](https://github.com/567-labs/instructor/pull/2343), [#2416](https://github.com/567-labs/instructor/issues/2416), [#2475](https://github.com/567-labs/instructor/pull/2475))
- **Multimodal (Audio)**: Raise explicit `ValueError` or `FileNotFoundError` from `Audio.from_url()` and `Audio.from_path()` instead of relying on bare `assert` statements that can disappear under `python -O`. ([#2361](https://github.com/567-labs/instructor/pull/2361))
- **v2 message handling**: Preserve caller-owned message lists and nested content across request preparation and retries for OpenAI-compatible, Cohere, Mistral, OpenRouter, Writer, and xAI handlers. ([#2417](https://github.com/567-labs/instructor/issues/2417), [#2428](https://github.com/567-labs/instructor/issues/2428))
- **v2 JSON extraction**: Prefer the final complete top-level JSON value in text responses and retain every JSON object when multiple objects arrive in one streaming chunk.
- **v2 schemas**: Treat fields with Pydantic `default_factory` values as optional in generated OpenAI tool schemas.
- **v2 partial streaming**: Build model instances for present `Optional[BaseModel]` fields during incomplete streams instead of exposing raw dictionaries.
- **v2 iterable unions**: Generate stable member-derived names such as `IterableAOrB` for both `Union[A, B]` and `A | B` response models.
- **Mistral/Vertex AI partial streaming**: Avoid forwarding iterable-only parser arguments into completed `Partial` responses, preventing final Pydantic validation errors for sync and async streams.
- **Batch providers**: Handle missing optional SDKs safely, validate OpenAI batch input before client setup, report exhausted output-file retries clearly, and remove unreachable fallbacks.
- **OpenAI/Writer tools**: Raise clear response-parsing errors for completions with no choices or tool calls instead of leaking attribute and index errors.
- **Fireworks streaming**: Keep non-streaming async calls non-streaming and return streaming async generators without incorrectly awaiting them.
- **GenAI uploads**: Respect `max_retries=0` without an unwanted sleep or polling request, allow recovery on the final permitted retry, and report nameless pending uploads clearly before polling.
- **Gemini/GenAI messages**: Honor an explicit system message for unstructured requests, remove the unsupported raw `system` argument, and reject invalid scalar message content clearly.
- **Templating**: Use populated `contents` when `messages` is empty, avoid mutating nested caller input, and preserve uncopyable metadata during template expansion.
- **Anthropic system messages**: Reject invalid new system-message values even when no existing system message is present.
- **Python 3.9**: Include the required type-evaluation backport in minimal installs, keep overload metadata available, and avoid runtime evaluation of unsupported union syntax in the core response path and offline tests.
- **v2 imports**: Defer OpenAI SDK imports from core v2 modules until an OpenAI-specific path actually needs them, reducing import side effects for non-OpenAI usage. ([#2390](https://github.com/567-labs/instructor/pull/2390))
- **v2 response models**: Treat `list[A | B]` PEP 604 unions of Pydantic models as iterable response models, matching `list[Union[A, B]]` schema behavior. ([#2377](https://github.com/567-labs/instructor/pull/2377))
- **OpenAI Responses API**: Align `RESPONSES_TOOLS` `text.format` with the forced tool schema and add targeted retry guidance when tool calls return empty `{}` arguments. ([#2300](https://github.com/567-labs/instructor/issues/2300), [#2304](https://github.com/567-labs/instructor/pull/2304))

### Security
- **LLM validator isolation**: Send validation rules and candidate values as structured JSON data under a fixed trusted instruction to reduce prompt-injection risk, and raise `ValueError` for rejected values instead of relying on optimization-sensitive assertions. ([#2511](https://github.com/567-labs/instructor/pull/2511), [#2056](https://github.com/567-labs/instructor/issues/2056), [#2307](https://github.com/567-labs/instructor/pull/2307))

### Tests / CI
- **Fork-safe contributor checks**: Mark auto-client network tests explicitly and exclude them from core, coverage, and release lanes so fork PRs without provider secrets do not fail with empty authorization headers.
- **Coverage and test quality**: Run the complete offline suite on Python 3.9-3.13, enforce fork-safe statement and branch coverage plus supported-version type checks in pull-request CI, add strict resource and thread warning checks, and provide a manual retry-mutation workflow. Consolidate typed response, stream, and SDK fixtures; remove duplicate tests and unreachable provider paths; and replace coverage-only stubs with meaningful edge-case and transport-backed provider checks.
- **Release safety**: Validate the declared source, lockfile, changelog, tag, and built artifacts before any publication step; require an explicit version confirmation and publish opt-in; and publish the exact tested assets instead of rebuilding from a moving branch.

---

## [1.15.4] - 2026-06-27

### Fixed
- **CLI fine-tuning**: Use the uploaded validation file ID when creating a fine-tuning job from local files, instead of passing the local validation file path through to OpenAI. ([#2397](https://github.com/567-labs/instructor/pull/2397))
- **v2 core**: Prepare list and primitive response models before provider handler dispatch, fixing `list[Model]` and scalar response-model crashes such as `AttributeError: type object 'list' has no attribute 'model_json_schema'`. ([#2374](https://github.com/567-labs/instructor/issues/2374))
- **v2 streaming**: Preserve backticks inside JSON string values during streamed JSON extraction.
- **v2 multimodal**: Accept raw bytes in `Image.autodetect()` for JPEG, PNG, GIF, and WebP, while raising clear errors for unsupported image inputs. ([#2344](https://github.com/567-labs/instructor/issues/2344))
- **Docs**: Refresh stale OpenAI and Ollama model strings in documentation examples. ([#2395](https://github.com/567-labs/instructor/issues/2395))

---

## [1.15.3] - 2026-06-15

### Fixed
- **Bedrock**: Route `top_k`/`topK` through `additionalModelRequestFields` instead of leaving it as a top-level Converse kwarg. AWS `InferenceConfiguration` only supports `maxTokens`/`stopSequences`/`temperature`/`topP`, so a leftover `top_k` reached `client.converse(top_k=...)` and boto3 raised `ParamValidationError: Unknown parameter "top_k"`.
- **Gemini/GenAI**: Fold `generation_config` (and `safety_settings`/`thinking_config`) into `config` when `response_model=None`, so plain-text calls no longer raise `generate_content() got an unexpected keyword argument 'generation_config'` ([#2366](https://github.com/567-labs/instructor/issues/2366)).
- **v2 cleanup**: Consolidate small provider/runtime fixes for Gemini JSON prompts, Cohere templating, JSON array extraction, iterable streaming, missing `jsonref` dependency guidance, retry semantics and hook metadata, and multimodal autodetection.

### Tests / CI
- **Type checking**: Upgrade to `ty` 0.0.44, enforce warning-free checks with GitHub annotations, cover V2 tests, validate supported Python versions and platforms, and strengthen installed-package public API typing tests.

---

## [1.15.2] - 2026-05-10

### Security
- **Logging**: Redact sensitive request fields from debug logs, including nested auth headers such as `Authorization` and `x-api-key`. ([#2297](https://github.com/567-labs/instructor/pull/2297))

### Fixed
- **Templating (GenAI/VertexAI)**: `process_message` no longer crashes with `TypeError: Can't compile non template nodes` when multimodal messages contain image/URI/bytes Parts alongside `validation_context`. Non-text Parts (where `part.text` is `None`) now pass through unchanged. ([#2253](https://github.com/567-labs/instructor/issues/2253))
- **Retry**: `IncompleteOutputException` now propagates directly to the caller without being wrapped in `InstructorRetryException`, making `except IncompleteOutputException` catch blocks work as documented. Applies to both sync and async paths. ([#2273](https://github.com/567-labs/instructor/issues/2273))
- **Anthropic/Bedrock**: Omit `None` fields from Anthropic tool-use retry payloads so Bedrock reasks no longer fail with HTTP 400 when `caller=None`. ([#2301](https://github.com/567-labs/instructor/pull/2301))
- **Responses streaming**: Surface reasoning-summary events in `RESPONSES_TOOLS` partial streaming and await callback return values when they are awaitable. ([#2299](https://github.com/567-labs/instructor/pull/2299))

## [1.15.1] - 2026-04-03

### Security
- **Bedrock**: Block remote HTTP(S) image URL fetching in `_openai_image_part_to_bedrock` — only `data:` URLs are now accepted, preventing SSRF via user-controlled image URLs
- **Bedrock/PDF**: Block remote URL and local file fetching in `PDF.to_bedrock` — only base64 data or `s3://` sources are now supported, preventing SSRF and local file disclosure

### Added
- **Hooks**: `completion:error` and `completion:last_attempt` handlers now receive `attempt_number`, `max_attempts`, and `is_last_attempt` as keyword arguments. Old-style handlers remain fully backward-compatible.
- **Anthropic**: `from_provider("anthropic/...")` now sets a `User-Agent: instructor/<version>` header on the Anthropic client

### Fixed
- **Anthropic usage**: Initialize usage correctly for `ANTHROPIC_REASONING_TOOLS` and `ANTHROPIC_PARALLEL_TOOLS` modes — previously fell through to OpenAI usage tracking with wrong field names
- **OpenRouter**: Use `reask_md_json` for `OPENROUTER_STRUCTURED_OUTPUTS` retries instead of `reask_default` (tool-call format), fixing malformed retry prompts
- **Templating**: Return `kwargs` unchanged instead of `None` in `handle_templating` when message list is empty or format is unrecognized; `process_message` also now returns the original message unchanged for unrecognized formats instead of `None`
- **`from_openai`**: Allow `Mode.JSON_SCHEMA` for the OpenAI provider — it was incorrectly blocked by the mode validation check
- **Bedrock**: Pass through `cachePoint` dicts in message content unchanged — previously raised `ValueError: Unsupported dict content for Bedrock`, breaking prompt caching (regression since v1.13.0)
- **Bedrock**: Allow `Mode.MD_JSON` in `from_bedrock`
- **Parallel tools**: `ParallelBase` generator now consumed into `ListResponse` in both sync and async paths, fixing `AttributeError` when setting `_raw_response` on a generator

---

## [1.15.0] - 2026-04-02

### Security
- Pin litellm to `<=1.82.6` to block compromised versions 1.82.7 and 1.82.8 ([#2219](https://github.com/567-labs/instructor/pull/2219))
- Make `diskcache` an optional dependency, removing it from all users' transitive dependency trees and mitigating CVE-2025-69872 ([#2211](https://github.com/567-labs/instructor/pull/2211))

### Fixed
- **Usage tracking**: Preserve `response.usage` subclass type (e.g. LiteLLM, Langfuse) when accumulating token counts across retries — fixes downstream `.get()` method loss ([#2217](https://github.com/567-labs/instructor/pull/2217), [#2199](https://github.com/567-labs/instructor/pull/2199))
- **Gemini**: Exclude `HARM_CATEGORY_IMAGE_*` safety categories from standard Gemini API calls — these are Vertex AI-only and caused `400 INVALID_ARGUMENT` errors ([#2174](https://github.com/567-labs/instructor/pull/2174))
- **Gemini**: Detect truncated responses (`finish_reason=MAX_TOKENS`) in `GENAI_STRUCTURED_OUTPUTS` mode and raise `IncompleteOutputException` immediately instead of retrying with malformed JSON ([#2232](https://github.com/567-labs/instructor/pull/2232))
- **`create_with_completion`**: Handle `List[Model]` response models that lack `_raw_response` attribute — previously raised `AttributeError`, now returns `None` for the completion ([#2167](https://github.com/567-labs/instructor/pull/2167))
- **Partial streaming**: Preserve default `Literal` field values (e.g. `type: Literal["Person"] = "Person"`) during streaming instead of emitting `None` before the field arrives ([#2204](https://github.com/567-labs/instructor/pull/2204))
- **Partial streaming**: Support PEP 604 union syntax (`str | int`) in `Partial` models on Python 3.10+ ([#2200](https://github.com/567-labs/instructor/pull/2200))
- **Validators**: Fix `allow_override=True` in `llm_validator` — the override branch was unreachable due to a misplaced assertion, so `fixed_value` was never returned ([#2215](https://github.com/567-labs/instructor/pull/2215))
- **Parallel tools**: `ParallelBase` responses now return `ListResponse` (consistent with `IterableBase`) instead of a raw generator with `_raw_response` set on it ([#2216](https://github.com/567-labs/instructor/pull/2216))
- **Multimodal**: Add missing `continue` in `convert_messages` after handling typed (`audio`/`image`) messages — previously fell through to `message["role"]` causing `KeyError` ([#2139](https://github.com/567-labs/instructor/pull/2139))
- **Anthropic**: Fix dead code path for `ANTHROPIC_REASONING_TOOLS` mode — the mode was shadowed by a duplicate `ANTHROPIC_TOOLS` check and never routed correctly ([#2140](https://github.com/567-labs/instructor/pull/2140))

### Added
- **Models**: Add Claude 4 (Opus, Sonnet, Haiku), OpenAI GPT-4.1 series, o3/o4 reasoning models, xAI Grok 3, and DeepSeek R1/V3 to `KnownModelName` type ([#2235](https://github.com/567-labs/instructor/pull/2235))

### Docs
- Update GitHub organization links in README from `instructor-ai` to `567-labs` ([#2149](https://github.com/567-labs/instructor/pull/2149))

### Tests / CI
- Fix `test_xai_optional_dependency` tests to use `monkeypatch` so they pass regardless of whether `xai-sdk` is installed
- Update deprecated Anthropic model names (`claude-3-5-haiku-latest` -> `claude-haiku-4-0-20250414`, `claude-3-7-sonnet-latest` -> `claude-sonnet-4-5-20250514`)
- Update deprecated OpenAI model names (`gpt-3.5-turbo` -> `gpt-4.1-mini`) across unit tests
- Update stale provider model strings in `shared_config.py`: Writer palmyra-x5, Fireworks llama-v3p3, Perplexity sonar-pro

---

## [1.14.5] - 2026-01-29

### Fixed
- **Google GenAI**: `thought_signature` is now preserved across validation retries for thinking models ([#2001](https://github.com/567-labs/instructor/pull/2001))
- **Metadata**: `pyproject.toml` author field corrected so PyPI correctly populates the `Author` field ([#2015](https://github.com/567-labs/instructor/pull/2015))
- **Deps**: Dev dependencies moved to the correct `[dependency-groups]` section in `pyproject.toml` ([#2030](https://github.com/567-labs/instructor/pull/2030))

---

## [1.14.4] - 2026-01-16

### Fixed
- **Responses API**: Validation errors during structured output parsing are now caught and retried correctly ([#2002](https://github.com/567-labs/instructor/pull/2002))
- **Google GenAI**: User-provided `GenerationConfig` labels and custom fields are no longer silently dropped when merging configs ([#2005](https://github.com/567-labs/instructor/pull/2005))
- **Google GenAI**: `SafetySettings` now applied correctly when request contains image content ([#2007](https://github.com/567-labs/instructor/pull/2007))
- **List responses**: Response wrappers no longer crash on attribute-style access ([#2011](https://github.com/567-labs/instructor/pull/2011))
- **`_raw_response`**: Attribute access on list response wrappers works correctly ([#2012](https://github.com/567-labs/instructor/pull/2012))

### Changed
- **`json_tracker`**: Sibling-heuristic algorithm simplified for improved partial-streaming reliability ([#2000](https://github.com/567-labs/instructor/pull/2000))

---

## [1.14.3] - 2026-01-13

### Added
- **Partial streaming**: Completeness-based streaming validation — fields are validated progressively rather than failing mid-stream ([#1999](https://github.com/567-labs/instructor/pull/1999))

### Fixed
- **Streaming reask**: `Stream` objects in reask handlers are now consumed correctly before retry, preventing stale-stream errors ([#1992](https://github.com/567-labs/instructor/pull/1992))

---

## [1.14.2] - 2026-01-13

### Fixed
- **Partial streaming**: Model validators now skip during partial streaming and run only once on the final complete object, preventing spurious errors ([#1994](https://github.com/567-labs/instructor/pull/1994))
- **Partial**: Infinite recursion with self-referential models (e.g. `TreeNode` with `children: List["TreeNode"]`) is now prevented ([#1997](https://github.com/567-labs/instructor/pull/1997))

### Tests / CI
- Provider tests skipped in CI when API secrets are not available ([#1990](https://github.com/567-labs/instructor/pull/1990))

---

## [1.14.1] - 2026-01-08

### Fixed
- **Google GenAI**: `cached_content` parameter now correctly forwarded to support Google context caching ([#1987](https://github.com/567-labs/instructor/pull/1987))

---

## [1.14.0] - 2026-01-04

### Added
- **Bedrock**: Document support — pass PDFs and text files directly to Bedrock models ([#1936](https://github.com/567-labs/instructor/pull/1936))

### Fixed
- **`from_provider()`**: Now respects the `base_url` keyword argument for OpenAI-compatible providers ([#1971](https://github.com/567-labs/instructor/pull/1971))
- **`from_provider()`**: Runtime `ImportError` exceptions are no longer masked, making misconfigured installs easier to diagnose ([#1975](https://github.com/567-labs/instructor/pull/1975))
- **Google GenAI**: `Union` types now allowed in structured output schemas ([#1973](https://github.com/567-labs/instructor/pull/1973))
- **Google GenAI**: `thinking_config` and additional user-provided `GenerationConfig` fields now correctly preserved ([#1972](https://github.com/567-labs/instructor/pull/1972), [#1974](https://github.com/567-labs/instructor/pull/1974))
- **Cohere**: Streaming and V2 API version detection issues resolved ([#1983](https://github.com/567-labs/instructor/pull/1983), [#1844](https://github.com/567-labs/instructor/pull/1844))
- **xAI**: Tools-mode validation fixed ([#1983](https://github.com/567-labs/instructor/pull/1983))
- **Exception handling**: Standardized across all providers ([#1897](https://github.com/567-labs/instructor/pull/1897))

### Changed
- **Type checker**: Switched from Pyright to `ty` for faster incremental type checking ([#1978](https://github.com/567-labs/instructor/pull/1978))
- **Provider factories**: `from_openai`, `from_anthropic`, etc. signatures standardized ([#1898](https://github.com/567-labs/instructor/pull/1898))

---

## [1.13.0] - 2025-11-03

### Added
- **Bedrock**: Image input support — converts OpenAI-style image parts to Bedrock's native format
- **`py.typed`**: Marker file restored for PEP 561 type-checking support ([#1868](https://github.com/567-labs/instructor/pull/1868))

### Fixed
- **`disable_pydantic_error_url()`**: Now correctly suppresses Pydantic validation error URLs via monkey-patching `ValidationError.__str__()` (environment variable approach had no effect post-import)
- **JSON mode**: JSON decode errors now trigger retry logic instead of surfacing as unhandled exceptions ([#1856](https://github.com/567-labs/instructor/pull/1856))
- **Gemini**: Streaming fixed for the Google GenAI SDK ([#1864](https://github.com/567-labs/instructor/pull/1864))
- **Gemini**: `HARM_CATEGORY_JAILBREAK` safety category and Anthropic `tool_result` content blocks now handled correctly ([#1867](https://github.com/567-labs/instructor/pull/1867))
- **Partial**: Fields with `default_factory` no longer retain the factory when made optional during streaming
- **OpenAI**: Dependency version constraint updated to support v2 ([#1858](https://github.com/567-labs/instructor/pull/1858))

---

## [1.12.0] - 2025-10-27

### Fixed
- **Python 3.13**: Compatibility issues and import path corrections in multimodal processing
- **Bedrock**: OpenAI-compatible models now correctly parse responses where reasoning appears before text content
- **Gemini**: `chunk.text ValueError` when `finish_reason=1` no longer crashes streaming
- **Gemini**: `thinking_config` no longer unintentionally passed to the tools helper
- **OpenAI**: `parse:error` hook now correctly fires for `InstructorValidationError`
- **JSON parsing**: Broken regex patterns removed from JSON extraction function
- **Cohere**: V2 API version detection improved ([#1844](https://github.com/567-labs/instructor/pull/1844))

---

## [1.11.3] - 2025-09-04

### Added
- **Hooks**: Hook combination via `__add__` / `combine()` — merge multiple hook handlers together
- **Hooks**: Per-call hooks — pass hooks directly to individual `.create()` calls without registering globally
- **Retry**: `InstructorRetryException` now tracks all failed attempts including exceptions and raw completions for better introspection
- **Docs**: `llms.txt` support via `mkdocs-llmstxt` plugin for AI/LLM consumers

### Fixed
- **`InstructorError.__str__()`**: Now correctly formats failed-attempt details
- **Retry**: Failed attempts propagated through reask handlers
- **Imports**: Backward compatibility imports restored for `function_calls` and `validators` modules

---

## [1.11.1] - 2025-08-27

### Changed
- Upgraded all dependencies to latest versions

---

## [1.11.0] - 2025-08-27

### Added
- **OpenRouter**: Provider support in `from_provider()` using `OPENROUTER_API_KEY`
- **LiteLLM**: Provider support in `from_provider()` ([#1723](https://github.com/567-labs/instructor/pull/1723))
- **xAI**: Provider utilities following standard provider structure ([#1728](https://github.com/567-labs/instructor/pull/1728))
- **Batch API**: In-memory batching support with improved error handling for OpenAI and Anthropic ([#1746](https://github.com/567-labs/instructor/pull/1746))
- **Hooks**: `completion:error` and `completion:last_attempt` hooks now fully implemented ([#1729](https://github.com/567-labs/instructor/pull/1729))

### Changed
- Codebase reorganized from flat structure to modular provider-based architecture ([#1730](https://github.com/567-labs/instructor/pull/1730))
- Provider-specific message conversion logic moved to dedicated handlers ([#1724](https://github.com/567-labs/instructor/pull/1724))

### Fixed
- Pydantic v2 deprecation warnings resolved by migrating from class `Config` to `ConfigDict` ([#1782](https://github.com/567-labs/instructor/pull/1782))

[Unreleased]: https://github.com/567-labs/instructor/compare/v1.18.0...HEAD
[2.0.0.dev1]: https://github.com/567-labs/instructor/compare/v1.18.0...v2.0.0.dev1
[1.18.0]: https://github.com/567-labs/instructor/compare/v1.17.1...v1.18.0
[1.17.1]: https://github.com/567-labs/instructor/compare/v1.17.0...v1.17.1
[1.17.0]: https://github.com/567-labs/instructor/compare/v1.16.0...v1.17.0
[1.16.0]: https://github.com/567-labs/instructor/compare/v1.15.4...v1.16.0
