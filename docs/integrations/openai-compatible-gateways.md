---
title: OpenAI-compatible gateways
description: Find the base URL, key variable and initial mode for a gateway. Use a provider prefix or configure an OpenAI SDK client yourself.
---

# OpenAI-compatible gateways

Install [`instructor[openai]`](../installation.md). The OpenAI SDK can send
requests to other services. Use a key issued by the service receiving your
messages and schema.

## Built-in provider clients

The [prefix](../concepts/from_provider.md#provider-string-format) selects the
gateway. The rest of the string is the model or route ID, including any
slashes. For these gateways, `api_key=` takes precedence over the listed
environment variables. Instructor checks them in order.

<!-- BEGIN generated endpoints -->

| Prefix | Default base URL | Key variables | Initial mode |
| --- | --- | --- | --- |
| [`zhipuai`][zhipuai] | `https://open.bigmodel.cn/api/paas/v4/` | `ZHIPUAI_API_KEY`, `BIGMODEL_API_KEY` | `TOOLS` |
| [`zai`][zai] | `https://api.z.ai/api/paas/v4/` | `ZAI_API_KEY` | `TOOLS` |
| [`hubris`][hubris] | `https://api.hubris.pro/v1` | `HUBRIS_API_KEY` | `TOOLS` |
| [`atlascloud`][atlascloud] | `https://api.atlascloud.ai/v1` | `ATLASCLOUD_API_KEY` | `TOOLS` |
| [`requesty`][requesty] | `https://router.requesty.ai/v1` | `REQUESTY_API_KEY` | `TOOLS` |
| [`sarvam`][sarvam] | `https://api.sarvam.ai/v2` | `SARVAM_API_KEY` | `MD_JSON` |
| [`orcarouter`][orcarouter] | `https://api.orcarouter.ai/v1` | `ORCAROUTER_API_KEY` | `TOOLS` |
| [`minimax`][minimax] | `https://api.minimax.io/v1` | `MINIMAX_API_KEY` | `TOOLS` |
| [`manifest`][manifest] | `https://app.manifest.build/v1` | `MANIFEST_API_KEY` | `TOOLS` |

<!-- END generated endpoints -->

[zhipuai]: https://docs.bigmodel.cn/cn/guide/start/quick-start
[zai]: https://docs.z.ai/guides/overview/quick-start
[hubris]: https://hubris.pro/docs/api/chat-completions
[atlascloud]: https://www.atlascloud.ai/docs/llm-protocols
[requesty]: https://docs.requesty.ai/quickstart
[sarvam]: https://docs.sarvam.ai/api/token-factory
[orcarouter]: https://docs.orcarouter.ai/introduction
[minimax]: https://platform.minimax.io/docs/api-reference/text-openai-api
[manifest]: https://manifest.build/llm-gateway/docs/introduction

Z.ai and ZhipuAI use separate regional endpoints and keys. For Hubris,
the default host changed from `api.hubris.pw` to `api.hubris.pro`.
An explicit `base_url` overrides the destination and keeps the selected
gateway's key. Only override it with a URL you trust.

Set `INSTRUCTOR_MODEL` to a route your account can access, such as
`manifest/auto`, and set the corresponding credential variable.

```python
import os

import instructor
from pydantic import BaseModel


class Contact(BaseModel):
    name: str


client = instructor.from_provider(os.environ["INSTRUCTOR_MODEL"])
contact = client.create(
    response_model=Contact,
    messages=[{"role": "user", "content": "My name is Ada."}],
)
print(contact.name)
```

For async calls, pass `async_client=True` and await `client.create()`.
Pass gateway-specific request options in `extra_body`. If you already have
a configured SDK client, use a wrapper such as `instructor.from_requesty(sdk)`.
The wrapper uses the SDK client's existing URL and credentials.

### Modes

Check the [registered modes](../modes-comparison.md#mode-compatibility-list)
and the gateway's model catalog. When a router can choose between models,
use a mode supported by every possible destination. A gateway keeps
Chat Completions even if the model ID would select Responses on OpenAI.
To see the returned model ID, use `create_with_completion()` and inspect
the SDK completion from that same call.

### Which OpenAI settings carry over?

When `from_provider()` creates an OpenAI SDK client for a named gateway,
OpenRouter, Azure or Ollama, it ignores these OpenAI environment defaults.

| Environment variables | What they configure |
| --- | --- |
| `OPENAI_ORG_ID`, `OPENAI_PROJECT_ID`, `OPENAI_CUSTOM_HEADERS` | Headers sent with requests |
| `OPENAI_ADMIN_KEY`, `OPENAI_WEBHOOK_SECRET` | SDK credentials for administration and webhook verification |

Explicit SDK options such as `organization=`, `project=` or
`default_headers=` still apply.

**Using `openai/` with a custom URL keeps the OpenAI SDK defaults.**
The same applies when you wrap an existing SDK client. Supply the
gateway's key explicitly and check which headers the SDK will send.
Use a separate environment if it contains settings for another account.

## Configure a gateway with the OpenAI SDK

For an unlisted Chat Completions service, use the `openai/` prefix with
an explicit base URL and key. For example, these services publish their
own endpoint and model choices.

| Service | Base URL | Model ID |
| --- | --- | --- |
| [Runcrate](https://www.runcrate.ai/chat-api) | `https://api.runcrate.ai/v1` | Include the organization prefix. |
| [AI Stupid Level](https://aistupidlevel.info/router/docs) | `https://aistupidlevel.info/v1` | Choose a route such as `auto-coding`. |
| [Tsubasa](https://tsubasa.sh/integrations/openai-sdk) | `https://api.tsubasa.sh/v1` | Use an enabled ID from `/v1/models`. |

Configure all three environment variables below together. The example uses
tool calling. For a route that returns plain text, try `mode=instructor.Mode.MD_JSON`.

```python
import os

import instructor

url = os.environ["GATEWAY_BASE_URL"].strip()
key = os.environ["GATEWAY_API_KEY"].strip()
if not url or not key:
    raise ValueError("Set the gateway's base URL and API key.")

client = instructor.from_provider(
    f"openai/{os.environ['GATEWAY_MODEL']}", base_url=url, api_key=key
)
name = client.create(
    response_model=str,
    messages=[{"role": "user", "content": "Extract the name. Ada works on maps."}],
)
print(name)
```

Use [`from_openai(sdk, model=...)`](../concepts/from_provider.md#wrap-an-existing-sdk-client)
to wrap your own `OpenAI` or `AsyncOpenAI` instance. Both approaches select
the OpenAI adapter. Instructor never changes adapters based on the URL.
