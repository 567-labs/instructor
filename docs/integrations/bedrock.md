---
title: Structured outputs with Amazon Bedrock
description: Use the Bedrock Converse API with Pydantic, select a region and inference profile, and configure tool choice.
---

# Structured Outputs with AWS Bedrock

## Prerequisites

Install `instructor[bedrock]`. Configure AWS credentials with permission
to invoke the model. Check the [AWS model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-haiku-5-5.html)
for regions that support this Claude inference profile.

## Sync Example

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("bedrock/global.anthropic.claude-haiku-5-5")
messages: list[instructor.Message] = [
    {"role": "user", "content": "Jason is 25 years old."}
]
user = client.create(response_model=User, messages=messages)
print(user)
```

## Auto Client Setup

The `bedrock/` prefix selects boto3's `bedrock-runtime` client.
Instructor passes the whole model or inference profile ID after the
first slash to `converse`. The client uses `region=` if supplied,
then `AWS_DEFAULT_REGION`, then `us-east-1`.

### Environment Configuration

Use an AWS role, an AWS profile or the SDK's credential environment
variables. Choose `region=` explicitly if the profile's default region
differs from Instructor's default.

### Bedrock API keys

You can set `AWS_BEARER_TOKEN_BEDROCK` or pass a token in `api_key=` to
`from_provider`. An explicit token is scoped to the new client. See
[AWS Bedrock API keys](https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html).

## Async Example

Pass `async_client=True` with either factory. Instructor runs the
blocking `converse` call in a worker thread. This example reuses
`User` and `messages` from above.

```python
import asyncio


async def extract() -> User:
    client = instructor.from_provider(
        "bedrock/global.anthropic.claude-haiku-5-5", async_client=True
    )
    return await client.create(response_model=User, messages=messages)


print(asyncio.run(extract()))
```

## Supported Modes

When constructing a client, `from_provider` chooses `Mode.TOOLS` if
the ID contains `anthropic` or `claude`, ignoring case. Other IDs
start in `Mode.MD_JSON`. This check runs locally. For an opaque
deployment ID, pass the appropriate `mode=` explicitly.

- `Mode.TOOLS` requests a function named after the response class.
- `Mode.MD_JSON` asks for JSON in the prompt.
- `Mode.JSON_SCHEMA` requests structured text using `outputConfig`.
- `Mode.TOOLS_STRICT` requests schema enforcement on a tool call.

Check [AWS structured output support](https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html)
before using either schema-enforced mode. In both tool modes, the default
tool choice follows the [Claude model and thinking settings](model-selection.md#claude-request-defaults).
Pass `toolConfig={"toolChoice": {"auto": {}}}` on the request to set
automatic choice explicitly.

## Model and Message Formats {#openai-compatibility-flexible-input-format-and-model-parameter}

Set `model=` or `modelId=` on a request to change the ID sent to
Bedrock. The native `modelId` wins if you pass both. The client keeps
the mode it selected during setup.

You can mix chat messages and native Bedrock content blocks.

```python
user = client.create(
    response_model=User,
    messages=[
        {"role": "system", "content": "Extract the name and age."},
        {"role": "user", "content": [{"text": "Noor is 31."}]},
    ],
    inferenceConfig={"maxTokens": 2048},
)
```

## Images and Documents {#multimodal-images-and-documents}

For a model that supports documents, send a local PDF as a Bedrock
document block alongside the text. Use a neutral name for the document.

```python
document = instructor.PDF.from_path("profile.pdf").to_bedrock(name="Profile")
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": ["Read this profile.", document]}],
)
```

You can also supply native image blocks. See [multimodal inputs](../concepts/multimodal.md)
for file handling and [nested models](../concepts/models.md) for complex records.

## Advanced Configuration

Wrap an existing boto3 client with `from_bedrock` to keep its session,
region and transport settings. With a model ID, this wrapper selects
the same default mode as `from_provider`. With no ID, it starts in
`Mode.TOOLS`.

```python
import boto3

sdk = boto3.client("bedrock-runtime", region_name="us-east-1")
client = instructor.from_bedrock(sdk, model="global.anthropic.claude-haiku-5-5")
```
