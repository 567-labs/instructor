# Structured LLM outputs in Python with Instructor

<p align="center">
  <b>English</b> · <a href="https://github.com/567-labs/instructor/blob/main/README.zh.md">简体中文</a>
</p>

Define the data you need as a Pydantic model. Instructor asks your LLM for those fields and validates the response. [Install `instructor[openai]`](docs/installation.md) and set `OPENAI_API_KEY` to run this example.

```python
import instructor
from pydantic import BaseModel


# Define what you want
class User(BaseModel):
    name: str
    age: int


# Extract it from natural language
client = instructor.from_provider("openai/gpt-6-luna")
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "John is 25 years old"}],
)

print(user)  # User(name='John', age=25)
```

The same client supports `client.responses.create(input="John is 25 years old", response_model=User, store=False)`.
See [OpenAI model defaults](docs/integrations/model-selection.md#openai-request-defaults) for endpoint and reasoning options.

If the input might contain no match, use `response_model=User | None` and tell the model when to return null. The result is a `User` or `None`. [See nullable responses and frozen dataclasses](docs/concepts/maybe.md).

If a response fails validation, Instructor can retry with feedback from Pydantic. [Extract your first record](https://python.useinstructor.com/getting-started/) or [stream a list of records](https://python.useinstructor.com/concepts/iterable/).

Instructor supports classification and scoring through the OpenAI Decisions API and Jev. [Define a decision model in Python](https://python.useinstructor.com/concepts/decisions/).

[![PyPI](https://img.shields.io/pypi/v/instructor?style=flat-square)](https://pypi.org/project/instructor/)
[![Downloads](https://img.shields.io/pypi/dm/instructor?style=flat-square)](https://pypi.org/project/instructor/)
[![GitHub Stars](https://img.shields.io/github/stars/567-labs/instructor?style=flat-square)](https://github.com/567-labs/instructor)
[![Discord](https://img.shields.io/discord/1192334452110659664?style=flat-square)](https://discord.gg/bD9YE9JArw)
[![Twitter](https://img.shields.io/twitter/follow/jxnlco?style=flat-square)](https://twitter.com/jxnlco)

> **Use Instructor for fast extraction, reach for PydanticAI when you need agents.** Instructor keeps schema-first flows simple and cheap. If your app needs richer agent runs, built-in observability, or shareable traces, try [PydanticAI](https://ai.pydantic.dev/). PydanticAI is the official agent runtime from the Pydantic team, adding typed tools, replayable datasets, evals, and production dashboards while using the same Pydantic models. Dive into the [PydanticAI docs](https://ai.pydantic.dev/) to see how it extends Instructor-style workflows.

## Why use Instructor?

Getting structured data from LLMs is hard. You need to:

1. Write complex JSON schemas
2. Handle validation errors  
3. Retry failed extractions
4. Parse unstructured responses
5. Deal with different provider APIs

**Instructor handles all of this with one simple interface:**

<table>
<tr>
<td><b>Without Instructor</b></td>
<td><b>With Instructor</b></td>
</tr>
<tr>
<td>

```python
response = openai.chat.completions.create(
    model="gpt-6-luna",
    reasoning_effort="none",
    messages=[{"role": "user", "content": "..."}],
    tools=[
        {
            "type": "function",
            "function": {
                "name": "extract_user",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "age": {"type": "integer"},
                    },
                },
            },
        }
    ],
)

# Parse response
tool_call = response.choices[0].message.tool_calls[0]
user_data = json.loads(tool_call.function.arguments)

# Validate manually
if "name" not in user_data:
    # Handle error...
    pass
```

</td>
<td>

```python
client = instructor.from_provider("openai/gpt-6-luna")

user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "..."}],
)

# That's it! user is validated and typed
```

</td>
</tr>
</table>

## Choose your provider

Instructor 2.0 requires Python 3.10 or later. The base package installs no
provider SDK. For the example above, install the OpenAI extra.

```bash
pip install "instructor[openai]"
```

For Claude, use `instructor[anthropic]`. Use `instructor[openai,anthropic]`
for both, or `instructor[legacy]` for the 1.x default dependencies.
[See the optional features and migration guide](docs/installation.md).

With uv or Poetry, run
```bash
uv add "instructor[openai]"
poetry add "instructor[openai]"
```

<a id="works-with-every-major-provider"></a>

## Choose a provider

Install one extra, set the corresponding key and choose one model string. The `client.create()` call above stays the same. `client.chat.completions.create()` also works.

<!-- BEGIN generated quick starts -->

| Provider | Model string | Package | API key variable |
| --- | --- | --- | --- |
| [OpenAI](docs/integrations/openai.md) | `openai/gpt-6-luna` | `instructor[openai]` | `OPENAI_API_KEY` |
| [Anthropic](docs/integrations/anthropic.md) | `anthropic/claude-haiku-5-5` | `instructor[anthropic]` | `ANTHROPIC_API_KEY` |
| [Google](docs/integrations/google.md) | `google/gemini-3.8-flash` | `instructor[google-genai]` | `GOOGLE_API_KEY` |
| [OpenRouter](docs/integrations/openrouter.md) | `openrouter/google/gemini-3.8-flash` | `instructor[openai]` | `OPENROUTER_API_KEY` |

<!-- END generated quick starts -->

Only the prefix before the first slash selects the provider. For example, `openrouter/google/gemini-3.8-flash` sends the full `google/gemini-3.8-flash` ID to OpenRouter. It needs no Google SDK or Google key. See [all prefixes, defaults and SDK wrappers](docs/concepts/from_provider.md).

## Production-ready features

### Automatic retries

Failed validations are automatically retried with the error message:

```python
from pydantic import BaseModel, field_validator


class User(BaseModel):
    name: str
    age: int

    @field_validator('age')
    def validate_age(cls, v):
        if v < 0:
            raise ValueError('Age must be positive')
        return v


# Instructor automatically retries when validation fails
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "..."}],
    max_retries=3,
)
```

### Streaming support

Stream partial objects as they're generated:

```python
from instructor import Partial

for partial_user in client.create(
    response_model=Partial[User],
    messages=[{"role": "user", "content": "..."}],
    stream=True,
):
    print(partial_user)
    # User(name=None, age=None)
    # User(name="John", age=None)
    # User(name="John", age=25)
```

### Nested objects

Extract complex, nested data structures:

```python
class Address(BaseModel):
    street: str
    city: str
    country: str


class User(BaseModel):
    name: str
    age: int
    addresses: list[Address]


# Instructor handles nested objects automatically
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "..."}],
)
```

## Used in production by

Trusted by over 100,000 developers and companies building AI applications:

- **3M+ monthly downloads**
- **10K+ GitHub stars**  
- **1000+ community contributors**

Companies using Instructor include teams at OpenAI, Google, Microsoft, AWS, and many YC startups.

## Get started

### Basic extraction

Extract structured data from any text:

```python
from pydantic import BaseModel
import instructor

client = instructor.from_provider("openai/gpt-6-luna")


class Product(BaseModel):
    name: str
    price: float
    in_stock: bool


product = client.create(
    response_model=Product,
    messages=[{"role": "user", "content": "iPhone 15 Pro, $999, available now"}],
)

print(product)
# Product(name='iPhone 15 Pro', price=999.0, in_stock=True)
```

### Multiple languages

Instructor's simple API is available in many languages:

- [Python](https://python.useinstructor.com) - The original
- [TypeScript](https://js.useinstructor.com) - Full TypeScript support
- [Ruby](https://ruby.useinstructor.com) - Ruby implementation  
- [Go](https://go.useinstructor.com) - Go implementation
- [Elixir](https://hex.pm/packages/instructor) - Elixir implementation
- [Rust](https://rust.useinstructor.com) - Rust implementation

### Learn more

- [Documentation](https://python.useinstructor.com) - Comprehensive guides
- [Examples](https://python.useinstructor.com/examples/) - Copy-paste recipes  
- [Blog](https://python.useinstructor.com/blog/) - Tutorials and best practices
- [Discord](https://discord.gg/bD9YE9JArw) - Get help from the community

## Why use Instructor over alternatives?

**vs Raw JSON mode**: Instructor provides automatic validation, retries, streaming, and nested object support. No manual schema writing.

**vs LangChain/LlamaIndex**: Instructor is focused on one thing - structured extraction. It's lighter, faster, and easier to debug.

**vs Custom solutions**: Battle-tested by thousands of developers. Handles edge cases you haven't thought of yet.

## Contributing

We welcome contributions! Check out our [good first issues](https://github.com/567-labs/instructor/labels/good%20first%20issue) to get started.

## License

MIT License - see [LICENSE](https://github.com/567-labs/instructor/blob/main/LICENSE) for details.

---

<p align="center">
Built by the Instructor community. Special thanks to <a href="https://twitter.com/jxnlco">Jason Liu</a> and all <a href="https://github.com/567-labs/instructor/graphs/contributors">contributors</a>.
</p>
