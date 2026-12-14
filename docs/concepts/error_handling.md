---
title: Error handling
description: Distinguish invalid configuration, interrupted output, validation failures and exhausted requests.
---

# Error Handling

An invalid provider name fails during setup. A parse error occurs after the
provider answers and may trigger a [validation retry](retrying.md).
An explicit refusal or an interrupted answer stops extraction.

## Exception Reference

Import these exceptions from `instructor.core`. They inherit from
`InstructorError`. SDK setup errors and Pydantic's own `ValidationError`
can also reach the caller.

| Exception | What to check |
| --- | --- |
| `ConfigurationError` | Check the provider prefix, model ID and SDK installation. |
| `ModeError` | Check `provider`, `mode` and `valid_modes`. |
| `IncompleteOutputException` | Check `last_completion` for a refusal, block, interruption or limit. |
| `InstructorRetryException` | Check `n_attempts`, `failed_attempts`, `total_usage` and the chained cause. |
| `TokenBudgetExceeded` | Cumulative usage reached the validation retry budget. |
| `TokenUsageUnavailableError` | Usage could not be verified before another budgeted attempt. |
| `ResponseParsingError` | Inspect `mode` and `raw_response` for an unexpected provider payload. |
| `MultimodalError` | Check `content_type` and `file_path`. |
| `ProviderError`, `ClientError` | Check the SDK and client configuration. |
| `ValidationError`, `AsyncValidationError` | Check the validation rules. The latter exposes `errors`. |

Both budget exceptions inherit from `InstructorRetryException`. Catch them
first if your application handles them separately.

## Common Exceptions

### Provider and Configuration Errors

Both of these examples fail before Instructor makes a provider request.
See the [prefix guide](from_provider.md) and
[registered modes](../modes-comparison.md#mode-compatibility-list).

```python
import instructor
from instructor.core import ConfigurationError, ModeError

try:
    instructor.from_provider("invalid-format")
except ConfigurationError as error:
    print(error)

try:
    instructor.from_provider("perplexity/sonar", mode=instructor.Mode.TOOLS)
except ModeError as error:
    print(error.provider, error.valid_modes)
```

### Incomplete Output

A provider may refuse the request, block the content, reach an output limit
or stop mid-response. The shared retry loop raises
`IncompleteOutputException` without asking again. Inspect the provider's
reason before deciding whether another request would help. For streaming,
catch the exception around iteration too.

### Retry Exhausted

A failed extraction may have received several invalid answers, or no answer
at all. The following example permits at most one validation retry and
disables OpenAI SDK transport retries.

```python
import instructor
from instructor.core import IncompleteOutputException, InstructorRetryException
from pydantic import BaseModel, Field


class User(BaseModel):
    name: str
    age: int = Field(ge=0)


client = instructor.from_provider("openai/gpt-6-luna", max_retries=0)
try:
    user = client.create(
        response_model=User,
        messages=[{"role": "user", "content": "John is 30 years old."}],
        max_retries=1,
    )
except IncompleteOutputException:
    print("The provider stopped before returning a complete answer.")
    raise
except InstructorRetryException as error:
    print(f"Extraction failed after {error.n_attempts} attempts.")
    for attempt in error.failed_attempts or []:
        print(attempt.attempt_number, type(attempt.exception).__name__)
    raise
```

### Validation Error

On the shared structured request path, inspect `failed_attempts` for the
original parsing or Pydantic exceptions. A terminal SDK error can leave this
list empty. Check `error.__cause__` for the failure that ended the request.

Validating a model yourself or revalidating a [cached answer](caching.md) can
raise `pydantic.ValidationError` directly. It is a different class from
`instructor.core.ValidationError`.

## Integration with Hooks

Use [hooks](hooks.md) to observe individual attempts. `parse:error` receives
the original validation or parsing error. `completion:error` reports a
failure to obtain a response. These events cannot count SDK-internal HTTP
retries.

Exception messages, completions and request arguments can contain private
input. Prefer logging the exception type and attempt number. Avoid
automatically restarting a failed extraction with a looser schema or a fresh
budget.
