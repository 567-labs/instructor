"""Historical processing entry points. Import each feature independently."""

from instructor import _public

__all__, __getattr__ = _public(
    globals(),
    ("instructor", "ResponseSchema", "response_schema", "OpenAISchema", "openai_schema"),
    ("instructor.v2.core.messages", "convert_messages"),
    (".response", "handle_response_model", "process_response", "process_response_async", "handle_reask_kwargs"),
    ("instructor", "generate_openai_schema", "generate_anthropic_schema", "generate_gemini_schema"),
    (".validators", "Validator"),
    modules=("function_calls", "multimodal", "response", "schema", "validators"),
)
