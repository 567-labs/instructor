"""Keep the legacy utility names without importing every subsystem."""

from instructor import _public

__all__, __getattr__ = _public(
    globals(),
    ("instructor.v2.core.json", "extract_json_from_codeblock", "extract_json_from_stream"),
    ("instructor.v2.core.json", "extract_json_from_stream_async"),
    ("instructor.v2.core.messages", "dump_message", "extract_messages", "get_message_content"),
    ("instructor.v2.core.messages", "merge_consecutive_messages"),
    ("instructor.v2.core.response_model", "is_simple_type", "is_typed_dict", "prepare_response_model"),
    ("instructor.v2.core.usage", "update_total_usage"),
    ("instructor.v2.core.utils", "classproperty", "disable_pydantic_error_url", "is_async"),
)
__all__.sort()
