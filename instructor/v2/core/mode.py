import enum
import warnings

# Track if deprecation warnings have been shown
_functions_deprecation_shown = False
_reasoning_tools_deprecation_shown = False


class Mode(enum.Enum):
    """Wire protocols supported by Instructor, including historical aliases."""

    _value_: str
    _replacement: str | None

    def __new__(cls, wire: str, replacement: str | None = None) -> "Mode":
        member = object.__new__(cls)
        member._value_ = wire
        member._replacement = replacement
        return member

    FUNCTIONS = "function_call", "TOOLS"  # Deprecated
    PARALLEL_TOOLS = "parallel_tool_call"
    TOOLS = "tool_call"
    TOOLS_STRICT = "tools_strict", "TOOLS"
    SARVAM_TOOLS = "sarvam_tools", "TOOLS"
    SARVAM_JSON = "sarvam_json", "MD_JSON"
    MINIMAX_TOOLS = "minimax_tools", "TOOLS"
    MINIMAX_JSON = "minimax_json", "MD_JSON"
    JSON = "json_mode"
    JSON_O1 = "json_o1", "JSON_SCHEMA"
    MD_JSON = "markdown_json_mode"
    JSON_SCHEMA = "json_schema_mode"

    RESPONSES_TOOLS = "responses_tools"
    RESPONSES_TOOLS_WITH_INBUILT_TOOLS = "responses_tools_with_inbuilt_tools", "RESPONSES_TOOLS"

    XAI_JSON = "xai_json", "MD_JSON"
    XAI_TOOLS = "xai_tools", "TOOLS"

    ANTHROPIC_TOOLS = "anthropic_tools", "TOOLS"
    ANTHROPIC_REASONING_TOOLS = "anthropic_reasoning_tools", "TOOLS"
    ANTHROPIC_JSON = "anthropic_json", "JSON"
    ANTHROPIC_PARALLEL_TOOLS = "anthropic_parallel_tools", "PARALLEL_TOOLS"

    MISTRAL_TOOLS = "mistral_tools", "TOOLS"
    MISTRAL_STRUCTURED_OUTPUTS = "mistral_structured_outputs", "JSON_SCHEMA"

    VERTEXAI_TOOLS = "vertexai_tools", "TOOLS"
    VERTEXAI_JSON = "vertexai_json", "MD_JSON"
    VERTEXAI_PARALLEL_TOOLS = "vertexai_parallel_tools", "PARALLEL_TOOLS"
    GEMINI_JSON = "gemini_json", "MD_JSON"
    GEMINI_TOOLS = "gemini_tools", "TOOLS"
    GENAI_TOOLS = "genai_tools", "TOOLS"
    GENAI_JSON = "genai_json", "JSON"
    GENAI_STRUCTURED_OUTPUTS = "genai_structured_outputs", "JSON"

    COHERE_TOOLS = "cohere_tools", "TOOLS"
    COHERE_JSON_SCHEMA = "json_object", "JSON_SCHEMA"

    CEREBRAS_TOOLS = "cerebras_tools", "TOOLS"
    CEREBRAS_JSON = "cerebras_json", "MD_JSON"

    FIREWORKS_TOOLS = "fireworks_tools", "TOOLS"
    FIREWORKS_JSON = "fireworks_json", "MD_JSON"

    # Other providers
    WRITER_TOOLS = "writer_tools", "TOOLS"
    WRITER_JSON = "writer_json", "MD_JSON"
    BEDROCK_TOOLS = "bedrock_tools", "TOOLS"
    BEDROCK_JSON = "bedrock_json", "MD_JSON"
    PERPLEXITY_JSON = "perplexity_json", "MD_JSON"
    OPENROUTER_STRUCTURED_OUTPUTS = "openrouter_structured_outputs", "JSON_SCHEMA"

    # Typed decisions endpoints (not chat completions)
    DECISIONS = "decisions"

    AZURE_TOOLS = "azure_tools", "TOOLS"
    AZURE_JSON = "azure_json", "JSON"

    @classmethod
    def tool_modes(cls) -> set["Mode"]:
        return _TOOL_MODES.copy()

    @classmethod
    def json_modes(cls) -> set["Mode"]:
        return _JSON_MODES.copy()

    @classmethod
    def parallel_modes(cls) -> set["Mode"]:
        return _PARALLEL_MODES.copy()

    @classmethod
    def warn_mode_functions_deprecation(cls):
        """Warn about FUNCTIONS mode deprecation."""
        global _functions_deprecation_shown
        if not _functions_deprecation_shown:
            warnings.warn(
                "The FUNCTIONS mode is deprecated and will be removed in future versions",
                DeprecationWarning,
                stacklevel=2,
            )
            _functions_deprecation_shown = True

    @classmethod
    def warn_anthropic_reasoning_tools_deprecation(cls):
        """Warn about ANTHROPIC_REASONING_TOOLS mode deprecation."""
        global _reasoning_tools_deprecation_shown
        if not _reasoning_tools_deprecation_shown:
            warnings.warn(
                "Mode.ANTHROPIC_REASONING_TOOLS is deprecated. "
                "Use Mode.ANTHROPIC_TOOLS with thinking={'type': 'enabled', 'budget_tokens': ...} instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            _reasoning_tools_deprecation_shown = True

    @classmethod
    def warn_deprecated_mode(cls, mode: "Mode") -> None:
        """Warn about provider-specific mode deprecation."""
        if mode not in DEPRECATED_TO_CORE or mode in _deprecated_modes_warned:
            return
        _deprecated_modes_warned.add(mode)
        replacement = DEPRECATED_TO_CORE[mode]
        warnings.warn(
            f"Mode.{mode.name} is deprecated and will be removed in v3.0. "
            f"Use Mode.{replacement.name} instead. "
            "The provider is determined by the client (from_openai, from_anthropic, etc.), "
            "not by the mode.",
            DeprecationWarning,
            stacklevel=3,
        )


_deprecated_modes_warned: set[Mode] = set()

DEPRECATED_TO_CORE = {mode: Mode[mode._replacement] for mode in Mode if mode._replacement}


def reset_deprecated_mode_warnings() -> None:
    """Reset deprecation warning tracking."""
    _deprecated_modes_warned.clear()


# Two historical structured-output modes are classified as both JSON and tools.
def _aliases(*modes: Mode) -> set[Mode]:
    return {m for m in Mode if DEPRECATED_TO_CORE.get(m, m) in modes}


_PARALLEL_MODES = _aliases(Mode.PARALLEL_TOOLS)
RESPONSES_MODES = _aliases(Mode.RESPONSES_TOOLS)
_JSON_MODES = _aliases(Mode.JSON, Mode.MD_JSON, Mode.JSON_SCHEMA)
_TOOL_MODES = _aliases(Mode.TOOLS, Mode.RESPONSES_TOOLS, Mode.PARALLEL_TOOLS) | {
    Mode.MISTRAL_STRUCTURED_OUTPUTS,
    Mode.OPENROUTER_STRUCTURED_OUTPUTS,
}
