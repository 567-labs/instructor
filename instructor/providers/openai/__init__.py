"""Legacy OpenAI provider path backed by v2."""

from instructor.providers._compat import legacy_paths

__getattr__, _helpers = legacy_paths("openai", "handlers", "schema", "multimodal", "templating")
