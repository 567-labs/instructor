from instructor.providers._compat import make_getattr

__getattr__ = make_getattr("genai", ("client", "handlers", "multimodal", "templating"))
