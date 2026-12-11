from instructor.providers._compat import make_getattr

__getattr__ = make_getattr("gemini", ("utils", "handlers", "schema", "templating"))
