from instructor._deprecations import warn_deprecated


def __getattr__(name: str):
    """Lazy import to provide backward compatibility for hooks imports."""
    if name.startswith("__"):
        raise AttributeError(name)
    from .core import hooks as core_hooks

    value = getattr(core_hooks, name)
    warn_deprecated(f"Importing from 'instructor.hooks' is deprecated. Use instructor.core.hooks.{name}.")
    return value
