import warnings


def __getattr__(name: str):
    """Lazy import to provide backward compatibility for hooks imports."""
    if name.startswith("__"):
        raise AttributeError(name)
    warnings.warn(
        f"Importing from 'instructor.hooks' is deprecated. Use instructor.core.hooks.{name}.",
        DeprecationWarning,
        stacklevel=2,
    )

    from .core import hooks as core_hooks

    return getattr(core_hooks, name)
