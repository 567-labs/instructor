import warnings


def __getattr__(name: str):
    """Lazy import to provide backward compatibility for hooks imports."""
    warnings.warn(
        f"Importing from 'instructor.hooks' is deprecated. "
        f"Please update your imports to use 'instructor.core.hooks.{name}' instead:\n"
        "  from instructor.core.hooks import Hooks, HookName",
        DeprecationWarning,
        stacklevel=2,
    )

    from .core import hooks as core_hooks

    return getattr(core_hooks, name)
