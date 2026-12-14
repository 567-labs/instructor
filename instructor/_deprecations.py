"""Report deprecated calls at the application site, even through SDK wrappers."""

from warnings import warn


def warn_deprecated(message: str) -> None:
    from inspect import currentframe

    # Class declarations may arrive via ABCMeta and Pydantic's metaclass.
    level = 1
    frame = currentframe()
    while frame and frame.f_globals.get("__name__", "").partition(".")[0] in ("instructor", "abc", "pydantic"):
        level += 1
        frame = frame.f_back
    del frame
    warn(message, DeprecationWarning, stacklevel=level)
