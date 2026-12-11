"""Historical exception imports. Prefer instructor.core."""

from instructor._deprecations import warn_deprecated

warn_deprecated(
    "Importing from 'instructor.exceptions' is deprecated and will be removed in a future version. "
    "Please import from 'instructor.core' instead. "
    "Use 'from instructor.core import InstructorRetryException'."
)

from .core.exceptions import *  # noqa: F403
from .core.exceptions import __all__ as _errors

__all__ = sorted(_errors)
