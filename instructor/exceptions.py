"""Historical exception imports. Prefer instructor.core."""

import warnings

warnings.warn(
    "Importing from 'instructor.exceptions' is deprecated and will be removed in a future version. "
    "Please import from 'instructor.core' instead. "
    "For example: 'from instructor.core import InstructorRetryException'",
    DeprecationWarning,
    stacklevel=2,
)

from .core.exceptions import *  # noqa: F403
from .core.exceptions import __all__ as _errors

__all__ = sorted(_errors)
