from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from instructor.v2.validation import *  # noqa: F403
else:
    from instructor.v2.validation import __all__ as __all__
    from instructor.v2.validation import __getattr__ as __getattr__
