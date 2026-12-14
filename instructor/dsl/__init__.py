from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from instructor.v2.dsl import *  # noqa: F403
else:
    from instructor.v2.dsl import __all__ as __all__
    from instructor.v2.dsl import __getattr__ as __getattr__
