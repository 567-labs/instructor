from instructor.v2.providers import TYPE_CHECKING, _exports

if TYPE_CHECKING:
    from .client import from_xai

__all__ = ["from_xai"]
__getattr__ = _exports(globals())
