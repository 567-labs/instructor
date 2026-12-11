from instructor.v2.providers import TYPE_CHECKING, _exports

if TYPE_CHECKING:
    from .client import from_openai

__all__ = ["from_openai"]
__getattr__ = _exports(globals())
