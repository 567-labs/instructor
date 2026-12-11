from instructor.v2.providers import TYPE_CHECKING, _exports

if TYPE_CHECKING:
    from .client import from_bedrock

__all__ = ["from_bedrock"]
__getattr__ = _exports(globals())
