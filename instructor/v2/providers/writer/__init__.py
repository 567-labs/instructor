from instructor.v2.providers import TYPE_CHECKING, _exports

if TYPE_CHECKING:
    from .client import from_writer

__all__ = ["from_writer"]
__getattr__ = _exports(globals())
