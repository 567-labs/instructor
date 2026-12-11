import pytest

from instructor import Mode
from instructor.models import _OPENAI_MODEL

models = [_OPENAI_MODEL]
model_modes = pytest.mark.parametrize("model,mode", [(model, Mode.TOOLS) for model in models])
