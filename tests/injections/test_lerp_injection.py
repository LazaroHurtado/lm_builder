import pytest
from pydantic import TypeAdapter, ValidationError

from lm_builder.injections import InjectionConfig, LerpInjection, LerpInjectionConfig


@pytest.mark.parametrize("init", [0.0, 1.0, -0.5, 1.5])
def test_lerp_injection_rejects_init_outside_unit_interval(init):
    with pytest.raises(ValueError, match="between 0 and 1"):
        LerpInjection(8, init=init)
    with pytest.raises(ValidationError, match="init"):
        LerpInjectionConfig(init=init)


@pytest.mark.parametrize(
    "invalid",
    [
        {"init": 0.5},
        {"type": "UnknownInjection", "init": 0.5},
        {"type": "LerpInjection"},
        {"type": "LerpInjection", "init": 0.5, "bias": False},
    ],
)
def test_injection_requires_a_known_type_and_its_options(invalid):
    with pytest.raises(ValidationError):
        TypeAdapter(InjectionConfig).validate_python(invalid)
