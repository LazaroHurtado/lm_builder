import pytest

from lm_builder.injections import LerpInjection


@pytest.mark.parametrize("init", [0.0, 1.0, -0.5, 1.5])
def test_lerp_injection_rejects_init_outside_unit_interval(init):
    with pytest.raises(ValueError, match="between 0 and 1"):
        LerpInjection(8, init=init)
