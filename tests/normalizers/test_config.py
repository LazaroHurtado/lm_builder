import pytest
from pydantic import ValidationError
from torch import nn

from lm_builder.normalizers import NormalizerConfig


@pytest.mark.parametrize("name", ["RMSNorm", "torch.nn.RMSNorm"])
def test_rms_norm_uses_native_pytorch_defaults(name):
    config = NormalizerConfig(type=name, normalized_shape=8)
    module = config.build()
    assert type(module) is nn.RMSNorm
    assert module.eps is None
    assert config.model_dump() == {"type": name, "normalized_shape": 8}


def test_normalizer_config_builds_torch_normalizer():
    config = NormalizerConfig.model_validate(
        {
            "type": "LayerNorm",
            "normalized_shape": 8,
            "eps": 1e-4,
            "elementwise_affine": False,
            "bias": False,
        }
    )

    normalizer = config.build()

    assert isinstance(normalizer, nn.LayerNorm)
    assert normalizer.eps == 1e-4
    assert not normalizer.elementwise_affine


def test_normalizer_config_defaults_to_layer_norm():
    config = NormalizerConfig(normalized_shape=8, bias=False)
    normalizer = config.build()
    assert isinstance(normalizer, nn.LayerNorm)
    assert normalizer.bias is None


@pytest.mark.parametrize("name", ["RMSNorm", "torch.nn.RMSNorm"])
def test_rms_norm_accepts_native_options_and_preserves_the_selector(name):
    options = {
        "type": name,
        "normalized_shape": [4, 8],
        "eps": None,
        "elementwise_affine": False,
    }
    config = NormalizerConfig.model_validate(options)
    module = config.build()

    assert type(module) is nn.RMSNorm
    assert module.normalized_shape == (4, 8)
    assert module.eps is None
    assert module.weight is None
    assert config.model_dump(exclude_unset=True) == options


def test_discovered_normalizer_accepts_its_own_constructor_contract():
    config = NormalizerConfig.model_validate(
        {"type": "GroupNorm", "num_groups": 2, "num_channels": 6, "affine": False}
    )
    module = config.build()
    assert isinstance(module, nn.GroupNorm)
    assert (module.num_groups, module.num_channels) == (2, 6)
    assert module.weight is None


@pytest.mark.parametrize("implementation", [nn.BatchNorm1d, nn.InstanceNorm1d])
def test_channel_norms_take_num_features_from_the_user(implementation):
    config = NormalizerConfig.model_validate(
        {"type": implementation.__name__, "num_features": 6}
    )
    module = config.build()
    assert isinstance(module, implementation)
    assert module.num_features == 6


@pytest.mark.parametrize(
    "name", ["LayerNorm", "torch.nn.LayerNorm", "RMSNorm", "torch.nn.RMSNorm"]
)
def test_explicit_normalizers_require_user_supplied_shape(name):
    config = NormalizerConfig(type=name)
    with pytest.raises(TypeError, match="normalized_shape"):
        config.build()


@pytest.mark.parametrize("name", ["RMSNorm", "LayerNorm"])
def test_unrecognized_constructor_arguments_are_forwarded_to_pytorch(name):
    config = NormalizerConfig(type=name, normalized_shape=8, unknown_option=True)
    with pytest.raises(TypeError, match="unknown_option"):
        config.build()


@pytest.mark.parametrize(
    "invalid",
    [
        "RMSNorm",
        {"type": "Linear"},
        {"type": "torch.nn.SiLU"},
        {"type": "torch.nn.Linear"},
        {"type": "torch.nn.modules.normalization.RMSNorm"},
    ],
)
def test_normalizer_names_are_checked_before_build(invalid):
    with pytest.raises(ValidationError):
        NormalizerConfig.model_validate(invalid)
