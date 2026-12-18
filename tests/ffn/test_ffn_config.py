import pytest
import torch
from pydantic import ValidationError
from torch import nn

from lm_builder.ffn import (
    FFN_TYPES,
    ActivationConfig,
    ClassicFeedForward,
    FeedForward,
    FeedForwardConfig,
    MixtureOfExperts,
)
from lm_builder.normalizers import NormalizerConfig
from lm_builder.utils import load_yml


def test_one_config_builds_independent_ffns_at_different_widths(tmp_path):
    config_path = tmp_path / "model.yml"
    config_path.write_text(
        """
embedding_dimension: 16
ffn:
  type: FeedForward
  intermediate_dimension: 32
""",
        encoding="utf-8",
    )

    raw_config = load_yml(config_path)
    config = FeedForwardConfig.model_validate(raw_config["ffn"])
    narrow = config.build(raw_config["embedding_dimension"])
    wide = config.build(64)
    assert narrow.up_proj.weight.shape == (32, 16)
    assert wide.up_proj.weight.shape == (32, 64)
    assert "embedding_dimension" not in config.model_dump()
    assert config.type is FeedForward
    assert config.post_norm is None


def test_feed_forward_resolves_post_norm():
    config = FeedForwardConfig.model_validate(
        {
            "type": "FeedForward",
            "intermediate_dimension": 32,
            "post_norm": {"type": "RMSNorm", "normalized_shape": 8, "eps": 1e-5},
        }
    )
    assert config.post_norm == NormalizerConfig(
        type="RMSNorm", normalized_shape=8, eps=1e-5
    )


def test_feed_forward_requires_type():
    with pytest.raises(ValidationError) as exc_info:
        FeedForwardConfig.model_validate({"intermediate_dimension": 32})
    assert exc_info.value.errors()[0]["loc"] == ("type",)


@pytest.mark.parametrize(
    ("activation", "expected"),
    [
        ("Tanh", nn.Tanh()),
        ({"type": "SiLU", "inplace": True}, nn.SiLU(inplace=True)),
        ({"type": "LeakyReLU", "negative_slope": 0.2}, nn.LeakyReLU(0.2)),
        ({"type": "GELU", "approximate": "tanh"}, nn.GELU(approximate="tanh")),
        ({"approximate": "tanh"}, nn.GELU(approximate="tanh")),
        ("Softplus", nn.Softplus()),
        ("Identity", nn.Identity()),
        ("torch.nn.Identity", nn.Identity()),
        ({"type": "ELU", "alpha": 0.5}, nn.ELU(alpha=0.5)),
        ({"type": "torch.nn.Hardshrink", "lambd": 1.5}, nn.Hardshrink(lambd=1.5)),
    ],
)
def test_activation_options_reach_the_module(activation, expected):
    config = FeedForwardConfig.model_validate(
        {
            "type": "FeedForward",
            "intermediate_dimension": 16,
            "activation_fn": activation,
        }
    )
    module = config.build(8).activation_fn
    assert type(module) is type(expected)
    x = torch.tensor([-1.0, 0.0, 1.0])
    torch.testing.assert_close(module(x.clone()), expected(x))
    if isinstance(module, nn.SiLU):
        assert module.inplace


@pytest.mark.parametrize("name", ["GELU", "torch.nn.GELU", "SiLU", "ELU"])
def test_activation_options_are_passed_directly_to_pytorch(name):
    config = FeedForwardConfig(
        type=FeedForward,
        intermediate_dimension=16,
        activation_fn={"type": name, "unknown_option": True},
    )
    with pytest.raises(TypeError, match="unknown_option"):
        config.build(8)


def test_ffn_rechecks_activation_constraints_after_nested_edits():
    config = FeedForwardConfig(type=FeedForward, intermediate_dimension=16)
    config.activation_fn.type = "PReLU"
    config.activation_fn.num_parameters = 2
    with pytest.raises(ValueError, match="num_parameters"):
        config.build(8)


@pytest.mark.parametrize(
    "options",
    [
        {"activation_fn": "Linear"},
        {"activation_fn": "torch.nn.Linear"},
        {"activation_fn": "torch.nn.modules.activation.ELU"},
        {"activation_fn": "torch.nn.RMSNorm"},
        {"activation_fn": "GLU"},
        {"activation_fn": "torch.nn.MultiheadAttention"},
        {"activation_fn": "Softmax2d"},
        {"activation_fn": {"type": "torch.nn.PReLU", "num_parameters": 2}},
        {"activation_fn": {"type": "torch.nn.PReLU", "num_parameters": True}},
        {"norm": {"type": "SiLU"}},
    ],
)
def test_feed_forward_rejects_incompatible_options(options):
    with pytest.raises(ValidationError):
        FeedForwardConfig.model_validate(
            {"type": "FeedForward", "intermediate_dimension": 32, **options}
        )


def test_dense_ffns_reject_expert_settings_from_python_and_yaml():
    with pytest.raises(ValueError, match="require MixtureOfExperts"):
        FeedForwardConfig(
            type=FeedForward, intermediate_dimension=16, num_experts=4, top_k=2
        )
    with pytest.raises(ValueError, match="require MixtureOfExperts"):
        FeedForwardConfig.model_validate(
            {"type": "FeedForward", "intermediate_dimension": 16, "top_k": 2}
        )


def test_registered_moe_subclass_uses_the_same_expert_rules(monkeypatch):
    class CustomMoE(MixtureOfExperts):
        pass

    monkeypatch.setitem(FFN_TYPES, "CustomMoE", CustomMoE)
    raw = {
        "type": "CustomMoE",
        "intermediate_dimension": 16,
        "num_experts": 2,
        "top_k": 1,
    }
    config = FeedForwardConfig.model_validate(raw)
    assert isinstance(config.build(8), CustomMoE)
    assert config.model_dump()["type"] == "CustomMoE"
    with pytest.raises(ValueError, match="top_k"):
        FeedForwardConfig.model_validate({**raw, "top_k": 3})


@pytest.mark.parametrize("ffn", [ClassicFeedForward, FeedForward])
def test_dense_prelu_is_scalar_and_independent_across_layers(ffn):
    raw = {"type": ffn.__name__, "intermediate_dimension": 16}
    config = FeedForwardConfig.model_validate({**raw, "activation_fn": "PReLU"})
    first, second = config.build(8), config.build(8)
    assert first.activation_fn.weight is not second.activation_fn.weight
    for length in (3, 5):
        x = torch.randn(2, length, 8)
        assert first(x)[0].shape == x.shape

    with pytest.raises(ValueError, match="num_parameters"):
        FeedForwardConfig.model_validate(
            {**raw, "activation_fn": {"type": "PReLU", "num_parameters": 16}}
        )
    with pytest.raises(ValueError, match="num_parameters"):
        FeedForwardConfig(
            type=ffn,
            intermediate_dimension=16,
            activation_fn=ActivationConfig(type="PReLU", num_parameters=16),
        )


@pytest.mark.parametrize("activation", ["PReLU", "torch.nn.PReLU"])
def test_moe_rejects_prelu_during_resolution(activation):
    with pytest.raises(ValueError, match="stateless activation"):
        FeedForwardConfig.model_validate(
            {
                "type": "MixtureOfExperts",
                "intermediate_dimension": 16,
                "num_experts": 2,
                "top_k": 1,
                "activation_fn": activation,
            }
        )
