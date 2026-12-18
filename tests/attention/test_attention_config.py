import pytest
from pydantic import ValidationError

from lm_builder.attention import (
    AttentionConfig,
    CausalMultiHeadAttention,
    GroupedQueryAttention,
    MultiHeadAttention,
)
from lm_builder.normalizers import NormalizerConfig
from lm_builder.positional_embeddings import RotaryPEConfig


def test_attention_config_resolves_complete_layer_settings():
    raw = {
        "type": "GroupedQueryAttention",
        "num_heads": 4,
        "kv_heads": 2,
        "head_dim": 6,
        "window_size": 4,
        "norm": {
            "type": "LayerNorm",
            "normalized_shape": 16,
            "eps": 1e-4,
            "bias": False,
        },
        "qk_norm": {"type": "RMSNorm", "normalized_shape": 6, "eps": 1e-6},
        "post_norm": {"type": "RMSNorm", "normalized_shape": 16, "eps": None},
        "qk_positional_embedding": {"type": "RotaryPE", "base": 1_000_000.0},
    }
    config = AttentionConfig.model_validate(raw)

    assert config.type is GroupedQueryAttention
    assert config.norm == NormalizerConfig(normalized_shape=16, eps=1e-4, bias=False)
    assert config.qk_norm == NormalizerConfig(
        type="RMSNorm", normalized_shape=6, eps=1e-6
    )
    assert config.post_norm == NormalizerConfig(
        type="RMSNorm", normalized_shape=16, eps=None
    )
    assert config.qk_positional_embedding == RotaryPEConfig(base=1_000_000.0)
    assert config.model_dump(exclude_unset=True) == raw
    module = config.build(16, 8)
    assert module.head_dim == module.qk_positional_embedding.embedding_dim == 6
    assert module.kv_heads == 2
    assert module.window_size == 4


@pytest.mark.parametrize("field", ["repeat", "pattern", "ratio", "unknown_option"])
def test_attention_config_rejects_non_component_options(field):
    with pytest.raises(ValidationError) as exc_info:
        AttentionConfig.model_validate(
            {"type": "CausalMultiHeadAttention", "num_heads": 4, field: 1}
        )
    (error,) = exc_info.value.errors()
    assert error["loc"] == (field,)
    assert error["type"] == "extra_forbidden"


def test_noncausal_attention_rejects_window_size():
    config = AttentionConfig(type=MultiHeadAttention, num_heads=4, window_size=4)
    with pytest.raises(
        ValueError, match="MultiHeadAttention does not support window_size"
    ):
        config.build(16, 8)


def test_kv_heads_is_allowed_on_attention_types_that_do_not_use_it():
    config = AttentionConfig(type=CausalMultiHeadAttention, num_heads=4, kv_heads=2)
    assert config.kv_heads == 2
    assert config.build(16, 8).kv_heads == 4


def test_noncausal_attention_cannot_opt_into_window_size():
    class NonCausalWindowAttention(MultiHeadAttention):
        supports_window_size = True

    config = AttentionConfig(type=NonCausalWindowAttention, num_heads=4, window_size=4)
    with pytest.raises(
        ValueError, match="NonCausalWindowAttention does not support window_size"
    ):
        config.build(16, 8)


def test_attention_type_does_not_resolve_from_torch_nn():
    with pytest.raises(ValueError, match="Unknown type 'Identity'"):
        AttentionConfig.model_validate({"type": "Identity", "num_heads": 4})


def test_more_heads_than_embedding_channels_requires_explicit_head_dim():
    with pytest.raises(ValueError, match="Inferred head_dim must be positive"):
        AttentionConfig(type=CausalMultiHeadAttention, num_heads=32).build(16, 8)

    config = AttentionConfig(type=CausalMultiHeadAttention, num_heads=32, head_dim=2)
    assert config.build(16, 8).head_dim == 2


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"num_heads": 0}, "num_heads"),
        ({"num_heads": 32}, "head_dim"),
        ({"head_dim": 0}, "head_dim"),
        ({"kv_heads": 0}, "kv_heads"),
        ({"kv_heads": 3}, "num_heads must be divisible"),
    ],
)
def test_python_configs_validate_inherited_head_constraints(options, message):
    class CustomGQA(GroupedQueryAttention):
        pass

    with pytest.raises(ValueError, match=message):
        AttentionConfig(type=CustomGQA, **{"num_heads": 4, **options}).build(16, 8)


def test_attention_validation_does_not_mutate_input_dict():
    raw_config = {"type": "CausalMultiHeadAttention", "num_heads": 4}
    AttentionConfig.model_validate(raw_config)
    assert raw_config == {"type": "CausalMultiHeadAttention", "num_heads": 4}
