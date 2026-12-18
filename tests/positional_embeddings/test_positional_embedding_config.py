import pytest
from pydantic import ValidationError
from pydantic_core import PydanticSerializationError

from lm_builder.attention import AttentionConfig, CausalMultiHeadAttention
from lm_builder.ffn import FeedForward, FeedForwardConfig
from lm_builder.positional_embeddings import (
    PositionalEmbeddingConfig,
    RotaryPE,
    RotaryPEConfig,
)
from lm_builder.transformer import StageSpec


def test_rotary_config_resolves_type_and_options():
    raw = {"type": "RotaryPE", "base": 1_000_000.0}
    attention = AttentionConfig(
        type=CausalMultiHeadAttention, num_heads=2, qk_positional_embedding=raw
    )
    assert raw == {"type": "RotaryPE", "base": 1_000_000.0}
    assert attention.qk_positional_embedding == RotaryPEConfig(base=1_000_000.0)
    positional_embedding = attention.build(8, 8).qk_positional_embedding
    assert isinstance(positional_embedding, RotaryPE)
    assert positional_embedding.embedding_dim == 4
    assert positional_embedding.context_len == 8
    assert positional_embedding.base == 1_000_000.0


def test_build_returns_independent_positional_embeddings():
    config = RotaryPEConfig()

    first = config.build(embedding_dimension=4, context_length=8)
    second = config.build(embedding_dimension=4, context_length=8)

    assert first is not second


@pytest.mark.parametrize(
    "invalid",
    [
        "RotaryPE",
        {"base": 1_000_000.0},
        {"type": "UnknownPE"},
        {"type": "RotaryPE", "base": None},
        {"type": "RotaryPE", "scale": 2.0},
    ],
)
def test_resolved_attention_requires_a_complete_position_config(invalid):
    with pytest.raises(ValidationError, match="qk_positional_embedding"):
        AttentionConfig(
            type=CausalMultiHeadAttention,
            num_heads=2,
            qk_positional_embedding=invalid,
        )


def test_python_position_config_survives_pattern_resolution():
    class ScaledPositionConfig(PositionalEmbeddingConfig):
        scale: float

        def build(self, embedding_dimension, context_length):
            return RotaryPE(
                embedding_dimension, context_length, scaling_factor=self.scale
            )

    position = ScaledPositionConfig(scale=2.0)
    spec = StageSpec(
        num_layers=2,
        attention=[
            AttentionConfig(
                type=CausalMultiHeadAttention,
                num_heads=2,
                qk_positional_embedding=position,
            ),
            AttentionConfig(
                type=CausalMultiHeadAttention,
                num_heads=2,
                qk_positional_embedding=RotaryPEConfig(),
            ),
        ],
        ffn=FeedForwardConfig(type=FeedForward, intermediate_dimension=16),
    )
    layer, rotary = spec.resolve().blocks
    position.scale = 4.0
    assert layer.attention.build(8, 8).qk_positional_embedding.scaling_factor == 2.0
    assert rotary.attention.qk_positional_embedding == RotaryPEConfig()
    with pytest.raises(ValidationError, match="base"):
        ScaledPositionConfig(scale=2.0, base=5000)
    with pytest.raises(PydanticSerializationError, match="no declared YAML type"):
        spec.model_dump(warnings="error")
