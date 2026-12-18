import pytest
import torch
from torch.nn import functional as F

from lm_builder.attention import (
    AttentionConfig,
    CausalMultiHeadAttention,
    GroupedQueryAttention,
    MultiHeadAttention,
)


@pytest.mark.parametrize(
    "attention_type,kv_heads",
    [
        (CausalMultiHeadAttention, 2),
        (GroupedQueryAttention, 1),
        (GroupedQueryAttention, 2),
    ],
)
def test_causal_attention_builds_windowed_mask(attention_type, kv_heads):
    attention = AttentionConfig(
        type=attention_type, num_heads=4, kv_heads=kv_heads, window_size=3
    ).build(embedding_dimension=8, context_length=5)

    attention_mask = attention._build_base_attention_mask(
        query_length=5,
        key_length=5,
        device=attention.qkv_proj.weight.device,
    )

    expected_mask = torch.tensor(
        [
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 1, 1],
        ],
        dtype=torch.bool,
    )[None, None, :, :]
    assert torch.equal(attention_mask, expected_mask)


def test_causal_attention_without_window_builds_full_triangle():
    attention = AttentionConfig(
        type=GroupedQueryAttention, num_heads=4, kv_heads=2
    ).build(embedding_dimension=8, context_length=4)

    attention_mask = attention._build_base_attention_mask(
        query_length=4,
        key_length=4,
        device=attention.qkv_proj.weight.device,
    )

    expected_mask = torch.ones(4, 4, dtype=torch.bool).tril()[None, None, :, :]
    assert torch.equal(attention_mask, expected_mask)


def test_windowed_attention_uses_only_the_current_window():
    attention = AttentionConfig(
        type=CausalMultiHeadAttention, num_heads=1, window_size=2
    ).build(embedding_dimension=1, context_length=4)
    query = torch.zeros(1, 1, 4, 1)
    key = torch.zeros(1, 1, 4, 1)
    value = torch.tensor([[[[1.0], [2.0], [4.0], [8.0]]]])
    attention_mask = attention._build_base_attention_mask(
        query_length=4,
        key_length=4,
        device=attention.qkv_proj.weight.device,
    )

    output = F.scaled_dot_product_attention(  # pylint: disable=not-callable
        query,
        key,
        value,
        attn_mask=attention_mask,
    )

    expected_output = torch.tensor([[[[1.0], [1.5], [3.0], [6.0]]]])
    assert torch.allclose(output, expected_output)


@pytest.mark.parametrize("window_size", [0, -1, 1.5, True, "3"])
def test_attention_config_rejects_invalid_window_size(window_size):
    with pytest.raises(ValueError, match="window_size"):
        AttentionConfig(
            num_heads=2,
            type=CausalMultiHeadAttention,
            window_size=window_size,
        )


def test_attention_does_not_register_context_sized_mask():
    attention = AttentionConfig(type=CausalMultiHeadAttention, num_heads=2).build(
        embedding_dimension=8, context_length=32_768
    )

    assert "attention_mask" not in dict(attention.named_buffers())


def test_noncausal_attention_cannot_enable_window_support_directly():
    class NonCausalWindowAttention(MultiHeadAttention):
        supports_window_size = True

    with pytest.raises(
        ValueError,
        match="NonCausalWindowAttention does not support window_size",
    ):
        AttentionConfig(
            type=NonCausalWindowAttention, num_heads=2, window_size=2
        ).build(embedding_dimension=8, context_length=4)
