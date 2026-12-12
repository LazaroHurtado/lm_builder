import pytest
import torch
from torch.nn import functional as F

from lm_builder.attention import AttentionLayerConfig, GroupedQueryAttention


@pytest.mark.parametrize("kv_heads", [1, 2])
def test_grouped_query_attention_shares_key_value_heads(kv_heads):
    torch.manual_seed(0)
    attention = GroupedQueryAttention(
        AttentionLayerConfig(
            context_length=4,
            embedding_dimension=8,
            num_heads=4,
            attention_type=GroupedQueryAttention,
            kv_heads=kv_heads,
        )
    )
    inputs = torch.randn(2, 4, 8)
    query, key, value = attention.get_qkv(inputs)

    query_heads, key_heads, value_heads = attention.get_heads(query, key, value)

    original_key_heads = key.view(2, 4, kv_heads, 2).transpose(1, 2)
    original_value_heads = value.view(2, 4, kv_heads, 2).transpose(1, 2)
    assert query_heads.shape == (2, 4, 4, 2)
    assert torch.equal(key_heads, original_key_heads)
    assert torch.equal(value_heads, original_value_heads)

    output = attention(inputs)

    expected_attn = F.scaled_dot_product_attention(
        query_heads,
        original_key_heads.repeat_interleave(4 // kv_heads, dim=1),
        original_value_heads.repeat_interleave(4 // kv_heads, dim=1),
        is_causal=True,
    )
    expected = attention.out_proj(
        expected_attn.transpose(1, 2).contiguous().view(2, 4, 8)
    )
    assert output.shape == inputs.shape
    torch.testing.assert_close(output, expected)


def test_grouped_query_attention_uses_explicit_head_dimension():
    attention = GroupedQueryAttention(
        AttentionLayerConfig(
            context_length=4,
            embedding_dimension=8,
            num_heads=4,
            head_dim=3,
            attention_type=GroupedQueryAttention,
            kv_heads=2,
        )
    )
    inputs = torch.randn(2, 4, 8)
    query, key, value = attention.get_qkv(inputs)

    query_heads, key_heads, value_heads = attention.get_heads(query, key, value)
    output = attention(inputs)
    output.square().mean().backward()

    assert query_heads.shape == (2, 4, 4, 3)
    assert key_heads.shape == (2, 2, 4, 3)
    assert value_heads.shape == (2, 2, 4, 3)
    assert output.shape == (2, 4, 8)
    assert torch.isfinite(attention.qkv_proj.weight.grad).all()
