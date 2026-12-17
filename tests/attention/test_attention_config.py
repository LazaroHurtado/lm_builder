import pytest
from torch import nn

from lm_builder.attention import (
    AttentionConfig,
    CausalMultiHeadAttention,
    GroupedQueryAttention,
    MultiHeadAttention,
)
from lm_builder.normalizers import RMSNorm
from lm_builder.utils import load_yml
from lm_builder.positional_embeddings import (
    PositionalEmbeddingConfig,
    RotaryPE,
)


def build_attention_configs(num_layers=1, **overrides):
    config = {
        "num_heads": 4,
        "norm": {
            "type": "LayerNorm",
            "eps": 1e-5,
            "bias": False,
        },
        "pattern": [
            {
                "type": "GroupedQueryAttention",
                "kv_heads": 2,
                "window_size": 4,
            }
        ],
    }
    config.update(overrides)
    return AttentionConfig.build_configs(
        config,
        num_layers,
        context_length=8,
        embedding_dimension=16,
    )


def build_causal_attention_configs(num_layers=1, **overrides):
    config = {
        "num_heads": 4,
        "pattern": [{"type": "CausalMultiHeadAttention"}],
    }
    config.update(overrides)
    return AttentionConfig.build_configs(
        config,
        num_layers,
        context_length=8,
        embedding_dimension=16,
    )


def test_build_configs_resolves_shared_values_and_layer_overrides():
    configs = build_attention_configs(
        num_layers=3,
        ratio=[2, 1],
        pattern=[
            {
                "type": "GroupedQueryAttention",
                "num_heads": 2,
                "kv_heads": 2,
                "window_size": 4,
                "norm": {"eps": 1e-4},
            },
            {
                "type": "CausalMultiHeadAttention",
            },
        ],
    )

    grouped_query, _, causal = configs
    assert grouped_query.attention_type is GroupedQueryAttention
    assert grouped_query.context_length == 8
    assert grouped_query.embedding_dimension == 16
    assert grouped_query.num_heads == 2
    assert grouped_query.kv_heads == 2
    assert grouped_query.window_size == 4
    assert grouped_query.norm.normalizer_type is nn.LayerNorm
    assert grouped_query.norm.kwargs == {
        "eps": 1e-4,
        "bias": False,
    }

    assert causal.attention_type is CausalMultiHeadAttention
    assert causal.num_heads == 4
    assert causal.window_size is None
    assert causal.norm.kwargs == {
        "eps": 1e-5,
        "bias": False,
    }


def test_build_configs_expands_ratio_into_isolated_layer_configs():
    configs = build_attention_configs(
        num_layers=6,
        ratio=[2, 1],
        pattern=[
            {
                "type": "GroupedQueryAttention",
                "kv_heads": 2,
                "window_size": 4,
            },
            {"type": "CausalMultiHeadAttention"},
        ],
    )

    assert [config.attention_type for config in configs] == [
        GroupedQueryAttention,
        GroupedQueryAttention,
        CausalMultiHeadAttention,
        GroupedQueryAttention,
        GroupedQueryAttention,
        CausalMultiHeadAttention,
    ]
    assert [config.window_size for config in configs] == [
        4,
        4,
        None,
        4,
        4,
        None,
    ]
    assert len({id(config) for config in configs}) == 6
    assert len({id(config.norm) for config in configs}) == 6
    assert len({id(config.norm.kwargs) for config in configs}) == 6


def test_build_configs_merges_and_clones_qk_norm_config():
    configs = build_attention_configs(
        num_layers=2,
        qk_norm={
            "type": "RMSNorm",
            "eps": 1e-5,
        },
        pattern=[
            {
                "type": "GroupedQueryAttention",
                "kv_heads": 2,
                "qk_norm": {"eps": 1e-6},
            }
        ],
    )

    assert all(config.qk_norm.normalizer_type is RMSNorm for config in configs)
    assert all(config.qk_norm.kwargs == {"eps": 1e-6} for config in configs)
    assert len({id(config.qk_norm) for config in configs}) == 2
    assert len({id(config.qk_norm.kwargs) for config in configs}) == 2


def test_attention_layer_can_disable_shared_qk_norm():
    configs = build_attention_configs(
        num_layers=2,
        qk_norm={"type": "RMSNorm"},
        ratio=[1, 1],
        pattern=[
            {
                "type": "GroupedQueryAttention",
                "kv_heads": 2,
            },
            {
                "type": "CausalMultiHeadAttention",
                "qk_norm": None,
            },
        ],
    )

    assert configs[0].qk_norm.normalizer_type is RMSNorm
    assert configs[1].qk_norm is None


def test_build_configs_merges_clones_and_disables_post_norm():
    configs = build_attention_configs(
        num_layers=3,
        post_norm={"type": "RMSNorm", "eps": 1e-5},
        ratio=[2, 1],
        pattern=[
            {
                "type": "GroupedQueryAttention",
                "kv_heads": 2,
                "post_norm": {"eps": 1e-6},
            },
            {
                "type": "CausalMultiHeadAttention",
                "post_norm": None,
            },
        ],
    )

    assert configs[0].post_norm.normalizer_type is RMSNorm
    assert configs[0].post_norm.kwargs == {"eps": 1e-6}
    assert configs[0].post_norm is not configs[1].post_norm
    assert configs[0].post_norm.kwargs is not configs[1].post_norm.kwargs
    assert configs[2].post_norm is None


def test_qk_norm_is_disabled_by_default():
    configs = build_attention_configs(num_layers=2)

    assert all(config.qk_norm is None for config in configs)


def test_single_attention_layer_does_not_require_ratio():
    configs = build_attention_configs(num_layers=3)

    assert len(configs) == 3
    assert all(config.attention_type is GroupedQueryAttention for config in configs)


def test_attention_layer_requires_its_own_type():
    with pytest.raises(
        ValueError,
        match="attention_config.pattern.type is required",
    ):
        build_attention_configs(
            type="CausalMultiHeadAttention",
            pattern=[
                {
                    "kv_heads": 2,
                }
            ],
        )


def test_single_attention_layer_allows_ratio():
    configs = build_attention_configs(num_layers=4, ratio=[2])

    assert len(configs) == 4


def test_multiple_attention_layers_require_ratio():
    with pytest.raises(
        ValueError,
        match="ratio is required for multiple pattern entries",
    ):
        build_attention_configs(
            pattern=[
                {"type": "GroupedQueryAttention", "kv_heads": 2},
                {"type": "CausalMultiHeadAttention"},
            ]
        )


@pytest.mark.parametrize(
    "ratio",
    [
        "2:1",
        [1],
        [1, 0],
        [1, -1],
        [1, 1.5],
        [1, True],
    ],
)
def test_ratio_requires_one_positive_integer_per_layer(ratio):
    with pytest.raises(
        ValueError,
        match="ratio must contain one positive integer for each pattern entry",
    ):
        build_attention_configs(
            ratio=ratio,
            pattern=[
                {"type": "GroupedQueryAttention", "kv_heads": 2},
                {"type": "CausalMultiHeadAttention"},
            ],
        )


def test_ratio_sum_must_divide_num_layers():
    with pytest.raises(
        ValueError,
        match="num_layers must be divisible by the sum",
    ):
        build_attention_configs(
            num_layers=4,
            ratio=[2, 1],
            pattern=[
                {"type": "GroupedQueryAttention", "kv_heads": 2},
                {"type": "CausalMultiHeadAttention"},
            ],
        )


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("context_length", 8),
        ("embedding_dimension", 16),
    ],
)
def test_nested_dimensions_are_ignored(field, expected):
    configs = build_attention_configs(
        **{
            field: 2,
            "pattern": [
                {
                    "type": "GroupedQueryAttention",
                    "kv_heads": 2,
                    field: 4,
                }
            ],
        }
    )

    assert getattr(configs[0], field) == expected


def test_outer_attention_options_are_shared_defaults():
    configs = build_attention_configs(
        kv_heads=3,
        window_size=2,
        pattern=[{"type": "CausalMultiHeadAttention"}],
    )

    assert configs[0].kv_heads == 3
    assert configs[0].window_size == 2


def test_unknown_attention_options_are_ignored():
    configs = build_attention_configs(
        unknown_shared_option=True,
        pattern=[
            {
                "type": "GroupedQueryAttention",
                "kv_heads": 2,
                "unknown_layer_option": True,
            }
        ],
    )

    assert not hasattr(configs[0], "unknown_shared_option")
    assert not hasattr(configs[0], "unknown_layer_option")


def test_noncausal_attention_rejects_window_size():
    config = build_attention_configs(
        pattern=[
            {
                "type": "MultiHeadAttention",
                "window_size": 4,
            }
        ]
    )[0]

    with pytest.raises(
        ValueError,
        match="MultiHeadAttention does not support window_size",
    ):
        config.attention_type(config)


def test_kv_heads_is_allowed_on_attention_types_that_do_not_use_it():
    configs = build_attention_configs(
        pattern=[
            {
                "type": "CausalMultiHeadAttention",
                "kv_heads": 2,
            }
        ]
    )

    assert configs[0].kv_heads == 2


def test_noncausal_attention_cannot_opt_into_window_size():
    class NonCausalWindowAttention(MultiHeadAttention):
        supports_window_size = True

    config = AttentionConfig(
        context_length=8,
        embedding_dimension=16,
        num_heads=4,
        attention_type=NonCausalWindowAttention,
        window_size=4,
    )

    with pytest.raises(
        ValueError,
        match="NonCausalWindowAttention does not support window_size",
    ):
        config.attention_type(config)


def test_attention_type_retains_torch_nn_fallback():
    configs = build_attention_configs(
        pattern=[
            {
                "type": "Identity",
            }
        ]
    )

    assert configs[0].attention_type is nn.Identity


def test_qk_positional_embedding_config_is_inherited_and_cloned_per_layer():
    layers = build_causal_attention_configs(
        num_layers=2,
        qk_positional_embedding={
            "type": "RotaryPE",
            "base": 1_000_000.0,
        },
    )

    assert all(
        isinstance(layer.qk_positional_embedding, PositionalEmbeddingConfig)
        for layer in layers
    )
    assert all(
        layer.qk_positional_embedding.positional_embedding_type is RotaryPE
        for layer in layers
    )
    assert all(
        layer.qk_positional_embedding.kwargs == {"base": 1_000_000.0}
        for layer in layers
    )
    assert len({id(layer.qk_positional_embedding) for layer in layers}) == 2
    assert len({id(layer.qk_positional_embedding.kwargs) for layer in layers}) == 2


def test_attention_layer_can_override_and_disable_shared_qk_positional_embedding():
    layers = build_causal_attention_configs(
        num_layers=4,
        qk_positional_embedding={"type": "RotaryPE", "base": 10_000.0},
        ratio=[2, 1, 1],
        pattern=[
            {"type": "CausalMultiHeadAttention", "window_size": 4},
            {
                "type": "CausalMultiHeadAttention",
                "qk_positional_embedding": {"base": 1_000_000.0},
            },
            {
                "type": "CausalMultiHeadAttention",
                "qk_positional_embedding": None,
            },
        ],
    )

    assert layers[0].qk_positional_embedding.kwargs == {"base": 10_000.0}
    assert layers[1].qk_positional_embedding.kwargs == {"base": 10_000.0}
    assert layers[2].qk_positional_embedding.positional_embedding_type is RotaryPE
    assert layers[2].qk_positional_embedding.kwargs == {"base": 1_000_000.0}
    assert layers[3].qk_positional_embedding is None


def test_attention_layer_type_override_replaces_shared_nested_kwargs():
    configs = build_attention_configs(
        num_layers=2,
        norm={"type": "LayerNorm", "bias": False, "eps": 1e-5},
        ratio=[1, 1],
        pattern=[
            {"type": "CausalMultiHeadAttention"},
            {"type": "CausalMultiHeadAttention", "norm": {"type": "RMSNorm"}},
        ],
    )

    assert configs[0].norm.normalizer_type is nn.LayerNorm
    assert configs[0].norm.kwargs == {"bias": False, "eps": 1e-5}
    assert configs[1].norm.normalizer_type is RMSNorm
    assert configs[1].norm.kwargs == {}


def test_qk_positional_embedding_allows_mixed_head_dimensions():
    layers = build_causal_attention_configs(
        num_layers=2,
        qk_positional_embedding={"type": "RotaryPE"},
        ratio=[1, 1],
        pattern=[
            {"type": "CausalMultiHeadAttention", "head_dim": 4},
            {"type": "CausalMultiHeadAttention", "head_dim": 6},
        ],
    )

    assert [layer.head_dim for layer in layers] == [4, 6]
    assert all(
        layer.qk_positional_embedding.positional_embedding_type is RotaryPE
        for layer in layers
    )


def test_build_configs_returns_resolved_attention_configs(tmp_path):
    config_path = tmp_path / "model.yml"
    config_path.write_text(
        """
context_length: 8
embedding_dimension: 16
attention_config:
  num_heads: 4
  ratio: [2, 1]
  pattern:
    - type: GroupedQueryAttention
      kv_heads: 2
    - type: CausalMultiHeadAttention
num_layers: 3
""",
        encoding="utf-8",
    )

    raw_config = load_yml(config_path)
    layers = AttentionConfig.build_configs(
        raw_config["attention_config"],
        raw_config["num_layers"],
        raw_config["context_length"],
        raw_config["embedding_dimension"],
    )

    assert all(layer.qk_positional_embedding is None for layer in layers)
    assert [layer.attention_type for layer in layers] == [
        GroupedQueryAttention,
        GroupedQueryAttention,
        CausalMultiHeadAttention,
    ]


def test_build_configs_clones_explicit_head_dimension_per_layer(tmp_path):
    config_path = tmp_path / "model.yml"
    config_path.write_text(
        """
context_length: 8
embedding_dimension: 16
attention_config:
  num_heads: 4
  pattern:
    - type: GroupedQueryAttention
      kv_heads: 2
      head_dim: 6
num_layers: 2
""",
        encoding="utf-8",
    )

    raw_config = load_yml(config_path)
    layers = AttentionConfig.build_configs(
        raw_config["attention_config"],
        raw_config["num_layers"],
        raw_config["context_length"],
        raw_config["embedding_dimension"],
    )

    assert [layer.head_dim for layer in layers] == [6, 6]
    assert layers[0] is not layers[1]


def test_attention_build_config_does_not_mutate_input_dict():
    raw_config = {
        "type": "CausalMultiHeadAttention",
        "context_length": 8,
        "embedding_dimension": 16,
        "num_heads": 4,
    }

    AttentionConfig.build_config(raw_config)

    assert raw_config == {
        "type": "CausalMultiHeadAttention",
        "context_length": 8,
        "embedding_dimension": 16,
        "num_heads": 4,
    }
