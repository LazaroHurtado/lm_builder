from types import SimpleNamespace

import pytest
import torch

from lm_builder.attention import CausalMultiHeadAttention, GroupedQueryAttention
from lm_builder.ffn import FeedForward, MixtureOfExperts
from lm_builder.injections import LerpInjection
from lm_builder.positional_embeddings import RotaryPE
from lm_builder.residuals import AdditiveResidual
from lm_builder.transformer import Transformer, TransformerConfig
from lm_builder.transformer.stage import resolve_num_loops

ATTENTION = {"num_heads": 2, "pattern": [{"type": "CausalMultiHeadAttention"}]}
FFN = {"type": "FeedForward", "intermediate_dimension": 16}


def build_stage(**overrides):
    return {
        "num_layers": 1,
        "attention_config": ATTENTION,
        "ffn_config": FFN,
        **overrides,
    }


def build_config(stages, **overrides):
    return TransformerConfig.build_config(
        {
            "context_length": 4,
            "embedding_dimension": 8,
            "vocab_size": 10,
            "stages": stages,
            **overrides,
        }
    )


def build_looped_model(attention_config=None):
    attention_config = attention_config or ATTENTION
    return Transformer(
        build_config(
            [
                build_stage(attention_config=attention_config),
                build_stage(
                    num_layers=2,
                    num_loops=3,
                    injection={"type": "LerpInjection", "init": 0.25},
                    norm_between_loops=True,
                    attention_config=attention_config,
                ),
                build_stage(attention_config=attention_config),
            ]
        )
    )


def test_stages_resolve_yaml_anchors_into_per_layer_configs(tmp_path):
    config_path = tmp_path / "looped.yml"
    config_path.write_text(
        """
context_length: 8
embedding_dimension: 8
vocab_size: 10
stages:
  - num_layers: 1
    attention_config: &attention
      num_heads: 2
      qk_positional_embedding: {type: RotaryPE}
      pattern:
        - type: CausalMultiHeadAttention
    ffn_config: &ffn
      type: FeedForward
      intermediate_dimension: 16
  - num_layers: 2
    num_loops: 3
    injection: {type: LerpInjection, init: 0.25}
    norm_between_loops: true
    attention_config:
      <<: *attention
      ratio: [1, 1]
      pattern:
        - {type: GroupedQueryAttention, kv_heads: 1, window_size: 4}
        - {type: CausalMultiHeadAttention}
    ffn_config:
      <<: *ffn
      type: MixtureOfExperts
      num_experts: 2
      top_k: 1
  - num_layers: 1
    attention_config: *attention
    ffn_config: *ffn
""",
        encoding="utf-8",
    )

    config = TransformerConfig.from_yml(config_path)
    prelude, core, coda = config.stages

    assert [stage.num_loops for stage in config.stages] == [1, 3, 1]
    assert core.norm_between_loops and not prelude.norm_between_loops
    assert core.injection.injection_type is LerpInjection
    assert core.injection.kwargs == {"init": 0.25}
    assert prelude.injection is None and coda.injection is None
    assert [layer.attention_type for layer in config.attention_config] == [
        CausalMultiHeadAttention,
        GroupedQueryAttention,
        CausalMultiHeadAttention,
        CausalMultiHeadAttention,
    ]
    assert [layer.window_size for layer in config.attention_config] == [
        None,
        4,
        None,
        None,
    ]
    assert all(
        layer.qk_positional_embedding.positional_embedding_type is RotaryPE
        for layer in config.attention_config
    )
    assert [layer.ffn_type for layer in config.ffn_config] == [
        FeedForward,
        MixtureOfExperts,
        MixtureOfExperts,
        FeedForward,
    ]
    assert core.ffn_config.intermediate_dimension == 16

    state_dict = Transformer(config).state_dict()
    assert "injections.1.logit" in state_dict
    assert {key.split(".")[1] for key in state_dict if key.startswith("blocks.")} == {
        "0",
        "1",
        "2",
        "3",
    }


@pytest.mark.parametrize(
    ("stages", "overrides", "error", "match", "note"),
    [
        (None, {}, ValueError, "stages must be a non-empty list", None),
        ([], {}, ValueError, "stages must be a non-empty list", None),
        ([build_stage()], {"num_layers": 1}, TypeError, "num_layers", None),
        ([build_stage(num_loop=2)], {}, TypeError, "num_loop", "In stages[0]."),
        (
            [build_stage(), build_stage(num_loops=0)],
            {},
            ValueError,
            "num_loops must be a positive integer",
            "In stages[1].",
        ),
        (
            [
                build_stage(
                    num_layers=3,
                    attention_config={
                        "num_heads": 2,
                        "ratio": [1, 1],
                        "pattern": [
                            {"type": "CausalMultiHeadAttention"},
                            {"type": "CausalMultiHeadAttention"},
                        ],
                    },
                )
            ],
            {},
            ValueError,
            "num_layers must be divisible",
            "In stages[0].",
        ),
    ],
)
def test_stages_reject_invalid_configs(stages, overrides, error, match, note):
    with pytest.raises(error, match=match) as exc_info:
        build_config(stages, **overrides)

    assert getattr(exc_info.value, "__notes__", []) == ([note] if note else [])


def test_looped_stage_matches_manual_unroll():
    torch.manual_seed(0)
    model = build_looped_model().eval()
    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])

    def run_blocks(x, *block_indices):
        residual = AdditiveResidual(x, model.config.residual)
        for index in block_indices:
            model.blocks[index](residual)
        return residual.state

    def unroll(num_loops):
        x = run_blocks(model.wte(input_ids), 0)
        stage_input = x
        for loop in range(num_loops):
            if loop > 0:
                x = model.norm(x)
            x = run_blocks(0.25 * stage_input + 0.75 * x, 1, 2)
        return model.lm_head(model.norm(run_blocks(x, 3)))

    with torch.no_grad():
        logits, _, _ = model(input_ids)
        single_pass_logits, _, _ = model(input_ids, num_loops=1)
        torch.testing.assert_close(logits, unroll(num_loops=3))
        torch.testing.assert_close(single_pass_logits, unroll(num_loops=1))


def test_looped_stages_compile_as_one_full_graph():
    torch.manual_seed(0)
    model = build_looped_model(
        attention_config={**ATTENTION, "qk_positional_embedding": {"type": "RotaryPE"}}
    )
    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    targets = torch.tensor([[2, 3, 4, 5], [6, 7, 8, 9]])

    expected_logits, expected_loss, _ = model(input_ids, targets)
    expected_loss.backward()
    expected_gradients = {
        name: parameter.grad.clone() for name, parameter in model.named_parameters()
    }
    model.zero_grad(set_to_none=True)

    torch.compiler.reset()
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    logits, loss, _ = compiled(input_ids, targets)
    loss.backward()

    torch.testing.assert_close(logits, expected_logits)
    torch.testing.assert_close(loss, expected_loss)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter.grad, expected_gradients[name])


def test_num_loops_override_replaces_the_looped_stage_count():
    stages = [SimpleNamespace(num_loops=count) for count in (1, 3, 1)]

    assert resolve_num_loops(stages) == [1, 3, 1]
    assert resolve_num_loops(stages, 5) == [1, 5, 1]


@pytest.mark.parametrize(
    ("loops", "num_loops", "match"),
    [
        ((2, 3), 4, "exactly one looped stage"),
        ((1,), 4, "exactly one looped stage"),
        ((1, 3), 0, "positive integer"),
    ],
)
def test_num_loops_override_rejects_ambiguous_or_invalid_values(
    loops, num_loops, match
):
    stages = [SimpleNamespace(num_loops=count) for count in loops]

    with pytest.raises(ValueError, match=match):
        resolve_num_loops(stages, num_loops)
