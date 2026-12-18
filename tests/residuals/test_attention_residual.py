import pytest
import torch
from torch.nn import functional as F

from lm_builder.residuals import AttentionResidual, ResidualConfig
from lm_builder.transformer import Transformer, TransformerSpec

ATTENTION = {"type": "CausalMultiHeadAttention", "num_heads": 2}
FFN = {"type": "FeedForward", "intermediate_dimension": 16}
ATTENTION_RESIDUAL = {"type": "AttentionResidual", "group_size": 3}


def paper_block_attn_res(blocks, partial_block, query):
    # Figure 2 of https://arxiv.org/abs/2603.15031
    values = torch.stack(blocks + [partial_block])
    keys = F.rms_norm(values, (values.size(-1),), eps=1e-6)
    logits = torch.einsum("d, n b t d -> n b t", query, keys)
    return torch.einsum("n b t, n b t d -> b t d", logits.softmax(0), values)


def build_config(residual=None, attention=None, **core_overrides):
    stage = {
        "num_layers": 1,
        "attention": attention or ATTENTION,
        "ffn": FFN,
    }
    return TransformerSpec.model_validate(
        {
            "context_length": 4,
            "embedding_dimension": 8,
            "vocab_size": 10,
            "residual": residual or ATTENTION_RESIDUAL,
            "stages": [
                stage,
                {**stage, "num_layers": 2, "num_loops": 3, **core_overrides},
                stage,
            ],
        }
    ).resolve()


def build_model(**config_overrides):
    torch.manual_seed(0)
    model = Transformer(build_config(**config_overrides))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("residual_query"):
                parameter.normal_()
    return model


def test_read_matches_paper_pseudocode():
    torch.manual_seed(0)
    embedding, first, second, third = torch.randn(4, 2, 3, 8)
    query = torch.randn(8)

    residual = ResidualConfig(type=AttentionResidual, group_size=2).build(embedding)
    for out in (first, second, third):
        residual.add(out)

    torch.testing.assert_close(
        residual.read(query),
        paper_block_attn_res([embedding, first + second], third, query),
    )


@pytest.mark.parametrize("scale_scores", [False, True])
@pytest.mark.parametrize("normalize_values", [False, True])
@pytest.mark.parametrize("close_group", [False, True])
def test_read_options_match_numeric_reference(
    scale_scores, normalize_values, close_group
):
    embedding = torch.tensor([[[1.0, 2.0, -3.0, 4.0]]])
    first = torch.tensor([[[5.0, -2.0, 1.0, 3.0]]])
    second = torch.tensor([[[-1.0, 4.0, 2.0, -2.0]]])
    third = torch.tensor([[[2.0, -1.0, 3.0, 1.0]]])
    query = torch.tensor([0.3, -0.7, 0.2, 0.5])
    config = ResidualConfig(
        type=AttentionResidual,
        group_size=2,
        scale_scores=scale_scores,
        normalize_values=normalize_values,
    )
    residual = config.build(embedding)
    for out in (first, second, third):
        residual.add(out)
    if close_group:
        residual.close_group()

    sources = torch.stack([embedding, first + second, third])
    keys = sources / (sources.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
    scores = (keys * query).sum(dim=-1)
    if scale_scores:
        scores = scores / 2
    values = keys if normalize_values else sources
    expected = (scores.softmax(dim=0).unsqueeze(-1) * values).sum(dim=0)

    torch.testing.assert_close(residual.read(query), expected)


def test_groups_close_at_group_size_and_at_pass_end():
    embedding, *outs = torch.randn(6, 1, 1, 4)
    residual = ResidualConfig(type=AttentionResidual, group_size=2).build(embedding)

    for out in outs[:3]:
        residual.add(out)
    residual.close_group()
    for out in outs[3:]:
        residual.add(out)

    assert residual.group is None
    torch.testing.assert_close(
        torch.stack(residual.values),
        torch.stack([embedding, outs[0] + outs[1], outs[2], outs[3] + outs[4]]),
    )


def test_attention_residual_model_matches_manual_unroll():
    model = build_model().eval()
    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])

    def unroll(num_loops):
        residual = AttentionResidual(model.wte(input_ids), model.config.residual)
        for block_indices, loops in (((0,), 1), ((1, 2), num_loops), ((3,), 1)):
            for _ in range(loops):
                for index in block_indices:
                    model.blocks[index](residual)
                residual.close_group()
        # Embedding, one group per 1-layer stage, and groups of 3 + 1 per core pass.
        assert len(residual.values) == 3 + 2 * num_loops
        return model.lm_head(model.norm(residual.read(model.output_residual_query)))

    with torch.no_grad():
        torch.testing.assert_close(model(input_ids)[0], unroll(num_loops=3))
        torch.testing.assert_close(
            model(input_ids, num_loops=5)[0], unroll(num_loops=5)
        )


@pytest.mark.parametrize("enabled", [False, True])
def test_attention_residual_compiles_as_one_full_graph(enabled):
    model = build_model(
        residual={
            **ATTENTION_RESIDUAL,
            "scale_scores": enabled,
            "normalize_values": enabled,
        },
        attention={**ATTENTION, "qk_positional_embedding": {"type": "RotaryPE"}},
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


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            {"injection": {"type": "LerpInjection", "init": 0.5}},
            "require the additive residual",
        ),
        ({"norm_between_loops": True}, "require the additive residual"),
        (
            {"residual": {"type": "AttentionResidual", "group_size": 0}},
            r"residual\.group_size",
        ),
        ({"residual": {"group_size": 2}}, "no effect with AdditiveResidual"),
        ({"residual": {"scale_scores": True}}, "no effect with AdditiveResidual"),
        ({"residual": {"normalize_values": True}}, "no effect with AdditiveResidual"),
    ],
)
def test_attention_residual_rejects_invalid_configs(overrides, match):
    with pytest.raises(ValueError, match=match):
        build_config(**overrides)
