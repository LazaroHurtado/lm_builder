import pytest
import torch
from torch.nn import functional as F

from lm_builder.attention import (
    AttentionConfig,
    CausalMultiHeadAttention,
    GroupedQueryAttention,
)
from lm_builder.ffn import FeedForward, FeedForwardConfig
from lm_builder.positional_embeddings import (
    AbsolutePE,
    InputPositionalEmbeddingConfig,
    PositionalEmbeddingConfig,
    RotaryPEConfig,
)
from lm_builder.residuals import AdditiveResidual
from lm_builder.transformer import (
    AttentionEntry,
    StageSpec,
    Transformer,
    TransformerConfig,
    TransformerSpec,
)


class RecordingQKPositionalEmbedding(torch.nn.Module):
    def __init__(self, *_args):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.prepare_calls = 0
        self.apply_qk_calls = 0
        self.position_ids = None

    def prepare(self, _x, position_ids):
        self.prepare_calls += 1
        self.position_ids = position_ids.clone()
        return self

    @staticmethod
    def apply_qk(query, key, position_data):
        position_data.apply_qk_calls += 1
        return query * position_data.scale, key * position_data.scale


class RecordingPositionConfig(PositionalEmbeddingConfig):
    def build(self, embedding_dimension, context_length):
        return RecordingQKPositionalEmbedding(embedding_dimension, context_length)


def build_stages(num_layers=1, attention=None):
    if attention is None:
        attention = AttentionConfig(type=CausalMultiHeadAttention, num_heads=2)
    stage = StageSpec(
        num_layers=num_layers,
        attention=attention,
        ffn=FeedForwardConfig(intermediate_dimension=16, type=FeedForward),
    )
    return [stage.resolve()]


def build_transformer(**settings):
    return Transformer(
        TransformerConfig(
            embedding_dimension=8,
            context_length=4,
            stages=build_stages(),
            vocab_size=10,
            **settings,
        )
    )


def test_forward_computes_cross_entropy_per_token():
    model = Transformer(
        TransformerConfig(
            embedding_dimension=8,
            context_length=4,
            stages=build_stages(),
            vocab_size=10,
        )
    )
    input_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    targets = torch.tensor([[2, 3, -1], [5, 6, 7]])

    logits, loss, routing_loss = model(input_ids, targets)

    expected_loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=-1,
    )
    assert loss is not None
    assert loss.ndim == 0
    assert torch.allclose(loss, expected_loss)
    assert routing_loss is None

    loss.backward()
    assert model.lm_head.weight.grad is not None


@pytest.mark.parametrize("mask_shape", [(1, 2), (1, 4), (2, 3), (3,)])
def test_forward_requires_attention_mask_to_match_input_shape(mask_shape):
    model = build_transformer()
    input_ids = torch.tensor([[1, 2, 3]])

    with pytest.raises(ValueError, match="must match the input IDs shape"):
        model(input_ids, attention_mask=torch.ones(mask_shape))


def test_qk_positional_embedding_prepares_once_and_applies_per_layer():
    positional_embedding_config = RecordingPositionConfig()
    config = TransformerConfig(
        embedding_dimension=8,
        context_length=4,
        stages=build_stages(
            num_layers=3,
            attention=AttentionConfig(
                type=CausalMultiHeadAttention,
                qk_positional_embedding=positional_embedding_config,
                num_heads=2,
            ),
        ),
        vocab_size=10,
    )
    model = Transformer(config)
    second_model = Transformer(config)

    model_position = model.blocks[0].attn.qk_positional_embedding
    second_position = second_model.blocks[0].attn.qk_positional_embedding
    model(torch.tensor([[1, 2, 3], [4, 5, 6]]))

    assert model_position is not second_position
    assert model_position.scale.data_ptr() != second_position.scale.data_ptr()
    assert model_position.prepare_calls == 1
    assert model_position.apply_qk_calls == 3
    assert torch.equal(
        model_position.position_ids,
        torch.tensor([[0, 1, 2], [0, 1, 2]]),
    )
    visited_modules = []
    model.apply(visited_modules.append)
    assert model_position in visited_modules
    assert all(
        block.attn.qk_positional_embedding is model_position for block in model.blocks
    )
    assert {key for key in model.state_dict() if key.endswith("scale")} == {
        "blocks.0.attn.qk_positional_embedding.scale",
        "blocks.1.attn.qk_positional_embedding.scale",
        "blocks.2.attn.qk_positional_embedding.scale",
    }


def test_transformer_supports_hybrid_rope_nope_and_dual_base_layers():
    config = TransformerConfig(
        embedding_dimension=8,
        context_length=6,
        stages=build_stages(
            num_layers=4,
            attention=[
                AttentionEntry(
                    type=CausalMultiHeadAttention,
                    num_heads=2,
                    window_size=3,
                    repeat=2,
                    qk_positional_embedding=RotaryPEConfig(base=10_000.0),
                ),
                AttentionEntry(
                    type=CausalMultiHeadAttention,
                    num_heads=2,
                    qk_positional_embedding=RotaryPEConfig(base=1_000_000.0),
                ),
                AttentionEntry(type=CausalMultiHeadAttention, num_heads=2),
            ],
        ),
        vocab_size=10,
    )
    model = Transformer(config).eval()

    local_rope = model.blocks[0].attn.qk_positional_embedding
    global_rope = model.blocks[2].attn.qk_positional_embedding
    assert local_rope is model.blocks[1].attn.qk_positional_embedding
    assert local_rope is not global_rope
    assert local_rope.base == 10_000.0
    assert global_rope.base == 1_000_000.0
    assert model.blocks[3].attn.qk_positional_embedding is None

    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    torch.compiler.reset()
    with torch.no_grad():
        expected, _, _ = model(input_ids)
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        actual, _, _ = compiled(input_ids)

    torch.testing.assert_close(actual, expected)


def test_custom_attention_constructor_accepts_qk_positional_embedding():
    class CustomAttention(CausalMultiHeadAttention):
        def __init__(self, config, embedding_dimension, qk_positional_embedding=None):
            super().__init__(
                config,
                embedding_dimension,
                qk_positional_embedding=qk_positional_embedding,
            )

    model = Transformer(
        TransformerConfig(
            embedding_dimension=8,
            context_length=4,
            stages=build_stages(
                attention=AttentionConfig(type=CustomAttention, num_heads=2)
            ),
            vocab_size=10,
        )
    )

    assert isinstance(model.blocks[0].attn, CustomAttention)


def test_masked_rotary_training_compiles_as_one_full_graph():
    model = Transformer(
        TransformerConfig(
            embedding_dimension=8,
            context_length=4,
            stages=build_stages(
                attention=AttentionConfig(
                    type=CausalMultiHeadAttention,
                    qk_positional_embedding=RotaryPEConfig(),
                    num_heads=2,
                )
            ),
            vocab_size=10,
        )
    )
    input_ids = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 0]])
    targets = torch.tensor([[-1, 2, 3, 4], [5, 6, 7, -1]])
    attention_mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 0]])

    expected = model(input_ids, targets, attention_mask=attention_mask)
    expected[1].backward()
    expected_gradients = {
        name: parameter.grad.clone() for name, parameter in model.named_parameters()
    }
    model.zero_grad(set_to_none=True)
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    actual = compiled(input_ids, targets, attention_mask=attention_mask)
    actual[1].backward()

    assert actual[0].shape == (2, 4, 10)
    assert torch.isfinite(actual[1])
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])
    for name, parameter in model.named_parameters():
        assert torch.isfinite(parameter.grad).all()
        torch.testing.assert_close(parameter.grad, expected_gradients[name])


def test_transformer_builds_self_contained_branch_configs():
    config = TransformerSpec.model_validate(
        {
            "embedding_dimension": 8,
            "context_length": 4,
            "stages": [
                {
                    "num_layers": 1,
                    "attention": {
                        "type": "CausalMultiHeadAttention",
                        "num_heads": 2,
                        "norm": {
                            "type": "LayerNorm",
                            "normalized_shape": 8,
                            "eps": 1e-4,
                            "bias": False,
                        },
                    },
                    "ffn": {
                        "type": "FeedForward",
                        "intermediate_dimension": 16,
                        "norm": {
                            "type": "RMSNorm",
                            "normalized_shape": 8,
                            "eps": 2e-5,
                        },
                    },
                }
            ],
            "norm": {
                "type": "LayerNorm",
                "normalized_shape": 8,
                "eps": 3e-5,
                "bias": False,
            },
            "vocab_size": 10,
            "tie_word_embeddings": True,
        }
    ).resolve()

    model = Transformer(config)
    block = model.blocks[0]

    assert isinstance(block.attn, CausalMultiHeadAttention)
    assert isinstance(block.ffn, FeedForward)
    assert block.attn.embedding_dim == config.embedding_dimension
    assert block.ffn.in_dim == config.embedding_dimension
    assert block.attn.head_dim == 4
    assert isinstance(block.attn_norm, torch.nn.LayerNorm)
    assert block.attn_norm.eps == 1e-4
    assert isinstance(block.ffn_norm, torch.nn.RMSNorm)
    assert block.ffn_norm.eps == 2e-5
    assert isinstance(model.norm, torch.nn.LayerNorm)
    assert model.norm.eps == 3e-5
    assert config.tie_word_embeddings
    assert model.lm_head.weight is model.wte.weight


def test_token_embedding_norm_precedes_positions_and_preserves_weight_tying():
    model = build_transformer(
        token_embedding={
            "norm": {"type": "RMSNorm", "normalized_shape": 8, "eps": 1e-6}
        },
        positional_embedding={"type": "AbsolutePE"},
        tie_word_embeddings=True,
    )
    input_ids = torch.tensor([[1, 2, 3]])
    logits, loss, _ = model(input_ids, targets=torch.tensor([[2, 3, 4]]))

    tokens = F.rms_norm(model.wte(input_ids), (8,), eps=1e-6)
    residual = AdditiveResidual(model.wpe(tokens), model.config.residual)
    model.blocks[0](residual)
    torch.testing.assert_close(logits, model.lm_head(model.norm(residual.state)))

    loss.backward()
    assert model.embedding_norm.weight.grad.abs().sum() > 0
    assert model.lm_head.weight is model.wte.weight


def test_unpadded_vocab_size_limits_predictions_but_not_embedding_lookup():
    model = build_transformer(unpadded_vocab_size=7, lm_head_bias=True)
    input_ids = torch.tensor([[9, 1, 6]])
    targets = torch.tensor([[1, 6, -1]])

    logits, loss, _ = model(input_ids, targets)
    last_logits, _, _ = model(input_ids, last_token_only=True)

    assert model.lm_head.weight.shape == (7, 8)
    assert logits.shape == (1, 3, 7)
    torch.testing.assert_close(last_logits, logits[:, -1:])
    torch.testing.assert_close(loss, F.cross_entropy(logits[0, :2], targets[0, :2]))
    loss.backward()
    assert model.wte.weight.grad[9].abs().sum() > 0


@pytest.mark.parametrize(("size", "tied"), [(0, False), (11, False), (7, True)])
def test_rejects_invalid_unpadded_vocab_size(size, tied):
    with pytest.raises(ValueError, match="unpadded_vocab_size"):
        build_transformer(unpadded_vocab_size=size, tie_word_embeddings=tied)


def test_tied_word_embeddings_share_parameters_gradients_and_state():
    model = build_transformer(tie_word_embeddings=True)
    shared_weight = model.wte.weight
    _, loss, _ = model(
        torch.tensor([[1, 2, 3]]),
        targets=torch.tensor([[2, 3, 4]]),
    )

    loss.backward()
    state_dict = model.state_dict()

    assert model.lm_head.weight is shared_weight
    assert model.lm_head.weight.grad is shared_weight.grad
    assert shared_weight.grad.abs().sum() > 0
    assert sum(parameter is shared_weight for parameter in model.parameters()) == 1
    assert (
        state_dict["wte.weight"].data_ptr() == state_dict["lm_head.weight"].data_ptr()
    )


def test_word_embeddings_are_untied_by_default():
    model = build_transformer()

    assert not model.config.tie_word_embeddings
    assert model.lm_head.weight is not model.wte.weight
    assert model.lm_head.weight.data_ptr() != model.wte.weight.data_ptr()


def test_tied_word_embeddings_remain_tied_after_assigned_state_load():
    source = build_transformer(tie_word_embeddings=True)
    with torch.no_grad():
        source.wte.weight.fill_(2.5)

    model = build_transformer(tie_word_embeddings=True).to("meta")
    model.load_state_dict(source.state_dict(), assign=True)

    assert model.lm_head.weight is model.wte.weight
    assert torch.equal(
        model.wte.weight,
        torch.full_like(model.wte.weight, 2.5),
    )


def test_feed_forward_config_requires_type():
    with pytest.raises(ValueError, match="type"):
        FeedForwardConfig(intermediate_dimension=16)


@pytest.mark.parametrize(
    ("config_path", "expected_layers", "expected_tied_embeddings"),
    [
        ("examples/gpt2_xl.yml", 48, True),
        ("examples/llama2_7b_chat.yml", 32, False),
        ("examples/qwen3_0_6b.yml", 28, True),
        ("examples/tinystories_720m.yml", 17, False),
    ],
)
def test_example_configs_use_resolved_module_configs(
    config_path,
    expected_layers,
    expected_tied_embeddings,
):
    config = TransformerConfig.from_yml(config_path)
    with torch.device("meta"):
        model = Transformer(config)

    assert len(model.blocks) == expected_layers
    assert (model.lm_head.weight is model.wte.weight) is expected_tied_embeddings
    assert model.norm.normalized_shape == (config.embedding_dimension,)
    for block, layer in zip(model.blocks, config.blocks, strict=True):
        assert isinstance(block.attn, layer.attention.type)
        assert isinstance(block.ffn, layer.ffn.type)
        assert block.attn.embedding_dim == config.embedding_dimension
        assert block.attn_norm.normalized_shape == model.norm.normalized_shape
        assert block.ffn_norm.normalized_shape == model.norm.normalized_shape
        if block.attn.has_qk_norm:
            assert block.attn.q_norm.normalized_shape == (block.attn.head_dim,)
            assert block.attn.k_norm.normalized_shape == (block.attn.head_dim,)
    assert config.tie_word_embeddings is expected_tied_embeddings


@pytest.mark.parametrize("position_type", ["absolute", "rotary"])
def test_left_padding_does_not_change_content_logits(
    position_type,
):
    attention = AttentionConfig(
        type=CausalMultiHeadAttention,
        num_heads=2,
        qk_positional_embedding=RotaryPEConfig() if position_type == "rotary" else None,
    )
    model = Transformer(
        TransformerConfig(
            embedding_dimension=8,
            context_length=4,
            stages=build_stages(attention=attention),
            vocab_size=10,
            positional_embedding=(
                InputPositionalEmbeddingConfig(type=AbsolutePE)
                if position_type == "absolute"
                else None
            ),
        )
    ).eval()
    input_ids = torch.tensor([[2, 3]])
    attention_mask = torch.tensor([[1, 1]])
    padded_input_ids = torch.tensor([[0, 0, 2, 3], [4, 5, 6, 7]])
    padded_attention_mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])

    with torch.no_grad():
        logits, _, _ = model(input_ids, attention_mask=attention_mask)
        padded_logits, _, _ = model(
            padded_input_ids,
            attention_mask=padded_attention_mask,
        )

    assert torch.allclose(
        logits,
        padded_logits[:1, -input_ids.size(1) :],
        atol=1e-6,
    )


def test_last_token_only_matches_full_forward_last_position():
    torch.manual_seed(0)
    model = build_transformer().eval()
    input_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])

    with torch.no_grad():
        full_logits, _, _ = model(input_ids)
        last_logits, loss, routing_loss = model(input_ids, last_token_only=True)

    assert last_logits.shape == (2, 1, 10)
    assert loss is None
    assert routing_loss is None
    torch.testing.assert_close(last_logits, full_logits[:, -1:, :])


def test_last_token_only_rejects_targets():
    model = build_transformer()
    input_ids = torch.tensor([[1, 2, 3]])
    targets = torch.tensor([[2, 3, 4]])

    with pytest.raises(ValueError, match="last_token_only cannot be used with targets"):
        model(input_ids, targets=targets, last_token_only=True)


def test_transformer_reuses_explicit_masks_per_unique_attention_pattern(monkeypatch):
    config = TransformerConfig(
        embedding_dimension=8,
        context_length=6,
        stages=build_stages(
            num_layers=6,
            attention=[
                AttentionEntry(
                    type=GroupedQueryAttention,
                    num_heads=2,
                    kv_heads=1,
                    window_size=3,
                    repeat=2,
                ),
                AttentionEntry(type=CausalMultiHeadAttention, num_heads=2),
            ],
        ),
        vocab_size=10,
    )
    model = Transformer(config).eval()
    input_ids = torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])
    attention_mask = torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]])

    build_calls = 0
    original_build = CausalMultiHeadAttention._build_base_attention_mask

    def counting_build(self, query_length, key_length, device):
        nonlocal build_calls
        build_calls += 1
        return original_build(self, query_length, key_length, device)

    monkeypatch.setattr(
        CausalMultiHeadAttention,
        "_build_base_attention_mask",
        counting_build,
    )
    with torch.no_grad():
        logits, _, _ = model(input_ids, attention_mask=attention_mask)
        # 2 unique mask configs (window_size=3 and window_size=None) across 6 layers.
        assert build_calls == 2
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        compiled_logits, _, _ = compiled(input_ids, attention_mask=attention_mask)

    torch.testing.assert_close(compiled_logits, logits)
    assert isinstance(model.blocks[0].attn, GroupedQueryAttention)


def test_block_applies_optional_sandwich_post_norms_and_compiles():
    rms = {"type": "RMSNorm", "normalized_shape": 8}
    config = TransformerSpec.model_validate(
        {
            "embedding_dimension": 8,
            "context_length": 4,
            "vocab_size": 10,
            "stages": [
                {
                    "num_layers": 1,
                    "attention": {
                        "type": "CausalMultiHeadAttention",
                        "num_heads": 2,
                        "norm": rms,
                        "post_norm": {**rms, "eps": 1e-5},
                    },
                    "ffn": {
                        "type": "FeedForward",
                        "intermediate_dimension": 16,
                        "norm": rms,
                        "post_norm": {**rms, "eps": 2e-5},
                    },
                }
            ],
            "norm": rms,
        }
    ).resolve()
    model = Transformer(config)
    block = model.blocks[0]
    with torch.no_grad():
        block.post_attn_norm.weight.fill_(2.0)
        block.post_ffn_norm.weight.fill_(0.5)

    x = torch.randn(2, 4, 8)
    expected_attn = block.post_attn_norm(block.attn(block.attn_norm(x)))
    expected_mid = x + expected_attn
    expected_ffn, _ = block.ffn(block.ffn_norm(expected_mid))
    expected_out = expected_mid + block.post_ffn_norm(expected_ffn)

    residual = AdditiveResidual(x, config.residual)
    block(residual)
    torch.testing.assert_close(residual.state, expected_out)

    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    targets = torch.tensor([[2, 3, 4, 5], [6, 7, 8, 9]])
    torch.compiler.reset()
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    logits, loss, _ = compiled(input_ids, targets)
    loss.backward()

    assert isinstance(block.post_attn_norm, torch.nn.RMSNorm)
    assert isinstance(block.post_ffn_norm, torch.nn.RMSNorm)
    assert logits.shape == (2, 4, 10)
    assert block.post_attn_norm.weight.grad.abs().sum() > 0
    assert block.post_ffn_norm.weight.grad.abs().sum() > 0


def test_block_omits_post_norm_parameters_when_disabled():
    model = build_transformer()
    block = model.blocks[0]

    assert block.post_attn_norm is None
    assert block.post_ffn_norm is None
    assert all(
        "post_attn_norm" not in key and "post_ffn_norm" not in key
        for key in model.state_dict()
    )


def test_final_logit_softcapping_bounds_logits_and_compiles():
    torch.manual_seed(0)
    uncapped = build_transformer()
    capped = Transformer(
        TransformerConfig(
            embedding_dimension=8,
            context_length=4,
            stages=build_stages(),
            vocab_size=10,
            final_logit_softcapping=3.0,
        )
    )
    capped.load_state_dict(uncapped.state_dict())
    with torch.no_grad():
        uncapped.lm_head.weight.mul_(50.0)
        capped.lm_head.weight.mul_(50.0)

    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    targets = torch.tensor([[2, 3, 4, 5], [6, 7, 8, 9]])

    raw_logits, _, _ = uncapped(input_ids)
    expected = torch.tanh(raw_logits / 3.0) * 3.0

    torch.compiler.reset()
    compiled = torch.compile(capped, backend="eager", fullgraph=True)
    logits, loss, _ = compiled(input_ids, targets)
    loss.backward()

    torch.testing.assert_close(logits, expected)
    assert logits.abs().max() <= 3.0
    assert capped.lm_head.weight.grad.abs().sum() > 0

    with torch.no_grad():
        last_logits, _, _ = capped(input_ids, last_token_only=True)
    torch.testing.assert_close(last_logits, expected[:, -1:, :])


@pytest.mark.parametrize(
    "cap",
    [0, -1.0, True, float("inf"), float("nan"), "30.0"],
)
def test_final_logit_softcapping_rejects_invalid_values(cap):
    with pytest.raises(ValueError, match="final_logit_softcapping"):
        TransformerConfig(
            embedding_dimension=8,
            context_length=4,
            stages=build_stages(),
            vocab_size=10,
            final_logit_softcapping=cap,
        )
