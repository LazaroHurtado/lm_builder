from types import SimpleNamespace

import pytest
import torch
import yaml
from pydantic import ValidationError

from lm_builder.attention import (
    AttentionConfig,
    CausalMultiHeadAttention,
    GroupedQueryAttention,
)
from lm_builder.ffn import (
    ActivationConfig,
    FeedForward,
    FeedForwardConfig,
    MixtureOfExperts,
)
from lm_builder.injections import LerpInjection, LerpInjectionConfig
from lm_builder.normalizers import NormalizerConfig
from lm_builder.positional_embeddings import AbsolutePE, RotaryPEConfig
from lm_builder.residuals import AdditiveResidual, ResidualConfig
from lm_builder.transformer import (
    AttentionEntry,
    BlockConfig,
    FeedForwardEntry,
    StageSpec,
    Transformer,
    TransformerConfig,
    TransformerSpec,
)
from lm_builder.transformer.stage import resolve_num_loops

ATTENTION = {"type": "CausalMultiHeadAttention", "num_heads": 2}
FFN = {"type": "FeedForward", "intermediate_dimension": 16}


def build_stage(**overrides):
    return {
        "num_layers": 1,
        "attention": ATTENTION,
        "ffn": FFN,
        **overrides,
    }


def build_config(stages, **overrides):
    return TransformerSpec.model_validate(
        {
            "context_length": 4,
            "embedding_dimension": 8,
            "vocab_size": 10,
            "stages": stages,
            **overrides,
        }
    ).resolve()


def build_looped_model(attention=None):
    attention = attention or ATTENTION
    return Transformer(
        build_config(
            [
                build_stage(attention=attention),
                build_stage(
                    num_layers=2,
                    num_loops=3,
                    injection={"type": "LerpInjection", "init": 0.25},
                    norm_between_loops=True,
                    attention=attention,
                ),
                build_stage(attention=attention),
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
    attention: &attention
      type: CausalMultiHeadAttention
      num_heads: 2
      qk_positional_embedding: {type: RotaryPE}
    ffn: &ffn
      type: FeedForward
      intermediate_dimension: 16
  - num_layers: 2
    num_loops: 3
    injection: {type: LerpInjection, init: 0.25}
    norm_between_loops: true
    attention:
      - {<<: *attention, type: GroupedQueryAttention, kv_heads: 1, window_size: 4}
      - *attention
    ffn:
      <<: *ffn
      type: MixtureOfExperts
      num_experts: 2
      top_k: 1
  - num_layers: 1
    attention: *attention
    ffn: *ffn
""",
        encoding="utf-8",
    )

    spec = TransformerSpec.from_yml(config_path)
    assert isinstance(spec.stages[1].injection, LerpInjectionConfig)
    config = spec.resolve()
    assert config == TransformerConfig.from_yml(config_path)
    prelude, core, coda = config.stages

    assert [stage.num_loops for stage in config.stages] == [1, 3, 1]
    assert core.norm_between_loops and not prelude.norm_between_loops
    assert core.injection == LerpInjectionConfig(init=0.25)
    assert isinstance(core.injection.build(8), LerpInjection)
    assert prelude.injection is None and coda.injection is None
    assert [block.attention.type for block in config.blocks] == [
        CausalMultiHeadAttention,
        GroupedQueryAttention,
        CausalMultiHeadAttention,
        CausalMultiHeadAttention,
    ]
    assert [block.attention.window_size for block in config.blocks] == [
        None,
        4,
        None,
        None,
    ]
    assert all(
        isinstance(block.attention.qk_positional_embedding, RotaryPEConfig)
        for block in config.blocks
    )
    assert [block.ffn.type for block in config.blocks] == [
        FeedForward,
        MixtureOfExperts,
        MixtureOfExperts,
        FeedForward,
    ]
    assert core.blocks[0].ffn.intermediate_dimension == 16

    state_dict = Transformer(config).state_dict()
    assert "injections.1.logit" in state_dict
    assert {key.split(".")[1] for key in state_dict if key.startswith("blocks.")} == {
        "0",
        "1",
        "2",
        "3",
    }


@pytest.mark.parametrize(
    ("stages", "overrides", "location", "reason"),
    [
        (None, {}, ("stages",), "list_type"),
        ([], {}, ("stages",), "too_short"),
        ([build_stage()], {"num_layers": 1}, ("num_layers",), "extra_forbidden"),
        ([build_stage(num_loop=2)], {}, ("stages", 0, "num_loop"), "extra_forbidden"),
        (
            [build_stage()],
            {"positional_embedding": "AbsolutePE"},
            ("positional_embedding",),
            "model_type",
        ),
        (
            [build_stage()],
            {"token_embedding": "Embedding"},
            ("token_embedding",),
            "model_type",
        ),
        (
            [build_stage()],
            {"positional_embedding_base": 5000},
            ("positional_embedding_base",),
            "extra_forbidden",
        ),
        (
            [build_stage()],
            {"positional_embedding": {"type": "AbsolutePE", "base": 0}},
            ("positional_embedding", "base"),
            "greater_than",
        ),
        (
            [build_stage()],
            {"token_embedding": {"type": "Embedding", "base": 5000}},
            ("token_embedding", "base"),
            "extra_forbidden",
        ),
        (
            [build_stage(attention={**ATTENTION, "embedding_dimension": 8})],
            {},
            ("stages", 0, "attention", "entry", "embedding_dimension"),
            "extra_forbidden",
        ),
        (
            [build_stage(attention=[{**ATTENTION, "context_length": 2}])],
            {},
            ("stages", 0, "attention", "list", 0, "context_length"),
            "extra_forbidden",
        ),
        (
            [build_stage(ffn={**FFN, "embedding_dimension": 16})],
            {},
            ("stages", 0, "ffn", "entry", "embedding_dimension"),
            "extra_forbidden",
        ),
        (
            [build_stage(), build_stage(num_loops=0)],
            {},
            ("stages", 1, "num_loops"),
            "greater_than",
        ),
        (
            [build_stage()],
            {"tie_word_embeddings": "false"},
            ("tie_word_embeddings",),
            "bool_type",
        ),
        (
            [build_stage(attention={**ATTENTION, "type": "FeedForward"})],
            {},
            ("stages", 0, "attention", "entry", "type"),
            "value_error",
        ),
        (
            [build_stage(ffn=[FFN, {"type": "FeedForward"}])],
            {},
            ("stages", 0, "ffn", "list", 1, "intermediate_dimension"),
            "missing",
        ),
        (
            [build_stage(attention=[ATTENTION, {"type": "GroupedQueryAttention"}])],
            {},
            ("stages", 0, "attention", "list", 1, "num_heads"),
            "missing",
        ),
    ],
)
def test_stages_reject_invalid_configs(stages, overrides, location, reason):
    with pytest.raises(ValidationError) as exc_info:
        build_config(stages, **overrides)

    (error,) = exc_info.value.errors()
    assert error["loc"] == location
    assert error["type"] == reason


@pytest.mark.parametrize("field", ["attention", "ffn"])
def test_stage_revalidates_patterns_after_in_place_edits(field):
    with pytest.raises(ValidationError, match=field):
        build_config([build_stage(**{field: []})])

    spec = StageSpec.model_validate(build_stage(attention=[ATTENTION], ffn=[FFN]))
    pattern = getattr(spec, field)
    entry = pattern.pop()
    with pytest.raises(ValidationError, match=field):
        spec.resolve()
    pattern.append(entry.model_copy(update={"repeat": 0}))
    with pytest.raises(ValidationError, match="repeat"):
        spec.resolve()


@pytest.mark.parametrize("field, entry", [("attention", ATTENTION), ("ffn", FFN)])
@pytest.mark.parametrize("repeat", [0, -1, 1.5, True, "2", None])
def test_repeat_must_be_a_positive_integer(field, entry, repeat):
    with pytest.raises(ValidationError) as exc_info:
        build_config([build_stage(**{field: [{**entry, "repeat": repeat}]})])
    assert exc_info.value.errors()[0]["loc"] == (
        "stages",
        0,
        field,
        "list",
        0,
        "repeat",
    )


@pytest.mark.parametrize(("num_layers", "field"), [(8, "attention"), (14, "ffn")])
def test_each_pattern_must_divide_the_stage(num_layers, field):
    stage = build_stage(
        num_layers=num_layers,
        attention=[{**ATTENTION, "repeat": 5}, {**ATTENTION, "repeat": 2}],
        ffn=[{**FFN, "repeat": 3}, FFN],
    )
    with pytest.raises(ValueError, match=f"divisible by the {field}") as exc_info:
        build_config([build_stage(), stage])

    assert exc_info.value.__notes__ == ["In stages[1]."]


def test_independent_patterns_resolve_to_isolated_pairs_and_restart_each_stage():
    spec = TransformerSpec.model_validate(
        {
            "embedding_dimension": 8,
            "context_length": 8,
            "vocab_size": 10,
            "stages": [
                build_stage(),
                build_stage(
                    num_layers=28,
                    attention=[
                        {
                            "type": "GroupedQueryAttention",
                            "num_heads": 2,
                            "kv_heads": 1,
                            "window_size": 4,
                            "qk_norm": {"type": "RMSNorm", "normalized_shape": 4},
                            "qk_positional_embedding": {"type": "RotaryPE"},
                            "repeat": 5,
                        },
                        {**ATTENTION, "repeat": 2},
                    ],
                    ffn=[
                        {
                            **FFN,
                            "norm": {"normalized_shape": 8, "bias": True},
                            "repeat": 3,
                        },
                        {
                            **FFN,
                            "type": "MixtureOfExperts",
                            "num_experts": 2,
                            "top_k": 1,
                        },
                    ],
                ),
            ],
        }
    )
    config = spec.resolve()
    core = config.stages[1]
    assert core.num_layers == 28
    assert [block.attention.window_size for block in core.blocks] == (
        [4] * 5 + [None] * 2
    ) * 4
    assert [block.ffn.type for block in core.blocks] == (
        [FeedForward] * 3 + [MixtureOfExperts]
    ) * 7
    for block in core.blocks:
        assert isinstance(block, BlockConfig)
        assert type(block.attention) is AttentionConfig
        assert type(block.ffn) is FeedForwardConfig
    assert TransformerConfig.model_validate(config.model_dump()) == config

    saved = yaml.safe_dump(spec.model_dump(exclude_unset=True))
    restored = TransformerSpec.model_validate(yaml.safe_load(saved))
    assert restored.resolve() == config
    assert [entry.repeat for entry in restored.stages[1].attention] == [5, 2]
    assert [entry.repeat for entry in restored.stages[1].ffn] == [3, 1]

    first = core.blocks[0]
    first.attention.qk_norm.eps = 0.1
    first.attention.qk_positional_embedding.base = 5000
    first.ffn.norm.bias = False
    for other in (core.blocks[1], core.blocks[8], spec.resolve().stages[1].blocks[0]):
        assert other.attention.qk_norm == NormalizerConfig(
            type="RMSNorm", normalized_shape=4
        )
        assert other.attention.qk_positional_embedding == RotaryPEConfig()
        assert other.ffn.norm.bias is True


def test_repeated_blocks_have_independent_weights_and_only_loops_reuse_them():
    stage = StageSpec(
        num_layers=6,
        num_loops=2,
        attention=[
            AttentionEntry(type=GroupedQueryAttention, num_heads=2, repeat=2),
            AttentionEntry(type=CausalMultiHeadAttention, num_heads=2),
        ],
        ffn=[
            FeedForwardEntry(type=FeedForward, intermediate_dimension=12),
            FeedForwardEntry(
                type=MixtureOfExperts, intermediate_dimension=16, num_experts=2, top_k=1
            ),
        ],
    )
    model = Transformer(build_config([stage]))
    assert [type(block.attn) for block in model.blocks] == [
        GroupedQueryAttention,
        GroupedQueryAttention,
        CausalMultiHeadAttention,
    ] * 2
    assert [type(block.ffn) for block in model.blocks] == [
        FeedForward,
        MixtureOfExperts,
    ] * 3
    assert len({id(block.attn.qkv_proj.weight) for block in model.blocks}) == 6
    assert len({id(block.ffn.up_proj.weight) for block in model.blocks[::2]}) == 3

    visits, losses = [], []

    def record(module, _inputs, output):
        visits.append(module)
        if output[1] is not None:
            losses.append(output[1])

    for block in model.blocks:
        block.ffn.register_forward_hook(record)
    _, _, routing_loss = model(torch.tensor([[1, 2, 3]]))
    assert visits == [block.ffn for block in model.blocks] * 2
    assert len(losses) == 6
    torch.testing.assert_close(routing_loss, torch.stack(losses).mean())


def test_spec_round_trips_before_resolving_independent_layers():
    spec = TransformerSpec.model_validate(
        {
            "embedding_dimension": 8,
            "context_length": 4,
            "vocab_size": 10,
            "stages": [build_stage(num_layers=2, ffn={**FFN, "activation_fn": "SiLU"})],
        }
    )
    saved = yaml.safe_dump(spec.model_dump(exclude_unset=True))
    restored = TransformerSpec.model_validate(yaml.safe_load(saved))
    config = restored.resolve()

    assert isinstance(restored.stages[0].attention, AttentionConfig)
    assert len(config.blocks) == 2
    assert isinstance(config.blocks[0].ffn.activation_fn.build(), torch.nn.SiLU)
    config.blocks[0].attention.num_heads = 4
    assert restored.resolve().blocks[0].attention.num_heads == 2


def test_editing_a_spec_preserves_layer_intent_and_existing_models(tmp_path):
    path = tmp_path / "experiment.yml"
    path.write_text(
        """
embedding_dimension: 8
context_length: 8
vocab_size: 10
residual: {type: AttentionResidual, group_size: 4}
stages:
  - num_layers: 6
    num_loops: 3
    attention:
      - &local {type: CausalMultiHeadAttention, num_heads: 2, window_size: 2}
      - *local
      - {<<: *local, window_size: null}
    ffn: {type: FeedForward, intermediate_dimension: 16}
""",
        encoding="utf-8",
    )
    spec = TransformerSpec.from_yml(path)
    stage = spec.stages[0]
    assert isinstance(stage.ffn, FeedForwardConfig)
    assert isinstance(spec.residual, ResidualConfig)
    original = spec.resolve()

    stage.num_loops = 2
    stage.attention[0].window_size = 4
    stage.ffn.intermediate_dimension = 24
    spec.residual.group_size = 2
    edited = spec.resolve()

    assert [block.attention.window_size for block in original.blocks] == [
        2,
        2,
        None,
    ] * 2
    assert [block.attention.window_size for block in edited.blocks] == [4, 2, None] * 2
    assert original.stages[0].num_loops == 3
    assert original.blocks[0].ffn.intermediate_dimension == 16
    assert original.residual.group_size == 4

    saved = spec.model_dump()
    assert len(saved["stages"][0]["attention"]) == 3
    restored = TransformerSpec.model_validate(yaml.safe_load(yaml.safe_dump(saved)))
    assert restored.resolve() == edited
    model = Transformer(edited)
    assert len(model.blocks) == 6
    assert model.blocks[0].ffn.up_proj.out_features == 24
    assert model.blocks[0].ffn.up_proj.weight is not model.blocks[1].ffn.up_proj.weight
    visits = []
    model.blocks[0].register_forward_hook(lambda *_: visits.append(0))
    model(torch.tensor([[1, 2, 3]]))
    assert len(visits) == 2


def test_edited_normalizers_survive_compact_yaml_save():
    norm = {"type": "LayerNorm", "normalized_shape": 8}
    spec = TransformerSpec.model_validate(
        {
            "embedding_dimension": 8,
            "context_length": 4,
            "vocab_size": 10,
            "norm": norm,
            "stages": [
                build_stage(
                    attention={**ATTENTION, "norm": norm}, ffn={**FFN, "norm": norm}
                )
            ],
        }
    )
    spec.norm.eps = 0.002
    spec.stages[0].attention.norm.eps = 0.003
    spec.stages[0].ffn.norm.eps = 0.004

    saved = yaml.safe_dump(spec.model_dump(exclude_unset=True))
    restored = TransformerSpec.model_validate(yaml.safe_load(saved)).resolve()
    assert restored == spec.resolve()
    model = Transformer(restored)
    assert model.norm.eps == 0.002
    assert model.blocks[0].attn_norm.eps == 0.003
    assert model.blocks[0].ffn_norm.eps == 0.004


def test_compact_spec_keeps_tags_on_python_component_instances():
    spec = TransformerSpec.model_validate(
        {
            "embedding_dimension": 8,
            "context_length": 4,
            "vocab_size": 10,
            "stages": [build_stage()],
        }
    )
    stage = spec.stages[0]
    stage.injection = LerpInjectionConfig(init=0.25)
    stage.ffn.activation_fn = ActivationConfig(approximate="tanh")
    stage.ffn.norm = NormalizerConfig(type="RMSNorm", normalized_shape=8, eps=None)
    stage.attention.qk_positional_embedding = RotaryPEConfig()

    saved = yaml.safe_dump(spec.model_dump(exclude_unset=True))
    restored = TransformerSpec.model_validate(yaml.safe_load(saved))
    assert restored.resolve() == spec.resolve()


def test_discovered_components_round_trip_and_build_independently(tmp_path):
    path = tmp_path / "autodiscovery.yml"
    path.write_text(
        """
embedding_dimension: 8
context_length: 4
vocab_size: 10
norm: {type: torch.nn.RMSNorm, normalized_shape: 8}
stages:
  - num_layers: 2
    attention:
      type: CausalMultiHeadAttention
      num_heads: 2
      qk_norm: {type: torch.nn.LayerNorm, normalized_shape: 4, bias: false}
    ffn:
      type: FeedForward
      intermediate_dimension: 16
      activation_fn: {type: ELU, alpha: 0.5}
""",
        encoding="utf-8",
    )
    spec = TransformerSpec.from_yml(path)
    saved = spec.model_dump(exclude_unset=True)
    assert saved == yaml.safe_load(path.read_text(encoding="utf-8"))
    restored = TransformerSpec.model_validate(yaml.safe_load(yaml.safe_dump(saved)))
    config = restored.resolve()
    assert config == spec.resolve()
    config.blocks[0].ffn.activation_fn.alpha = 0.25
    model = Transformer(config)
    assert isinstance(model.norm, torch.nn.RMSNorm)
    assert model.blocks[0].attn.q_norm.normalized_shape == (4,)
    assert model.blocks[0].attn.q_norm.bias is None
    assert model.blocks[0].attn.q_norm.weight is not model.blocks[1].attn.q_norm.weight
    assert [block.ffn.activation_fn.alpha for block in model.blocks] == [0.25, 0.5]
    logits, _, _ = model(torch.tensor([[1, 2, 3]]))
    assert logits.shape == (1, 3, 10)


def test_null_required_norms_mean_layer_norm():
    stage = build_stage(
        attention={**ATTENTION, "norm": None},
        ffn={**FFN, "norm": None},
    )
    config = build_config([stage], norm=None)
    assert config == build_config([build_stage()])
    model = Transformer(config)
    block = model.blocks[0]
    for norm in (model.norm, block.attn_norm, block.ffn_norm):
        assert isinstance(norm, torch.nn.LayerNorm)
        assert norm.normalized_shape == (8,)


def test_omitted_and_null_rms_epsilon_use_pytorch_defaults():
    rms = {"type": "RMSNorm", "normalized_shape": 8}
    stage = build_stage(
        attention={**ATTENTION, "norm": {**rms, "eps": None}},
        ffn={**FFN, "norm": {**rms, "eps": 1e-6}},
    )
    model = Transformer(build_config([stage], norm=rms))
    x = torch.full((1, 8), 0.0001)
    expected = torch.nn.functional.rms_norm(x, (8,), eps=None)
    torch.testing.assert_close(model.norm(x), expected)
    torch.testing.assert_close(model.blocks[0].attn_norm(x), expected)
    assert not torch.allclose(model.blocks[0].ffn_norm(x), expected)


def test_nested_embeddings_round_trip_and_resolve_independently():
    class CustomEmbedding(torch.nn.Embedding):
        pass

    data = {
        "context_length": 4,
        "embedding_dimension": 8,
        "vocab_size": 10,
        "stages": [build_stage()],
        "token_embedding": {"type": "Embedding"},
        "positional_embedding": {"type": "AbsolutePE", "base": 5000},
    }
    spec = TransformerSpec.model_validate(data)
    saved = spec.model_dump(exclude_unset=True)
    assert saved == data
    config = spec.resolve()
    restored = TransformerSpec.model_validate(yaml.safe_load(yaml.safe_dump(saved)))
    assert restored.resolve() == config
    assert TransformerConfig.model_validate(config.model_dump()) == config

    spec.token_embedding.type = CustomEmbedding
    spec.positional_embedding.base = 2000
    model = Transformer(config)
    assert type(model.wte) is torch.nn.Embedding
    assert isinstance(model.wpe, AbsolutePE)
    assert model.wpe.base == 5000
    edited = Transformer(spec.resolve())
    assert isinstance(edited.wte, CustomEmbedding)
    assert edited.wpe.base == 2000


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
        attention={**ATTENTION, "qk_positional_embedding": {"type": "RotaryPE"}}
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
