from collections import OrderedDict

import pytest
import torch
import yaml

from examples.gpt2 import GPT2Loader
from examples.llama2 import Llama2Loader
from examples.qwen3 import Qwen3Loader
from lm_builder.utils import change_state_dict_names, combine_qkv_projections, load_yml


@pytest.mark.parametrize("approximation", ["tanh", "none"])
def test_gpt2_loader_uses_yaml_activation(tmp_path, monkeypatch, approximation):
    config = load_yml(GPT2Loader.MODEL_ARCH_FILE)
    if approximation == "none":
        config["stages"][0]["ffn"]["activation_fn"] = "GELU"
    path = tmp_path / "gpt2.yml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(GPT2Loader, "MODEL_ARCH_FILE", path)

    with torch.device("meta"):
        model = GPT2Loader.build_model("meta")
    activation = model.blocks[0].ffn.activation_fn
    assert isinstance(activation, torch.nn.GELU)
    assert activation.approximate == approximation


def test_gpt2_checkpoint_keeps_fused_qkv_projection():
    qkv_weight = torch.arange(48).view(4, 12)
    qkv_bias = torch.arange(12)
    original_state_dict = OrderedDict(
        {
            "transformer.h.0.attn.c_attn.weight": qkv_weight,
            "transformer.h.0.attn.c_attn.bias": qkv_bias,
        }
    )

    state_dict = GPT2Loader.convert_state_dict(original_state_dict)

    assert list(state_dict) == [
        "blocks.0.attn.qkv_proj.weight",
        "blocks.0.attn.qkv_proj.bias",
    ]
    assert torch.equal(
        state_dict["blocks.0.attn.qkv_proj.weight"],
        qkv_weight.t(),
    )
    assert torch.equal(
        state_dict["blocks.0.attn.qkv_proj.bias"],
        qkv_bias,
    )


def test_llama_checkpoint_combines_qkv_projections():
    query_weight = torch.full((8, 8), 1.0)
    key_weight = torch.full((4, 8), 2.0)
    value_weight = torch.full((4, 8), 3.0)
    query_bias = torch.full((8,), 4.0)
    key_bias = torch.full((4,), 5.0)
    value_bias = torch.full((4,), 6.0)
    output_weight = torch.full((8, 8), 7.0)
    original_state_dict = OrderedDict(
        {
            "model.layers.0.self_attn.q_proj.weight": query_weight,
            "model.layers.0.self_attn.k_proj.weight": key_weight,
            "model.layers.0.self_attn.v_proj.weight": value_weight,
            "model.layers.0.self_attn.q_proj.bias": query_bias,
            "model.layers.0.self_attn.k_proj.bias": key_bias,
            "model.layers.0.self_attn.v_proj.bias": value_bias,
            "model.layers.0.self_attn.o_proj.weight": output_weight,
        }
    )

    state_dict = Llama2Loader().convert_state_dict(original_state_dict)

    assert torch.equal(
        state_dict["blocks.0.attn.qkv_proj.weight"],
        torch.cat((query_weight, key_weight, value_weight)),
    )
    assert torch.equal(
        state_dict["blocks.0.attn.qkv_proj.bias"],
        torch.cat((query_bias, key_bias, value_bias)),
    )
    assert torch.equal(
        state_dict["blocks.0.attn.out_proj.weight"],
        output_weight,
    )
    assert all(
        projection_name not in layer_name
        for layer_name in state_dict
        for projection_name in (".q_proj.", ".k_proj.", ".v_proj.")
    )


def test_qwen_checkpoint_combines_qkv_and_keeps_qk_norms():
    query_weight = torch.full((16, 8), 1.0)
    key_weight = torch.full((8, 8), 2.0)
    value_weight = torch.full((8, 8), 3.0)
    query_norm_weight = torch.full((8,), 4.0)
    key_norm_weight = torch.full((8,), 5.0)
    original_state_dict = OrderedDict(
        {
            "model.layers.0.self_attn.q_proj.weight": query_weight,
            "model.layers.0.self_attn.k_proj.weight": key_weight,
            "model.layers.0.self_attn.v_proj.weight": value_weight,
            "model.layers.0.self_attn.q_norm.weight": query_norm_weight,
            "model.layers.0.self_attn.k_norm.weight": key_norm_weight,
        }
    )

    state_dict = Qwen3Loader().convert_state_dict(original_state_dict)

    assert torch.equal(
        state_dict["blocks.0.attn.qkv_proj.weight"],
        torch.cat((query_weight, key_weight, value_weight)),
    )
    assert torch.equal(
        state_dict["blocks.0.attn.q_norm.weight"],
        query_norm_weight,
    )
    assert torch.equal(
        state_dict["blocks.0.attn.k_norm.weight"],
        key_norm_weight,
    )


def test_change_state_dict_names_detaches_and_makes_transposed_contiguous():
    weight = torch.randn(4, 8, requires_grad=True)
    bias = torch.randn(8, requires_grad=True)

    renamed = change_state_dict_names(
        {"a.weight": weight, "a.bias": bias},
        [("a.", "b.")],
        to_transpose=["a.weight"],
    )

    assert not renamed["b.weight"].requires_grad
    assert renamed["b.weight"].is_contiguous()
    assert not renamed["b.bias"].requires_grad
    assert torch.equal(renamed["b.weight"], weight.detach().t())


def test_change_state_dict_names_rejects_key_collisions():
    with pytest.raises(ValueError, match="Duplicate state dict key"):
        change_state_dict_names(
            {"a.weight": torch.ones(2), "b.weight": torch.zeros(2)},
            [("a.", "x."), ("b.", "x.")],
        )


def test_combine_qkv_projections_detaches_without_autograd_graph():
    q = torch.ones(2, 4, requires_grad=True)
    k = torch.ones(2, 4, requires_grad=True)
    v = torch.ones(2, 4, requires_grad=True)

    combined = combine_qkv_projections(
        {
            "blocks.0.attn.q_proj.weight": q,
            "blocks.0.attn.k_proj.weight": k,
            "blocks.0.attn.v_proj.weight": v,
        }
    )

    assert not combined["blocks.0.attn.qkv_proj.weight"].requires_grad
