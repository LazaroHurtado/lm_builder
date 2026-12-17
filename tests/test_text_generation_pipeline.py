from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import AutoTokenizer, GenerationConfig

from lm_builder import TextGenerationPipeline
from lm_builder.attention import (
    AttentionConfig,
    CausalMultiHeadAttention,
)
from lm_builder.ffn import FeedForward, FeedForwardConfig
from lm_builder.positional_embeddings import (
    AbsolutePE,
    LearnablePE,
    PositionalEmbeddingConfig,
    RotaryPE,
)
from lm_builder.transformer import StageConfig, Transformer, TransformerConfig


def build_config(context_length=4, position_type=None):
    return TransformerConfig(
        embedding_dimension=8,
        context_length=context_length,
        stages=[
            StageConfig(
                attention_config=[
                    AttentionConfig(
                        context_length=context_length,
                        embedding_dimension=8,
                        num_heads=2,
                        attention_type=CausalMultiHeadAttention,
                        qk_positional_embedding=(
                            PositionalEmbeddingConfig(
                                positional_embedding_type=RotaryPE
                            )
                            if position_type is RotaryPE
                            else None
                        ),
                    )
                ],
                ffn_config=FeedForwardConfig(
                    embedding_dimension=8,
                    intermediate_dimension=16,
                    ffn_type=FeedForward,
                ),
            )
        ],
        vocab_size=10,
        positional_embedding=None if position_type is RotaryPE else position_type,
    )


class FakeTokenizer:
    pad_token = None
    eos_token = "<eos>"
    eos_token_id = None
    padding_side = None

    def __call__(self, prompts, return_tensors, padding):
        assert return_tensors == "pt"
        assert padding
        self.seen_pad_token = self.pad_token
        self.seen_padding_side = self.padding_side
        return SimpleNamespace(
            input_ids=torch.tensor([[0, 0, 2], [3, 4, 5]]),
            attention_mask=torch.tensor([[0, 0, 1], [1, 1, 1]]),
        )

    def decode(self, output_ids, skip_special_tokens):
        assert skip_special_tokens
        return " ".join(str(token) for token in output_ids.tolist())

    def batch_decode(self, output_ids, skip_special_tokens):
        return [self.decode(row, skip_special_tokens) for row in output_ids]


class ScriptedModel(nn.Module):
    def __init__(self, generated_token_ids, context_length=4):
        super().__init__()
        self.context_length = context_length
        self.generated_token_ids = generated_token_ids
        self.inputs = []
        self.attention_masks = []
        self.num_loops = []

    def forward(self, x, attention_mask=None, *, last_token_only=False, num_loops=None):
        next_token_ids = torch.tensor(
            self.generated_token_ids[len(self.inputs)], device=x.device
        )
        self.inputs.append(x.clone())
        self.attention_masks.append(
            None if attention_mask is None else attention_mask.clone()
        )
        self.num_loops.append(num_loops)
        output_length = 1 if last_token_only else x.size(1)
        logits = torch.full(
            (x.size(0), output_length, 10), float("-inf"), device=x.device
        )
        logits[:, -1].scatter_(1, next_token_ids[:, None], 0)
        return logits, None, None


@pytest.mark.parametrize("stream", [False, True])
def test_prompt_extends_and_crops_input_and_padding_mask(stream, capsys):
    tokenizer = FakeTokenizer()
    model = ScriptedModel([[1, 1], [1, 1]], context_length=3)
    pipeline = TextGenerationPipeline(model, tokenizer)

    outputs = pipeline.prompt(
        ["short", "longer"], max_new_tokens=2, temperature=0, stream=stream
    )

    assert outputs == ["0 0 2 1 1", "3 4 5 1 1"]
    assert tokenizer.seen_pad_token == tokenizer.eos_token
    assert tokenizer.seen_padding_side == "left"
    assert tokenizer.pad_token is None
    assert tokenizer.padding_side is None
    assert torch.equal(model.inputs[0], torch.tensor([[0, 0, 2], [3, 4, 5]]))
    assert torch.equal(model.inputs[1], torch.tensor([[0, 2, 1], [4, 5, 1]]))
    assert torch.equal(model.attention_masks[0], torch.tensor([[0, 0, 1], [1, 1, 1]]))
    assert torch.equal(model.attention_masks[1], torch.tensor([[0, 1, 1], [1, 1, 1]]))
    assert capsys.readouterr().out == (" 1 1\n" if stream else "")


def test_prompt_streaming_buffers_split_utf8_characters(capsys):
    # Byte-level tokenizer: prompt "hi" ([1]), emoji "😀" split across [2, 3, 4], "!" ([5]).
    token_bytes = {1: b"hi", 2: b"\xf0", 3: b"\x9f\x98", 4: b"\x80", 5: b"!"}

    class ByteTokenizer(FakeTokenizer):
        def __call__(self, prompts, return_tensors, padding):
            return SimpleNamespace(
                input_ids=torch.tensor([[1]]),
                attention_mask=torch.tensor([[1]]),
            )

        def decode(self, output_ids, skip_special_tokens):
            raw = b"".join(token_bytes[token] for token in output_ids.tolist())
            return raw.decode("utf-8", errors="replace")

    model = ScriptedModel([[2], [3], [4], [5]], context_length=8)
    pipeline = TextGenerationPipeline(model, ByteTokenizer())

    output = pipeline.prompt("hi", max_new_tokens=4, temperature=0, stream=True)

    assert output == "hi😀!"
    assert capsys.readouterr().out == "😀!\n"


def test_prompt_streaming_flushes_trailing_incomplete_utf8(capsys):
    token_bytes = {1: b"hi", 2: b"\xf0"}

    class ByteTokenizer(FakeTokenizer):
        def __call__(self, prompts, return_tensors, padding):
            return SimpleNamespace(
                input_ids=torch.tensor([[1]]),
                attention_mask=torch.tensor([[1]]),
            )

        def decode(self, output_ids, skip_special_tokens):
            raw = b"".join(token_bytes[token] for token in output_ids.tolist())
            return raw.decode("utf-8", errors="replace")

    model = ScriptedModel([[2]], context_length=8)
    pipeline = TextGenerationPipeline(model, ByteTokenizer())

    output = pipeline.prompt("hi", max_new_tokens=1, temperature=0, stream=True)

    assert output == "hi\ufffd"
    assert capsys.readouterr().out == "\ufffd\n"


def test_prompt_streaming_trims_window_across_long_sequences_and_utf8(capsys):
    # Prompt exceeds the 32-token decode window; generated tokens cross multiple
    # window trims including a 3-token UTF-8 emoji right across a trim boundary.
    token_bytes = {1: b"a", 2: b"\xf0", 3: b"\x9f\x98", 4: b"\x80", 5: b"!"}
    max_decoded_len = 0

    class TrackingByteTokenizer(FakeTokenizer):
        def __call__(self, prompts, return_tensors, padding):
            return SimpleNamespace(
                input_ids=torch.ones((1, 40), dtype=torch.long),
                attention_mask=torch.ones((1, 40), dtype=torch.long),
            )

        def decode(self, output_ids, skip_special_tokens):
            nonlocal max_decoded_len
            max_decoded_len = max(max_decoded_len, len(output_ids))
            raw = b"".join(token_bytes[token] for token in output_ids.tolist())
            return raw.decode("utf-8", errors="replace")

        def batch_decode(self, output_ids, skip_special_tokens):
            return [
                b"".join(token_bytes[t] for t in row.tolist()).decode(
                    "utf-8", errors="replace"
                )
                for row in output_ids
            ]

    generated = [[1]] * 30 + [[2], [3], [4], [5]] + [[1]] * 35
    model = ScriptedModel(generated, context_length=128)
    pipeline = TextGenerationPipeline(model, TrackingByteTokenizer())

    output = pipeline.prompt(
        "a" * 40, max_new_tokens=len(generated), temperature=0, stream=True
    )

    expected_streamed = ("a" * 30) + "😀!" + ("a" * 35)
    assert output == ("a" * 40) + expected_streamed
    assert capsys.readouterr().out == f"{expected_streamed}\n"
    assert max_decoded_len <= 36


def test_prompt_restores_tokenizer_state_on_error():
    class FailingTokenizer(FakeTokenizer):
        padding_side = "right"

        def __call__(self, prompts, return_tensors, padding):
            raise RuntimeError("boom")

    tokenizer = FailingTokenizer()
    pipeline = TextGenerationPipeline(ScriptedModel([]), tokenizer)

    with pytest.raises(RuntimeError, match="boom"):
        pipeline.prompt("hi", max_new_tokens=1)

    assert tokenizer.pad_token is None
    assert tokenizer.padding_side == "right"


def test_prompt_omits_all_ones_attention_mask_for_unpadded_inputs():
    class UnpaddedTokenizer(FakeTokenizer):
        def __call__(self, prompts, return_tensors, padding):
            return SimpleNamespace(
                input_ids=torch.tensor([[1, 2, 3]]),
                attention_mask=torch.tensor([[1, 1, 1]]),
            )

    model = ScriptedModel([[4], [5]], context_length=6)
    pipeline = TextGenerationPipeline(model, UnpaddedTokenizer())

    pipeline.prompt("hello", max_new_tokens=2, temperature=0)

    assert model.attention_masks == [None, None]


@pytest.mark.parametrize(
    ("position_type", "compile_model"),
    [(None, False), (AbsolutePE, False), (LearnablePE, False), (RotaryPE, True)],
)
def test_generation_matches_full_context_recomputation(position_type, compile_model):
    torch.manual_seed(17)
    model = Transformer(build_config(position_type=position_type)).eval()
    input_ids = torch.tensor([[0, 2, 3], [4, 5, 6]])
    attention_mask = torch.tensor([[0, 1, 1], [1, 1, 1]])
    expected_tokens = []
    sequence = input_ids
    mask = attention_mask
    with torch.no_grad():
        for _ in range(5):
            logits, _, _ = model(sequence[:, -4:], attention_mask=mask[:, -4:])
            next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
            expected_tokens.append(next_token)
            sequence = torch.cat((sequence, next_token), dim=1)
            mask = torch.cat((mask, torch.ones(2, 1, dtype=mask.dtype)), dim=1)

    input_lengths = []

    def record_input(_model, inputs):
        assert not torch.is_grad_enabled()
        input_lengths.append(inputs[0].size(1))

    if compile_model:
        model = torch.compile(model, backend="eager", fullgraph=True)
    handle = model.register_forward_pre_hook(record_input)
    pipeline = TextGenerationPipeline(model, tokenizer=None)
    generated = list(
        pipeline.generate(
            input_ids, attention_mask=attention_mask, max_new_tokens=5, temperature=0
        )
    )
    handle.remove()

    assert input_lengths == [3, 4, 4, 4, 4]
    torch.testing.assert_close(
        torch.cat(generated, dim=1), torch.cat(expected_tokens, dim=1)
    )


def test_top_p_sampling_keeps_the_token_that_crosses_the_threshold():
    torch.manual_seed(0)
    # softmax([4, 3, 2]) ~= [0.665, 0.245, 0.090]; top_p=0.7 keeps {0, 1} and drops 2.
    logits = torch.tensor([[4.0, 3.0, 2.0]]).expand(500, -1)

    tokens = TextGenerationPipeline._sample_next_token(
        logits=logits,
        temperature=1.0,
        top_k=3,
        top_p=0.7,
    )

    counts = torch.bincount(tokens.flatten(), minlength=3)
    assert counts[0] > 0
    assert counts[1] > 0
    assert counts[2] == 0


def test_gumbel_max_sampling_matches_softmax_distribution():
    torch.manual_seed(0)
    base_logits = torch.tensor([[1.0, 2.0, 0.5, -1.0]])
    expected = torch.softmax(base_logits / 0.8, dim=-1)[0]

    tokens = TextGenerationPipeline._sample_next_token(
        logits=base_logits.expand(20_000, -1),
        temperature=0.8,
        top_k=None,
        top_p=None,
    )

    empirical = torch.bincount(tokens.flatten(), minlength=4).float() / 20_000
    torch.testing.assert_close(empirical, expected, atol=0.02, rtol=0)


@pytest.mark.parametrize(
    ("top_k", "top_p"),
    [(None, None), (2, 0.9)],
)
def test_sample_next_token_handles_float16_low_temperature(top_k, top_p):
    logits = torch.tensor([[100.0, 99.0, 98.0]], dtype=torch.float16)

    token = TextGenerationPipeline._sample_next_token(
        logits=logits,
        temperature=0.001,
        top_k=top_k,
        top_p=top_p,
    )

    assert token.item() == 0


@pytest.mark.parametrize(
    ("tokenizer", "eos_token_id", "expected"),
    [
        (SimpleNamespace(eos_token_id=2), None, [3, 2]),
        (None, [2, 3], [3]),
        (None, None, [3, 2, 5]),
    ],
)
def test_generation_stops_at_eos_or_token_limit(tokenizer, eos_token_id, expected):
    model = ScriptedModel([[3], [2], [5]])
    pipeline = TextGenerationPipeline(model, tokenizer)
    generated = list(
        pipeline.generate(
            torch.tensor([[1]]),
            max_new_tokens=3,
            temperature=0,
            eos_token_id=eos_token_id,
        )
    )

    assert torch.equal(torch.cat(generated, dim=1), torch.tensor([expected]))
    assert len(model.inputs) == len(expected)


def test_generate_repeats_eos_for_finished_batch_rows():
    model = ScriptedModel([[2, 4], [7, 5], [8, 2]])
    pipeline = TextGenerationPipeline(model, tokenizer=None)
    generated = list(
        pipeline.generate(
            torch.tensor([[1, 1], [1, 1]]),
            max_new_tokens=5,
            temperature=0,
            eos_token_id=2,
        )
    )

    assert torch.equal(
        torch.cat(generated, dim=1), torch.tensor([[2, 2, 2], [4, 5, 2]])
    )
    assert len(model.inputs) == 3


def test_generate_passes_num_loops_to_the_model():
    model = ScriptedModel([[1], [1]])
    pipeline = TextGenerationPipeline(model, tokenizer=None)

    list(
        pipeline.generate(
            torch.tensor([[1]]), max_new_tokens=2, temperature=0, num_loops=3
        )
    )

    assert model.num_loops == [3, 3]


def test_prompt_with_zero_new_tokens_returns_input():
    pipeline = TextGenerationPipeline(ScriptedModel([]), FakeTokenizer())

    assert pipeline.prompt(["short", "longer"], max_new_tokens=0) == ["0 0 2", "3 4 5"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": -1},
        {"top_k": 0},
        {"top_p": 0},
        {"max_new_tokens": -1},
        {"attention_mask": torch.ones(1, 2)},
    ],
)
def test_generation_rejects_invalid_inputs(kwargs):
    pipeline = TextGenerationPipeline(ScriptedModel([[1]]), tokenizer=None)

    with pytest.raises(ValueError):
        list(pipeline.generate(torch.tensor([[1]]), **kwargs))


@pytest.mark.parametrize(
    ("example", "weights_file", "max_new_tokens", "chat"),
    [
        ("gpt2.py", "gpt2_weights.pth", 200, False),
        ("llama2.py", "llama2_weights.pth", 100, True),
        ("qwen3.py", "qwen3_0_6b_weights.pth", 4096, True),
    ],
)
def test_example_entry_point_runs_generation(
    example, weights_file, max_new_tokens, chat, tmp_path, monkeypatch
):
    example_path = Path(__file__).resolve().parents[1] / "examples" / example
    torch.save(Transformer(build_config()).state_dict(), tmp_path / weights_file)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(TransformerConfig, "from_yml", lambda _path: build_config())
    monkeypatch.setattr(torch, "compile", lambda model, **_kwargs: model)
    monkeypatch.setattr(
        AutoTokenizer, "from_pretrained", lambda *_args, **_kwargs: FakeTokenizer()
    )
    monkeypatch.setattr(
        GenerationConfig,
        "from_pretrained",
        lambda *_args, **_kwargs: SimpleNamespace(
            temperature=0.7, top_k=3, top_p=0.9, eos_token_id=[2, 3]
        ),
    )
    calls = []

    def prompt(pipeline, prompts, **kwargs):
        assert not pipeline.model.training
        calls.append((prompts, kwargs))
        return "generated"

    monkeypatch.setattr(TextGenerationPipeline, "prompt", prompt)
    runpy.run_path(str(example_path), run_name="__main__")

    assert len(calls) == 1
    prompts, options = calls[0]
    assert prompts == (
        [{"role": "user", "content": "Who is Claude Shannon?"}]
        if chat
        else "Claude Shannon, the"
    )
    assert options["max_new_tokens"] == max_new_tokens
    assert options.get("apply_chat_template", False) == chat
    assert options["stream"] and options["debug"]
    if example == "qwen3.py":
        assert options["top_k"] == 3
        assert options["top_p"] == 0.9
        assert options["eos_token_id"] == [2, 3]
