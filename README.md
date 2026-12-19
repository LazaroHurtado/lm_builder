# lm_builder

Build, train, and run transformer language models in PyTorch. Define your
architecture in YAML or typed Python, or start from a [model recipe](#example-models).

## Core features

- **Attention:** causal and bidirectional multi-head attention, grouped-query
  (GQA), multi-query (MQA), and sliding windows.
- **Feed-forward networks (FFNs):** classic MLPs, gated FFNs such as SwiGLU, and
  sparse mixture-of-experts (MoE) with optional shared experts.
- **Stages and residuals:** independent attention and FFN patterns, shared-weight
  loops, and a choice of additive or [attention residuals](lm_builder/residuals/attention.py).
  Additive loops also support learned input injection.
- **Positions and normalization:** learned or sinusoidal embeddings, rotary
  embeddings (RoPE) with YaRN scaling, token embedding norms, pre/post norms,
  and per-head Q/K and V norms.
- **Generation:** [TextGenerationPipeline](lm_builder/text_generation_pipeline.py)
  supports batched prompts, chat templates, streaming, and top-k/top-p sampling.

## Quickstart

From the repository root, run `uv sync --frozen --group dev` with
[uv](https://docs.astral.sh/uv/) and Python 3.11. This example runs one
training step on CPU without downloading a dataset or pretrained weights.

Save as **`tiny.yml`**:

```yaml
vocab_size: 256
context_length: 128
embedding_dimension: 64
positional_embedding: {type: LearnablePE}
norm: {type: RMSNorm, normalized_shape: 64}
stages:
  - num_layers: 6
    num_loops: 2
    attention:
      - type: GroupedQueryAttention
        num_heads: 4
        kv_heads: 2
        window_size: 8
        repeat: 2
      - {type: CausalMultiHeadAttention, num_heads: 4}
    ffn:
      - {type: FeedForward, intermediate_dimension: 128, activation_fn: SiLU}
      - type: MixtureOfExperts
        intermediate_dimension: 128
        num_experts: 4
        top_k: 2
```

**`repeat` reuses settings; `num_loops` reuses weights.** Attention cycles
through local, local, full. FFNs alternate between dense and MoE. Running
the six blocks twice gives 12 block calls with six sets of weights.

Use one mapping for a uniform `attention` or `ffn`, or a list for a pattern.
`num_layers` must be divisible by each pattern's total `repeat` count.
Both `repeat` and `num_loops` default to `1`.

Save as **`demo.py`** and run `uv run python demo.py`:

```python
import torch

from lm_builder.transformer import Transformer, TransformerConfig

config = TransformerConfig.from_yml("tiny.yml")
model = Transformer(config)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

tokens = torch.randint(config.output_vocab_size, (2, 17))
inputs, targets = tokens[:, :-1], tokens[:, 1:]
logits, cross_entropy, routing_loss = model(inputs, targets=targets)

loss = cross_entropy
if routing_loss is not None:
    loss = loss + 0.01 * routing_loss
loss.backward()
optimizer.step()
print(logits.shape)  # torch.Size([2, 16, 256])
```

The model expects shifted targets. Use `-1` to exclude padded targets from
cross-entropy. The auxiliary routing loss is returned separately and is `None`
in evaluation mode or without MoE layers.

To edit before building, use `spec = TransformerSpec.from_yml("tiny.yml")`
from `lm_builder.transformer`, change `spec.stages`, then call `spec.resolve()`.
Activations and normalizers are discovered from PyTorch. Explicit `LayerNorm`
and `RMSNorm` configs require `normalized_shape`.

`token_embedding.norm` runs after token lookup, before positions and dropout.
Each attention entry can set `v_norm` independently of `qk_norm`. For weightless
value normalization, use `RMSNorm` with `normalized_shape` equal to the head
dimension and `elementwise_affine: false`. Both options are off by default.

## Example models

| Architecture | Highlights | Example |
|---|---|---|
| [GPT-2 XL](examples/gpt2_xl.yml) | Learned positions, GELU, tied embeddings | [Generate text](examples/gpt2.py) |
| [Llama 2 7B Chat](examples/llama2_7b_chat.yml) | RoPE, RMSNorm, SwiGLU | [Chat](examples/llama2.py) |
| [Qwen3 0.6B](examples/qwen3_0_6b.yml) | Grouped-query attention, Q/K normalization | [Chat](examples/qwen3.py) |
| [TinyStories 720M](examples/tinystories_720m.yml) | Sparse MoE with a shared expert | [Train from scratch](examples/train_tinystories.py) |

The generation scripts download and convert Hugging Face weights on first run.
Qwen and Llama require Accelerate, e.g. `uv run --with accelerate python examples/qwen3.py`.
Llama 2 also requires [model access](https://huggingface.co/meta-llama/Llama-2-7b-chat-hf)
and `uv run hf auth login`.

[MIT License](LICENSE)
