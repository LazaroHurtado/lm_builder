## Description
This project provides reusable transformer building blocks for training language
models, including grouped-query attention, mixture-of-experts layers, and
positional embeddings.

## Getting started

Install the dependencies and run the TinyStories training example:

```zsh
$ uv sync
$ source ./.venv/bin/activate
$ python3 ./examples/train_tinystories.py
```

The GPT-2, Llama 2, and Qwen 3 example scripts convert pretrained checkpoints
to this framework's parameter names and generate text.

### Example text generation

`TextGenerationPipeline` supports prompts, chat templates, streaming, temperature,
top-k and top-p sampling, and EOS stopping. Generation recomputes the full context
for each new token, cropping inputs and padding masks to `model.context_length`.
The model's training forward path remains stateless.

```python
from lm_builder import TextGenerationPipeline

model.eval()
pipeline = TextGenerationPipeline(model, tokenizer)
output = pipeline.prompt("Hello", max_new_tokens=20, temperature=0)
```

### Stages and looped blocks

A model is a list of `stages`. Each stage is a run of consecutive transformer
layers with its own `attention_config` and `ffn_config`, and can repeat those
layers with shared weights:

```yaml
context_length: 4096
embedding_dimension: 1024
vocab_size: 50257
stages:
  - num_layers: 2                     # prelude
    attention_config: &attention
      num_heads: 16
      qk_positional_embedding:
        type: RotaryPE
      norm:
        type: RMSNorm
      pattern:
        - type: CausalMultiHeadAttention
    ffn_config: &ffn
      type: FeedForward
      intermediate_dimension: 4096
      activation_fn: SiLU
      norm:
        type: RMSNorm
  - num_layers: 8                     # looped core
    num_loops: 4
    injection:
      type: LerpInjection
      init: 0.5
    attention_config: *attention
    ffn_config:
      <<: *ffn
      type: MixtureOfExperts
      num_experts: 8
      top_k: 2
  - num_layers: 2                     # coda
    attention_config: *attention
    ffn_config: *ffn
```

This stores 12 layers and runs 2 + 8 × 4 + 2 = 36 per forward pass. Share
settings between stages with YAML anchors (`&`), aliases (`*`), and merge keys
(`<<`). A merge key replaces nested mappings instead of merging them.

A stage runs its layers `num_loops` times (default `1`). Before every pass, the
optional `injection` mixes the stage's input back into the running state:
`LerpInjection` computes `w * stage_input + (1 - w) * state` with one learned
`w = sigmoid(logit)` that starts at `init`. With `norm_between_loops: true`, the
model's final `norm` is applied between passes. Looping adds no layers, so
checkpoint keys stay `blocks.{i}`, plus `injections.{stage}.*` for injection
parameters.

Override the looped stage's count at runtime with
`model(input_ids, num_loops=8)` or `pipeline.prompt(..., num_loops=8)`. This
requires exactly one stage with `num_loops` greater than one. Under
`torch.compile`, each distinct value compiles its own graph. MoE routing loss
averages every MoE call, so a looped MoE layer counts once per pass.

### Attention layer patterns

Place attention implementations and their overrides in a stage's
`attention_config.pattern`.
Every non-container option on `attention_config` is inherited as a shared
default, and every pattern entry must declare its own `type`. A `ratio` is
required when there is more than one entry; it contains one positive integer per
entry:

```yaml
context_length: 16384
embedding_dimension: 4096
stages:
  - num_layers: 28
    attention_config:
      qk_positional_embedding:
        type: RotaryPE
        base: 10000.0
      num_heads: 32
      norm:
        type: RMSNorm
        eps: 1.0e-5
      qk_norm:
        type: RMSNorm
        eps: 1.0e-6
      ratio: [5, 2]
      pattern:
        - type: GroupedQueryAttention
          kv_heads: 8
          window_size: 4096
        - type: CausalMultiHeadAttention
          window_size: null
```

This repeats five windowed grouped-query layers followed by two full causal
layers. The stage's `num_layers` must be divisible by the sum of `ratio`, and
each stage resolves its own pattern. A single entry does not require `ratio`.
`TransformerConfig` injects the top-level `context_length` and
`embedding_dimension` into every resolved attention config, and injects
`embedding_dimension` into every feed-forward config. Loading this schema
through `TransformerConfig.from_yml()` returns a `TransformerConfig` whose
`attention_config` holds an independent `AttentionConfig` for every
transformer layer. Each layer inherits the stage's `qk_positional_embedding`
(and can override fields or set `qk_positional_embedding: null` for NoPE
layers). Positional embedding fields other than `type` are stored as constructor
keyword arguments. `Transformer` builds one shared positional embedding instance
per unique `(config, head_dim)` combination.

`norm` configures residual-stream normalization before attention (and `ffn_config.norm`
before the feed-forward network). Optional `post_norm` on `attention_config` or
`ffn_config` enables sandwich normalization, normalizing each sublayer's output
before adding it back to the residual stream. Optional `qk_norm` builds independent
query and key normalizers over each head's `head_dim`. They run after head shaping
and before positional embeddings and GQA/MQA key-value head sharing. Values are not
normalized. Omit `qk_norm` or `post_norm` to preserve the original behavior and
parameter layout.

Q/K positional embeddings use a two-phase interface. `Transformer.forward()`
calls `prepare()` once per unique positional embedding instance and shares the
prepared position data across all layers using it. The configured embedding is
bound to each attention module during construction, so layer `forward()` calls
receive only that prepared position data. Each layer then calls `apply_qk()` to
transform its own query and key tensors. RoPE therefore computes its cosines and
sines once per unique RoPE configuration per model forward without storing
mutable position tables. `RotaryPE` also supports built-in YaRN context scaling
via `scaling_factor` (default `1.0`), with optional `original_context_length`
(defaults to `context_length / scaling_factor`), `beta_slow`, `beta_fast`, and
`attention_factor` overrides.

### Tied input and output embeddings

Set `tie_word_embeddings: true` at the model level to share the token embedding
weight with the language-model output projection:

```yaml
embedding_dimension: 4096
vocab_size: 32000
tie_word_embeddings: true
```

Both modules reference the same `Parameter`, so gradients and optimizer updates
remain shared. The LM-head bias (`lm_head_bias`), when enabled, remains
independent. The option defaults to `false`.

### Mixture-of-experts feed-forward layers

Select `MixtureOfExperts` as a stage's feed-forward type and configure one or
more experts per token:

```yaml
ffn_config:
  type: MixtureOfExperts
  intermediate_dimension: 14336
  activation_fn: SiLU
  num_experts: 8
  top_k: 2
  num_shared_experts: 1
```

`num_experts` must be positive and `top_k` must be between `1` and
`num_experts`. `num_shared_experts` defaults to `0` and must be a non-negative
integer. When enabled, the MoE adds one always-active feed-forward network whose
intermediate width is `intermediate_dimension * num_shared_experts`. Shared
expert output is added to routed expert output and does not participate in
routing or routing loss.

Transformer forward passes return cross-entropy and the mean routing loss
across MoE layers separately. Cross-entropy is available when targets are
provided. Routing loss is computed in training mode and is `None` in evaluation
mode. Combine the losses with a coefficient chosen for the training run:

```python
logits, cross_entropy_loss, routing_loss = model(input_ids, targets)
loss = cross_entropy_loss
if routing_loss is not None:
    loss = loss + 0.01 * routing_loss
```

Top-1 routing depends on this auxiliary loss because its selected expert weight
is always one and therefore receives no routing gradient from cross-entropy.

`GroupedExperts`, defined alongside `MixtureOfExperts`, owns the stacked
routed-expert parameters. Its forward method sorts token assignments once, skips
empty experts, evaluates each active expert's contiguous slice with
`torch.nn.functional.linear`, and accumulates directly into the output tensor.
This remains computationally sparse: it executes exactly `tokens * top_k`
assignments rather than evaluating every expert for every token. It supports the
dtypes, dimensions, and devices supported by the underlying linear operations.

Because per-expert token counts are data-dependent, compile MoE models with
`torch.compile(model, fullgraph=False)`. Routed activation modules must remain
stateless.

### Todo

- Add tests
- Attention
    - ~~multi-headed attention~~
    - ~~grouped-query attention~~
    - ~~sliding window attention~~
- ~~Mixture of experts~~
- Positional embedding
    - ~~absolute p.e.~~
    - ~~rotary p.e.~~
- Examples
    - ~~gpt2~~
    - ~~llama 1/2~~
    - mistral
    - mixtral