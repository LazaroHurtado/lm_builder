import time

import torch
import torch.nn.functional as F

from .transformer import Transformer
from .utils import is_positive_integer


class TextGenerationPipeline:
    def __init__(self, model: Transformer, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @staticmethod
    def _sample_next_token(logits, temperature, top_k, top_p):
        if temperature == 0:
            return torch.argmax(logits, dim=-1, keepdim=True)

        logits = logits.float()
        logits = (logits - logits.amax(dim=-1, keepdim=True)) / temperature
        candidate_ids = None
        if top_k is not None:
            logits, candidate_ids = torch.topk(
                logits, min(top_k, logits.size(-1)), dim=-1
            )
        elif top_p is not None:
            logits, candidate_ids = logits.sort(dim=-1, descending=True)

        if top_p is not None:
            probabilities = F.softmax(logits, dim=-1)
            remove = probabilities.cumsum(dim=-1) - probabilities >= top_p
            logits = logits.masked_fill(remove, float("-inf"))

        # Gumbel-max trick to sample without computing the full softmax distribution and inverse CDF
        gumbel_noise = (
            -torch.empty_like(logits)
            .exponential_(1)
            .clamp_min_(torch.finfo(logits.dtype).tiny)
            .log()
        )
        sampled_index = torch.argmax(logits + gumbel_noise, dim=-1, keepdim=True)

        if candidate_ids is None:
            return sampled_index
        return candidate_ids.gather(dim=-1, index=sampled_index)

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        top_k=None,
        top_p=None,
        max_new_tokens=20,
        temperature=1.0,
        attention_mask=None,
        eos_token_id=None,
        *,
        num_loops=None,
    ):
        if not temperature >= 0:
            raise ValueError("Temperature must be non-negative.")
        if top_p is not None and not 0 < top_p <= 1:
            raise ValueError("top_p must be between 0 and 1.")
        if top_k is not None and not is_positive_integer(top_k):
            raise ValueError("top_k must be a positive integer.")
        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
            or max_new_tokens < 0
        ):
            raise ValueError("max_new_tokens must be a non-negative integer.")
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("Input IDs must have a non-empty 2D sequence shape.")

        full_sequence = input_ids
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("Attention mask must match the input IDs shape.")
            attention_mask = attention_mask.to(input_ids.device)

        if eos_token_id is None and self.tokenizer is not None:
            eos_token_id = self.tokenizer.eos_token_id
        eos_token_ids = (
            torch.as_tensor(eos_token_id, device=input_ids.device).flatten()
            if eos_token_id is not None
            else None
        )
        if eos_token_ids is not None and eos_token_ids.numel() == 0:
            raise ValueError("eos_token_id must contain at least one token ID.")
        finished = torch.zeros(
            input_ids.size(0), dtype=torch.bool, device=input_ids.device
        )

        for _ in range(max_new_tokens):
            model_input = full_sequence[:, -self.model.context_length :]
            model_attention_mask = (
                attention_mask[:, -model_input.size(1) :]
                if attention_mask is not None
                else None
            )

            logits, _, _ = self.model(
                model_input,
                attention_mask=model_attention_mask,
                last_token_only=True,
                num_loops=num_loops,
            )
            next_id = self._sample_next_token(
                logits[:, -1, :], temperature, top_k, top_p
            )

            if eos_token_ids is not None:
                next_id = torch.where(finished[:, None], eos_token_ids[0], next_id)
                finished |= (next_id == eos_token_ids).any(dim=-1)

            full_sequence = torch.cat((full_sequence, next_id), dim=1)
            if attention_mask is not None:
                attention_mask = torch.cat(
                    (
                        attention_mask,
                        attention_mask.new_ones((next_id.size(0), 1)),
                    ),
                    dim=1,
                )

            yield next_id
            if eos_token_ids is not None and finished.all():
                break

    def _tokenize_prompts(self, prompts, apply_chat_template):
        if isinstance(prompts, str):
            prompts = [prompts]
        if apply_chat_template:
            prompts = self.tokenizer.apply_chat_template(
                prompts, add_generation_prompt=True, tokenize=False
            )

        original_pad_token = self.tokenizer.pad_token
        original_padding_side = self.tokenizer.padding_side
        try:
            if original_pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "left"
            return self.tokenizer(prompts, return_tensors="pt", padding=True)
        finally:
            if original_pad_token is None:
                self.tokenizer.pad_token = original_pad_token
            self.tokenizer.padding_side = original_padding_side

    def _stream_tokens(self, input_ids, next_token_ids, window_limit=32):
        chunks = [input_ids]
        window = input_ids[0, -window_limit:].tolist()
        current_text = self.tokenizer.decode(
            torch.tensor(window), skip_special_tokens=True
        )
        printed_len = len(current_text)
        last_print_idx = len(window)

        for next_id in next_token_ids:
            chunks.append(next_id)
            window.append(next_id[0, 0].item())
            current_text = self.tokenizer.decode(
                torch.tensor(window), skip_special_tokens=True
            )

            if not current_text.endswith("\ufffd"):
                delta = current_text[printed_len:]
                if delta:
                    print(delta, end="", flush=True)
                    printed_len = len(current_text)
                    if len(window) >= window_limit:
                        window = window[last_print_idx:]
                        current_text = self.tokenizer.decode(
                            torch.tensor(window), skip_special_tokens=True
                        )
                        printed_len = len(current_text)
                    last_print_idx = len(window)

        print(current_text[printed_len:], flush=True)
        return torch.cat(chunks, dim=1)

    def prompt(
        self,
        prompts,
        apply_chat_template=False,
        stream=False,
        debug=False,
        device="cpu",
        **kwargs,
    ):
        # Tokenize
        tokenized_prompts = self._tokenize_prompts(prompts, apply_chat_template)
        input_ids = tokenized_prompts.input_ids.to(device)
        attention_mask = (
            None
            if tokenized_prompts.attention_mask.all()
            else tokenized_prompts.attention_mask.to(device)
        )

        # Generate
        start = time.monotonic()
        next_token_ids = self.generate(
            input_ids, attention_mask=attention_mask, **kwargs
        )

        # Print
        if stream:
            output_ids = self._stream_tokens(input_ids, next_token_ids)
        else:
            output_ids = torch.cat([input_ids, *next_token_ids], dim=1)

        if debug:
            print(f"Generation took {time.monotonic() - start:.2f} seconds")

        outputs = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        return outputs[0] if len(outputs) == 1 else outputs
