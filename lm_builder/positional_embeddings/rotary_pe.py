import math
from typing import Optional

import torch


class RotaryPE:
    # For rotary positional embedding, we take chunks of two from the
    # token embeddings and apply a rotation.

    def __init__(  # pylint: disable=too-many-arguments
        self,
        embedding_dim: int,
        context_len: int,
        base: float = 10_000.0,
        *,
        scaling_factor: float = 1.0,
        original_context_length: Optional[float] = None,
        beta_slow: float = 1.0,
        beta_fast: float = 32.0,
        attention_factor: Optional[float] = None,
    ):
        if embedding_dim <= 0 or embedding_dim % 2 != 0:
            raise ValueError(
                "Embedding dimension must be even and positive for RotaryPE."
            )

        self.embedding_dim = embedding_dim
        self.context_len = context_len
        self.base = base
        self.scaling_factor = scaling_factor
        self.original_context_length = (
            context_len / scaling_factor
            if original_context_length is None
            else original_context_length
        )
        self.beta_slow = beta_slow
        self.beta_fast = beta_fast
        if attention_factor is not None:
            self.attention_factor = attention_factor
        elif scaling_factor > 1.0:
            self.attention_factor = 0.1 * math.log(scaling_factor) + 1.0
        else:
            self.attention_factor = 1.0

        power = (
            torch.arange(
                0,
                self.embedding_dim,
                step=2,
                device="cpu",
                dtype=torch.float32,
            )
            / self.embedding_dim
        )
        inv_freq = 1.0 / (self.base**power)
        if scaling_factor > 1.0:
            inv_freq = self._apply_yarn_scaling(inv_freq)
        self.inv_freq = inv_freq

    def _yarn_boundary_dim(self, rotations: float) -> float:
        wavelength = self.original_context_length / rotations
        return (
            self.embedding_dim
            * math.log(wavelength / (2 * math.pi))
            / (2 * math.log(self.base))
        )

    def _apply_yarn_scaling(self, inv_freq: torch.Tensor) -> torch.Tensor:
        low = max(math.floor(self._yarn_boundary_dim(self.beta_fast)), 0)
        high = min(
            math.ceil(self._yarn_boundary_dim(self.beta_slow)),
            self.embedding_dim - 1,
        )

        dims = torch.arange(self.embedding_dim // 2, device="cpu", dtype=torch.float32)
        ramp = ((dims - low) / max(high - low, 1e-3)).clamp(0.0, 1.0)
        
        return torch.lerp(inv_freq, inv_freq / self.scaling_factor, ramp)

    @torch.no_grad()
    def prepare(self, x: torch.Tensor, position_ids: torch.Tensor):
        assert (
            x.device.type != "meta" and position_ids.device.type != "meta"
        ), "RotaryPE does not support meta tensors."

        inv_freq = self.inv_freq.to(device=x.device, dtype=torch.float32)
        with torch.autocast(device_type=x.device.type, enabled=False):
            freqs = (
                position_ids.to(device=x.device, dtype=torch.float32).unsqueeze(-1)
                * inv_freq
            )
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
            if self.attention_factor != 1.0:
                cos = cos * self.attention_factor
                sin = sin * self.attention_factor

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    @staticmethod
    def rotate_half(x: torch.Tensor):
        # Helper function to rotate the last dimension of x by half. This differs
        # from the math notation in the RoPE paper, which uses pairs [(x_1, x_2), (x_3, x_4)],
        # but it is equivalent.
        # Example:
        #   Assume we have a tensor x with shape (B, T, C) where C=4
        #   [[1.0, 2.0, 3.0, 4.0]]
        #   We want to split this tensor into two halves:
        #   first half:  [1.0, 2.0]
        #   second half: [3.0, 4.0]
        #   Then we want to rotate these halves such that:
        #   rotated: [-2.0, -3.0, 0.0, 1.0]
        #   This is equivalent to taking the negative of the odd indices
        #   and swapping them with the even indices.
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    @staticmethod
    def apply_qk(
        q: torch.Tensor,
        k: torch.Tensor,
        position_data,
        unsqueeze_dim=1,
    ):
        cos, sin = position_data
        cos = cos.unsqueeze(unsqueeze_dim).to(dtype=q.dtype)
        sin = sin.unsqueeze(unsqueeze_dim).to(dtype=q.dtype)
        q_embed = (q * cos) + (RotaryPE.rotate_half(q) * sin)
        k_embed = (k * cos) + (RotaryPE.rotate_half(k) * sin)
        return q_embed, k_embed
