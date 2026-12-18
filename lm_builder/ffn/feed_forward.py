from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn

if TYPE_CHECKING:
    from .config import FeedForwardConfig


class FeedForward(nn.Module):
    """
    Source: https://arxiv.org/pdf/2002.05202v1.pdf
    """

    def __init__(self, config: FeedForwardConfig, embedding_dimension: int):
        super().__init__()

        self.in_dim = embedding_dimension
        self.hidden_dim = config.intermediate_dimension

        self.up_proj = nn.Linear(self.in_dim, self.hidden_dim, bias=config.bias)
        self.activation_fn = config.activation_fn.build()
        self.down_proj = nn.Linear(self.hidden_dim, self.in_dim, bias=config.bias)
        self.gate_proj = nn.Linear(self.in_dim, self.hidden_dim, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, *args, **kwargs):  # pylint: disable=unused-argument
        out1 = self.up_proj(x)
        out2 = self.gate_proj(x)

        x = out1 * self.activation_fn(out2)

        out3 = self.down_proj(x)
        return self.dropout(out3), None
