import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.normalized_shape = (dim,)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(
            x,
            self.normalized_shape,
            self.weight.to(x.dtype),
            self.eps,
        )
