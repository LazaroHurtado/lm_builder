import torch
from torch import nn


class LerpInjection(nn.Module):
    """
    Mixes the stage input back into the loop state before each pass:
    w * stage_input + (1 - w) * state, with one learned w = sigmoid(logit).

    Source: https://arxiv.org/abs/2610.00673
    """

    def __init__(self, _embedding_dim: int, init: float):
        super().__init__()
        if not isinstance(init, (int, float)) or not 0 < init < 1:
            raise ValueError("LerpInjection init must be between 0 and 1.")
        self.logit = nn.Parameter(torch.logit(torch.tensor(float(init))))

    def forward(self, state, stage_input):
        weight = torch.sigmoid(self.logit).to(state.dtype)
        return torch.lerp(state, stage_input, weight)
