import torch
from torch import nn
from torch.nn import functional as F


def _normalize(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


class AttentionResidual:
    """
    Each sublayer reads a softmax-weighted mix of the sources, scored against its
    own learned query. Sources are the embedding, every closed group, and the open
    group. Outputs are summed into the open group, which closes after group_size
    outputs or at the end of a pass. group_size=1 is full AttnRes.

    Source: https://arxiv.org/abs/2603.15031
    """

    def __init__(self, embedding, config):
        self.group_size = config.group_size
        self.score_scale = embedding.size(-1) ** -0.5 if config.scale_scores else 1
        self.normalize_values = config.normalize_values

        self.values = [embedding]
        self.keys = [_normalize(embedding)]

        self.group = None
        self.group_count = 0

    @staticmethod
    def build_query(embedding_dimension):
        # A zero query starts every read as a plain average of its sources.
        return nn.Parameter(torch.zeros(embedding_dimension))

    def read(self, query):
        values, keys = self.values, self.keys
        if self.group is not None:
            values = values + [self.group]
            keys = keys + [_normalize(self.group)]

        scores = torch.stack([key @ query for key in keys]) * self.score_scale
        weights = scores.softmax(dim=0)
        if self.normalize_values:
            values = keys
        return sum(
            weight.unsqueeze(-1) * value for weight, value in zip(weights, values)
        )

    def add(self, out):
        self.group = out if self.group is None else self.group + out
        self.group_count += 1
        if self.group_count == self.group_size:
            self.close_group()

    def close_group(self):
        if self.group is None:
            return

        self.values.append(self.group)
        self.keys.append(_normalize(self.group))
        self.group = None
        self.group_count = 0
