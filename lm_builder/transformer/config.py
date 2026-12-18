from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Type

from torch import nn

from lm_builder import attention, ffn, normalizers, positional_embeddings, residuals
from lm_builder.utils import (
    is_positive_integer,
    is_positive_number,
    load_yml,
    module_has_attr,
)

from .stage import StageConfig


@dataclass
class TransformerConfig:
    embedding_dimension: int
    context_length: int
    stages: List[StageConfig]
    vocab_size: int
    norm: normalizers.NormalizerConfig = field(
        default_factory=normalizers.NormalizerConfig
    )
    residual: Optional[residuals.ResidualConfig] = None
    token_embedding: Type[nn.Module] = nn.Embedding
    positional_embedding: Optional[Type] = None
    positional_embedding_base: float = 10_000.0
    lm_head_bias: bool = False
    embedding_dropout: float = 0.0
    tie_word_embeddings: bool = False
    final_logit_softcapping: Optional[float] = None

    def __post_init__(self):
        if not is_positive_integer(self.embedding_dimension):
            raise ValueError("embedding_dimension must be a positive integer.")
        if not is_positive_integer(self.context_length):
            raise ValueError("context_length must be a positive integer.")
        if not self.stages:
            raise ValueError("stages must contain at least one StageConfig.")
        if self.final_logit_softcapping is not None and not is_positive_number(
            self.final_logit_softcapping
        ):
            raise ValueError(
                "final_logit_softcapping must be a positive finite number or None."
            )

        residual_type = self.residual.residual_type if self.residual else None
        if residual_type is residuals.AttentionResidual and any(
            stage.injection or stage.norm_between_loops for stage in self.stages
        ):
            raise ValueError(
                "injection and norm_between_loops require the additive residual."
            )

    # Per-layer views across all stages, in layer order.
    @property
    def attention_config(self) -> List[attention.AttentionConfig]:
        return [layer for stage in self.stages for layer in stage.attention_config]

    @property
    def ffn_config(self) -> List[ffn.FeedForwardConfig]:
        return [
            stage.ffn_config for stage in self.stages for _ in range(stage.num_layers)
        ]

    # Each stage's slice of the per-layer views.
    @property
    def stage_layers(self) -> List[slice]:
        layers = []
        first_layer = 0
        for stage in self.stages:
            layers.append(slice(first_layer, first_layer + stage.num_layers))
            first_layer += stage.num_layers
        return layers

    @staticmethod
    def from_yml(file: str) -> TransformerConfig:
        return TransformerConfig.build_config(load_yml(file))

    @staticmethod
    def build_config(config: dict) -> TransformerConfig:
        config = dict(config)

        config = module_has_attr(
            config, "positional_embedding", positional_embeddings, nn
        )
        config = module_has_attr(config, "token_embedding", nn)

        config["stages"] = StageConfig.build_configs(
            config.get("stages"),
            config["context_length"],
            config["embedding_dimension"],
        )

        config["norm"] = normalizers.NormalizerConfig.build_config(config.get("norm"))

        if config.get("residual") is not None:
            config["residual"] = residuals.ResidualConfig.build_config(
                config["residual"]
            )

        return TransformerConfig(**config)
