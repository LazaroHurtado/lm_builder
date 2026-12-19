from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Annotated, Self, Type

from pydantic import (
    BeforeValidator,
    Field,
    PlainSerializer,
    PositiveFloat,
    PositiveInt,
    model_validator,
)
from torch import nn

from ..config import ConfigModel, DropoutRate, Registry
from ..normalizers import NormalizerConfig
from ..positional_embeddings import InputPositionalEmbeddingConfig
from ..residuals import AttentionResidual, ResidualConfig
from ..utils import load_yml
from .block import BlockConfig
from .stage import StageConfig, StageSpec

TOKEN_EMBEDDINGS = Registry(nn.Embedding)


class TokenEmbeddingConfig(ConfigModel):
    type: Annotated[
        Type[nn.Module],
        BeforeValidator(TOKEN_EMBEDDINGS.resolve),
        PlainSerializer(TOKEN_EMBEDDINGS.name),
    ] = nn.Embedding
    norm: NormalizerConfig | None = None

    def build(self, vocab_size: int, embedding_dimension: int) -> nn.Module:
        return self.type(vocab_size, embedding_dimension)


class _TransformerSettings(ConfigModel):
    embedding_dimension: PositiveInt
    context_length: PositiveInt
    vocab_size: PositiveInt
    unpadded_vocab_size: PositiveInt | None = None
    norm: NormalizerConfig | None = None
    residual: ResidualConfig | None = None
    token_embedding: TokenEmbeddingConfig = TokenEmbeddingConfig()
    positional_embedding: InputPositionalEmbeddingConfig | None = None
    lm_head_bias: bool = False
    embedding_dropout: DropoutRate = 0.0
    tie_word_embeddings: bool = False
    final_logit_softcapping: PositiveFloat | None = None

    @property
    def output_vocab_size(self) -> int:
        return self.unpadded_vocab_size or self.vocab_size

    @model_validator(mode="after")
    def validate_vocab_size(self) -> Self:
        if self.output_vocab_size > self.vocab_size:
            raise ValueError("unpadded_vocab_size cannot exceed vocab_size.")
        if self.tie_word_embeddings and self.output_vocab_size != self.vocab_size:
            raise ValueError(
                "tie_word_embeddings requires unpadded_vocab_size to equal vocab_size."
            )
        return self


class TransformerConfig(_TransformerSettings):
    """A concrete architecture with one block config per physical layer."""

    stages: list[StageConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_architecture(self) -> Self:
        if (
            self.residual is not None
            and issubclass(self.residual.type, AttentionResidual)
            and any(
                stage.injection or stage.norm_between_loops for stage in self.stages
            )
        ):
            raise ValueError(
                "injection and norm_between_loops require the additive residual."
            )
        for block in self.blocks:
            block.attention.head_dimension(self.embedding_dimension)
        return self

    @property
    def blocks(self) -> list[BlockConfig]:
        return [block for stage in self.stages for block in stage.blocks]

    @property
    def stage_layers(self) -> list[slice]:
        layers = []
        first_layer = 0
        for stage in self.stages:
            layers.append(slice(first_layer, first_layer + stage.num_layers))
            first_layer += stage.num_layers
        return layers

    @staticmethod
    def from_yml(file: str | Path) -> TransformerConfig:
        return TransformerSpec.from_yml(file).resolve()


class TransformerSpec(_TransformerSettings):
    """An editable architecture, before expanding each stage's component patterns."""

    stages: list[StageSpec] = Field(min_length=1)

    @classmethod
    def from_yml(cls, file: str | Path) -> Self:
        return cls.model_validate(load_yml(file))

    def resolve(self) -> TransformerConfig:
        stages = []
        for index, stage in enumerate(self.stages):
            try:
                stages.append(stage.resolve())
            except ValueError as error:
                error.add_note(f"In stages[{index}].")
                raise

        settings = {name: value for name, value in self if name != "stages"}
        return TransformerConfig(stages=stages, **deepcopy(settings))
