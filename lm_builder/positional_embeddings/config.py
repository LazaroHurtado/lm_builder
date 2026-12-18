from abc import ABC, abstractmethod
from typing import Annotated, Literal, Type

from pydantic import (
    BeforeValidator,
    Field,
    InstanceOf,
    PlainSerializer,
    PositiveFloat,
    WrapSerializer,
)
from torch import nn

from ..config import ConfigModel, Registry
from .absolute_pe import AbsolutePE
from .learnable_pe import LearnablePE
from .rotary_pe import RotaryPE


INPUT_POSITIONAL_EMBEDDINGS = Registry(AbsolutePE, LearnablePE)


class InputPositionalEmbeddingConfig(ConfigModel):
    type: Annotated[
        Type[nn.Module],
        BeforeValidator(INPUT_POSITIONAL_EMBEDDINGS.resolve),
        PlainSerializer(INPUT_POSITIONAL_EMBEDDINGS.name),
    ]
    base: PositiveFloat = 10_000.0

    def build(self, context_length: int, embedding_dimension: int) -> nn.Module:
        return self.type(context_length, embedding_dimension, self.base)


class PositionalEmbeddingConfig(ConfigModel, ABC):
    """Python extensions implement their own constructor and declare their fields."""

    @abstractmethod
    def build(self, embedding_dimension: int, context_length: int):
        """Construct the Q/K position applicator for one head."""

    def cache_key(self, embedding_dimension: int):
        return type(self), embedding_dimension, tuple(self)


class RotaryPEConfig(PositionalEmbeddingConfig):
    type: Literal["RotaryPE"] = "RotaryPE"
    base: PositiveFloat = 10_000.0
    scaling_factor: PositiveFloat = 1.0
    original_context_length: PositiveFloat | None = None
    beta_slow: PositiveFloat = 1.0
    beta_fast: PositiveFloat = 32.0
    attention_factor: float | None = None

    def build(self, embedding_dimension: int, context_length: int) -> RotaryPE:
        return RotaryPE(
            embedding_dimension,
            context_length,
            base=self.base,
            scaling_factor=self.scaling_factor,
            original_context_length=self.original_context_length,
            beta_slow=self.beta_slow,
            beta_fast=self.beta_fast,
            attention_factor=self.attention_factor,
        )


def _serialize_position(value, handler):
    if not isinstance(value, RotaryPEConfig):
        raise ValueError(f"{type(value).__name__} has no declared YAML type.")
    return handler(value)


QKPositionalEmbedding = Annotated[
    Annotated[RotaryPEConfig, Field(discriminator="type")]
    | InstanceOf[PositionalEmbeddingConfig],
    WrapSerializer(_serialize_position),
]
