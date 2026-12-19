from typing import Annotated, Self, Type

from pydantic import BeforeValidator, PlainSerializer, PositiveInt, model_validator
from torch import nn

from ..config import ConfigModel, DropoutRate, Registry
from ..normalizers import NormalizerConfig
from ..positional_embeddings.config import QKPositionalEmbedding
from ..utils import is_positive_integer
from .causal_attention import CausalMultiHeadAttention
from .grouped_query_attention import GroupedQueryAttention
from .multi_head_attention import MultiHeadAttention

ATTENTION_TYPES = Registry(
    MultiHeadAttention, CausalMultiHeadAttention, GroupedQueryAttention
)


class AttentionConfig(ConfigModel):
    """One attention layer. The parent supplies the model dimensions at build time."""

    type: Annotated[
        Type[nn.Module],
        BeforeValidator(ATTENTION_TYPES.resolve),
        PlainSerializer(ATTENTION_TYPES.name),
    ]
    num_heads: PositiveInt
    kv_heads: PositiveInt = 1
    head_dim: PositiveInt | None = None
    window_size: PositiveInt | None = None
    bias: bool = False
    attn_dropout: DropoutRate = 0.0
    resid_dropout: DropoutRate = 0.0
    norm: NormalizerConfig | None = None
    post_norm: NormalizerConfig | None = None
    qk_norm: NormalizerConfig | None = None
    v_norm: NormalizerConfig | None = None
    qk_positional_embedding: QKPositionalEmbedding | None = None

    @model_validator(mode="after")
    def validate_heads(self) -> Self:
        if (
            issubclass(self.type, GroupedQueryAttention)
            and self.num_heads % self.kv_heads
        ):
            raise ValueError(
                "num_heads must be divisible by kv_heads for GroupedQueryAttention."
            )
        return self

    def head_dimension(self, embedding_dimension: int) -> int:
        if not is_positive_integer(embedding_dimension):
            raise ValueError("embedding_dimension must be a positive integer.")
        if self.head_dim is not None:
            return self.head_dim
        dimension = embedding_dimension // self.num_heads
        if not dimension:
            raise ValueError(
                "Inferred head_dim must be positive. Specify head_dim explicitly."
            )
        return dimension

    def build(
        self,
        embedding_dimension: int,
        context_length: int,
        *,
        qk_positional_embedding=None,
    ) -> nn.Module:
        if not is_positive_integer(context_length):
            raise ValueError("context_length must be a positive integer.")
        if qk_positional_embedding is None and self.qk_positional_embedding is not None:
            qk_positional_embedding = self.qk_positional_embedding.build(
                self.head_dimension(embedding_dimension), context_length
            )
        return self.type(
            self,
            embedding_dimension=embedding_dimension,
            qk_positional_embedding=qk_positional_embedding,
        )
