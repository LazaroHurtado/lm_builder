from typing import Annotated, Self, Type

from pydantic import (
    AfterValidator,
    BeforeValidator,
    NonNegativeInt,
    PlainSerializer,
    PositiveInt,
    model_validator,
)
from torch import nn

from ..config import ConfigModel, DropoutRate, Registry
from ..normalizers import NormalizerConfig
from ..utils import is_positive_integer
from .classic_ffn import ClassicFeedForward
from .feed_forward import FeedForward
from .mixture_of_experts import MixtureOfExperts

FFN_TYPES = Registry(ClassicFeedForward, FeedForward, MixtureOfExperts)
ACTIVATIONS = Registry.discover(nn.modules.activation)
# PyTorch exports Identity from its linear module, not its activation module.
ACTIVATIONS["Identity"] = ACTIVATIONS["torch.nn.Identity"] = nn.Identity


class ActivationConfig(ConfigModel, extra="allow"):
    type: Annotated[str, AfterValidator(ACTIVATIONS.validate_name)] = "GELU"

    @model_validator(mode="before")
    @classmethod
    def from_name(cls, value):
        return {"type": value} if isinstance(value, str) else value

    def build(self) -> nn.Module:
        return ACTIVATIONS[self.type](**(self.model_extra or {}))


class FeedForwardConfig(ConfigModel):
    type: Annotated[
        Type[nn.Module],
        BeforeValidator(FFN_TYPES.resolve),
        PlainSerializer(FFN_TYPES.name),
    ]
    intermediate_dimension: PositiveInt
    activation_fn: ActivationConfig = ActivationConfig()
    dropout: DropoutRate = 0.0
    bias: bool = False
    num_experts: NonNegativeInt = 0
    top_k: NonNegativeInt = 0
    num_shared_experts: NonNegativeInt = 0
    norm: NormalizerConfig | None = None
    post_norm: NormalizerConfig | None = None

    @model_validator(mode="after")
    def validate_architecture(self) -> Self:
        is_moe = issubclass(self.type, MixtureOfExperts)
        if is_moe:
            if not self.num_experts:
                raise ValueError(
                    "num_experts must be a positive integer for MixtureOfExperts."
                )
            if not 1 <= self.top_k <= self.num_experts:
                raise ValueError(
                    "top_k must be an integer between 1 and num_experts "
                    "for MixtureOfExperts."
                )
        elif self.num_experts or self.top_k or self.num_shared_experts:
            raise ValueError("Expert settings require MixtureOfExperts.")

        activation = ACTIVATIONS[self.activation_fn.type]
        if activation in (nn.GLU, nn.MultiheadAttention, nn.Softmax2d):
            raise ValueError(
                f"{self.activation_fn.type} is incompatible with the FFN tensor layout."
            )
        if activation is nn.PReLU:
            if is_moe:
                raise ValueError("MixtureOfExperts requires a stateless activation.")
            # PReLU treats the token axis of [batch, tokens, hidden] as channels.
            count = (self.activation_fn.model_extra or {}).get("num_parameters", 1)
            if not is_positive_integer(count) or count != 1:
                raise ValueError("PReLU requires num_parameters=1 for sequence inputs.")
        return self

    def build(self, embedding_dimension: int) -> nn.Module:
        if not is_positive_integer(embedding_dimension):
            raise ValueError("embedding_dimension must be a positive integer.")
        # Editing activation_fn in place bypasses the parent config's validators.
        self.validate_architecture()
        return self.type(self, embedding_dimension=embedding_dimension)
