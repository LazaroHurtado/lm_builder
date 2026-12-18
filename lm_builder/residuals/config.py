from typing import Annotated, Self, Type

from pydantic import BeforeValidator, PlainSerializer, PositiveInt, model_validator

from ..config import ConfigModel, Registry
from .additive import AdditiveResidual
from .attention import AttentionResidual


RESIDUAL_TYPES = Registry(AdditiveResidual, AttentionResidual)


class ResidualConfig(ConfigModel):
    type: Annotated[
        Type,
        BeforeValidator(RESIDUAL_TYPES.resolve),
        PlainSerializer(RESIDUAL_TYPES.name),
    ] = AdditiveResidual
    group_size: PositiveInt = 1
    scale_scores: bool = False
    normalize_values: bool = False

    @model_validator(mode="after")
    def validate_group_size(self) -> Self:
        if issubclass(self.type, AdditiveResidual) and self.group_size != 1:
            raise ValueError("residual.group_size has no effect with AdditiveResidual.")
        if issubclass(self.type, AdditiveResidual) and (
            self.scale_scores or self.normalize_values
        ):
            raise ValueError(
                "residual.scale_scores and residual.normalize_values "
                "have no effect with AdditiveResidual."
            )
        return self

    def build(self, embedding):
        return self.type(embedding, self)

    def build_query(self, embedding_dimension):
        return self.type.build_query(embedding_dimension)
