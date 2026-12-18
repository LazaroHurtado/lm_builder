from __future__ import annotations

from dataclasses import dataclass
from typing import Type

from ..utils import is_positive_integer, module_has_attr
from .additive import AdditiveResidual


@dataclass
class ResidualConfig:
    residual_type: Type = AdditiveResidual
    group_size: int = 1

    def __post_init__(self):
        if not is_positive_integer(self.group_size):
            raise ValueError("residual.group_size must be a positive integer.")
        if self.residual_type is AdditiveResidual and self.group_size != 1:
            raise ValueError("residual.group_size has no effect with AdditiveResidual.")

    def build(self, embedding):
        return self.residual_type(embedding, self)

    def build_query(self, embedding_dimension):
        return self.residual_type.build_query(embedding_dimension)

    @staticmethod
    def build_config(config) -> ResidualConfig:
        if not isinstance(config, dict):
            raise TypeError("residual must be a mapping.")

        # Imported here to avoid importing the package while it is still
        # initializing this config module.
        from lm_builder import residuals  # pylint: disable=import-outside-toplevel

        config = module_has_attr(config, "type", primary_module=residuals)
        if "type" in config:
            config["residual_type"] = config.pop("type")
        return ResidualConfig(**config)
