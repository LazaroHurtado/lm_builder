from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Type

from torch import nn

from ..utils import module_has_attr


@dataclass
class InjectionConfig:
    injection_type: Type[nn.Module]
    kwargs: Dict[str, object] = field(default_factory=dict)

    def build(self, embedding_dimension: int) -> nn.Module:
        return self.injection_type(embedding_dimension, **self.kwargs)

    @staticmethod
    def build_config(config) -> InjectionConfig:
        if not isinstance(config, dict):
            raise TypeError("injection must be a mapping.")

        # Imported here to avoid importing the package while it is still
        # initializing this config module.
        from lm_builder import injections  # pylint: disable=import-outside-toplevel

        config = module_has_attr(config, "type", primary_module=injections)
        if "type" not in config:
            raise ValueError("injection.type is required.")

        injection_type = config.pop("type")
        return InjectionConfig(injection_type=injection_type, kwargs=config)
