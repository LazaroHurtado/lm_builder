from typing import Annotated, Literal

from pydantic import Field

from ..config import ConfigModel
from .lerp import LerpInjection


class LerpInjectionConfig(ConfigModel):
    type: Literal["LerpInjection"] = "LerpInjection"
    init: float = Field(gt=0, lt=1)

    def build(self, embedding_dimension: int) -> LerpInjection:
        return LerpInjection(embedding_dimension, init=self.init)


InjectionConfig = Annotated[LerpInjectionConfig, Field(discriminator="type")]
