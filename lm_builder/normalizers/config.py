from typing import Annotated

from pydantic import AfterValidator
from torch import nn

from ..config import ConfigModel, Registry

NORMALIZERS = Registry.discover(
    nn.modules.normalization,
    nn.modules.batchnorm,
    nn.modules.instancenorm,
)


class NormalizerConfig(ConfigModel, extra="allow"):
    type: Annotated[str, AfterValidator(NORMALIZERS.validate_name)] = "LayerNorm"

    def build(self) -> nn.Module:
        return NORMALIZERS[self.type](**(self.model_extra or {}))


def build_required_norm(config: NormalizerConfig | None, dimension: int) -> nn.Module:
    """Only omitted or null pre-norms and final norms use the model width."""
    return nn.LayerNorm(dimension) if config is None else config.build()
