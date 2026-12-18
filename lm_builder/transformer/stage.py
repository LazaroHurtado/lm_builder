from __future__ import annotations

from typing import Annotated, TypeVar

from pydantic import Discriminator, Field, PositiveInt, Tag

from ..attention import AttentionConfig
from ..config import ConfigModel
from ..ffn import FeedForwardConfig
from ..injections import InjectionConfig
from ..utils import is_positive_integer
from .block import BlockConfig


class AttentionEntry(
    AttentionConfig, from_attributes=True, revalidate_instances="always"
):
    repeat: PositiveInt = 1


class FeedForwardEntry(
    FeedForwardConfig, from_attributes=True, revalidate_instances="always"
):
    repeat: PositiveInt = 1


_Config = TypeVar("_Config", bound=ConfigModel)
_Pattern = Annotated[
    Annotated[_Config, Tag("entry")]
    | Annotated[list[_Config], Field(min_length=1), Tag("list")],
    Discriminator(lambda value: "list" if isinstance(value, list) else "entry"),
]


def _expand(
    pattern: _Pattern[AttentionEntry] | _Pattern[FeedForwardEntry],
    num_layers: int,
    name: str,
    config_type: type[_Config],
) -> list[_Config]:
    entries = pattern if isinstance(pattern, list) else [pattern]
    length = sum(entry.repeat for entry in entries)
    cycles, remainder = divmod(num_layers, length)
    if remainder:
        raise ValueError(
            f"num_layers must be divisible by the {name} pattern length "
            f"(got {num_layers} layers and {length} per cycle)."
        )

    period: list[_Config] = []
    for entry in entries:
        # Keep Python classes and typed children intact, without serializing to YAML.
        fields = dict(entry)
        count = fields.pop("repeat")
        config = config_type.model_validate(fields)
        period.extend([config] * count)
    return [config.model_copy(deep=True) for _ in range(cycles) for config in period]


class _StageSettings(ConfigModel):
    num_loops: PositiveInt = 1
    injection: InjectionConfig | None = None
    norm_between_loops: bool = False


class StageConfig(_StageSettings):
    blocks: list[BlockConfig] = Field(min_length=1)

    @property
    def num_layers(self) -> int:
        return len(self.blocks)


class StageSpec(_StageSettings, revalidate_instances="always"):
    """Independent attention and FFN patterns for one run of physical blocks."""

    num_layers: PositiveInt
    attention: _Pattern[AttentionEntry]
    ffn: _Pattern[FeedForwardEntry]

    def resolve(self) -> StageConfig:
        # In-place edits to lists bypass Pydantic's assignment checks.
        stage = self.model_validate(self)
        attention = _expand(
            stage.attention, stage.num_layers, "attention", AttentionConfig
        )
        ffn = _expand(stage.ffn, stage.num_layers, "ffn", FeedForwardConfig)
        return StageConfig(
            blocks=[
                BlockConfig(attention=attn, ffn=feed_forward)
                for attn, feed_forward in zip(attention, ffn, strict=True)
            ],
            num_loops=stage.num_loops,
            injection=(
                stage.injection.model_copy(deep=True) if stage.injection else None
            ),
            norm_between_loops=stage.norm_between_loops,
        )


def resolve_num_loops(
    stages: list[StageConfig],
    num_loops: int | None = None,
) -> list[int]:
    loops = [stage.num_loops for stage in stages]
    if num_loops is None:
        return loops

    looped = [index for index, count in enumerate(loops) if count > 1]
    if len(looped) != 1:
        raise ValueError(
            "num_loops can only override a model with exactly one looped stage."
        )
    if not is_positive_integer(num_loops):
        raise ValueError("num_loops must be a positive integer.")

    loops[looped[0]] = num_loops
    return loops
