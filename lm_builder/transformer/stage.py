from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from ..attention import AttentionConfig
from ..ffn import FeedForwardConfig
from ..injections import InjectionConfig
from ..utils import is_positive_integer


@dataclass
class StageConfig:
    attention_config: List[AttentionConfig]
    ffn_config: FeedForwardConfig
    num_loops: int = 1
    injection: Optional[InjectionConfig] = None
    norm_between_loops: bool = False

    def __post_init__(self):
        if not self.attention_config:
            raise ValueError("A stage must contain at least one layer.")
        if not is_positive_integer(self.num_loops):
            raise ValueError("num_loops must be a positive integer.")

    @property
    def num_layers(self) -> int:
        return len(self.attention_config)

    @staticmethod
    def build_config(
        config: dict,
        context_length: int,
        embedding_dimension: int,
    ) -> StageConfig:
        if not isinstance(config, dict):
            raise TypeError("Each stage must be a mapping.")
        config = dict(config)

        num_layers = config.pop("num_layers", None)
        config["attention_config"] = AttentionConfig.build_configs(
            config.get("attention_config"),
            num_layers,
            context_length,
            embedding_dimension,
        )
        config["ffn_config"] = FeedForwardConfig.build_config(
            config.get("ffn_config", {}),
            embedding_dimension,
        )
        if config.get("injection") is not None:
            config["injection"] = InjectionConfig.build_config(config["injection"])

        return StageConfig(**config)

    @staticmethod
    def build_configs(
        configs: list,
        context_length: int,
        embedding_dimension: int,
    ) -> List[StageConfig]:
        if not isinstance(configs, list) or not configs:
            raise ValueError("stages must be a non-empty list.")

        stages = []
        for index, config in enumerate(configs):
            try:
                stages.append(
                    StageConfig.build_config(
                        config,
                        context_length,
                        embedding_dimension,
                    )
                )
            except (TypeError, ValueError) as error:
                error.add_note(f"In stages[{index}].")
                raise
        return stages


def resolve_num_loops(
    stages: List[StageConfig],
    num_loops: Optional[int] = None,
) -> List[int]:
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
