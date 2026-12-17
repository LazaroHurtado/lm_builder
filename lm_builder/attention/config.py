from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import List, Optional, Type

from torch import nn

from ..normalizers import NormalizerConfig
from ..positional_embeddings import PositionalEmbeddingConfig
from ..utils import is_positive_integer, module_has_attr


def _resolve_ratio(pattern, ratio):
    if ratio is None:
        if len(pattern) > 1:
            raise ValueError(
                "attention_config.ratio is required for multiple pattern entries."
            )
        return [1]

    if (
        not isinstance(ratio, list)
        or len(ratio) != len(pattern)
        or any(not is_positive_integer(count) for count in ratio)
    ):
        raise ValueError(
            "attention_config.ratio must contain one positive integer "
            "for each pattern entry."
        )
    return ratio


def _merge_layer_config(shared_config, entry):
    if not isinstance(entry, dict):
        raise TypeError("Each attention_config.pattern entry must be a mapping.")
    if "type" not in entry:
        raise ValueError("attention_config.pattern.type is required.")

    entry = dict(entry)
    merged = dict(shared_config)
    for key, allow_none in (
        ("norm", False),
        ("post_norm", True),
        ("qk_norm", True),
        ("qk_positional_embedding", True),
    ):
        if key not in entry:
            continue

        override = entry.pop(key)
        if allow_none and override is None:
            merged[key] = None
            continue

        base = shared_config.get(key) or {}
        if not isinstance(base, dict) or not isinstance(override, dict):
            raise TypeError(f"Attention {key} overrides must be mappings.")

        # Changing `type` replaces the nested config instead of inheriting stale kwargs.
        if "type" in override and base.get("type") not in (None, override["type"]):
            merged[key] = dict(override)
        else:
            merged[key] = {**base, **override}

    merged.update(entry)
    return merged


@dataclass
class AttentionConfig:
    context_length: int
    embedding_dimension: int
    num_heads: int
    attention_type: Type[nn.Module]
    kv_heads: int = 1
    window_size: Optional[int] = None
    bias: bool = False
    attn_dropout: float = 0.0
    resid_dropout: float = 0.0
    norm: NormalizerConfig = field(default_factory=NormalizerConfig)
    post_norm: Optional[NormalizerConfig] = None
    qk_norm: Optional[NormalizerConfig] = None
    qk_positional_embedding: Optional[PositionalEmbeddingConfig] = None
    head_dim: Optional[int] = None

    def __post_init__(self):
        if self.window_size is not None and not is_positive_integer(self.window_size):
            raise ValueError("window_size must be a positive integer or None.")
        if self.qk_positional_embedding is not None and not isinstance(
            self.qk_positional_embedding, PositionalEmbeddingConfig
        ):
            raise TypeError(
                "qk_positional_embedding must be a PositionalEmbeddingConfig."
            )

        if self.head_dim is None:
            self.head_dim = self.embedding_dimension // self.num_heads

    @property
    def qk_positional_embedding_key(self):
        if self.qk_positional_embedding is None:
            return None
        return self.qk_positional_embedding.cache_key(self.head_dim)

    def clone(self) -> AttentionConfig:
        return replace(
            self,
            norm=self.norm.clone(),
            post_norm=None if self.post_norm is None else self.post_norm.clone(),
            qk_norm=None if self.qk_norm is None else self.qk_norm.clone(),
            qk_positional_embedding=(
                None
                if self.qk_positional_embedding is None
                else self.qk_positional_embedding.clone()
            ),
        )

    @staticmethod
    def build_config(config: dict) -> AttentionConfig:
        if not isinstance(config, dict):
            raise TypeError("Attention layer config must be a mapping.")
        config = dict(config)

        # Imported here to avoid importing the package while it is still
        # initializing this config module.
        from lm_builder import attention  # pylint: disable=import-outside-toplevel

        config = module_has_attr(
            config,
            "type",
            primary_module=attention,
            fallback_module=nn,
        )
        if "type" in config:
            config["attention_type"] = config["type"]

        config["norm"] = NormalizerConfig.build_config(config.get("norm"))
        if config.get("post_norm") is not None:
            config["post_norm"] = NormalizerConfig.build_config(config["post_norm"])
        if config.get("qk_norm") is not None:
            config["qk_norm"] = NormalizerConfig.build_config(config["qk_norm"])
        if config.get("qk_positional_embedding") is not None:
            config["qk_positional_embedding"] = PositionalEmbeddingConfig.build_config(
                config["qk_positional_embedding"]
            )

        valid_fields = {config_field.name for config_field in fields(AttentionConfig)}
        config = {key: value for key, value in config.items() if key in valid_fields}

        return AttentionConfig(**config)

    @staticmethod
    def build_configs(
        config: dict,
        num_layers: int,
        context_length: int,
        embedding_dimension: int,
    ) -> List[AttentionConfig]:
        if not isinstance(config, dict):
            raise TypeError("attention_config must be a mapping.")
        if not is_positive_integer(num_layers):
            raise ValueError("num_layers must be a positive integer.")

        config = dict(config)
        pattern = config.get("pattern")
        if not isinstance(pattern, list) or not pattern:
            raise ValueError("attention_config.pattern must be a non-empty list.")
        ratio = _resolve_ratio(pattern, config.get("ratio"))

        shared_config = {
            key: value
            for key, value in config.items()
            if key not in {"pattern", "ratio"}
        }
        resolved_entries = []
        for entry in pattern:
            layer_config = _merge_layer_config(shared_config, entry)
            layer_config["context_length"] = context_length
            layer_config["embedding_dimension"] = embedding_dimension
            resolved_entries.append(AttentionConfig.build_config(layer_config))

        period = [
            layer
            for layer, layer_count in zip(resolved_entries, ratio)
            for _ in range(layer_count)
        ]
        if num_layers % len(period) != 0:
            raise ValueError(
                "num_layers must be divisible by the sum of attention_config.ratio."
            )

        return [
            period[layer_index % len(period)].clone()
            for layer_index in range(num_layers)
        ]
