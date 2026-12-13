import pytest

from lm_builder.ffn import FeedForward, FeedForwardConfig
from lm_builder.normalizers import RMSNorm
from lm_builder.utils import load_yml


def test_build_config_uses_top_level_embedding_dimension(tmp_path):
    config_path = tmp_path / "model.yml"
    config_path.write_text(
        """
embedding_dimension: 16
ffn_config:
  type: FeedForward
  intermediate_dimension: 32
""",
        encoding="utf-8",
    )

    raw_config = load_yml(config_path)
    config = FeedForwardConfig.build_config(
        raw_config["ffn_config"],
        raw_config["embedding_dimension"],
    )

    assert config.embedding_dimension == 16
    assert config.ffn_type is FeedForward
    assert config.post_norm is None


def test_build_config_resolves_and_clones_post_norm():
    config = FeedForwardConfig.build_config(
        {
            "type": "FeedForward",
            "intermediate_dimension": 32,
            "post_norm": {"type": "RMSNorm", "eps": 1e-5},
        },
        embedding_dimension=16,
    )
    cloned = config.clone()

    assert config.post_norm.normalizer_type is RMSNorm
    assert config.post_norm.kwargs == {"eps": 1e-5}
    assert cloned.post_norm is not config.post_norm
    assert cloned.post_norm.kwargs is not config.post_norm.kwargs


def test_build_config_requires_type():
    with pytest.raises(ValueError, match="ffn_config.type is required"):
        FeedForwardConfig.build_config({"intermediate_dimension": 32}, 16)
