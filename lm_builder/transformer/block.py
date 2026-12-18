from torch import nn

from ..attention import AttentionConfig
from ..config import ConfigModel
from ..ffn import FeedForwardConfig
from ..normalizers import build_required_norm
from ..residuals import ResidualConfig


class BlockConfig(ConfigModel):
    attention: AttentionConfig
    ffn: FeedForwardConfig


class Block(nn.Module):

    def __init__(  # pylint: disable=too-many-arguments
        self,
        config: BlockConfig,
        residual_config: ResidualConfig,
        *,
        embedding_dimension: int,
        context_length: int,
        qk_positional_embedding=None,
    ):
        super().__init__()

        self.embedding_dim = embedding_dimension

        self.attn_residual_query = residual_config.build_query(self.embedding_dim)
        self.attn_norm = build_required_norm(config.attention.norm, self.embedding_dim)
        self.attn = config.attention.build(
            self.embedding_dim,
            context_length,
            qk_positional_embedding=qk_positional_embedding,
        )
        self.post_attn_norm = (
            config.attention.post_norm.build()
            if config.attention.post_norm is not None
            else None
        )

        self.ffn_residual_query = residual_config.build_query(self.embedding_dim)
        self.ffn_norm = build_required_norm(config.ffn.norm, self.embedding_dim)
        self.ffn = config.ffn.build(self.embedding_dim)
        self.post_ffn_norm = (
            config.ffn.post_norm.build() if config.ffn.post_norm is not None else None
        )

    def forward(
        self,
        residual,
        attention_mask=None,
        qk_position_data=None,
        sdpa_mask=None,
    ):
        attn_out = self.attn(
            self.attn_norm(residual.read(self.attn_residual_query)),
            attention_mask=attention_mask,
            qk_position_data=qk_position_data,
            sdpa_mask=sdpa_mask,
        )
        if self.post_attn_norm is not None:
            attn_out = self.post_attn_norm(attn_out)
        residual.add(attn_out)

        ffn_out, routing_loss = self.ffn(
            self.ffn_norm(residual.read(self.ffn_residual_query)),
            token_mask=attention_mask,
        )
        if self.post_ffn_norm is not None:
            ffn_out = self.post_ffn_norm(ffn_out)
        residual.add(ffn_out)

        return routing_loss
