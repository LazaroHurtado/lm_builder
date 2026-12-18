from torch import nn

from ..attention import AttentionConfig
from ..ffn import FeedForwardConfig
from ..residuals import ResidualConfig


class Block(nn.Module):

    def __init__(
        self,
        attention_config: AttentionConfig,
        ffn_config: FeedForwardConfig,
        residual_config: ResidualConfig,
        qk_positional_embedding=None,
    ):
        super().__init__()

        self.embedding_dim = attention_config.embedding_dimension

        self.attn_residual_query = residual_config.build_query(self.embedding_dim)
        self.attn_norm = attention_config.norm.build(self.embedding_dim)
        self.attn = attention_config.attention_type(
            attention_config, qk_positional_embedding=qk_positional_embedding
        )
        self.post_attn_norm = (
            attention_config.post_norm.build(self.embedding_dim)
            if attention_config.post_norm is not None
            else None
        )

        self.ffn_residual_query = residual_config.build_query(self.embedding_dim)
        self.ffn_norm = ffn_config.norm.build(self.embedding_dim)
        self.ffn = ffn_config.ffn_type(ffn_config)
        self.post_ffn_norm = (
            ffn_config.post_norm.build(self.embedding_dim)
            if ffn_config.post_norm is not None
            else None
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
