import torch
from torch import nn
from torch.nn import functional as F

from .block import Block
from .config import TransformerConfig


class Transformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()

        self.embedding_dim = config.embedding_dimension
        self.context_length = config.context_length
        self.final_logit_softcapping = config.final_logit_softcapping

        qk_embeddings = {}
        blocks = []
        for attention_config in config.attention_config:
            pe_key = attention_config.qk_positional_embedding_key
            if pe_key is not None and pe_key not in qk_embeddings:
                qk_embeddings[pe_key] = attention_config.qk_positional_embedding.build(
                    attention_config.head_dim,
                    self.context_length,
                )
            blocks.append(
                Block(
                    attention_config=attention_config,
                    ffn_config=config.ffn_config.clone(),
                    qk_positional_embedding=qk_embeddings.get(pe_key),
                )
            )

        self.wte = config.token_embedding(config.vocab_size, self.embedding_dim)
        self.wpe = (
            config.positional_embedding(
                self.context_length, self.embedding_dim, config.inv_freq
            )
            if config.positional_embedding is not None
            else None
        )
        self.blocks = nn.ModuleList(blocks)
        self.dropout = nn.Dropout(config.dropout)
        self.norm = config.norm.build(self.embedding_dim)

        self.lm_head = nn.Linear(
            self.embedding_dim, config.vocab_size, bias=config.bias
        )

        self.config = config
        if config.tie_word_embeddings:
            self._tie_word_embeddings()
            # Sometimes we build the model on meta device to save space,
            # so to not double the lm_head and wpe parameters we need to tie
            # them again after loading the state dict
            self.register_load_state_dict_post_hook(self._tie_word_embeddings)

    def _tie_word_embeddings(self, *args, **kwargs):  # pylint: disable=unused-argument
        self.lm_head.weight = self.wte.weight

    @staticmethod
    def _prepare_position_ids(
        x,
        position_ids,
        attention_mask,
    ):
        batch_size, sequence_length = x.size()
        expected_shape = (batch_size, sequence_length)

        if position_ids is not None:
            if position_ids.shape != expected_shape:
                raise ValueError("Position IDs must match the input IDs shape.")
            return position_ids.to(device=x.device, dtype=torch.long)

        if attention_mask is not None:
            position_ids = attention_mask.long().cumsum(dim=-1) - 1
            position_ids.masked_fill_(~attention_mask, 0)
            return position_ids
        return torch.arange(
            sequence_length,
            device=x.device,
            dtype=torch.long,
        ).expand(batch_size, -1)

    def forward(  # pylint: disable=too-many-locals,too-many-arguments
        self,
        x,
        targets=None,
        attention_mask=None,
        position_ids=None,
        last_token_only=False,
    ):
        B, T = x.size()  # pylint: disable=invalid-name
        assert T <= self.context_length
        if last_token_only and targets is not None:
            raise ValueError("last_token_only cannot be used with targets.")

        if attention_mask is not None:
            if attention_mask.shape != (B, T):
                raise ValueError("Attention mask must match the input IDs shape.")
            attention_mask = attention_mask.to(device=x.device, dtype=bool)

        position_ids = self._prepare_position_ids(
            x,
            position_ids,
            attention_mask,
        )

        # Token embedding layer
        x = self.wte(x)  # (B, T, C)
        if self.wpe is not None:
            x = self.wpe(x, position_ids=position_ids)

        x = self.dropout(x)  # (B, T, C)

        qk_position_data = {}
        sdpa_masks = {}
        routing_losses = []
        for block, attention_config in zip(self.blocks, self.config.attention_config):
            pe = block.attn.qk_positional_embedding
            pe_key = attention_config.qk_positional_embedding_key
            if pe is not None and pe_key not in qk_position_data:
                qk_position_data[pe_key] = pe.prepare(x, position_ids)

            mask_key = (block.attn.is_causal, block.attn.window_size)
            if mask_key not in sdpa_masks:
                sdpa_masks[mask_key] = block.attn.prepare_attention_mask(
                    attention_mask,
                    (B, T),
                    x.device,
                )

            x, routing_loss = block(
                x,
                attention_mask=attention_mask,
                qk_position_data=qk_position_data.get(pe_key),
                sdpa_mask=sdpa_masks[mask_key],
            )
            if routing_loss is not None:
                routing_losses.append(routing_loss)

        if last_token_only:
            x = x[:, -1:, :]
        x = self.norm(x)
        # (B, T, C) -> (B, T, V), or (B, 1, V) when last_token_only=True.
        logits = self.lm_head(x)
        if self.final_logit_softcapping is not None:
            logits = (
                torch.tanh(logits / self.final_logit_softcapping)
                * self.final_logit_softcapping
            )

        cross_entropy_loss = None
        if targets is not None:
            cross_entropy_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-1,
            )

        routing_loss = None
        if routing_losses:
            routing_loss = torch.stack(routing_losses).mean()

        return logits, cross_entropy_loss, routing_loss
