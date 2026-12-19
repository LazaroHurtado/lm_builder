import torch
from torch import nn
from torch.nn import functional as F

from ..normalizers import build_required_norm
from ..residuals import ResidualConfig
from .block import Block
from .config import TransformerConfig
from .stage import resolve_num_loops


class BlockInputCache:
    def __init__(self, x, attention_mask, position_ids):
        self._x = x

        self._attention_mask = attention_mask
        self._position_ids = position_ids

        self._qk_position_data = {}
        self._sdpa_masks = {}

    def get(self, attention):
        mask_key = (attention.is_causal, attention.window_size)
        if mask_key not in self._sdpa_masks:
            self._sdpa_masks[mask_key] = attention.prepare_attention_mask(
                self._attention_mask,
                self._x.shape[:2],
                self._x.device,
            )

        pe = attention.qk_positional_embedding
        if pe is None:
            return None, self._sdpa_masks[mask_key]

        # Keyed by identity, since Transformer builds one embedding per unique config.
        pe_key = id(pe)
        if pe_key not in self._qk_position_data:
            self._qk_position_data[pe_key] = pe.prepare(self._x, self._position_ids)
        return self._qk_position_data[pe_key], self._sdpa_masks[mask_key]


class Transformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()

        self.embedding_dim = config.embedding_dimension
        self.context_length = config.context_length
        self.final_logit_softcapping = config.final_logit_softcapping
        self.residual_config = config.residual or ResidualConfig()

        qk_embeddings = {}
        blocks = []
        for block_config in config.blocks:
            attention = block_config.attention
            position = attention.qk_positional_embedding
            key = (
                position.cache_key(attention.head_dimension(self.embedding_dim))
                if position is not None
                else None
            )
            block = Block(
                block_config,
                residual_config=self.residual_config,
                embedding_dimension=self.embedding_dim,
                context_length=self.context_length,
                qk_positional_embedding=qk_embeddings.get(key),
            )
            if key is not None:
                qk_embeddings[key] = block.attn.qk_positional_embedding
            blocks.append(block)
        self.blocks = nn.ModuleList(blocks)

        self.injections = nn.ModuleDict()
        for stage_index, stage in enumerate(config.stages):
            if stage.injection is None:
                continue
            stage_injection = stage.injection.build(self.embedding_dim)
            self.injections[str(stage_index)] = stage_injection

        self.wte = config.token_embedding.build(config.vocab_size, self.embedding_dim)
        self.embedding_norm = (
            config.token_embedding.norm.build()
            if config.token_embedding.norm is not None
            else None
        )
        self.wpe = (
            config.positional_embedding.build(self.context_length, self.embedding_dim)
            if config.positional_embedding is not None
            else None
        )

        self.embedding_dropout = nn.Dropout(config.embedding_dropout)
        self.output_residual_query = self.residual_config.build_query(
            self.embedding_dim
        )
        self.norm = build_required_norm(config.norm, self.embedding_dim)

        self.lm_head = nn.Linear(
            self.embedding_dim, config.output_vocab_size, bias=config.lm_head_bias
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

    def execute_blocks(self, residual, stage_index, attention_mask, block_inputs):
        routing_losses = []

        for block in self.blocks[self.config.stage_layers[stage_index]]:
            qk_position_data, sdpa_mask = block_inputs.get(block.attn)
            routing_loss = block(
                residual,
                attention_mask=attention_mask,
                qk_position_data=qk_position_data,
                sdpa_mask=sdpa_mask,
            )
            if routing_loss is not None:
                routing_losses.append(routing_loss)

        return routing_losses

    def loop_blocks(  # pylint: disable=too-many-arguments
        self, residual, stage_index, attention_mask, block_inputs, *, num_loops=1
    ):
        stage = self.config.stages[stage_index]

        injection_key = str(stage_index)
        injection = (
            self.injections[injection_key] if injection_key in self.injections else None
        )

        routing_losses = []
        # Injection and norm_between_loops are additive-only (TransformerConfig checks).
        stage_input = residual.state if injection is not None else None
        for loop in range(num_loops):
            if loop > 0 and stage.norm_between_loops:
                residual.state = self.norm(residual.state)

            if injection is not None:
                residual.state = injection(residual.state, stage_input)

            loop_routing_losses = self.execute_blocks(
                residual, stage_index, attention_mask, block_inputs
            )
            routing_losses.extend(loop_routing_losses)
            residual.close_group()

        return routing_losses

    def forward(  # pylint: disable=too-many-locals,too-many-arguments
        self,
        x,
        targets=None,
        attention_mask=None,
        position_ids=None,
        last_token_only=False,
        *,
        num_loops=None,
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
        if self.embedding_norm is not None:
            x = self.embedding_norm(x)
        if self.wpe is not None:
            x = self.wpe(x, position_ids=position_ids)
        x = self.embedding_dropout(x)  # (B, T, C)

        block_inputs = BlockInputCache(x, attention_mask, position_ids)
        residual = self.residual_config.build(x)

        routing_losses = []
        stage_loops = resolve_num_loops(self.config.stages, num_loops)
        for stage_index, loops in enumerate(stage_loops):
            routing_losses += self.loop_blocks(
                residual, stage_index, attention_mask, block_inputs, num_loops=loops
            )

        x = residual.read(self.output_residual_query)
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
