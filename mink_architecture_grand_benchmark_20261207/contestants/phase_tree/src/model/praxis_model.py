"""MINK-PRAXIS (PRISM-2) Autoregressive Language Model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.memory.praxis_blocks import (
    AnchorGQABlock,
    AnchorLayerState,
    KRAMBlock,
    KRAMLayerState,
)
from src.model.config import PRAXISConfig
from src.operations.kram_ops import RMSNorm

LayerState = Union[KRAMLayerState, AnchorLayerState]


@dataclass
class PRAXISState:
    """Complete recurrent + KV-cache streaming state across all layers."""
    layer_states: List[LayerState]
    v_anchor0: Optional[Tensor]
    pos_offset: int

    def clone(self) -> "PRAXISState":
        cloned: List[LayerState] = []
        for s in self.layer_states:
            if isinstance(s, KRAMLayerState):
                cloned.append(KRAMLayerState(s.matrix_state.clone(), s.prev_u.clone()))
            else:
                kv = None if s.kv_cache is None else (s.kv_cache[0].clone(), s.kv_cache[1].clone())
                cloned.append(AnchorLayerState(s.prev_u.clone(), kv))
        v0 = None if self.v_anchor0 is None else self.v_anchor0.clone()
        return PRAXISState(layer_states=cloned, v_anchor0=v0, pos_offset=self.pos_offset)


class PRAXISModel(nn.Module):
    """MINK-PRAXIS (PRISM-2) model with tied input/output embeddings."""

    def __init__(self, config: PRAXISConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        blocks: List[nn.Module] = []
        first_anchor_seen = False
        for kind in config.full_schedule():
            if kind == "kram":
                blocks.append(
                    KRAMBlock(
                        d_model=config.d_model,
                        num_heads=config.query_heads,
                        ffn_hidden=config.ffn_hidden,
                        ctx_rank=config.ctx_rank,
                        chunk_size=config.chunk_size,
                        use_key_ctx=config.use_key_ctx,
                        use_delta_rule=config.use_delta_rule,
                        use_head_gate=config.use_head_gate,
                        use_sequential_ref=config.use_sequential_ref,
                    )
                )
            elif kind == "anchor_kv":
                blocks.append(
                    AnchorGQABlock(
                        d_model=config.d_model,
                        query_heads=config.query_heads,
                        kv_heads=config.kv_heads,
                        ffn_hidden=config.ffn_hidden,
                        ctx_rank=config.ctx_rank,
                        produce_kv=True,
                        use_key_ctx=config.use_key_ctx,
                        use_qk_norm=config.use_qk_norm,
                        use_v_res=config.use_v_res,
                        is_first_anchor=not first_anchor_seen,
                        backend=config.backend,
                    )
                )
                first_anchor_seen = True
            elif kind == "anchor_shared":
                blocks.append(
                    AnchorGQABlock(
                        d_model=config.d_model,
                        query_heads=config.query_heads,
                        kv_heads=config.kv_heads,
                        ffn_hidden=config.ffn_hidden_shared,
                        ctx_rank=config.ctx_rank,
                        produce_kv=False,
                        use_key_ctx=config.use_key_ctx,
                        use_qk_norm=config.use_qk_norm,
                        use_v_res=config.use_v_res,
                        is_first_anchor=False,
                        backend=config.backend,
                    )
                )
            else:
                raise ValueError(f"Unknown block kind: {kind}")
        self.blocks = nn.ModuleList(blocks)
        self.norm = RMSNorm(config.d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        std = 1.0 / (self.config.d_model ** 0.5)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=std)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None and "decay" not in name and "write" not in name and "head_gate" not in name:
                    nn.init.zeros_(mod.bias)

    def _validate_tokens(self, tokens: Tensor, pos_offset: int = 0) -> None:
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, sequence]")
        if tokens.dtype != torch.long:
            raise TypeError("tokens must use torch.long token IDs")
        if pos_offset + tokens.shape[1] > self.config.max_context:
            raise ValueError("context exceeds configured maximum")
        if tokens.numel():
            # Defensive CPU bounds check avoids device-side assert poisoning on GPUs
            t_min = int(tokens.min().item())
            t_max = int(tokens.max().item())
            if t_min < 0 or t_max >= self.config.vocab_size:
                raise ValueError("token IDs are outside the configured vocabulary range")

    def forward_hidden(
        self,
        tokens: Tensor,
        state: Optional[PRAXISState] = None,
    ) -> Tuple[Tensor, PRAXISState]:
        pos_offset = 0 if state is None else state.pos_offset
        self._validate_tokens(tokens, pos_offset=pos_offset)
        x = self.embedding(tokens)
        shared_kv: Optional[Tuple[Tensor, Tensor]] = None
        v_anchor0 = None if state is None else state.v_anchor0
        next_states: List[LayerState] = []

        for idx, block in enumerate(self.blocks):
            layer_state = None if state is None else state.layer_states[idx]
            if isinstance(block, KRAMBlock):
                x, ns = block(x, state=layer_state)  # type: ignore[arg-type]
                next_states.append(ns)
            elif isinstance(block, AnchorGQABlock):
                x, shared_kv, v_anchor0, ns = block(
                    x,
                    shared_kv=shared_kv,
                    v_anchor0=v_anchor0,
                    state=layer_state,  # type: ignore[arg-type]
                    pos_offset=pos_offset,
                )
                next_states.append(ns)
            else:
                raise TypeError(f"Unsupported block {type(block)}")

        hidden = self.norm(x)
        next_state = PRAXISState(
            layer_states=next_states,
            v_anchor0=v_anchor0,
            pos_offset=pos_offset + tokens.shape[1],
        )
        return hidden, next_state

    def forward_with_state(
        self,
        tokens: Tensor,
        state: Optional[PRAXISState] = None,
    ) -> Tuple[Tensor, PRAXISState]:
        hidden, next_state = self.forward_hidden(tokens, state=state)
        logits = F.linear(hidden, self.embedding.weight)
        return logits, next_state

    def forward(self, tokens: Tensor) -> Tensor:
        logits, _ = self.forward_with_state(tokens, state=None)
        return logits

    def compute_next_token_loss(
        self,
        tokens: Tensor,
        ignore_index: int = -100,
        chunk_size: int = 4096,
    ) -> Tensor:
        """Compute exact next-token cross-entropy without materializing [B, T, V] logits."""
        hidden, _ = self.forward_hidden(tokens)
        h = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
        targets = tokens[:, 1:].reshape(-1)
        return next_token_loss_chunked(h, self.embedding.weight, targets, ignore_index=ignore_index, chunk_size=chunk_size)


def next_token_loss_chunked(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    ignore_index: int = -100,
    chunk_size: int = 4096,
) -> Tensor:
    """Exact vocabulary-chunked cross-entropy (avoids full [N, V] logits tensor)."""
    vocab = weight.shape[0]
    if chunk_size >= vocab:
        return F.cross_entropy(F.linear(hidden, weight), targets, ignore_index=ignore_index)

    valid = targets != ignore_index
    if not valid.any():
        return hidden.sum() * 0.0

    h_valid = hidden[valid]
    t_valid = targets[valid]

    def _chunk_lse(h_in: Tensor, w_chunk: Tensor) -> Tensor:
        return torch.logsumexp(F.linear(h_in, w_chunk), dim=-1)

    lse_parts = []
    for start in range(0, vocab, chunk_size):
        w_c = weight[start : start + chunk_size]
        if h_valid.requires_grad or w_c.requires_grad:
            lse_parts.append(checkpoint(_chunk_lse, h_valid, w_c, use_reentrant=False))
        else:
            lse_parts.append(_chunk_lse(h_valid, w_c))
    lse_total = torch.logsumexp(torch.stack(lse_parts, dim=-1), dim=-1)
    target_logits = (h_valid * weight[t_valid]).sum(dim=-1)
    return (lse_total - target_logits).mean()


def next_token_loss(logits: Tensor, tokens: Tensor, ignore_index: int = -100) -> Tensor:
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        tokens[:, 1:].reshape(-1),
        ignore_index=ignore_index,
    )


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def expected_parameter_count(c: PRAXISConfig) -> int:
    """Exact analytical parameter count matching PRAXISModel instantiation."""
    c.validate()
    d = c.d_model
    hq = c.query_heads
    hkv = c.kv_heads
    dh = d // hq
    kv_dim = hkv * dh
    r = c.ctx_rank

    total = c.vocab_size * d + d  # tied embedding + final RMSNorm
    first_anchor_seen = False
    for kind in c.full_schedule():
        if kind == "kram":
            p = d  # n1
            if c.use_key_ctx:
                p += d * r + 2 * r * d
            p += 3 * d * d  # qkv
            p += 2 * (d * hq + hq)  # decay, write
            p += hq  # q_scale
            if c.use_head_gate:
                p += d * hq + hq
            p += d * d  # out_proj
            p += d + 3 * d * c.ffn_hidden  # n2 + SwiGLU
            total += p
        elif kind == "anchor_kv":
            p = d  # n1
            if c.use_key_ctx:
                p += d * r + r * d + r * kv_dim
            p += d * d + 2 * d * kv_dim + d * d  # q, k, v, o
            if c.use_qk_norm:
                p += 2 * dh + hq  # q_norm, k_norm, logit_scale
            if c.use_v_res and first_anchor_seen:
                p += hkv
            first_anchor_seen = True
            p += d + 3 * d * c.ffn_hidden
            total += p
        elif kind == "anchor_shared":
            p = d  # n1
            if c.use_key_ctx:
                p += d * r + r * d
            p += d * d + d * d  # q, o
            if c.use_qk_norm:
                p += dh + hq  # q_norm, logit_scale
            p += d + 3 * d * c.ffn_hidden_shared
            total += p
    return total
