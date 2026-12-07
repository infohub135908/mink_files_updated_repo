"""System profiling, RAM measurement, and analytical FLOP estimation utilities."""
from __future__ import annotations

import os
import platform
import sys
from typing import Dict

import psutil
import torch

from src.baseline.gqa_model import GQAConfig
from src.model.config import PRAXISConfig


def environment_metadata() -> Dict[str, object]:
    proc = psutil.Process(os.getpid())
    vm = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu_count_logical": os.cpu_count(),
        "total_ram_bytes": int(vm.total),
        "rss_bytes": int(proc.memory_info().rss),
    }


def current_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def estimate_gqa_forward_flops_per_token(c: GQAConfig, seq_len: int) -> float:
    """Estimated forward FLOPs/token for GQATransformer (2*MACs)."""
    d = c.d_model
    dh = d // c.query_heads
    kv = c.kv_heads * dh
    per_layer_linear = 2.0 * (2 * d * d + 2 * d * kv + 3 * d * c.ffn_hidden)
    per_layer_attn = 2.0 * seq_len * d  # causal 1/2 factor * 2 (QK^T + PV) * 2 MACs
    head = 2.0 * d * c.vocab_size
    return c.layers * (per_layer_linear + per_layer_attn) + head


def estimate_praxis_forward_flops_per_token(c: PRAXISConfig, seq_len: int) -> float:
    """Estimated forward FLOPs/token for PRAXISModel (2*MACs)."""
    d = c.d_model
    hq = c.query_heads
    hkv = c.kv_heads
    dh = d // hq
    kv = hkv * dh
    r = c.ctx_rank
    chunk = min(c.chunk_size, max(seq_len, 1))
    total = 2.0 * d * c.vocab_size
    for kind in c.full_schedule():
        if kind == "kram":
            lin = 4 * d * d + (3 * d * r if c.use_key_ctx else 0) + 2 * d * hq + 3 * d * c.ffn_hidden
            if c.use_head_gate:
                lin += d * hq
            # WY intra + inter chunk matmuls (~6*dh*hq*(1 + chunk/dh) + solve)
            kram_core = 2.0 * (2 * chunk * d + 6 * dh * hq * (1.0 + chunk / max(dh, 1)))
            total += 2.0 * lin + kram_core
        elif kind == "anchor_kv":
            lin = 2 * d * d + 2 * d * kv + ((2 * d * r + kv * r) if c.use_key_ctx else 0) + 3 * d * c.ffn_hidden
            attn = 2.0 * seq_len * d
            total += 2.0 * lin + attn
        else:
            lin = 2 * d * d + (2 * d * r if c.use_key_ctx else 0) + 3 * d * c.ffn_hidden_shared
            attn = 2.0 * seq_len * d
            total += 2.0 * lin + attn
    return total
