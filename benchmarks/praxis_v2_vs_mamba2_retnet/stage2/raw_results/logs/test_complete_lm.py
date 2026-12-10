import sys
sys.path.insert(0, r"D:\mink_files_updated_repo\benchmarks\praxis_v2_vs_mamba2_retnet\stage2\common")
from benchmark_interface import (
    PraxisV2LMConfig, PraxisV2LMAdapter,
    Mamba2LMConfig, Mamba2LMAdapter,
    RetNetLMConfig, RetNetLMAdapter,
)
import torch, torch.nn.functional as F
torch.manual_seed(0)

V = 259; B = 2; T = 8

# PRAXIS v2 complete LM
pa = PraxisV2LMAdapter(PraxisV2LMConfig(
    vocab_size=V, d_model=16, layers=4, query_heads=4, kv_heads=1,
    ffn_hidden=32, ffn_hidden_shared=32, ctx_rank=8, chunk_size=4))
tok = torch.randint(0, V, (B, T))
logits = pa.forward(tok)
loss = pa.compute_loss(tok); loss.backward()
pr = pa.parameter_report()
print("PRAXIS LM: logits %s loss=%.4f params=%d tied=%d" % (
    tuple(logits.shape), loss.item(), pr["total_parameters"], pr["tied_parameters_counted_once"]))

# Mamba-2 complete LM
ma = Mamba2LMAdapter(Mamba2LMConfig(
    vocab_size=V, d_model=16, d_state=8, d_conv=4, expand=2, headdim=8, ngroups=1,
    chunk_size=4, tie_embeddings=True))
tok2 = torch.randint(0, V, (B, T))
logits2 = ma.forward(tok2)
loss2 = ma.compute_loss(tok2); loss2.backward()
pr = ma.parameter_report()
print("Mamba-2 LM: logits %s loss=%.4f params=%d tied=%d" % (
    tuple(logits2.shape), loss2.item(), pr["total_parameters"], pr["tied_parameters_counted_once"]))

# RetNet complete LM (experimental wrapper)
ra = RetNetLMAdapter(RetNetLMConfig(
    vocab_size=V, embed_dim=16, value_dim=16, num_heads=4, ffn_dim=64,
    layers=4, recurrent_chunk_size=4, tie_embeddings=True))
tok3 = torch.randint(0, V, (B, T))
logits3 = ra.forward(tok3)
loss3 = ra.compute_loss(tok3); loss3.backward()
pr = ra.parameter_report()
print("RetNet LM: logits %s loss=%.4f params=%d tied=%d full_decoder=%s" % (
    tuple(logits3.shape), loss3.item(), pr["total_parameters"],
    pr["tied_parameters_counted_once"], ra.full_decoder_available))

print("ALL COMPLETE LM ADAPTERS OK")
