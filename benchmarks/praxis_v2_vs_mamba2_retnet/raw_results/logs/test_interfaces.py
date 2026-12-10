import sys
sys.path.insert(0, r"D:\code\mink\benchmarks\praxis_v2_vs_mamba2_retnet")
from adapters.common_interface import make_interface, BenchmarkConfig, cpu_only
import torch

cpu_only()
cfg = BenchmarkConfig()

# PRAXIS v2 (complete model)
p = make_interface("praxis_v2")
p.construct(cfg)
tok = torch.randint(0, cfg.praxis_vocab_size, (cfg.batch_size, cfg.seq_len))
logits = p.forward(tok)
loss = p.compute_loss(tok)
loss.backward()
pc = p.parameter_count()
print("PRAXIS v2 [%s]: logits %s loss=%.4f params=%d" % (
    p.metadata.testing_level, tuple(logits.shape), loss.item(), pc["total_parameters"]))

# Mamba-2 (architecture core)
m = make_interface("mamba2")
m.construct(cfg)
u = torch.randn(cfg.batch_size, cfg.seq_len, cfg.mamba_d_model)
out = m.forward(u)
target = torch.randn_like(out)
loss = m.compute_loss(u, target)
loss.backward()
pc = m.parameter_count()
print("Mamba-2 [%s]: out %s loss=%.4f params=%d" % (
    m.metadata.testing_level, tuple(out.shape), loss.item(), pc["total_parameters"]))

# RetNet (architecture core) - all modes
for mode in ["parallel", "recurrent", "chunkwise"]:
    r = make_interface("retnet")
    r.construct(cfg)
    r.set_mode(mode, chunk_size=cfg.retnet_chunk_size)
    x = torch.randn(cfg.batch_size, cfg.seq_len, cfg.retnet_embed_dim)
    out = r.forward(x)
    tgt = torch.randn_like(out)
    loss = r.compute_loss(x, tgt)
    loss.backward()
    pc = r.parameter_count()
    print("RetNet [%s] mode=%s: out %s loss=%.4f params=%d" % (
        r.metadata.testing_level, mode, tuple(out.shape), loss.item(), pc["total_parameters"]))

print("All interfaces OK")
