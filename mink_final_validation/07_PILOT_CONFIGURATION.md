# AMD pilot configuration

`benchmarks/pilot_config.json` specifies a 41,103,872-parameter pilot with the same mechanism as the target: GQA, RoPE, RMSNorm, SwiGLU, tied weights and BF16. It is deliberately smaller than the requested 20–50M range's upper limit.

| Pilot field | Value |
|---|---|
| Vocab / width / layers | 48,000 / 512 / 6 |
| Q / KV heads / head width | 8 / 2 / 64 |
| FFN hidden | 1,366 |
| Precision | BF16 |
| Initial sequence lengths | 2K then 4K |
| Backend | explicit verified ROCm FlashAttention-2 only |
| Checkpointing | no-checkpoint and activation-checkpointed measurements |

For each length and checkpointing setting, measure forward/backward time, train tok/s, peak allocated/reserved VRAM, optimizer-state memory, NaN/Inf incidence, data-loader throughput, GPU utilization, checkpoint save checksum/load/resume, and attention backend. Record batch/microbatch and gradient accumulation. Do not move past 2K unless it is stable; do not move past 4K unless memory/throughput justify it.

The pilot is **prepared but not launched**. No paid service, cloud resource, or AMD host was provisioned.
