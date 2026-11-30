# Mathematical and complexity audit

## Parameter count

With GQA fraction `r=Hkv/Hq=.25`, tied embedding and SwiGLU hidden `m`, approximate parameters are

```text
P = Vd + L[(2+2r)d^2 + 3dm + 2d] + V.
```

Attention contains Q, K, V, O; MLP contains gate, up, down. `benchmarks/estimate_scale.py` evaluates the exact rounded choices.

## Cost

Dense projections/MLP dominate at short context. A conventional training estimate is `~6P` FLOPs/token. It is insufficient at long contexts: causal attention has forward `4*T^2*d` FLOPs/layer per sequence (QK and AV); using a factor three for backward gives an analytical increment `~12*L*T*d` FLOPs/token. FlashAttention changes memory traffic/intermediate storage, not this arithmetic. GQA reduces KV-cache/projection parameters but not the QK/AV attention arithmetic for fixed `d`.

For the HGD delta read/write state per head is `[dh,dh]`; update/read cost is `Theta(d*dh)` per token per delta layer and recurrent state is `H*dh^2` values/layer. A naïve Python recurrence is sequential; scalable training must use an independently validated chunkwise scan implementation.

## Memory

BF16 parameters + gradients + FP32 master + Adam moments are approximately 16 bytes/parameter (optimizer choices vary): 5.0/8.1/12.3 GB at 313.5M/508.9M/767.6M. This excludes activations. FlashAttention avoids materializing `T^2` probabilities, but residual/MLP activations remain `Theta(B*T*d*L)` absent checkpointing. Exact peak memory is framework, kernel, checkpointing, microbatch, sequence, and allocator dependent; it must be measured on MI300X.

## Unresolved questions

No theory here proves GQA's code recall, a delta state's retention, data efficiency, or AMD speed. The HGD schedule has no demonstrated advantage. Parameter/fLOP estimates are analytical and explicitly not benchmarks.
