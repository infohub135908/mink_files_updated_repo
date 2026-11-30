# Baseline comparisons

## Executed local token-matched comparison

The actual GQA implementation is compared with an otherwise matching MHA model: width 32, 3 layers, 4 query heads, RoPE/RMSNorm/SwiGLU, batch 8, length 32, 1,000 delayed-copy optimization steps. GQA has one KV head (28,384 parameters); MHA has four (32,992). Thus this is token-matched and close-size, but **not parameter-matched**.

| Seed | GQA exact copy | MHA exact copy |
|---:|---:|---:|
| 0 | .992188 | .995117 |
| 1 | .999023 | .078125 |
| 2 | 1.000000 | .999023 |

The MHA seed-1 failure makes the baseline under-tuned or unstable under this tiny protocol. It would be improper to claim a GQA quality advantage. GQA’s CPU throughput was 22.1–23.5k tok/s; MHA’s 20.5–22.6k tok/s, but CPU math-backend timing is not an AMD result and the parameter counts differ.

## Not executed / not claimed

- FLOP-matched comparisons: not run. The GQA/MHA parameter difference and the lack of a validated FLOP profiler make the present runs unsuitable.
- Wall-clock-matched comparisons: not run as a separate fixed-time protocol.
- Gated Delta/attention comparison: not run. The available Python recurrence is explicitly excluded as a production Gated DeltaNet kernel, and no maintained ROCm-compatible kernel was installed or exercised.

The next comparison must match parameter count or report the difference, tune both models across three seeds, log estimated FLOPs, and repeat on the actual AMD backend.

For the repaired associative task, the 5,000-step seed-0 values were GQA .218750 and MHA .171875, both far below a usable result. This is included as a failure observation, not a GQA advantage claim.
