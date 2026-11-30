# Requirements and metrics

The objective is time-to-quality, not minimum nominal FLOPs. A candidate must be causal, stable, retrieval-capable, reproducible, and implementable on ROCm.

| Objective | Operational metric / gate |
|---|---|
| Exact retention | token-exact delayed copy and randomized code-like payload accuracy by distance |
| Associative retrieval | exact queried-value accuracy against key collisions/distractors |
| Local competence | validation CE and exact local-prediction accuracy |
| Training efficiency | CE/retrieval against identical token, FLOP, and wall-clock budgets |
| Runtime | measured training tok/s, prefill/decode latency, peak allocated memory |
| Decode memory | bytes/token and cache growth through 2K–32K contexts |
| Robustness | at least three seeds, variable lengths/positions, causal perturbation at every position |

Constraints: random initialization for the final model; local CPU only for tiny references; no large datasets/cloud work here; no unverified throughput claim. 6B/10B/15B/30B/100B are scenarios, not capability guarantees. Architecture cannot compensate for bad, duplicated, or illegally obtained data.
