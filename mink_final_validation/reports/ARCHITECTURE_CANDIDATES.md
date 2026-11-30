# Architecture candidates

## Control: verified GQA Transformer

The executable control is `src/gqa_model.py`: causal GQA, RoPE, RMSNorm before attention/FFN, SwiGLU, residuals, and tied embedding/output weights. CPU tests passed forward/backward finite checks and future-suffix causality. Executable counts are 41,103,872 parameters for the 6-layer pilot and 313,467,904 for the 24-layer target.

## Candidates

| Candidate | Proposed ordering | Status | Parameter status |
|---|---|---|---|
| A: official KDA + GQA | `(KDA, KDA, KDA, GQA) × 6` | UNVERIFIED / not integrated | BLOCKED: exact official module must be instantiated |
| B: official GDN + GQA | `(GDN, GDN, GDN, GQA) × 6` | UNVERIFIED / not integrated | BLOCKED: exact official module must be instantiated |
| 1:1 variants | Alternating recurrent/GQA, only after A/B interfaces are known | PLANNED | BLOCKED |

KDA/GDN positional/state mechanisms, layer wrapping, residual/norm placement, packed sequence behavior, and exact parameter counts must come from a real pinned upstream integration. No homemade recurrence has been added. No hybrid is within the required 1% parameter band yet.
