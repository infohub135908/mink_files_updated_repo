"""Analytical configuration and compute estimates; produces no hardware benchmark."""
from __future__ import annotations
import csv
from pathlib import Path


def estimate(d: int, layers: int, vocab: int = 48000, kv_fraction: float = .25) -> int:
    # Tied embedding; GQA attention (Q + K + V + O) and SwiGLU (3*d*2.667d).
    embedding = vocab * d
    attention = (2 + 2 * kv_fraction) * d * d
    mlp = 3 * d * round(2.667 * d)
    norms = 2 * d
    return embedding + layers * (attention + mlp + norms) + vocab


def main() -> None:
    configs = [("MINK-300M",1024,24),("MINK-500M",1280,26),("MINK-750M",1536,28)]
    budgets = (6,10,15,30,100)
    rows=[]
    for name,d,layers in configs:
        p=estimate(d,layers)
        for b in budgets:
            param_only=6*p*(b*1e9)
            # A stated *analytical* training attention increment at sequence length 8K:
            # 12*layers*T*d FLOPs/token, assuming 3x forward attention for backward.
            per_token=6*p+12*layers*8192*d
            rows.append({"configuration":name,"d_model":d,"layers":layers,"parameters":p,"tokens_billions":b,"six_p_flops":f"{param_only:.4e}","estimated_flops_at_8k":f"{per_token*b*1e9:.4e}","hours_at_200_TFLOPs_s":round(per_token*b*1e9/(200e12*3600),2),"hours_at_400_TFLOPs_s":round(per_token*b*1e9/(400e12*3600),2)})
    path=Path(__file__).with_name("scaling_estimates.csv")
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for row in rows: print(row)

if __name__ == "__main__": main()
