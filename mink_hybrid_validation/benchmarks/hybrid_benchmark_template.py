"""AMD-only measurement template. It fails until a verified adapter is supplied."""
from __future__ import annotations
import argparse, csv, time, torch
def main():
 p=argparse.ArgumentParser();p.add_argument("--adapter",required=True,help="verified adapter module path; no default");p.add_argument("--length",type=int,choices=[2048,4096,8192],required=True);p.add_argument("--checkpointing",action="store_true");p.add_argument("--warmup",type=int,default=10);p.add_argument("--steps",type=int,default=30);p.add_argument("--output",default="throughput_results.csv");a=p.parse_args()
 if not torch.cuda.is_available() or not torch.version.hip:raise RuntimeError("AMD HIP required")
 raise RuntimeError("No adapter is provided in this workspace. Do not replace this with a Python recurrent approximation; first pass official FLA parity.")
if __name__=="__main__":main()
