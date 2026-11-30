"""Audit only the verified GQA counts; recurrent candidates require installed FLA."""
from __future__ import annotations
import csv
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"mink_final_validation"/"src"))
from gqa_model import mink_313m_config,expected_parameter_count,GQAConfig

def main() -> None:
 main_cfg=mink_313m_config("math")
 pilot=GQAConfig(vocab_size=48000,d_model=512,layers=6,query_heads=8,kv_heads=2,ffn_hidden=1366,max_context=4096,backend="math")
 rows=[
 {"candidate":"GQA Transformer control","scale":"main","layers":"24 GQA","parameters":expected_parameter_count(main_cfg),"verification":"verified executable closed-form","target_delta_percent":"0.000","status":"available"},
 {"candidate":"GQA Transformer control","scale":"pilot","layers":"6 GQA","parameters":expected_parameter_count(pilot),"verification":"verified executable closed-form","target_delta_percent":"0.000","status":"available"},
 {"candidate":"Pure KDA (official FLA)","scale":"main","layers":"24 KDA","parameters":"UNAVAILABLE","verification":"requires installed pinned FLA model/config; no approximation used","target_delta_percent":"UNAVAILABLE","status":"blocked"},
 {"candidate":"KDA + GQA hybrid","scale":"main","layers":"(KDA,KDA,KDA,GQA) x 6","parameters":"UNAVAILABLE","verification":"requires FLA KDA plus exact custom hybrid assembly","target_delta_percent":"UNAVAILABLE","status":"blocked"},
 {"candidate":"Pure Gated DeltaNet (official FLA)","scale":"main","layers":"24 GDN","parameters":"UNAVAILABLE","verification":"requires installed pinned FLA model/config; no approximation used","target_delta_percent":"UNAVAILABLE","status":"blocked"},
 {"candidate":"GDN + GQA hybrid","scale":"main","layers":"(GDN,GDN,GDN,GQA) x 6","parameters":"UNAVAILABLE","verification":"requires FLA GDN plus exact custom hybrid assembly","target_delta_percent":"UNAVAILABLE","status":"blocked"},
 {"candidate":"Integral DeltaNet","scale":"research","layers":"upstream config only","parameters":"UNAVAILABLE","verification":"upstream declares CUDA PyTorch requirement; no ROCm test","target_delta_percent":"UNAVAILABLE","status":"research-only"},]
 path=Path(__file__).resolve().parents[1]/"parameter_comparison.csv"
 with path.open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 for r in rows:print(r)
if __name__=="__main__":main()
