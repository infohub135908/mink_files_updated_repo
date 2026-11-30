from pathlib import Path
import sys,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from gqa_model import *

def main():
 torch.set_num_threads(1);c=GQAConfig(vocab_size=64,d_model=32,layers=3,query_heads=4,kv_heads=1,ffn_hidden=64,max_context=64);m=GQATransformer(c);x=torch.randint(0,64,(2,33));y=m(x);assert y.shape==(2,33,64) and parameter_count(m)==expected_parameter_count(c) and torch.isfinite(y).all()
 for t in range(33):
  z=x.clone();z[:,t+1:]=(z[:,t+1:]+11)%64;assert torch.equal(y[:,:t+1],m(z)[:,:t+1]),t
 next_token_loss(y,x).backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
 target=mink_313m_config("math");assert expected_parameter_count(target)==313467904
 print("PASS GQA shapes, RoPE causal suffix perturbation, gradients; target parameters=313467904")
if __name__=="__main__":main()
