from __future__ import annotations
import importlib.util
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[3]; PHASE=ROOT/'phase_x_v2'
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('x1v3',PHASE/'src'/'praxis_v3.py'); assert spec and spec.loader
m=importlib.util.module_from_spec(spec); sys.modules['x1v3']=m; spec.loader.exec_module(m)

def model():
    return m.PRAXISV3Model(m.PRAXISV3Config(vocab_size=64,d_model=32,layers=8,query_heads=4,kv_heads=1,ffn_hidden=42,ffn_hidden_shared=45,ctx_rank=16,chunk_size=8,max_context=160)).eval()

@torch.no_grad()
def test_long_irregular_singleton_streaming_and_reset():
    torch.manual_seed(77); net=model(); x=torch.randint(0,64,(2,97)); full,_=net.forward_with_state(x)
    st=None; out=[]; start=0
    for n in [1,7,3,16,1,32,5,32]:
        y,st=net.forward_with_state(x[:,start:start+n],st); out.append(y); start+=n
    assert torch.allclose(full,torch.cat(out,1),atol=1e-4,rtol=1e-4)
    # A fresh document must not retain any cache from the earlier document.
    fresh,_=net.forward_with_state(x[:,:13]); again,_=net.forward_with_state(x[:,:13])
    assert torch.allclose(fresh,again,atol=1e-6,rtol=1e-6)

@torch.no_grad()
def test_batch_independence_under_streaming():
    torch.manual_seed(78); net=model(); a=torch.randint(0,64,(1,43)); b=torch.randint(0,64,(1,43)); pair=torch.cat((a,b))
    state=None; chunks=[]
    for start,n in [(0,11),(11,1),(12,31)]:
        y,state=net.forward_with_state(pair[:,start:start+n],state); chunks.append(y)
    stream=torch.cat(chunks,1)[0]
    alone,_=net.forward_with_state(a)
    assert torch.allclose(stream,alone[0],atol=1e-4,rtol=1e-4)
