"""Local controlled training for GQA/MHA and repaired retrieval tasks."""
from __future__ import annotations
import argparse,csv,json,random,time
from pathlib import Path
import torch
from gqa_model import GQAConfig,GQATransformer,next_token_loss,parameter_count
from retrieval_tasks import *

def delayed_copy(batch,length,vocab,g):
 a=torch.randint(4,vocab,(batch,length//2),generator=g);return torch.cat((a,a),1)
def make(kind,vocab,width,length):
 return GQATransformer(GQAConfig(vocab_size=vocab,d_model=width,layers=3,query_heads=4,kv_heads=1 if kind=="gqa" else 4,ffn_hidden=2*width,max_context=length+2,backend="math"))
def run(a):
 random.seed(a.seed);torch.manual_seed(a.seed);g=torch.Generator().manual_seed(a.seed);torch.set_num_threads(1);m=make(a.model,a.vocab,a.width,a.length);o=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=0.0);start=time.perf_counter()
 for step in range(a.steps):
  o.zero_grad(set_to_none=True)
  if a.task=="copy":x=delayed_copy(a.batch,a.length,a.vocab,g);loss=next_token_loss(m(x),x)
  elif a.task=="assoc":b=unique_associative(a.batch,a.records,a.distractors,a.distance,a.vocab,g);loss=answer_loss(m(b.tokens),b)
  else:
   b=code_copy_batch(a.batch,a.kind,a.length//2,a.vocab,a.seed*100000+step);loss=code_copy_loss(m(b.tokens),b)
  loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.0));o.step()
 elapsed=time.perf_counter()-start;m.eval();scores=[]
 for e in range(a.eval_batches):
  if a.task=="copy":x=delayed_copy(a.batch,a.length,a.vocab,g);z=m(x);scores.append(float((z[:,a.length//2-1:-1].argmax(-1)==x[:,a.length//2:]).float().mean()))
  elif a.task=="assoc":b=unique_associative(a.batch,a.records,a.distractors,a.distance,a.vocab,g);scores.append(answer_accuracy(m(b.tokens),b))
  else:b=code_copy_batch(a.batch,a.kind,a.length//2,a.vocab,999000+a.seed*100+e);scores.append(code_copy_accuracy(m(b.tokens),b))
 return {"model":a.model,"task":a.task,"seed":a.seed,"steps":a.steps,"length":a.length,"parameters":parameter_count(m),"seconds":round(elapsed,4),"tokens_per_second":round(a.steps*a.batch*a.length/elapsed,2),"exact_accuracy":round(sum(scores)/len(scores),6),"final_loss":round(float(loss.detach()),6),"gradient_norm":round(grad,6),"records":a.records,"distractors":a.distractors,"distance":a.distance,"payload_kind":a.kind}
def main():
 p=argparse.ArgumentParser();p.add_argument("--model",choices=["gqa","mha"],default="gqa");p.add_argument("--task",choices=["copy","assoc","code"],default="copy");p.add_argument("--vocab",type=int,default=64);p.add_argument("--width",type=int,default=32);p.add_argument("--length",type=int,default=32);p.add_argument("--steps",type=int,default=1000);p.add_argument("--batch",type=int,default=8);p.add_argument("--lr",type=float,default=3e-3);p.add_argument("--seed",type=int,default=0);p.add_argument("--records",type=int,default=4);p.add_argument("--distractors",type=int,default=4);p.add_argument("--distance",type=int,default=8);p.add_argument("--kind",default="identifier");p.add_argument("--eval-batches",type=int,default=8);p.add_argument("--output",type=Path);a=p.parse_args();r=run(a);print(json.dumps(r,indent=2));
 if a.output:
  exists=a.output.exists()
  with a.output.open("a",newline="") as f:
   w=csv.DictWriter(f,fieldnames=list(r));
   if not exists:w.writeheader()
   w.writerow(r)
if __name__=="__main__":main()
