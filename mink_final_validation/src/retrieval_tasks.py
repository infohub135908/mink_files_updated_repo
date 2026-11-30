"""Unambiguous supervised retrieval tasks; random examples every batch."""
from __future__ import annotations
import random,string
from dataclasses import dataclass
import torch
from torch import Tensor

PAD,QUERY,ANSWER,SEP=0,1,2,3

@dataclass
class RetrievalBatch:
    tokens:Tensor; answer_positions:Tensor; answers:Tensor; metadata:dict


def unique_associative(
    batch:int,
    records:int,
    distractors:int,
    query_distance:int,
    vocab:int,
    g:torch.Generator,
    collision:bool=False,
    key_space_size:int|None=None,
    value_vocab_size:int|None=None,
)->RetrievalBatch:
    """Records are (key,value,SEP); only answer-position logits are supervised.

    In collision mode, a repeated key's *last preceding record wins* by definition.
    """
    if records < 1 or distractors < 0 or query_distance < 0:
        raise ValueError("records must be positive and distances must be non-negative")
    # IDs 0..3 are protocol tokens.  The remaining IDs are partitioned rather
    # than sampled from overlapping ranges: a key can never be a value.
    key_space_size = max(records, 8) if key_space_size is None else key_space_size
    value_vocab_size = vocab - 4 - key_space_size if value_vocab_size is None else value_vocab_size
    if key_space_size < records or value_vocab_size < records or 4 + key_space_size + value_vocab_size > vocab:
        raise ValueError("vocabulary cannot provide disjoint key and value namespaces")
    key_low,key_high=4,4+key_space_size
    value_low,value_high=key_high,key_high+value_vocab_size
    prefix=records*3; query_start=prefix+distractors+query_distance
    length=query_start+3
    x=torch.full((batch,length),PAD,dtype=torch.long)
    answers=[]
    for b in range(batch):
        keys=torch.randperm(key_space_size,generator=g)[:records]+key_low
        values=torch.randperm(value_vocab_size,generator=g)[:records]+value_low
        if collision and records>=2: keys[1]=keys[0] # explicit last-write-wins collision.
        for i,(k,v) in enumerate(zip(keys,values)): x[b,3*i:3*i+3]=torch.tensor([k,v,SEP])
        # Distractors deliberately exclude the stored keys and values.  This is
        # not necessary for label construction, but avoids accidental shortcut
        # cues in the tiny synthetic protocol.
        excluded=set(keys.tolist()) | set(values.tolist())
        filler=torch.tensor([i for i in range(4,vocab) if i not in excluded],dtype=torch.long)
        if not len(filler):
            raise ValueError("vocabulary has no non-record filler tokens")
        picks=torch.randint(len(filler),(distractors+query_distance,),generator=g)
        x[b,prefix:query_start]=filler[picks]
        choice=int(torch.randint(records,(1,),generator=g));query_key=keys[choice]
        if collision and query_key==keys[0]: choice=max(i for i in range(records) if keys[i]==query_key)
        x[b,query_start:query_start+3]=torch.tensor([QUERY,query_key,values[choice]])
        answers.append(values[choice])
    pos=torch.full((batch,),query_start+1,dtype=torch.long) # logit at key predicts answer next.
    return RetrievalBatch(x,pos,torch.tensor(answers),{
        "records":records,"distractors":distractors,"query_distance":query_distance,
        "collision":collision,"resolution":"last preceding key wins" if collision else "unique keys",
        "key_namespace":[key_low,key_high],"value_namespace":[value_low,value_high],
        "loss_scope":"answer token only",
    })


def answer_loss(logits:Tensor,b:RetrievalBatch)->Tensor:
    selected=logits[torch.arange(logits.shape[0]),b.answer_positions]
    return torch.nn.functional.cross_entropy(selected,b.answers)

@torch.no_grad()
def answer_accuracy(logits:Tensor,b:RetrievalBatch)->float:
    selected=logits[torch.arange(logits.shape[0]),b.answer_positions].argmax(-1)
    return float((selected==b.answers).float().mean())


_CHARS=string.ascii_letters+string.digits+"_/-.:;=<>!{}()[]+*"
def code_payload(kind:str,r:random.Random)->str:
    ident="".join(r.choice(string.ascii_letters+string.digits+"_") for _ in range(12));hx="".join(r.choice("0123456789abcdef") for _ in range(16));number="".join(r.choice(string.digits) for _ in range(18))
    return {"identifier":ident,"function":f"parse_{ident}","variable":f"{ident}_state","path":f"/srv/{ident}/src/{hx[:6]}.rs","command":f"git -C /srv/{ident} show {hx}","hex":"0x"+hx,"number":number,"fragment":f"if ({ident} != 0x{hx[:6]}) {{ return -1; }}","config":f"target={ident};timeout={number[:4]}","punctuation":"<<==::;;"*2}[kind]

def byte_encode(text:str,vocab:int)->list[int]:
    if vocab<260:raise ValueError("byte protocol requires vocab >= 260")
    return [4+b for b in text.encode("utf8")]

def code_copy_batch(batch:int,payload_kind:str,span:int,vocab:int,seed:int)->RetrievalBatch:
    """Synthetic byte/token protocol: payload then delimiter/query then exact payload.

    It is not the future MINK tokenizer. Payloads are randomized by seed/batch.
    Every payload-target token is supervised; filler has no loss.
    """
    r=random.Random(seed); rows=[];positions=[];answers=[]
    for _ in range(batch):
        ids=byte_encode(code_payload(payload_kind,r),vocab); prefix=(ids*((span+len(ids)-1)//len(ids)))[:span]
        row=prefix+[QUERY]+prefix; rows.append(row)
        positions.extend(range(span,2*span));answers.extend(prefix)
    x=torch.tensor(rows,dtype=torch.long)
    # positions index the token before each desired copied token: query -> first copy, then prior copy token.
    p=torch.tensor([span]+list(range(span+1,2*span)),dtype=torch.long)
    # answer loss interface is per batch; use dedicated evaluator for full span.
    return RetrievalBatch(x,p,torch.tensor(rows)[:,span+1:],{"kind":payload_kind,"protocol":"synthetic byte/token; randomized payloads"})

@torch.no_grad()
def code_copy_accuracy(logits:Tensor,b:RetrievalBatch)->float:
    # Output at QUERY then each prior copy token predicts the next copy token.
    pred=logits[:,b.answer_positions].argmax(-1)
    return float((pred==b.answers).float().mean())

def code_copy_loss(logits:Tensor,b:RetrievalBatch)->Tensor:
    return torch.nn.functional.cross_entropy(logits[:,b.answer_positions].reshape(-1,logits.shape[-1]),b.answers.reshape(-1))
