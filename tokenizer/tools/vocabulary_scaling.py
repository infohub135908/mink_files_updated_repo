"""Bounded BPE vocabulary-size scaling using the incremental trainer."""
from __future__ import annotations
import argparse, csv, hashlib, sys, time, tracemalloc, uuid
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mink_tokenizer.bpe import ByteBPETokenizer
from mink_tokenizer.bpe_train_fast import train_fast
from mink_tokenizer.bpe_fast import FastByteBPETokenizer


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("train", type=Path); parser.add_argument("test", type=Path); parser.add_argument("--sizes", default="320,512,1024"); parser.add_argument("--output", type=Path, required=True); args = parser.parse_args()
    train = args.train.read_bytes()[:100_000]; test = args.test.read_bytes(); docs = [train[index:index + 2048] for index in range(0, len(train), 2048)]; rows=[]
    for requested in map(int, args.sizes.split(",")):
        tracemalloc.start(); started=time.perf_counter(); reference=train_fast(ByteBPETokenizer, docs, requested); train_seconds=time.perf_counter()-started; _, peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
        fast=FastByteBPETokenizer.from_reference(reference); started=time.perf_counter(); encoded=fast.encode_bytes(test); encode_seconds=time.perf_counter()-started
        assert fast.decode_bytes(encoded.ids)==test
        rows.append({"run_id":f"vocab-scaling-{uuid.uuid4()}","candidate":"byte_bpe_incremental_plus_fast_encoder","requested_vocab_size":requested,"actual_vocab_size":reference.vocab_size,"train_bytes":len(train),"train_sha256":hashlib.sha256(train).hexdigest(),"test_bytes":len(test),"test_sha256":hashlib.sha256(test).hexdigest(),"learned_tokens":reference.vocab_size-259,"training_seconds":train_seconds,"training_bytes_per_second":len(train)/train_seconds,"training_peak_tracemalloc_bytes":peak,"test_tokens":len(encoded.ids),"tokens_per_byte":len(encoded.ids)/len(test),"bytes_per_token":len(test)/len(encoded.ids),"encode_seconds":encode_seconds,"encode_bytes_per_second":len(test)/encode_seconds,"reconstruction":"PASS"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w",newline="",encoding="utf-8") as handle: writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(f"WROTE {len(rows)} vocabulary scaling rows")


if __name__ == "__main__": main()
