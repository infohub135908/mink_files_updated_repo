# Reproduce

From `D:\code\mink\mink_final_validation`:

```powershell
python -m py_compile src\gqa_model.py src\retrieval_tasks.py src\train_eval.py src\amd_smoke_test.py tests\test_gqa.py tests\test_retrieval_tasks.py
python tests\test_gqa.py
python tests\test_retrieval_tasks.py
foreach ($seed in @(0,1,2)) {
  python src\train_eval.py --model gqa --task copy --steps 1000 --seed $seed --output benchmarks\comparison_results.csv
  python src\train_eval.py --model mha --task copy --steps 1000 --seed $seed --output benchmarks\comparison_results.csv
}
python src\train_eval.py --model gqa --task assoc --records 4 --distractors 4 --distance 8 --steps 1000 --seed 0 --output benchmarks\comparison_results.csv
python src\train_eval.py --model gqa --task assoc --records 4 --distractors 4 --distance 8 --steps 5000 --seed 0 --output benchmarks\comparison_results.csv
foreach ($kind in @('identifier','function','variable','path','command','hex','number','fragment','config','punctuation')) {
  python src\train_eval.py --model gqa --task code --vocab 260 --length 64 --kind $kind --steps 1000 --seed 0 --output benchmarks\code_retrieval_results.csv
}
```

On an approved isolated MI300X Linux host only, after verifying the pinned image and installing a compatible `flash_attn` ROCm build:

```bash
python src/amd_smoke_test.py --length 2048 --batch 1 --heads 16 --kv-heads 4 --head-dim 64
```

The local environment is CPU-only. Do not interpret a local result as an AMD benchmark.
