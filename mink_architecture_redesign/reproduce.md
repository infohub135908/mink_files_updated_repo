# Reproduce

Run in `D:\code\mink\mink_architecture_redesign`:

```powershell
python -m py_compile src\models.py src\train_synthetic.py tests\test_core.py tests\test_retrieval_protocol.py benchmarks\estimate_scale.py
python tests\test_core.py
python tests\test_retrieval_protocol.py
python benchmarks\estimate_scale.py
python src\train_synthetic.py --model transformer --task copy --length 32 --width 32 --steps 1000 --batch 8 --eval-batches 16 --seed 0 --threads 1 --output benchmarks\longer_runs.csv
python src\train_synthetic.py --model hybrid --task copy --length 32 --width 32 --steps 1000 --batch 8 --eval-batches 16 --seed 0 --threads 1 --output benchmarks\longer_runs.csv
python src\train_synthetic.py --model transformer --task associative --length 32 --width 32 --steps 1000 --batch 8 --eval-batches 16 --seed 0 --threads 1 --output benchmarks\longer_runs.csv
python src\train_synthetic.py --model hybrid --task associative --length 32 --width 32 --steps 1000 --batch 8 --eval-batches 16 --seed 0 --threads 1 --output benchmarks\longer_runs.csv
```

The recorded environment is CPU-only Python 3.14.6 / PyTorch 2.14.0+cpu. The scale script makes analytical estimates, not performance claims.
