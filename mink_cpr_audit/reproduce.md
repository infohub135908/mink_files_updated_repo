# Reproduction

Run from `D:\code\mink\mink_cpr_audit` with Python 3.14 and CPU PyTorch installed.

```powershell
python -m py_compile model.py train_synthetic.py test_causality.py test_retrieval.py test_ablation.py benchmark.py
python test_causality.py
python test_ablation.py --steps 100 --length 32 --output ablation_results.csv
python benchmark.py
```

Run the four short synthetic tasks:

```powershell
foreach ($task in @('local','periodic','copy','associative')) {
  foreach ($model in @('cpr','transformer')) {
    python train_synthetic.py --model $model --task $task --length 32 --levels 3 --steps 100 --eval-batches 8 --seed 0 --threads 1 --output synthetic_results.csv
  }
}
```

Run the two-seed delayed-copy gate:

```powershell
foreach ($seed in @(2,3)) {
  python train_synthetic.py --model cpr --task copy --length 32 --levels 3 --steps 1000 --eval-batches 16 --seed $seed --threads 1 --output copy_gate_results.csv
  python train_synthetic.py --model transformer --task copy --length 32 --levels 3 --steps 1000 --eval-batches 16 --seed $seed --threads 1 --output copy_gate_results.csv
}
```

Run literal retrieval payload tests:

```powershell
python test_retrieval.py --model cpr --steps 1000 --train-length 32 --seed 11 --output retrieval_cpr.csv
python test_retrieval.py --model transformer --steps 1000 --train-length 32 --seed 11 --output retrieval_transformer.csv
```

The environment used for the recorded results was Python 3.14.6 and `torch 2.14.0+cpu`, single CPU thread. Results are stochastic unless the stated seeds and settings are retained. This reference's files use no external datasets and no GPU.
