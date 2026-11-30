# Reproduce

Run in `D:\code\mink\mink_hybrid_validation`:

```powershell
python -m py_compile src\upstream_fla_preflight.py src\parameter_audit.py src\amd_hybrid_smoke.py benchmarks\hybrid_benchmark_template.py tests\test_schedule.py
python src\parameter_audit.py
python tests\test_schedule.py
python src\upstream_fla_preflight.py
```

The final command intentionally fails on this CPU-only local host. This is expected and confirms that it does not benchmark an unverified recurrent fallback.

On an approved MI300X host only, use the recorded `locks/amd_fla_environment.lock` as a starting point, pin the actual FLA commit/image digest, then run:

```bash
python src/upstream_fla_preflight.py
python src/amd_hybrid_smoke.py
```

Do not run `hybrid_benchmark_template.py` until an official-FLA-parity-validated adapter is added. No cloud resource should be provisioned by these scripts.
