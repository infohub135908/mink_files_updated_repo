# Environment profile

- OS: Windows 11 (`10.0.26200`).
- CPU: Intel Core i7-10700 family; 16 logical CPUs.
- RAM: 8,322,273,280 bytes (~7.75 GiB).
- Python: 3.14.6; dependency-free native tokenizer implementation.
- `fla`, `triton`, CUDA/HIP: absent; irrelevant to CPU tokenizer measurements.
- Rust `rustc`/`cargo`: unavailable. No native-runtime performance is claimed.

Benchmarks ran as one Python process with no parallel worker pool. All corpora used here are MINK-authored synthetic data, never GPT-Nano or Microcore material.
