# Vocabulary parameter impact

`VOCABULARY_SWEEP.csv` is an analytical sweep using the actual tied-embedding GQA formula. All vocabulary sizes are proposed model configurations, not trained tokenizers.

| Vocabulary | Target vocabulary parameters (d=1024) | Target total, fixed body | Pilot vocabulary parameters (d=512) | Pilot total, fixed body |
|---:|---:|---:|---:|---:|
| 16K | 16,384,000 | 280,699,904 | 8,192,000 | 24,719,872 |
| 24K | 24,576,000 | 288,891,904 | 12,288,000 | 28,815,872 |
| 32K | 32,768,000 | 297,083,904 | 16,384,000 | 32,911,872 |
| 40K | 40,960,000 | 305,275,904 | 20,480,000 | 37,007,872 |
| 48K | 49,152,000 | 313,467,904 | 24,576,000 | 41,103,872 |
| 64K | 65,536,000 | 329,851,904 | 32,768,000 | 49,295,872 |

With tied weights, the vocabulary is stored once, but output computation still scales with `V`: per 1024-d model position it produces `V` logits. The sweep records a BF16 logit tensor of 32,000 bytes at 16K, 96,000 bytes at 48K, and 128,000 bytes at 64K per batch/sequence position. These are element-buffer estimates only; they do not measure full runtime memory or softmax latency.

For a fixed 313,467,904-parameter target, a 32K vocabulary would theoretically leave 16,384,000 extra parameters compared with the present 48K fixed-body design. How to use that capacity is a future architecture proposal, not a modification made here.
