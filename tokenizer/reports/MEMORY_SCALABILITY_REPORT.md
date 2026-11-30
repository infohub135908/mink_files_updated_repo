# Memory scalability report

| Unit / output path | Peak private | Throughput |
| --- | ---: | ---: |
| Whole 1 MiB document | 282.2 MB | 371 KB/s |
| 4 KiB documents, callback | 39.3 MB | 829 KB/s |
| 16 KiB documents, callback | 43.6 MB | 831 KB/s |
| 64 KiB documents, callback | 61.0 MB | 605 KB/s |
| 256 KiB documents, callback | 123.5 MB | 489 KB/s |
| 64 KiB documents, durable shard | 65.7 MB | 318 KB/s |

The document boundary is an explicit performance/memory control. On this corpus, 16 KiB had the best observed callback throughput among the measured choices, while 4 KiB used the least observed process memory. Token counts differ slightly between document sizes because documents are independent BPE contexts; that is expected semantics, not an encoder mismatch.

This establishes bounded active-memory behavior for streams of bounded documents. It does not establish a fixed bound for an unbounded individual document, since exact BPE requires document-wide merge context in the current implementation.
