# HBT performance audit

On the 102,400-byte mixed synthetic workload, HBT emitted 62,329 tokens versus BPE's 58,652 and encoded at 37,317 B/s versus reference BPE's 41,073 B/s. HBT remains less compressed and slower on this general mixed test.

Profiling attributes extra cost to regex span discovery, span allocation, prevented cross-span merges, and then BPE processing per segment. No HBT optimization is promoted. It remains an experimental negative result until a representative approved corpus demonstrates a targeted benefit.
