# Harbor Task: Training DataLoader Random Read Zero-GPU Diff Mining (`dataloader_storage`)

## Objective

Run real `IndexedTraceFile` random indexed reads across single-worker vs multi-worker (`w=1` vs `w=8`) and local disk vs `tmpfs` memory disk on real trace JSONL files to isolate concurrency bottlenecks and storage tail latency.

## Required Checks

1. Zero parse or read errors across all sampled records.
2. Compare `w=8` scaling speedup against `w=1` and contrast disk vs `tmpfs` elapsed time to separate I/O medium bottlenecks from lock/sharding/GIL contention.
3. Attribute findings strictly to `storage_product` or `metaops_self`.
