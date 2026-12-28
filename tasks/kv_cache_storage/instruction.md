# Harbor Task: Inference KV Cache Zero-GPU Diff Mining (`kv_cache_storage`)

## Objective

Run real Zero-GPU multi-tier KV Cache benchmarks comparing POSIX local disk, Linux `tmpfs` memory disk, in-memory adapter, and `MetaMFlashKVClient` (4 KiB sparse async writes) vs `MetaCuFile` on pure CPU node(s).

## Required Checks

1. Multi-version prefix reuse across all turns must pass 100% byte-level verification with zero cross-version corruption.
2. Quantify disk vs `tmpfs` P99 latency amplification and throughput ratio.
3. Inspect sparse 4 KiB block apparent file size amplification and GPUDirect KV interception accuracy.
4. Attribute findings strictly to `storage_product` or `metaops_self`.
