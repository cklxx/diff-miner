# Harbor Task: Checkpoint Storage Zero-GPU Diff Mining (`ckpt_storage`)

## Objective

Execute real Zero-GPU distributed checkpoint save/load benchmarks (`gdcp-megatron/dcp`, `gdcp-megatron/hf`, and `native-dcp/dcp`) across single-node multi-rank or multi-node pure-CPU topologies (`TP×DP×PP`), verify byte integrity, and isolate concrete storage anomalies.

## Required Checks

1. Every variant must exit with code `0` and pass `load.byte_verified == true`.
2. Measure small-write syscall amplification (`pwrite_ops`, `mean_pwrite_kib`) and `range_calls` across scale levels (e.g., 2 Ranks vs 8 Ranks).
3. Measure non-payload control-plane overhead (`cpu_plan_s`, `commit_s`, `collective_s`, `accessor_s`) versus `payload_io_s`.
4. Compare `gdcp-megatron` variants against `native-dcp` under identical topology and attribute findings strictly to `storage_product` or `metaops_self`.
