# Harbor Task: MetaOps Zero-GPU Self-Audit (`metaops_self`)

## Objective

Audit the `MetaOps` Zero-GPU simulation layer directly on pure CPU node(s) without physical GPUs:
1. Run `ckpt-sim` with `--device cpu` vs `--device meta` under identical model, engine, and topology, and validate parity via `metaops.verifier.verify_hard_gate`.
2. Compile `libmetaops_cuda.so` in place with `gcc` to verify zero C interposer build regressions.
3. Run the full `metaops` `pytest` suite.

## Required Checks

1. Disk file count, total bytes, byte verification status, and underlying `FileIO` / accessor call paths (`strided_calls`, `range_calls`) must match between `--device cpu` and `--device meta`.
2. `libmetaops_cuda.so` must compile cleanly and `metaops` unit tests must exit `0`.
3. Attribute MetaOps parity/interposer bugs strictly to `metaops_self`, and any storage-engine verification hook bug to `storage_product`.
