---
name: mine-diff
description: Run Zero-GPU Diff Miner analysis on real single-node or multi-node parallel execution telemetry across N+1 scenarios, attributing concrete anomalies to storage_product or metaops_self.
---

# Zero-GPU Diff Mining Procedure (Single-Node & Multi-Node Parallel)

1. Read `knowledge/invariants.md`, `knowledge/known_patterns.md`, and `knowledge/scenarios/<scenario_id>.md`.
2. Inspect the real measured telemetry in `execution_result.json` (including `cluster_scale` / multi-rank or multi-node fan-out metrics) and the deterministic checks in `validator_result.json`.
3. Never fabricate metrics or reference non-existent GPU runs. Every finding must cite exact measured values from the current run.
4. Assign every material finding strictly to one bucket:
   - `metaops_self`: CPU-vs-Meta parity failure, FileIO/accessor divergence, `libmetaops_cuda.so` compile error, MetaOps pytest failure, or GPUDirect KV interception error.
   - `storage_product`: byte verification failure, small-write syscall amplification, excessive control-plane/commit overhead, cross-engine/format lag, disk-vs-tmpfs tail latency regression, concurrency scaling bottleneck, or historical regression.
5. Output one clean JSON object with `summary`, `findings`, and `knowledge_candidates`.
