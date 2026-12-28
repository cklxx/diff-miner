---
name: mine-diff
description: Run single-machine Zero-GPU Diff Miner analysis on real local execution telemetry across N+1 scenarios, attributing concrete anomalies to storage_product or metaops_self.
---

# Single-Machine Zero-GPU Diff Mining Procedure

1. Read `knowledge/invariants.md`, `knowledge/known_patterns.md`, and `knowledge/scenarios/<scenario_id>.md`.
2. Inspect the real measured telemetry in `execution_result.json` and the deterministic checks in `validator_result.json` captured on the current Zero-GPU machine.
3. Never fabricate metrics or reference non-existent GPU runs. Every finding must cite exact measured values from the current run.
4. Assign every material finding strictly to one bucket:
   - `metaops_self`: CPU-vs-Meta parity failure, FileIO/accessor divergence, `libmetaops_cuda.so` compile error, MetaOps pytest failure, or GPUDirect KV interception error.
   - `storage_product`: byte verification failure, small-write syscall amplification, excessive control-plane/commit overhead, cross-engine/format lag, disk-vs-tmpfs tail latency regression, concurrency scaling bottleneck, or historical regression.
5. Output one clean JSON object with `summary`, `findings`, and `knowledge_candidates`.
