---
name: verify-local
description: Reproduce a mined finding directly on Zero-GPU pure CPU node(s) (single-node or multi-node parallel) and record verification evidence before engineer review.
---

# Zero-GPU Reproduction & Evidence Verification

1. Run the exact `repro_cmd` attached to the issue on the target Zero-GPU pure CPU node(s).
2. Verify whether the measured delta, syscall amplification, or hard-gate failure reproduces stably across repeated runs.
3. Record local host verification status and measured confirmation notes via `diff-miner issue verify <ISSUE_ID> --notes "..."` or the dashboard drawer.
