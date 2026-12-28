---
name: verify-local
description: Reproduce a mined finding directly on the current Zero-GPU Linux host and record verification evidence before engineer review.
---

# Local Reproduction & Evidence Verification

1. Run the exact `repro_cmd` attached to the issue on the current Zero-GPU host.
2. Verify whether the measured delta, syscall amplification, or hard-gate failure reproduces stably across repeated runs.
3. Record local host verification status and measured confirmation notes via `diff-miner issue verify <ISSUE_ID> --notes "..."` or the dashboard drawer.
