#!/usr/bin/env bash
# Reference baseline execution for ckpt_storage (Zero-GPU pure CPU).
set -euo pipefail
diff-miner mine --scenario ckpt_storage --mode structured --tp "${DIFF_MINER_TP:-1}" --dp "${DIFF_MINER_DP:-2}" --pp "${DIFF_MINER_PP:-1}"
