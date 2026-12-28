#!/usr/bin/env bash
# Reference baseline execution for dataloader_storage (Zero-GPU pure CPU).
set -euo pipefail
diff-miner mine --scenario dataloader_storage --mode structured
