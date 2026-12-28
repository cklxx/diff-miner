#!/usr/bin/env bash
# Reference baseline execution for metaops_self (Zero-GPU pure CPU).
set -euo pipefail
diff-miner mine --scenario metaops_self --mode structured
