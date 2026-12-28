#!/usr/bin/env bash
# Reference baseline execution for kv_cache_storage (Zero-GPU pure CPU).
set -euo pipefail
diff-miner mine --scenario kv_cache_storage --mode structured
