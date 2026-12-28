#!/usr/bin/env bash
set -euo pipefail

LOG_DIR="${HARBOR_VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"

OUT=$(diff-miner mine --scenario dataloader_storage --mode validator_only --no-persist)
printf '%s\n' "$OUT" | python3 - "$LOG_DIR" <<'PY'
import json, pathlib, sys
d = json.load(sys.stdin)
verdict = d.get("validator", {}).get("overall_verdict", "FAIL")
reward = 1.0 if verdict == "PASS" else (0.5 if verdict == "WARN" else 0.0)
log_dir = pathlib.Path(sys.argv[1])
(log_dir / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
(log_dir / "reward.json").write_text(json.dumps({
    "reward": reward,
    "verdict": verdict,
    "scenario_id": "dataloader_storage",
    "candidate_diffs_count": len(d.get("validator", {}).get("candidate_diffs", [])),
}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Harbor verifier dataloader_storage: verdict={verdict} reward={reward}")
PY
