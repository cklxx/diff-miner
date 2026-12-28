#!/usr/bin/env bash
set -euo pipefail

LOG_DIR="${HARBOR_VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"

TP="${DIFF_MINER_TP:-1}"
DP="${DIFF_MINER_DP:-2}"
PP="${DIFF_MINER_PP:-1}"

TMP_OUT="$(mktemp)"
trap 'rm -f "$TMP_OUT"' EXIT

diff-miner mine --scenario ckpt_storage --mode validator_only --tp "$TP" --dp "$DP" --pp "$PP" --no-persist > "$TMP_OUT"
python3 - "$TMP_OUT" "$LOG_DIR" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
verdict = d.get("validator", {}).get("overall_verdict", "FAIL")
reward = 1.0 if verdict == "PASS" else (0.5 if verdict == "WARN" else 0.0)
log_dir = pathlib.Path(sys.argv[2])
(log_dir / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
(log_dir / "reward.json").write_text(json.dumps({
    "reward": reward,
    "verdict": verdict,
    "scenario_id": "ckpt_storage",
    "candidate_diffs_count": len(d.get("validator", {}).get("candidate_diffs", [])),
}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Harbor verifier ckpt_storage: verdict={verdict} reward={reward}")
PY
