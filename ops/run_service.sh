#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${DIFF_MINER_HOST:-0.0.0.0}"
PORT="${DIFF_MINER_PORT:-8766}"
LOG_DIR="${ROOT}/data/logs"
PID_FILE="${ROOT}/data/diff-miner.pid"
mkdir -p "${LOG_DIR}"

# Ensure claude CLI, uv, and lark-cli (via fnm if installed) are on PATH
EXTRA_PATH="$HOME/.local/bin:/usr/local/bin"
for fnm_bin in "$HOME/.local/share/fnm/aliases/default/bin" "$HOME/.local/share/fnm/node-versions"/*/installation/bin; do
  if [[ -d "${fnm_bin}" ]]; then
    EXTRA_PATH="${EXTRA_PATH}:${fnm_bin}"
  fi
done
export PATH="${EXTRA_PATH}:${PATH}"

if [[ -f "${PID_FILE}" ]]; then
  OLD_PID="$(cat "${PID_FILE}")"
  if kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "Stopping existing diff-miner (pid=${OLD_PID})..."
    kill "${OLD_PID}" || true
    sleep 1
  fi
fi

cd "${ROOT}"
nohup "${ROOT}/.venv/bin/diff-miner" serve --host "${HOST}" --port "${PORT}" \
  >> "${LOG_DIR}/service.log" 2>&1 < /dev/null &
NEW_PID=$!
echo "${NEW_PID}" > "${PID_FILE}"
echo "Started diff-miner on http://${HOST}:${PORT} (pid=${NEW_PID}, log=${LOG_DIR}/service.log)"
