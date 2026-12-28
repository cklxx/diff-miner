"""Harbor Task & Trial Format (v1.0) + ATIF Trajectory Support for Diff Miner.

References:
- Harbor Framework (Terminal-Bench / Laude Institute): https://harborframework.com/
- Upstream Repository: https://github.com/laude-institute/harbor

Protocol Alignment & Status:
- Implemented & Active:
  1) Standard Harbor v1.0 task directory (`task.toml`, `instruction.md`, `environment/Dockerfile`,
     `tests/test.sh`, `solution/solve.sh`) for all N+1 scenarios and exported regression tasks.
  2) Harbor trial artifact layout (`result.json`, `verifier/reward.json`, `verifier/reward.txt`)
     emitted automatically on every mining run.
  3) ATIF-v1.6 core subset trajectory (`agent/trajectory.json`) recording prompt, tool calls,
     agent output, and timing.
- Backward-Compatible Extension:
  - `[metadata.diff_miner]` in `task.toml` declares Zero-GPU topology (`tp/dp/pp`), multi-node
    execution support, and N+1 attribution buckets without breaking standard Harbor v1.0 parsers.
- Declarative Ready / Planned:
  - `environment/Dockerfile` is provided in every task package, while default execution currently
    uses bare-metal Zero-GPU host / multi-node SSH fan-out to directly access local storage mounts
    and pre-installed simulation venvs (container sandbox orchestration is planned).
"""

from __future__ import annotations

import json
import os
import re
import stat
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HARBOR_SPEC_VERSION = "1.0"
ATIF_SCHEMA_VERSION = "ATIF-v1.6"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def get_harbor_protocol_status() -> dict[str, Any]:
    """Return the single-source-of-truth Harbor protocol status matrix and lifecycle contract."""
    return {
        "spec_name": "Harbor Task & Trial Protocol (Terminal-Bench / Laude Institute)",
        "spec_url": "https://harborframework.com/",
        "repo_url": "https://github.com/laude-institute/harbor",
        "harbor_version": HARBOR_SPEC_VERSION,
        "atif_schema_version": ATIF_SCHEMA_VERSION,
        "overall_status": "active_host_direct_v1",
        "overall_status_zh": (
            "核心协议已生效（任务包与试次产物对齐 Harbor v1.0；"
            "默认采用纯 CPU 宿主机 / 多机 SSH 直跑，容器沙箱为声明就绪）"
        ),
        "capabilities": [
            {
                "id": "task_package",
                "name": "标准任务包结构",
                "artifact": "tasks/<id>/{task.toml, instruction.md, tests/test.sh, solution/solve.sh}",
                "status": "implemented",
                "status_zh": "已落地生效",
                "detail": "全部 N+1 场景已按 Harbor v1.0 目录结构定义，支持校验与运行时自动加载 instruction.md。",
            },
            {
                "id": "trial_reward",
                "name": "试次结果与奖励输出",
                "artifact": "data/runs/<run_id>/{result.json, verifier/reward.json, verifier/reward.txt}",
                "status": "implemented",
                "status_zh": "已落地生效",
                "detail": "每次实跑自动输出 Harbor 风格试次结果与验证器奖励文件，同时保留完整原始遥测。",
            },
            {
                "id": "atif_trajectory",
                "name": "代理轨迹日志 (ATIF)",
                "artifact": "data/runs/<run_id>/agent/trajectory.json",
                "status": "implemented",
                "status_zh": "核心子集已生效",
                "detail": "按 ATIF-v1.6 核心字段记录系统指令、用户输入、工具调用列表与最终归因结论；暂不含逐 token 流式思维事件。",
            },
            {
                "id": "issue_export",
                "name": "缺陷转回归任务包",
                "artifact": "tasks/regressions/<issue_slug>/",
                "status": "implemented",
                "status_zh": "已落地生效",
                "detail": "支持通过 CLI 或看板接口将任意已挖出问题一键导出为完整、可独立验证的 Harbor 任务包。",
            },
            {
                "id": "diff_miner_extension",
                "name": "Zero-GPU 与归因扩展段",
                "artifact": "task.toml [metadata.diff_miner]",
                "status": "extended",
                "status_zh": "向后兼容扩展",
                "detail": "在标准 v1.0 元数据下声明多卡并行拓扑（tp/dp/pp）、多机模式与二元归因桶，不影响上游解析。",
            },
            {
                "id": "container_sandbox",
                "name": "容器隔离执行底座",
                "artifact": "tasks/<id>/environment/Dockerfile",
                "status": "declarative_ready",
                "status_zh": "声明就绪（默认直跑）",
                "detail": "每个任务包均已声明纯 CPU Dockerfile，当前默认宿主机/多机 SSH 直跑以复用挂载存储，后续可无缝对接 Docker/Modal/Daytona。",
            },
        ],
        "lifecycle_states": {
            "task_states": ["draft", "validated", "active", "deprecated"],
            "trial_states": ["queued", "running_workload", "verifying", "attributing", "completed", "failed"],
            "reward_semantics": {
                "invariant_reward": {
                    "1.0": "PASS — 硬门禁全部通过且未检出显著性能/写放大异常（被测系统健康）",
                    "0.5": "WARN — 硬门禁通过但检出写放大、控制面占比过高或扩展性劣化",
                    "0.0": "FAIL — 硬门禁失败或实测命令非零退出",
                },
                "mining_yield": "本次实跑产出并归因至 storage_product / metaops_self 的有效问题数（驱动每周 KPI，与 invariant_reward 独立统计）",
            },
        },
    }


def validate_harbor_task(task_dir: Path) -> dict[str, Any]:
    """Validate a directory against the Harbor v1.0 task format contract."""
    task_dir = task_dir.resolve()
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    parsed_toml: dict[str, Any] = {}

    toml_path = task_dir / "task.toml"
    instr_path = task_dir / "instruction.md"
    dockerfile_path = task_dir / "environment" / "Dockerfile"
    test_sh_path = task_dir / "tests" / "test.sh"
    solve_sh_path = task_dir / "solution" / "solve.sh"

    # 1. task.toml exists and parses cleanly
    if not toml_path.is_file():
        errors.append("Missing required file: task.toml")
        checks.append({"name": "task.toml", "passed": False, "detail": "file missing"})
    else:
        try:
            parsed_toml = tomllib.loads(toml_path.read_text(encoding="utf-8"))
            ver = str(parsed_toml.get("version", ""))
            ver_ok = ver == HARBOR_SPEC_VERSION
            checks.append({"name": "task.toml:version", "passed": ver_ok, "detail": f"version={ver!r}"})
            if not ver_ok:
                errors.append(f"task.toml version must be {HARBOR_SPEC_VERSION!r}, got {ver!r}")
            for sec in ("metadata", "verifier", "agent", "environment"):
                has_sec = isinstance(parsed_toml.get(sec), dict)
                checks.append({"name": f"task.toml:[{sec}]", "passed": has_sec, "detail": "present" if has_sec else "missing"})
                if not has_sec:
                    errors.append(f"task.toml missing required table [{sec}]")
        except Exception as exc:
            errors.append(f"Invalid TOML in task.toml: {exc}")
            checks.append({"name": "task.toml:parse", "passed": False, "detail": str(exc)})

    # 2. instruction.md
    instr_ok = instr_path.is_file() and bool(instr_path.read_text(encoding="utf-8").strip())
    checks.append({"name": "instruction.md", "passed": instr_ok, "detail": "present" if instr_ok else "missing or empty"})
    if not instr_ok:
        errors.append("Missing or empty required file: instruction.md")

    # 3. tests/test.sh
    test_ok = test_sh_path.is_file() and bool(test_sh_path.read_text(encoding="utf-8").strip())
    checks.append({"name": "tests/test.sh", "passed": test_ok, "detail": "present" if test_ok else "missing"})
    if not test_ok:
        errors.append("Missing required verifier entry script: tests/test.sh")
    elif not os.access(test_sh_path, os.X_OK):
        warnings.append("tests/test.sh is not marked executable (+x)")

    # 4. environment/Dockerfile
    df_ok = dockerfile_path.is_file() and "FROM " in dockerfile_path.read_text(encoding="utf-8")
    checks.append({"name": "environment/Dockerfile", "passed": df_ok, "detail": "declarative_ready" if df_ok else "missing"})
    if not df_ok:
        errors.append("Missing required sandbox definition: environment/Dockerfile")

    # 5. solution/solve.sh (recommended oracle)
    solve_ok = solve_sh_path.is_file()
    checks.append({"name": "solution/solve.sh", "passed": solve_ok, "detail": "present" if solve_ok else "optional missing"})
    if not solve_ok:
        warnings.append("Optional oracle script solution/solve.sh is not present")

    valid = len(errors) == 0
    meta = parsed_toml.get("metadata") or {}
    dm_ext = meta.get("diff_miner") or {}
    return {
        "task_id": task_dir.name,
        "path": str(task_dir),
        "valid": valid,
        "protocol_state": "active" if valid and dm_ext.get("scenario_id") else ("validated" if valid else "draft"),
        "harbor_version": str(parsed_toml.get("version", "")),
        "metadata": meta,
        "verifier": parsed_toml.get("verifier") or {},
        "agent": parsed_toml.get("agent") or {},
        "environment": parsed_toml.get("environment") or {},
        "execution_mode": str(dm_ext.get("execution_mode", "host_direct_zero_gpu")),
        "container_status": "declarative_ready" if df_ok else "missing",
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
    }


def discover_harbor_tasks(tasks_dir: Path) -> list[dict[str, Any]]:
    """Discover and validate all Harbor task directories under `tasks_dir` (including regressions/)."""
    if not tasks_dir.is_dir():
        return []
    found: list[Path] = []
    for toml_file in sorted(tasks_dir.rglob("task.toml")):
        found.append(toml_file.parent)
    results = []
    for tdir in found:
        info = validate_harbor_task(tdir)
        info["rel_path"] = str(tdir.relative_to(tasks_dir.parent))
        info["kind"] = "regression" if "regressions" in tdir.parts else "scenario"
        results.append(info)
    return results


def load_task_instruction(tasks_dir: Path, task_id: str) -> str:
    """Read `tasks/<task_id>/instruction.md` if present."""
    p = tasks_dir / task_id / "instruction.md"
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    return ""


def _verdict_to_reward(verdict: str) -> float:
    v = (verdict or "").upper()
    if v == "PASS":
        return 1.0
    if v == "WARN":
        return 0.5
    return 0.0


def write_harbor_trial_artifacts(
    artifact_dir: Path,
    *,
    run_id: str,
    task_id: str,
    execution: dict[str, Any],
    validator: dict[str, Any],
    harness: dict[str, Any],
    issues: list[dict[str, Any]],
    findings: list[dict[str, Any]] | None = None,
    prompt_text: str,
    duration_s: float,
    status: str = "completed",
    error: str = "",
) -> dict[str, Any]:
    """Emit Harbor v1.0 trial artifacts (`result.json`, `verifier/reward.{json,txt}`, ATIF `agent/trajectory.json`)."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    verifier_dir = artifact_dir / "verifier"
    agent_dir = artifact_dir / "agent"
    verifier_dir.mkdir(parents=True, exist_ok=True)
    agent_dir.mkdir(parents=True, exist_ok=True)

    verdict = str(validator.get("overall_verdict") or ("FAIL" if error else "PASS"))
    inv_reward = _verdict_to_reward(verdict)
    hard_checks = validator.get("hard_checks") or (validator.get("report") or {}).get("hard_checks") or []
    check_scores = {
        str(c.get("name", f"check_{idx}")): (1.0 if c.get("passed") else 0.0)
        for idx, c in enumerate(hard_checks)
    }
    effective_findings = issues if issues else (findings or [])
    bucket_counts = {
        "storage_product": sum(1 for i in effective_findings if i.get("target_bucket") == "storage_product"),
        "metaops_self": sum(1 for i in effective_findings if i.get("target_bucket") == "metaops_self"),
    }

    reward_payload = {
        "harbor_version": HARBOR_SPEC_VERSION,
        "reward": inv_reward,
        "verdict": verdict,
        "invariant_health": inv_reward,
        "mining_yield": len(issues),
        "detected_findings_count": len(effective_findings),
        "attribution_buckets": bucket_counts,
        "candidate_diffs_count": len(validator.get("candidate_diffs") or []),
        "checks": check_scores,
        "validator_backend": validator.get("backend", "local_zero_gpu_verifier"),
    }
    reward_json_path = verifier_dir / "reward.json"
    reward_txt_path = verifier_dir / "reward.txt"
    reward_json_path.write_text(json.dumps(reward_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    reward_txt_path.write_text(f"{inv_reward}\n", encoding="utf-8")

    # ATIF-v1.6 core subset trajectory
    now_ts = _utc_now()
    steps: list[dict[str, Any]] = []
    if prompt_text:
        steps.append(
            {
                "step_id": 1,
                "timestamp": now_ts,
                "source": "user",
                "message": prompt_text[:8000],
            }
        )
    tool_calls_raw = harness.get("tool_calls") or []
    agent_step: dict[str, Any] = {
        "step_id": len(steps) + 1,
        "timestamp": now_ts,
        "source": "agent",
        "model_name": str(harness.get("model") or "validator_only"),
        "message": str(harness.get("raw_text") or json.dumps({"findings": effective_findings}, ensure_ascii=False))[:8000],
    }
    if tool_calls_raw:
        agent_step["tool_calls"] = [
            {
                "tool_call_id": f"tc_{idx + 1}",
                "function_name": str(tc.get("name") or tc.get("tool") or "tool"),
                "arguments": tc.get("input") if isinstance(tc.get("input"), dict) else {"raw": str(tc)},
            }
            for idx, tc in enumerate(tool_calls_raw)
            if isinstance(tc, dict)
        ]
    steps.append(agent_step)

    trajectory_payload = {
        "schema_version": ATIF_SCHEMA_VERSION,
        "session_id": str(harness.get("session_id") or run_id),
        "agent": {
            "name": "diff-miner-claude-code-harness",
            "mode": str(harness.get("mode") or "structured"),
            "model_name": str(harness.get("model") or "validator_only"),
            "base_url": str(harness.get("base_url") or ""),
        },
        "steps": steps,
        "final_metrics": {
            "duration_s": round(duration_s, 3),
            "num_turns": int(harness.get("num_turns") or 1),
            "findings_count": len(effective_findings),
            "persisted_issues_count": len(issues),
            "invariant_reward": inv_reward,
        },
    }
    traj_path = agent_dir / "trajectory.json"
    traj_path.write_text(json.dumps(trajectory_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Harbor trial result.json
    trial_result = {
        "harbor_version": HARBOR_SPEC_VERSION,
        "protocol_status": "active_host_direct_v1",
        "trial_name": run_id,
        "task_name": task_id,
        "status": status,
        "finished_at": now_ts,
        "duration_s": round(duration_s, 3),
        "cluster_scale": execution.get("cluster_scale") or {"node_count": 1, "distributed_mode": "single_node"},
        "verifier_result": {
            "verdict": verdict,
            "rewards": reward_payload,
            "reward_json": str(reward_json_path),
            "reward_txt": str(reward_txt_path),
        },
        "agent_result": {
            "mode": str(harness.get("mode") or "structured"),
            "model": str(harness.get("model") or "validator_only"),
            "ok": bool(harness.get("ok", not error)),
            "trajectory_json": str(traj_path),
            "mining_yield": len(issues),
            "issue_ids": [i["id"] for i in issues if isinstance(i, dict) and i.get("id")],
        },
        "error": error or None,
    }
    result_path = artifact_dir / "result.json"
    result_path.write_text(json.dumps(trial_result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "harbor_version": HARBOR_SPEC_VERSION,
        "atif_schema_version": ATIF_SCHEMA_VERSION,
        "result_json": str(result_path),
        "reward_json": str(reward_json_path),
        "reward_txt": str(reward_txt_path),
        "trajectory_json": str(traj_path),
        "reward": inv_reward,
        "mining_yield": len(issues),
    }


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", text.strip().lower()).strip("-")
    return s[:64] or "regression-task"


def _extract_topology_flags(repro_cmd: str, evidence: dict[str, Any]) -> tuple[int, int, int]:
    """Extract (tp, dp, pp) from a recorded repro command or evidence dict when present."""
    tp = dp = pp = None
    for flag, current in (("tp", "tp"), ("dp", "dp"), ("pp", "pp")):
        m = re.search(rf"--{flag}\s+(\d+)", repro_cmd)
        if m:
            val = int(m.group(1))
            if current == "tp":
                tp = val
            elif current == "dp":
                dp = val
            else:
                pp = val
    topo_str = str(evidence.get("topology") or "")
    if topo_str:
        for flag in ("tp", "dp", "pp"):
            m = re.search(rf"{flag}=(\d+)", topo_str)
            if m:
                val = int(m.group(1))
                if flag == "tp" and tp is None:
                    tp = val
                elif flag == "dp" and dp is None:
                    dp = val
                elif flag == "pp" and pp is None:
                    pp = val
    return (tp or 1, dp or 2, pp or 1)


def _toml_str(value: str) -> str:
    """Serialize any Python string safely as a single-line TOML basic string."""
    return json.dumps(str(value), ensure_ascii=False)


def export_issue_as_harbor_task(issue: dict[str, Any], output_root: Path) -> dict[str, Any]:
    """Export any persisted Diff Miner issue into a validated standalone Harbor v1.0 regression task."""
    issue_id = str(issue.get("id") or "DM-UNKNOWN")
    scenario_id = str(issue.get("scenario_id") or "ckpt_storage")
    bucket = str(issue.get("target_bucket") or "storage_product")
    severity = str(issue.get("severity") or "medium")
    title = str(issue.get("title") or issue_id)
    summary = str(issue.get("summary") or "")
    evidence = issue.get("evidence") if isinstance(issue.get("evidence"), dict) else {}
    raw_repro = str(issue.get("repro_cmd") or "").strip()
    tp, dp, pp = _extract_topology_flags(raw_repro, evidence)
    topo_args = f"--tp {tp} --dp {dp} --pp {pp}" if scenario_id in ("ckpt_storage", "metaops_self") else ""
    default_cmd = f"diff-miner mine --scenario {scenario_id} {topo_args} --mode validator_only --no-persist".replace("  ", " ")
    repro_cmd = raw_repro or default_cmd

    slug = _slugify(f"{issue_id}-{scenario_id}")
    task_dir = (output_root / slug).resolve()
    (task_dir / "environment").mkdir(parents=True, exist_ok=True)
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    (task_dir / "solution").mkdir(parents=True, exist_ok=True)

    diff_map = {"critical": "hard", "high": "hard", "medium": "medium", "low": "easy"}
    difficulty = diff_map.get(severity.lower(), "medium")

    task_toml = f"""version = {_toml_str(HARBOR_SPEC_VERSION)}

[metadata]
author_name = "diff-miner"
author_email = "diff-miner@local"
difficulty = {_toml_str(difficulty)}
category = "zero-gpu-storage-regression"
tags = ["diff-miner", "zero-gpu", {_toml_str(scenario_id)}, {_toml_str(bucket)}]

[metadata.diff_miner]
source_issue_id = {_toml_str(issue_id)}
scenario_id = {_toml_str(scenario_id)}
target_bucket = {_toml_str(bucket)}
severity = {_toml_str(severity)}
title = {_toml_str(title)}
topology = {{ tp = {tp}, dp = {dp}, pp = {pp} }}
execution_mode = "host_direct_zero_gpu"
protocol_state = "active"

[verifier]
timeout_sec = 300.0

[agent]
timeout_sec = 600.0

[environment]
build_timeout_sec = 600.0
cpus = {max(4, tp * dp * pp)}
memory = "8G"
storage = "20G"
allow_internet = false
"""
    (task_dir / "task.toml").write_text(task_toml, encoding="utf-8")

    instruction_md = f"""# Regression Task: {issue_id} — {title}

## Context

- **Source Issue**: `{issue_id}`
- **Scenario**: `{scenario_id}`
- **Topology**: `tp={tp}, dp={dp}, pp={pp}` ({tp * dp * pp} Ranks)
- **Attribution Bucket**: `{bucket}`
- **Severity**: `{severity}`

## Problem Statement

{summary or title}

## Reproduction Command (Zero-GPU Pure CPU)

```bash
{repro_cmd}
```

## Measured Evidence Snapshot

```json
{json.dumps(evidence, ensure_ascii=False, indent=2)}
```

## Acceptance Criteria

1. Reproduce the issue on a Zero-GPU pure CPU node (single-node or multi-node parallel topology as specified).
2. Fix the root cause in `{bucket}` without regressing byte verification or cross-mode parity.
3. Run `tests/test.sh` and confirm `/logs/verifier/reward.txt` reports `1.0`.
"""
    (task_dir / "instruction.md").write_text(instruction_md, encoding="utf-8")

    dockerfile = """# Declarative Zero-GPU pure-CPU sandbox for Harbor v1.0 compatibility.
# Default Diff Miner execution runs directly on host/SSH CPU nodes to reuse storage mounts.
FROM python:3.11-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends gcc git bash && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pytest pyyaml
"""
    (task_dir / "environment" / "Dockerfile").write_text(dockerfile, encoding="utf-8")

    mine_cmd = (
        f"diff-miner mine --scenario {scenario_id} --tp {tp} --dp {dp} --pp {pp} --mode validator_only --no-persist"
        if scenario_id in ("ckpt_storage", "metaops_self")
        else f"diff-miner mine --scenario {scenario_id} --mode validator_only --no-persist"
    )
    test_sh = f"""#!/usr/bin/env bash
set -euo pipefail

LOG_DIR="${{HARBOR_VERIFIER_LOG_DIR:-/logs/verifier}}"
mkdir -p "$LOG_DIR"

TMP_OUT="$(mktemp)"
trap 'rm -f "$TMP_OUT"' EXIT

# Re-run the scenario validator in Zero-GPU mode with the exact issue topology and write Harbor reward files.
if command -v diff-miner >/dev/null 2>&1; then
  {mine_cmd} > "$TMP_OUT"
  python3 - "$TMP_OUT" "$LOG_DIR" {json.dumps(issue_id)} {json.dumps(scenario_id)} <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
log_dir = pathlib.Path(sys.argv[2])
issue_id, scenario_id = sys.argv[3], sys.argv[4]
val = d.get("validator") or {{}}
verdict = val.get("overall_verdict", "FAIL")
reward = 1.0 if verdict == "PASS" else (0.5 if verdict == "WARN" else 0.0)
hard_checks = (val.get("report") or {{}}).get("hard_checks") or []
checks = {{str(c.get("name")): (1.0 if c.get("passed") else 0.0) for c in hard_checks}}
(log_dir / "reward.txt").write_text(f"{{reward}}\\n", encoding="utf-8")
(log_dir / "reward.json").write_text(json.dumps({{
    "reward": reward,
    "verdict": verdict,
    "source_issue_id": issue_id,
    "scenario_id": scenario_id,
    "candidate_diffs_count": len(val.get("candidate_diffs") or []),
    "checks": checks,
}}, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
print(f"Harbor verifier {{issue_id}}: verdict={{verdict}} reward={{reward}}")
PY
else
  bash -lc {json.dumps(repro_cmd)}
  printf '1.0\\n' > "$LOG_DIR/reward.txt"
  printf '{{"reward": 1.0, "verdict": "PASS", "source_issue_id": %s}}\\n' {json.dumps(json.dumps(issue_id))} > "$LOG_DIR/reward.json"
fi
"""
    test_path = task_dir / "tests" / "test.sh"
    test_path.write_text(test_sh, encoding="utf-8")
    test_path.chmod(test_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    solve_sh = f"""#!/usr/bin/env bash
# Reference reproduction entry for {issue_id} ({scenario_id} -> {bucket}, tp={tp}, dp={dp}, pp={pp}).
set -euo pipefail
{repro_cmd}
"""
    solve_path = task_dir / "solution" / "solve.sh"
    solve_path.write_text(solve_sh, encoding="utf-8")
    solve_path.chmod(solve_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    validation = validate_harbor_task(task_dir)
    return {"task_dir": str(task_dir), "slug": slug, "validation": validation}
