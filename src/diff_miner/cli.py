"""Command-line interface for Zero-GPU Diff Miner (Harbor v1.0 aligned)."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import socket
import sys
from collections.abc import Sequence

import uvicorn

from diff_miner import __version__
from diff_miner.comms import CommsDispatcher
from diff_miner.config import load_config
from diff_miner.db import DiffMinerStore, current_host_meta, now_iso
from diff_miner.harbor import (
    discover_harbor_tasks,
    export_issue_as_harbor_task,
    get_harbor_protocol_status,
    validate_harbor_task,
)
from diff_miner.harness import ClaudeCodeHarness, HarnessConfig
from diff_miner.models import BUILTIN_SCENARIOS, IssueStatus
from diff_miner.pipeline import DiffMinerPipeline
from diff_miner.runners import LocalScenarioRunner
from diff_miner.service.api import make_app
from diff_miner.validator import ValidatorEngine


def _jprint(obj: object) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="diff-miner", description="Zero-GPU N+1 Diff Miner (single-node & multi-node, Harbor v1.0).")
    parser.add_argument("--config", default=None, help="Optional path to config.yaml")
    parser.add_argument("--version", action="version", version=f"diff-miner {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Check current host capabilities, validators, and Claude Code SDK harness.")

    p_ht = sub.add_parser("harness-test", help="Run a live Claude Code SDK ping via base_url + api_key.")
    p_ht.add_argument("--profile", default=None)
    p_ht.add_argument("--base-url", default=None)
    p_ht.add_argument("--api-key", default=None)
    p_ht.add_argument("--model", default=None)

    p_mine = sub.add_parser("mine", help="Execute real Zero-GPU workload (single-node or multi-node) and run Diff Miner.")
    p_mine.add_argument("--scenario", required=True, choices=[*[s.id for s in BUILTIN_SCENARIOS], "all"])
    p_mine.add_argument("--mode", default="structured", choices=["structured", "agentic", "validator_only"])
    p_mine.add_argument("--custom-cmd", default=None, help="Optional custom real command to run on node(s)")
    p_mine.add_argument("--tp", type=int, default=1, help="Simulated Tensor Parallel degree")
    p_mine.add_argument("--dp", type=int, default=2, help="Simulated Data Parallel degree")
    p_mine.add_argument("--pp", type=int, default=1, help="Simulated Pipeline Parallel degree")
    p_mine.add_argument("--nodes", default="", help="Comma-separated pure-CPU SSH hosts for multi-node parallel fan-out")
    p_mine.add_argument("--context", default="", help="Optional operator context")
    p_mine.add_argument("--profile", default=None)
    p_mine.add_argument("--base-url", default=None)
    p_mine.add_argument("--api-key", default=None)
    p_mine.add_argument("--model", default=None)
    p_mine.add_argument("--max-turns", type=int, default=10)
    p_mine.add_argument("--no-persist", action="store_true")

    p_iss = sub.add_parser("issue", help="Manage mined and manual issues.")
    iss_sub = p_iss.add_subparsers(dest="issue_cmd", required=True)

    p_ia = iss_sub.add_parser("add", help="Manually add an issue.")
    p_ia.add_argument("--scenario", required=True, choices=[s.id for s in BUILTIN_SCENARIOS])
    p_ia.add_argument("--title", required=True)
    p_ia.add_argument("--bucket", default=None, choices=["storage_product", "metaops_self"])
    p_ia.add_argument("--severity", default="medium", choices=["critical", "high", "medium", "low"])
    p_ia.add_argument("--summary", default="")
    p_ia.add_argument("--repro-cmd", default="")

    p_il = iss_sub.add_parser("list", help="List issues.")
    p_il.add_argument("--scenario", default=None)
    p_il.add_argument("--bucket", default=None)
    p_il.add_argument("--status", default=None)
    p_il.add_argument("--week", default=None)

    p_iv = iss_sub.add_parser("verify", help="Record local reproduction & verification on current machine.")
    p_iv.add_argument("issue_id")
    p_iv.add_argument("--notes", default="")

    p_ie = iss_sub.add_parser("confirm-eng", help="Record engineer sign-off.")
    p_ie.add_argument("issue_id")
    p_ie.add_argument("--owner", required=True)
    p_ie.add_argument("--notes", default="")

    p_iq = iss_sub.add_parser("push-qa", help="Push confirmed issue to QA via comms channel.")
    p_iq.add_argument("issue_id")
    p_iq.add_argument("--channel", default=None)
    p_iq.add_argument("--ticket", default="")
    p_iq.add_argument("--note", default="")

    p_wk = sub.add_parser("weekly", help="Show weekly mined issues KPI.")
    p_wk.add_argument("--weeks", type=int, default=8)

    p_hb = sub.add_parser("harbor", help="Inspect, validate, and export Harbor v1.0 tasks & protocol status.")
    hb_sub = p_hb.add_subparsers(dest="harbor_cmd", required=True)
    hb_sub.add_parser("status", help="Show Harbor v1.0 protocol status & compatibility matrix.")
    hb_sub.add_parser("list", help="List discovered Harbor v1.0 task packages.")
    p_hv = hb_sub.add_parser("validate", help="Validate one or all Harbor task packages.")
    p_hv.add_argument("task_path", nargs="?", default=None, help="Optional path to a specific task directory")
    p_he = hb_sub.add_parser("export-issue", help="Export a persisted issue as a standalone Harbor v1.0 regression task.")
    p_he.add_argument("issue_id")
    p_he.add_argument("--out-dir", default=None, help="Optional destination root directory")

    p_ed = sub.add_parser("exec-diff", help="Run symmetric A/B white-box cklxx/exec_diff on a trace dir or request JSON.")
    p_ed.add_argument("target_path", help="Path to a_i/b_i trace directory or prepared request JSON")
    p_ed.add_argument("--scenario", default="metaops_self", choices=[s.id for s in BUILTIN_SCENARIOS])
    p_ed.add_argument("--thread-matcher", default=None)
    p_ed.add_argument("--execution-matcher", default=None)
    p_ed.add_argument("--format", choices=("json", "markdown"), default="json")
    p_ed.add_argument("--persist", action="store_true", help="Persist any detected A/B gap findings to SQLite")

    p_srv = sub.add_parser("serve", help="Start FastAPI service & web dashboard.")
    p_srv.add_argument("--host", default=None)
    p_srv.add_argument("--port", type=int, default=None)

    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    store = DiffMinerStore(cfg.db_path)

    if args.cmd == "doctor":
        validator = ValidatorEngine(metaops_path=cfg.metaops_path, exec_diff_path=cfg.exec_diff_path)
        runner = LocalScenarioRunner(cfg)
        sdk_ok = False
        try:
            import claude_agent_sdk  # noqa: F401

            sdk_ok = True
        except Exception:
            sdk_ok = False
        _jprint(
            {
                "version": __version__,
                "mode": "zero_gpu_cluster",
                "host": current_host_meta(),
                "root_dir": str(cfg.root_dir),
                "db_path": str(cfg.db_path),
                "claude_cli": shutil.which("claude"),
                "claude_agent_sdk": sdk_ok,
                "lark_cli": shutil.which("lark-cli"),
                "runner_capabilities": runner.probe_capabilities(),
                "validator_backends": validator.probe_backends(),
                "harbor_protocol": {
                    "version": get_harbor_protocol_status()["harbor_version"],
                    "status": get_harbor_protocol_status()["overall_status"],
                    "tasks_count": len(discover_harbor_tasks(cfg.tasks_dir or (cfg.root_dir / "tasks"))),
                },
                "active_harness": cfg.default_profile.masked_dict(),
                "discovered_profiles": [p.masked_dict() for p in cfg.profiles.values()],
            }
        )
        return 0

    if args.cmd == "harness-test":
        prof = cfg.profiles.get(args.profile) if args.profile else cfg.default_profile
        if prof is None:
            prof = cfg.default_profile
        h_cfg = HarnessConfig(
            base_url=(args.base_url or prof.base_url).rstrip("/"),
            api_key=args.api_key if args.api_key is not None else prof.api_key,
            model=args.model or prof.model,
            cwd=cfg.root_dir,
            mode="structured",
            max_turns=2,
        )
        res = asyncio.run(ClaudeCodeHarness(h_cfg).ping())
        _jprint(res.to_dict())
        return 0 if res.ok else 1

    if args.cmd == "mine":
        pipeline = DiffMinerPipeline(cfg, store)
        targets = [s.id for s in BUILTIN_SCENARIOS] if args.scenario == "all" else [args.scenario]
        results = []
        exit_code = 0
        params: dict[str, object] = {"tp": args.tp, "dp": args.dp, "pp": args.pp}
        if args.nodes.strip():
            params["nodes"] = [n.strip() for n in args.nodes.split(",") if n.strip()]
        for sc_id in targets:
            res = asyncio.run(
                pipeline.run_scenario(
                    scenario_id=sc_id,
                    custom_cmd=args.custom_cmd,
                    params=params,
                    extra_context=args.context,
                    harness_mode=args.mode,
                    profile_name=args.profile,
                    base_url=args.base_url,
                    api_key=args.api_key,
                    model=args.model,
                    persist_issues=not args.no_persist,
                    max_turns=args.max_turns,
                )
            )
            results.append(res)
            if res.get("error"):
                exit_code = 1
        _jprint(results[0] if len(results) == 1 else {"runs": results})
        return exit_code

    if args.cmd == "issue":
        if args.issue_cmd == "add":
            _jprint(
                store.create_issue(
                    title=args.title,
                    scenario_id=args.scenario,
                    target_bucket=args.bucket,
                    severity=args.severity,
                    summary=args.summary,
                    repro_cmd=args.repro_cmd,
                    source="manual:cli",
                )
            )
            return 0
        if args.issue_cmd == "list":
            _jprint(
                store.list_issues(
                    scenario_id=args.scenario,
                    target_bucket=args.bucket,
                    status=args.status,
                    iso_week=args.week,
                )
            )
            return 0
        if args.issue_cmd == "verify":
            existing = store.get_issue(args.issue_id)
            if not existing:
                print(f"Issue not found: {args.issue_id}", file=sys.stderr)
                return 1
            next_st = (
                IssueStatus.VERIFIED.value if existing["status"] == IssueStatus.MINED.value else existing["status"]
            )
            _jprint(
                store.update_issue(
                    args.issue_id,
                    status=next_st,
                    local_verified=True,
                    verify_host=socket.gethostname(),
                    verify_notes=args.notes,
                )
            )
            return 0
        if args.issue_cmd == "confirm-eng":
            _jprint(
                store.update_issue(
                    args.issue_id,
                    status=IssueStatus.ENG_CONFIRMED.value,
                    eng_owner=args.owner,
                    eng_notes=args.notes,
                )
            )
            return 0
        if args.issue_cmd == "push-qa":
            issue = store.get_issue(args.issue_id)
            if not issue:
                print(f"Issue not found: {args.issue_id}", file=sys.stderr)
                return 1
            comms = CommsDispatcher(store, cfg.data_dir)
            res = comms.dispatch(
                issue,
                event_type="qa_push",
                channel_id=args.channel,
                qa_ticket=args.ticket,
                extra_note=args.note,
            )
            updated = store.update_issue(
                args.issue_id,
                status=IssueStatus.PUSHED_QA.value,
                qa_ticket=args.ticket or res["event"]["id"],
                qa_pushed_at=now_iso(),
            )
            _jprint({"issue": updated, "dispatch": res})
            return 0

    if args.cmd == "weekly":
        _jprint(store.weekly_metrics(weeks=args.weeks))
        return 0

    if args.cmd == "harbor":
        tasks_dir = cfg.tasks_dir or (cfg.root_dir / "tasks")
        if args.harbor_cmd == "status":
            _jprint(get_harbor_protocol_status())
            return 0
        if args.harbor_cmd == "list":
            tasks = discover_harbor_tasks(tasks_dir)
            exp_dir = cfg.data_dir / "harbor_tasks"
            if exp_dir.is_dir():
                tasks.extend(discover_harbor_tasks(exp_dir))
            _jprint(tasks)
            return 0
        if args.harbor_cmd == "validate":
            from pathlib import Path

            if args.task_path:
                res = validate_harbor_task(Path(args.task_path))
                _jprint(res)
                return 0 if res["valid"] else 1
            tasks = discover_harbor_tasks(tasks_dir)
            all_valid = bool(tasks) and all(t["valid"] for t in tasks)
            _jprint({"all_valid": all_valid, "count": len(tasks), "tasks": tasks})
            return 0 if all_valid else 1
        if args.harbor_cmd == "export-issue":
            from pathlib import Path

            issue = store.get_issue(args.issue_id)
            if not issue:
                print(f"Issue not found: {args.issue_id}", file=sys.stderr)
                return 1
            out_root = Path(args.out_dir) if args.out_dir else (cfg.data_dir / "harbor_tasks" / "regressions")
            res = export_issue_as_harbor_task(issue, out_root)
            _jprint(res)
            return 0 if res["validation"]["valid"] else 1

    if args.cmd == "exec-diff":
        validator = ValidatorEngine(metaops_path=cfg.metaops_path, exec_diff_path=cfg.exec_diff_path)
        res = validator.run_exec_diff(
            args.target_path,
            scenario_id=args.scenario,
            thread_matcher=args.thread_matcher,
            execution_matcher=args.execution_matcher,
        )
        store.save_validation_record(
            scenario_id=args.scenario,
            validator_type="exec_diff",
            overall_verdict=res["overall_verdict"],
            summary=res["report"],
            artifact_path=res["input_path"],
        )
        created = []
        if args.persist:
            for c in res.get("candidate_diffs") or []:
                created.append(
                    store.create_issue(
                        title=c["title"],
                        scenario_id=args.scenario,
                        target_bucket=c["suggested_bucket"],
                        severity=c["severity"],
                        summary=c["detail"],
                        repro_cmd=c.get("repro_cmd", ""),
                        evidence=c.get("evidence", {}),
                        validator_verdict=res["overall_verdict"],
                        source="validator:exec_diff",
                    )
                )
        if args.format == "markdown":
            print(res["report_markdown"])
        else:
            _jprint({**res, "issues": created})
        return 0 if res["overall_verdict"] != "FAIL" else 1

    if args.cmd == "serve":
        uvicorn.run(make_app(cfg), host=args.host or cfg.host, port=args.port or cfg.port)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
