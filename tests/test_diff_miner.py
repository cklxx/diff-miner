"""Unit and integration tests for Zero-GPU Diff Miner (single-node & multi-node parallel, zero fake fixtures)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from diff_miner.comms import CommsDispatcher, format_issue_card_markdown
from diff_miner.config import AppConfig, HarnessProfile
from diff_miner.db import DiffMinerStore
from diff_miner.harbor import discover_harbor_tasks, get_harbor_protocol_status
from diff_miner.harness import HarnessConfig, extract_json_object
from diff_miner.service.api import make_app
from diff_miner.validator import ValidatorEngine

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_test_config(tmp_path: Path) -> AppConfig:
    data_dir = tmp_path / "data"
    metaops_cand = REPO_ROOT.parent / "metaops"
    return AppConfig(
        root_dir=REPO_ROOT,
        data_dir=data_dir,
        db_path=data_dir / "test.db",
        runs_dir=data_dir / "runs",
        knowledge_dir=REPO_ROOT / "knowledge",
        skills_dir=REPO_ROOT / "skills",
        tasks_dir=REPO_ROOT / "tasks",
        metaops_path=metaops_cand if metaops_cand.is_dir() else None,
        exec_diff_path=None,
        work_venv=None,
        trace_file=None,
        default_profile=HarnessProfile(
            name="test",
            base_url="https://ark.cn-beijing.volces.com/api/compatible",
            model="deepseek-v4-1-flash-261214",
            api_key="test-key-redacted",
        ),
        profiles={},
    )


def test_store_closed_loop_and_weekly_metrics(tmp_path: Path) -> None:
    store = DiffMinerStore(tmp_path / "dm.db")
    i1 = store.create_issue(
        title="gdcp_megatron_dcp 小包写放大",
        scenario_id="ckpt_storage",
        target_bucket="storage_product",
        severity="high",
        summary="pwrite=15180 次，均包 25.2 KiB",
        repro_cmd="ckpt-sim run --engine gdcp-megatron --format dcp",
        iso_week="2026-W52",
    )
    i2 = store.create_issue(
        title="MetaOps cpu vs meta 文件数不一致",
        scenario_id="metaops_self",
        target_bucket="metaops_self",
        severity="critical",
        iso_week="2026-W52",
    )
    i3 = store.create_issue(
        title="误报样例",
        scenario_id="ckpt_storage",
        target_bucket="storage_product",
        iso_week="2026-W52",
    )
    store.update_issue(i3["id"], status="false_positive")
    store.update_issue(i1["id"], status="verified", local_verified=True, verify_notes="连续两次复现")
    store.update_issue(i1["id"], status="pushed_qa", eng_owner="alice", qa_ticket="QA-101")

    wk = store.weekly_metrics(current_week="2026-W52")["this_week"]
    assert wk["total_mined"] == 2
    assert wk["false_positives"] == 1
    assert wk["storage_product"] == 1
    assert wk["metaops_self"] == 1
    assert wk["local_verified"] == 1
    assert wk["pushed_qa"] == 1
    assert i2["target_bucket"] == "metaops_self"


def test_local_validator_detects_real_anomalies_and_cpu_meta_parity() -> None:
    metaops_dir = REPO_ROOT.parent / "metaops"
    eng = ValidatorEngine(metaops_path=metaops_dir if metaops_dir.is_dir() else None)

    ckpt_exec = {
        "scenario_id": "ckpt_storage",
        "runner": "real_ckpt_sim_local",
        "variants": [
            {
                "variant": "gdcp_megatron_dcp",
                "exit_code": 0,
                "byte_verified": True,
                "save_wall_s": 2.33,
                "load_wall_s": 0.93,
                "save_gb_s": 0.21,
                "disk_files": 10,
                "disk_bytes": 383266094,
                "pwrite_ops": 15180,
                "mean_pwrite_kib": 25.2,
                "pread_ops": 466,
                "mean_pread_kib": 936.0,
                "non_payload_overhead_pct": 95.0,
                "save_stages_s": {"payload_io_s": 0.116, "commit_s": 0.993, "accessor_s": 0.479, "cpu_plan_s": 0.229},
                "cmd": "ckpt-sim run --engine gdcp-megatron",
            },
            {
                "variant": "native_dcp",
                "exit_code": 0,
                "byte_verified": True,
                "save_wall_s": 1.10,
                "load_wall_s": 0.85,
                "save_gb_s": 0.35,
                "disk_files": 5,
                "disk_bytes": 383000000,
                "pwrite_ops": 200,
                "mean_pwrite_kib": 1800.0,
                "pread_ops": 200,
                "mean_pread_kib": 1800.0,
                "non_payload_overhead_pct": 25.0,
                "save_stages_s": {},
                "cmd": "ckpt-sim run --engine native-dcp",
            },
        ],
    }
    res_ckpt = eng.validate_local_execution(ckpt_exec)
    kinds = {c["kind"] for c in res_ckpt["candidate_diffs"]}
    assert "small_write_amplification" in kinds
    assert "control_plane_overhead" in kinds
    assert "cross_engine_lag" in kinds
    assert all(c["suggested_bucket"] == "storage_product" for c in res_ckpt["candidate_diffs"])

    meta_exec = {
        "scenario_id": "metaops_self",
        "runner": "real_metaops_zero_gpu_self_audit",
        "cpu_vs_meta_parity": {
            "cpu": {"exit_code": 0, "byte_verified": True, "disk_files": 10, "disk_bytes": 100000000, "save_wall_s": 1.0, "load_wall_s": 0.5, "strided_calls": 100, "range_calls": 0, "file_io_save": {"pwrite_ops": 100}, "peak_rss_per_rank_mib": 400.0},
            "meta": {"exit_code": 0, "byte_verified": True, "disk_files": 9, "disk_bytes": 90000000, "save_wall_s": 0.9, "load_wall_s": 0.4, "strided_calls": 90, "range_calls": 10, "file_io_save": {"pwrite_ops": 90}, "peak_rss_per_rank_mib": 200.0},
        },
        "cuda_shim_build": {"compiled": True, "so_bytes": 120000},
        "metaops_pytest": {"exit_code": 0, "summary_line": "19 passed"},
    }
    res_meta = eng.validate_local_execution(meta_exec)
    assert res_meta["overall_verdict"] == "FAIL"
    if metaops_dir.is_dir():
        assert res_meta["backend"] == "metaops.verifier"
    assert any(c["suggested_bucket"] == "metaops_self" for c in res_meta["candidate_diffs"])


def test_harness_env_and_json_parser(tmp_path: Path) -> None:
    cfg = HarnessConfig(
        base_url="https://ark.cn-beijing.volces.com/api/compatible/",
        api_key="ark-secret-123",
        model="deepseek-v4-1-flash-261214",
        cwd=tmp_path,
    )
    env = cfg.build_sdk_env()
    assert env["ANTHROPIC_BASE_URL"] == "https://ark.cn-beijing.volces.com/api/compatible"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "ark-secret-123"
    assert env["ANTHROPIC_MODEL"] == "deepseek-v4-1-flash-261214"
    parsed = extract_json_object('Result:\n```json\n{"status": "ok", "findings": [],}\n```')
    assert parsed["status"] == "ok"


def test_comms_local_outbox_dispatch(tmp_path: Path) -> None:
    store = DiffMinerStore(tmp_path / "c.db")
    issue = store.create_issue(
        title="KV 盘读延迟偏高",
        scenario_id="kv_cache_storage",
        target_bucket="storage_product",
        severity="high",
        summary="POSIX 盘相对 tmpfs 慢 2.1x",
    )
    assert "KV 盘读延迟偏高" in format_issue_card_markdown(issue)
    res = CommsDispatcher(store, tmp_path / "data").dispatch(issue, event_type="qa_push", channel_id="local-outbox")
    assert res["event"]["status"] == "sent"
    assert Path(res["event"]["response"]["outbox_md"]).is_file()


def test_fastapi_custom_cmd_and_closed_loop(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    client = TestClient(make_app(cfg))

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["mode"] == "zero_gpu_cluster"
    assert r_health.json()["worker_nodes_count"] >= 1

    # Register a secondary pure-CPU worker node for multi-node cluster scaling
    r_add_w = client.post(
        "/api/workers",
        json={"name": "cpu-node-2", "ssh_host": "cpu-node-2", "cpus": 64},
    )
    assert r_add_w.status_code == 200
    assert len(client.get("/api/workers").json()) == 2

    # Multi-node parallel fan-out check (two logical local nodes verifying METAOPS_NCCL_TCP / NNODES / NODE_RANK)
    r_multi = client.post(
        "/api/mine",
        json={
            "scenario_id": "ckpt_storage",
            "custom_cmd": "echo \"nccl=$METAOPS_NCCL_TCP nnodes=$NNODES rank=$NODE_RANK\"",
            "params": {"nodes": ["localhost", "127.0.0.1"]},
            "harness_mode": "validator_only",
        },
    )
    assert r_multi.status_code == 200
    mb = r_multi.json()
    assert mb["execution"]["runner"] == "custom_cmd_multinode"
    assert mb["execution"]["cluster_scale"]["node_count"] == 2
    assert "nccl=1 nnodes=2 rank=0" in mb["execution"]["stdout_tail"]
    assert "nccl=1 nnodes=2 rank=1" in mb["execution"]["stdout_tail"]
    assert mb["validator"]["overall_verdict"] == "PASS"

    # Real local command execution (non-zero exit triggers deterministic real finding)
    r_mine = client.post(
        "/api/mine",
        json={
            "scenario_id": "metaops_self",
            "custom_cmd": "python3 -c 'import sys; sys.stderr.write(\"simulated failure\\n\"); sys.exit(2)'",
            "harness_mode": "validator_only",
        },
    )
    assert r_mine.status_code == 200
    body = r_mine.json()
    assert body["run"]["status"] == "completed"
    assert body["validator"]["overall_verdict"] == "FAIL"
    assert len(body["issues"]) == 1
    iid = body["issues"][0]["id"]

    # Local verify -> Eng confirm -> Push QA -> Promote KB
    assert client.post(f"/api/issues/{iid}/verify", json={"local_verified": True, "verify_notes": "repro ok"}).json()["status"] == "verified"
    assert client.post(f"/api/issues/{iid}/confirm-eng", json={"eng_owner": "bob", "eng_notes": "confirmed"}).json()["status"] == "eng_confirmed"
    assert client.post(f"/api/issues/{iid}/push-qa", json={"channel_id": "local-outbox"}).json()["issue"]["status"] == "pushed_qa"
    assert client.post(f"/api/issues/{iid}/promote-knowledge").status_code == 200
    assert client.get("/").status_code == 200

    # Harbor v1.0 protocol status, task validation, trial artifacts, and issue export
    hb_status = client.get("/api/harbor/status").json()
    assert hb_status["harbor_version"] == "1.0"
    assert hb_status["overall_status"] == "active_host_direct_v1"
    hb_tasks = client.get("/api/harbor/tasks").json()
    assert len(hb_tasks) >= 4
    assert all(t["valid"] for t in hb_tasks)

    # Verify Harbor trial artifacts were emitted with non-empty deterministic checks
    import json as _json

    harbor_info = body["harbor"]
    assert Path(harbor_info["result_json"]).is_file()
    assert Path(harbor_info["reward_json"]).is_file()
    assert Path(harbor_info["reward_txt"]).is_file()
    assert Path(harbor_info["trajectory_json"]).is_file()
    assert Path(harbor_info["reward_txt"]).read_text(encoding="utf-8").strip() == "0.0"
    reward_obj = _json.loads(Path(harbor_info["reward_json"]).read_text(encoding="utf-8"))
    assert reward_obj["checks"].get("exit_zero") == 0.0
    assert reward_obj["detected_findings_count"] == 1

    # Export an 8-Rank issue with special chars in title -> verify TOML safety and preserved topology flags
    r_8r = client.post(
        "/api/issues",
        json={
            "title": '8-Rank "hf" \\ path\\nregression check',
            "scenario_id": "ckpt_storage",
            "target_bucket": "storage_product",
            "severity": "high",
            "repro_cmd": "ckpt-sim run --engine gdcp-megatron --format hf --tp 2 --dp 4 --pp 1",
        },
    )
    assert r_8r.status_code == 201
    iid_8r = r_8r.json()["id"]
    r_exp = client.post(f"/api/harbor/tasks/export-issue/{iid_8r}")
    assert r_exp.status_code == 200
    exp_body = r_exp.json()
    assert exp_body["validation"]["valid"] is True
    assert "--tp 2 --dp 4 --pp 1" in (Path(exp_body["task_dir"]) / "tests" / "test.sh").read_text(encoding="utf-8")
    assert len(client.get("/api/harbor/tasks").json()) >= 5


def test_builtin_harbor_tasks_valid() -> None:
    tasks = discover_harbor_tasks(REPO_ROOT / "tasks")
    assert {t["task_id"] for t in tasks} == {
        "ckpt_storage",
        "kv_cache_storage",
        "dataloader_storage",
        "metaops_self",
    }
    assert all(t["valid"] and not t["warnings"] for t in tasks)
    st = get_harbor_protocol_status()
    assert st["harbor_version"] == "1.0"
    assert any(c["id"] == "container_sandbox" and c["status"] == "declarative_ready" for c in st["capabilities"])


def test_exec_diff_symmetric_validator_when_available(tmp_path: Path) -> None:
    """Test real cklxx/exec_diff symmetric A/B evaluation when exec_diff is discoverable."""
    cand = Path.home() / "code" / "cklxx" / "exec_diff"
    if not cand.is_dir():
        cand = REPO_ROOT.parent / "exec_diff"
    eng = ValidatorEngine(exec_diff_path=cand if cand.is_dir() else None)
    if not eng.probe_backends().get("exec_diff"):
        return

    # Pure-stdlib symmetric request (FeaturewiseGini only, runs without optional rp_expr)
    import json as _json

    req = {
        "spec": {
            "metric_ids": ["callwatch_stack_distance"],
            "weights": [1.0],
        },
        "result": {
            "a": [
                {
                    "callwatch": {"thread_id2stack_sets": {"1000:1000": {"stack_counts": {"f1->f2": 2}, "stack_seq": ["f1->f2", "f1->f2"]}}},
                    "nsys": {"row2timeline_data": {}},
                },
                {
                    "callwatch": {"thread_id2stack_sets": {"1010:1010": {"stack_counts": {"f1->f2": 2}, "stack_seq": ["f1->f2", "f1->f2"]}}},
                    "nsys": {"row2timeline_data": {}},
                },
            ],
            "b": [
                {
                    "callwatch": {"thread_id2stack_sets": {"2000:2000": {"stack_counts": {"f1->f2": 2, "f1->f3": 1}, "stack_seq": ["f1->f2", "f1->f2", "f1->f3"]}}},
                    "nsys": {"row2timeline_data": {}},
                },
                {
                    "callwatch": {"thread_id2stack_sets": {"2010:2010": {"stack_counts": {"f1->f2": 2, "f1->f3": 1}, "stack_seq": ["f1->f2", "f1->f2", "f1->f3"]}}},
                    "nsys": {"row2timeline_data": {}},
                },
            ],
        },
    }
    req_path = tmp_path / "ab_request.json"
    req_path.write_text(_json.dumps(req), encoding="utf-8")

    res = eng.run_exec_diff(req_path, scenario_id="ckpt_storage")
    assert res["backend"] == "exec_diff"
    assert res["overall_verdict"] == "WARN"
    assert res["summary_scores"]["a_total"] == 0.0
    assert res["summary_scores"]["b_total"] == 0.0
    assert res["summary_scores"]["ab_total"] > 0.0
    assert len(res["candidate_diffs"]) == 1

    # Verify API endpoint /api/exec-diff works end-to-end
    cfg = _make_test_config(tmp_path)
    cfg.exec_diff_path = cand if cand.is_dir() else None
    client = TestClient(make_app(cfg))
    r_api = client.post(
        "/api/exec-diff",
        json={"target_path": str(req_path), "scenario_id": "ckpt_storage", "persist_issues": True},
    )
    assert r_api.status_code == 200
    assert r_api.json()["overall_verdict"] == "WARN"
    assert len(r_api.json()["issues"]) == 1
