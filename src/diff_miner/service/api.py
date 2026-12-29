"""FastAPI HTTP API + Zero-GPU Diff Miner Service & Dashboard (single-node & multi-node parallel).

Boot via:
  diff-miner serve --host 0.0.0.0 --port 8766
"""

from __future__ import annotations

import asyncio
import shutil
import socket
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from diff_miner import __version__
from diff_miner.comms import CommsDispatcher
from diff_miner.config import AppConfig, load_config
from diff_miner.db import DiffMinerStore, current_host_meta, now_iso
from diff_miner.harbor import (
    discover_harbor_tasks,
    export_issue_as_harbor_task,
    get_harbor_protocol_status,
)
from diff_miner.harness import ClaudeCodeHarness, HarnessConfig
from diff_miner.models import BUILTIN_SCENARIOS, SCENARIO_MAP, IssueStatus
from diff_miner.pipeline import DiffMinerPipeline, load_shared_knowledge_context
from diff_miner.runners import LocalScenarioRunner, probe_worker_node
from diff_miner.validator import ValidatorEngine

UI_DIR = Path(__file__).resolve().parent / "ui"


class IssueCreateIn(BaseModel):
    title: str = Field(..., min_length=1, max_length=240)
    scenario_id: str
    target_bucket: str | None = None
    severity: str = "medium"
    summary: str = ""
    repro_cmd: str = ""
    evidence: dict[str, Any] = Field(default_factory=dict)
    validator_verdict: str = ""
    iso_week: str | None = None


class IssuePatchIn(BaseModel):
    title: str | None = None
    scenario_id: str | None = None
    target_bucket: str | None = None
    severity: str | None = None
    status: str | None = None
    summary: str | None = None
    repro_cmd: str | None = None
    validator_verdict: str | None = None
    local_verified: bool | None = None
    verify_host: str | None = None
    verify_notes: str | None = None
    eng_owner: str | None = None
    eng_notes: str | None = None
    qa_ticket: str | None = None


class VerifyLocalIn(BaseModel):
    local_verified: bool = True
    verify_host: str | None = None
    verify_notes: str = ""


class ConfirmEngIn(BaseModel):
    eng_owner: str = Field(..., min_length=1)
    eng_notes: str = ""


class PushQaIn(BaseModel):
    channel_id: str | None = None
    qa_ticket: str = ""
    extra_note: str = ""
    event_type: str = "qa_push"


class MineRequestIn(BaseModel):
    scenario_id: str
    harness_mode: str = Field("structured", description="structured | agentic | validator_only")
    custom_cmd: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    extra_context: str = ""
    profile_name: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    persist_issues: bool = True
    max_turns: int = 10
    background: bool = False


class HarnessTestIn(BaseModel):
    profile_name: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None


class KnowledgeIn(BaseModel):
    title: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    scenario_id: str = "shared"
    kind: str = "pattern"
    source_issue_id: str | None = None
    append_to_file: bool = False


class CommsChannelIn(BaseModel):
    id: str | None = None
    name: str
    kind: str = Field(..., description="lark_cli | webhook | local_outbox")
    target: str = ""
    purpose: str = "qa"
    enabled: bool = True
    config: dict[str, Any] = Field(default_factory=dict)


class WorkerNodeIn(BaseModel):
    id: str | None = None
    name: str
    ssh_host: str
    work_dir: str = ""
    cpus: int = 0
    notes: str = ""
    enabled: bool = True


class ExecDiffRunIn(BaseModel):
    target_path: str = Field(..., min_length=1)
    scenario_id: str = "metaops_self"
    thread_matcher: str | None = None
    execution_matcher: str | None = None
    persist_issues: bool = False


def make_app(cfg: AppConfig | None = None) -> FastAPI:
    config = cfg or load_config()
    store = DiffMinerStore(config.db_path)
    pipeline = DiffMinerPipeline(config, store)
    runner = LocalScenarioRunner(config)
    validator = ValidatorEngine(
        metaops_path=config.metaops_path,
        exec_diff_path=config.exec_diff_path,
    )
    comms = CommsDispatcher(store, config.data_dir)

    app = FastAPI(title="Diff Miner Service (Zero-GPU Single & Multi-Node Parallel)", version=__version__)
    app.state.config = config
    app.state.store = store
    app.state.pipeline = pipeline

    if UI_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")

    @app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def index():
        idx = UI_DIR / "index.html"
        if not idx.is_file():
            return HTMLResponse("<h1>Diff Miner API running</h1>")
        return FileResponse(str(idx))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        workers = store.list_worker_nodes()
        return {
            "status": "ok",
            "version": __version__,
            "mode": "zero_gpu_cluster",
            "host": current_host_meta(),
            "worker_nodes_count": sum(1 for w in workers if w["enabled"]),
            "db_path": str(config.db_path),
            "claude_cli": shutil.which("claude"),
            "lark_cli": shutil.which("lark-cli"),
            "runner_capabilities": runner.probe_capabilities(),
            "validator_backends": validator.probe_backends(),
            "harbor_protocol": {
                "version": get_harbor_protocol_status()["harbor_version"],
                "status": get_harbor_protocol_status()["overall_status"],
            },
            "active_harness": config.default_profile.masked_dict(),
            "scenarios_count": len(BUILTIN_SCENARIOS),
        }

    @app.get("/api/metrics/weekly")
    def weekly_metrics(weeks: int = Query(8, ge=1, le=52), week: str | None = None) -> dict[str, Any]:
        return store.weekly_metrics(weeks=weeks, current_week=week)

    @app.get("/api/scenarios")
    def list_scenarios() -> list[dict[str, Any]]:
        issues = store.list_issues(limit=1000)
        runs = store.list_runs(limit=100)
        out: list[dict[str, Any]] = []
        for sc in BUILTIN_SCENARIOS:
            sc_issues = [
                x for x in issues if x["scenario_id"] == sc.id and x["status"] != IssueStatus.FALSE_POSITIVE.value
            ]
            sc_runs = [r for r in runs if r["scenario_id"] == sc.id]
            d = sc.to_dict()
            d["issue_count"] = len(sc_issues)
            d["storage_product_count"] = sum(1 for x in sc_issues if x["target_bucket"] == "storage_product")
            d["metaops_self_count"] = sum(1 for x in sc_issues if x["target_bucket"] == "metaops_self")
            d["pushed_qa_count"] = sum(1 for x in sc_issues if x["status"] in ("pushed_qa", "resolved"))
            d["latest_run"] = sc_runs[0] if sc_runs else None
            out.append(d)
        return out

    @app.get("/api/issues")
    def list_issues(
        scenario_id: str | None = None,
        target_bucket: str | None = None,
        status: str | None = None,
        iso_week: str | None = None,
        limit: int = Query(200, ge=1, le=1000),
    ) -> list[dict[str, Any]]:
        return store.list_issues(
            scenario_id=scenario_id or None,
            target_bucket=target_bucket or None,
            status=status or None,
            iso_week=iso_week or None,
            limit=limit,
        )

    @app.post("/api/issues", status_code=201)
    def create_issue(body: IssueCreateIn) -> dict[str, Any]:
        try:
            return store.create_issue(
                title=body.title,
                scenario_id=body.scenario_id,
                target_bucket=body.target_bucket,
                severity=body.severity,
                summary=body.summary,
                repro_cmd=body.repro_cmd,
                evidence=body.evidence,
                validator_verdict=body.validator_verdict,
                source="manual",
                iso_week=body.iso_week,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/issues/{issue_id}")
    def get_issue(issue_id: str) -> dict[str, Any]:
        item = store.get_issue(issue_id)
        if not item:
            raise HTTPException(status_code=404, detail="Issue not found")
        item["push_events"] = store.list_push_events(issue_id=issue_id)
        return item

    @app.patch("/api/issues/{issue_id}")
    def patch_issue(issue_id: str, body: IssuePatchIn) -> dict[str, Any]:
        try:
            return store.update_issue(issue_id, **body.model_dump(exclude_none=True))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/issues/{issue_id}")
    def delete_issue(issue_id: str) -> dict[str, Any]:
        if not store.delete_issue(issue_id):
            raise HTTPException(status_code=404, detail="Issue not found")
        return {"deleted": issue_id}

    @app.post("/api/issues/{issue_id}/verify")
    def verify_local(issue_id: str, body: VerifyLocalIn) -> dict[str, Any]:
        existing = store.get_issue(issue_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Issue not found")
        next_status = existing["status"]
        if next_status == IssueStatus.MINED.value and body.local_verified:
            next_status = IssueStatus.VERIFIED.value
        return store.update_issue(
            issue_id,
            status=next_status,
            local_verified=body.local_verified,
            verify_host=body.verify_host or socket.gethostname(),
            verify_notes=body.verify_notes,
        )

    @app.post("/api/issues/{issue_id}/confirm-eng")
    def confirm_eng(issue_id: str, body: ConfirmEngIn) -> dict[str, Any]:
        existing = store.get_issue(issue_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Issue not found")
        next_status = (
            IssueStatus.ENG_CONFIRMED.value
            if existing["status"] in (IssueStatus.MINED.value, IssueStatus.VERIFIED.value)
            else existing["status"]
        )
        return store.update_issue(
            issue_id,
            status=next_status,
            eng_owner=body.eng_owner,
            eng_notes=body.eng_notes,
        )

    @app.post("/api/issues/{issue_id}/push-qa")
    def push_qa(issue_id: str, body: PushQaIn) -> dict[str, Any]:
        issue = store.get_issue(issue_id)
        if not issue:
            raise HTTPException(status_code=404, detail="Issue not found")
        try:
            res = comms.dispatch(
                issue,
                event_type=body.event_type,
                channel_id=body.channel_id,
                qa_ticket=body.qa_ticket,
                extra_note=body.extra_note,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        updated = issue
        if body.event_type == "qa_push":
            updated = store.update_issue(
                issue_id,
                status=IssueStatus.PUSHED_QA.value,
                qa_ticket=body.qa_ticket or res["event"]["id"],
                qa_pushed_at=now_iso(),
            )
        return {"issue": updated, "dispatch": res}

    @app.post("/api/issues/{issue_id}/promote-knowledge")
    def promote_knowledge(issue_id: str) -> dict[str, Any]:
        issue = store.get_issue(issue_id)
        if not issue:
            raise HTTPException(status_code=404, detail="Issue not found")
        kind = "false_positive" if issue["status"] == IssueStatus.FALSE_POSITIVE.value else "pattern"
        return store.add_knowledge(
            title=issue["title"],
            content=issue["summary"] or f"Promoted from {issue['id']} ({issue['target_bucket']})",
            scenario_id=issue["scenario_id"],
            kind=kind,
            source_issue_id=issue["id"],
        )

    @app.post("/api/mine")
    async def trigger_mine(body: MineRequestIn, background_tasks: BackgroundTasks) -> dict[str, Any]:
        if body.scenario_id not in SCENARIO_MAP:
            raise HTTPException(status_code=400, detail=f"Unknown scenario_id: {body.scenario_id}")
        if body.background:
            async def _bg() -> None:
                await pipeline.run_scenario(
                    scenario_id=body.scenario_id,
                    custom_cmd=body.custom_cmd,
                    params=body.params,
                    extra_context=body.extra_context,
                    harness_mode=body.harness_mode,
                    profile_name=body.profile_name,
                    base_url=body.base_url,
                    api_key=body.api_key,
                    model=body.model,
                    persist_issues=body.persist_issues,
                    max_turns=body.max_turns,
                )

            background_tasks.add_task(asyncio.run, _bg())
            return {"accepted": True, "scenario_id": body.scenario_id, "mode": body.harness_mode}

        return await pipeline.run_scenario(
            scenario_id=body.scenario_id,
            custom_cmd=body.custom_cmd,
            params=body.params,
            extra_context=body.extra_context,
            harness_mode=body.harness_mode,
            profile_name=body.profile_name,
            base_url=body.base_url,
            api_key=body.api_key,
            model=body.model,
            persist_issues=body.persist_issues,
            max_turns=body.max_turns,
        )

    @app.get("/api/runs")
    def list_runs(scenario_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        return store.list_runs(scenario_id=scenario_id, limit=limit)

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        r = store.get_run(run_id)
        if not r:
            raise HTTPException(status_code=404, detail="Run not found")
        return r

    @app.get("/api/validations")
    def list_validations(limit: int = 40) -> list[dict[str, Any]]:
        return store.list_validation_records(limit=limit)

    @app.get("/api/harness/profiles")
    def harness_profiles() -> dict[str, Any]:
        return {
            "active": config.default_profile.masked_dict(),
            "profiles": [p.masked_dict() for p in config.profiles.values()],
        }

    @app.post("/api/harness/test")
    async def test_harness(body: HarnessTestIn) -> dict[str, Any]:
        prof = config.profiles.get(body.profile_name) if body.profile_name else config.default_profile
        if prof is None:
            prof = config.default_profile
        h_cfg = HarnessConfig(
            base_url=(body.base_url or prof.base_url).rstrip("/"),
            api_key=body.api_key if body.api_key is not None else prof.api_key,
            model=body.model or prof.model,
            cwd=config.root_dir,
            mode="structured",
            max_turns=2,
        )
        res = await ClaudeCodeHarness(h_cfg).ping()
        return res.to_dict()

    @app.get("/api/knowledge")
    def get_knowledge(scenario_id: str | None = None) -> dict[str, Any]:
        files: list[dict[str, str]] = []
        if config.knowledge_dir.is_dir():
            for fp in sorted(config.knowledge_dir.rglob("*.md")):
                files.append(
                    {
                        "path": str(fp.relative_to(config.root_dir)),
                        "content": fp.read_text(encoding="utf-8"),
                    }
                )
        return {"files": files, "entries": store.list_knowledge(scenario_id=scenario_id)}

    @app.post("/api/knowledge", status_code=201)
    def add_knowledge(body: KnowledgeIn) -> dict[str, Any]:
        entry = store.add_knowledge(
            title=body.title,
            content=body.content,
            scenario_id=body.scenario_id,
            kind=body.kind,
            source_issue_id=body.source_issue_id,
        )
        if body.append_to_file:
            kp = config.knowledge_dir / "known_patterns.md"
            with kp.open("a", encoding="utf-8") as f:
                f.write(f"\n- [{body.scenario_id}/{body.kind}] **{body.title}**: {body.content}\n")
        return entry

    @app.get("/api/skills")
    def get_skills() -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        if config.skills_dir.is_dir():
            for sp in sorted(config.skills_dir.glob("*/SKILL.md")):
                out.append(
                    {
                        "name": sp.parent.name,
                        "path": str(sp.relative_to(config.root_dir)),
                        "content": sp.read_text(encoding="utf-8"),
                    }
                )
        return out

    @app.get("/api/scenarios/{scenario_id}/context")
    def get_scenario_context(scenario_id: str) -> dict[str, Any]:
        if scenario_id not in SCENARIO_MAP:
            raise HTTPException(status_code=404, detail="Unknown scenario")
        return load_shared_knowledge_context(config, store, scenario_id)

    @app.get("/api/comms/channels")
    def list_channels() -> list[dict[str, Any]]:
        return store.list_comms_channels()

    @app.post("/api/comms/channels")
    def upsert_channel(body: CommsChannelIn) -> dict[str, Any]:
        return store.upsert_comms_channel(
            channel_id=body.id,
            name=body.name,
            kind=body.kind,
            target=body.target,
            purpose=body.purpose,
            enabled=body.enabled,
            config=body.config,
        )

    @app.get("/api/push-events")
    def list_push_events(issue_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        return store.list_push_events(issue_id=issue_id, limit=limit)

    @app.get("/api/workers")
    def list_workers() -> list[dict[str, Any]]:
        return store.list_worker_nodes()

    @app.post("/api/workers")
    def upsert_worker(body: WorkerNodeIn) -> dict[str, Any]:
        return store.upsert_worker_node(
            node_id=body.id,
            name=body.name,
            ssh_host=body.ssh_host,
            work_dir=body.work_dir,
            cpus=body.cpus,
            notes=body.notes,
            enabled=body.enabled,
        )

    @app.delete("/api/workers/{node_id}")
    def delete_worker(node_id: str) -> dict[str, Any]:
        if not store.delete_worker_node(node_id):
            raise HTTPException(status_code=404, detail="Worker node not found")
        return {"deleted": node_id}

    @app.post("/api/workers/{node_id}/probe")
    def probe_worker(node_id: str) -> dict[str, Any]:
        nodes = {n["id"]: n for n in store.list_worker_nodes()}
        if node_id not in nodes:
            raise HTTPException(status_code=404, detail="Worker node not found")
        res = probe_worker_node(nodes[node_id]["ssh_host"])
        if res.get("reachable") and res.get("cpus"):
            store.upsert_worker_node(
                node_id=node_id,
                name=nodes[node_id]["name"],
                ssh_host=nodes[node_id]["ssh_host"],
                work_dir=nodes[node_id]["work_dir"],
                cpus=int(res["cpus"]),
                notes=nodes[node_id]["notes"],
                enabled=nodes[node_id]["enabled"],
            )
        return res

    @app.get("/api/harbor/status")
    def harbor_status() -> dict[str, Any]:
        return get_harbor_protocol_status()

    @app.get("/api/harbor/tasks")
    def harbor_tasks() -> list[dict[str, Any]]:
        tasks_dir = config.tasks_dir or (config.root_dir / "tasks")
        tasks = discover_harbor_tasks(tasks_dir)
        exp_dir = config.data_dir / "harbor_tasks"
        if exp_dir.is_dir():
            tasks.extend(discover_harbor_tasks(exp_dir))
        return tasks

    @app.post("/api/harbor/tasks/export-issue/{issue_id}")
    def harbor_export_issue(issue_id: str) -> dict[str, Any]:
        issue = store.get_issue(issue_id)
        if not issue:
            raise HTTPException(status_code=404, detail="Issue not found")
        out_root = config.data_dir / "harbor_tasks" / "regressions"
        return export_issue_as_harbor_task(issue, out_root)

    @app.post("/api/exec-diff")
    def run_exec_diff_endpoint(body: ExecDiffRunIn) -> dict[str, Any]:
        if body.scenario_id not in SCENARIO_MAP:
            raise HTTPException(status_code=400, detail=f"Unknown scenario_id: {body.scenario_id}")
        try:
            res = validator.run_exec_diff(
                body.target_path,
                scenario_id=body.scenario_id,
                thread_matcher=body.thread_matcher,
                execution_matcher=body.execution_matcher,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        store.save_validation_record(
            scenario_id=body.scenario_id,
            validator_type="exec_diff",
            overall_verdict=res["overall_verdict"],
            summary=res["report"],
            artifact_path=res["input_path"],
        )
        created: list[dict[str, Any]] = []
        if body.persist_issues:
            for c in res.get("candidate_diffs") or []:
                created.append(
                    store.create_issue(
                        title=c["title"],
                        scenario_id=body.scenario_id,
                        target_bucket=c["suggested_bucket"],
                        severity=c["severity"],
                        summary=c["detail"],
                        repro_cmd=c.get("repro_cmd", ""),
                        evidence=c.get("evidence", {}),
                        validator_verdict=res["overall_verdict"],
                        source="validator:exec_diff",
                    )
                )
        return {**res, "issues": created}

    return app
