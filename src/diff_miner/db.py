"""SQLite persistent store (WAL mode) for Zero-GPU Diff Miner (single-node & multi-node)."""

from __future__ import annotations

import json
import os
import platform
import socket
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from diff_miner.models import BUILTIN_SCENARIOS, SCENARIO_MAP, IssueStatus, Severity, TargetBucket

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS issues (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    scenario_id TEXT NOT NULL,
    target_bucket TEXT NOT NULL CHECK (target_bucket IN ('storage_product', 'metaops_self')),
    severity TEXT NOT NULL DEFAULT 'medium' CHECK (severity IN ('critical', 'high', 'medium', 'low')),
    status TEXT NOT NULL DEFAULT 'mined'
        CHECK (status IN ('mined', 'verified', 'eng_confirmed', 'pushed_qa', 'resolved', 'false_positive')),
    source TEXT NOT NULL DEFAULT 'miner',
    summary TEXT NOT NULL DEFAULT '',
    repro_cmd TEXT NOT NULL DEFAULT '',
    evidence_json TEXT NOT NULL DEFAULT '{}',
    validator_verdict TEXT NOT NULL DEFAULT '',
    local_verified INTEGER NOT NULL DEFAULT 0,
    verify_host TEXT NOT NULL DEFAULT '',
    verify_notes TEXT NOT NULL DEFAULT '',
    eng_owner TEXT NOT NULL DEFAULT '',
    eng_notes TEXT NOT NULL DEFAULT '',
    qa_ticket TEXT NOT NULL DEFAULT '',
    qa_pushed_at TEXT,
    run_id TEXT,
    iso_week TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_issues_week ON issues(iso_week);
CREATE INDEX IF NOT EXISTS idx_issues_scenario ON issues(scenario_id);
CREATE INDEX IF NOT EXISTS idx_issues_bucket ON issues(target_bucket);
CREATE INDEX IF NOT EXISTS idx_issues_status ON issues(status);

CREATE TABLE IF NOT EXISTS mining_runs (
    id TEXT PRIMARY KEY,
    scenario_id TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'structured',
    status TEXT NOT NULL DEFAULT 'running',
    host_name TEXT NOT NULL DEFAULT '',
    base_url TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    prompt_summary TEXT NOT NULL DEFAULT '',
    execution_json TEXT NOT NULL DEFAULT '{}',
    validator_json TEXT NOT NULL DEFAULT '{}',
    harness_json TEXT NOT NULL DEFAULT '{}',
    findings_count INTEGER NOT NULL DEFAULT 0,
    artifact_dir TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    started_at TEXT NOT NULL,
    ended_at TEXT,
    duration_s REAL
);

CREATE INDEX IF NOT EXISTS idx_runs_started ON mining_runs(started_at DESC);

CREATE TABLE IF NOT EXISTS validation_records (
    id TEXT PRIMARY KEY,
    scenario_id TEXT NOT NULL,
    validator_type TEXT NOT NULL,
    overall_verdict TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    artifact_path TEXT NOT NULL DEFAULT '',
    run_id TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS knowledge_entries (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    scenario_id TEXT NOT NULL DEFAULT 'shared',
    kind TEXT NOT NULL DEFAULT 'pattern',
    content TEXT NOT NULL,
    source_issue_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS comms_channels (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('lark_cli', 'webhook', 'local_outbox')),
    target TEXT NOT NULL DEFAULT '',
    purpose TEXT NOT NULL DEFAULT 'qa',
    enabled INTEGER NOT NULL DEFAULT 1,
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS worker_nodes (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    ssh_host TEXT NOT NULL,
    work_dir TEXT NOT NULL DEFAULT '',
    cpus INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS push_events (
    id TEXT PRIMARY KEY,
    issue_id TEXT NOT NULL,
    channel_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    response_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
"""


def now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso_week_of(dt: datetime | None = None) -> str:
    d = dt or datetime.now(UTC)
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def recent_iso_weeks(count: int = 8) -> list[str]:
    today = datetime.now(UTC)
    seen: list[str] = []
    for i in range(count - 1, -1, -1):
        w = iso_week_of(today - timedelta(weeks=i))
        if w not in seen:
            seen.append(w)
    return seen


def current_host_meta() -> dict[str, Any]:
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "cpus": os.cpu_count() or 1,
    }


class DiffMinerStore:
    """Thread-safe SQLite store encapsulating all persistence for Diff Miner."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(SCHEMA_SQL)
            self._seed_defaults(conn)

    def _seed_defaults(self, conn: sqlite3.Connection) -> None:
        now = now_iso()
        if conn.execute("SELECT COUNT(*) FROM comms_channels").fetchone()[0] == 0:
            conn.executemany(
                """
                INSERT INTO comms_channels (id, name, kind, target, purpose, enabled, config_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        "local-outbox",
                        "本地 QA 推送归档 (Outbox)",
                        "local_outbox",
                        "data/outbox",
                        "qa",
                        1,
                        json.dumps({"note": "本地落盘 Markdown + JSON 推送单，绑定飞书群或 Webhook 后可直发。"}),
                        now,
                    ),
                    (
                        "lark-qa-default",
                        "飞书 QA / 研发群通道",
                        "lark_cli",
                        "",
                        "qa",
                        0,
                        json.dumps({"identity": "bot", "hint": "填写飞书 chat_id (oc_xxx) 并启用。"}),
                        now,
                    ),
                ],
            )
        if conn.execute("SELECT COUNT(*) FROM worker_nodes").fetchone()[0] == 0:
            host = socket.gethostname()
            conn.execute(
                """
                INSERT INTO worker_nodes (id, name, ssh_host, work_dir, cpus, notes, enabled, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "local-primary",
                    f"{host} (主控纯 CPU 节点)",
                    "localhost",
                    str(Path.cwd()),
                    os.cpu_count() or 1,
                    "当前主节点；可继续添加更多纯 CPU SSH 节点组建多机大规模并行仿真集群。",
                    1,
                    now,
                ),
            )

    # ------------------------------------------------------------------
    # Issues CRUD & Closed-Loop Transitions
    # ------------------------------------------------------------------

    def create_issue(
        self,
        *,
        title: str,
        scenario_id: str,
        target_bucket: str | None = None,
        severity: str = Severity.MEDIUM.value,
        summary: str = "",
        repro_cmd: str = "",
        evidence: dict[str, Any] | None = None,
        validator_verdict: str = "",
        source: str = "manual",
        run_id: str | None = None,
        iso_week: str | None = None,
    ) -> dict[str, Any]:
        if scenario_id not in SCENARIO_MAP:
            raise ValueError(f"Unknown scenario_id: {scenario_id!r}; expected one of {sorted(SCENARIO_MAP)}")
        bucket = target_bucket or SCENARIO_MAP[scenario_id].default_bucket.value
        if bucket not in (TargetBucket.STORAGE_PRODUCT.value, TargetBucket.METAOPS_SELF.value):
            raise ValueError(f"Invalid target_bucket: {bucket!r}")
        if severity not in {s.value for s in Severity}:
            raise ValueError(f"Invalid severity: {severity!r}")

        issue_id = f"DM-{uuid.uuid4().hex[:8].upper()}"
        now = now_iso()
        wk = iso_week or iso_week_of()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO issues (
                    id, title, scenario_id, target_bucket, severity, status, source,
                    summary, repro_cmd, evidence_json, validator_verdict,
                    verify_host, run_id, iso_week, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    issue_id,
                    title.strip(),
                    scenario_id,
                    bucket,
                    severity,
                    IssueStatus.MINED.value,
                    source,
                    summary.strip(),
                    repro_cmd.strip(),
                    json.dumps(evidence or {}, ensure_ascii=False),
                    validator_verdict,
                    socket.gethostname(),
                    run_id,
                    wk,
                    now,
                    now,
                ),
            )
        return self.get_issue(issue_id)  # type: ignore[return-value]

    def _row_to_issue(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["evidence"] = json.loads(d.pop("evidence_json") or "{}")
        except json.JSONDecodeError:
            d["evidence"] = {}
        d["local_verified"] = bool(d["local_verified"])
        return d

    def get_issue(self, issue_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM issues WHERE id = ?", (issue_id,)).fetchone()
            return self._row_to_issue(row) if row else None

    def list_issues(
        self,
        *,
        scenario_id: str | None = None,
        target_bucket: str | None = None,
        status: str | None = None,
        iso_week: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if scenario_id:
            clauses.append("scenario_id = ?")
            params.append(scenario_id)
        if target_bucket:
            clauses.append("target_bucket = ?")
            params.append(target_bucket)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if iso_week:
            clauses.append("iso_week = ?")
            params.append(iso_week)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM issues {where} ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_issue(r) for r in rows]

    def update_issue(self, issue_id: str, **fields: Any) -> dict[str, Any]:
        allowed = {
            "title",
            "scenario_id",
            "target_bucket",
            "severity",
            "status",
            "summary",
            "repro_cmd",
            "validator_verdict",
            "local_verified",
            "verify_host",
            "verify_notes",
            "eng_owner",
            "eng_notes",
            "qa_ticket",
            "qa_pushed_at",
        }
        updates: list[str] = []
        params: list[Any] = []
        for k, v in fields.items():
            if k == "evidence" and v is not None:
                updates.append("evidence_json = ?")
                params.append(json.dumps(v, ensure_ascii=False))
                continue
            if k not in allowed or v is None:
                continue
            if k == "local_verified":
                v = 1 if v else 0
            updates.append(f"{k} = ?")
            params.append(v)
        if not updates:
            existing = self.get_issue(issue_id)
            if existing is None:
                raise KeyError(f"Issue not found: {issue_id}")
            return existing
        updates.append("updated_at = ?")
        params.append(now_iso())
        params.append(issue_id)
        with self._conn() as conn:
            cur = conn.execute(f"UPDATE issues SET {', '.join(updates)} WHERE id = ?", params)
            if cur.rowcount == 0:
                raise KeyError(f"Issue not found: {issue_id}")
        return self.get_issue(issue_id)  # type: ignore[return-value]

    def delete_issue(self, issue_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM issues WHERE id = ?", (issue_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Weekly KPI Analytics (North Star: Valid Issues Mined Per Week)
    # ------------------------------------------------------------------

    def weekly_metrics(self, weeks: int = 8, current_week: str | None = None) -> dict[str, Any]:
        wk_now = current_week or iso_week_of()
        week_list = recent_iso_weeks(weeks)
        if wk_now not in week_list:
            week_list.append(wk_now)

        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM issues").fetchall()
        issues = [self._row_to_issue(r) for r in rows]

        def _summarize(subset: list[dict[str, Any]]) -> dict[str, Any]:
            valid = [x for x in subset if x["status"] != IssueStatus.FALSE_POSITIVE.value]
            return {
                "total_mined": len(valid),
                "false_positives": len(subset) - len(valid),
                "storage_product": sum(1 for x in valid if x["target_bucket"] == TargetBucket.STORAGE_PRODUCT.value),
                "metaops_self": sum(1 for x in valid if x["target_bucket"] == TargetBucket.METAOPS_SELF.value),
                "local_verified": sum(1 for x in valid if x["local_verified"]),
                "eng_confirmed": sum(
                    1
                    for x in valid
                    if x["status"]
                    in (IssueStatus.ENG_CONFIRMED.value, IssueStatus.PUSHED_QA.value, IssueStatus.RESOLVED.value)
                ),
                "pushed_qa": sum(
                    1 for x in valid if x["status"] in (IssueStatus.PUSHED_QA.value, IssueStatus.RESOLVED.value)
                ),
                "by_scenario": {
                    s.id: sum(1 for x in valid if x["scenario_id"] == s.id) for s in BUILTIN_SCENARIOS
                },
            }

        trend = []
        for wk in week_list:
            sub = [x for x in issues if x["iso_week"] == wk]
            s = _summarize(sub)
            s["iso_week"] = wk
            trend.append(s)

        return {
            "current_week": wk_now,
            "this_week": _summarize([x for x in issues if x["iso_week"] == wk_now]),
            "all_time": _summarize(issues),
            "weekly_trend": trend,
        }

    # ------------------------------------------------------------------
    # Mining Runs & Validation Records (with Previous Baseline Lookup)
    # ------------------------------------------------------------------

    def create_run(
        self,
        *,
        scenario_id: str,
        mode: str,
        base_url: str,
        model: str,
        prompt_summary: str = "",
        artifact_dir: str = "",
    ) -> dict[str, Any]:
        run_id = f"RUN-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        now = now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO mining_runs (
                    id, scenario_id, mode, status, host_name, base_url, model,
                    prompt_summary, artifact_dir, started_at
                ) VALUES (?, ?, ?, 'running', ?, ?, ?, ?, ?, ?)
                """,
                (run_id, scenario_id, mode, socket.gethostname(), base_url, model, prompt_summary, artifact_dir, now),
            )
        return self.get_run(run_id)  # type: ignore[return-value]

    def finish_run(
        self,
        run_id: str,
        *,
        status: str,
        execution_result: dict[str, Any] | None = None,
        validator_result: dict[str, Any] | None = None,
        harness_result: dict[str, Any] | None = None,
        findings_count: int = 0,
        artifact_dir: str | None = None,
        error: str = "",
        duration_s: float | None = None,
    ) -> dict[str, Any]:
        now = now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE mining_runs
                SET status = ?, execution_json = ?, validator_json = ?, harness_json = ?,
                    findings_count = ?, artifact_dir = COALESCE(?, artifact_dir),
                    error = ?, ended_at = ?, duration_s = ?
                WHERE id = ?
                """,
                (
                    status,
                    json.dumps(execution_result or {}, ensure_ascii=False),
                    json.dumps(validator_result or {}, ensure_ascii=False),
                    json.dumps(harness_result or {}, ensure_ascii=False),
                    findings_count,
                    artifact_dir,
                    error,
                    now,
                    duration_s,
                    run_id,
                ),
            )
        return self.get_run(run_id)  # type: ignore[return-value]

    def _row_to_run(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["execution"] = json.loads(d.pop("execution_json") or "{}")
        d["validator"] = json.loads(d.pop("validator_json") or "{}")
        d["harness"] = json.loads(d.pop("harness_json") or "{}")
        return d

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM mining_runs WHERE id = ?", (run_id,)).fetchone()
            return self._row_to_run(row) if row else None

    def get_latest_completed_run(self, scenario_id: str, *, exclude_run_id: str | None = None) -> dict[str, Any] | None:
        with self._conn() as conn:
            if exclude_run_id:
                row = conn.execute(
                    """
                    SELECT * FROM mining_runs
                    WHERE scenario_id = ? AND status = 'completed' AND id != ?
                    ORDER BY started_at DESC LIMIT 1
                    """,
                    (scenario_id, exclude_run_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM mining_runs
                    WHERE scenario_id = ? AND status = 'completed'
                    ORDER BY started_at DESC LIMIT 1
                    """,
                    (scenario_id,),
                ).fetchone()
            return self._row_to_run(row) if row else None

    def list_runs(self, *, scenario_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if scenario_id:
                rows = conn.execute(
                    "SELECT * FROM mining_runs WHERE scenario_id = ? ORDER BY started_at DESC LIMIT ?",
                    (scenario_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM mining_runs ORDER BY started_at DESC LIMIT ?", (limit,)
                ).fetchall()
            return [self._row_to_run(r) for r in rows]

    def save_validation_record(
        self,
        *,
        scenario_id: str,
        validator_type: str,
        overall_verdict: str,
        summary: dict[str, Any],
        artifact_path: str = "",
        run_id: str | None = None,
    ) -> dict[str, Any]:
        rec_id = f"VAL-{uuid.uuid4().hex[:8].upper()}"
        now = now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO validation_records (
                    id, scenario_id, validator_type, overall_verdict, summary_json,
                    artifact_path, run_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec_id,
                    scenario_id,
                    validator_type,
                    overall_verdict,
                    json.dumps(summary, ensure_ascii=False),
                    artifact_path,
                    run_id,
                    now,
                ),
            )
        return {
            "id": rec_id,
            "scenario_id": scenario_id,
            "validator_type": validator_type,
            "overall_verdict": overall_verdict,
            "summary": summary,
            "artifact_path": artifact_path,
            "run_id": run_id,
            "created_at": now,
        }

    def list_validation_records(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM validation_records ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["summary"] = json.loads(d.pop("summary_json") or "{}")
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Knowledge Base
    # ------------------------------------------------------------------

    def add_knowledge(
        self,
        *,
        title: str,
        content: str,
        scenario_id: str = "shared",
        kind: str = "pattern",
        source_issue_id: str | None = None,
    ) -> dict[str, Any]:
        kid = f"KB-{uuid.uuid4().hex[:8].upper()}"
        now = now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO knowledge_entries (id, title, scenario_id, kind, content, source_issue_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (kid, title.strip(), scenario_id, kind, content.strip(), source_issue_id, now, now),
            )
            row = conn.execute("SELECT * FROM knowledge_entries WHERE id = ?", (kid,)).fetchone()
        return dict(row)

    def list_knowledge(self, scenario_id: str | None = None) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if scenario_id:
                rows = conn.execute(
                    "SELECT * FROM knowledge_entries WHERE scenario_id IN ('shared', ?) ORDER BY created_at DESC",
                    (scenario_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM knowledge_entries ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Comms Channels & Push Events
    # ------------------------------------------------------------------

    def list_comms_channels(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM comms_channels ORDER BY created_at ASC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["enabled"] = bool(d["enabled"])
            d["config"] = json.loads(d.pop("config_json") or "{}")
            out.append(d)
        return out

    def upsert_comms_channel(
        self,
        *,
        channel_id: str | None = None,
        name: str,
        kind: str,
        target: str = "",
        purpose: str = "qa",
        enabled: bool = True,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cid = channel_id or f"ch-{uuid.uuid4().hex[:8]}"
        now = now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO comms_channels (id, name, kind, target, purpose, enabled, config_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name, kind=excluded.kind, target=excluded.target,
                    purpose=excluded.purpose, enabled=excluded.enabled, config_json=excluded.config_json
                """,
                (cid, name, kind, target, purpose, 1 if enabled else 0, json.dumps(config or {}), now),
            )
            row = conn.execute("SELECT * FROM comms_channels WHERE id = ?", (cid,)).fetchone()
        d = dict(row)
        d["enabled"] = bool(d["enabled"])
        d["config"] = json.loads(d.pop("config_json") or "{}")
        return d

    # ------------------------------------------------------------------
    # Zero-GPU Worker Cluster Nodes (Single-Node & Multi-Node Scale)
    # ------------------------------------------------------------------

    def list_worker_nodes(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM worker_nodes ORDER BY created_at ASC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["enabled"] = bool(d["enabled"])
            out.append(d)
        return out

    def upsert_worker_node(
        self,
        *,
        node_id: str | None = None,
        name: str,
        ssh_host: str,
        work_dir: str = "",
        cpus: int = 0,
        notes: str = "",
        enabled: bool = True,
    ) -> dict[str, Any]:
        nid = node_id or f"cpu-{uuid.uuid4().hex[:8]}"
        now = now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO worker_nodes (id, name, ssh_host, work_dir, cpus, notes, enabled, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name, ssh_host=excluded.ssh_host, work_dir=excluded.work_dir,
                    cpus=excluded.cpus, notes=excluded.notes, enabled=excluded.enabled
                """,
                (nid, name, ssh_host, work_dir, cpus, notes, 1 if enabled else 0, now),
            )
            row = conn.execute("SELECT * FROM worker_nodes WHERE id = ?", (nid,)).fetchone()
        d = dict(row)
        d["enabled"] = bool(d["enabled"])
        return d

    def delete_worker_node(self, node_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM worker_nodes WHERE id = ?", (node_id,))
            return cur.rowcount > 0

    def record_push_event(
        self,
        *,
        issue_id: str,
        channel_id: str,
        event_type: str,
        status: str,
        payload: dict[str, Any],
        response: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        eid = f"PUSH-{uuid.uuid4().hex[:8].upper()}"
        now = now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO push_events (id, issue_id, channel_id, event_type, status, payload_json, response_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    issue_id,
                    channel_id,
                    event_type,
                    status,
                    json.dumps(payload, ensure_ascii=False),
                    json.dumps(response or {}, ensure_ascii=False),
                    now,
                ),
            )
        return {
            "id": eid,
            "issue_id": issue_id,
            "channel_id": channel_id,
            "event_type": event_type,
            "status": status,
            "payload": payload,
            "response": response or {},
            "created_at": now,
        }

    def list_push_events(self, issue_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if issue_id:
                rows = conn.execute(
                    "SELECT * FROM push_events WHERE issue_id = ? ORDER BY created_at DESC LIMIT ?",
                    (issue_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM push_events ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json") or "{}")
            d["response"] = json.loads(d.pop("response_json") or "{}")
            out.append(d)
        return out
