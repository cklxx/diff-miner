"""Communication dispatcher for engineer review and QA push (Zero-GPU single-machine loop)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx

from diff_miner.db import DiffMinerStore, now_iso
from diff_miner.models import SCENARIO_MAP


def format_issue_card_markdown(issue: dict[str, Any], *, event_type: str = "qa_push") -> str:
    sc = SCENARIO_MAP.get(issue["scenario_id"])
    sc_label = f"{sc.name} ({sc.id})" if sc else issue["scenario_id"]
    bucket_label = "存储产品问题" if issue["target_bucket"] == "storage_product" else "MetaOps 自身问题"
    heading = "Diff Miner QA 推送单" if event_type == "qa_push" else "Diff Miner 研发确认请求"
    v_flag = "已本机复现" if issue.get("local_verified") else "待复现核对"
    lines = [
        f"## {heading} · {issue['id']}",
        f"- 标题：{issue['title']}",
        f"- 场景：{sc_label}",
        f"- 归因：{bucket_label} | 严重度：{issue['severity']} | 周次：{issue['iso_week']}",
        f"- 本机复现：{v_flag}（节点：{issue.get('verify_host') or '本机'}）",
        f"- 研发确认：{issue.get('eng_owner') or '待确认'}"
        + (f" — {issue['eng_notes']}" if issue.get("eng_notes") else ""),
        "",
        "### 问题摘要",
        issue.get("summary") or "无",
    ]
    if issue.get("repro_cmd"):
        lines.extend(["", "### 复现命令", f"```bash\n{issue['repro_cmd']}\n```"])
    return "\n".join(lines) + "\n"


def _build_feishu_card(issue: dict[str, Any], *, event_type: str) -> dict[str, Any]:
    md = format_issue_card_markdown(issue, event_type=event_type)
    header_color = "red" if issue.get("severity") in ("critical", "high") else "blue"
    title = (
        f"[QA 推送] {issue['id']} · {issue['title']}"
        if event_type == "qa_push"
        else f"[待研发确认] {issue['id']} · {issue['title']}"
    )
    return {
        "schema": "2.0",
        "header": {
            "title": {"tag": "plain_text", "content": title[:100]},
            "template": header_color,
        },
        "body": {"elements": [{"tag": "markdown", "content": md}]},
    }


class CommsDispatcher:
    """Dispatches issue review / QA handoff messages through configured comms channels."""

    def __init__(self, store: DiffMinerStore, data_dir: Path) -> None:
        self.store = store
        self.data_dir = data_dir

    def _find_channel(self, channel_id: str | None = None) -> dict[str, Any]:
        channels = self.store.list_comms_channels()
        if channel_id:
            for ch in channels:
                if ch["id"] == channel_id:
                    return ch
            raise KeyError(f"Comms channel not found: {channel_id}")
        for ch in channels:
            if ch["enabled"] and ch["kind"] != "local_outbox" and ch.get("target"):
                return ch
        for ch in channels:
            if ch["enabled"]:
                return ch
        raise RuntimeError("No enabled comms channel configured")

    def dispatch(
        self,
        issue: dict[str, Any],
        *,
        event_type: str = "qa_push",
        channel_id: str | None = None,
        qa_ticket: str = "",
        extra_note: str = "",
    ) -> dict[str, Any]:
        ch = self._find_channel(channel_id)
        md_text = format_issue_card_markdown(issue, event_type=event_type)
        if extra_note.strip():
            md_text += f"\n### 附加说明\n{extra_note.strip()}\n"

        payload: dict[str, Any] = {
            "event_type": event_type,
            "issue_id": issue["id"],
            "scenario_id": issue["scenario_id"],
            "target_bucket": issue["target_bucket"],
            "severity": issue["severity"],
            "qa_ticket": qa_ticket,
            "markdown": md_text,
        }

        kind = ch["kind"]
        response: dict[str, Any] = {}
        status = "sent"

        if kind == "local_outbox":
            out_dir = self.data_dir / "outbox"
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = now_iso().replace(":", "").replace("-", "")
            md_file = out_dir / f"{stamp}_{issue['id']}_{event_type}.md"
            json_file = out_dir / f"{stamp}_{issue['id']}_{event_type}.json"
            md_file.write_text(md_text, encoding="utf-8")
            json_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            response = {"outbox_md": str(md_file), "outbox_json": str(json_file)}
        elif kind == "webhook":
            target_url = str(ch.get("target") or "").strip()
            if not target_url:
                raise ValueError(f"Webhook channel {ch['id']} has empty target URL")
            body = {
                "msg_type": "interactive",
                "card": _build_feishu_card(issue, event_type=event_type),
                "diff_miner": payload,
            }
            resp = httpx.post(target_url, json=body, timeout=15.0)
            resp.raise_for_status()
            response = {"status_code": resp.status_code, "body": resp.text[:500]}
        elif kind == "lark_cli":
            chat_id = str(ch.get("target") or "").strip()
            if not chat_id:
                raise ValueError(f"lark_cli channel {ch['id']} has empty target chat_id")
            if shutil.which("lark-cli") is None:
                raise RuntimeError("lark-cli binary not found in PATH")
            identity = str((ch.get("config") or {}).get("identity") or "bot")
            card = _build_feishu_card(issue, event_type=event_type)
            proc = subprocess.run(
                [
                    "lark-cli",
                    "im",
                    "+messages-send",
                    "--chat-id",
                    chat_id,
                    "--msg-type",
                    "interactive",
                    "--content",
                    json.dumps(card, ensure_ascii=False),
                    "--as",
                    identity,
                ],
                capture_output=True,
                text=True,
                timeout=25,
                check=False,
            )
            if proc.returncode != 0:
                status = "failed"
                response = {"returncode": proc.returncode, "stderr": proc.stderr[:500], "stdout": proc.stdout[:500]}
            else:
                try:
                    response = json.loads(proc.stdout) if proc.stdout.strip() else {"ok": True}
                except json.JSONDecodeError:
                    response = {"stdout": proc.stdout[:500]}
        else:
            raise ValueError(f"Unsupported comms channel kind: {kind!r}")

        event = self.store.record_push_event(
            issue_id=issue["id"],
            channel_id=ch["id"],
            event_type=event_type,
            status=status,
            payload=payload,
            response=response,
        )
        if status == "failed":
            raise RuntimeError(f"Dispatch via {ch['id']} failed: {response}")
        return {"channel": ch, "event": event}
