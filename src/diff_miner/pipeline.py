"""Unified Zero-GPU Diff Miner Orchestrator (single-node & multi-node parallel) reused across N+1 scenarios.

Pipeline (100% real execution on Zero-GPU pure CPU node(s), zero GPU comparison required):
  1. Execute real workload for `scenario_id` on single-node multi-rank or multi-node CPU cluster via `LocalScenarioRunner`.
  2. Validate measured telemetry with `ValidatorEngine` (Zero-GPU hard invariants, cross-variant diffs,
     `metaops.verifier` CPU-vs-Meta parity gate, and historical regression diff vs previous run).
  3. Feed real execution + validator artifacts + shared Knowledge Base & Skills into the Claude Code
     SDK Agent Harness (`base_url` + `api_key` + `model`) for root-cause attribution strictly into
     `storage_product` or `metaops_self`.
  4. Persist runs, validation records, and mined issues into SQLite.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from diff_miner.config import AppConfig, HarnessProfile
from diff_miner.db import DiffMinerStore
from diff_miner.harbor import load_task_instruction, write_harbor_trial_artifacts
from diff_miner.harness import ClaudeCodeHarness, HarnessConfig, HarnessRunResult
from diff_miner.models import SCENARIO_MAP, Severity, TargetBucket
from diff_miner.runners import LocalScenarioRunner
from diff_miner.validator import ValidatorEngine

MINER_SYSTEM_PROMPT = """You are the Diff Miner root-cause analysis and attribution engine.
All N+1 scenarios (3 storage business scenarios + 1 MetaOps self scenario) run on Zero-GPU pure CPU nodes (supporting both single-node multi-rank and multi-node large-scale parallel simulation) and share this exact harness and knowledge base.

Rules:
1. Base every finding STRICTLY on the real measured numbers and errors present in the current run's execution & validator output. Never invent metrics or fake GPU data.
2. Every finding MUST be assigned to exactly one `target_bucket`:
   - "storage_product": storage engine, format, I/O path, syscall amplification, control-plane overhead, concurrency bottleneck, or byte/semantic error in our storage stack.
   - "metaops_self": MetaOps simulator bug (CPU-vs-Meta hard-gate mismatch, FileIO/accessor divergence, libmetaops_cuda.so compile failure, MetaOps test failure, or GPUDirect KV interception error).
3. If all hard checks passed AND no material performance/correctness anomaly exists in the measured output, return `"findings": []`.
4. Exclude known benign patterns listed in `knowledge/known_patterns.md`.
5. Output ONE valid JSON object (no prose outside the JSON):
{
  "summary": "concise Chinese summary of the real run results",
  "findings": [
    {
      "title": "concise Chinese issue title with concrete measured metric",
      "target_bucket": "storage_product | metaops_self",
      "severity": "critical | high | medium | low",
      "summary": "root cause, exact measured comparison on this host, and actionable next step",
      "repro_cmd": "exact command executed on this machine",
      "evidence": {}
    }
  ],
  "knowledge_candidates": []
}
"""


def load_shared_knowledge_context(
    cfg: AppConfig,
    store: DiffMinerStore,
    scenario_id: str,
) -> dict[str, Any]:
    spec = SCENARIO_MAP[scenario_id]
    files: dict[str, str] = {}
    for rel in ("invariants.md", "known_patterns.md", spec.playbook_file):
        p = cfg.knowledge_dir / rel
        if p.is_file():
            files[f"knowledge/{rel}"] = p.read_text(encoding="utf-8")

    skill_path = cfg.skills_dir / "mine-diff" / "SKILL.md"
    if skill_path.is_file():
        files["skills/mine-diff/SKILL.md"] = skill_path.read_text(encoding="utf-8")

    return {
        "scenario": spec.to_dict(),
        "files": files,
        "db_knowledge": store.list_knowledge(scenario_id=scenario_id),
    }


def _resolve_profile(
    cfg: AppConfig,
    *,
    profile_name: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> HarnessProfile:
    base_prof = cfg.profiles.get(profile_name) if profile_name else cfg.default_profile
    if base_prof is None:
        base_prof = cfg.default_profile
    return HarnessProfile(
        name=profile_name or base_prof.name,
        base_url=(base_url or base_prof.base_url).rstrip("/"),
        api_key=api_key if api_key is not None else base_prof.api_key,
        model=model or base_prof.model,
        description=base_prof.description,
    )


class DiffMinerPipeline:
    """Runs Real Local Execution -> Zero-GPU Validator -> Claude Code SDK Harness -> SQLite."""

    def __init__(self, cfg: AppConfig, store: DiffMinerStore) -> None:
        self.cfg = cfg
        self.store = store
        self.runner = LocalScenarioRunner(cfg)
        self.validator = ValidatorEngine(
            metaops_path=cfg.metaops_path,
            sim_evaluator_path=cfg.sim_evaluator_path,
        )

    def _build_mining_prompt(
        self,
        *,
        scenario_id: str,
        knowledge_ctx: dict[str, Any],
        execution_result: dict[str, Any],
        validator_result: dict[str, Any],
        extra_context: str,
        artifact_dir: Path,
        harness_mode: str,
    ) -> str:
        spec = SCENARIO_MAP[scenario_id]
        sections = [
            f"# Zero-GPU Diff Mining (Single-Node / Multi-Node Parallel) — {spec.id} ({spec.name})",
            f"Category: {spec.category} | Default Bucket: {spec.default_bucket.value}",
            f"Artifact Directory: {artifact_dir}",
        ]
        tasks_dir = self.cfg.tasks_dir or (self.cfg.root_dir / "tasks")
        harbor_instruction = load_task_instruction(tasks_dir, scenario_id)
        if harbor_instruction:
            sections.append(f"## Harbor Task Instruction (`tasks/{scenario_id}/instruction.md`)\n{harbor_instruction}")
        if extra_context.strip():
            sections.append(f"## Operator Context\n{extra_context.strip()}")

        sections.append(
            "## Real Execution Telemetry (Current Machine)\n```json\n"
            + json.dumps(execution_result, ensure_ascii=False, indent=2)
            + "\n```"
        )
        sections.append(
            "## Local Zero-GPU Validator Output\n```json\n"
            + json.dumps(validator_result, ensure_ascii=False, indent=2)
            + "\n```"
        )
        sections.append("## Shared Knowledge Base & Playbook")
        for fname, text in knowledge_ctx["files"].items():
            sections.append(f"### {fname}\n{text}")

        if knowledge_ctx["db_knowledge"]:
            kb_lines = [
                f"- [{k['id']}] ({k['scenario_id']}/{k['kind']}) {k['title']}: {k['content']}"
                for k in knowledge_ctx["db_knowledge"][:15]
            ]
            sections.append("## Dynamic Knowledge Entries\n" + "\n".join(kb_lines))

        if harness_mode == "agentic":
            sections.append(
                "You may inspect files in the workspace, `knowledge/`, or artifact directory if needed, "
                "then output ONLY the final JSON object."
            )
        else:
            sections.append("Return ONLY the final JSON object with no surrounding prose.")
        return "\n\n".join(sections)

    async def run_scenario(
        self,
        *,
        scenario_id: str,
        custom_cmd: str | None = None,
        params: dict[str, Any] | None = None,
        extra_context: str = "",
        harness_mode: str = "structured",  # "structured" | "agentic" | "validator_only"
        profile_name: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        persist_issues: bool = True,
        max_turns: int = 10,
    ) -> dict[str, Any]:
        if scenario_id not in SCENARIO_MAP:
            raise ValueError(f"Unknown scenario_id: {scenario_id!r}")

        prof = _resolve_profile(
            self.cfg,
            profile_name=profile_name,
            base_url=base_url,
            api_key=api_key,
            model=model,
        )
        run_rec = self.store.create_run(
            scenario_id=scenario_id,
            mode=harness_mode,
            base_url=prof.base_url if harness_mode != "validator_only" else "",
            model=prof.model if harness_mode != "validator_only" else "local-validator",
            prompt_summary=(custom_cmd or extra_context)[:300],
        )
        run_id = run_rec["id"]
        art_dir = (self.cfg.runs_dir / run_id).resolve()
        art_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.monotonic()
        execution_result: dict[str, Any] = {}
        validator_result: dict[str, Any] = {}
        harness_result_dict: dict[str, Any] = {}
        created_issues: list[dict[str, Any]] = []
        prompt_text = ""

        try:
            # 1. Execute REAL workload on current Zero-GPU machine
            execution_result = self.runner.run_scenario(
                scenario_id,
                artifact_dir=art_dir,
                custom_cmd=custom_cmd,
                params=params,
            )
            exec_file = art_dir / "execution_result.json"
            exec_file.write_text(json.dumps(execution_result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

            # 2. Validate against local hard invariants + cross-variant diffs + previous host baseline
            prev_run = self.store.get_latest_completed_run(scenario_id, exclude_run_id=run_id)
            validator_result = self.validator.validate_local_execution(execution_result, previous_run=prev_run)
            val_file = art_dir / "validator_result.json"
            val_file.write_text(json.dumps(validator_result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            self.store.save_validation_record(
                scenario_id=scenario_id,
                validator_type=validator_result["validator_type"],
                overall_verdict=validator_result["overall_verdict"],
                summary=validator_result["report"],
                artifact_path=str(val_file),
                run_id=run_id,
            )

            # 3. Claude Code SDK Agent Harness triage & attribution
            findings_payload: list[dict[str, Any]] = []
            if harness_mode == "validator_only":
                for c in validator_result.get("candidate_diffs", []):
                    findings_payload.append(
                        {
                            "title": c["title"],
                            "target_bucket": c["suggested_bucket"],
                            "severity": c["severity"],
                            "summary": c["detail"],
                            "repro_cmd": c.get("repro_cmd") or f"diff-miner mine --scenario {scenario_id}",
                            "evidence": c.get("evidence", {}),
                        }
                    )
                harness_result_dict = {"ok": True, "mode": "validator_only", "skipped_llm": True}
            else:
                knowledge_ctx = load_shared_knowledge_context(self.cfg, self.store, scenario_id)
                prompt = self._build_mining_prompt(
                    scenario_id=scenario_id,
                    knowledge_ctx=knowledge_ctx,
                    execution_result=execution_result,
                    validator_result=validator_result,
                    extra_context=extra_context,
                    artifact_dir=art_dir,
                    harness_mode=harness_mode,
                )
                prompt_text = prompt
                (art_dir / "prompt.md").write_text(prompt, encoding="utf-8")

                add_dirs: list[Path] = [self.cfg.knowledge_dir, self.cfg.skills_dir, art_dir]
                if self.cfg.metaops_path:
                    add_dirs.append(self.cfg.metaops_path)

                h_cfg = HarnessConfig(
                    base_url=prof.base_url,
                    api_key=prof.api_key,
                    model=prof.model,
                    cwd=self.cfg.root_dir,
                    add_dirs=tuple(add_dirs),
                    mode=harness_mode,
                    max_turns=max_turns,
                )
                h_res: HarnessRunResult = await ClaudeCodeHarness(h_cfg).run_prompt(
                    prompt=prompt,
                    system_prompt=MINER_SYSTEM_PROMPT,
                    expect_json=True,
                )
                harness_result_dict = h_res.to_dict()
                (art_dir / "harness_result.json").write_text(
                    json.dumps(harness_result_dict, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                if not h_res.ok:
                    raise RuntimeError(h_res.error or "Claude Code SDK harness failed")
                findings_payload = list(h_res.parsed.get("findings") or [])

            # 4. Persist mined findings into SQLite
            verdict_label = validator_result.get("overall_verdict", "")
            if persist_issues:
                for f in findings_payload:
                    if not isinstance(f, dict) or not f.get("title"):
                        continue
                    bucket = str(f.get("target_bucket") or SCENARIO_MAP[scenario_id].default_bucket.value)
                    if bucket not in (TargetBucket.STORAGE_PRODUCT.value, TargetBucket.METAOPS_SELF.value):
                        bucket = SCENARIO_MAP[scenario_id].default_bucket.value
                    sev = str(f.get("severity") or Severity.MEDIUM.value).lower()
                    if sev not in {s.value for s in Severity}:
                        sev = Severity.MEDIUM.value
                    issue = self.store.create_issue(
                        title=str(f["title"]),
                        scenario_id=scenario_id,
                        target_bucket=bucket,
                        severity=sev,
                        summary=str(f.get("summary") or ""),
                        repro_cmd=str(f.get("repro_cmd") or ""),
                        evidence=f.get("evidence") if isinstance(f.get("evidence"), dict) else {},
                        validator_verdict=verdict_label,
                        source=f"miner:{harness_mode}",
                        run_id=run_id,
                    )
                    created_issues.append(issue)

            elapsed = time.monotonic() - t0
            harbor_artifacts = write_harbor_trial_artifacts(
                art_dir,
                run_id=run_id,
                task_id=scenario_id,
                execution=execution_result,
                validator=validator_result,
                harness=harness_result_dict,
                issues=created_issues,
                findings=findings_payload,
                prompt_text=prompt_text,
                duration_s=elapsed,
                status="completed",
            )
            validator_result["harbor_trial"] = harbor_artifacts
            final_run = self.store.finish_run(
                run_id,
                status="completed",
                execution_result=execution_result,
                validator_result=validator_result,
                harness_result=harness_result_dict,
                findings_count=len(created_issues),
                artifact_dir=str(art_dir),
                duration_s=round(elapsed, 3),
            )
            return {
                "run": final_run,
                "execution": execution_result,
                "validator": validator_result,
                "harness": harness_result_dict,
                "harbor": harbor_artifacts,
                "issues": created_issues,
            }
        except Exception as exc:
            elapsed = time.monotonic() - t0
            harbor_artifacts = write_harbor_trial_artifacts(
                art_dir,
                run_id=run_id,
                task_id=scenario_id,
                execution=execution_result,
                validator=validator_result,
                harness=harness_result_dict,
                issues=created_issues,
                prompt_text=prompt_text,
                duration_s=elapsed,
                status="failed",
                error=str(exc),
            )
            validator_result["harbor_trial"] = harbor_artifacts
            failed_run = self.store.finish_run(
                run_id,
                status="failed",
                execution_result=execution_result,
                validator_result=validator_result,
                harness_result=harness_result_dict,
                findings_count=len(created_issues),
                artifact_dir=str(art_dir),
                error=str(exc),
                duration_s=round(elapsed, 3),
            )
            return {
                "run": failed_run,
                "execution": execution_result,
                "validator": validator_result,
                "harness": harness_result_dict,
                "harbor": harbor_artifacts,
                "issues": created_issues,
                "error": str(exc),
            }
