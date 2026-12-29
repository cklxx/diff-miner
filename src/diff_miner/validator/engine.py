"""Zero-GPU Validator Engine (single-node & multi-node) bridging `metaops.verifier` and `exec_diff`.

No GPU required during mining:
  1. Validates real local execution outputs from `LocalScenarioRunner` across hard invariants,
     cross-variant diffs (e.g. gdcp vs native-dcp, disk vs tmpfs, cpu vs meta), and historical
     regressions against the previous completed run on the same topology.
  2. Uses `metaops.verifier.verify_hard_gate` directly for local `--device cpu` vs `--device meta`
     parity checking (zero GPU reference needed).
  3. Integrates `cklxx/exec_diff` for symmetric A/B white-box execution diffing on any local
     `a_i/b_i` trace directory or prepared `request.json`.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import asdict
from pathlib import Path
from types import ModuleType
from typing import Any


def _ensure_src_on_path(repo_path: Path | None) -> None:
    if repo_path is None:
        return
    src = repo_path / "src"
    target = str(src if src.is_dir() else repo_path)
    if target not in sys.path:
        sys.path.insert(0, target)


def _load_metaops_verifier_module(metaops_path: Path | None) -> ModuleType:
    """Import `metaops.verifier`, falling back to direct file loading if `metaops.__init__` needs torch."""
    try:
        import metaops.verifier as mv

        return mv
    except Exception:
        pass

    if metaops_path is not None:
        for cand in (
            metaops_path / "src" / "metaops" / "verifier.py",
            metaops_path / "metaops" / "verifier.py",
        ):
            if cand.is_file():
                mod_name = "_diff_miner_metaops_verifier"
                if mod_name in sys.modules:
                    return sys.modules[mod_name]
                spec = importlib.util.spec_from_file_location(mod_name, cand)
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules[mod_name] = mod
                    spec.loader.exec_module(mod)
                    return mod
    raise ImportError("metaops.verifier not available")


def _extract_prev_variant_map(previous_run: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not previous_run:
        return {}
    ex = previous_run.get("execution") or {}
    return {v["variant"]: v for v in ex.get("variants", []) if isinstance(v, dict) and v.get("variant")}


class ValidatorEngine:
    """Zero-GPU validator integrating `metaops.verifier` and symmetric A/B `exec_diff`."""

    def __init__(
        self,
        *,
        metaops_path: Path | None = None,
        exec_diff_path: Path | None = None,
    ) -> None:
        self.metaops_path = metaops_path
        self.exec_diff_path = exec_diff_path
        _ensure_src_on_path(metaops_path)
        _ensure_src_on_path(exec_diff_path)

    def probe_backends(self) -> dict[str, Any]:
        status: dict[str, Any] = {
            "metaops_verifier": False,
            "metaops_verifier_path": None,
            "exec_diff": False,
            "exec_diff_path": None,
            "rp_expr": False,
        }
        try:
            mv = _load_metaops_verifier_module(self.metaops_path)
            status["metaops_verifier"] = True
            status["metaops_verifier_path"] = getattr(mv, "__file__", None)
        except Exception as e:
            status["metaops_verifier_error"] = str(e)

        try:
            import exec_diff as ed

            status["exec_diff"] = True
            status["exec_diff_path"] = getattr(ed, "__file__", None)
        except Exception as e:
            status["exec_diff_error"] = str(e)

        try:
            import rp_expr  # noqa: F401

            status["rp_expr"] = True
        except Exception:
            status["rp_expr"] = False
        return status

    def _run_metaops_hard_gate_cpu_vs_meta(
        self,
        cpu_entry: dict[str, Any],
        meta_entry: dict[str, Any],
    ) -> tuple[dict[str, Any], str]:
        """Run `metaops.verifier.verify_hard_gate` using local CPU tensor run as reference vs Meta run."""
        try:
            mv = _load_metaops_verifier_module(self.metaops_path)
            StorageRunMetrics = mv.StorageRunMetrics
            ref = StorageRunMetrics(
                case_id="ckpt_sim_local_parity",
                mode="cpu_reference",
                backend="gdcp-megatron",
                exit_code=int(cpu_entry.get("exit_code", 0)),
                semantic_ok=bool(cpu_entry.get("byte_verified", False)),
                real_gpu_vram_delta_mib=0.0,
                ckpt_files=int(cpu_entry.get("disk_files", 0)),
                ckpt_bytes=int(cpu_entry.get("disk_bytes", 0)),
                save_s=float(cpu_entry.get("save_wall_s", 0.0)),
                stall_s=float(cpu_entry.get("save_wall_s", 0.0)),
                load_s=float(cpu_entry.get("load_wall_s", 0.0)),
                peak_rss_gib=float(cpu_entry.get("peak_rss_per_rank_mib", 0.0)) / 1024.0,
            )
            sim = StorageRunMetrics(
                case_id="ckpt_sim_local_parity",
                mode="zero_gpu",
                backend="gdcp-megatron",
                exit_code=int(meta_entry.get("exit_code", 0)),
                semantic_ok=bool(meta_entry.get("byte_verified", False)),
                real_gpu_vram_delta_mib=0.0,
                ckpt_files=int(meta_entry.get("disk_files", 0)),
                ckpt_bytes=int(meta_entry.get("disk_bytes", 0)),
                save_s=float(meta_entry.get("save_wall_s", 0.0)),
                stall_s=float(meta_entry.get("save_wall_s", 0.0)),
                load_s=float(meta_entry.get("load_wall_s", 0.0)),
                peak_rss_gib=float(meta_entry.get("peak_rss_per_rank_mib", 0.0)) / 1024.0,
            )
            verdict = mv.verify_hard_gate(ref, sim)
            return verdict.to_dict(), "metaops.verifier"
        except Exception:
            checks = [
                {
                    "name": "exit_zero",
                    "passed": cpu_entry.get("exit_code") == 0 and meta_entry.get("exit_code") == 0,
                    "detail": f"cpu_rc={cpu_entry.get('exit_code')}, meta_rc={meta_entry.get('exit_code')}",
                },
                {
                    "name": "semantic_roundtrip",
                    "passed": bool(cpu_entry.get("byte_verified")) and bool(meta_entry.get("byte_verified")),
                    "detail": f"cpu_ok={cpu_entry.get('byte_verified')}, meta_ok={meta_entry.get('byte_verified')}",
                },
                {
                    "name": "file_count_match",
                    "passed": int(cpu_entry.get("disk_files", 0)) > 0
                    and cpu_entry.get("disk_files") == meta_entry.get("disk_files"),
                    "detail": f"cpu_files={cpu_entry.get('disk_files')}, meta_files={meta_entry.get('disk_files')}",
                },
            ]
            cb = int(cpu_entry.get("disk_bytes", 0))
            mb = int(meta_entry.get("disk_bytes", 0))
            rel = abs(mb - cb) / float(cb) if cb > 0 else 1.0
            checks.append(
                {
                    "name": "byte_volume_match",
                    "passed": cb > 0 and rel <= 0.01,
                    "detail": f"cpu={cb}B, meta={mb}B, rel_err={rel * 100:.3f}%",
                }
            )
            failed = [c["name"] for c in checks if not c["passed"]]
            return (
                {
                    "case_id": "ckpt_sim_local_parity",
                    "verdict": "PASS" if not failed else "FAIL",
                    "passed": not failed,
                    "failed_invariants": failed,
                    "checks": checks,
                },
                "local_fallback",
            )

    def validate_local_execution(
        self,
        execution: dict[str, Any],
        *,
        previous_run: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate real Zero-GPU telemetry (single-node or multi-node) and extract concrete candidate diffs."""
        scenario_id = str(execution.get("scenario_id", ""))
        hard_checks: list[dict[str, Any]] = []
        candidates: list[dict[str, Any]] = []
        comparisons: list[dict[str, Any]] = []
        backend = "local_zero_gpu_verifier"

        prev_map = _extract_prev_variant_map(previous_run)

        # ---- Custom command (single-node or multi-node parallel fan-out) ----
        if execution.get("runner") in ("custom_cmd", "custom_cmd_multinode"):
            rc = int(execution.get("exit_code", -1))
            hard_checks.append({"name": "exit_zero", "passed": rc == 0, "detail": f"exit_code={rc}"})
            if rc != 0:
                candidates.append(
                    {
                        "kind": "command_failure",
                        "scenario_id": scenario_id,
                        "suggested_bucket": "metaops_self" if scenario_id == "metaops_self" else "storage_product",
                        "severity": "critical",
                        "title": f"实测命令执行失败 (exit_code={rc})",
                        "detail": execution.get("stderr_tail") or execution.get("stdout_tail", "")[-400:],
                        "repro_cmd": execution.get("command", ""),
                        "evidence": {
                            "exit_code": rc,
                            "duration_s": execution.get("duration_s"),
                            "cluster_scale": execution.get("cluster_scale"),
                        },
                    }
                )

        # ---- Scenario 1: Checkpoint Storage ----
        elif scenario_id == "ckpt_storage":
            variants = {v["variant"]: v for v in execution.get("variants", [])}
            for vname, v in variants.items():
                rc_ok = int(v.get("exit_code", -1)) == 0
                bv_ok = bool(v.get("byte_verified", False))
                hard_checks.append({"name": f"{vname}:exit_zero", "passed": rc_ok, "detail": f"rc={v.get('exit_code')}"})
                hard_checks.append(
                    {"name": f"{vname}:byte_verified", "passed": bv_ok, "detail": f"verified={bv_ok}"}
                )
                if not rc_ok:
                    candidates.append(
                        {
                            "kind": "engine_crash",
                            "scenario_id": scenario_id,
                            "suggested_bucket": "storage_product",
                            "severity": "critical",
                            "title": f"{vname} 落盘/加载执行失败 (rc={v.get('exit_code')})",
                            "detail": v.get("stderr_tail", "")[:400],
                            "repro_cmd": v.get("cmd", ""),
                            "evidence": v,
                        }
                    )
                    continue
                if not bv_ok:
                    candidates.append(
                        {
                            "kind": "byte_verify_failure",
                            "scenario_id": scenario_id,
                            "suggested_bucket": "storage_product",
                            "severity": "critical",
                            "title": f"{vname} Checkpoint 逐字节校验失败",
                            "detail": "load 阶段 byte_verified=False，存在静默数据不一致风险。",
                            "repro_cmd": v.get("cmd", ""),
                            "evidence": v,
                        }
                    )

                # Real small-write syscall amplification check
                mean_pw = v.get("mean_pwrite_kib")
                mean_pr = v.get("mean_pread_kib")
                pw_ops = int(v.get("pwrite_ops", 0) or 0)
                pr_ops = int(v.get("pread_ops", 0) or 0)
                if mean_pw is not None and mean_pw < 64.0 and pw_ops >= 1000:
                    candidates.append(
                        {
                            "kind": "small_write_amplification",
                            "scenario_id": scenario_id,
                            "suggested_bucket": "storage_product",
                            "severity": "high",
                            "title": f"{vname} 存在显著小包写放大：pwrite={pw_ops} 次，均包仅 {mean_pw} KiB",
                            "detail": (
                                f"save 阶段发起 {pw_ops} 次 pwrite（平均 {mean_pw} KiB/次），"
                                f"而 load 阶段仅 {pr_ops} 次 pread（平均 {mean_pr} KiB/次），写入系统调用放大显著。"
                            ),
                            "repro_cmd": v.get("cmd", ""),
                            "evidence": {
                                "pwrite_ops": pw_ops,
                                "mean_pwrite_kib": mean_pw,
                                "pread_ops": pr_ops,
                                "mean_pread_kib": mean_pr,
                                "disk_bytes": v.get("disk_bytes"),
                            },
                        }
                    )

                # Real control-plane / commit overhead share check
                ov_pct = v.get("non_payload_overhead_pct")
                if ov_pct is not None and ov_pct >= 75.0:
                    stages = v.get("save_stages_s") or {}
                    candidates.append(
                        {
                            "kind": "control_plane_overhead",
                            "scenario_id": scenario_id,
                            "suggested_bucket": "storage_product",
                            "severity": "medium",
                            "title": f"{vname} 非载荷控制面耗时占比达 {ov_pct}% (总耗时 {v.get('save_wall_s')}s)",
                            "detail": (
                                f"纯写盘 payload_io_s={stages.get('payload_io_s')}s，"
                                f"而 commit_s={stages.get('commit_s')}s、accessor_s={stages.get('accessor_s')}s、"
                                f"cpu_plan_s={stages.get('cpu_plan_s')}s 占绝对主导。"
                            ),
                            "repro_cmd": v.get("cmd", ""),
                            "evidence": {
                                "save_wall_s": v.get("save_wall_s"),
                                "non_payload_overhead_pct": ov_pct,
                                "save_stages_s": stages,
                            },
                        }
                    )

                # Historical regression vs previous completed run with the same topology
                prev_exec = (previous_run or {}).get("execution") or {}
                same_topo = (not execution.get("topology")) or (prev_exec.get("topology") == execution.get("topology"))
                prev = prev_map.get(vname) if same_topo else None
                if prev and float(prev.get("save_wall_s", 0)) > 0.2:
                    ratio = float(v.get("save_wall_s", 0)) / float(prev["save_wall_s"])
                    if ratio >= 1.30:
                        candidates.append(
                            {
                                "kind": "historical_regression",
                                "scenario_id": scenario_id,
                                "suggested_bucket": "storage_product",
                                "severity": "high",
                                "title": f"{vname} 相对上次同拓扑基线回退 {ratio:.2f}x ({prev['save_wall_s']}s -> {v['save_wall_s']}s)",
                                "detail": f"Zero-GPU 回归检测：上次同拓扑完成运行 {previous_run['id']} 为 {prev['save_wall_s']}s。",
                                "repro_cmd": v.get("cmd", ""),
                                "evidence": {"prev_run_id": previous_run["id"], "prev": prev["save_wall_s"], "curr": v["save_wall_s"]},
                            }
                        )

            # Cross-variant comparisons on same machine (gdcp vs native-dcp, hf vs dcp)
            nat = variants.get("native_dcp")
            for k in ("gdcp_megatron_dcp", "gdcp_megatron_hf"):
                cur = variants.get(k)
                if cur and nat and cur.get("exit_code") == 0 and nat.get("exit_code") == 0:
                    ratio_save = float(cur["save_wall_s"]) / max(float(nat["save_wall_s"]), 1e-6)
                    ratio_load = float(cur["load_wall_s"]) / max(float(nat["load_wall_s"]), 1e-6)
                    comparisons.append(
                        {
                            "pair": f"{k} vs native_dcp",
                            "save_a_s": cur["save_wall_s"],
                            "save_b_s": nat["save_wall_s"],
                            "save_ratio": round(ratio_save, 3),
                            "load_a_s": cur["load_wall_s"],
                            "load_b_s": nat["load_wall_s"],
                            "load_ratio": round(ratio_load, 3),
                        }
                    )
                    if ratio_save >= 1.35:
                        candidates.append(
                            {
                                "kind": "cross_engine_lag",
                                "scenario_id": scenario_id,
                                "suggested_bucket": "storage_product",
                                "severity": "high" if ratio_save >= 1.8 else "medium",
                                "title": f"{k} 保存耗时相对 native_dcp 慢 {ratio_save:.2f}x ({cur['save_wall_s']}s vs {nat['save_wall_s']}s)",
                                "detail": (
                                    f"Zero-GPU 实测（{execution.get('topology', 'default')}）：{k} save={cur['save_wall_s']}s ({cur['save_gb_s']} GB/s) "
                                    f"vs native_dcp save={nat['save_wall_s']}s ({nat['save_gb_s']} GB/s)。"
                                ),
                                "repro_cmd": cur.get("cmd", ""),
                                "evidence": comparisons[-1],
                            }
                        )

        # ---- Scenario 2: KV Cache Storage ----
        elif scenario_id == "kv_cache_storage":
            rc_ok = int(execution.get("exit_code", -1)) == 0
            hard_checks.append({"name": "probe_exit_zero", "passed": rc_ok, "detail": f"rc={execution.get('exit_code')}"})
            for err in execution.get("errors", []):
                hard_checks.append({"name": "runtime_error", "passed": False, "detail": err})
                candidates.append(
                    {
                        "kind": "kv_probe_error",
                        "scenario_id": scenario_id,
                        "suggested_bucket": "metaops_self" if "gpudirect_kv" in err else "storage_product",
                        "severity": "high",
                        "title": f"KV Cache 实测运行异常: {err[:90]}",
                        "detail": err,
                        "repro_cmd": execution.get("cmd", ""),
                        "evidence": {"error": err},
                    }
                )

            vmap = {v["variant"]: v for v in execution.get("variants", [])}
            for vname, v in vmap.items():
                bv = bool(v.get("byte_verified", False))
                hard_checks.append({"name": f"{vname}:byte_verified", "passed": bv, "detail": f"verified={bv}"})
                if not bv:
                    candidates.append(
                        {
                            "kind": "kv_byte_mismatch",
                            "scenario_id": scenario_id,
                            "suggested_bucket": "storage_product",
                            "severity": "critical",
                            "title": f"{vname} KV 页逐字节校验失败",
                            "detail": "多版本切换或溢写回读出现字节错配。",
                            "repro_cmd": execution.get("cmd", ""),
                            "evidence": v,
                        }
                    )

            d_kv = vmap.get("posix_disk")
            t_kv = vmap.get("posix_tmpfs")
            m_kv = vmap.get("memory_baseline")
            if d_kv and t_kv and float(t_kv.get("wall_s", 0)) > 0:
                ratio = float(d_kv["wall_s"]) / float(t_kv["wall_s"])
                p99_ratio = float(d_kv.get("p99_turn_ms", 0)) / max(float(t_kv.get("p99_turn_ms", 0)), 1e-6)
                comparisons.append(
                    {
                        "pair": "posix_disk vs posix_tmpfs",
                        "wall_disk_s": d_kv["wall_s"],
                        "wall_tmpfs_s": t_kv["wall_s"],
                        "wall_ratio": round(ratio, 3),
                        "p99_disk_ms": d_kv["p99_turn_ms"],
                        "p99_tmpfs_ms": t_kv["p99_turn_ms"],
                        "p99_ratio": round(p99_ratio, 3),
                    }
                )
                if ratio >= 1.50 or p99_ratio >= 2.0:
                    candidates.append(
                        {
                            "kind": "kv_disk_tail_regression",
                            "scenario_id": scenario_id,
                            "suggested_bucket": "storage_product",
                            "severity": "medium" if ratio < 2.5 else "high",
                            "title": f"POSIX 盘 KV 缓存相对 tmpfs 慢 {ratio:.2f}x（P99 {d_kv['p99_turn_ms']}ms vs {t_kv['p99_turn_ms']}ms）",
                            "detail": (
                                f"Zero-GPU 实测 {d_kv['turns']} 轮对话：posix_disk={d_kv['wall_s']}s vs "
                                f"posix_tmpfs={t_kv['wall_s']}s"
                                + (f" vs memory={m_kv['wall_s']}s。" if m_kv else "。")
                            ),
                            "repro_cmd": execution.get("cmd", ""),
                            "evidence": comparisons[-1],
                        }
                    )

            gds = {x["variant"]: x for x in execution.get("mflashkv_vs_cufile", [])}
            mf_d = gds.get("mflashkv_4k_disk")
            mf_t = gds.get("mflashkv_4k_tmpfs")
            if mf_d and mf_t and float(mf_t.get("total_s", 0)) > 0:
                r_mf = float(mf_d["total_s"]) / float(mf_t["total_s"])
                comparisons.append(
                    {
                        "pair": "mflashkv_4k_disk vs mflashkv_4k_tmpfs",
                        "disk_s": mf_d["total_s"],
                        "tmpfs_s": mf_t["total_s"],
                        "ratio": round(r_mf, 3),
                    }
                )
                if r_mf >= 1.80:
                    candidates.append(
                        {
                            "kind": "mflashkv_4k_disk_lag",
                            "scenario_id": scenario_id,
                            "suggested_bucket": "storage_product",
                            "severity": "medium",
                            "title": f"MFlashKV 4 KiB 稀疏异步块盘读写较 tmpfs 慢 {r_mf:.2f}x",
                            "detail": f"256 块 4 KiB 读写+块头校验：disk={mf_d['total_s']}s vs tmpfs={mf_t['total_s']}s。",
                            "repro_cmd": execution.get("cmd", ""),
                            "evidence": {"disk": mf_d, "tmpfs": mf_t},
                        }
                    )

        # ---- Scenario 3: DataLoader Storage ----
        elif scenario_id == "dataloader_storage":
            rc_ok = int(execution.get("exit_code", -1)) == 0
            hard_checks.append({"name": "probe_exit_zero", "passed": rc_ok, "detail": f"rc={execution.get('exit_code')}"})
            vmap = {v["variant"]: v for v in execution.get("variants", [])}
            for vname, v in vmap.items():
                err_ok = int(v.get("errors", 0)) == 0
                hard_checks.append({"name": f"{vname}:zero_parse_errors", "passed": err_ok, "detail": f"errors={v.get('errors')}"})
                if not err_ok:
                    candidates.append(
                        {
                            "kind": "dataloader_read_error",
                            "scenario_id": scenario_id,
                            "suggested_bucket": "storage_product",
                            "severity": "high",
                            "title": f"{vname} 轨迹随机读出现 {v.get('errors')} 次错误",
                            "detail": f"数据源 {execution.get('trace_source')} 随机索引读取失败。",
                            "repro_cmd": execution.get("cmd", ""),
                            "evidence": v,
                        }
                    )

            d1, d8 = vmap.get("disk_w1"), vmap.get("disk_w8")
            t8 = vmap.get("tmpfs_w8")
            if d1 and d8 and float(d8.get("wall_s", 0)) > 0:
                speedup = float(d1["wall_s"]) / float(d8["wall_s"])
                comparisons.append(
                    {
                        "pair": "disk_w8 vs disk_w1 (concurrency scaling)",
                        "w1_wall_s": d1["wall_s"],
                        "w8_wall_s": d8["wall_s"],
                        "speedup_x": round(speedup, 3),
                        "w8_p99_ms": d8["p99_ms"],
                        "w1_p99_ms": d1["p99_ms"],
                    }
                )
                if speedup < 1.15:
                    candidates.append(
                        {
                            "kind": "dataloader_scaling_bottleneck",
                            "scenario_id": scenario_id,
                            "suggested_bucket": "storage_product",
                            "severity": "medium",
                            "title": f"DataLoader 8 线程随机读扩展受限：相对单线程仅 {speedup:.2f}x（P99 {d8['p99_ms']}ms）",
                            "detail": (
                                f"在真实轨迹 {execution.get('trace_source')} 上，disk_w1={d1['wall_s']}s vs "
                                f"disk_w8={d8['wall_s']}s，多线程并发存在锁竞争或盘队列/解析瓶颈。"
                            ),
                            "repro_cmd": execution.get("cmd", ""),
                            "evidence": {"disk_w1": d1, "disk_w8": d8, "tmpfs_w8": t8},
                        }
                    )
            if d8 and t8 and float(t8.get("wall_s", 0)) > 0:
                dt_ratio = float(d8["wall_s"]) / float(t8["wall_s"])
                comparisons.append(
                    {
                        "pair": "disk_w8 vs tmpfs_w8",
                        "disk_s": d8["wall_s"],
                        "tmpfs_s": t8["wall_s"],
                        "ratio": round(dt_ratio, 3),
                    }
                )
                if dt_ratio >= 1.40:
                    candidates.append(
                        {
                            "kind": "dataloader_disk_gap",
                            "scenario_id": scenario_id,
                            "suggested_bucket": "storage_product",
                            "severity": "medium",
                            "title": f"DataLoader 8 线程盘随机读较 tmpfs 慢 {dt_ratio:.2f}x",
                            "detail": f"disk_w8={d8['wall_s']}s ({d8['throughput_mib_s']} MiB/s) vs tmpfs_w8={t8['wall_s']}s。",
                            "repro_cmd": execution.get("cmd", ""),
                            "evidence": comparisons[-1],
                        }
                    )

        # ---- Scenario +1: MetaOps Self (Zero-GPU Single & Multi-Node) ----
        elif scenario_id == "metaops_self":
            parity = execution.get("cpu_vs_meta_parity") or {}
            cpu_e = parity.get("cpu")
            meta_e = parity.get("meta")
            if cpu_e and meta_e:
                gate, backend = self._run_metaops_hard_gate_cpu_vs_meta(cpu_e, meta_e)
                for chk in gate.get("checks", []):
                    hard_checks.append(
                        {"name": f"cpu_vs_meta:{chk['name']}", "passed": chk["passed"], "detail": chk["detail"]}
                    )
                if not gate.get("passed", False):
                    candidates.append(
                        {
                            "kind": "metaops_cpu_parity_fail",
                            "scenario_id": scenario_id,
                            "suggested_bucket": "metaops_self",
                            "severity": "critical",
                            "title": f"MetaOps 与本机 CPU 真张量硬门禁失配: {', '.join(gate.get('failed_invariants', []))}",
                            "detail": "; ".join(f"{c['name']}({c['detail']})" for c in gate.get("checks", []) if not c["passed"]),
                            "repro_cmd": meta_e.get("cmd", ""),
                            "evidence": gate,
                        }
                    )

                # FileIO & Strided/Range parity between --device cpu and --device meta
                c_pw = int((cpu_e.get("file_io_save") or {}).get("pwrite_ops", 0))
                m_pw = int((meta_e.get("file_io_save") or {}).get("pwrite_ops", 0))
                c_str, m_str = int(cpu_e.get("strided_calls", 0)), int(meta_e.get("strided_calls", 0))
                c_rng, m_rng = int(cpu_e.get("range_calls", 0)), int(meta_e.get("range_calls", 0))
                comparisons.append(
                    {
                        "pair": "ckpt_sim cpu vs meta (same machine)",
                        "cpu_files": cpu_e.get("disk_files"),
                        "meta_files": meta_e.get("disk_files"),
                        "cpu_bytes": cpu_e.get("disk_bytes"),
                        "meta_bytes": meta_e.get("disk_bytes"),
                        "cpu_pwrite_ops": c_pw,
                        "meta_pwrite_ops": m_pw,
                        "cpu_strided_range": f"{c_str}/{c_rng}",
                        "meta_strided_range": f"{m_str}/{m_rng}",
                        "cpu_rss_mib": cpu_e.get("peak_rss_per_rank_mib"),
                        "meta_rss_mib": meta_e.get("peak_rss_per_rank_mib"),
                    }
                )
                if (c_pw != m_pw or c_str != m_str or c_rng != m_rng) and max(c_pw, m_pw) > 0:
                    candidates.append(
                        {
                            "kind": "metaops_fileio_divergence",
                            "scenario_id": scenario_id,
                            "suggested_bucket": "metaops_self",
                            "severity": "high",
                            "title": f"MetaOps 与 CPU 模式的底层 FileIO/访问器路径不一致 (pwrite {m_pw} vs {c_pw})",
                            "detail": (
                                f"同机同参数下：CPU pwrite={c_pw}, strided/range={c_str}/{c_rng}；"
                                f"Meta pwrite={m_pw}, strided/range={m_str}/{m_rng}。"
                            ),
                            "repro_cmd": meta_e.get("cmd", ""),
                            "evidence": comparisons[-1],
                        }
                    )

            shim = execution.get("cuda_shim_build") or {}
            if shim:
                shim_ok = bool(shim.get("compiled", False))
                hard_checks.append(
                    {
                        "name": "libmetaops_cuda_compile",
                        "passed": shim_ok,
                        "detail": f"so_bytes={shim.get('so_bytes', 0)} {shim.get('error', '')}".strip(),
                    }
                )
                if not shim_ok:
                    candidates.append(
                        {
                            "kind": "cuda_shim_compile_fail",
                            "scenario_id": scenario_id,
                            "suggested_bucket": "metaops_self",
                            "severity": "critical",
                            "title": "libmetaops_cuda.so 在本机编译失败",
                            "detail": str(shim.get("error") or shim.get("stderr_tail", ""))[:400],
                            "repro_cmd": "metaops build-cuda-shim",
                            "evidence": shim,
                        }
                    )

            pt = execution.get("metaops_pytest") or {}
            if pt:
                pt_ok = int(pt.get("exit_code", 1)) == 0
                hard_checks.append(
                    {
                        "name": "metaops_pytest",
                        "passed": pt_ok,
                        "detail": pt.get("summary_line") or f"exit_code={pt.get('exit_code')}",
                    }
                )
                if not pt_ok:
                    candidates.append(
                        {
                            "kind": "metaops_test_failure",
                            "scenario_id": scenario_id,
                            "suggested_bucket": "metaops_self",
                            "severity": "critical",
                            "title": f"MetaOps 单元测试失败: {pt.get('summary_line', 'pytest failed')}",
                            "detail": pt.get("stdout_tail", "")[-600:],
                            "repro_cmd": f"PYTHONPATH=src pytest -q {self.metaops_path}/tests",
                            "evidence": pt,
                        }
                    )

        all_hard_passed = all(c["passed"] for c in hard_checks) if hard_checks else True
        if not all_hard_passed:
            verdict = "FAIL"
        elif candidates:
            verdict = "WARN"
        else:
            verdict = "PASS"

        return {
            "validator_type": "local_zero_gpu",
            "backend": backend,
            "scenario_id": scenario_id,
            "overall_verdict": verdict,
            "all_hard_checks_passed": all_hard_passed,
            "report": {
                "overall_verdict": verdict,
                "hard_checks": hard_checks,
                "comparisons": comparisons,
                "candidate_count": len(candidates),
            },
            "candidate_diffs": candidates,
        }

    def run_exec_diff(
        self,
        target_path: str | Path,
        *,
        scenario_id: str,
        thread_matcher: str | None = None,
        execution_matcher: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        """Run symmetric A/B white-box `cklxx/exec_diff` on any `a_i/b_i` trace dir or request JSON."""
        p = Path(target_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"exec_diff input path not found: {p}")
        try:
            from exec_diff.cli import run_from_dir, run_from_json
            from exec_diff.reporting import format_report_markdown
        except ImportError as exc:
            raise RuntimeError("exec_diff is not installed; install cklxx/exec_diff") from exc

        if p.is_dir():
            outcome = run_from_dir(
                p,
                thread_matcher=thread_matcher,  # type: ignore[arg-type]
                execution_matcher=execution_matcher,  # type: ignore[arg-type]
            )
        else:
            outcome = run_from_json(
                p,
                thread_matcher_override=thread_matcher,  # type: ignore[arg-type]
                execution_matcher_override=execution_matcher,  # type: ignore[arg-type]
            )

        outcome_dict = outcome.to_dict() if hasattr(outcome, "to_dict") else asdict(outcome)
        is_ok = bool(getattr(outcome, "is_ok", outcome_dict.get("tag") == "Ok"))
        report_md = format_report_markdown(outcome, title=title or f"ExecDiff — {scenario_id}")
        candidates: list[dict[str, Any]] = []
        hard_checks: list[dict[str, Any]] = [
            {"name": "exec_diff:evaluation_ok", "passed": is_ok, "detail": outcome_dict.get("tag", "")}
        ]
        summary_scores: dict[str, Any] = {}
        verdict = "PASS"

        if not is_ok:
            verdict = "FAIL"
            candidates.append(
                {
                    "kind": "exec_diff_error",
                    "scenario_id": scenario_id,
                    "suggested_bucket": "metaops_self" if scenario_id == "metaops_self" else "storage_product",
                    "severity": "high",
                    "title": "exec_diff 对称 A/B 白盒评估失败",
                    "detail": str(outcome_dict.get("error") or outcome_dict)[:400],
                    "repro_cmd": f"exec-diff {'from-dir ' if p.is_dir() else ''}{p} --format markdown",
                    "evidence": outcome_dict,
                }
            )
        else:
            rep = outcome_dict.get("ok") or outcome_dict.get("report") or {}
            totals = rep.get("total_scores") or {}
            a_tot = float(totals.get("a_total_score", 0.0))
            b_tot = float(totals.get("b_total_score", 0.0))
            ab_tot = float(totals.get("ab_total_score", 0.0))
            per_metric: dict[str, dict[str, float]] = {}
            metrics_obj = rep.get("metrics") or {}
            if isinstance(metrics_obj, dict):
                for mid, mr in metrics_obj.items():
                    if isinstance(mr, dict):
                        per_metric[str(mid)] = {
                            "a": round(float((mr.get("a_value") or {}).get("value", 0.0)), 6),
                            "b": round(float((mr.get("b_value") or {}).get("value", 0.0)), 6),
                            "ab": round(float((mr.get("ab_value") or {}).get("value", 0.0)), 6),
                        }
            intra_max = max(a_tot, b_tot)
            summary_scores = {
                "a_total": round(a_tot, 6),
                "b_total": round(b_tot, 6),
                "ab_total": round(ab_tot, 6),
                "intra_max": round(intra_max, 6),
                "metrics": per_metric,
            }
            within_fluct = ab_tot <= intra_max + 1e-9
            hard_checks.append(
                {
                    "name": "exec_diff:ab_within_intra_fluctuation",
                    "passed": within_fluct,
                    "detail": f"ab={ab_tot:.6f} vs max(a={a_tot:.6f}, b={b_tot:.6f})",
                }
            )
            if not within_fluct:
                verdict = "WARN"
                candidates.append(
                    {
                        "kind": "exec_diff_cross_group_gap",
                        "scenario_id": scenario_id,
                        "suggested_bucket": "metaops_self" if scenario_id == "metaops_self" else "storage_product",
                        "severity": "high" if (ab_tot - intra_max) >= 0.05 else "medium",
                        "title": (
                            f"ExecDiff A/B 跨组综合差 {ab_tot:.5f} 超出组内波动 "
                            f"(A={a_tot:.5f}, B={b_tot:.5f})"
                        ),
                        "detail": (
                            f"对称白盒评估检出 A/B 跨组过程差异超出两侧组内波动："
                            f"ab_total={ab_tot:.6f}, a_total={a_tot:.6f}, b_total={b_tot:.6f}。"
                        ),
                        "repro_cmd": f"exec-diff {'from-dir ' if p.is_dir() else ''}{p} --format markdown",
                        "evidence": summary_scores,
                    }
                )

        return {
            "validator_type": "exec_diff",
            "backend": "exec_diff",
            "scenario_id": scenario_id,
            "input_path": str(p),
            "overall_verdict": verdict,
            "all_hard_checks_passed": verdict != "FAIL",
            "summary_scores": summary_scores,
            "report_markdown": report_md,
            "report": {
                "overall_verdict": verdict,
                "hard_checks": hard_checks,
                "summary_scores": summary_scores,
                "raw": outcome_dict,
            },
            "candidate_diffs": candidates,
        }
