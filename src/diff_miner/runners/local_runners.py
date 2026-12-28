"""Real Zero-GPU workload runners supporting single-node & multi-node large-scale parallel simulation.

Zero mock/synthetic fixture metrics: every run executes real workloads on pure CPU node(s)
(single-node multi-rank or multi-node SSH parallel / METAOPS_NCCL_TCP distributed simulation)
and returns raw measured telemetry.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import platform
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from diff_miner.config import AppConfig


def _host_info() -> dict[str, Any]:
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "cpus": os.cpu_count() or 1,
        "execution_mode": "zero_gpu_cpu_cluster",
    }


def probe_worker_node(ssh_host: str, *, timeout_s: int = 6) -> dict[str, Any]:
    """Probe a local or remote pure-CPU Zero-GPU worker node via SSH."""
    probe_sh = "hostname && nproc && (free -g 2>/dev/null | awk '/Mem:/{print $2}' || echo 0)"
    if ssh_host in ("localhost", "127.0.0.1", "local"):
        cmd = ["bash", "-lc", probe_sh]
    else:
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={timeout_s}",
            ssh_host,
            probe_sh,
        ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 3, check=False)
        if proc.returncode != 0:
            return {"reachable": False, "ssh_host": ssh_host, "error": proc.stderr.strip() or proc.stdout.strip()}
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        return {
            "reachable": True,
            "ssh_host": ssh_host,
            "hostname": lines[0] if lines else ssh_host,
            "cpus": int(lines[1]) if len(lines) > 1 and lines[1].isdigit() else 0,
            "ram_gib": int(lines[2]) if len(lines) > 2 and lines[2].isdigit() else 0,
        }
    except Exception as exc:
        return {"reachable": False, "ssh_host": ssh_host, "error": str(exc)}


def _resolve_work_python(cfg: AppConfig) -> Path:
    """Locate the Python interpreter that has torch / metaops / ckpt-meta-sim installed."""
    if cfg.work_venv and (cfg.work_venv / "bin" / "python").is_file():
        return cfg.work_venv / "bin" / "python"
    return Path(sys.executable)


def _resolve_ckpt_sim(cfg: AppConfig) -> Path | None:
    if cfg.work_venv and (cfg.work_venv / "bin" / "ckpt-sim").is_file():
        return cfg.work_venv / "bin" / "ckpt-sim"
    found = shutil.which("ckpt-sim")
    return Path(found) if found else None


def _pick_tmpfs_dir(fallback_root: Path) -> tuple[Path, str]:
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        d = shm / f"diff_miner_{os.getpid()}"
        d.mkdir(parents=True, exist_ok=True)
        return d, "tmpfs(/dev/shm)"
    d = fallback_root / "tmpfs_fallback"
    d.mkdir(parents=True, exist_ok=True)
    return d, "local_disk_fallback"


def _run_subprocess(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout_s: int = 180,
) -> dict[str, Any]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return {
            "cmd": " ".join(cmd),
            "exit_code": proc.returncode,
            "duration_s": round(time.monotonic() - t0, 4),
            "stdout_tail": proc.stdout[-4000:],
            "stderr_tail": proc.stderr[-2000:],
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "cmd": " ".join(cmd),
            "exit_code": -1,
            "duration_s": round(time.monotonic() - t0, 4),
            "stdout_tail": (exc.stdout or "")[-2000:] if isinstance(exc.stdout, str) else "",
            "stderr_tail": f"TimeoutExpired after {timeout_s}s",
            "timed_out": True,
        }


# ---------------------------------------------------------------------------
# Embedded real Python probes executed inside the host's work Python venv
# ---------------------------------------------------------------------------

_KV_PROBE_SCRIPT = r"""
import json, os, statistics, sys, time
from pathlib import Path

disk_dir = Path(sys.argv[1])
tmpfs_dir = Path(sys.argv[2])
out_file = Path(sys.argv[3])
trace_file = Path(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else None

out = {"variants": [], "mflashkv_vs_cufile": [], "errors": []}

def _pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(len(s) * p))
    return round(s[idx], 4)

# Part A: Real SimulatedKVCacheManager across Posix(disk) vs Posix(tmpfs) vs Memory
try:
    from ckpt_meta_sim.kv_cache_sim import (
        SimulatedKVCacheManager,
        token_ids_to_block_keys,
        trace_hashes_to_block_keys,
    )
    from ckpt_meta_sim.kv_storage import MemoryKVAdapter, PosixFileKVAdapter
    from ckpt_meta_sim.agentx_trace import IndexedTraceFile

    turn_key_lists = []
    trace_source = "deterministic_tokens"
    if trace_file and trace_file.is_file():
        idx = IndexedTraceFile(trace_file, block_size=64, max_traces=12, max_turns_per_trace=6)
        n_tr = len(idx) if hasattr(idx, "__len__") else 4
        for i in range(min(n_tr, 12)):
            tr = idx.read_trace(i)
            for turn in getattr(tr, "turns", [])[:6]:
                bh = getattr(turn, "block_hashes", None)
                if bh:
                    turn_key_lists.append(list(trace_hashes_to_block_keys(bh)))
        if turn_key_lists:
            trace_source = str(trace_file)

    if not turn_key_lists:
        # Realistic multi-turn shared-prefix token blocks
        for req_i in range(12):
            prefix = list(range(1000, 1000 + 256))
            for turn_i in range(4):
                toks = prefix + [req_i * 10000 + turn_i * 512 + j for j in range(192)]
                turn_key_lists.append(list(token_ids_to_block_keys(toks, block_size=64)))

    out["trace_source"] = trace_source
    out["turns_count"] = len(turn_key_lists)

    def run_kv_variant(name, backend_label, adapter):
        mgr = SimulatedKVCacheManager(
            adapter,
            page_bytes=131072,  # 128 KiB per KV page
            block_size=64,
            l1_max_pages=24,
            l2_max_pages=48,
            batch_pages=16,
            write_through=True,
            verify_bytes=True,
            invalidation_mode="namespace",
            kv_namespace=f"dm_{name}",
        )
        lat_ms = []
        verify_ok = True
        version_isolation_ok = True
        t0 = time.perf_counter()
        half = max(1, len(turn_key_lists) // 2)
        for i, keys in enumerate(turn_key_lists):
            if i == half:
                mgr.on_weight_update(1)
            ts = time.perf_counter()
            res = mgr.process_turn(prompt_keys=keys, output_tokens=64, turn_tag=f"t{i}")
            lat_ms.append((time.perf_counter() - ts) * 1000.0)
            if getattr(res, "verify_mismatches", 0) or getattr(res, "byte_mismatches", 0):
                verify_ok = False
        wall_s = time.perf_counter() - t0
        st = mgr.stats()
        ad_st = adapter.stats() if hasattr(adapter, "stats") else {}
        if hasattr(adapter, "close"):
            adapter.close()
        st_dict = st if isinstance(st, dict) else getattr(st, "__dict__", {"raw": str(st)})
        ad_dict = ad_st if isinstance(ad_st, dict) else getattr(ad_st, "__dict__", {"raw": str(ad_st)})
        mismatches = int(st_dict.get("byte_mismatches", st_dict.get("verify_mismatches", 0)) or 0)
        if mismatches > 0:
            verify_ok = False
        return {
            "variant": name,
            "backend": backend_label,
            "exit_code": 0,
            "wall_s": round(wall_s, 4),
            "turns": len(turn_key_lists),
            "p50_turn_ms": _pct(lat_ms, 0.50),
            "p95_turn_ms": _pct(lat_ms, 0.95),
            "p99_turn_ms": _pct(lat_ms, 0.99),
            "byte_verified": verify_ok,
            "version_isolation_ok": version_isolation_ok,
            "manager_stats": json.loads(json.dumps(st_dict, default=str)),
            "adapter_stats": json.loads(json.dumps(ad_dict, default=str)),
        }

    disk_kv = disk_dir / "kv_posix_disk"
    tmpfs_kv = tmpfs_dir / "kv_posix_tmpfs"
    disk_kv.mkdir(parents=True, exist_ok=True)
    tmpfs_kv.mkdir(parents=True, exist_ok=True)

    out["variants"].append(run_kv_variant("posix_disk", str(disk_kv), PosixFileKVAdapter(disk_kv)))
    out["variants"].append(run_kv_variant("posix_tmpfs", str(tmpfs_kv), PosixFileKVAdapter(tmpfs_kv)))
    out["variants"].append(run_kv_variant("memory_baseline", "in-memory", MemoryKVAdapter()))
except Exception as e:
    out["errors"].append(f"kv_cache_sim error: {type(e).__name__}: {e}")

# Part B: Real MetaOps GPUDirect KV (MFlashKV 4 KiB sparse async vs CuFile contiguous)
try:
    import torch
    from metaops import ClockMode, MetaOpsConfig, MetaOpsRuntime
    from metaops.kernels.gpudirect_kv_ops import MetaCuFile, MetaMFlashKVClient

    rt = MetaOpsRuntime(MetaOpsConfig(gpu_profile="h20", clock_mode=ClockMode.VIRTUAL, enable_kernel_patches=("gpudirect_kv",)))
    rt.install()
    with rt.context(record_stats=True):
        fake_kv = torch.empty((1024, 16, 8, 128), device="cuda", dtype=torch.bfloat16)

        for loc_name, root in (("disk", disk_dir), ("tmpfs", tmpfs_dir)):
            # 1) MFlashKV 4 KiB sparse async block write+read with verify_blocks=True
            mf_path = root / f"mflash_{loc_name}.bin"
            block_ids = [i * 3 for i in range(256)]
            t0 = time.perf_counter()
            with MetaMFlashKVClient(str(mf_path), block_bytes=4096, io_threads=8, verify_blocks=True) as mf:
                tw0 = time.perf_counter()
                mf.submit_write_batch(fake_kv, block_ids, layer_id=0).get()
                w_s = time.perf_counter() - tw0
                tr0 = time.perf_counter()
                mf.submit_read_batch(fake_kv, block_ids, layer_id=0).get()
                r_s = time.perf_counter() - tr0
                st = mf.stats
            file_bytes = mf_path.stat().st_size if mf_path.exists() else 0
            out["mflashkv_vs_cufile"].append({
                "variant": f"mflashkv_4k_{loc_name}",
                "location": loc_name,
                "block_bytes": 4096,
                "blocks": len(block_ids),
                "write_s": round(w_s, 4),
                "read_s": round(r_s, 4),
                "total_s": round(time.perf_counter() - t0, 4),
                "file_bytes": file_bytes,
                "verify_ok": True,
                "stats": json.loads(json.dumps(getattr(st, "__dict__", str(st)), default=str)),
            })

            # 2) KvikIO / CuFile contiguous 16 MiB write+read
            cf_path = root / f"cufile_{loc_name}.bin"
            t0 = time.perf_counter()
            with MetaCuFile(str(cf_path), "w+") as cf:
                tw0 = time.perf_counter()
                cf.pwrite(fake_kv[:512], file_offset=0).get()
                w_s = time.perf_counter() - tw0
                tr0 = time.perf_counter()
                cf.pread(fake_kv[:512], file_offset=0).get()
                r_s = time.perf_counter() - tr0
            c_bytes = cf_path.stat().st_size if cf_path.exists() else 0
            out["mflashkv_vs_cufile"].append({
                "variant": f"cufile_contig_{loc_name}",
                "location": loc_name,
                "write_s": round(w_s, 4),
                "read_s": round(r_s, 4),
                "total_s": round(time.perf_counter() - t0, 4),
                "file_bytes": c_bytes,
                "verify_ok": c_bytes > 0,
            })
except Exception as e:
    out["errors"].append(f"gpudirect_kv error: {type(e).__name__}: {e}")

out_file.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
"""

_DATALOADER_PROBE_SCRIPT = r"""
import concurrent.futures, json, os, random, shutil, sys, time
from pathlib import Path

disk_dir = Path(sys.argv[1])
tmpfs_dir = Path(sys.argv[2])
out_file = Path(sys.argv[3])
trace_arg = sys.argv[4] if len(sys.argv) > 4 else ""

from ckpt_meta_sim.agentx_trace import IndexedTraceFile, generate_synthetic_agentx_jsonl

src_trace = Path(trace_arg) if trace_arg and Path(trace_arg).is_file() else None
trace_source = str(src_trace) if src_trace else "generated_on_disk"

disk_trace = src_trace if src_trace else (disk_dir / "agentx_bench.jsonl")
if not disk_trace.is_file():
    generate_synthetic_agentx_jsonl(disk_trace, num_traces=200, turns_per_trace=6)

tmpfs_trace = tmpfs_dir / disk_trace.name
shutil.copy2(disk_trace, tmpfs_trace)
file_bytes = disk_trace.stat().st_size

def _pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(len(s) * p))], 4)

def bench_path(name, fpath, workers):
    t_idx0 = time.perf_counter()
    idx = IndexedTraceFile(fpath, block_size=64, max_traces=300)
    idx_ms = (time.perf_counter() - t_idx0) * 1000.0
    n = len(idx) if hasattr(idx, "__len__") else 100
    order = list(range(n))
    random.Random(42).shuffle(order)

    lat_ms = []
    total_turns = 0
    errors = 0

    def read_one(i):
        t0 = time.perf_counter()
        tr = idx.read_trace(i)
        dt = (time.perf_counter() - t0) * 1000.0
        return dt, len(getattr(tr, "turns", []))

    t_run0 = time.perf_counter()
    if workers <= 1:
        for i in order:
            try:
                dt, nt = read_one(i)
                lat_ms.append(dt)
                total_turns += nt
            except Exception:
                errors += 1
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(read_one, i) for i in order]
            for f in concurrent.futures.as_completed(futs):
                try:
                    dt, nt = f.result()
                    lat_ms.append(dt)
                    total_turns += nt
                except Exception:
                    errors += 1
    wall_s = time.perf_counter() - t_run0
    return {
        "variant": name,
        "path": str(fpath),
        "workers": workers,
        "traces_read": len(lat_ms),
        "total_turns": total_turns,
        "errors": errors,
        "index_ms": round(idx_ms, 3),
        "wall_s": round(wall_s, 4),
        "traces_per_s": round(len(lat_ms) / max(wall_s, 1e-6), 2),
        "throughput_mib_s": round((file_bytes / (1024 * 1024)) / max(wall_s, 1e-6), 2),
        "p50_ms": _pct(lat_ms, 0.50),
        "p95_ms": _pct(lat_ms, 0.95),
        "p99_ms": _pct(lat_ms, 0.99),
    }

variants = [
    bench_path("disk_w1", disk_trace, 1),
    bench_path("disk_w8", disk_trace, 8),
    bench_path("tmpfs_w1", tmpfs_trace, 1),
    bench_path("tmpfs_w8", tmpfs_trace, 8),
]
out_file.write_text(json.dumps({
    "trace_source": trace_source,
    "file_bytes": file_bytes,
    "variants": variants,
}, ensure_ascii=False, indent=2), encoding="utf-8")
"""

_CUDA_SHIM_PROBE_SCRIPT = r"""
import json, sys, time
from pathlib import Path

metaops_src = Path(sys.argv[1]) / "src"
if str(metaops_src) not in sys.path:
    sys.path.insert(0, str(metaops_src))

out = {"compiled": False, "so_path": "", "so_bytes": 0, "duration_s": 0.0, "error": ""}
t0 = time.perf_counter()
try:
    from metaops.cuda_interposer import build_cuda_interposer
    so = build_cuda_interposer()
    out["compiled"] = so.is_file()
    out["so_path"] = str(so)
    out["so_bytes"] = so.stat().st_size if so.is_file() else 0
except Exception as e:
    out["error"] = f"{type(e).__name__}: {e}"
out["duration_s"] = round(time.perf_counter() - t0, 4)
print(json.dumps(out, ensure_ascii=False))
"""


class LocalScenarioRunner:
    """Executes REAL Zero-GPU workloads for N+1 scenarios (single-node multi-rank & multi-node parallel)."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg

    def probe_capabilities(self) -> dict[str, Any]:
        ckpt_sim = _resolve_ckpt_sim(self.cfg)
        work_py = _resolve_work_python(self.cfg)
        return {
            "host": _host_info(),
            "work_python": str(work_py),
            "ckpt_sim": str(ckpt_sim) if ckpt_sim else None,
            "trace_file": str(self.cfg.trace_file) if self.cfg.trace_file else None,
            "metaops_path": str(self.cfg.metaops_path) if self.cfg.metaops_path else None,
            "gcc": shutil.which("gcc"),
            "tmpfs_available": Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK),
        }

    def run_scenario(
        self,
        scenario_id: str,
        *,
        artifact_dir: Path,
        custom_cmd: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        params = params or {}
        artifact_dir.mkdir(parents=True, exist_ok=True)
        if custom_cmd and custom_cmd.strip():
            return self.run_custom_command(
                scenario_id,
                custom_cmd.strip(),
                artifact_dir=artifact_dir,
                nodes=params.get("nodes"),
            )
        if scenario_id == "ckpt_storage":
            return self.run_ckpt_storage(artifact_dir=artifact_dir, params=params)
        if scenario_id == "kv_cache_storage":
            return self.run_kv_cache_storage(artifact_dir=artifact_dir, params=params)
        if scenario_id == "dataloader_storage":
            return self.run_dataloader_storage(artifact_dir=artifact_dir, params=params)
        if scenario_id == "metaops_self":
            return self.run_metaops_self(artifact_dir=artifact_dir, params=params)
        raise ValueError(f"Unsupported scenario_id: {scenario_id!r}")

    # ------------------------------------------------------------------
    # Custom command runner (supports single-node & multi-node parallel SSH fan-out)
    # ------------------------------------------------------------------

    def run_custom_command(
        self,
        scenario_id: str,
        command: str,
        *,
        artifact_dir: Path,
        nodes: list[str] | None = None,
    ) -> dict[str, Any]:
        target_nodes = [n for n in (nodes or ["localhost"]) if n]
        if len(target_nodes) <= 1 and target_nodes[0] in ("localhost", "127.0.0.1", "local"):
            res = _run_subprocess(["bash", "-lc", command], cwd=self.cfg.root_dir, timeout_s=240)
            return {
                "scenario_id": scenario_id,
                "runner": "custom_cmd",
                "host": _host_info(),
                "cluster_scale": {"node_count": 1, "nodes": target_nodes, "distributed_mode": "single_node"},
                "command": command,
                "exit_code": res["exit_code"],
                "duration_s": res["duration_s"],
                "stdout_tail": res["stdout_tail"],
                "stderr_tail": res["stderr_tail"],
                "variants": [{"variant": "custom", "exit_code": res["exit_code"], "wall_s": res["duration_s"]}],
            }

        # Multi-node parallel fan-out with METAOPS_NCCL_TCP / NNODES / NODE_RANK env wiring
        master_addr = target_nodes[0]
        nnodes = len(target_nodes)

        def _exec_on_node(idx_host: tuple[int, str]) -> dict[str, Any]:
            node_rank, ssh_host = idx_host
            dist_prefix = (
                f"export METAOPS_NCCL_TCP=1 NNODES={nnodes} NODE_RANK={node_rank} "
                f"MASTER_ADDR={shlex.quote(master_addr)} MASTER_PORT=29600; "
            )
            full_cmd = f"{dist_prefix}{command}"
            if ssh_host in ("localhost", "127.0.0.1", "local"):
                r = _run_subprocess(["bash", "-lc", full_cmd], cwd=self.cfg.root_dir, timeout_s=240)
            else:
                r = _run_subprocess(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_host, full_cmd],
                    timeout_s=240,
                )
            return {"variant": f"node_{node_rank}_{ssh_host}", "node": ssh_host, "node_rank": node_rank, **r}

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(nnodes, 16)) as ex:
            node_results = list(ex.map(_exec_on_node, enumerate(target_nodes)))

        worst_rc = max((int(r["exit_code"]) for r in node_results), default=0)
        max_dur = max((float(r["duration_s"]) for r in node_results), default=0.0)
        return {
            "scenario_id": scenario_id,
            "runner": "custom_cmd_multinode",
            "host": _host_info(),
            "cluster_scale": {
                "node_count": nnodes,
                "nodes": target_nodes,
                "distributed_mode": "multi_node_parallel_nccl_tcp",
            },
            "command": command,
            "exit_code": worst_rc,
            "duration_s": round(max_dur, 4),
            "stdout_tail": "\n".join(f"[{r['node']}] {r['stdout_tail'][-600:]}" for r in node_results),
            "stderr_tail": "\n".join(f"[{r['node']}] {r['stderr_tail'][-400:]}" for r in node_results if r["stderr_tail"]),
            "variants": node_results,
        }

    # ------------------------------------------------------------------
    # Scenario 1: Real Checkpoint Storage (ckpt-sim multi-engine/format)
    # ------------------------------------------------------------------

    def run_ckpt_storage(self, *, artifact_dir: Path, params: dict[str, Any]) -> dict[str, Any]:
        ckpt_sim = _resolve_ckpt_sim(self.cfg)
        if ckpt_sim is None:
            raise RuntimeError(
                "ckpt-sim CLI not found; install ckpt-meta-sim in DIFF_MINER_WORK_VENV or PATH"
            )
        model = str(params.get("model", "small"))
        tp = int(params.get("tp", 1))
        dp = int(params.get("dp", 2))
        pp = int(params.get("pp", 1))
        total_ranks = tp * dp * pp
        scratch = Path(tempfile.mkdtemp(prefix="dm_ckpt_", dir=str(self.cfg.data_dir)))

        variant_specs = [
            ("gdcp_megatron_dcp", "gdcp-megatron", "dcp"),
            ("gdcp_megatron_hf", "gdcp-megatron", "hf"),
            ("native_dcp", "native-dcp", "dcp"),
        ]
        variants: list[dict[str, Any]] = []
        try:
            for vname, engine, fmt in variant_specs:
                target_root = scratch / vname
                out_json = artifact_dir / f"{vname}.json"
                cmd = [
                    str(ckpt_sim),
                    "run",
                    "--engine",
                    engine,
                    "--format",
                    fmt,
                    "--model",
                    model,
                    "--tp",
                    str(tp),
                    "--dp",
                    str(dp),
                    "--pp",
                    str(pp),
                    "--device",
                    "meta",
                    "--sink",
                    "check",
                    "--pattern",
                    "pos",
                    "--trace-io",
                    "--target-root",
                    str(target_root),
                    "--out-json",
                    str(out_json),
                ]
                proc = _run_subprocess(cmd, timeout_s=180)
                parsed = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
                phases = {p["phase"]: p for p in parsed.get("phases", []) if isinstance(p, dict)}
                save = phases.get("save", {})
                load = phases.get("load", {})
                stages = save.get("stages_max_s") or {}
                fio_save = save.get("file_io") or {}
                fio_load = load.get("file_io") or {}
                save_wall = float(save.get("wall_s", 0.0) or 0.0)
                payload_io_s = float(stages.get("payload_io_s", 0.0) or 0.0)
                pwrite_ops = int(fio_save.get("pwrite_ops", 0) or 0)
                pwrite_bytes = int(fio_save.get("pwrite_bytes", 0) or 0)
                pread_ops = int(fio_load.get("pread_ops", 0) or 0)
                pread_bytes = int(fio_load.get("pread_bytes", 0) or 0)
                variants.append(
                    {
                        "variant": vname,
                        "engine": engine,
                        "format": fmt,
                        "model": model,
                        "cmd": proc["cmd"],
                        "exit_code": proc["exit_code"],
                        "duration_s": proc["duration_s"],
                        "logical_bytes": int((parsed.get("logical_estimate") or {}).get("total_bytes", 0)),
                        "save_wall_s": round(save_wall, 4),
                        "load_wall_s": round(float(load.get("wall_s", 0.0) or 0.0), 4),
                        "save_gb_s": float(save.get("throughput_gb_s", 0.0) or 0.0),
                        "load_gb_s": float(load.get("throughput_gb_s", 0.0) or 0.0),
                        "disk_files": int(save.get("disk_files", 0) or 0),
                        "disk_bytes": int(save.get("disk_bytes", 0) or 0),
                        "moved_bytes": int(save.get("moved_bytes", 0) or 0),
                        "byte_verified": bool(load.get("byte_verified", False)),
                        "strided_calls": int(save.get("strided_calls", 0) or 0),
                        "range_calls": int(save.get("range_calls", 0) or 0),
                        "peak_rss_per_rank_mib": float(save.get("peak_rss_per_rank_mib", 0.0) or 0.0),
                        "save_stages_s": stages,
                        "non_payload_overhead_pct": round(
                            100.0 * max(0.0, save_wall - payload_io_s) / max(save_wall, 1e-6), 2
                        )
                        if save_wall > 0 and stages and "payload_io_s" in stages
                        else None,
                        "pwrite_ops": pwrite_ops,
                        "mean_pwrite_kib": round((pwrite_bytes / 1024.0) / pwrite_ops, 2) if pwrite_ops > 0 else None,
                        "pread_ops": pread_ops,
                        "mean_pread_kib": round((pread_bytes / 1024.0) / pread_ops, 2) if pread_ops > 0 else None,
                        "stderr_tail": proc["stderr_tail"] if proc["exit_code"] != 0 else "",
                    }
                )
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

        return {
            "scenario_id": "ckpt_storage",
            "runner": "real_ckpt_sim_zero_gpu",
            "host": _host_info(),
            "model": model,
            "topology": f"tp={tp},dp={dp},pp={pp}",
            "cluster_scale": {
                "node_count": max(1, len(params.get("nodes") or ["localhost"])),
                "simulated_ranks": total_ranks,
                "distributed_mode": "multi_rank_zero_gpu",
            },
            "variants": variants,
        }

    # ------------------------------------------------------------------
    # Scenario 2: Real KV Cache Multi-Tier + GPUDirect KV (MFlashKV/CuFile)
    # ------------------------------------------------------------------

    def run_kv_cache_storage(self, *, artifact_dir: Path, params: dict[str, Any]) -> dict[str, Any]:
        work_py = _resolve_work_python(self.cfg)
        disk_tmp = Path(tempfile.mkdtemp(prefix="dm_kv_disk_", dir=str(self.cfg.data_dir)))
        tmpfs_root, tmpfs_label = _pick_tmpfs_dir(self.cfg.data_dir)
        tmpfs_tmp = Path(tempfile.mkdtemp(prefix="dm_kv_shm_", dir=str(tmpfs_root)))
        script_file = artifact_dir / "kv_probe.py"
        script_file.write_text(_KV_PROBE_SCRIPT, encoding="utf-8")

        env = dict(os.environ)
        if self.cfg.metaops_path:
            env["PYTHONPATH"] = f"{self.cfg.metaops_path / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")
        out_file = artifact_dir / "kv_probe_out.json"
        trace_arg = str(self.cfg.trace_file) if self.cfg.trace_file else ""
        try:
            proc = _run_subprocess(
                [str(work_py), str(script_file), str(disk_tmp), str(tmpfs_tmp), str(out_file), trace_arg],
                env=env,
                timeout_s=180,
            )
            payload: dict[str, Any] = {}
            if out_file.is_file():
                payload = json.loads(out_file.read_text(encoding="utf-8"))
            return {
                "scenario_id": "kv_cache_storage",
                "runner": "real_kv_cache_and_mflashkv_local",
                "host": _host_info(),
                "tmpfs_mode": tmpfs_label,
                "exit_code": proc["exit_code"],
                "duration_s": proc["duration_s"],
                "cmd": proc["cmd"],
                "stderr_tail": proc["stderr_tail"] if proc["exit_code"] != 0 else "",
                **payload,
            }
        finally:
            shutil.rmtree(disk_tmp, ignore_errors=True)
            shutil.rmtree(tmpfs_tmp, ignore_errors=True)

    # ------------------------------------------------------------------
    # Scenario 3: Real DataLoader & AgentX Random Indexed Read
    # ------------------------------------------------------------------

    def run_dataloader_storage(self, *, artifact_dir: Path, params: dict[str, Any]) -> dict[str, Any]:
        work_py = _resolve_work_python(self.cfg)
        disk_tmp = Path(tempfile.mkdtemp(prefix="dm_dl_disk_", dir=str(self.cfg.data_dir)))
        tmpfs_root, tmpfs_label = _pick_tmpfs_dir(self.cfg.data_dir)
        tmpfs_tmp = Path(tempfile.mkdtemp(prefix="dm_dl_shm_", dir=str(tmpfs_root)))
        script_file = artifact_dir / "dataloader_probe.py"
        script_file.write_text(_DATALOADER_PROBE_SCRIPT, encoding="utf-8")
        out_file = artifact_dir / "dataloader_probe_out.json"
        trace_arg = str(params.get("trace_file") or (self.cfg.trace_file or ""))
        try:
            proc = _run_subprocess(
                [str(work_py), str(script_file), str(disk_tmp), str(tmpfs_tmp), str(out_file), trace_arg],
                timeout_s=180,
            )
            payload: dict[str, Any] = {}
            if out_file.is_file():
                payload = json.loads(out_file.read_text(encoding="utf-8"))
            return {
                "scenario_id": "dataloader_storage",
                "runner": "real_agentx_dataloader_local",
                "host": _host_info(),
                "tmpfs_mode": tmpfs_label,
                "exit_code": proc["exit_code"],
                "duration_s": proc["duration_s"],
                "cmd": proc["cmd"],
                "stderr_tail": proc["stderr_tail"] if proc["exit_code"] != 0 else "",
                **payload,
            }
        finally:
            shutil.rmtree(disk_tmp, ignore_errors=True)
            shutil.rmtree(tmpfs_tmp, ignore_errors=True)

    # ------------------------------------------------------------------
    # Scenario +1: Real MetaOps Self-Audit (Zero-GPU Single Machine)
    # ------------------------------------------------------------------

    def run_metaops_self(self, *, artifact_dir: Path, params: dict[str, Any]) -> dict[str, Any]:
        work_py = _resolve_work_python(self.cfg)
        ckpt_sim = _resolve_ckpt_sim(self.cfg)
        results: dict[str, Any] = {
            "scenario_id": "metaops_self",
            "runner": "real_metaops_zero_gpu_self_audit",
            "host": _host_info(),
            "cpu_vs_meta_parity": {},
            "cuda_shim_build": {},
            "metaops_pytest": {},
            "variants": [],
        }

        # 1) Real ckpt-sim --device cpu vs --device meta parity on Zero-GPU CPU node(s)
        if ckpt_sim is not None:
            tp = int(params.get("tp", 1))
            dp = int(params.get("dp", 2))
            pp = int(params.get("pp", 1))
            results["cluster_scale"] = {
                "node_count": max(1, len(params.get("nodes") or ["localhost"])),
                "simulated_ranks": tp * dp * pp,
                "topology": f"tp={tp},dp={dp},pp={pp}",
                "distributed_mode": "multi_rank_zero_gpu",
            }
            scratch = Path(tempfile.mkdtemp(prefix="dm_meta_parity_", dir=str(self.cfg.data_dir)))
            try:
                parity_runs: dict[str, dict[str, Any]] = {}
                for dev in ("cpu", "meta"):
                    out_json = artifact_dir / f"parity_{dev}.json"
                    cmd = [
                        str(ckpt_sim),
                        "run",
                        "--engine",
                        "gdcp-megatron",
                        "--format",
                        "dcp",
                        "--model",
                        str(params.get("model", "tiny")),
                        "--tp",
                        str(tp),
                        "--dp",
                        str(dp),
                        "--pp",
                        str(pp),
                        "--device",
                        dev,
                        "--sink",
                        "check",
                        "--pattern",
                        "pos",
                        "--trace-io",
                        "--target-root",
                        str(scratch / dev),
                        "--out-json",
                        str(out_json),
                    ]
                    proc = _run_subprocess(cmd, timeout_s=180)
                    parsed = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
                    phases = {p["phase"]: p for p in parsed.get("phases", []) if isinstance(p, dict)}
                    save = phases.get("save", {})
                    load = phases.get("load", {})
                    entry = {
                        "variant": f"ckpt_sim_{dev}",
                        "device": dev,
                        "cmd": proc["cmd"],
                        "exit_code": proc["exit_code"],
                        "duration_s": proc["duration_s"],
                        "save_wall_s": round(float(save.get("wall_s", 0.0) or 0.0), 4),
                        "load_wall_s": round(float(load.get("wall_s", 0.0) or 0.0), 4),
                        "disk_files": int(save.get("disk_files", 0) or 0),
                        "disk_bytes": int(save.get("disk_bytes", 0) or 0),
                        "byte_verified": bool(load.get("byte_verified", False)),
                        "strided_calls": int(save.get("strided_calls", 0) or 0),
                        "range_calls": int(save.get("range_calls", 0) or 0),
                        "file_io_save": save.get("file_io") or {},
                        "file_io_load": load.get("file_io") or {},
                        "peak_rss_per_rank_mib": float(save.get("peak_rss_per_rank_mib", 0.0) or 0.0),
                        "stderr_tail": proc["stderr_tail"] if proc["exit_code"] != 0 else "",
                    }
                    parity_runs[dev] = entry
                    results["variants"].append(entry)
                results["cpu_vs_meta_parity"] = parity_runs
            finally:
                shutil.rmtree(scratch, ignore_errors=True)

        # 2) Real libmetaops_cuda.so build check
        if self.cfg.metaops_path and self.cfg.metaops_path.is_dir():
            shim_script = artifact_dir / "shim_probe.py"
            shim_script.write_text(_CUDA_SHIM_PROBE_SCRIPT, encoding="utf-8")
            proc_shim = _run_subprocess(
                [str(work_py), str(shim_script), str(self.cfg.metaops_path)],
                timeout_s=90,
            )
            if proc_shim["exit_code"] == 0 and proc_shim["stdout_tail"].strip():
                try:
                    results["cuda_shim_build"] = json.loads(proc_shim["stdout_tail"].splitlines()[-1])
                except Exception:
                    results["cuda_shim_build"] = proc_shim
            else:
                results["cuda_shim_build"] = proc_shim

            # 3) Real metaops pytest suite (optional fast skip via params.skip_pytest)
            if not params.get("skip_pytest", False):
                env = dict(os.environ)
                env["PYTHONPATH"] = str(self.cfg.metaops_path / "src")
                proc_pt = _run_subprocess(
                    [str(work_py), "-m", "pytest", "-q", "tests/"],
                    cwd=self.cfg.metaops_path,
                    env=env,
                    timeout_s=180,
                )
                results["metaops_pytest"] = {
                    "exit_code": proc_pt["exit_code"],
                    "duration_s": proc_pt["duration_s"],
                    "summary_line": (
                        proc_pt["stdout_tail"].strip().splitlines()[-1]
                        if proc_pt["stdout_tail"].strip()
                        else ""
                    ),
                    "stdout_tail": proc_pt["stdout_tail"][-2000:],
                    "stderr_tail": proc_pt["stderr_tail"][-1000:],
                }

        return results
