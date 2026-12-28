"""Domain constants and N+1 scenario specs for Zero-GPU Diff Miner (single-node & multi-node scale)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class TargetBucket(StrEnum):
    """Binary attribution: either our storage product/engine or MetaOps itself."""

    STORAGE_PRODUCT = "storage_product"
    METAOPS_SELF = "metaops_self"


class IssueStatus(StrEnum):
    """Zero-GPU closed loop: mined -> verified -> eng_confirmed -> pushed_qa -> resolved."""

    MINED = "mined"
    VERIFIED = "verified"
    ENG_CONFIRMED = "eng_confirmed"
    PUSHED_QA = "pushed_qa"
    RESOLVED = "resolved"
    FALSE_POSITIVE = "false_positive"


class Severity(StrEnum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True)
class ScenarioSpec:
    """Declarative definition of one scenario in the N+1 matrix (N=3 business + 1 MetaOps self)."""

    id: str
    name: str
    short_name: str
    category: str  # "business" (N=3) or "metaops" (+1)
    default_bucket: TargetBucket
    description: str
    real_workload_summary: str
    storage_targets: tuple[str, ...]
    playbook_file: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "short_name": self.short_name,
            "category": self.category,
            "default_bucket": self.default_bucket.value,
            "description": self.description,
            "real_workload_summary": self.real_workload_summary,
            "storage_targets": list(self.storage_targets),
            "playbook_file": self.playbook_file,
        }


BUILTIN_SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        id="ckpt_storage",
        name="Checkpoint 训练落盘与恢复",
        short_name="Checkpoint",
        category="business",
        default_bucket=TargetBucket.STORAGE_PRODUCT,
        description=(
            "在纯 CPU 节点（单机或多机大规模并行）实跑 ckpt-sim，对比 gdcp-megatron (dcp / hf 合写) "
            "与 native-dcp，挖掘小包写放大、提交与规划阶段占比过高、字节校验失败与多 Rank 扩展瓶颈。"
        ),
        real_workload_summary="ckpt-sim run: gdcp-megatron(dcp/hf) vs native-dcp (Zero-GPU, multi-rank TP×DP)",
        storage_targets=("GDCP", "GDTensor", "native-dcp", "本地盘/分布式存储"),
        playbook_file="scenarios/ckpt_storage.md",
    ),
    ScenarioSpec(
        id="kv_cache_storage",
        name="推理 KV Cache 多级缓存",
        short_name="KV Cache",
        category="business",
        default_bucket=TargetBucket.STORAGE_PRODUCT,
        description=(
            "在纯 CPU 节点实跑 SimulatedKVCacheManager (POSIX 盘 vs tmpfs vs 内存) 与 MetaMFlashKV 4 KiB "
            "异步块读写，支持多节点并发压测，挖掘逐字节错读、版本隔离缺陷、尾延迟抖动与空间放大。"
        ),
        real_workload_summary="SimulatedKVCacheManager (disk/tmpfs/mem) + MetaMFlashKV 4K vs MetaCuFile",
        storage_targets=("PosixKV", "MFlashKV 4K", "CuFile", "tmpfs/内存基线"),
        playbook_file="scenarios/kv_cache_storage.md",
    ),
    ScenarioSpec(
        id="dataloader_storage",
        name="训练数据加载与随机读",
        short_name="DataLoader",
        category="business",
        default_bucket=TargetBucket.STORAGE_PRODUCT,
        description=(
            "在纯 CPU 节点实跑 AgentX 轨迹随机索引读取（disk vs tmpfs、单线程 vs 多并发及多机并行），"
            "挖掘随机读延迟尖刺、多 Worker 扩展效率不足与解析异常。"
        ),
        real_workload_summary="IndexedTraceFile on AgentX JSONL: disk vs tmpfs (multi-worker / multi-node)",
        storage_targets=("AgentX JSONL", "本地盘/共享存储", "tmpfs 基线"),
        playbook_file="scenarios/dataloader_storage.md",
    ),
    ScenarioSpec(
        id="metaops_self",
        name="MetaOps 自身 Zero-GPU 正确性 (+1)",
        short_name="MetaOps 自身",
        category="metaops",
        default_bucket=TargetBucket.METAOPS_SELF,
        description=(
            "在纯 CPU 环境（单机或多机 METAOPS_NCCL_TCP）直接自检：实跑 ckpt-sim (--device cpu vs --device meta) "
            "核对文件数/字节/FileIO 一致性，编译校验 libmetaops_cuda.so 并运行 metaops 全量单元测试。"
        ),
        real_workload_summary="ckpt-sim (cpu vs meta parity) + libmetaops_cuda.so + metaops pytest",
        storage_targets=("MetaOpsRuntime", "libmetaops_cuda.so", "METAOPS_NCCL_TCP", "verifier"),
        playbook_file="scenarios/metaops_self.md",
    ),
)

SCENARIO_MAP: dict[str, ScenarioSpec] = {s.id: s for s in BUILTIN_SCENARIOS}
