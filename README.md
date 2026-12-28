# diff-miner

面向纯 CPU 节点（Zero-GPU，支持单机与多机大规模并行仿真）的 N+1 场景实时差异挖掘闭环工具与 Linux 看板服务。

本仓库不依赖物理 GPU 对比即可独立持续迭代：既可在单台纯 CPU 服务器上以多 Rank（2 / 4 / 8 / 16+ 模拟卡）快速实跑，也可通过 Zero-GPU 纯 CPU 节点池与 `METAOPS_NCCL_TCP=1` 扩展到多机大规模并行仿真。全部 N+1 场景复用同一套知识库、共享 Skills、验证器与 Claude Code SDK Harness，产出严格归因至 `storage_product`（我方存储产品问题）或 `metaops_self`（MetaOps 自身问题）。

## 核心架构

- **实时 Zero-GPU 执行层（`src/diff_miner/runners/`）**：支持单机多 Rank 与多机 SSH 并发扇出（自动注入 `METAOPS_NCCL_TCP=1` / `NNODES` / `NODE_RANK` / `MASTER_ADDR`），直接执行真实存储与仿真工作负载，零假数据夹具。
- **验证器桥接（`src/diff_miner/validator/`）**：复用 `metaops.verifier` 硬门禁（基于 `--device cpu` 与 `--device meta` 对账）及 `sim_evaluator` 白盒距离，叠加横向对比、大规模扩展分析与历史基线回归检测。
- **Claude Code SDK Agent Harness（`src/diff_miner/harness/`）**：基于 `claude-agent-sdk`，支持通过任意 Anthropic 兼容 `base_url` + `api_key` + `model` 驱动（已实测适配火山方舟直连端点），支持 `structured`（快速归因）与 `agentic`（自主调用 `Read`/`Glob`/`Grep` 调查）双模式。
- **共享知识库与 Skills（`knowledge/`、`skills/`）**：全部 N+1 场景共用同一份硬门禁规则、历史模式与排查技能，支持从看板一键将已确认问题或误报沉淀回知识库。
- **看板、节点池与通讯层（`src/diff_miner/service/`、`comms/`）**：SQLite WAL 持久化，支持纯 CPU 节点池管理与 SSH 探活，以**每周挖出有效问题数**为核心评估指标，覆盖「Zero-GPU 实跑挖掘 → 复现核对 → 研发归因确认 → 通讯通道推送 QA（`lark-cli` / Webhook / 本地归档）」。

## N+1 场景矩阵

| 场景 ID | 类别 | Zero-GPU 实跑工作负载（支持单机与多机大规模并行） |
| --- | --- | --- |
| `ckpt_storage` | 业务场景 1 | `ckpt-sim run`：`gdcp-megatron`（`dcp` / `hf` 合写）对比 `native-dcp`，支持 2–16+ Ranks 并行拓扑 |
| `kv_cache_storage` | 业务场景 2 | `SimulatedKVCacheManager`（本地盘 / `tmpfs` / 内存）+ `MetaMFlashKVClient` 4 KiB 异步读写与 `MetaCuFile` |
| `dataloader_storage` | 业务场景 3 | `IndexedTraceFile` 在真实 AgentX JSONL 轨迹上执行多 Worker / 多机并发随机索引读（盘 vs `tmpfs`） |
| `metaops_self` | MetaOps +1 | `ckpt-sim` `--device cpu` vs `--device meta` 硬门禁对账 + `libmetaops_cuda.so` 编译 + `metaops` 全量 `pytest` |

## 快速开始

```bash
# 1. 创建虚拟环境并安装
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. 检查当前节点能力、验证器与 Harness 配置
.venv/bin/diff-miner doctor

# 3. 实测 Claude Code SDK 连通性
DIFF_MINER_BASE_URL="https://ark.cn-beijing.volces.com/api/compatible" \
DIFF_MINER_API_KEY="<your-api-key>" \
DIFF_MINER_MODEL="deepseek-v4-1-flash-261214" \
  .venv/bin/diff-miner harness-test

# 4. 实跑单机多 Rank 或多机大规模并行挖掘
.venv/bin/diff-miner mine --scenario ckpt_storage --tp 2 --dp 4 --mode structured
.venv/bin/diff-miner mine --scenario ckpt_storage --nodes cpu-node-1,cpu-node-2 --custom-cmd "..." --mode structured

# 5. 启动 Linux 看板服务（默认端口 8766）
bash ops/run_service.sh
```
