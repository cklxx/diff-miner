# diff-miner

面向纯 CPU 节点（Zero-GPU，支持单机与多机大规模并行仿真）的 N+1 场景实时差异挖掘闭环工具与 Linux 看板服务，采用业界通用的 **[Harbor](https://harborframework.com/)（v1.0）** 任务包与试次产物协议。

本仓库不依赖物理 GPU 对比即可独立持续迭代：既可在单台纯 CPU 服务器上以多 Rank（2 / 4 / 8 / 16+ 模拟卡）快速实跑，也可通过 Zero-GPU 纯 CPU 节点池与 `METAOPS_NCCL_TCP=1` 扩展到多机大规模并行仿真。全部 N+1 场景复用同一套知识库、共享 Skills、验证器与 Claude Code SDK Harness，产出严格归因至 `storage_product`（我方存储产品问题）或 `metaops_self`（MetaOps 自身问题）。

## 核心架构

- **Harbor v1.0 任务与产物协议（`tasks/`、`src/diff_miner/harbor/`）**：将全部 N+1 场景与导出的缺陷回归用例封装为标准 Harbor 任务目录（`task.toml`、`instruction.md`、`environment/Dockerfile`、`tests/test.sh`、`solution/solve.sh`），并在每次实跑自动输出 Harbor 试次产物（`result.json`、`verifier/reward.json`、`verifier/reward.txt` 与 ATIF `agent/trajectory.json`）。
- **实时 Zero-GPU 执行层（`src/diff_miner/runners/`）**：支持单机多 Rank 与多机 SSH 并发扇出（自动注入 `METAOPS_NCCL_TCP=1` / `NNODES` / `NODE_RANK` / `MASTER_ADDR`），直接执行真实存储与仿真工作负载，零假数据夹具。
- **验证器桥接（`src/diff_miner/validator/`）**：复用 `metaops.verifier` 硬门禁（基于 `--device cpu` 与 `--device meta` 对账）及 [`cklxx/exec_diff`](https://github.com/cklxx/exec_diff) 对称 A/B 执行过程白盒评估器（共享双星型线程列 + 整行一对一指派，输出 A 组内 / B 组内 / A-B 跨组三项 `[0, 1]` 距离），叠加横向对比、大规模扩展分析与同拓扑历史回归检测。
- **Claude Code SDK Agent Harness（`src/diff_miner/harness/`）**：基于 `claude-agent-sdk`，支持通过任意 Anthropic 兼容 `base_url` + `api_key` + `model` 驱动（已实测适配火山方舟直连端点），支持 `structured`（快速归因）与 `agentic`（自主调用 `Read`/`Glob`/`Grep` 调查）双模式。
- **共享知识库与 Skills（`knowledge/`、`skills/`）**：全部 N+1 场景共用同一份硬门禁规则、历史模式与排查技能，支持从看板一键将已确认问题或误报沉淀回知识库。
- **看板、节点池与通讯层（`src/diff_miner/service/`、`comms/`）**：SQLite WAL 持久化，支持纯 CPU 节点池管理与 SSH 探活，以**每周挖出有效问题数**为核心评估指标，覆盖「Zero-GPU 实跑挖掘 → 复现核对 → 研发归因确认 → 通讯通道推送 QA（`lark-cli` / Webhook / 本地归档）」。

## Harbor 协议状态矩阵

当前协议整体状态：**`active_host_direct_v1`**（任务包与试次产物协议已严格对齐 [Harbor v1.0](https://github.com/laude-institute/harbor)；默认采用纯 CPU 宿主机 / 多机 SSH 直跑，容器沙箱为声明就绪）。

| 协议能力 | 对应文件 / 契约 | 当前状态 | 说明 |
| --- | --- | --- | --- |
| 标准任务包结构 | `tasks/<id>/{task.toml, instruction.md, tests/test.sh, solution/solve.sh}` | **已落地生效** | 全部 4 个 N+1 场景通过 `diff-miner harbor validate` 校验，运行时自动注入 `instruction.md` |
| 试次结果与奖励 | `data/runs/<run_id>/{result.json, verifier/reward.json, verifier/reward.txt}` | **已落地生效** | 每次挖掘自动落盘；`invariant_reward`（`1.0/0.5/0.0`）衡量系统健康度，与每周产出 `mining_yield` 独立统计 |
| 代理轨迹日志 | `data/runs/<run_id>/agent/trajectory.json`（`ATIF-v1.6` 核心子集） | **核心子集已生效** | 记录提示、工具调用、最终结论与耗时；暂不含逐 token 流式思维链事件 |
| 缺陷转回归任务 | `diff-miner harbor export-issue <ISSUE_ID>` | **已落地生效** | 一键将任意已挖出问题固化为独立、可校验的 Harbor 回归任务包 |
| Zero-GPU 扩展段 | `task.toml` 中 `[metadata.diff_miner]` | **向后兼容扩展** | 在标准 `v1.0` 元数据内声明 `tp/dp/pp`、多机模式与二元归因桶，不影响上游解析 |
| 容器隔离底座 | `tasks/<id>/environment/Dockerfile` | **声明就绪（默认直跑）** | 已提供纯 CPU `Dockerfile` 声明，默认宿主机/SSH 直跑以复用挂载存储，待接入容器镜像仓库后可无缝切换 |

## N+1 场景与 Harbor 任务矩阵

| 场景 / 任务 ID | 类别 | Zero-GPU 实跑工作负载（支持单机与多机大规模并行） |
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

# 2. 校验 Harbor v1.0 任务包与协议状态
.venv/bin/diff-miner harbor status
.venv/bin/diff-miner harbor validate

# 3. 实跑单机多 Rank 或多机大规模并行挖掘（自动产出 Harbor 试次目录）
.venv/bin/diff-miner mine --scenario ckpt_storage --tp 2 --dp 4 --mode structured
.venv/bin/diff-miner mine --scenario ckpt_storage --nodes cpu-node-1,cpu-node-2 --custom-cmd "..." --mode structured

# 4. 对任意对称 A/B 轨迹目录或 request.json 运行 exec_diff 白盒对比
.venv/bin/diff-miner exec-diff /path/to/eval_bundle --scenario metaops_self --format markdown

# 5. 将挖出的真实问题一键导出为 Harbor 回归任务包
.venv/bin/diff-miner harbor export-issue <ISSUE_ID>

# 6. 启动 Linux 看板服务（默认端口 8766）
bash ops/run_service.sh
```
