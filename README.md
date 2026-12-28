# diff-miner

面向纯 CPU 无卡节点（Zero-GPU）的 N+1 场景实时差异挖掘闭环工具与 Linux 看板服务。

本仓库专注**单机零卡实测与持续迭代**：无需 GPU 对比即可在当前 Linux 节点直接运行真实存储与仿真工作负载，通过统一知识库、共享 Skills、MetaOps 验证器与 Claude Code SDK Harness 持续产出问题，并严格归因至 `storage_product`（我方存储产品问题）或 `metaops_self`（MetaOps 自身问题）。

## 核心架构

- **实时本机执行层（`src/diff_miner/runners/`）**：直接在当前纯 CPU 节点运行真实工作负载（零假数据、零模拟 JSON 夹具），产出原始性能、FileIO、逐字节校验与测试遥测。
- **单机验证器桥接（`src/diff_miner/validator/`）**：复用 `metaops.verifier` 硬门禁（基于同机 `--device cpu` 与 `--device meta` 对账）及 `sim_evaluator` 白盒距离，叠加同机横向对比与历史基线回归检测。
- **Claude Code SDK Agent Harness（`src/diff_miner/harness/`）**：基于 `claude-agent-sdk`，支持通过任意 Anthropic 兼容 `base_url` + `api_key` + `model` 驱动（已实测适配火山方舟直连端点），支持 `structured`（快速归因）与 `agentic`（自主调用 `Read`/`Glob`/`Grep` 调查）双模式。
- **共享知识库与 Skills（`knowledge/`、`skills/`）**：全部 N+1 场景共用同一份硬门禁规则、历史模式与排查技能，支持从看板一键将已确认问题或误报沉淀回知识库。
- **闭环看板与通讯层（`src/diff_miner/service/`、`comms/`）**：SQLite WAL 持久化，以**每周挖出有效问题数**为核心评估指标，覆盖「本机实跑挖掘 → 本机复现核对 → 研发归因确认 → 通讯通道推送 QA（`lark-cli` / Webhook / 本地归档）」。

## N+1 场景矩阵

| 场景 ID | 类别 | 本机实跑工作负载（纯 CPU 节点） |
| --- | --- | --- |
| `ckpt_storage` | 业务场景 1 | `ckpt-sim run`：`gdcp-megatron`（`dcp` / `hf` 合写）对比 `native-dcp`（`--sink check --trace-io`） |
| `kv_cache_storage` | 业务场景 2 | `SimulatedKVCacheManager`（本地盘 / `tmpfs` / 内存）+ `MetaMFlashKVClient` 4 KiB 异步读写与 `MetaCuFile` |
| `dataloader_storage` | 业务场景 3 | `IndexedTraceFile` 在真实 AgentX JSONL 轨迹上执行单线程与 8 线程随机索引读（盘 vs `tmpfs`） |
| `metaops_self` | MetaOps +1 | `ckpt-sim` 同机 `--device cpu` vs `--device meta` 硬门禁对账 + `libmetaops_cuda.so` 编译 + `metaops` 全量 `pytest` |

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

# 4. 本机实跑单场景或全部 N+1 场景挖掘
.venv/bin/diff-miner mine --scenario ckpt_storage --mode structured
.venv/bin/diff-miner mine --scenario all --mode structured

# 5. 启动 Linux 看板服务（默认端口 8766）
bash ops/run_service.sh
```

## 常用闭环命令

```bash
# 手动新增问题
diff-miner issue add --scenario ckpt_storage --bucket storage_product --severity high --title "GDCP 小包写放大"

# 记录本机复现、研发确认与 QA 推送
diff-miner issue verify DM-XXXXXXXX --notes "连续重跑两次稳定复现"
diff-miner issue confirm-eng DM-XXXXXXXX --owner alice --notes "确认提交阶段锁竞争"
diff-miner issue push-qa DM-XXXXXXXX --channel local-outbox

# 查看每周挖出指标
diff-miner weekly
```
