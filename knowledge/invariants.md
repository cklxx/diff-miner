# Zero-GPU 核心不变量与归因规则

Diff Miner 运行在纯 CPU 节点环境（Zero-GPU），不依赖物理 GPU 对比即可独立闭环迭代，既支持单节点快速实测，也支持多机大规模并行仿真（通过节点池 SSH 并发扇出与 `METAOPS_NCCL_TCP=1` 跨节点星型通信代理）。全部 N+1 场景复用同一套硬门禁、横向对比与归因规则，每次发现的问题必须归入以下两类之一：

- `storage_product`：我方存储引擎、格式、客户端或 I/O 路径的问题（小包写放大、控制面与提交阶段占比过高、吞吐落后基线、尾延迟尖刺、多 Rank / 多机并发扩展受限、字节校验失败）。
- `metaops_self`：MetaOps 仿真层自身的问题（真实 CPU 张量与 Meta 张量落盘文件数/字节/FileIO 失配、`libmetaops_cuda.so` 编译失败、跨机通信代理异常、MetaOps 单元测试失败、GPUDirect KV 拦截异常）。

## 硬门禁规则（0/1 否决）

以下项任一不通过即直接判为 `FAIL`：

1. `exit_zero`：实测命令与全部并发节点/对比变体退出码均为 0。
2. `byte_verified`：Checkpoint（`--sink check --pattern pos`）与 KV Cache（`verify_bytes=True` / `verify_blocks=True`）逐字节回读校验全部通过。
3. `cpu_vs_meta_parity`：同模型同拓扑下 `--device cpu` 与 `--device meta` 的落盘文件数完全相等、总字节误差不超过 1%、底层 FileIO 路径一致。
4. `zero_parse_errors`：DataLoader 随机索引读盘与轨迹解析零错误。
5. `metaops_self_health`：`libmetaops_cuda.so` 可正常编译且 MetaOps 单元测试全通过。

## 横向对比、多规模扩展与历史回归规则

硬门禁通过后，围绕纯 CPU 环境实测指标挖掘三类差异：

- **横向方案差异**：不同引擎（`gdcp-megatron` vs `native-dcp`）、不同落盘格式（`dcp` vs `hf` 合写）、不同存储介质（本地盘 / 分布式存储 vs `tmpfs` 内存盘）之间的耗时倍率、吞吐差、P99 尾延迟与系统调用放大。
- **大规模并行扩展差异**：随仿真规模（`TP×DP` 2 → 4 → 8 → 16+ Ranks）与多机节点数增加时，集合通信、规划阶段、元数据锁与跨节点尾延迟的放大倍数。
- **对称 A/B 白盒执行对比（`exec_diff`）**：对同一工作负载下 A/B 两组可替换配置（各 $N \ge 2$ 次运行，如两种存储后端或真卡与纯 CPU 节点），按共享双星型线程列与整行一对一指派计算 `callwatch_stack_distance`、`callwatch_call_order_distance`、`nsys_structure_distance` 三项 `[0, 1]` 距离，要求 A/B 跨组综合差不高于两侧组内波动。
- **历史基线回归**：将本次实测结果自动与 SQLite 中同场景同拓扑最近一次成功基线对比，耗时退化达到 1.30x 及以上时触发回归告警。
