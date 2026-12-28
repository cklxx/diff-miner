# 单机无卡核心不变量与归因规则

Diff Miner 专门运行在当前纯 CPU 节点（Zero-GPU），不依赖 GPU 对比即可独立闭环迭代。全部 N+1 场景复用同一套本机硬门禁、横向对比与归因规则，每次发现的问题必须归入以下两类之一：

- `storage_product`：我方存储引擎、格式、客户端或 I/O 路径的问题（小包写放大、控制面与提交阶段占比过高、吞吐落后基线、尾延迟尖刺、多线程扩展受限、字节校验失败）。
- `metaops_self`：MetaOps 仿真层自身的问题（同机 CPU 真张量与 Meta 张量落盘文件数/字节/FileIO 失配、`libmetaops_cuda.so` 编译失败、MetaOps 单元测试失败、GPUDirect KV 拦截异常）。

## 本机硬门禁规则（0/1 否决）

以下项任一不通过即直接判为 `FAIL`：

1. `exit_zero`：本机实测命令与各对比变体退出码均为 0。
2. `byte_verified`：Checkpoint（`--sink check --pattern pos`）与 KV Cache（`verify_bytes=True` / `verify_blocks=True`）逐字节回读校验全部通过。
3. `cpu_vs_meta_parity`：同机同模型下 `--device cpu` 与 `--device meta` 的落盘文件数完全相等、总字节误差不超过 1%、底层 FileIO 路径一致。
4. `zero_parse_errors`：DataLoader 随机索引读盘与轨迹解析零错误。
5. `metaops_self_health`：`libmetaops_cuda.so` 可正常编译且 MetaOps 单元测试全通过。

## 横向对比与历史回归规则（单机）

硬门禁通过后，围绕当前机器的实测指标挖掘两类差异：

- **同机横向差异**：不同引擎（`gdcp-megatron` vs `native-dcp`）、不同落盘格式（`dcp` vs `hf` 合写）、不同存储介质（本地盘 vs `tmpfs` 内存盘）、不同并发度（1 线程 vs 8 线程）之间的耗时倍率、吞吐差、P99 尾延迟与系统调用放大。
- **同机历史回归**：将本次实测结果自动与 SQLite 中同场景最近一次成功基线对比，耗时退化达到 1.30x 及以上时触发回归告警。
