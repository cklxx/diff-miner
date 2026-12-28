# 场景 +1：MetaOps 自身 Zero-GPU 正确性

## 覆盖范围

不依赖物理 GPU，在纯 CPU 节点（支持单机多 Rank 与多机 `METAOPS_NCCL_TCP` 并行）直接对 `MetaOps` 自身执行三项真实自检：

1. 双模式对账：使用 `ckpt-sim run` 在同一模型、同一引擎与同一磁盘上分别运行 `--device cpu`（真实 CPU 张量）与 `--device meta`（Meta 零内存张量），调用 `metaops.verifier.verify_hard_gate` 核对文件数、字节量、逐字节校验与底层 `FileIO` 调用路径。
2. 底层拦截库编译：调用 `metaops.cuda_interposer.build_cuda_interposer()` 现场编译 `libmetaops_cuda.so`，验证纯 CPU Linux 环境下无编译回归。
3. 全量单元测试：运行 `metaops/tests/` 全部用例，捕捉任何算子 Meta 化、控制面代理或拦截器回归。
