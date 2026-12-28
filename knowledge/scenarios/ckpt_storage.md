# 场景 1：Checkpoint 训练落盘与恢复

## 覆盖范围

面向 Megatron、FSDP2 与 Miles 的周期全量保存、恢复加载及跨拓扑重分片（如 `TP2/DP2` 到 `TP1/DP4`）。

## 目标存储与竞品基线

- 我方产品：GDCP、GDTensor、vePFS、TOS。
- 竞品与基线：本地 NVMe、tmpfs、SeaweedFS、JuiceFS。

## 重点挖掘维度

1. 多 Rank 合写单文件（`hf` 格式）与各 Rank 独立落盘（`dcp` / `safetensors`）的写停顿时间差。
2. 规划控制面耗时与纯写盘耗时占比，识别小区间读放大或重复校验。
3. 异步保存对训练主线程的阻塞时间（`stall_s`）与规模扩展（如 `TP2/DP4`、`TP4/DP4` 及多机并行）下的放大趋势。
4. 落盘文件数与总字节是否精确匹配，防止静默截断。
