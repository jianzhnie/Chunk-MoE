# 验证结果与限制

下文的性能数据来自 HyperParallel 集成验证。独立仓库的数值检查及运行方式见 [README](../README.md#validation)。

## 独立仓库的实现范围

| 优化点 | 独立仓库状态 |
| --- | --- |
| N=2 连续前向流水和跨 pair 预取 | 已实现 |
| grouped-GEMM 接入 | 通过 `expert_fn` 注入，由调用方提供 |
| 批量专家计数交换与合并 DtoH | 已实现 |
| 预计算通信 counts 和接收专家 ID | 已实现 |
| fused NPU permute/unpermute | 已实现，NPU 默认启用 |
| fused 路径跳过无用索引和权重预构造 | 已实现 |
| 通用路径 FP32 排序键 | 已实现，限制在 FP32 精确整数范围内 |
| pair 级可选重计算 | 已实现 |
| Start/End 反向异步边界 | 已实现，实验性 |
| 异步发送/接收 buffer 生命周期 | 已实现并有测试 |

通信 buffer 零拷贝、显式反向调度、跨 micro-batch FWD/BWD overlap 尚未实现，不计入上表。

## HyperParallel 单节点端到端结果

配置：Qwen3-30B-A3B 完整 48 层随机参数、单节点 8 张 Ascend NPU、BF16、DP8/FSDP2、EP8、TP1/PP1/CP1、micro-batch=1、global batch=8、grouped-GEMM、48 层全量 activation checkpoint。每种配置连续训练 12 步，耗时取第 3–12 步平均。

| 序列长度 | 不分块 Baseline | 同步反向 N=2 | 异步反向 N=2 | 异步对 Baseline 耗时降低 |
| --- | ---: | ---: | ---: | ---: |
| 4K | 5.0343 s | 4.0599 s | **3.9814 s** | **20.91%** |
| 8K | 8.5800 s | 7.5169 s | **7.4431 s** | **13.25%** |
| 16K | 16.8198 s | 15.9398 s | **15.8509 s** | **5.76%** |
| 32K | OOM | OOM | OOM | — |

全集群训练吞吐：

| 序列长度 | Baseline | 同步反向 N=2 | 异步反向 N=2 |
| --- | ---: | ---: | ---: |
| 4K | 6,508.95 | 8,071.18 | **8,230.19 tokens/s** |
| 8K | 7,638.27 | 8,718.47 | **8,804.95 tokens/s** |
| 16K | 7,792.73 | 8,222.95 | **8,269.06 tokens/s** |

同步和异步 N=2 的逐步 loss、grad_norm 一致，峰值 allocated memory 一致。异步反向相对同步反向的额外耗时降低分别为 1.93%、0.98%、0.56%。

## 适用范围

- grouped-GEMM 是已验证收益的重要条件。
- N=2 是当前推荐配置；N=4 在已测 4K 场景中因小算子、调度和显存开销出现回退。
- 序列变长后计算占比上升，通信掩盖带来的相对收益可能下降。
- DP4 的 4K 对照中，异步反向基本持平；DP8 的小幅收益不能外推到所有拓扑。
- 32K 实验中，已有约 43.37 GiB allocated 时再申请 18.55 GiB 导致 HBM OOM，通信优化不能替代显存优化。

## 当前限制

- 反向 Start/End 不是显式反向流水，收益依赖 autograd 调度。
- 已提供 fused NPU permute/unpermute；capacity limit、共享专家或 FSDP 适配仍由接入框架负责。
- NCCL 路径保留通用实现，但当前性能数据来自 Ascend HCCL。
- 跨 micro-batch FWD/BWD overlap 不属于当前实现。

性能比较必须同时报告模型、并行拓扑、batch、序列、grouped-GEMM、重计算、稳态耗时、吞吐、显存和数值一致性，不能只报告通信比例。
