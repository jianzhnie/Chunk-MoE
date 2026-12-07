# Chunk-MoE 通信优化调研与后续建议

## 结论

当前 Chunk-MoE 的前向流水方向是正确的。下一阶段不应继续增加 Chunk 数，而应优先减少调度与重排开销，再实现相邻 micro-batch 的前反向流水。PR #1833 可以保留为稳定版本，后续优化另开实验分支。

## 各框架值得借鉴的方案

| 框架 | 核心做法 | 对当前实现的启示 |
| --- | --- | --- |
| Megatron | 相邻 micro-batch 的 FWD/BWD 交替执行；拆分 dispatch、expert、combine；独立计算/通信流；延迟 wgrad | 能同时掩盖前向和反向 A2A，是下一阶段最完整的方案 |
| TorchTitan | fused dispatch、优化 permute 反向、缩窄排序数据类型、DeepEP/HybridEP | 优先减少小算子、索引和拷贝，比继续增加 Chunk 更直接 |
| MindSpeed-LLM | AllToAll overlap、FWD/BWD overlap、grouped-GEMM | 与 Megatron 方向一致，适合 Ascend，但需要完整管理流和参数生命周期 |
| DeepSpeed | 经典 MoE 使用同步 A2A；主要优化路由编码和可选 Tutel 后端 | 没有发现可直接借鉴的 Chunk 流水，说明单纯异步 A2A 并不等于完整通信掩盖 |

## Megatron：最值得参考

[Combined 1F1B](https://docs.nvidia.com/megatron-core/developer-guide/nightly/user-guide/features/moe_a2a_overlap.html) 将 MoE 层拆成：

```text
pre_dispatch_computation
        ↓
    moe_dispatch
        ↓
        mlp
        ↓
     moe_combine
```

稳态调度为：

```text
micro-batch i+1 Forward  ‖  micro-batch i Backward
```

关键不是简单调用 `async_op=True`，而是：

- 通信和计算分别提交到不同 stream。
- 用 event 明确跨流依赖。
- 将 dgrad 和 wgrad 分开，把 wgrad 作为反向通信的计算窗口。
- FSDP 按新的执行顺序显式管理 unshard/reshard。
- 使用 `record_stream` 和 autograd edge 管理跨流 Tensor 生命周期。

官方“暴露通信从 30–40% 降至 <5%”不是端到端加速比，不能直接外推。

## TorchTitan：适合先做的低成本优化

[Token Dispatcher 源码](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/common/moe/token_dispatcher.py) 有几个具体可借鉴点：

- `_PermuteRows` 自定义 autograd：前向是 gather，反向也使用逆排列 gather，避免普通索引反向产生 zeros、sort、scatter-add。
- 专家 ID 排序使用更窄的数据类型，减少排序开销。
- DeepEP/HybridEP 融合 dispatch、permute、combine，避免大量独立小算子。
- 普通 A2A 路径仍存在 DtoH，因此并没有完全消除 host 同步。

当前实现已使用 NPU fused permute，但 Chunk 元数据仍包含多次计数、索引重建和专家内排序：

- `chunk_moe/metadata.py`
- `chunk_moe/dispatch.py`
- `chunk_moe/scheduler.py`

这与 profiling 中“小算子和 Free 时间抵消通信收益”的现象一致。

## MindSpeed-LLM：方向一致，但不能只移植开关

`mindspeed_llm/core/transformer/moe/moe_layer.py:19` 接入了：

- `MoELayerOverlapAll2All`
- `MoELayerOverlapAllGather`
- `moe_fb_overlap`

`mindspeed_llm/core/transformer/transformer_block.py:172` 还说明 FB overlap 会改变重计算的接入方式。

因此它不是 MoE forward 内部的局部优化，而是涉及：

- Transformer 层拆分；
- 前反向调度；
- 重计算；
- grouped-GEMM；
- 参数和激活生命周期。

这与 Megatron 的结论一致：不能只把当前 `AsyncAllToAllStart.backward()` 中的 `work.wait()` 延后。

## DeepSpeed：没有现成的 Chunk-MoE 可直接照搬

[DeepSpeed MoE 源码](https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/moe/sharded_moe.py) 的 `_AllToAll` 前后向仍直接执行同步集合通信。近期优化更多集中在路由编码、避免重复 host 同步和 Tutel 后端。

所以 DeepSpeed 对当前任务的主要参考价值是：**减少路由元数据操作和同步，而不是流水调度。**

## 建议的实施顺序

### 第一阶段：降低 Chunk 固定开销

优先做不改变调度语义的小规模实验：

1. 为专家内 token 重排增加逆排列 gather 反向，避免通用 index backward。
2. 在 Ascend 上对比 `float32 / int32 / int16 / uint8` 排序键，选择正确且最快的类型，不能直接照搬 CUDA 结论。
3. 合并 Chunk 元数据构造中的重复 `arange`、索引映射和小算子。
4. 检查专家输出是否可以直接写入 combine 通信 buffer，去掉多余 `.contiguous()` 拷贝。
5. 用相同 profiling 方法确认减少的是实际算子时间，而不只是 Python 时间。

这部分风险较低，但预期是增量收益。

### 第二阶段：实现反向 Chunk 流水

在现有 N=2 前向流水基础上，为反向建立显式调度：

```text
combine_grad launch
    → 另一个 Chunk 的 expert backward
    → combine_grad wait
    → dispatch_grad launch
    → 另一个 Chunk 的 expert backward
    → dispatch_grad wait
```

必须同时处理：

- 通信输入、输出 buffer 持有到 `wait()`；
- 跨 stream event；
- expert 参数在通信完成前不能 reshard；
- FSDP 梯度归约的生命周期；
- 多个未完成 autograd 节点的顺序。

此前简单延迟 FSDP 等待导致 NaN，正说明这些依赖不能省略。

### 第三阶段：相邻 micro-batch FWD/BWD overlap

这是潜在收益最大的方案，但工程量也最大。建议单独设计和提交，不直接塞进当前 PR。

当前 micro-batch=1 时没有可配对的 micro-batch，因此验证至少需要两个 micro-batch。可以从已有 8K、micro=2 配置开始，而不是直接挑战 16K 或更大 batch。

## 对收益的预期

- **4K**：当前已有约 10% 收益，继续减少小算子和补齐反向流水仍可能提升。
- **8K**：通信掩盖空间变小，需要 trace 判断剩余暴露通信。
- **16K**：当前基本持平，说明 grouped-GEMM 和整体计算已占主导。即使完全隐藏 A2A，也未必有明显端到端收益。
- **32K/64K**：当前首先受 HBM 限制，不是通信调度问题。

因此，下一步最合理的是：**先做第一阶段的低开销优化，同时单独原型验证反向流水；只有在 profiling 证明反向 A2A 占明显比例后，再投入完整 Combined 1F1B。**

第一阶段的元数据开销优化及单节点端到端结果见 [Qwen3-30B-A3B 单节点验证报告](results.md)。优化后的 N=2 相比原 N=2 在 4K、8K、16K 分别再降低 0.77%、1.28%、1.47% 的稳态步耗时；32K 三种配置均因 HBM 不足退出。
