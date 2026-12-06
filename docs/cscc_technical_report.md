# 基于 gfx936 加速卡的 Qwen3.5-27B 推理服务优化技术报告

## 1. 摘要

本项目面向国产加速卡环境中的 Qwen3.5-27B BF16 推理服务，在不修改模型权重、
分词器、采样语义、评测请求、调度策略和输出内容的前提下，对 vLLM 的 Gated
Delta Network（GDN）、全注意力 prefill、decode attention 和单请求 decode GEMM
进行了目标平台优化。

方案采用“算子回放验证、严格形状门控、服务级吞吐复核、完整准确率复核”的技术
路线。所有目标相关实现均保留原始路径作为回退；若设备、数据类型、模型头配置、
KV cache 布局或元数据不满足条件，则执行原始 vLLM 实现。

在目标 gfx936/HIP 环境中，最近一次完整的三档稳定服务结果由
`13.19 / 9.45 / 5.44 tok/s` 提升至 `17.10 / 13.58 / 11.66 tok/s`，对应提升
`29.64% / 43.70% / 114.34%`。最近一次完整准确率结果为 HotpotQA 77.96、
GovReport 32.51、Retrieval 100、Aggregation 100。

## 2. 问题分析

### 2.1 模型与硬件特征

Qwen3.5-27B 是 GDN 与全注意力交替的混合架构。目标配置具有以下特征：

- BF16，tensor parallel size 1；
- 隐藏维度 5120；
- 全注意力为 24 个 query heads、4 个 KV heads、head size 256，即 GQA6；
- 服务使用 block size 784 的混合 KV cache；
- `max-num-batched-tokens=4096`，因此长输入会以 4096 token chunk 执行；
- 吞吐评测中既存在长 prefill，也存在大量 M=1 或较小 M 的 decode GEMM。

### 2.2 初始瓶颈

通过服务日志、算子回放和逐路径检查，主要瓶颈归纳如下：

1. GDN 输入原本使用 QKVZ 与 BA 两次投影，增加一次 GEMM 启动及权重读取；
2. GDN 通用路径在纯 prefill 下仍执行切片、状态掩码、合并和重复 warmup；
3. 4096-token fused projection 产生 A/B 跨步视图，原实现先复制为 contiguous，
   随后以大量极小 Triton program 计算 gating；
4. 原始 unified attention 在 gfx936、head256、GQA6 长 prefill 上耗时较高；
5. decode split-softmax 的固定 segment 数不能同时适配 4K 与 32K KV；
6. 单请求 decode GEMM 对 vendor BLAS 算法选择高度敏感，默认选择并非所有固定
   shape 的最优解。

## 3. 优化原则与技术路线

项目遵循以下原则：

- 不修改 scheduler、请求到达顺序、batch 形成方式或 KV 分配策略；
- 不识别数据集名称、prompt 文本或答案模式；
- 不跳过模型层、token、KV block、状态更新或输出计算；
- 不改变模型权重、精度类型、采样参数和 chat template；
- 每项优化必须具有清晰的形状/平台 gate，并保留原始回退；
- 性能回放必须同时检查 `close`、`finite`、均值/最大误差和前后基准漂移；
- 服务结果和完整准确率优先于单个 kernel 的理论收益。

整体路线为：

1. 先消除 GDN 图内冗余和内存操作；
2. 再优化长 prefill 的 GQA6 paged attention；
3. 根据 KV 长度调整 decode attention 分段；
4. 使用目标机自身 TunableOp 搜索单请求固定 GEMM shape；
5. 最后组合运行并做准确率、吞吐率和运行时来源检查。

## 4. 关键优化实现

### 4.1 融合 Qwen3.5 GDN 输入投影

在 `vllm/model_executor/models/qwen3_5.py` 中，将 QKVZ 与 BA 权重通过
`MergedColumnParallelLinear` 的 stacked parameter mapping 装载到 QKVZBA packed
参数。前向阶段执行一次 packed linear，再按原布局 split 为 QKV、Z、B、A。

该优化保持 checkpoint 中各参数的数值和排列关系，仅改变运行时 GEMM 的组合方式，
减少一次 GEMM 调用、一次 activation 往返和重复权重流量。

### 4.2 GDN 纯 prefill 与状态 fast path

在 `qwen3_next.py` 和 `chunk_delta_h.py` 中实现以下严格分支：

- 相同 shape/device/dtype 的 warmup 只执行一次；
- warmup 使用轻量初始化，且 warmup 输出不进入推理；
- metadata 证明 batch 为纯 prefill 时，跳过 speculative/decode 通用分支；
- `num_actual_tokens` 覆盖完整 buffer 时，跳过完整范围 slice；
- initial state 全真时直接 gather，全假时直接创建零状态，混合情况保留原路径；
- recurrent state dtype 已匹配时跳过 no-op cast；
- core output 使用 `empty`，并保证所有有效位置被覆写、padding 位置显式清零。

这些分支均依赖已有元数据，而不是读取输入内容。

### 4.3 4096-token stride-aware GDN gating

融合投影的 B/A 为 shape `(4096, 48)`、row stride 16480 的视图。原路径执行两次
contiguous copy，再按每 8 个 head 启动约 24576 个小 program。

新实现将动态 shape 判断移动到 `gdn_attention_core` custom-op 的 eager 边界，避免
Torch Dynamo 将动态 token 维度特化为 4096。只有精确命中 `(4096, 48)` 且
innermost stride 为 1 时，才保留跨步视图并执行二维 token/head kernel；其他 shape
在 custom-op 内恢复 contiguous，与原语义一致。

回放结果：

| 指标 | 原路径 | 新路径 |
|---|---:|---:|
| Median | 0.2300 ms | 0.1582 ms |
| P95 | 约 0.2439 ms | 0.1709 ms |
| Median 提升 | - | 31.21% |
| G 输出误差 | - | exact |
| Beta 输出误差 | - | exact |

### 4.4 A3 paged GQA6 prefill

在 `triton_unified_attention.py` 中增加面向 gfx936、BF16、head256、GQA6、block784
的 A3 prefill variant。主要变化包括：

- 使用匹配 GQA6 的 query grouping 与 BLOCK_M/BLOCK_Q；
- 以 16-token tile 访问 block784 KV cache；
- 当 tile 与 cache block 对齐时，每个 tile 只加载一次物理 block id；
- 使用 4 warps、2 stages 的目标机回放赢家；
- 支持随机非连续 block table；
- 长 prefill、partial prefill 和多请求纯 prefill 共享同一数值实现。

服务 gate 要求总 query token 为 1024-4096、最多 8 个纯 prefill 序列，且排除
sliding window、ALiBi、sink、softcap、输出量化和混合 decode batch。

典型回放：

| Query/KV | 原 Triton | AITER | A3 | A3 vs 原始 |
|---|---:|---:|---:|---:|
| 4K/8K | 151.26 ms | 75.52 ms | 14.03 ms | 90.72% |
| 4K/16K | 351.18 ms | 150.85 ms | 31.75 ms | 90.96% |

两组随机非连续 block-table 回放均 `close=True`、`finite=True`。

### 4.5 AITER 严格 fallback

目标容器已提供 AITER unified attention。项目没有打开全局 AITER 开关，而是在
`triton_attn.py` 中仅为同一 BF16 GQA6 shape family 装载函数引用。A3 优先；A3
关闭或不命中时才可能进入 AITER；所有其他模型和 attention 功能保持原 backend。

4K/4K 回放中，AITER median 从 48.90 ms 降至 36.36 ms，提升 25.50%，输出
`close=True`。

### 4.6 Decode adaptive segments

3D decode attention 将 KV 划分为多个 softmax segments。固定 segment 数在短 KV
和长 KV 上的 launch/工作量平衡不同。最终策略为：

- KV 小于 12288：16 segments；
- KV 大于等于 12288：32 segments。

该策略只在 gfx936、BF16、Hq24/Hkv4/D256、block784 下启用。reduce kernel 使用与
主 kernel 相同的实际 segment 数，其他 shape 保持原始固定配置。

项目还实现并回放了 scalar block-table decode 候选。15 个完成组合全部数值一致，
聚合提升 10.06%，但 batch1/8K 出现 -2.06% 小幅回退，最大 synthetic allocation
触发目标 ROCm VM fault。因此该候选保留为默认关闭的可审计实验，不进入最终服务。

### 4.7 目标机 TunableOp M=1 表

`tools/cscc_tune_qwen35_decode_gemm.py` 使用随机 BF16 输入，在目标机上对五个 TP=1
固定 linear shape 调用 PyTorch TunableOp。最终 CSV 只有五条 M=1 记录：

- MLP gate/up: N34816 K5120；
- MLP down: N5120 K17408；
- GDN fused input: N16480 K5120；
- Full-attention QKV: N14336 K5120；
- Attention output: N5120 K6144。

目标机 validator 会检查 PyTorch、HIP、BLAS 和架构。服务中关闭在线 tuning 和
untuned-shape recording，CSV 中不存在的 shape 使用原生算法。

| M=1 汇总 | Median sum |
|---|---:|
| Native | 1.2572 ms |
| TunableOp cache | 0.9106 ms |
| 提升 | 27.57% |

M=8-64 未写入表，回放观察到启用机制本身约 0.83% 的总开销；正式评测 request
concurrency 为 1，M=1 收益明显高于这部分固定开销，因此最终保留五行 M=1 表。

## 5. 实验设计

### 5.1 算子回放

算子回放工具位于 `tools/cscc_bench_*.py`，统一采用：

- gfx936/HIP 硬件检查；
- BF16 随机输入和固定 seed；
- warmup 后 HIP event 计时；
- baseline-before / candidate / baseline-after，降低频率漂移影响；
- median、P95、min、max；
- `torch.allclose`、finite、mean/max absolute error；
- attention 使用随机非连续 block table；
- 回放日志明确标注“非官方 benchmark”。

### 5.2 服务测试

服务固定配置：

```text
dtype=bfloat16
tensor_parallel_size=1
max_num_seqs=128
max_num_batched_tokens=4096
gpu_memory_utilization=0.95
enable_thinking=false
```

吞吐测试覆盖 4-8K、8-16K、16-32K 三档。每次测试前确认服务进程实际环境变量、
安装模块来源和 attention 函数签名，防止容器重建后出现源码/安装包版本不一致。

### 5.3 准确率测试

准确率覆盖 HotpotQA、GovReport、Retrieval Multi Point 和 Aggregation Keyword
Aggregation。性能候选只有在算子数值通过后才进入服务，最终仍执行完整任务复核。

## 6. 结果与贡献分析

### 6.1 稳定服务吞吐

以下为目标机上最近一次完整三档稳定结果：

| Context bucket | Baseline tok/s | Optimized tok/s | Improvement |
|---|---:|---:|---:|
| 4-8K | 13.19 | 17.10 | 29.64% |
| 8-16K | 9.45 | 13.58 | 43.70% |
| 16-32K | 5.44 | 11.66 | 114.34% |

长上下文提升更大，与 A3/AITER prefill 和 KV-length-aware attention 的优化目标一致。
4-8K 中 decode 占比更高，M=1 TunableOp 与 GDN 路径更关键。

### 6.2 准确率

| Dataset | Metric | Result |
|---|---|---:|
| hotpotqa | score | 77.96 |
| gov_report | score | 32.51 |
| retrieval_multi_point | accuracy | 100.00 |
| aggregation_keyword_aggregation | accuracy | 100.00 |

不同运行的 GovReport 曾出现 32.36-32.71 的生成评测波动，最终采用最近一次完整结果
32.51。检索和聚合保持 100，HotpotQA 保持 77.96。

### 6.3 各优化贡献边界

- A3、AITER、GDN strided gating 和 TunableOp 有独立算子 A/B 数据；
- GDN 输入融合、状态 fast path 和 adaptive segments 主要以组合服务结果验证，未将
  组合收益错误归因到单个开关；
- decode scalar 和 Wave4 GEMV 虽有实验代码或日志，但由于稳定性/性能门槛未进入
  最终服务；
- 完整汇总见 `docs/cscc_optimization_summary.csv`。

## 7. 可复现构建与运行

提交提供以下入口：

```bash
bash build.sh
MODEL_PATH=/path/to/Qwen3.5-27B bash run.sh
```

`build.sh` 在目标容器使用当前 HIP compiler 从源码生成 wheel，不从提交包读取 wheel
或 `.so`。`run.sh` 加载 `scripts/cscc_env.sh`，所有自定义变量、值、作用和回退均记录
在 `docs/cscc_environment_variables.md`。

目标机生成的 TunableOp CSV 放在 `artifacts/`。它是 runtime algorithm selection
数据而非预编译库，且不包含模型或评测数据。打包脚本在缺少 CSV 时拒绝生成最终包。

## 8. 合规性与结论

本方案只优化模型算子、内存访问、目标 shape dispatch 和目标机 BLAS 选择。方案不
修改 scheduler，不识别 benchmark bucket 或数据集内容，不缓存答案，不改变输出
token，不跳过模型计算，不携带预编译库。

实验表明，对混合 GDN/全注意力模型，收益不能由单一 kernel 解释。通过 GDN 图内
冗余消除、GQA6 paged prefill、KV-aware decode 和 M=1 GEMM 选择的组合，可以在保持
准确率的同时显著改善三档吞吐，尤其是 16-32K 长上下文。
