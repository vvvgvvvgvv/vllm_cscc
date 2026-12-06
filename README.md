# vLLM CSCC · Qwen3.5-27B 推理服务优化

本项目参加 **2026 年全国大学生计算机系统能力大赛 · 智能计算创新设计赛（先导杯）**，赛题为 **基于国产加速卡的 Qwen 大模型推理服务优化**。

项目基于 vLLM 0.18.1 的 OpenDAS 赛题分支，在国产 DCU（`gfx936`，HIP/ROCm 6.3）上运行 Qwen3.5-27B BF16 单卡在线推理。赛题要求在首 token 时延（TTFT）和每输出 token 时延（TPOT）的 P99 满足规定门限时，提高不同输入长度下的单请求输出吞吐。

源码沿用 Apache-2.0 许可证。项目使用 vLLM 的服务框架与 Triton 内核、赛题镜像提供的 AITER unified attention，以及 PyTorch TunableOp 的 BLAS 算法选择。 [OpenDAS 基线](https://developer.sourcefind.cn/codes/OpenDAS/vllm_cscc) · [vLLM 上游](https://github.com/vllm-project/vllm) · [AITER](https://github.com/ROCm/aiter) · [LICENSE](LICENSE)

## 最终榜单成绩

**CUGBHPC-Parallel（中国地质大学（北京））在该赛题榜单排名第 51。** 榜单记录时间为 `2026-07-15 07:53:48`。

| 输入上下文 | 榜单输出吞吐（tok/s） |
| --- | ---: |
| 4–8K | 13.76 |
| 8–16K | 19.77 |
| 16–32K | 17.8 |

榜单截图中，三档吞吐右侧依次显示 `0 / 86.6539 / 0 / 13.3461`。截图未包含这些列的表头，这里按显示顺序记录原值。 [赛事官网](https://pra.xtnl.org.cn/)

## 优化实现

### GDN 输入投影融合

Qwen3.5 的 Gated Delta Network（GDN）原先对同一份 hidden states 分别执行 QKVZ 和 BA 两次线性投影。实现用 `MergedColumnParallelLinear` 将 Q、K、V、Z、B、A 按输出维打包成一次 GEMM，并通过权重加载映射把 checkpoint 参数写入对应分片。前向将输出拆回 QKV、Z、B、A，供后续卷积、状态更新和门控使用。这样每层少一次 GEMM 启动，也少一次独立的输入读取。 [投影与权重映射](vllm/model_executor/models/qwen3_5.py)

### GDN Prefill 与状态更新

当批次元数据确认只有普通 prefill 时，GDN 直接进入纯 prefill 分支，省去通用分支处理混合 token 的索引与合并。有效 token 覆盖整个缓冲区时跳过全范围切片。输出缓冲区用 `torch.empty` 分配，在路径中覆盖有效位置并按需清零 padding。

初始状态由 CPU 侧元数据判断。全部序列有历史状态时只读取缓存，全部没有时直接创建零状态，混合情况沿用逐序列掩码。HIP 路径可用匹配的 dtype 分配最终循环状态，写回时跳过相同 dtype 的转换。启动时按设备、后端、dtype 和头配置对 GDN warmup 去重，并简化预热张量初始化。 [GDN 执行路径](vllm/model_executor/models/qwen3_next.py) · [状态元数据](vllm/v1/attention/backends/gdn_attn.py) · [FLA 状态分配](vllm/model_executor/layers/fla/ops/chunk_delta_h.py)

### GDN 跨步门控

融合投影后，B、A 是行跨度为 `16480` 的 `(4096, 48)` 视图。Triton 门控算子按实际 stride 读取两组值，省去各一次 `contiguous()` 复制。每个 Triton program 处理 8 个 token 和最多 64 个 head，目标形状下从 24,576 个 program 实例减至 512 个。形状判断放在 GDN custom op 内，使编译图可以复用，其他形状恢复连续布局。该形状的回放中位数从 **0.2300 ms 降至 0.1582 ms**，两路门控输出逐元素一致。 [门控实现](vllm/model_executor/models/qwen3_next.py#L2064) · [回放脚本](tools/cscc_bench_gdn_flat_gating.py)

### A3 分页 Prefill 与 AITER 回退

A3 调整了 Triton unified attention 的 tiling。24 个 query head 共享 4 个 KV head，每组处理 6 个 query head，以 `BLOCK_M=64` 组织 query 行，并以 16 token 为一块遍历 KV。由于 `784 = 49 × 16`，每个 KV tile 只需从 block table 读取一次物理页号，再计算各 token 的页内偏移。这样可以在更大的 query tile 内复用 K/V 数据，并减少重复页表读索引。

服务在 gfx936、BF16、GQA6、head dimension 256、KV block 784 的因果纯 prefill 上启用 A3。完整 4096-token chunk 路径要求 KV 至少 8192 token，partial 路径覆盖批次总 query 长度 1024–4096 token、最多 8 条序列。服务同时检查 dtype、stride 和 attention 特性。A3 优先，符合布局的完整 chunk 可回退到 AITER，其余请求由原始 Triton 路径处理。

随机非连续 block table 的算子回放中，A3 在 4K query / 8K KV 的中位耗时由 **151.26 ms 降至 14.03 ms**，在 4K query / 16K KV 由 **351.18 ms 降至 31.75 ms**。单独测试 AITER 回退时，4K query / 4K KV、block 784 的中位耗时从 **48.13 ms 降至 38.06 ms**。三组输出均通过容差检查。 [路径选择](vllm/v1/attention/backends/triton_attn.py) · [Triton 实现](vllm/v1/attention/ops/triton_unified_attention.py) · [回放脚本](tools/cscc_bench_aiter_gqa6_prefill.py)

### Decode Attention 自适应分段

在目标布局的 3D decode attention 路径中，KV 长度小于 12,288 token 时使用 **16 段**，达到阈值时使用 **32 段**。较短上下文用较少分段控制中间结果和归约开销，长上下文用更多分段提高并行度。主 kernel 和归约 kernel 使用同一条序列的有效段数，工作区按最多 32 段预留。 [主 kernel](vllm/v1/attention/ops/triton_unified_attention.py#L492) · [归约 kernel](vllm/v1/attention/ops/triton_unified_attention.py#L821)

### 单请求 Decode GEMM 调优

比赛采用单请求并发，每个解码步经常产生 `M=1` 的 BF16 矩阵乘法。用 PyTorch TunableOp 在 gfx936 上离线扫描五个矩阵形状并保存选中的 BLAS 算法。服务读取兼容的 CSV，关闭在线搜索与未命中记录，表之外的形状沿用原生库的选择。五个形状的回放中位耗时之和从 **1.2572 ms 降至 0.9106 ms**。 [调优脚本](tools/cscc_tune_qwen35_decode_gemm.py) · [调优说明](docs/cscc_gfx936_tunableop_cache.md)

| 投影 | `N` | `K` |
| --- | ---: | ---: |
| MLP gate/up | 34816 | 5120 |
| MLP down | 5120 | 17408 |
| GDN 融合输入 | 16480 | 5120 |
| 全注意力 QKV | 14336 | 5120 |
| 注意力输出 | 5120 | 6144 |

### 运行时启用与候选筛选

赛题容器中，`env_override.py` 在模块导入早期为已验证路径设置默认开关，以适配评测平台直接调用 `vllm serve`。各路径再检查设备、形状和批次元数据。显式环境变量可以覆盖该入口的默认值。 [启动配置](vllm/env_override.py) · [环境变量说明](docs/cscc_environment_variables.md)

Wave4 GEMV 在三个 `M=1` 回放形状中比库实现慢约 10.7%–20.4%，因此未启用。Decode 标量页表读取在单请求 8K 回放里慢 2.06%，最大合成用例还触发过 ROCm VM fault，默认关闭。GDN 输出直写与 `chunk_delta_h` 长序列调优未在服务对照中测到正收益，最终撤回。 [优化与实验汇总](docs/cscc_optimization_summary.csv)

## 队内复测记录

以下是技术报告记录的目标机服务 A/B 结果。算子回放的耗时、服务对照中的吞吐和最终榜单分别来自各自的测试设置。

| 输入上下文 | 项目基线（tok/s） | 优化后（tok/s） | 吞吐提升 |
| --- | ---: | ---: | ---: |
| 4–8K | 13.19 | 17.10 | 29.64% |
| 8–16K | 9.45 | 13.58 | 43.70% |
| 16–32K | 5.44 | 11.66 | 114.34% |

同一报告记录的四项任务复测结果为 HotpotQA **77.96**、GovReport **32.51**、Retrieval Multi Point **100.00**、Aggregation Keyword Aggregation **100.00**。 [技术报告](docs/cscc_technical_report.md) · [技术报告 PDF](docs/cscc_technical_report.pdf)

## 构建与运行

在赛题 Linux 镜像或等效的 gfx936/HIP 环境中，使用目标环境提供的 Python 3.10、ROCm PyTorch、HIP 编译器、CMake 和 Ninja。提前准备 Qwen3.5-27B 模型权重，然后从仓库根目录构建并启动服务。

```bash
bash build.sh
MODEL_PATH=/absolute/path/to/Qwen3.5-27B bash run.sh
```

服务默认监听 8001 端口，使用 BF16、TP=1 和 4096 token 的批处理预算。公开源码包含 TunableOp 生成脚本，复现带调优表的结果需在匹配的目标机上生成 CSV。缺少该表时，服务沿用 PyTorch 的原生 BLAS 算法选择。 [调优表生成](docs/cscc_gfx936_tunableop_cache.md) · [构建与验证指南](SUBMISSION.md)
