# vLLM CSCC · Qwen3.5-27B 推理服务优化

本项目参加 **2026 年全国大学生计算机系统能力大赛 · 智能计算创新设计赛（先导杯）**，赛题为 **基于国产加速卡的 Qwen 大模型推理服务优化**。

项目基于 vLLM 0.18.1 的 OpenDAS 赛题分支，在国产 DCU（`gfx936`，HIP/ROCm 6.3）上运行 Qwen3.5-27B BF16 单卡在线推理。赛题要求在首 token 时延（TTFT）和每输出 token 时延（TPOT）的 P99 满足规定门限时，提高不同输入长度下的单请求输出吞吐。

源码沿用 Apache-2.0 许可证。项目使用 vLLM 的服务框架与 Triton 内核、赛题镜像提供的 AITER unified attention，以及 PyTorch TunableOp 的 BLAS 算法选择。 [OpenDAS 基线](https://developer.sourcefind.cn/codes/OpenDAS/vllm_cscc) · [vLLM 上游](https://github.com/vllm-project/vllm) · [AITER](https://github.com/ROCm/aiter) · [LICENSE](LICENSE)

## 实现内容

| 模块 | 修改及目的 |
| --- | --- |
| GDN | 将 QKVZ 和 BA 投影合并成一次 GEMM。纯 prefill 根据元数据跳过多余切片、掩码和初始化，特定形状直接从跨步视图读取 gating 输入。 |
| Prefill attention | 针对 BF16、GQA6、head dimension 256 和 KV block 784，实现 A3 paged attention。符合各自条件时按 A3、AITER、原始 Triton 路径的顺序选择。 |
| Decode attention | 根据实际 KV 长度选用 16 或 32 个 split-softmax 分段，平衡 GPU 并行度和归约开销。 |
| 单请求 Decode GEMM | 在目标硬件上为五种 `M=1` 矩阵形状离线选择 BLAS 算法，服务可读取匹配当前运行时的 TunableOp 表。 |

实现沿用赛题提供的模型权重、分词器、生成配置和请求调度。算子回放覆盖了随机非连续 KV block table，并比较输出误差、耗时中位数及 P95。 [技术报告](docs/cscc_technical_report.md) · [优化与实验汇总](docs/cscc_optimization_summary.csv)

## 目标机测试结果

下表为队内技术报告记录的单请求服务输出吞吐对比，使用比赛目标机与三档上下文测试。

| 输入上下文 | 项目基线（tok/s） | 优化后（tok/s） | 吞吐提升 |
| --- | ---: | ---: | ---: |
| 4–8K | 13.19 | 17.10 | 29.64% |
| 8–16K | 9.45 | 13.58 | 43.70% |
| 16–32K | 5.44 | 11.66 | 114.34% |

同一报告记录的四项任务评测结果为 HotpotQA **77.96**、GovReport **32.51**、Retrieval Multi Point **100.00**、Aggregation Keyword Aggregation **100.00**。 [技术报告 PDF](docs/cscc_technical_report.pdf)

## 构建与运行

在赛题 Linux 镜像或等效的 gfx936/HIP 环境中，使用目标环境提供的 Python 3.10、ROCm PyTorch、HIP 编译器、CMake 和 Ninja。提前准备 Qwen3.5-27B 模型权重，然后从仓库根目录构建并启动服务。

```bash
bash build.sh
MODEL_PATH=/absolute/path/to/Qwen3.5-27B bash run.sh
```

服务默认监听 8001 端口，使用 BF16、TP=1 和 4096 token 的批处理预算。公开源码包含 TunableOp 生成脚本，复现带调优表的结果需在匹配的目标机上生成 CSV。缺少该表时，服务沿用 PyTorch 的原生 BLAS 算法选择。 [调优表生成](docs/cscc_gfx936_tunableop_cache.md) · [构建与验证指南](SUBMISSION.md)

## 源码导读

- 模型与 GDN 执行路径见 [qwen3_5.py](vllm/model_executor/models/qwen3_5.py) 和 [qwen3_next.py](vllm/model_executor/models/qwen3_next.py)。
- Attention 路径选择和 Triton 实现见 [triton_attn.py](vllm/v1/attention/backends/triton_attn.py) 和 [triton_unified_attention.py](vllm/v1/attention/ops/triton_unified_attention.py)。
- 运行时开关、适用条件和回退方式见 [环境变量文档](docs/cscc_environment_variables.md)。
- 算子回放与调优脚本位于 [tools/](tools/)。
