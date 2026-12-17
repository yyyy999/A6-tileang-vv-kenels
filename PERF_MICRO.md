# perf_micro · 14 个独立 AIV 用例

用尽量少的输入触发需要研究的调度、访存和计算路径。保留上游 JIT、硬件核数、编译选项和张量布局。**适合对照相同工作量下的 AIV 行为，不能用来推断整模型吞吐、饱和带宽或各算子在模型中的耗时占比。** 原来的 small 和 minimum 仍用于最低成本的功能验证。

## 如何复现

在仓库根目录执行。上板要求 Ascend 950、56 个 AIV、匹配的 CANN 和 Ascend 版 TileLang。指定一张空闲卡为逻辑设备 0。每次使用新目录。

```bash
python perf_micro.py --list
export TILELANG_DEFAULT_TARGET=ascend
python perf_micro.py D37 --out runs/d37-check
python perf_micro.py --mode event --out runs/events
python profile_micro.py --out runs/perf-01
python profile_micro.py --audit --out runs/perf-01
```

前两种上板命令可单独执行。完整采集只需运行 `profile_micro.py`，会先做精度检查和 Event 计时，再用 `msprof op` 采三轮。可在命令中加入 ID，如 `python profile_micro.py D00 T27 --out runs/pair`，审计时传同一组 ID 和轮数。离线审计只读取实测记录，重新生成两张 CSV。默认校验输入、源码、生成代码和采样完整性。采集失败会报错并保留已经写出的日志和记录。

## 选形依据

[perf_micro.py](perf_micro.py) 的 CASES 覆盖 [cases.py](cases.py) 中的部分特化参数。输入在 CPU 上逐项生成，逐算子重置种子 1217。完整参数、每个张量的 dtype、shape、stride 和初始字节 SHA-256 见 [输入清单](perf_micro_inputs.json)。ID 链接指向原仓库固定版本。

| ID | 算子 | 主输入 | 选择这一规模的原因 | 主要校验 |
|---|---|---|---|---|
| [D15](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/fused_sample.py#L94) | fused_sample | 1 × 16384 | 两个 8192 采样块。top_p=0.9、top_k=16，两个块都有候选，K 先约束保留集。关闭拒绝采样 | 全行 logprobs 和采样 ID 所属集合 |
| [T22](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_big_fuse_asc.py#L52) | mhc_pre_big_fuse_fwd | 16 × 4 × 512 | 一个完整 16 token 块、两个 256 隐维块、2 个 split 和 4 轮 Sinkhorn。保留融合过程及隐维循环 | post、comb、layer_input |
| [D45](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py#L25) | store_kv_cache | 64 × 512，缓存 2 × 64 × 528 | V41 FP8，simt_store=True。两个 32 行 tile，首块写 0…31，次块写 64、66…126。同一调用包含连续 DMA 和离散 SIMT 写 | 按槽解码 E4M3 与 UE8M0，未写槽保持不变 |
| [T30](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/moe_topk_gate_forward_asc.py#L14) | moe_topk_gate_forward | 112 × 128，K=4 | 每核行数由 ceil(N/56) 决定。112 使每核处理两行，保留双向量打分、warp 选取和归一化。关闭可选路由掩码及映射 | 专家集合和对应归一化权重 |
| [D37](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/random_sampling.py#L544) | rejection_sampling | 2 × 4096 | acc_slots=2048，两个候选槽。两行草稿均为 17，目标分别集中于 17 与 3073，保证第一行接受、第二行拒绝且跨槽重采样 | 精确输出 [17, 3073] |
| [D00](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/candidate_blocks.py#L9) | candidate_block_max | 65 × 512，块长 16 | 65 行刚好需要两个准备核。前 64 行各 32 个块，末行长度 243，触发尾块及第二轮分派。未覆盖单行超过 16384 的拆分 | 各行有效块数及所有有效块最大值，末块强制 +∞ |
| [T01](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_gate_bwd_asc.py#L9) | engram_gate_bwd | 57 × 4 × 256 | 56 核完成首轮后，0 号核二次累加。每头 4 个 64 元素分段，保留两个累加器。关闭图像掩码及 value norm | grad_x、grad_kv 和各核 grad_w_partial |
| [D29](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_cp_mirror.py#L418) | yoco_cp_boundary_fused | Q=K=[512,512]，保留 [256,256] | CP=2、压缩比 2、rank=0。512 个逆索引填满一个 tile，两个 rank 各贡献 256 个。保留跨核同步、前缀及分段查找 | 三行前缀、正向和逆向索引 |
| [T37](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/norm_forward_asc.py#L33) | norm_forward | 1 × 16 × 1024 | 16 行 BF16 刚好填满 32 KiB 输入 tile。带权重、RSTD、BF16 和每 32 列一组的 FP8 输出，关闭 residual | RSTD、BF16、E4M3 重建 |
| [D16](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/fused_transform.py#L27) | fused_norm_rope_cast_store_kvcache | 4 × 128，1 头 | 64 维 RoPE、4 组 scale，打开 store_cache，按上游小批量配置每次处理 1 行，3 级流水，写入槽 1、3、7、11 | BF16 旋转、量化重建、分离式缓存全部字节 |
| [D43](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/state_cache.py#L73) | select_state_slice | 缓存 2 × 64 × 1024，输出 2 × 32 × 1024 | 64 个 1 KiB 搬运任务，last_hit_position=73 触发环形回绕和第二轮。无 VF | 全部输出字节 |
| [T00](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_fused_weight_asc.py#L9) | engram_fused_weight | 4 × 512 | 每头两个 256 元素块，每块 4 段 FP32 乘法，保留 BF16 读和 FP32 写 | 全部乘积 |
| [T42](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/per_token_cast_asc.py#L13) | per_token_cast | 32 × 512 | 填满一个 32 × 512 tile。BF16 输入，每行 16 个独立缩放组，输出 E4M3 和 FP32 scale | E4M3 重建 |
| [T27](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/sinkhorn_asc.py#L28) | mhc_sinkhorn_fwd | 4 × 4 × 4 | 4 个 4 × 4 矩阵刚好填满 64 个 FP32 lane，保留 4 轮行列归一化 | 全部结果 |

D15 和 D37 是受控分布，适合确定分支。D45 两条路径的单独耗时不能从一次整体 Task Duration 中分解。D16 的 3 级流水是编译配置，此小批量不会形成单核多轮稳态。量化重建、采样集合均为性质检查，未证明量化编码逐比特唯一或随机分布一致。

## 如何和后续仿真对照

- 每次先核对输入清单、实际激活的分支、核数和每核分工。记录仿真器版本、编译器 SHA、生成代码和缓存条件。更换核数时 T30 每核行数、T01 累加次数和 D00 调度可能变化。
- `summary.csv` 每个设备 kernel 一行。D00 有准备和归约两个 kernel，必须保留两行。用 `samples.csv` 找回每轮对应的原始 CSV。用例 JSON 和 ASC 位于 `event/`，每轮 `pmuN/check/` 再做一次输出校验。
- 首选比较相同 block 的 `PipeUtilization.csv` 中的 `aiv_total_cycles`。汇总列 `peak_cycles_median` 先在单次任务内取所有 AIV block 的最大值，再跨轮取中位数。它描述最慢 block，包含其等待时间。小 shape 下很多核空转，全核均值会稀释有效工作。仿真仅取一个核时，要找同一任务、同一 block，尤其是 D37 的接受和拒绝、D45 的连续和离散写。
- `vec/scalar/mte2/mte3_ratio` 取当轮最大周期 block 的占比。流水可能重叠，不能相加当作总时长。SIMT 路径也不能只看 vec_ratio。若最大值跨轮变化，回看逐轮 peak_block 和采样范围。
- `OpBasicInfo.csv` 中的 Task Duration 是设备任务耗时，单位 µs。另记 Current Freq 和 Rated Freq。每轮由 msprof op 预热 5 次，kernel replay，未锁频、未主动刷 L2。msprof 的不同计数器可能来自不同回放。
- Event 是单独运行的批量调用时间。先预热 5 次，再计 9 组，每组 20 次调用除以 20，包含调度间隙及框架发射影响。D00 的 Event 同时覆盖两个任务。Event 和 Task Duration 都不直接换算成实测 AIV 周期。
