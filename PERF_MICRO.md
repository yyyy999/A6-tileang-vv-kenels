# perf_micro · 14 个独立 AIV 用例

用尽量少的输入触发需要研究的调度、访存和计算路径。保留上游 JIT、硬件核数、编译选项和张量布局。**适合对照相同工作量下的 AIV 行为，不能用来推断整模型吞吐、饱和带宽或各算子在模型中的耗时占比。** 原来的 small 和 minimum 仍用于最低成本的功能验证。

## A5 实测结果 · 2026-12-17

**14 个入口通过校验，共 15 个设备任务。** 每轮 cycles 取该任务所有 block 中最大的硬件计数器值 `aiv_total_cycles`。只有两轮有效采样，适合作为初步对照。

- **Task Duration（µs）** 衡量单个设备任务，包含设备调度、执行和完成响应。粗体为第 1、3 轮的中位数，下一行按轮次列出两次实测值，点击各自的数值可查看 `msprof op` 的原始 `OpBasicInfo` CSV。中位数用未舍入的原值计算。
- **Event（µs/次）** 衡量连续调用时平均每次花费的时间。点击数值可查看 JSON 中的 `event_median_us`。预热 5 次后，用 `torch.npu.Event` 计时 9 组，每组连续调用 20 次。`event_us` 保存每组总耗时除以 20 的结果，表中取这 9 个值的中位数。
- 两项时间来自独立采集。Event 可能包含设备等待主机下发的空隙，两列相减无法直接得到主机开销。**D00** 的一次调用包含准备和归约两个任务，Event 只列一次，覆盖两个阶段。

[逐 block 周期](evidence/perf_micro/blocks.csv) · [每轮任务及原始文件路径](evidence/perf_micro/samples.csv) · [汇总与流水占比](evidence/perf_micro/summary.csv) · [采样选择](evidence/perf_micro/selection.json)

| 入口 | 主输入 | 第 1 轮 cycles | 第 3 轮 cycles | Task Duration (µs)<br>中位数及第 1 / 3 轮 | Event (µs/次)<br>中位数 | 最慢 block（1 / 3） |
|---|---|---:|---:|---:|---:|---:|
| D15 | 1 × 16384 | 56,316 | 57,813 | **35.178**<br>[34.711](evidence/perf_micro/pmu1/OPPROF_20261217195713_KMUXRWJGMVVNGHNT/device4/_fused_sample_kernel/0/OpBasicInfo_20261217195751251.csv) / [35.645](evidence/perf_micro/pmu3/OPPROF_20261217200515_HCBNJBFRDABQRALS/device4/_fused_sample_kernel/0/OpBasicInfo_20261217200542197.csv) | [33.809](evidence/perf_micro/event/D15.json) | 0 / 0 |
| D29 | Q=K=[512,512]，保留 [256,256] | 24,343 | 23,641 | **15.134**<br>[15.341](evidence/perf_micro/pmu1/OPPROF_20261217195713_KMUXRWJGMVVNGHNT/device4/_yoco_cp_boundary_fused_kernel/0/OpBasicInfo_20261217195751316.csv) / [14.927](evidence/perf_micro/pmu3/OPPROF_20261217200515_HCBNJBFRDABQRALS/device4/_yoco_cp_boundary_fused_kernel/0/OpBasicInfo_20261217200542263.csv) | [14.005](evidence/perf_micro/event/D29.json) | 0 / 0 |
| D37 | 2 × 4096 | 17,971 | 17,405 | **11.312**<br>[11.475](evidence/perf_micro/pmu1/OPPROF_20261217195713_KMUXRWJGMVVNGHNT/device4/_rejection_sampling_kernel/0/OpBasicInfo_20261217195751267.csv) / [11.149](evidence/perf_micro/pmu3/OPPROF_20261217200515_HCBNJBFRDABQRALS/device4/_rejection_sampling_kernel/0/OpBasicInfo_20261217200542213.csv) | [10.711](evidence/perf_micro/event/D37.json) | 1 / 1 |
| D45 | 64 × 512，缓存 2 × 64 × 528 | 9,147 | 9,978 | **6.392**<br>[6.133](evidence/perf_micro/pmu1/OPPROF_20261217195713_KMUXRWJGMVVNGHNT/device4/_store_kv_cache_kernel/0/OpBasicInfo_20261217195751300.csv) / [6.652](evidence/perf_micro/pmu3/OPPROF_20261217200515_HCBNJBFRDABQRALS/device4/_store_kv_cache_kernel/0/OpBasicInfo_20261217200542246.csv) | [9.363](evidence/perf_micro/event/D45.json) | 1 / 1 |
| T01 | 57 × 4 × 256 | 9,253 | 9,014 | **6.128**<br>[6.196](evidence/perf_micro/pmu1/OPPROF_20261217195713_KMUXRWJGMVVNGHNT/device4/engram_gate_bwd_kernel_asc_kernel/0/OpBasicInfo_20261217195751348.csv) / [6.061](evidence/perf_micro/pmu3/OPPROF_20261217200515_HCBNJBFRDABQRALS/device4/engram_gate_bwd_kernel_asc_kernel/0/OpBasicInfo_20261217200542296.csv) | [12.908](evidence/perf_micro/event/T01.json) | 0 / 0 |
| T22 | 16 × 4 × 512 | 8,274 | 7,278 | **5.306**<br>[5.605](evidence/perf_micro/pmu1/OPPROF_20261217195713_KMUXRWJGMVVNGHNT/device4/mhc_pre_big_fuse_fwd_asc_kernel/0/OpBasicInfo_20261217195751364.csv) / [5.008](evidence/perf_micro/pmu3/OPPROF_20261217200515_HCBNJBFRDABQRALS/device4/mhc_pre_big_fuse_fwd_asc_kernel/0/OpBasicInfo_20261217200542313.csv) | [13.672](evidence/perf_micro/event/T22.json) | 0 / 0 |
| T37 | 1 × 16 × 1024 | 6,111 | 7,755 | **4.798**<br>[4.295](evidence/perf_micro/pmu1/OPPROF_20261217195713_KMUXRWJGMVVNGHNT/device4/norm_forward_kernel_kernel/0/OpBasicInfo_20261217195751413.csv) / [5.301](evidence/perf_micro/pmu3/OPPROF_20261217200515_HCBNJBFRDABQRALS/device4/norm_forward_kernel_kernel/0/OpBasicInfo_20261217200542363.csv) | [11.067](evidence/perf_micro/event/T37.json) | 0 / 0 |
| T30 | 112 × 128，K=4 | 6,423 | 7,259 | **4.829**<br>[4.579](evidence/perf_micro/pmu1/OPPROF_20261217195713_KMUXRWJGMVVNGHNT/device4/moe_topk_gate_forward_kernel_asc_kernel/0/OpBasicInfo_20261217195751397.csv) / [5.080](evidence/perf_micro/pmu3/OPPROF_20261217200515_HCBNJBFRDABQRALS/device4/moe_topk_gate_forward_kernel_asc_kernel/0/OpBasicInfo_20261217200542346.csv) | [13.507](evidence/perf_micro/event/T30.json) | 46 / 47 |
| D00 归约 | 65 × 512，块长 16 | 6,043 | 5,188 | **4.032**<br>[4.253](evidence/perf_micro/pmu1/OPPROF_20261217195713_KMUXRWJGMVVNGHNT/device4/_candidate_block_max_kernel_1/0/OpBasicInfo_20261217195751217.csv) / [3.812](evidence/perf_micro/pmu3/OPPROF_20261217200515_HCBNJBFRDABQRALS/device4/_candidate_block_max_kernel_1/0/OpBasicInfo_20261217200542163.csv) | [32.567](evidence/perf_micro/event/D00.json)<br>两阶段合计 | 4 / 38 |
| D00 准备 | 65 × 512，块长 16 | 4,769 | 5,491 | **3.855**<br>[3.628](evidence/perf_micro/pmu1/OPPROF_20261217195713_KMUXRWJGMVVNGHNT/device4/_candidate_block_max_kernel/0/OpBasicInfo_20261217195751208.csv) / [4.082](evidence/perf_micro/pmu3/OPPROF_20261217200515_HCBNJBFRDABQRALS/device4/_candidate_block_max_kernel/0/OpBasicInfo_20261217200542152.csv) | 同上 | 1 / 1 |
| T42 | 32 × 512 | 4,702 | 4,945 | **3.514**<br>[3.433](evidence/perf_micro/pmu1/OPPROF_20261217195713_KMUXRWJGMVVNGHNT/device4/per_token_cast_kernel_kernel/0/OpBasicInfo_20261217195751429.csv) / [3.596](evidence/perf_micro/pmu3/OPPROF_20261217200515_HCBNJBFRDABQRALS/device4/per_token_cast_kernel_kernel/0/OpBasicInfo_20261217200542380.csv) | [9.584](evidence/perf_micro/event/T42.json) | 0 / 0 |
| D16 | 4 × 128，1 头 | 4,336 | 4,424 | **3.280**<br>[3.211](evidence/perf_micro/pmu1/OPPROF_20261217195713_KMUXRWJGMVVNGHNT/device4/_fused_norm_rope_cast_store_kvcache_kernel/0/OpBasicInfo_20261217195751235.csv) / [3.350](evidence/perf_micro/pmu3/OPPROF_20261217200515_HCBNJBFRDABQRALS/device4/_fused_norm_rope_cast_store_kvcache_kernel/0/OpBasicInfo_20261217200542180.csv) | [11.546](evidence/perf_micro/event/D16.json) | 1 / 42 |
| T27 | 4 × 4 × 4 | 3,328 | 3,665 | **2.708**<br>[2.600](evidence/perf_micro/pmu1/OPPROF_20261217195713_KMUXRWJGMVVNGHNT/device4/mhc_sinkhorn_fwd_asc_kernel/0/OpBasicInfo_20261217195751381.csv) / [2.817](evidence/perf_micro/pmu3/OPPROF_20261217200515_HCBNJBFRDABQRALS/device4/mhc_sinkhorn_fwd_asc_kernel/0/OpBasicInfo_20261217200542330.csv) | [10.934](evidence/perf_micro/event/T27.json) | 0 / 0 |
| D43 | 缓存 2 × 64 × 1024，输出 2 × 32 × 1024 | 3,146 | 3,159 | **2.596**<br>[2.604](evidence/perf_micro/pmu1/OPPROF_20261217195713_KMUXRWJGMVVNGHNT/device4/_state_cache_copy_kernel/0/OpBasicInfo_20261217195751283.csv) / [2.589](evidence/perf_micro/pmu3/OPPROF_20261217200515_HCBNJBFRDABQRALS/device4/_state_cache_copy_kernel/0/OpBasicInfo_20261217200542230.csv) | [9.115](evidence/perf_micro/event/D43.json) | 55 / 31 |
| T00 | 4 × 512 | 2,463 | 2,851 | **2.192**<br>[2.072](evidence/perf_micro/pmu1/OPPROF_20261217195713_KMUXRWJGMVVNGHNT/device4/engram_fused_weight_kernel_asc_kernel/0/OpBasicInfo_20261217195751332.csv) / [2.313](evidence/perf_micro/pmu3/OPPROF_20261217200515_HCBNJBFRDABQRALS/device4/engram_fused_weight_kernel_asc_kernel/0/OpBasicInfo_20261217200542280.csv) | [9.488](evidence/perf_micro/event/T00.json) | 4 / 7 |

### 对照时优先看的路径

- D15 的最慢 block 两轮均超过 56,000 cycles。D29 的两轮均超过 23,000 cycles。两者工作量不同，详见下方选形表。
- D37 的 block 0 接受草稿，分别为 7,174 和 8,254 cycles。block 1 进入拒绝重采样，分别为 17,971 和 17,405 cycles。仿真只取 block 0 会错过本例最慢路径。
- D45 的 block 0 连续写，分别为 5,915 和 6,150 cycles。block 1 离散写，分别为 9,147 和 9,978 cycles。两个 block 都包含量化和同步，不能直接将差额归因于单条写指令。
- D16 的 4 行实际分给 block 0…3。[生成代码](evidence/perf_micro/event/D16.asc#L188) 用 batch 限制工作。第 3 轮最大值 4,424 来自不处理有效行的 block 42，有效 block 最大值为 3,897。研究实际计算路径时参考 block 0…3，不能一律按最大值选择仿真核。
- 只做单核仿真时先核对依赖。D00 的归约依赖准备阶段产生的 GM 任务表。D29 的前缀结果需要跨核同步，单核独跑不能复现这段等待。

### 环境与证据范围

- Ascend950DT_9572，56 AIV，物理卡 4，CANN 9.2.1，驱动 25.6.rc3.1，Python 3.12.14，torch 2.14.0+cpu，torch_npu 2.14.0。TileLang 0.1.16+git18424c0f，完整编译器和 TVM 提交见采样选择文件。用隔离的 Python 运行目录加载宿主机 CANN，保持 JIT 源码不变。30 条入选任务的 Current Freq 和 Rated Freq 均报告 1650 MHz，未锁频。
- 第 1、3 轮采集前和设备任务结束后，设备进程列表均无其他作业。第 2 轮开始时空闲，结束时已出现其他作业，且 profiler 提示两个回放路径未找到。保留 [原始第 2 轮](evidence/perf_micro/pmu2/)，不计入汇总。Event 阶段结束时也已出现其他作业，Event 仅供参考连续调用表现。采集前后检查不能证明整个窗口绝对独占。
- 最初尝试 kernel replay 时 D15、D37 报 `Generate kernel from tune failed` 并且输出校验失败。[初次诊断记录](evidence/perf_micro/diagnostics/) 不参与统计。正式采集采用 CANN 的 `import mstx` 与 range replay，保持相同核函数、输入和校验。三轮均完成 14 项校验。保留每轮的 JSON、ASC、日志、OpBasicInfo 和 PipeUtilization CSV。二进制转储留在实验机，仓库不含 A6 结果。
- 在仓库根目录执行 `python profile_micro.py --audit --out evidence/perf_micro` 可离线核验并重建汇总。审计读取 `selection.json` 指定的第 1、3 轮。新采集目录默认使用所有轮次。

## 如何复现

在仓库根目录执行。上板要求 Ascend 950、56 个 AIV、匹配的 CANN 和 Ascend 版 TileLang。加载 CANN 的 set_env.sh 后，先检查 `python -c "import mstx"` 和 `msprof op --help`。指定一张空闲卡为逻辑设备 0。每次使用新目录。

```bash
python perf_micro.py --list
export TILELANG_DEFAULT_TARGET=ascend
python perf_micro.py D37 --out runs/d37-check
python perf_micro.py --mode event --out runs/events
python profile_micro.py --out runs/perf-01
python profile_micro.py --audit --out runs/perf-01
```

前两种上板命令可单独执行。完整采集只需运行 `profile_micro.py`，会先做精度检查和 Event 计时，再用 `msprof op` 采三轮。可在命令中加入 ID，如 `python profile_micro.py D00 T27 --out runs/pair`，审计时传同一组 ID 和轮数。离线审计只读取实测记录，重新生成三张 CSV。默认校验输入、源码、生成代码和采样完整性。采集失败会报错并保留已经写出的日志和记录。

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
- `summary.csv` 每个设备 kernel 一行。D00 有准备和归约两个 kernel，必须保留两行。用 `blocks.csv` 查询每个 block 的周期中位数及所有原始采样，用 `samples.csv` 找回每轮对应的原始 CSV。用例 JSON 和 ASC 位于 `event/`，每轮 `pmuN/check/` 再做一次输出校验。
- 首选比较相同 block 的 `PipeUtilization.csv` 中的 `aiv_total_cycles`。汇总列 `peak_cycles_median` 先在单次任务内取所有 AIV block 的最大值，再跨入选轮次取中位数。它描述最慢 block，包含其等待时间。小 shape 下很多核空转，全核均值会稀释有效工作。仿真仅取一个核时，要找同一任务、同一 block，尤其是 D37 的接受和拒绝、D45 的连续和离散写。
- `vec/scalar/mte2/mte3_ratio` 取当轮最大周期 block 的占比。流水可能重叠，不能相加当作总时长。SIMT 路径也不能只看 vec_ratio。若最大值跨轮变化，回看逐轮 peak_block 和采样范围。
- `OpBasicInfo.csv` 中的 Task Duration 是设备任务耗时，单位 µs。另记 Current Freq 和 Rated Freq。每轮由 msprof op 预热 5 次，使用 CANN 自带的 Python `mstx` 在主机端圈定单个算子调用，`--replay-mode=range`，未锁频、未主动刷 L2。msprof 的不同计数器可能来自不同回放。
- 单核仿真优先对照同一 block 的周期。只有仿真覆盖整个设备任务且计时边界一致时，才对照 Task Duration。Event 和 Task Duration 都不能直接换算成实测 AIV 周期。
