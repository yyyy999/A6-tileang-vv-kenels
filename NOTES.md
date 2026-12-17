# 用例选择与排查记录

这里只记录调试中确实遇到的问题。正式结果以 `evidence/a5` 中同一次整批执行的记录为准。下面的失败配置没有计入通过结果，也不能由通过配置推断它们已经修复。

| 入口 | 观察 | 最终用例 |
|---|---|---|
| D00 | 有效范围最后一块的分数由 kernel 强制设为正无穷 | CPU 参考保留最后一块必选的语义，仅比较有效块 |
| D02 | 4 列紧凑输入违反 `candidate_stride % 8 == 0` | 取 8 列底层存储的前 4 列 |
| D15 | 直接比较完整词表的 log-softmax 忽略了 top-k 掩码 | CPU 按 top-16 归一化，其余位置检查负无穷 |
| D22 | 图像 token offset 是从 1 开始的累计计数 | 输入 1 到 64，避开与 pad id 冲突 |
| D26 | 两块独立紧凑输出的行跨度 64 与 ABI 约定 128 不符 | 为同一输出分配两个切片，保留共享存储和真实 stride |
| D28 | CP reverse index 指向带 padding 的分布式位置 | 对两段序列检查含 rank 偏移的索引 |
| D32 | 生成 ngram 输入时需要额外的历史 token | 两段序列各增加 2 个历史 token，共 12 个输入 |
| D46 | slot 0 不写 pool，slot 以请求为单位 | 使用 slot 1 和 2，比较 pool 中第 2 到 5 行 |
| T13 | 指针列表中下标 4 对应 comb mix | 校验指针 5 对应的首层 layer input |
| T15 | hidden_block=512、num_stages=2 申请 303104 字节动态 UB，启动报 ACL 107000 | 采用上游 Ascend 调用方的 128 / 3 |
| T22 | token_block=8 时可同步但 Sinkhorn 归一化校验失败 | 采用上游的 16，BF16 h_blk=256，num_stages=4 |
| T25 | mhc=4、token_block_size=32/64 时布局映射非双射。额外探测 16 和 128 也有编译错误 | 同一个通用入口、mhc=4、token_block_size=8。保留原算子，另测 T26 专用版本 |
| T27 / T28 | token_block_size=32 时能同步，但输出对比失败 | 按上游调用方分别使用 4 / 8，检查前向及 autograd 反向 |
| T34 | Ascend 包装层要求 stochastic rounding，普通 BF16 最近舍入参考不适用 | 使用 True 和 n_hint=256，CPU 按上游四元素哈希计算随机舍入并逐值比较 |
| T43 | BF16 输入不能配量化输出。未量化分支的动态变量在实测版本中名为 num_token_blocks | 选用原生 BF16 分支，128 个展开 token，校验输入梯度 |

## 适用范围

* D12 和 D13 保留 `occupancy` 的原始读写。未替换 `asc_load_dev`，没有修改编译器或绕过编译失败。D12 的输入包含已满的 rank，D13 的两个 layer 选择不同的 rank。
* T23 和 T25 是源码中可独立调用的通用入口。上游当前 Ascend 分派常走 T24 和 T26，表中分别保留。
* 仅按 JIT 入口计数。编译期 bool、dtype、压缩倍率、启用某种 cache 布局等不会额外计为新入口。用例是小规模冒烟配置，并非业务全量 shape。
* 原始 JIT 中已有的 pass_configs 和 compile_flags 随源码保留。没有复制第三方子模块、CUDA kernel、上层服务或者设备私有头文件。

上游参数依据见 [norm_fn_kernel.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/norm_fn_kernel.py)、[pre_big_fuse_kernel.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_big_fuse_kernel.py)、[sinkhorn_kernel.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/sinkhorn_kernel.py) 和 [cast_kernel.py](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/cast_kernel.py)。

## 小输入与补充用例的排查记录

* D15 关闭拒绝采样时上游定义 pool_rows=0，两个未使用的草稿池形参必须保留。非空检查只对这个配置识别这两个零长参数。有效 logits、logprobs 和输出检查仍须非空。
* D45 初次缩小到一个 token 后，原检查仍取八行 cache，形状不一致。改为解码实际连续写入的行数，未更改误差阈值。
* T43 首轮前缀和为 1，实际分配却有 128 行，导致 32512/32768 个梯度不匹配。该特化的 PrimFunc 用 num_token_blocks 表示行数。将 num_token_blocks 与 num_expanded_tokens 同时设为 1，检查全部梯度。
* D08、D09 补测最初 被固定核分类拦截。对照源码与生成代码后，按 profile 与 ID 校验预期 VF 类型，无 VF 时额外检查 GM 到 UB 和 UB 到 GM 搬运。

