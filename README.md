# DeepInfer / TileKernels 独立 AIV 算子集

[分批命令](PLAN.md) · [99 个入口的 shape 与原文件](SHAPES.md) · [布尔开关](SWITCHES.md) · [逐项条件与实参](BRANCHES.md) · [基线结果](OPERATORS.md) · [输入与失败配置记录](NOTES.md) · [源码清单](manifest.json)

本仓库固定源码和输入，供 A5 回归与后续 A6 移植使用。所有运行证据来自 A5 真机。没有执行 A6 仿真。

本次共 **233/233** 个用例通过。base 和 small 各 99 项，每组 91 项对比指定参考输出，8 项检查重构误差或随机分布。branch 另测 35 项，其中 33 项参考对比、2 项性质检查。按入口分别统计，91 个布尔实参中有 33 个传入过两种值，剩余 58 个只有单侧取值。**未覆盖全部分支、输出和参数组合。**

建议先跑 99 个 small。若优先验证不同生成代码，再加 28 个 branch 和 46 个 base。完整回归还需要其余 60 个用例，其中 D24 两组规模相同。分组仅依据本次 A5 生成代码，详见 [分批命令与统计口径](PLAN.md)。

| 上游 | 入口 | 固定提交 |
|---|---:|---|
| [DeepInfer](kernels/di/asc) | 52 | [cdd32f0](https://github.com/deepseek-ai/DeepInfer/tree/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc) |
| [TileKernels](kernels/tk) | 47 | [370fc7f](https://github.com/deepseek-ai/TileKernels/tree/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels) |

按 base 和 small 生成源码的设备入口分类。所有 `__global__` 必须是 `__vector__`，不接受 Cube 或 Mix。96 个 JIT 入口包含 SIMD VF 或 SIMT VF。以下 3 个使用 AIV 做搬运和标量控制，不含 VF，单独标记为“仅搬运”。

* D33 `copy_block_tables_tl`
* D43 `select_state_slice_tl`
* D44 `load_state_to_cache_tl`

另外，branch 中 D08 的 hc_mult=1 免去归约，D09 的 has_emitted_stop_token=True 免去清零，这两组特化也只搬运。

## 如何选用例

| 模式 | 用途 | 记录 |
|---|---|---|
| `small` | 优先跑。每个入口选一组已验证的轻量输入，保留有效计算 | [小输入](evidence/small) |
| `branch` | 按需补跑。相对 small 改动开关或数据，触发另一种行为 | [分支](evidence/branch) |
| `base` | 默认模式。复现原来的规模，检查多行、多块和部分不同的特化路径 | [基线](evidence/a5) |

**最小值的含义**　先固定计算语义、布局和被检查的输出，再缩小正维度。优先选单行、单 token、一个完整量化组或最小对齐块。保留能检验归约、候选选择和统计分布的输入。没有枚举全部合法 shape，也没有对每个参数证明全局最小。部分入口换一种特化还能更小，例如 D17 的短行走另一条实现。使用 [matrix.json](matrix.json) 取完整参数时，应同时保留 shape、stride、标量、数据构造、间接指针和检查逻辑。

* D12 和 D13 的五个正整数均能取 1。D12 此时只有一个未满 rank。补充用例用两个 rank，一满一空，检查有限值和正无穷。D13 补测同分时的确定性选择。若要验证非首 chunk，D13 还需 steps > 1024。
* T38 和 T39 用 `num_tokens // 32` 计有效块。只给一个 token 会使块循环不做有效工作。T22 的 token_block 是编译参数，和实际 token 数分开记录。
* 编译条件和数据条件分开看。比如 D47 使用相同代码测试 row_mask 两种取值。T34 的 stochastic_rounding 虽出现在签名里，固定版本的函数体未读取它。不要把参数组合数当成实际代码路径数。
* 小张量不保证仿真耗时按元素数下降。部分入口仍按设备核数启动，固定宽度的 VF 或固定 tile 也存在。没有通过改写核数、替换计算、关闭校验或忽略报错来缩短运行。

## 使用

直接在仓库根目录运行。列出算子、核对已有证据只需要 Python 3.12 标准库。

```bash
python run.py --list
python run.py --profile branch --list
python audit.py
python catalog.py
```

运行算子需要已加载 CANN 环境的 A5 机器、匹配的 PyTorch 和 torch_npu、支持 Ascend 的 TileLang。不需要安装 DeepInfer、TileKernels 或下载模型。请在进程可见的逻辑设备 0 上运行，测试时只向容器暴露一张空闲卡。

```bash
export TILELANG_DEFAULT_TARGET=ascend
python run.py D12 D13 --profile small --out runs/eplb
python run.py D12 D13 --profile branch --out runs/eplb-branch
python run.py --profile small --out runs/small
python audit.py --profile small runs/small
python run.py --profile branch --out runs/branch
python audit.py --profile branch runs/branch
python run.py get_rope_kernel_asc --out runs/rope
python run.py --out runs/full
python audit.py runs/full
```

每次调用使用独立的输出目录。audit.py 检查对应模式的整套用例，单项运行请直接查看该次 JSON。复测时指定新目录。单项运行及全量运行共用同一份参数和校验代码。失败输出 traceback 并以非零状态退出。若进程中途退出，审计会因记录不完整而失败。首次运行有 JIT 编译开销，之后可复用 TileLang 缓存。

## 如何复查

1. [cases.py](cases.py) 按原函数名列出基线编译参数。[small.py](small.py) 记录小输入与补充分支改动。[inputs.py](inputs.py) 从 PrimFunc 绑定动态维度，构造序列、指针表、物理布局等输入。[mhc.py](mhc.py) 负责 eager 风格的 mHC 张量。随机种子为 1217。
2. [run.py](run.py) 核对源码 SHA-256，调用原始 JIT，等待 NPU 同步，保存实际生成的 `.asc`。每项 JSON 含设备信息、参数、输入 dtype / shape / stride、校验对象和代码哈希。mHC 输入按位置编号。带 `ptr` 的输出来自指针表引用的设备张量。
3. [checks.py](checks.py) 在 CPU 上核对指定输出。参考对比只检查记录中列出的值，可能只涉及部分输出或有效切片。性质检查验证量化重构误差、索引范围、归一化或随机数矩等条件，不能证明完整数值等价。两类检查均在设备调用完成后执行，不做 CPU 回退。
4. [audit.py](audit.py) 按模式检查记录、驱动脚本哈希、生成代码哈希和核类型。`python audit.py --table` 可从仓库内的 A5 证据重新生成表格。`python catalog.py` 核验仓库中三套记录并重新生成形状表、开关表、条件表和 JSON。更新算子、参数或检查代码后，应重跑并保存新证据。

例如 [D12](evidence/a5/D12.asc) 对 `scores` 生成 Bypass Store。[D13](evidence/a5/D13.asc) 对 `occupancy` 生成 Bypass Load 和 Store。两者都保留了上游实现。

## 实测环境

- Ascend950DT_9572，56 个 Vector Core，CANN 9.2.1，BiSheng clang 15.0.5
- Python 3.12.14，torch 2.14.0+cpu，torch_npu 2.14.0
- TileLang 0.1.16 源码构建，[18424c0](https://github.com/tile-ai/tilelang/commit/18424c0fd78486c6a7902289ed78ffd524b4a6a8)，TVM 子模块 `de131ae4dc0186e9046ff3619289212ee1556937`

这里的 torch 版本带 `+cpu` 后缀，NPU 由 torch_npu 提供。脚本检查实际设备名。运行结果不代表所有 shape、所有编译器版本、端到端框架或 A6 的正确性，也不作为性能数据。

## 从上游重建

通常无需重新提取。要复核来源，在另一个空目录使用本仓库的 `extract.py`，传入包含上述提交的两个 Git 仓库。

```bash
python /path/to/this/repo/extract.py /path/to/DeepInfer /path/to/TileKernels
git diff --no-index /path/to/this/repo/manifest.json manifest.json
```

提取脚本直接读取指定提交的 Git 对象，不使用上游工作区的临时改动。按源文件保留 JIT、局部宏和依赖，改写为仓库内导入，在文件头标注来源。DeepInfer 的 cache_common 仅取格式定义与常量。支持模块不计入入口数。上游许可证见 [DeepInfer Apache-2.0](LICENSE.DeepInfer) 和 [TileKernels MIT](LICENSE.TileKernels)。
