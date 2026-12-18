# DeepInfer 和 TileKernels 的独立 AIV 算子

这里收录 99 个可独立运行的 TileLang JIT 入口。运行时不需要安装 DeepInfer、TileKernels 或下载模型。功能驱动接受 **A5（Ascend 950）和 A6（Ascend 960）**。仓库中的实测记录来自 A5，A6 仿真器、目标编译器和运行环境需另行准备。

**[下载 Excel 算子清单](https://github.com/yyyy999/A6-tileang-vv-kenels/raw/main/outputs/vv1217/AIV.xlsx)**　[在线浏览 shape 和源码](SHAPES.md)　[Agent 使用指南](.agents/skills/aiv-kernels/SKILL.md)

打开 Excel 的「算子清单」，按编号或函数名筛选，复制 E 列命令到仓库根目录执行。「最小实参」按编号列出每个张量和标量。「复测命令」列出 233 个用例和各自的 JSON、ASC 链接。「开关覆盖」列出布尔参数尚未测试的取值。

研究性能时，先看 [14 个 perf_micro 用例和 A5 实测结果](PERF_MICRO.md)、[逐 block 周期](evidence/perf_micro/blocks.csv) 和 [完整输入清单](perf_micro_inputs.json)。`perf_micro.py` 负责构造输入、验证和 Event 测量，`profile_micro.py` 负责采集及核对 msprof op 的逐核周期。Excel 中的最小用例仍用于功能测试。

## 第一次使用

```bash
git clone https://github.com/yyyy999/A6-tileang-vv-kenels.git
cd A6-tileang-vv-kenels
```

### 没有 NPU，先查输入

只需要 Python 3.12 标准库。以下命令只读仓库中的记录。

```bash
python run.py --list
python example.py D12 --profile minimum --show
python audit.py --profile small
```

以 D12 为例，`parameters` 中的 num_layers、num_experts、num_steps、num_physical、capacity 都是 1。主张量为 `vectors=(1, 1, 1)` 和 `occupancy=(1, 1)`。完整输入见 [D12.json](evidence/small/D12.json)。张量按 `[dtype, shape, stride]` 记录，stride 以元素为单位。mHC 的数字键是从 0 开始的位置参数，`indirect` 记录指针指向的张量。

### 在 A6 仿真环境中运行

先加载 A6 仿真环境，确认 TileLang 的编译目标与仿真器匹配，并且 `torch.npu.get_device_properties(0).name` 返回 Ascend960 系列名称。没有 `/dev/davinci_manager` 时，TileKernels 通过 `torch.npu.is_available()` 识别 NPU。

```bash
export TILELANG_DEFAULT_TARGET=ascend
python run.py D12 --profile small --out runs/a6-d12
python perf_micro.py T42 --mode check --out runs/a6-t42-perf
```

两个命令都要使用新的输出目录。仿真使用 `--mode check` 跑一次并校验输出。Event 和 msprof 采集仍用于 56 个 AIV 的 A5 基线。若已在 `runs/a6-small` 跑完全部 99 个 small 用例，可用 `python audit.py --profile small runs/a6-small` 核对整批结果，不要混用不同代设备的记录。

### 核数和 UB 预算

默认直接读取当前设备的 `vector_core_num`。缺失或为零会报错。原有的显式 `set_num_sms(n)` 仍表示使用 `2 × n` 个 AIV，不能超出设备报告值。`example.py --show` 展示 A5 归档。实际执行时，`example.py` 按本次核数核对 `num_vec_cores`，并只重算 D00、T01、T06、T12、T25、T26、T36 中指定辅助张量的首维。其余维度、类型、步长、间接张量和检查项仍须一致。

[aiv_hardware.py](aiv_hardware.py) 集中管理算子侧预算和布局要求。下列环境变量只作用于 Ascend960。默认值沿用原算子配置，未推断 A6 硬件规格。只在确认目标规格后设置，改动后用新进程和独立的编译缓存复测。每项结果的 `environment.limits` 记录本次配置。

| 变量 | 默认值 | 用途 |
|---|---:|---|
| `A6_UB_KIB` | 248 | 每个 AIV 可供算子使用的 UB 预算，单位 KiB，尚未扣除 SIMT 预留 |
| `A6_SIMT_RESERVED_KIB` | 32 | `use_simt=True` 时额外扣除的 KiB，可为零，必须小于 UB 预算 |
| `A6_SIMD_BYTES` | 256 | 核对原始 SIMD 向量布局，每个向量可容纳 64 个 FP32 或 128 个 BF16 |
| `A6_WARP_SIZE` | 32 | 核对 T30、T44 的 SIMT warp 归约路径 |
| `A6_MAX_SIMT_THREADS` | 未设置 | 设置后逐个核对生成代码中 SIMT VF 的 `__launch_bounds__` |

UB 预算只影响调用 `get_max_ub_per_vector_core()` 的分块逻辑。以 [D17](kernels/di/asc/gather.py#L34) 的 small 为例，128 字节行先对齐到 256 字节，加上 4 字节索引。分块行数为 `(248 * 1024) // (2 * 260) = 488`，流水级数为 2。D43、D44 共用的 240 KiB 搬运策略上限及 D04 的局部分块阈值保留原实现。调整预算不会改变编译器容量校验。SIMD 和 SIMT 限制只用于检查兼容性，不会重写指令布局或缩减线程数。

### 在 A5 上跑一个算子

先加载 CANN 环境，使用装好匹配版本 PyTorch、torch_npu 和支持 Ascend 的 TileLang 的 Python 环境。程序使用进程可见的逻辑设备 0。下面的命令会检查环境，然后执行 D12。

```bash
export TILELANG_DEFAULT_TARGET=ascend
python -c "import torch, torch_npu, tilelang; print(torch.npu.get_device_properties(0))"
python example.py D12 --profile minimum
```

也可以从 Python 调用。每次执行都会在 `runs/` 下新建独立目录，成功时返回本次 JSON 路径。

```python
from example import describe, run_case

print(describe("D12", "minimum")["parameters"])
report = run_case("eplb_batch_greedy_score_tl", "minimum")
print(report)
```

| 想做什么 | 命令 | 说明 |
|---|---|---|
| 跑已测最小输入 | `python example.py D17 --profile minimum` | 在已测配置中按张量元素总数选取，包括输出缓冲和间接张量，同规模优先 small |
| 保留常规小输入 | `python example.py D17` | example.py 默认 small。D17 的 small 用 128 字节行，minimum 用 8 字节行 |
| 补测分支 | `python example.py D12 --profile branch` | 此处两个 rank 一满一空。仅 35 个入口支持 branch |
| 复现基线 | `python example.py D12 --profile base` | 用原始规模和开关复测 |

**最小的适用范围**　minimum 在已有记录里选取，未证明所有合法 shape 的全局最小值。97 个入口选 small，D08 和 D17 选 branch。D08 此时只搬运，D17 切换到短行 SIMT。需要保留这两个算子的常规路径时用 small。直接把所有维度设成 1 可能使有效计算量为零，例如 T38 和 T39 按完整的 32 行块计数。

## 仓库目录

| 路径 | 内容 |
|---|---|
| [kernels/di/](kernels/di/) | DeepInfer 共用的格式定义和依赖。[asc/](kernels/di/asc/) 放 52 个 JIT 入口，涵盖 EPLB、采样、压缩、缓存和元数据 |
| [kernels/tk/](kernels/tk/) | TileKernels 的 47 个 JIT 入口及共享配置、工具函数 |
| [engram/](kernels/tk/engram/) 和 [mhc/](kernels/tk/mhc/) | Engram 哈希、门控和归一化，以及 mHC 混合、重算、前反向 |
| [moe/](kernels/tk/moe/) 和 [quant/](kernels/tk/quant/) | 专家路由、Top-K、量化、类型转换、Norm 和 SwiGLU |
| [rand/](kernels/tk/rand/) 和 [transform/](kernels/tk/transform/) | 正态随机数和 RoPE |
| [evidence/](evidence/) | A5 归档。[a5/](evidence/a5/) 对应 base，[small/](evidence/small/) 对应小输入，[branch/](evidence/branch/) 对应补充分支。每组包含 driver.json、逐项 JSON 和生成的 .asc |
| [outputs/vv1217/](outputs/vv1217/) | [Excel 交付快照](outputs/vv1217/AIV.xlsx)，内容来自本次 A5 归档。catalog.py 不更新 Excel |
| [.agents/skills/aiv-kernels/](.agents/skills/aiv-kernels/) | SKILL.md 给 Agent 读，agents/openai.yaml 提供技能名称与示例提示词 |
| `runs/` | 实际运行后生成的本地结果，不纳入 Git。保留失败现场时请记录完整目录 |

## 批量运行和验收

在仓库根目录执行。**run.py 默认 base**，它只接受 small、branch、base 三组固定配置。minimum 是 example.py 的单项选择方式。先用 `python run.py --profile branch --list` 查看可补测入口。

```bash
# 只跑两个入口，分别查看各自 JSON
python run.py D12 D13 --profile small --out runs/pair-01

# 跑完整的一组后，用相同 profile 审计本次目录
python run.py --profile small --out runs/small-01
python audit.py --profile small runs/small-01

python run.py --profile branch --out runs/branch-01
python audit.py --profile branch runs/branch-01

python run.py --profile base --out runs/base-01
python audit.py --profile base runs/base-01
```

批量复测请换新的 `--out` 目录。audit.py 按整组检查，不能直接审计只跑两个入口的目录。省略目录时审计仓库历史记录。单项请查看本次 JSON 中的 `status`、`checked`、`profile` 和同名 ASC。失败时先看终端首个异常和本次 JSON 的 error，环境初始化失败时可能还没有 JSON。遇到形状、行距或编译限制，先对照 [排查记录](NOTES.md)。

## 如何定位到源码和分支

[基线清单](OPERATORS.md) 和 [shape 表](SHAPES.md) 都链接到固定提交的原函数。按编号查 [编译参数与条件](BRANCHES.md)、[开关表](SWITCHES.md) 和 [机器可读清单](matrix.json)。例如 [D12](evidence/a5/D12.asc) 对 scores 生成 Bypass Store，[D13](evidence/a5/D13.asc) 对 occupancy 生成 Bypass Load 和 Store。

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

## 维护与重建

1. [cases.py](cases.py) 按原函数名列出基线编译参数。[small.py](small.py) 记录小输入与补充分支改动。[inputs.py](inputs.py) 从 PrimFunc 绑定动态维度，构造序列、指针表、物理布局等输入。[mhc.py](mhc.py) 负责 eager 风格的 mHC 张量。随机种子为 1217。
2. [run.py](run.py) 核对源码 SHA-256，调用原始 JIT，等待 NPU 同步，保存实际生成的 `.asc`。每项 JSON 含设备信息、参数、输入 dtype / shape / stride、校验对象和代码哈希。mHC 输入按位置编号。带 `ptr` 的输出来自指针表引用的设备张量。
3. [checks.py](checks.py) 在 CPU 上核对指定输出。参考对比只检查记录中列出的值，可能只涉及部分输出或有效切片。性质检查验证量化重构误差、索引范围、归一化或随机数矩等条件，不能证明完整数值等价。两类检查均在设备调用完成后执行，不做 CPU 回退。
4. [audit.py](audit.py) 按模式检查记录、驱动脚本哈希、生成代码哈希和核类型。`python audit.py --table` 可从仓库内的 A5 证据重新生成表格。`python catalog.py` 核验仓库中三套记录并重新生成形状表、开关表、条件表和 JSON。更新算子、参数或检查代码后，应重跑并保存新证据。

[manifest.json](manifest.json) 保存源码版本、哈希和行号。[coverage.tsv](coverage.tsv) 保存选型依据与补测重点。[catalog.py](catalog.py) 生成表格时读取两者以及归档记录。仅查询时无需重建。

重建时 `extract.py` 会为 TileKernels 的 `config.py` 保留仿真环境探测逻辑。历史 A5 归档保留采集时的驱动哈希，`audit.py` 单独核对原始清单和适配后的驱动。新运行目录始终按当前文件逐一校验。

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
