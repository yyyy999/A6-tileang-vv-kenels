---
name: aiv-kernels
description: 在 yyyy999/A6-tileang-vv-kenels 中定位独立 AIV 算子，查询已测最小输入、开关和原始实现，在 Ascend 950 上复测、在已配置的 Ascend 960 仿真环境中运行或离线审计 A5 记录。
---

# AIV 算子复现

从仓库根目录执行。先用 `git rev-parse HEAD` 标记版本。优先使用已提取的 `kernels/`，无需安装上游框架或重新抓取。只查历史结果时无需 NPU。

## 确定目标

1. 用 `python run.py --list` 将名称映射到 ID。接受完整 JIT 名或大写 ID。D12 是 score，D13 是 place，两者不可替代。用 `python run.py --profile branch --list` 确认是否有补测。
2. 用 `python example.py D12 --profile minimum --show` 查看历史配置。核对 `upstream`、`local`、`parameters`、`inputs`、`indirect`、`checked`。张量三元组依次为 dtype、shape 和 stride。保留原调用中的数据、别名、指针表与标量，仅复制主张量 shape 可能改变语义。
3. 明确需要的路径。指定 profile 时照用。常规轻量复现选 small。要求已测最小输入时选 minimum，它按 [matrix.json](../../../matrix.json) 里张量元素总数选已有配置，同规模优先 small。D08 会退化为仅搬运，D17 会改走短行 SIMT，验证原向量路径时分别保留 small。minimum 只用于 example.py。
4. 查询 [SWITCHES.md](../../../SWITCHES.md) 和 [BRANCHES.md](../../../BRANCHES.md) 区分已传值、源码条件与未覆盖路径。branch 是固定补测，不能代表所有分支。缺失的组合明确列为未测，不能静默替换成其他配置。

## 执行与核对

* 离线核验已有完整归档，按需执行 `python audit.py --profile small`、`python audit.py --profile branch`、`python audit.py --profile base`。这些命令不会启动设备。
* 核数取当前设备的 `vector_core_num`。查阅 [核数和 UB 预算](../../../README.md#核数和-ub-预算)，仅按已确认的 A6 规格覆盖预算。对比时保留 `environment.cores` 和 `environment.limits`。禁止把 A5 的 56 核填入 A6 报告或手工改写辅助张量。
* 先确认 CANN、torch_npu、Ascend 版 TileLang 和进程可见的逻辑设备 0。使用 `export TILELANG_DEFAULT_TARGET=ascend`。功能驱动接受 Ascend 950 和 960。A6 仿真先确认编译目标匹配，无设备节点时核对 `torch.npu.is_available()`。仿真性能用例使用 `python perf_micro.py T42 --mode check --out runs/a6-t42`，不要启动 A5 Event 或 PMU 采集。
* 单项执行 `python example.py D12 --profile small`。读取终端最后打印的本次 JSON，核对同目录的 ASC。重跑会自动新建目录。失败时保留首个错误、实际命令和目录。启动前失败可能没有 JSON。
* 批量执行 `python run.py D12 D13 --profile small --out runs/pair-01`。每次指定未用过的目录。不传 ID 会执行该模式全部入口。仅整套完成后用 `python audit.py --profile small runs/small-01` 核验对应整套目录。分批方案见 [PLAN.md](../../../PLAN.md)。
* 保持 JIT、编译选项、种子、核数和校验阈值。未被要求修改算子时，不用替代实现、CPU 回退、删检查或跳过失败项来取得通过。新实验独立保存，避免覆盖 `evidence/`。重建清单会写文件，单纯查询不用执行 catalog.py 或 extract.py。

## 性能用例

从 [PERF_MICRO.md](../../../PERF_MICRO.md) 确认选形和分支，运行 `python perf_micro.py --list`。当前共有 14 个入口和 15 个设备任务。仅在空闲 A5 上用 `python profile_micro.py --out runs/perf-01` 串行采集。已有原始数据时用 `python profile_micro.py --audit --out runs/perf-01` 复核。对比时保留输入哈希、ASC、block 编号和采样范围。D00 两段要分开，D37 和 D45 的不同 block 走不同路径。缺少 PMU 时将周期标为缺失，不用 Event 推算。性能用例与原有 base、small、branch 独立归档。

## 报告

列出 ID、函数、上游文件与行号、请求及实际 profile、主要 shape、命令、设备与版本、状态和记录路径。区分历史 A5 记录、本次 A5 执行与 A6 仿真。说明检查的是哪些输出或性质。性质检查、切片检查和 ASC 相同均不能证明所有数值或分支等价。
