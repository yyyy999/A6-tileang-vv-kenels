# 分批验证建议

按入口计，98 个 small 用例的张量元素总数低于 base。合计从 14,812,810 降到 204,686。按 JSON 的 inputs 张量和 indirect 表中形状乘积求和，包含输出缓冲区，不按 dtype 加权，不含编译器内部缓冲。这不是仿真时间、指令数或峰值内存。

## 先验证编译，再补数据分支

下面按入口和 A5 生成的 ASC 文件 SHA-256 分组，每组优先选择 small，再选 branch，最后选 base。仅用于安排优先级。切换到 A6 或换编译器后应重新比较生成代码。相同源码仍可能有不同的动态循环、尾块和精度行为。

以下分组来自 A5。脚本也接受 Ascend960，在已配置的 A6 仿真环境中请使用独立输出目录。

### small · 99 项

需求清单见 [shape 表](SHAPES.md)。

```bash
python run.py --profile small D00 D01 D02 D03 D04 D05 D06 D07 D08 D09 D10 D11 D12 D13 D14 D15 D16 D17 D18 D19 D20 D21 D22 D23 D24 D25 D26 D27 D28 D29 D30 D31 D32 D33 D34 D35 D36 D37 D38 D39 D40 D41 D42 D43 D44 D45 D46 D47 D48 D49 D50 D51 T00 T01 T02 T03 T04 T05 T06 T07 T08 T09 T10 T11 T12 T13 T14 T15 T16 T17 T18 T19 T20 T21 T22 T23 T24 T25 T26 T27 T28 T29 T30 T31 T32 T33 T34 T35 T36 T37 T38 T39 T40 T41 T42 T43 T44 T45 T46 --out runs/priority-small
```

### branch · 28 项

需求清单见 [shape 表](SHAPES.md)。

```bash
python run.py --profile branch D00 D02 D03 D07 D08 D09 D12 D13 D15 D16 D17 D20 D21 D34 D35 D36 D37 D38 D45 D46 D51 T02 T04 T05 T30 T36 T37 T46 --out runs/priority-branch
```

### base · 46 项

需求清单见 [shape 表](SHAPES.md)。

```bash
python run.py --profile base D00 D07 D08 D10 D11 D12 D13 D14 D15 D22 D36 D37 D43 D44 D46 D47 D48 D51 T00 T01 T02 T03 T06 T07 T08 T09 T10 T13 T14 T15 T18 T19 T20 T21 T22 T35 T36 T37 T38 T39 T40 T41 T42 T43 T44 T46 --out runs/priority-base
```

## 其余数据用例

以下用例的 ASC 在同一入口已经出现过。完整回归仍应执行这些用例。若不需要分批，直接按 README 的三个完整命令运行。

### branch · 另 7 项

```bash
python run.py --profile branch D05 D14 D19 D22 D32 D47 T42 --out runs/extra-branch
```

### base · 另 53 项

```bash
python run.py --profile base D01 D02 D03 D04 D05 D06 D09 D16 D17 D18 D19 D20 D21 D23 D24 D25 D26 D27 D28 D29 D30 D31 D32 D33 D34 D35 D38 D39 D40 D41 D42 D45 D49 D50 T04 T05 T11 T12 T16 T17 T23 T24 T25 T26 T27 T28 T29 T30 T31 T32 T33 T34 T45 --out runs/extra-base
```
