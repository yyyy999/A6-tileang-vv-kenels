"""Generate the review matrix from audited runs, paths, and original DSL conditions."""

import ast
import csv
import json
import math
from pathlib import Path

from audit import audit
from run import inventory
from small import ALT


def upstream(e):
    return f"https://github.com/deepseek-ai/{e['repo']}/blob/{e['ref']}/{e['path']}"


def conditions(e):
    # Follow calls within this file, including common implementations of wrapper JITs.
    tree = ast.parse(Path(e["file"]).read_text(encoding="utf8"))
    funcs = {t.name: t for t in tree.body if isinstance(t, ast.FunctionDef)}
    seen = set()
    pending = [e["name"]]
    rows = []
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        for n in ast.walk(funcs[name]):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in funcs:
                pending.append(n.func.id)
            if isinstance(n, (ast.Assert, ast.If, ast.IfExp, ast.While)):
                op, expr = type(n).__name__, n.test
            elif isinstance(n, ast.Call) and getattr(n.func, "attr", "") in (
                "assume", "device_assert", "if_then_else", "Select"
            ) and n.args:
                op, expr = n.func.attr, n.args[0]
            else:
                continue
            rows.append((n.lineno, op, ast.unparse(expr)))
    return sorted(set(rows))


def shape(name, v):
    return f"{name}=" + ("×".join(map(str, v[1])) or "scalar")


def primary(k, report):
    items = [(n, a) for n, a in report["inputs"].items() if isinstance(a, list)]
    # Show a representative compute tensor, not just the first metadata tensor.
    names = {
        "D03": ["score", "state_cache"], "D04": ["score", "state_cache"],
        "D06": ["index", "mapping"], "D09": ["dst_golden_tokens"],
        "D12": ["vectors", "occupancy"], "D13": ["vectors", "occupancy"],
        "D18": ["out_ngram_token_ids"], "D19": ["out_input_ids"],
        "D20": ["kv_index"], "D21": ["kv_index_out"], "D23": ["output"],
        "D25": ["images_global_attn_pos_id"], "D27": ["kv", "kv_cache_value"],
        "D28": ["mirror_cp_index"], "D29": ["yoco_gathered_reverse_index"],
        "D30": ["positions"], "D31": ["positions"], "D32": ["output"],
        "D33": ["block_tables_out"], "D34": ["positions"], "D35": ["is_verify"],
        "D39": ["aligned_logprobs"], "D41": ["top_logprobs"], "D42": ["prev_confidence_rates"],
        "D46": ["logprobs"], "D49": ["output"], "D50": ["output"],
        "T22": ["0", "4"], "T39": ["x", "out"],
    }
    if k == "T33":
        return shape("sf", report["indirect"][0])
    return ", ".join(shape(n, report["inputs"][n]) for n in names.get(k, [items[0][0]]))


DATA = {
    "D02": "offset=7，首索引 -1", "D05": "remap=-1", "D09": "源停止标记置位",
    "D12": "occupancy=[0,1]", "D13": "同分，物理顺序反转", "D14": "context=1",
    "D19": "remap=-1", "D21": "两个掩码均真", "D22": "pad ID=1001",
    "D32": "历史 token 命中哨兵", "D35": "golden=19", "D46": "停止标记置位",
    "D47": "row_mask=False", "T04": "图像标记置位",
}


def record(path, key):
    return json.loads((path / f"{key}.json").read_text(encoding="utf8"))


def generate():
    paths = {p: Path("evidence", "a5" if p == "base" else p) for p in ("base", "small", "branch")}
    for profile, path in paths.items():
        audit(path, profile=profile)
    entries = inventory()
    with open("coverage.tsv", encoding="utf8", newline="") as f:
        notes = {k: (why, focus) for k, why, focus in list(csv.reader(f, delimiter="\t"))[1:]}
    assert list(notes) == list(entries)
    table = [
        "# A5 小输入与分支矩阵",
        "",
        "每行对应一个上游 JIT。原文件列链接到固定提交的函数定义。主张量列链接到完整实参和校验对象。数字参数名是 mHC 的位置序号，从 0 开始。所有列出的用例均经 A5 同步和指定输出检查。",
        "",
        "small 是本仓库已验证的轻量输入，保留非空有效工作。仅对有明确下界且达到下界的维度主张最小。实际开销还取决于核数、固定 tile、流水和分支。branch 给出相对 small 的改动。横线表示未单列补测。最后一列是复核清单，含已测和待测条件，不能当作覆盖证明。",
        "",
        "D08、D09 在补充配置下变成仅搬运，基线与 small 仍有 VF。点击 ID 查看开关、约束和具体检查范围。复现方式见 [README](README.md)。",
        "",
        "|ID|入口|原仓库文件与行号|base → small 主张量|选型依据|branch 实测改动|分支与补测重点|",
        "|---|---|---|---|---|---|---|",
    ]
    details = ["# 特化参数、输出检查与源码条件", "",
        "按入口列出三组运行记录。布尔值只出现一种取值时，反向值尚无运行证据。两个值都出现也不代表所有组合合法或均已验证。部分参数只影响调度或在当前实现中没有被读取。",
        "",
        "静态清单提取该入口及同文件调用函数中的 if、条件表达式、while、断言、T.assume、T.device_assert、T.Select、T.if_then_else。链接指向独立源码行。未遍历外部模块、包装层分发、隐式向量掩码与编译器内部分支。没有设备分支计数，未标注命中次数。",
    ]
    matrix = {}
    totals = {"small": 0, "base": 0}
    plans = {"small": [], "branch": [], "base": []}
    smaller = 0
    switches = ["# 布尔参数实测取值", "",
                "列出三个 profile 中至少出现一次 True 或 False 的 JIT 实参。空白以横线标记。只统计参数传值，不推断内部条件命中。未测值可能受其他参数约束，不能直接翻转后运行。配置对象内部选项、枚举、运行时数据条件详见分支表。", "",
                "|ID|参数|base|small|branch|尚未传入|",
                "|---|---|---|---|---|---|"]
    both = total = 0
    changed_sources = {p: [] for p in ("small", "branch")}
    for k, e in entries.items():
        runs = {p: record(folder, k) for p, folder in paths.items() if p != "branch" or k in ALT}
        for p, ref in (("small", "base"), ("branch", "small")):
            if p in runs and runs[p]["asc_sha256"] != runs[ref]["asc_sha256"]:
                changed_sources[p].append(k)
        sizes = {}
        seen = set()
        for p in plans:
            if p not in runs:
                continue
            r = runs[p]
            tensors = [*r["inputs"].values(), *r["indirect"]]
            sizes[p] = sum(math.prod(t[1]) for t in tensors if isinstance(t, list))
            if p in totals:
                totals[p] += sizes[p]
            if r["asc_sha256"] not in seen:
                seen.add(r["asc_sha256"])
                plans[p].append(k)
        smaller += int(sizes["small"] < sizes["base"])
        why, focus = notes[k]
        link = f"{upstream(e)}#L{e['upstream_line']}"
        local = f"{e['file']}#L{e['line']}"
        delta = [f"{n}={v}" for n, v in ALT.get(k, {}).items()]
        if k in DATA:
            delta.append(DATA[k])
        changed = "，".join(delta)
        if "branch" in runs:
            changed += " · " + ("+".join(runs["branch"]["vf"]).upper() or "仅搬运")
        if "branch" in runs and sizes["branch"] < sizes["small"]:
            changed += " · 更小 " + primary(k, runs["branch"])
        branch = f"[{changed}](evidence/branch/{k}.json)" if "branch" in runs else "—"
        labels = [f"[{primary(k,runs[p])}]({paths[p].as_posix()}/{k}.json)" for p in ("base","small")]
        table.append(f"|[{k}](BRANCHES.md#{k.lower()})|[`{e['name']}`]({local})|"
                     f"[{e['repo']}/`{e['path']}:{e['upstream_line']}`]({link})|"
                     f"{' → '.join(labels)}|{why}|{branch}|{focus}|")
        details.extend(["", f"## {k}", "", f"[`{e['name']}`]({link}) · {why}。", "", focus, "",
                        "|实参|base|small|branch|","|---|---|---|---|"])
        names = dict.fromkeys(n for r in runs.values() for n in r["parameters"])
        for name in names:
            cells = [runs.get(p, {}).get("parameters", {}).get(name, "—") for p in paths]
            boolean = {"True", "False"} & set(cells)
            if boolean:
                total += 1
                both += int(len(boolean) == 2)
                missing = ", ".join(sorted({"True", "False"} - boolean)) or "已测两值"
                switches.append(f"|[{k}](BRANCHES.md#{k.lower()})|{name}|" + "|".join(cells) + f"|{missing}|")
            details.append(f"|{name}|" + "|".join(f"`{v}`" for v in cells) + "|")
        details.append("")
        for p,r in runs.items():
            stem = paths[p].as_posix() + "/" + k
            relation = ""
            if p != "base":
                relative = "base" if p == "small" else "small"
                relation = f" · 与 {relative} 的 ASC " + ("不同" if k in changed_sources[p] else "相同")
            details.append(f"* [{p}]({stem}.json) · [生成代码]({stem}.asc)" + relation + " · " + ", ".join(r["checked"]))
        cond = conditions(e)
        details.extend(["",f"静态条件共 {len(cond)} 项。",""])
        for line, op, expr in cond:
            details.append(f"* [L{line}]({e['file']}#L{line}) {op} `{expr}`")
        matrix[k] = dict(name=e["name"], upstream=link, local=local, rationale=why, review=focus,
                         alternate=changed, conditions=cond, tensor_elements=sizes,
                         runs={p:dict(record=paths[p].as_posix()+"/"+k+".json", **{
                             n:r[n] for n in ("parameters","inputs","indirect","checked","status","asc_sha256","vf")
                         }) for p,r in runs.items()})
    plan = ["# 分批验证建议", "",
        f"按入口计，{smaller} 个 small 用例的张量元素总数低于 base。合计从 {totals['base']:,} 降到 {totals['small']:,}。按 JSON 的 inputs 张量和 indirect 表中形状乘积求和，包含输出缓冲区，不按 dtype 加权，不含编译器内部缓冲。这不是仿真时间、指令数或峰值内存。",
        "",
        "## 先验证编译，再补数据分支", "",
        "下面按入口和 A5 生成的 ASC 文件 SHA-256 分组，每组优先选择 small，再选 branch，最后选 base。仅用于安排优先级。切换到 A6 或换编译器后应重新比较生成代码。相同源码仍可能有不同的动态循环、尾块和精度行为。",
        "",
        "以下分组来自 A5。脚本也接受 Ascend960，在已配置的 A6 仿真环境中请使用独立输出目录。", ""]
    for p, ids in plans.items():
        plan.extend([f"### {p} · {len(ids)} 项", "", "需求清单见 [shape 表](SHAPES.md)。", "",
                     "```bash", f"python run.py --profile {p} " + " ".join(ids) + f" --out runs/priority-{p}", "```", ""])
    plan.extend(["## 其余数据用例", "",
                 "以下用例的 ASC 在同一入口已经出现过。完整回归仍应执行这些用例。若不需要分批，直接按 README 的三个完整命令运行。",""])
    for p in ("branch", "base"):
        rest = [k for k, e in matrix.items() if p in e["runs"] and k not in plans[p]]
        plan.extend([f"### {p} · 另 {len(rest)} 项", "", "```bash",
                     f"python run.py --profile {p} " + " ".join(rest) + f" --out runs/extra-{p}", "```", ""])
    Path("PLAN.md").write_text("\n".join(plan), encoding="utf8", newline="\n")
    print({p: len(v) for p,v in changed_sources.items()})
    print(f"{both}/{total} Boolean parameters exercised both ways")
    switches.insert(3, f"\n按入口分别计数，{total} 个布尔实参中有 {both} 个传入过两种取值。")
    for file, lines in (("SWITCHES.md",switches), ("SHAPES.md",table),("BRANCHES.md",details)):
        Path(file).write_text("\n".join(lines).rstrip()+"\n", encoding="utf8", newline="\n")
    Path("matrix.json").write_text(json.dumps(matrix, ensure_ascii=False, indent=2)+"\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    generate()
