"""Validate a complete run against this checkout, and emit a browsable table."""

import argparse
import re
import hashlib
import json
from pathlib import Path

from run import inventory, ROOT, check_vf


def audit(folder, emit=False, profile="base"):
    import small

    entries = inventory()
    if profile == "branch":
        entries = {k: entries[k] for k in small.ALT}
    driver = json.loads((folder / "driver.json").read_text(encoding="utf-8"))
    expected = {
        "cases.py",
        "small.py",
        "inputs.py",
        "run.py",
        "mhc.py",
        "checks.py",
        "kernels/tk/__init__.py",
        "manifest.json",
    }
    if set(driver) != expected:
        raise ValueError("Incomplete driver manifest")
    for name, digest in driver.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Driver changed: " + name)
    table = [
        "# A5 算子清单",
        "",
        "点击入口查看独立源码。记录包含特化参数、实际 shape、stride、核类型、校验对象和生成代码的 SHA-256。",
        "参考对比只覆盖记录中列出的输出或切片。性质检查的具体条件见 [checks.py](checks.py)。",
        "",
        "| ID | JIT 入口 | 上游 | AIV 类型 | A5 | 输出检查 | 记录 |",
        "|---|---|---|---|---|---|---|",
    ]
    counts = {}
    for key, entry in entries.items():
        p = folder / (key + ".json")
        r = json.loads(p.read_text(encoding="utf-8"))
        if (
            r["profile"] != profile
            or r["id"] != key
            or r["name"] != entry["name"]
            or r["source"] != entry["sha256"]
            or r["status"] != "PASS"
            or not r["checked"]
            or set(r["core"]) != {"vector"}
            or "950" not in r["environment"]["device"]
        ):
            raise ValueError("Missing or inconsistent evidence: " + key)
        asc = p.with_suffix(".asc")
        if not asc.exists() or hashlib.sha256(asc.read_bytes()).hexdigest() != r["asc_sha256"]:
            raise ValueError("Generated source changed: " + key)
        code = asc.read_text(encoding="utf-8")
        if re.findall(r"__global__\s+__(\w+)__", code) != r["core"]:
            raise ValueError("Incorrect core metadata: " + key)
        if [mode for mode in ("simd", "simt") if "__" + mode + "_vf__" in code] != r["vf"]:
            raise ValueError("Incorrect VF metadata: " + key)
        check_vf(key, profile, r["vf"], code)
        kind = " + ".join(s.upper() for s in r["vf"]) or "仅搬运"
        label = "性质检查" if any(s.startswith("invariant:") for s in r["checked"]) else "参考对比"
        for k in (entry["repo"], kind, label):
            counts[k] = counts.get(k, 0) + 1
        link = (
            f"https://github.com/deepseek-ai/{entry['repo']}/blob/{entry['ref']}/"
            f"{entry['path']}#L{entry['upstream_line']}"
        )
        table.append(
            f"| {key} | [`{entry['name']}`]({entry['file']}#L{entry['line']}) | "
            f"[{entry['repo']} · {entry['path']}:{entry['upstream_line']}]({link}) | {kind} | PASS | {label} | [JSON]({p.as_posix()}) · [ASC]({asc.as_posix()}) |"
        )
    print(len(entries), counts)
    if emit and profile != "base":
        raise ValueError("Use catalog.py for small and branch tables")
    if emit:
        (ROOT / "OPERATORS.md").write_text("\n".join(table) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=None)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--profile", choices=["base", "small", "branch"], default="base")
    args = parser.parse_args()
    path = args.folder or Path("evidence", "a5" if args.profile == "base" else args.profile)
    audit(path, args.table, args.profile)
