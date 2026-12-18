"""Validate a complete run against this checkout, and emit a browsable table."""

import argparse
import re
import hashlib
import json
from pathlib import Path

from run import inventory, ROOT, check_vf, device_family


def verify_driver(path, *, perf=False):
    """Pin the original A5 driver records separately from newly executed runs."""
    raw = path.read_bytes()
    driver = json.loads(raw)
    expected = {
        "cases.py",
        "small.py",
        "inputs.py",
        "run.py",
        "perf_micro.py" if perf else "mhc.py",
        "checks.py",
        "kernels/tk/__init__.py",
        "manifest.json",
    }
    if set(driver) != expected:
        raise ValueError("Incomplete driver manifest")
    archive = ROOT / "evidence"
    if perf:
        folders = [archive / "perf_micro" / "event"]
        pinned = "0e609e83fb352eabdeeb7feabcac60afaeabee3280aa5d64d99b93254c9a67a9"
    else:
        folders = [archive / name for name in ("a5", "small", "branch")]
        pinned = "22a30026d8908a1e26251a5e5fe33fb136b214998cb1f2d6e3947b08c7b4f048"
    archived = path.resolve().parent in folders
    if archived:
        if hashlib.sha256(raw).hexdigest() != pinned:
            raise ValueError(f"Archived A5 driver manifest changed: {path}")
        # The archived manifests predate simulator support. Verify the reviewed
        # replacements too, without rewriting any recorded A5 hashes on disk.
        driver["run.py"] = "76261c0ea55cec14587848a89bb5c79e99afd5b8549de706abdda76d0983d629"
        driver["manifest.json"] = "d0383384f98c57c068e0e2d4b4e471979f9489d970261cdbf5169860c24dd9f5"
        if perf:
            driver["perf_micro.py"] = "efc9312bf0251367fee807fbc778d020aa7ff6e66ea1cbe25bc74c779e3afc0f"
    for name, digest in driver.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Driver changed: " + name)
    return archived


def audit(folder, emit=False, profile="base"):
    import small

    entries = inventory()
    if profile == "branch":
        entries = {k: entries[k] for k in small.ALT}
    archived = verify_driver(folder / "driver.json")
    family = "A5" if archived else None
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
        current = device_family(r["environment"]["device"])
        if family is None:
            family = current
        if (
            r["profile"] != profile
            or r["id"] != key
            or r["name"] != entry["name"]
            or r["source"] != entry["sha256"]
            or r["status"] != "PASS"
            or not r["checked"]
            or set(r["core"]) != {"vector"}
            or current != family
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
        if family != "A5":
            raise ValueError("OPERATORS.md is reserved for the A5 baseline")
        (ROOT / "OPERATORS.md").write_text("\n".join(table) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=None)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--profile", choices=["base", "small", "branch"], default="base")
    args = parser.parse_args()
    path = args.folder or Path("evidence", "a5" if args.profile == "base" else args.profile)
    audit(path, args.table, args.profile)
