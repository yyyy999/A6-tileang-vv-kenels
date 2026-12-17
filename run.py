"""Run the pinned Ascend JITs directly. No fallback to upstream packages or CPU."""

import argparse
import hashlib
import importlib
import json
import os
import re
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("TILELANG_DEFAULT_TARGET", "ascend")


def inventory():
    entries = {}
    for f in json.loads((ROOT / "manifest.json").read_text()):
        if hashlib.sha256((ROOT / f["file"]).read_bytes()).hexdigest() != f["sha256"]:
            raise ValueError("Source changed: " + f["file"])
        tag = f["repo"][0]
        for e in f["entries"]:
            key = "%s%02d" % (tag, sum(k.startswith(tag) for k in entries))
            entries[key] = dict(f, **e)
    if len(entries) != 99:
        raise ValueError("Expected 99 upstream entry points")
    return entries


def execute(key, entry, folder):
    import torch
    import checks
    import cases
    import inputs
    import mhc

    torch.manual_seed(1217)
    n = int(key[1:])
    config = (cases.di if key.startswith("D") else cases.tk)[entry["name"]]
    extra = cases.extra.get(key, {})
    fn = getattr(importlib.import_module(entry["file"][:-3].replace("/", ".")), entry["name"])
    print(key, entry["name"], "config", config, extra, flush=True)
    if key.startswith("T") and 9 <= n <= 28:
        tensors, keep = mhc.prepare(n)
        args = dict(enumerate(tensors))
        call = lambda: fn(*tensors, *config, **extra)
        kernel = None
    else:
        p = fn.get_tir(*config, **extra)
        args, keep = inputs.prepare(key, p)
        kernel = fn(*config, **extra)
        tensors = [v for j, v in enumerate(args.values()) if j not in (kernel.out_idx or [])]
        call = lambda: kernel(*tensors)
    shapes = {
        str(k): [str(v.dtype), list(v.shape), list(v.stride())] if torch.is_tensor(v) else v
        for k, v in args.items()
    }
    print(key, "launch", shapes, flush=True)
    torch.npu.synchronize()

    def snapshot():
        return {k: v.cpu() for k, v in args.items() if torch.is_tensor(v)}

    before = snapshot()
    output = call()
    torch.npu.synchronize()
    source = (
        kernel.get_kernel_source() if kernel is not None else fn.get_kernel_source(*tensors, *config, **extra)
    )
    (folder / (key + ".asc")).write_bytes(source.encode())
    kinds = re.findall(r"__global__\s+__(\w+)__", source)
    if not kinds or set(kinds) != {"vector"}:
        raise ValueError(f"Unexpected kernel types: {kinds}")
    vf = [k for k in ("simd", "simt") if "__" + k + "_vf__" in source]
    if (not vf) != (key in ("D33", "D43", "D44")):
        raise ValueError("Unexpected VF-free kernel")
    after = snapshot()
    if output is not None:
        for j, y in enumerate(output if isinstance(output, (list, tuple)) else [output]):
            if torch.is_tensor(y):
                after[f"return{j}"] = y.cpu()
    for j, y in enumerate(keep):
        after[f"ptr{j}"] = y.cpu()
    checked = checks.verify(key, before, after)
    return dict(
        config=repr((config, extra)),
        inputs=shapes,
        status="PASS",
        checked=checked,
        core=kinds,
        vf=vf,
        asc_sha256=hashlib.sha256(source.encode()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    opts = parser.parse_args()
    entries = inventory()
    if opts.list:
        for k, e in entries.items():
            print(k, e["name"])
        return
    names = {v["name"]: k for k, v in entries.items()}
    keys = [names.get(k, k) for k in opts.ids] or list(entries)
    if set(keys) - entries.keys():
        parser.error("Unknown IDs: " + str(set(keys) - entries.keys()))
    import torch, torch_npu, tilelang

    torch.npu.set_device(0)
    device = torch.npu.get_device_properties(0)
    if "950" not in device.name:
        raise RuntimeError("Expected Ascend950, got " + device.name)
    env = dict(
        device=device.name,
        cores=device.vector_core_num,
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        tilelang=tilelang.__version__,
    )
    print(env, flush=True)
    opts.out.mkdir(parents=True, exist_ok=True)
    if any((opts.out / (k + ".json")).exists() for k in keys):
        parser.error("Choose a fresh --out directory to preserve earlier records")
    driver = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in (
            "manifest.json",
            "cases.py",
            "inputs.py",
            "checks.py",
            "mhc.py",
            "run.py",
            "kernels/tk/__init__.py",
        )
    }
    (opts.out / "driver.json").write_text(json.dumps(driver, indent=2) + "\n")
    failed = 0
    for key in keys:
        e = entries[key]
        report = dict(id=key, name=e["name"], source=e["sha256"], environment=env)
        try:
            report.update(execute(key, e, opts.out))
        except Exception as exc:
            traceback.print_exc()
            report.update(status="FAIL", error=str(exc)[:2000])
            failed += 1
        (opts.out / (key + ".json")).write_text(json.dumps(report, indent=2) + "\n")
        print(key, report["status"], flush=True)
    print("Passed", len(keys) - failed, "of", len(keys), flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
