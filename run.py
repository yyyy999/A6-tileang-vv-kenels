"""Run the pinned Ascend JITs directly. No fallback to upstream packages or CPU."""

import argparse
import ast
from dataclasses import asdict
import hashlib
import importlib
import json
import os
import re
from pathlib import Path
import sys
import traceback

from aiv_hardware import device_family, limits_for, vector_cores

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


def parameters(entry, config, extra, alternate):
    """Bind eager suffix arguments and lazy specializations to upstream names."""
    import small

    tree = ast.parse((ROOT / entry["file"]).read_text(encoding="utf8"))
    func = next(t for t in tree.body if isinstance(t, ast.FunctionDef) and t.name == entry["name"])
    sig = func.args
    params = [a.arg for a in sig.args]
    eager = entry["name"].startswith(("mhc_", "expand_to_mhc_"))
    if eager:
        params = params[-len(config) :]
    args = params[: len(config)]
    defaults = dict(zip([a.arg for a in sig.args][-len(sig.defaults) :], sig.defaults))
    defaults.update({a.arg: d for a, d in zip(sig.kwonlyargs, sig.kw_defaults) if d})
    overrides = small.ALT[alternate] if alternate else {}
    if overrides.keys() - set(params + [a.arg for a in sig.kwonlyargs]):
        raise ValueError("Invalid alternate specialization")
    config = tuple(overrides.get(k, v) for k, v in zip(args, config, strict=True))
    extra = {**extra, **{k: v for k, v in overrides.items() if k not in args}}
    values = {k: ast.unparse(v) for k, v in defaults.items()}
    values.update({k: repr(v) for k, v in zip(args, config)})
    values.update({k: repr(v) for k, v in extra.items()})
    return config, extra, values


def check_vf(key, profile, vf, source):
    # D08 no reduction when hc_mult=1. D09 copies an existing stop flag instead of clearing it.
    mover = key in {"D33", "D43", "D44"} or (profile == "branch" and key in {"D08", "D09"})
    if (not vf) != mover:
        raise ValueError(f"Unexpected VF classification for {key} / {profile}")
    if mover and not all(op in source for op in ("asc_copy_gm2ub", "asc_copy_ub2gm")):
        raise ValueError(f"Missing AIV copies for {key}")


def execute(key, entry, folder, profile, limits):
    import small
    import torch
    import checks
    import cases
    import inputs
    import mhc

    torch.manual_seed(1217)
    n = int(key[1:])
    config = (cases.di if key.startswith("D") else cases.tk)[entry["name"]]
    extra = cases.extra.get(key, {})
    mini = profile != "base"
    alt = profile == "branch"
    if mini:
        prefix = small.PREFIX.get(key, ())
        config = prefix + config[len(prefix) :]
        if key == "T46":
            config = (*config[:2], 1, *config[3:8], 64, *config[9:])
    config, extra, named = parameters(entry, config, extra, key if alt else None)
    fn = getattr(importlib.import_module(entry["file"][:-3].replace("/", ".")), entry["name"])
    print(key, entry["name"], "config", config, extra, flush=True)
    if key.startswith("T") and 9 <= n <= 28:
        tensors, keep = mhc.prepare(n, mini)
        args = dict(enumerate(tensors))
        call = lambda: fn(*tensors, *config, **extra)
        kernel = None
    else:
        p = fn.get_tir(*config, **extra)
        args, keep = inputs.prepare(key, p, mini, alt)
        kernel = fn(*config, **extra)
        tensors = [v for j, v in enumerate(args.values()) if j not in (kernel.out_idx or [])]
        call = lambda: kernel(*tensors)
    shapes = {
        str(k): [str(v.dtype), list(v.shape), list(v.stride())] if torch.is_tensor(v) else v
        for k, v in args.items()
    }
    indirect = [[str(v.dtype), list(v.shape), list(v.stride())] for v in keep]
    # D15 explicitly declares pool_rows=0 when rejection sampling is disabled.
    empty = {k for k, v in args.items() if torch.is_tensor(v) and not v.numel()}
    expected = (
        {"last_nextn_token_logprobs", "last_next_n_token_ids"} if key == "D15" and not config[2] else set()
    )
    if empty != expected or any(not v.numel() for v in keep):
        raise ValueError(f"Unexpected empty buffers: {empty}")
    print(key, "launch", shapes, flush=True)
    torch.npu.synchronize()

    def snapshot():
        return {k: v.cpu() for k, v in args.items() if torch.is_tensor(v)}

    def capture_source():
        source = kernel.get_kernel_source() if kernel is not None else fn.get_kernel_source(*tensors, *config, **extra)
        (folder / (key + ".asc")).write_bytes(source.encode())
        limits.check_source(key, source)
        return source

    source = capture_source() if limits.check_before_launch else None
    before = snapshot()
    output = call()
    torch.npu.synchronize()
    if source is None:
        source = capture_source()
    kinds = re.findall(r"__global__\s+__(\w+)__", source)
    if not kinds or set(kinds) != {"vector"}:
        raise ValueError(f"Unexpected kernel types: {kinds}")
    vf = [k for k in ("simd", "simt") if "__" + k + "_vf__" in source]
    check_vf(key, profile, vf, source)
    after = snapshot()
    if output is not None:
        for j, y in enumerate(output if isinstance(output, (list, tuple)) else [output]):
            if torch.is_tensor(y):
                after[f"return{j}"] = y.cpu()
    for j, y in enumerate(keep):
        after[f"ptr{j}"] = y.cpu()
    checked = checks.verify(key, before, after, mini, alt)
    return dict(
        profile=profile,
        parameters=named,
        config=repr((config, extra)),
        inputs=shapes,
        indirect=indirect,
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
    parser.add_argument("--profile", choices=["base", "small", "branch"], default="base")
    opts = parser.parse_args()
    entries = inventory()
    if opts.profile == "branch":
        import small

        entries = {k: entries[k] for k in small.ALT}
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
    limits = limits_for(device)
    env = dict(
        device=device.name,
        cores=vector_cores(device),
        limits=asdict(limits),
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        tilelang=tilelang.__version__,
    )
    print(env, flush=True)
    opts.out.mkdir(parents=True, exist_ok=True)
    if (opts.out / "driver.json").exists() or any((opts.out / (k + ".json")).exists() for k in keys):
        parser.error("Choose a fresh --out directory to preserve earlier records")
    driver = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in (
            "manifest.json",
            "cases.py",
            "small.py",
            "inputs.py",
            "checks.py",
            "mhc.py",
            "run.py",
            "aiv_hardware.py",
            "kernels/tk/__init__.py",
        )
    }
    (opts.out / "driver.json").write_text(json.dumps(driver, indent=2) + "\n")
    failed = 0
    for key in keys:
        e = entries[key]
        report = dict(id=key, name=e["name"], source=e["sha256"], environment=env)
        try:
            report.update(execute(key, e, opts.out, opts.profile, limits))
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
