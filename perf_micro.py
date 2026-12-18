"""Reproducible perf_micro inputs, CPU checks and direct Ascend launches."""

import argparse
import ast
from dataclasses import asdict
import hashlib
import importlib
import json
import re
import statistics
import sys
from pathlib import Path

import run

# Positional specialization prefix, dynamic axes, extra specialization arguments.
# All other compile-time options come from the same pinned cases as run.py.
CASES = {
    "D15": ((16384,), dict(total_q=1), {}),
    "T22": ((), dict(num_tokens=16, hidden=512), {}),
    "D45": ((), dict(n=64, num_blocks=2), dict(simt_store=True)),
    "T30": ((), dict(num_tokens=112), {}),
    "D37": ((4096,), dict(num_tokens=2), {}),
    "D00": ((512, 16), dict(num_rows=65, valid_blocks_size=65), {}),
    "T01": ((256,), dict(num_tokens=57), {}),
    "D29": ((), dict(batch_size=2, total_q_c=512, contrib_pad_len=256), {}),
    "T37": ((), dict(batch=1, num_tokens=16), {}),
    "D16": (
        (),
        dict(batch=4, seqlen_ro=4, num_blocks=1),
        dict(store_cache=True, heads_per_simd=1, pipeline_stages=3, small_batch=False),
    ),
    "D43": ((64, 32, 2, 1024), {}, {}),
    "T00": ((512,), {}, {}),
    "T42": ((512, 512), dict(num_tokens=32), {}),
    "T27": ((), dict(num_tokens=4), {}),
}
SEED = 1217


def fixture(key, prim):
    import torch
    import inputs

    def tensor(shape, dt=torch.float32):
        if dt.is_floating_point:
            return (torch.rand(shape) * 0.25 + 0.125).to(dt)
        return torch.zeros(shape, dtype=dt)

    dims = CASES[key][1]
    if key == "T22":
        n, h = dims["num_tokens"], dims["hidden"]
        shapes = [(2, n, 24), (2, n), (3,), (24,), (n, 4, h), (n, 4), (n, 16), (n, h)]
        a = {j: tensor(s, torch.bfloat16 if j in (4, 7) else torch.float32) for j, s in enumerate(shapes)}
        # Use residual energy for the two partial sums; avoid saturating all gates.
        a[1] = a[4].float().reshape(n, 2, -1).square().sum(-1).T.contiguous()
        return a
    if key == "T27":
        return {j: tensor((dims["num_tokens"], 4, 4)) for j in (0, 1)}
    a = {}
    for p in prim.params:
        if p not in prim.buffer_map:
            a[str(p)] = inputs.SCALARS.get(str(p), 0)
            continue
        b = prim.buffer_map[p]
        shape = [inputs.dimension(ast.parse(str(d), mode="eval").body, dims) for d in b.shape]
        a[b.name] = tensor(shape, getattr(torch, str(b.dtype)))
    if key == "D15":
        a["temperatures"].fill_(1)
        a["top_p"].fill_(0.9)
        a["top_k"].fill_(16)
        # Unequal winners in both chunks. Top-p is active but k binds first.
        a["logits"][0, ::1024] = torch.linspace(1, 3, 16)
        a["candidate_token_ids"].fill_(-1)
    elif key == "D37":
        a["draft_token_ids"].fill_(17)
        a["draft_probs"].zero_()[:, 17] = 1
        a["probs"].zero_()
        a["probs"][0, 17] = 1
        a["probs"][1, 3073] = 1
    elif key == "D45":
        a["slot_mapping"].copy_(torch.cat((torch.arange(32), 64 + 2 * torch.arange(32))))
    elif key == "D16":
        a["slot_mapping"].copy_(torch.tensor([1, 3, 7, 11]))
        a["positions"].copy_(torch.arange(4))
        angle = torch.outer(torch.arange(4), 10000.0 ** (-torch.arange(32) / 32))
        a["cossin"].copy_(torch.cat((angle.cos(), angle.sin()), 1))
    elif key == "D00":
        a["valid_lens"].fill_(512)
        a["valid_lens"][-1] = 243
    elif key == "D29":
        for k in ("cu_seqlens_q", "cu_seqlens_k", "cu_seqlens_q_c"):
            a[k].copy_(torch.arange(3) * (256 if k.endswith("_c") else 512))
        for k in ("cu_lens", "yoco_contrib_index", "yoco_gathered_reverse_index"):
            a[k].fill_(-1)
    elif key == "D43":
        a["last_hit_position"] = 73
        a["state_cache"].random_(0, 256)
    elif key == "T30":
        a["logical_count"].fill_(1)
        a["logits"].copy_(torch.randn_like(a["logits"]))
    return a


def verify(key, b, y):
    import checks
    import torch

    checked = []

    def check(name, ref, rtol=0, atol=0):
        t = y[name]
        torch.testing.assert_close(t, ref.to(t.dtype), rtol=rtol, atol=atol)
        checked.append(str(name))

    if key == "D00":
        lens = (b["valid_lens"] + 15) // 16
        check("valid_blocks", lens)
        maxima = b["logits"].view(65, 32, 16).amax(-1)
        maxima.scatter_(1, lens.long()[:, None] - 1, torch.inf)
        mask = torch.arange(32) < lens[:, None]
        torch.testing.assert_close(y["block_scores"][mask], maxima[mask], atol=0, rtol=0)
        return checked + ["block_scores (all valid blocks)"]
    if key == "D37":
        check("out", torch.tensor([17, 3073]))
    elif key == "D29":
        check("cu_lens", torch.tensor([[0, 128, 256], [0, 128, 256], [0, 256, 512]]))
        r = torch.arange(128)
        check("yoco_gathered_reverse_index", torch.cat([r + i for i in (256, 0, 384, 128)]))
        check("yoco_contrib_index", torch.cat([r + 128, r + 384]))
    elif key == "D43":
        idx = torch.arange(41, 73)
        ref = torch.empty_like(b["state_tensor"])
        ref[:, idx % 32] = b["state_cache"][:, idx % 64]
        check("state_tensor", ref)
    elif key == "D45":
        slots = b["slot_mapping"].long()
        cache = y["kv_cache"].flatten(0, 1)
        checked += checks.verify(key, b, {"kv_cache": cache[slots].unsqueeze(0)})
        mask = torch.ones(len(cache), dtype=torch.bool)
        mask[slots] = False
        torch.testing.assert_close(cache[mask], b["kv_cache"].flatten(0, 1)[mask])
        checked.append("untouched slots")
    else:
        checked += checks.verify(key, b, y)
        if key == "D15":
            sampled = y["candidate_token_ids"].long()
            if not ((sampled >= 0) & (sampled < 16384) & (sampled % 1024 == 0)).all():
                raise ValueError("sample outside top-16")
            checked.append("candidate_token_ids (support)")
        if key == "D16":
            slots = b["slot_mapping"].long()
            ref = b["kv_cache"].clone().flatten()
            ref[:8192].view(64, 128)[slots] = y["out_quant"].view(torch.uint8)
            ref[8192:].view(64, 4)[slots] = y["out_sf"]
            check("kv_cache", ref.view_as(b["kv_cache"]))
            rec = y["out_quant"].float() * (y["out_sf"].float() - 127).exp2().repeat_interleave(32, -1)
            torch.testing.assert_close(rec, y["out_bf16"].float(), rtol=0.063, atol=1e-5)
            checked.append("E4M3 reconstruction")
        if key == "T30":
            w = torch.nn.functional.softplus(b["logits"]).sqrt().gather(1, y["topk_idx"].long())
            check("topk_weights", w / w.sum(-1, keepdim=True), 2e-5, 2e-5)
        if key == "T37":
            ref = (
                b["x"].float()
                * torch.rsqrt(b["x"].float().square().mean(-1, keepdim=True) + 1e-6)
                * b["weight"]
            )
            check("out_bf16", ref, 0.008, 0.001)
            rec = y["out"].float() * y["out_sf"].float().repeat_interleave(32, -1)
            torch.testing.assert_close(rec, ref, rtol=0.07, atol=1e-5)
            checked.append("E4M3 reconstruction")
        if key == "T01":
            x, k = b["hidden_states"].float(), b["kv"][:, :4].float()
            g, dot, rx, rk = (b[n] for n in ("gate_score", "dot", "rstd_x", "rstd_kv"))
            go = b["grad_out"].float()
            dg = (go * b["kv"][:, 4:5].float()).sum(-1)
            dd = dg * g * (1 - g) * 0.5 * (rx * rk / dot.abs()).sqrt()
            proj = -dd * dot / x.shape[-1]
            w = b["weight_xk_fused"]
            check("grad_x", go + w * k * dd[..., None] + x * (proj * rx.square())[..., None], 0.008, 0.001)
            dk = w * x * dd[..., None] + k * (proj * rk.square())[..., None]
            torch.testing.assert_close(y["grad_kv"][:, :4].float(), dk, rtol=0.008, atol=0.001)
            checked.append("grad_kv (keys)")
            dw = torch.zeros_like(b["grad_w_partial"])
            for i, row in enumerate(x * k * dd[..., None]):
                dw[i % len(dw)] += row
            check("grad_w_partial", dw, 2e-5, 2e-5)
    return checked


def digest(data):
    return hashlib.sha256(data).hexdigest()


def execute(key, entry, out, mode, samples, limits):
    import torch
    import cases

    torch.manual_seed(SEED)
    prefix, _, options = CASES[key]
    config = (cases.di if key[0] == "D" else cases.tk)[entry["name"]]
    config = prefix + config[len(prefix) :]
    extra = {**cases.extra.get(key, {}), **options}
    config, extra, named = run.parameters(entry, config, extra, None)
    fn = getattr(importlib.import_module(entry["file"][:-3].replace("/", ".")), entry["name"])
    eager = key in ("T22", "T27")
    prim = None if eager else fn.get_tir(*config, **extra)
    before = fixture(key, prim)
    shapes = {
        str(k): dict(
            dtype=str(v.dtype),
            shape=list(v.shape),
            stride=list(v.stride()),
            sha256=digest(v.view(torch.uint8).numpy().tobytes()),
        )
        if torch.is_tensor(v)
        else v
        for k, v in before.items()
    }
    args = {k: v.to("npu") if torch.is_tensor(v) else v for k, v in before.items()}
    if eager:
        tensors = list(args.values())

        def launch():
            return fn(*tensors, *config, **extra)
    else:
        kernel = fn(*config, **extra)
        tensors = [v for i, v in enumerate(args.values()) if i not in (kernel.out_idx or [])]

        def launch():
            return kernel(*tensors)

    def validate():
        import torch

        torch.npu.synchronize()
        after = {k: v.cpu() for k, v in args.items() if torch.is_tensor(v)}
        return verify(key, before, after)

    def capture_source():
        source = fn.get_kernel_source(*tensors, *config, **extra) if eager else kernel.get_kernel_source()
        (out / f"{key}.asc").write_bytes(source.encode())
        limits.check_source(key, source)
        return source

    source = capture_source() if limits.check_before_launch else None
    torch.npu.synchronize()
    if mode == "range":
        # CANN MSTX host ranges leave the generated device code unchanged.
        import mstx

        span = mstx.range_start("vv")
        try:
            _result = launch()
        finally:
            mstx.range_end(span)
    else:
        _result = launch()
    checked = validate()
    if source is None:
        source = capture_source()
    kinds = re.findall(r"__global__\s+__(\w+)__", source)
    names = re.findall(r"__global__\s+__vector__\s+void\s+(\w+)", source)
    if len(names) != (2 if key == "D00" else 1) or set(kinds) != {"vector"}:
        raise ValueError(f"unexpected kernels {names} {kinds}")
    run.check_vf(key, "perf_micro", [x for x in ("simd", "simt") if "__" + x + "_vf__" in source], source)
    row = dict(
        parameters=named,
        inputs=shapes,
        checked=checked,
        symbols=names,
        asc_sha256=digest(source.encode()),
        seed=SEED,
    )
    if mode == "event":
        # No host-to-device copy or CPU reference in the measured intervals.
        for _ in range(5):
            _result = launch()
        torch.npu.synchronize()
        times = []
        for _ in range(samples):
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(20):
                _result = launch()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1000 / 20)
        row.update(event_us=times, event_median_us=statistics.median(times), batch=20, warmup=5)
        validate()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--mode", choices=("check", "event", "range"), default="check")
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--out", type=Path)
    opt = parser.parse_args()
    entries = run.inventory()
    ids = opt.ids or list(CASES)
    if set(ids) - CASES.keys() or len(set(ids)) != len(ids) or opt.samples < 1:
        parser.error("invalid or duplicate ID, or invalid sample count")
    if opt.list:
        for key in ids:
            print(key, entries[key]["name"], CASES[key])
        return
    if not opt.out:
        parser.error("specify a fresh --out directory")
    import tilelang
    import torch
    import torch_npu

    torch.npu.set_device(0)
    device = torch.npu.get_device_properties(0)
    family = run.device_family(device.name)
    limits = run.limits_for(device)
    if opt.mode != "check" and (family != "A5" or device.vector_core_num != 56):
        raise RuntimeError(
            f"A5 Event/PMU capture requires Ascend 950 / 56 AIV, got {device}. Use --mode check for simulation."
        )
    env = dict(
        device=device.name,
        cores=run.vector_cores(device),
        limits=asdict(limits),
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        tilelang=tilelang.__version__,
    )
    opt.out.mkdir(parents=True, exist_ok=False)
    files = [
        "perf_micro.py",
        "aiv_hardware.py",
        "cases.py",
        "checks.py",
        "inputs.py",
        "manifest.json",
        "run.py",
        "small.py",
        "kernels/tk/__init__.py",
    ]
    driver = {s: digest((run.ROOT / s).read_bytes()) for s in files}
    (opt.out / "driver.json").write_text(json.dumps(driver, indent=2) + "\n")
    failures = []
    for key in ids:
        e = entries[key]
        row = dict(
            id=key, name=e["name"], source=e["sha256"], environment=env, profile="perf_micro", mode=opt.mode
        )
        try:
            row.update(execute(key, e, opt.out, opt.mode, opt.samples, limits))
            row.update(status="PASS")
        except Exception as exc:
            import traceback

            traceback.print_exc()
            failures.append(key)
            row.update(status="FAIL", error=str(exc)[:2000])
        (opt.out / f"{key}.json").write_text(json.dumps(row, indent=2) + "\n")
        print(key, e["name"], row["status"], row.get("event_median_us", ""), flush=True)
    if failures:
        sys.exit("failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
