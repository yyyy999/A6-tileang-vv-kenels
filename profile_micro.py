"""Capture and audit A5 vector counters for the fixed perf_micro set."""

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

from perf_micro import CASES, digest, run


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parse_task(basic):
    (info,) = rows(basic)
    if info["Op Type"].lower() != "vector":
        raise ValueError(f"unexpected task {info}")
    (pipes,) = basic.parent.glob("PipeUtilization*.csv")
    blocks = [r for r in rows(pipes) if r["aiv_total_cycles"] not in ("NA", "")]
    if len({r["block_id"] for r in blocks}) != len(blocks) or len(blocks) != int(info["Block Dim"]):
        raise ValueError(f"incomplete block counters in {pipes}")
    values = [int(b["aiv_total_cycles"]) for b in blocks]
    slow = blocks[values.index(max(values))]
    duration = float(info["Task Duration(us)"])
    if min(values) <= 0 or not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"invalid counters in {basic}")
    return dict(
        symbol=info["Op Name"],
        task_us=duration,
        blocks=len(values),
        freq_mhz=int(info["Current Freq"]),
        rated_mhz=int(info["Rated Freq"]),
        peak_cycles=max(values),
        peak_block=int(slow["block_id"]),
        block_median_cycles=statistics.median(values),
        sum_cycles=sum(values),
        **{f"{p}_ratio": float(slow[f"aiv_{p}_ratio"]) for p in ("vec", "scalar", "mte2", "mte3")},
    )


def write_csv(file, data):
    with file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def audit(root, ids, repeats):
    # Preserve original msprof sample numbers if a documented round was excluded.
    selection = root / "selection.json"
    rounds = json.loads(selection.read_text())["rounds"] if selection.exists() else list(range(1, repeats + 1))
    if not rounds or len(set(rounds)) != len(rounds) or not set(rounds) <= set(range(1, repeats + 1)):
        raise ValueError("invalid round selection")
    print("PMU samples:", rounds)
    entries = run.inventory()
    spec = json.loads((run.ROOT / "perf_micro_inputs.json").read_text())
    event = root / "event"
    driver = (event / "driver.json").read_bytes()
    for name, sha in json.loads(driver).items():
        if digest((run.ROOT / name).read_bytes()) != sha:
            raise ValueError(f"driver changed: {name}")
    symbols = {}
    cases = {}
    for key in ids:
        row = json.loads((event / f"{key}.json").read_text())
        if (
            row["status"] != "PASS"
            or row["profile"] != "perf_micro"
            or row["id"] != key
            or row["mode"] != "event"
            or any(row[field] != spec[key][field] for field in ("name", "parameters", "inputs", "seed"))
            or row["source"] != entries[key]["sha256"]
            or not row["checked"]
            or row["asc_sha256"] != digest((event / f"{key}.asc").read_bytes())
            or row["event_median_us"] != statistics.median(row["event_us"])
        ):
            raise ValueError(key)
        cases[key] = row
        for symbol in row["symbols"]:
            if symbol in symbols:
                raise ValueError(f"duplicate symbol {symbol}")
            symbols[symbol] = key
    captures = []
    by_block = {}
    for i in rounds:
        folder = root / f"pmu{i}"
        check = folder / "check"
        if "[ERROR]" in (folder / "msprof.log").read_text(errors="replace"):
            raise ValueError(f"profiler error in {folder}")
        if (check / "driver.json").read_bytes() != driver:
            raise ValueError(f"driver mismatch in {check}")
        for key in ids:
            other = json.loads((check / f"{key}.json").read_text())
            if other["mode"] != "range" or digest((check / f"{key}.asc").read_bytes()) != other["asc_sha256"]:
                raise ValueError(f"unexpected capture mode or ASC in {folder} for {key}")
            if any(
                other[k] != cases[key][k]
                for k in (
                    "id",
                    "seed",
                    "source",
                    "environment",
                    "parameters",
                    "inputs",
                    "checked",
                    "status",
                    "asc_sha256",
                    "symbols",
                )
            ):
                raise ValueError(f"mismatch in {folder} for {key}")
        seen = set()
        for basic in sorted(folder.rglob("OpBasicInfo*.csv")):
            t = parse_task(basic)
            symbol = t["symbol"]
            if symbol not in symbols or symbol in seen:
                raise ValueError(f"unmatched or duplicate {symbol} in {folder}")
            seen.add(symbol)
            (pipe,) = basic.parent.glob("PipeUtilization*.csv")
            for b in rows(pipe):
                if b["aiv_total_cycles"] not in ("NA", ""):
                    block = (symbols[symbol], symbol, int(b["block_id"]))
                    by_block.setdefault(block, []).append(int(b["aiv_total_cycles"]))
            captures.append(dict(id=symbols[symbol], sample=i, **t, raw=basic.relative_to(root).as_posix()))
        if seen != set(symbols):
            raise ValueError(f"missing in {folder}: {set(symbols) - seen}")
    summary = []
    for symbol, key in symbols.items():
        tasks = [r for r in captures if r["symbol"] == symbol]
        med = statistics.median
        if len({r["blocks"] for r in tasks}) != 1:
            raise ValueError(f"block count changed for {symbol}")
        peaks = [r["peak_cycles"] for r in tasks]
        summary.append(
            dict(
                id=key,
                symbol=symbol,
                blocks=tasks[0]["blocks"],
                samples=len(tasks),
                peak_cycles_median=med(peaks),
                peak_cycles_min=min(peaks),
                peak_cycles_max=max(peaks),
                task_us_median=med(r["task_us"] for r in tasks),
                **{
                    f"{p}_ratio_median": med(r[f"{p}_ratio"] for r in tasks)
                    for p in ("vec", "scalar", "mte2", "mte3")
                },
                all_freq_rated=all(r["freq_mhz"] == r["rated_mhz"] > 0 for r in tasks),
            )
        )
    blocks = []
    for (key, symbol, bid), cycles in sorted(by_block.items()):
        if len(cycles) != len(rounds):
            raise ValueError(f"missing block {symbol} {bid}")
        blocks.append(dict(id=key, symbol=symbol, block_id=bid, cycles_median=statistics.median(cycles),
                           cycles_min=min(cycles), cycles_max=max(cycles),
                           **{f"cycles_{i}": c for i, c in zip(rounds, cycles, strict=True)}))
    write_csv(root / "blocks.csv", blocks)
    write_csv(root / "samples.csv", captures)
    write_csv(root / "summary.csv", summary)
    print((root / "summary.csv").read_text())


def invoke(cmd, log):
    print(" ".join(cmd), flush=True)
    with log.open("x") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--audit", action="store_true")
    opts = ap.parse_args()
    root, ids = opts.out, opts.ids or list(CASES)
    if opts.repeats <= 0 or len(set(ids)) != len(ids) or set(ids) - CASES.keys():
        ap.error("invalid case list or sample count")
    if not opts.audit:
        root.mkdir(exist_ok=False, parents=True)
        app = [sys.executable, "perf_micro.py", *ids]
        invoke([*app, "--mode", "event", "--out", str(root / "event")], root / "event.log")
        for i in range(1, opts.repeats + 1):
            folder = root / f"pmu{i}"
            folder.mkdir()
            invoke(
                [
                    "msprof",
                    "op",
                    "--aic-metrics=PipeUtilization",
                    "--replay-mode=range",
                    "--mstx=true",
                    "--mstx-include=vv",
                    "--warm-up=5",
                    f"--launch-count={len(ids) + int('D00' in ids)}",
                    f"--output={folder}",
                    *app,
                    "--mode",
                    "range",
                    "--out",
                    str(folder / "check"),
                ],
                folder / "msprof.log",
            )
            if "[ERROR]" in (folder / "msprof.log").read_text(errors="replace"):
                raise RuntimeError(f"msprof reported an error, see {folder}/msprof.log")
    audit(root, ids, opts.repeats)


if __name__ == "__main__":
    main()
