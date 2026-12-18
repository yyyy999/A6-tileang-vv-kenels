"""Inspect a recorded case offline or run it on Ascend 950 or 960."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from run import ROOT, inventory


# Only the leading extent of these scratch tensors depends on the AIV count.
# Values are elements (D00) or partial rows per AIV. Eager mHC uses positional keys.
CORE_EXTENTS = {
    "D00": {"core_offsets": 8},
    "T01": {"grad_w_partial": 1},
    "T06": {"col_sumsq_partial": 1},
    "T12": {"5": 1, "6": 1},
    "T25": {"8": 1, "9": 1},
    "T26": {"8": 1, "9": 1},
    "T36": {"weight_grad_partial": 1},
}


def check_case(info, result, report):
    cores = result["environment"]["cores"]
    if type(cores) is not int or cores <= 0:
        raise RuntimeError(f"Invalid vector core count. Inspect {report}")
    expected = deepcopy(info)
    if "num_vec_cores" in expected["parameters"]:
        expected["parameters"]["num_vec_cores"] = str(cores)
    for name, factor in CORE_EXTENTS.get(info["id"], {}).items():
        shape = expected["inputs"][name][1]
        if shape[0] != factor * info["previous_cores"]:
            raise RuntimeError(f"Unexpected archived shape for {name}")
        shape[0] = factor * cores
    for field in ("parameters", "inputs", "indirect", "checked"):
        if result[field] != expected[field]:
            raise RuntimeError(f"Unexpected {field} for {cores} AIVs. Inspect {report}")


def describe(operator, profile="small"):
    entries = inventory()
    key = {v["name"]: k for k, v in entries.items()}.get(operator, operator)
    if key not in entries:
        raise ValueError(f"Unknown operator {operator!r}. See python run.py --list")
    item = json.loads((ROOT / "matrix.json").read_text(encoding="utf-8"))[key]
    if item["name"] != entries[key]["name"]:
        raise ValueError(f"Stale matrix entry: {key}")
    if profile == "minimum":
        # Favor the regular small path on ties. Do not synthesize new shapes.
        profile = min((p for p in ("small", "branch", "base") if p in item["runs"]),
                      key=item["tensor_elements"].get)
    if profile not in item["runs"]:
        raise ValueError(f"{key} has no {profile} case. Available: {', '.join(item['runs'])}")
    case = item["runs"][profile]
    recorded = json.loads((ROOT / case["record"]).read_text(encoding="utf-8"))
    if (recorded["id"] != key or recorded["profile"] != profile or recorded["status"] != "PASS"
            or recorded["source"] != entries[key]["sha256"]
            or any(recorded[k] != case[k] for k in ("parameters", "inputs", "indirect", "asc_sha256", "vf"))):
        raise ValueError(f"Inconsistent record: {key} / {profile}")
    return dict(id=key, name=item["name"], profile=profile, upstream=item["upstream"],
                local=item["local"], tensor_elements=item["tensor_elements"][profile],
                path="+".join(case["vf"]).upper() or "copy only",
                branch_change=item["alternate"] if profile == "branch" else None,
                parameters=case["parameters"], inputs=case["inputs"], indirect=case["indirect"],
                checked=case["checked"], previous_record=case["record"], previous_cores=recorded["environment"]["cores"])


def run_case(operator, profile="small"):
    """Run a single existing case. Return the fresh report path or propagate failure."""
    info = describe(operator, profile)
    key, selected = info["id"], info["profile"]
    (ROOT / "runs").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"{key}-{selected}-", dir=ROOT / "runs"))
    print(f"{key} {info['name']} profile={selected} path={info['path']} output={out}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "run.py"), key, "--profile", selected, "--out", str(out)],
                   cwd=ROOT, check=True)
    report = out / f"{key}.json"
    result = json.loads(report.read_text(encoding="utf-8"))
    if (result["status"] != "PASS" or result["id"] != key or result["profile"] != selected
            or not result["checked"] or not report.with_suffix(".asc").is_file()):
        raise RuntimeError(f"Incomplete run: {report}")
    check_case(info, result, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operator", help="ID or JIT function name")
    parser.add_argument("--profile", choices=["small", "minimum", "branch", "base"], default="small")
    parser.add_argument("--show", action="store_true", help="Print recorded arguments without launching an NPU")
    args = parser.parse_args()
    try:
        if args.show:
            print(json.dumps(describe(args.operator, args.profile), indent=2, ensure_ascii=False))
        else:
            print(run_case(args.operator, args.profile))
    except ValueError as exc:
        parser.error(str(exc))
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
