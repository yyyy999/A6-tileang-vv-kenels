"""Rebuild the frozen, standalone operator modules from upstream Git blobs."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess

PINS = {
    "di": (
        "DeepInfer",
        "cdd32f0ce5827ccdb817745d961d27c5353ec61e",
        "deepinfer/model_executor/layers/tilelang_ops/",
    ),
    "tk": ("TileKernels", "370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18", "tile_kernels/"),
}
SUPPORT = {
    "di": {"cache_common.py", "common.py"},
    "tk": {
        "config.py",
        "utils.py",
        "engram/utils.py",
        "moe/sqrt_softplus.py",
        "quant/common.py",
        "quant/rstd.py",
        "quant/stochastic_rounding.py",
        "quant/types.py",
    },
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def extract(key, repo):
    name, sha, prefix = PINS[key]

    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args])

    Path(f"LICENSE.{name}").write_bytes(git("show", sha + ":LICENSE"))
    for path in git("ls-tree", "-r", "--name-only", sha, prefix).decode().splitlines():
        rel = path.removeprefix(prefix)
        if not rel.endswith(".py") or rel.endswith("__init__.py"):
            continue
        raw = git("show", sha + ":" + path)
        source = raw.decode()
        keep = rel.startswith("asc/") if key == "di" else rel.endswith("_asc.py")
        if not keep and rel not in SUPPORT[key]:
            if "tilelang.ascend" in source and "@tilelang.jit" in source:
                raise ValueError(f"Unclassified source {path}")
            continue
        dest = Path("kernels", key, rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if key == "tk" and rel == "config.py":
            probe = "    return os.path.exists('/dev/davinci_manager')"
            if source.count(probe) != 1:
                raise ValueError("Unexpected TileKernels device probe")
            source = source.replace(probe, """    # Simulators may expose torch.npu without a physical device node.
    if os.path.exists('/dev/davinci_manager'):
        return True
    npu = getattr(torch, 'npu', None)
    return npu is not None and npu.is_available()""")
        if rel == "cache_common.py":
            source = source.split("_BYTE_KV_CACHE_FORMATS:")[0]
            source = "".join(
                line
                for line in source.splitlines(True)
                if not line.startswith(("import pytest", "from tile_kernels", "from deepinfer import"))
            )
        source = source.replace("deepinfer.model_executor.layers.tilelang_ops.", "kernels.di.")
        source = source.replace("from tile_kernels", "from kernels.tk").replace(
            "import tile_kernels\n", "import kernels.tk as tile_kernels\n"
        )
        source = f"# Extracted from deepseek-ai/{name} {sha[:12]}: {path}. Local imports adapted.\n" + source
        dest.write_bytes(source.encode())
        entries = []
        for fun in ast.parse(source).body:
            if isinstance(fun, ast.FunctionDef) and any(
                ast.unparse(d).startswith("tilelang.jit") for d in fun.decorator_list
            ):
                entries.append(dict(name=fun.name, line=fun.lineno, upstream_line=fun.lineno - 1))
        yield dict(
            repo=name,
            ref=sha,
            path=path,
            source_sha256=digest(raw),
            file=dest.as_posix(),
            sha256=digest(dest.read_bytes()),
            entries=entries,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("deepinfer")
    parser.add_argument("tilekernels")
    args = parser.parse_args()
    files = [*extract("di", args.deepinfer), *extract("tk", args.tilekernels)]
    Path("kernels/tk/__init__.py").write_bytes(
        b"from .config import get_max_ub_per_vector_core, get_num_vec_cores\n"
    )
    Path("manifest.json").write_bytes((json.dumps(files, indent=2) + "\n").encode())
    print(sum(len(f["entries"]) for f in files), "entries")
