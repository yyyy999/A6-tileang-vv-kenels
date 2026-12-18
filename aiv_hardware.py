"""Runtime AIV properties and the fixed layout requirements of the extracted JITs."""

from dataclasses import dataclass
import os
import re


def device_family(name):
    match = re.search(r"Ascend\s*(950|960)(?!\d)", name, re.IGNORECASE)
    if not match:
        raise RuntimeError(f"Expected Ascend950 or Ascend960, got {name}")
    return {"950": "A5", "960": "A6"}[match[1]]


def vector_cores(device, num_sms=0):
    cores = getattr(device, "vector_core_num", None)
    if type(cores) is not int or cores <= 0:
        raise ValueError(f"Invalid NPU vector_core_num: {cores!r}")
    if not num_sms:
        return cores
    # Preserve the explicit set_num_sms(n) contract (n pairs of AIVs).
    if not 0 < 2 * num_sms <= cores:
        raise ValueError(f"Requested {2 * num_sms} AIVs, device reports {cores}")
    return 2 * num_sms


@dataclass(frozen=True)
class Limits:
    # Original tiling budgets, not measurements of the simulator.
    ub_kib: int = 248
    simt_reserved_kib: int = 32
    simd_bytes: int = 256
    warp_size: int = 32
    max_simt_threads: int | None = None

    def ub_bytes(self, use_simt):
        return (self.ub_kib - (self.simt_reserved_kib if use_simt else 0)) * 1024

    @property
    def check_before_launch(self):
        return self.simd_bytes != 256 or self.warp_size != 32 or self.max_simt_threads is not None

    def check_source(self, key, source):
        # The DSL also contains typed vectors, shuffle masks and unrolled scans.
        # Changing a lane count alone would not port those algorithms.
        if "__simd_vf__" in source and self.simd_bytes != 256:
            raise ValueError(f"{key}: pinned SIMD layout requires 256-byte vectors")
        if "__simt_vf__" not in source:
            return
        if self.warp_size != 32 and key in {"T30", "T44"}:
            raise ValueError(f"{key}: pinned warp reduction assumes 32-thread warps")
        if self.max_simt_threads is not None:
            bounds = re.findall(r"__simt_vf__\s+__launch_bounds__\(\s*(\d+)", source)
            if len(bounds) != source.count("__simt_vf__"):
                raise ValueError(f"{key}: cannot verify all SIMT thread bounds")
            threads = max(map(int, bounds))
            if threads > self.max_simt_threads:
                raise ValueError(f"{key}: requires {threads} SIMT threads, limit {self.max_simt_threads}")


def limits_for(device):
    if device_family(device.name) == "A5":
        return Limits()
    overrides = {}
    for field in ("ub_kib", "simt_reserved_kib", "simd_bytes", "warp_size", "max_simt_threads"):
        key = "A6_" + field.upper()
        if key in os.environ:
            try:
                value = int(os.environ[key])
            except ValueError as exc:
                raise ValueError(f"{key} must be an integer") from exc
            if value < 0 or (value == 0 and field != "simt_reserved_kib"):
                raise ValueError(f"Invalid {key}={value}")
            overrides[field] = value
    limits = Limits(**overrides)
    if limits.simt_reserved_kib >= limits.ub_kib:
        raise ValueError("A6_SIMT_RESERVED_KIB must be smaller than A6_UB_KIB")
    return limits
