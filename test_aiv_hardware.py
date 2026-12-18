"""Offline tests for device-dependent configuration and case identity."""

import json
import os
import runpy
import sys
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from aiv_hardware import Limits, limits_for, vector_cores
from example import ROOT, check_case, describe


class HardwareTest(unittest.TestCase):
    def test_device_properties_and_explicit_override(self):
        device = SimpleNamespace(name="Ascend960", cube_core_num=28, vector_core_num=64)
        npu = SimpleNamespace(current_device=lambda: 0, get_device_properties=lambda i: device, is_available=lambda: True)
        lang = SimpleNamespace(float8_e4m3fn=1, float4_e2m1fn=1, max_value=float)
        with patch.dict(sys.modules, torch=SimpleNamespace(npu=npu), tilelang=SimpleNamespace(language=lang)):
            config = runpy.run_path(str(ROOT / "kernels/tk/config.py"))
        with patch("os.path.exists", return_value=False):
            self.assertEqual(config["get_num_vec_cores"](), 64)
            config["set_num_sms"](4)
            self.assertEqual(config["get_num_vec_cores"](), 8)
            config["reset_runtime_config"]()
            self.assertEqual(config["get_num_vec_cores"](), 64)
            device.vector_core_num = 0
            with self.assertRaises(ValueError):
                config["get_num_vec_cores"]()
        with self.assertRaises(ValueError):
            vector_cores(SimpleNamespace(cube_core_num=28))

    @patch.dict(os.environ, {"A6_UB_KIB": "192", "A6_SIMT_RESERVED_KIB": "16"}, clear=True)
    def test_budgets(self):
        a5 = limits_for(SimpleNamespace(name="Ascend950DT_9572"))
        a6 = limits_for(SimpleNamespace(name="Ascend960"))
        self.assertEqual([a5.ub_bytes(False), a5.ub_bytes(True)], [248 * 1024, 216 * 1024])
        self.assertEqual([a6.ub_bytes(False), a6.ub_bytes(True)], [192 * 1024, 176 * 1024])
        os.environ["A6_SIMT_RESERVED_KIB"] = "192"
        with self.assertRaises(ValueError):
            limits_for(SimpleNamespace(name="Ascend960"))

    def test_compiled_layout_constraints(self):
        def source(key):
            return (ROOT / "evidence/perf_micro/event" / f"{key}.asc").read_text(encoding="utf-8")

        Limits(max_simt_threads=2048).check_source("D15", source("D15"))
        with self.assertRaisesRegex(ValueError, "2048"):
            Limits(max_simt_threads=1024).check_source("D15", source("D15"))
        with self.assertRaisesRegex(ValueError, "warp"):
            Limits(warp_size=64).check_source("T30", source("T30"))
        with self.assertRaisesRegex(ValueError, "SIMD"):
            Limits(simd_bytes=128).check_source("T00", source("T00"))
        Limits(simd_bytes=128, warp_size=64).check_source("D43", source("D43"))

    def test_all_archived_cases_and_resized_scratch(self):
        matrix = json.loads((ROOT / "matrix.json").read_text(encoding="utf-8"))
        total = changed = 0
        for key, op in matrix.items():
            for profile, case in op["runs"].items():
                with self.subTest(key=key, profile=profile):
                    info = dict(case, id=key, previous_cores=56)
                    result = dict(deepcopy(case), environment={"cores": 56})
                    check_case(info, result, "original")
                    result["environment"]["cores"] = 64
                    if key.startswith("T"):
                        result["parameters"]["num_vec_cores"] = "64"
                    for name, tensor in result["inputs"].items():
                        if name == "core_offsets":
                            tensor[1][0] = 512
                        elif isinstance(tensor, list) and tensor[1][:1] == [56]:
                            tensor[1][0] = 64
                    check_case(info, result, "resized")
                    total += 1
                    changed += any(result[field] != info[field] for field in ("parameters", "inputs"))
        self.assertEqual((total, changed), (233, 105))

    def test_reject_unrelated_drift(self):
        info = describe("T01", "small")
        case = dict(deepcopy(info), environment={"cores": 64})
        case["parameters"]["num_vec_cores"] = "64"
        case["inputs"]["grad_w_partial"][1][0] = 64
        check_case(info, case, "valid")
        for path, value in [
            (("parameters", "num_vec_cores"), "56"),
            (("parameters", "hidden_size"), "256"),
            (("inputs", "grad_w_partial", 1, 0), 65),
            (("inputs", "grad_w_partial", 1, 1), 5),
            (("inputs", "grad_w_partial", 2, 0), 0),
            (("inputs", "grad_w_partial", 0), "torch.float16"),
            (("inputs", "grad_out", 1, 0), 64),
            (("checked",), []),
            (("indirect",), [1]),
        ]:
            modified = deepcopy(case)
            target = modified
            for part in path[:-1]:
                target = target[part]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(RuntimeError):
                check_case(info, modified, "invalid")


if __name__ == "__main__":
    unittest.main()
