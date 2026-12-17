"""Input shapes for TileKernels eager-style MHC functions."""

import torch
from cases import C

import small

F, B = torch.float32, torch.bfloat16


def prepare(i, mini=False):
    N = small.MHC_N.get(i, 1) if mini else 64
    H = (256 if i == 22 else 128) if mini else 1024
    x = (N, H)
    h = (N, 4, H)
    m = (N, 4)
    a = (N, 4, 4)
    z = (N, 24)
    b = (24,)
    s = (3,)
    r = (N, 1)
    w = (24, H)
    split = [z, s, b, m, m, (N, 16)]
    back = [m, m, (N, 16), z, m, s, b, z, (C, 3), (C, 24)]
    # Shapes follow upstream positional order. bf below selects BF16 tensors.
    shapes = {
        9: [x, h],
        10: [h, x],
        11: [m, (1,), (4,), m],
        12: [m, m, (1,), (4,), m, (C, 1), (C, 4)],
        13: [h],
        14: [w, (H,), w],
        15: [w, (H,), w, w, (H,)],
        16: [(2, N, 1, 24), (2, N, 1), (N, 1, 24), r, z],
        17: [z, (N, 1, 24), r, (N, 1, 24), r],
        18: [a, h, m, x, h],
        19: [h, a, h, m, x],
        20: [h, m, x],
        21: [x, h, m, h],
        22: [(2, N, 24), (2, N), s, b, h, m, (N, 16), x],
        23: split,
        24: split,
        25: back,
        26: back,
        27: [a, a],
        28: [a, a, a],
    }
    bf = {9: [0, 1], 10: [0, 1], 13: [0], 18: [1, 3, 4], 19: [0, 2, 4], 20: [0, 2], 21: [0, 1, 3], 22: [4, 7]}
    data = [
        (torch.rand(shape) * 0.25 + 0.125).to(dtype=B if j in bf.get(i, []) else F, device="npu")
        for j, shape in enumerate(shapes[i])
    ]
    keep = []
    if i == 13:
        for count, shape, dtype in [(2, m, F), (1, x, B), (1, m, F), (1, a, F), (2, x, B), (1, h, B)]:
            buffers = [torch.full(shape, 0.125, dtype=dtype, device="npu") for _ in range(count)]
            keep.extend(buffers)
            data.append(torch.tensor([v.data_ptr() for v in buffers], dtype=torch.int64, device="npu"))
    return data, keep
