"""Small deterministic A5 launches. Shapes are bound from the original PrimFunc."""

import ast
import operator
import torch

DIMS = dict(
    num_rows=32,
    valid_blocks_size=32,
    total_q=8,
    num_seqs=2,
    num_state_slots=8,
    state_cache_size=8,
    total_c=4,
    num_seqs_with_padding=8,
    n_prev_seq=2,
    n=8,
    q=8,
    rows=8,
    c=4,
    tails=8,
    b=2,
    batch=2,
    seqlen_ro=64,
    m=8,
    src_req_cnt=2,
    padding_req_cnt=2,
    dst_req_cnt=4,
    n_seq=2,
    prev_n_seq=2,
    vocab=128,
    num_blocks=8,
    real_cnt=2,
    dflash_block_size=4,
    kv_index_out_shape0=8,
    num_tokens=64,
    img_tokens=64,
    num_pad_tokens=2,
    total_raw_bytes=28 * 28 * 3,
    num_imgs=1,
    num_img=1,
    total_patches=4,
    num_patches=4,
    num_downsampled_patch=1,
    total_seqlens_vit=4,
    num_segments=1,
    total_k=64,
    batch_size=2,
    output_len=8,
    contrib_pad_len=64,
    total_q_c=4,
    nseq=2,
    total_cq=4,
    ntokens=12,
    nlocal=8,
    total_blocks=16,
    klen_stride=64,
    kv_ca_stride=64,
    pos_ca_stride=64,
    slot_ca_stride=64,
    src_total_q=8,
    num_max_reqs=2,
    pool_rows=16,
    req_cnt=2,
    r=128,
    num_weights=1,
    num_token_blocks=128,
    num_expanded_tokens=128,
    seqlen=16,
)
SCALARS = dict(
    n_seq=2,
    total_q=4,
    temperature=1.0,
    std=1.0,
    window_size=64,
    kv_len=8,
    total_k_swa=64,
    total_k=128,
    last_hit_position=16,
    num_tasks=1,
    routed_scaling_factor=1.0,
    seed=123,
    image_token_id=0,
    eos_token_id=2,
)
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv}


def dimension(expr, dims):
    if isinstance(expr, ast.Name):
        return dims[expr.id]
    if isinstance(expr, ast.Constant):
        return expr.value
    if isinstance(expr, ast.BinOp):
        return OPS[type(expr.op)](dimension(expr.left, dims), dimension(expr.right, dims))
    raise ValueError(ast.dump(expr))


def prepare(key, prim, mini=False, alt=False):
    import small

    dims = dict(DIMS)
    if key == "D06":
        dims["n"] = 2
    if key in ("T34", "T45"):
        dims["n"] = 4096
    scalars = dict(SCALARS)
    if mini:
        dims.update(small.dims(key))
        if key == "D05":
            scalars["n_seq"] = 1
        if key == "D42":
            scalars["n_seq"] = 1
            scalars["total_q"] = 2
        if key in ("D43", "D44"):
            scalars["last_hit_position"] = 1
    args = {}
    keep = []
    for v in prim.params:
        if v not in prim.buffer_map:
            args[str(v)] = scalars.get(str(v), 0)
            continue
        buf = prim.buffer_map[v]
        name = buf.name
        shape = [dimension(ast.parse(str(d), mode="eval").body, dims) for d in buf.shape]
        dtype = str(buf.dtype)
        if dtype == "float4_e2m1fn":
            shape[-1] //= 2
            dtype = "int8"
        dt = getattr(torch, dtype)
        if dt.is_floating_point:
            t = (torch.rand(shape) * 0.25 + 0.125).to(dt)
        else:
            t = torch.zeros(shape, dtype=dt)
        args[name] = t

    def put(name, val):
        t = args[name]
        t.copy_(torch.as_tensor(val, dtype=t.dtype))

    for name in (
        "counts_f32",
        "logical_count",
        "denominator",
        "temperatures",
        "top_p",
        "std_dev",
        "row_mask",
        "valid_token_mask",
        "effective_accept",
        "rstd",
        "mask",
        "raw_accept",
    ):
        if name in args:
            put(name, 1)
    for name in ("probs", "draft_probs"):
        if name in args:
            put(name, 1 / args[name].shape[-1])
    for name in ("valid_lens", "context_lens"):
        if name in args:
            put(name, 4 if key == "D04" else 64)
    for name in ("cu_q", "cu_k", "cuq", "cuk", "cu_seqlens_k", "cu_seqlens_q"):
        if name in args and args[name].numel() == 3:
            put(name, [0, 4, 8])
    for name in ("cuc", "cu_compressed_seqlens_q", "cu_cq", "cu_seqlens_q_c"):
        if name in args:
            put(name, [0, 1] if args[name].numel() == 2 else [0, 2, 4])
    for name in (
        "state_block_idx",
        "slot_mapping",
        "query_index",
        "reverse_index",
        "read_rows",
        "state_ids",
        "INDEX",
        "remap",
        "slot_mapping_swa",
        "positions",
        "image_token_offset",
    ):
        if name in args:
            t = args[name]
            put(name, torch.arange(t.numel()).reshape(t.shape) % (2 if name == "remap" else 64))
    if mini:
        if key in ("D03", "D30", "D31", "D32"):
            for name in ("cu_q", "cu_k", "cu_seqlens_q", "cu_seqlens_k"):
                if name in args:
                    put(name, [0, 2 if key in ("D03", "D31") else 1])
        if key == "D03":
            put("cu_compressed_seqlens_q", [0, 1])
        if key == "D31":
            put("cu_cq", [0, 1])
    if key in ("D01", "D02"):
        put("candidate_blocks", torch.arange(4))
    if key == "D02":
        put("candidate_blocks", [3, 2, 1, 0])
        put("compact_indices", torch.arange(16))
    if key == "D07":
        args["weight"] -= 0.25
    if key == "D36":
        args["probs"].zero_()
        args["probs"][:, 17] = 1.0
    if key == "D03" and not mini:
        put("compressed_batch_mapping", [0, 0, 1, 1])
    if key == "D05":
        put("seqlens_q", 1)
        put("seqlens_k", 8)
    if key == "D06":
        if mini:
            put("cuq", [0, 2])
            put("cuk", [0, 2])
        put("mapping", [0] if mini else [0, 0, 1, 1])
        for name in ("reverse", "index", "compressed_reverse"):
            put(name, torch.arange(args[name].numel()))
    if key == "D09" and mini:
        put("src_golden_tokens", 5)
        put("padding_golden_tokens", 7)
    elif key == "D09":
        put("src_golden_tokens", [5, 6])
        put("padding_golden_tokens", [7, 8])
    if mini and key == "D13":
        put("indices", -1)
    if not mini and key in ("D12", "D13"):
        put("expert_order", torch.arange(16) % 8)
        put("occupancy", [[1, 0, 0, 0], [0, 1, 0, 0]])
        if key == "D12":
            args["occupancy"][0, 3] = 4
        else:
            put("physical_order", torch.arange(16).roll(-3))
            put("scores", [[1, 2, 3, 4], [2, 1, 3, 4]])
            put("indices", -1)
    if key == "D15":
        put("top_k", 16)
    if key == "D17":
        put("X", torch.arange(args["X"].shape[1]))
    if key in ("D18", "D19", "D33", "D34"):
        length = 1 if mini and key in ("D33", "D34") else 4
        put("seqlens_q", length)
        put("cu_seqlens_q", [length] if mini else [4, 8])
    if key in ("D33", "D34"):
        put("block_tables_offsets", [0, 8] if mini else [0, 8, 16])
    if key == "D34":
        put("seqlens_k", 1 if mini else 4)
    if key == "D18":
        put("lookup_table", torch.arange(128))
        put("prev_sampled_token_ids", [1] if mini else [1, 5])
        put("prev_predict_token_ids", [[2, 3, 4]] if mini else [[2, 3, 4], [6, 7, 8]])
    if key == "D20":
        put("kv_index_offset_len", [0, 8])
    if key in ("D21", "D40", "D41"):
        put("ftp", [0] if mini else [0, 4])
        if "last_valid_offset" in args:
            put("last_valid_offset", 3)
        if "row_to_req" in args:
            put("row_to_req", torch.arange(dims["total_q"]) // 4)
    if key == "D40":
        put("golden", -1)
        put("candidate_token_ids", torch.arange(1, 1 + dims["total_q"]))
    if key == "D41":
        put("effective_token_ids", torch.arange(1, 1 + dims["total_q"]))
        put("seqlen_q", 4)
        put("is_final_input", True)
    if key == "D22":
        put("image_token_offset", torch.arange(1, 1 + dims["num_tokens"]))
        put("image_pad_token_ids", [1001] if mini else [1001, 1002])
    if key in ("D23", "D24", "D25"):
        put("images_spatial_crop", [1, 1] if mini and key != "D24" else [2, 2])
        if key == "D24":
            put("cu_seqlen_downsp", [0, 1])
            put("cu_seqlen", [0, 4])
        else:
            put("cu_seqlens_vit", [0, 1] if mini else [0, 4])
        if key == "D23":
            put("cu_raw_bytes", [0, dims["total_raw_bytes"]])
            put("image_real_sizes", [14, 14] if mini else [28, 28])
            put("image_raw_concat", 127)
    if key == "D27":
        put("load_segments", [0, 0, dims["total_k"], 0])
        put("kv_cache_sf", 127)
    if mini and key in ("D28", "D29"):
        put("cu_seqlens_q", [0, 4])
        put("cu_seqlens_k", [0, 4])
        if key == "D29":
            put("cu_seqlens_q_c", [0, 2])
            put("cu_lens", [[0, 4], [0, 2], [0, 2]])
    elif key == "D29":
        put("cu_lens", [[0, 4, 8], [0, 2, 4], [0, 2, 4]])
    if key in ("D30", "D31"):
        put("seq_info", [[0, 1, 0]] if mini else [[0, 1, 0], [0, 1, 1]])
    if key == "D32":
        put("tokens", torch.arange(dims["ntokens"]) + 1)
    if key == "D33":
        put("block_tables_in", torch.arange(dims["total_blocks"]))
    if key == "D35":
        put("src_seqlens_q", 1 if mini else 4)
        put("src_first_token_positions", [0] if mini else [0, 4])
    if key == "D38":
        put("key", torch.arange(64))
        put("query", 7)
    if key == "D39":
        put("draft_topk_index", torch.arange(64))
        put("target_topk_index", torch.arange(64))
    if key in ("D43", "D44"):
        put("state_cache" if key == "D43" else "state_tensor", 37)
    if key == "D46":
        put("write_slots", [1] if mini else [1, 2])
    if key == "D47":
        put("bitmask", 0x55555555)
    if key in ("D49", "D50"):
        put("pivots", [0, 8, 64, 8])
    if key == "D51":
        put("expert_count", 2)
    if key == "T04":
        put("offsets", torch.arange(4) * 97)
        put("multipliers", 3)
        put("vocab_sizes", 97)
    if key == "T36":
        put("rstd", torch.rsqrt(args["io_src"].float().square().mean(1) + 1e-6))
    if key == "T39":
        put("x_sf", 1.0)
        put("x", 0x22)  # packed FP4 (+1,+1)
    if key == "T29":
        put("topk_idx", torch.arange(4))
    if key == "T33":
        size = 64 if mini else 1024
        put("weight_infos", [size, size, 1])
        keep = [
            torch.ones((size // 32, size // 32), device="npu"),
            torch.zeros((size // 64, size), dtype=torch.int16, device="npu"),
            torch.zeros((size // 64, size), dtype=torch.int16, device="npu"),
        ]
        put("ptrs", [b.data_ptr() for b in keep])
    if key in ("T43", "T44"):
        put("psum_num_tokens_per_expert", [1] if mini else [128, 128, 128, 128])
    if key == "D14":
        put("topk_idxs", torch.arange(64))
        put("block_tables", torch.arange(4 if mini else 128).flip(0))
    if key == "D19":
        put("prev_sampled_token_ids", [1] if mini else [1, 5])
        put("prev_predict_token_ids", [[2, 3, 4]] if mini else [[2, 3, 4], [6, 7, 8]])
    if key == "D26":
        put("kv_index", torch.arange(64))
        put("kv_ca_index", torch.arange(64) - 1)
    if key == "D48":
        args["logprobs"] = torch.log_softmax(args["logprobs"], dim=1)
    if alt:
        small.alternate_inputs(key, args)
    data = {n: v.to("npu") if isinstance(v, torch.Tensor) else v for n, v in args.items()}
    if key == "D02":
        padded = torch.zeros((dims["num_rows"], 8), dtype=torch.int32, device="npu")
        padded[:, :4].copy_(data["candidate_blocks"])
        data["candidate_blocks"] = padded[:, :4]
    if key == "D26":
        out = torch.empty((dims["total_q"], 128), dtype=torch.int32, device="npu")
        data["kv_index_out"], data["kv_ca_index_out"] = out[:, :64], out[:, 64:]
    return data, keep
