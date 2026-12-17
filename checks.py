"""CPU checks for the fixed smoke fixtures. Output names are included in each record."""

import torch


def verify(key, before, after, mini=False, alt=False):
    checked = []

    def eq(name, expected, *, part=None, tol=2e-5):
        actual = after[name]
        if part is not None:
            actual = actual[part]
        if not actual.numel():
            raise ValueError(f"Empty result {name}")
        expected = torch.as_tensor(expected).to(actual.dtype).expand_as(actual)
        if actual.is_floating_point():
            torch.testing.assert_close(actual.float(), expected.float(), rtol=tol, atol=tol, equal_nan=False)
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        checked.append(str(name) + (" (slice)" if part is not None else ""))

    b = before
    if key == "D00":
        eq("valid_blocks", 8 if alt else 4)
        maxima = b["logits"][:, :64].reshape(len(b["logits"]), 8 if alt else 4, -1).amax(-1)
        maxima[:, -1] = torch.inf  # last valid block must always be selected
        eq("block_scores", maxima, part=(slice(None), slice(maxima.shape[1])))
    elif key == "D01":
        eq("compact_lens", 64)
    elif key == "D02":
        eq("compact_indices", [-1] + list(range(56, 71)) if alt else torch.arange(48, 64))
    elif key == "D05":
        eq("seqlens_k", 9 if alt else 7, part=slice(2))
    elif key == "D07":
        eq(
            "out",
            torch.sigmoid((torch.cat([b["x0"], b["x1"]], 1) if alt else b["x0"]).float() @ b["weight"].float()),
        )
    elif key == "D08":
        eq("out", b["x"].float().mean(1))
    elif key == "D09":
        if alt:
            eq("dst_emitted_stop_token", [True, False])
        eq("dst_golden_tokens", [5, 7] if mini else [5, 6, 7, 8])
    elif key == "D10":
        scores = (b["tokens"] + b["tie_offsets"]) / b["counts_f32"]
        vals, ix = scores.topk(2, dim=-1)
        second = torch.maximum(vals[:, :, 1], b["tokens"].gather(2, ix[:, :, :1]).squeeze(-1) / 2)
        gain = torch.zeros_like(scores)
        gain.scatter_(2, ix[:, :, :1], (vals[:, :, 0] - second).unsqueeze(-1))
        eq("gain_partial", gain.sum(0)[:, None, :])
    elif key == "D11":
        win = b["gain_partial"].sum(1).argmax(-1)
        rows = torch.arange(len(win))
        slot = b["logical_count"].shape[1]
        b["physical_to_logical_map"][rows, slot] = win.int()
        b["logical_to_physical_map"][rows, win, 1] = slot
        b["logical_count"][rows, win] += 1
        for name in ["physical_to_logical_map", "logical_to_physical_map", "logical_count"]:
            eq(name, b[name])
        eq("counts_f32", b["logical_count"].float())
    elif key == "D12":
        scores = torch.maximum(b["loads"] + b["vectors"][:, 0:1], b["peaks"][:, None]).sum(-1)
        eq("scores", scores.masked_fill(b["occupancy"] == (1 if mini else 4), float("inf")))
    elif key == "D13":
        for l in range(len(b["scores"])):
            r = int(b["scores"][l].argmin())
            old = int(b["occupancy"][l, r])
            b["indices"][l, r * (1 if mini else 4) + old] = b["physical_order"][l, 0]
            b["occupancy"][l, r] += 1
            b["loads"][l, r] += b["vectors"][l, b["expert_order"][l, 0]]
            b["peaks"][l] = torch.maximum(b["peaks"][l], b["loads"][l, r])
        for name in ["occupancy", "indices", "loads", "peaks"]:
            eq(name, b[name])
    elif key == "D14":
        ids = b["topk_idxs"]
        if alt:
            ids[:, :, 1:] = -1
        eq("topk_idxs", torch.where(ids < 0, -1, (b["block_tables"].shape[1] - 1 - ids // 16) * 16 + ids % 16))
    elif key == "D17":
        eq("Y", b["X"][b["INDEX"].long()])
    elif key == "D18":
        t = torch.arange(1, 5 if mini else 9).reshape(-1, 4)
        eq("out_ngram_token_ids", torch.nn.functional.pad(t, (2, 0)).unfold(1, 3, 1).flip(-1).reshape(-1, 3))
    elif key == "D19":
        eq("out_input_ids", 17 if alt else torch.arange(1, 5 if mini else 9))
    elif key == "D22":
        eq("input_embeds", b["image_pad_embeds"] if alt else b["images_embeds"])
    elif key == "D25":
        eq("images_global_attn_pos_id", [[0, 0]] if mini else [[0, 0], [0, 1], [1, 0], [1, 1]])
    elif key == "D26":
        eq("kv_index_out", b["kv_index"])
        ids = b["kv_ca_index"]
        eq("kv_ca_index_out", torch.where(ids == -1, -1, ids + 192))
    elif key == "D27":
        eq("kv", b["kv_cache_value"][0, : len(b["kv"])].float())
    elif key == "D30":
        eq("positions", [0] if mini else torch.arange(4).repeat(2))
    elif key == "D31":
        eq("positions", [0] if mini else [0, 2, 0, 2])
    elif key == "D32":
        end = torch.tensor([2]) if mini else torch.arange(8) + 2 + 2 * (torch.arange(8) // 4)
        eq("output", [3, 0, 0] if alt else b["tokens"][end[:, None] - torch.arange(3)])
    elif key == "D33":
        eq(
            "block_tables_out",
            torch.arange(8) if mini else torch.arange(16).reshape(2, 8).repeat_interleave(4, 0),
        )
    elif key == "D34":
        eq("gate_force_random", alt)
        eq("positions", [0] if mini else torch.arange(4).repeat(2))
    elif key == "D35":
        eq("dst_golden_output", 19 if alt else -1)
        eq("dst_first_token_positions", [0] if mini else [0, 4])
        eq("dst_seqlens_q", [1] if mini else [4, 4])
    elif key == "D43":
        eq("state_tensor", b["state_cache"][:, :16])
    elif key == "D44":
        eq("state_cache", b["state_tensor"], part=(slice(None), slice(16)))
    elif key == "D46":
        if alt:
            eq("confidence_cpu", 0)
            eq("logprobs_index_pool", 9, part=1)
        eq("logprobs_pool", b["logprobs"].flatten(0, 1), part=slice(1, 2) if mini else slice(2, 6))
    elif key == "D47":
        if not alt:
            b["logits"][:, 1::2] = -float("inf")
        eq("logits", b["logits"])
    elif key == "D48":
        v = b["logprobs"]
        eq("output", torch.where(v < v[:, :1], v.exp(), 0).sum(-1) + v[:, 0].exp())
    elif key == "D49":
        eq("output", list(range(8)) + list(range(64, 72)) + [-1] * 112)
    elif key == "D51":
        eq("expert_count", 0)
        eq("expert_count_window", 0 if alt else b["expert_count"], part=0)
        eq("expert_count_window_index", 0 if alt else 1)
        eq("load_balance_stat_index", 1)
        eq("local_tokens_per_step", 2 if mini else 16, part=0)
    elif key == "T00":
        eq("weight_fused", b["weight_hidden"].float() * b["weight_embed"].float())
    elif key == "T03":
        grad = b["grad_w_partial"].sum(0)
        eq("grad_weight_hidden", b["grad_weight_hidden"] + grad * b["weight_embed"].float())
        eq("grad_weight_embed", b["grad_weight_embed"] + grad * b["weight_hidden"].float())
    elif key == "T05":
        y = 0.9 * b["momentum_buffer"] + 0.1 * b["grad"]
        eq("momentum_buffer", y)
        eq("sinkhorn_input", 0.9 * y + 0.1 * b["grad"] if alt else y)
    elif key == "T07":
        eq("col_sumsq", b["col_sumsq_partial"].sum(0))
    elif key == "T08":
        y = b["matrix"] * b["row_scale"][:, None] * b["col_scale"]
        eq("out", y / (y.norm(dim=-1, keepdim=True) + 1e-6))
    elif key == "T09":
        eq(1, b[0][:, None])
    elif key == "T10":
        eq(1, b[0].float().sum(1))
    elif key == "T11":
        eq(3, torch.sigmoid(b[0] * b[1] + b[2]) + 1e-6)
    elif key == "T12":
        y = torch.sigmoid(b[1] * b[2] + b[3])
        eq(4, b[0] * y * (1 - y) * b[2])
    elif key == "T14":
        eq(2, b[0] * b[1])
    elif key == "T15":
        eq(3, b[3] + b[2] * b[1])
        eq(4, b[4] + (b[2] * b[0]).sum(0))
    elif key == "T18":
        eq(4, b[0].transpose(1, 2) @ b[1].float() + b[2][:, :, None] * b[3].float()[:, None, :], tol=0.008)
    elif key == "T20":
        eq(2, (b[0].float() * b[1][:, :, None]).sum(1), tol=0.008)
    elif key == "T21":
        eq(3, b[3].float() + b[0].float()[:, None, :] * b[2][:, :, None], tol=0.008)
    elif key in ("T23", "T24"):
        x = b[0] * b[1].repeat_interleave(torch.tensor([4, 4, 16])) + b[2]
        eq(3, torch.sigmoid(x[:, :4]) + 1e-6)
        eq(4, torch.sigmoid(x[:, 4:8]) * 2)
        eq(5, x[:, 8:])
    elif key in ("T25", "T26"):
        x = torch.sigmoid(b[3][:, :4] * b[5][0] + b[6][:4])
        g = torch.cat([b[0] * x * (1 - x), b[1] * b[4] * (1 - b[4] / 2), b[2]], dim=1)
        eq(7, g * b[5].repeat_interleave(torch.tensor([4, 4, 16])))
    elif key == "T31":
        den = b["topk_weights"].sum(1)
        eq("denominator", den)
        eq("normalized_weights", b["topk_weights"] / den[:, None])
    elif key == "T32":
        eq("topk_idx", b["scores"].topk(4).indices)
    elif key == "T34":
        # CPU reproduction of upstream's deterministic four-value random hash.
        bits = b["x"].view(torch.int32).long().reshape(-1, 4)
        mask = 0xFFFFFFFF
        magic = torch.tensor([0x5671D42B, 0x9995E499, 0xACE1B8A5, 0xE153538D])
        h = ((bits * magic).sum(1) + torch.arange(len(bits))) & mask
        h = ((h ^ (h >> 23)) * 0x7FEB352D) & mask
        h = h ^ (h >> 16)
        pair = (h[:, None] * torch.tensor([0x846CA68B, 0xD35A2D97])) & mask
        pair = pair ^ (pair >> 11)
        rnd = torch.stack([pair & 65535, pair >> 16], dim=2).reshape_as(bits)
        rounded = ((bits >> 16) + (rnd < (bits & 65535))).short().view(torch.bfloat16)
        eq("y", rounded.flatten())
    elif key == "T35":
        eq("out", b["x"].float() * b["x_sf"].repeat_interleave(32, dim=1))
    elif key == "T37":
        eq("rstd", torch.rsqrt(b["x"].float().square().mean(-1) + 1e-6))
    elif key == "D03":
        s = b["score"].reshape(-1, 2, 128)
        eq("kv_compressed", (s.softmax(1) * b["latent"].reshape_as(s)).sum(1), tol=0.002)
    elif key == "D04":
        eq("state_cache", torch.stack([b["score"], b["latent"]], 1), part=(slice(None), 3))
    elif key == "D06":
        eq("cu_tail", [0, 2] if mini else [0, 4, 8])
    elif key == "D15":
        v, i = b["logits"].topk(16)
        expected = torch.full_like(b["logits"], -torch.inf)
        expected.scatter_(1, i, v.log_softmax(-1))
        eq("logprobs", expected)
    elif key == "D20":
        eq("kv_index", list(range(8)) + [-1] * 120)
    elif key == "D21":
        if alt:
            eq("valid_token_mask_out", True)
            eq("gate_force_random_out", True)
        eq("input_ids_out", 0)
        eq("positions_out", torch.arange(4, 8 if mini else 12).reshape(-1, 4))
    elif key == "D23":
        eq("output", 127 / 255)
    elif key == "D24":
        eq("images_embeds_sum", b["images_feature"].float().mean(0))
    elif key == "D28":
        eq("mirror_cp_reverse_index", [0, 1, 6, 7] if mini else [0, 1, 10, 11, 4, 5, 14, 15])
        eq("mirror_cp_index", [0, 1, -1, -1] if mini else [0, 1, -1, -1, 4, 5, -1, -1])
    elif key == "D29":
        y = after["yoco_gathered_reverse_index"]
        if not ((y >= 0) & (y < (16 if mini else 128))).all() or y.unique().numel() != (2 if mini else 4):
            raise ValueError("Invalid gathered reverse index")
        # In each 4-token sequence the retained two tokens belong to rank 1.
        eq("yoco_gathered_reverse_index", [8, 9] if mini else [64, 65, 66, 67])
    elif key == "D36":
        eq("out", 17)
    elif key == "D37":
        eq("out", b["draft_token_ids"])
    elif key == "D38":
        eq("out", b["value"][:, 7:8])
    elif key == "D39":
        eq("aligned_logprobs", b["draft_topk_logprobs"][b["read_rows"].long()])
    elif key == "D40":
        eq("token_ids_out", b["candidate_token_ids"])
    elif key == "D41":
        eq("first_token_positions", b["ftp"])
    elif key == "D42":
        eq("cu_seqlens_q", after["seqlens_q"][:2].cumsum(0), part=slice(2))
        eq("seqlens_q_cpu", after["seqlens_q"][:2], part=slice(2))
    elif key == "D50":
        eq("output", list(range(8)) + list(range(64, 72)) + [-1] * 112)
    elif key == "T02":
        eq("rstd_x", torch.rsqrt(b["hidden_states"].float().square().mean(-1) + 1e-6))
    elif key == "T04":
        eq("output", -1 if alt else b["offsets"][:, None])
    elif key == "T06":
        eq("row_norm", (b["matrix"] * b["col_scale"] * b["row_scale"][:, None]).norm(dim=1))
    elif key == "T13":
        layer_input = (b[0].float() * 0.125).sum(1)
        residual = (layer_input[:, None, :] + 0.125**2).expand_as(b[0]).bfloat16()
        eq("ptr5", layer_input)
        eq("ptr7", residual, tol=0.002)
        eq("ptr6", (residual.float() * 0.125).sum(1), tol=0.002)
    elif key == "T16":
        eq(2, b[0].sum(0))
        eq(3, b[1].sum(0))
    elif key == "T17":
        eq(3, b[0][:, None] * torch.rsqrt(b[2][:, :, None] / 512 + 1e-6))
    elif key == "T19":
        dy, comb, residual, post, x = [b[i].float() for i in range(5)]
        eq("return0", residual @ dy.transpose(1, 2), tol=0.001)
        eq("return1", comb @ dy, tol=0.008)
        eq("return2", (dy * x[:, None]).sum(-1), tol=0.001)
        eq("return3", (b[0].float() * b[3][:, :, None]).sum(1), tol=0.008)
    elif key == "T22":
        mix = after[6].reshape(-1, 4, 4)
        torch.testing.assert_close(mix.sum(1), torch.ones_like(mix[:, 0]), rtol=1e-4, atol=1e-4)
        rstd = torch.rsqrt(b[1].sum(0) / (4 * b[4].shape[-1]) + 1e-6)
        logits = b[0].sum(0) * rstd[:, None]
        logits = logits * b[2].repeat_interleave(torch.tensor([4, 4, 16])) + b[3]
        pre = logits[:, :4].sigmoid() + 1e-6
        eq(5, logits[:, 4:8].sigmoid() * 2, tol=1e-4)
        p = logits[:, 8:].reshape(-1, 4, 4).softmax(-1) + 1e-6
        p = p / (p.sum(-2, keepdim=True) + 1e-6)
        for _ in range(3):
            p = p / (p.sum(-1, keepdim=True) + 1e-6)
            p = p / (p.sum(-2, keepdim=True) + 1e-6)
        eq(6, p.flatten(1), tol=1e-4)
        eq(7, (b[4].float() * pre[:, :, None]).sum(1), tol=0.008)
    elif key in ("T27", "T28"):
        x = b[0 if key == "T27" else 1].requires_grad_()
        y = x.softmax(-1) + 1e-6
        y = y / (y.sum(-2, keepdim=True) + 1e-6)
        for step in range(3):
            y = y / (y.sum(-1, keepdim=True) + 1e-6)
            y = y / (y.sum(-2, keepdim=True) + 1e-6)
        if key == "T27":
            eq(1, y)
        else:
            eq(2, torch.autograd.grad(y, x, b[0])[0])
    elif key == "T29":
        scores = b["scores"][:, :4]
        grad = b["grad_topk_weights"]
        delta = (grad - (grad * b["topk_weights"]).sum(1, keepdim=True)) / scores.sum(1, keepdim=True)
        expected = torch.zeros_like(b["scores"])
        expected[:, :4] = delta * -torch.expm1(-scores.square()) / (2 * scores)
        eq("grad_logits", expected)
    elif key == "T30":
        k = after["topk_idx"]
        if not torch.equal(k.sort(-1).values, b["logits"].topk(4).indices.sort(-1).values):
            raise ValueError("routing expert set")
        checked.append("topk_idx (set)")
    elif key == "T33":
        eq("ptr1", 0x7F7F)
        eq("ptr2", 0x7F7F)
    elif key in ("T38", "T39", "T40", "T42", "T44"):
        x = b["x"].float()
        if key == "T39":
            x = torch.ones_like(after["out"], dtype=torch.float32)
        if key == "T44":
            gate, value = x.chunk(2, -1)
            x = torch.nn.functional.silu(gate) * value
        sf = after["output_sf" if key == "T38" else "out_sf"].float()
        rows = 32 if key in ("T38", "T39", "T40") else 1
        cols = 1 if key == "T40" else 32
        rec = after["out"].float() * sf.repeat_interleave(rows, 0).repeat_interleave(cols, 1)
        torch.testing.assert_close(rec, x, rtol=0.063, atol=1e-6)
        checked.append("invariant: E4M3 reconstruction")
    elif key == "T41":
        torch.testing.assert_close(after["x"].float(), b["x"].float(), rtol=0.063, atol=1e-6)
        checked.append("invariant: E4M3 round trip")
    elif key == "T43":
        gate, value = b["x"].float().requires_grad_().chunk(2, -1)
        y = torch.nn.functional.silu(gate) * value
        grad = torch.autograd.grad(y, (gate, value), b["act_x_grad"].float())
        eq("x_grad", torch.cat(grad, -1), tol=0.001)
    elif key == "T45":
        y = after["output"].float()
        if not (abs(y.mean()) < 0.1 and abs(y.std() - 1) < 0.1):
            raise ValueError("randn moments")
        checked.append("invariant: randn moments")
    elif key == "T46":
        x, y = b["x"].float().chunk(2, -1)
        c, s = b["cos_sin_cache"][b["positions"].long()][:, :, None].chunk(2, -1)
        if alt:
            x, y = b["x"].float()[..., ::2], b["x"].float()[..., 1::2]
            eq("x", torch.stack([x * c + y * s, y * c - x * s], -1).flatten(-2), tol=0.002)
        else:
            eq("x", torch.cat([x * c - y * s, x * s + y * c], -1), tol=0.002)
    elif key == "D16":
        x = b["x"].float()
        norm = (
            (x * torch.rsqrt(x.square().mean(1, keepdim=True) + 1e-6) * b["weight"].float()).bfloat16().float()
        )
        c, s = b["cossin"][b["positions"].long()].chunk(2, -1)
        a, z = norm[:, 64::2], norm[:, 65::2]
        rotary = torch.stack([a * c - z * s, z * c + a * s], dim=-1).flatten(1)
        if alt:
            a, z = norm[:, 64:].chunk(2, -1)
            rotary = torch.cat([a * c + z * s, z * c - a * s], dim=1)
        eq("out_bf16", torch.cat([norm[:, :64], rotary], dim=1), tol=0.004)
    elif key == "D45":
        raw = after["kv_cache"][0, : len(b["kv"])]
        values = raw[:, :512].contiguous().view(torch.float8_e4m3fn).float()
        scales = torch.exp2(raw[:, 512:].float() - 127).repeat_interleave(32, dim=1)
        torch.testing.assert_close(values * scales, b["kv"].float(), rtol=0.063, atol=1e-6)
        checked.append("invariant: packed KV E4M3 reconstruction")
    elif key == "T01":
        grad_v = (b["gate_score"][:, :, None] * b["grad_out"].float()).sum(1)
        eq("grad_kv", grad_v, part=(slice(None), 4), tol=0.004)
    elif key == "T36":
        x = b["io_src"].float()
        dy = b["input_src"].float() * (1 if alt else b["weight"])
        r = b["rstd"][:, None]
        eq("x_grad", dy * r - x * (x * dy).mean(-1, keepdim=True) * r**3, tol=0.001)
    if not checked:
        raise ValueError(f"No check for {key}")
    return checked
