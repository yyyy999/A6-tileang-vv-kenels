"""Deltas relative to cases.py and inputs.py. No changes to kernel implementations."""

# Only replace the indicated leading specialization arguments.
PREFIX = {
    "D00": (64, 16),
    "D07": (64,),
    "D08": (128,),
    "D10": (1, 1, 2, 1),
    "D11": (1, 1, 2, 1),
    "D12": (1, 1, 1, 1, 1),
    "D13": (1, 1, 1, 1, 1),
    "D14": (1, 64, 4),
    "D15": (64,),
    "D22": (128,),
    "D36": (64,),
    "D37": (64,),
    "D39": (64, 64),
    "D43": (1, 1, 1, 32),
    "D44": (1, 1, 1, 32),
    "D46": (1, 64),
    "D47": (64,),
    "D48": (64,),
    "D51": (1, 1, 2, 2),
    "T00": (128,),
    "T01": (128,),
    "T02": (128,),
    "T03": (128, 1),
    "T06": (128,),
    "T07": (128, 1),
    "T08": (128,),
    "T09": (128,),
    "T10": (128,),
    "T13": (128,),
    "T14": (24, 128),
    "T18": (128,),
    "T19": (128,),
    "T20": (128,),
    "T21": (128,),
    "T35": (128,),
    "T36": (128, 128),
    "T37": (128, 128),
    "T38": (128,),
    "T39": (128,),
    "T40": (128,),
    "T41": (128, 128),
    "T42": (128, 128),
    "T43": (128, 1, 1),
    "T44": (128, 1, 1),
}

DIMS = {
    "D00": dict(num_rows=1, valid_blocks_size=1),
    "D01": dict(num_rows=1),
    "D02": dict(num_rows=1),
    "D03": dict(total_q=2, total_c=1, num_seqs=1, num_state_slots=1, state_cache_size=2),
    "D04": dict(total_q=1, num_state_slots=1, state_cache_size=4),
    "D05": dict(num_seqs_with_padding=1, n_prev_seq=1),
    "D06": dict(n=1, q=2, rows=2, c=1, tails=2),
    "D07": dict(n=1),
    "D08": dict(n=1),
    "D09": dict(src_req_cnt=1, padding_req_cnt=1, dst_req_cnt=2),
    "D14": dict(b=1),
    "D15": dict(total_q=1, pool_rows=1),
    "D16": dict(batch=1, seqlen_ro=1, num_blocks=1),
    "D17": dict(n=1, m=1),
    "D18": dict(n_seq=1, prev_n_seq=1, total_q=4),
    "D19": dict(n_seq=1, prev_n_seq=1, total_q=4),
    "D20": dict(n=1, num_blocks=1),
    "D21": dict(real_cnt=1, total_q=4, kv_index_out_shape0=4),
    "D22": dict(num_tokens=1, img_tokens=1, num_pad_tokens=1),
    "D23": dict(total_raw_bytes=14 * 14 * 3, total_patches=1),
    "D25": dict(total_seqlens_vit=1),
    "D26": dict(total_q=1),
    "D27": dict(total_k=1, num_blocks=1),
    "D28": dict(batch_size=1, total_q=4, output_len=4),
    "D29": dict(batch_size=1, total_q_c=2, contrib_pad_len=8),
    "D30": dict(nseq=1, total_q=1),
    "D31": dict(nseq=1, total_cq=1, num_blocks=1),
    "D32": dict(nseq=1, ntokens=3, nlocal=1),
    "D33": dict(n_seq=1, total_blocks=8, total_q=1),
    "D34": dict(n_seq=1, total_blocks=8, total_q=1),
    "D35": dict(src_req_cnt=1, total_q=1, src_total_q=1, num_max_reqs=1),
    "D36": dict(num_tokens=1),
    "D37": dict(num_tokens=1),
    "D38": dict(total_q=1),
    "D39": dict(total_q=1, pool_rows=1),
    "D40": dict(total_q=4, pool_rows=4, num_max_reqs=1),
    "D41": dict(total_q=4, num_max_reqs=1),
    "D42": dict(num_seqs=1, num_seqs_with_padding=1, n_prev_seq=1),
    "D45": dict(n=1, num_blocks=1),
    "D46": dict(req_cnt=1, pool_rows=2),
    "D47": dict(num_rows=1),
    "D48": dict(num_tokens=1),
    "D49": dict(n=1),
    "D50": dict(n=1),
    "T34": dict(n=256),
    "T37": dict(batch=1),
    "T38": dict(num_tokens=32),
    "T39": dict(num_tokens=32),
    "T40": dict(num_tokens=32),
    "T45": dict(n=1024),
    "T46": dict(batch=1, seqlen=1, seqlen_ro=1),
}

# Logical token count is independent of the compile-time tile size.
MHC_N = {}


def dims(key):
    result = (
        dict(num_tokens=1, num_rows=1, num_seqs=1, num_expanded_tokens=1, num_token_blocks=1)
        if key.startswith("T")
        else {}
    )
    result.update(DIMS.get(key, {}))
    return result


# One targeted alternate per selected operator. Entries with {} change data only.
# Named arguments are bound against the original signature by run.py.
ALT = {
    "D00": dict(block_size=8),
    "D02": dict(has_offset=True),
    "D03": dict(STAGE="compute"),
    "D05": {},
    "D07": dict(markov_rank=64, has_markov_emb=True),
    "D08": dict(hc_mult=1),
    "D09": dict(has_emitted_stop_token=True),
    "D12": dict(num_physical=2),
    "D13": dict(num_physical=2),
    "D14": {},
    "D15": dict(do_sample=False),
    "D16": dict(is_neox=True, conjugate=True),
    "D17": dict(D=8, x_stride=8),
    "D19": {},
    "D20": dict(block_size=0, has_block_tables=False),
    "D21": dict(has_valid_token_mask=True, has_gate_force_random=True),
    "D22": {},
    "D32": {},
    "D34": dict(force_load_balance=True),
    "D35": dict(has_speculative=False, has_golden=True),
    "D36": dict(is_nextn_predict=True),
    "D37": dict(has_outside_mass=True),
    "D38": dict(mode="by_index"),
    "D45": dict(simt_store=True),
    "D46": dict(has_index=True, has_confidence=True, mask_stop=True),
    "D47": {},
    "D51": dict(update_window=False),
    "T02": dict(has_value_norm=True, has_image_token_mask=True),
    "T04": dict(has_image_token_mask=True),
    "T05": dict(nesterov=True),
    "T30": dict(mask_exists=True, scores_exists=True),
    "T36": dict(with_weight=False, with_weight_grad=False),
    "T37": dict(with_weight=False, with_out_bf16=False),
    "T42": dict(small_batch=True),
    "T46": dict(has_position_tensor=False, interleaved=True, conjugate=True),
}


def alternate_inputs(key, args):
    if key == "D09":
        args["src_emitted_stop_token"].fill_(True)
    elif key == "D02":
        args["output_idx_offset"].fill_(7)
        args["compact_indices"][0, 0] = -1
    elif key in ("D05", "D19"):
        args["remap"].fill_(-1)
        if key == "D19":
            args["fresh_tokens"].fill_(17)
    elif key == "D12":
        args["occupancy"][0, 1] = 1
    elif key == "D13":
        args["scores"][0].fill_(1)  # tie selects rank zero
        args["physical_order"][0, 0] = 1
        args["physical_order"][0, 1] = 0
    elif key == "D14":
        args["context_lens"].fill_(1)
    elif key == "D21":
        args["gate_force_random"].fill_(True)
    elif key == "D22":
        args["input_ids"].fill_(1001)
    elif key == "D32":
        args["tokens"][1] = -1
    elif key == "D35":
        args["src_golden_output"].fill_(19)
    elif key == "D46":
        args["logprobs_index"].fill_(9)
        args["emitted_stop_token"].fill_(True)
    elif key == "D47":
        args["row_mask"].fill_(False)
    elif key == "T04":
        args["image_token_mask"].fill_(True)
