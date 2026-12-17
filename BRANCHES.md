# 特化参数、输出检查与源码条件

按入口列出三组运行记录。布尔值只出现一种取值时，反向值尚无运行证据。两个值都出现也不代表所有组合合法或均已验证。部分参数只影响调度或在当前实现中没有被读取。

静态清单提取该入口及同文件调用函数中的 if、条件表达式、while、断言、T.assume、T.device_assert、T.Select、T.if_then_else。链接指向独立源码行。未遍历外部模块、包装层分发、隐式向量掩码与编译器内部分支。没有设备分支计数，未标注命中次数。

## D00

[`candidate_block_max_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/candidate_blocks.py#L9) · 一行，保留 64 个分数和强制入选的最后一块，避免只有正无穷。

块宽 8/16，空行，跨 16384 长行

|实参|base|small|branch|
|---|---|---|---|
|max_model_len|`128`|`64`|`64`|
|block_size|`16`|`16`|`8`|

* [base](evidence/a5/D00.json) · [生成代码](evidence/a5/D00.asc) · valid_blocks, block_scores (slice)
* [small](evidence/small/D00.json) · [生成代码](evidence/small/D00.asc) · 与 base 的 ASC 不同 · valid_blocks, block_scores (slice)
* [branch](evidence/branch/D00.json) · [生成代码](evidence/branch/D00.asc) · 与 small 的 ASC 不同 · valid_blocks, block_scores (slice)

静态条件共 6 项。

* [L11](kernels/di/asc/candidate_blocks.py#L11) Assert `block_size in (8, 16)`
* [L42](kernels/di/asc/candidate_blocks.py#L42) Assert `T.cast(num_rows, T.int64) * tasks_per_row < 2 ** 31`
* [L89](kernels/di/asc/candidate_blocks.py#L89) If `prep_core == 0`
* [L187](kernels/di/asc/candidate_blocks.py#L187) If `total_tasks > 0`
* [L206](kernels/di/asc/candidate_blocks.py#L206) If `block_size == 16`
* [L220](kernels/di/asc/candidate_blocks.py#L220) If `full_vectors * 64 < tile_blocks`

## D01

[`get_candidate_compact_lens_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/candidate_blocks.py#L230) · 一行四个候选块，整块合计 64。

负候选、末块不足、重复块

|实参|base|small|branch|
|---|---|---|---|
|topk_blocks|`4`|`4`|`—`|
|block_size|`16`|`16`|`—`|

* [base](evidence/a5/D01.json) · [生成代码](evidence/a5/D01.asc) · compact_lens
* [small](evidence/small/D01.json) · [生成代码](evidence/small/D01.asc) · 与 base 的 ASC 相同 · compact_lens

静态条件共 2 项。

* [L232](kernels/di/asc/candidate_blocks.py#L232) Assert `block_size in (8, 16)`
* [L233](kernels/di/asc/candidate_blocks.py#L233) Assert `0 < topk_blocks <= 4096`

## D02

[`restore_candidate_indices_inplace_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/candidate_blocks.py#L283) · 一行 16 个索引，候选逻辑宽 4、行距 8，两个 stride 都须为 8 的倍数。

有无偏移，负索引、越界 slot、负块号

|实参|base|small|branch|
|---|---|---|---|
|topk_tokens|`16`|`16`|`16`|
|topk_blocks|`4`|`4`|`4`|
|block_size|`16`|`16`|`16`|
|has_offset|`False`|`False`|`True`|

* [base](evidence/a5/D02.json) · [生成代码](evidence/a5/D02.asc) · compact_indices
* [small](evidence/small/D02.json) · [生成代码](evidence/small/D02.asc) · 与 base 的 ASC 相同 · compact_indices
* [branch](evidence/branch/D02.json) · [生成代码](evidence/branch/D02.asc) · 与 small 的 ASC 不同 · compact_indices

静态条件共 7 项。

* [L285](kernels/di/asc/candidate_blocks.py#L285) Assert `block_size in (8, 16)`
* [L286](kernels/di/asc/candidate_blocks.py#L286) Assert `0 < topk_blocks <= 4096`
* [L306](kernels/di/asc/candidate_blocks.py#L306) assume `index_stride % 8 == 0`
* [L307](kernels/di/asc/candidate_blocks.py#L307) assume `candidate_stride % 8 == 0`
* [L325](kernels/di/asc/candidate_blocks.py#L325) If `has_offset`
* [L335](kernels/di/asc/candidate_blocks.py#L335) If `has_offset`
* [L346](kernels/di/asc/candidate_blocks.py#L346) If `has_offset`

## D03

[`compress_and_update_state_prefill_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/compress.py#L12) · 一个二合一压缩组，一个状态槽，DIM 保持 128。

比例 1/2，both/compute/store，HAS_INDEX 和 CP_LOCAL 互斥，CP_LOCAL 限 compute 且比例 2

|实参|base|small|branch|
|---|---|---|---|
|STAGE|`'both'`|`'both'`|`'compute'`|
|CP_LOCAL|`False`|`False`|`False`|
|DIM|`128`|`128`|`128`|
|COMPRESS_RATIO|`2`|`2`|`2`|
|HAS_INDEX|`False`|`False`|`False`|

* [base](evidence/a5/D03.json) · [生成代码](evidence/a5/D03.asc) · kv_compressed
* [small](evidence/small/D03.json) · [生成代码](evidence/small/D03.asc) · 与 base 的 ASC 相同 · kv_compressed
* [branch](evidence/branch/D03.json) · [生成代码](evidence/branch/D03.asc) · 与 small 的 ASC 不同 · kv_compressed

静态条件共 31 项。

* [L20](kernels/di/asc/compress.py#L20) Assert `COMPRESS_RATIO in (1, 2)`
* [L21](kernels/di/asc/compress.py#L21) Assert `STAGE in ('both', 'compute', 'store')`
* [L22](kernels/di/asc/compress.py#L22) Assert `not (HAS_INDEX and CP_LOCAL)`
* [L23](kernels/di/asc/compress.py#L23) Assert `not CP_LOCAL or (STAGE == 'compute' and COMPRESS_RATIO == 2)`
* [L25](kernels/di/asc/compress.py#L25) IfExp `HAS_INDEX or CP_LOCAL`
* [L38](kernels/di/asc/compress.py#L38) Assert `DIM_BLK % _ASCEND_SIMD_LANES == 0`
* [L58](kernels/di/asc/compress.py#L58) IfExp `CP_LOCAL`
* [L61](kernels/di/asc/compress.py#L61) assume `state_cache_stride0 % 8 == 0`
* [L62](kernels/di/asc/compress.py#L62) assume `score_stride0 % 8 == 0`
* [L63](kernels/di/asc/compress.py#L63) assume `latent_stride0 % 8 == 0`
* [L65](kernels/di/asc/compress.py#L65) If `STAGE != 'store'`
* [L72](kernels/di/asc/compress.py#L72) If `CP_LOCAL`
* [L75](kernels/di/asc/compress.py#L75) While `seq_id < hi`
* [L77](kernels/di/asc/compress.py#L77) If `cu_seqlens_q[mid] <= T.max(token, 0)`
* [L83](kernels/di/asc/compress.py#L83) assume `0 <= seq_id < num_seqs`
* [L92](kernels/di/asc/compress.py#L92) assume `0 <= state_idx < num_state_slots`
* [L96](kernels/di/asc/compress.py#L96) If `CP_LOCAL`
* [L97](kernels/di/asc/compress.py#L97) if_then_else `token >= 0`
* [L102](kernels/di/asc/compress.py#L102) If `block_id >= 0 and block_id < total_new_blocks`
* [L117](kernels/di/asc/compress.py#L117) If `pos < qstart`
* [L119](kernels/di/asc/compress.py#L119) assume `0 <= cache_idx < state_cache_size`
* [L130](kernels/di/asc/compress.py#L130) If `CP_LOCAL`
* [L132](kernels/di/asc/compress.py#L132) If `HAS_INDEX`
* [L133](kernels/di/asc/compress.py#L133) assume `0 <= orig_idx < total_q`
* [L137](kernels/di/asc/compress.py#L137) assume `0 <= load_idx < score_latent_shape_0`
* [L180](kernels/di/asc/compress.py#L180) If `STAGE != 'compute'`
* [L191](kernels/di/asc/compress.py#L191) assume `0 <= state_idx < num_state_slots`
* [L210](kernels/di/asc/compress.py#L210) If `HAS_INDEX`
* [L211](kernels/di/asc/compress.py#L211) assume `0 <= idx < total_q`
* [L215](kernels/di/asc/compress.py#L215) Select `cache_idx < 0`
* [L216](kernels/di/asc/compress.py#L216) assume `0 <= cache_idx < state_cache_size`

## D04

[`compress_and_update_state_decode_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/compress.py#L229) · 单请求，context=4 保留位置 3 和前序 cache。

比例 1/2，成组与未成组，环形回绕

|实参|base|small|branch|
|---|---|---|---|
|DIM|`128`|`128`|`—`|
|COMPRESS_RATIO|`2`|`2`|`—`|

* [base](evidence/a5/D04.json) · [生成代码](evidence/a5/D04.asc) · state_cache (slice)
* [small](evidence/small/D04.json) · [生成代码](evidence/small/D04.asc) · 与 base 的 ASC 相同 · state_cache (slice)

静态条件共 25 项。

* [L234](kernels/di/asc/compress.py#L234) Assert `COMPRESS_RATIO in (1, 2)`
* [L259](kernels/di/asc/compress.py#L259) IfExp `_FULL_WINDOW_FITS`
* [L262](kernels/di/asc/compress.py#L262) Assert `DIM_BLK % _ASCEND_SIMD_LANES == 0`
* [L284](kernels/di/asc/compress.py#L284) assume `score_stride0 % 8 == 0`
* [L285](kernels/di/asc/compress.py#L285) assume `latent_stride0 % 8 == 0`
* [L286](kernels/di/asc/compress.py#L286) assume `state_cache_stride0 % 8 == 0`
* [L293](kernels/di/asc/compress.py#L293) If `STORE_PREFETCH`
* [L300](kernels/di/asc/compress.py#L300) if_then_else `tail == 0`
* [L305](kernels/di/asc/compress.py#L305) If `STORE_PREFETCH`
* [L308](kernels/di/asc/compress.py#L308) If `tail == 0 or idx < total_q`
* [L309](kernels/di/asc/compress.py#L309) assume `0 <= idx < total_q`
* [L315](kernels/di/asc/compress.py#L315) If `(tail == 0 or idx < total_q) and d < DIM`
* [L316](kernels/di/asc/compress.py#L316) assume `0 <= idx < total_q`
* [L321](kernels/di/asc/compress.py#L321) If `(tail == 0 or idx < total_q) and d < DIM`
* [L322](kernels/di/asc/compress.py#L322) assume `0 <= idx < total_q`
* [L323](kernels/di/asc/compress.py#L323) If `STORE_PREFETCH`
* [L331](kernels/di/asc/compress.py#L331) assume `0 <= state_idx < num_state_slots`
* [L332](kernels/di/asc/compress.py#L332) assume `0 <= cache_pos < state_cache_size`
* [L335](kernels/di/asc/compress.py#L335) If `klen % COMPRESS_RATIO != 0`
* [L358](kernels/di/asc/compress.py#L358) If `abs_pos % COMPRESS_RATIO == COMPRESS_RATIO - 1`
* [L360](kernels/di/asc/compress.py#L360) assume `-state_cache_size < block_start_pos_slot < state_cache_size`
* [L361](kernels/di/asc/compress.py#L361) assume `0 <= state_idx < num_state_slots`
* [L379](kernels/di/asc/compress.py#L379) If `block_start_pos_slot + COMPRESS_RATIO <= state_cache_size`
* [L393](kernels/di/asc/compress.py#L393) Select `_cache_idx >= state_cache_size`
* [L394](kernels/di/asc/compress.py#L394) assume `0 <= cache_idx < state_cache_size`

## D05

[`compute_seqlens_k_zos_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/compute_seqlens_k_zos.py#L15) · 单个有效序列，保留 nextn=2。

remap 命中与 -1、不同接受长度

|实参|base|small|branch|
|---|---|---|---|
|nextn|`2`|`2`|`2`|

* [base](evidence/a5/D05.json) · [生成代码](evidence/a5/D05.asc) · seqlens_k (slice)
* [small](evidence/small/D05.json) · [生成代码](evidence/small/D05.asc) · 与 base 的 ASC 相同 · seqlens_k (slice)
* [branch](evidence/branch/D05.json) · [生成代码](evidence/branch/D05.asc) · 与 small 的 ASC 相同 · seqlens_k (slice)

静态条件共 2 项。

* [L51](kernels/di/asc/compute_seqlens_k_zos.py#L51) If `i < blk_len`
* [L54](kernels/di/asc/compute_seqlens_k_zos.py#L54) If `prev != -1`

## D06

[`cp_compress_plan_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/cp_compress_plan.py#L14) · 一序列，两行压成一行，尾长 2。

本地与远端、尾部截断、无效 index

|实参|base|small|branch|
|---|---|---|---|
|tail_size|`8`|`8`|`—`|
|batch_dtype|`torch.int32`|`torch.int32`|`—`|
|compress_ratio|`2`|`2`|`—`|

* [base](evidence/a5/D06.json) · [生成代码](evidence/a5/D06.asc) · cu_tail
* [small](evidence/small/D06.json) · [生成代码](evidence/small/D06.asc) · 与 base 的 ASC 相同 · cu_tail

静态条件共 10 项。

* [L17](kernels/di/asc/cp_compress_plan.py#L17) Assert `compress_ratio > 0`
* [L50](kernels/di/asc/cp_compress_plan.py#L50) If `pid == 0`
* [L64](kernels/di/asc/cp_compress_plan.py#L64) If `j < count`
* [L68](kernels/di/asc/cp_compress_plan.py#L68) If `k < length`
* [L72](kernels/di/asc/cp_compress_plan.py#L72) if_then_else `owner == rank`
* [L81](kernels/di/asc/cp_compress_plan.py#L81) If `task < local_blocks`
* [L83](kernels/di/asc/cp_compress_plan.py#L83) If `local_row < rows // compress_ratio`
* [L86](kernels/di/asc/cp_compress_plan.py#L86) If `task < local_blocks + reverse_blocks`
* [L88](kernels/di/asc/cp_compress_plan.py#L88) If `compressed_row < c`
* [L92](kernels/di/asc/cp_compress_plan.py#L92) If `last >= cuq[b] and last < cuq[b + 1]`

## D07

[`confidence_head_fused_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/dflash.py#L14) · 一行，total_dim 必须按 64 对齐。

Markov 拼接由 rank>0 决定，temperature 改变

|实参|base|small|branch|
|---|---|---|---|
|n_embed|`1024`|`64`|`64`|
|markov_rank|`0`|`0`|`64`|
|has_markov_emb|`False`|`False`|`True`|

* [base](evidence/a5/D07.json) · [生成代码](evidence/a5/D07.asc) · out
* [small](evidence/small/D07.json) · [生成代码](evidence/small/D07.asc) · 与 base 的 ASC 不同 · out
* [branch](evidence/branch/D07.json) · [生成代码](evidence/branch/D07.asc) · 与 small 的 ASC 不同 · out

静态条件共 5 项。

* [L20](kernels/di/asc/dflash.py#L20) Assert `has_markov_emb == (markov_rank > 0)`
* [L29](kernels/di/asc/dflash.py#L29) Assert `total_dim % VEC == 0`
* [L30](kernels/di/asc/dflash.py#L30) Assert `total_dim <= 11000`
* [L33](kernels/di/asc/dflash.py#L33) Assert `num_stages >= 1`
* [L73](kernels/di/asc/dflash.py#L73) If `has_markov_emb`

## D08

[`dflash_input_store_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/dflash.py#L108) · 一行，n_embed 正值按 128 对齐。

hc_mult=1 与多路求均值

|实参|base|small|branch|
|---|---|---|---|
|n_embed|`1024`|`128`|`128`|
|hc_mult|`4`|`4`|`1`|

* [base](evidence/a5/D08.json) · [生成代码](evidence/a5/D08.asc) · out
* [small](evidence/small/D08.json) · [生成代码](evidence/small/D08.asc) · 与 base 的 ASC 不同 · out
* [branch](evidence/branch/D08.json) · [生成代码](evidence/branch/D08.asc) · 与 small 的 ASC 不同 · out

静态条件共 2 项。

* [L115](kernels/di/asc/dflash.py#L115) Assert `n_embed <= 8192 and n_embed % 128 == 0`
* [L142](kernels/di/asc/dflash.py#L142) If `hc_mult > 1`

## D09

[`copy_dflash_decode_input_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/dflash_copy.py#L15) · 源请求和 padding 各一，保留两种复制。

驱动输入、停止标志、无 padding

|实参|base|small|branch|
|---|---|---|---|
|has_driver_inputs|`True`|`True`|`True`|
|has_emitted_stop_token|`False`|`False`|`True`|

* [base](evidence/a5/D09.json) · [生成代码](evidence/a5/D09.asc) · dst_golden_tokens
* [small](evidence/small/D09.json) · [生成代码](evidence/small/D09.asc) · 与 base 的 ASC 相同 · dst_golden_tokens
* [branch](evidence/branch/D09.json) · [生成代码](evidence/branch/D09.asc) · 与 small 的 ASC 不同 · dst_emitted_stop_token, dst_golden_tokens

静态条件共 8 项。

* [L68](kernels/di/asc/dflash_copy.py#L68) If `has_driver_inputs`
* [L69](kernels/di/asc/dflash_copy.py#L69) If `has_emitted_stop_token`
* [L75](kernels/di/asc/dflash_copy.py#L75) If `has_driver_inputs`
* [L86](kernels/di/asc/dflash_copy.py#L86) If `not has_emitted_stop_token`
* [L99](kernels/di/asc/dflash_copy.py#L99) If `has_driver_inputs`
* [L116](kernels/di/asc/dflash_copy.py#L116) If `has_emitted_stop_token`
* [L123](kernels/di/asc/dflash_copy.py#L123) If `pad_use > 0`
* [L130](kernels/di/asc/dflash_copy.py#L130) If `has_driver_inputs`

## D10

[`eplb_replicate_gain_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/eplb_schedule.py#L13) · 一步一层，保留两个专家计算次大值。

并列最大、多个 step_chunks、最后一块不足

|实参|base|small|branch|
|---|---|---|---|
|num_steps|`64`|`1`|`—`|
|num_layers|`2`|`1`|`—`|
|num_experts|`8`|`2`|`—`|
|step_chunks|`1`|`1`|`—`|

* [base](evidence/a5/D10.json) · [生成代码](evidence/a5/D10.asc) · gain_partial
* [small](evidence/small/D10.json) · [生成代码](evidence/small/D10.asc) · 与 base 的 ASC 不同 · gain_partial

静态条件共 1 项。

* [L57](kernels/di/asc/eplb_schedule.py#L57) If `step < num_steps`

## D11

[`eplb_replicate_apply_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/eplb_schedule.py#L120) · 一层一专家加一个冗余位置。

多个 chunk 累加、并列、round_index 非零

|实参|base|small|branch|
|---|---|---|---|
|num_layers|`2`|`1`|`—`|
|num_experts|`8`|`1`|`—`|
|num_physical|`16`|`2`|`—`|
|step_chunks|`1`|`1`|`—`|

* [base](evidence/a5/D11.json) · [生成代码](evidence/a5/D11.asc) · physical_to_logical_map, logical_to_physical_map, logical_count, counts_f32
* [small](evidence/small/D11.json) · [生成代码](evidence/small/D11.asc) · 与 base 的 ASC 不同 · physical_to_logical_map, logical_to_physical_map, logical_count, counts_f32

静态条件共 0 项。


## D12

[`eplb_batch_greedy_score_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/eplb_schedule.py#L198) · 五个正参数全 1，唯一 rank 未满。

补充两 rank 一满一空，steps=2049 触发下一 chunk

|实参|base|small|branch|
|---|---|---|---|
|num_layers|`2`|`1`|`1`|
|num_experts|`8`|`1`|`1`|
|num_steps|`64`|`1`|`1`|
|num_physical|`16`|`1`|`2`|
|capacity|`4`|`1`|`1`|

* [base](evidence/a5/D12.json) · [生成代码](evidence/a5/D12.asc) · scores
* [small](evidence/small/D12.json) · [生成代码](evidence/small/D12.asc) · 与 base 的 ASC 不同 · scores
* [branch](evidence/branch/D12.json) · [生成代码](evidence/branch/D12.asc) · 与 small 的 ASC 不同 · scores

静态条件共 1 项。

* [L228](kernels/di/asc/eplb_schedule.py#L228) If `occupancy[layer, rank] < capacity`

## D13

[`eplb_batch_greedy_place_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/eplb_schedule.py#L265) · 五个正参数全 1，唯一 rank 写入 slot 0。

补充同分选最小 rank，steps=1025 才走非首 chunk

|实参|base|small|branch|
|---|---|---|---|
|num_layers|`2`|`1`|`1`|
|num_experts|`8`|`1`|`1`|
|num_steps|`64`|`1`|`1`|
|num_physical|`16`|`1`|`2`|
|capacity|`4`|`1`|`1`|

* [base](evidence/a5/D13.json) · [生成代码](evidence/a5/D13.asc) · occupancy, indices, loads, peaks
* [small](evidence/small/D13.json) · [生成代码](evidence/small/D13.asc) · 与 base 的 ASC 不同 · occupancy, indices, loads, peaks
* [branch](evidence/branch/D13.json) · [生成代码](evidence/branch/D13.asc) · 与 small 的 ASC 不同 · occupancy, indices, loads, peaks

静态条件共 1 项。

* [L321](kernels/di/asc/eplb_schedule.py#L321) If `chunk == 0`

## D14

[`convert_kv_index_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/flash_mla_utils.py#L14) · 单序列一行，保留 64 线程和 4 个物理块。

k 为 2 的幂，超出 context 的位置输出 -1

|实参|base|small|branch|
|---|---|---|---|
|s|`4`|`1`|`1`|
|k|`64`|`64`|`64`|
|n|`128`|`4`|`4`|
|block_size|`16`|`16`|`16`|

* [base](evidence/a5/D14.json) · [生成代码](evidence/a5/D14.asc) · topk_idxs
* [small](evidence/small/D14.json) · [生成代码](evidence/small/D14.asc) · 与 base 的 ASC 不同 · topk_idxs
* [branch](evidence/branch/D14.json) · [生成代码](evidence/branch/D14.asc) · 与 small 的 ASC 相同 · topk_idxs

静态条件共 3 项。

* [L21](kernels/di/asc/flash_mla_utils.py#L21) Assert `k > 0 and k & k - 1 == 0`
* [L22](kernels/di/asc/flash_mla_utils.py#L22) Assert `k <= 4096`
* [L45](kernels/di/asc/flash_mla_utils.py#L45) If `k_i < context_len`

## D15

[`fused_sample_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/fused_sample.py#L94) · 一行，vocab 为 64 正倍数，保留 top_k=16。

采样开关、拒绝采样依赖采样、外部概率质量、token 映射、位置偏移、top_p

|实参|base|small|branch|
|---|---|---|---|
|has_outside_mass|`False`|`False`|`False`|
|vocab_size|`4096`|`64`|`64`|
|do_sample|`True`|`True`|`False`|
|do_reject_sampling|`False`|`False`|`False`|
|has_token_index|`False`|`False`|`False`|
|has_sample_position_offsets|`False`|`False`|`False`|

* [base](evidence/a5/D15.json) · [生成代码](evidence/a5/D15.asc) · logprobs
* [small](evidence/small/D15.json) · [生成代码](evidence/small/D15.asc) · 与 base 的 ASC 不同 · logprobs
* [branch](evidence/branch/D15.json) · [生成代码](evidence/branch/D15.asc) · 与 small 的 ASC 不同 · logprobs

静态条件共 88 项。

* [L27](kernels/di/asc/fused_sample.py#L27) While `block >= 64`
* [L28](kernels/di/asc/fused_sample.py#L28) If `vocab_size % block == 0`
* [L56](kernels/di/asc/fused_sample.py#L56) If `do_top_p`
* [L60](kernels/di/asc/fused_sample.py#L60) If `do_top_k`
* [L70](kernels/di/asc/fused_sample.py#L70) If `do_top_p`
* [L73](kernels/di/asc/fused_sample.py#L73) If `do_top_k`
* [L76](kernels/di/asc/fused_sample.py#L76) If `do_top_p`
* [L78](kernels/di/asc/fused_sample.py#L78) IfExp `acc_groups == 2`
* [L81](kernels/di/asc/fused_sample.py#L81) If `do_top_k`
* [L83](kernels/di/asc/fused_sample.py#L83) IfExp `acc_groups == 2`
* [L104](kernels/di/asc/fused_sample.py#L104) Assert `not do_reject_sampling or do_sample`
* [L106](kernels/di/asc/fused_sample.py#L106) IfExp `do_reject_sampling`
* [L108](kernels/di/asc/fused_sample.py#L108) IfExp `do_sample`
* [L109](kernels/di/asc/fused_sample.py#L109) IfExp `has_token_index`
* [L114](kernels/di/asc/fused_sample.py#L114) IfExp `do_reject_sampling`
* [L119](kernels/di/asc/fused_sample.py#L119) Assert `vocab_size >= VL and vocab_size % VL == 0`
* [L126](kernels/di/asc/fused_sample.py#L126) Assert `BD % ACC_SLOTS == 0`
* [L127](kernels/di/asc/fused_sample.py#L127) Assert `BD <= 65535`
* [L133](kernels/di/asc/fused_sample.py#L133) IfExp `vocab_size > BD and vocab_size % (2 * VL) == 0`
* [L134](kernels/di/asc/fused_sample.py#L134) IfExp `ACC_GROUPS == 2`
* [L140](kernels/di/asc/fused_sample.py#L140) If `do_sample`
* [L142](kernels/di/asc/fused_sample.py#L142) If `do_reject_sampling`
* [L147](kernels/di/asc/fused_sample.py#L147) Assert `NUM_STAGES >= 1`
* [L155](kernels/di/asc/fused_sample.py#L155) if_then_else `col < vocab_size`
* [L181](kernels/di/asc/fused_sample.py#L181) assume `logits_stride % 8 == 0`
* [L182](kernels/di/asc/fused_sample.py#L182) assume `logprobs_stride % 8 == 0`
* [L183](kernels/di/asc/fused_sample.py#L183) If `do_reject_sampling`
* [L184](kernels/di/asc/fused_sample.py#L184) assume `last_nextn_llp_stride0 % 8 == 0`
* [L203](kernels/di/asc/fused_sample.py#L203) If `do_sample`
* [L205](kernels/di/asc/fused_sample.py#L205) If `do_reject_sampling`
* [L217](kernels/di/asc/fused_sample.py#L217) If `do_reject_sampling`
* [L222](kernels/di/asc/fused_sample.py#L222) device_assert `draft_tid >= -1 and draft_tid < vocab_size`
* [L223](kernels/di/asc/fused_sample.py#L223) If `draft_tid >= 0`
* [L228](kernels/di/asc/fused_sample.py#L228) IfExp `not do_reject_sampling`
* [L279](kernels/di/asc/fused_sample.py#L279) device_assert `T.isfinite(sum_ub[0])`
* [L303](kernels/di/asc/fused_sample.py#L303) If `filter_active`
* [L348](kernels/di/asc/fused_sample.py#L348) Select `top_k_active`
* [L368](kernels/di/asc/fused_sample.py#L368) If `search_active`
* [L388](kernels/di/asc/fused_sample.py#L388) If `vocab_size > BD`
* [L390](kernels/di/asc/fused_sample.py#L390) If `search_active`
* [L399](kernels/di/asc/fused_sample.py#L399) If `top_p_active`
* [L400](kernels/di/asc/fused_sample.py#L400) If `top_k_active`
* [L408](kernels/di/asc/fused_sample.py#L408) If `top_k_active`
* [L419](kernels/di/asc/fused_sample.py#L419) If `top_p_active`
* [L423](kernels/di/asc/fused_sample.py#L423) If `top_k_active`
* [L441](kernels/di/asc/fused_sample.py#L441) IfExp `j < 2`
* [L454](kernels/di/asc/fused_sample.py#L454) If `vocab_size > BD and top_p_only`
* [L461](kernels/di/asc/fused_sample.py#L461) If `vocab_size > BD and top_p_only`
* [L464](kernels/di/asc/fused_sample.py#L464) If `vocab_size > BD and top_p_active and top_k_active`
* [L472](kernels/di/asc/fused_sample.py#L472) If `T.reinterpret(bounds_ub[5], T.int32) == 0`
* [L475](kernels/di/asc/fused_sample.py#L475) If `top_p_active`
* [L481](kernels/di/asc/fused_sample.py#L481) If `top_k_active`
* [L490](kernels/di/asc/fused_sample.py#L490) If `not partition_done`
* [L510](kernels/di/asc/fused_sample.py#L510) If `not partition_done`
* [L511](kernels/di/asc/fused_sample.py#L511) Select `counts_ub[7] <= 0`
* [L511](kernels/di/asc/fused_sample.py#L511) Select `counts_ub[7] >= counts_ub[3]`
* [L512](kernels/di/asc/fused_sample.py#L512) If `chunk_state == 2`
* [L521](kernels/di/asc/fused_sample.py#L521) If `chunk_state == mode`
* [L522](kernels/di/asc/fused_sample.py#L522) IfExp `mode == 2`
* [L527](kernels/di/asc/fused_sample.py#L527) If `mode == 1`
* [L531](kernels/di/asc/fused_sample.py#L531) If `mode == 2`
* [L540](kernels/di/asc/fused_sample.py#L540) If `not partition_done`
* [L552](kernels/di/asc/fused_sample.py#L552) If `do_sample`
* [L558](kernels/di/asc/fused_sample.py#L558) If `verify`
* [L565](kernels/di/asc/fused_sample.py#L565) If `valid`
* [L570](kernels/di/asc/fused_sample.py#L570) If `do_reject_sampling`
* [L572](kernels/di/asc/fused_sample.py#L572) Select `verify`
* [L577](kernels/di/asc/fused_sample.py#L577) If `filter_active`
* [L607](kernels/di/asc/fused_sample.py#L607) If `do_sample`
* [L610](kernels/di/asc/fused_sample.py#L610) If `verify`
* [L627](kernels/di/asc/fused_sample.py#L627) If `not valid`
* [L629](kernels/di/asc/fused_sample.py#L629) Select `eos_token_id < vocab_size`
* [L632](kernels/di/asc/fused_sample.py#L632) If `col < vocab_size`
* [L633](kernels/di/asc/fused_sample.py#L633) Select `col == eos_col`
* [L634](kernels/di/asc/fused_sample.py#L634) If `do_sample and T.get_thread_binding() == 0`
* [L636](kernels/di/asc/fused_sample.py#L636) If `do_reject_sampling`
* [L638](kernels/di/asc/fused_sample.py#L638) If `do_sample`
* [L644](kernels/di/asc/fused_sample.py#L644) If `has_sample_position_offsets`
* [L650](kernels/di/asc/fused_sample.py#L650) If `verify`
* [L654](kernels/di/asc/fused_sample.py#L654) If `sample_cfg.n_slots == 1 and draft_tid >= 0`
* [L655](kernels/di/asc/fused_sample.py#L655) if_then_else `draft_tid > 0`
* [L656](kernels/di/asc/fused_sample.py#L656) if_then_else `draft_tid > 0`
* [L657](kernels/di/asc/fused_sample.py#L657) IfExp `has_outside_mass`
* [L672](kernels/di/asc/fused_sample.py#L672) If `sample_cfg.n_slots == 1 and offset_ub[0] >= 0`
* [L674](kernels/di/asc/fused_sample.py#L674) If `sample_cfg.n_slots > 1 and offset_ub[0] >= 0`
* [L685](kernels/di/asc/fused_sample.py#L685) IfExp `has_token_index`
* [L702](kernels/di/asc/fused_sample.py#L702) If `has_token_index`
* [L704](kernels/di/asc/fused_sample.py#L704) If `T.get_thread_binding() == 0`

## D16

[`_fused_norm_rope_cast_store_kvcache_kernel`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/fused_transform.py#L27) · 单 batch 单头，head_dim 限 128 或 512，rotary_dim=64。

归一化、RoPE 排列与共轭、BF16 返回阶段、FP4/FP8、写 cache、流水与布局需联动

|实参|base|small|branch|
|---|---|---|---|
|heads_per_simd|`0`|`0`|`0`|
|pipeline_stages|`0`|`0`|`0`|
|post_rows|`1`|`1`|`1`|
|rstd_rows|`0`|`0`|`0`|
|retain_input|`True`|`True`|`True`|
|input_is_flat|`True`|`True`|`True`|
|input_head_burst|`True`|`True`|`True`|
|num_heads|`1`|`1`|`1`|
|head_dim|`128`|`128`|`128`|
|do_norm|`True`|`True`|`True`|
|norm_eps|`1e-06`|`1e-06`|`1e-06`|
|do_rope|`True`|`True`|`True`|
|rotary_dim|`64`|`64`|`64`|
|rope_offset|`64`|`64`|`64`|
|positions_dtype|`'int32'`|`'int32'`|`'int32'`|
|is_neox|`False`|`False`|`True`|
|conjugate|`False`|`False`|`True`|
|cast_fmt|`'e4m3'`|`'e4m3'`|`'e4m3'`|
|num_per_channels|`32`|`32`|`32`|
|round_sf|`True`|`True`|`True`|
|sf_format|`'ue8m0'`|`'ue8m0'`|`'ue8m0'`|
|return_bf16|`True`|`True`|`True`|
|bf16_stage|`'transform'`|`'transform'`|`'transform'`|
|return_quant|`True`|`True`|`True`|
|do_cast|`True`|`True`|`True`|
|is_fp4|`False`|`False`|`False`|
|quantized_elements|`128`|`128`|`128`|
|elements_per_sf|`32`|`32`|`32`|
|num_scales|`4`|`4`|`4`|
|sf_storage|`4`|`4`|`4`|
|cache_sf_format|`'ue8m0'`|`'ue8m0'`|`'ue8m0'`|
|store_cache|`False`|`False`|`False`|
|token_interleaved|`False`|`False`|`False`|
|block_size|`64`|`64`|`64`|
|small_batch|`True`|`True`|`True`|

* [base](evidence/a5/D16.json) · [生成代码](evidence/a5/D16.asc) · out_bf16
* [small](evidence/small/D16.json) · [生成代码](evidence/small/D16.asc) · 与 base 的 ASC 相同 · out_bf16
* [branch](evidence/branch/D16.json) · [生成代码](evidence/branch/D16.asc) · 与 small 的 ASC 不同 · out_bf16

静态条件共 149 项。

* [L68](kernels/di/asc/fused_transform.py#L68) IfExp `do_cast`
* [L69](kernels/di/asc/fused_transform.py#L69) Assert `heads_per_simd in (1, 2, 4, 8, 16, 32)`
* [L70](kernels/di/asc/fused_transform.py#L70) Assert `num_heads > 0`
* [L71](kernels/di/asc/fused_transform.py#L71) Assert `num_heads % heads_per_simd == 0 or heads_per_simd % num_heads == 0`
* [L77](kernels/di/asc/fused_transform.py#L77) Assert `post_rows in (1, 2, 4, 8)`
* [L78](kernels/di/asc/fused_transform.py#L78) Assert `rstd_rows in (1, 2, 4, 8, 16)`
* [L79](kernels/di/asc/fused_transform.py#L79) Assert `heads_per_simd % rstd_rows == 0 and rstd_rows % post_rows == 0`
* [L80](kernels/di/asc/fused_transform.py#L80) Assert `do_norm or (rstd_rows == post_rows == 1 and retain_input)`
* [L81](kernels/di/asc/fused_transform.py#L81) Assert `0 <= pipeline_stages <= 5`
* [L82](kernels/di/asc/fused_transform.py#L82) IfExp `retain_input`
* [L86](kernels/di/asc/fused_transform.py#L86) IfExp `serial_rows`
* [L87](kernels/di/asc/fused_transform.py#L87) IfExp `retain_input`
* [L88](kernels/di/asc/fused_transform.py#L88) Assert `not cache_only_earlyout or post_rows == 1`
* [L90](kernels/di/asc/fused_transform.py#L90) Assert `head_dim in (128, 512)`
* [L91](kernels/di/asc/fused_transform.py#L91) Assert `head_dim % _VL_B16 == 0`
* [L92](kernels/di/asc/fused_transform.py#L92) Assert `positions_dtype in ('int32', 'int64')`
* [L93](kernels/di/asc/fused_transform.py#L93) If `do_norm`
* [L94](kernels/di/asc/fused_transform.py#L94) Assert `norm_eps > 0.0`
* [L95](kernels/di/asc/fused_transform.py#L95) If `do_rope`
* [L96](kernels/di/asc/fused_transform.py#L96) Assert `rotary_dim in (64, 128)`
* [L97](kernels/di/asc/fused_transform.py#L97) Assert `rotary_dim <= head_dim and rotary_dim % 2 == 0`
* [L98](kernels/di/asc/fused_transform.py#L98) Assert `rope_offset + rotary_dim == head_dim`
* [L105](kernels/di/asc/fused_transform.py#L105) If `do_cast`
* [L106](kernels/di/asc/fused_transform.py#L106) Assert `cast_fmt in ('e4m3', 'e2m1')`
* [L107](kernels/di/asc/fused_transform.py#L107) Assert `not store_cache or num_heads == 1`
* [L108](kernels/di/asc/fused_transform.py#L108) Assert `quantized_elements == head_dim`
* [L110](kernels/di/asc/fused_transform.py#L110) Assert `group_size in (16, 32, 64, 128)`
* [L111](kernels/di/asc/fused_transform.py#L111) Assert `num_scales <= sf_storage <= 64`
* [L113](kernels/di/asc/fused_transform.py#L113) If `is_fp4`
* [L114](kernels/di/asc/fused_transform.py#L114) Assert `quantized_elements % _VL_B16 == 0`
* [L115](kernels/di/asc/fused_transform.py#L115) If `fp4_e4m3_scale`
* [L116](kernels/di/asc/fused_transform.py#L116) Assert `quantized_elements % 512 == 0 and group_size == 16`
* [L118](kernels/di/asc/fused_transform.py#L118) Assert `quantized_elements % 64 == 0 and group_size in (32, 64, 128)`
* [L119](kernels/di/asc/fused_transform.py#L119) Assert `_VL_B16 % group_size == 0`
* [L120](kernels/di/asc/fused_transform.py#L120) IfExp `is_fp4`
* [L127](kernels/di/asc/fused_transform.py#L127) IfExp `cache_sf_format == 'fp32'`
* [L130](kernels/di/asc/fused_transform.py#L130) IfExp `input_is_flat`
* [L131](kernels/di/asc/fused_transform.py#L131) If `input_is_flat`
* [L145](kernels/di/asc/fused_transform.py#L145) IfExp `is_fp4`
* [L148](kernels/di/asc/fused_transform.py#L148) IfExp `merged_store`
* [L149](kernels/di/asc/fused_transform.py#L149) If `merged_store`
* [L150](kernels/di/asc/fused_transform.py#L150) Assert `do_cast and head_dim == 512`
* [L151](kernels/di/asc/fused_transform.py#L151) Assert `payload_bytes == (288 if is_fp4 else 528)`
* [L151](kernels/di/asc/fused_transform.py#L151) IfExp `is_fp4`
* [L152](kernels/di/asc/fused_transform.py#L152) IfExp `store_cache and (not merged_store)`
* [L154](kernels/di/asc/fused_transform.py#L154) IfExp `do_norm`
* [L161](kernels/di/asc/fused_transform.py#L161) If `return_bf16`
* [L163](kernels/di/asc/fused_transform.py#L163) If `do_rope`
* [L165](kernels/di/asc/fused_transform.py#L165) If `store_cache and heads_per_simd > 1`
* [L167](kernels/di/asc/fused_transform.py#L167) If `do_cast and (return_quant or store_cache)`
* [L168](kernels/di/asc/fused_transform.py#L168) If `merged_store`
* [L172](kernels/di/asc/fused_transform.py#L172) IfExp `heads_per_simd == 1`
* [L174](kernels/di/asc/fused_transform.py#L174) If `do_cast`
* [L175](kernels/di/asc/fused_transform.py#L175) IfExp `return_quant or store_cache`
* [L175](kernels/di/asc/fused_transform.py#L175) IfExp `round_sf`
* [L176](kernels/di/asc/fused_transform.py#L176) IfExp `do_norm`
* [L179](kernels/di/asc/fused_transform.py#L179) IfExp `do_cast`
* [L181](kernels/di/asc/fused_transform.py#L181) Assert `1 <= num_stages <= max_ub_stages`
* [L194](kernels/di/asc/fused_transform.py#L194) If `round_sf`
* [L215](kernels/di/asc/fused_transform.py#L215) If `rotary_dim == 128`
* [L216](kernels/di/asc/fused_transform.py#L216) If `half_half`
* [L220](kernels/di/asc/fused_transform.py#L220) If `conjugate`
* [L230](kernels/di/asc/fused_transform.py#L230) If `half_half`
* [L240](kernels/di/asc/fused_transform.py#L240) If `half_half`
* [L243](kernels/di/asc/fused_transform.py#L243) If `conjugate`
* [L256](kernels/di/asc/fused_transform.py#L256) IfExp `conjugate`
* [L257](kernels/di/asc/fused_transform.py#L257) IfExp `conjugate`
* [L277](kernels/di/asc/fused_transform.py#L277) If `head_dim == 512`
* [L291](kernels/di/asc/fused_transform.py#L291) If `do_cast`
* [L312](kernels/di/asc/fused_transform.py#L312) IfExp `do_rope`
* [L314](kernels/di/asc/fused_transform.py#L314) IfExp `do_cast`
* [L315](kernels/di/asc/fused_transform.py#L315) IfExp `do_cast`
* [L319](kernels/di/asc/fused_transform.py#L319) If `store_cache and (not merged_store)`
* [L331](kernels/di/asc/fused_transform.py#L331) IfExp `do_rope`
* [L332](kernels/di/asc/fused_transform.py#L332) IfExp `do_rope`
* [L333](kernels/di/asc/fused_transform.py#L333) If `return_bf16`
* [L336](kernels/di/asc/fused_transform.py#L336) If `do_cast and (return_quant or store_cache)`
* [L337](kernels/di/asc/fused_transform.py#L337) If `merged_store`
* [L338](kernels/di/asc/fused_transform.py#L338) IfExp `is_fp4`
* [L345](kernels/di/asc/fused_transform.py#L345) IfExp `heads_per_simd == 1`
* [L348](kernels/di/asc/fused_transform.py#L348) If `store_cache`
* [L350](kernels/di/asc/fused_transform.py#L350) If `store_cache and heads_per_simd > 1`
* [L353](kernels/di/asc/fused_transform.py#L353) If `do_cast`
* [L355](kernels/di/asc/fused_transform.py#L355) IfExp `round_sf`
* [L357](kernels/di/asc/fused_transform.py#L357) If `return_quant or store_cache`
* [L361](kernels/di/asc/fused_transform.py#L361) If `do_norm`
* [L367](kernels/di/asc/fused_transform.py#L367) If `store_cache and heads_per_simd > 1`
* [L369](kernels/di/asc/fused_transform.py#L369) If `cache_only_earlyout`
* [L371](kernels/di/asc/fused_transform.py#L371) If `heads_per_simd == 1`
* [L375](kernels/di/asc/fused_transform.py#L375) If `slots_ub[h] != -1`
* [L377](kernels/di/asc/fused_transform.py#L377) If `not cache_only_earlyout or tile_has_valid_slot != 0`
* [L378](kernels/di/asc/fused_transform.py#L378) If `input_is_flat`
* [L380](kernels/di/asc/fused_transform.py#L380) If `input_head_burst and num_heads % heads_per_simd == 0`
* [L386](kernels/di/asc/fused_transform.py#L386) If `h < act_rows`
* [L389](kernels/di/asc/fused_transform.py#L389) If `do_rope`
* [L392](kernels/di/asc/fused_transform.py#L392) If `token < rows // num_heads`
* [L398](kernels/di/asc/fused_transform.py#L398) If `do_norm`
* [L404](kernels/di/asc/fused_transform.py#L404) IfExp `serial_rows and rstd_rows < heads_per_simd`
* [L409](kernels/di/asc/fused_transform.py#L409) If `do_norm`
* [L412](kernels/di/asc/fused_transform.py#L412) If `rstd_rows > 1`
* [L416](kernels/di/asc/fused_transform.py#L416) IfExp `retain_input`
* [L418](kernels/di/asc/fused_transform.py#L418) IfExp `retain_input`
* [L423](kernels/di/asc/fused_transform.py#L423) If `do_norm`
* [L434](kernels/di/asc/fused_transform.py#L434) If `rstd_rows == 1`
* [L438](kernels/di/asc/fused_transform.py#L438) If `do_norm`
* [L441](kernels/di/asc/fused_transform.py#L441) IfExp `retain_input`
* [L446](kernels/di/asc/fused_transform.py#L446) If `retain_input or post_rows == 1 or h < act_rows`
* [L447](kernels/di/asc/fused_transform.py#L447) IfExp `retain_input`
* [L448](kernels/di/asc/fused_transform.py#L448) If `do_norm`
* [L449](kernels/di/asc/fused_transform.py#L449) IfExp `rstd_rows == 1`
* [L454](kernels/di/asc/fused_transform.py#L454) If `retain_input`
* [L461](kernels/di/asc/fused_transform.py#L461) If `do_norm`
* [L468](kernels/di/asc/fused_transform.py#L468) If `return_bf16 and bf16_stage == 'norm'`
* [L469](kernels/di/asc/fused_transform.py#L469) If `do_norm`
* [L475](kernels/di/asc/fused_transform.py#L475) If `do_rope and p == head_dim // _VL_B16 - 1`
* [L478](kernels/di/asc/fused_transform.py#L478) If `rotary_dim == 128`
* [L482](kernels/di/asc/fused_transform.py#L482) If `do_norm`
* [L498](kernels/di/asc/fused_transform.py#L498) If `return_bf16 and bf16_stage not in ('norm', 'cast_back')`
* [L499](kernels/di/asc/fused_transform.py#L499) If `do_norm or (do_rope and p == head_dim // _VL_B16 - 1)`
* [L503](kernels/di/asc/fused_transform.py#L503) If `do_cast`
* [L506](kernels/di/asc/fused_transform.py#L506) If `do_norm or (do_rope and p == head_dim // _VL_B16 - 1)`
* [L517](kernels/di/asc/fused_transform.py#L517) If `do_cast`
* [L519](kernels/di/asc/fused_transform.py#L519) IfExp `reciprocal_lut_enabled`
* [L522](kernels/di/asc/fused_transform.py#L522) If `round_sf`
* [L526](kernels/di/asc/fused_transform.py#L526) If `return_quant or store_cache`
* [L531](kernels/di/asc/fused_transform.py#L531) If `return_quant or store_cache`
* [L538](kernels/di/asc/fused_transform.py#L538) IfExp `round_sf`
* [L539](kernels/di/asc/fused_transform.py#L539) IfExp `round_sf`
* [L542](kernels/di/asc/fused_transform.py#L542) If `return_quant or store_cache`
* [L545](kernels/di/asc/fused_transform.py#L545) If `return_quant or store_cache`
* [L546](kernels/di/asc/fused_transform.py#L546) If `is_fp4`
* [L562](kernels/di/asc/fused_transform.py#L562) If `head_dim == 128 and sf_storage == num_scales`
* [L573](kernels/di/asc/fused_transform.py#L573) If `return_bf16 and bf16_stage == 'cast_back'`
* [L575](kernels/di/asc/fused_transform.py#L575) If `return_quant or store_cache`
* [L577](kernels/di/asc/fused_transform.py#L577) If `cache_sf_format == 'fp32'`
* [L588](kernels/di/asc/fused_transform.py#L588) If `return_bf16`
* [L590](kernels/di/asc/fused_transform.py#L590) If `return_quant`
* [L591](kernels/di/asc/fused_transform.py#L591) If `heads_per_simd == 1`
* [L602](kernels/di/asc/fused_transform.py#L602) If `store_cache`
* [L603](kernels/di/asc/fused_transform.py#L603) If `heads_per_simd == 1`
* [L605](kernels/di/asc/fused_transform.py#L605) If `slot != -1`
* [L608](kernels/di/asc/fused_transform.py#L608) If `merged_store`
* [L621](kernels/di/asc/fused_transform.py#L621) If `h < act_rows`
* [L622](kernels/di/asc/fused_transform.py#L622) If `slots_ub[h] != first_slot + h`
* [L624](kernels/di/asc/fused_transform.py#L624) If `contiguous != 0`
* [L627](kernels/di/asc/fused_transform.py#L627) If `merged_store`
* [L647](kernels/di/asc/fused_transform.py#L647) If `h < act_rows`
* [L649](kernels/di/asc/fused_transform.py#L649) If `slot != -1`
* [L652](kernels/di/asc/fused_transform.py#L652) If `merged_store`

## D17

[`gather_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/gather.py#L16) · 单输入行单索引，保留 128 字节 MTE 路径。

补充 8 字节短行，另测 4/2/1 字节打包和负索引

|实参|base|small|branch|
|---|---|---|---|
|D|`128`|`128`|`8`|
|dtype|`torch.int8`|`torch.int8`|`torch.int8`|
|index_dtype|`torch.int32`|`torch.int32`|`torch.int32`|
|x_stride|`128`|`128`|`8`|

* [base](evidence/a5/D17.json) · [生成代码](evidence/a5/D17.asc) · Y
* [small](evidence/small/D17.json) · [生成代码](evidence/small/D17.asc) · 与 base 的 ASC 相同 · Y
* [branch](evidence/branch/D17.json) · [生成代码](evidence/branch/D17.asc) · 与 small 的 ASC 不同 · Y

静态条件共 8 项。

* [L38](kernels/di/asc/gather.py#L38) If `D >= MIN_MTE_ROW_BYTES`
* [L63](kernels/di/asc/gather.py#L63) If `b < rem`
* [L65](kernels/di/asc/gather.py#L65) If `idx >= 0 and idx < n`
* [L73](kernels/di/asc/gather.py#L73) If `D % 8 == 0 and x_stride % 8 == 0`
* [L76](kernels/di/asc/gather.py#L76) If `D % 4 == 0 and x_stride % 4 == 0`
* [L79](kernels/di/asc/gather.py#L79) If `D % 2 == 0 and x_stride % 2 == 0`
* [L102](kernels/di/asc/gather.py#L102) If `r0 + b < m`
* [L104](kernels/di/asc/gather.py#L104) If `idx >= 0 and idx < n`

## D18

[`gather_engram_tokens_zos_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/gather_engram_tokens_zos.py#L29) · 一个请求含采样 token 与三步预测，保留三元组。

新旧请求、跨历史窗口、图像哨兵

|实参|base|small|branch|
|---|---|---|---|
|max_seqlen_q|`4`|`4`|`—`|
|max_ngram_size|`3`|`3`|`—`|
|engram_compressed_pad_token|`0`|`0`|`—`|
|image_sentinel|`-1`|`-1`|`—`|

* [base](evidence/a5/D18.json) · [生成代码](evidence/a5/D18.asc) · out_ngram_token_ids
* [small](evidence/small/D18.json) · [生成代码](evidence/small/D18.asc) · 与 base 的 ASC 相同 · out_ngram_token_ids

静态条件共 11 项。

* [L101](kernels/di/asc/gather_engram_tokens_zos.py#L101) If `i < blk_len and k < win_len`
* [L103](kernels/di/asc/gather_engram_tokens_zos.py#L103) if_then_else `pidx >= 0`
* [L110](kernels/di/asc/gather_engram_tokens_zos.py#L110) If `i < blk_len and cc < max_seqlen_q`
* [L111](kernels/di/asc/gather_engram_tokens_zos.py#L111) If `remap_ub[i] >= 0`
* [L112](kernels/di/asc/gather_engram_tokens_zos.py#L112) If `cc == 0`
* [L125](kernels/di/asc/gather_engram_tokens_zos.py#L125) If `i < blk_len and jj < sq_ub[i]`
* [L127](kernels/di/asc/gather_engram_tokens_zos.py#L127) if_then_else `seq_idx == 0`
* [L130](kernels/di/asc/gather_engram_tokens_zos.py#L130) if_then_else `blk_start == 0`
* [L136](kernels/di/asc/gather_engram_tokens_zos.py#L136) If `hit == 1`
* [L139](kernels/di/asc/gather_engram_tokens_zos.py#L139) IfExp `jj >= r`
* [L140](kernels/di/asc/gather_engram_tokens_zos.py#L140) If `token == image_sentinel`

## D19

[`gather_input_ids_zos_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/gather_input_ids_zos.py#L15) · 一个请求四步，覆盖首 token 与预测 token。

remap 命中与 fresh_tokens

|实参|base|small|branch|
|---|---|---|---|
|max_seqlen_q|`4`|`4`|`4`|

* [base](evidence/a5/D19.json) · [生成代码](evidence/a5/D19.asc) · out_input_ids
* [small](evidence/small/D19.json) · [生成代码](evidence/small/D19.asc) · 与 base 的 ASC 相同 · out_input_ids
* [branch](evidence/branch/D19.json) · [生成代码](evidence/branch/D19.asc) · 与 small 的 ASC 相同 · out_input_ids

静态条件共 8 项。

* [L55](kernels/di/asc/gather_input_ids_zos.py#L55) if_then_else `blk_start == 0`
* [L61](kernels/di/asc/gather_input_ids_zos.py#L61) If `i < blk_len and jj < sq_ub[i]`
* [L64](kernels/di/asc/gather_input_ids_zos.py#L64) if_then_else `seq_idx == 0`
* [L67](kernels/di/asc/gather_input_ids_zos.py#L67) if_then_else `blk_start == 0`
* [L70](kernels/di/asc/gather_input_ids_zos.py#L70) If `pidx >= 0`
* [L71](kernels/di/asc/gather_input_ids_zos.py#L71) If `jj == 0`
* [L79](kernels/di/asc/gather_input_ids_zos.py#L79) if_then_else `blk_start == 0`
* [L81](kernels/di/asc/gather_input_ids_zos.py#L81) if_then_else `last_i == 0`

## D20

[`load_kv_index_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/get_kv_index.py#L7) · 一行，一个物理块，8 个有效位置。

块表开关、直接索引、无表非零块长和非二次幂取模

|实参|base|small|branch|
|---|---|---|---|
|index_length|`128`|`128`|`128`|
|block_size|`16`|`16`|`0`|
|has_block_tables|`True`|`True`|`False`|

* [base](evidence/a5/D20.json) · [生成代码](evidence/a5/D20.asc) · kv_index
* [small](evidence/small/D20.json) · [生成代码](evidence/small/D20.asc) · 与 base 的 ASC 相同 · kv_index
* [branch](evidence/branch/D20.json) · [生成代码](evidence/branch/D20.asc) · 与 small 的 ASC 不同 · kv_index

静态条件共 13 项。

* [L14](kernels/di/asc/get_kv_index.py#L14) IfExp `has_block_tables`
* [L17](kernels/di/asc/get_kv_index.py#L17) IfExp `index_length <= 8192`
* [L18](kernels/di/asc/get_kv_index.py#L18) IfExp `has_block_tables`
* [L21](kernels/di/asc/get_kv_index.py#L21) Assert `not has_block_tables or is_pow2`
* [L22](kernels/di/asc/get_kv_index.py#L22) If `block_size > 0 and is_pow2`
* [L24](kernels/di/asc/get_kv_index.py#L24) IfExp `block_size > 0`
* [L37](kernels/di/asc/get_kv_index.py#L37) If `has_block_tables`
* [L47](kernels/di/asc/get_kv_index.py#L47) If `has_block_tables`
* [L57](kernels/di/asc/get_kv_index.py#L57) If `has_block_tables`
* [L75](kernels/di/asc/get_kv_index.py#L75) If `inc_r > 0`
* [L80](kernels/di/asc/get_kv_index.py#L80) If `block_size == 0`
* [L89](kernels/di/asc/get_kv_index.py#L89) If `is_pow2`
* [L101](kernels/di/asc/get_kv_index.py#L101) If `inc_r > 0`

## D21

[`get_fused_dflash_get_input_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/get_kv_index.py#L115) · 一个有效请求，四个连续位置。

有效掩码、强制随机、ftp<0 padding

|实参|base|small|branch|
|---|---|---|---|
|swa_block_size|`64`|`64`|`64`|
|padded_kv_len|`128`|`128`|`128`|
|has_valid_token_mask|`False`|`False`|`True`|
|has_gate_force_random|`False`|`False`|`True`|

* [base](evidence/a5/D21.json) · [生成代码](evidence/a5/D21.asc) · input_ids_out, positions_out
* [small](evidence/small/D21.json) · [生成代码](evidence/small/D21.asc) · 与 base 的 ASC 相同 · input_ids_out, positions_out
* [branch](evidence/branch/D21.json) · [生成代码](evidence/branch/D21.asc) · 与 small 的 ASC 不同 · valid_token_mask_out, gate_force_random_out, input_ids_out, positions_out

静态条件共 12 项。

* [L183](kernels/di/asc/get_kv_index.py#L183) If `i < blk_len`
* [L205](kernels/di/asc/get_kv_index.py#L205) If `has_valid_token_mask`
* [L207](kernels/di/asc/get_kv_index.py#L207) If `has_gate_force_random`
* [L210](kernels/di/asc/get_kv_index.py#L210) if_then_else `is_valid`
* [L214](kernels/di/asc/get_kv_index.py#L214) If `tid < dflash_block_size`
* [L219](kernels/di/asc/get_kv_index.py#L219) if_then_else `is_valid`
* [L220](kernels/di/asc/get_kv_index.py#L220) if_then_else `is_valid`
* [L221](kernels/di/asc/get_kv_index.py#L221) If `has_valid_token_mask`
* [L223](kernels/di/asc/get_kv_index.py#L223) If `has_gate_force_random`
* [L225](kernels/di/asc/get_kv_index.py#L225) If `tid == 0`
* [L260](kernels/di/asc/get_kv_index.py#L260) If `has_valid_token_mask`
* [L262](kernels/di/asc/get_kv_index.py#L262) If `has_gate_force_random`

## D22

[`replace_input_embeds_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/image_embed_ops.py#L17) · 一个图像 token，一个 pad ID，offset 从 1 开始。

纯图像、pad 替换、文本保持、混合批次

|实参|base|small|branch|
|---|---|---|---|
|hidden|`1024`|`128`|`128`|

* [base](evidence/a5/D22.json) · [生成代码](evidence/a5/D22.asc) · input_embeds
* [small](evidence/small/D22.json) · [生成代码](evidence/small/D22.asc) · 与 base 的 ASC 不同 · input_embeds
* [branch](evidence/branch/D22.json) · [生成代码](evidence/branch/D22.asc) · 与 small 的 ASC 相同 · input_embeds

静态条件共 13 项。

* [L47](kernels/di/asc/image_embed_ops.py#L47) Assert `hidden % SIMD_LANES == 0`
* [L51](kernels/di/asc/image_embed_ops.py#L51) Assert `num_stages >= 2`
* [L94](kernels/di/asc/image_embed_ops.py#L94) If `b < rem`
* [L96](kernels/di/asc/image_embed_ops.py#L96) If `sid != image_token_id or T.int32(off_ub[b]) != off0 + b`
* [L99](kernels/di/asc/image_embed_ops.py#L99) If `is_pure_image == 1`
* [L107](kernels/di/asc/image_embed_ops.py#L107) If `b < rem`
* [L109](kernels/di/asc/image_embed_ops.py#L109) If `sid == image_token_id`
* [L112](kernels/di/asc/image_embed_ops.py#L112) If `sid == T.int32(pad_ids_ub[i])`
* [L115](kernels/di/asc/image_embed_ops.py#L115) If `any_special == 1`
* [L117](kernels/di/asc/image_embed_ops.py#L117) If `b < rem`
* [L122](kernels/di/asc/image_embed_ops.py#L122) If `input_id == image_token_id`
* [L126](kernels/di/asc/image_embed_ops.py#L126) If `input_id == T.int32(pad_ids_ub[i])`
* [L133](kernels/di/asc/image_embed_ops.py#L133) If `picked == -1`

## D23

[`rgb_pad_to_patches_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/image_embed_ops.py#L148) · 一个 14×14 RGB patch。

边缘补色、非方图、mean/std

|实参|base|small|branch|
|---|---|---|---|
|patch_size|`14`|`14`|`—`|

* [base](evidence/a5/D23.json) · [生成代码](evidence/a5/D23.asc) · output
* [small](evidence/small/D23.json) · [生成代码](evidence/small/D23.asc) · 与 base 的 ASC 相同 · output

静态条件共 4 项。

* [L205](kernels/di/asc/image_embed_ops.py#L205) If `gap_w % 2 == 1 and gap_w // 2 % 2 == 1`
* [L208](kernels/di/asc/image_embed_ops.py#L208) If `gap_h % 2 == 1 and gap_h // 2 % 2 == 1`
* [L219](kernels/di/asc/image_embed_ops.py#L219) If `idx < pixel_cnt`
* [L231](kernels/di/asc/image_embed_ops.py#L231) If `sr >= 0 and sr < real_h and (sc >= 0) and (sc < real_w)`

## D24

[`batch_downsample_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/image_embed_ops.py#L252) · 一个输出需要 2×2 输入，保留降采样。

do_downsample、不同 dtype、多个图片偏移

|实参|base|small|branch|
|---|---|---|---|
|downsample_ratio|`2`|`2`|`—`|
|dim|`128`|`128`|`—`|
|do_downsample|`True`|`True`|`—`|
|dtype|`torch.bfloat16`|`torch.bfloat16`|`—`|

* [base](evidence/a5/D24.json) · [生成代码](evidence/a5/D24.asc) · images_embeds_sum
* [small](evidence/small/D24.json) · [生成代码](evidence/small/D24.asc) · 与 base 的 ASC 相同 · images_embeds_sum

静态条件共 13 项。

* [L281](kernels/di/asc/image_embed_ops.py#L281) Assert `dtype in (torch.float32, torch.bfloat16)`
* [L282](kernels/di/asc/image_embed_ops.py#L282) Assert `dim % (VL_B16 if dtype == torch.bfloat16 else VL) == 0`
* [L282](kernels/di/asc/image_embed_ops.py#L282) IfExp `dtype == torch.bfloat16`
* [L285](kernels/di/asc/image_embed_ops.py#L285) IfExp `dtype == torch.bfloat16`
* [L289](kernels/di/asc/image_embed_ops.py#L289) IfExp `do_downsample`
* [L308](kernels/di/asc/image_embed_ops.py#L308) If `do_downsample`
* [L328](kernels/di/asc/image_embed_ops.py#L328) If `vh < D or vw < D`
* [L333](kernels/di/asc/image_embed_ops.py#L333) If `i < vh`
* [L337](kernels/di/asc/image_embed_ops.py#L337) If `do_downsample`
* [L349](kernels/di/asc/image_embed_ops.py#L349) If `dtype == torch.bfloat16`
* [L355](kernels/di/asc/image_embed_ops.py#L355) If `dtype == torch.bfloat16`
* [L375](kernels/di/asc/image_embed_ops.py#L375) IfExp `dtype == torch.bfloat16`
* [L380](kernels/di/asc/image_embed_ops.py#L380) If `dtype == torch.bfloat16`

## D25

[`prepare_image_attn_pos_id_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/image_embed_ops.py#L410) · 一张图一个位置。

二维坐标跨行、图片边界

|实参|base|small|branch|
|---|---|---|---|

* [base](evidence/a5/D25.json) · [生成代码](evidence/a5/D25.asc) · images_global_attn_pos_id
* [small](evidence/small/D25.json) · [生成代码](evidence/small/D25.asc) · 与 base 的 ASC 相同 · images_global_attn_pos_id

静态条件共 1 项。

* [L440](kernels/di/asc/image_embed_ops.py#L440) If `t < chunk_len`

## D26

[`kv_index_cat_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/kv_index_cat.py#L9) · 一行，两段 64 列输出共享 stride=128。

-1 保持、合法索引加偏移、跨块

|实参|base|small|branch|
|---|---|---|---|
|dtype|`torch.int32`|`torch.int32`|`—`|
|window_size|`64`|`64`|`—`|
|topk_tokens|`64`|`64`|`—`|
|out_stride|`128`|`128`|`—`|

* [base](evidence/a5/D26.json) · [生成代码](evidence/a5/D26.asc) · kv_index_out, kv_ca_index_out
* [small](evidence/small/D26.json) · [生成代码](evidence/small/D26.asc) · 与 base 的 ASC 相同 · kv_index_out, kv_ca_index_out

静态条件共 0 项。


## D27

[`load_paged_kv_cache_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/load_paged_kv_cache.py#L17) · 一个 segment 仅载入一行，保留 V41 页格式。

空页 -1、页内偏移、FP4/FP8、索引批次 1/4

|实参|base|small|branch|
|---|---|---|---|
|fp4_value_block_stride|`0`|`0`|`—`|
|fp4_value_stride|`0`|`0`|`—`|
|fp4_scale_stride|`0`|`0`|`—`|
|index_batch_size|`1`|`1`|`—`|
|layout|`KVCacheFormat(quantized_dtype='e4m3', quantized_elements=512, elements_per_sf=32, do_cast=True, sf_format='ue8m0', note='V41, main/swa kv.', token_interleaved=True)`|`KVCacheFormat(quantized_dtype='e4m3', quantized_elements=512, elements_per_sf=32, do_cast=True, sf_format='ue8m0', note='V41, main/swa kv.', token_interleaved=True)`|`—`|
|block_size|`64`|`64`|`—`|

* [base](evidence/a5/D27.json) · [生成代码](evidence/a5/D27.asc) · kv
* [small](evidence/small/D27.json) · [生成代码](evidence/small/D27.asc) · 与 base 的 ASC 相同 · kv

静态条件共 62 项。

* [L26](kernels/di/asc/load_paged_kv_cache.py#L26) Assert `block_size > 0`
* [L28](kernels/di/asc/load_paged_kv_cache.py#L28) If `is_fp4_cast`
* [L29](kernels/di/asc/load_paged_kv_cache.py#L29) Assert `fp4_value_block_stride > 0 and fp4_value_stride > 0 and (fp4_scale_stride > 0)`
* [L30](kernels/di/asc/load_paged_kv_cache.py#L30) Assert `fp4_value_block_stride % 2 == 0 and fp4_value_stride % 2 == 0`
* [L31](kernels/di/asc/load_paged_kv_cache.py#L31) Assert `layout.sf_format == 'e4m3' and layout.elements_per_sf == 16`
* [L33](kernels/di/asc/load_paged_kv_cache.py#L33) Assert `fp4_value_block_stride == 0 and fp4_value_stride == 0 and (fp4_scale_stride == 0)`
* [L34](kernels/di/asc/load_paged_kv_cache.py#L34) Assert `not layout.do_cast or layout.token_interleaved`
* [L36](kernels/di/asc/load_paged_kv_cache.py#L36) Assert `index_batch_size in (1, 4)`
* [L37](kernels/di/asc/load_paged_kv_cache.py#L37) Assert `index_batch_size == 1 or (is_index and block_size in (32, 64))`
* [L44](kernels/di/asc/load_paged_kv_cache.py#L44) IfExp `layout.do_cast`
* [L45](kernels/di/asc/load_paged_kv_cache.py#L45) IfExp `is_fp4_cast`
* [L53](kernels/di/asc/load_paged_kv_cache.py#L53) IfExp `is_fp4_cast`
* [L54](kernels/di/asc/load_paged_kv_cache.py#L54) IfExp `is_fp4_cast`
* [L56](kernels/di/asc/load_paged_kv_cache.py#L56) IfExp `is_fp4_cast`
* [L58](kernels/di/asc/load_paged_kv_cache.py#L58) IfExp `layout.quantized_dtype == 'e2m1'`
* [L59](kernels/di/asc/load_paged_kv_cache.py#L59) IfExp `is_index`
* [L60](kernels/di/asc/load_paged_kv_cache.py#L60) IfExp `is_index`
* [L61](kernels/di/asc/load_paged_kv_cache.py#L61) IfExp `is_index`
* [L62](kernels/di/asc/load_paged_kv_cache.py#L62) IfExp `is_index`
* [L63](kernels/di/asc/load_paged_kv_cache.py#L63) IfExp `is_index`
* [L64](kernels/di/asc/load_paged_kv_cache.py#L64) IfExp `is_fp4_cast`
* [L64](kernels/di/asc/load_paged_kv_cache.py#L64) IfExp `is_index`
* [L73](kernels/di/asc/load_paged_kv_cache.py#L73) If `is_index`
* [L81](kernels/di/asc/load_paged_kv_cache.py#L81) Assert `BR_cap > 0`
* [L84](kernels/di/asc/load_paged_kv_cache.py#L84) IfExp `BR <= 32`
* [L88](kernels/di/asc/load_paged_kv_cache.py#L88) If `is_fp4_cast`
* [L89](kernels/di/asc/load_paged_kv_cache.py#L89) Assert `quantized_dim % 128 == 0`
* [L90](kernels/di/asc/load_paged_kv_cache.py#L90) If `layout.do_cast`
* [L91](kernels/di/asc/load_paged_kv_cache.py#L91) If `not is_fp4_cast`
* [L92](kernels/di/asc/load_paged_kv_cache.py#L92) Assert `layout.sf_format == 'ue8m0' and group_size == 32`
* [L93](kernels/di/asc/load_paged_kv_cache.py#L93) Assert `num_group_tiles % ILP == 0`
* [L94](kernels/di/asc/load_paged_kv_cache.py#L94) Assert `num_groups % groups_per_vector == 0`
* [L95](kernels/di/asc/load_paged_kv_cache.py#L95) Assert `quantized_dim % vector_elements == 0`
* [L96](kernels/di/asc/load_paged_kv_cache.py#L96) Assert `quantized_dim == layout.num_elements`
* [L109](kernels/di/asc/load_paged_kv_cache.py#L109) assume `-1 <= src_block_id < num_blocks`
* [L110](kernels/di/asc/load_paged_kv_cache.py#L110) assume `0 <= src_begin <= src_end`
* [L111](kernels/di/asc/load_paged_kv_cache.py#L111) assume `src_end <= block_size`
* [L112](kernels/di/asc/load_paged_kv_cache.py#L112) assume `dst_offset >= 0`
* [L113](kernels/di/asc/load_paged_kv_cache.py#L113) assume `dst_offset + src_end - src_begin <= total_k`
* [L124](kernels/di/asc/load_paged_kv_cache.py#L124) If `is_index`
* [L125](kernels/di/asc/load_paged_kv_cache.py#L125) assume `value_block_stride % 32 == 0`
* [L126](kernels/di/asc/load_paged_kv_cache.py#L126) assume `value_token_stride % 32 == 0`
* [L127](kernels/di/asc/load_paged_kv_cache.py#L127) assume `sf_block_stride % 8 == 0`
* [L157](kernels/di/asc/load_paged_kv_cache.py#L157) If `index_batch_size > 1`
* [L159](kernels/di/asc/load_paged_kv_cache.py#L159) If `load_segments[segment_base + part, 1] != 0 or load_segments[segment_base + part, 2] != block_size or load_segments[segment_base + part, 3] != base_dst + part * block_size`
* [L165](kernels/di/asc/load_paged_kv_cache.py#L165) if_then_else `merge`
* [L168](kernels/di/asc/load_paged_kv_cache.py#L168) if_then_else `merge`
* [L169](kernels/di/asc/load_paged_kv_cache.py#L169) if_then_else `merge`
* [L172](kernels/di/asc/load_paged_kv_cache.py#L172) If `rows > 0`
* [L173](kernels/di/asc/load_paged_kv_cache.py#L173) If `block != -1`
* [L182](kernels/di/asc/load_paged_kv_cache.py#L182) If `row < rows`
* [L185](kernels/di/asc/load_paged_kv_cache.py#L185) If `row < rows`
* [L187](kernels/di/asc/load_paged_kv_cache.py#L187) If `output_rows > 0`
* [L192](kernels/di/asc/load_paged_kv_cache.py#L192) assume `value_block_stride % 32 == 0`
* [L193](kernels/di/asc/load_paged_kv_cache.py#L193) assume `value_token_stride % value_token_alignment == 0`
* [L194](kernels/di/asc/load_paged_kv_cache.py#L194) assume `sf_block_stride % 32 == 0`
* [L221](kernels/di/asc/load_paged_kv_cache.py#L221) If `valid_rows > 0`
* [L222](kernels/di/asc/load_paged_kv_cache.py#L222) If `src_block_id != -1`
* [L230](kernels/di/asc/load_paged_kv_cache.py#L230) If `is_fp4_cast`
* [L242](kernels/di/asc/load_paged_kv_cache.py#L242) If `row < valid_rows`
* [L268](kernels/di/asc/load_paged_kv_cache.py#L268) If `row < valid_rows`
* [L302](kernels/di/asc/load_paged_kv_cache.py#L302) If `row < valid_rows`

## D28

[`prepare_cp_mirror_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_cp_mirror.py#L15) · 一个请求 4 个 token，保留双 rank 镜像和比例 2。

布局比 1/2、压缩比例列表、其他 rank、非整除

|实参|base|small|branch|
|---|---|---|---|
|layout_compress_ratio|`2`|`2`|`—`|
|cp_size|`2`|`2`|`—`|
|compress_ratios|`(1, 2)`|`(1, 2)`|`—`|

* [base](evidence/a5/D28.json) · [生成代码](evidence/a5/D28.asc) · mirror_cp_reverse_index, mirror_cp_index
* [small](evidence/small/D28.json) · [生成代码](evidence/small/D28.asc) · 与 base 的 ASC 相同 · mirror_cp_reverse_index, mirror_cp_index

静态条件共 42 项。

* [L42](kernels/di/asc/prepare_cp_mirror.py#L42) Assert `len(compress_ratios) > 0`
* [L43](kernels/di/asc/prepare_cp_mirror.py#L43) Assert `all((r >= 1 and r & r - 1 == 0 for r in compress_ratios))`
* [L44](kernels/di/asc/prepare_cp_mirror.py#L44) Assert `all((a < b for a, b in zip(compress_ratios, compress_ratios[1:], strict=False)))`
* [L50](kernels/di/asc/prepare_cp_mirror.py#L50) Assert `0 < ratio_mask < 1 << 31`
* [L52](kernels/di/asc/prepare_cp_mirror.py#L52) Assert `layout_compress_ratio in (1, 2)`
* [L62](kernels/di/asc/prepare_cp_mirror.py#L62) Assert `num_rows <= num_cores`
* [L64](kernels/di/asc/prepare_cp_mirror.py#L64) Assert `cp_size >= 1`
* [L76](kernels/di/asc/prepare_cp_mirror.py#L76) Assert `TILE % 8 == 0`
* [L89](kernels/di/asc/prepare_cp_mirror.py#L89) Assert `STATIC_UB_BYTES < MAX_UB_BYTES`
* [L139](kernels/di/asc/prepare_cp_mirror.py#L139) If `T.int32(ratio_mask) >> log_ratio & 1 != 0`
* [L146](kernels/di/asc/prepare_cp_mirror.py#L146) If `bx == row`
* [L153](kernels/di/asc/prepare_cp_mirror.py#L153) If `is_q_row`
* [L155](kernels/di/asc/prepare_cp_mirror.py#L155) If `layout_compress_ratio > 1`
* [L163](kernels/di/asc/prepare_cp_mirror.py#L163) If `j < this_len`
* [L165](kernels/di/asc/prepare_cp_mirror.py#L165) If `is_q_row`
* [L166](kernels/di/asc/prepare_cp_mirror.py#L166) If `layout_compress_ratio > 1`
* [L168](kernels/di/asc/prepare_cp_mirror.py#L168) if_then_else `s > 0`
* [L183](kernels/di/asc/prepare_cp_mirror.py#L183) If `cbase + j < batch_size`
* [L200](kernels/di/asc/prepare_cp_mirror.py#L200) assume `batch_size < 1 << LOG_GM`
* [L206](kernels/di/asc/prepare_cp_mirror.py#L206) If `layout_compress_ratio > 1`
* [L215](kernels/di/asc/prepare_cp_mirror.py#L215) If `pos < a_len`
* [L220](kernels/di/asc/prepare_cp_mirror.py#L220) If `nxt < batch_size and cu_seqlens_q[nxt] <= token`
* [L231](kernels/di/asc/prepare_cp_mirror.py#L231) if_then_else `half == 0`
* [L242](kernels/di/asc/prepare_cp_mirror.py#L242) If `pos < b_len`
* [L247](kernels/di/asc/prepare_cp_mirror.py#L247) If `nxt < batch_size and pre0_ub[nxt] <= out`
* [L262](kernels/di/asc/prepare_cp_mirror.py#L262) if_then_else `valid`
* [L263](kernels/di/asc/prepare_cp_mirror.py#L263) if_then_else `valid`
* [L285](kernels/di/asc/prepare_cp_mirror.py#L285) If `nxt0 <= batch_size and T.int32(cu_seqlens_q[nxt0]) <= a0`
* [L288](kernels/di/asc/prepare_cp_mirror.py#L288) If `nxt1 <= batch_size and T.int32(cu_seqlens_q[nxt1]) < a0 + a_len`
* [L302](kernels/di/asc/prepare_cp_mirror.py#L302) If `a_pow < nseq`
* [L310](kernels/di/asc/prepare_cp_mirror.py#L310) If `pos < a_len`
* [L317](kernels/di/asc/prepare_cp_mirror.py#L317) If `nxt < nseq and T.int32(cu_q_w[nxt]) <= q_pos`
* [L324](kernels/di/asc/prepare_cp_mirror.py#L324) if_then_else `chunk_rank < cp_size`
* [L326](kernels/di/asc/prepare_cp_mirror.py#L326) if_then_else `chunk_rank < cp_size`
* [L343](kernels/di/asc/prepare_cp_mirror.py#L343) If `nxt0 < batch_size and pre0_ub[nxt0] <= b0`
* [L346](kernels/di/asc/prepare_cp_mirror.py#L346) If `nxt1 < batch_size and pre0_ub[nxt1] < b0 + b_len`
* [L362](kernels/di/asc/prepare_cp_mirror.py#L362) If `b_pow < en`
* [L370](kernels/di/asc/prepare_cp_mirror.py#L370) If `pos < b_len`
* [L377](kernels/di/asc/prepare_cp_mirror.py#L377) If `nxt < en and T.int32(cu_e_w[nxt]) <= out_pos`
* [L385](kernels/di/asc/prepare_cp_mirror.py#L385) if_then_else `is_half1`
* [L386](kernels/di/asc/prepare_cp_mirror.py#L386) if_then_else `is_half1`
* [L388](kernels/di/asc/prepare_cp_mirror.py#L388) If `local_idx < sq`

## D29

[`yoco_cp_boundary_fused_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_cp_mirror.py#L418) · 单请求两个压缩位置，保留双 rank 和 padding。

布局比 1/2、其他 rank、跨序列边界

|实参|base|small|branch|
|---|---|---|---|
|cp_size|`2`|`2`|`—`|
|layout_compress_ratio|`2`|`2`|`—`|

* [base](evidence/a5/D29.json) · [生成代码](evidence/a5/D29.asc) · yoco_gathered_reverse_index
* [small](evidence/small/D29.json) · [生成代码](evidence/small/D29.asc) · 与 base 的 ASC 相同 · yoco_gathered_reverse_index

静态条件共 26 项。

* [L428](kernels/di/asc/prepare_cp_mirror.py#L428) Assert `cp_size >= 1`
* [L430](kernels/di/asc/prepare_cp_mirror.py#L430) Assert `layout_compress_ratio in (1, 2)`
* [L437](kernels/di/asc/prepare_cp_mirror.py#L437) Assert `num_rows <= num_cores`
* [L452](kernels/di/asc/prepare_cp_mirror.py#L452) Assert `STATIC_UB_BYTES < MAX_UB_BYTES`
* [L483](kernels/di/asc/prepare_cp_mirror.py#L483) If `bx == row`
* [L495](kernels/di/asc/prepare_cp_mirror.py#L495) If `j < this_len`
* [L500](kernels/di/asc/prepare_cp_mirror.py#L500) if_then_else `sq > 0`
* [L504](kernels/di/asc/prepare_cp_mirror.py#L504) If `row == cp_size`
* [L508](kernels/di/asc/prepare_cp_mirror.py#L508) If `layout_compress_ratio > 1`
* [L515](kernels/di/asc/prepare_cp_mirror.py#L515) If `layout_compress_ratio > 1`
* [L529](kernels/di/asc/prepare_cp_mirror.py#L529) If `cbase + j < batch_size`
* [L542](kernels/di/asc/prepare_cp_mirror.py#L542) assume `batch_size <= MAX_BATCH_SIZE`
* [L543](kernels/di/asc/prepare_cp_mirror.py#L543) assume `batch_size < 1 << LOG_GM`
* [L560](kernels/di/asc/prepare_cp_mirror.py#L560) If `pos < a_len`
* [L566](kernels/di/asc/prepare_cp_mirror.py#L566) If `nxt < batch_size and T.int32(cu_c_ub[nxt]) <= g`
* [L572](kernels/di/asc/prepare_cp_mirror.py#L572) if_then_else `sq > 0`
* [L574](kernels/di/asc/prepare_cp_mirror.py#L574) If `layout_compress_ratio > 1`
* [L580](kernels/di/asc/prepare_cp_mirror.py#L580) If `layout_compress_ratio > 1`
* [L584](kernels/di/asc/prepare_cp_mirror.py#L584) If `layout_compress_ratio > 1`
* [L604](kernels/di/asc/prepare_cp_mirror.py#L604) If `pos < b_len`
* [L606](kernels/di/asc/prepare_cp_mirror.py#L606) If `out_pos >= rank_total`
* [L613](kernels/di/asc/prepare_cp_mirror.py#L613) If `nxt < batch_size and T.int32(rank_pre_ub[nxt]) <= out_pos`
* [L621](kernels/di/asc/prepare_cp_mirror.py#L621) if_then_else `sq > 0`
* [L625](kernels/di/asc/prepare_cp_mirror.py#L625) If `layout_compress_ratio > 1`
* [L632](kernels/di/asc/prepare_cp_mirror.py#L632) if_then_else `off < kept0`
* [L634](kernels/di/asc/prepare_cp_mirror.py#L634) If `layout_compress_ratio > 1`

## D30

[`prepare_cp_prefill_metadata_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_cp_prefill_metadata.py#L15) · 单序列单位置。

滑窗起点、跨块、非零历史

|实参|base|small|branch|
|---|---|---|---|
|window_size|`128`|`128`|`—`|
|swa_block_size|`64`|`64`|`—`|

* [base](evidence/a5/D30.json) · [生成代码](evidence/a5/D30.asc) · positions
* [small](evidence/small/D30.json) · [生成代码](evidence/small/D30.asc) · 与 base 的 ASC 相同 · positions

静态条件共 4 项。

* [L41](kernels/di/asc/prepare_cp_prefill_metadata.py#L41) If `i < length`
* [L44](kernels/di/asc/prepare_cp_prefill_metadata.py#L44) While `seq < hi`
* [L46](kernels/di/asc/prepare_cp_prefill_metadata.py#L46) If `cu_q[mid] <= t`
* [L55](kernels/di/asc/prepare_cp_prefill_metadata.py#L55) if_then_else `q_len - j <= swa_block_size`

## D31

[`prepare_cp_compressed_metadata_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_cp_prefill_metadata.py#L80) · 两个 token 产生一个压缩位置。

跨页、非零历史、压缩比例

|实参|base|small|branch|
|---|---|---|---|
|block_size|`64`|`64`|`—`|
|ratio|`2`|`2`|`—`|

* [base](evidence/a5/D31.json) · [生成代码](evidence/a5/D31.asc) · positions
* [small](evidence/small/D31.json) · [生成代码](evidence/small/D31.asc) · 与 base 的 ASC 相同 · positions

静态条件共 5 项。

* [L107](kernels/di/asc/prepare_cp_prefill_metadata.py#L107) If `i < length`
* [L110](kernels/di/asc/prepare_cp_prefill_metadata.py#L110) While `seq < hi`
* [L112](kernels/di/asc/prepare_cp_prefill_metadata.py#L112) If `cu_cq[mid] <= t`
* [L120](kernels/di/asc/prepare_cp_prefill_metadata.py#L120) If `c_start == c_end`
* [L127](kernels/di/asc/prepare_cp_prefill_metadata.py#L127) If `block < seq_info[seq, 1]`

## D32

[`prepare_prefill_ngram_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_prefill_ngram.py#L15) · 单查询，三元组必须带两个历史 token。

图像哨兵、负查询、跨请求

|实参|base|small|branch|
|---|---|---|---|
|ngram_size|`3`|`3`|`3`|
|pad_token|`0`|`0`|`0`|
|image_sentinel|`-1`|`-1`|`-1`|

* [base](evidence/a5/D32.json) · [生成代码](evidence/a5/D32.asc) · output
* [small](evidence/small/D32.json) · [生成代码](evidence/small/D32.asc) · 与 base 的 ASC 相同 · output
* [branch](evidence/branch/D32.json) · [生成代码](evidence/branch/D32.asc) · 与 small 的 ASC 相同 · output

静态条件共 5 项。

* [L39](kernels/di/asc/prepare_prefill_ngram.py#L39) If `i < length`
* [L41](kernels/di/asc/prepare_prefill_ngram.py#L41) If `q >= 0 and q < cu_q[nseq]`
* [L44](kernels/di/asc/prepare_prefill_ngram.py#L44) While `seq < hi`
* [L46](kernels/di/asc/prepare_prefill_ngram.py#L46) If `cu_q[mid] <= q`
* [L56](kernels/di/asc/prepare_prefill_ngram.py#L56) if_then_else `hit_image`

## D33

[`copy_block_tables_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_v4_decode_metadata.py#L15) · 单请求一行，8 个 int32 块号。

仅搬运，变长复制、尾部 padding

|实参|base|small|branch|
|---|---|---|---|
|max_seqlen_q|`4`|`4`|`—`|
|max_num_blocks|`8`|`8`|`—`|

* [base](evidence/a5/D33.json) · [生成代码](evidence/a5/D33.asc) · block_tables_out
* [small](evidence/small/D33.json) · [生成代码](evidence/small/D33.asc) · 与 base 的 ASC 相同 · block_tables_out

静态条件共 1 项。

* [L58](kernels/di/asc/prepare_v4_decode_metadata.py#L58) If `i < blk_len`

## D34

[`prepare_v4_decode_metadata_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_v4_decode_metadata.py#L78) · 单请求单步，保留 dense 比例 2 和块表。

负载均衡、占位、dense/sparse 组合、位置满足压缩边界

|实参|base|small|branch|
|---|---|---|---|
|max_seqlen_q|`4`|`4`|`4`|
|max_num_blocks|`8`|`8`|`8`|
|window_size|`128`|`128`|`128`|
|swa_block_size|`64`|`64`|`64`|
|block_size|`64`|`64`|`64`|
|force_load_balance|`False`|`False`|`True`|
|ca_ratios|`(2,)`|`(2,)`|`(2,)`|
|dense_ratios|`(2,)`|`(2,)`|`(2,)`|
|sparse_ratios|`()`|`()`|`()`|

* [base](evidence/a5/D34.json) · [生成代码](evidence/a5/D34.asc) · gate_force_random, positions
* [small](evidence/small/D34.json) · [生成代码](evidence/small/D34.asc) · 与 base 的 ASC 相同 · gate_force_random, positions
* [branch](evidence/branch/D34.json) · [生成代码](evidence/branch/D34.asc) · 与 small 的 ASC 不同 · gate_force_random, positions

静态条件共 7 项。

* [L138](kernels/di/asc/prepare_v4_decode_metadata.py#L138) If `(pos + 1) % ratio == 0`
* [L207](kernels/di/asc/prepare_v4_decode_metadata.py#L207) if_then_else `seq_i == 0`
* [L210](kernels/di/asc/prepare_v4_decode_metadata.py#L210) If `i < blk_len`
* [L224](kernels/di/asc/prepare_v4_decode_metadata.py#L224) If `jj < sq`
* [L229](kernels/di/asc/prepare_v4_decode_metadata.py#L229) if_then_else `is_pad`
* [L230](kernels/di/asc/prepare_v4_decode_metadata.py#L230) IfExp `force_load_balance`
* [L248](kernels/di/asc/prepare_v4_decode_metadata.py#L248) if_then_else `is_pad`

## D35

[`prepare_verification_input_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_verification_input.py#L17) · 单请求单 token。

推测输入与 golden 开关、padding 请求、验证行

|实参|base|small|branch|
|---|---|---|---|
|has_speculative|`True`|`True`|`False`|
|has_golden|`False`|`False`|`True`|

* [base](evidence/a5/D35.json) · [生成代码](evidence/a5/D35.asc) · dst_golden_output, dst_first_token_positions, dst_seqlens_q
* [small](evidence/small/D35.json) · [生成代码](evidence/small/D35.asc) · 与 base 的 ASC 相同 · dst_golden_output, dst_first_token_positions, dst_seqlens_q
* [branch](evidence/branch/D35.json) · [生成代码](evidence/branch/D35.asc) · 与 small 的 ASC 不同 · dst_golden_output, dst_first_token_positions, dst_seqlens_q

静态条件共 13 项。

* [L20](kernels/di/asc/prepare_verification_input.py#L20) IfExp `has_speculative`
* [L63](kernels/di/asc/prepare_verification_input.py#L63) If `block < request_blocks`
* [L66](kernels/di/asc/prepare_verification_input.py#L66) If `req < num_max_reqs`
* [L67](kernels/di/asc/prepare_verification_input.py#L67) If `req < src_req_cnt`
* [L70](kernels/di/asc/prepare_verification_input.py#L70) If `step_lane == 0`
* [L73](kernels/di/asc/prepare_verification_input.py#L73) If `has_speculative`
* [L78](kernels/di/asc/prepare_verification_input.py#L78) If `step < length`
* [L88](kernels/di/asc/prepare_verification_input.py#L88) IfExp `has_golden`
* [L89](kernels/di/asc/prepare_verification_input.py#L89) If `has_speculative`
* [L91](kernels/di/asc/prepare_verification_input.py#L91) If `step_lane == 0`
* [L94](kernels/di/asc/prepare_verification_input.py#L94) If `has_speculative`
* [L99](kernels/di/asc/prepare_verification_input.py#L99) If `row < total_q`
* [L109](kernels/di/asc/prepare_verification_input.py#L109) If `has_speculative`

## D36

[`random_sampling_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/random_sampling.py#L245) · 一行 64 词，保留确定性非零 token 17。

普通与 nextn、seed/rng、debug_config、概率边界

|实参|base|small|branch|
|---|---|---|---|
|mode|`'seed'`|`'seed'`|`'seed'`|
|debug_config|`None`|`None`|`None`|
|vocab_size|`4096`|`64`|`64`|
|is_nextn_predict|`False`|`False`|`True`|

* [base](evidence/a5/D36.json) · [生成代码](evidence/a5/D36.asc) · out
* [small](evidence/small/D36.json) · [生成代码](evidence/small/D36.asc) · 与 base 的 ASC 不同 · out
* [branch](evidence/branch/D36.json) · [生成代码](evidence/branch/D36.asc) · 与 small 的 ASC 不同 · out

静态条件共 24 项。

* [L77](kernels/di/asc/random_sampling.py#L77) If `debug_config is not None`
* [L78](kernels/di/asc/random_sampling.py#L78) Assert `vocab_size == debug_config.vocab_size`
* [L81](kernels/di/asc/random_sampling.py#L81) If `vocab_size >= 8192`
* [L105](kernels/di/asc/random_sampling.py#L105) Assert `dtype in ('uint32', 'uint64')`
* [L108](kernels/di/asc/random_sampling.py#L108) While `rnd >= cutoff`
* [L109](kernels/di/asc/random_sampling.py#L109) If `dtype == 'uint64'`
* [L136](kernels/di/asc/random_sampling.py#L136) If `is_logprob`
* [L169](kernels/di/asc/random_sampling.py#L169) IfExp `packed_counts`
* [L175](kernels/di/asc/random_sampling.py#L175) IfExp `packed_counts`
* [L182](kernels/di/asc/random_sampling.py#L182) If `T.get_thread_binding() == 0`
* [L185](kernels/di/asc/random_sampling.py#L185) Select `k > 0`
* [L186](kernels/di/asc/random_sampling.py#L186) If `prev <= target and cdf_ub[k] > target`
* [L193](kernels/di/asc/random_sampling.py#L193) If `T.get_thread_binding() == 0`
* [L195](kernels/di/asc/random_sampling.py#L195) IfExp `k0 > 0`
* [L211](kernels/di/asc/random_sampling.py#L211) If `T.get_thread_binding() == 0`
* [L213](kernels/di/asc/random_sampling.py#L213) if_then_else `out_col < cfg.vocab_size`
* [L227](kernels/di/asc/random_sampling.py#L227) Assert `mode in ('seed', 'rng')`
* [L229](kernels/di/asc/random_sampling.py#L229) device_assert `total > T.cast(0, cfg.scale_dtype)`
* [L231](kernels/di/asc/random_sampling.py#L231) If `mode == 'seed'`
* [L236](kernels/di/asc/random_sampling.py#L236) device_assert `T.cast(seed, T.uint64) < T.cast(total, T.uint64)`
* [L263](kernels/di/asc/random_sampling.py#L263) Assert `mode in ('seed', 'rng')`
* [L266](kernels/di/asc/random_sampling.py#L266) IfExp `is_nextn_predict`
* [L300](kernels/di/asc/random_sampling.py#L300) IfExp `mode == 'seed'`
* [L309](kernels/di/asc/random_sampling.py#L309) if_then_else `col < cfg.vocab_size`

## D37

[`rejection_sampling_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/random_sampling.py#L544) · 一行 64 词，目标与草稿相同。

外部质量开关，非零质量、虚拟 token、拒绝重采样、seed/rng

|实参|base|small|branch|
|---|---|---|---|
|has_outside_mass|`False`|`False`|`True`|
|mode|`'seed'`|`'seed'`|`'seed'`|
|debug_config|`None`|`None`|`None`|
|vocab_size|`4096`|`64`|`64`|

* [base](evidence/a5/D37.json) · [生成代码](evidence/a5/D37.asc) · out
* [small](evidence/small/D37.json) · [生成代码](evidence/small/D37.asc) · 与 base 的 ASC 不同 · out
* [branch](evidence/branch/D37.json) · [生成代码](evidence/branch/D37.asc) · 与 small 的 ASC 不同 · out

静态条件共 55 项。

* [L77](kernels/di/asc/random_sampling.py#L77) If `debug_config is not None`
* [L78](kernels/di/asc/random_sampling.py#L78) Assert `vocab_size == debug_config.vocab_size`
* [L81](kernels/di/asc/random_sampling.py#L81) If `vocab_size >= 8192`
* [L105](kernels/di/asc/random_sampling.py#L105) Assert `dtype in ('uint32', 'uint64')`
* [L108](kernels/di/asc/random_sampling.py#L108) While `rnd >= cutoff`
* [L109](kernels/di/asc/random_sampling.py#L109) If `dtype == 'uint64'`
* [L169](kernels/di/asc/random_sampling.py#L169) IfExp `packed_counts`
* [L175](kernels/di/asc/random_sampling.py#L175) IfExp `packed_counts`
* [L346](kernels/di/asc/random_sampling.py#L346) If `cfg.n_slots > 1 and x >= 0`
* [L358](kernels/di/asc/random_sampling.py#L358) If `is_logprob`
* [L379](kernels/di/asc/random_sampling.py#L379) If `is_logprob`
* [L392](kernels/di/asc/random_sampling.py#L392) if_then_else `boundary > 0`
* [L393](kernels/di/asc/random_sampling.py#L393) if_then_else `boundary > 0`
* [L420](kernels/di/asc/random_sampling.py#L420) Assert `mode in ('seed', 'rng')`
* [L428](kernels/di/asc/random_sampling.py#L428) device_assert `zp > 0 and zq > 0`
* [L430](kernels/di/asc/random_sampling.py#L430) device_assert `zp <= max_mass and zq <= max_mass`
* [L433](kernels/di/asc/random_sampling.py#L433) If `x >= 0`
* [L436](kernels/di/asc/random_sampling.py#L436) device_assert `qx > 0`
* [L438](kernels/di/asc/random_sampling.py#L438) If `mode == 'seed'`
* [L440](kernels/di/asc/random_sampling.py#L440) If `px < qx`
* [L444](kernels/di/asc/random_sampling.py#L444) device_assert `T.cast(seed, T.uint64) < T.cast(qx, T.uint64)`
* [L447](kernels/di/asc/random_sampling.py#L447) If `s >= px`
* [L454](kernels/di/asc/random_sampling.py#L454) If `x >= 0`
* [L455](kernels/di/asc/random_sampling.py#L455) if_then_else `bx > 0`
* [L456](kernels/di/asc/random_sampling.py#L456) if_then_else `bx > 0`
* [L460](kernels/di/asc/random_sampling.py#L460) If `selected_group < 0`
* [L463](kernels/di/asc/random_sampling.py#L463) if_then_else `kx & width == 0`
* [L469](kernels/di/asc/random_sampling.py#L469) If `kx & width == 0`
* [L470](kernels/di/asc/random_sampling.py#L470) If `endpoint > h`
* [L475](kernels/di/asc/random_sampling.py#L475) If `endpoint <= h`
* [L479](kernels/di/asc/random_sampling.py#L479) If `selected_group < 0`
* [L483](kernels/di/asc/random_sampling.py#L483) If `group_lo < 0`
* [L486](kernels/di/asc/random_sampling.py#L486) If `bx & width == 0`
* [L487](kernels/di/asc/random_sampling.py#L487) If `_rejection_height(p_cdf_ub, q_cdf_ub, zp, zq, left + 2 * width) > h`
* [L491](kernels/di/asc/random_sampling.py#L491) If `_rejection_height(p_cdf_ub, q_cdf_ub, zp, zq, left) <= h`
* [L494](kernels/di/asc/random_sampling.py#L494) If `selected_group < 0`
* [L495](kernels/di/asc/random_sampling.py#L495) device_assert `group_lo >= 0`
* [L497](kernels/di/asc/random_sampling.py#L497) While `group_hi - group_lo > 1`
* [L499](kernels/di/asc/random_sampling.py#L499) If `_rejection_height(p_cdf_ub, q_cdf_ub, zp, zq, mid) > h`
* [L526](kernels/di/asc/random_sampling.py#L526) While `hi - lo > 1`
* [L530](kernels/di/asc/random_sampling.py#L530) If `height > rt_ub[0]`
* [L535](kernels/di/asc/random_sampling.py#L535) device_assert `result < cfg.vocab_size`
* [L560](kernels/di/asc/random_sampling.py#L560) Assert `mode in ('seed', 'rng')`
* [L623](kernels/di/asc/random_sampling.py#L623) device_assert `x >= -1 and x < vocab_size`
* [L624](kernels/di/asc/random_sampling.py#L624) If `cfg.n_slots == 1 and x >= 0`
* [L625](kernels/di/asc/random_sampling.py#L625) if_then_else `x > 0`
* [L626](kernels/di/asc/random_sampling.py#L626) if_then_else `x > 0`
* [L627](kernels/di/asc/random_sampling.py#L627) IfExp `mode == 'seed'`
* [L628](kernels/di/asc/random_sampling.py#L628) IfExp `has_outside_mass`
* [L644](kernels/di/asc/random_sampling.py#L644) If `cfg.n_slots == 1`
* [L645](kernels/di/asc/random_sampling.py#L645) if_then_else `offset_ub[0] < 0`
* [L647](kernels/di/asc/random_sampling.py#L647) If `cfg.n_slots > 1`
* [L648](kernels/di/asc/random_sampling.py#L648) If `offset_ub[0] >= 0`
* [L652](kernels/di/asc/random_sampling.py#L652) if_then_else `col < vocab_size`
* [L653](kernels/di/asc/random_sampling.py#L653) if_then_else `col < vocab_size`

## D38

[`map_lookup_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/sampler.py#L17) · 单查询，force_topk 正倍数 64。

by_key/by_index、缺失、越界、整数值

|实参|base|small|branch|
|---|---|---|---|
|mode|`'by_key'`|`'by_key'`|`'by_index'`|
|value_dtype|`torch.float32`|`torch.float32`|`torch.float32`|
|force_topk|`64`|`64`|`64`|

* [base](evidence/a5/D38.json) · [生成代码](evidence/a5/D38.asc) · out
* [small](evidence/small/D38.json) · [生成代码](evidence/small/D38.asc) · 与 base 的 ASC 相同 · out
* [branch](evidence/branch/D38.json) · [生成代码](evidence/branch/D38.asc) · 与 small 的 ASC 不同 · out

静态条件共 10 项。

* [L23](kernels/di/asc/sampler.py#L23) Assert `mode in ('by_key', 'by_index')`
* [L24](kernels/di/asc/sampler.py#L24) Assert `mode != 'by_key' or value_dtype.is_floating_point`
* [L26](kernels/di/asc/sampler.py#L26) IfExp `value_dtype.is_floating_point`
* [L35](kernels/di/asc/sampler.py#L35) IfExp `force_topk > 2048`
* [L35](kernels/di/asc/sampler.py#L35) IfExp `not has_key`
* [L37](kernels/di/asc/sampler.py#L37) IfExp `not has_key`
* [L38](kernels/di/asc/sampler.py#L38) Assert `force_topk % VL == 0`
* [L48](kernels/di/asc/sampler.py#L48) If `not has_key`
* [L54](kernels/di/asc/sampler.py#L54) If `r < valid_rows`
* [L57](kernels/di/asc/sampler.py#L57) If `0 <= query_value < force_topk`

## D39

[`remap_draft_topk_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/sampler.py#L99) · 单行单池，保留整向量 64 个候选。

相同与重排、缺失、词表外质量

|实参|base|small|branch|
|---|---|---|---|
|force_topk|`64`|`64`|`—`|
|vocab_size|`4096`|`64`|`—`|

* [base](evidence/a5/D39.json) · [生成代码](evidence/a5/D39.asc) · aligned_logprobs
* [small](evidence/small/D39.json) · [生成代码](evidence/small/D39.asc) · 与 base 的 ASC 相同 · aligned_logprobs

静态条件共 4 项。

* [L114](kernels/di/asc/sampler.py#L114) Assert `force_topk <= 4096 and force_topk % VL == 0`
* [L155](kernels/di/asc/sampler.py#L155) If `range_l > 0`
* [L159](kernels/di/asc/sampler.py#L159) If `range_l == 0`
* [L170](kernels/di/asc/sampler.py#L170) If `range_l == 0`

## D40

[`get_accept_result_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/sampler.py#L232) · 单请求四步，保留接受序列。

置信度、首次拒绝、golden 覆盖

|实参|base|small|branch|
|---|---|---|---|
|num_steps|`2`|`2`|`—`|
|has_confidence|`False`|`False`|`—`|

* [base](evidence/a5/D40.json) · [生成代码](evidence/a5/D40.asc) · token_ids_out
* [small](evidence/small/D40.json) · [生成代码](evidence/small/D40.asc) · 与 base 的 ASC 相同 · token_ids_out

静态条件共 7 项。

* [L264](kernels/di/asc/sampler.py#L264) If `req_lane < requests_per_block and req < num_max_reqs`
* [L266](kernels/di/asc/sampler.py#L266) if_then_else `req + 1 < num_max_reqs`
* [L269](kernels/di/asc/sampler.py#L269) If `row_to_req[row] >= 0`
* [L274](kernels/di/asc/sampler.py#L274) If `golden_token != -1`
* [L288](kernels/di/asc/sampler.py#L288) If `has_confidence`
* [L298](kernels/di/asc/sampler.py#L298) If `0 <= stats_row < total_q`
* [L299](kernels/di/asc/sampler.py#L299) If `row_to_req[stats_row] == stats_req and is_verify[stats_row]`

## D41

[`finalize_sampling_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/sampler.py#L326) · 单请求四步，topk 保持行距 8。

置信度、草稿 logprobs、较小概率和、停止 token

|实参|base|small|branch|
|---|---|---|---|
|has_draft_logprobs|`False`|`False`|`—`|
|topk_n|`8`|`8`|`—`|
|has_sum_smaller_probs|`False`|`False`|`—`|
|has_confidence|`False`|`False`|`—`|
|num_steps|`2`|`2`|`—`|
|num_stop_tokens|`1`|`1`|`—`|

* [base](evidence/a5/D41.json) · [生成代码](evidence/a5/D41.asc) · first_token_positions
* [small](evidence/small/D41.json) · [生成代码](evidence/small/D41.asc) · 与 base 的 ASC 相同 · first_token_positions

静态条件共 48 项。

* [L336](kernels/di/asc/sampler.py#L336) Assert `num_cores >= 2`
* [L342](kernels/di/asc/sampler.py#L342) IfExp `num_steps`
* [L345](kernels/di/asc/sampler.py#L345) IfExp `topk_n > 0`
* [L346](kernels/di/asc/sampler.py#L346) IfExp `topk_n > 0`
* [L360](kernels/di/asc/sampler.py#L360) IfExp `topk_n`
* [L385](kernels/di/asc/sampler.py#L385) If `req < num_max_reqs`
* [L388](kernels/di/asc/sampler.py#L388) If `step < length`
* [L390](kernels/di/asc/sampler.py#L390) assume `0 <= row < total_q`
* [L395](kernels/di/asc/sampler.py#L395) If `step == num_steps - 1 and num_steps < length`
* [L397](kernels/di/asc/sampler.py#L397) assume `0 <= tail_row < total_q`
* [L458](kernels/di/asc/sampler.py#L458) If `topk_n > 0`
* [L459](kernels/di/asc/sampler.py#L459) assume `top_logprobs_stride % 8 == 0`
* [L460](kernels/di/asc/sampler.py#L460) assume `top_token_ids_stride % 8 == 0`
* [L463](kernels/di/asc/sampler.py#L463) If `num_steps == 0`
* [L471](kernels/di/asc/sampler.py#L471) If `row < num_max_reqs`
* [L473](kernels/di/asc/sampler.py#L473) If `row < total_q`
* [L475](kernels/di/asc/sampler.py#L475) If `token == -1`
* [L480](kernels/di/asc/sampler.py#L480) If `has_sum_smaller_probs`
* [L482](kernels/di/asc/sampler.py#L482) If `row_base < total_q`
* [L502](kernels/di/asc/sampler.py#L502) If `pid == 0`
* [L517](kernels/di/asc/sampler.py#L517) If `init_row < total_q`
* [L518](kernels/di/asc/sampler.py#L518) If `has_draft_logprobs`
* [L520](kernels/di/asc/sampler.py#L520) If `row_to_req[init_row] < 0`
* [L523](kernels/di/asc/sampler.py#L523) If `has_sum_smaller_probs`
* [L538](kernels/di/asc/sampler.py#L538) If `has_sum_smaller_probs`
* [L541](kernels/di/asc/sampler.py#L541) If `has_confidence`
* [L558](kernels/di/asc/sampler.py#L558) If `block_row_count > 0`
* [L559](kernels/di/asc/sampler.py#L559) assume `0 < block_row_count <= request_tile * rows_per_request`
* [L570](kernels/di/asc/sampler.py#L570) If `has_sum_smaller_probs`
* [L575](kernels/di/asc/sampler.py#L575) If `has_confidence`
* [L581](kernels/di/asc/sampler.py#L581) If `has_confidence`
* [L583](kernels/di/asc/sampler.py#L583) If `r < valid_reqs and step < lengths_ub[r]`
* [L586](kernels/di/asc/sampler.py#L586) assume `0 <= local_row < request_tile * rows_per_request`
* [L591](kernels/di/asc/sampler.py#L591) If `final and row_token == -1`
* [L593](kernels/di/asc/sampler.py#L593) If `topk_n > 0`
* [L595](kernels/di/asc/sampler.py#L595) if_then_else `accepted`
* [L596](kernels/di/asc/sampler.py#L596) if_then_else `accepted`
* [L597](kernels/di/asc/sampler.py#L597) If `has_sum_smaller_probs`
* [L598](kernels/di/asc/sampler.py#L598) if_then_else `accepted`
* [L601](kernels/di/asc/sampler.py#L601) If `has_confidence`
* [L604](kernels/di/asc/sampler.py#L604) If `accepted or final`
* [L608](kernels/di/asc/sampler.py#L608) If `final`
* [L615](kernels/di/asc/sampler.py#L615) If `has_sum_smaller_probs`
* [L618](kernels/di/asc/sampler.py#L618) If `has_confidence`
* [L621](kernels/di/asc/sampler.py#L621) If `has_confidence`
* [L624](kernels/di/asc/sampler.py#L624) If `stop_req < valid_reqs`
* [L638](kernels/di/asc/sampler.py#L638) If `has_sum_smaller_probs`
* [L688](kernels/di/asc/sampler.py#L688) If `is_final_ub[local_base + r] != 0`

## D42

[`compute_seqlens_q_by_confidence_rates_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/schedule_mtp_varlen.py#L17) · 单序列，预算 2，nextn=2。

预算饱和、不足、remap 失效

|实参|base|small|branch|
|---|---|---|---|
|nextn|`2`|`2`|`—`|

* [base](evidence/a5/D42.json) · [生成代码](evidence/a5/D42.asc) · cu_seqlens_q (slice), seqlens_q_cpu (slice)
* [small](evidence/small/D42.json) · [生成代码](evidence/small/D42.asc) · 与 base 的 ASC 相同 · cu_seqlens_q (slice), seqlens_q_cpu (slice)

静态条件共 5 项。

* [L66](kernels/di/asc/schedule_mtp_varlen.py#L66) If `i < blk_len`
* [L70](kernels/di/asc/schedule_mtp_varlen.py#L70) If `prev == -1`
* [L73](kernels/di/asc/schedule_mtp_varlen.py#L73) If `prev != -1`
* [L90](kernels/di/asc/schedule_mtp_varlen.py#L90) If `M_aligned - VL + i >= M`
* [L133](kernels/di/asc/schedule_mtp_varlen.py#L133) If `pid == 0`

## D43

[`select_state_slice_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/state_cache.py#L73) · 两种块长和层数均 1，层 stride 按 32 字节对齐。

仅搬运，cache 到 tensor，跨环形边界

|实参|base|small|branch|
|---|---|---|---|
|block_size_kvstore|`64`|`1`|`—`|
|block_size_inference|`16`|`1`|`—`|
|num_layers|`2`|`1`|`—`|
|feature_dim|`128`|`32`|`—`|

* [base](evidence/a5/D43.json) · [生成代码](evidence/a5/D43.asc) · state_tensor
* [small](evidence/small/D43.json) · [生成代码](evidence/small/D43.asc) · 与 base 的 ASC 不同 · state_tensor

静态条件共 4 项。

* [L26](kernels/di/asc/state_cache.py#L26) Assert `num_stages >= 2`
* [L42](kernels/di/asc/state_cache.py#L42) assume `cache_layer_stride % 32 == 0`
* [L43](kernels/di/asc/state_cache.py#L43) assume `tensor_layer_stride % 32 == 0`
* [L56](kernels/di/asc/state_cache.py#L56) If `cache_to_tensor`

## D44

[`load_state_to_cache_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/state_cache.py#L90) · 两种块长和层数均 1，层 stride 按 32 字节对齐。

仅搬运，tensor 到 cache，跨环形边界

|实参|base|small|branch|
|---|---|---|---|
|block_size_kvstore|`64`|`1`|`—`|
|block_size_inference|`16`|`1`|`—`|
|num_layers|`2`|`1`|`—`|
|feature_dim|`128`|`32`|`—`|

* [base](evidence/a5/D44.json) · [生成代码](evidence/a5/D44.asc) · state_cache (slice)
* [small](evidence/small/D44.json) · [生成代码](evidence/small/D44.asc) · 与 base 的 ASC 不同 · state_cache (slice)

静态条件共 4 项。

* [L26](kernels/di/asc/state_cache.py#L26) Assert `num_stages >= 2`
* [L42](kernels/di/asc/state_cache.py#L42) assume `cache_layer_stride % 32 == 0`
* [L43](kernels/di/asc/state_cache.py#L43) assume `tensor_layer_stride % 32 == 0`
* [L56](kernels/di/asc/state_cache.py#L56) If `cache_to_tensor`

## D45

[`store_kv_cache_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py#L25) · 一个有效 slot，保留 V41 页和 512 维。

simt_store 开关、scatter 4/8、SWA 尾部及 rank 顺序、FP4/FP8

|实参|base|small|branch|
|---|---|---|---|
|simt_store|`False`|`False`|`True`|
|scatter_word_bytes|`4`|`4`|`4`|
|swa_tail|`False`|`False`|`False`|
|swa_rank_order|`False`|`False`|`False`|
|layout|`KVCacheFormat(quantized_dtype='e4m3', quantized_elements=512, elements_per_sf=32, do_cast=True, sf_format='ue8m0', note='V41, main/swa kv.', token_interleaved=True)`|`KVCacheFormat(quantized_dtype='e4m3', quantized_elements=512, elements_per_sf=32, do_cast=True, sf_format='ue8m0', note='V41, main/swa kv.', token_interleaved=True)`|`KVCacheFormat(quantized_dtype='e4m3', quantized_elements=512, elements_per_sf=32, do_cast=True, sf_format='ue8m0', note='V41, main/swa kv.', token_interleaved=True)`|
|block_size|`64`|`64`|`64`|

* [base](evidence/a5/D45.json) · [生成代码](evidence/a5/D45.asc) · invariant: packed KV E4M3 reconstruction
* [small](evidence/small/D45.json) · [生成代码](evidence/small/D45.asc) · 与 base 的 ASC 相同 · invariant: packed KV E4M3 reconstruction
* [branch](evidence/branch/D45.json) · [生成代码](evidence/branch/D45.asc) · 与 small 的 ASC 不同 · invariant: packed KV E4M3 reconstruction

静态条件共 81 项。

* [L44](kernels/di/asc/store_kv_cache.py#L44) Assert `not swa_rank_order or swa_tail`
* [L45](kernels/di/asc/store_kv_cache.py#L45) Assert `block_size > 0`
* [L55](kernels/di/asc/store_kv_cache.py#L55) Assert `layout.quantized_dtype in ('e2m1', 'e4m3')`
* [L56](kernels/di/asc/store_kv_cache.py#L56) Assert `group_size in (16, 32)`
* [L57](kernels/di/asc/store_kv_cache.py#L57) Assert `is_fp4 or group_size == 32`
* [L58](kernels/di/asc/store_kv_cache.py#L58) Assert `layout.sf_format in ('ue8m0', 'e4m3')`
* [L59](kernels/di/asc/store_kv_cache.py#L59) Assert `layout.sf_format != 'e4m3' or (is_fp4 and group_size == 16)`
* [L60](kernels/di/asc/store_kv_cache.py#L60) Assert `input_dim % 128 == 0`
* [L61](kernels/di/asc/store_kv_cache.py#L61) Assert `0 < valid_groups <= sf_storage <= 64`
* [L62](kernels/di/asc/store_kv_cache.py#L62) Assert `scatter_word_bytes in (4, 8)`
* [L73](kernels/di/asc/store_kv_cache.py#L73) If `specialized_main`
* [L74](kernels/di/asc/store_kv_cache.py#L74) IfExp `is_fp4`
* [L75](kernels/di/asc/store_kv_cache.py#L75) If `fuse_index`
* [L78](kernels/di/asc/store_kv_cache.py#L78) IfExp `simt_store`
* [L80](kernels/di/asc/store_kv_cache.py#L80) Assert `not (is_fp4 and layout.sf_format == 'e4m3' and (rows_per_step == 4))`
* [L81](kernels/di/asc/store_kv_cache.py#L81) Assert `not simt_store or (data_bytes % scatter_word_bytes == 0 and sf_storage % 4 == 0)`
* [L84](kernels/di/asc/store_kv_cache.py#L84) IfExp `interleaved`
* [L85](kernels/di/asc/store_kv_cache.py#L85) IfExp `is_fp4`
* [L86](kernels/di/asc/store_kv_cache.py#L86) Assert `not interleaved or (data_bytes % 32 == 0 and payload_bytes % 16 == 0)`
* [L87](kernels/di/asc/store_kv_cache.py#L87) IfExp `interleaved`
* [L88](kernels/di/asc/store_kv_cache.py#L88) IfExp `is_fp4`
* [L98](kernels/di/asc/store_kv_cache.py#L98) IfExp `sparse_group32_scale`
* [L102](kernels/di/asc/store_kv_cache.py#L102) IfExp `is_fp4`
* [L103](kernels/di/asc/store_kv_cache.py#L103) IfExp `fp8_main`
* [L104](kernels/di/asc/store_kv_cache.py#L104) IfExp `scatter_word_bytes == 8`
* [L107](kernels/di/asc/store_kv_cache.py#L107) IfExp `interleaved`
* [L108](kernels/di/asc/store_kv_cache.py#L108) IfExp `fuse_index`
* [L109](kernels/di/asc/store_kv_cache.py#L109) Assert `num_stages * version_bytes <= tile_kernels.get_max_ub_per_vector_core(use_simt=simt_store)`
* [L118](kernels/di/asc/store_kv_cache.py#L118) Assert `data_bytes % sf_storage == 0`
* [L129](kernels/di/asc/store_kv_cache.py#L129) If `specialized_main`
* [L132](kernels/di/asc/store_kv_cache.py#L132) If `tokens_per_tile <= block_size`
* [L133](kernels/di/asc/store_kv_cache.py#L133) If `first_count < active`
* [L135](kernels/di/asc/store_kv_cache.py#L135) If `second == -1 or second % block_size != 0`
* [L137](kernels/di/asc/store_kv_cache.py#L137) If `first == -1`
* [L139](kernels/di/asc/store_kv_cache.py#L139) If `block_size < tokens_per_tile`
* [L140](kernels/di/asc/store_kv_cache.py#L140) If `first % block_size + active > block_size`
* [L144](kernels/di/asc/store_kv_cache.py#L144) If `slot != -1`
* [L146](kernels/di/asc/store_kv_cache.py#L146) If `specialized_main and tokens_per_tile <= block_size`
* [L147](kernels/di/asc/store_kv_cache.py#L147) if_then_else `h < first_count`
* [L148](kernels/di/asc/store_kv_cache.py#L148) If `slot == -1 or slot != expected`
* [L151](kernels/di/asc/store_kv_cache.py#L151) If `slot != first + h`
* [L200](kernels/di/asc/store_kv_cache.py#L200) If `fuse_index`
* [L204](kernels/di/asc/store_kv_cache.py#L204) IfExp `reciprocal_lut_enabled`
* [L205](kernels/di/asc/store_kv_cache.py#L205) If `quantized_elements != 128 or sf_storage != valid_groups`
* [L207](kernels/di/asc/store_kv_cache.py#L207) IfExp `sparse_group32_scale`
* [L228](kernels/di/asc/store_kv_cache.py#L228) If `is_fp4`
* [L232](kernels/di/asc/store_kv_cache.py#L232) If `quantized_elements == 128 and sf_storage == valid_groups`
* [L263](kernels/di/asc/store_kv_cache.py#L263) If `is_fp4`
* [L283](kernels/di/asc/store_kv_cache.py#L283) If `is_fp4`
* [L290](kernels/di/asc/store_kv_cache.py#L290) If `is_fp4`
* [L308](kernels/di/asc/store_kv_cache.py#L308) If `is_fp4`
* [L340](kernels/di/asc/store_kv_cache.py#L340) If `is_fp4`
* [L353](kernels/di/asc/store_kv_cache.py#L353) If `interleaved`
* [L370](kernels/di/asc/store_kv_cache.py#L370) If `tokens_per_tile > 1 and block_size >= tokens_per_tile`
* [L373](kernels/di/asc/store_kv_cache.py#L373) If `first_count < active`
* [L383](kernels/di/asc/store_kv_cache.py#L383) IfExp `interleaved`
* [L391](kernels/di/asc/store_kv_cache.py#L391) IfExp `interleaved`
* [L392](kernels/di/asc/store_kv_cache.py#L392) IfExp `interleaved`
* [L393](kernels/di/asc/store_kv_cache.py#L393) IfExp `interleaved`
* [L398](kernels/di/asc/store_kv_cache.py#L398) If `h < active`
* [L400](kernels/di/asc/store_kv_cache.py#L400) If `slot != -1`
* [L403](kernels/di/asc/store_kv_cache.py#L403) If `h < active`
* [L405](kernels/di/asc/store_kv_cache.py#L405) If `slot != -1`
* [L426](kernels/di/asc/store_kv_cache.py#L426) If `not fuse_index`
* [L428](kernels/di/asc/store_kv_cache.py#L428) If `metadata_flags & 1 != 0`
* [L429](kernels/di/asc/store_kv_cache.py#L429) If `swa_rank_order`
* [L431](kernels/di/asc/store_kv_cache.py#L431) If `slots_ub[row] != -1`
* [L438](kernels/di/asc/store_kv_cache.py#L438) If `specialized_main`
* [L442](kernels/di/asc/store_kv_cache.py#L442) If `fuse_index`
* [L444](kernels/di/asc/store_kv_cache.py#L444) If `block_size < tokens_per_tile`
* [L445](kernels/di/asc/store_kv_cache.py#L445) If `slots_ub[0] % block_size + active > block_size`
* [L447](kernels/di/asc/store_kv_cache.py#L447) If `metadata_flags & 2 != 0`
* [L450](kernels/di/asc/store_kv_cache.py#L450) If `simt_store`
* [L455](kernels/di/asc/store_kv_cache.py#L455) If `slot != -1`
* [L458](kernels/di/asc/store_kv_cache.py#L458) If `swa_tail`
* [L459](kernels/di/asc/store_kv_cache.py#L459) IfExp `swa_rank_order`
* [L475](kernels/di/asc/store_kv_cache.py#L475) If `interleaved`
* [L480](kernels/di/asc/store_kv_cache.py#L480) If `fuse_index`
* [L493](kernels/di/asc/store_kv_cache.py#L493) If `start < end`
* [L511](kernels/di/asc/store_kv_cache.py#L511) If `interleaved`
* [L516](kernels/di/asc/store_kv_cache.py#L516) If `fuse_index`

## D46

[`store_mtp_info_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/store_mtp_info.py#L9) · 单请求单步，槽 0 保留，写槽 1。

索引、置信度、停止掩码，slot=0 跳过

|实参|base|small|branch|
|---|---|---|---|
|mask_stop|`False`|`False`|`True`|
|nextn|`2`|`1`|`1`|
|vocab_size|`4096`|`64`|`64`|
|has_index|`False`|`False`|`True`|
|has_confidence|`False`|`False`|`True`|

* [base](evidence/a5/D46.json) · [生成代码](evidence/a5/D46.asc) · logprobs_pool (slice)
* [small](evidence/small/D46.json) · [生成代码](evidence/small/D46.asc) · 与 base 的 ASC 不同 · logprobs_pool (slice)
* [branch](evidence/branch/D46.json) · [生成代码](evidence/branch/D46.asc) · 与 small 的 ASC 不同 · confidence_cpu, logprobs_index_pool (slice), logprobs_pool (slice)

静态条件共 17 项。

* [L20](kernels/di/asc/store_mtp_info.py#L20) IfExp `has_confidence`
* [L22](kernels/di/asc/store_mtp_info.py#L22) IfExp `has_index`
* [L24](kernels/di/asc/store_mtp_info.py#L24) Assert `num_stages >= 2`
* [L43](kernels/di/asc/store_mtp_info.py#L43) If `has_confidence`
* [L48](kernels/di/asc/store_mtp_info.py#L48) If `has_index`
* [L56](kernels/di/asc/store_mtp_info.py#L56) If `has_confidence`
* [L62](kernels/di/asc/store_mtp_info.py#L62) If `has_confidence`
* [L66](kernels/di/asc/store_mtp_info.py#L66) If `lane < row_count`
* [L71](kernels/di/asc/store_mtp_info.py#L71) If `slot != 0`
* [L73](kernels/di/asc/store_mtp_info.py#L73) If `has_confidence`
* [L76](kernels/di/asc/store_mtp_info.py#L76) If `has_confidence and mask_stop`
* [L77](kernels/di/asc/store_mtp_info.py#L77) If `emitted_stop_token[req]`
* [L80](kernels/di/asc/store_mtp_info.py#L80) If `has_confidence`
* [L82](kernels/di/asc/store_mtp_info.py#L82) If `mask_stop`
* [L87](kernels/di/asc/store_mtp_info.py#L87) If `has_index`
* [L94](kernels/di/asc/store_mtp_info.py#L94) If `slot != 0`
* [L100](kernels/di/asc/store_mtp_info.py#L100) If `has_index`

## D47

[`apply_token_bitmask_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/structure_output.py#L17) · 单行 64 词，需要两个 32 位掩码字。

row_mask 开关，整行放行或屏蔽

|实参|base|small|branch|
|---|---|---|---|
|vocab_size|`4096`|`64`|`64`|

* [base](evidence/a5/D47.json) · [生成代码](evidence/a5/D47.asc) · logits
* [small](evidence/small/D47.json) · [生成代码](evidence/small/D47.asc) · 与 base 的 ASC 不同 · logits
* [branch](evidence/branch/D47.json) · [生成代码](evidence/branch/D47.asc) · 与 small 的 ASC 相同 · logits

静态条件共 2 项。

* [L26](kernels/di/asc/structure_output.py#L26) Assert `vocab_size % vector_width == 0`
* [L43](kernels/di/asc/structure_output.py#L43) If `row_mask[row]`

## D48

[`sum_smaller_probs_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/sum_smaller_probs.py#L15) · 一行，vocab 为 64 正倍数。

相等概率、非零 sample_results、多向量累加

|实参|base|small|branch|
|---|---|---|---|
|vocab_size|`4096`|`64`|`—`|

* [base](evidence/a5/D48.json) · [生成代码](evidence/a5/D48.asc) · output
* [small](evidence/small/D48.json) · [生成代码](evidence/small/D48.asc) · 与 base 的 ASC 不同 · output

静态条件共 7 项。

* [L19](kernels/di/asc/sum_smaller_probs.py#L19) Assert `vocab_size % 64 == 0`
* [L33](kernels/di/asc/sum_smaller_probs.py#L33) assume `logprobs_stride % 8 == 0`
* [L44](kernels/di/asc/sum_smaller_probs.py#L44) If `sample_result >= 0`
* [L53](kernels/di/asc/sum_smaller_probs.py#L53) if_then_else `chunk_vec <= sample_vec < chunk_vec + num_vecs`
* [L77](kernels/di/asc/sum_smaller_probs.py#L77) If `has_sample != 0`
* [L87](kernels/di/asc/sum_smaller_probs.py#L87) If `chunk_start > 0`
* [L89](kernels/di/asc/sum_smaller_probs.py#L89) If `chunk_idx + 1 == T.ceildiv(vocab_size, B)`

## D49

[`expand_swa_index_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/swa_index.py#L12) · 单行保留两段区间和 -1 填充。

空段、刚好填满、跨向量

|实参|base|small|branch|
|---|---|---|---|
|width|`128`|`128`|`—`|

* [base](evidence/a5/D49.json) · [生成代码](evidence/a5/D49.asc) · output
* [small](evidence/small/D49.json) · [生成代码](evidence/small/D49.asc) · 与 base 的 ASC 相同 · output

静态条件共 0 项。


## D50

[`expand_swa_index_remap_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/swa_index.py#L69) · 单行保留两段区间、反向表及填充。

有效与无效 reverse_index、SWA 边界

|实参|base|small|branch|
|---|---|---|---|
|width|`128`|`128`|`—`|

* [base](evidence/a5/D50.json) · [生成代码](evidence/a5/D50.asc) · output
* [small](evidence/small/D50.json) · [生成代码](evidence/small/D50.asc) · 与 base 的 ASC 相同 · output

静态条件共 2 项。

* [L126](kernels/di/asc/swa_index.py#L126) If `row < rows and col < cols`
* [L129](kernels/di/asc/swa_index.py#L129) If `current >= 0 and current < r`

## D51

[`update_eplb_step_tl`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/asc/update_eplb_step.py#L14) · 单层单专家，两个计数周期均为 2 以观察递增。

更新窗口开关、下标回绕、跨 32 个专家

|实参|base|small|branch|
|---|---|---|---|
|num_layers|`2`|`1`|`1`|
|num_experts|`8`|`1`|`1`|
|window_size|`4`|`2`|`2`|
|stat_interval|`2`|`2`|`2`|
|update_window|`True`|`True`|`False`|

* [base](evidence/a5/D51.json) · [生成代码](evidence/a5/D51.asc) · expert_count, expert_count_window (slice), expert_count_window_index, load_balance_stat_index, local_tokens_per_step (slice)
* [small](evidence/small/D51.json) · [生成代码](evidence/small/D51.asc) · 与 base 的 ASC 不同 · expert_count, expert_count_window (slice), expert_count_window_index, load_balance_stat_index, local_tokens_per_step (slice)
* [branch](evidence/branch/D51.json) · [生成代码](evidence/branch/D51.asc) · 与 small 的 ASC 不同 · expert_count, expert_count_window (slice), expert_count_window_index, load_balance_stat_index, local_tokens_per_step (slice)

静态条件共 4 项。

* [L45](kernels/di/asc/update_eplb_step.py#L45) If `layer < num_layers and expert < num_experts`
* [L48](kernels/di/asc/update_eplb_step.py#L48) If `update_window`
* [L55](kernels/di/asc/update_eplb_step.py#L55) If `layer < num_layers`
* [L60](kernels/di/asc/update_eplb_step.py#L60) If `update_window`

## T00

[`get_engram_fused_weight_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_fused_weight_asc.py#L9) · 128 是较窄 blk_d，保留四头。

128/256 分块，BF16/FP32

|实参|base|small|branch|
|---|---|---|---|
|hidden_size|`2048`|`128`|`—`|
|hc_mult|`4`|`4`|`—`|
|dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T00.json) · [生成代码](evidence/a5/T00.asc) · weight_fused
* [small](evidence/small/T00.json) · [生成代码](evidence/small/T00.asc) · 与 base 的 ASC 不同 · weight_fused

静态条件共 3 项。

* [L16](kernels/tk/engram/engram_fused_weight_asc.py#L16) Assert `dtype in (T.bfloat16, T.float32)`
* [L18](kernels/tk/engram/engram_fused_weight_asc.py#L18) IfExp `hidden_size % 256 == 0`
* [L20](kernels/tk/engram/engram_fused_weight_asc.py#L20) Assert `hidden_size % blk_d == 0`

## T01

[`get_engram_gate_bwd_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_gate_bwd_asc.py#L9) · 单 token，固定四头，hidden 为 128 倍数。

图像掩码、value norm、输入和权重类型

|实参|base|small|branch|
|---|---|---|---|
|hidden_size|`2048`|`128`|`—`|
|scalar|`1.0`|`1.0`|`—`|
|clamp_value|`1e-06`|`1e-06`|`—`|
|hc_mult|`4`|`4`|`—`|
|has_image_token_mask|`False`|`False`|`—`|
|has_value_norm|`False`|`False`|`—`|
|x_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|wv_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T01.json) · [生成代码](evidence/a5/T01.asc) · grad_kv (slice)
* [small](evidence/small/T01.json) · [生成代码](evidence/small/T01.asc) · 与 base 的 ASC 不同 · grad_kv (slice)

静态条件共 23 项。

* [L23](kernels/tk/engram/engram_gate_bwd_asc.py#L23) Assert `hc_mult == 4`
* [L24](kernels/tk/engram/engram_gate_bwd_asc.py#L24) Assert `hidden_size % (vec_size * num_accs) == 0`
* [L25](kernels/tk/engram/engram_gate_bwd_asc.py#L25) Assert `x_dtype in (T.bfloat16, T.float32)`
* [L26](kernels/tk/engram/engram_gate_bwd_asc.py#L26) Assert `wv_dtype in (T.bfloat16, T.float32)`
* [L67](kernels/tk/engram/engram_gate_bwd_asc.py#L67) If `x_dtype == T.float32`
* [L73](kernels/tk/engram/engram_gate_bwd_asc.py#L73) If `has_value_norm`
* [L78](kernels/tk/engram/engram_gate_bwd_asc.py#L78) If `wv_dtype == T.float32`
* [L98](kernels/tk/engram/engram_gate_bwd_asc.py#L98) If `has_value_norm`
* [L111](kernels/tk/engram/engram_gate_bwd_asc.py#L111) If `x_dtype == T.bfloat16`
* [L115](kernels/tk/engram/engram_gate_bwd_asc.py#L115) If `has_image_token_mask and image_token_mask[token_id]`
* [L121](kernels/tk/engram/engram_gate_bwd_asc.py#L121) If `head_id != 0`
* [L135](kernels/tk/engram/engram_gate_bwd_asc.py#L135) If `has_value_norm`
* [L149](kernels/tk/engram/engram_gate_bwd_asc.py#L149) If `head_id != 0`
* [L163](kernels/tk/engram/engram_gate_bwd_asc.py#L163) If `not has_value_norm and head_id == 0`
* [L170](kernels/tk/engram/engram_gate_bwd_asc.py#L170) If `head_id == 0`
* [L175](kernels/tk/engram/engram_gate_bwd_asc.py#L175) If `not has_value_norm and head_id == hc_mult - 1`
* [L181](kernels/tk/engram/engram_gate_bwd_asc.py#L181) IfExp `has_value_norm`
* [L185](kernels/tk/engram/engram_gate_bwd_asc.py#L185) If `has_value_norm`
* [L187](kernels/tk/engram/engram_gate_bwd_asc.py#L187) If `head_id == 0`
* [L222](kernels/tk/engram/engram_gate_bwd_asc.py#L222) If `x_dtype == T.bfloat16`
* [L232](kernels/tk/engram/engram_gate_bwd_asc.py#L232) If `not has_value_norm and head_id == hc_mult - 1`
* [L237](kernels/tk/engram/engram_gate_bwd_asc.py#L237) If `has_value_norm`
* [L257](kernels/tk/engram/engram_gate_bwd_asc.py#L257) If `has_value_norm`

## T02

[`get_engram_gate_fwd_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_gate_fwd_asc.py#L10) · 单 token，四头，hidden 按 128 对齐。

保存反向数据和原地互斥，图像掩码、value norm、分头策略

|实参|base|small|branch|
|---|---|---|---|
|hidden_size|`2048`|`128`|`128`|
|eps|`1e-06`|`1e-06`|`1e-06`|
|scalar|`1.0`|`1.0`|`1.0`|
|clamp_value|`1e-06`|`1e-06`|`1e-06`|
|hc_mult|`4`|`4`|`4`|
|save_for_backward|`True`|`True`|`True`|
|has_image_token_mask|`False`|`False`|`True`|
|has_value_norm|`False`|`False`|`True`|
|x_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`dtype('bfloat16')`|
|wv_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`dtype('bfloat16')`|
|inplace|`False`|`False`|`False`|
|num_vec_cores|`56`|`56`|`56`|

* [base](evidence/a5/T02.json) · [生成代码](evidence/a5/T02.asc) · rstd_x
* [small](evidence/small/T02.json) · [生成代码](evidence/small/T02.asc) · 与 base 的 ASC 不同 · rstd_x
* [branch](evidence/branch/T02.json) · [生成代码](evidence/branch/T02.asc) · 与 small 的 ASC 不同 · rstd_x

静态条件共 26 项。

* [L28](kernels/tk/engram/engram_gate_fwd_asc.py#L28) Assert `x_dtype in (T.bfloat16, T.float32)`
* [L29](kernels/tk/engram/engram_gate_fwd_asc.py#L29) Assert `wv_dtype in (T.bfloat16, T.float32)`
* [L30](kernels/tk/engram/engram_gate_fwd_asc.py#L30) Assert `hc_mult == 4`
* [L31](kernels/tk/engram/engram_gate_fwd_asc.py#L31) Assert `hidden_size % (vec_size * num_accs) == 0`
* [L32](kernels/tk/engram/engram_gate_fwd_asc.py#L32) Assert `not (inplace and save_for_backward)`
* [L36](kernels/tk/engram/engram_gate_fwd_asc.py#L36) If `save_for_backward`
* [L38](kernels/tk/engram/engram_gate_fwd_asc.py#L38) IfExp `has_value_norm`
* [L47](kernels/tk/engram/engram_gate_fwd_asc.py#L47) If `num_stages >= 2`
* [L50](kernels/tk/engram/engram_gate_fwd_asc.py#L50) Assert `num_stages > 0`
* [L52](kernels/tk/engram/engram_gate_fwd_asc.py#L52) Assert `num_vec_cores % num_head_groups == 0`
* [L70](kernels/tk/engram/engram_gate_fwd_asc.py#L70) IfExp `inplace`
* [L76](kernels/tk/engram/engram_gate_fwd_asc.py#L76) If `has_value_norm`
* [L90](kernels/tk/engram/engram_gate_fwd_asc.py#L90) If `save_for_backward`
* [L95](kernels/tk/engram/engram_gate_fwd_asc.py#L95) If `has_value_norm`
* [L101](kernels/tk/engram/engram_gate_fwd_asc.py#L101) If `has_value_norm`
* [L112](kernels/tk/engram/engram_gate_fwd_asc.py#L112) If `has_image_token_mask and image_token_mask[token_id]`
* [L113](kernels/tk/engram/engram_gate_fwd_asc.py#L113) If `not inplace`
* [L179](kernels/tk/engram/engram_gate_fwd_asc.py#L179) If `save_for_backward`
* [L187](kernels/tk/engram/engram_gate_fwd_asc.py#L187) If `has_value_norm`
* [L201](kernels/tk/engram/engram_gate_fwd_asc.py#L201) If `save_for_backward`
* [L207](kernels/tk/engram/engram_gate_fwd_asc.py#L207) If `has_value_norm`
* [L214](kernels/tk/engram/engram_gate_fwd_asc.py#L214) If `has_value_norm`
* [L219](kernels/tk/engram/engram_gate_fwd_asc.py#L219) If `has_value_norm`
* [L224](kernels/tk/engram/engram_gate_fwd_asc.py#L224) If `x_dtype == T.bfloat16`
* [L230](kernels/tk/engram/engram_gate_fwd_asc.py#L230) If `save_for_backward`
* [L235](kernels/tk/engram/engram_gate_fwd_asc.py#L235) If `has_value_norm and task_head_group == 0`

## T03

[`get_engram_grad_w_reduce_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_grad_w_reduce_asc.py#L12) · 单个部分和，四头，hidden 按 128 对齐。

value 梯度、多个部分和、dtype、偶数核限制

|实参|base|small|branch|
|---|---|---|---|
|hidden_size|`2048`|`128`|`—`|
|num_partials|`2`|`1`|`—`|
|hc_mult|`4`|`4`|`—`|
|has_value_norm|`False`|`False`|`—`|
|dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T03.json) · [生成代码](evidence/a5/T03.asc) · grad_weight_hidden, grad_weight_embed
* [small](evidence/small/T03.json) · [生成代码](evidence/small/T03.asc) · 与 base 的 ASC 不同 · grad_weight_hidden, grad_weight_embed

静态条件共 10 项。

* [L23](kernels/tk/engram/engram_grad_w_reduce_asc.py#L23) Assert `dtype in (T.bfloat16, T.float32)`
* [L24](kernels/tk/engram/engram_grad_w_reduce_asc.py#L24) Assert `hidden_size % (vec_size * heads_per_task) == 0`
* [L25](kernels/tk/engram/engram_grad_w_reduce_asc.py#L25) Assert `hc_mult == 4`
* [L26](kernels/tk/engram/engram_grad_w_reduce_asc.py#L26) Assert `num_vec_cores % 2 == 0`
* [L50](kernels/tk/engram/engram_grad_w_reduce_asc.py#L50) If `has_value_norm`
* [L71](kernels/tk/engram/engram_grad_w_reduce_asc.py#L71) If `has_value_norm`
* [L82](kernels/tk/engram/engram_grad_w_reduce_asc.py#L82) If `has_value_norm`
* [L92](kernels/tk/engram/engram_grad_w_reduce_asc.py#L92) If `has_value_norm`
* [L108](kernels/tk/engram/engram_grad_w_reduce_asc.py#L108) If `has_value_norm`
* [L118](kernels/tk/engram/engram_grad_w_reduce_asc.py#L118) If `has_value_norm`

## T04

[`get_engram_hash_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_hash_asc.py#L23) · 单 token，保留三元组和两级词表。

图像 mask 返回 -1、倒数加速、非零 token 取模

|实参|base|small|branch|
|---|---|---|---|
|max_ngram_size|`3`|`3`|`3`|
|num_ngram_layers|`2`|`2`|`2`|
|num_embed_table_per_ngram|`2`|`2`|`2`|
|has_reciprocal|`False`|`False`|`False`|
|has_image_token_mask|`False`|`False`|`True`|
|num_vec_cores|`56`|`56`|`56`|

* [base](evidence/a5/T04.json) · [生成代码](evidence/a5/T04.asc) · output
* [small](evidence/small/T04.json) · [生成代码](evidence/small/T04.asc) · 与 base 的 ASC 相同 · output
* [branch](evidence/branch/T04.json) · [生成代码](evidence/branch/T04.asc) · 与 small 的 ASC 不同 · output

静态条件共 4 项。

* [L60](kernels/tk/engram/engram_hash_asc.py#L60) If `has_reciprocal`
* [L76](kernels/tk/engram/engram_hash_asc.py#L76) If `has_image_token_mask`
* [L87](kernels/tk/engram/engram_hash_asc.py#L87) If `has_image_token_mask`
* [L117](kernels/tk/engram/engram_hash_asc.py#L117) If `has_image_token_mask`

## T05

[`get_engram_sinkhorn_momentum_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_asc.py#L7) · 单行，alignment 取允许的 128/256 中较小者。

Nesterov、梯度和动量类型

|实参|base|small|branch|
|---|---|---|---|
|grad_dtype|`dtype('float32')`|`dtype('float32')`|`dtype('float32')`|
|momentum_dtype|`dtype('float32')`|`dtype('float32')`|`dtype('float32')`|
|nesterov|`False`|`False`|`True`|
|beta1|`0.9`|`0.9`|`0.9`|
|alignment|`128`|`128`|`128`|
|num_vec_cores|`56`|`56`|`56`|

* [base](evidence/a5/T05.json) · [生成代码](evidence/a5/T05.asc) · momentum_buffer, sinkhorn_input
* [small](evidence/small/T05.json) · [生成代码](evidence/small/T05.asc) · 与 base 的 ASC 相同 · momentum_buffer, sinkhorn_input
* [branch](evidence/branch/T05.json) · [生成代码](evidence/branch/T05.asc) · 与 small 的 ASC 不同 · momentum_buffer, sinkhorn_input

静态条件共 5 项。

* [L17](kernels/tk/engram/engram_sinkhorn_asc.py#L17) Assert `alignment in (128, 256)`
* [L62](kernels/tk/engram/engram_sinkhorn_asc.py#L62) If `grad_is_bf16`
* [L66](kernels/tk/engram/engram_sinkhorn_asc.py#L66) If `momentum_is_bf16`
* [L73](kernels/tk/engram/engram_sinkhorn_asc.py#L73) If `momentum_is_bf16`
* [L78](kernels/tk/engram/engram_sinkhorn_asc.py#L78) If `nesterov`

## T06

[`get_engram_sinkhorn_step_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_asc.py#L90) · 一行，最小两个 64 元素累加段。

128/256、完整批次和行尾

|实参|base|small|branch|
|---|---|---|---|
|head_dim|`1024`|`128`|`—`|
|eps|`1e-06`|`1e-06`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T06.json) · [生成代码](evidence/a5/T06.asc) · row_norm
* [small](evidence/small/T06.json) · [生成代码](evidence/small/T06.asc) · 与 base 的 ASC 不同 · row_norm

静态条件共 3 项。

* [L97](kernels/tk/engram/engram_sinkhorn_asc.py#L97) IfExp `head_dim % 256 == 0`
* [L98](kernels/tk/engram/engram_sinkhorn_asc.py#L98) Assert `head_dim % (vec_size * num_accs) == 0`
* [L153](kernels/tk/engram/engram_sinkhorn_asc.py#L153) If `num_accs == 4`

## T07

[`get_engram_sinkhorn_step_reduce_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_asc.py#L184) · 一个部分和，head_dim=128。

多部分和、两路或四路累加

|实参|base|small|branch|
|---|---|---|---|
|head_dim|`1024`|`128`|`—`|
|num_partials|`2`|`1`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T07.json) · [生成代码](evidence/a5/T07.asc) · col_sumsq
* [small](evidence/small/T07.json) · [生成代码](evidence/small/T07.asc) · 与 base 的 ASC 不同 · col_sumsq

静态条件共 2 项。

* [L191](kernels/tk/engram/engram_sinkhorn_asc.py#L191) IfExp `head_dim % 256 == 0`
* [L193](kernels/tk/engram/engram_sinkhorn_asc.py#L193) Assert `head_dim % blk_d == 0`

## T08

[`get_engram_sinkhorn_finalize_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/engram/engram_sinkhorn_asc.py#L229) · 单行，head_dim=128。

两路或四路累加、alpha、零范数

|实参|base|small|branch|
|---|---|---|---|
|head_dim|`1024`|`128`|`—`|
|eps|`1e-06`|`1e-06`|`—`|
|alpha|`1.0`|`1.0`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T08.json) · [生成代码](evidence/a5/T08.asc) · out
* [small](evidence/small/T08.json) · [生成代码](evidence/small/T08.asc) · 与 base 的 ASC 不同 · out

静态条件共 3 项。

* [L237](kernels/tk/engram/engram_sinkhorn_asc.py#L237) IfExp `head_dim % 256 == 0`
* [L238](kernels/tk/engram/engram_sinkhorn_asc.py#L238) Assert `head_dim % (vec_size * num_accs) == 0`
* [L283](kernels/tk/engram/engram_sinkhorn_asc.py#L283) If `num_accs == 4`

## T09

[`expand_to_mhc_fwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/expand_asc.py#L8) · 四路广播，128 个 BF16 为一个寄存器。

BF16/FP32、跨 hidden 分块

|实参|base|small|branch|
|---|---|---|---|
|x_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|h_blk|`512`|`128`|`—`|
|num_stages|`2`|`2`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T09.json) · [生成代码](evidence/a5/T09.asc) · 1
* [small](evidence/small/T09.json) · [生成代码](evidence/small/T09.asc) · 与 base 的 ASC 不同 · 1

静态条件共 1 项。

* [L10](kernels/tk/mhc/expand_asc.py#L10) Assert `x_dtype in (T.bfloat16, T.float32)`

## T10

[`expand_to_mhc_bwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/expand_asc.py#L45) · 四路归约，保留 BF16 向量块。

BF16/FP32、不同展开倍数

|实参|base|small|branch|
|---|---|---|---|
|x_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|h_blk|`512`|`128`|`—`|
|num_stages|`2`|`2`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T10.json) · [生成代码](evidence/a5/T10.asc) · 1
* [small](evidence/small/T10.json) · [生成代码](evidence/small/T10.asc) · 与 base 的 ASC 不同 · 1

静态条件共 1 项。

* [L47](kernels/tk/mhc/expand_asc.py#L47) Assert `x_dtype in (T.bfloat16, T.float32)`

## T11

[`mhc_head_compute_mix_fwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/head_compute_mix_asc.py#L6) · 保留原 64 行 tile，缩小实际 token 数。

边界判断、不同 mhc_mult

|实参|base|small|branch|
|---|---|---|---|
|mhc_pre_eps|`1e-06`|`1e-06`|`—`|
|token_block_size|`64`|`64`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T11.json) · [生成代码](evidence/a5/T11.asc) · 3
* [small](evidence/small/T11.json) · [生成代码](evidence/small/T11.asc) · 与 base 的 ASC 相同 · 3

静态条件共 1 项。

* [L39](kernels/tk/mhc/head_compute_mix_asc.py#L39) If `token < num_tokens`

## T12

[`mhc_head_compute_mix_bwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/head_compute_mix_asc.py#L43) · 保留每核梯度缓冲，缩小实际 token 数。

有效与尾部线程、多 token 归约

|实参|base|small|branch|
|---|---|---|---|
|token_block_size|`64`|`64`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T12.json) · [生成代码](evidence/a5/T12.asc) · 4
* [small](evidence/small/T12.json) · [生成代码](evidence/small/T12.asc) · 与 base 的 ASC 相同 · 4

静态条件共 1 项。

* [L84](kernels/tk/mhc/head_compute_mix_asc.py#L84) If `i < num_tokens`

## T13

[`mhc_multilayer_recompute_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/multilayer_recompute_asc.py#L13) · 一层重算，保留输入与重算输出的指针表。

多层循环、BF16/FP32、分块

|实参|base|small|branch|
|---|---|---|---|
|x_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|h_blk|`512`|`128`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T13.json) · [生成代码](evidence/a5/T13.asc) · ptr5, ptr7, ptr6
* [small](evidence/small/T13.json) · [生成代码](evidence/small/T13.asc) · 与 base 的 ASC 不同 · ptr5, ptr7, ptr6

静态条件共 2 项。

* [L26](kernels/tk/mhc/multilayer_recompute_asc.py#L26) Assert `x_dtype in (T.bfloat16, T.float32)`
* [L124](kernels/tk/mhc/multilayer_recompute_asc.py#L124) If `num_layers > num_post_layers`

## T14

[`mhc_fn_normw_merge_fwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/norm_fn_asc.py#L13) · hidden_block 须为 128 倍数且整除 hidden。

多个分块、流水深度

|实参|base|small|branch|
|---|---|---|---|
|mhc_mult3|`24`|`24`|`—`|
|hidden_block|`256`|`128`|`—`|
|num_stages|`3`|`3`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T14.json) · [生成代码](evidence/a5/T14.asc) · 2
* [small](evidence/small/T14.json) · [生成代码](evidence/small/T14.asc) · 与 base 的 ASC 不同 · 2

静态条件共 2 项。

* [L30](kernels/tk/mhc/norm_fn_asc.py#L30) Assert `hidden % hidden_block == 0`
* [L31](kernels/tk/mhc/norm_fn_asc.py#L31) Assert `hidden_block % 128 == 0`

## T15

[`mhc_fn_normw_merge_bwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/norm_fn_asc.py#L68) · 保留 24 路和单个 128 列块。

梯度累加、跨块，512 列失败见 NOTES

|实参|base|small|branch|
|---|---|---|---|
|mhc_mult3|`24`|`24`|`—`|
|hidden_block|`128`|`128`|`—`|
|num_stages|`3`|`3`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T15.json) · [生成代码](evidence/a5/T15.asc) · 3, 4
* [small](evidence/small/T15.json) · [生成代码](evidence/small/T15.asc) · 与 base 的 ASC 不同 · 3, 4

静态条件共 2 项。

* [L89](kernels/tk/mhc/norm_fn_asc.py#L89) Assert `hidden % hidden_block == 0`
* [L90](kernels/tk/mhc/norm_fn_asc.py#L90) Assert `hidden_block % 128 == 0`

## T16

[`mhc_reduce_partials_and_rmsnorm_fwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/norm_fn_asc.py#L163) · 保留两路 split 和 24 列，tile=8 满足 24×8 是 64 的倍数 的对齐要求。

单 RMS 组，各 split_chunk、尾块

|实参|base|small|branch|
|---|---|---|---|
|token_block|`8`|`8`|`—`|
|rms_group_size|`512`|`512`|`—`|
|rms_eps|`1e-06`|`1e-06`|`—`|
|n_splits|`2`|`2`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T16.json) · [生成代码](evidence/a5/T16.asc) · 2, 3
* [small](evidence/small/T16.json) · [生成代码](evidence/small/T16.asc) · 与 base 的 ASC 相同 · 2, 3

静态条件共 6 项。

* [L158](kernels/tk/mhc/norm_fn_asc.py#L158) If `split_chunk <= max_chunk and n_splits % split_chunk == 0`
* [L181](kernels/tk/mhc/norm_fn_asc.py#L181) Assert `n_rms_group == 1`
* [L182](kernels/tk/mhc/norm_fn_asc.py#L182) Assert `mhc_mult3 == _COMPACT_REDUCE_MHC_MULT3`
* [L190](kernels/tk/mhc/norm_fn_asc.py#L190) Assert `1 <= token_block <= 64 and token_block * mhc_mult3 % 64 == 0`
* [L194](kernels/tk/mhc/norm_fn_asc.py#L194) IfExp `token_block == 64`
* [L200](kernels/tk/mhc/norm_fn_asc.py#L200) Assert `n_splits % split_chunk == 0`

## T17

[`mhc_reduce_partials_and_rmsnorm_bwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/norm_fn_asc.py#L310) · 单 RMS 组，24 列映射 32 lanes。

列尾掩码、组大小、平方和为零

|实参|base|small|branch|
|---|---|---|---|
|rms_group_size|`512`|`512`|`—`|
|rms_eps|`1e-06`|`1e-06`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T17.json) · [生成代码](evidence/a5/T17.asc) · 3
* [small](evidence/small/T17.json) · [生成代码](evidence/small/T17.asc) · 与 base 的 ASC 相同 · 3

静态条件共 2 项。

* [L326](kernels/tk/mhc/norm_fn_asc.py#L326) Assert `n_rms_group == 1`
* [L327](kernels/tk/mhc/norm_fn_asc.py#L327) Assert `mhc_mult3 <= 32`

## T18

[`mhc_post_fwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/post_asc.py#L9) · 四路混合，单个 128 列块。

BF16/FP32、多 hidden 块

|实参|base|small|branch|
|---|---|---|---|
|x_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|h_blk|`512`|`128`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T18.json) · [生成代码](evidence/a5/T18.asc) · 4
* [small](evidence/small/T18.json) · [生成代码](evidence/small/T18.asc) · 与 base 的 ASC 不同 · 4

静态条件共 1 项。

* [L25](kernels/tk/mhc/post_asc.py#L25) Assert `x_dtype in (T.bfloat16, T.float32)`

## T19

[`mhc_post_bwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/post_asc.py#L87) · 四路混合，保留四个返回值。

BF16/FP32、多个分块、梯度归约

|实参|base|small|branch|
|---|---|---|---|
|x_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|h_blk|`512`|`128`|`—`|
|num_stages|`2`|`2`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T19.json) · [生成代码](evidence/a5/T19.asc) · return0, return1, return2, return3
* [small](evidence/small/T19.json) · [生成代码](evidence/small/T19.asc) · 与 base 的 ASC 不同 · return0, return1, return2, return3

静态条件共 1 项。

* [L96](kernels/tk/mhc/post_asc.py#L96) Assert `x_dtype in (T.bfloat16, T.float32)`

## T20

[`mhc_pre_apply_mix_fwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_apply_mix_asc.py#L9) · 四路乘加，单个 128 列块。

不同 dtype、多个分块

|实参|base|small|branch|
|---|---|---|---|
|x_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|h_blk|`512`|`128`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T20.json) · [生成代码](evidence/a5/T20.asc) · 2
* [small](evidence/small/T20.json) · [生成代码](evidence/small/T20.asc) · 与 base 的 ASC 不同 · 2

静态条件共 1 项。

* [L12](kernels/tk/mhc/pre_apply_mix_asc.py#L12) Assert `x_dtype in (T.bfloat16, T.float32)`

## T21

[`mhc_pre_apply_mix_bwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_apply_mix_asc.py#L53) · 保留原非零残差梯度的累加。

不同 dtype、分块和流水

|实参|base|small|branch|
|---|---|---|---|
|x_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|h_blk|`512`|`128`|`—`|
|num_stages|`2`|`2`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T21.json) · [生成代码](evidence/a5/T21.asc) · 3
* [small](evidence/small/T21.json) · [生成代码](evidence/small/T21.asc) · 与 base 的 ASC 不同 · 3

静态条件共 1 项。

* [L60](kernels/tk/mhc/pre_apply_mix_asc.py#L60) Assert `x_dtype in (T.bfloat16, T.float32)`

## T22

[`mhc_pre_big_fuse_fwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_big_fuse_asc.py#L52) · 保留 16 行编译 tile，逻辑 token 单独缩小，h_blk=256，两个 split。

8 行 tile 曾精度失败，另测 split 数、Sinkhorn 次数和类型

|实参|base|small|branch|
|---|---|---|---|
|x_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|rms_eps|`1e-06`|`1e-06`|`—`|
|mhc_pre_eps|`1e-06`|`1e-06`|`—`|
|mhc_sinkhorn_eps|`1e-06`|`1e-06`|`—`|
|mhc_post_mult_value|`2.0`|`2.0`|`—`|
|sinkhorn_repeat|`4`|`4`|`—`|
|h_blk|`256`|`256`|`—`|
|n_splits|`2`|`2`|`—`|
|token_block|`16`|`16`|`—`|
|num_stages|`4`|`4`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T22.json) · [生成代码](evidence/a5/T22.asc) · 5, 6, 7
* [small](evidence/small/T22.json) · [生成代码](evidence/small/T22.asc) · 与 base 的 ASC 不同 · 5, 6, 7

静态条件共 6 项。

* [L33](kernels/tk/mhc/pre_big_fuse_asc.py#L33) If `chunk <= max_chunk and n_splits % chunk == 0`
* [L86](kernels/tk/mhc/pre_big_fuse_asc.py#L86) Assert `mhc3 == 24`
* [L87](kernels/tk/mhc/pre_big_fuse_asc.py#L87) Assert `x_dtype in (T.bfloat16, T.float32)`
* [L88](kernels/tk/mhc/pre_big_fuse_asc.py#L88) Assert `h_blk % _VEC == 0 and hidden % h_blk == 0`
* [L106](kernels/tk/mhc/pre_big_fuse_asc.py#L106) Assert `tb * mhc3 % _VEC == 0`
* [L190](kernels/tk/mhc/pre_big_fuse_asc.py#L190) If `chunk_idx == n_partial_chunks - 1`

## T23

[`mhc_pre_split_mixes_fwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_split_mixes_asc.py#L11) · 通用四路，保留 24 列与 4/4/16 分段。

通用 mhc、dtype 和尾块，对照 T24

|实参|base|small|branch|
|---|---|---|---|
|mhc_post_mult_value|`2.0`|`2.0`|`—`|
|mhc_pre_eps|`1e-06`|`1e-06`|`—`|
|token_block_size|`64`|`64`|`—`|
|num_stages|`2`|`2`|`—`|
|dtype|`dtype('float32')`|`dtype('float32')`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T23.json) · [生成代码](evidence/a5/T23.asc) · 3, 4, 5
* [small](evidence/small/T23.json) · [生成代码](evidence/small/T23.asc) · 与 base 的 ASC 相同 · 3, 4, 5

静态条件共 6 项。

* [L49](kernels/tk/mhc/pre_split_mixes_asc.py#L49) If `i < num_tokens`
* [L54](kernels/tk/mhc/pre_split_mixes_asc.py#L54) If `i < num_tokens`
* [L61](kernels/tk/mhc/pre_split_mixes_asc.py#L61) If `i < num_tokens`
* [L66](kernels/tk/mhc/pre_split_mixes_asc.py#L66) If `i < num_tokens`
* [L73](kernels/tk/mhc/pre_split_mixes_asc.py#L73) If `i < num_tokens`
* [L80](kernels/tk/mhc/pre_split_mixes_asc.py#L80) If `i < num_tokens`

## T24

[`mhc_pre_split_mixes_fwd_simd_mhc4_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_split_mixes_asc.py#L90) · 专用四路，保留 24 列输入。

SIMD 完整 tile 和尾部，对照 T23

|实参|base|small|branch|
|---|---|---|---|
|mhc_post_mult_value|`2.0`|`2.0`|`—`|
|mhc_pre_eps|`1e-06`|`1e-06`|`—`|
|token_block_size|`64`|`64`|`—`|
|num_stages|`2`|`2`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T24.json) · [生成代码](evidence/a5/T24.asc) · 3, 4, 5
* [small](evidence/small/T24.json) · [生成代码](evidence/small/T24.asc) · 与 base 的 ASC 相同 · 3, 4, 5

静态条件共 0 项。


## T25

[`mhc_pre_split_mixes_bwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_split_mixes_asc.py#L198) · 通用四路，保留已验证的 tile=8。

其他 tile 失败见 NOTES，另测不同 mhc

|实参|base|small|branch|
|---|---|---|---|
|mhc_post_mult_value|`2.0`|`2.0`|`—`|
|token_block_size|`8`|`8`|`—`|
|dtype|`dtype('float32')`|`dtype('float32')`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T25.json) · [生成代码](evidence/a5/T25.asc) · 7
* [small](evidence/small/T25.json) · [生成代码](evidence/small/T25.asc) · 与 base 的 ASC 相同 · 7

静态条件共 8 项。

* [L251](kernels/tk/mhc/pre_split_mixes_asc.py#L251) If `i < num_tokens`
* [L253](kernels/tk/mhc/pre_split_mixes_asc.py#L253) If `j < mhc_mult`
* [L256](kernels/tk/mhc/pre_split_mixes_asc.py#L256) If `j >= mhc_mult and j < mhc_mult * 2`
* [L259](kernels/tk/mhc/pre_split_mixes_asc.py#L259) If `j >= mhc_mult * 2`
* [L264](kernels/tk/mhc/pre_split_mixes_asc.py#L264) If `i < num_tokens`
* [L266](kernels/tk/mhc/pre_split_mixes_asc.py#L266) If `j < mhc_mult`
* [L270](kernels/tk/mhc/pre_split_mixes_asc.py#L270) If `j >= mhc_mult and j < mhc_mult * 2`
* [L274](kernels/tk/mhc/pre_split_mixes_asc.py#L274) If `j >= mhc_mult * 2`

## T26

[`mhc_pre_split_mixes_bwd_mhc4_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/pre_split_mixes_asc.py#L289) · 专用四路，保留每核梯度缓冲。

尾部掩码和多 tile 累加，对照 T25

|实参|base|small|branch|
|---|---|---|---|
|mhc_post_mult_value|`2.0`|`2.0`|`—`|
|token_block_size|`64`|`64`|`—`|
|num_stages|`2`|`2`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T26.json) · [生成代码](evidence/a5/T26.asc) · 7
* [small](evidence/small/T26.json) · [生成代码](evidence/small/T26.asc) · 与 base 的 ASC 相同 · 7

静态条件共 0 项。


## T27

[`mhc_sinkhorn_fwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/sinkhorn_asc.py#L28) · 保留 4×4 矩阵，tile=4。

不同迭代次数、整块和尾块

|实参|base|small|branch|
|---|---|---|---|
|repeat|`4`|`4`|`—`|
|eps|`1e-06`|`1e-06`|`—`|
|token_block_size|`4`|`4`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T27.json) · [生成代码](evidence/a5/T27.asc) · 1
* [small](evidence/small/T27.json) · [生成代码](evidence/small/T27.asc) · 与 base 的 ASC 相同 · 1

静态条件共 0 项。


## T28

[`mhc_sinkhorn_bwd_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/sinkhorn_asc.py#L170) · 保留 4×4 矩阵，tile=8。

不同迭代次数、尾块、反向重放

|实参|base|small|branch|
|---|---|---|---|
|repeat|`4`|`4`|`—`|
|eps|`1e-06`|`1e-06`|`—`|
|token_block_size|`8`|`8`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T28.json) · [生成代码](evidence/a5/T28.asc) · 2
* [small](evidence/small/T28.json) · [生成代码](evidence/small/T28.asc) · 与 base 的 ASC 相同 · 2

静态条件共 1 项。

* [L345](kernels/tk/mhc/sinkhorn_asc.py#L345) If `inv_step % 2 == 0`

## T29

[`get_moe_topk_gate_backward_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/moe_topk_gate_backward_asc.py#L10) · 单 token 单序列，保留 top4 和选中外的专家。

aux 梯度开关、mask、不同缩放

|实参|base|small|branch|
|---|---|---|---|
|num_topk|`4`|`4`|`—`|
|num_routed_experts|`128`|`128`|`—`|
|aux_exists|`False`|`False`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T29.json) · [生成代码](evidence/a5/T29.asc) · grad_logits
* [small](evidence/small/T29.json) · [生成代码](evidence/small/T29.asc) · 与 base 的 ASC 相同 · grad_logits

静态条件共 8 项。

* [L22](kernels/tk/moe/moe_topk_gate_backward_asc.py#L22) Assert `num_topk <= max_num_topk`
* [L26](kernels/tk/moe/moe_topk_gate_backward_asc.py#L26) If `num_aligned_experts <= 256 or (not aux_exists and num_aligned_experts <= 384)`
* [L60](kernels/tk/moe/moe_topk_gate_backward_asc.py#L60) If `aux_exists`
* [L80](kernels/tk/moe/moe_topk_gate_backward_asc.py#L80) If `aux_exists`
* [L127](kernels/tk/moe/moe_topk_gate_backward_asc.py#L127) If `not aux_exists`
* [L132](kernels/tk/moe/moe_topk_gate_backward_asc.py#L132) If `aux_exists`
* [L140](kernels/tk/moe/moe_topk_gate_backward_asc.py#L140) If `row >= boundary`
* [L148](kernels/tk/moe/moe_topk_gate_backward_asc.py#L148) If `not experts_aligned`

## T30

[`get_moe_topk_gate_forward_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/moe_topk_gate_forward_asc.py#L14) · 单 token 保留 128 专家选 4。

掩码、强制随机与固定路由、bias、图像、逻辑物理映射、共享和重复专家、scores

|实参|base|small|branch|
|---|---|---|---|
|num_topk|`4`|`4`|`4`|
|num_routed_experts|`128`|`128`|`128`|
|num_shared_experts|`0`|`0`|`0`|
|num_duplicate_experts|`1`|`1`|`1`|
|mask_exists|`False`|`False`|`True`|
|fix_routing_mask_exists|`False`|`False`|`False`|
|unmapped_topk_idx_exists|`False`|`False`|`False`|
|to_physical_map_exists|`False`|`False`|`False`|
|bias_exists|`False`|`False`|`False`|
|image_token_mask_exists|`False`|`False`|`False`|
|force_random_exists|`False`|`False`|`False`|
|scores_exists|`False`|`False`|`True`|
|num_vec_cores|`56`|`56`|`56`|

* [base](evidence/a5/T30.json) · [生成代码](evidence/a5/T30.asc) · topk_idx (set)
* [small](evidence/small/T30.json) · [生成代码](evidence/small/T30.asc) · 与 base 的 ASC 相同 · topk_idx (set)
* [branch](evidence/branch/T30.json) · [生成代码](evidence/branch/T30.asc) · 与 small 的 ASC 不同 · topk_idx (set)

静态条件共 62 项。

* [L38](kernels/tk/moe/moe_topk_gate_forward_asc.py#L38) If `num_aligned_experts <= 256`
* [L43](kernels/tk/moe/moe_topk_gate_forward_asc.py#L43) Assert `num_topk <= max_num_topk`
* [L44](kernels/tk/moe/moe_topk_gate_forward_asc.py#L44) Assert `num_physical_topk <= warp_size`
* [L89](kernels/tk/moe/moe_topk_gate_forward_asc.py#L89) If `mask_exists`
* [L91](kernels/tk/moe/moe_topk_gate_forward_asc.py#L91) If `force_random_exists`
* [L93](kernels/tk/moe/moe_topk_gate_forward_asc.py#L93) If `fix_routing_mask_exists`
* [L95](kernels/tk/moe/moe_topk_gate_forward_asc.py#L95) If `image_token_mask_exists`
* [L97](kernels/tk/moe/moe_topk_gate_forward_asc.py#L97) If `unmapped_topk_idx_exists`
* [L102](kernels/tk/moe/moe_topk_gate_forward_asc.py#L102) If `to_physical_map_exists`
* [L105](kernels/tk/moe/moe_topk_gate_forward_asc.py#L105) If `force_random_exists`
* [L113](kernels/tk/moe/moe_topk_gate_forward_asc.py#L113) If `bias_exists`
* [L115](kernels/tk/moe/moe_topk_gate_forward_asc.py#L115) If `image_token_mask_exists`
* [L119](kernels/tk/moe/moe_topk_gate_forward_asc.py#L119) If `image_token_mask_exists`
* [L128](kernels/tk/moe/moe_topk_gate_forward_asc.py#L128) If `mask_exists`
* [L130](kernels/tk/moe/moe_topk_gate_forward_asc.py#L130) If `force_random_exists`
* [L132](kernels/tk/moe/moe_topk_gate_forward_asc.py#L132) If `fix_routing_mask_exists`
* [L135](kernels/tk/moe/moe_topk_gate_forward_asc.py#L135) If `image_token_mask_exists`
* [L142](kernels/tk/moe/moe_topk_gate_forward_asc.py#L142) If `fix_routing_mask_exists`
* [L146](kernels/tk/moe/moe_topk_gate_forward_asc.py#L146) If `mask_exists`
* [L148](kernels/tk/moe/moe_topk_gate_forward_asc.py#L148) If `force_random_exists`
* [L151](kernels/tk/moe/moe_topk_gate_forward_asc.py#L151) If `image_token_mask_exists`
* [L152](kernels/tk/moe/moe_topk_gate_forward_asc.py#L152) if_then_else `image_token_mask_ub[row]`
* [L153](kernels/tk/moe/moe_topk_gate_forward_asc.py#L153) If `fix_routing_mask_exists`
* [L154](kernels/tk/moe/moe_topk_gate_forward_asc.py#L154) If `active and fix_routing_mask_ub[row]`
* [L159](kernels/tk/moe/moe_topk_gate_forward_asc.py#L159) IfExp `fix_routing_mask_exists`
* [L162](kernels/tk/moe/moe_topk_gate_forward_asc.py#L162) If `not experts_aligned`
* [L169](kernels/tk/moe/moe_topk_gate_forward_asc.py#L169) If `not experts_aligned`
* [L173](kernels/tk/moe/moe_topk_gate_forward_asc.py#L173) If `bias_exists or image_token_mask_exists`
* [L175](kernels/tk/moe/moe_topk_gate_forward_asc.py#L175) If `not experts_aligned`
* [L185](kernels/tk/moe/moe_topk_gate_forward_asc.py#L185) If `mask_exists`
* [L189](kernels/tk/moe/moe_topk_gate_forward_asc.py#L189) If `force_random_exists`
* [L191](kernels/tk/moe/moe_topk_gate_forward_asc.py#L191) If `fix_routing_mask_exists`
* [L196](kernels/tk/moe/moe_topk_gate_forward_asc.py#L196) If `active`
* [L197](kernels/tk/moe/moe_topk_gate_forward_asc.py#L197) If `is_force_random_token`
* [L201](kernels/tk/moe/moe_topk_gate_forward_asc.py#L201) If `lane_idx < num_physical_topk`
* [L208](kernels/tk/moe/moe_topk_gate_forward_asc.py#L208) if_then_else `rand_topk_idx_tmp_var == min_topk_idx`
* [L209](kernels/tk/moe/moe_topk_gate_forward_asc.py#L209) If `topk_idx_var == -1`
* [L210](kernels/tk/moe/moe_topk_gate_forward_asc.py#L210) If `rand_topk_idx_tmp_var >= min_topk_idx and min_lane_idx < lane_idx`
* [L212](kernels/tk/moe/moe_topk_gate_forward_asc.py#L212) If `min_lane_idx == lane_idx`
* [L216](kernels/tk/moe/moe_topk_gate_forward_asc.py#L216) If `use_fixed`
* [L217](kernels/tk/moe/moe_topk_gate_forward_asc.py#L217) If `lane_idx < num_topk`
* [L227](kernels/tk/moe/moe_topk_gate_forward_asc.py#L227) if_then_else `scores_local[i] > max_score`
* [L231](kernels/tk/moe/moe_topk_gate_forward_asc.py#L231) if_then_else `max_score == global_max`
* [L233](kernels/tk/moe/moe_topk_gate_forward_asc.py#L233) If `lane_idx == j`
* [L236](kernels/tk/moe/moe_topk_gate_forward_asc.py#L236) if_then_else `winner_idx == i * warp_size + lane_idx`
* [L237](kernels/tk/moe/moe_topk_gate_forward_asc.py#L237) If `lane_idx < num_topk`
* [L249](kernels/tk/moe/moe_topk_gate_forward_asc.py#L249) if_then_else `residual < residual_prev`
* [L251](kernels/tk/moe/moe_topk_gate_forward_asc.py#L251) if_then_else `residual_next < min_residual`
* [L252](kernels/tk/moe/moe_topk_gate_forward_asc.py#L252) if_then_else `quotient == 0.0`
* [L253](kernels/tk/moe/moe_topk_gate_forward_asc.py#L253) if_then_else `lane_idx < num_topk`
* [L254](kernels/tk/moe/moe_topk_gate_forward_asc.py#L254) If `lane_idx >= num_topk`
* [L256](kernels/tk/moe/moe_topk_gate_forward_asc.py#L256) If `to_physical_map_exists`
* [L257](kernels/tk/moe/moe_topk_gate_forward_asc.py#L257) If `lane_idx < num_physical_topk`
* [L260](kernels/tk/moe/moe_topk_gate_forward_asc.py#L260) If `num_duplicate_experts > 1`
* [L263](kernels/tk/moe/moe_topk_gate_forward_asc.py#L263) If `lane_idx < num_physical_topk`
* [L265](kernels/tk/moe/moe_topk_gate_forward_asc.py#L265) if_then_else `active`
* [L267](kernels/tk/moe/moe_topk_gate_forward_asc.py#L267) If `unmapped_topk_idx_exists`
* [L268](kernels/tk/moe/moe_topk_gate_forward_asc.py#L268) If `lane_idx < num_topk`
* [L270](kernels/tk/moe/moe_topk_gate_forward_asc.py#L270) if_then_else `unmapped < 0`
* [L273](kernels/tk/moe/moe_topk_gate_forward_asc.py#L273) If `unmapped_topk_idx_exists`
* [L275](kernels/tk/moe/moe_topk_gate_forward_asc.py#L275) If `scores_exists`
* [L279](kernels/tk/moe/moe_topk_gate_forward_asc.py#L279) device_assert `invalid_logits_ub[0] == 0`

## T31

[`get_normalize_weight_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/normalize_weight_asc.py#L6) · 单行保留 top4，使归一化非平凡。

不同 topk、极小分母、尾行

|实参|base|small|branch|
|---|---|---|---|
|num_topk|`4`|`4`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T31.json) · [生成代码](evidence/a5/T31.asc) · denominator, normalized_weights
* [small](evidence/small/T31.json) · [生成代码](evidence/small/T31.asc) · 与 base 的 ASC 相同 · denominator, normalized_weights

静态条件共 0 项。


## T32

[`get_topk_gate_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/moe/topk_gate_asc.py#L9) · 单行保留两个 64 列向量用于比较。

专家尾部、多组归约、并列分数

|实参|base|small|branch|
|---|---|---|---|
|num_experts|`128`|`128`|`—`|
|num_topk|`4`|`4`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T32.json) · [生成代码](evidence/a5/T32.asc) · topk_idx
* [small](evidence/small/T32.json) · [生成代码](evidence/small/T32.asc) · 与 base 的 ASC 相同 · topk_idx

静态条件共 6 项。

* [L48](kernels/tk/moe/topk_gate_asc.py#L48) If `row < num_tokens`
* [L71](kernels/tk/moe/topk_gate_asc.py#L71) If `(j + 1) * vector_length > num_experts`
* [L78](kernels/tk/moe/topk_gate_asc.py#L78) If `num_groups == 1`
* [L86](kernels/tk/moe/topk_gate_asc.py#L86) If `(i + 1) * vector_length > num_experts`
* [L99](kernels/tk/moe/topk_gate_asc.py#L99) If `i % (2 << level) == 0 and i + (1 << level) < num_vregs_per_group`
* [L149](kernels/tk/moe/topk_gate_asc.py#L149) device_assert `invalid_logits_ub[0] == 0`

## T33

[`get_batched_transpose_weight_sf_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/batched_transpose_weight_sf_asc.py#L9) · 一组权重，32×32 一格，双字节配对打包。

完整与尾块、多权重多组、非法 scale 断言

|实参|base|small|branch|
|---|---|---|---|
|block_size|`32`|`32`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T33.json) · [生成代码](evidence/a5/T33.asc) · ptr1, ptr2
* [small](evidence/small/T33.json) · [生成代码](evidence/small/T33.asc) · 与 base 的 ASC 相同 · ptr1, ptr2

静态条件共 7 项。

* [L11](kernels/tk/quant/batched_transpose_weight_sf_asc.py#L11) Assert `block_size == 32`
* [L16](kernels/tk/quant/batched_transpose_weight_sf_asc.py#L16) Assert `pack_factor == 2`
* [L77](kernels/tk/quant/batched_transpose_weight_sf_asc.py#L77) While `weight_idx + 1 < num_weights`
* [L78](kernels/tk/quant/batched_transpose_weight_sf_asc.py#L78) If `num_blocks[weight_idx + 1] > task_id`
* [L83](kernels/tk/quant/batched_transpose_weight_sf_asc.py#L83) assume `0 <= block_idx`
* [L87](kernels/tk/quant/batched_transpose_weight_sf_asc.py#L87) assume `n > 0 and k > 0`
* [L115](kernels/tk/quant/batched_transpose_weight_sf_asc.py#L115) device_assert `invalid_sf_bits_ub[0] == 0`

## T34

[`get_cast_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/cast_asc.py#L9) · n 必须是 n_hint 的倍数，保留 n_hint=256。

源码声明 stochastic_rounding 但函数体未读取，检查 hash 与尾块

|实参|base|small|branch|
|---|---|---|---|
|in_dtype|`dtype('float32')`|`dtype('float32')`|`—`|
|out_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|stochastic_rounding|`True`|`True`|`—`|
|n_hint|`256`|`256`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T34.json) · [生成代码](evidence/a5/T34.asc) · y
* [small](evidence/small/T34.json) · [生成代码](evidence/small/T34.asc) · 与 base 的 ASC 相同 · y

静态条件共 3 项。

* [L69](kernels/tk/quant/cast_asc.py#L69) If `back_len > 0`
* [L72](kernels/tk/quant/cast_asc.py#L72) If `back_len > 0`
* [L83](kernels/tk/quant/cast_asc.py#L83) assume `n % n_hint == 0`

## T35

[`get_cast_back_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/cast_back_asc.py#L13) · 单 token 保留四个通道 scale。

sf_block 三种方向、FP4/FP8、打包和列主序

|实参|base|small|branch|
|---|---|---|---|
|hidden|`1024`|`128`|`—`|
|in_config|`CastInputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(1, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False)`|`CastInputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(1, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False)`|`—`|
|out_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T35.json) · [生成代码](evidence/a5/T35.asc) · out
* [small](evidence/small/T35.json) · [生成代码](evidence/small/T35.asc) · 与 base 的 ASC 不同 · out

静态条件共 36 项。

* [L21](kernels/tk/quant/cast_back_asc.py#L21) IfExp `in_config.use_packed_ue8m0`
* [L22](kernels/tk/quant/cast_back_asc.py#L22) Assert `(num_per_tokens, num_per_channels) in ((1, 32), (32, 1), (32, 32))`
* [L23](kernels/tk/quant/cast_back_asc.py#L23) Assert `not ((num_per_tokens, num_per_channels) == (32, 1) and in_config.use_tma_aligned_col_major_sf)`
* [L25](kernels/tk/quant/cast_back_asc.py#L25) IfExp `in_config.dtype == T.float4_e2m1fn`
* [L26](kernels/tk/quant/cast_back_asc.py#L26) IfExp `num_per_tokens == 1`
* [L26](kernels/tk/quant/cast_back_asc.py#L26) IfExp `out_dtype == T.float32`
* [L29](kernels/tk/quant/cast_back_asc.py#L29) IfExp `num_per_tokens == 1 and out_dtype != T.float32`
* [L30](kernels/tk/quant/cast_back_asc.py#L30) IfExp `num_per_tokens == 1`
* [L35](kernels/tk/quant/cast_back_asc.py#L35) If `num_per_tokens > 1`
* [L37](kernels/tk/quant/cast_back_asc.py#L37) If `use_e2b_scale`
* [L48](kernels/tk/quant/cast_back_asc.py#L48) IfExp `in_config.use_packed_ue8m0`
* [L53](kernels/tk/quant/cast_back_asc.py#L53) IfExp `in_config.use_packed_ue8m0`
* [L60](kernels/tk/quant/cast_back_asc.py#L60) IfExp `keep_unpacked_col_major`
* [L61](kernels/tk/quant/cast_back_asc.py#L61) If `not in_config.use_packed_ue8m0`
* [L66](kernels/tk/quant/cast_back_asc.py#L66) If `num_per_channels == 1`
* [L68](kernels/tk/quant/cast_back_asc.py#L68) If `in_config.use_tma_aligned_col_major_sf`
* [L71](kernels/tk/quant/cast_back_asc.py#L71) IfExp `in_config.use_packed_ue8m0`
* [L73](kernels/tk/quant/cast_back_asc.py#L73) If `in_config.use_packed_ue8m0`
* [L75](kernels/tk/quant/cast_back_asc.py#L75) If `use_e2b_scale`
* [L76](kernels/tk/quant/cast_back_asc.py#L76) Assert `num_sf_rows * num_sf_cols % 128 == 0`
* [L87](kernels/tk/quant/cast_back_asc.py#L87) If `in_config.use_tma_aligned_col_major_sf`
* [L97](kernels/tk/quant/cast_back_asc.py#L97) If `num_per_channels == 1`
* [L114](kernels/tk/quant/cast_back_asc.py#L114) If `use_lazy_packed_scale`
* [L116](kernels/tk/quant/cast_back_asc.py#L116) IfExp `in_config.use_tma_aligned_col_major_sf`
* [L122](kernels/tk/quant/cast_back_asc.py#L122) If `num_per_channels == 1`
* [L124](kernels/tk/quant/cast_back_asc.py#L124) If `keep_unpacked_col_major`
* [L134](kernels/tk/quant/cast_back_asc.py#L134) If `out_dtype == T.float32`
* [L143](kernels/tk/quant/cast_back_asc.py#L143) IfExp `num_per_channels == 32`
* [L144](kernels/tk/quant/cast_back_asc.py#L144) IfExp `use_lazy_packed_scale and num_per_channels == 32`
* [L145](kernels/tk/quant/cast_back_asc.py#L145) IfExp `use_lazy_packed_scale`
* [L146](kernels/tk/quant/cast_back_asc.py#L146) If `use_e2b_scale`
* [L156](kernels/tk/quant/cast_back_asc.py#L156) If `in_config.dtype == T.float4_e2m1fn`
* [L189](kernels/tk/quant/cast_back_asc.py#L189) IfExp `use_lazy_packed_scale`
* [L190](kernels/tk/quant/cast_back_asc.py#L190) IfExp `use_e2b_scale`
* [L190](kernels/tk/quant/cast_back_asc.py#L190) IfExp `use_lazy_packed_scale`
* [L193](kernels/tk/quant/cast_back_asc.py#L193) IfExp `in_config.use_packed_ue8m0 and (not use_lazy_packed_scale)`

## T36

[`get_norm_backward_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/norm_backward_asc.py#L11) · 单 token 单 RMS 组，保留 128 列。

权重及其梯度、残差梯度、重算、累加、输入输出类型

|实参|base|small|branch|
|---|---|---|---|
|hidden|`1024`|`128`|`128`|
|rms_group_size|`1024`|`128`|`128`|
|with_weight|`True`|`True`|`False`|
|with_residual_out_grad|`False`|`False`|`False`|
|weight_grad_initialized|`False`|`False`|`False`|
|out_scale|`1.0`|`1.0`|`1.0`|
|x_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`dtype('bfloat16')`|
|out_grad_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`dtype('bfloat16')`|
|x_grad_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`dtype('bfloat16')`|
|weight_dtype|`dtype('float32')`|`dtype('float32')`|`dtype('float32')`|
|weight_grad_dtype|`dtype('float32')`|`dtype('float32')`|`dtype('float32')`|
|num_vec_cores|`56`|`56`|`56`|
|do_recompute|`False`|`False`|`False`|
|with_weight_grad|`True`|`True`|`False`|

* [base](evidence/a5/T36.json) · [生成代码](evidence/a5/T36.asc) · x_grad
* [small](evidence/small/T36.json) · [生成代码](evidence/small/T36.asc) · 与 base 的 ASC 不同 · x_grad
* [branch](evidence/branch/T36.json) · [生成代码](evidence/branch/T36.asc) · 与 small 的 ASC 不同 · x_grad

静态条件共 50 项。

* [L30](kernels/tk/quant/norm_backward_asc.py#L30) IfExp `hidden > num_vec_cores * vec_size`
* [L33](kernels/tk/quant/norm_backward_asc.py#L33) IfExp `io_is_x`
* [L34](kernels/tk/quant/norm_backward_asc.py#L34) IfExp `io_is_x`
* [L38](kernels/tk/quant/norm_backward_asc.py#L38) If `with_residual_out_grad`
* [L40](kernels/tk/quant/norm_backward_asc.py#L40) If `not reuse_input`
* [L42](kernels/tk/quant/norm_backward_asc.py#L42) If `do_recompute and (not with_residual_out_grad)`
* [L47](kernels/tk/quant/norm_backward_asc.py#L47) If `num_rms_groups % block_g`
* [L53](kernels/tk/quant/norm_backward_asc.py#L53) IfExp `with_weight`
* [L54](kernels/tk/quant/norm_backward_asc.py#L54) If `fixed_bytes + staged_row_bytes + sum(row_bytes[:2]) + 3 * align(block_g, vec_size) * T.float32.bytes <= ub_bytes`
* [L60](kernels/tk/quant/norm_backward_asc.py#L60) IfExp `num_group_blocks == 1`
* [L61](kernels/tk/quant/norm_backward_asc.py#L61) While `block_m > 1 and num_stages * block_m * staged_row_bytes + (num_stages + 1) * align(block_m * block_g, vec_size) * T.float32.bytes > ub_bytes - fixed_bytes`
* [L70](kernels/tk/quant/norm_backward_asc.py#L70) Assert `spare_bytes >= 0`
* [L75](kernels/tk/quant/norm_backward_asc.py#L75) If `spare_bytes >= tile_bytes`
* [L96](kernels/tk/quant/norm_backward_asc.py#L96) If `not with_weight and out_scale != 1.0`
* [L98](kernels/tk/quant/norm_backward_asc.py#L98) If `with_weight`
* [L119](kernels/tk/quant/norm_backward_asc.py#L119) If `with_weight`
* [L121](kernels/tk/quant/norm_backward_asc.py#L121) If `with_weight_grad`
* [L128](kernels/tk/quant/norm_backward_asc.py#L128) If `not with_weight and out_scale != 1.0`
* [L130](kernels/tk/quant/norm_backward_asc.py#L130) If `with_weight_grad`
* [L131](kernels/tk/quant/norm_backward_asc.py#L131) IfExp `out_scale != 1.0`
* [L134](kernels/tk/quant/norm_backward_asc.py#L134) If `with_weight`
* [L140](kernels/tk/quant/norm_backward_asc.py#L140) If `with_residual_out_grad`
* [L143](kernels/tk/quant/norm_backward_asc.py#L143) If `do_recompute`
* [L145](kernels/tk/quant/norm_backward_asc.py#L145) If `with_weight`
* [L147](kernels/tk/quant/norm_backward_asc.py#L147) If `out_scale != 1.0`
* [L151](kernels/tk/quant/norm_backward_asc.py#L151) If `with_weight_grad`
* [L162](kernels/tk/quant/norm_backward_asc.py#L162) If `weight_grad_initialized`
* [L164](kernels/tk/quant/norm_backward_asc.py#L164) IfExp `weight_grad_dtype == T.bfloat16`
* [L165](kernels/tk/quant/norm_backward_asc.py#L165) IfExp `weight_grad_dtype == T.bfloat16`
* [L182](kernels/tk/quant/norm_backward_asc.py#L182) IfExp `io_is_x`
* [L183](kernels/tk/quant/norm_backward_asc.py#L183) IfExp `io_is_x`
* [L184](kernels/tk/quant/norm_backward_asc.py#L184) If `reuse_input`
* [L196](kernels/tk/quant/norm_backward_asc.py#L196) If `with_residual_out_grad`
* [L198](kernels/tk/quant/norm_backward_asc.py#L198) If `not reuse_input`
* [L200](kernels/tk/quant/norm_backward_asc.py#L200) If `do_recompute and (not with_residual_out_grad)`
* [L203](kernels/tk/quant/norm_backward_asc.py#L203) IfExp `io_is_x`
* [L204](kernels/tk/quant/norm_backward_asc.py#L204) IfExp `io_is_x`
* [L208](kernels/tk/quant/norm_backward_asc.py#L208) If `with_weight`
* [L210](kernels/tk/quant/norm_backward_asc.py#L210) IfExp `weight_dtype != T.float32`
* [L212](kernels/tk/quant/norm_backward_asc.py#L212) If `weight_dtype != T.float32 or out_scale != 1.0`
* [L217](kernels/tk/quant/norm_backward_asc.py#L217) If `out_scale != 1.0`
* [L221](kernels/tk/quant/norm_backward_asc.py#L221) If `with_weight_grad`
* [L227](kernels/tk/quant/norm_backward_asc.py#L227) If `token_start < num_tokens`
* [L232](kernels/tk/quant/norm_backward_asc.py#L232) If `versions[1] == depth`
* [L234](kernels/tk/quant/norm_backward_asc.py#L234) If `versions[0] == depth`
* [L238](kernels/tk/quant/norm_backward_asc.py#L238) If `with_residual_out_grad`
* [L252](kernels/tk/quant/norm_backward_asc.py#L252) If `do_recompute`
* [L254](kernels/tk/quant/norm_backward_asc.py#L254) If `with_weight_grad`
* [L256](kernels/tk/quant/norm_backward_asc.py#L256) If `with_weight_grad`
* [L263](kernels/tk/quant/norm_backward_asc.py#L263) If `weight_grad_initialized`

## T37

[`get_norm_forward_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/norm_forward_asc.py#L33) · 单 batch 单 token，保留 128 列。

权重、残差、BF16 和 rstd 输出、量化布局

|实参|base|small|branch|
|---|---|---|---|
|with_out_bf16|`True`|`True`|`False`|
|with_rstd|`True`|`True`|`True`|
|hidden|`1024`|`128`|`128`|
|rms_group_size|`1024`|`128`|`128`|
|with_weight|`True`|`True`|`False`|
|with_residual|`False`|`False`|`False`|
|eps|`1e-06`|`1e-06`|`1e-06`|
|out_scale|`1.0`|`1.0`|`1.0`|
|x_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`dtype('bfloat16')`|
|weight_dtype|`dtype('float32')`|`dtype('float32')`|`dtype('float32')`|
|out_config|`CastOutputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(1, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=True, clamp_min_value=0.0001)`|`CastOutputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(1, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=True, clamp_min_value=0.0001)`|`CastOutputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(1, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=True, clamp_min_value=0.0001)`|
|num_vec_cores|`56`|`56`|`56`|

* [base](evidence/a5/T37.json) · [生成代码](evidence/a5/T37.asc) · rstd
* [small](evidence/small/T37.json) · [生成代码](evidence/small/T37.asc) · 与 base 的 ASC 不同 · rstd
* [branch](evidence/branch/T37.json) · [生成代码](evidence/branch/T37.asc) · 与 small 的 ASC 不同 · rstd

静态条件共 57 项。

* [L17](kernels/tk/quant/norm_forward_asc.py#L17) If `src.dtype == T.bfloat16`
* [L25](kernels/tk/quant/norm_forward_asc.py#L25) If `dst0.dtype == T.bfloat16`
* [L48](kernels/tk/quant/norm_forward_asc.py#L48) IfExp `out_config.with_sf`
* [L58](kernels/tk/quant/norm_forward_asc.py#L58) IfExp `out_config.with_sf`
* [L73](kernels/tk/quant/norm_forward_asc.py#L73) IfExp `out_config.use_packed_ue8m0`
* [L81](kernels/tk/quant/norm_forward_asc.py#L81) IfExp `transpose_sf`
* [L83](kernels/tk/quant/norm_forward_asc.py#L83) IfExp `transpose_sf`
* [L86](kernels/tk/quant/norm_forward_asc.py#L86) IfExp `not with_rstd`
* [L88](kernels/tk/quant/norm_forward_asc.py#L88) IfExp `transpose_sf`
* [L89](kernels/tk/quant/norm_forward_asc.py#L89) IfExp `with_rstd`
* [L96](kernels/tk/quant/norm_forward_asc.py#L96) IfExp `out_config.with_sf`
* [L97](kernels/tk/quant/norm_forward_asc.py#L97) IfExp `out_config.with_sf and (not transpose_sf)`
* [L100](kernels/tk/quant/norm_forward_asc.py#L100) IfExp `with_weight`
* [L102](kernels/tk/quant/norm_forward_asc.py#L102) IfExp `out_config.with_sf`
* [L103](kernels/tk/quant/norm_forward_asc.py#L103) IfExp `transpose_sf`
* [L104](kernels/tk/quant/norm_forward_asc.py#L104) IfExp `transpose_sf`
* [L105](kernels/tk/quant/norm_forward_asc.py#L105) IfExp `transpose_sf`
* [L112](kernels/tk/quant/norm_forward_asc.py#L112) If `reuse_input`
* [L114](kernels/tk/quant/norm_forward_asc.py#L114) Assert `num_stages > 0`
* [L131](kernels/tk/quant/norm_forward_asc.py#L131) IfExp `out_config.with_sf`
* [L151](kernels/tk/quant/norm_forward_asc.py#L151) If `col < rms_group_size`
* [L154](kernels/tk/quant/norm_forward_asc.py#L154) If `with_residual`
* [L157](kernels/tk/quant/norm_forward_asc.py#L157) IfExp `x_dtype == T.bfloat16`
* [L158](kernels/tk/quant/norm_forward_asc.py#L158) If `rms_group_size <= reduction_cols`
* [L162](kernels/tk/quant/norm_forward_asc.py#L162) If `x_ub.dtype == T.bfloat16`
* [L164](kernels/tk/quant/norm_forward_asc.py#L164) If `rms_group_size <= reduction_cols`
* [L177](kernels/tk/quant/norm_forward_asc.py#L177) If `with_weight`
* [L179](kernels/tk/quant/norm_forward_asc.py#L179) If `out_scale != 1.0`
* [L185](kernels/tk/quant/norm_forward_asc.py#L185) If `with_weight`
* [L187](kernels/tk/quant/norm_forward_asc.py#L187) If `out_scale != 1.0`
* [L193](kernels/tk/quant/norm_forward_asc.py#L193) IfExp `use_bf16_quant`
* [L200](kernels/tk/quant/norm_forward_asc.py#L200) If `x_dtype == T.bfloat16`
* [L223](kernels/tk/quant/norm_forward_asc.py#L223) If `use_bf16_quant`
* [L227](kernels/tk/quant/norm_forward_asc.py#L227) If `out_config.use_packed_ue8m0`
* [L232](kernels/tk/quant/norm_forward_asc.py#L232) If `use_bf16_quant`
* [L257](kernels/tk/quant/norm_forward_asc.py#L257) If `with_out_bf16 and x_dtype != T.bfloat16`
* [L275](kernels/tk/quant/norm_forward_asc.py#L275) IfExp `reuse_input`
* [L284](kernels/tk/quant/norm_forward_asc.py#L284) If `transpose_sf`
* [L301](kernels/tk/quant/norm_forward_asc.py#L301) IfExp `transpose_sf`
* [L306](kernels/tk/quant/norm_forward_asc.py#L306) If `transpose_sf`
* [L320](kernels/tk/quant/norm_forward_asc.py#L320) If `with_weight`
* [L327](kernels/tk/quant/norm_forward_asc.py#L327) If `token_start < num_tokens`
* [L329](kernels/tk/quant/norm_forward_asc.py#L329) If `with_residual`
* [L332](kernels/tk/quant/norm_forward_asc.py#L332) If `block_k != block_k_aligned`
* [L334](kernels/tk/quant/norm_forward_asc.py#L334) If `with_residual`
* [L336](kernels/tk/quant/norm_forward_asc.py#L336) If `out_config.with_sf and (not reuse_input)`
* [L338](kernels/tk/quant/norm_forward_asc.py#L338) IfExp `with_rstd`
* [L348](kernels/tk/quant/norm_forward_asc.py#L348) If `with_rstd and rstds_per_tile % vec_size != 0`
* [L356](kernels/tk/quant/norm_forward_asc.py#L356) IfExp `with_residual`
* [L357](kernels/tk/quant/norm_forward_asc.py#L357) If `out_config.with_sf`
* [L364](kernels/tk/quant/norm_forward_asc.py#L364) IfExp `transpose_sf`
* [L366](kernels/tk/quant/norm_forward_asc.py#L366) IfExp `out_config.with_sf`
* [L367](kernels/tk/quant/norm_forward_asc.py#L367) If `out_config.with_sf and (not transpose_sf)`
* [L369](kernels/tk/quant/norm_forward_asc.py#L369) If `with_out_bf16`
* [L371](kernels/tk/quant/norm_forward_asc.py#L371) If `with_residual`
* [L373](kernels/tk/quant/norm_forward_asc.py#L373) If `transpose_sf`
* [L384](kernels/tk/quant/norm_forward_asc.py#L384) If `with_rstd`

## T38

[`get_per_block_cast_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/per_block_cast_asc.py#L13) · 按 num_tokens//32 计完整块，保留 32 行。

sf_only/cast_only、FP4/FP8、scale 打包

|实参|base|small|branch|
|---|---|---|---|
|hidden|`1024`|`128`|`—`|
|in_config|`CastInputConfig(torch_dtype=torch.bfloat16, sf_block=(1, 1), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False)`|`CastInputConfig(torch_dtype=torch.bfloat16, sf_block=(1, 1), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False)`|`—`|
|out_config|`CastOutputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(32, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=True, clamp_min_value=0.0001)`|`CastOutputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(32, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=True, clamp_min_value=0.0001)`|`—`|
|sf_only|`False`|`False`|`—`|
|cast_only|`False`|`False`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T38.json) · [生成代码](evidence/a5/T38.asc) · invariant: E4M3 reconstruction
* [small](evidence/small/T38.json) · [生成代码](evidence/small/T38.asc) · 与 base 的 ASC 不同 · invariant: E4M3 reconstruction

静态条件共 30 项。

* [L23](kernels/tk/quant/per_block_cast_asc.py#L23) Assert `(num_per_tokens, num_per_channels) == (32, 32)`
* [L24](kernels/tk/quant/per_block_cast_asc.py#L24) Assert `out_config.dtype in (T.float4_e2m1fn, T.float8_e4m3fn)`
* [L26](kernels/tk/quant/per_block_cast_asc.py#L26) IfExp `in_config.dtype == T.float32`
* [L33](kernels/tk/quant/per_block_cast_asc.py#L33) Assert `num_sf_cols_per_block % pack_factor == 0`
* [L35](kernels/tk/quant/per_block_cast_asc.py#L35) IfExp `out_config.use_packed_ue8m0`
* [L36](kernels/tk/quant/per_block_cast_asc.py#L36) IfExp `out_config.use_packed_ue8m0`
* [L38](kernels/tk/quant/per_block_cast_asc.py#L38) IfExp `out_config.use_tma_aligned_col_major_sf and out_config.use_packed_ue8m0`
* [L48](kernels/tk/quant/per_block_cast_asc.py#L48) If `round_odd`
* [L60](kernels/tk/quant/per_block_cast_asc.py#L60) If `out_config.use_packed_ue8m0`
* [L63](kernels/tk/quant/per_block_cast_asc.py#L63) If `out_config.use_tma_aligned_col_major_sf`
* [L67](kernels/tk/quant/per_block_cast_asc.py#L67) If `out_config.use_tma_aligned_col_major_sf`
* [L93](kernels/tk/quant/per_block_cast_asc.py#L93) If `cast_only`
* [L96](kernels/tk/quant/per_block_cast_asc.py#L96) If `out_config.round_sf`
* [L104](kernels/tk/quant/per_block_cast_asc.py#L104) If `in_config.dtype == T.bfloat16`
* [L122](kernels/tk/quant/per_block_cast_asc.py#L122) If `in_config.dtype == T.bfloat16 and out_config.round_sf`
* [L125](kernels/tk/quant/per_block_cast_asc.py#L125) If `not sf_only`
* [L127](kernels/tk/quant/per_block_cast_asc.py#L127) If `in_config.dtype == T.bfloat16 and out_config.round_sf`
* [L129](kernels/tk/quant/per_block_cast_asc.py#L129) If `out_config.dtype == T.float8_e4m3fn`
* [L134](kernels/tk/quant/per_block_cast_asc.py#L134) If `in_config.dtype == T.bfloat16`
* [L143](kernels/tk/quant/per_block_cast_asc.py#L143) If `out_config.dtype == T.float4_e2m1fn`
* [L146](kernels/tk/quant/per_block_cast_asc.py#L146) If `out_config.dtype == T.float4_e2m1fn`
* [L160](kernels/tk/quant/per_block_cast_asc.py#L160) IfExp `out_config.use_packed_ue8m0`
* [L161](kernels/tk/quant/per_block_cast_asc.py#L161) If `out_config.use_tma_aligned_col_major_sf`
* [L163](kernels/tk/quant/per_block_cast_asc.py#L163) IfExp `out_config.use_packed_ue8m0`
* [L170](kernels/tk/quant/per_block_cast_asc.py#L170) If `not sf_only`
* [L188](kernels/tk/quant/per_block_cast_asc.py#L188) If `cast_only`
* [L191](kernels/tk/quant/per_block_cast_asc.py#L191) If `not sf_only`
* [L194](kernels/tk/quant/per_block_cast_asc.py#L194) If `not cast_only`
* [L195](kernels/tk/quant/per_block_cast_asc.py#L195) If `out_config.use_packed_ue8m0`
* [L199](kernels/tk/quant/per_block_cast_asc.py#L199) If `out_config.use_tma_aligned_col_major_sf`

## T39

[`get_per_block_cast_lossless_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/per_block_cast_lossless_asc.py#L49) · 32 行完整块，hidden 按 128 对齐。

FP4 到 FP8，输入输出 scale 方向、打包

|实参|base|small|branch|
|---|---|---|---|
|hidden|`1024`|`128`|`—`|
|in_config|`CastInputConfig(torch_dtype=torch.int8, sf_block=(1, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False)`|`CastInputConfig(torch_dtype=torch.int8, sf_block=(1, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False)`|`—`|
|out_config|`CastOutputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(32, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=True, clamp_min_value=0.0001)`|`CastOutputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(32, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=True, clamp_min_value=0.0001)`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T39.json) · [生成代码](evidence/a5/T39.asc) · invariant: E4M3 reconstruction
* [small](evidence/small/T39.json) · [生成代码](evidence/small/T39.asc) · 与 base 的 ASC 不同 · invariant: E4M3 reconstruction

静态条件共 27 项。

* [L24](kernels/tk/quant/per_block_cast_lossless_asc.py#L24) If `config.use_packed_ue8m0`
* [L56](kernels/tk/quant/per_block_cast_lossless_asc.py#L56) Assert `in_config.dtype == T.float4_e2m1fn and out_config.dtype == T.float8_e4m3fn`
* [L57](kernels/tk/quant/per_block_cast_lossless_asc.py#L57) Assert `in_config.sf_block == (1, 32) and out_config.sf_block == (32, 32)`
* [L58](kernels/tk/quant/per_block_cast_lossless_asc.py#L58) Assert `out_config.round_sf`
* [L59](kernels/tk/quant/per_block_cast_lossless_asc.py#L59) Assert `not in_config.use_tma_aligned_col_major_sf or in_config.use_packed_ue8m0`
* [L60](kernels/tk/quant/per_block_cast_lossless_asc.py#L60) Assert `not out_config.use_tma_aligned_col_major_sf or out_config.use_packed_ue8m0`
* [L61](kernels/tk/quant/per_block_cast_lossless_asc.py#L61) Assert `hidden % 128 == 0`
* [L69](kernels/tk/quant/per_block_cast_lossless_asc.py#L69) Assert `vec_size * num_per_channels >= block_k`
* [L75](kernels/tk/quant/per_block_cast_lossless_asc.py#L75) If `in_config.use_tma_aligned_col_major_sf`
* [L79](kernels/tk/quant/per_block_cast_lossless_asc.py#L79) If `out_config.use_tma_aligned_col_major_sf`
* [L92](kernels/tk/quant/per_block_cast_lossless_asc.py#L92) If `in_config.use_tma_aligned_col_major_sf`
* [L96](kernels/tk/quant/per_block_cast_lossless_asc.py#L96) If `out_config.use_tma_aligned_col_major_sf`
* [L103](kernels/tk/quant/per_block_cast_lossless_asc.py#L103) If `in_config.use_tma_aligned_col_major_sf`
* [L105](kernels/tk/quant/per_block_cast_lossless_asc.py#L105) If `sf_dtype == T.uint16`
* [L109](kernels/tk/quant/per_block_cast_lossless_asc.py#L109) If `sf_dtype == T.uint16`
* [L115](kernels/tk/quant/per_block_cast_lossless_asc.py#L115) If `in_config.use_tma_aligned_col_major_sf`
* [L131](kernels/tk/quant/per_block_cast_lossless_asc.py#L131) If `in_config.use_tma_aligned_col_major_sf`
* [L133](kernels/tk/quant/per_block_cast_lossless_asc.py#L133) If `in_config.use_packed_ue8m0`
* [L156](kernels/tk/quant/per_block_cast_lossless_asc.py#L156) If `out_sf_dtype == T.uint16`
* [L163](kernels/tk/quant/per_block_cast_lossless_asc.py#L163) If `out_config.use_tma_aligned_col_major_sf`
* [L167](kernels/tk/quant/per_block_cast_lossless_asc.py#L167) If `out_sf_dtype == T.uint16`
* [L178](kernels/tk/quant/per_block_cast_lossless_asc.py#L178) If `block_k == 128`
* [L189](kernels/tk/quant/per_block_cast_lossless_asc.py#L189) If `block_k == 128`
* [L195](kernels/tk/quant/per_block_cast_lossless_asc.py#L195) If `block_k == 256`
* [L220](kernels/tk/quant/per_block_cast_lossless_asc.py#L220) IfExp `block_k == 128`
* [L256](kernels/tk/quant/per_block_cast_lossless_asc.py#L256) If `out_config.use_tma_aligned_col_major_sf`
* [L260](kernels/tk/quant/per_block_cast_lossless_asc.py#L260) device_assert `invalid_exp_ub[0] == 0`

## T40

[`get_per_channel_cast_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/per_channel_cast_asc.py#L13) · 32 行一个通道量化组，block_k 按 128 对齐。

输入 scale、输出布局、完整与尾组

|实参|base|small|branch|
|---|---|---|---|
|hidden|`1024`|`128`|`—`|
|in_config|`CastInputConfig(torch_dtype=torch.bfloat16, sf_block=(1, 1), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False)`|`CastInputConfig(torch_dtype=torch.bfloat16, sf_block=(1, 1), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False)`|`—`|
|out_config|`CastOutputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(32, 1), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=True, clamp_min_value=0.0001)`|`CastOutputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(32, 1), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=True, clamp_min_value=0.0001)`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T40.json) · [生成代码](evidence/a5/T40.asc) · invariant: E4M3 reconstruction
* [small](evidence/small/T40.json) · [生成代码](evidence/small/T40.asc) · 与 base 的 ASC 不同 · invariant: E4M3 reconstruction

静态条件共 53 项。

* [L21](kernels/tk/quant/per_channel_cast_asc.py#L21) Assert `num_per_tokens == 32`
* [L22](kernels/tk/quant/per_channel_cast_asc.py#L22) If `in_config.with_sf`
* [L24](kernels/tk/quant/per_channel_cast_asc.py#L24) Assert `num_per_channels == 32`
* [L26](kernels/tk/quant/per_channel_cast_asc.py#L26) Assert `in_config.dtype in (T.bfloat16, T.float32)`
* [L29](kernels/tk/quant/per_channel_cast_asc.py#L29) Assert `out_config.clamp_min_value >= quant_max * 2 ** (-126)`
* [L36](kernels/tk/quant/per_channel_cast_asc.py#L36) IfExp `use_large_block`
* [L38](kernels/tk/quant/per_channel_cast_asc.py#L38) IfExp `in_config.dtype == T.float32`
* [L41](kernels/tk/quant/per_channel_cast_asc.py#L41) Assert `block_m % num_per_tokens == 0`
* [L44](kernels/tk/quant/per_channel_cast_asc.py#L44) Assert `block_k % 128 == 0`
* [L48](kernels/tk/quant/per_channel_cast_asc.py#L48) Assert `pack_factor == 2`
* [L49](kernels/tk/quant/per_channel_cast_asc.py#L49) If `in_config.with_sf`
* [L50](kernels/tk/quant/per_channel_cast_asc.py#L50) IfExp `in_config.use_packed_ue8m0`
* [L51](kernels/tk/quant/per_channel_cast_asc.py#L51) IfExp `out_config.use_packed_ue8m0`
* [L62](kernels/tk/quant/per_channel_cast_asc.py#L62) If `packed_col_major_sf`
* [L64](kernels/tk/quant/per_channel_cast_asc.py#L64) IfExp `in_config.with_sf`
* [L65](kernels/tk/quant/per_channel_cast_asc.py#L65) IfExp `packed_col_major_sf`
* [L66](kernels/tk/quant/per_channel_cast_asc.py#L66) IfExp `use_bf16_compute and (not use_large_block or block_k == 512)`
* [L69](kernels/tk/quant/per_channel_cast_asc.py#L69) IfExp `use_bf16_compute`
* [L71](kernels/tk/quant/per_channel_cast_asc.py#L71) If `in_config.with_sf`
* [L72](kernels/tk/quant/per_channel_cast_asc.py#L72) If `in_config.use_tma_aligned_col_major_sf`
* [L82](kernels/tk/quant/per_channel_cast_asc.py#L82) IfExp `use_bf16_compute`
* [L88](kernels/tk/quant/per_channel_cast_asc.py#L88) IfExp `out_config.use_packed_ue8m0`
* [L92](kernels/tk/quant/per_channel_cast_asc.py#L92) If `use_bf16_compute`
* [L95](kernels/tk/quant/per_channel_cast_asc.py#L95) If `in_config.with_sf`
* [L97](kernels/tk/quant/per_channel_cast_asc.py#L97) If `in_config.use_tma_aligned_col_major_sf`
* [L115](kernels/tk/quant/per_channel_cast_asc.py#L115) If `in_config.with_sf`
* [L123](kernels/tk/quant/per_channel_cast_asc.py#L123) If `use_bf16_compute`
* [L127](kernels/tk/quant/per_channel_cast_asc.py#L127) If `use_bf16_compute`
* [L130](kernels/tk/quant/per_channel_cast_asc.py#L130) If `in_config.with_sf`
* [L131](kernels/tk/quant/per_channel_cast_asc.py#L131) If `in_config.use_tma_aligned_col_major_sf`
* [L136](kernels/tk/quant/per_channel_cast_asc.py#L136) If `in_config.with_sf`
* [L154](kernels/tk/quant/per_channel_cast_asc.py#L154) If `in_config.with_sf`
* [L155](kernels/tk/quant/per_channel_cast_asc.py#L155) If `in_config.use_tma_aligned_col_major_sf`
* [L160](kernels/tk/quant/per_channel_cast_asc.py#L160) If `in_config.with_sf`
* [L161](kernels/tk/quant/per_channel_cast_asc.py#L161) If `in_config.use_tma_aligned_col_major_sf`
* [L174](kernels/tk/quant/per_channel_cast_asc.py#L174) If `use_bf16_compute`
* [L194](kernels/tk/quant/per_channel_cast_asc.py#L194) If `use_bf16_compute`
* [L195](kernels/tk/quant/per_channel_cast_asc.py#L195) IfExp `in_config.with_sf`
* [L197](kernels/tk/quant/per_channel_cast_asc.py#L197) If `in_config.with_sf`
* [L214](kernels/tk/quant/per_channel_cast_asc.py#L214) If `block_k - col >= vector_width`
* [L229](kernels/tk/quant/per_channel_cast_asc.py#L229) If `in_config.with_sf`
* [L234](kernels/tk/quant/per_channel_cast_asc.py#L234) IfExp `out_config.use_packed_ue8m0`
* [L237](kernels/tk/quant/per_channel_cast_asc.py#L237) IfExp `out_config.use_packed_ue8m0`
* [L238](kernels/tk/quant/per_channel_cast_asc.py#L238) If `out_config.use_packed_ue8m0`
* [L255](kernels/tk/quant/per_channel_cast_asc.py#L255) If `group_id < num_groups`
* [L262](kernels/tk/quant/per_channel_cast_asc.py#L262) If `num_blocks_per_group == 1 or m_block_id * block_m < num_tokens`
* [L264](kernels/tk/quant/per_channel_cast_asc.py#L264) If `in_config.with_sf`
* [L265](kernels/tk/quant/per_channel_cast_asc.py#L265) If `in_config.use_tma_aligned_col_major_sf`
* [L279](kernels/tk/quant/per_channel_cast_asc.py#L279) IfExp `in_config.with_sf`
* [L280](kernels/tk/quant/per_channel_cast_asc.py#L280) IfExp `in_config.with_sf`
* [L285](kernels/tk/quant/per_channel_cast_asc.py#L285) If `block_id_in_group == num_blocks_per_group - 1`
* [L288](kernels/tk/quant/per_channel_cast_asc.py#L288) If `out_config.use_packed_ue8m0`
* [L290](kernels/tk/quant/per_channel_cast_asc.py#L290) If `m_group_id * (block_m * num_blocks_per_group) + 2 * packed_row * num_per_tokens < num_tokens`

## T41

[`get_per_token_cast_and_cast_back_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/per_token_cast_and_cast_back_asc.py#L32) · 单 token，hidden 为 128 倍数。

每 16 或 32 通道、原地回写、BF16/FP32

|实参|base|small|branch|
|---|---|---|---|
|hidden|`1024`|`128`|`—`|
|token_stride|`1024`|`128`|`—`|
|dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|out_config|`CastOutputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(1, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=True, clamp_min_value=0.0001)`|`CastOutputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(1, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=True, clamp_min_value=0.0001)`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T41.json) · [生成代码](evidence/a5/T41.asc) · invariant: E4M3 round trip
* [small](evidence/small/T41.json) · [生成代码](evidence/small/T41.asc) · 与 base 的 ASC 不同 · invariant: E4M3 round trip

静态条件共 46 项。

* [L21](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L21) IfExp `hidden % 256 == 0`
* [L23](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L23) If `hidden % block_k != 0`
* [L28](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L28) If `ub_usage <= stage_budget`
* [L42](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L42) Assert `dtype in (T.bfloat16, T.float32)`
* [L43](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L43) Assert `(num_per_channels, out_config.use_e4m3_sf) in ((16, True), (32, False))`
* [L44](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L44) Assert `hidden % 128 == 0`
* [L48](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L48) IfExp `is_fp4_out`
* [L49](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L49) IfExp `is_fp4_out`
* [L50](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L50) IfExp `is_fp4_out`
* [L60](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L60) IfExp `use_bf16_sf`
* [L62](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L62) IfExp `use_bf16_dequant`
* [L69](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L69) IfExp `use_bf16_sf`
* [L70](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L70) IfExp `use_bf16_sf`
* [L90](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L90) If `is_bf16_in`
* [L93](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L93) IfExp `tile_k // num_per_channels == 8`
* [L94](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L94) If `num_per_channels == 16`
* [L97](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L97) If `tile_k == 256`
* [L110](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L110) If `num_per_channels == 16`
* [L135](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L135) If `block_k % tile_k`
* [L142](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L142) If `round_sf`
* [L152](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L152) If `round_sf`
* [L163](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L163) IfExp `use_bf16_dequant and out_config.clamp_min_value == quant_max * 2 ** (-9)`
* [L165](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L165) If `out_config.use_e4m3_sf`
* [L168](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L168) If `is_bf16_in`
* [L173](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L173) IfExp `is_bf16_in`
* [L177](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L177) If `use_bf16_sf`
* [L191](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L191) If `is_fp4_out`
* [L195](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L195) If `not use_bf16_dequant`
* [L201](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L201) IfExp `out_config.use_e4m3_sf`
* [L202](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L202) IfExp `out_config.use_e4m3_sf`
* [L203](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L203) If `use_bf16_dequant`
* [L206](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L206) If `use_bf16_dequant`
* [L215](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L215) If `is_fp4_out`
* [L236](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L236) If `is_bf16_in`
* [L247](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L247) If `use_bf16_dequant`
* [L251](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L251) If `is_bf16_in`
* [L290](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L290) If `use_bf16_dequant`
* [L302](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L302) If `use_bf16_sf and tile_k == 256`
* [L313](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L313) If `use_bf16_sf`
* [L322](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L322) If `is_bf16_in and tile_k == 256`
* [L327](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L327) If `round_sf`
* [L339](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L339) If `tile_k == 256`
* [L348](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L348) IfExp `use_bf16_sf`
* [L353](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L353) If `block_k % 256`
* [L365](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L365) If `not round_sf`
* [L380](kernels/tk/quant/per_token_cast_and_cast_back_asc.py#L380) If `num_per_channels == 16`

## T42

[`get_per_token_cast_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/per_token_cast_asc.py#L13) · 单 token，hidden 为 128 倍数，每 32 通道一个 scale。

small_batch、随机舍入、sf_only/cast_only、带输入 scale

|实参|base|small|branch|
|---|---|---|---|
|hidden|`1024`|`128`|`128`|
|token_stride|`1024`|`128`|`128`|
|in_config|`CastInputConfig(torch_dtype=torch.bfloat16, sf_block=(1, 1), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False)`|`CastInputConfig(torch_dtype=torch.bfloat16, sf_block=(1, 1), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False)`|`CastInputConfig(torch_dtype=torch.bfloat16, sf_block=(1, 1), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False)`|
|out_config|`CastOutputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(1, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=True, clamp_min_value=0.0001)`|`CastOutputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(1, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=True, clamp_min_value=0.0001)`|`CastOutputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(1, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=True, clamp_min_value=0.0001)`|
|sf_only|`False`|`False`|`False`|
|cast_only|`False`|`False`|`False`|
|small_batch|`False`|`False`|`True`|
|stochastic_cast|`False`|`False`|`False`|
|num_vec_cores|`56`|`56`|`56`|

* [base](evidence/a5/T42.json) · [生成代码](evidence/a5/T42.asc) · invariant: E4M3 reconstruction
* [small](evidence/small/T42.json) · [生成代码](evidence/small/T42.asc) · 与 base 的 ASC 不同 · invariant: E4M3 reconstruction
* [branch](evidence/branch/T42.json) · [生成代码](evidence/branch/T42.asc) · 与 small 的 ASC 相同 · invariant: E4M3 reconstruction

静态条件共 66 项。

* [L26](kernels/tk/quant/per_token_cast_asc.py#L26) Assert `not stochastic_cast or out_config.dtype == T.float8_e4m3fn`
* [L27](kernels/tk/quant/per_token_cast_asc.py#L27) Assert `hidden % 128 == 0`
* [L28](kernels/tk/quant/per_token_cast_asc.py#L28) Assert `num_per_channels == 32`
* [L29](kernels/tk/quant/per_token_cast_asc.py#L29) Assert `not in_config.with_sf or in_config.sf_block == (32, 32)`
* [L33](kernels/tk/quant/per_token_cast_asc.py#L33) If `not stochastic_cast and hidden % 256 == 0 and (not cast_only) and out_config.use_packed_ue8m0 and (in_config.dtype == T.bfloat16 or (in_config.with_sf and in_config.use_packed_ue8m0))`
* [L42](kernels/tk/quant/per_token_cast_asc.py#L42) If `value_dtype == T.bfloat16`
* [L43](kernels/tk/quant/per_token_cast_asc.py#L43) If `in_config.dtype == T.float8_e4m3fn`
* [L49](kernels/tk/quant/per_token_cast_asc.py#L49) If `stochastic_cast and hidden % 256 == 0 and (not (in_config.with_sf and (small_batch or in_config.dtype == T.float8_e4m3fn)))`
* [L52](kernels/tk/quant/per_token_cast_asc.py#L52) If `stochastic_cast`
* [L54](kernels/tk/quant/per_token_cast_asc.py#L54) If `in_config.with_sf`
* [L66](kernels/tk/quant/per_token_cast_asc.py#L66) IfExp `in_config.with_sf`
* [L78](kernels/tk/quant/per_token_cast_asc.py#L78) If `out_config.use_packed_ue8m0`
* [L105](kernels/tk/quant/per_token_cast_asc.py#L105) If `num_tail_values > 0`
* [L113](kernels/tk/quant/per_token_cast_asc.py#L113) If `out_config.use_packed_ue8m0`
* [L124](kernels/tk/quant/per_token_cast_asc.py#L124) If `in_config.use_packed_ue8m0`
* [L130](kernels/tk/quant/per_token_cast_asc.py#L130) If `in_config.use_packed_ue8m0`
* [L136](kernels/tk/quant/per_token_cast_asc.py#L136) If `value_dtype == T.bfloat16`
* [L139](kernels/tk/quant/per_token_cast_asc.py#L139) If `value_dtype == T.bfloat16`
* [L140](kernels/tk/quant/per_token_cast_asc.py#L140) If `in_config.dtype == T.float8_e4m3fn`
* [L148](kernels/tk/quant/per_token_cast_asc.py#L148) If `in_config.dtype == T.float8_e4m3fn`
* [L179](kernels/tk/quant/per_token_cast_asc.py#L179) If `not sf_only`
* [L188](kernels/tk/quant/per_token_cast_asc.py#L188) If `out_config.dtype == T.float4_e2m1fn`
* [L205](kernels/tk/quant/per_token_cast_asc.py#L205) If `in_config.dtype == T.bfloat16`
* [L212](kernels/tk/quant/per_token_cast_asc.py#L212) If `in_config.dtype == T.bfloat16`
* [L233](kernels/tk/quant/per_token_cast_asc.py#L233) IfExp `in_config.dtype == T.bfloat16`
* [L234](kernels/tk/quant/per_token_cast_asc.py#L234) If `cast_only`
* [L237](kernels/tk/quant/per_token_cast_asc.py#L237) IfExp `in_config.dtype == T.bfloat16`
* [L238](kernels/tk/quant/per_token_cast_asc.py#L238) If `in_config.dtype != T.bfloat16`
* [L240](kernels/tk/quant/per_token_cast_asc.py#L240) If `cast_only`
* [L248](kernels/tk/quant/per_token_cast_asc.py#L248) If `step == 128`
* [L250](kernels/tk/quant/per_token_cast_asc.py#L250) If `hidden % block_k != 0 and pid_hidden == num_hidden_tiles - 1`
* [L252](kernels/tk/quant/per_token_cast_asc.py#L252) If `cast_only`
* [L257](kernels/tk/quant/per_token_cast_asc.py#L257) If `step == 256`
* [L266](kernels/tk/quant/per_token_cast_asc.py#L266) If `step == 256`
* [L284](kernels/tk/quant/per_token_cast_asc.py#L284) If `out_config.use_packed_ue8m0`
* [L288](kernels/tk/quant/per_token_cast_asc.py#L288) If `not sf_only`
* [L290](kernels/tk/quant/per_token_cast_asc.py#L290) If `step == 256`
* [L291](kernels/tk/quant/per_token_cast_asc.py#L291) If `stochastic_cast`
* [L296](kernels/tk/quant/per_token_cast_asc.py#L296) If `stochastic_cast`
* [L307](kernels/tk/quant/per_token_cast_asc.py#L307) If `stochastic_cast`
* [L331](kernels/tk/quant/per_token_cast_asc.py#L331) If `out_config.dtype == T.float4_e2m1fn`
* [L350](kernels/tk/quant/per_token_cast_asc.py#L350) If `not sf_only`
* [L353](kernels/tk/quant/per_token_cast_asc.py#L353) If `in_config.with_sf`
* [L355](kernels/tk/quant/per_token_cast_asc.py#L355) If `in_config.use_packed_ue8m0`
* [L361](kernels/tk/quant/per_token_cast_asc.py#L361) IfExp `in_config.with_sf`
* [L363](kernels/tk/quant/per_token_cast_asc.py#L363) IfExp `out_config.use_packed_ue8m0`
* [L364](kernels/tk/quant/per_token_cast_asc.py#L364) If `out_config.use_tma_aligned_col_major_sf`
* [L366](kernels/tk/quant/per_token_cast_asc.py#L366) IfExp `out_config.use_packed_ue8m0`
* [L369](kernels/tk/quant/per_token_cast_asc.py#L369) IfExp `out_config.use_packed_ue8m0`
* [L370](kernels/tk/quant/per_token_cast_asc.py#L370) IfExp `out_config.use_packed_ue8m0`
* [L377](kernels/tk/quant/per_token_cast_asc.py#L377) If `not in_config.with_sf`
* [L378](kernels/tk/quant/per_token_cast_asc.py#L378) If `not cast_only`
* [L381](kernels/tk/quant/per_token_cast_asc.py#L381) If `out_config.use_tma_aligned_col_major_sf`
* [L385](kernels/tk/quant/per_token_cast_asc.py#L385) If `out_config.use_tma_aligned_col_major_sf`
* [L404](kernels/tk/quant/per_token_cast_asc.py#L404) If `in_config.with_sf`
* [L406](kernels/tk/quant/per_token_cast_asc.py#L406) If `in_config.use_tma_aligned_col_major_sf`
* [L407](kernels/tk/quant/per_token_cast_asc.py#L407) If `in_config.use_packed_ue8m0`
* [L420](kernels/tk/quant/per_token_cast_asc.py#L420) IfExp `in_config.use_packed_ue8m0`
* [L424](kernels/tk/quant/per_token_cast_asc.py#L424) If `cast_only`
* [L427](kernels/tk/quant/per_token_cast_asc.py#L427) If `value_dtype == T.bfloat16`
* [L430](kernels/tk/quant/per_token_cast_asc.py#L430) If `stochastic_cast or (value_dtype == T.float32 and out_config.dtype == T.float8_e4m3fn and (block_k >= 256))`
* [L436](kernels/tk/quant/per_token_cast_asc.py#L436) If `out_config.use_tma_aligned_col_major_sf`
* [L438](kernels/tk/quant/per_token_cast_asc.py#L438) If `not sf_only`
* [L440](kernels/tk/quant/per_token_cast_asc.py#L440) If `not cast_only`
* [L441](kernels/tk/quant/per_token_cast_asc.py#L441) If `out_config.use_tma_aligned_col_major_sf and out_config.use_packed_ue8m0`
* [L443](kernels/tk/quant/per_token_cast_asc.py#L443) If `out_config.use_tma_aligned_col_major_sf`

## T43

[`get_swiglu_backward_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/swiglu_backward_asc.py#L12) · 单 token 单专家，保留门和值两段。

加权、路由缩放、截断、量化梯度、重算

|实参|base|small|branch|
|---|---|---|---|
|hidden|`1024`|`128`|`—`|
|num_experts|`4`|`1`|`—`|
|alignment|`128`|`1`|`—`|
|with_weight|`False`|`False`|`—`|
|with_routed_scaling|`False`|`False`|`—`|
|use_clamp|`False`|`False`|`—`|
|x_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|act_x_grad_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|out_config|`CastOutputConfig(torch_dtype=torch.bfloat16, sf_block=(1, 1), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=False, clamp_min_value=None)`|`CastOutputConfig(torch_dtype=torch.bfloat16, sf_block=(1, 1), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=False, clamp_min_value=None)`|`—`|
|do_recompute|`False`|`False`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T43.json) · [生成代码](evidence/a5/T43.asc) · x_grad
* [small](evidence/small/T43.json) · [生成代码](evidence/small/T43.asc) · 与 base 的 ASC 不同 · x_grad

静态条件共 83 项。

* [L29](kernels/tk/quant/swiglu_backward_asc.py#L29) IfExp `with_quant`
* [L32](kernels/tk/quant/swiglu_backward_asc.py#L32) If `with_quant`
* [L33](kernels/tk/quant/swiglu_backward_asc.py#L33) Assert `x_dtype == T.float8_e4m3fn`
* [L34](kernels/tk/quant/swiglu_backward_asc.py#L34) Assert `out_config.dtype == T.float8_e4m3fn`
* [L35](kernels/tk/quant/swiglu_backward_asc.py#L35) Assert `out_config.sf_block == (1, 32)`
* [L36](kernels/tk/quant/swiglu_backward_asc.py#L36) Assert `not out_config.use_packed_ue8m0 or out_config.round_sf`
* [L38](kernels/tk/quant/swiglu_backward_asc.py#L38) Assert `x_dtype in (T.bfloat16, T.float32)`
* [L39](kernels/tk/quant/swiglu_backward_asc.py#L39) Assert `out_dtype in (T.bfloat16, T.float32)`
* [L40](kernels/tk/quant/swiglu_backward_asc.py#L40) Assert `hidden % 128 == 0`
* [L43](kernels/tk/quant/swiglu_backward_asc.py#L43) IfExp `out_config.use_packed_ue8m0`
* [L43](kernels/tk/quant/swiglu_backward_asc.py#L43) IfExp `with_quant`
* [L44](kernels/tk/quant/swiglu_backward_asc.py#L44) If `num_experts`
* [L45](kernels/tk/quant/swiglu_backward_asc.py#L45) Assert `alignment % block_m == 0`
* [L49](kernels/tk/quant/swiglu_backward_asc.py#L49) While `hidden % block_k != 0`
* [L51](kernels/tk/quant/swiglu_backward_asc.py#L51) Assert `block_k >= 128 and hidden % block_k == 0`
* [L56](kernels/tk/quant/swiglu_backward_asc.py#L56) IfExp `with_quant and out_config.use_packed_ue8m0`
* [L58](kernels/tk/quant/swiglu_backward_asc.py#L58) IfExp `with_quant`
* [L59](kernels/tk/quant/swiglu_backward_asc.py#L59) IfExp `with_quant`
* [L63](kernels/tk/quant/swiglu_backward_asc.py#L63) IfExp `with_quant`
* [L66](kernels/tk/quant/swiglu_backward_asc.py#L66) If `with_quant and out_config.use_tma_aligned_col_major_sf`
* [L67](kernels/tk/quant/swiglu_backward_asc.py#L67) IfExp `out_config.use_packed_ue8m0`
* [L68](kernels/tk/quant/swiglu_backward_asc.py#L68) IfExp `with_quant`
* [L69](kernels/tk/quant/swiglu_backward_asc.py#L69) IfExp `out_config.use_packed_ue8m0`
* [L76](kernels/tk/quant/swiglu_backward_asc.py#L76) IfExp `with_quant`
* [L77](kernels/tk/quant/swiglu_backward_asc.py#L77) IfExp `with_quant`
* [L78](kernels/tk/quant/swiglu_backward_asc.py#L78) IfExp `with_quant`
* [L159](kernels/tk/quant/swiglu_backward_asc.py#L159) If `out_config.use_packed_ue8m0`
* [L177](kernels/tk/quant/swiglu_backward_asc.py#L177) IfExp `out_config.use_packed_ue8m0`
* [L204](kernels/tk/quant/swiglu_backward_asc.py#L204) If `with_quant`
* [L216](kernels/tk/quant/swiglu_backward_asc.py#L216) If `out_config.use_packed_ue8m0`
* [L218](kernels/tk/quant/swiglu_backward_asc.py#L218) If `out_config.use_tma_aligned_col_major_sf`
* [L221](kernels/tk/quant/swiglu_backward_asc.py#L221) IfExp `out_config.use_packed_ue8m0`
* [L223](kernels/tk/quant/swiglu_backward_asc.py#L223) If `with_weight`
* [L226](kernels/tk/quant/swiglu_backward_asc.py#L226) If `do_recompute`
* [L228](kernels/tk/quant/swiglu_backward_asc.py#L228) If `num_experts`
* [L238](kernels/tk/quant/swiglu_backward_asc.py#L238) If `with_quant`
* [L253](kernels/tk/quant/swiglu_backward_asc.py#L253) If `with_quant and out_config.use_tma_aligned_col_major_sf`
* [L257](kernels/tk/quant/swiglu_backward_asc.py#L257) If `with_weight`
* [L260](kernels/tk/quant/swiglu_backward_asc.py#L260) If `do_recompute`
* [L262](kernels/tk/quant/swiglu_backward_asc.py#L262) If `num_experts`
* [L266](kernels/tk/quant/swiglu_backward_asc.py#L266) If `with_quant and out_config.use_tma_aligned_col_major_sf`
* [L268](kernels/tk/quant/swiglu_backward_asc.py#L268) If `num_experts`
* [L289](kernels/tk/quant/swiglu_backward_asc.py#L289) If `num_experts`
* [L290](kernels/tk/quant/swiglu_backward_asc.py#L290) While `expert_id < num_experts and token_base >= align(psum_ub[expert_id], alignment)`
* [L292](kernels/tk/quant/swiglu_backward_asc.py#L292) If `expert_id < num_experts`
* [L305](kernels/tk/quant/swiglu_backward_asc.py#L305) If `num_experts`
* [L309](kernels/tk/quant/swiglu_backward_asc.py#L309) If `with_weight`
* [L311](kernels/tk/quant/swiglu_backward_asc.py#L311) If `with_routed_scaling`
* [L316](kernels/tk/quant/swiglu_backward_asc.py#L316) If `with_quant`
* [L322](kernels/tk/quant/swiglu_backward_asc.py#L322) If `with_quant`
* [L333](kernels/tk/quant/swiglu_backward_asc.py#L333) If `with_weight`
* [L335](kernels/tk/quant/swiglu_backward_asc.py#L335) IfExp `hidden_block == 0`
* [L339](kernels/tk/quant/swiglu_backward_asc.py#L339) If `with_quant`
* [L346](kernels/tk/quant/swiglu_backward_asc.py#L346) If `x_dtype == T.bfloat16`
* [L352](kernels/tk/quant/swiglu_backward_asc.py#L352) If `act_x_grad_dtype == T.bfloat16`
* [L357](kernels/tk/quant/swiglu_backward_asc.py#L357) If `use_clamp`
* [L368](kernels/tk/quant/swiglu_backward_asc.py#L368) If `with_weight or do_recompute`
* [L371](kernels/tk/quant/swiglu_backward_asc.py#L371) If `with_weight`
* [L373](kernels/tk/quant/swiglu_backward_asc.py#L373) IfExp `num_experts`
* [L379](kernels/tk/quant/swiglu_backward_asc.py#L379) IfExp `use_clamp`
* [L380](kernels/tk/quant/swiglu_backward_asc.py#L380) IfExp `use_clamp`
* [L381](kernels/tk/quant/swiglu_backward_asc.py#L381) If `not with_quant`
* [L382](kernels/tk/quant/swiglu_backward_asc.py#L382) If `out_dtype == T.bfloat16`
* [L391](kernels/tk/quant/swiglu_backward_asc.py#L391) If `do_recompute`
* [L393](kernels/tk/quant/swiglu_backward_asc.py#L393) If `out_dtype == T.bfloat16`
* [L398](kernels/tk/quant/swiglu_backward_asc.py#L398) If `with_weight`
* [L400](kernels/tk/quant/swiglu_backward_asc.py#L400) If `hidden_block + 1 == num_hidden_blocks`
* [L402](kernels/tk/quant/swiglu_backward_asc.py#L402) IfExp `with_routed_scaling`
* [L407](kernels/tk/quant/swiglu_backward_asc.py#L407) If `with_quant`
* [L414](kernels/tk/quant/swiglu_backward_asc.py#L414) If `num_experts`
* [L425](kernels/tk/quant/swiglu_backward_asc.py#L425) IfExp `num_experts`
* [L426](kernels/tk/quant/swiglu_backward_asc.py#L426) IfExp `num_experts`
* [L427](kernels/tk/quant/swiglu_backward_asc.py#L427) If `out_config.use_packed_ue8m0`
* [L443](kernels/tk/quant/swiglu_backward_asc.py#L443) If `num_experts`
* [L455](kernels/tk/quant/swiglu_backward_asc.py#L455) IfExp `num_experts`
* [L456](kernels/tk/quant/swiglu_backward_asc.py#L456) IfExp `num_experts`
* [L462](kernels/tk/quant/swiglu_backward_asc.py#L462) If `with_quant`
* [L465](kernels/tk/quant/swiglu_backward_asc.py#L465) If `do_recompute`
* [L467](kernels/tk/quant/swiglu_backward_asc.py#L467) If `with_weight and hidden_block + 1 == num_hidden_blocks`
* [L470](kernels/tk/quant/swiglu_backward_asc.py#L470) If `with_quant`
* [L471](kernels/tk/quant/swiglu_backward_asc.py#L471) If `out_config.use_packed_ue8m0`
* [L472](kernels/tk/quant/swiglu_backward_asc.py#L472) If `out_config.use_tma_aligned_col_major_sf`
* [L482](kernels/tk/quant/swiglu_backward_asc.py#L482) If `out_config.use_tma_aligned_col_major_sf`

## T44

[`get_swiglu_forward_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/swiglu_forward_asc.py#L12) · 单 token 单专家，hidden 为 128 倍数。

加权、路由缩放、截断及计数、无专家前缀和、快速量化

|实参|base|small|branch|
|---|---|---|---|
|hidden|`1024`|`128`|`—`|
|num_experts|`4`|`1`|`—`|
|alignment|`128`|`1`|`—`|
|with_weight|`False`|`False`|`—`|
|with_routed_scaling|`False`|`False`|`—`|
|clamp_value|`None`|`None`|`—`|
|count_clamp|`False`|`False`|`—`|
|in_dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`—`|
|out_config|`CastOutputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(1, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=True, clamp_min_value=0.0001)`|`CastOutputConfig(torch_dtype=torch.float8_e4m3fn, sf_block=(1, 32), use_tma_aligned_col_major_sf=False, use_packed_ue8m0=False, use_e4m3_sf=False, round_sf=True, clamp_min_value=0.0001)`|`—`|
|num_vec_cores|`56`|`56`|`—`|

* [base](evidence/a5/T44.json) · [生成代码](evidence/a5/T44.asc) · invariant: E4M3 reconstruction
* [small](evidence/small/T44.json) · [生成代码](evidence/small/T44.asc) · 与 base 的 ASC 不同 · invariant: E4M3 reconstruction

静态条件共 69 项。

* [L28](kernels/tk/quant/swiglu_forward_asc.py#L28) Assert `not count_clamp or has_clamp`
* [L29](kernels/tk/quant/swiglu_forward_asc.py#L29) Assert `not with_routed_scaling or with_weight`
* [L30](kernels/tk/quant/swiglu_forward_asc.py#L30) Assert `hidden % 128 == 0`
* [L31](kernels/tk/quant/swiglu_forward_asc.py#L31) Assert `not out_config.use_tma_aligned_col_major_sf or out_config.use_packed_ue8m0`
* [L32](kernels/tk/quant/swiglu_forward_asc.py#L32) If `out_config.with_sf`
* [L33](kernels/tk/quant/swiglu_forward_asc.py#L33) Assert `out_config.sf_block == (1, 32)`
* [L35](kernels/tk/quant/swiglu_forward_asc.py#L35) IfExp `out_config.with_sf and out_config.use_tma_aligned_col_major_sf`
* [L36](kernels/tk/quant/swiglu_forward_asc.py#L36) If `has_psum`
* [L37](kernels/tk/quant/swiglu_forward_asc.py#L37) Assert `alignment % token_group == 0`
* [L45](kernels/tk/quant/swiglu_forward_asc.py#L45) IfExp `with_weight`
* [L52](kernels/tk/quant/swiglu_forward_asc.py#L52) IfExp `out_config.with_sf`
* [L78](kernels/tk/quant/swiglu_forward_asc.py#L78) If `num_full_vectors > 0`
* [L84](kernels/tk/quant/swiglu_forward_asc.py#L84) If `num_tail_values > 0`
* [L93](kernels/tk/quant/swiglu_forward_asc.py#L93) If `in_dtype == T.bfloat16`
* [L112](kernels/tk/quant/swiglu_forward_asc.py#L112) If `count_clamp`
* [L113](kernels/tk/quant/swiglu_forward_asc.py#L113) If `acc is None`
* [L117](kernels/tk/quant/swiglu_forward_asc.py#L117) If `with_certificate`
* [L122](kernels/tk/quant/swiglu_forward_asc.py#L122) If `out_config.with_sf`
* [L130](kernels/tk/quant/swiglu_forward_asc.py#L130) If `out_config.with_sf and hidden % 256 != 0`
* [L135](kernels/tk/quant/swiglu_forward_asc.py#L135) If `out_config.with_sf`
* [L140](kernels/tk/quant/swiglu_forward_asc.py#L140) If `out_config.with_sf or vector_id < num_vecs`
* [L142](kernels/tk/quant/swiglu_forward_asc.py#L142) If `out_config.with_sf`
* [L144](kernels/tk/quant/swiglu_forward_asc.py#L144) If `in_dtype == T.bfloat16`
* [L150](kernels/tk/quant/swiglu_forward_asc.py#L150) If `has_clamp`
* [L159](kernels/tk/quant/swiglu_forward_asc.py#L159) IfExp `with_weight`
* [L161](kernels/tk/quant/swiglu_forward_asc.py#L161) If `out_config.with_sf`
* [L163](kernels/tk/quant/swiglu_forward_asc.py#L163) If `out_config.dtype == T.bfloat16`
* [L168](kernels/tk/quant/swiglu_forward_asc.py#L168) If `with_certificate`
* [L172](kernels/tk/quant/swiglu_forward_asc.py#L172) If `hidden % 256 != 0`
* [L175](kernels/tk/quant/swiglu_forward_asc.py#L175) If `count_clamp`
* [L182](kernels/tk/quant/swiglu_forward_asc.py#L182) If `out_config.with_sf`
* [L184](kernels/tk/quant/swiglu_forward_asc.py#L184) If `out_config.with_sf`
* [L187](kernels/tk/quant/swiglu_forward_asc.py#L187) If `count_clamp`
* [L200](kernels/tk/quant/swiglu_forward_asc.py#L200) If `out_config.use_packed_ue8m0`
* [L223](kernels/tk/quant/swiglu_forward_asc.py#L223) If `with_weight`
* [L225](kernels/tk/quant/swiglu_forward_asc.py#L225) If `with_routed_scaling`
* [L232](kernels/tk/quant/swiglu_forward_asc.py#L232) If `has_psum`
* [L238](kernels/tk/quant/swiglu_forward_asc.py#L238) If `out_config.with_sf and (not out_config.use_tma_aligned_col_major_sf)`
* [L250](kernels/tk/quant/swiglu_forward_asc.py#L250) If `out_config.with_sf`
* [L254](kernels/tk/quant/swiglu_forward_asc.py#L254) If `count_clamp`
* [L268](kernels/tk/quant/swiglu_forward_asc.py#L268) If `count_clamp`
* [L279](kernels/tk/quant/swiglu_forward_asc.py#L279) If `has_psum`
* [L283](kernels/tk/quant/swiglu_forward_asc.py#L283) If `use_compact_groups`
* [L295](kernels/tk/quant/swiglu_forward_asc.py#L295) If `use_fast_certificate`
* [L300](kernels/tk/quant/swiglu_forward_asc.py#L300) If `out_config.with_sf`
* [L302](kernels/tk/quant/swiglu_forward_asc.py#L302) If `use_fast_certificate`
* [L307](kernels/tk/quant/swiglu_forward_asc.py#L307) IfExp `out_config.use_packed_ue8m0`
* [L309](kernels/tk/quant/swiglu_forward_asc.py#L309) If `out_config.use_tma_aligned_col_major_sf`
* [L318](kernels/tk/quant/swiglu_forward_asc.py#L318) If `out_config.with_sf and out_config.use_tma_aligned_col_major_sf`
* [L329](kernels/tk/quant/swiglu_forward_asc.py#L329) If `use_compact_groups`
* [L330](kernels/tk/quant/swiglu_forward_asc.py#L330) While `expert_id < num_experts and pid >= group_psum_ub[expert_id]`
* [L334](kernels/tk/quant/swiglu_forward_asc.py#L334) If `expert_id > 0`
* [L338](kernels/tk/quant/swiglu_forward_asc.py#L338) If `has_psum`
* [L339](kernels/tk/quant/swiglu_forward_asc.py#L339) While `expert_id < num_experts and token_base >= (psum_ub[expert_id] + alignment - 1) // alignment * alignment`
* [L341](kernels/tk/quant/swiglu_forward_asc.py#L341) If `has_psum`
* [L346](kernels/tk/quant/swiglu_forward_asc.py#L346) If `valid_group`
* [L349](kernels/tk/quant/swiglu_forward_asc.py#L349) IfExp `has_psum`
* [L350](kernels/tk/quant/swiglu_forward_asc.py#L350) If `valid`
* [L353](kernels/tk/quant/swiglu_forward_asc.py#L353) IfExp `use_fast_certificate`
* [L357](kernels/tk/quant/swiglu_forward_asc.py#L357) If `use_fast_certificate`
* [L363](kernels/tk/quant/swiglu_forward_asc.py#L363) If `use_fast_certificate`
* [L366](kernels/tk/quant/swiglu_forward_asc.py#L366) IfExp `has_psum`
* [L368](kernels/tk/quant/swiglu_forward_asc.py#L368) If `valid and unsafe`
* [L377](kernels/tk/quant/swiglu_forward_asc.py#L377) If `out_config.with_sf and out_config.use_tma_aligned_col_major_sf`
* [L378](kernels/tk/quant/swiglu_forward_asc.py#L378) If `valid_group`
* [L381](kernels/tk/quant/swiglu_forward_asc.py#L381) IfExp `has_psum`
* [L385](kernels/tk/quant/swiglu_forward_asc.py#L385) If `count_clamp`
* [L393](kernels/tk/quant/swiglu_forward_asc.py#L393) If `lane == 0`
* [L395](kernels/tk/quant/swiglu_forward_asc.py#L395) If `lane == 0`

## T45

[`get_randn_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/rand/randn_asc.py#L8) · 一个 1024 元素随机块，保留分布检查样本量。

种子、dtype、tile、展开、尾块

|实参|base|small|branch|
|---|---|---|---|
|dtype|`dtype('float32')`|`dtype('float32')`|`—`|
|num_vec_cores|`56`|`56`|`—`|
|block_size|`1024`|`1024`|`—`|
|num_stages|`2`|`2`|`—`|
|tile_size|`256`|`256`|`—`|
|unroll_factor|`1`|`1`|`—`|

* [base](evidence/a5/T45.json) · [生成代码](evidence/a5/T45.asc) · invariant: randn moments
* [small](evidence/small/T45.json) · [生成代码](evidence/small/T45.asc) · 与 base 的 ASC 相同 · invariant: randn moments

静态条件共 0 项。


## T46

[`get_rope_kernel_asc`](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/transform/rope_asc.py#L13) · 单批单位置，单头，rotary_dim 只允许 64/128。

显式或隐式位置、交错、共轭、dtype、stride

|实参|base|small|branch|
|---|---|---|---|
|dtype|`dtype('bfloat16')`|`dtype('bfloat16')`|`dtype('bfloat16')`|
|positions_dtype|`dtype('int32')`|`dtype('int32')`|`dtype('int32')`|
|nheads|`4`|`1`|`1`|
|rotary_dim|`64`|`64`|`64`|
|has_position_tensor|`True`|`True`|`False`|
|interleaved|`False`|`False`|`True`|
|conjugate|`False`|`False`|`True`|
|cos_sin_stride|`64`|`64`|`64`|
|x_stride_0|`256`|`64`|`64`|
|x_stride_1|`64`|`64`|`64`|
|num_vec_cores|`56`|`56`|`56`|

* [base](evidence/a5/T46.json) · [生成代码](evidence/a5/T46.asc) · x
* [small](evidence/small/T46.json) · [生成代码](evidence/small/T46.asc) · 与 base 的 ASC 不同 · x
* [branch](evidence/branch/T46.json) · [生成代码](evidence/branch/T46.asc) · 与 small 的 ASC 不同 · x

静态条件共 34 项。

* [L27](kernels/tk/transform/rope_asc.py#L27) Assert `dtype in (T.bfloat16, T.float32)`
* [L28](kernels/tk/transform/rope_asc.py#L28) Assert `positions_dtype in (T.int32, T.int64)`
* [L29](kernels/tk/transform/rope_asc.py#L29) Assert `rotary_dim in (64, 128)`
* [L72](kernels/tk/transform/rope_asc.py#L72) If `dtype == T.bfloat16`
* [L73](kernels/tk/transform/rope_asc.py#L73) If `packed_bf16`
* [L98](kernels/tk/transform/rope_asc.py#L98) If `dtype == T.bfloat16`
* [L99](kernels/tk/transform/rope_asc.py#L99) If `packed_bf16`
* [L106](kernels/tk/transform/rope_asc.py#L106) If `has_second`
* [L110](kernels/tk/transform/rope_asc.py#L110) If `has_second`
* [L120](kernels/tk/transform/rope_asc.py#L120) assume `seqlen > 0`
* [L131](kernels/tk/transform/rope_asc.py#L131) If `can_bulk_copy`
* [L135](kernels/tk/transform/rope_asc.py#L135) If `row < rows`
* [L137](kernels/tk/transform/rope_asc.py#L137) If `has_position_tensor`
* [L139](kernels/tk/transform/rope_asc.py#L139) If `row < rows`
* [L147](kernels/tk/transform/rope_asc.py#L147) If `rotary_dim == SIMD_LANES and interleaved`
* [L151](kernels/tk/transform/rope_asc.py#L151) If `rotary_dim == SIMD_LANES`
* [L153](kernels/tk/transform/rope_asc.py#L153) If `interleaved`
* [L161](kernels/tk/transform/rope_asc.py#L161) IfExp `conjugate`
* [L163](kernels/tk/transform/rope_asc.py#L163) If `rotary_dim == SIMD_LANES`
* [L168](kernels/tk/transform/rope_asc.py#L168) If `not packed_bf16`
* [L169](kernels/tk/transform/rope_asc.py#L169) IfExp `interleaved`
* [L171](kernels/tk/transform/rope_asc.py#L171) If `not packed_bf16`
* [L172](kernels/tk/transform/rope_asc.py#L172) IfExp `interleaved`
* [L174](kernels/tk/transform/rope_asc.py#L174) If `nheads % 2`
* [L177](kernels/tk/transform/rope_asc.py#L177) IfExp `interleaved`
* [L179](kernels/tk/transform/rope_asc.py#L179) IfExp `interleaved`
* [L184](kernels/tk/transform/rope_asc.py#L184) If `dtype == T.bfloat16`
* [L185](kernels/tk/transform/rope_asc.py#L185) IfExp `interleaved`
* [L186](kernels/tk/transform/rope_asc.py#L186) If `interleaved`
* [L189](kernels/tk/transform/rope_asc.py#L189) If `dtype == T.bfloat16`
* [L190](kernels/tk/transform/rope_asc.py#L190) IfExp `interleaved`
* [L191](kernels/tk/transform/rope_asc.py#L191) If `interleaved`
* [L194](kernels/tk/transform/rope_asc.py#L194) If `can_bulk_copy`
* [L198](kernels/tk/transform/rope_asc.py#L198) If `row < rows`
