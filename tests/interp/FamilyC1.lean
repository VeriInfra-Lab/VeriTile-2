/- Family C1 (attention) interpreter registry for I10.6 (#135).
Each runnable C1 task registers one concrete launch of its primary pinned
VeriTileBench entrypoint through the Family A2 `fixedEntry` checks. -/
import tests.interp.FamilyA2
import bench.tritonbench_g.attention_kernel.Kernels
import bench.tritonbench_g.attention_kernel_aligned.Kernels
import bench.tritonbench_g.attention_llama.Kernels
import bench.tritonbench_g.attention_forward_triton.Kernels
import bench.tritonbench_g.attn_fwd_causal.Kernels
import bench.tritonbench_g.flash_decode2_llama.Kernels
import bench.tritonbench_g.flash_decode2_phi.Kernels
import bench.tritonbench_g.token_attn_llama2.Kernels
import bench.tritonbench_g.token_attn_mistral.Kernels
import bench.tritonbench_g.token_attn_reduceV.Kernels
import bench.tritonbench_g.softmax_reducev.Kernels
import bench.tritonbench_g.context_attn_nopad.Kernels
import bench.tritonbench_g.context_attn_bloom.Kernels
import bench.tritonbench_g.context_attn_fwd.Kernels
import bench.tritonbench_g.context_attn_llama.Kernels
import bench.tritonbench_g.context_attn_mistral.Kernels
import bench.tritonbench_g.attention_fwd_triton1.Kernels
import bench.tritonbench_g.attention_score.Kernels
import bench.tritonbench_g.flash_attn.Kernels
import bench.tritonbench_g.triton_attention.Kernels
import bench.tritonbench_g.attention_fwd_triton3.Kernels
import bench.tritonbench_g.block_sparse_attn.Kernels
import bench.tritonbench_g.lightning_attention.Kernels
import bench.tritonbench_g.parallel_attention.Kernels
import bench.tritonbench_g.parallel_retention_attention.Kernels
import bench.tritonbench_g.attention_fwd_triton2.Kernels
import bench.tritonbench_g.attn_fwd_triton.Kernels
import bench.tritonbench_g.mixed_sparse_attention.Kernels

namespace VeriTile.Interp.Run.FamilyC1

open VeriTile.Triton
open VeriTile.Interp.Run.FamilyA2

/-! ### Flash-decoding stage 2 -/

def flashDecodeLlama : ComputeKernel :=
  VeriTile.Bench.Repairs.FlashDecode2.llamaKernel 2 3 4 2 4

reflect_kernel flashDecodeLlama

private def flashDecodeLlamaEntry := fixedEntry flashDecodeLlama.mirror [2, 2]
  { constants := [("BLOCK_SEQ", 2), ("BLOCK_DMODEL", 4)]
    scalars := [("stride_mid_ob", 24), ("stride_mid_oh", 12), ("stride_mid_os", 4),
      ("stride_mid_od", 1), ("stride_mid_o_eb", 6), ("stride_mid_o_eh", 3),
      ("stride_mid_o_es", 1), ("stride_obs", 8), ("stride_oh", 4), ("stride_od", 1)] }
  [⟨"L", .int32, [2], none⟩, ⟨"M", .fp32, [2, 2, 3, 4], none⟩, ⟨"E", .fp32, [2, 2, 3], none⟩]
  [⟨"O", .fp32, [2, 2, 4], none⟩]

-- The mirror computes its strides from (H, S, D) = (2, 3, 4); pin the launch strides to them.
#guard entry_matches% flashDecodeLlama flashDecodeLlamaEntry with s =>
  VeriTile.Bench.Repairs.FlashDecode2.llamaKernel 2 3 4 (constNat s "BLOCK_SEQ") (constNat s "BLOCK_DMODEL")
  checking scalarNat s "stride_mid_ob" == 2 * 3 * 4 && scalarNat s "stride_mid_oh" == 3 * 4 &&
    scalarNat s "stride_mid_os" == 4 && scalarNat s "stride_mid_od" == 1 &&
    scalarNat s "stride_mid_o_eb" == 2 * 3 && scalarNat s "stride_mid_o_eh" == 3 &&
    scalarNat s "stride_mid_o_es" == 1 && scalarNat s "stride_obs" == 2 * 4 &&
    scalarNat s "stride_oh" == 4 && scalarNat s "stride_od" == 1

def flashDecodePhi : ComputeKernel :=
  VeriTile.Bench.Repairs.FlashDecode2.phiKernel 2 3 3 2 4

reflect_kernel flashDecodePhi

private def flashDecodePhiEntry := fixedEntry flashDecodePhi.mirror [2, 2]
  { constants := [("BLOCK_SEQ", 2), ("BLOCK_DMODEL", 4)]
    scalars := [("stride_mid_ob", 18), ("stride_mid_oh", 9), ("stride_mid_os", 3),
      ("stride_mid_od", 1), ("stride_mid_o_eb", 6), ("stride_mid_o_eh", 3),
      ("stride_mid_o_es", 1), ("stride_obs", 6), ("stride_oh", 3), ("stride_od", 1),
      ("head_dim", 3)] }
  [⟨"L", .int32, [2], none⟩, ⟨"M", .fp32, [2, 2, 3, 3], none⟩, ⟨"E", .fp32, [2, 2, 3], none⟩]
  [⟨"O", .fp32, [2, 2, 3], none⟩]

-- (H, S, D) = (2, 3, 3) with BLOCK_DMODEL = 4 exercises the head-dimension mask.
#guard entry_matches% flashDecodePhi flashDecodePhiEntry with s =>
  VeriTile.Bench.Repairs.FlashDecode2.phiKernel 2 3 (scalarNat s "head_dim")
    (constNat s "BLOCK_SEQ") (constNat s "BLOCK_DMODEL")
  checking scalarNat s "stride_mid_ob" == 2 * 3 * 3 && scalarNat s "stride_mid_oh" == 3 * 3 &&
    scalarNat s "stride_mid_os" == 3 && scalarNat s "stride_mid_od" == 1 &&
    scalarNat s "stride_mid_o_eb" == 2 * 3 && scalarNat s "stride_mid_o_eh" == 3 &&
    scalarNat s "stride_mid_o_es" == 1 && scalarNat s "stride_obs" == 2 * 3 &&
    scalarNat s "stride_oh" == 3 && scalarNat s "stride_od" == 1

/-! ### Token attention and softmax-reduce-V -/

noncomputable def tokenAttnLlama2 : ComputeKernel :=
  VeriTile.Bench.Repairs.TokenAttnLlama2.FPValue.typedKernel .fp32 "Q" "K" (1 / 2)
    "B_Loc" "B_Start_Loc" "B_Seqlen" "Att_Out" 6 6 1 8 4 1 4 4 1 9 1 2 4 4

reflect_kernel tokenAttnLlama2

private def tokenAttnLlama2Entry := fixedEntry tokenAttnLlama2.mirror [2, 2, 2]
  { constants := [("BLOCK_DMODEL", 4), ("BLOCK_N", 4)]
    scalars := [("sm_scale", 0.5), ("max_input_len", 6), ("stride_b_loc_b", 6),
      ("stride_b_loc_s", 1), ("stride_qbs", 8), ("stride_qh", 4), ("stride_qd", 1),
      ("stride_kbs", 4), ("stride_kh", 4), ("stride_kd", 1), ("att_stride_h", 9),
      ("att_stride_bs", 1), ("kv_group_num", 2)] }
  [⟨"Q", .fp32, [2, 2, 4], none⟩, ⟨"K", .fp32, [10, 1, 4], none⟩, ⟨"B_Loc", .int32, [2, 6], none⟩,
    ⟨"B_Start_Loc", .int32, [2], none⟩, ⟨"B_Seqlen", .int32, [2], none⟩]
  [⟨"Att_Out", .fp32, [2, 9], none⟩]

#guard entry_matches% tokenAttnLlama2 tokenAttnLlama2Entry with s =>
  VeriTile.Bench.Repairs.TokenAttnLlama2.FPValue.typedKernel .fp32 "Q" "K" (scalarReal s "sm_scale")
    "B_Loc" "B_Start_Loc" "B_Seqlen" "Att_Out" (scalarNat s "max_input_len")
    (scalarNat s "stride_b_loc_b") (scalarNat s "stride_b_loc_s") (scalarNat s "stride_qbs")
    (scalarNat s "stride_qh") (scalarNat s "stride_qd") (scalarNat s "stride_kbs")
    (scalarNat s "stride_kh") (scalarNat s "stride_kd") (scalarNat s "att_stride_h")
    (scalarNat s "att_stride_bs") (scalarNat s "kv_group_num") (constNat s "BLOCK_DMODEL")
    (constNat s "BLOCK_N")

def tokenAttnMistral : ComputeKernel :=
  VeriTile.Bench.Repairs.TokenAttnMistral.sourceKernel .fp32 "Prob" "V" "Out" "Req_to_tokens"
    "B_req_idx" "B_Start_Loc" "B_Seqlen" "B_Att_Start_Loc" "B_Att_Seqlen"
    1 1 1 1 6 1 5 1 4 4 1 8 4 1 2 3 4 2

reflect_kernel tokenAttnMistral

private def tokenAttnMistralEntry := fixedEntry tokenAttnMistral.mirror [2, 2]
  { constants := [("BLOCK_DMODEL", 4), ("BLOCK_N", 2)]
    scalars := [("stride_b_req_idx", 1), ("stride_b_seq_len", 1), ("stride_b_att_start", 1),
      ("stride_b_att_len", 1), ("stride_req_to_tokens_b", 6), ("stride_req_to_tokens_s", 1),
      ("stride_ph", 5), ("stride_pbs", 1), ("stride_vbs", 4), ("stride_vh", 4), ("stride_vd", 1),
      ("stride_obs", 8), ("stride_oh", 4), ("stride_od", 1), ("kv_group_num", 2),
      ("sliding_window", 3)] }
  [⟨"Prob", .fp32, [2, 5], none⟩, ⟨"V", .fp32, [8, 1, 4], none⟩,
    ⟨"Req_to_tokens", .int32, [2, 6], none⟩, ⟨"B_req_idx", .int32, [2], none⟩,
    ⟨"B_Start_Loc", .int32, [2], none⟩, ⟨"B_Seqlen", .int32, [2], none⟩,
    ⟨"B_Att_Start_Loc", .int32, [2], none⟩, ⟨"B_Att_Seqlen", .int32, [2], none⟩]
  [⟨"Out", .fp32, [2, 2, 4], none⟩]

#guard entry_matches% tokenAttnMistral tokenAttnMistralEntry with s =>
  VeriTile.Bench.Repairs.TokenAttnMistral.sourceKernel .fp32 "Prob" "V" "Out" "Req_to_tokens"
    "B_req_idx" "B_Start_Loc" "B_Seqlen" "B_Att_Start_Loc" "B_Att_Seqlen"
    (scalarNat s "stride_b_req_idx") (scalarNat s "stride_b_seq_len")
    (scalarNat s "stride_b_att_start") (scalarNat s "stride_b_att_len")
    (scalarNat s "stride_req_to_tokens_b") (scalarNat s "stride_req_to_tokens_s")
    (scalarNat s "stride_ph") (scalarNat s "stride_pbs") (scalarNat s "stride_vbs")
    (scalarNat s "stride_vh") (scalarNat s "stride_vd") (scalarNat s "stride_obs")
    (scalarNat s "stride_oh") (scalarNat s "stride_od") (scalarNat s "kv_group_num")
    (scalarNat s "sliding_window") (constNat s "BLOCK_DMODEL") (constNat s "BLOCK_N")

def tokenAttnReduceV : ComputeKernel :=
  VeriTile.Bench.Repairs.TokenAttnReduceV.sourceKernel .fp32 "Prob" "V" "Out" "Req_to_tokens"
    "B_req_idx" "B_Start_Loc" "B_Seqlen" 1 1 1 5 1 7 1 4 4 1 8 4 1 2 4 2

reflect_kernel tokenAttnReduceV

private def tokenAttnReduceVEntry := fixedEntry tokenAttnReduceV.mirror [2, 2]
  { constants := [("BLOCK_DMODEL", 4), ("BLOCK_N", 2)]
    scalars := [("stride_b_req_idx", 1), ("stride_b_start_loc", 1), ("stride_b_seq_len", 1),
      ("stride_req_to_tokens_b", 5), ("stride_req_to_tokens_s", 1), ("stride_ph", 7),
      ("stride_pbs", 1), ("stride_vbs", 4), ("stride_vh", 4), ("stride_vd", 1),
      ("stride_obs", 8), ("stride_oh", 4), ("stride_od", 1), ("kv_group_num", 2)] }
  [⟨"Prob", .fp32, [2, 7], none⟩, ⟨"V", .fp32, [8, 1, 4], none⟩,
    ⟨"Req_to_tokens", .int32, [2, 5], none⟩, ⟨"B_req_idx", .int32, [2], none⟩,
    ⟨"B_Start_Loc", .int32, [2], none⟩, ⟨"B_Seqlen", .int32, [2], none⟩]
  [⟨"Out", .fp32, [2, 2, 4], none⟩]

#guard entry_matches% tokenAttnReduceV tokenAttnReduceVEntry with s =>
  VeriTile.Bench.Repairs.TokenAttnReduceV.sourceKernel .fp32 "Prob" "V" "Out" "Req_to_tokens"
    "B_req_idx" "B_Start_Loc" "B_Seqlen"
    (scalarNat s "stride_b_req_idx") (scalarNat s "stride_b_start_loc")
    (scalarNat s "stride_b_seq_len") (scalarNat s "stride_req_to_tokens_b")
    (scalarNat s "stride_req_to_tokens_s") (scalarNat s "stride_ph") (scalarNat s "stride_pbs")
    (scalarNat s "stride_vbs") (scalarNat s "stride_vh") (scalarNat s "stride_vd")
    (scalarNat s "stride_obs") (scalarNat s "stride_oh") (scalarNat s "stride_od")
    (scalarNat s "kv_group_num") (constNat s "BLOCK_DMODEL") (constNat s "BLOCK_N")

def softmaxReduceV : ComputeKernel :=
  VeriTile.Bench.Repairs.SoftmaxReduceVNegInfChecked.FPValue.typedKernel .fp32
    "Logics" "V" "Out" "B_Loc" "B_Start_Loc" "B_Seqlen" 5 8 1 8 4 1 8 4 1 5 1 4 2 0

reflect_kernel softmaxReduceV

private def softmaxReduceVEntry := fixedEntry softmaxReduceV.mirror [2, 2]
  { constants := [("BLOCK_DMODEL", 4), ("BLOCK_N", 2)]
    scalars := [("max_input_len", 5), ("stride_logic_h", 8), ("stride_logic_bs", 1),
      ("stride_vbs", 8), ("stride_vh", 4), ("stride_vd", 1), ("stride_obs", 8), ("stride_oh", 4),
      ("stride_od", 1), ("stride_b_loc_b", 5), ("stride_b_loc_s", 1), ("other_kv_index", 0)] }
  [⟨"Logics", .fp32, [2, 8], none⟩, ⟨"V", .fp32, [9, 2, 4], none⟩, ⟨"B_Loc", .int32, [2, 5], none⟩,
    ⟨"B_Start_Loc", .int32, [2], none⟩, ⟨"B_Seqlen", .int32, [2], none⟩]
  [⟨"Out", .fp32, [2, 2, 4], none⟩]

#guard entry_matches% softmaxReduceV softmaxReduceVEntry with s =>
  VeriTile.Bench.Repairs.SoftmaxReduceVNegInfChecked.FPValue.typedKernel .fp32
    "Logics" "V" "Out" "B_Loc" "B_Start_Loc" "B_Seqlen" (scalarNat s "max_input_len")
    (scalarNat s "stride_logic_h") (scalarNat s "stride_logic_bs") (scalarNat s "stride_vbs")
    (scalarNat s "stride_vh") (scalarNat s "stride_vd") (scalarNat s "stride_obs")
    (scalarNat s "stride_oh") (scalarNat s "stride_od") (scalarNat s "stride_b_loc_b")
    (scalarNat s "stride_b_loc_s") (constNat s "BLOCK_DMODEL") (constNat s "BLOCK_N")
    (scalarInt s "other_kv_index")

/-! ### Context (prefill) attention -/

noncomputable def contextAttnNopad : ComputeKernel :=
  VeriTile.Bench.Repairs.ContextAttnNopad.originalKernel .fp32 "Q" "K" "V" (1 / 2)
    "B_Start_Loc" "B_Seqlen" "Out" 8 4 1 8 4 1 8 4 1 8 4 1 2 4 2

reflect_kernel contextAttnNopad

private def contextAttnNopadEntry := fixedEntry contextAttnNopad.mirror [2, 2, 2]
  { constants := [("BLOCK_M", 2), ("BLOCK_DMODEL", 4), ("BLOCK_N", 2)]
    scalars := [("sm_scale", 0.5), ("stride_qbs", 8), ("stride_qh", 4), ("stride_qd", 1),
      ("stride_kbs", 8), ("stride_kh", 4), ("stride_kd", 1), ("stride_vbs", 8), ("stride_vh", 4),
      ("stride_vd", 1), ("stride_obs", 8), ("stride_oh", 4), ("stride_od", 1)] }
  [⟨"Q", .fp32, [7, 2, 4], none⟩, ⟨"K", .fp32, [7, 2, 4], none⟩, ⟨"V", .fp32, [7, 2, 4], none⟩,
    ⟨"B_Start_Loc", .int32, [2], none⟩, ⟨"B_Seqlen", .int32, [2], none⟩]
  [⟨"Out", .fp32, [7, 2, 4], none⟩]

#guard entry_matches% contextAttnNopad contextAttnNopadEntry with s =>
  VeriTile.Bench.Repairs.ContextAttnNopad.originalKernel .fp32 "Q" "K" "V" (scalarReal s "sm_scale")
    "B_Start_Loc" "B_Seqlen" "Out" (scalarNat s "stride_qbs") (scalarNat s "stride_qh")
    (scalarNat s "stride_qd") (scalarNat s "stride_kbs") (scalarNat s "stride_kh")
    (scalarNat s "stride_kd") (scalarNat s "stride_vbs") (scalarNat s "stride_vh")
    (scalarNat s "stride_vd") (scalarNat s "stride_obs") (scalarNat s "stride_oh")
    (scalarNat s "stride_od") (constNat s "BLOCK_M") (constNat s "BLOCK_DMODEL") (constNat s "BLOCK_N")

noncomputable def contextAttnBloom : ComputeKernel :=
  VeriTile.Bench.Repairs.ContextAttnBloomSource.originalKernel .fp32 "Q" "K" "V" (1 / 2)
    "B_Start_Loc" "B_Seqlen" "Out" "Req_to_tokens" "B_req_idx"
    6 3 1 3 3 1 3 3 1 6 3 1 5 1 2 "b_prompt_cache_len" 3 2 4 2

reflect_kernel contextAttnBloom

private def contextAttnBloomEntry := fixedEntry contextAttnBloom.mirror [2, 2, 2]
  { constants := [("head_dim", 3), ("BLOCK_M", 2), ("BLOCK_DMODEL", 4), ("BLOCK_N", 2)]
    scalars := [("sm_scale", 0.5), ("stride_qbs", 6), ("stride_qh", 3), ("stride_qd", 1),
      ("stride_kbs", 3), ("stride_kh", 3), ("stride_kd", 1), ("stride_vbs", 3), ("stride_vh", 3),
      ("stride_vd", 1), ("stride_obs", 6), ("stride_oh", 3), ("stride_od", 1),
      ("stride_req_to_tokens_b", 5), ("stride_req_to_tokens_s", 1), ("kv_group_num", 2)] }
  [⟨"Q", .fp32, [6, 2, 3], none⟩, ⟨"K", .fp32, [8, 1, 3], none⟩, ⟨"V", .fp32, [8, 1, 3], none⟩,
    ⟨"B_Start_Loc", .int32, [2], none⟩, ⟨"B_Seqlen", .int32, [2], none⟩,
    ⟨"Req_to_tokens", .int32, [2, 5], none⟩, ⟨"B_req_idx", .int32, [2], none⟩,
    ⟨"b_prompt_cache_len", .int32, [2], none⟩]
  [⟨"Out", .fp32, [6, 2, 3], none⟩]

#guard entry_matches% contextAttnBloom contextAttnBloomEntry with s =>
  VeriTile.Bench.Repairs.ContextAttnBloomSource.originalKernel .fp32 "Q" "K" "V"
    (scalarReal s "sm_scale") "B_Start_Loc" "B_Seqlen" "Out" "Req_to_tokens" "B_req_idx"
    (scalarNat s "stride_qbs") (scalarNat s "stride_qh") (scalarNat s "stride_qd")
    (scalarNat s "stride_kbs") (scalarNat s "stride_kh") (scalarNat s "stride_kd")
    (scalarNat s "stride_vbs") (scalarNat s "stride_vh") (scalarNat s "stride_vd")
    (scalarNat s "stride_obs") (scalarNat s "stride_oh") (scalarNat s "stride_od")
    (scalarNat s "stride_req_to_tokens_b") (scalarNat s "stride_req_to_tokens_s")
    (scalarNat s "kv_group_num") "b_prompt_cache_len" (constNat s "head_dim")
    (constNat s "BLOCK_M") (constNat s "BLOCK_DMODEL") (constNat s "BLOCK_N")

noncomputable def contextAttnFwd : ComputeKernel :=
  VeriTile.Bench.Repairs.ContextAttnFwd.originalKernel .fp32 "Q" "K" "V" (1 / 2) "Out"
    "B_Start_Loc" "B_Seqlen" "b_prompt_cache_len" 8 4 1 20 20 4 1 20 20 4 1 8 4 1 2 2 4 2 2

reflect_kernel contextAttnFwd

private def contextAttnFwdEntry := fixedEntry contextAttnFwd.mirror [2, 4, 1]
  { constants := [("H", 2), ("BLOCK_DMODEL", 4), ("BLOCK_M", 2), ("BLOCK_N", 2)]
    scalars := [("sm_scale", 0.5), ("stride_qbs", 8), ("stride_qh", 4), ("stride_qd", 1),
      ("stride_kb", 20), ("stride_kh", 20), ("stride_ks", 4), ("stride_kd", 1), ("stride_vb", 20),
      ("stride_vh", 20), ("stride_vs", 4), ("stride_vd", 1), ("stride_obs", 8), ("stride_oh", 4),
      ("stride_od", 1), ("kv_group_num", 2)] }
  [⟨"Q", .fp32, [5, 2, 4], none⟩, ⟨"K", .fp32, [2, 1, 5, 4], none⟩, ⟨"V", .fp32, [2, 1, 5, 4], none⟩,
    ⟨"B_Start_Loc", .int32, [2], none⟩, ⟨"B_Seqlen", .int32, [2], none⟩,
    ⟨"b_prompt_cache_len", .int32, [2], none⟩]
  [⟨"Out", .fp32, [5, 2, 4], none⟩]

#guard entry_matches% contextAttnFwd contextAttnFwdEntry with s =>
  VeriTile.Bench.Repairs.ContextAttnFwd.originalKernel .fp32 "Q" "K" "V" (scalarReal s "sm_scale")
    "Out" "B_Start_Loc" "B_Seqlen" "b_prompt_cache_len" (scalarNat s "stride_qbs")
    (scalarNat s "stride_qh") (scalarNat s "stride_qd") (scalarNat s "stride_kb")
    (scalarNat s "stride_kh") (scalarNat s "stride_ks") (scalarNat s "stride_kd")
    (scalarNat s "stride_vb") (scalarNat s "stride_vh") (scalarNat s "stride_vs")
    (scalarNat s "stride_vd") (scalarNat s "stride_obs") (scalarNat s "stride_oh")
    (scalarNat s "stride_od") (scalarNat s "kv_group_num") (constNat s "H")
    (constNat s "BLOCK_DMODEL") (constNat s "BLOCK_M") (constNat s "BLOCK_N")

noncomputable def contextAttnLlama : ComputeKernel :=
  VeriTile.Bench.Repairs.ContextAttnLlama.originalKernel .fp32 "Q" "K" "V" (1 / 2) "Out"
    "B_Start_Loc" "B_Seqlen" "Req_to_tokens" "B_req_idx" "b_prompt_cache_len"
    8 4 1 4 4 1 4 4 1 8 4 1 5 1 2 2 4 2 2

reflect_kernel contextAttnLlama

private def contextAttnLlamaEntry := fixedEntry contextAttnLlama.mirror [2, 4, 1]
  { constants := [("H", 2), ("BLOCK_DMODEL", 4), ("BLOCK_M", 2), ("BLOCK_N", 2)]
    scalars := [("sm_scale", 0.5), ("stride_qbs", 8), ("stride_qh", 4), ("stride_qd", 1),
      ("stride_kbs", 4), ("stride_kh", 4), ("stride_kd", 1), ("stride_vbs", 4), ("stride_vh", 4),
      ("stride_vd", 1), ("stride_obs", 8), ("stride_oh", 4), ("stride_od", 1),
      ("stride_req_to_tokens_b", 5), ("stride_req_to_tokens_s", 1), ("kv_group_num", 2)] }
  [⟨"Q", .fp32, [5, 2, 4], none⟩, ⟨"K", .fp32, [8, 1, 4], none⟩, ⟨"V", .fp32, [8, 1, 4], none⟩,
    ⟨"B_Start_Loc", .int32, [2], none⟩, ⟨"B_Seqlen", .int32, [2], none⟩,
    ⟨"Req_to_tokens", .int32, [2, 5], none⟩, ⟨"B_req_idx", .int32, [2], none⟩,
    ⟨"b_prompt_cache_len", .int32, [2], none⟩]
  [⟨"Out", .fp32, [5, 2, 4], none⟩]

#guard entry_matches% contextAttnLlama contextAttnLlamaEntry with s =>
  VeriTile.Bench.Repairs.ContextAttnLlama.originalKernel .fp32 "Q" "K" "V" (scalarReal s "sm_scale")
    "Out" "B_Start_Loc" "B_Seqlen" "Req_to_tokens" "B_req_idx" "b_prompt_cache_len"
    (scalarNat s "stride_qbs") (scalarNat s "stride_qh") (scalarNat s "stride_qd")
    (scalarNat s "stride_kbs") (scalarNat s "stride_kh") (scalarNat s "stride_kd")
    (scalarNat s "stride_vbs") (scalarNat s "stride_vh") (scalarNat s "stride_vd")
    (scalarNat s "stride_obs") (scalarNat s "stride_oh") (scalarNat s "stride_od")
    (scalarNat s "stride_req_to_tokens_b") (scalarNat s "stride_req_to_tokens_s")
    (scalarNat s "kv_group_num") (constNat s "H") (constNat s "BLOCK_DMODEL")
    (constNat s "BLOCK_M") (constNat s "BLOCK_N")

noncomputable def contextAttnMistral : ComputeKernel :=
  VeriTile.Bench.Repairs.ContextAttnMistralKernel.originalKernel .fp32 "Q" "K" "V" (1 / 2)
    "B_Start_Loc" "B_Seqlen" "Out" 8 4 1 4 4 1 4 4 1 8 4 1 2 2 2 4 2

reflect_kernel contextAttnMistral

private def contextAttnMistralEntry := fixedEntry contextAttnMistral.mirror [2, 2, 2]
  { constants := [("BLOCK_M", 2), ("BLOCK_DMODEL", 4), ("BLOCK_N", 2)]
    scalars := [("sm_scale", 0.5), ("stride_qbs", 8), ("stride_qh", 4), ("stride_qd", 1),
      ("stride_kbs", 4), ("stride_kh", 4), ("stride_kd", 1), ("stride_vbs", 4), ("stride_vh", 4),
      ("stride_vd", 1), ("stride_obs", 8), ("stride_oh", 4), ("stride_od", 1),
      ("kv_group_num", 2), ("sliding_window", 2)] }
  [⟨"Q", .fp32, [7, 2, 4], none⟩, ⟨"K", .fp32, [7, 1, 4], none⟩, ⟨"V", .fp32, [7, 1, 4], none⟩,
    ⟨"B_Start_Loc", .int32, [2], none⟩, ⟨"B_Seqlen", .int32, [2], none⟩]
  [⟨"Out", .fp32, [7, 2, 4], none⟩]

#guard entry_matches% contextAttnMistral contextAttnMistralEntry with s =>
  VeriTile.Bench.Repairs.ContextAttnMistralKernel.originalKernel .fp32 "Q" "K" "V"
    (scalarReal s "sm_scale") "B_Start_Loc" "B_Seqlen" "Out" (scalarNat s "stride_qbs")
    (scalarNat s "stride_qh") (scalarNat s "stride_qd") (scalarNat s "stride_kbs")
    (scalarNat s "stride_kh") (scalarNat s "stride_kd") (scalarNat s "stride_vbs")
    (scalarNat s "stride_vh") (scalarNat s "stride_vd") (scalarNat s "stride_obs")
    (scalarNat s "stride_oh") (scalarNat s "stride_od") (scalarNat s "kv_group_num")
    (scalarInt s "sliding_window") (constNat s "BLOCK_M") (constNat s "BLOCK_DMODEL")
    (constNat s "BLOCK_N")

/-! ### Chunked linear attention and attention scores -/

noncomputable def attentionFwdTriton1 : ComputeKernel :=
  VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.runtimeKernel "q" "k" "v" "h" "o"
    6 2 1 8 2 3 (1 / 2) 2 2 2 Bool.true Bool.true

reflect_kernel attentionFwdTriton1

private def attentionFwdTriton1Entry := fixedEntry attentionFwdTriton1.mirror [2]
  { constants := [("BT", 2), ("BD", 2), ("NT", 2), ("STORE", 1), ("IFCOND", 1)]
    scalars := [("s_qh", 6), ("s_qt", 2), ("s_qd", 1), ("s_hh", 8), ("s_ht", 2), ("T", 3),
      ("scale", 0.5)] }
  [⟨"q", .fp32, [2, 3, 2], none⟩, ⟨"k", .fp32, [2, 3, 2], none⟩, ⟨"v", .fp32, [2, 3, 2], none⟩]
  [⟨"h", .fp32, [2, 4, 2], none⟩, ⟨"o", .fp32, [2, 3, 2], none⟩]

#guard entry_matches% attentionFwdTriton1 attentionFwdTriton1Entry with s =>
  VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.runtimeKernel "q" "k" "v" "h" "o"
    (scalarNat s "s_qh") (scalarNat s "s_qt") (scalarNat s "s_qd") (scalarNat s "s_hh")
    (scalarNat s "s_ht") (scalarNat s "T") (scalarReal s "scale") (constNat s "BT")
    (constNat s "BD") (constNat s "NT") (constBool s "STORE") (constBool s "IFCOND")

/-- `sm_scale` is a runtime FP32 register of the pasted body; `bindScalars` supplies it. -/
noncomputable def attentionScore : ComputeKernel :=
  VeriTile.Bench.Repairs.AttentionScoreTileChecked.Reused.TypedSource.originalKernel
    "Q" "K" "M" "Out" 12 6 2 1 6 6 2 1 6 3 1 1 2 1 3 4 3 2 2 2 1 2 (1 / 2)
    Bool.true Bool.false Bool.false Bool.false rfl

reflect_kernel attentionScore

private def attentionScoreEntry :=
  fixedEntry (bindScalars attentionScore.mirror [] [("sm_scale", 0.5)]) [2, 2]
  { constants := [("SLIDING_WINDOW", 1), ("COMPLEMENT_SLIDING_WINDOW", 0), ("IS_EVEN_M", 0),
      ("IS_EVEN_N", 0), ("BLOCK_M", 2), ("BLOCK_DMODEL", 2), ("BLOCK_N", 2)]
    scalars := [("sm_scale", 0.5), ("stride_qz", 12), ("stride_qh", 6), ("stride_qm", 2),
      ("stride_qk", 1), ("stride_kz", 6), ("stride_kh", 6), ("stride_kn", 2), ("stride_kk", 1),
      ("stride_oz", 6), ("stride_oh", 3), ("stride_on", 1), ("Z", 1), ("H", 2), ("H_KV", 1),
      ("N_CTX", 3), ("ROUND_CTX", 4), ("NKV_CTX", 3), ("sliding_window_offset", 1),
      ("sliding_window_size", 2)] }
  [⟨"Q", .fp32, [1, 2, 3, 2], none⟩, ⟨"K", .fp32, [1, 1, 3, 2], none⟩, ⟨"M", .fp32, [2, 4], none⟩]
  [⟨"Out", .fp32, [1, 2, 3], none⟩]

#guard entry_matches% attentionScore attentionScoreEntry with s =>
  VeriTile.Bench.Repairs.AttentionScoreTileChecked.Reused.TypedSource.originalKernel
    "Q" "K" "M" "Out" (scalarNat s "stride_qz") (scalarNat s "stride_qh") (scalarNat s "stride_qm")
    (scalarNat s "stride_qk") (scalarNat s "stride_kz") (scalarNat s "stride_kh")
    (scalarNat s "stride_kn") (scalarNat s "stride_kk") (scalarNat s "stride_oz")
    (scalarNat s "stride_oh") (scalarNat s "stride_on") (scalarNat s "Z") (scalarNat s "H")
    (scalarNat s "H_KV") (scalarNat s "N_CTX") (scalarNat s "ROUND_CTX") (scalarNat s "NKV_CTX")
    (constNat s "BLOCK_M") (constNat s "BLOCK_DMODEL") (constNat s "BLOCK_N")
    (scalarInt s "sliding_window_offset") (scalarInt s "sliding_window_size")
    (scalarReal s "sm_scale") (constBool s "SLIDING_WINDOW")
    (constBool s "COMPLEMENT_SLIDING_WINDOW") (constBool s "IS_EVEN_M") (constBool s "IS_EVEN_N") rfl
/-! ### Flash attention forward kernels -/

/-- `sm_scale` is a runtime FP32 register of the body; `bindScalars` supplies it. -/
noncomputable def flashAttn : ComputeKernel :=
  VeriTile.Bench.Repairs.FlashAttn.ActualSource.bodyKernel "Q" "K" "V" "L" "O"
    12 6 2 1 12 6 2 1 12 6 2 1 12 6 2 1 1 2 3 2 2 2 Bool.true

reflect_kernel flashAttn

private def flashAttnEntry :=
  fixedEntry (bindScalars flashAttn.mirror [] [("sm_scale", 0.5)]) [2, 2, 1]
  { constants := [("BLOCK_M", 2), ("DIM", 2), ("BLOCK_N", 2), ("IS_CAUSAL", 1)]
    scalars := [("sm_scale", 0.5), ("stride_q_bs", 12), ("stride_q_head", 6),
      ("stride_q_seqlen", 2), ("stride_q_dim", 1), ("stride_k_bs", 12), ("stride_k_head", 6),
      ("stride_k_seqlen", 2), ("stride_k_dim", 1), ("stride_v_bs", 12), ("stride_v_head", 6),
      ("stride_v_seqlen", 2), ("stride_v_dim", 1), ("stride_o_bs", 12), ("stride_o_head", 6),
      ("stride_o_seqlen", 2), ("stride_o_dim", 1), ("BS", 1), ("HEAD", 2), ("SEQLEN", 3)] }
  [⟨"Q", .fp32, [1, 2, 3, 2], none⟩, ⟨"K", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"V", .fp32, [1, 2, 3, 2], none⟩]
  [⟨"L", .fp32, [2, 3], none⟩, ⟨"O", .fp32, [1, 2, 3, 2], none⟩]

#guard entry_matches% flashAttn flashAttnEntry with s =>
  VeriTile.Bench.Repairs.FlashAttn.ActualSource.bodyKernel "Q" "K" "V" "L" "O"
    (scalarNat s "stride_q_bs") (scalarNat s "stride_q_head") (scalarNat s "stride_q_seqlen")
    (scalarNat s "stride_q_dim") (scalarNat s "stride_k_bs") (scalarNat s "stride_k_head")
    (scalarNat s "stride_k_seqlen") (scalarNat s "stride_k_dim") (scalarNat s "stride_v_bs")
    (scalarNat s "stride_v_head") (scalarNat s "stride_v_seqlen") (scalarNat s "stride_v_dim")
    (scalarNat s "stride_o_bs") (scalarNat s "stride_o_head") (scalarNat s "stride_o_seqlen")
    (scalarNat s "stride_o_dim") (scalarNat s "BS") (scalarNat s "HEAD") (scalarNat s "SEQLEN")
    (constNat s "BLOCK_M") (constNat s "DIM") (constNat s "BLOCK_N") (constBool s "IS_CAUSAL")

noncomputable def tritonPreprocess : ComputeKernel :=
  VeriTile.Bench.Repairs.TritonAttentionScalarABI.Source.preprocessTypedKernel .fp32 .fp32
    "Out" "DO" "L" "NewDO" "Delta" 128 2

reflect_kernel tritonPreprocess

private def tritonPreprocessEntry := fixedEntry tritonPreprocess.mirror [2]
  { constants := [("BLOCK_M", 128), ("D_HEAD", 2)], scalars := [] }
  [⟨"Out", .fp32, [256, 2], none⟩, ⟨"DO", .fp32, [256, 2], none⟩, ⟨"L", .fp32, [256], none⟩]
  [⟨"NewDO", .fp32, [256, 2], none⟩, ⟨"Delta", .fp32, [256], none⟩]

#guard entry_matches% tritonPreprocess tritonPreprocessEntry with s =>
  VeriTile.Bench.Repairs.TritonAttentionScalarABI.Source.preprocessTypedKernel .fp32 .fp32
    "Out" "DO" "L" "NewDO" "Delta" (constNat s "BLOCK_M") (constNat s "D_HEAD")

noncomputable def tritonPreprocessShifted : ComputeKernel :=
  VeriTile.Bench.Repairs.TritonAttentionScalarABI.Source.preprocessShiftedTypedKernel .fp32 .fp32
    "Out" "DO" "L" "NewDO" "Delta" 2

reflect_kernel tritonPreprocessShifted

private def tritonPreprocessShiftedEntry := fixedEntry tritonPreprocessShifted.mirror [2]
  { constants := [("BLOCK_M", 128), ("D_HEAD", 2)], scalars := [] }
  [⟨"Out", .fp32, [256, 2], none⟩, ⟨"DO", .fp32, [256, 2], none⟩, ⟨"L", .fp32, [256], none⟩]
  [⟨"NewDO", .fp32, [256, 2], none⟩, ⟨"Delta", .fp32, [256], none⟩]

#guard entry_matches% tritonPreprocessShifted tritonPreprocessShiftedEntry with s =>
  VeriTile.Bench.Repairs.TritonAttentionScalarABI.Source.preprocessShiftedTypedKernel .fp32 .fp32
    "Out" "DO" "L" "NewDO" "Delta" (constNat s "D_HEAD")
  checking constNat s "BLOCK_M" == 128

noncomputable def tritonAttention : ComputeKernel :=
  VeriTile.Bench.Repairs.TritonAttentionScalarABI.Source.forwardTypedKernel .fp32 .fp32
    "Q" "K" "V" "L" "M" "Out" (1 / 2) 16 8 2 1 16 8 2 1 16 8 2 1 16 8 2 1 1 2 4 8 2 2 2

reflect_kernel tritonAttention

private def tritonAttentionEntry := fixedEntry tritonAttention.mirror [2, 2, 1]
  { constants := [("BLOCK_M", 2), ("BLOCK_DMODEL", 2), ("BLOCK_N", 2)]
    scalars := [("sm_scale", 0.5), ("stride_qz", 16), ("stride_qh", 8), ("stride_qm", 2),
      ("stride_qk", 1), ("stride_kz", 16), ("stride_kh", 8), ("stride_kn", 2), ("stride_kk", 1),
      ("stride_vz", 16), ("stride_vh", 8), ("stride_vk", 2), ("stride_vn", 1), ("stride_oz", 16),
      ("stride_oh", 8), ("stride_om", 2), ("stride_on", 1), ("Z", 1), ("H", 2), ("N_CTX", 4),
      ("D0", 8)] }
  [⟨"Q", .fp32, [1, 2, 4, 2], none⟩, ⟨"K", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"V", .fp32, [1, 2, 4, 2], none⟩]
  [⟨"L", .fp32, [2, 4], none⟩, ⟨"M", .fp32, [2, 4], none⟩, ⟨"Out", .fp32, [1, 2, 4, 2], none⟩]

#guard entry_matches% tritonAttention tritonAttentionEntry with s =>
  VeriTile.Bench.Repairs.TritonAttentionScalarABI.Source.forwardTypedKernel .fp32 .fp32
    "Q" "K" "V" "L" "M" "Out" (scalarReal s "sm_scale") (scalarNat s "stride_qz")
    (scalarNat s "stride_qh") (scalarNat s "stride_qm") (scalarNat s "stride_qk")
    (scalarNat s "stride_kz") (scalarNat s "stride_kh") (scalarNat s "stride_kn")
    (scalarNat s "stride_kk") (scalarNat s "stride_vz") (scalarNat s "stride_vh")
    (scalarNat s "stride_vk") (scalarNat s "stride_vn") (scalarNat s "stride_oz")
    (scalarNat s "stride_oh") (scalarNat s "stride_om") (scalarNat s "stride_on") (scalarNat s "Z")
    (scalarNat s "H") (scalarNat s "N_CTX") (scalarNat s "D0") (constNat s "BLOCK_M")
    (constNat s "BLOCK_DMODEL") (constNat s "BLOCK_N")

noncomputable def attentionFwdTriton3 : ComputeKernel :=
  VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.sourceKernel "Q" "K" "V" "M" "Out" "L" (1 / 2)
    12 6 2 1 6 6 2 1 6 6 2 1 16 8 2 1 1 2 1 3 4 3 0 0 2 2 2
    Bool.false Bool.false Bool.true Bool.true Bool.false Bool.false

reflect_kernel attentionFwdTriton3

-- END and INIT launch: `L` is neither read nor written, so it is passed as an input buffer.
private def attentionFwdTriton3Entry := fixedEntry attentionFwdTriton3.mirror [2, 2]
  { constants := [("IS_EVEN_M", 0), ("IS_EVEN_N", 0), ("BLOCK_M", 2), ("BLOCK_DMODEL", 2),
      ("BLOCK_N", 2), ("END", 1), ("INIT", 1), ("SLIDING_WINDOW", 0),
      ("COMPLEMENT_SLIDING_WINDOW", 0)]
    scalars := [("sm_scale", 0.5), ("stride_qz", 12), ("stride_qh", 6), ("stride_qm", 2),
      ("stride_qk", 1), ("stride_kz", 6), ("stride_kh", 6), ("stride_kn", 2), ("stride_kk", 1),
      ("stride_vz", 6), ("stride_vh", 6), ("stride_vk", 2), ("stride_vn", 1), ("stride_oz", 16),
      ("stride_oh", 8), ("stride_om", 2), ("stride_on", 1), ("Z", 1), ("H", 2), ("H_KV", 1),
      ("N_CTX", 3), ("ROUND_CTX", 4), ("NKV_CTX", 3), ("sliding_window_offset", 0),
      ("sliding_window_size", 0)] }
  [⟨"Q", .fp32, [1, 2, 3, 2], none⟩, ⟨"K", .fp32, [1, 1, 3, 2], none⟩,
    ⟨"V", .fp32, [1, 1, 3, 2], none⟩, ⟨"L", .fp32, [2, 4], none⟩]
  [⟨"M", .fp32, [2, 4], none⟩, ⟨"Out", .fp32, [1, 2, 4, 2], none⟩]

#guard entry_matches% attentionFwdTriton3 attentionFwdTriton3Entry with s =>
  VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.sourceKernel "Q" "K" "V" "M" "Out" "L"
    (scalarReal s "sm_scale") (scalarNat s "stride_qz") (scalarNat s "stride_qh")
    (scalarNat s "stride_qm") (scalarNat s "stride_qk") (scalarNat s "stride_kz")
    (scalarNat s "stride_kh") (scalarNat s "stride_kn") (scalarNat s "stride_kk")
    (scalarNat s "stride_vz") (scalarNat s "stride_vh") (scalarNat s "stride_vk")
    (scalarNat s "stride_vn") (scalarNat s "stride_oz") (scalarNat s "stride_oh")
    (scalarNat s "stride_om") (scalarNat s "stride_on") (scalarNat s "Z") (scalarNat s "H")
    (scalarNat s "H_KV") (scalarNat s "N_CTX") (scalarNat s "ROUND_CTX") (scalarNat s "NKV_CTX")
    (scalarInt s "sliding_window_offset") (scalarInt s "sliding_window_size")
    (constNat s "BLOCK_M") (constNat s "BLOCK_DMODEL") (constNat s "BLOCK_N")
    (constBool s "IS_EVEN_M") (constBool s "IS_EVEN_N") (constBool s "END") (constBool s "INIT")
    (constBool s "SLIDING_WINDOW") (constBool s "COMPLEMENT_SLIDING_WINDOW")

/-! ### Sparse attention -/

/-- `softmax_scale` is a runtime FP32 register of the body; `bindScalars` supplies it. -/
noncomputable def blockSparseAttn : ComputeKernel :=
  VeriTile.Bench.Repairs.BlockSparseAttn.KernelOnly.originalKernel "out" "Q" "K" "V"
    "layout_csr_row_indices" "layout_csr_col_indices" 4 6 2 40 20 4 1 20 20 4 1 20 20 4 1
    40 20 4 2 1 5 2 2 2 2 Bool.false Bool.false

reflect_kernel blockSparseAttn

private def blockSparseAttnEntry :=
  fixedEntry (bindScalars blockSparseAttn.mirror [] [("softmax_scale", 0.5)]) [3, 2, 2]
  { constants := [("BLOCK_M", 2), ("EVEN_M", 0), ("BLOCK_N", 2), ("EVEN_N", 0), ("BLOCK_D", 2),
      ("NUM_D_BLOCKS", 2)]
    scalars := [("layout_csr_row_stride_h", 4), ("layout_csr_col_stride_h", 6), ("num_layout", 2),
      ("softmax_scale", 0.5), ("stride_qb", 40), ("stride_qh", 20), ("stride_qm", 4),
      ("stride_qd", 1), ("stride_kb", 20), ("stride_kh", 20), ("stride_kn", 4), ("stride_kd", 1),
      ("stride_vb", 20), ("stride_vh", 20), ("stride_vn", 4), ("stride_vd", 1), ("stride_ob", 40),
      ("stride_oh", 20), ("stride_om", 4), ("num_heads", 2), ("num_kv_heads", 1),
      ("total_seq_len", 5)] }
  [⟨"Q", .fp32, [1, 2, 5, 4], none⟩, ⟨"K", .fp32, [1, 1, 5, 4], none⟩,
    ⟨"V", .fp32, [1, 1, 5, 4], none⟩, ⟨"layout_csr_row_indices", .int32, [2, 4], none⟩,
    ⟨"layout_csr_col_indices", .int32, [2, 6], none⟩]
  [⟨"out", .fp32, [1, 2, 5, 4], none⟩]

#guard entry_matches% blockSparseAttn blockSparseAttnEntry with s =>
  VeriTile.Bench.Repairs.BlockSparseAttn.KernelOnly.originalKernel "out" "Q" "K" "V"
    "layout_csr_row_indices" "layout_csr_col_indices" (scalarNat s "layout_csr_row_stride_h")
    (scalarNat s "layout_csr_col_stride_h") (scalarNat s "num_layout") (scalarNat s "stride_qb")
    (scalarNat s "stride_qh") (scalarNat s "stride_qm") (scalarNat s "stride_qd")
    (scalarNat s "stride_kb") (scalarNat s "stride_kh") (scalarNat s "stride_kn")
    (scalarNat s "stride_kd") (scalarNat s "stride_vb") (scalarNat s "stride_vh")
    (scalarNat s "stride_vn") (scalarNat s "stride_vd") (scalarNat s "stride_ob")
    (scalarNat s "stride_oh") (scalarNat s "stride_om") (scalarNat s "num_heads")
    (scalarNat s "num_kv_heads") (scalarNat s "total_seq_len") (constNat s "BLOCK_M")
    (constNat s "BLOCK_N") (constNat s "BLOCK_D") (constNat s "NUM_D_BLOCKS")
    (constBool s "EVEN_M") (constBool s "EVEN_N")

/-! ### Linear and parallel attention forward kernels -/

noncomputable def lightningAttention : ComputeKernel :=
  VeriTile.Bench.Repairs.LightningAttention.KernelOnly.forwardKernel
    { B := 1, H := 2, N := 3, D := 2, E := 4, BT := 2, BM := 2, NT := 2, CB := 1, NC := 2 }

reflect_kernel lightningAttention

private def lightningAttentionEntry := fixedEntry lightningAttention.mirror [2, 2]
  { constants := [("b", 1), ("h", 2), ("n", 3), ("d", 2), ("e", 4), ("BLOCK", 2),
      ("NUM_BLOCK", 2), ("BLOCK_MODEL", 2)] }
  [⟨"query", .fp32, [1, 2, 3, 2], none⟩, ⟨"key", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"value", .fp32, [1, 2, 3, 4], none⟩]
  [⟨"output", .fp32, [1, 2, 3, 4], none⟩]

-- The forward body does not read `CB`/`NC` (backward chunking); they keep the fixed values.
#guard entry_matches% lightningAttention lightningAttentionEntry with s =>
  VeriTile.Bench.Repairs.LightningAttention.KernelOnly.forwardKernel
    { B := constNat s "b", H := constNat s "h", N := constNat s "n", D := constNat s "d",
      E := constNat s "e", BT := constNat s "BLOCK", BM := constNat s "BLOCK_MODEL",
      NT := constNat s "NUM_BLOCK", CB := 1, NC := 2 }

noncomputable def parallelAttention : ComputeKernel :=
  VeriTile.Bench.Repairs.ParallelAttentionKernel.forwardPastedKernel "q" "k" "v" "o" "z"
    12 2 1 12 2 1 1 2 6 (1 / 2) 2 2 4 2 2 2

reflect_kernel parallelAttention

private def parallelAttentionEntry := fixedEntry parallelAttention.mirror [1, 2, 2]
  { constants := [("K", 2), ("V", 2), ("BTL", 4), ("BTS", 2), ("BK", 2), ("BV", 2)]
    scalars := [("s_qk_h", 12), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 12), ("s_vo_t", 2),
      ("s_vo_d", 1), ("scale", 0.5), ("B", 1), ("H", 2), ("T", 6)] }
  [⟨"q", .fp32, [1, 2, 6, 2], none⟩, ⟨"k", .fp32, [1, 2, 6, 2], none⟩,
    ⟨"v", .fp32, [1, 2, 6, 2], none⟩]
  [⟨"o", .fp32, [1, 1, 2, 6, 2], none⟩, ⟨"z", .fp32, [1, 1, 2, 6], none⟩]

#guard entry_matches% parallelAttention parallelAttentionEntry with s =>
  VeriTile.Bench.Repairs.ParallelAttentionKernel.forwardPastedKernel "q" "k" "v" "o" "z"
    (scalarNat s "s_qk_h") (scalarNat s "s_qk_t") (scalarNat s "s_qk_d") (scalarNat s "s_vo_h")
    (scalarNat s "s_vo_t") (scalarNat s "s_vo_d") (scalarNat s "B") (scalarNat s "H")
    (scalarNat s "T") (scalarReal s "scale") (constNat s "K") (constNat s "V") (constNat s "BTL")
    (constNat s "BTS") (constNat s "BK") (constNat s "BV")

noncomputable def parallelRetention : ComputeKernel :=
  VeriTile.Bench.Repairs.ParallelRetentionAttention.Kernel.forwardPastedKernel "q" "k" "v" "o"
    12 2 1 12 2 1 1 2 6 (1 / 2) 4 2 2 2 2 2

reflect_kernel parallelRetention

private def parallelRetentionEntry := fixedEntry parallelRetention.mirror [1, 2, 2]
  { constants := [("BTL", 4), ("BTS", 2), ("BK", 2), ("BV", 2), ("DK", 2), ("DV", 2)]
    scalars := [("s_qk_h", 12), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 12), ("s_vo_t", 2),
      ("s_vo_d", 1), ("B", 1), ("H", 2), ("T", 6), ("scale", 0.5)] }
  [⟨"q", .fp32, [1, 2, 6, 2], none⟩, ⟨"k", .fp32, [1, 2, 6, 2], none⟩,
    ⟨"v", .fp32, [1, 2, 6, 2], none⟩]
  [⟨"o", .fp32, [1, 1, 2, 6, 2], none⟩]

#guard entry_matches% parallelRetention parallelRetentionEntry with s =>
  VeriTile.Bench.Repairs.ParallelRetentionAttention.Kernel.forwardPastedKernel "q" "k" "v" "o"
    (scalarNat s "s_qk_h") (scalarNat s "s_qk_t") (scalarNat s "s_qk_d") (scalarNat s "s_vo_h")
    (scalarNat s "s_vo_t") (scalarNat s "s_vo_d") (scalarNat s "B") (scalarNat s "H")
    (scalarNat s "T") (scalarReal s "scale") (constNat s "BTL") (constNat s "BTS")
    (constNat s "BK") (constNat s "BV") (constNat s "DK") (constNat s "DV")

noncomputable def parallelAttentionBackward : ComputeKernel :=
  VeriTile.Bench.Repairs.ParallelAttentionKernel.backwardPastedKernel
    "q" "k" "v" "do" "dz" "dq" "dk" "dv" 12 2 1 12 2 1 (1 / 2) 1 2 6 2 2 4 2 2 2

reflect_kernel parallelAttentionBackward

private def parallelAttentionBackwardEntry := fixedEntry parallelAttentionBackward.mirror [1, 2, 2]
  { constants := [("B", 1), ("H", 2), ("T", 6), ("K", 2), ("V", 2), ("BTL", 4), ("BTS", 2), ("BK", 2), ("BV", 2)]
    scalars := [("s_qk_h", 12), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 12), ("s_vo_t", 2), ("s_vo_d", 1), ("scale", 0.5)] }
  [⟨"q", .fp32, [1, 2, 6, 2], none⟩,
    ⟨"k", .fp32, [1, 2, 6, 2], none⟩,
    ⟨"v", .fp32, [1, 2, 6, 2], none⟩,
    ⟨"do", .fp32, [1, 2, 6, 2], none⟩,
    ⟨"dz", .fp32, [1, 2, 6], none⟩]
  [⟨"dq", .fp32, [1, 1, 2, 6, 2], none⟩,
    ⟨"dk", .fp32, [1, 1, 2, 6, 2], none⟩,
    ⟨"dv", .fp32, [1, 1, 2, 6, 2], none⟩]

#guard entry_matches% parallelAttentionBackward parallelAttentionBackwardEntry with s =>
  VeriTile.Bench.Repairs.ParallelAttentionKernel.backwardPastedKernel
    "q" "k" "v" "do" "dz" "dq" "dk" "dv" (scalarNat s "s_qk_h") (scalarNat s "s_qk_t") (scalarNat s
    "s_qk_d") (scalarNat s "s_vo_h") (scalarNat s "s_vo_t") (scalarNat s "s_vo_d") (scalarReal s "scale")
    (constNat s "B") (constNat s "H") (constNat s "T") (constNat s "K") (constNat s "V") (constNat s "BTL")
    (constNat s "BTS") (constNat s "BK") (constNat s "BV")

noncomputable def parallelAttentionFusedBackward : ComputeKernel :=
  VeriTile.Bench.Repairs.ParallelAttentionKernel.fusedBackwardKernel
    "q" "k" "v" "do" "dz" "dq" "dk" "dv" 12 2 1 12 2 1 (1 / 2) 1 2 6 2 2 4 2 2 2

reflect_kernel parallelAttentionFusedBackward

private def parallelAttentionFusedBackwardEntry := fixedEntry parallelAttentionFusedBackward.mirror [1, 2, 2]
  { constants := [("B", 1), ("H", 2), ("T", 6), ("K", 2), ("V", 2), ("BTL", 4), ("BTS", 2), ("BK", 2), ("BV", 2)]
    scalars := [("s_qk_h", 12), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 12), ("s_vo_t", 2), ("s_vo_d", 1), ("scale", 0.5)] }
  [⟨"q", .fp32, [1, 2, 6, 2], none⟩,
    ⟨"k", .fp32, [1, 2, 6, 2], none⟩,
    ⟨"v", .fp32, [1, 2, 6, 2], none⟩,
    ⟨"do", .fp32, [1, 2, 6, 2], none⟩,
    ⟨"dz", .fp32, [1, 2, 6], none⟩]
  [⟨"dq", .fp32, [1, 1, 2, 6, 2], none⟩,
    ⟨"dk", .fp32, [1, 1, 2, 6, 2], none⟩,
    ⟨"dv", .fp32, [1, 1, 2, 6, 2], none⟩]

#guard entry_matches% parallelAttentionFusedBackward parallelAttentionFusedBackwardEntry with s =>
  VeriTile.Bench.Repairs.ParallelAttentionKernel.fusedBackwardKernel
    "q" "k" "v" "do" "dz" "dq" "dk" "dv" (scalarNat s "s_qk_h") (scalarNat s "s_qk_t") (scalarNat s
    "s_qk_d") (scalarNat s "s_vo_h") (scalarNat s "s_vo_t") (scalarNat s "s_vo_d") (scalarReal s "scale")
    (constNat s "B") (constNat s "H") (constNat s "T") (constNat s "K") (constNat s "V") (constNat s "BTL")
    (constNat s "BTS") (constNat s "BK") (constNat s "BV")

noncomputable def parallelRetentionBackward : ComputeKernel :=
  VeriTile.Bench.Repairs.ParallelRetentionAttention.Kernel.backwardPastedKernel
    "q" "k" "v" "do" "dq" "dk" "dv" 12 2 1 12 2 1 1 2 6 (1 / 2) 4 2 2 2 2 2

reflect_kernel parallelRetentionBackward

private def parallelRetentionBackwardEntry := fixedEntry parallelRetentionBackward.mirror [1, 2, 2]
  { constants := [("BTL", 4), ("BTS", 2), ("BK", 2), ("BV", 2), ("DK", 2), ("DV", 2)]
    scalars := [("s_qk_h", 12), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 12), ("s_vo_t", 2), ("s_vo_d", 1), ("B", 1), ("H", 2), ("T", 6), ("scale", 0.5)] }
  [⟨"q", .fp32, [1, 2, 6, 2], none⟩,
    ⟨"k", .fp32, [1, 2, 6, 2], none⟩,
    ⟨"v", .fp32, [1, 2, 6, 2], none⟩,
    ⟨"do", .fp32, [1, 2, 6, 2], none⟩]
  [⟨"dq", .fp32, [1, 1, 2, 6, 2], none⟩,
    ⟨"dk", .fp32, [1, 1, 2, 6, 2], none⟩,
    ⟨"dv", .fp32, [1, 1, 2, 6, 2], none⟩]

#guard entry_matches% parallelRetentionBackward parallelRetentionBackwardEntry with s =>
  VeriTile.Bench.Repairs.ParallelRetentionAttention.Kernel.backwardPastedKernel
    "q" "k" "v" "do" "dq" "dk" "dv" (scalarNat s "s_qk_h") (scalarNat s "s_qk_t") (scalarNat s "s_qk_d")
    (scalarNat s "s_vo_h") (scalarNat s "s_vo_t") (scalarNat s "s_vo_d") (scalarNat s "B") (scalarNat s
    "H") (scalarNat s "T") (scalarReal s "scale") (constNat s "BTL") (constNat s "BTS") (constNat s "BK")
    (constNat s "BV") (constNat s "DK") (constNat s "DV")

noncomputable def parallelRetentionFusedBackward : ComputeKernel :=
  VeriTile.Bench.Repairs.ParallelRetentionAttention.Kernel.fusedBackwardPastedKernel
    "q" "k" "v" "do" "dq" "dk" "dv" 12 2 1 12 2 1 1 2 6 (1 / 2) 4 2 2 2 2 2

reflect_kernel parallelRetentionFusedBackward

private def parallelRetentionFusedBackwardEntry := fixedEntry parallelRetentionFusedBackward.mirror [1, 2, 2]
  { constants := [("BTL", 4), ("BTS", 2), ("BK", 2), ("BV", 2), ("DK", 2), ("DV", 2)]
    scalars := [("s_qk_h", 12), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 12), ("s_vo_t", 2), ("s_vo_d", 1), ("B", 1), ("H", 2), ("T", 6), ("scale", 0.5)] }
  [⟨"q", .fp32, [1, 2, 6, 2], none⟩,
    ⟨"k", .fp32, [1, 2, 6, 2], none⟩,
    ⟨"v", .fp32, [1, 2, 6, 2], none⟩,
    ⟨"do", .fp32, [1, 2, 6, 2], none⟩]
  [⟨"dq", .fp32, [1, 1, 2, 6, 2], none⟩,
    ⟨"dk", .fp32, [1, 1, 2, 6, 2], none⟩,
    ⟨"dv", .fp32, [1, 1, 2, 6, 2], none⟩]

#guard entry_matches% parallelRetentionFusedBackward parallelRetentionFusedBackwardEntry with s =>
  VeriTile.Bench.Repairs.ParallelRetentionAttention.Kernel.fusedBackwardPastedKernel
    "q" "k" "v" "do" "dq" "dk" "dv" (scalarNat s "s_qk_h") (scalarNat s "s_qk_t") (scalarNat s "s_qk_d")
    (scalarNat s "s_vo_h") (scalarNat s "s_vo_t") (scalarNat s "s_vo_d") (scalarNat s "B") (scalarNat s
    "H") (scalarNat s "T") (scalarReal s "scale") (constNat s "BTL") (constNat s "BTS") (constNat s "BK")
    (constNat s "BV") (constNat s "DK") (constNat s "DV")

noncomputable def lightningIntraKernel : ComputeKernel :=
  VeriTile.Bench.Repairs.LightningAttention.KernelOnly.intraKernel
    { B := 1, H := 2, N := 3, D := 2, E := 2, BT := 2, BM := 2, NT := 2, CB := 1, NC := 2 }

reflect_kernel lightningIntraKernel

private def lightningIntraKernelEntry := fixedEntry lightningIntraKernel.mirror [2, 2]
  { constants := [("b", 1), ("h", 2), ("n", 3), ("d", 2), ("e", 2), ("BLOCK", 2),
      ("NUM_BLOCK", 2), ("CBLOCK", 1), ("NUM_CBLOCK", 2)] }
  [⟨"query", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"key", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"value", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"incoming", .fp32, [1, 2, 3, 2], none⟩]
  [⟨"queryGradient", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"keyGradient", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"valueGradient", .fp32, [1, 2, 3, 2], none⟩]

#guard entry_matches% lightningIntraKernel lightningIntraKernelEntry with s =>
  VeriTile.Bench.Repairs.LightningAttention.KernelOnly.intraKernel
    { B := constNat s "b", H := constNat s "h", N := constNat s "n", D := constNat s "d",
      E := constNat s "e", BT := constNat s "BLOCK", BM := 2, NT := constNat s "NUM_BLOCK",
      CB := constNat s "CBLOCK", NC := constNat s "NUM_CBLOCK" }

noncomputable def lightningIntraCandidateKernel : ComputeKernel :=
  VeriTile.Bench.Repairs.LightningAttention.KernelOnly.intraCandidateKernel
    { B := 1, H := 2, N := 3, D := 2, E := 2, BT := 2, BM := 2, NT := 2, CB := 1, NC := 2 }

reflect_kernel lightningIntraCandidateKernel

private def lightningIntraCandidateKernelEntry := fixedEntry lightningIntraCandidateKernel.mirror [2, 2]
  { constants := [("b", 1), ("h", 2), ("n", 3), ("d", 2), ("e", 2), ("BLOCK", 2),
      ("NUM_BLOCK", 2), ("CBLOCK", 1), ("NUM_CBLOCK", 2)] }
  [⟨"query", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"key", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"value", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"incoming", .fp32, [1, 2, 3, 2], none⟩]
  [⟨"queryGradient", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"keyGradient", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"valueGradient", .fp32, [1, 2, 3, 2], none⟩]

#guard entry_matches% lightningIntraCandidateKernel lightningIntraCandidateKernelEntry with s =>
  VeriTile.Bench.Repairs.LightningAttention.KernelOnly.intraCandidateKernel
    { B := constNat s "b", H := constNat s "h", N := constNat s "n", D := constNat s "d",
      E := constNat s "e", BT := constNat s "BLOCK", BM := 2, NT := constNat s "NUM_BLOCK",
      CB := constNat s "CBLOCK", NC := constNat s "NUM_CBLOCK" }

noncomputable def lightningInterKernel : ComputeKernel :=
  VeriTile.Bench.Repairs.LightningAttention.KernelOnly.interKernel
    { B := 1, H := 2, N := 3, D := 2, E := 2, BT := 2, BM := 2, NT := 2, CB := 1, NC := 2 }

reflect_kernel lightningInterKernel

private def lightningInterKernelEntry := fixedEntry lightningInterKernel.mirror [2]
  { constants := [("b", 1), ("h", 2), ("n", 3), ("d", 2), ("e", 2), ("BLOCK", 2),
      ("NUM_BLOCK", 2), ("CBLOCK", 1), ("NUM_CBLOCK", 2)] }
  [⟨"query", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"key", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"value", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"incoming", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"queryGradient", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"keyGradient", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"valueGradient", .fp32, [1, 2, 3, 2], none⟩]
  [⟨"queryGradient", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"keyGradient", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"valueGradient", .fp32, [1, 2, 3, 2], none⟩]

#guard entry_matches% lightningInterKernel lightningInterKernelEntry with s =>
  VeriTile.Bench.Repairs.LightningAttention.KernelOnly.interKernel
    { B := constNat s "b", H := constNat s "h", N := constNat s "n", D := constNat s "d",
      E := constNat s "e", BT := constNat s "BLOCK", BM := 2, NT := constNat s "NUM_BLOCK",
      CB := constNat s "CBLOCK", NC := constNat s "NUM_CBLOCK" }

noncomputable def lightningInterCandidateKernel : ComputeKernel :=
  VeriTile.Bench.Repairs.LightningAttention.KernelOnly.interCandidateKernel
    { B := 1, H := 2, N := 3, D := 2, E := 2, BT := 2, BM := 2, NT := 2, CB := 1, NC := 2 }

reflect_kernel lightningInterCandidateKernel

private def lightningInterCandidateKernelEntry := fixedEntry lightningInterCandidateKernel.mirror [2]
  { constants := [("b", 1), ("h", 2), ("n", 3), ("d", 2), ("e", 2), ("BLOCK", 2),
      ("NUM_BLOCK", 2), ("CBLOCK", 1), ("NUM_CBLOCK", 2)] }
  [⟨"query", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"key", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"value", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"incoming", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"queryGradient", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"keyGradient", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"valueGradient", .fp32, [1, 2, 3, 2], none⟩]
  [⟨"queryGradient", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"keyGradient", .fp32, [1, 2, 3, 2], none⟩,
    ⟨"valueGradient", .fp32, [1, 2, 3, 2], none⟩]

#guard entry_matches% lightningInterCandidateKernel lightningInterCandidateKernelEntry with s =>
  VeriTile.Bench.Repairs.LightningAttention.KernelOnly.interCandidateKernel
    { B := constNat s "b", H := constNat s "h", N := constNat s "n", D := constNat s "d",
      E := constNat s "e", BT := constNat s "BLOCK", BM := 2, NT := constNat s "NUM_BLOCK",
      CB := constNat s "CBLOCK", NC := constNat s "NUM_CBLOCK" }

noncomputable def tritonBackward : ComputeKernel :=
  VeriTile.Bench.Repairs.TritonAttentionScalarABI.Source.backwardTypedKernel .fp32
    "Q" "K" "V" "Out" "DO" "DQ" "DK" "DV" "L" "M" "D" (1 / 2) 16 8 2 1 16 8 2 1 16 8 2 1 1 2 4 8 2 2 2

reflect_kernel tritonBackward

private def tritonBackwardEntry := fixedEntry tritonBackward.mirror [2]
  { constants := [("BLOCK_M", 2), ("BLOCK_DMODEL", 2), ("BLOCK_N", 2)]
    scalars := [("sm_scale", 0.5), ("stride_qz", 16), ("stride_qh", 8), ("stride_qm", 2), ("stride_qk", 1), ("stride_kz", 16), ("stride_kh", 8), ("stride_kn", 2), ("stride_kk", 1), ("stride_vz", 16), ("stride_vh", 8), ("stride_vk", 2), ("stride_vn", 1), ("Z", 1), ("H", 2), ("N_CTX", 4), ("D0", 8), ("num_block", 2)] }
  [⟨"Q", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"K", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"V", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"Out", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"DO", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"DQ", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"L", .fp32, [2, 4], none⟩,
    ⟨"M", .fp32, [2, 4], none⟩,
    ⟨"D", .fp32, [2, 4], none⟩]
  [⟨"DQ", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"DK", .fp32, [1, 2, 4, 2], none⟩,
    ⟨"DV", .fp32, [1, 2, 4, 2], none⟩]

#guard entry_matches% tritonBackward tritonBackwardEntry with s =>
  VeriTile.Bench.Repairs.TritonAttentionScalarABI.Source.backwardTypedKernel .fp32
    "Q" "K" "V" "Out" "DO" "DQ" "DK" "DV" "L" "M" "D" (scalarReal s "sm_scale") (scalarNat s "stride_qz")
    (scalarNat s "stride_qh") (scalarNat s "stride_qm") (scalarNat s "stride_qk") (scalarNat s "stride_kz")
    (scalarNat s "stride_kh") (scalarNat s "stride_kn") (scalarNat s "stride_kk") (scalarNat s "stride_vz")
    (scalarNat s "stride_vh") (scalarNat s "stride_vk") (scalarNat s "stride_vn") (scalarNat s "Z")
    (scalarNat s "H") (scalarNat s "N_CTX") (scalarNat s "D0") (scalarNat s "num_block") (constNat s
    "BLOCK_M") (constNat s "BLOCK_DMODEL")
  checking (constNat s "BLOCK_N" == constNat s "BLOCK_M")

/-! ### Attention with an FP16 `out_dtype` dot (#1384) -/

/-- The head tile is the source's fixed 128 lanes masked to 96 channels, so `Q`, `K`, `V`
and `Out` have 96 channels. `STAGE` is only passed on as `4 - STAGE`, which the inner loop ignores. -/
noncomputable def attentionFwdTriton2 : ComputeKernel :=
  VeriTile.Bench.Repairs.AttentionFwdTriton2.originalKernel "Q" "K" "V" "Q_scale" "K_scale" "Out"
    576 288 96 1 576 288 96 1 576 288 96 1 576 288 96 1 1 2 3 96 2 2 1

reflect_kernel attentionFwdTriton2

private def attentionFwdTriton2Entry := fixedEntry attentionFwdTriton2.mirror [2, 2]
  { constants := [("HEAD_DIM", 96), ("BLOCK_M", 2), ("BLOCK_N", 2), ("STAGE", 1)]
    scalars := [("stride_qz", 576), ("stride_qh", 288), ("stride_qm", 96), ("stride_qk", 1),
      ("stride_kz", 576), ("stride_kh", 288), ("stride_kn", 96), ("stride_kk", 1),
      ("stride_vz", 576), ("stride_vh", 288), ("stride_vk", 96), ("stride_vn", 1),
      ("stride_oz", 576), ("stride_oh", 288), ("stride_om", 96), ("stride_on", 1), ("Z", 1),
      ("H", 2), ("N_CTX", 3)] }
  [⟨"Q", .fp32, [1, 2, 3, 96], none⟩, ⟨"K", .fp32, [1, 2, 3, 96], none⟩,
    ⟨"V", .fp32, [1, 2, 3, 96], none⟩, ⟨"Q_scale", .fp32, [1, 2, 2], none⟩,
    ⟨"K_scale", .fp32, [1, 2, 2], none⟩]
  [⟨"Out", .bf16, [1, 2, 3, 96], none⟩]

#guard entry_matches% attentionFwdTriton2 attentionFwdTriton2Entry with s =>
  VeriTile.Bench.Repairs.AttentionFwdTriton2.originalKernel "Q" "K" "V" "Q_scale" "K_scale" "Out"
    (scalarNat s "stride_qz") (scalarNat s "stride_qh") (scalarNat s "stride_qm")
    (scalarNat s "stride_qk") (scalarNat s "stride_kz") (scalarNat s "stride_kh")
    (scalarNat s "stride_kn") (scalarNat s "stride_kk") (scalarNat s "stride_vz")
    (scalarNat s "stride_vh") (scalarNat s "stride_vk") (scalarNat s "stride_vn")
    (scalarNat s "stride_oz") (scalarNat s "stride_oh") (scalarNat s "stride_om")
    (scalarNat s "stride_on") (scalarNat s "Z") (scalarNat s "H") (scalarNat s "N_CTX")
    (constNat s "HEAD_DIM") (constNat s "BLOCK_M") (constNat s "BLOCK_N") (constNat s "STAGE")

/-- `STAGE = 3` (the wrapper's choice) is `FIRST_DIAGONAL = false`: an off-diagonal pass, then the
causal diagonal pass. `HEAD_DIM = 3` below `BLOCK_DMODEL = 4` exercises the channel mask. -/
noncomputable def attnFwdTriton : ComputeKernel :=
  VeriTile.Bench.Repairs.AttnFwdTriton.originalKernel "Q" "K" "V" "Q_scale" "K_scale" "Out"
    30 15 3 1 30 15 3 1 30 15 3 1 30 15 3 1 1 2 5 3 4 4 2 Bool.false

reflect_kernel attnFwdTriton

private def attnFwdTritonEntry := fixedEntry attnFwdTriton.mirror [2, 2]
  { constants := [("HEAD_DIM", 3), ("BLOCK_DMODEL", 4), ("BLOCK_M", 4), ("BLOCK_N", 2),
      ("STAGE", 3)]
    scalars := [("stride_qz", 30), ("stride_qh", 15), ("stride_qm", 3), ("stride_qk", 1),
      ("stride_kz", 30), ("stride_kh", 15), ("stride_kn", 3), ("stride_kk", 1),
      ("stride_vz", 30), ("stride_vh", 15), ("stride_vk", 3), ("stride_vn", 1),
      ("stride_oz", 30), ("stride_oh", 15), ("stride_om", 3), ("stride_on", 1), ("Z", 1),
      ("H", 2), ("N_CTX", 5)] }
  [⟨"Q", .fp32, [1, 2, 5, 3], none⟩, ⟨"K", .fp32, [1, 2, 5, 3], none⟩,
    ⟨"V", .fp32, [1, 2, 5, 3], none⟩, ⟨"Q_scale", .fp32, [1, 2, 2], none⟩,
    ⟨"K_scale", .fp32, [1, 2, 3], none⟩]
  [⟨"Out", .bf16, [1, 2, 5, 3], none⟩]

#guard entry_matches% attnFwdTriton attnFwdTritonEntry with s =>
  VeriTile.Bench.Repairs.AttnFwdTriton.originalKernel "Q" "K" "V" "Q_scale" "K_scale" "Out"
    (scalarNat s "stride_qz") (scalarNat s "stride_qh") (scalarNat s "stride_qm")
    (scalarNat s "stride_qk") (scalarNat s "stride_kz") (scalarNat s "stride_kh")
    (scalarNat s "stride_kn") (scalarNat s "stride_kk") (scalarNat s "stride_vz")
    (scalarNat s "stride_vh") (scalarNat s "stride_vk") (scalarNat s "stride_vn")
    (scalarNat s "stride_oz") (scalarNat s "stride_oh") (scalarNat s "stride_om")
    (scalarNat s "stride_on") (scalarNat s "Z") (scalarNat s "H") (scalarNat s "N_CTX")
    (constNat s "HEAD_DIM") (constNat s "BLOCK_DMODEL") (constNat s "BLOCK_M")
    (constNat s "BLOCK_N") (constNat s "STAGE" == 2)
  checking constNat s "STAGE" == 2 || constNat s "STAGE" == 3

/-! ### Sparse attention with natural-number metadata loads (#1384) -/

/-- The five int32 metadata ports are read through `with_triton_natural_reads`, so the file
executor decodes them as `nat` after checking that every value is non-negative. The
`dtype = tl.float16` constexpr is fixed by the `FP16` declaration and is not a launch setting.
`sm_scale` is a runtime FP32 register of the body; `bindScalars` supplies it. -/
noncomputable def mixedSparseAttention : ComputeKernel :=
  VeriTile.Bench.Repairs.MixedSparseAttention.Whole002.TypedSource.FP16.sourceKernel "Q" "K" "V"
    ⟨"seqlens"⟩ (1 / 2) ⟨"block_count"⟩ ⟨"block_offset"⟩ ⟨"column_count"⟩ ⟨"column_index"⟩ "Out"
    40 20 4 1 40 20 4 1 40 20 4 1 40 20 4 1 1 2 5 3 2 3 2 2 4

reflect_kernel mixedSparseAttention

private def mixedSparseAttentionEntry :=
  fixedEntry (bindScalars mixedSparseAttention.mirror [] [("sm_scale", 0.5)]) [3, 2]
  { constants := [("BLOCK_M", 2), ("BLOCK_N", 2), ("BLOCK_DMODEL", 4)]
    scalars := [("sm_scale", 0.5), ("stride_qz", 40), ("stride_qh", 20), ("stride_qm", 4),
      ("stride_qk", 1),
      ("stride_kz", 40), ("stride_kh", 20), ("stride_kn", 4), ("stride_kk", 1),
      ("stride_vz", 40), ("stride_vh", 20), ("stride_vn", 4), ("stride_vk", 1),
      ("stride_oz", 40), ("stride_oh", 20), ("stride_om", 4), ("stride_ok", 1), ("Z", 1),
      ("H", 2), ("N_CTX", 5), ("NUM_ROWS", 3), ("NNZ_S", 2), ("NNZ_V", 3)] }
  [⟨"Q", .fp32, [1, 2, 5, 4], none⟩, ⟨"K", .fp32, [1, 2, 5, 4], none⟩,
    ⟨"V", .fp32, [1, 2, 5, 4], none⟩, ⟨"seqlens", .int32, [1], none⟩,
    ⟨"block_count", .int32, [1, 2, 3], none⟩, ⟨"block_offset", .int32, [1, 2, 3, 2], none⟩,
    ⟨"column_count", .int32, [1, 2, 3], none⟩, ⟨"column_index", .int32, [1, 2, 3, 3], none⟩]
  [⟨"Out", .fp32, [1, 2, 5, 4], none⟩]

#guard entry_matches% mixedSparseAttention mixedSparseAttentionEntry with s =>
  VeriTile.Bench.Repairs.MixedSparseAttention.Whole002.TypedSource.FP16.sourceKernel "Q" "K" "V"
    ⟨"seqlens"⟩ (scalarReal s "sm_scale") ⟨"block_count"⟩ ⟨"block_offset"⟩ ⟨"column_count"⟩
    ⟨"column_index"⟩ "Out"
    (scalarNat s "stride_qz") (scalarNat s "stride_qh") (scalarNat s "stride_qm")
    (scalarNat s "stride_qk") (scalarNat s "stride_kz") (scalarNat s "stride_kh")
    (scalarNat s "stride_kn") (scalarNat s "stride_kk") (scalarNat s "stride_vz")
    (scalarNat s "stride_vh") (scalarNat s "stride_vn") (scalarNat s "stride_vk")
    (scalarNat s "stride_oz") (scalarNat s "stride_oh") (scalarNat s "stride_om")
    (scalarNat s "stride_ok") (scalarNat s "Z") (scalarNat s "H") (scalarNat s "N_CTX")
    (scalarNat s "NUM_ROWS") (scalarNat s "NNZ_S") (scalarNat s "NNZ_V") (constNat s "BLOCK_M")
    (constNat s "BLOCK_N") (constNat s "BLOCK_DMODEL")

/-! ### Binary64 attention with FP16 result storage (#1430)

The relative-bias kernels fix OUT_DTYPE to FP16. The llama body takes its
runtime sm_scale via bindScalars. The last three launches exercise 16 × 16
kernel tiles independently of the wrappers' larger scheduling choices. -/

noncomputable def attentionKernel : ComputeKernel :=
  VeriTile.Bench.Repairs.AttentionKernel.Whole001.TypedSource.originalKernel .fp16
    "Q" "K" "V" "B0" "Out"
    48 48 16 1 48 48 16 1 48 48 16 1 48 48 16 1
    384 384 128 1 1 3 0 (1 / 2) .fp16 64 128 16 16 16

reflect_kernel attentionKernel

private def attentionKernelEntry :=
  fixedEntry attentionKernel.mirror [1, 1, 1]
  { constants := [("BIAS_LAST_SIZE", 64), ("B0_NUMEL", 128), ("BLOCK_DMODEL", 16), ("BLOCK_M", 16),
      ("BLOCK_N", 16)]
    scalars := [("sm_scale", 0.5), ("stride_qz", 48), ("stride_qh", 48), ("stride_qm", 16),
      ("stride_qk", 1), ("stride_kz", 48), ("stride_kh", 48), ("stride_kn", 16),
      ("stride_kk", 1), ("stride_vz", 48), ("stride_vh", 48), ("stride_vk", 16),
      ("stride_vn", 1), ("stride_oz", 48), ("stride_oh", 48), ("stride_om", 16),
      ("stride_on", 1), ("stride_b0z", 384), ("stride_b0h", 384), ("stride_b0m", 128),
      ("Z", 1), ("H", 1), ("N_CTX", 3), ("P_SEQ", 0)] }
  [⟨"Q", .fp16, [1, 1, 3, 16], none⟩, ⟨"K", .fp16, [1, 1, 3, 16], none⟩,
    ⟨"V", .fp16, [1, 1, 3, 16], none⟩, ⟨"B0", .fp16, [1, 1, 3, 128], none⟩]
  [⟨"Out", .fp16, [1, 1, 3, 16], none⟩] (fp16 := .rne)

#guard entry_matches% attentionKernel attentionKernelEntry with s =>
  VeriTile.Bench.Repairs.AttentionKernel.Whole001.TypedSource.originalKernel .fp16
    "Q" "K" "V" "B0" "Out"
    (scalarNat s "stride_qz") (scalarNat s "stride_qh") (scalarNat s "stride_qm")
    (scalarNat s "stride_qk") (scalarNat s "stride_kz") (scalarNat s "stride_kh")
    (scalarNat s "stride_kn") (scalarNat s "stride_kk") (scalarNat s "stride_vz")
    (scalarNat s "stride_vh") (scalarNat s "stride_vk") (scalarNat s "stride_vn")
    (scalarNat s "stride_oz") (scalarNat s "stride_oh") (scalarNat s "stride_om")
    (scalarNat s "stride_on") (scalarNat s "stride_b0z") (scalarNat s "stride_b0h")
    (scalarNat s "stride_b0m") (scalarNat s "Z") (scalarNat s "H")
    (scalarNat s "N_CTX") (scalarNat s "P_SEQ") (scalarReal s "sm_scale")
    .fp16 (constNat s "BIAS_LAST_SIZE") (constNat s "B0_NUMEL")
    (constNat s "BLOCK_DMODEL") (constNat s "BLOCK_M") (constNat s "BLOCK_N")

noncomputable def attentionAligned : ComputeKernel :=
  VeriTile.Bench.Repairs.AttentionKernelAligned.Pasted.originalHalfKernel
    "Q" "K" "V" "B0" "Out"
    48 48 16 1 48 48 16 1 48 48 16 1 48 48 16 1
    384 384 128 1 1 3 0 (1 / 2) 64 128 16 16 16

reflect_kernel attentionAligned

private def attentionAlignedEntry :=
  fixedEntry attentionAligned.mirror [1, 1, 1]
  { constants := [("BIAS_LAST_SIZE", 64), ("B0_NUMEL", 128), ("BLOCK_DMODEL", 16), ("BLOCK_M", 16),
      ("BLOCK_N", 16)]
    scalars := [("sm_scale", 0.5), ("stride_qz", 48), ("stride_qh", 48), ("stride_qm", 16),
      ("stride_qk", 1), ("stride_kz", 48), ("stride_kh", 48), ("stride_kn", 16),
      ("stride_kk", 1), ("stride_vz", 48), ("stride_vh", 48), ("stride_vk", 16),
      ("stride_vn", 1), ("stride_oz", 48), ("stride_oh", 48), ("stride_om", 16),
      ("stride_on", 1), ("stride_b0z", 384), ("stride_b0h", 384), ("stride_b0m", 128),
      ("Z", 1), ("H", 1), ("N_CTX", 3), ("P_SEQ", 0)] }
  [⟨"Q", .fp16, [1, 1, 3, 16], none⟩, ⟨"K", .fp16, [1, 1, 3, 16], none⟩,
    ⟨"V", .fp16, [1, 1, 3, 16], none⟩, ⟨"B0", .fp16, [1, 1, 3, 128], none⟩]
  [⟨"Out", .fp16, [1, 1, 3, 16], none⟩] (fp16 := .rne)

#guard entry_matches% attentionAligned attentionAlignedEntry with s =>
  VeriTile.Bench.Repairs.AttentionKernelAligned.Pasted.originalHalfKernel
    "Q" "K" "V" "B0" "Out"
    (scalarNat s "stride_qz") (scalarNat s "stride_qh") (scalarNat s "stride_qm")
    (scalarNat s "stride_qk") (scalarNat s "stride_kz") (scalarNat s "stride_kh")
    (scalarNat s "stride_kn") (scalarNat s "stride_kk") (scalarNat s "stride_vz")
    (scalarNat s "stride_vh") (scalarNat s "stride_vk") (scalarNat s "stride_vn")
    (scalarNat s "stride_oz") (scalarNat s "stride_oh") (scalarNat s "stride_om")
    (scalarNat s "stride_on") (scalarNat s "stride_b0z") (scalarNat s "stride_b0h")
    (scalarNat s "stride_b0m") (scalarNat s "Z") (scalarNat s "H")
    (scalarNat s "N_CTX") (scalarNat s "P_SEQ") (scalarReal s "sm_scale")
    (constNat s "BIAS_LAST_SIZE") (constNat s "B0_NUMEL") (constNat s "BLOCK_DMODEL")
    (constNat s "BLOCK_M") (constNat s "BLOCK_N")

noncomputable def attentionLlama : ComputeKernel :=
  VeriTile.Bench.Repairs.AttentionLlamaScalarABIChecked.halfKernel
    "Q" "K" "V" "Out"
    48 48 16 1 48 48 16 1 48 48 16 1 48 48 16 1
    1 3 3 0 16 16 16 Bool.true

reflect_kernel attentionLlama

private def attentionLlamaEntry :=
  fixedEntry (bindScalars attentionLlama.mirror [] [("sm_scale", 0.5)]) [1, 1]
  { constants := [("BLOCK_M", 16), ("BLOCK_N", 16), ("BLOCK_DMODEL", 16), ("IS_CAUSAL", 1),
      ("USE_FP8", 0)]
    scalars := [("sm_scale", 0.5), ("stride_qz", 48), ("stride_qh", 48), ("stride_qm", 16),
      ("stride_qk", 1), ("stride_kz", 48), ("stride_kh", 48), ("stride_kn", 16),
      ("stride_kk", 1), ("stride_vz", 48), ("stride_vh", 48), ("stride_vk", 16),
      ("stride_vn", 1), ("stride_oz", 48), ("stride_oh", 48), ("stride_om", 16),
      ("stride_on", 1), ("N_HEAD", 1), ("H", 3), ("N_CTX", 3),
      ("start_position", 0)] }
  [⟨"Q", .fp16, [1, 1, 3, 16], none⟩, ⟨"K", .fp16, [1, 1, 3, 16], none⟩,
    ⟨"V", .fp16, [1, 1, 3, 16], none⟩]
  [⟨"Out", .fp16, [1, 1, 3, 16], none⟩] (fp16 := .rne)

#guard entry_matches% attentionLlama attentionLlamaEntry with s =>
  VeriTile.Bench.Repairs.AttentionLlamaScalarABIChecked.halfKernel
    "Q" "K" "V" "Out"
    (scalarNat s "stride_qz") (scalarNat s "stride_qh") (scalarNat s "stride_qm")
    (scalarNat s "stride_qk") (scalarNat s "stride_kz") (scalarNat s "stride_kh")
    (scalarNat s "stride_kn") (scalarNat s "stride_kk") (scalarNat s "stride_vz")
    (scalarNat s "stride_vh") (scalarNat s "stride_vk") (scalarNat s "stride_vn")
    (scalarNat s "stride_oz") (scalarNat s "stride_oh") (scalarNat s "stride_om")
    (scalarNat s "stride_on") (scalarNat s "N_HEAD") (scalarNat s "H")
    (scalarNat s "N_CTX") (scalarNat s "start_position") (constNat s "BLOCK_M")
    (constNat s "BLOCK_N") (constNat s "BLOCK_DMODEL") (constBool s "IS_CAUSAL")
  checking constNat s "USE_FP8" == 0

noncomputable def attentionForward : ComputeKernel :=
  VeriTile.Bench.Repairs.AttentionForwardTriton.originalKernel
    "Q" "K" "V" "Q_scale" "K_scale" "Out"
    288 288 96 1 288 288 96 1 288 288 96 1 288 288 96 1
    1 1 3 96 16 16 1

reflect_kernel attentionForward

private def attentionForwardEntry :=
  fixedEntry attentionForward.mirror [1, 1, 1]
  { constants := [("HEAD_DIM", 96), ("BLOCK_M", 16), ("BLOCK_N", 16), ("STAGE", 1)]
    scalars := [("stride_qz", 288), ("stride_qh", 288), ("stride_qm", 96), ("stride_qk", 1),
      ("stride_kz", 288), ("stride_kh", 288), ("stride_kn", 96), ("stride_kk", 1),
      ("stride_vz", 288), ("stride_vh", 288), ("stride_vk", 96), ("stride_vn", 1),
      ("stride_oz", 288), ("stride_oh", 288), ("stride_om", 96), ("stride_on", 1),
      ("Z", 1), ("H", 1), ("N_CTX", 3)] }
  [⟨"Q", .fp32, [1, 1, 3, 96], none⟩, ⟨"K", .fp32, [1, 1, 3, 96], none⟩,
    ⟨"V", .fp32, [1, 1, 3, 96], none⟩, ⟨"Q_scale", .fp32, [1, 1, 1], none⟩,
    ⟨"K_scale", .fp32, [1, 1, 1], none⟩]
  [⟨"Out", .fp16, [1, 1, 3, 96], none⟩] (fp16 := .rne)

#guard entry_matches% attentionForward attentionForwardEntry with s =>
  VeriTile.Bench.Repairs.AttentionForwardTriton.originalKernel
    "Q" "K" "V" "Q_scale" "K_scale" "Out"
    (scalarNat s "stride_qz") (scalarNat s "stride_qh") (scalarNat s "stride_qm")
    (scalarNat s "stride_qk") (scalarNat s "stride_kz") (scalarNat s "stride_kh")
    (scalarNat s "stride_kn") (scalarNat s "stride_kk") (scalarNat s "stride_vz")
    (scalarNat s "stride_vh") (scalarNat s "stride_vk") (scalarNat s "stride_vn")
    (scalarNat s "stride_oz") (scalarNat s "stride_oh") (scalarNat s "stride_om")
    (scalarNat s "stride_on") (scalarNat s "Z") (scalarNat s "H")
    (scalarNat s "N_CTX") (constNat s "HEAD_DIM") (constNat s "BLOCK_M")
    (constNat s "BLOCK_N") (constNat s "STAGE")

noncomputable def attnFwdCausal : ComputeKernel :=
  VeriTile.Bench.Repairs.AttnFwdCausal.TypedSource.repairedKernel
    "Q" "K" "V" "Q_scale" "K_scale" "Out"
    384 384 128 1 384 384 128 1 384 384 128 1 384 384 128 1
    1 1 3 128 16 16

reflect_kernel attnFwdCausal

private def attnFwdCausalEntry :=
  fixedEntry attnFwdCausal.mirror [1, 1, 1]
  { constants := [("HEAD_DIM", 128), ("BLOCK_M", 16), ("BLOCK_N", 16), ("STAGE", 3)]
    scalars := [("stride_qz", 384), ("stride_qh", 384), ("stride_qm", 128), ("stride_qk", 1),
      ("stride_kz", 384), ("stride_kh", 384), ("stride_kn", 128), ("stride_kk", 1),
      ("stride_vz", 384), ("stride_vh", 384), ("stride_vk", 128), ("stride_vn", 1),
      ("stride_oz", 384), ("stride_oh", 384), ("stride_om", 128), ("stride_on", 1),
      ("Z", 1), ("H", 1), ("N_CTX", 3)] }
  [⟨"Q", .fp32, [1, 1, 3, 128], none⟩, ⟨"K", .fp32, [1, 1, 3, 128], none⟩,
    ⟨"V", .fp32, [1, 1, 3, 128], none⟩, ⟨"Q_scale", .fp32, [1, 1, 1], none⟩,
    ⟨"K_scale", .fp32, [1, 1, 1], none⟩]
  [⟨"Out", .fp16, [1, 1, 3, 128], none⟩] (fp16 := .rne)

#guard entry_matches% attnFwdCausal attnFwdCausalEntry with s =>
  VeriTile.Bench.Repairs.AttnFwdCausal.TypedSource.repairedKernel
    "Q" "K" "V" "Q_scale" "K_scale" "Out"
    (scalarNat s "stride_qz") (scalarNat s "stride_qh") (scalarNat s "stride_qm")
    (scalarNat s "stride_qk") (scalarNat s "stride_kz") (scalarNat s "stride_kh")
    (scalarNat s "stride_kn") (scalarNat s "stride_kk") (scalarNat s "stride_vz")
    (scalarNat s "stride_vh") (scalarNat s "stride_vk") (scalarNat s "stride_vn")
    (scalarNat s "stride_oz") (scalarNat s "stride_oh") (scalarNat s "stride_om")
    (scalarNat s "stride_on") (scalarNat s "Z") (scalarNat s "H")
    (scalarNat s "N_CTX") (constNat s "HEAD_DIM") (constNat s "BLOCK_M")
    (constNat s "BLOCK_N")
  checking constNat s "STAGE" == 3

def entries : List (String × String × FileEntry) :=
  [("attention_kernel", "VeriTile.Bench.Repairs.AttentionKernel.Whole001.TypedSource.originalKernel",
    attentionKernelEntry),
   ("attention_kernel_aligned", "VeriTile.Bench.Repairs.AttentionKernelAligned.Pasted.originalHalfKernel",
    attentionAlignedEntry),
   ("attention_llama", "VeriTile.Bench.Repairs.AttentionLlamaScalarABIChecked.halfKernel",
    attentionLlamaEntry),
   ("attention_forward_triton", "VeriTile.Bench.Repairs.AttentionForwardTriton.originalKernel",
    attentionForwardEntry),
   ("attn_fwd_causal", "VeriTile.Bench.Repairs.AttnFwdCausal.TypedSource.repairedKernel",
    attnFwdCausalEntry),
   ("flash_decode2_llama", "VeriTile.Bench.Repairs.FlashDecode2.llamaKernel", flashDecodeLlamaEntry),
   ("flash_decode2_phi", "VeriTile.Bench.Repairs.FlashDecode2.phiKernel", flashDecodePhiEntry),
   ("token_attn_llama2", "VeriTile.Bench.Repairs.TokenAttnLlama2.FPValue.typedKernel",
    tokenAttnLlama2Entry),
   ("token_attn_mistral", "VeriTile.Bench.Repairs.TokenAttnMistral.sourceKernel",
    tokenAttnMistralEntry),
   ("token_attn_reduceV", "VeriTile.Bench.Repairs.TokenAttnReduceV.sourceKernel",
    tokenAttnReduceVEntry),
   ("softmax_reducev", "VeriTile.Bench.Repairs.SoftmaxReduceVNegInfChecked.FPValue.typedKernel",
    softmaxReduceVEntry),
   ("context_attn_nopad", "VeriTile.Bench.Repairs.ContextAttnNopad.originalKernel",
    contextAttnNopadEntry),
   ("context_attn_bloom", "VeriTile.Bench.Repairs.ContextAttnBloomSource.originalKernel",
    contextAttnBloomEntry),
   ("context_attn_fwd", "VeriTile.Bench.Repairs.ContextAttnFwd.originalKernel", contextAttnFwdEntry),
   ("context_attn_llama", "VeriTile.Bench.Repairs.ContextAttnLlama.originalKernel",
    contextAttnLlamaEntry),
   ("context_attn_mistral", "VeriTile.Bench.Repairs.ContextAttnMistralKernel.originalKernel",
    contextAttnMistralEntry),
   ("attention_fwd_triton1", "VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.runtimeKernel",
    attentionFwdTriton1Entry),
   ("attention_score",
    "VeriTile.Bench.Repairs.AttentionScoreTileChecked.Reused.TypedSource.originalKernel",
    attentionScoreEntry),
   ("flash_attn", "VeriTile.Bench.Repairs.FlashAttn.ActualSource.bodyKernel", flashAttnEntry),
   ("triton_attention_bwd_preprocess",
    "VeriTile.Bench.Repairs.TritonAttentionScalarABI.Source.preprocessTypedKernel", tritonPreprocessEntry),
   ("triton_attention_bwd_preprocess_shifted",
    "VeriTile.Bench.Repairs.TritonAttentionScalarABI.Source.preprocessShiftedTypedKernel", tritonPreprocessShiftedEntry),
   ("triton_attention_bwd",
    "VeriTile.Bench.Repairs.TritonAttentionScalarABI.Source.backwardTypedKernel", tritonBackwardEntry),
   ("triton_attention", "VeriTile.Bench.Repairs.TritonAttentionScalarABI.Source.forwardTypedKernel",
    tritonAttentionEntry),
   ("attention_fwd_triton3", "VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.sourceKernel",
    attentionFwdTriton3Entry),
   ("block_sparse_attn", "VeriTile.Bench.Repairs.BlockSparseAttn.KernelOnly.originalKernel",
    blockSparseAttnEntry),
   ("lightning_attention_bwd_intra_kernel",
    "VeriTile.Bench.Repairs.LightningAttention.KernelOnly.intraKernel", lightningIntraKernelEntry),
   ("lightning_attention_bwd_intra_kernel_candidate",
    "VeriTile.Bench.Repairs.LightningAttention.KernelOnly.intraCandidateKernel", lightningIntraCandidateKernelEntry),
   ("lightning_attention_bwd_inter_kernel",
    "VeriTile.Bench.Repairs.LightningAttention.KernelOnly.interKernel", lightningInterKernelEntry),
   ("lightning_attention_bwd_inter_kernel_candidate",
    "VeriTile.Bench.Repairs.LightningAttention.KernelOnly.interCandidateKernel", lightningInterCandidateKernelEntry),
   ("lightning_attention", "VeriTile.Bench.Repairs.LightningAttention.KernelOnly.forwardKernel",
    lightningAttentionEntry),
   ("parallel_attention_bwd",
    "VeriTile.Bench.Repairs.ParallelAttentionKernel.backwardPastedKernel", parallelAttentionBackwardEntry),
   ("parallel_attention_bwd_fused",
    "VeriTile.Bench.Repairs.ParallelAttentionKernel.fusedBackwardKernel", parallelAttentionFusedBackwardEntry),
   ("parallel_retention_attention_bwd",
    "VeriTile.Bench.Repairs.ParallelRetentionAttention.Kernel.backwardPastedKernel", parallelRetentionBackwardEntry),
   ("parallel_retention_attention_bwd_fused",
    "VeriTile.Bench.Repairs.ParallelRetentionAttention.Kernel.fusedBackwardPastedKernel", parallelRetentionFusedBackwardEntry),
   ("parallel_attention", "VeriTile.Bench.Repairs.ParallelAttentionKernel.forwardPastedKernel",
    parallelAttentionEntry),
   ("parallel_retention_attention",
    "VeriTile.Bench.Repairs.ParallelRetentionAttention.Kernel.forwardPastedKernel",
    parallelRetentionEntry),
   ("attention_fwd_triton2", "VeriTile.Bench.Repairs.AttentionFwdTriton2.originalKernel",
    attentionFwdTriton2Entry),
   ("attn_fwd_triton", "VeriTile.Bench.Repairs.AttnFwdTriton.originalKernel", attnFwdTritonEntry),
   ("mixed_sparse_attention",
    "VeriTile.Bench.Repairs.MixedSparseAttention.Whole002.TypedSource.FP16.sourceKernel",
    mixedSparseAttentionEntry)]

end VeriTile.Interp.Run.FamilyC1
