/- Family C1 (attention) interpreter registry for I10.6 (#135).
Each runnable C1 task registers one concrete launch of its primary pinned
VeriTileBench entrypoint through the Family A2 `fixedEntry` checks. -/
import tests.interp.FamilyA2
import bench.tritonbench_g.flash_decode2_llama.Kernels
import bench.tritonbench_g.flash_decode2_phi.Kernels
import bench.tritonbench_g.token_attn_llama2.Kernels
import bench.tritonbench_g.token_attn_mistral.Kernels
import bench.tritonbench_g.token_attn_reduceV.Kernels
import bench.tritonbench_g.softmax_reducev.Kernels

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

def entries : List (String × String × FileEntry) :=
  [("flash_decode2_llama", "VeriTile.Bench.Repairs.FlashDecode2.llamaKernel", flashDecodeLlamaEntry),
   ("flash_decode2_phi", "VeriTile.Bench.Repairs.FlashDecode2.phiKernel", flashDecodePhiEntry),
   ("token_attn_llama2", "VeriTile.Bench.Repairs.TokenAttnLlama2.FPValue.typedKernel",
    tokenAttnLlama2Entry),
   ("token_attn_mistral", "VeriTile.Bench.Repairs.TokenAttnMistral.sourceKernel",
    tokenAttnMistralEntry),
   ("token_attn_reduceV", "VeriTile.Bench.Repairs.TokenAttnReduceV.sourceKernel",
    tokenAttnReduceVEntry),
   ("softmax_reducev", "VeriTile.Bench.Repairs.SoftmaxReduceVNegInfChecked.FPValue.typedKernel",
    softmaxReduceVEntry)]

end VeriTile.Interp.Run.FamilyC1
