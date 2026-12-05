-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/04-deepseek-infer-all2all.py:94-276
-- Licence: MIT
-- Changes: fold the two BF16 specializations, retain the two CTA barriers and insert the per-thread b1 quiet after the fence.
import bench.dist.tutorials.T04.Proofs.RepairedSource
import VeriTile.Dist.Event.Instances

namespace VeriTile.Bench.T04.IssuerQuiet
open Lean VeriTile VeriTile.Triton VeriTile.Triton.DSL VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.Range VeriTile.Dist.Frontend.TritonExt.SourceHelpers
open scoped VeriTile.Dist.Frontend.TritonDist
set_option linter.unusedVariables false

/-- The checked b1 splice in a complete K6 quotation. Its ordinary statements
use the existing distributed frontend. The single extra call lowers from the
issuing block's counted NBI operations for each participating thread. -/
structure Program where
  withoutQuiet : Body
  putsBeforeQuiet : Nat

open scoped VeriTile.Dist.Frontend.TritonExt.SourceHelpers
open Lean.Elab.Term

/-- Only the exact unconditional T04 b1 splice is removed for the older
body projection. Keep all other text unchanged for the signed ABI frontend.
The pinned AST comparison checks that quiet is outside every conditional. -/
scoped syntax (name := b1Quote) "with_k6_quiet " "in " term:lead : term
open scoped VeriTile.Bench.T04.IssuerQuiet

@[term_elab b1Quote] def elabQuote : TermElab := fun stx _ => do
  let helper := stx.getArgs.back!
  unless helper.isOfKind ``VeriTile.Dist.Frontend.TritonExt.SourceHelpers.sourceHelpers do throwErrorAt helper "expected the T04 local helpers"
  let caller := helper[2]
  unless caller.isOfKind ``CallSignature.withSignature do throwErrorAt caller "expected a signed K6 body"
  let raw := caller.getArgs.back!
  let lines := (raw.getAtomVal.splitOn "\n").toArray
  let ids := (List.range lines.size).filter fun i => lines[i]!.trimAscii.toString == "libshmem_device.quiet()"
  let [i] := ids | throwErrorAt raw "K6 requires one unconditional issuer quiet"
  let lead := lines[i]!.takeWhile (· == ' ') |>.toString
  unless i > 0 && lines[i-1]? == some (lead ++ "libshmem_device.fence()") &&
      lines[i+1]? == some (lead ++ "__syncthreads()") do throwErrorAt raw "K6 quiet must lie between fence and exit barrier"
  let before := lines.extract 0 i
  let n := (before.filter (·.startsWith (lead ++ "libshmem_device.putmem_nbi_block("))).size
  unless n == 1 || n == 2 do throwErrorAt raw "expected one or two block NBIs"
  let source := String.intercalate "\n" (before ++ lines.extract (i+1) lines.size).toList
  let body := caller.setArg (caller.getNumArgs - 1) (.atom raw.getHeadInfo source)
  let baseline ← elabTermEnsuringType (helper.setArg 2 body) (mkConst ``Body)
  return mkApp2 (mkConst ``Program.mk) baseline (mkNatLit n)

def all_to_all_dispatch_b1 (send_tensor data_src data_dst scale_src scale_dst splits_src splits_dst signal
    send_splits_cumsum recv_offset : RegionName)
    (MODE ONLINE_QUANT_FP8 FP8_GSIZE WORLD_SIZE HIDDEN MAX_M NUM_TOT_EXPERTS BM BN : Nat) : Program :=
  with_k6_quiet in with_local_jit_helpers in with_triton_signature a2aSignature in triton {
    """
        All-to-All kernel for the Dispatch and Combine phases.

        - send_tensor: The tokens to be sent.
        - data/scale/splits_src/dst: The source and destination symmetric buffers for communication.
        - signal: signal buffer for communication.
        - send_splits_cumsum: Cumulative sum of the token splits (expert-level) for the current rank.
        - recv_offset: only used in combine mode, the base offset of the received tokens.
        - call_count: as the unique ID used for signal operation.
        - act_pos: The position of the active buffer (0 or 1) for double buffering.

        - MODE: Determines whether the operation is Dispatch (0) or Combine (1).
        - ONLINE_QUANT_FP8: A flag indicating whether FP8 quantization is used.
        - FP8_GSIZE: The group size for FP8 quantization.
        - WORLD_SIZE: number of EP ranks.
        - HIDDEN: The hidden size for each token.
        - MAX_M: The maximum number of tokens that can be processed per rank.
        - EXPERTS_PER_RANK: The number of experts handled by each rank.
        - NUM_TOT_EXPERTS: The total number of experts.
        - BM, BN: Block size used to copy data to send buffer
        """
    pid = tl.program_id(0)
    threadidx = tid(axis=0)
    NUM_GROUPS: tl.constexpr = HIDDEN // FP8_GSIZE
    EXPERTS_PER_RANK: tl.constexpr = NUM_TOT_EXPERTS // WORLD_SIZE
    exp_st = pid * EXPERTS_PER_RANK
    exp_ed = exp_st + EXPERTS_PER_RANK
    m_st = tl.load(send_splits_cumsum + exp_st)
    m_ed = tl.load(send_splits_cumsum + exp_ed)
    num_rows_cur_block = m_ed - m_st
    signal_ptr = signal + act_pos * WORLD_SIZE + rank
    split_src_ptr = splits_src + (exp_st + pid)
    split_dst_ptr = splits_dst + act_pos * (NUM_TOT_EXPERTS + WORLD_SIZE) + rank * (EXPERTS_PER_RANK + 1)
    off0 = exp_st + tl.arange(0, EXPERTS_PER_RANK)
    off1 = exp_st + tl.arange(0, EXPERTS_PER_RANK) + 1
    cumsum_sts = tl.load(send_splits_cumsum + off0)
    cumsum_eds = tl.load(send_splits_cumsum + off1)
    tl.store(split_src_ptr + tl.arange(0, EXPERTS_PER_RANK), cumsum_eds - cumsum_sts)
    tl.store(split_src_ptr + EXPERTS_PER_RANK, m_st)
    src_off = m_st
    dst_off = rank * MAX_M
    data_src_ptr = data_src + src_off * HIDDEN
    data_dst_ptr = data_dst + act_pos * WORLD_SIZE * MAX_M * HIDDEN + dst_off * HIDDEN
    scale_src_ptr = scale_src + src_off * NUM_GROUPS
    scale_dst_ptr = scale_dst + act_pos * WORLD_SIZE * MAX_M * NUM_GROUPS + dst_off * NUM_GROUPS
    off_m = tl.arange(0, BM)
    off_n = tl.arange(0, BN)
    send_tensor_ptrs = send_tensor + m_st * HIDDEN + off_m[:, None] * HIDDEN + off_n[None, :]
    data_src_ptrs = data_src_ptr + off_m[:, None] * HIDDEN + off_n[None, :]
    for i in tl.range(ceil_div(num_rows_cur_block, BM)):
        data_mask = (off_m[:, None] < num_rows_cur_block - i * BM) & (off_n[None, :] < HIDDEN)
        tl.store(data_src_ptrs, tl.load(send_tensor_ptrs, data_mask), data_mask)
        send_tensor_ptrs += BM * HIDDEN
        data_src_ptrs += BM * HIDDEN
    __syncthreads()
    libshmem_device.putmem_nbi_block(data_dst_ptr, data_src_ptr, num_rows_cur_block * HIDDEN * 2, pid)
    libshmem_device.putmem_nbi_block(split_dst_ptr, split_src_ptr, (EXPERTS_PER_RANK + 1) * 4, pid)
    libshmem_device.fence()
    libshmem_device.quiet()
    __syncthreads()
    if threadidx == 0:
        libshmem_device.signal_op(signal_ptr, call_count, libshmem_device.NVSHMEM_SIGNAL_SET, pid)
        libshmem_device.signal_wait_until(signal + act_pos * WORLD_SIZE + pid, libshmem_device.NVSHMEM_CMP_EQ, call_count)
}

/-- Complete BF16 combine quotation with b1 between the fence and exit barrier. -/
def all_to_all_combine_b1 (send_tensor data_src data_dst scale_src scale_dst splits_src splits_dst signal
    send_splits_cumsum recv_offset : RegionName)
    (MODE ONLINE_QUANT_FP8 FP8_GSIZE WORLD_SIZE HIDDEN MAX_M NUM_TOT_EXPERTS BM BN : Nat) : Program :=
  with_k6_quiet in with_local_jit_helpers in with_triton_signature a2aSignature in triton {
    """
        All-to-All kernel for the Dispatch and Combine phases.

        - send_tensor: The tokens to be sent.
        - data/scale/splits_src/dst: The source and destination symmetric buffers for communication.
        - signal: signal buffer for communication.
        - send_splits_cumsum: Cumulative sum of the token splits (expert-level) for the current rank.
        - recv_offset: only used in combine mode, the base offset of the received tokens.
        - call_count: as the unique ID used for signal operation.
        - act_pos: The position of the active buffer (0 or 1) for double buffering.

        - MODE: Determines whether the operation is Dispatch (0) or Combine (1).
        - ONLINE_QUANT_FP8: A flag indicating whether FP8 quantization is used.
        - FP8_GSIZE: The group size for FP8 quantization.
        - WORLD_SIZE: number of EP ranks.
        - HIDDEN: The hidden size for each token.
        - MAX_M: The maximum number of tokens that can be processed per rank.
        - EXPERTS_PER_RANK: The number of experts handled by each rank.
        - NUM_TOT_EXPERTS: The total number of experts.
        - BM, BN: Block size used to copy data to send buffer
        """
    pid = tl.program_id(0)
    threadidx = tid(axis=0)
    NUM_GROUPS: tl.constexpr = HIDDEN // FP8_GSIZE
    EXPERTS_PER_RANK: tl.constexpr = NUM_TOT_EXPERTS // WORLD_SIZE
    exp_st = pid * EXPERTS_PER_RANK
    exp_ed = exp_st + EXPERTS_PER_RANK
    m_st = tl.load(send_splits_cumsum + exp_st)
    m_ed = tl.load(send_splits_cumsum + exp_ed)
    num_rows_cur_block = m_ed - m_st
    signal_ptr = signal + act_pos * WORLD_SIZE + rank
    src_off = pid * MAX_M
    dst_off = tl.load(recv_offset + pid)
    data_src_ptr = data_src + act_pos * WORLD_SIZE * MAX_M * HIDDEN + src_off * HIDDEN
    data_dst_ptr = data_dst + dst_off * HIDDEN
    scale_src_ptr = scale_src + act_pos * WORLD_SIZE * MAX_M * NUM_GROUPS + src_off * NUM_GROUPS
    scale_dst_ptr = scale_dst + dst_off * NUM_GROUPS
    off_m = tl.arange(0, BM)
    off_n = tl.arange(0, BN)
    send_tensor_ptrs = send_tensor + m_st * HIDDEN + off_m[:, None] * HIDDEN + off_n[None, :]
    data_src_ptrs = data_src_ptr + off_m[:, None] * HIDDEN + off_n[None, :]
    for i in tl.range(ceil_div(num_rows_cur_block, BM)):
        data_mask = (off_m[:, None] < num_rows_cur_block - i * BM) & (off_n[None, :] < HIDDEN)
        tl.store(data_src_ptrs, tl.load(send_tensor_ptrs, data_mask), data_mask)
        send_tensor_ptrs += BM * HIDDEN
        data_src_ptrs += BM * HIDDEN
    __syncthreads()
    libshmem_device.putmem_nbi_block(data_dst_ptr, data_src_ptr, num_rows_cur_block * HIDDEN * 2, pid)
    libshmem_device.fence()
    libshmem_device.quiet()
    __syncthreads()
    if threadidx == 0:
        libshmem_device.signal_op(signal_ptr, call_count, libshmem_device.NVSHMEM_SIGNAL_SET, pid)
        libshmem_device.signal_wait_until(signal + act_pos * WORLD_SIZE + pid, libshmem_device.NVSHMEM_CMP_EQ, call_count)
}
def program (x : Repaired.Case) : Program :=
  (if x.combine then all_to_all_combine_b1 else all_to_all_dispatch_b1)
    "send" "src" "dst" "ss" "sd" "splits_src" "splits_dst" "flag" "sum" "recv"
    (if x.combine then 1 else 0) 0 128 2 x.width 4 2 1 x.width

theorem baseline (x : Repaired.Case) : (program x).withoutQuiet = Repaired.body x := by
  rcases x with ⟨m,r,w⟩; cases m <;> rfl

theorem target (x : Repaired.Case) : (program x).putsBeforeQuiet = if x.combine then 1 else 2 := by
  rcases x with ⟨m,r,w⟩; cases m <;> rfl

/-- Each of the 16×32 physical threads observes completion of the *block*
NBI operation(s). The individual caller and the owner of the counted transfer
are distinct, as in #819's two-thread instance. -/
def waitFor (x : Repaired.Case) (tid : Fin 512) : Emission :=
  ⟨.thread (Repaired.cta x) 0 tid.val,
    .wait (.delivered (.cta (Repaired.cta x))) .ge (program x).putsBeforeQuiet (.shmem .acquire), .noValue⟩

/-- The existing primitive row produces the delivered-counter guard. Other
primitive operands are arbitrary because that row does not consult them. -/
theorem from_signed_row (x : Repaired.Case) (tid : Fin 512) (args : Primitive.Args) :
    Primitive.Rows.Shmem.quiet.instantiate
      {args with issuer := .cta (Repaired.cta x), deliveredTarget := (program x).putsBeforeQuiet} =
      some (.quiet (.cta (Repaired.cta x)) (waitFor x tid).event) := rfl

def participants (x : Repaired.Case) : List Emission := (List.finRange 512).map (waitFor x)
set_option maxRecDepth 4096 in
theorem all_threads (x : Repaired.Case) (tid : Fin 512) :
    (participants x).length = 512 ∧ (participants x)[tid.val]? = some (waitFor x tid) := by
  have size : (participants x).length = 512 := by simp only [participants,List.length_map,List.length_finRange]
  refine ⟨size, ?_⟩
  have ix : tid.val < (participants x).length := by rw [size]; exact tid.isLt
  rw [List.getElem?_eq_getElem ix]
  simp only [participants,List.getElem_map,List.getElem_finRange]
  exact congrArg some (congrArg (waitFor x) (Fin.ext rfl))

/-- Check the dynamically visited NBI count against the argument-free quiet
source site. Reject any initiation lacking its own CTA completion or a second
fence. One roster is one concurrent phase, without imposing a lane order. -/
structure Cut where
  beforeQuiet : List SiteEvent
  threadWaits : List Emission
  afterQuiet : List SiteEvent

private def releaseFence (e : SiteEvent) : Bool := match e.event with
  | .fence (.shmem .release) => Bool.true | _ => Bool.false

private def charge (x : Repaired.Case) (e : SiteEvent) : Option Nat := match e.event with
  | .initiate t => if t.nbi && t.completion == some ⟨.delivered (.cta (Repaired.cta x)), .add, 1, .shmem .release⟩
    then some 1 else none
  | _ => some 0

def lower (x : Repaired.Case) (es : List SiteEvent) : Option Cut := do
  let before := es.takeWhile (fun e => !releaseFence e)
  let fence :: after := es.drop before.length | none
  guard (releaseFence fence && !after.any releaseFence)
  let charged ← before.mapM (charge x)
  guard (charged.sum == (program x).putsBeforeQuiet)
  return ⟨before ++ [fence],participants x,after⟩

open private sourceSeq from bench.dist.tutorials.T04.Proofs.RepairedSource
/-- Actual signed cursor of the unmodified part of the b1 body, followed by
the checked b1 splice at its visited fence. The older collective cursor groups
CTA barriers as a single CTA participant. Only quiet expands to the explicit
physical roster here. The target counts this invocation from a fresh delivery
counter. General launch and scheduling obligations are separate. -/
noncomputable def run (x : Repaired.Case) : Option Cut := do
  let b := (program x).withoutQuiet
  let visits ← sourceSeq (Repaired.args x) (if x.combine then 8 else 9)
    (b.start.prepare (Repaired.args x) (Repaired.init x))
  lower x visits

theorem quoted_cut (c r w : Bool) :
    let x := Repaired.sample c r w
    run x = some ⟨Repaired.phase x 1 ++ [.mk (.initiate (Repaired.dataPut x)) none] ++
      (if c then [] else [.mk (.initiate (Repaired.headerPut x)) none]) ++ [.mk (.fence (.shmem .release)) none],
      participants x,(Repaired.expected x).drop (if c then 4 else 5)⟩ := by
  dsimp only
  unfold run
  rw [baseline]
  change (Repaired.issued _ >>= lower _) = _
  rw [Repaired.quoted_visits]
  cases c <;> cases r <;> cases w <;> rfl'

#axiomsClean baseline
#axiomsClean from_signed_row
#axiomsClean all_threads
#axiomsClean quoted_cut
#print_trust_assumptions quoted_cut
end VeriTile.Bench.T04.IssuerQuiet
