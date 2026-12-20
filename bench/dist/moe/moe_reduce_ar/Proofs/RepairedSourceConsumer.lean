-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_ar.py:563-642
-- Licence: MIT
-- Changes: transcribe patched reduce_topk_allreduce_kernel from moe_reduce_ar_fixed.py with inserted pre-publish barrier_on_this_grid and BF16 cooperative specialization, and verify compiled-body SoundLaunch, DRF, Safe, completion, and functional correctness
import bench.dist.moe.moe_reduce_ar.Kernels
import bench.dist.moe.moe_reduce_ar.Proofs.Reference
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Compiled repaired consumer proof for `reduce_topk_allreduce_kernel`
(`moe_reduce_ar_fixed.py:566-647`, `#188`).

Directly executes the verbatim compiled repaired consumer body
`reduceTopkAllreduceFixedBody` (inserting
`barrier_on_this_grid(grid_barrier_ptr, use_cooperative=True)` before
`if pid == 0:` in `reduceTopkAllreduceBody`) on the 2-rank × 2-CTA scaled
geometry (`N_CHUNKS = 1`, `ntokens = 1`, `N = 2`, `N_per_chunk = 2`,
`TOPK = 2`, `BLOCK_SIZE_M = 1`, `BLOCK_SIZE_N = 1`, `use_cooperative = True`)
under the frontend's actual single-counter `.release`/`.acquire`
`phase * participants` lowering of `barrier_on_this_grid`:
- phase 1 (pre-publish): `.bump (.rendezvous (2 * r)) +1 (.atomic .gpu .release)`
  followed by `.wait (.rendezvous (2 * r)) .ge 2 (.atomic .gpu .acquire)`;
- phase 2 (post-poll): `.bump (.rendezvous (2 * r)) +1 (.atomic .gpu .release)`
  followed by `.wait (.rendezvous (2 * r)) .ge 4 (.atomic .gpu .acquire)` on the
  exact same rendezvous counter.

Proves on `repairedLocalLaunch w` (delegating every launched CTA's cuts directly
to `agentProgramLocal (arArgs r p)` with zero `open private`):
- `repairedLocal_sound`: unconditional 7-field `SoundLaunch` (including M2
  `RosterDiscipline` from any initial `DistState`);
- `repairedLocal_drf`: all-schedules `DRF` with zero `CountingEdge`s;
- `repairedLocal_safe`: `Safe` (`SoundLaunch ∧ DRF ∧ ∀ ... ¬ Fault`);
- `repairedLocal_can_complete_from_every_prefix` and `repairedLocal_completes`;
- `repairedLocal_implements_all`: `ImplementsAll` against signed S7.3
  `Reference.output` in S3's mathematical real carrier (no hardware BF16
  rounding claim), plus exact `symm_reduce_buffer` readback and exterior frame
  preservation.

Also proves exact lockstep simulation (`repairedSource_sim_backward`,
`repairedSource_sim_forward`) with raw `agentProgram` launch
`repairedSourceLaunch w : Launch Cursor` (the direct repaired counterpart of
`SourceRace.sourceLaunch`), transferring `DRF`, `¬ Fault`,
`CanCompleteFromEveryPrefix`, `Completes`, and `consumerPost` to
`repairedSourceLaunch w`. -/

namespace VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.Range
open VeriTile.Bench.MoeReduceAR

set_option linter.unusedVariables false

section
open scoped VeriTile.Dist.Frontend.TritonDist

/-- Complete repaired `reduce_topk_allreduce_kernel` body
(`moe_reduce_ar_fixed.py:566-647`) with the pre-publish
`barrier_on_this_grid(grid_barrier_ptr, use_cooperative=True)` inserted right
before `if pid == 0:`, at the two host-fixed specializations verified by
`check_sources.py` (`dtype=tl.bfloat16` and `use_cooperative=True`). -/
def reduceTopkAllreduceFixedBody
    (grouped_gemm_out_ptr symm_reduce_buffer symm_output_buffer
     gemm_done_flag_ptr topk_done_ptr grid_barrier_ptr : RegionName)
    (TOPK BLOCK_SIZE_M BLOCK_SIZE_N : Nat) : Body :=
  with_triton_signature reduceTopkAllreduceCoopSig in triton {
  pid = tl.program_id(axis=0)
  npid = tl.num_programs(axis=0)
  N_per_chunk = N // N_CHUNKS
  N_per_chunk = tl.multiple_of(N_per_chunk, 16)
  blocks_n_per_chunk = tl.cdiv(N_per_chunk, BLOCK_SIZE_N)
  blocks_m = tl.cdiv(ntokens, BLOCK_SIZE_M)

  for n_chunk in tl.range(0, N_CHUNKS, step=1, loop_unroll_factor=1):
      # Wait for GEMM completion of this chunk
      token = dl.wait(gemm_done_flag_ptr + n_chunk, 1, scope="gpu", semantic="acquire", waitValue=1)
      offs_n_chunk = n_chunk * N_per_chunk * stride_n
      input_this_chunk_ptr = dl.consume_token(grouped_gemm_out_ptr + offs_n_chunk, token)
      reduced_topk_this_chunk_ptr = dl.consume_token(symm_reduce_buffer + offs_n_chunk, token)

      # Local topk reduction for this chunk
      for tile_id in range(pid, blocks_m * blocks_n_per_chunk, npid):
          tid_m = tile_id // blocks_n_per_chunk
          tid_n = tile_id % blocks_n_per_chunk

          offs_m = tid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
          offs_n = tid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

          mask_m = offs_m < ntokens
          mask_n = offs_n < N_per_chunk

          reduced_vals = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
          for k in range(TOPK):
              expert_offset = offs_m * TOPK + k
              expert_vals = tl.load(input_this_chunk_ptr + expert_offset[:, None] * N + offs_n[None, :],
                                    mask=mask_m[:, None] & mask_n[None, :])
              reduced_vals += expert_vals
          local_offset = offs_m[:, None] * N + offs_n[None, :]
          tl.store(reduced_topk_this_chunk_ptr + local_offset, reduced_vals, mask=mask_m[:, None] & mask_n[None, :])

      barrier_on_this_grid(grid_barrier_ptr, use_cooperative=True)
      if pid == 0:
          st(topk_done_ptr + n_chunk, 1, scope="sys", semantic="release")

          for peer in range(num_ranks):
              peer_topk_done_ptr = dl.symm_at(topk_done_ptr, peer)
              while ld(peer_topk_done_ptr + n_chunk, scope="sys", semantic="acquire") != 1:
                  pass

      barrier_on_this_grid(grid_barrier_ptr, use_cooperative=True)
      for tile_id in range(pid, blocks_m * blocks_n_per_chunk, npid):
          tid_m = tile_id // blocks_n_per_chunk
          tid_n = tile_id % blocks_n_per_chunk

          offs_m = tid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
          offs_n = tid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
          mask_m = offs_m < ntokens
          mask_n = offs_n < N_per_chunk
          mask = mask_m[:, None] & mask_n[None, :]

          offset = offs_m[:, None] * N + n_chunk * N_per_chunk + offs_n[None, :]

          final_vals = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.bfloat16)
          for r in range(num_ranks):
              peer_ptr = dl.symm_at(symm_reduce_buffer, r)
              peer_vals = tl.load(peer_ptr + offset, mask=mask, other=0.0)
              final_vals += peer_vals
          tl.store(symm_output_buffer + offset, final_vals, mask=mask)
}

end

/-- Compiled repaired `reduce_topk_allreduce_kernel` body instantiated at
`TOPK = 2`, `BLOCK_SIZE_M = 1`, `BLOCK_SIZE_N = 1`, `dtype = tl.bfloat16`,
`use_cooperative = True`. -/
def arFixedBody : Body :=
  reduceTopkAllreduceFixedBody
    "grouped_gemm_out_ptr" "symm_reduce_buffer" "symm_output_buffer"
    "gemm_done_flag_ptr" "topk_done_ptr" "grid_barrier_ptr"
    2 1 1

/-! ### Launch geometry, addresses, and input/postcondition specs -/

/-- Post-GEMM real input tensor: `input r k c` is rank `r`, expert slot `k`, column `c`. -/
abbrev Inputs := Fin 2 → Fin 2 → Fin 2 → ℝ

/-- CTA `p` on rank `r` (1-D grid coordinate `[p.val]`). -/
def cta (r p : Fin 2) : Agent := .cta ⟨r.val, [p.val]⟩

/-- Symmetric regions matching `MoEReduceARContext.__post_init__` (`D5:297-301`). -/
def isSymm : RegionName → Bool
  | "symm_reduce_buffer" | "topk_done_ptr" | "symm_output_buffer" => Bool.true
  | _ => Bool.false

/-- Per-rank single rendezvous counter emitted by the frontend for
`barrier_on_this_grid(grid_barrier_ptr, use_cooperative=True)` with
`cooperativeGrid := some (r.val, 2)`. -/
def gridBar (r : Fin 2) : Counter := .rendezvous (2 * r.val)

/-- Address of `grouped_gemm_out_ptr[2 * k + c]` on rank `r`. -/
def gemmCell (r k c : Nat) : Addr := ⟨.global r, "grouped_gemm_out_ptr", 2 * k + c⟩

/-- Address of `gemm_done_flag_ptr[0]` on rank `r`. -/
def gemmDoneCell (r : Nat) : Addr := ⟨.global r, "gemm_done_flag_ptr", 0⟩

/-- Address of `symm_reduce_buffer[c]` on rank `r`. -/
def reduceCell (r c : Nat) : Addr := ⟨.global r, "symm_reduce_buffer", c⟩

/-- Address of `topk_done_ptr[0]` on rank `r`. -/
def topkDoneCell (r : Nat) : Addr := ⟨.global r, "topk_done_ptr", 0⟩

/-- Address of `symm_output_buffer[c]` on rank `r`. -/
def outCell (r c : Nat) : Addr := ⟨.global r, "symm_output_buffer", c⟩

/-- Launch arguments for CTA `p` on rank `r` with 2 ranks and a 2-CTA cooperative
grid per rank (`cooperativeGrid := some (r.val, 2)`). -/
def arArgs (r p : Fin 2) : LaunchArgs where
  agent := cta r p
  numRanks := 2
  symmetric := isSymm
  signalRegion := fun addr =>
    if addr.region == "gemm_done_flag_ptr" then some .int32
    else if addr.region == "topk_done_ptr" then some .int64
    else if addr.region == "grid_barrier_ptr" then some .int32
    else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  cooperativeGrid := some (r.val, 2)

/-- Launch arguments for an arbitrary agent (used by raw `agentProgram` launch). -/
def agentArgs (a : Agent) : LaunchArgs where
  agent := a
  numRanks := 2
  symmetric := isSymm
  signalRegion := fun addr =>
    if addr.region == "gemm_done_flag_ptr" then some .int32
    else if addr.region == "topk_done_ptr" then some .int64
    else if addr.region == "grid_barrier_ptr" then some .int32
    else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  cooperativeGrid := some (a.rankOf, 2)

theorem agentArgs_cta (r p : Fin 2) : agentArgs (cta r p) = arArgs r p := rfl

/-- Scalar argument registers supplied by `run_moe_reduce_ar` for the 2-rank,
2-CTA, 1-chunk (`ntokens = 1`, `N = 2`) launch. -/
def initRegs (r : Nat) : RegFile :=
  let s : BlockState := default
  let s := s.setReg "ntokens" .int [] (Tile.scalar 1)
  let s := s.setReg "N" .int [] (Tile.scalar 2)
  let s := s.setReg "stride_m" .int [] (Tile.scalar 2)
  let s := s.setReg "stride_n" .int [] (Tile.scalar 1)
  let s := s.setReg "rank" .int [] (Tile.scalar (r : Int))
  let s := s.setReg "num_ranks" .int [] (Tile.scalar 2)
  let s := s.setReg "N_CHUNKS" .int [] (Tile.scalar 1)
  s.regs

/-- Addresses written by the repaired consumer kernel. -/
def ConsumerWritten (q : Addr) : Prop :=
  (∃ r c : Fin 2, q = reduceCell r.val c.val) ∨
  (∃ r : Fin 2, q = topkDoneCell r.val) ∨
  (∃ r c : Fin 2, q = outCell r.val c.val)

/-- Canonical covering reduction order `0 + 1` for `Reference.output`. -/
def canonOrder : Fin 2 → Fin 1 × Fin 2 → ReduceOrder (Fin 2) :=
  fun _ _ => .add (.input 0) (.input 1)

theorem canonOrder_covers (dst : Fin 2) (tc : Fin 1 × Fin 2) :
    (canonOrder dst tc).Covers := by
  refine ⟨by simp [canonOrder, ReduceOrder.leaves], fun q => ?_⟩
  fin_cases q <;> simp [canonOrder, ReduceOrder.leaves]

/-- Expected S3 real output at `(dst, c)` matching signed S7.3 `Reference.output`. -/
noncomputable def expectedOutput (inp : Inputs) (dst c : Fin 2) : ℝ :=
  Reference.output canonOrder (fun r _ k col => inp r k col) dst (0, c)

theorem expectedOutput_eq (inp : Inputs) (dst c : Fin 2) :
    expectedOutput inp dst c =
      (inp 0 0 c + inp 0 1 c) + (inp 1 0 c + inp 1 1 c) := by
  unfold expectedOutput
  rw [Reference.output_of_covers _ _ _ _ _ (canonOrder_covers dst (0, c))]
  simp [Fin.sum_univ_two]

/-- Initial-state precondition for the compiled repaired consumer launch:
- `numRanks = 2`;
- each launched CTA `cta r p` receives `initRegs r` and 1-D grid width `2`;
- `gemm_done_flag_ptr[0] = 1` on both ranks (GEMM chunk 0 complete);
- `topk_done_ptr[0] = 0` on both ranks (cleared by host `D5:672-674`);
- `grouped_gemm_out_ptr[2 * k + c] = .of .bf16 (some (inp r k c))`.
All other cells (including `symm_reduce_buffer`, `symm_output_buffer`, and
exterior addresses) are unconstrained. -/
def ValidInit (inp : Inputs) (init : DistState) : Prop :=
  init.numRanks = 2 ∧
  (∀ r p : Fin 2, init.context (cta r p) = ⟨initRegs r.val, fun _ _ => 0, fun ax => if ax = 0 then 2 else 1⟩) ∧
  (∀ r : Fin 2, init.cell (gemmDoneCell r.val) = .of .nat 1) ∧
  (∀ r : Fin 2, init.cell (topkDoneCell r.val) = .of .nat 0) ∧
  (∀ r k c : Fin 2, init.cell (gemmCell r.val k.val c.val) = .of .bf16 (some (inp r k c)))

/-- Functional postcondition for every completed schedule of the compiled
repaired consumer launch:
1. every output cell `symm_output_buffer[c]` on both ranks equals the exact
   S3 real sum across ranks of the local top-k input sums (`expectedOutput`);
2. every `symm_reduce_buffer[c]` holds the exact rank-local top-k sum;
3. every address not in `ConsumerWritten` is preserved from `init`. -/
def consumerPost (inp : Inputs) (init : DistState) (final : DistState) : Prop :=
  (∀ dst c : Fin 2, final.cell (outCell dst.val c.val) = .of .bf16 (some (expectedOutput inp dst c))) ∧
  (∀ r c : Fin 2, final.cell (reduceCell r.val c.val) = .of .bf16 (some (inp r 0 c + inp r 1 c))) ∧
  (∀ q : Addr, ¬ ConsumerWritten q → final.cell q = init.cell q)

/-! ### Exact AST slices and compiled cursors of `arFixedBody` -/

private def loopBody : List Node :=
  match (arFixedBody.nodes[1]? : Option Node) with
  | some (.loop _ _ b) => b
  | _ => []

private def localStmts : List Stmt :=
  match (loopBody[6]? : Option Node) with
  | some (.code ss) => ss
  | _ => []

private def branchYes : List Node :=
  match (loopBody[9]? : Option Node) with
  | some (.branch _ y _) => y
  | _ => []

private def peerLoopBody : List Node :=
  match (branchYes[3]? : Option Node) with
  | some (.loop _ _ b) => b
  | _ => []

private def arLoopNodes : List Node :=
  match (loopBody[13]? : Option Node) with
  | some (.loop _ _ b) => b
  | _ => []

private def arCode0 : List Stmt :=
  match (arLoopNodes[0]? : Option Node) with
  | some (.code ss) => ss
  | _ => []

private def arInnerCode : List Stmt :=
  match (arLoopNodes[1]? : Option Node) with
  | some (.loop _ _ [_, _, .code ss]) => ss
  | _ => []

private def arStoreCode : List Stmt :=
  match (arLoopNodes[2]? : Option Node) with
  | some (.code ss) => ss
  | _ => []

private def bind0Stmt : Stmt :=
  .assign .nat [] "__triton_dist_site0_result" (.constNat 0)

/-- Site groups emitted by `arFixedBody` under `arArgs r p`. -/
def gWaitGemm (r : Fin 2) : SiteGroup :=
  { head := .mk (.wait (.word (gemmDoneCell r.val)) .eq 1 (.atomic .gpu .acquire)) none }

def gBumpGrid (r : Fin 2) : SiteGroup :=
  { head := .mk (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) none }

def gWaitGrid (r : Fin 2) (thr : Nat) : SiteGroup :=
  { head := .mk (.wait (gridBar r) .ge thr (.atomic .gpu .acquire)) none }

def gStoreTopk (r : Fin 2) : SiteGroup :=
  { head := .mk (.access .store (topkDoneCell r.val) (.atomic .sys .release)) (some (.of .nat 1)) }

def gPollTopk (peer : Fin 2) : SiteGroup :=
  { head := .mk (.wait (.word (topkDoneCell peer.val)) .eq 1 (.atomic .sys .acquire)) none }

private def k0 : Cursor :=
  { work := [.finishWait 0, .code [.code [bind0Stmt]], .code (loopBody.drop 2),
             .iterations [] loopBody, .code []] }

private def k1PreWait (r : Fin 2) : Cursor :=
  { waits := [0], gridPhase := 1
    work := [.emit (gWaitGrid r 2), .code (loopBody.drop 8),
             .iterations [] loopBody, .code []] }

private def k2AfterPre : Cursor :=
  { waits := [0], gridPhase := 1
    work := [.code (loopBody.drop 8), .iterations [] loopBody, .code []] }

private def k3Poll0 : Cursor :=
  { waits := [0], gridPhase := 1
    work := [.code (branchYes.drop 2), .code (loopBody.drop 10),
             .iterations [] loopBody, .code []] }

private def k4Poll1 : Cursor :=
  { waits := [0], gridPhase := 1
    work := [.code [], .iterations [.assign .int [] "peer" (.constInt 1)] peerLoopBody,
             .code [], .code (loopBody.drop 10), .iterations [] loopBody, .code []] }

private def k5PostArrive : Cursor :=
  { waits := [0], gridPhase := 1
    work := [.code [], .iterations [] peerLoopBody,
             .code [], .code (loopBody.drop 10), .iterations [] loopBody, .code []] }

private def k6PostWait (r : Fin 2) : Cursor :=
  { waits := [0], gridPhase := 2
    work := [.emit (gWaitGrid r 4), .code (loopBody.drop 12),
             .iterations [] loopBody, .code []] }

private def k7Allreduce : Cursor :=
  { waits := [0], gridPhase := 2
    work := [.code (loopBody.drop 12), .iterations [] loopBody, .code []] }

/-- Program counter indexing the exact compiled cuts of `arFixedBody`. -/
inductive RepPC where
  | start
  | localReduce
  | preWait
  | afterPre
  | poll0
  | poll1
  | postArrive
  | postWait
  | allreduce
  deriving DecidableEq

/-- Compiled `arFixedBody` cursor for each `RepPC`. -/
def cursorOf (r : Fin 2) : RepPC → Cursor
  | .start => arFixedBody.start
  | .localReduce => k0
  | .preWait => k1PreWait r
  | .afterPre => k2AfterPre
  | .poll0 => k3Poll0
  | .poll1 => k4Poll1
  | .postArrive => k5PostArrive
  | .postWait => k6PostWait r
  | .allreduce => k7Allreduce

private theorem cursorOf_returned (r : Fin 2) (pc : RepPC) :
    (cursorOf r pc).returned = none := by
  cases pc <;> rfl

/-! ### Local register invariants and pure/memory-dependent cut preparation -/

private def HasReg (b : BlockState) (nm : RegName) (dt : TileDType) (sh : TileShape) (v : Tile dt sh) : Prop :=
  b.regs dt sh nm = some v ∧ ∀ dt' sh', ¬ (dt' = dt ∧ sh' = sh) → b.regs dt' sh' nm = none

/-- Purely local entry view invariant (`pids`, `numPids`, and the 7 scalar launch
arguments). Depends only on `DistState.SameLocal`. -/
private def InitView (r p : Fin 2) (b : BlockState) : Prop :=
  b.pids = DistState.programIds [p.val] ∧
  b.numPids = (fun ax => if ax = 0 then 2 else 1) ∧
  HasReg b "ntokens" .int [] (Tile.scalar (1 : Int)) ∧
  HasReg b "N" .int [] (Tile.scalar (2 : Int)) ∧
  HasReg b "stride_m" .int [] (Tile.scalar (2 : Int)) ∧
  HasReg b "stride_n" .int [] (Tile.scalar (1 : Int)) ∧
  HasReg b "rank" .int [] (Tile.scalar (r.val : Int)) ∧
  HasReg b "num_ranks" .int [] (Tile.scalar (2 : Int)) ∧
  HasReg b "N_CHUNKS" .int [] (Tile.scalar (1 : Int))

/-- Purely local post-Cut-0 core scalar invariant (adds the 6 derived scalar
registers computed in Cut 0). Depends only on `DistState.SameLocal`. -/
private def CoreView (r p : Fin 2) (b : BlockState) : Prop :=
  InitView r p b ∧
  HasReg b "pid" .nat [] (Tile.scalar p.val) ∧
  HasReg b "npid" .nat [] (Tile.scalar (2 : Nat)) ∧
  HasReg b "N_per_chunk" .int [] (Tile.scalar (2 : Int)) ∧
  HasReg b "blocks_n_per_chunk" .int [] (Tile.scalar (2 : Int)) ∧
  HasReg b "blocks_m" .int [] (Tile.scalar (1 : Int)) ∧
  HasReg b "n_chunk" .int [] (Tile.scalar (0 : Int))

private def CutGuard (r p : Fin 2) : RepPC → BlockState → Prop
  | .start, b => InitView r p b
  | _, b => CoreView r p b

private theorem initView_of_sameLocal {r p : Fin 2} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal (cta r p) σ₁ σ₂) :
    InitView r p (σ₁.view (cta r p)) ↔ InitView r p (σ₂.view (cta r p)) := by
  have hl' : { σ₁.view (cta r p) with mem := (σ₂.view (cta r p)).mem } = σ₂.view (cta r p) := hl
  have hr : (σ₁.view (cta r p)).regs = (σ₂.view (cta r p)).regs := by simpa using congrArg BlockState.regs hl'
  have hp : (σ₁.view (cta r p)).pids = (σ₂.view (cta r p)).pids := by simpa using congrArg BlockState.pids hl'
  have hn : (σ₁.view (cta r p)).numPids = (σ₂.view (cta r p)).numPids := by simpa using congrArg BlockState.numPids hl'
  simp only [InitView, HasReg, hr, hp, hn]

private theorem coreView_of_sameLocal {r p : Fin 2} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal (cta r p) σ₁ σ₂) :
    CoreView r p (σ₁.view (cta r p)) ↔ CoreView r p (σ₂.view (cta r p)) := by
  have hl' : { σ₁.view (cta r p) with mem := (σ₂.view (cta r p)).mem } = σ₂.view (cta r p) := hl
  have hr : (σ₁.view (cta r p)).regs = (σ₂.view (cta r p)).regs := by simpa using congrArg BlockState.regs hl'
  simp only [CoreView, HasReg, initView_of_sameLocal hl, hr]

private theorem cutGuard_of_sameLocal {r p : Fin 2} {pc : RepPC} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal (cta r p) σ₁ σ₂) :
    CutGuard r p pc (σ₁.view (cta r p)) ↔ CutGuard r p pc (σ₂.view (cta r p)) := by
  cases pc <;> simp only [CutGuard, initView_of_sameLocal hl, coreView_of_sameLocal hl]

private def withInitView (r p : Fin 2) (b : BlockState) : BlockState :=
  let s : BlockState :=
    { b with
      pids := DistState.programIds [p.val]
      numPids := fun ax => if ax = 0 then 2 else 1 }
  let s := s.setReg "ntokens" .int [] (Tile.scalar 1)
  let s := s.setReg "N" .int [] (Tile.scalar 2)
  let s := s.setReg "stride_m" .int [] (Tile.scalar 2)
  let s := s.setReg "stride_n" .int [] (Tile.scalar 1)
  let s := s.setReg "rank" .int [] (Tile.scalar (r.val : Int))
  let s := s.setReg "num_ranks" .int [] (Tile.scalar 2)
  let s := s.setReg "N_CHUNKS" .int [] (Tile.scalar 1)
  s

private def withCoreView (r p : Fin 2) (b : BlockState) : BlockState :=
  let s := withInitView r p b
  let s := s.setReg "pid" .nat [] (Tile.scalar p.val)
  let s := s.setReg "npid" .nat [] (Tile.scalar 2)
  let s := s.setReg "N_per_chunk" .int [] (Tile.scalar 2)
  let s := s.setReg "blocks_n_per_chunk" .int [] (Tile.scalar 2)
  let s := s.setReg "blocks_m" .int [] (Tile.scalar 1)
  let s := s.setReg "n_chunk" .int [] (Tile.scalar 0)
  s

private theorem setReg_idempotent {s : BlockState} {dt : TileDType} {sh : TileShape}
    {nm : RegName} {v : Tile dt sh} (h : HasReg s nm dt sh v) :
    s.setReg nm dt sh v = s := by
  cases s with
  | mk mem regs pids undef numPids =>
    simp only [BlockState.setReg]
    congr 1
    funext dt' sh' nm'
    by_cases he : nm' = nm
    · subst he
      by_cases hd : dt' = dt
      · subst hd
        by_cases hs : sh' = sh
        · subst hs; simpa using h.1.symm
        · simp [hs]; exact (h.2 dt' sh' (by simp [hs])).symm
      · simp [hd]; exact (h.2 dt' sh' (by simp [hd])).symm
    · simp [he]

private theorem withInitView_eq {r p : Fin 2} {b : BlockState} (h : InitView r p b) :
    withInitView r p b = b := by
  rcases h with ⟨hp, hn, h1, h2, h3, h4, h5, h6, h7⟩
  have hbase : ({ b with pids := DistState.programIds [p.val], numPids := fun ax => if ax = 0 then 2 else 1 } : BlockState) = b := by
    cases b; simp_all
  unfold withInitView
  dsimp only
  rw [hbase, setReg_idempotent h1, setReg_idempotent h2, setReg_idempotent h3,
      setReg_idempotent h4, setReg_idempotent h5, setReg_idempotent h6, setReg_idempotent h7]

private theorem withCoreView_eq {r p : Fin 2} {b : BlockState} (h : CoreView r p b) :
    withCoreView r p b = b := by
  rcases h with ⟨hi, h1, h2, h3, h4, h5, h6⟩
  unfold withCoreView
  dsimp only
  rw [withInitView_eq hi, setReg_idempotent h1, setReg_idempotent h2, setReg_idempotent h3,
      setReg_idempotent h4, setReg_idempotent h5, setReg_idempotent h6]

private theorem setReg_same (s : BlockState) (nm : RegName) (dt : TileDType) (sh : TileShape) (v : Tile dt sh) :
    (s.setReg nm dt sh v).regs dt sh nm = some v := by
  simp [BlockState.setReg]

private theorem setReg_ne (s : BlockState) {nm nm' : RegName} {dt dt' : TileDType} {sh sh' : TileShape}
    (v : Tile dt sh) (hne : nm' ≠ nm) :
    (s.setReg nm dt sh v).regs dt' sh' nm' = s.regs dt' sh' nm' := by
  simp [BlockState.setReg, hne]

/-! ### Pure statement / op helpers -/

private def pureOp {d : TileDType} {sh : TileShape} : Op d sh → Bool
  | .const _ | .constFloat _ _ | .constNat _ | .constInt _ | .constBool _
  | .ref .. | .programId _ | .numPrograms _ | .ptrBase _ | .arange _ => Bool.true
  | .boolNot a | .full _ a | .broadcast a _ | .castNatToInt a | .castIntToNat a
  | .castFloat _ _ a | .withPrecision _ _ a | .expandDim _ a => pureOp a
  | .eq _ _ a b | .ne _ _ a b | .le _ _ a b | .ge _ _ a b | .gt _ _ a b | .lt _ _ a b
  | .boolAnd _ a b | .boolOr _ a b | .ptrAdd _ a b
  | .add _ _ a b | .sub _ _ a b | .mul _ _ a b
  | .intRequire a b | .natRequire a b
  | .floorDiv _ _ a b | .mod _ _ a b => pureOp a && pureOp b
  | .where c a b => pureOp c && pureOp a && pureOp b
  | _ => Bool.false

private def pureStmt : Stmt → Bool
  | .assign _ _ _ op => pureOp op
  | _ => Bool.false

private theorem opReads_of_pureOp :
    ∀ {d : TileDType} {sh : TileShape} (o : Op d sh),
      pureOp o = Bool.true → ∀ b, opReads o b = ∅
  | _, _, .const _, _, _ | _, _, .constFloat _ _, _, _ | _, _, .constNat _, _, _
  | _, _, .constInt _, _, _ | _, _, .constBool _, _, _
  | _, _, .ref .., _, _ | _, _, .programId _, _, _ | _, _, .numPrograms _, _, _
  | _, _, .ptrBase _, _, _ | _, _, .arange _, _, _ => by rw [opReads]
  | _, _, .boolNot a, h, b | _, _, .full _ a, h, b | _, _, .broadcast a _, h, b
  | _, _, .castNatToInt a, h, b | _, _, .castIntToNat a, h, b
  | _, _, .castFloat _ _ a, h, b | _, _, .withPrecision _ _ a, h, b
  | _, _, .expandDim _ a, h, b => by
    rw [opReads]; exact opReads_of_pureOp a h b
  | _, _, .eq _ _ a c, h, b | _, _, .ne _ _ a c, h, b | _, _, .le _ _ a c, h, b
  | _, _, .ge _ _ a c, h, b | _, _, .gt _ _ a c, h, b | _, _, .lt _ _ a c, h, b
  | _, _, .boolAnd _ a c, h, b | _, _, .boolOr _ a c, h, b | _, _, .ptrAdd _ a c, h, b
  | _, _, .add _ _ a c, h, b | _, _, .sub _ _ a c, h, b | _, _, .mul _ _ a c, h, b
  | _, _, .intRequire a c, h, b | _, _, .natRequire a c, h, b
  | _, _, .floorDiv _ _ a c, h, b | _, _, .mod _ _ a c, h, b => by
    have ⟨ha, hc⟩ := Bool.and_eq_true_iff.mp h
    rw [opReads, opReads_of_pureOp a ha b, opReads_of_pureOp c hc b, Set.empty_union]
  | _, _, .where c x y, h, b => by
    have ⟨h1, hy⟩ := Bool.and_eq_true_iff.mp h
    have ⟨hc, hx⟩ := Bool.and_eq_true_iff.mp h1
    rw [opReads, opReads_of_pureOp c hc b, opReads_of_pureOp x hx b, opReads_of_pureOp y hy b,
      Set.empty_union, Set.empty_union]
  | _, _, .negInf, h, _ | _, _, .rand .., h, _ | _, _, .randTensor .., h, _ | _, _, .philox4x32 .., h, _ | _, _, .uniform32 .., h, _ | _, _, .negFloat .., h, _
  | _, _, .absFloat .., h, _ | _, _, .floatToInt .., h, _ | _, _, .floatToNat .., h, _ | _, _, .castRealToInt8 .., h, _ | _, _, .decodeFloat8E5 .., h, _ | _, _, .div .., h, _
  | _, _, .divRN .., h, _ | _, _, .bitAnd .., h, _ | _, _, .bitOr .., h, _ | _, _, .bitXor .., h, _ | _, _, .shiftLeft .., h, _ | _, _, .shiftRight .., h, _
  | _, _, .exp .., h, _ | _, _, .libdeviceExp .., h, _ | _, _, .libdeviceLog .., h, _ | _, _, .libdeviceExpm1 .., h, _ | _, _, .libdeviceLog1p .., h, _ | _, _, .libdeviceTanh .., h, _
  | _, _, .exp2 .., h, _ | _, _, .log .., h, _ | _, _, .log2 .., h, _ | _, _, .sigmoid .., h, _ | _, _, .sqrt .., h, _ | _, _, .rsqrt .., h, _
  | _, _, .libdeviceRsqrt .., h, _ | _, _, .tanh .., h, _ | _, _, .sin .., h, _ | _, _, .cos .., h, _ | _, _, .tan .., h, _ | _, _, .atan .., h, _
  | _, _, .cosh .., h, _ | _, _, .sinh .., h, _ | _, _, .erf .., h, _ | _, _, .minPosInf .., h, _ | _, _, .max2 .., h, _ | _, _, .maximumFloat .., h, _
  | _, _, .pow .., h, _ | _, _, .libdevicePowi .., h, _ | _, _, .ite .., h, _ | _, _, .reduceMin .., h, _ | _, _, .reduceMax .., h, _ | _, _, .reduceMaxNat .., h, _
  | _, _, .reduceMaxInt .., h, _ | _, _, .reduceSum .., h, _ | _, _, .reduceSumBool .., h, _ | _, _, .reduceSumTyped .., h, _ | _, _, .reduceMaxTyped .., h, _ | _, _, .scan .., h, _
  | _, _, .argMax .., h, _ | _, _, .argMaxInt .., h, _ | _, _, .indexedMaxValue .., h, _ | _, _, .argMaxTyped .., h, _ | _, _, .argMin .., h, _ | _, _, .sort .., h, _
  | _, _, .dot .., h, _ | _, _, .dotTyped .., h, _ | _, _, .dotAcc .., h, _ | _, _, .dotInt .., h, _ | _, _, .transpose .., h, _ | _, _, .reshape .., h, _
  | _, _, .remap .., h, _ | _, _, .join .., h, _ | _, _, .split .., h, _ | _, _, .ptrSub .., h, _ | _, _, .makeBlockPtr .., h, _ | _, _, .makeBlockPtrDyn .., h, _
  | _, _, .makeBlockPtrDynOffsets .., h, _ | _, _, .makeBlockPtrDynMetadata .., h, _ | _, _, .advanceBlockPtr .., h, _ | _, _, .advanceBlockPtrDyn .., h, _ | _, _, .load .., h, _ | _, _, .natToReal .., h, _
  | _, _, .intToReal .., h, _ | _, _, .minimumFloat .., h, _ => Bool.noConfusion h

private theorem stmtsFoot_of_pure (code : List Stmt) (h : code.all pureStmt = Bool.true) :
    ∀ b, stmtsFoot code b = (∅, ∅) := by
  induction code with
  | nil => simp [stmtsFoot]
  | cons hd tl ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    have hhd (s : BlockState) : stmtFoot hd s = (∅, ∅) := by
      cases hd <;> simp_all [pureStmt, stmtFoot, opReads_of_pureOp]
    intro b
    rw [stmtsFoot, hhd]
    cases stepStmt hd b <;> simp [ih h.2, Foot.seq]

private theorem stepStmts_cons_eq {st : Stmt} {rest : List Stmt} {s s₁ s₂ : BlockState}
    (h1 : stepStmt st s = some s₁) (h2 : stepStmts rest s₁ = some s₂) :
    stepStmts (st :: rest) s = some s₂ := by
  conv_lhs => unfold stepStmts
  simp only [h1]
  exact h2

private theorem stmtsFoot_cons_empty {st : Stmt} {rest : List Stmt} {s s₁ : BlockState}
    (h1 : stepStmt st s = some s₁) (hf : stmtFoot st s = (∅, ∅)) :
    stmtsFoot (st :: rest) s = stmtsFoot rest s₁ := by
  rw [stmtsFoot]
  simp [Foot.seq, h1, hf]

private theorem stmtFoot_assign_pure {dt : TileDType} {sh : TileShape} {nm : RegName}
    {e : Op dt sh} {s : BlockState} (h : opReads e s = ∅) :
    stmtFoot (.assign dt sh nm e) s = (∅, ∅) := by
  simp [stmtFoot, h]

private theorem stepStmts_append {c1 c2 : List Stmt} {s s1 s2 : BlockState}
    (h1 : stepStmts c1 s = some s1) (h2 : stepStmts c2 s1 = some s2) :
    stepStmts (c1 ++ c2) s = some s2 := by
  induction c1 generalizing s with
  | nil => rw [stepStmts] at h1; cases h1; exact h2
  | cons st rest ih =>
    rw [List.cons_append, stepStmts]
    rw [stepStmts] at h1
    cases hst : stepStmt st s with
    | none => simp [hst] at h1
    | some s' => simp only [hst] at h1 ⊢; exact ih h1

private theorem stmtsFoot_append {c1 c2 : List Stmt} {s s1 : BlockState}
    (h1 : stepStmts c1 s = some s1) :
    stmtsFoot (c1 ++ c2) s = Foot.seq (stmtsFoot c1 s) (stmtsFoot c2 s1) := by
  induction c1 generalizing s with
  | nil => rw [stepStmts] at h1; cases h1; simp [stmtsFoot, Foot.seq]
  | cons st rest ih =>
    rw [List.cons_append, stmtsFoot]
    rw [stepStmts] at h1
    cases hst : stepStmt st s with
    | none => simp [hst] at h1
    | some s' =>
      simp only [hst] at h1 ⊢
      rw [stmtsFoot, hst, ih h1]
      simp [Foot.seq, Set.union_assoc]

/-! ### Pure cuts (`0, 2, 3, 4, 5, 6, 7`): exact `rfl'` reduction for any `b : BlockState` -/

private def coreNames : List RegName :=
  ["ntokens", "N", "stride_m", "stride_n", "rank", "num_ranks", "N_CHUNKS",
   "pid", "npid", "N_per_chunk", "blocks_n_per_chunk", "blocks_m", "n_chunk"]

private def purePreservesCore : Stmt → Bool
  | .assign _ _ nm op => pureOp op && !(coreNames.contains nm)
  | _ => Bool.false

private theorem pureStmt_of_purePreservesCore {st : Stmt} (h : purePreservesCore st = Bool.true) :
    pureStmt st = Bool.true := by
  cases st with
  | assign _ _ _ op => exact (Bool.and_eq_true_iff.mp h).1
  | _ => cases h

private theorem stepStmts_purePreservesCore {code : List Stmt}
    (h : code.all purePreservesCore = Bool.true) {b b' : BlockState}
    (hrun : stepStmts code b = some b') :
    b'.mem = b.mem ∧ b'.pids = b.pids ∧ b'.numPids = b.numPids ∧
    (∀ dt sh nm, coreNames.contains nm = Bool.true → b'.regs dt sh nm = b.regs dt sh nm) := by
  induction code generalizing b with
  | nil =>
    rw [stepStmts] at hrun; cases hrun
    exact ⟨rfl, rfl, rfl, fun _ _ _ _ => rfl⟩
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    rw [stepStmts] at hrun
    cases hst : stepStmt st b with
    | none => simp [hst] at hrun
    | some mid =>
      simp only [hst] at hrun
      obtain ⟨hm, hp, hn, hr⟩ := ih h.2 hrun
      cases st with
      | assign dt sh nm op =>
        have hnot : coreNames.contains nm = Bool.false := by
          have := (Bool.and_eq_true_iff.mp h.1).2
          simpa using this
        simp only [stepStmt, bind, Option.bind_eq_some_iff, Option.some.injEq] at hst
        obtain ⟨v, _, rfl⟩ := hst
        refine ⟨hm, hp, hn, fun dt' sh' nm' hnm' => ?_⟩
        rw [hr dt' sh' nm' hnm']
        have hne : nm' ≠ nm := fun heq => by subst heq; rw [hnot] at hnm'; cases hnm'
        exact setReg_ne b v hne
      | _ => cases h.1

private theorem hasReg_of_regs_eq {b b' : BlockState} {nm : RegName} {dt : TileDType}
    {sh : TileShape} {v : Tile dt sh}
    (heq : ∀ dt' sh', b'.regs dt' sh' nm = b.regs dt' sh' nm) (h : HasReg b nm dt sh v) :
    HasReg b' nm dt sh v :=
  ⟨(heq dt sh).trans h.1, fun dt' sh' hne => (heq dt' sh').trans (h.2 dt' sh' hne)⟩

private theorem coreView_of_purePreservesCore {r p : Fin 2} {code : List Stmt}
    (h : code.all purePreservesCore = Bool.true) {b b' : BlockState}
    (hc : CoreView r p b) (hrun : stepStmts code b = some b') :
    CoreView r p b' ∧ b'.mem = b.mem := by
  obtain ⟨hm, hp, hn, hr⟩ := stepStmts_purePreservesCore h hrun
  rcases hc with ⟨⟨hp0, hn0, r1, r2, r3, r4, r5, r6, r7⟩, r8, r9, r10, r11, r12, r13⟩
  refine ⟨⟨⟨hp.trans hp0, hn.trans hn0,
    hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) r1,
    hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) r2,
    hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) r3,
    hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) r4,
    hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) r5,
    hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) r6,
    hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) r7⟩,
    hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) r8,
    hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) r9,
    hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) r10,
    hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) r11,
    hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) r12,
    hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) r13⟩, hm⟩

private noncomputable def cut0Code (r p : Fin 2) : List Stmt :=
  match arFixedBody.start.prepare (arArgs r p) (withInitView r p default) with
  | some c => c.evaluated.code
  | none => []

private noncomputable def cutCodeOf (pc : Cursor) (r p : Fin 2) : List Stmt :=
  match pc.prepare (arArgs r p) (withCoreView r p default) with
  | some c => c.evaluated.code
  | none => []

set_option maxRecDepth 20000 in
private theorem cut0Code_pure (r p : Fin 2) : (cut0Code r p).all pureStmt = Bool.true := by
  fin_cases r <;> fin_cases p <;> rfl'

set_option maxRecDepth 20000 in
private theorem cut3P0Code_pure (r : Fin 2) :
    (cutCodeOf k2AfterPre r 0).all purePreservesCore = Bool.true := by
  fin_cases r <;> rfl'

set_option maxRecDepth 20000 in
private theorem cut3P1Code_pure (r : Fin 2) :
    (cutCodeOf k2AfterPre r 1).all purePreservesCore = Bool.true := by
  fin_cases r <;> rfl'

set_option maxRecDepth 20000 in
private theorem cut4Code_pure (r : Fin 2) :
    (cutCodeOf k3Poll0 r 0).all purePreservesCore = Bool.true := by
  fin_cases r <;> rfl'

set_option maxRecDepth 20000 in
private theorem cut5Code_pure (r : Fin 2) :
    (cutCodeOf k4Poll1 r 0).all purePreservesCore = Bool.true := by
  fin_cases r <;> rfl'

set_option maxRecDepth 20000 in
private theorem cut6Code_pure (r : Fin 2) :
    (cutCodeOf k5PostArrive r 0).all purePreservesCore = Bool.true := by
  fin_cases r <;> rfl'

private theorem hasReg_setReg_same (s : BlockState) (nm : RegName) (dt : TileDType)
    (sh : TileShape) (v : Tile dt sh) :
    HasReg (s.setReg nm dt sh v) nm dt sh v := by
  refine ⟨setReg_same .., fun dt' sh' hne => ?_⟩
  simp only [BlockState.setReg]
  by_cases hd : dt' = dt
  · subst hd
    have hs : sh' ≠ sh := fun h => hne ⟨rfl, h⟩
    simp [hs]
  · simp [hd]

private theorem hasReg_setReg_ne {s : BlockState} {nm nm' : RegName} {dt dt' : TileDType}
    {sh sh' : TileShape} {v : Tile dt sh} (v' : Tile dt' sh') (hne : nm ≠ nm')
    (h : HasReg s nm dt sh v) :
    HasReg (s.setReg nm' dt' sh' v') nm dt sh v :=
  hasReg_of_regs_eq (fun _ _ => setReg_ne s v' hne) h

private def initNames : List RegName :=
  ["ntokens", "N", "stride_m", "stride_n", "rank", "num_ranks", "N_CHUNKS"]

private def purePreservesInit : Stmt → Bool
  | .assign _ _ nm op => pureOp op && !(initNames.contains nm)
  | _ => Bool.false

private theorem stepStmts_purePreservesInit {code : List Stmt}
    (h : code.all purePreservesInit = Bool.true) {b b' : BlockState}
    (hrun : stepStmts code b = some b') :
    b'.mem = b.mem ∧ b'.pids = b.pids ∧ b'.numPids = b.numPids ∧
    (∀ dt sh nm, initNames.contains nm = Bool.true → b'.regs dt sh nm = b.regs dt sh nm) := by
  induction code generalizing b with
  | nil =>
    rw [stepStmts] at hrun; cases hrun
    exact ⟨rfl, rfl, rfl, fun _ _ _ _ => rfl⟩
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    rw [stepStmts] at hrun
    cases hst : stepStmt st b with
    | none => simp [hst] at hrun
    | some mid =>
      simp only [hst] at hrun
      obtain ⟨hm, hp, hn, hr⟩ := ih h.2 hrun
      cases st with
      | assign dt sh nm op =>
        have hnot : initNames.contains nm = Bool.false := by
          have := (Bool.and_eq_true_iff.mp h.1).2; simpa using this
        simp only [stepStmt, bind, Option.bind_eq_some_iff, Option.some.injEq] at hst
        obtain ⟨v, _, rfl⟩ := hst
        refine ⟨hm, hp, hn, fun dt' sh' nm' hnm' => ?_⟩
        rw [hr dt' sh' nm' hnm']
        have hne : nm' ≠ nm := fun heq => by subst heq; rw [hnot] at hnm'; cases hnm'
        exact setReg_ne b v hne
      | _ => cases h.1

/-- Track whether every assignment to `nm` in `code` uses `(dt, sh)` and at least one exists. -/
private def assignsOnly (nm : RegName) (dt : TileDType) (sh : TileShape) : List Stmt → Bool × Bool
  | [] => (Bool.false, Bool.true)
  | .assign dt' sh' nm' _ :: rest =>
    let (seen, ok) := assignsOnly nm dt sh rest
    if nm' == nm then (Bool.true, ok && decide (dt' = dt ∧ sh' = sh))
    else (seen, ok)
  | _ :: rest => (Bool.false, Bool.false)

private theorem stepStmts_assignsOnly_none {nm : RegName} {dt : TileDType} {sh : TileShape}
    {code : List Stmt} (h : assignsOnly nm dt sh code = (Bool.true, Bool.true))
    {b b' : BlockState} (hrun : stepStmts code b = some b') :
    ∀ dt' sh', ¬ (dt' = dt ∧ sh' = sh) → b'.regs dt' sh' nm = none := by
  induction code generalizing b with
  | nil => simp [assignsOnly] at h
  | cons st rest ih =>
    rw [stepStmts] at hrun
    cases hst : stepStmt st b with
    | none => simp [hst] at hrun
    | some mid =>
      simp only [hst] at hrun
      cases st with
      | assign dt0 sh0 nm0 op0 =>
        simp only [stepStmt, bind, Option.bind_eq_some_iff, Option.some.injEq] at hst
        obtain ⟨v0, _, rfl⟩ := hst
        simp only [assignsOnly] at h
        cases hr : assignsOnly nm dt sh rest with
        | mk seen ok =>
          rw [hr] at h
          dsimp only at h
          by_cases heq : nm0 == nm
          · simp only [heq, ↓reduceIte, Prod.mk.injEq, Bool.and_eq_true, decide_eq_true_eq] at h
            obtain ⟨_, hok, hdt, hsh⟩ := h
            have hnm0 : nm0 = nm := by simpa using heq
            cases hdt; cases hsh; cases hnm0
            by_cases hseen : seen = Bool.true
            · subst hseen; exact ih (by rw [hr, hok]) hrun
            · have hseenF : seen = Bool.false := by cases seen <;> simp_all
              subst hseenF
              -- `nm` is not assigned in `rest`, so `b'.regs _ _ nm = (b.setReg ...).regs _ _ nm`
              have hpres : ∀ (l : List Stmt) (s s' : BlockState),
                  assignsOnly nm dt sh l = (Bool.false, Bool.true) →
                  stepStmts l s = some s' → ∀ d' sh', s'.regs d' sh' nm = s.regs d' sh' nm := by
                intro l
                induction l with
                | nil => intro s s' _ h' _ _; rw [stepStmts] at h'; cases h'; rfl
                | cons x xs ihx =>
                  intro s s' hl h' d' sh'
                  rw [stepStmts] at h'
                  cases hx : stepStmt x s with
                  | none => simp [hx] at h'
                  | some sm =>
                    simp only [hx] at h'
                    cases x with
                    | assign dx shx nmx opx =>
                      simp only [assignsOnly] at hl
                      cases hxs : assignsOnly nm dt sh xs with
                      | mk sx ox =>
                        rw [hxs] at hl; dsimp only at hl
                        by_cases hnx : nmx == nm
                        · simp [hnx] at hl
                        · simp only [hnx, Bool.false_eq_true, ↓reduceIte, Prod.mk.injEq] at hl
                          obtain ⟨rfl, rfl⟩ := hl
                          simp only [stepStmt, bind, Option.bind_eq_some_iff, Option.some.injEq] at hx
                          obtain ⟨vx, _, rfl⟩ := hx
                          rw [ihx _ _ hxs h' d' sh']
                          have hne : nm ≠ nmx := fun e => by subst e; simp at hnx
                          exact setReg_ne s vx hne
                    | _ => simp [assignsOnly] at hl
              intro dt' sh' hne
              rw [hpres rest _ _ (by rw [hr, hok]) hrun dt' sh']
              exact (hasReg_setReg_same b nm dt sh v0).2 dt' sh' hne
          · simp only [heq, Bool.false_eq_true, ↓reduceIte, Prod.mk.injEq] at h
            obtain ⟨rfl, rfl⟩ := h
            exact ih hr hrun
      | _ => simp [assignsOnly] at h

set_option maxRecDepth 20000 in
private theorem cut0Code_initPres (r p : Fin 2) :
    (cut0Code r p).all purePreservesInit = Bool.true := by
  fin_cases r <;> fin_cases p <;> rfl'

set_option maxRecDepth 20000 in
set_option maxHeartbeats 400000 in
private theorem cut0_prepare (r p : Fin 2) (b : BlockState) (hi : InitView r p b) :
    ∃ cut,
      arFixedBody.start.prepare (arArgs r p) b = some cut ∧
      cut.next = some (gWaitGemm r, k0) ∧
      cut.evaluated.code = cut0Code r p ∧
      CoreView r p cut.evaluated.state ∧
      cut.evaluated.state.mem = b.mem := by
  have hpre : arFixedBody.start.prepare (arArgs r p) b =
      arFixedBody.start.prepare (arArgs r p) (withInitView r p b) := by
    rw [withInitView_eq hi]
  have hnx : (arFixedBody.start.prepare (arArgs r p) (withInitView r p b)).map
      (fun c => (c.next, c.evaluated.code)) =
      some (some (gWaitGemm r, k0), cut0Code r p) := by
    fin_cases r <;> fin_cases p <;> rfl'
  have r8 : (arFixedBody.start.prepare (arArgs r p) (withInitView r p b)).bind (·.evaluated.state.regs .nat [] "pid") = some (Tile.scalar p.val) := by fin_cases r <;> fin_cases p <;> rfl'
  have r9 : (arFixedBody.start.prepare (arArgs r p) (withInitView r p b)).bind (·.evaluated.state.regs .nat [] "npid") = some (Tile.scalar (2 : Nat)) := by fin_cases r <;> fin_cases p <;> rfl'
  have r10 : (arFixedBody.start.prepare (arArgs r p) (withInitView r p b)).bind (·.evaluated.state.regs .int [] "N_per_chunk") = some (Tile.scalar (2 : Int)) := by fin_cases r <;> fin_cases p <;> rfl'
  have r11 : (arFixedBody.start.prepare (arArgs r p) (withInitView r p b)).bind (·.evaluated.state.regs .int [] "blocks_n_per_chunk") = some (Tile.scalar (2 : Int)) := by fin_cases r <;> fin_cases p <;> rfl'
  have r12 : (arFixedBody.start.prepare (arArgs r p) (withInitView r p b)).bind (·.evaluated.state.regs .int [] "blocks_m") = some (Tile.scalar (1 : Int)) := by fin_cases r <;> fin_cases p <;> rfl'
  have r13 : (arFixedBody.start.prepare (arArgs r p) (withInitView r p b)).bind (·.evaluated.state.regs .int [] "n_chunk") = some (Tile.scalar (0 : Int)) := by fin_cases r <;> fin_cases p <;> rfl'
  cases h : arFixedBody.start.prepare (arArgs r p) (withInitView r p b) with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.bind_some, Option.some.injEq, Prod.mk.injEq] at hnx r8 r9 r10 r11 r12 r13
    have hp' : arFixedBody.start.prepare (arArgs r p) b = some cut := hpre.trans h
    have hruns : stepStmts (cut0Code r p) b = some cut.evaluated.state := by
      rw [← hnx.2]; exact Cursor.prepare_code_runs hp' rfl
    obtain ⟨hm, hp, hn, hr⟩ := stepStmts_purePreservesInit (cut0Code_initPres r p) hruns
    rcases hi with ⟨hp0, hn0, i1, i2, i3, i4, i5, i6, i7⟩
    refine ⟨cut, hp', hnx.1, hnx.2, ⟨⟨hp.trans hp0, hn.trans hn0,
      hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) i1,
      hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) i2,
      hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) i3,
      hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) i4,
      hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) i5,
      hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) i6,
      hasReg_of_regs_eq (fun dt' sh' => hr dt' sh' _ (by decide)) i7⟩,
      ⟨r8, stepStmts_assignsOnly_none (by fin_cases r <;> fin_cases p <;> rfl') hruns⟩,
      ⟨r9, stepStmts_assignsOnly_none (by fin_cases r <;> fin_cases p <;> rfl') hruns⟩,
      ⟨r10, stepStmts_assignsOnly_none (by fin_cases r <;> fin_cases p <;> rfl') hruns⟩,
      ⟨r11, stepStmts_assignsOnly_none (by fin_cases r <;> fin_cases p <;> rfl') hruns⟩,
      ⟨r12, stepStmts_assignsOnly_none (by fin_cases r <;> fin_cases p <;> rfl') hruns⟩,
      ⟨r13, stepStmts_assignsOnly_none (by fin_cases r <;> fin_cases p <;> rfl') hruns⟩⟩, hm⟩

private theorem cut2_prepare (r p : Fin 2) (b : BlockState) :
    (k1PreWait r).prepare (arArgs r p) b =
      some ⟨⟨b, []⟩, some (gWaitGrid r 2, k2AfterPre)⟩ := by
  fin_cases r <;> fin_cases p <;> rfl'

private theorem pure_cut_of_next_code {r p : Fin 2} {pc : Cursor}
    (hret : pc.returned = none) (hinv : pc.invalid = Bool.false)
    {b : BlockState} (hc : CoreView r p b)
    {nxt : Option (SiteGroup × Cursor)}
    (hpure : (cutCodeOf pc r p).all purePreservesCore = Bool.true)
    (hall : (pc.prepare (arArgs r p) (withCoreView r p b)).map (fun c => (c.next, c.evaluated.code)) =
      some (nxt, cutCodeOf pc r p)) :
    ∃ cut,
      pc.prepare (arArgs r p) b = some cut ∧
      cut.next = nxt ∧
      cut.evaluated.code = cutCodeOf pc r p ∧
      CoreView r p cut.evaluated.state ∧
      cut.evaluated.state.mem = b.mem := by
  have hpre : pc.prepare (arArgs r p) b = pc.prepare (arArgs r p) (withCoreView r p b) := by
    rw [withCoreView_eq hc]
  cases h : pc.prepare (arArgs r p) (withCoreView r p b) with
  | none => simp [h] at hall
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hall
    have hp' : pc.prepare (arArgs r p) b = some cut := hpre.trans h
    have hent : pc.enter b = some b := by simp [Cursor.enter, hret, hinv]
    have hruns : stepStmts cut.evaluated.code b = some cut.evaluated.state :=
      Cursor.prepare_code_runs hp' hent
    rw [hall.2] at hruns
    obtain ⟨hc', hm⟩ := coreView_of_purePreservesCore hpure hc hruns
    exact ⟨cut, hp', hall.1, hall.2, hc', hm⟩

set_option maxRecDepth 20000 in
private theorem cut3_p0_prepare (r : Fin 2) (b : BlockState) (hc : CoreView r 0 b) :
    ∃ cut,
      k2AfterPre.prepare (arArgs r 0) b = some cut ∧
      cut.next = some (gStoreTopk r, k3Poll0) ∧
      cut.evaluated.code = cutCodeOf k2AfterPre r 0 ∧
      CoreView r 0 cut.evaluated.state ∧
      cut.evaluated.state.mem = b.mem :=
  pure_cut_of_next_code rfl rfl hc (cut3P0Code_pure r) (by fin_cases r <;> rfl')

set_option maxRecDepth 20000 in
private theorem cut3_p1_prepare (r : Fin 2) (b : BlockState) (hc : CoreView r 1 b) :
    ∃ cut,
      k2AfterPre.prepare (arArgs r 1) b = some cut ∧
      cut.next = some (gBumpGrid r, k6PostWait r) ∧
      cut.evaluated.code = cutCodeOf k2AfterPre r 1 ∧
      CoreView r 1 cut.evaluated.state ∧
      cut.evaluated.state.mem = b.mem :=
  pure_cut_of_next_code rfl rfl hc (cut3P1Code_pure r) (by fin_cases r <;> rfl')

set_option maxRecDepth 20000 in
private theorem cut4_prepare (r : Fin 2) (b : BlockState) (hc : CoreView r 0 b) :
    ∃ cut,
      k3Poll0.prepare (arArgs r 0) b = some cut ∧
      cut.next = some (gPollTopk 0, k4Poll1) ∧
      cut.evaluated.code = cutCodeOf k3Poll0 r 0 ∧
      CoreView r 0 cut.evaluated.state ∧
      cut.evaluated.state.mem = b.mem :=
  pure_cut_of_next_code rfl rfl hc (cut4Code_pure r) (by fin_cases r <;> rfl')

set_option maxRecDepth 20000 in
private theorem cut5_prepare (r : Fin 2) (b : BlockState) (hc : CoreView r 0 b) :
    ∃ cut,
      k4Poll1.prepare (arArgs r 0) b = some cut ∧
      cut.next = some (gPollTopk 1, k5PostArrive) ∧
      cut.evaluated.code = cutCodeOf k4Poll1 r 0 ∧
      CoreView r 0 cut.evaluated.state ∧
      cut.evaluated.state.mem = b.mem :=
  pure_cut_of_next_code rfl rfl hc (cut5Code_pure r) (by fin_cases r <;> rfl')

set_option maxRecDepth 20000 in
private theorem cut6_prepare (r : Fin 2) (b : BlockState) (hc : CoreView r 0 b) :
    ∃ cut,
      k5PostArrive.prepare (arArgs r 0) b = some cut ∧
      cut.next = some (gBumpGrid r, k6PostWait r) ∧
      cut.evaluated.code = cutCodeOf k5PostArrive r 0 ∧
      CoreView r 0 cut.evaluated.state ∧
      cut.evaluated.state.mem = b.mem :=
  pure_cut_of_next_code rfl rfl hc (cut6Code_pure r) (by fin_cases r <;> rfl')

private theorem cut7_prepare (r p : Fin 2) (b : BlockState) :
    (k6PostWait r).prepare (arArgs r p) b =
      some ⟨⟨b, []⟩, some (gWaitGrid r 4, k7Allreduce)⟩ := by
  fin_cases r <;> fin_cases p <;> rfl'

/-! ### Memory-dependent cuts (`1` local top-k reduction, `8` cross-rank allreduce) -/

private theorem tile1_eq {dt : TileDType} {t : Tile dt [1]} {v : TileCarrier dt}
    (h : t.data (⟨0, by omega⟩, PUnit.unit) = v) : t = ⟨fun _ => v⟩ := by
  cases t with | mk d =>
  congr 1; funext ⟨⟨i, hi⟩, u⟩; cases u
  have hi0 : i = 0 := by omega
  subst hi0; exact h

private theorem tile11_eq {dt : TileDType} {t : Tile dt [1, 1]} {v : TileCarrier dt}
    (h : t.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit) = v) : t = ⟨fun _ => v⟩ := by
  cases t with | mk d =>
  congr 1; funext ⟨⟨i, hi⟩, ⟨j, hj⟩, u⟩; cases u
  have hi0 : i = 0 := by omega
  have hj0 : j = 0 := by omega
  subst hi0; subst hj0; exact h

private theorem evalOp_tile1 {dt : TileDType} {op : Op dt [1]} {s : BlockState} {v : TileCarrier dt}
    (h : (evalOp op s).map (·.data (⟨0, by omega⟩, PUnit.unit)) = some v) :
    evalOp op s = some ⟨fun _ => v⟩ := by
  cases he : evalOp op s with
  | none => simp [he] at h
  | some t => simp only [he, Option.map_some, Option.some.injEq] at h; exact congrArg some (tile1_eq h)

private theorem evalOp_tile11 {dt : TileDType} {op : Op dt [1, 1]} {s : BlockState} {v : TileCarrier dt}
    (h : (evalOp op s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some v) :
    evalOp op s = some ⟨fun _ => v⟩ := by
  cases he : evalOp op s with
  | none => simp [he] at h
  | some t => simp only [he, Option.map_some, Option.some.injEq] at h; exact congrArg some (tile11_eq h)

private theorem step1_scalar (st : Stmt) (s : BlockState) (dt : TileDType) (nm : RegName) (v : TileCarrier dt)
    (h : match st with
      | .assign dt' [] nm' op =>
        if hdt : dt' = dt then nm' = nm ∧ (evalOp op s).map (·.data PUnit.unit) = some (hdt ▸ v) else False
      | _ => False) :
    stepStmt st s = some (s.setReg nm dt [] (Tile.scalar v)) := by
  cases st with
  | assign dt' sh' nm' op =>
    cases sh' with
    | nil =>
      dsimp only at h
      split at h
      · rename_i hdt; subst hdt; obtain ⟨rfl, hv⟩ := h
        cases he : evalOp op s with
        | none => simp [he] at hv
        | some t =>
          simp only [he, Option.map_some, Option.some.injEq] at hv
          have ht : t = Tile.scalar v := by cases t with | mk d => congr 1; funext u; cases u; exact hv
          rw [stepStmt, he, ht]; rfl
      · exact False.elim h
    | cons _ _ => exact False.elim h
  | _ => exact False.elim h

private theorem step1_1 (st : Stmt) (s : BlockState) (dt : TileDType) (nm : RegName) (v : TileCarrier dt)
    (h : match st with
      | .assign dt' [1] nm' op =>
        if hdt : dt' = dt then nm' = nm ∧ (evalOp op s).map (·.data (⟨0, by omega⟩, PUnit.unit)) = some (hdt ▸ v) else False
      | _ => False) :
    stepStmt st s = some (s.setReg nm dt [1] ⟨fun _ => v⟩) := by
  cases st with
  | assign dt' sh' nm' op =>
    match sh' with
    | [1] =>
      dsimp only at h
      split at h
      · rename_i hdt; subst hdt; obtain ⟨rfl, hv⟩ := h
        rw [stepStmt, evalOp_tile1 hv]; rfl
      · exact False.elim h
    | [] | 0 :: _ | (_ + 2) :: _ | 1 :: _ :: _ => exact False.elim h
  | _ => exact False.elim h

private theorem step1_11 (st : Stmt) (s : BlockState) (dt : TileDType) (nm : RegName) (v : TileCarrier dt)
    (h : match st with
      | .assign dt' [1, 1] nm' op =>
        if hdt : dt' = dt then nm' = nm ∧ (evalOp op s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (hdt ▸ v) else False
      | _ => False) :
    stepStmt st s = some (s.setReg nm dt [1, 1] ⟨fun _ => v⟩) := by
  cases st with
  | assign dt' sh' nm' op =>
    match sh' with
    | [1, 1] =>
      dsimp only at h
      split at h
      · rename_i hdt; subst hdt; obtain ⟨rfl, hv⟩ := h
        rw [stepStmt, evalOp_tile11 hv]; rfl
      · exact False.elim h
    | [] | [_] | 0 :: _ :: _ | (_ + 2) :: _ :: _ | 1 :: 0 :: _ | 1 :: (_ + 2) :: _ | 1 :: 1 :: _ :: _ =>
      simp only at h
  | _ => exact False.elim h

private theorem step1_store11_ptr (st : Stmt) (s : BlockState) (dt : TileDType) (reg : RegionName) (off : Nat) (v : TileCarrier dt)
    (h : match st with
      | .store dt' [1, 1] (.ptr ptr) val (.mask m) =>
        if hdt : dt' = dt then
          (evalOp val s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (hdt ▸ v) ∧
          (evalOp m s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true ∧
          (evalOp ptr s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (reg, off)
        else False
      | _ => False) :
    stepStmt st s = some (s.writeMemTyped dt reg off v) := by
  cases st with
  | store dt' sh' mem val mask =>
    cases sh' with
    | nil => exact False.elim h
    | cons a l =>
      cases a with
      | zero => exact False.elim h
      | succ a =>
        cases a with
        | succ _ => exact False.elim h
        | zero =>
          cases l with
          | nil => exact False.elim h
          | cons b l2 =>
            cases b with
            | zero => exact False.elim h
            | succ b =>
              cases b with
              | succ _ => exact False.elim h
              | zero =>
                cases l2 with
                | cons _ _ => exact False.elim h
                | nil =>
                  cases mem with
                  | region _ _ | blockPtr _ _ => exact False.elim h
                  | ptr ptr =>
                    cases mask with
                    | none | maskOther _ _ => exact False.elim h
                    | mask m =>
                      dsimp only at h
                      split at h
                      · rename_i hdt; subst hdt; obtain ⟨hv, hm, hp⟩ := h
                        rw [stepStmt, evalOp_tile11 hv, evalOp_tile11 hm]
                        dsimp only
                        rw [evalOp_tile11 hp]; rfl
                      · exact False.elim h
  | _ => exact False.elim h

private theorem step1_store11_region (st : Stmt) (s : BlockState) (dt : TileDType) (reg : RegionName) (off : Nat) (v : TileCarrier dt)
    (h : match st with
      | .store dt' [1, 1] (.region r opOff) val (.mask m) =>
        if hdt : dt' = dt then
          Region.cast r = reg ∧
          (evalOp val s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (hdt ▸ v) ∧
          (evalOp m s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true ∧
          (evalOp opOff s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some off
        else False
      | _ => False) :
    stepStmt st s = some (s.writeMemTyped dt reg off v) := by
  cases st with
  | store dt' sh' mem val mask =>
    cases sh' with
    | nil => exact False.elim h
    | cons a l =>
      cases a with
      | zero => exact False.elim h
      | succ a =>
        cases a with
        | succ _ => exact False.elim h
        | zero =>
          cases l with
          | nil => exact False.elim h
          | cons b l2 =>
            cases b with
            | zero => exact False.elim h
            | succ b =>
              cases b with
              | succ _ => exact False.elim h
              | zero =>
                cases l2 with
                | cons _ _ => exact False.elim h
                | nil =>
                  cases mem with
                  | ptr _ | blockPtr _ _ => exact False.elim h
                  | region r opOff =>
                    cases mask with
                    | none | maskOther _ _ => exact False.elim h
                    | mask m =>
                      dsimp only at h
                      split at h
                      · rename_i hdt; subst hdt; obtain ⟨rfl, hv, hm, ho⟩ := h
                        rw [stepStmt, evalOp_tile11 hv, evalOp_tile11 hm]
                        dsimp only
                        rw [evalOp_tile11 ho]; rfl
                      · exact False.elim h
  | _ => exact False.elim h

private theorem foot1_pure (st : Stmt) (s : BlockState) (h : pureStmt st = Bool.true) :
    stmtFoot st s = (∅, ∅) := by
  cases st <;> simp_all [pureStmt, stmtFoot, opReads_of_pureOp]

private theorem accessCells_ptr11 {dt : TileDType} {ptr : Op .ptr [1, 1]} {m : Op .bool [1, 1]}
    {s : BlockState} {reg : RegionName} {off : Nat}
    (hpE : (evalOp ptr s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (reg, off))
    (hmE : (evalOp m s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true) :
    accessCells (.ptr ptr : MemAccess dt [1, 1]) s (MaskOpt.Active s (.mask m : MaskOpt dt [1, 1])) = {(reg, off)} ∧
    ∀ oth, accessCells (.ptr ptr : MemAccess dt [1, 1]) s (MaskOpt.Active s (.maskOther m oth : MaskOpt dt [1, 1])) = {(reg, off)} := by
  have hp := evalOp_tile11 hpE
  have hm := evalOp_tile11 hmE
  constructor
  · ext c
    simp only [accessCells, MaskOpt.Active, Set.mem_setOf_eq, Set.mem_singleton_iff, hp, hm,
      Option.some.injEq, exists_eq_left']
    constructor
    · rintro ⟨_, _, rfl⟩; rfl
    · rintro rfl; exact ⟨(⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit), trivial, rfl⟩
  · intro oth
    ext c
    simp only [accessCells, MaskOpt.Active, Set.mem_setOf_eq, Set.mem_singleton_iff, hp, hm,
      Option.some.injEq, exists_eq_left']
    constructor
    · rintro ⟨_, _, rfl⟩; rfl
    · rintro rfl; exact ⟨(⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit), trivial, rfl⟩

private theorem accessCells_region11 {dt : TileDType} {r : Region dt} {opOff : Op .nat [1, 1]} {m : Op .bool [1, 1]}
    {s : BlockState} {off : Nat}
    (hoE : (evalOp opOff s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some off)
    (hmE : (evalOp m s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true) :
    accessCells (.region r opOff : MemAccess dt [1, 1]) s (MaskOpt.Active s (.mask m : MaskOpt dt [1, 1])) = {(Region.cast r, off)} := by
  have ho := evalOp_tile11 hoE
  have hm := evalOp_tile11 hmE
  ext c
  simp only [accessCells, MaskOpt.Active, Set.mem_setOf_eq, Set.mem_singleton_iff, ho, hm,
    Option.some.injEq, exists_eq_left']
  constructor
  · rintro ⟨_, _, rfl⟩; rfl
  · rintro rfl; exact ⟨(⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit), trivial, rfl⟩

private theorem foot1_load11_mask {st : Stmt} {dt : TileDType} {nm : RegName} {ptr : Op .ptr [1, 1]}
    {m : Op .bool [1, 1]} {pad : PaddingOption} {s : BlockState} {reg : RegionName} {off : Nat}
    (hst : st = .assign dt [1, 1] nm (.load dt (.ptr ptr) (.mask m) pad))
    (hptrP : pureOp ptr = Bool.true) (hmP : pureOp m = Bool.true)
    (hptrE : (evalOp ptr s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (reg, off))
    (hmE : (evalOp m s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true) :
    stmtFoot st s = ({(reg, off)}, ∅) := by
  rw [hst, stmtFoot, opReads, opReads_of_pureOp ptr hptrP s, opReads_of_pureOp m hmP s,
      (accessCells_ptr11 hptrE hmE).1]
  simp

private theorem foot1_load11_maskOther {st : Stmt} {dt : TileDType} {nm : RegName} {ptr : Op .ptr [1, 1]}
    {m : Op .bool [1, 1]} {oth : Op dt [1, 1]} {pad : PaddingOption} {s : BlockState} {reg : RegionName} {off : Nat}
    (hst : st = .assign dt [1, 1] nm (.load dt (.ptr ptr) (.maskOther m oth) pad))
    (hptrP : pureOp ptr = Bool.true) (hmP : pureOp m = Bool.true) (hothP : pureOp oth = Bool.true)
    (hptrE : (evalOp ptr s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (reg, off))
    (hmE : (evalOp m s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true) :
    stmtFoot st s = ({(reg, off)}, ∅) := by
  rw [hst, stmtFoot, opReads, opReads_of_pureOp ptr hptrP s, opReads_of_pureOp m hmP s,
      opReads_of_pureOp oth hothP s, (accessCells_ptr11 hptrE hmE).2 oth]
  simp

private theorem foot1_store11_ptr (st : Stmt) (s : BlockState) (reg : RegionName) (off : Nat)
    (h : match st with
      | .store _ [1, 1] (.ptr ptr) val (.mask m) =>
        pureOp val = Bool.true ∧ pureOp ptr = Bool.true ∧ pureOp m = Bool.true ∧
        (evalOp ptr s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (reg, off) ∧
        (evalOp m s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true
      | _ => False) :
    stmtFoot st s = (∅, {(reg, off)}) := by
  cases st with
  | store dt sh mem val mask =>
    cases sh with
    | nil => exact False.elim h
    | cons a l =>
      cases a with
      | zero => exact False.elim h
      | succ a =>
        cases a with
        | succ _ => exact False.elim h
        | zero =>
          cases l with
          | nil => exact False.elim h
          | cons b l2 =>
            cases b with
            | zero => exact False.elim h
            | succ b =>
              cases b with
              | succ _ => exact False.elim h
              | zero =>
                cases l2 with
                | cons _ _ => exact False.elim h
                | nil =>
                  cases mem with
                  | region _ _ | blockPtr _ _ => exact False.elim h
                  | ptr ptr =>
                    cases mask with
                    | none | maskOther _ _ => exact False.elim h
                    | mask m =>
                      obtain ⟨hvP, hpP, hmP, hpE, hmE⟩ := h
                      rw [stmtFoot, memReads, maskReads, opReads_of_pureOp val hvP s,
                          opReads_of_pureOp ptr hpP s, opReads_of_pureOp m hmP s,
                          (accessCells_ptr11 hpE hmE).1]
                      simp
  | _ => exact False.elim h

private theorem foot1_store11_region (st : Stmt) (s : BlockState) (reg : RegionName) (off : Nat)
    (h : match st with
      | .store _ [1, 1] (.region r opOff) val (.mask m) =>
        Region.cast r = reg ∧
        pureOp val = Bool.true ∧ pureOp opOff = Bool.true ∧ pureOp m = Bool.true ∧
        (evalOp opOff s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some off ∧
        (evalOp m s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true
      | _ => False) :
    stmtFoot st s = (∅, {(reg, off)}) := by
  cases st with
  | store dt sh mem val mask =>
    cases sh with
    | nil => exact False.elim h
    | cons a l =>
      cases a with
      | zero => exact False.elim h
      | succ a =>
        cases a with
        | succ _ => exact False.elim h
        | zero =>
          cases l with
          | nil => exact False.elim h
          | cons b l2 =>
            cases b with
            | zero => exact False.elim h
            | succ b =>
              cases b with
              | succ _ => exact False.elim h
              | zero =>
                cases l2 with
                | cons _ _ => exact False.elim h
                | nil =>
                  cases mem with
                  | ptr _ | blockPtr _ _ => exact False.elim h
                  | region r opOff =>
                    cases mask with
                    | none | maskOther _ _ => exact False.elim h
                    | mask m =>
                      obtain ⟨rfl, hvP, hoP, hmP, hoE, hmE⟩ := h
                      rw [stmtFoot, memReads, maskReads, opReads_of_pureOp val hvP s,
                          opReads_of_pureOp opOff hoP s, opReads_of_pureOp m hmP s,
                          accessCells_region11 hoE hmE]
                      simp
  | _ => exact False.elim h

private theorem stepStmts_cons {st : Stmt} {rest : List Stmt} {s s' : BlockState}
    (h : stepStmt st s = some s') :
    stepStmts (st :: rest) s = stepStmts rest s' := by rw [stepStmts, h]

private theorem stmtsFoot_cons {st : Stmt} {rest : List Stmt} {s s' : BlockState}
    (h : stepStmt st s = some s') :
    stmtsFoot (st :: rest) s = Foot.seq (stmtFoot st s) (stmtsFoot rest s') := by
  rw [stmtsFoot, h]

local syntax "step_code " term : conv
local macro_rules
  | `(conv| step_code $h) =>
    `(conv| (first
      | (rw [stepPrefixCode_eq]; tactic => exact $h)
      | (whnf; arg @4; first
          | (rw [stepPrefixCode_eq]; tactic => exact $h)
          | (whnf; arg @4; first
              | (rw [stepPrefixCode_eq]; tactic => exact $h)
              | (whnf; arg @4; first
                  | (rw [stepPrefixCode_eq]; tactic => exact $h)
                  | (whnf; arg @4; first
                      | (rw [stepPrefixCode_eq]; tactic => exact $h)
                      | (whnf; arg @4; first
                          | (rw [stepPrefixCode_eq]; tactic => exact $h)
                          | (whnf; arg @4; first
                              | (rw [stepPrefixCode_eq]; tactic => exact $h)
                              | (whnf; arg @4; first
                                  | (rw [stepPrefixCode_eq]; tactic => exact $h)
                                  | (whnf; arg @4; first
                                      | (rw [stepPrefixCode_eq]; tactic => exact $h)
                                      | (whnf; arg @4; first
                                          | (rw [stepPrefixCode_eq]; tactic => exact $h)
                                          | (whnf; arg @4; rw [stepPrefixCode_eq]; tactic => exact $h))))))))))))

/-! #### Cut 1 (`k0`): local top-k reduction (`TOPK = 2`) and pre-publish barrier arrive -/

private def lb2Code : List Stmt := match (loopBody[2]? : Option Node) with | some (.code ss) => ss | _ => []
private def lb4Code : List Stmt := match (loopBody[4]? : Option Node) with | some (.code ss) => ss | _ => []
private def sLocalLoop : Stmt := match localStmts with | [_, s, _, _] => s | _ => .assign .nat [] "x" (.constNat 0)
private def localLoopBody : List Stmt := match sLocalLoop with | .forRangeInt _ _ _ _ body => body | _ => []
private def kLoopBody : List Stmt := match (localLoopBody[7]? : Option Stmt) with | some (.forLoop _ _ body) => body | _ => []

private def site1BindStmt : Stmt :=
  .assign .ptr [] "__triton_dist_site1_result" (.ref .ptr [] "__triton_dist_site1_arg0")

private def site2BindStmt : Stmt :=
  .assign .ptr [] "__triton_dist_site2_result" (.ref .ptr [] "__triton_dist_site2_arg0")

/-- Exact ordinary statement list executed by Cut 1 (`k0`) on every CTA. -/
private def cut1Code : List Stmt :=
  [bind0Stmt] ++ lb2Code ++ [site1BindStmt] ++ lb4Code ++ [site2BindStmt] ++ localStmts

private def cut1S0 (r p : Fin 2) (b : BlockState) : BlockState :=
  (withCoreView r p b).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar 0)

private def cut1S2 (r p : Fin 2) (b : BlockState) : BlockState :=
  let s := (cut1S0 r p b).setReg "token" .nat [] (Tile.scalar 0)
  let s := s.setReg "offs_n_chunk" .int [] (Tile.scalar 0)
  s.setReg "__triton_dist_site1_arg0" .ptr [] (Tile.scalar ("grouped_gemm_out_ptr", 0))

private def cut1S2b (r p : Fin 2) (b : BlockState) : BlockState :=
  (cut1S2 r p b).setReg "__triton_dist_site1_result" .ptr [] (Tile.scalar ("grouped_gemm_out_ptr", 0))

private def cut1S4 (r p : Fin 2) (b : BlockState) : BlockState :=
  let s := (cut1S2b r p b).setReg "input_this_chunk_ptr" .ptr [] (Tile.scalar ("grouped_gemm_out_ptr", 0))
  s.setReg "__triton_dist_site2_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0))

private def cut1S4b (r p : Fin 2) (b : BlockState) : BlockState :=
  (cut1S4 r p b).setReg "__triton_dist_site2_result" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0))

private def cut1PreLoop (r p : Fin 2) (b : BlockState) : BlockState :=
  (cut1S4b r p b).setReg "reduced_topk_this_chunk_ptr" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0))

private def localVal (p : Fin 2) (b : BlockState) : TileCarrier .bf16 :=
  let v0 := b.readMemAs .bf16 "grouped_gemm_out_ptr" p.val
  let v1 := b.readMemAs .bf16 "grouped_gemm_out_ptr" (2 + p.val)
  let r0 := FloatDType.bf16.cast .real v0
  let r1 := FloatDType.bf16.cast .real v1
  FloatDType.bf16.ofReal (FloatDType.bf16.storeValue
    (FloatDType.real.cast .bf16
      (NumericDType.real.add (NumericDType.real.add (some 0) r0) r1)))

private theorem localVal_of_reals {p : Fin 2} {b : BlockState} {x0 x1 : ℝ}
    (h0 : b.mem "grouped_gemm_out_ptr" p.val = .of .bf16 (some x0))
    (h1 : b.mem "grouped_gemm_out_ptr" (2 + p.val) = .of .bf16 (some x1)) :
    localVal p b = some (x0 + x1) := by
  unfold localVal BlockState.readMemAs
  rw [h0, h1]
  simp [MemCell.of, MemCell.readAs, FloatDType.ofReal, FloatDType.storeValue, FloatDType.cast,
    FloatDType.toWithBot, FloatDType.ofWithBot, NumericDType.add]

private noncomputable def cut1AfterLoop (r p : Fin 2) (b : BlockState) : BlockState :=
  let v0 := b.readMemAs .bf16 "grouped_gemm_out_ptr" p.val
  let v1 := b.readMemAs .bf16 "grouped_gemm_out_ptr" (2 + p.val)
  let r0 := FloatDType.bf16.cast .real v0
  let r1 := FloatDType.bf16.cast .real v1
  let s := (cut1PreLoop r p b).setReg "tile_id" .int [] (Tile.scalar (p.val : Int))
  let s := s.setReg "tid_m" .int [] (Tile.scalar 0)
  let s := s.setReg "tid_n" .int [] (Tile.scalar (p.val : Int))
  let s := s.setReg "offs_m" .int [1] ⟨fun _ => 0⟩
  let s := s.setReg "offs_n" .int [1] ⟨fun _ => (p.val : Int)⟩
  let s := s.setReg "mask_m" .bool [1] ⟨fun _ => Bool.true⟩
  let s := s.setReg "mask_n" .bool [1] ⟨fun _ => Bool.true⟩
  let s := s.setReg "reduced_vals" .real [1, 1] ⟨fun _ => some (0 : ℝ)⟩
  let s := s.setReg "k" .nat [] (Tile.scalar 0)
  let s := s.setReg "expert_offset" .int [1] ⟨fun _ => 0⟩
  let s := s.setReg "expert_vals" .bf16 [1, 1] ⟨fun _ => v0⟩
  let s := s.setReg "reduced_vals" .real [1, 1] ⟨fun _ => NumericDType.real.add (some 0) r0⟩
  let s := s.setReg "k" .nat [] (Tile.scalar 1)
  let s := s.setReg "expert_offset" .int [1] ⟨fun _ => 1⟩
  let s := s.setReg "expert_vals" .bf16 [1, 1] ⟨fun _ => v1⟩
  let s := s.setReg "reduced_vals" .real [1, 1] ⟨fun _ => NumericDType.real.add (NumericDType.real.add (some 0) r0) r1⟩
  let s := s.setReg "local_offset" .int [1, 1] ⟨fun _ => (p.val : Int)⟩
  s.writeMemTyped .bf16 "symm_reduce_buffer" p.val
    (FloatDType.real.cast .bf16 (NumericDType.real.add (NumericDType.real.add (some 0) r0) r1))

private noncomputable def cut1End (r p : Fin 2) (b : BlockState) : BlockState :=
  ((cut1AfterLoop r p b).setReg "__triton_dist_site3_arg0" .ptr [] (Tile.scalar ("grid_barrier_ptr", 0)))
    |>.setReg "__triton_dist_site3_arg1" .bool [] (Tile.scalar Bool.true)

private theorem cut1_s0_step (r p : Fin 2) (b : BlockState) :
    stepStmts [bind0Stmt] (withCoreView r p b) = some (cut1S0 r p b) := by
  rw [stepStmts_cons (step1_scalar _ _ .nat "__triton_dist_site0_result" 0 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)),
      stepStmts.nil]; rfl

private theorem cut1_s2_step (r p : Fin 2) (b : BlockState) :
    stepStmts lb2Code (cut1S0 r p b) = some (cut1S2 r p b) := by
  have hl : lb2Code = [lb2Code[0]!, lb2Code[1]!, lb2Code[2]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .nat "token" 0 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_scalar _ _ .int "offs_n_chunk" 0 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site1_arg0" ("grouped_gemm_out_ptr", 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts.nil]; rfl

private theorem cut1_s2b_step (r p : Fin 2) (b : BlockState) :
    stepStmts [site1BindStmt] (cut1S2 r p b) = some (cut1S2b r p b) := by
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site1_result" ("grouped_gemm_out_ptr", 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)),
      stepStmts.nil]; rfl

private theorem cut1_s4_step (r p : Fin 2) (b : BlockState) :
    stepStmts lb4Code (cut1S2b r p b) = some (cut1S4 r p b) := by
  have hl : lb4Code = [lb4Code[0]!, lb4Code[1]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "input_this_chunk_ptr" ("grouped_gemm_out_ptr", 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site2_arg0" ("symm_reduce_buffer", 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts.nil]; rfl

private theorem cut1_s4b_step (r p : Fin 2) (b : BlockState) :
    stepStmts [site2BindStmt] (cut1S4 r p b) = some (cut1S4b r p b) := by
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site2_result" ("symm_reduce_buffer", 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)),
      stepStmts.nil]; rfl

private noncomputable def cut1PreK (r p : Fin 2) (b : BlockState) : BlockState :=
  let s := (cut1PreLoop r p b).setReg "tile_id" .int [] (Tile.scalar (p.val : Int))
  let s := s.setReg "tid_m" .int [] (Tile.scalar 0)
  let s := s.setReg "tid_n" .int [] (Tile.scalar (p.val : Int))
  let s := s.setReg "offs_m" .int [1] ⟨fun _ => 0⟩
  let s := s.setReg "offs_n" .int [1] ⟨fun _ => (p.val : Int)⟩
  let s := s.setReg "mask_m" .bool [1] ⟨fun _ => Bool.true⟩
  let s := s.setReg "mask_n" .bool [1] ⟨fun _ => Bool.true⟩
  s.setReg "reduced_vals" .real [1, 1] ⟨fun _ => some (0 : ℝ)⟩

private noncomputable def cut1AfterK0 (r p : Fin 2) (b : BlockState) : BlockState :=
  let v0 := b.readMemAs .bf16 "grouped_gemm_out_ptr" p.val
  let r0 := FloatDType.bf16.cast .real v0
  let s := (cut1PreK r p b).setReg "k" .nat [] (Tile.scalar 0)
  let s := s.setReg "expert_offset" .int [1] ⟨fun _ => 0⟩
  let s := s.setReg "expert_vals" .bf16 [1, 1] ⟨fun _ => v0⟩
  s.setReg "reduced_vals" .real [1, 1] ⟨fun _ => NumericDType.real.add (some 0) r0⟩

private noncomputable def cut1AfterK1 (r p : Fin 2) (b : BlockState) : BlockState :=
  let v0 := b.readMemAs .bf16 "grouped_gemm_out_ptr" p.val
  let v1 := b.readMemAs .bf16 "grouped_gemm_out_ptr" (2 + p.val)
  let r0 := FloatDType.bf16.cast .real v0
  let r1 := FloatDType.bf16.cast .real v1
  let s := (cut1AfterK0 r p b).setReg "k" .nat [] (Tile.scalar 1)
  let s := s.setReg "expert_offset" .int [1] ⟨fun _ => 1⟩
  let s := s.setReg "expert_vals" .bf16 [1, 1] ⟨fun _ => v1⟩
  s.setReg "reduced_vals" .real [1, 1] ⟨fun _ => NumericDType.real.add (NumericDType.real.add (some 0) r0) r1⟩

set_option maxHeartbeats 800000 in
private theorem cut1_sLocalLoop_step (r p : Fin 2) (b : BlockState) :
    stepStmt sLocalLoop (cut1PreLoop r p b) = some (cut1AfterLoop r p b) := by
  have h1 : stepStmt sLocalLoop (cut1PreLoop r p b) =
      stepForRangeIntAux "tile_id" (p.val : Int) 2 2 localLoopBody (cut1PreLoop r p b) := by
    have hdef : ∃ a1 a2 a3, sLocalLoop = .forRangeInt "tile_id" a1 a2 a3 localLoopBody ∧
        evalOp a1 (cut1PreLoop r p b) = some (Tile.scalar (p.val : Int)) ∧
        evalOp a2 (cut1PreLoop r p b) = some (Tile.scalar (2 : Int)) ∧
        evalOp a3 (cut1PreLoop r p b) = some (Tile.scalar (2 : Nat)) := by
      fin_cases r <;> fin_cases p <;> exact ⟨_, _, _, by rfl', by rfl', by rfl', by rfl'⟩
    rcases hdef with ⟨a1, a2, a3, hEq, ha, hb, hc⟩
    rw [hEq, stepStmt]; simp only [ha, hb, hc, bind, Option.bind_some]; rfl
  rw [h1]; unfold stepForRangeIntAux
  have hlt : (p.val : Int) < 2 := by omega
  simp only [OfNat.ofNat_ne_zero, ↓reduceIte, hlt]
  have hbody : localLoopBody =
      [localLoopBody[0]!, localLoopBody[1]!, localLoopBody[2]!, localLoopBody[3]!,
       localLoopBody[4]!, localLoopBody[5]!, localLoopBody[6]!, .forLoop "k" 2 kLoopBody,
       localLoopBody[8]!, localLoopBody[9]!] := by rfl'
  have hkbody : kLoopBody = [kLoopBody[0]!, kLoopBody[1]!, kLoopBody[2]!] := by rfl'
  rw [hbody]
  rw [stepStmts_cons (step1_scalar _ _ .int "tid_m" 0 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_scalar _ _ .int "tid_n" (p.val : Int) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_1 _ _ .int "offs_m" 0 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_1 _ _ .int "offs_n" (p.val : Int) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_1 _ _ .bool "mask_m" Bool.true (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_1 _ _ .bool "mask_n" Bool.true (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_11 _ _ .real "reduced_vals" (some 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  have hk : stepStmt (.forLoop "k" 2 kLoopBody) (cut1PreK r p b) = some (cut1AfterK1 r p b) := by
    rw [stepStmt]
    conv_lhs => unfold stepForLoopAux
    simp only [show (0 : Nat) < 2 by omega, ↓reduceIte]
    rw [hkbody]
    rw [stepStmts_cons (step1_1 _ _ .int "expert_offset" 0 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
    rw [stepStmts_cons (step1_11 _ _ .bf16 "expert_vals" (b.readMemAs .bf16 "grouped_gemm_out_ptr" p.val) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
    rw [stepStmts_cons (step1_11 _ _ .real "reduced_vals" (NumericDType.real.add (some 0) (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" p.val))) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
    rw [stepStmts.nil]
    change stepForLoopAux "k" 1 2 kLoopBody (cut1AfterK0 r p b) = _
    conv_lhs => unfold stepForLoopAux
    simp only [show (1 : Nat) < 2 by omega, ↓reduceIte]
    rw [hkbody]
    rw [stepStmts_cons (step1_1 _ _ .int "expert_offset" 1 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
    rw [stepStmts_cons (step1_11 _ _ .bf16 "expert_vals" (b.readMemAs .bf16 "grouped_gemm_out_ptr" (2 + p.val)) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
    rw [stepStmts_cons (step1_11 _ _ .real "reduced_vals" (NumericDType.real.add (NumericDType.real.add (some 0) (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" p.val))) (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" (2 + p.val)))) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
    rw [stepStmts.nil]
    unfold stepForLoopAux; simp [cut1AfterK1, cut1AfterK0]
  change (match stepStmts (.forLoop "k" 2 kLoopBody :: [localLoopBody[8]!, localLoopBody[9]!]) (cut1PreK r p b) with
    | some s' => _ | none => none) = _
  rw [stepStmts_cons hk]
  rw [stepStmts_cons (step1_11 _ _ .int "local_offset" (p.val : Int) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_store11_ptr _ _ .bf16 "symm_reduce_buffer" p.val
      (FloatDType.real.cast .bf16 (NumericDType.real.add (NumericDType.real.add (some 0) (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" p.val))) (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" (2 + p.val)))))
      (by fin_cases r <;> fin_cases p <;> exact ⟨by rfl', by rfl', by rfl'⟩))]
  rw [stepStmts.nil]
  unfold stepForRangeIntAux
  have hge : ¬ ((p.val : Int) + (2 : Nat) < 2) := by omega
  simp only [OfNat.ofNat_ne_zero, ↓reduceIte, hge]
  rfl

private theorem cut1_localStmts_step (r p : Fin 2) (b : BlockState) :
    stepStmts localStmts (cut1S4b r p b) = some (cut1End r p b) := by
  have hl : localStmts = [localStmts[0]!, sLocalLoop, localStmts[2]!, localStmts[3]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "reduced_topk_this_chunk_ptr" ("symm_reduce_buffer", 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  change stepStmts (sLocalLoop :: _) (cut1PreLoop r p b) = _
  rw [stepStmts_cons (cut1_sLocalLoop_step r p b)]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site3_arg0" ("grid_barrier_ptr", 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_scalar _ _ .bool "__triton_dist_site3_arg1" Bool.true (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts.nil]; rfl

private theorem cut1_stepStmts (r p : Fin 2) (b : BlockState) (hc : CoreView r p b) :
    stepStmts cut1Code b = some (cut1End r p b) := by
  conv_lhs => rw [← withCoreView_eq hc, cut1Code]
  have h1 := stepStmts_append (cut1_s0_step r p b) (cut1_s2_step r p b)
  have h2 := stepStmts_append h1 (cut1_s2b_step r p b)
  have h3 := stepStmts_append h2 (cut1_s4_step r p b)
  have h4 := stepStmts_append h3 (cut1_s4b_step r p b)
  exact stepStmts_append h4 (cut1_localStmts_step r p b)

private theorem cut1_prepare_aux (r p : Fin 2) (sIn s0 s2 s2b s4 s4b sMid : BlockState)
    (h0 : stepStmts [bind0Stmt] sIn = some s0)
    (h2 : stepStmts lb2Code s0 = some s2)
    (h2b : stepStmts [site1BindStmt] s2 = some s2b)
    (h4 : stepStmts lb4Code s2b = some s4)
    (h4b : stepStmts [site2BindStmt] s4 = some s4b)
    (h6 : stepStmts localStmts s4b = some
      ((sMid.setReg "__triton_dist_site3_arg0" .ptr [] (Tile.scalar ("grid_barrier_ptr", 0)))
        |>.setReg "__triton_dist_site3_arg1" .bool [] (Tile.scalar Bool.true))) :
    k0.prepare (arArgs r p) sIn =
      some ⟨⟨(sMid.setReg "__triton_dist_site3_arg0" .ptr [] (Tile.scalar ("grid_barrier_ptr", 0)))
               |>.setReg "__triton_dist_site3_arg1" .bool [] (Tile.scalar Bool.true),
             cut1Code⟩,
            some (gBumpGrid r, k1PreWait r)⟩ := by
  fin_cases r <;> fin_cases p
  all_goals
    conv_lhs => step_code h0
    conv_lhs => step_code h2
    conv_lhs => step_code h2b
    conv_lhs => step_code h4
    conv_lhs => step_code h4b
    conv_lhs => step_code h6
    rfl'

private theorem cut1_prepare (r p : Fin 2) (b : BlockState) (hc : CoreView r p b) :
    k0.prepare (arArgs r p) b =
      some ⟨⟨cut1End r p b, cut1Code⟩, some (gBumpGrid r, k1PreWait r)⟩ := by
  conv_lhs => rw [← withCoreView_eq hc]
  exact cut1_prepare_aux r p (withCoreView r p b) (cut1S0 r p b) (cut1S2 r p b)
    (cut1S2b r p b) (cut1S4 r p b) (cut1S4b r p b) (cut1AfterLoop r p b)
    (cut1_s0_step r p b) (cut1_s2_step r p b) (cut1_s2b_step r p b)
    (cut1_s4_step r p b) (cut1_s4b_step r p b) (cut1_localStmts_step r p b)

set_option maxHeartbeats 800000 in
private theorem cut1_foot (r p : Fin 2) (b : BlockState) (hc : CoreView r p b) :
    stmtsFoot cut1Code b =
      ({(("grouped_gemm_out_ptr" : RegionName), p.val), (("grouped_gemm_out_ptr" : RegionName), 2 + p.val)},
       {(("symm_reduce_buffer" : RegionName), p.val)}) := by
  conv_lhs => rw [← withCoreView_eq hc, cut1Code]
  have h1 := stepStmts_append (cut1_s0_step r p b) (cut1_s2_step r p b)
  have h2 := stepStmts_append h1 (cut1_s2b_step r p b)
  have h3 := stepStmts_append h2 (cut1_s4_step r p b)
  have h4 := stepStmts_append h3 (cut1_s4b_step r p b)
  rw [stmtsFoot_append h4]
  have hprePure : ([bind0Stmt] ++ lb2Code ++ [site1BindStmt] ++ lb4Code ++ [site2BindStmt]).all pureStmt = Bool.true := by
    rfl'
  rw [stmtsFoot_of_pure _ hprePure, Foot.seq, Set.empty_union, Set.empty_union]
  have hl : localStmts = [localStmts[0]!, sLocalLoop, localStmts[2]!, localStmts[3]!] := by rfl'
  rw [hl]
  rw [stmtsFoot_cons_empty (step1_scalar _ _ .ptr "reduced_topk_this_chunk_ptr" ("symm_reduce_buffer", 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))
      (foot1_pure _ _ (by rfl'))]
  change stmtsFoot (sLocalLoop :: _) (cut1PreLoop r p b) = _
  rw [stmtsFoot_cons (cut1_sLocalLoop_step r p b)]
  have htailPure : [localStmts[2]!, localStmts[3]!].all pureStmt = Bool.true := by rfl'
  rw [stmtsFoot_of_pure _ htailPure, Foot.seq, Set.union_empty, Set.union_empty]
  have hdef : ∃ a1 a2 a3, sLocalLoop = .forRangeInt "tile_id" a1 a2 a3 localLoopBody ∧
      pureOp a1 = Bool.true ∧ pureOp a2 = Bool.true ∧ pureOp a3 = Bool.true ∧
      evalOp a1 (cut1PreLoop r p b) = some (Tile.scalar (p.val : Int)) ∧
      evalOp a2 (cut1PreLoop r p b) = some (Tile.scalar (2 : Int)) ∧
      evalOp a3 (cut1PreLoop r p b) = some (Tile.scalar (2 : Nat)) := by
    fin_cases r <;> fin_cases p <;> exact ⟨_, _, _, by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩
  rcases hdef with ⟨a1, a2, a3, hEq, hp1, hp2, hp3, ha, hb, hc'⟩
  rw [hEq, stmtFoot, opReads_of_pureOp a1 hp1, opReads_of_pureOp a2 hp2, opReads_of_pureOp a3 hp3,
      ha, hb, hc']
  simp only [Set.empty_union, Foot.seq, Tile.scalar]
  unfold rangeIntFoot
  have hlt : (p.val : Int) < 2 := by omega
  simp only [OfNat.ofNat_ne_zero, ↓reduceIte, hlt]
  have hbody : localLoopBody =
      [localLoopBody[0]!, localLoopBody[1]!, localLoopBody[2]!, localLoopBody[3]!,
       localLoopBody[4]!, localLoopBody[5]!, localLoopBody[6]!, .forLoop "k" 2 kLoopBody,
       localLoopBody[8]!, localLoopBody[9]!] := by rfl'
  have hkbody : kLoopBody = [kLoopBody[0]!, kLoopBody[1]!, kLoopBody[2]!] := by rfl'
  have hbodyStep : stepStmts localLoopBody ((cut1PreLoop r p b).setReg "tile_id" .int [] (Tile.scalar (p.val : Int))) =
      some (cut1AfterLoop r p b) := by
    have hloop := cut1_sLocalLoop_step r p b
    rw [hEq, stepStmt] at hloop
    simp only [ha, hb, hc', bind, Option.bind_some, Tile.scalar] at hloop
    unfold stepForRangeIntAux at hloop
    simp only [OfNat.ofNat_ne_zero, ↓reduceIte, hlt] at hloop
    cases hs : stepStmts localLoopBody ((cut1PreLoop r p b).setReg "tile_id" .int [] (Tile.scalar (p.val : Int))) with
    | none => simp [hs] at hloop
    | some s' =>
      simp only [hs] at hloop
      unfold stepForRangeIntAux at hloop
      have hge : ¬ ((p.val : Int) + (2 : Nat) < 2) := by omega
      simp only [OfNat.ofNat_ne_zero, ↓reduceIte, hge] at hloop
      exact hloop
  rw [hbodyStep]
  dsimp only
  have hrestEmpty : rangeIntFoot "tile_id" ((p.val : Int) + (2 : Nat)) 2 2 localLoopBody (cut1AfterLoop r p b) = (∅, ∅) := by
    unfold rangeIntFoot
    have hge : ¬ ((p.val : Int) + (2 : Nat) < 2) := by omega
    simp only [OfNat.ofNat_ne_zero, ↓reduceIte, hge]
  rw [hrestEmpty]
  rw [hbody]
  rw [stmtsFoot_cons_empty (step1_scalar _ _ .int "tid_m" 0 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)) (foot1_pure _ _ (by rfl'))]
  rw [stmtsFoot_cons_empty (step1_scalar _ _ .int "tid_n" (p.val : Int) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)) (foot1_pure _ _ (by rfl'))]
  rw [stmtsFoot_cons_empty (step1_1 _ _ .int "offs_m" 0 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)) (foot1_pure _ _ (by rfl'))]
  rw [stmtsFoot_cons_empty (step1_1 _ _ .int "offs_n" (p.val : Int) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)) (foot1_pure _ _ (by rfl'))]
  rw [stmtsFoot_cons_empty (step1_1 _ _ .bool "mask_m" Bool.true (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)) (foot1_pure _ _ (by rfl'))]
  rw [stmtsFoot_cons_empty (step1_1 _ _ .bool "mask_n" Bool.true (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)) (foot1_pure _ _ (by rfl'))]
  rw [stmtsFoot_cons_empty (step1_11 _ _ .real "reduced_vals" (some 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)) (foot1_pure _ _ (by rfl'))]
  have hk0s : stepStmts kLoopBody ((cut1PreK r p b).setReg "k" .nat [] (Tile.scalar 0)) = some (cut1AfterK0 r p b) := by
    rw [hkbody]
    rw [stepStmts_cons (step1_1 _ _ .int "expert_offset" 0 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
    rw [stepStmts_cons (step1_11 _ _ .bf16 "expert_vals" (b.readMemAs .bf16 "grouped_gemm_out_ptr" p.val) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
    rw [stepStmts_cons (step1_11 _ _ .real "reduced_vals" (NumericDType.real.add (some 0) (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" p.val))) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
    rw [stepStmts.nil]; rfl
  have hk1s : stepStmts kLoopBody ((cut1AfterK0 r p b).setReg "k" .nat [] (Tile.scalar 1)) = some (cut1AfterK1 r p b) := by
    rw [hkbody]
    rw [stepStmts_cons (step1_1 _ _ .int "expert_offset" 1 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
    rw [stepStmts_cons (step1_11 _ _ .bf16 "expert_vals" (b.readMemAs .bf16 "grouped_gemm_out_ptr" (2 + p.val)) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
    rw [stepStmts_cons (step1_11 _ _ .real "reduced_vals" (NumericDType.real.add (NumericDType.real.add (some 0) (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" p.val))) (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" (2 + p.val)))) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
    rw [stepStmts.nil]; rfl
  have hkStep : stepStmt (.forLoop "k" 2 kLoopBody) (cut1PreK r p b) = some (cut1AfterK1 r p b) := by
    rw [stepStmt]
    conv_lhs => unfold stepForLoopAux
    simp only [show (0 : Nat) < 2 by omega, ↓reduceIte, hk0s]
    conv_lhs => unfold stepForLoopAux
    simp only [show (1 : Nat) < 2 by omega, ↓reduceIte, hk1s]
    unfold stepForLoopAux; simp
  have hkFoot : stmtFoot (.forLoop "k" 2 kLoopBody) (cut1PreK r p b) =
      ({(("grouped_gemm_out_ptr" : RegionName), p.val), (("grouped_gemm_out_ptr" : RegionName), 2 + p.val)}, ∅) := by
    rw [stmtFoot]
    conv_lhs => unfold loopFoot
    simp only [show (0 : Nat) < 2 by omega, ↓reduceIte, hk0s]
    have hkLoadDef : ∃ (ptr : Op .ptr [1, 1]) (m : Op .bool [1, 1]) (pad : PaddingOption),
        kLoopBody[1]! = .assign .bf16 [1, 1] "expert_vals" (.load .bf16 (.ptr ptr) (.mask m) pad) ∧
        pureOp ptr = Bool.true ∧ pureOp m = Bool.true ∧
        (evalOp ptr (((cut1PreK r p b).setReg "k" .nat [] (Tile.scalar 0)).setReg "expert_offset" .int [1] ⟨fun _ => 0⟩)).map
          (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (("grouped_gemm_out_ptr" : RegionName), p.val) ∧
        (evalOp m (((cut1PreK r p b).setReg "k" .nat [] (Tile.scalar 0)).setReg "expert_offset" .int [1] ⟨fun _ => 0⟩)).map
          (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true ∧
        (evalOp ptr (((cut1AfterK0 r p b).setReg "k" .nat [] (Tile.scalar 1)).setReg "expert_offset" .int [1] ⟨fun _ => 1⟩)).map
          (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (("grouped_gemm_out_ptr" : RegionName), 2 + p.val) ∧
        (evalOp m (((cut1AfterK0 r p b).setReg "k" .nat [] (Tile.scalar 1)).setReg "expert_offset" .int [1] ⟨fun _ => 1⟩)).map
          (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true := by
      fin_cases r <;> fin_cases p <;> exact ⟨_, _, _, by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩
    rcases hkLoadDef with ⟨kPtr, kM, kPad, hkEq, hkpP, hkmP, hkp0, hkm0, hkp1, hkm1⟩
    have hk0f : stmtsFoot kLoopBody ((cut1PreK r p b).setReg "k" .nat [] (Tile.scalar 0)) =
        ({(("grouped_gemm_out_ptr" : RegionName), p.val)}, ∅) := by
      rw [hkbody]
      rw [stmtsFoot_cons_empty (step1_1 _ _ .int "expert_offset" 0 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)) (foot1_pure _ _ (by rfl'))]
      rw [stmtsFoot_cons (step1_11 _ _ .bf16 "expert_vals" (b.readMemAs .bf16 "grouped_gemm_out_ptr" p.val) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
      rw [foot1_load11_mask hkEq hkpP hkmP hkp0 hkm0]
      rw [stmtsFoot_cons_empty (step1_11 _ _ .real "reduced_vals" (NumericDType.real.add (some 0) (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" p.val))) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)) (foot1_pure _ _ (by rfl'))]
      simp [stmtsFoot, Foot.seq]
    rw [hk0f]
    conv_lhs => arg 2; unfold loopFoot
    simp only [show (1 : Nat) < 2 by omega, ↓reduceIte, hk1s]
    have hk1f : stmtsFoot kLoopBody ((cut1AfterK0 r p b).setReg "k" .nat [] (Tile.scalar 1)) =
        ({(("grouped_gemm_out_ptr" : RegionName), 2 + p.val)}, ∅) := by
      rw [hkbody]
      rw [stmtsFoot_cons_empty (step1_1 _ _ .int "expert_offset" 1 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)) (foot1_pure _ _ (by rfl'))]
      rw [stmtsFoot_cons (step1_11 _ _ .bf16 "expert_vals" (b.readMemAs .bf16 "grouped_gemm_out_ptr" (2 + p.val)) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
      rw [foot1_load11_mask hkEq hkpP hkmP hkp1 hkm1]
      rw [stmtsFoot_cons_empty (step1_11 _ _ .real "reduced_vals" (NumericDType.real.add (NumericDType.real.add (some 0) (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" p.val))) (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" (2 + p.val)))) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)) (foot1_pure _ _ (by rfl'))]
      simp [stmtsFoot, Foot.seq]
    rw [hk1f]
    have hk2 : loopFoot "k" 2 2 kLoopBody (cut1AfterK1 r p b) = (∅, ∅) := by unfold loopFoot; simp
    rw [hk2]
    refine Prod.ext (Set.ext fun x => by simp [Foot.seq]; tauto) (Set.ext fun x => by simp [Foot.seq])
  change Foot.seq (stmtsFoot (.forLoop "k" 2 kLoopBody :: [localLoopBody[8]!, localLoopBody[9]!]) (cut1PreK r p b)) (∅, ∅) = _
  rw [stmtsFoot_cons hkStep, hkFoot]
  rw [stmtsFoot_cons_empty (step1_11 _ _ .int "local_offset" (p.val : Int) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)) (foot1_pure _ _ (by rfl'))]
  rw [stmtsFoot_cons (step1_store11_ptr _ _ .bf16 "symm_reduce_buffer" p.val
      (FloatDType.real.cast .bf16 (NumericDType.real.add (NumericDType.real.add (some 0) (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" p.val))) (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" (2 + p.val)))))
      (by fin_cases r <;> fin_cases p <;> exact ⟨by rfl', by rfl', by rfl'⟩))]
  rw [foot1_store11_ptr _ _ "symm_reduce_buffer" p.val (by fin_cases r <;> fin_cases p <;> exact ⟨by rfl', by rfl', by rfl', by rfl', by rfl'⟩)]
  rw [stmtsFoot]
  refine Prod.ext (Set.ext fun x => by simp [Foot.seq]) (Set.ext fun x => by simp [Foot.seq])

private theorem cut1End_mem (r p : Fin 2) (b : BlockState) :
    (cut1End r p b).mem = fun (reg : RegionName) off =>
      if reg = ("symm_reduce_buffer" : RegionName) ∧ off = p.val then .of .bf16 (localVal p b) else b.mem reg off := by
  funext reg off
  simp [cut1End, cut1AfterLoop, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0,
    withCoreView, withInitView, localVal, BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.setReg]

private theorem coreView_withCoreView (r p : Fin 2) (b : BlockState) :
    CoreView r p (withCoreView r p b) := by
  unfold CoreView InitView withCoreView withInitView
  refine ⟨⟨rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals
    (repeat (first | exact hasReg_setReg_same .. | apply hasReg_setReg_ne _ (by decide)))

private theorem setReg_regs_of_core {s : BlockState} {nm nm' : RegName} {dt dt' : TileDType}
    {sh sh' : TileShape} (v : Tile dt sh) (hnm' : coreNames.contains nm' = Bool.true)
    (hnm : coreNames.contains nm = Bool.false) :
    (s.setReg nm dt sh v).regs dt' sh' nm' = s.regs dt' sh' nm' :=
  setReg_ne s v (fun heq => by subst heq; rw [hnm] at hnm'; cases hnm')

private theorem cut1PreLoop_regs_of_core (r p : Fin 2) (b : BlockState)
    (dt : TileDType) (sh : TileShape) (nm : RegName)
    (hnm : coreNames.contains nm = Bool.true) :
    (cut1PreLoop r p b).regs dt sh nm = (withCoreView r p b).regs dt sh nm := by
  unfold cut1PreLoop cut1S4b cut1S4 cut1S2b cut1S2 cut1S0
  generalize withCoreView r p b = base
  repeat (rw [setReg_regs_of_core _ hnm (by decide)])

private theorem cut1End_regs_of_core (r p : Fin 2) (b : BlockState)
    (dt : TileDType) (sh : TileShape) (nm : RegName)
    (hnm : coreNames.contains nm = Bool.true) :
    (cut1End r p b).regs dt sh nm = (cut1PreLoop r p b).regs dt sh nm := by
  unfold cut1End cut1AfterLoop
  simp only [BlockState.writeMemTyped, BlockState.writeMemAs]
  generalize cut1PreLoop r p b = base
  repeat (rw [setReg_regs_of_core _ hnm (by decide)])

private theorem cut1End_pids (r p : Fin 2) (b : BlockState) :
    (cut1End r p b).pids = (withCoreView r p b).pids := by
  simp [cut1End, cut1AfterLoop, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0,
    BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.setReg]

private theorem cut1End_numPids (r p : Fin 2) (b : BlockState) :
    (cut1End r p b).numPids = (withCoreView r p b).numPids := by
  simp [cut1End, cut1AfterLoop, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0,
    BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.setReg]

private theorem cut1End_coreView (r p : Fin 2) (b : BlockState) :
    CoreView r p (cut1End r p b) := by
  have hreg : ∀ dt sh nm, coreNames.contains nm = Bool.true →
      (cut1End r p b).regs dt sh nm = (withCoreView r p b).regs dt sh nm :=
    fun dt sh nm hnm => (cut1End_regs_of_core r p b dt sh nm hnm).trans (cut1PreLoop_regs_of_core r p b dt sh nm hnm)
  rcases coreView_withCoreView r p b with ⟨⟨hp0, hn0, r1, r2, r3, r4, r5, r6, r7⟩, r8, r9, r10, r11, r12, r13⟩
  refine ⟨⟨(cut1End_pids r p b).trans hp0, (cut1End_numPids r p b).trans hn0,
    hasReg_of_regs_eq (fun dt' sh' => hreg dt' sh' _ (by decide)) r1,
    hasReg_of_regs_eq (fun dt' sh' => hreg dt' sh' _ (by decide)) r2,
    hasReg_of_regs_eq (fun dt' sh' => hreg dt' sh' _ (by decide)) r3,
    hasReg_of_regs_eq (fun dt' sh' => hreg dt' sh' _ (by decide)) r4,
    hasReg_of_regs_eq (fun dt' sh' => hreg dt' sh' _ (by decide)) r5,
    hasReg_of_regs_eq (fun dt' sh' => hreg dt' sh' _ (by decide)) r6,
    hasReg_of_regs_eq (fun dt' sh' => hreg dt' sh' _ (by decide)) r7⟩,
    hasReg_of_regs_eq (fun dt' sh' => hreg dt' sh' _ (by decide)) r8,
    hasReg_of_regs_eq (fun dt' sh' => hreg dt' sh' _ (by decide)) r9,
    hasReg_of_regs_eq (fun dt' sh' => hreg dt' sh' _ (by decide)) r10,
    hasReg_of_regs_eq (fun dt' sh' => hreg dt' sh' _ (by decide)) r11,
    hasReg_of_regs_eq (fun dt' sh' => hreg dt' sh' _ (by decide)) r12,
    hasReg_of_regs_eq (fun dt' sh' => hreg dt' sh' _ (by decide)) r13⟩

/-! #### Cut 8 (`k7Allreduce`): cross-rank allreduce over `num_ranks = 2` -/

private def lb12Code : List Stmt := match (loopBody[12]? : Option Node) with | some (.code ss) => ss | _ => []
private def arRNodes : List Node := match (arLoopNodes[1]? : Option Node) with | some (.loop _ _ b) => b | _ => []
private def arRPre : List Stmt := match (arRNodes[0]? : Option Node) with | some (.code ss) => ss | _ => []

private def symmReduceName (r peer : Fin 2) : RegionName :=
  ViewName.ofSpace (cta r 0) (.global peer.val) "symm_reduce_buffer"

private theorem symmReduceName_eq_name (r p peer : Fin 2) :
    symmReduceName r peer = ViewName.name (cta r p) (reduceCell peer.val p.val) (ViewName.visible_global ..) := by
  fin_cases r <;> fin_cases p <;> fin_cases peer <;> rfl

private theorem viewAddr_symmReduce (r p peer : Fin 2) :
    ViewName.address (cta r p) (symmReduceName r peer) p.val = reduceCell peer.val p.val := by
  rw [symmReduceName_eq_name r p peer]
  exact ViewName.address_name (cta r p) (reduceCell peer.val p.val) (ViewName.visible_global ..)

private theorem viewAddr_out (r p : Fin 2) :
    ViewName.address (cta r p) "symm_output_buffer" p.val = outCell r.val p.val := by
  fin_cases r <;> fin_cases p <;> rfl

private theorem viewAddr_gemm (r p : Fin 2) (off : Nat) :
    ViewName.address (cta r p) "grouped_gemm_out_ptr" off = ⟨.global r.val, "grouped_gemm_out_ptr", off⟩ := by
  fin_cases r <;> fin_cases p <;> rfl

private theorem viewAddr_reduce_local (r p : Fin 2) :
    ViewName.address (cta r p) "symm_reduce_buffer" p.val = reduceCell r.val p.val := by
  fin_cases r <;> fin_cases p <;> rfl

private def symmAtStmt (r peer : Fin 2) : Stmt :=
  .assign .ptr [] "__triton_dist_site8_result"
    (.ptrAdd .nil (.ptrBase (symmReduceName r peer)) (.constNat 0))

/-- Exact ordinary statement list executed by Cut 8 (`k7Allreduce`) on CTA `(r, p)`. -/
private def cut8Code (r p : Fin 2) : List Stmt :=
  lb12Code ++ [.assign .int [] "tile_id" (.constInt (p.val : Int))] ++ arCode0 ++
  [.assign .int [] "r" (.constInt 0)] ++ arRPre ++ [symmAtStmt r 0] ++ arInnerCode ++
  [.assign .int [] "r" (.constInt 1)] ++ arRPre ++ [symmAtStmt r 1] ++ arInnerCode ++ arStoreCode

private def cut8S1 (r p : Fin 2) (b : BlockState) : BlockState :=
  let s := (withCoreView r p b).setReg "__triton_dist_control_6_0_20_start" .int [] (Tile.scalar (p.val : Int))
  let s := s.setReg "__triton_dist_control_6_0_20_stop" .int [] (Tile.scalar 2)
  s.setReg "__triton_dist_control_6_0_20_step" .nat [] (Tile.scalar 2)

private def cut8S2 (r p : Fin 2) (b : BlockState) : BlockState :=
  (cut8S1 r p b).setReg "tile_id" .int [] (Tile.scalar (p.val : Int))

private noncomputable def cut8S3 (r p : Fin 2) (b : BlockState) : BlockState :=
  let s := (cut8S2 r p b).setReg "tid_m" .int [] (Tile.scalar 0)
  let s := s.setReg "tid_n" .int [] (Tile.scalar (p.val : Int))
  let s := s.setReg "offs_m" .int [1] ⟨fun _ => 0⟩
  let s := s.setReg "offs_n" .int [1] ⟨fun _ => (p.val : Int)⟩
  let s := s.setReg "mask_m" .bool [1] ⟨fun _ => Bool.true⟩
  let s := s.setReg "mask_n" .bool [1] ⟨fun _ => Bool.true⟩
  let s := s.setReg "mask" .bool [1, 1] ⟨fun _ => Bool.true⟩
  let s := s.setReg "offset" .int [1, 1] ⟨fun _ => (p.val : Int)⟩
  let s := s.setReg "final_vals" .bf16 [1, 1] ⟨fun _ => FloatDType.bf16.ofReal 0⟩
  let s := s.setReg "__triton_dist_control_6_0_20_0_9_start" .int [] (Tile.scalar 0)
  let s := s.setReg "__triton_dist_control_6_0_20_0_9_stop" .int [] (Tile.scalar 2)
  s.setReg "__triton_dist_control_6_0_20_0_9_step" .nat [] (Tile.scalar 1)

private noncomputable def cut8R0_0 (r p : Fin 2) (b : BlockState) : BlockState :=
  (cut8S3 r p b).setReg "r" .int [] (Tile.scalar 0)

private noncomputable def cut8R0_1 (r p : Fin 2) (b : BlockState) : BlockState :=
  ((cut8R0_0 r p b).setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0)))
    |>.setReg "__triton_dist_site8_arg1" .int [] (Tile.scalar 0)

private noncomputable def cut8R0_2 (r p : Fin 2) (b : BlockState) : BlockState :=
  (cut8R0_1 r p b).setReg "__triton_dist_site8_result" .ptr [] (Tile.scalar (symmReduceName r 0, 0))

private noncomputable def cut8R0_3 (r p : Fin 2) (b : BlockState) : BlockState :=
  let u0 := b.readMemAs .bf16 (symmReduceName r 0) p.val
  let s := (cut8R0_2 r p b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 0, 0))
  let s := s.setReg "peer_vals" .bf16 [1, 1] ⟨fun _ => u0⟩
  s.setReg "final_vals" .bf16 [1, 1] ⟨fun _ => NumericDType.bf16.add (FloatDType.bf16.ofReal 0) u0⟩

private noncomputable def cut8R1_0 (r p : Fin 2) (b : BlockState) : BlockState :=
  (cut8R0_3 r p b).setReg "r" .int [] (Tile.scalar 1)

private noncomputable def cut8R1_1 (r p : Fin 2) (b : BlockState) : BlockState :=
  ((cut8R1_0 r p b).setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0)))
    |>.setReg "__triton_dist_site8_arg1" .int [] (Tile.scalar 1)

private noncomputable def cut8R1_2 (r p : Fin 2) (b : BlockState) : BlockState :=
  (cut8R1_1 r p b).setReg "__triton_dist_site8_result" .ptr [] (Tile.scalar (symmReduceName r 1, 0))

private def allreduceRaw (r p : Fin 2) (b : BlockState) : TileCarrier .bf16 :=
  let u0 := b.readMemAs .bf16 (symmReduceName r 0) p.val
  let u1 := b.readMemAs .bf16 (symmReduceName r 1) p.val
  NumericDType.bf16.add (NumericDType.bf16.add (FloatDType.bf16.ofReal 0) u0) u1

private def allreduceVal (r p : Fin 2) (b : BlockState) : TileCarrier .bf16 :=
  FloatDType.bf16.ofReal (FloatDType.bf16.storeValue (allreduceRaw r p b))

private theorem allreduceVal_of_reals {r p : Fin 2} {b : BlockState} {u0 u1 : ℝ}
    (h0 : b.mem (symmReduceName r 0) p.val = .of .bf16 (some u0))
    (h1 : b.mem (symmReduceName r 1) p.val = .of .bf16 (some u1)) :
    allreduceVal r p b = some (u0 + u1) := by
  unfold allreduceVal allreduceRaw BlockState.readMemAs
  rw [h0, h1]
  simp [MemCell.of, MemCell.readAs, FloatDType.ofReal, FloatDType.storeValue, NumericDType.add]

private noncomputable def cut8R1_3 (r p : Fin 2) (b : BlockState) : BlockState :=
  let u1 := b.readMemAs .bf16 (symmReduceName r 1) p.val
  let s := (cut8R1_2 r p b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 1, 0))
  let s := s.setReg "peer_vals" .bf16 [1, 1] ⟨fun _ => u1⟩
  s.setReg "final_vals" .bf16 [1, 1] ⟨fun _ => allreduceRaw r p b⟩

private noncomputable def cut8End (r p : Fin 2) (b : BlockState) : BlockState :=
  (cut8R1_3 r p b).writeMemTyped .bf16 "symm_output_buffer" p.val (allreduceRaw r p b)

private theorem cut8_s1_step (r p : Fin 2) (b : BlockState) :
    stepStmts lb12Code (withCoreView r p b) = some (cut8S1 r p b) := by
  have hl : lb12Code = [lb12Code[0]!, lb12Code[1]!, lb12Code[2]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_control_6_0_20_start" (p.val : Int) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_control_6_0_20_stop" 2 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_scalar _ _ .nat "__triton_dist_control_6_0_20_step" 2 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts.nil]; rfl

private theorem cut8_s2_step (r p : Fin 2) (b : BlockState) :
    stepStmts [.assign .int [] "tile_id" (.constInt (p.val : Int))] (cut8S1 r p b) = some (cut8S2 r p b) := by
  rw [stepStmts_cons (step1_scalar _ _ .int "tile_id" (p.val : Int) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)),
      stepStmts.nil]; rfl

private theorem cut8_s3_step (r p : Fin 2) (b : BlockState) :
    stepStmts arCode0 (cut8S2 r p b) = some (cut8S3 r p b) := by
  have hl : arCode0 =
      [arCode0[0]!, arCode0[1]!, arCode0[2]!, arCode0[3]!, arCode0[4]!, arCode0[5]!,
       arCode0[6]!, arCode0[7]!, arCode0[8]!, arCode0[9]!, arCode0[10]!, arCode0[11]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .int "tid_m" 0 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_scalar _ _ .int "tid_n" (p.val : Int) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_1 _ _ .int "offs_m" 0 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_1 _ _ .int "offs_n" (p.val : Int) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_1 _ _ .bool "mask_m" Bool.true (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_1 _ _ .bool "mask_n" Bool.true (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_11 _ _ .bool "mask" Bool.true (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_11 _ _ .int "offset" (p.val : Int) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_11 _ _ .bf16 "final_vals" (FloatDType.bf16.ofReal 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_control_6_0_20_0_9_start" 0 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_control_6_0_20_0_9_stop" 2 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_scalar _ _ .nat "__triton_dist_control_6_0_20_0_9_step" 1 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts.nil]; rfl

private theorem cut8_r0_0_step (r p : Fin 2) (b : BlockState) :
    stepStmts [.assign .int [] "r" (.constInt 0)] (cut8S3 r p b) = some (cut8R0_0 r p b) := by
  rw [stepStmts_cons (step1_scalar _ _ .int "r" 0 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)),
      stepStmts.nil]; rfl

private theorem cut8_r0_1_step (r p : Fin 2) (b : BlockState) :
    stepStmts arRPre (cut8R0_0 r p b) = some (cut8R0_1 r p b) := by
  have hl : arRPre = [arRPre[0]!, arRPre[1]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site8_arg0" ("symm_reduce_buffer", 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_site8_arg1" 0 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts.nil]; rfl

private theorem cut8_r0_2_step (r p : Fin 2) (b : BlockState) :
    stepStmts [symmAtStmt r 0] (cut8R0_1 r p b) = some (cut8R0_2 r p b) := by
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site8_result" (symmReduceName r 0, 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)),
      stepStmts.nil]; rfl

private theorem cut8_r0_3_step (r p : Fin 2) (b : BlockState) :
    stepStmts arInnerCode (cut8R0_2 r p b) = some (cut8R0_3 r p b) := by
  have hl : arInnerCode = [arInnerCode[0]!, arInnerCode[1]!, arInnerCode[2]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "peer_ptr" (symmReduceName r 0, 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_11 _ _ .bf16 "peer_vals" (b.readMemAs .bf16 (symmReduceName r 0) p.val) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_11 _ _ .bf16 "final_vals" (NumericDType.bf16.add (FloatDType.bf16.ofReal 0) (b.readMemAs .bf16 (symmReduceName r 0) p.val)) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts.nil]; rfl

private theorem cut8_r1_0_step (r p : Fin 2) (b : BlockState) :
    stepStmts [.assign .int [] "r" (.constInt 1)] (cut8R0_3 r p b) = some (cut8R1_0 r p b) := by
  rw [stepStmts_cons (step1_scalar _ _ .int "r" 1 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)),
      stepStmts.nil]; rfl

private theorem cut8_r1_1_step (r p : Fin 2) (b : BlockState) :
    stepStmts arRPre (cut8R1_0 r p b) = some (cut8R1_1 r p b) := by
  have hl : arRPre = [arRPre[0]!, arRPre[1]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site8_arg0" ("symm_reduce_buffer", 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_site8_arg1" 1 (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts.nil]; rfl

private theorem cut8_r1_2_step (r p : Fin 2) (b : BlockState) :
    stepStmts [symmAtStmt r 1] (cut8R1_1 r p b) = some (cut8R1_2 r p b) := by
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site8_result" (symmReduceName r 1, 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)),
      stepStmts.nil]; rfl

private theorem cut8_r1_3_step (r p : Fin 2) (b : BlockState) :
    stepStmts arInnerCode (cut8R1_2 r p b) = some (cut8R1_3 r p b) := by
  have hl : arInnerCode = [arInnerCode[0]!, arInnerCode[1]!, arInnerCode[2]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "peer_ptr" (symmReduceName r 1, 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_11 _ _ .bf16 "peer_vals" (b.readMemAs .bf16 (symmReduceName r 1) p.val) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts_cons (step1_11 _ _ .bf16 "final_vals" (allreduceRaw r p b) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
  rw [stepStmts.nil]; rfl

private theorem cut8_store_step (r p : Fin 2) (b : BlockState) :
    stepStmts arStoreCode (cut8R1_3 r p b) = some (cut8End r p b) := by
  have hl : arStoreCode = [arStoreCode[0]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_store11_region _ _ .bf16 "symm_output_buffer" p.val (allreduceRaw r p b) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl', by rfl', by rfl'⟩))]
  rw [stepStmts.nil]; rfl

private theorem cut8_stepStmts (r p : Fin 2) (b : BlockState) (hc : CoreView r p b) :
    stepStmts (cut8Code r p) b = some (cut8End r p b) := by
  conv_lhs => rw [← withCoreView_eq hc, cut8Code]
  have h1 := stepStmts_append (cut8_s1_step r p b) (cut8_s2_step r p b)
  have h2 := stepStmts_append h1 (cut8_s3_step r p b)
  have h3 := stepStmts_append h2 (cut8_r0_0_step r p b)
  have h4 := stepStmts_append h3 (cut8_r0_1_step r p b)
  have h5 := stepStmts_append h4 (cut8_r0_2_step r p b)
  have h6 := stepStmts_append h5 (cut8_r0_3_step r p b)
  have h7 := stepStmts_append h6 (cut8_r1_0_step r p b)
  have h8 := stepStmts_append h7 (cut8_r1_1_step r p b)
  have h9 := stepStmts_append h8 (cut8_r1_2_step r p b)
  have h10 := stepStmts_append h9 (cut8_r1_3_step r p b)
  exact stepStmts_append h10 (cut8_store_step r p b)

set_option maxHeartbeats 800000 in
private theorem cut8_prepare_aux (r p : Fin 2)
    (sIn s1Base s2 s3Base sR0_0 sR0_1Base sR0_2 sR0_3 sR1_0 sR1_1Base sR1_2 sR1_3 sEnd : BlockState)
    (h12 : stepStmts lb12Code sIn = some
      (((s1Base.setReg "__triton_dist_control_6_0_20_start" .int [] (Tile.scalar (p.val : Int)))
        |>.setReg "__triton_dist_control_6_0_20_stop" .int [] (Tile.scalar 2))
        |>.setReg "__triton_dist_control_6_0_20_step" .nat [] (Tile.scalar 2)))
    (ht : stepStmts [.assign .int [] "tile_id" (.constInt (p.val : Int))]
      (((s1Base.setReg "__triton_dist_control_6_0_20_start" .int [] (Tile.scalar (p.val : Int)))
        |>.setReg "__triton_dist_control_6_0_20_stop" .int [] (Tile.scalar 2))
        |>.setReg "__triton_dist_control_6_0_20_step" .nat [] (Tile.scalar 2)) = some s2)
    (hc0 : stepStmts arCode0 s2 = some
      (((s3Base.setReg "__triton_dist_control_6_0_20_0_9_start" .int [] (Tile.scalar 0))
        |>.setReg "__triton_dist_control_6_0_20_0_9_stop" .int [] (Tile.scalar 2))
        |>.setReg "__triton_dist_control_6_0_20_0_9_step" .nat [] (Tile.scalar 1)))
    (hr0 : stepStmts [.assign .int [] "r" (.constInt 0)]
      (((s3Base.setReg "__triton_dist_control_6_0_20_0_9_start" .int [] (Tile.scalar 0))
        |>.setReg "__triton_dist_control_6_0_20_0_9_stop" .int [] (Tile.scalar 2))
        |>.setReg "__triton_dist_control_6_0_20_0_9_step" .nat [] (Tile.scalar 1)) = some sR0_0)
    (hr0pre : stepStmts arRPre sR0_0 = some
      ((sR0_1Base.setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0)))
        |>.setReg "__triton_dist_site8_arg1" .int [] (Tile.scalar 0)))
    (hr0sym : stepStmts [symmAtStmt r 0]
      ((sR0_1Base.setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0)))
        |>.setReg "__triton_dist_site8_arg1" .int [] (Tile.scalar 0)) = some sR0_2)
    (hr0post : stepStmts arInnerCode sR0_2 = some sR0_3)
    (hr1 : stepStmts [.assign .int [] "r" (.constInt 1)] sR0_3 = some sR1_0)
    (hr1pre : stepStmts arRPre sR1_0 = some
      ((sR1_1Base.setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0)))
        |>.setReg "__triton_dist_site8_arg1" .int [] (Tile.scalar 1)))
    (hr1sym : stepStmts [symmAtStmt r 1]
      ((sR1_1Base.setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0)))
        |>.setReg "__triton_dist_site8_arg1" .int [] (Tile.scalar 1)) = some sR1_2)
    (hr1post : stepStmts arInnerCode sR1_2 = some sR1_3)
    (hst : stepStmts arStoreCode sR1_3 = some sEnd) :
    k7Allreduce.prepare (arArgs r p) sIn = some ⟨⟨sEnd, cut8Code r p⟩, none⟩ := by
  fin_cases r <;> fin_cases p
  all_goals
    conv_lhs => step_code h12
    conv_lhs => step_code ht
    conv_lhs => step_code hc0
    conv_lhs => step_code hr0
    conv_lhs => step_code hr0pre
    conv_lhs => step_code hr0sym
    conv_lhs => step_code hr0post
    conv_lhs => step_code hr1
    conv_lhs => step_code hr1pre
    conv_lhs => step_code hr1sym
    conv_lhs => step_code hr1post
    conv_lhs => step_code hst
    rfl'

private theorem cut8_prepare (r p : Fin 2) (b : BlockState) (hc : CoreView r p b) :
    k7Allreduce.prepare (arArgs r p) b =
      some ⟨⟨cut8End r p b, cut8Code r p⟩, none⟩ := by
  conv_lhs => rw [← withCoreView_eq hc]
  let s3Pre : BlockState :=
    let s := (cut8S2 r p b).setReg "tid_m" .int [] (Tile.scalar 0)
    let s := s.setReg "tid_n" .int [] (Tile.scalar (p.val : Int))
    let s := s.setReg "offs_m" .int [1] ⟨fun _ => 0⟩
    let s := s.setReg "offs_n" .int [1] ⟨fun _ => (p.val : Int)⟩
    let s := s.setReg "mask_m" .bool [1] ⟨fun _ => Bool.true⟩
    let s := s.setReg "mask_n" .bool [1] ⟨fun _ => Bool.true⟩
    let s := s.setReg "mask" .bool [1, 1] ⟨fun _ => Bool.true⟩
    let s := s.setReg "offset" .int [1, 1] ⟨fun _ => (p.val : Int)⟩
    s.setReg "final_vals" .bf16 [1, 1] ⟨fun _ => FloatDType.bf16.ofReal 0⟩
  exact cut8_prepare_aux r p (withCoreView r p b) (withCoreView r p b) (cut8S2 r p b) s3Pre
    (cut8R0_0 r p b) (cut8R0_0 r p b) (cut8R0_2 r p b) (cut8R0_3 r p b)
    (cut8R1_0 r p b) (cut8R1_0 r p b) (cut8R1_2 r p b) (cut8R1_3 r p b) (cut8End r p b)
    (cut8_s1_step r p b) (cut8_s2_step r p b) (cut8_s3_step r p b)
    (cut8_r0_0_step r p b) (cut8_r0_1_step r p b) (cut8_r0_2_step r p b) (cut8_r0_3_step r p b)
    (cut8_r1_0_step r p b) (cut8_r1_1_step r p b) (cut8_r1_2_step r p b) (cut8_r1_3_step r p b)
    (cut8_store_step r p b)

set_option maxHeartbeats 800000 in
private theorem cut8_foot (r p : Fin 2) (b : BlockState) (hc : CoreView r p b) :
    stmtsFoot (cut8Code r p) b =
      ({(symmReduceName r 0, p.val), (symmReduceName r 1, p.val)},
       {(("symm_output_buffer" : RegionName), p.val)}) := by
  conv_lhs => rw [← withCoreView_eq hc, cut8Code]
  have h1 := stepStmts_append (cut8_s1_step r p b) (cut8_s2_step r p b)
  have h2 := stepStmts_append h1 (cut8_s3_step r p b)
  have h3 := stepStmts_append h2 (cut8_r0_0_step r p b)
  have h4 := stepStmts_append h3 (cut8_r0_1_step r p b)
  have hStepA := stepStmts_append h4 (cut8_r0_2_step r p b)
  have hStepA7 := stepStmts_append hStepA (cut8_r0_3_step r p b)
  have h8 := stepStmts_append hStepA7 (cut8_r1_0_step r p b)
  have h9 := stepStmts_append h8 (cut8_r1_1_step r p b)
  have hStepB := stepStmts_append h9 (cut8_r1_2_step r p b)
  have hStepB11 := stepStmts_append hStepB (cut8_r1_3_step r p b)
  have hInner : arInnerCode = [arInnerCode[0]!, arInnerCode[1]!, arInnerCode[2]!] := by rfl'
  have hArLoad : ∃ (ptr : Op .ptr [1, 1]) (m : Op .bool [1, 1]) (oth : Op .bf16 [1, 1]) (pad : PaddingOption),
      arInnerCode[1]! = .assign .bf16 [1, 1] "peer_vals" (.load .bf16 (.ptr ptr) (.maskOther m oth) pad) ∧
      pureOp ptr = Bool.true ∧ pureOp m = Bool.true ∧ pureOp oth = Bool.true ∧
      (evalOp ptr ((cut8R0_2 r p b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 0, 0)))).map
        (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (symmReduceName r 0, p.val) ∧
      (evalOp m ((cut8R0_2 r p b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 0, 0)))).map
        (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true ∧
      (evalOp ptr ((cut8R1_2 r p b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 1, 0)))).map
        (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (symmReduceName r 1, p.val) ∧
      (evalOp m ((cut8R1_2 r p b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 1, 0)))).map
        (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true := by
    fin_cases r <;> fin_cases p <;> exact ⟨_, _, _, _, by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩
  rcases hArLoad with ⟨aPtr, aM, aOth, aPad, haEq, hapP, hamP, haoP, hap0, ham0, hap1, ham1⟩
  have hf0 : stmtsFoot arInnerCode (cut8R0_2 r p b) = ({(symmReduceName r 0, p.val)}, ∅) := by
    rw [hInner]
    rw [stmtsFoot_cons_empty (step1_scalar _ _ .ptr "peer_ptr" (symmReduceName r 0, 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)) (foot1_pure _ _ (by rfl'))]
    rw [stmtsFoot_cons (step1_11 _ _ .bf16 "peer_vals" (b.readMemAs .bf16 (symmReduceName r 0) p.val) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
    rw [foot1_load11_maskOther haEq hapP hamP haoP hap0 ham0]
    rw [stmtsFoot_cons_empty (step1_11 _ _ .bf16 "final_vals" (NumericDType.bf16.add (FloatDType.bf16.ofReal 0) (b.readMemAs .bf16 (symmReduceName r 0) p.val)) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)) (foot1_pure _ _ (by rfl'))]
    simp [stmtsFoot, Foot.seq]
  have hf1 : stmtsFoot arInnerCode (cut8R1_2 r p b) = ({(symmReduceName r 1, p.val)}, ∅) := by
    rw [hInner]
    rw [stmtsFoot_cons_empty (step1_scalar _ _ .ptr "peer_ptr" (symmReduceName r 1, 0) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)) (foot1_pure _ _ (by rfl'))]
    rw [stmtsFoot_cons (step1_11 _ _ .bf16 "peer_vals" (b.readMemAs .bf16 (symmReduceName r 1) p.val) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩))]
    rw [foot1_load11_maskOther haEq hapP hamP haoP hap1 ham1]
    rw [stmtsFoot_cons_empty (step1_11 _ _ .bf16 "final_vals" (allreduceRaw r p b) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl'⟩)) (foot1_pure _ _ (by rfl'))]
    simp [stmtsFoot, Foot.seq]
  have hfStore : stmtsFoot arStoreCode (cut8R1_3 r p b) = (∅, {(("symm_output_buffer" : RegionName), p.val)}) := by
    have hl : arStoreCode = [arStoreCode[0]!] := by rfl'
    rw [hl, stmtsFoot_cons (step1_store11_region _ _ .bf16 "symm_output_buffer" p.val (allreduceRaw r p b) (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl', by rfl', by rfl'⟩))]
    rw [foot1_store11_region _ _ "symm_output_buffer" p.val (by fin_cases r <;> fin_cases p <;> exact ⟨rfl, by rfl', by rfl', by rfl', by rfl', by rfl'⟩)]
    simp [stmtsFoot, Foot.seq]
  have hp1 : lb12Code.all pureStmt = Bool.true := by rfl'
  have hp2 : ([Stmt.assign .int [] "tile_id" (.constInt (p.val : Int))]).all pureStmt = Bool.true := by rfl
  have hp3 : arCode0.all pureStmt = Bool.true := by rfl'
  have hp4 : ([Stmt.assign .int [] "r" (.constInt 0)]).all pureStmt = Bool.true := by rfl
  have hp5 : arRPre.all pureStmt = Bool.true := by rfl'
  have hp6 : ([symmAtStmt r 0]).all pureStmt = Bool.true := by fin_cases r <;> rfl'
  have hp8 : ([Stmt.assign .int [] "r" (.constInt 1)]).all pureStmt = Bool.true := by rfl
  have hp10 : ([symmAtStmt r 1]).all pureStmt = Bool.true := by fin_cases r <;> rfl'
  rw [stmtsFoot_append hStepB11, stmtsFoot_append hStepB, stmtsFoot_append h9, stmtsFoot_append h8,
      stmtsFoot_append hStepA7, stmtsFoot_append hStepA, stmtsFoot_append h4, stmtsFoot_append h3,
      stmtsFoot_append h2, stmtsFoot_append h1, stmtsFoot_append (cut8_s1_step r p b)]
  simp only [stmtsFoot_of_pure _ hp1, stmtsFoot_of_pure _ hp2, stmtsFoot_of_pure _ hp3,
      stmtsFoot_of_pure _ hp4, stmtsFoot_of_pure _ hp5, stmtsFoot_of_pure _ hp6,
      stmtsFoot_of_pure _ hp8, stmtsFoot_of_pure _ hp10, hf0, hf1, hfStore]
  refine Prod.ext (Set.ext fun x => by simp [Foot.seq]; tauto) (Set.ext fun x => by simp [Foot.seq])

private theorem cut8End_mem (r p : Fin 2) (b : BlockState) :
    (cut8End r p b).mem = fun (reg : RegionName) off =>
      if reg = ("symm_output_buffer" : RegionName) ∧ off = p.val then .of .bf16 (allreduceVal r p b) else b.mem reg off := by
  funext reg off
  simp [cut8End, cut8R1_3, cut8R1_2, cut8R1_1, cut8R1_0, cut8R0_3, cut8R0_2, cut8R0_1, cut8R0_0,
    cut8S3, cut8S2, cut8S1, withCoreView, withInitView, allreduceVal, BlockState.writeMemTyped,
    BlockState.writeMemAs, BlockState.setReg]

/-! ### Compiled `agentProgramLocal` launch (`repairedLocalLaunch`) and unconditional `SoundLaunch` -/

/-- Exact statement list compiled for `(r, p, pc)` whenever `CutGuard r p pc` holds. -/
private noncomputable def fixedCode (r p : Fin 2) : RepPC → List Stmt
  | .start => cut0Code r p
  | .localReduce => cut1Code
  | .preWait => []
  | .afterPre => cutCodeOf k2AfterPre r p
  | .poll0 => if p = 0 then cutCodeOf k3Poll0 r 0 else []
  | .poll1 => if p = 0 then cutCodeOf k4Poll1 r 0 else []
  | .postArrive => if p = 0 then cutCodeOf k5PostArrive r 0 else []
  | .postWait => []
  | .allreduce => cut8Code r p

/-- Exact `RepPC` continuation matching `cursorOf r` for `(r, p, pc)`. -/
private def fixedCont (p : Fin 2) : RepPC → RepPC
  | .start => .localReduce
  | .localReduce => .preWait
  | .preWait => .afterPre
  | .afterPre => if p = 0 then .poll0 else .postWait
  | .poll0 => .poll1
  | .poll1 => .postArrive
  | .postArrive => .postWait
  | .postWait => .allreduce
  | .allreduce => .allreduce

/-- Exact `SiteGroup` emitted by `arFixedBody` for `(r, p, pc)` (`none` on `.allreduce`
and on unreachable `p = 1` poll states). -/
private def fixedGroup (r p : Fin 2) : RepPC → Option SiteGroup
  | .start => some (gWaitGemm r)
  | .localReduce => some (gBumpGrid r)
  | .preWait => some (gWaitGrid r 2)
  | .afterPre => if p = 0 then some (gStoreTopk r) else some (gBumpGrid r)
  | .poll0 => if p = 0 then some (gPollTopk 0) else none
  | .poll1 => if p = 0 then some (gPollTopk 1) else none
  | .postArrive => if p = 0 then some (gBumpGrid r) else none
  | .postWait => some (gWaitGrid r 4)
  | .allreduce => none

/-- Active predicate: `p = 1` never enters `.poll0`, `.poll1`, `.postArrive`. -/
private def activePC (p : Fin 2) : RepPC → Bool
  | .poll0 | .poll1 | .postArrive => decide (p = 0)
  | _ => Bool.true

private theorem activePC_prepare {r p : Fin 2} {pc : RepPC} {b : BlockState}
    (hact : activePC p pc = Bool.true) (hg : CutGuard r p pc b) :
    ∃ cut,
      (cursorOf r pc).prepare (arArgs r p) b = some cut ∧
      cut.evaluated.code = fixedCode r p pc ∧
      cut.next = (fixedGroup r p pc).map (fun g => (g, cursorOf r (fixedCont p pc))) := by
  cases pc with
  | start =>
    obtain ⟨cut, hp, hn, hc, _, _⟩ := cut0_prepare r p b hg
    exact ⟨cut, hp, hc, hn⟩
  | localReduce =>
    exact ⟨_, cut1_prepare r p b hg, rfl, rfl⟩
  | preWait =>
    exact ⟨_, cut2_prepare r p b, rfl, rfl⟩
  | afterPre =>
    fin_cases p
    · obtain ⟨cut, hp, hn, hc, _, _⟩ := cut3_p0_prepare r b hg
      exact ⟨cut, hp, hc, hn⟩
    · obtain ⟨cut, hp, hn, hc, _, _⟩ := cut3_p1_prepare r b hg
      exact ⟨cut, hp, hc, hn⟩
  | poll0 =>
    have hp0 : p = 0 := by simpa [activePC] using hact
    subst hp0
    obtain ⟨cut, hp, hn, hc, _, _⟩ := cut4_prepare r b hg
    exact ⟨cut, hp, hc, hn⟩
  | poll1 =>
    have hp0 : p = 0 := by simpa [activePC] using hact
    subst hp0
    obtain ⟨cut, hp, hn, hc, _, _⟩ := cut5_prepare r b hg
    exact ⟨cut, hp, hc, hn⟩
  | postArrive =>
    have hp0 : p = 0 := by simpa [activePC] using hact
    subst hp0
    obtain ⟨cut, hp, hn, hc, _, _⟩ := cut6_prepare r b hg
    exact ⟨cut, hp, hc, hn⟩
  | postWait =>
    exact ⟨_, cut7_prepare r p b, rfl, rfl⟩
  | allreduce =>
    exact ⟨_, cut8_prepare r p b hg, rfl, rfl⟩

/-- Map `Next Cursor` from `agentProgramLocal (arArgs r p)` to `Next RepPC` while
preserving the exact emitted head and tail `Emission`s. -/
private def mapNextPC (pc : RepPC) (p : Fin 2) : Next Cursor → Next RepPC
  | .finish => .finish
  | .emitGroup h t _ => .emitGroup h t (fun _ => fixedCont p pc)

open Classical in
/-- Guarded local-state agent program delegating every active cut directly to
`agentProgramLocal (arArgs r p)` (zero hand-written segment overrides). -/
private noncomputable def localCtaProgram (r p : Fin 2) : AgentProgram RepPC where
  segment pc :=
    let base := (agentProgramLocal (arArgs r p)).segment (cursorOf r pc)
    { agent := cta r p
      run := fun σ =>
        if activePC p pc = Bool.true ∧ CutGuard r p pc (σ.view (cta r p)) then base.run σ else none
      reads := fun σ =>
        if activePC p pc = Bool.true ∧ CutGuard r p pc (σ.view (cta r p)) then base.reads σ else ∅
      writes := fun σ =>
        if activePC p pc = Bool.true ∧ CutGuard r p pc (σ.view (cta r p)) then base.writes σ else ∅ }
  next pc σ :=
    if activePC p pc = Bool.true ∧ CutGuard r p pc (σ.view (cta r p)) then
      mapNextPC pc p ((agentProgramLocal (arArgs r p)).next (cursorOf r pc) σ)
    else .finish

private noncomputable def idleProgram (a : Agent) : AgentProgram RepPC where
  segment _ := { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next _ _ := .finish

/-- Per-rank cooperative grid barrier roster (`[cta r 0, cta r 1]` on `gridBar r`). -/
def gridRoster : Counter → Option (List Agent)
  | .rendezvous 0 => some [cta 0 0, cta 0 1]
  | .rendezvous 2 => some [cta 1 0, cta 1 1]
  | _ => none

private theorem gridRoster_gridBar (r : Fin 2) : gridRoster (gridBar r) = some [cta r 0, cta r 1] := by
  fin_cases r <;> rfl

/-- Compiled `agentProgramLocal`-backed launch of `arFixedBody` on 2 ranks × 2 CTAs
with `cooperativeGrid := some (r, 2)` and single-counter barrier `gridBar r`. -/
noncomputable def repairedLocalLaunch (w : CellWrites) : Launch RepPC where
  program
    | .cta ⟨0, [0]⟩ => localCtaProgram 0 0
    | .cta ⟨0, [1]⟩ => localCtaProgram 0 1
    | .cta ⟨1, [0]⟩ => localCtaProgram 1 0
    | .cta ⟨1, [1]⟩ => localCtaProgram 1 1
    | a => idleProgram a
  start
    | .cta ⟨0, [0]⟩ => some .start
    | .cta ⟨0, [1]⟩ => some .start
    | .cta ⟨1, [0]⟩ => some .start
    | .cta ⟨1, [1]⟩ => some .start
    | _ => none
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := gridRoster
  cells := w

private theorem cta_inj {r1 p1 r2 p2 : Fin 2} (h : cta r1 p1 = cta r2 p2) :
    r1 = r2 ∧ p1 = p2 := by
  fin_cases r1 <;> fin_cases p1 <;> fin_cases r2 <;> fin_cases p2 <;> simp [cta] at h ⊢

private theorem localLaunch_program_cta (w : CellWrites) (r p : Fin 2) :
    (repairedLocalLaunch w).program (cta r p) = localCtaProgram r p := by
  fin_cases r <;> fin_cases p <;> rfl

private theorem localLaunch_start_cta (w : CellWrites) (r p : Fin 2) :
    (repairedLocalLaunch w).start (cta r p) = some .start := by
  fin_cases r <;> fin_cases p <;> rfl

private theorem localLaunch_start_iff (w : CellWrites) (a : Agent) :
    ((repairedLocalLaunch w).start a).isSome ↔ ∃ r p : Fin 2, a = cta r p := by
  constructor
  · intro h
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match r, pid with
      | 0, [0] => exact ⟨0, 0, rfl⟩
      | 0, [1] => exact ⟨0, 1, rfl⟩
      | 1, [0] => exact ⟨1, 0, rfl⟩
      | 1, [1] => exact ⟨1, 1, rfl⟩
      | 0, [] | 0, _ :: _ :: _ | 0, (_ + 2) :: _
      | 1, [] | 1, _ :: _ :: _ | 1, (_ + 2) :: _
      | _ + 2, _ => simp [repairedLocalLaunch] at h
    | rank _ => simp [repairedLocalLaunch] at h
    | group _ _ => simp [repairedLocalLaunch] at h
    | thread _ _ _ => simp [repairedLocalLaunch] at h
  · rintro ⟨r, p, rfl⟩; rw [localLaunch_start_cta]; rfl

/-- Public reduction of `agentProgramLocal` from `Cursor.prepare` (zero `open private`). -/
private theorem agentProgramLocal_eq_of_prepare {r p : Fin 2} {pc : RepPC} {σ : DistState} {cut : CutResult}
    (hp : (cursorOf r pc).prepare (arArgs r p) (σ.view (cta r p)) = some cut) :
    ((agentProgramLocal (arArgs r p)).segment (cursorOf r pc)).run σ =
      (Segment.ofStmts (cta r p) cut.evaluated.code).run σ ∧
    ((agentProgramLocal (arArgs r p)).segment (cursorOf r pc)).reads σ =
      (Segment.ofStmts (cta r p) cut.evaluated.code).reads σ ∧
    ((agentProgramLocal (arArgs r p)).segment (cursorOf r pc)).writes σ =
      (Segment.ofStmts (cta r p) cut.evaluated.code).writes σ ∧
    (agentProgramLocal (arArgs r p)).next (cursorOf r pc) σ =
      match cut.next with
      | none => .finish
      | some (g, rest) => .emitGroup (g.head.emission (cta r p)) (g.tail.map (·.emission (cta r p))) (rest.resume g) := by
  have h1 : ((agentProgramLocal (arArgs r p)).segment (cursorOf r pc)).run σ =
      ((cursorOf r pc).prepare (arArgs r p) (σ.view (cta r p))).bind fun c =>
        (Segment.ofStmts (cta r p) c.evaluated.code).run σ := by
    cases pc <;> rfl
  have h2 : ((agentProgramLocal (arArgs r p)).segment (cursorOf r pc)).reads σ =
      match (cursorOf r pc).prepare (arArgs r p) (σ.view (cta r p)), some σ with
      | some c, some start => (Segment.ofStmts (cta r p) c.evaluated.code).reads start
      | _, _ => ∅ := by
    cases pc <;> rfl
  have h3 : ((agentProgramLocal (arArgs r p)).segment (cursorOf r pc)).writes σ =
      match (cursorOf r pc).prepare (arArgs r p) (σ.view (cta r p)), some σ with
      | some c, some start => (Segment.ofStmts (cta r p) c.evaluated.code).writes start
      | _, _ => ∅ := by
    cases pc <;> rfl
  have h4 : (agentProgramLocal (arArgs r p)).next (cursorOf r pc) σ =
      match ((cursorOf r pc).prepare (arArgs r p) (σ.view (cta r p))).bind (·.next) with
      | none => .finish
      | some (g, rest) => .emitGroup (g.head.emission (cta r p)) (g.tail.map (·.emission (cta r p))) (rest.resume g) := by
    rfl
  rw [h1, h2, h3, h4, hp]
  exact ⟨rfl, rfl, rfl, rfl⟩

/-- Exact reduction of `localCtaProgram r p` when active and `CutGuard` holds. -/
private theorem localCtaProgram_of_guard {r p : Fin 2} {pc : RepPC} {σ : DistState}
    (hact : activePC p pc = Bool.true) (hg : CutGuard r p pc (σ.view (cta r p))) :
    ((localCtaProgram r p).segment pc).run σ = (Segment.ofStmts (cta r p) (fixedCode r p pc)).run σ ∧
    ((localCtaProgram r p).segment pc).reads σ = (Segment.ofStmts (cta r p) (fixedCode r p pc)).reads σ ∧
    ((localCtaProgram r p).segment pc).writes σ = (Segment.ofStmts (cta r p) (fixedCode r p pc)).writes σ ∧
    (localCtaProgram r p).next pc σ =
      match fixedGroup r p pc with
      | none => .finish
      | some g => .emitGroup (g.head.emission (cta r p)) [] (fun _ => fixedCont p pc) := by
  obtain ⟨cut, hp, hcode, hnext⟩ := activePC_prepare hact hg
  obtain ⟨hrun, hreads, hwrites, hnx⟩ := agentProgramLocal_eq_of_prepare hp
  simp only [localCtaProgram, hact, hg, and_self, ↓reduceIte, hrun, hreads, hwrites, hnx, hcode, hnext]
  refine ⟨trivial, trivial, trivial, ?_⟩
  cases hfg : fixedGroup r p pc with
  | none => rfl
  | some g =>
    have htail : g.tail = [] := by
      cases pc <;> fin_cases p <;> simp [fixedGroup] at hfg <;> subst hfg <;> rfl
    simp [mapNextPC, htail]

private theorem localCtaProgram_nextLocal (r p : Fin 2) :
    (localCtaProgram r p).NextLocal := by
  intro pc σ τ _ hloc
  have hiff : CutGuard r p pc (σ.view (cta r p)) ↔ CutGuard r p pc (τ.view (cta r p)) :=
    cutGuard_of_sameLocal hloc
  by_cases h : activePC p pc = Bool.true ∧ CutGuard r p pc (σ.view (cta r p))
  · have h2 : activePC p pc = Bool.true ∧ CutGuard r p pc (τ.view (cta r p)) :=
      ⟨h.1, hiff.mp h.2⟩
    rw [(localCtaProgram_of_guard h.1 h.2).2.2.2, (localCtaProgram_of_guard h2.1 h2.2).2.2.2]
  · have h2 : ¬ (activePC p pc = Bool.true ∧ CutGuard r p pc (τ.view (cta r p))) :=
      fun ⟨ha, hg⟩ => h ⟨ha, hiff.mpr hg⟩
    simp [localCtaProgram, h, h2]

private theorem localCtaProgram_footprintSound (r p : Fin 2) (pc : RepPC) :
    ((localCtaProgram r p).segment pc).FootprintSound := by
  have hseg : (Segment.ofStmts (cta r p) (fixedCode r p pc)).FootprintSound :=
    Segment.ofStmts_footprintSound_of_cta (c := ⟨r.val, [p.val]⟩) rfl _
  constructor
  · intro σ σ' hrun q hq
    by_cases h : activePC p pc = Bool.true ∧ CutGuard r p pc (σ.view (cta r p))
    · rw [(localCtaProgram_of_guard h.1 h.2).1] at hrun
      rw [(localCtaProgram_of_guard h.1 h.2).2.2.1] at hq
      exact hseg.frame σ σ' hrun q hq
    · simp [localCtaProgram, h] at hrun
  · intro σ σ' hrun
    by_cases h : activePC p pc = Bool.true ∧ CutGuard r p pc (σ.view (cta r p))
    · rw [(localCtaProgram_of_guard h.1 h.2).1] at hrun
      exact hseg.confined σ σ' hrun
    · simp [localCtaProgram, h] at hrun
  · intro σ₁ σ₂ hag hloc
    have hiff : CutGuard r p pc (σ₁.view (cta r p)) ↔ CutGuard r p pc (σ₂.view (cta r p)) :=
      cutGuard_of_sameLocal hloc
    by_cases h : activePC p pc = Bool.true ∧ CutGuard r p pc (σ₁.view (cta r p))
    · have h2 : activePC p pc = Bool.true ∧ CutGuard r p pc (σ₂.view (cta r p)) :=
        ⟨h.1, hiff.mp h.2⟩
      have h1e := localCtaProgram_of_guard h.1 h.2
      have h2e := localCtaProgram_of_guard h2.1 h2.2
      rw [h1e.2.1] at hag
      obtain ⟨hr, hw, hdet⟩ := hseg.reads_determine σ₁ σ₂ hag hloc
      refine ⟨by rw [h1e.2.1, h2e.2.1]; exact hr,
              by rw [h1e.2.2.1, h2e.2.2.1]; exact hw, ?_⟩
      intro σ₁' hrun₁
      rw [h1e.1] at hrun₁
      obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
      exact ⟨σ₂', by rw [h2e.1]; exact hrun₂, by rw [h1e.2.2.1]; exact hagW, hlocW⟩
    · have h2 : ¬ (activePC p pc = Bool.true ∧ CutGuard r p pc (σ₂.view (cta r p))) :=
        fun ⟨ha, hg⟩ => h ⟨ha, hiff.mpr hg⟩
      refine ⟨by simp [localCtaProgram, h, h2], by simp [localCtaProgram, h, h2], ?_⟩
      intro σ₁' hrun₁; simp [localCtaProgram, h] at hrun₁

/-- Unconditional barrier-discipline invariant holding from ANY initial `DistState`
(used to discharge `SoundLaunch.nestedPath`, `uniqueThreadPath`, and `rosters`). -/
private def UncondInv (w : CellWrites) (s : Config RepPC) : Prop :=
  (∀ x ∈ s.history, ∃ r p : Fin 2, x.program? = some (cta r p) ∧ x.owner = cta r p) ∧
  (∀ a, s.pc a ≠ none → ∃ r p : Fin 2, a = cta r p) ∧
  (∀ r p : Fin 2,
    match s.pc (cta r p) with
    | none =>
      Trace.arrivals s.trace (cta r p) (gridBar r) ≤ 2
    | some (.ready pc) =>
      activePC p pc = Bool.true ∧
      (match pc with
       | .start | .localReduce => Trace.arrivals s.trace (cta r p) (gridBar r) = 0
       | .preWait => Trace.arrivals s.trace (cta r p) (gridBar r) = 1
       | .afterPre | .poll0 | .poll1 | .postArrive =>
           Trace.arrivals s.trace (cta r p) (gridBar r) = 1 ∧
           (cta r p, .wait (gridBar r) .ge 2 (.atomic .gpu .acquire)) ∈ s.trace
       | .postWait | .allreduce => Trace.arrivals s.trace (cta r p) (gridBar r) = 2)
    | some (.waiting h t k) =>
      t = [] ∧ h.actor = cta r p ∧
      ∃ pc g, activePC p pc = Bool.true ∧ fixedGroup r p pc = some g ∧
        h = g.head.emission (cta r p) ∧
        (∀ vs, k vs = fixedCont p pc) ∧
        (match pc with
         | .start | .localReduce => Trace.arrivals s.trace (cta r p) (gridBar r) = 0
         | .preWait => Trace.arrivals s.trace (cta r p) (gridBar r) = 1
         | .afterPre | .poll0 | .poll1 | .postArrive =>
             Trace.arrivals s.trace (cta r p) (gridBar r) = 1 ∧
             (cta r p, .wait (gridBar r) .ge 2 (.atomic .gpu .acquire)) ∈ s.trace
         | .postWait => Trace.arrivals s.trace (cta r p) (gridBar r) = 2
         | .allreduce => False)) ∧
  s.pending = [] ∧
  RosterDiscipline (repairedLocalLaunch w) s.trace

private theorem trace_arrivals_append_one (tr : Trace) (e : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [e]) who c =
      Trace.arrivals tr who c + if e.1 = who ∧ e.2.bump?.map Bump.counter = some c then 1 else 0 := by
  simp only [Trace.arrivals, List.countP_append, List.countP_cons, List.countP_nil]
  by_cases h : e.1 = who ∧ e.2.bump?.map Bump.counter = some c <;> simp [h]

private theorem rosterDiscipline_append_one {l : Launch P} {tr : Trace} {e : Agent × Event}
    (hprev : RosterDiscipline l tr)
    (hnew : ∀ c, c.IsBarrier →
      (∀ b, e.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          e.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr e.1 c = 0 ∨
            ∃ m', (e.1, .wait c .ge (Trace.arrivals tr e.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, e.2 = .wait c cmp n m → l.roster c = some members →
        e.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr e.1 c ∧
          n = Trace.arrivals tr e.1 c * members.length) :
    RosterDiscipline l (tr ++ [e]) := by
  intro pre x post heq c hc
  cases post with
  | nil =>
    have hpre : tr = pre := List.append_inj_left' heq (by simp)
    have hsuf : [e] = [x] := List.append_inj_right' heq (by simp)
    have hxe : e = x := List.cons.inj hsuf |>.1
    subst hpre; subst hxe
    exact hnew c hc
  | cons y ys =>
    have hpre : pre ++ x :: (y :: ys).dropLast = tr := by
      have hdl := congrArg List.dropLast heq
      simp only [List.dropLast_append_of_ne_nil (by simp : [e] ≠ []), List.dropLast_singleton,
        List.append_nil, List.dropLast_append_of_ne_nil (by simp : x :: y :: ys ≠ []),
        List.dropLast_cons_of_ne_nil (by simp : y :: ys ≠ [])] at hdl
      exact hdl.symm
    exact hprev pre x (y :: ys).dropLast hpre.symm c hc

private theorem fin2_eq_one_of_ne_zero {p : Fin 2} (h : p ≠ 0) : p = 1 := by
  fin_cases p
  · exact absurd rfl h
  · rfl

private theorem uncondInv_init (w : CellWrites) (init : DistState) :
    UncondInv w ((repairedLocalLaunch w).initial init) := by
  refine ⟨by simp [Launch.initial], fun a ha => ?_, fun r p => ?_, rfl, ?_⟩
  · have hsome : ((repairedLocalLaunch w).start a).isSome := by
      simp only [Launch.initial] at ha
      cases hs : (repairedLocalLaunch w).start a <;> simp [hs] at ha ⊢
    exact (localLaunch_start_iff w a).mp hsome
  · simp [Launch.initial, localLaunch_start_cta, activePC, Trace.arrivals, Machine.trace]
  · intro pre x post h; cases pre <;> simp [Launch.initial, Machine.trace] at h

private theorem fireGroup_singleton {l : Launch P} {a : Agent} {m final : Machine} {e : Emission} {vs}
    (fg : FireGroup l a m [e] final vs) :
    ∃ mem pending v, Fire l m e mem pending v ∧
      final = { mem := mem, history := m.history ++ [.issued a e], pending := pending } := by
  cases fg with
  | cons _ _ _ f rest =>
    cases rest with
    | nil => exact ⟨_, _, _, f, rfl⟩

private theorem uncondInv_step {w : CellWrites} {s u : Config RepPC} {ch : Choice}
    (hi : UncondInv w s) (st : step (repairedLocalLaunch w) s ch u) :
    UncondInv w u := by
  rcases hi with ⟨hhist, hdom, hpc, hpend, hrost⟩
  cases st with
  | @segment a pc seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨r, p, rfl⟩ := hdom a (by simp [atPC])
    have hact : activePC p pc = Bool.true ∧ CutGuard r p pc (s.mem.view (cta r p)) := by
      rw [localLaunch_program_cta] at success
      by_contra hnot; simp [localCtaProgram, hnot] at success
    have hnx := (localCtaProgram_of_guard hact.1 hact.2).2.2.2
    rw [← localLaunch_program_cta w r p] at hnx
    have htr : ({ mem := mem, history := s.history ++ [.segment (cta r p) (((repairedLocalLaunch w).program (cta r p)).segment pc |>.reads s.mem) (((repairedLocalLaunch w).program (cta r p)).segment pc |>.writes s.mem)], pending := s.pending } : Machine).trace = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    refine ⟨?_, ?_, ?_, hpend, by simpa [htr] using hrost⟩
    · intro x hx
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hhist x hx
      · exact ⟨r, p, rfl, rfl⟩
    · intro b hb
      by_cases hba : b = cta r p
      · subst hba; exact ⟨r, p, rfl⟩
      · simp only [Function.update_of_ne hba] at hb; exact hdom b hb
    · intro r' p'
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
        have hcur := hpc r p
        rw [atPC] at hcur
        simp only [Function.update_self, hnx, htr]
        cases hfg : fixedGroup r p pc with
        | none =>
          simp only [Next.cursor]
          cases pc with
          | start | localReduce | preWait | postWait => simp [fixedGroup] at hfg
          | afterPre => simp [fixedGroup] at hfg; split at hfg <;> cases hfg
          | poll0 | poll1 | postArrive =>
            have hp0 : p = 0 := by simpa [activePC] using hact.1
            subst hp0; simp [fixedGroup] at hfg
          | allreduce => exact Nat.le_of_eq hcur.2
        | some g =>
          simp only [Next.cursor]
          refine ⟨trivial, ?_, pc, g, hact.1, hfg, rfl, fun _ => rfl, ?_⟩
          · cases pc <;> fin_cases p <;> simp [fixedGroup] at hfg <;> subst hfg <;> rfl
          · cases pc with
            | allreduce => simp [fixedGroup] at hfg
            | start | localReduce | preWait | afterPre | poll0 | poll1 | postArrive | postWait => exact hcur.2
      · simp only [Function.update_of_ne heq]
        simpa [htr] using hpc r' p'
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨r, p, rfl⟩ := hdom a (by simp [atPC])
    have hcur := hpc r p
    rw [atPC] at hcur
    rcases hcur with ⟨rfl, hactA, pc, g, hactPC, hfg, rfl, hkEq, hpcArr⟩
    obtain ⟨mem', pend', v, hf, rfl⟩ := fireGroup_singleton events
    have hpend' : pend' = [] := by
      cases pc <;> fin_cases p <;>
        simp [fixedGroup, gWaitGemm, gBumpGrid, gWaitGrid, gStoreTopk, gPollTopk] at hfg <;>
        subst hfg <;> cases hf <;> exact hpend
    have htr : ({ mem := mem', history := s.history ++ [.issued (cta r p) (g.head.emission (cta r p))], pending := pend' } : Machine).trace =
        s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?, hactA]
    have hrost' : RosterDiscipline (repairedLocalLaunch w) (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)]) := by
      apply rosterDiscipline_append_one hrost
      intro c hc
      constructor
      · intro b hb hbc
        cases pc with
        | start =>
          simp [fixedGroup, gWaitGemm] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
        | localReduce =>
          simp [fixedGroup, gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb; subst hb
          subst hbc
          refine ⟨[cta r 0, cta r 1], .atomic .gpu .release, gridRoster_gridBar r,
            by simp [cta], rfl, by fin_cases p <;> simp, rfl, Or.inl hpcArr⟩
        | preWait =>
          simp [fixedGroup, gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
        | afterPre =>
          by_cases hp0 : p = 0
          · subst hp0; simp [fixedGroup, gStoreTopk] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
          · have hp1 : p = 1 := fin2_eq_one_of_ne_zero hp0
            subst hp1; simp [fixedGroup, gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb; subst hb
            subst hbc
            refine ⟨[cta r 0, cta r 1], .atomic .gpu .release, gridRoster_gridBar r,
              by simp [cta], rfl, by simp, rfl, Or.inr ⟨.atomic .gpu .acquire, ?_⟩⟩
            simpa [hpcArr.1, SiteEvent.emission] using hpcArr.2
        | poll0 =>
          have hp0 : p = 0 := by simpa [activePC] using hactPC
          subst hp0; simp [fixedGroup, gPollTopk] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
        | poll1 =>
          have hp0 : p = 0 := by simpa [activePC] using hactPC
          subst hp0; simp [fixedGroup, gPollTopk] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
        | postArrive =>
          have hp0 : p = 0 := by simpa [activePC] using hactPC
          subst hp0; simp [fixedGroup, gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb; subst hb
          subst hbc
          refine ⟨[cta r 0, cta r 1], .atomic .gpu .release, gridRoster_gridBar r,
            by simp [cta], rfl, by simp, rfl, Or.inr ⟨.atomic .gpu .acquire, ?_⟩⟩
          simpa [hpcArr.1, SiteEvent.emission] using hpcArr.2
        | postWait =>
          simp [fixedGroup, gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
        | allreduce => exact False.elim hpcArr
      · intro cmp n m' members hev hros
        cases pc with
        | start =>
          simp [fixedGroup, gWaitGemm] at hfg; subst hfg; simp [SiteEvent.emission] at hev
          rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact False.elim hc
        | localReduce =>
          simp [fixedGroup, gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
        | preWait =>
          simp [fixedGroup, gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
          rcases hev with ⟨rfl, rfl, rfl, rfl⟩
          simp [repairedLocalLaunch, gridRoster_gridBar r] at hros; subst hros
          exact ⟨by fin_cases p <;> simp, rfl, by simp [hpcArr], by simp [hpcArr]⟩
        | afterPre =>
          fin_cases p
          · simp [fixedGroup, gStoreTopk] at hfg; subst hfg; simp [SiteEvent.emission] at hev
          · simp [fixedGroup, gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
        | poll0 =>
          have hp0 : p = 0 := by simpa [activePC] using hactPC
          subst hp0; simp [fixedGroup, gPollTopk] at hfg; subst hfg; simp [SiteEvent.emission] at hev
          rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact False.elim hc
        | poll1 =>
          have hp0 : p = 0 := by simpa [activePC] using hactPC
          subst hp0; simp [fixedGroup, gPollTopk] at hfg; subst hfg; simp [SiteEvent.emission] at hev
          rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact False.elim hc
        | postArrive =>
          have hp0 : p = 0 := by simpa [activePC] using hactPC
          subst hp0; simp [fixedGroup, gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
        | postWait =>
          simp [fixedGroup, gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
          rcases hev with ⟨rfl, rfl, rfl, rfl⟩
          simp [repairedLocalLaunch, gridRoster_gridBar r] at hros; subst hros
          exact ⟨by fin_cases p <;> simp, rfl, by simp [hpcArr], by simp [hpcArr]⟩
        | allreduce => exact False.elim hpcArr
    have hhist' : ∀ x ∈ s.history ++ [.issued (cta r p) (g.head.emission (cta r p))],
        ∃ r' p' : Fin 2, x.program? = some (cta r' p') ∧ x.owner = cta r' p' := by
      intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact hhist x hx
      · rw [List.mem_singleton] at hx; subst hx; exact ⟨r, p, rfl, hactA⟩
    refine ⟨hhist', ?_, ?_, hpend', by simpa [htr] using hrost'⟩
    · intro b hb
      by_cases hba : b = cta r p
      · subst hba; exact ⟨r, p, rfl⟩
      · simp only [Function.update_of_ne hba] at hb; exact hdom b hb
    · intro r' p'
      have harrUpd : Trace.arrivals (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)]) (cta r' p') (gridBar r') =
          Trace.arrivals s.trace (cta r' p') (gridBar r') +
            if cta r p = cta r' p' ∧ (g.head.emission (cta r p)).event.bump?.map Bump.counter = some (gridBar r') then 1 else 0 :=
        trace_arrivals_append_one s.trace (cta r p, (g.head.emission (cta r p)).event) (cta r' p') (gridBar r')
      rw [htr]
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
        simp only [Function.update_self, hkEq, harrUpd, true_and]
        cases pc with
        | start =>
          simp [fixedGroup, gWaitGemm] at hfg; subst hfg
          simp [fixedCont, activePC, SiteEvent.emission, Event.bump?, hpcArr]
        | localReduce =>
          simp [fixedGroup, gBumpGrid] at hfg; subst hfg
          simp [fixedCont, activePC, SiteEvent.emission, Event.bump?, hpcArr]
        | preWait =>
          simp [fixedGroup, gWaitGrid] at hfg; subst hfg
          simp [fixedCont, activePC, SiteEvent.emission, Event.bump?, hpcArr]
        | afterPre =>
          by_cases hp0 : p = 0
          · subst hp0; simp [fixedGroup, gStoreTopk] at hfg; subst hfg
            simp [fixedCont, activePC, SiteEvent.emission, Event.bump?, hpcArr.1, hpcArr.2]
          · have hp1 : p = 1 := fin2_eq_one_of_ne_zero hp0
            subst hp1; simp [fixedGroup, gBumpGrid] at hfg; subst hfg
            simp [fixedCont, activePC, SiteEvent.emission, Event.bump?, hpcArr.1]
        | poll0 =>
          have hp0 : p = 0 := by simpa [activePC] using hactPC
          subst hp0; simp [fixedGroup, gPollTopk] at hfg; subst hfg
          simp [fixedCont, activePC, SiteEvent.emission, Event.bump?, hpcArr.1, hpcArr.2]
        | poll1 =>
          have hp0 : p = 0 := by simpa [activePC] using hactPC
          subst hp0; simp [fixedGroup, gPollTopk] at hfg; subst hfg
          simp [fixedCont, activePC, SiteEvent.emission, Event.bump?, hpcArr.1, hpcArr.2]
        | postArrive =>
          have hp0 : p = 0 := by simpa [activePC] using hactPC
          subst hp0; simp [fixedGroup, gBumpGrid] at hfg; subst hfg
          simp [fixedCont, activePC, SiteEvent.emission, Event.bump?, hpcArr.1]
        | postWait =>
          simp [fixedGroup, gWaitGrid] at hfg; subst hfg
          simp [fixedCont, activePC, SiteEvent.emission, Event.bump?, hpcArr]
        | allreduce => exact False.elim hpcArr
      · simp only [Function.update_of_ne heq, harrUpd, Ne.symm heq, false_and, ↓reduceIte, Nat.add_zero]
        have hother := hpc r' p'
        cases hpc' : s.pc (cta r' p') with
        | none => simpa [hpc'] using hother
        | some cur =>
          rw [hpc'] at hother
          cases cur with
          | ready pc' =>
            refine ⟨hother.1, ?_⟩
            cases pc' <;> try exact hother.2
            all_goals exact ⟨hother.2.1, List.mem_append_left _ hother.2.2⟩
          | waiting h' t' k' =>
            rcases hother with ⟨ht', ha', pc', g', hact', hfg', hh', hk', hrest⟩
            refine ⟨ht', ha', pc', g', hact', hfg', hh', hk', ?_⟩
            cases pc' <;> try exact hrest
            all_goals exact ⟨hrest.1, List.mem_append_left _ hrest.2⟩
  | @deliver pre post o b old outstanding =>
    simp [hpend] at outstanding

private theorem uncondInv_of_run {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config RepPC}
    (run : Run (repairedLocalLaunch w) ((repairedLocalLaunch w).initial init) sched f) :
    UncondInv w f := by
  have go : ∀ {s t : Config RepPC} {cs}, Run (repairedLocalLaunch w) s cs t → UncondInv w s → UncondInv w t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun hi => ih (uncondInv_step hi st)
  exact go run (uncondInv_init w init)

/-- Unconditional 7-field `SoundLaunch` for the compiled `agentProgramLocal`-backed
repaired consumer launch `repairedLocalLaunch w` (including M2 `RosterDiscipline`
for the frontend's single-counter two-phase `barrier_on_this_grid`). -/
theorem repairedLocal_sound (w : CellWrites) : SoundLaunch (repairedLocalLaunch w) where
  localNext a := by
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match r, pid with
      | 0, [0] => exact localCtaProgram_nextLocal 0 0
      | 0, [1] => exact localCtaProgram_nextLocal 0 1
      | 1, [0] => exact localCtaProgram_nextLocal 1 0
      | 1, [1] => exact localCtaProgram_nextLocal 1 1
      | 0, [] | 0, _ :: _ :: _ | 0, (_ + 2) :: _
      | 1, [] | 1, _ :: _ :: _ | 1, (_ + 2) :: _
      | _ + 2, _ => intro _ _ _ _ _; simp [repairedLocalLaunch, idleProgram]
    | rank _ => intro _ _ _ _ _; simp [repairedLocalLaunch, idleProgram]
    | group _ _ => intro _ _ _ _ _; simp [repairedLocalLaunch, idleProgram]
    | thread _ _ _ => intro _ _ _ _ _; simp [repairedLocalLaunch, idleProgram]
  footprints a pc := by
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match r, pid with
      | 0, [0] => exact localCtaProgram_footprintSound 0 0 pc
      | 0, [1] => exact localCtaProgram_footprintSound 0 1 pc
      | 1, [0] => exact localCtaProgram_footprintSound 1 0 pc
      | 1, [1] => exact localCtaProgram_footprintSound 1 1 pc
      | 0, [] | 0, _ :: _ :: _ | 0, (_ + 2) :: _
      | 1, [] | 1, _ :: _ :: _ | 1, (_ + 2) :: _
      | _ + 2, _ => simpa [repairedLocalLaunch, idleProgram] using emptySegment_footprintSound _
    | rank _ => simpa [repairedLocalLaunch, idleProgram] using emptySegment_footprintSound _
    | group _ _ => simpa [repairedLocalLaunch, idleProgram] using emptySegment_footprintSound _
    | thread _ _ _ => simpa [repairedLocalLaunch, idleProgram] using emptySegment_footprintSound _
  pidLength a c hs hcta := by
    obtain ⟨r, p, rfl⟩ := (localLaunch_start_iff w a).mp hs
    simp [cta, Agent.cta?] at hcta
    subst hcta
    rfl
  groups a pc s h t k hnext := by
    by_cases hdom : ((repairedLocalLaunch w).start a).isSome
    · obtain ⟨r, p, rfl⟩ := (localLaunch_start_iff w a).mp hdom
      rw [localLaunch_program_cta] at hnext
      by_cases hg : activePC p pc = Bool.true ∧ CutGuard r p pc (s.view (cta r p))
      · rw [(localCtaProgram_of_guard hg.1 hg.2).2.2.2] at hnext
        cases hfg : fixedGroup r p pc with
        | none => simp [hfg] at hnext
        | some g =>
          simp only [hfg, Next.emitGroup.injEq] at hnext
          obtain ⟨rfl, rfl, _⟩ := hnext
          refine ⟨Or.inl rfl, fun x hx => ?_⟩
          rw [List.mem_singleton.mp hx]
          have hact : (g.head.emission (cta r p)).actor = cta r p := by
            cases pc <;> fin_cases p <;> simp [fixedGroup] at hfg <;> subst hfg <;> rfl
          rw [hact]; simp [cta, Agent.within, Agent.cta?]
      · simp [localCtaProgram, hg] at hnext
    · have hfin : (repairedLocalLaunch w).program a = idleProgram a := by
        cases a with
        | cta c =>
          rcases c with ⟨r, pid⟩
          match r, pid with
          | 0, [0] | 0, [1] | 1, [0] | 1, [1] => simp [repairedLocalLaunch] at hdom
          | 0, [] | 0, _ :: _ :: _ | 0, (_ + 2) :: _
          | 1, [] | 1, _ :: _ :: _ | 1, (_ + 2) :: _
          | _ + 2, _ => simp [repairedLocalLaunch]
        | rank _ => simp [repairedLocalLaunch]
        | group _ _ => simp [repairedLocalLaunch]
        | thread _ _ _ => simp [repairedLocalLaunch]
      simp [hfin, idleProgram] at hnext
  nestedPath s sched f run x hx y hy a hxa hya := by
    have hhist := (uncondInv_of_run run).1
    obtain ⟨rx, px, hxp, hxo⟩ := hhist x hx
    obtain ⟨ry, py, hyp, hyo⟩ := hhist y hy
    have hxa' : cta rx px = a := Option.some.inj (hxp.symm.trans hxa)
    have hya' : cta ry py = a := Option.some.inj (hyp.symm.trans hya)
    rw [hxo, hyo, hxa', hya', ← hxa']
    exact Or.inl (by simp [cta, Agent.within, Agent.cta?])
  uniqueThreadPath s sched f run x hx _ _ c g t hxo _ _ _ _ _ := by
    obtain ⟨rx, px, _, hxo'⟩ := (uncondInv_of_run run).1 x hx
    rw [hxo] at hxo'; cases hxo'
  rosters s sched f run := (uncondInv_of_run run).2.2.2.2

/-! ### Section C: Reachable invariant, DRF (single-counter two-phase `RoundEdge`),
`Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`, and raw `agentProgram` simulation -/

private theorem initView_of_validInit {inp : Inputs} {init : DistState} (hv : ValidInit inp init)
    (r p : Fin 2) : InitView r p (init.view (cta r p)) := by
  have hctx := hv.2.1 r p
  have hvEq : init.view (cta r p) =
      { mem := (init.view (cta r p)).mem
        regs := initRegs r.val
        pids := DistState.programIds [p.val]
        undef := fun _ _ => 0
        numPids := fun ax => if ax = 0 then 2 else 1 } := by
    apply BlockState.ext
    · intros; rfl
    · intro dt sh nm; exact congrArg (fun c => c.regs dt sh nm) hctx
    · intros; rfl
    · intro reg off; exact congrArg (fun c => c.undef reg off) hctx
    · intro ax; exact congrArg (fun c => c.numPids ax) hctx
  rw [hvEq]
  unfold InitView initRegs
  refine ⟨by funext ax; cases ax <;> simp [DistState.programIds], by funext ax; cases ax <;> rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals
    change HasReg _ _ _ _ _
    have hreg : ∀ dt sh nm, ({ mem := (init.view (cta r p)).mem, regs := (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg default "ntokens" .int [] (Tile.scalar 1)) "N" .int [] (Tile.scalar 2)) "stride_m" .int [] (Tile.scalar 2)) "stride_n" .int [] (Tile.scalar 1)) "rank" .int [] (Tile.scalar (r.val : Int))) "num_ranks" .int [] (Tile.scalar 2)) "N_CHUNKS" .int [] (Tile.scalar 1)).regs, pids := DistState.programIds [p.val], undef := fun _ _ => 0, numPids := fun ax => if ax = 0 then 2 else 1 } : BlockState).regs dt sh nm =
      (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg default "ntokens" .int [] (Tile.scalar 1)) "N" .int [] (Tile.scalar 2)) "stride_m" .int [] (Tile.scalar 2)) "stride_n" .int [] (Tile.scalar 1)) "rank" .int [] (Tile.scalar (r.val : Int))) "num_ranks" .int [] (Tile.scalar 2)) "N_CHUNKS" .int [] (Tile.scalar 1)).regs dt sh nm := fun _ _ _ => rfl
    apply hasReg_of_regs_eq (fun dt' sh' => hreg dt' sh' _)
    repeat (first | exact hasReg_setReg_same .. | apply hasReg_setReg_ne _ (by decide))

private theorem view_mem_addr (σ : DistState) (r p : Fin 2) (reg : RegionName) (off : Nat) :
    (σ.view (cta r p)).mem reg off = σ.cell (ViewName.address (cta r p) reg off) := by
  have ha : (cta r p).cta? = some ⟨r.val, [p.val]⟩ := rfl
  have h := DistState.subView_mem_visible σ ha (ViewName.address (cta r p) reg off)
    (ViewName.visible_address (cta r p) reg off)
  simpa only [DistState.view_eq_subView, ViewName.name_address] using h

private theorem setView_cell_addr (σ : DistState) (r p : Fin 2) (b : BlockState) (reg : RegionName) (off : Nat) :
    (σ.setView (cta r p) b).cell (ViewName.address (cta r p) reg off) = b.mem reg off := by
  have ha : (cta r p).cta? = some ⟨r.val, [p.val]⟩ := rfl
  rw [DistState.setView_eq_setSubView,
      DistState.cell_setSubView_of_visible σ ha b _ (ViewName.visible_address (cta r p) reg off),
      ViewName.name_address]
  rfl

private theorem numRanks_setView (σ : DistState) (r p : Fin 2) (b : BlockState) :
    (σ.setView (cta r p) b).numRanks = σ.numRanks := rfl

private theorem viewAddr_plain (r p : Fin 2) (reg : RegionName) (off : Nat)
    (h : reg = "grouped_gemm_out_ptr" ∨ reg = "symm_reduce_buffer" ∨ reg = "symm_output_buffer") :
    ViewName.address (cta r p) reg off = ⟨.global r.val, reg, off⟩ := by
  rcases h with rfl | rfl | rfl <;> fin_cases r <;> fin_cases p <;> rfl

/-- Exact segment behavior of every active cut of `localCtaProgram r p` when `CutGuard` holds. -/
private theorem cut_segment_pure {r p : Fin 2} {pc : RepPC} {σ : DistState}
    (hact : activePC p pc = Bool.true) (hg : CutGuard r p pc (σ.view (cta r p)))
    (hpure : pc ≠ .localReduce ∧ pc ≠ .allreduce) :
    ∃ σ',
      ((localCtaProgram r p).segment pc).run σ = some σ' ∧
      ((localCtaProgram r p).segment pc).reads σ = ∅ ∧
      ((localCtaProgram r p).segment pc).writes σ = ∅ ∧
      CoreView r p (σ'.view (cta r p)) ∧
      (∀ q, σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ cta r p → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have hred := localCtaProgram_of_guard hact hg
  have hseg := Segment.ofStmts_footprintSound_of_cta (a := cta r p) (c := ⟨r.val, [p.val]⟩) rfl (fixedCode r p pc)
  have hcore_foot : ∃ b', stepStmts (fixedCode r p pc) (σ.view (cta r p)) = some b' ∧
      stmtsFoot (fixedCode r p pc) (σ.view (cta r p)) = (∅, ∅) ∧
      CoreView r p b' := by
    cases pc with
    | start =>
      obtain ⟨cut, hp, _, hcode, hcv, _⟩ := cut0_prepare r p (σ.view (cta r p)) hg
      have hrun : stepStmts (cut0Code r p) (σ.view (cta r p)) = some cut.evaluated.state := by
        rw [← hcode]; exact Cursor.prepare_code_runs hp rfl
      have hfp : (cut0Code r p).all pureStmt = Bool.true := by fin_cases r <;> fin_cases p <;> rfl'
      exact ⟨cut.evaluated.state, hrun, stmtsFoot_of_pure _ hfp _, hcv⟩
    | localReduce => exact False.elim (hpure.1 rfl)
    | preWait => exact ⟨σ.view (cta r p), by simp [fixedCode], by simp [fixedCode, stmtsFoot], hg⟩
    | afterPre =>
      fin_cases p
      · obtain ⟨cut, hp, _, hcode, hcv, _⟩ := cut3_p0_prepare r (σ.view (cta r 0)) hg
        have hrun : stepStmts (cutCodeOf k2AfterPre r 0) (σ.view (cta r 0)) = some cut.evaluated.state := by
          rw [← hcode]; exact Cursor.prepare_code_runs hp rfl
        have hfp : (cutCodeOf k2AfterPre r 0).all pureStmt = Bool.true := by fin_cases r <;> rfl'
        exact ⟨cut.evaluated.state, hrun, stmtsFoot_of_pure _ hfp _, hcv⟩
      · obtain ⟨cut, hp, _, hcode, hcv, _⟩ := cut3_p1_prepare r (σ.view (cta r 1)) hg
        have hrun : stepStmts (cutCodeOf k2AfterPre r 1) (σ.view (cta r 1)) = some cut.evaluated.state := by
          rw [← hcode]; exact Cursor.prepare_code_runs hp rfl
        have hfp : (cutCodeOf k2AfterPre r 1).all pureStmt = Bool.true := by fin_cases r <;> rfl'
        exact ⟨cut.evaluated.state, hrun, stmtsFoot_of_pure _ hfp _, hcv⟩
    | poll0 =>
      have hp0 : p = 0 := by simpa [activePC] using hact
      subst hp0
      obtain ⟨cut, hp, _, hcode, hcv, _⟩ := cut4_prepare r (σ.view (cta r 0)) hg
      have hrun : stepStmts (cutCodeOf k3Poll0 r 0) (σ.view (cta r 0)) = some cut.evaluated.state := by
        rw [← hcode]; exact Cursor.prepare_code_runs hp rfl
      have hfp : (cutCodeOf k3Poll0 r 0).all pureStmt = Bool.true := by fin_cases r <;> rfl'
      exact ⟨cut.evaluated.state, hrun, stmtsFoot_of_pure _ hfp _, hcv⟩
    | poll1 =>
      have hp0 : p = 0 := by simpa [activePC] using hact
      subst hp0
      obtain ⟨cut, hp, _, hcode, hcv, _⟩ := cut5_prepare r (σ.view (cta r 0)) hg
      have hrun : stepStmts (cutCodeOf k4Poll1 r 0) (σ.view (cta r 0)) = some cut.evaluated.state := by
        rw [← hcode]; exact Cursor.prepare_code_runs hp rfl
      have hfp : (cutCodeOf k4Poll1 r 0).all pureStmt = Bool.true := by fin_cases r <;> rfl'
      exact ⟨cut.evaluated.state, hrun, stmtsFoot_of_pure _ hfp _, hcv⟩
    | postArrive =>
      have hp0 : p = 0 := by simpa [activePC] using hact
      subst hp0
      obtain ⟨cut, hp, _, hcode, hcv, _⟩ := cut6_prepare r (σ.view (cta r 0)) hg
      have hrun : stepStmts (cutCodeOf k5PostArrive r 0) (σ.view (cta r 0)) = some cut.evaluated.state := by
        rw [← hcode]; exact Cursor.prepare_code_runs hp rfl
      have hfp : (cutCodeOf k5PostArrive r 0).all pureStmt = Bool.true := by fin_cases r <;> rfl'
      exact ⟨cut.evaluated.state, hrun, stmtsFoot_of_pure _ hfp _, hcv⟩
    | postWait => exact ⟨σ.view (cta r p), by simp [fixedCode], by simp [fixedCode, stmtsFoot], hg⟩
    | allreduce => exact False.elim (hpure.2 rfl)
  obtain ⟨b', hrunB, hfootB, hcv'⟩ := hcore_foot
  have hsegRun : (Segment.ofStmts (cta r p) (fixedCode r p pc)).run σ = some (σ.setView (cta r p) b') := by
    rw [Segment.ofStmts_run_view, hrunB]; rfl
  have hreadsE : (Segment.ofStmts (cta r p) (fixedCode r p pc)).reads σ = ∅ := by
    ext q; simp [Segment.ofStmts, hfootB]
  have hwritesE : (Segment.ofStmts (cta r p) (fixedCode r p pc)).writes σ = ∅ := by
    ext q; simp [Segment.ofStmts, hfootB]
  refine ⟨σ.setView (cta r p) b', by rw [hred.1, hsegRun], by rw [hred.2.1, hreadsE], by rw [hred.2.2.1, hwritesE], ?_, ?_, ?_, numRanks_setView ..⟩
  · rw [DistState.view_setView_after_stepStmts (c := ⟨r.val, [p.val]⟩) rfl σ _ hrunB]; exact hcv'
  · intro q; exact hseg.frame σ _ hsegRun q (by rw [hwritesE]; exact Set.notMem_empty q)
  · intro a hne; exact DistState.sameLocal_setView_ne σ hne b'

private theorem cut_segment_localReduce {r p : Fin 2} {σ : DistState} {x0 x1 : ℝ}
    (hg : CoreView r p (σ.view (cta r p)))
    (h0 : σ.cell (gemmCell r.val 0 p.val) = .of .bf16 (some x0))
    (h1 : σ.cell (gemmCell r.val 1 p.val) = .of .bf16 (some x1)) :
    ∃ σ',
      ((localCtaProgram r p).segment .localReduce).run σ = some σ' ∧
      ((localCtaProgram r p).segment .localReduce).reads σ = {gemmCell r.val 0 p.val, gemmCell r.val 1 p.val} ∧
      ((localCtaProgram r p).segment .localReduce).writes σ = {reduceCell r.val p.val} ∧
      CoreView r p (σ'.view (cta r p)) ∧
      σ'.cell (reduceCell r.val p.val) = .of .bf16 (some (x0 + x1)) ∧
      (∀ q, q ≠ reduceCell r.val p.val → σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ cta r p → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have hred := localCtaProgram_of_guard (r := r) (p := p) (pc := .localReduce) (σ := σ) rfl hg
  have hrunB := cut1_stepStmts r p (σ.view (cta r p)) hg
  have hfootB := cut1_foot r p (σ.view (cta r p)) hg
  have hseg := Segment.ofStmts_footprintSound_of_cta (a := cta r p) (c := ⟨r.val, [p.val]⟩) rfl cut1Code
  have hsegRun : (Segment.ofStmts (cta r p) cut1Code).run σ = some (σ.setView (cta r p) (cut1End r p (σ.view (cta r p)))) := by
    rw [Segment.ofStmts_run_view, hrunB]; rfl
  have hreads : (Segment.ofStmts (cta r p) cut1Code).reads σ = {gemmCell r.val 0 p.val, gemmCell r.val 1 p.val} := by
    ext q
    simp only [Segment.ofStmts, hfootB, Set.mem_setOf_eq, Set.mem_insert_iff, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨reg, off⟩, hmem, rfl⟩
      rcases hmem with hmem | hmem <;> cases hmem
      · left; rw [viewAddr_plain r p _ _ (Or.inl rfl)]; simp [gemmCell]
      · right; rw [viewAddr_plain r p _ _ (Or.inl rfl)]; simp [gemmCell]
    · rintro (rfl | rfl)
      · exact ⟨("grouped_gemm_out_ptr", p.val), Or.inl rfl, by rw [viewAddr_plain r p _ _ (Or.inl rfl)]; simp [gemmCell]⟩
      · exact ⟨("grouped_gemm_out_ptr", 2 + p.val), Or.inr rfl, by rw [viewAddr_plain r p _ _ (Or.inl rfl)]; simp [gemmCell]⟩
  have hwrites : (Segment.ofStmts (cta r p) cut1Code).writes σ = {reduceCell r.val p.val} := by
    ext q
    simp only [Segment.ofStmts, hfootB, Set.mem_setOf_eq, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨reg, off⟩, hmem, rfl⟩
      cases hmem; rw [viewAddr_plain r p _ _ (Or.inr (Or.inl rfl))]; rfl
    · rintro rfl
      exact ⟨("symm_reduce_buffer", p.val), rfl, by rw [viewAddr_plain r p _ _ (Or.inr (Or.inl rfl))]; rfl⟩
  have hm0 : (σ.view (cta r p)).mem "grouped_gemm_out_ptr" p.val = .of .bf16 (some x0) := by
    rw [view_mem_addr, viewAddr_plain r p _ _ (Or.inl rfl)]; simpa [gemmCell] using h0
  have hm1 : (σ.view (cta r p)).mem "grouped_gemm_out_ptr" (2 + p.val) = .of .bf16 (some x1) := by
    rw [view_mem_addr, viewAddr_plain r p _ _ (Or.inl rfl)]; simpa [gemmCell] using h1
  refine ⟨σ.setView (cta r p) (cut1End r p (σ.view (cta r p))),
    by simpa [fixedCode] using hred.1.trans hsegRun,
    by simpa [fixedCode] using hred.2.1.trans hreads,
    by simpa [fixedCode] using hred.2.2.1.trans hwrites,
    ?_, ?_, ?_, fun a hne => DistState.sameLocal_setView_ne σ hne _, numRanks_setView ..⟩
  · rw [DistState.view_setView_after_stepStmts (c := ⟨r.val, [p.val]⟩) rfl σ _ hrunB]
    exact cut1End_coreView r p (σ.view (cta r p))
  · have haddr : ViewName.address (cta r p) "symm_reduce_buffer" p.val = reduceCell r.val p.val := by
      rw [viewAddr_plain r p _ _ (Or.inr (Or.inl rfl))]; rfl
    rw [← haddr, setView_cell_addr, cut1End_mem]
    simp [localVal_of_reals hm0 hm1]
  · intro q hne
    exact hseg.frame σ _ hsegRun q (by rw [hwrites]; exact hne)

private theorem cut_segment_allreduce {r p : Fin 2} {σ : DistState} {u0 u1 : ℝ}
    (hg : CoreView r p (σ.view (cta r p)))
    (h0 : σ.cell (reduceCell 0 p.val) = .of .bf16 (some u0))
    (h1 : σ.cell (reduceCell 1 p.val) = .of .bf16 (some u1)) :
    ∃ σ',
      ((localCtaProgram r p).segment .allreduce).run σ = some σ' ∧
      ((localCtaProgram r p).segment .allreduce).reads σ = {reduceCell 0 p.val, reduceCell 1 p.val} ∧
      ((localCtaProgram r p).segment .allreduce).writes σ = {outCell r.val p.val} ∧
      σ'.cell (outCell r.val p.val) = .of .bf16 (some (u0 + u1)) ∧
      (∀ q, q ≠ outCell r.val p.val → σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ cta r p → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have hred := localCtaProgram_of_guard (r := r) (p := p) (pc := .allreduce) (σ := σ) rfl hg
  have hrunB := cut8_stepStmts r p (σ.view (cta r p)) hg
  have hfootB := cut8_foot r p (σ.view (cta r p)) hg
  have hseg := Segment.ofStmts_footprintSound_of_cta (a := cta r p) (c := ⟨r.val, [p.val]⟩) rfl (cut8Code r p)
  have hsegRun : (Segment.ofStmts (cta r p) (cut8Code r p)).run σ = some (σ.setView (cta r p) (cut8End r p (σ.view (cta r p)))) := by
    rw [Segment.ofStmts_run_view, hrunB]; rfl
  have hreads : (Segment.ofStmts (cta r p) (cut8Code r p)).reads σ = {reduceCell 0 p.val, reduceCell 1 p.val} := by
    ext q
    simp only [Segment.ofStmts, hfootB, Set.mem_setOf_eq, Set.mem_insert_iff, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨reg, off⟩, hmem, rfl⟩
      rcases hmem with hmem | hmem <;> cases hmem
      · left; exact viewAddr_symmReduce r p 0
      · right; exact viewAddr_symmReduce r p 1
    · rintro (rfl | rfl)
      · exact ⟨(symmReduceName r 0, p.val), Or.inl rfl, viewAddr_symmReduce r p 0⟩
      · exact ⟨(symmReduceName r 1, p.val), Or.inr rfl, viewAddr_symmReduce r p 1⟩
  have hwrites : (Segment.ofStmts (cta r p) (cut8Code r p)).writes σ = {outCell r.val p.val} := by
    ext q
    simp only [Segment.ofStmts, hfootB, Set.mem_setOf_eq, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨reg, off⟩, hmem, rfl⟩
      cases hmem; rw [viewAddr_plain r p _ _ (Or.inr (Or.inr rfl))]; rfl
    · rintro rfl
      exact ⟨("symm_output_buffer", p.val), rfl, by rw [viewAddr_plain r p _ _ (Or.inr (Or.inr rfl))]; rfl⟩
  have hm0 : (σ.view (cta r p)).mem (symmReduceName r 0) p.val = .of .bf16 (some u0) := by
    rw [view_mem_addr, viewAddr_symmReduce r p 0]; exact h0
  have hm1 : (σ.view (cta r p)).mem (symmReduceName r 1) p.val = .of .bf16 (some u1) := by
    rw [view_mem_addr, viewAddr_symmReduce r p 1]; exact h1
  refine ⟨σ.setView (cta r p) (cut8End r p (σ.view (cta r p))),
    by simpa [fixedCode] using hred.1.trans hsegRun,
    by simpa [fixedCode] using hred.2.1.trans hreads,
    by simpa [fixedCode] using hred.2.2.1.trans hwrites,
    ?_, ?_, fun a hne => DistState.sameLocal_setView_ne σ hne _, numRanks_setView ..⟩
  · have haddr : ViewName.address (cta r p) "symm_output_buffer" p.val = outCell r.val p.val := by
      rw [viewAddr_plain r p _ _ (Or.inr (Or.inr rfl))]; rfl
    rw [← haddr, setView_cell_addr, cut8End_mem]
    simp [allreduceVal_of_reals hm0 hm1]
  · intro q hne
    exact hseg.frame σ _ hsegRun q (by rw [hwrites]; exact hne)

/-- Stage cursor for CTA `(r, p)` at monotone stage `st ∈ 0..17`.
`p = 1` jumps directly from stage 6 (`afterPre`) to stage 13 (`gBumpGrid` phase-2 arrive),
aligning both CTAs' barrier phases cleanly. -/
private def expectedCursor (r p : Fin 2) : Nat → Option (Cursor RepPC)
  | 0 => some (.ready .start)
  | 1 => some (.waiting ((gWaitGemm r).head.emission (cta r p)) [] (fun _ => .localReduce))
  | 2 => some (.ready .localReduce)
  | 3 => some (.waiting ((gBumpGrid r).head.emission (cta r p)) [] (fun _ => .preWait))
  | 4 => some (.ready .preWait)
  | 5 => some (.waiting ((gWaitGrid r 2).head.emission (cta r p)) [] (fun _ => .afterPre))
  | 6 => some (.ready .afterPre)
  | 7 => some (.waiting ((gStoreTopk r).head.emission (cta r 0)) [] (fun _ => .poll0))
  | 8 => some (.ready .poll0)
  | 9 => some (.waiting ((gPollTopk 0).head.emission (cta r 0)) [] (fun _ => .poll1))
  | 10 => some (.ready .poll1)
  | 11 => some (.waiting ((gPollTopk 1).head.emission (cta r 0)) [] (fun _ => .postArrive))
  | 12 => some (.ready .postArrive)
  | 13 => some (.waiting ((gBumpGrid r).head.emission (cta r p)) [] (fun _ => .postWait))
  | 14 => some (.ready .postWait)
  | 15 => some (.waiting ((gWaitGrid r 4).head.emission (cta r p)) [] (fun _ => .allreduce))
  | 16 => some (.ready .allreduce)
  | _ => none

private def arrCount (st : Nat) : Nat :=
  if 14 ≤ st then 2 else if 4 ≤ st then 1 else 0

private def nextStage (p : Fin 2) (st : Nat) : Nat :=
  if p = 1 ∧ st = 6 then 13 else st + 1

private def validStage (p : Fin 2) (st : Nat) : Prop :=
  st ≤ 17 ∧ (p = 1 → ¬ (7 ≤ st ∧ st ≤ 12))

/-- Count of arrivals of `who` on `gridBar r` in the prefix `h.take n`. -/
private def gridArrAt (h : History) (n : Nat) (r p : Fin 2) : Nat :=
  ((h.take n).filterMap Occurrence.event?).countP
    (fun ae => decide (ae.1 = cta r p ∧ ae.2.bump? = some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩))

private theorem gridArrAt_append_of_le (h : History) (z : Occurrence) (n : Nat) (r p : Fin 2)
    (hle : n ≤ h.length) :
    gridArrAt (h ++ [z]) n r p = gridArrAt h n r p := by
  simp only [gridArrAt, List.take_append_of_le_length hle]

private theorem gridArrAt_full_append (h : History) (z : Occurrence) (r p : Fin 2) :
    gridArrAt (h ++ [z]) (h.length + 1) r p =
      gridArrAt h h.length r p +
        match z.event? with
        | some ae => if ae.1 = cta r p ∧ ae.2.bump? = some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ then 1 else 0
        | none => 0 := by
  have h1 : (h ++ [z]).take (h.length + 1) = h ++ [z] := by
    rw [List.take_of_length_le]; simp
  have h2 : h.take h.length = h := List.take_length
  simp only [gridArrAt, h1, h2, List.filterMap_append, List.countP_append]
  cases hz : z.event? with
  | none => simp [List.filterMap, hz]
  | some ae =>
    simp only [List.filterMap, hz, List.countP_cons, List.countP_nil]
    by_cases hc : ae.1 = cta r p ∧ ae.2.bump? = some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ <;> simp [hc]

private theorem counter_value_append_one (init : Counter → Nat) (tr : Trace) (e : Agent × Event) (c : Counter) :
    Counter.value init (tr ++ [e]) c =
      match e.2.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount else Counter.value init tr c
      | none => Counter.value init tr c := by
  simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil]
  cases e.2.bump? <;> rfl

private theorem not_inFlight_of_noInit {h : History}
    (hni : ∀ x ∈ h, ∀ a t, x.event? ≠ some (a, .initiate t)) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, hpos, _⟩
  have hzero : (h.filterMap Occurrence.event?).countP (fun x => x.2 = .initiate t) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae
    obtain ⟨x, hx, heq⟩ := List.mem_filterMap.mp hae
    simp only [decide_eq_true_eq]
    intro hev
    exact hni x hx ae.1 t (by rw [heq, ← hev])
  simp [Transfer.pending, hzero] at hpos

/-- Classification of every memory access recorded in `s.history`. -/
private inductive AccessClassified (stage : Fin 2 → Fin 2 → Nat)
    (iLocal iPub iAll : Fin 2 → Fin 2 → Nat)
    (idx : Nat) (q : Addr) (k : AccessKind) (m : Mode) : Prop where
  | gemmDone (r : Fin 2) (hq : q = gemmDoneCell r.val) (hk : k = .load) (hm : m = .atomic .gpu .acquire)
  | gemmData (r c p : Fin 2) (hq : q = gemmCell r.val c.val p.val) (hk : k = .load) (hm : m = .plain)
  | topkDone (r : Fin 2) (hq : q = topkDoneCell r.val)
      (h : (k = .store ∧ m = .atomic .sys .release ∧ idx = iPub r 0 ∧ 8 ≤ stage r 0) ∨
           (k = .load ∧ m = .atomic .sys .acquire))
  | reduceBuf (r p : Fin 2) (hq : q = reduceCell r.val p.val)
      (h : (k = .store ∧ m = .plain ∧ idx = iLocal r p ∧ 3 ≤ stage r p) ∨
           (∃ r' : Fin 2, k = .load ∧ m = .plain ∧ idx = iAll r' p ∧ stage r' p = 17))
  | outBuf (r p : Fin 2) (hq : q = outCell r.val p.val)
      (hk : k = .store) (hm : m = .plain) (hi : idx = iAll r p) (hst : stage r p = 17)

/-- Ghost stage and history-index tables for `RepInvAt`. -/
private structure RepGhost where
  stage : Fin 2 → Fin 2 → Nat
  iLocal : Fin 2 → Fin 2 → Nat
  iArr1 : Fin 2 → Fin 2 → Nat
  iWait1 : Fin 2 → Fin 2 → Nat
  iPub : Fin 2 → Fin 2 → Nat
  iPoll : Fin 2 → Fin 2 → Nat
  iArr2 : Fin 2 → Fin 2 → Nat
  iWait2 : Fin 2 → Fin 2 → Nat
  iAll : Fin 2 → Fin 2 → Nat

/-- Complete reachable-state invariant for `repairedLocalLaunch w` from `ValidInit inp init`
at explicit ghost state `g`. -/
private structure RepInvAt (w : CellWrites) (inp : Inputs) (init : DistState) (s : Config RepPC) (g : RepGhost) : Prop where
  valid : ∀ r p, validStage p (g.stage r p)
  pcAt : ∀ r p, s.pc (cta r p) = expectedCursor r p (g.stage r p)
  dom : ∀ a, s.pc a ≠ none → ∃ r p : Fin 2, a = cta r p
  pending : s.pending = []
  noInit : ∀ x ∈ s.history, ∀ a t, x.event? ≠ some (a, .initiate t)
  histOwner : ∀ x ∈ s.history, ∃ r p : Fin 2, x.program? = some (cta r p) ∧ x.owner = cta r p
  view0 : ∀ r p, g.stage r p = 0 → InitView r p (s.mem.view (cta r p))
  viewCore : ∀ r p, 1 ≤ g.stage r p → g.stage r p ≤ 16 → CoreView r p (s.mem.view (cta r p))
  gemmDone : ∀ r : Fin 2, s.mem.cell (gemmDoneCell r.val) = .of .nat 1
  gemmData : ∀ r k c : Fin 2, s.mem.cell (gemmCell r.val k.val c.val) = .of .bf16 (some (inp r k c))
  topkDone : ∀ r : Fin 2, s.mem.cell (topkDoneCell r.val) = .of .nat (if 8 ≤ g.stage r 0 then 1 else 0)
  reduceBuf : ∀ r p : Fin 2, 3 ≤ g.stage r p → s.mem.cell (reduceCell r.val p.val) = .of .bf16 (some (inp r 0 p + inp r 1 p))
  outBuf : ∀ r p : Fin 2, g.stage r p = 17 → s.mem.cell (outCell r.val p.val) = .of .bf16 (some (expectedOutput inp r p))
  frame : ∀ q, ¬ ConsumerWritten q → s.mem.cell q = init.cell q
  arrTotal : ∀ r p : Fin 2, gridArrAt s.history s.history.length r p = arrCount (g.stage r p)
  gridVal : ∀ r : Fin 2, Counter.value (repairedLocalLaunch w).initialCount s.trace (gridBar r) = arrCount (g.stage r 0) + arrCount (g.stage r 1)
  gridBumps : ∀ x ∈ s.history, ∀ ae b, x.event? = some ae → ae.2.bump? = some b → ∀ r : Fin 2, b.counter = gridBar r →
    ∃ p : Fin 2, ae = (cta r p, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
  localWit : ∀ r p : Fin 2, 3 ≤ g.stage r p →
    g.iLocal r p < s.history.length ∧
    s.history[g.iLocal r p]? = some (.segment (cta r p) {gemmCell r.val 0 p.val, gemmCell r.val 1 p.val} {reduceCell r.val p.val})
  arr1Wit : ∀ r p : Fin 2, 4 ≤ g.stage r p →
    g.iLocal r p < g.iArr1 r p ∧ g.iArr1 r p < s.history.length ∧
    s.history[g.iArr1 r p]? = some (.issued (cta r p) ((gBumpGrid r).head.emission (cta r p))) ∧
    gridArrAt s.history (g.iArr1 r p + 1) r p = 1
  wait1Wit : ∀ r p : Fin 2, 6 ≤ g.stage r p →
    g.iArr1 r p < g.iWait1 r p ∧ g.iWait1 r p < s.history.length ∧
    s.history[g.iWait1 r p]? = some (.issued (cta r p) ((gWaitGrid r 2).head.emission (cta r p))) ∧
    (∀ q : Fin 2, 4 ≤ g.stage r q ∧ g.iArr1 r q < g.iWait1 r p ∧ 1 ≤ gridArrAt s.history (g.iWait1 r p) r q)
  pubWit : ∀ r : Fin 2, 8 ≤ g.stage r 0 →
    g.iWait1 r 0 < g.iPub r 0 ∧ g.iPub r 0 < s.history.length ∧
    s.history[g.iPub r 0]? = some (.issued (cta r 0) ((gStoreTopk r).head.emission (cta r 0)))
  pollWit : ∀ r target : Fin 2, (target = 0 → 10 ≤ g.stage r 0) → (target = 1 → 12 ≤ g.stage r 0) →
    8 ≤ g.stage target 0 ∧ g.iPub target 0 < g.iPoll r target ∧ g.iPoll r target < s.history.length ∧
    s.history[g.iPoll r target]? = some (.issued (cta r 0) ((gPollTopk target).head.emission (cta r 0)))
  arr2Wit : ∀ r p : Fin 2, 14 ≤ g.stage r p →
    g.iWait1 r p < g.iArr2 r p ∧ g.iArr2 r p < s.history.length ∧
    (p = 0 → g.iPoll r 0 < g.iArr2 r 0 ∧ g.iPoll r 1 < g.iArr2 r 0) ∧
    s.history[g.iArr2 r p]? = some (.issued (cta r p) ((gBumpGrid r).head.emission (cta r p))) ∧
    gridArrAt s.history (g.iArr2 r p + 1) r p = 2
  wait2Wit : ∀ r p : Fin 2, 16 ≤ g.stage r p →
    g.iArr2 r p < g.iWait2 r p ∧ g.iWait2 r p < s.history.length ∧
    s.history[g.iWait2 r p]? = some (.issued (cta r p) ((gWaitGrid r 4).head.emission (cta r p))) ∧
    (∀ q : Fin 2, 14 ≤ g.stage r q ∧ g.iArr2 r q < g.iWait2 r p ∧ 2 ≤ gridArrAt s.history (g.iWait2 r p) r q)
  allWit : ∀ r p : Fin 2, g.stage r p = 17 →
    g.iWait2 r p < g.iAll r p ∧ g.iAll r p < s.history.length ∧
    s.history[g.iAll r p]? = some (.segment (cta r p) {reduceCell 0 p.val, reduceCell 1 p.val} {outCell r.val p.val})
  accessCls : ∀ idx x q k m, s.history[idx]? = some x → x.access q k m →
    AccessClassified g.stage g.iLocal g.iPub g.iAll idx q k m


private def RepInv (w : CellWrites) (inp : Inputs) (init : DistState) (s : Config RepPC) : Prop :=
  ∃ g : RepGhost, RepInvAt w inp init s g
private def initGhost : RepGhost where
  stage _ _ := 0
  iLocal _ _ := 0
  iArr1 _ _ := 0
  iWait1 _ _ := 0
  iPub _ _ := 0
  iPoll _ _ := 0
  iArr2 _ _ := 0
  iWait2 _ _ := 0
  iAll _ _ := 0

private theorem repInvAt_init {w : CellWrites} {inp : Inputs} {init : DistState}
    (hv : ValidInit inp init) : RepInvAt w inp init ((repairedLocalLaunch w).initial init) initGhost where
  valid _ _ := ⟨by simp [initGhost], by intro _ h; simp [initGhost] at h⟩
  pcAt r p := by simp [Launch.initial, localLaunch_start_cta, expectedCursor, initGhost]
  dom a ha := by
    have hsome : ((repairedLocalLaunch w).start a).isSome := by
      simp only [Launch.initial] at ha
      cases hs : (repairedLocalLaunch w).start a <;> simp [hs] at ha ⊢
    exact (localLaunch_start_iff w a).mp hsome
  pending := rfl
  noInit _ hx := by simp [Launch.initial] at hx
  histOwner _ hx := by simp [Launch.initial] at hx
  view0 r p _ := initView_of_validInit hv r p
  viewCore _ _ h _ := by simp [initGhost] at h
  gemmDone r := hv.2.2.1 r
  gemmData r k c := hv.2.2.2.2 r k c
  topkDone r := by simpa [initGhost] using hv.2.2.2.1 r
  reduceBuf _ _ h := by simp [initGhost] at h
  outBuf _ _ h := by simp [initGhost] at h
  frame _ _ := rfl
  arrTotal _ _ := rfl
  gridVal r := by fin_cases r <;> rfl
  gridBumps _ hx := by simp [Launch.initial] at hx
  localWit _ _ h := by simp [initGhost] at h
  arr1Wit _ _ h := by simp [initGhost] at h
  wait1Wit _ _ h := by simp [initGhost] at h
  pubWit _ h := by simp [initGhost] at h
  pollWit _ target h0 h1 := by
    fin_cases target
    · have := h0 rfl; simp [initGhost] at this
    · have := h1 rfl; simp [initGhost] at this
  arr2Wit _ _ h := by simp [initGhost] at h
  wait2Wit _ _ h := by simp [initGhost] at h
  allWit _ _ h := by simp [initGhost] at h
  accessCls _ _ _ _ _ hx := by simp [Launch.initial] at hx

private theorem getElem?_append_old {α : Type} {l : List α} {x : α} {i : Nat} (hi : i < l.length) :
    (l ++ [x])[i]? = l[i]? := by
  rw [List.getElem?_append_left hi]

private theorem getElem?_append_last {α : Type} (l : List α) (x : α) :
    (l ++ [x])[l.length]? = some x := by
  rw [List.getElem?_append_right (Nat.le_refl _)]
  simp

private theorem cell_ne_of_region {q1 q2 : Addr} (h : q1.region ≠ q2.region) : q1 ≠ q2 :=
  fun heq => h (congrArg Addr.region heq)

private theorem consumerWritten_reduce (r p : Fin 2) : ConsumerWritten (reduceCell r.val p.val) :=
  Or.inl ⟨r, p, rfl⟩

private theorem consumerWritten_topk (r : Fin 2) : ConsumerWritten (topkDoneCell r.val) :=
  Or.inr (Or.inl ⟨r, rfl⟩)

private theorem consumerWritten_out (r p : Fin 2) : ConsumerWritten (outCell r.val p.val) :=
  Or.inr (Or.inr ⟨r, p, rfl⟩)

private theorem accessCls_weaken_bound {stage stage' : Fin 2 → Fin 2 → Nat}
    {iLocal iPub iAll iLocal' iPub' iAll' : Fin 2 → Fin 2 → Nat} {idx q k m}
    (hmono : ∀ r p, stage r p ≤ stage' r p)
    (hle17 : ∀ r p, stage' r p ≤ 17)
    (hL : ∀ r p, 3 ≤ stage r p → iLocal' r p = iLocal r p)
    (hP : ∀ r, 8 ≤ stage r 0 → iPub' r 0 = iPub r 0)
    (hA : ∀ r p, stage r p = 17 → iAll' r p = iAll r p)
    (h : AccessClassified stage iLocal iPub iAll idx q k m) :
    AccessClassified stage' iLocal' iPub' iAll' idx q k m := by
  cases h with
  | gemmDone r hq hk hm => exact .gemmDone r hq hk hm
  | gemmData r c p hq hk hm => exact .gemmData r c p hq hk hm
  | topkDone r hq h3 =>
    refine .topkDone r hq ?_
    rcases h3 with ⟨hk, hm, hi, hst⟩ | hld
    · exact Or.inl ⟨hk, hm, hi.trans (hP r hst).symm, Nat.le_trans hst (hmono r 0)⟩
    · exact Or.inr hld
  | reduceBuf r p hq h4 =>
    refine .reduceBuf r p hq ?_
    rcases h4 with ⟨hk, hm, hi, hst⟩ | ⟨r', hk, hm, hi, hst⟩
    · exact Or.inl ⟨hk, hm, hi.trans (hL r p hst).symm, Nat.le_trans hst (hmono r p)⟩
    · have h1 := hmono r' p; have h2 := hle17 r' p
      exact Or.inr ⟨r', hk, hm, hi.trans (hA r' p hst).symm, by omega⟩
  | outBuf r p hq hk hm hi hst =>
    have h1 := hmono r p; have h2 := hle17 r p
    exact .outBuf r p hq hk hm (hi.trans (hA r p hst).symm) (by omega)

@[simp] private def upd2 {α : Type} (f : Fin 2 → Fin 2 → α) (r p : Fin 2) (v : α) : Fin 2 → Fin 2 → α :=
  fun r' p' => if r' = r ∧ p' = p then v else f r' p'

@[simp] private theorem upd2_self {α : Type} (f : Fin 2 → Fin 2 → α) (r p : Fin 2) (v : α) :
    upd2 f r p v r p = v := by simp [upd2]

@[simp] private theorem upd2_ne {α : Type} (f : Fin 2 → Fin 2 → α) {r p r' p' : Fin 2} (v : α)
    (hne : ¬ (r' = r ∧ p' = p)) : upd2 f r p v r' p' = f r' p' := by simp [upd2, hne]

private def segNextStage (p : Fin 2) : RepPC → Nat
  | .start => 1 | .localReduce => 3 | .preWait => 5
  | .afterPre => if p = 0 then 7 else 13
  | .poll0 => 9 | .poll1 => 11 | .postArrive => 13 | .postWait => 15 | .allreduce => 17

private theorem stage_pc_eq {r p : Fin 2} {st : Nat} {pc : RepPC}
    (hv : validStage p st) (heq : expectedCursor r p st = some (.ready pc)) :
    (st = 0 ∧ pc = .start) ∨ (st = 2 ∧ pc = .localReduce) ∨ (st = 4 ∧ pc = .preWait) ∨
    (st = 6 ∧ pc = .afterPre) ∨ (st = 8 ∧ p = 0 ∧ pc = .poll0) ∨
    (st = 10 ∧ p = 0 ∧ pc = .poll1) ∨ (st = 12 ∧ p = 0 ∧ pc = .postArrive) ∨
    (st = 14 ∧ pc = .postWait) ∨ (st = 16 ∧ pc = .allreduce) := by
  have hp1 := hv.2
  match st with
  | 0 | 2 | 4 | 6 | 14 | 16 => simp [expectedCursor] at heq; simp [heq]
  | 8 | 10 | 12 =>
    have hp0 : p = 0 := by fin_cases p; rfl; exact False.elim (hp1 rfl ⟨by omega, by omega⟩)
    simp [expectedCursor] at heq; simp [hp0, heq]
  | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | _ + 17 => simp [expectedCursor] at heq

private theorem stage_wait_eq {r p : Fin 2} {st : Nat} {h t k}
    (hv : validStage p st) (heq : expectedCursor r p st = some (.waiting h t k)) :
    st = 1 ∨ st = 3 ∨ st = 5 ∨ (st = 7 ∧ p = 0) ∨ (st = 9 ∧ p = 0) ∨
    (st = 11 ∧ p = 0) ∨ st = 13 ∨ st = 15 := by
  have hp1 := hv.2
  match st with
  | 1 | 3 | 5 | 13 | 15 => simp
  | 7 | 9 | 11 =>
    have hp0 : p = 0 := by fin_cases p; rfl; exact False.elim (hp1 rfl ⟨by omega, by omega⟩)
    simp [hp0]
  | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | _ + 17 => simp [expectedCursor] at heq

set_option maxHeartbeats 1200000 in
private theorem repInvAt_step {w : CellWrites} {inp : Inputs} {init : DistState}
    {s u : Config RepPC} {ch : Choice} {g : RepGhost}
    (hi : RepInvAt w inp init s g) (st : step (repairedLocalLaunch w) s ch u) :
    ∃ g', RepInvAt w inp init u g' ∧
      (∀ r p, g.stage r p ≤ g'.stage r p) ∧ (∃ r p, g.stage r p < g'.stage r p) := by
  cases st with
  | @deliver pre post o b old outstanding =>
    rw [hi.pending] at outstanding; simp at outstanding
  | @segment a pc seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨r, p, rfl⟩ := hi.dom a (by simp [atPC])
    have hpcCur := hi.pcAt r p
    rw [atPC] at hpcCur
    have hstCases := stage_pc_eq (hi.valid r p) hpcCur.symm
    have hcurPC : activePC p pc = Bool.true ∧ CutGuard r p pc (s.mem.view (cta r p)) := by
      rcases hstCases with ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ |
        ⟨hst, hp0, rfl⟩ | ⟨hst, hp0, rfl⟩ | ⟨hst, hp0, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩
      · exact ⟨rfl, hi.view0 r p hst⟩
      all_goals try subst hp0
      all_goals exact ⟨rfl, hi.viewCore r _ (by omega) (by omega)⟩
    have hnx := (localCtaProgram_of_guard hcurPC.1 hcurPC.2).2.2.2
    rw [← localLaunch_program_cta w r p] at hnx
    have htr : ({ mem := mem, history := s.history ++ [.segment (cta r p) (((repairedLocalLaunch w).program (cta r p)).segment pc |>.reads s.mem) (((repairedLocalLaunch w).program (cta r p)).segment pc |>.writes s.mem)], pending := s.pending } : Machine).trace = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    let st' := upd2 g.stage r p (nextStage p (g.stage r p))
    let iL' := if pc = .localReduce then upd2 g.iLocal r p s.history.length else g.iLocal
    let iA' := if pc = .allreduce then upd2 g.iAll r p s.history.length else g.iAll
    have hstNext : nextStage p (g.stage r p) = segNextStage p pc := by
      rcases hstCases with ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ |
        ⟨hst, hp0, rfl⟩ | ⟨hst, hp0, rfl⟩ | ⟨hst, hp0, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩
      · simp [nextStage, segNextStage, hst]
      · simp [nextStage, segNextStage, hst]
      · simp [nextStage, segNextStage, hst]
      · by_cases hp0 : p = 0
        · subst hp0; simp [nextStage, segNextStage, hst]
        · have hp1 : p = 1 := fin2_eq_one_of_ne_zero hp0; subst hp1; simp [nextStage, segNextStage, hst]
      · subst hp0; simp [nextStage, segNextStage, hst]
      · subst hp0; simp [nextStage, segNextStage, hst]
      · subst hp0; simp [nextStage, segNextStage, hst]
      · simp [nextStage, segNextStage, hst]
      · simp [nextStage, segNextStage, hst]
    have hmono : ∀ r' p', g.stage r' p' ≤ st' r' p' := by
      intro r' p'
      by_cases h : r' = r ∧ p' = p
      · rcases h with ⟨rfl, rfl⟩; simp only [st', upd2_self, nextStage]; split <;> omega
      · simp only [st', upd2_ne _ _ h]; exact Nat.le_refl _
    have hval' : ∀ r' p', validStage p' (st' r' p') := by
      intro r' p'
      by_cases h : r' = r ∧ p' = p
      · rcases h with ⟨rfl, rfl⟩
        simp only [st', upd2_self, hstNext]
        cases pc with
        | start | localReduce | preWait | postWait | allreduce =>
          exact ⟨by simp [segNextStage], fun _ h => by simp [segNextStage] at h⟩
        | afterPre =>
          by_cases hp0 : p' = 0
          · subst hp0; exact ⟨by simp [segNextStage], fun h => by cases h⟩
          · have hp1 : p' = 1 := fin2_eq_one_of_ne_zero hp0; subst hp1
            exact ⟨by simp [segNextStage], fun _ h => by simp [segNextStage] at h⟩
        | poll0 | poll1 | postArrive =>
          have hp0 : p' = 0 := by simpa [activePC] using hcurPC.1
          subst hp0; exact ⟨by simp [segNextStage], fun h => by cases h⟩
      · simp only [st', upd2_ne _ _ h]; exact hi.valid r' p'
    have hle17 : ∀ r' p', st' r' p' ≤ 17 := fun r' p' => (hval' r' p').1
    have harrEq : ∀ r' p', arrCount (st' r' p') = arrCount (g.stage r' p') := by
      intro r' p'
      by_cases h : r' = r ∧ p' = p
      · rcases h with ⟨rfl, rfl⟩
        simp only [st', upd2_self]
        rcases hstCases with ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ |
          ⟨hst, hp0, rfl⟩ | ⟨hst, hp0, rfl⟩ | ⟨hst, hp0, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩
        · simp [hst, nextStage, arrCount]
        · simp [hst, nextStage, arrCount]
        · simp [hst, nextStage, arrCount]
        · by_cases hp0 : p' = 0
          · subst hp0; simp [hst, nextStage, arrCount]
          · have hp1 : p' = 1 := fin2_eq_one_of_ne_zero hp0; subst hp1; simp [hst, nextStage, arrCount]
        · subst hp0; simp [hst, nextStage, arrCount]
        · subst hp0; simp [hst, nextStage, arrCount]
        · subst hp0; simp [hst, nextStage, arrCount]
        · simp [hst, nextStage, arrCount]
        · simp [hst, nextStage, arrCount]
      · simp only [st', upd2_ne _ _ h]
    have htopEq : ∀ r', (8 ≤ st' r' 0) ↔ (8 ≤ g.stage r' 0) := by
      intro r'
      by_cases h : r' = r ∧ (0 : Fin 2) = p
      · rcases h with ⟨rfl, h0⟩; subst h0
        simp only [st', upd2_self]
        rcases hstCases with ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ |
          ⟨hst, _, rfl⟩ | ⟨hst, _, rfl⟩ | ⟨hst, _, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ <;>
          simp [hst, nextStage]
      · simp only [st', upd2_ne _ _ h]
    have hpcUpd : ∀ r' p',
        Function.update s.pc (cta r p) (((repairedLocalLaunch w).program (cta r p)).next pc s.mem).cursor (cta r' p') =
          expectedCursor r' p' (st' r' p') := by
      intro r' p'
      by_cases h : r' = r ∧ p' = p
      · rcases h with ⟨rfl, rfl⟩
        simp only [Function.update_self, hnx, st', upd2_self, hstNext]
        cases pc with
        | start | localReduce | preWait | postWait | allreduce => rfl
        | afterPre =>
          by_cases hp0 : p' = 0
          · subst hp0; rfl
          · have hp1 : p' = 1 := fin2_eq_one_of_ne_zero hp0; subst hp1; rfl
        | poll0 | poll1 | postArrive =>
          have hp0 : p' = 0 := by simpa [activePC] using hcurPC.1
          subst hp0; rfl
      · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
        simp only [Function.update_of_ne hne, st', upd2_ne _ _ h]; exact hi.pcAt r' p'
    -- Compute exact memory/view/reads/writes/accessCls according to the 3 segment kinds:
    -- (1) localReduce, (2) allreduce, (3) pure cuts.
    have hsegProps :
        (∀ r' p', st' r' p' = 0 → InitView r' p' (mem.view (cta r' p'))) ∧
        (∀ r' p', 1 ≤ st' r' p' → st' r' p' ≤ 16 → CoreView r' p' (mem.view (cta r' p'))) ∧
        (∀ r' : Fin 2, mem.cell (gemmDoneCell r'.val) = .of .nat 1) ∧
        (∀ r' k c : Fin 2, mem.cell (gemmCell r'.val k.val c.val) = .of .bf16 (some (inp r' k c))) ∧
        (∀ r' : Fin 2, mem.cell (topkDoneCell r'.val) = .of .nat (if 8 ≤ st' r' 0 then 1 else 0)) ∧
        (∀ r' p' : Fin 2, 3 ≤ st' r' p' → mem.cell (reduceCell r'.val p'.val) = .of .bf16 (some (inp r' 0 p' + inp r' 1 p'))) ∧
        (∀ r' p' : Fin 2, st' r' p' = 17 → mem.cell (outCell r'.val p'.val) = .of .bf16 (some (expectedOutput inp r' p'))) ∧
        (∀ q, ¬ ConsumerWritten q → mem.cell q = init.cell q) ∧
        (∀ r' p' : Fin 2, 3 ≤ st' r' p' →
          iL' r' p' < s.history.length + 1 ∧
          (s.history ++ [.segment (cta r p) (((repairedLocalLaunch w).program (cta r p)).segment pc |>.reads s.mem) (((repairedLocalLaunch w).program (cta r p)).segment pc |>.writes s.mem)])[iL' r' p']? =
            some (.segment (cta r' p') {gemmCell r'.val 0 p'.val, gemmCell r'.val 1 p'.val} {reduceCell r'.val p'.val})) ∧
        (∀ r' p' : Fin 2, st' r' p' = 17 →
          g.iWait2 r' p' < iA' r' p' ∧ iA' r' p' < s.history.length + 1 ∧
          (s.history ++ [.segment (cta r p) (((repairedLocalLaunch w).program (cta r p)).segment pc |>.reads s.mem) (((repairedLocalLaunch w).program (cta r p)).segment pc |>.writes s.mem)])[iA' r' p']? =
            some (.segment (cta r' p') {reduceCell 0 p'.val, reduceCell 1 p'.val} {outCell r'.val p'.val})) ∧
        (∀ q k m, (Occurrence.segment (cta r p) (((repairedLocalLaunch w).program (cta r p)).segment pc |>.reads s.mem) (((repairedLocalLaunch w).program (cta r p)).segment pc |>.writes s.mem)).access q k m →
          AccessClassified st' iL' g.iPub iA' s.history.length q k m) := by
      rw [localLaunch_program_cta] at success ⊢
      by_cases hloc : pc = .localReduce
      · subst hloc
        have hst2 : g.stage r p = 2 := by
          rcases hstCases with ⟨_, h⟩ | ⟨hst, _⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> try cases h
          exact hst
        obtain ⟨σ', hrun, hreads, hwrites, hcv', hredCell, hframe', hlocOther, _⟩ :=
          cut_segment_localReduce hcurPC.2 (hi.gemmData r 0 p) (hi.gemmData r 1 p)
        rw [hrun] at success; cases success
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
        · intro r' p' h0
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨rfl, rfl⟩; simp [st', hstNext, segNextStage] at h0
          · simp only [st', upd2_ne _ _ h] at h0
            exact (cutGuard_of_sameLocal (r := r') (p := p') (pc := .start) (hlocOther _ (fun heq => h (cta_inj heq)))).mp (hi.view0 r' p' h0)
        · intro r' p' hlo hhi
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨rfl, rfl⟩; exact hcv'
          · simp only [st', upd2_ne _ _ h] at hlo hhi
            exact (cutGuard_of_sameLocal (r := r') (p := p') (pc := .localReduce) (hlocOther _ (fun heq => h (cta_inj heq)))).mp (hi.viewCore r' p' hlo hhi)
        · intro r'; rw [hframe' _ (cell_ne_of_region (by simp [gemmDoneCell, reduceCell]))]; exact hi.gemmDone r'
        · intro r' k c; rw [hframe' _ (cell_ne_of_region (by simp [gemmCell, reduceCell]))]; exact hi.gemmData r' k c
        · intro r'; rw [hframe' _ (cell_ne_of_region (by simp [topkDoneCell, reduceCell])), hi.topkDone r']; simp [htopEq r']
        · intro r' p' h3
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨rfl, rfl⟩; exact hredCell
          · simp only [st', upd2_ne _ _ h] at h3
            have hne : reduceCell r'.val p'.val ≠ reduceCell r.val p.val := by
              intro heq; apply h; fin_cases r <;> fin_cases p <;> fin_cases r' <;> fin_cases p' <;> simp [reduceCell] at heq ⊢
            rw [hframe' _ hne]; exact hi.reduceBuf r' p' h3
        · intro r' p' h17
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨rfl, rfl⟩; simp [st', hstNext, segNextStage] at h17
          · simp only [st', upd2_ne _ _ h] at h17
            rw [hframe' _ (cell_ne_of_region (by simp [outCell, reduceCell]))]; exact hi.outBuf r' p' h17
        · intro q hnw
          rw [hframe' q (fun heq => hnw (heq ▸ consumerWritten_reduce r p))]; exact hi.frame q hnw
        · intro r' p' h3
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨rfl, rfl⟩
            simp only [iL', ↓reduceIte, upd2_self, hreads, hwrites]
            exact ⟨Nat.lt_succ_self _, getElem?_append_last ..⟩
          · simp only [st', upd2_ne _ _ h] at h3
            simp only [iL', ↓reduceIte, upd2_ne _ _ h]
            obtain ⟨hlt, hget⟩ := hi.localWit r' p' h3
            exact ⟨Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hget⟩
        · intro r' p' h17
          by_cases h : r' = r ∧ p' = p
          · rcases h with ⟨rfl, rfl⟩; simp [st', hstNext, segNextStage] at h17
          · simp only [st', upd2_ne _ _ h] at h17
            simp only [iA', show (RepPC.localReduce = .allreduce) ↔ False by decide, ↓reduceIte]
            obtain ⟨hw, hlt, hget⟩ := hi.allWit r' p' h17
            exact ⟨hw, Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hget⟩
        · intro q k m hacc
          cases k <;> cases m <;> simp only [Occurrence.access] at hacc
          · rw [hreads] at hacc
            rcases hacc with rfl | rfl
            · exact .gemmData r 0 p rfl rfl rfl
            · exact .gemmData r 1 p rfl rfl rfl
          · rw [hwrites] at hacc
            rcases hacc with rfl
            exact .reduceBuf r p rfl (Or.inl ⟨rfl, rfl, by simp [iL'], by simp [st', hstNext, segNextStage]⟩)
      · by_cases hall : pc = .allreduce
        · subst hall
          have hst16 : g.stage r p = 16 := by
            rcases hstCases with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, h⟩ | ⟨hst, _⟩ <;> try cases h
            exact hst
          -- Prove both ranks already completed localReduce (stage ≥ 3) via wait2Wit → arr2Wit → wait1Wit → pollWit → pubWit!
          have hredBoth : ∀ r0 : Fin 2, 3 ≤ g.stage r0 p := by
            intro r0
            have hw2 := hi.wait2Wit r p (by omega)
            by_cases hrr : r0 = r
            · subst hrr; omega
            · have hq0 := (hw2.2.2.2 0).1
              have hpoll := hi.pollWit r r0 (fun h0 => by omega) (fun h1 => by omega)
              have hpub := hpoll.1
              have hw1 := (hi.wait1Wit r0 0 (by omega)).2.2.2 p
              omega
          obtain ⟨σ', hrun, hreads, hwrites, houtCell, hframe', hlocOther, _⟩ :=
            cut_segment_allreduce hcurPC.2 (hi.reduceBuf 0 p (hredBoth 0)) (hi.reduceBuf 1 p (hredBoth 1))
          rw [hrun] at success; cases success
          refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro r' p' h0
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨rfl, rfl⟩; simp [st', hstNext, segNextStage] at h0
            · simp only [st', upd2_ne _ _ h] at h0
              exact (cutGuard_of_sameLocal (r := r') (p := p') (pc := .start) (hlocOther _ (fun heq => h (cta_inj heq)))).mp (hi.view0 r' p' h0)
          · intro r' p' hlo hhi
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨rfl, rfl⟩; simp [st', hstNext, segNextStage] at hhi
            · simp only [st', upd2_ne _ _ h] at hlo hhi
              exact (cutGuard_of_sameLocal (r := r') (p := p') (pc := .localReduce) (hlocOther _ (fun heq => h (cta_inj heq)))).mp (hi.viewCore r' p' hlo hhi)
          · intro r'; rw [hframe' _ (cell_ne_of_region (by simp [gemmDoneCell, outCell]))]; exact hi.gemmDone r'
          · intro r' k c; rw [hframe' _ (cell_ne_of_region (by simp [gemmCell, outCell]))]; exact hi.gemmData r' k c
          · intro r'; rw [hframe' _ (cell_ne_of_region (by simp [topkDoneCell, outCell])), hi.topkDone r']; simp [htopEq r']
          · intro r' p' h3
            rw [hframe' _ (cell_ne_of_region (by simp [reduceCell, outCell]))]
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨rfl, rfl⟩; exact hi.reduceBuf r' p' (by omega)
            · simp only [st', upd2_ne _ _ h] at h3; exact hi.reduceBuf r' p' h3
          · intro r' p' h17
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨rfl, rfl⟩; rw [expectedOutput_eq]; exact houtCell
            · simp only [st', upd2_ne _ _ h] at h17
              have hne : outCell r'.val p'.val ≠ outCell r.val p.val := by
                intro heq; apply h; fin_cases r <;> fin_cases p <;> fin_cases r' <;> fin_cases p' <;> simp [outCell] at heq ⊢
              rw [hframe' _ hne]; exact hi.outBuf r' p' h17
          · intro q hnw
            rw [hframe' q (fun heq => hnw (heq ▸ consumerWritten_out r p))]; exact hi.frame q hnw
          · intro r' p' h3
            simp only [iL', show (RepPC.allreduce = .localReduce) ↔ False by decide, ↓reduceIte]
            have h3' : 3 ≤ g.stage r' p' := by
              by_cases h : r' = r ∧ p' = p
              · rcases h with ⟨rfl, rfl⟩; omega
              · simp only [st', upd2_ne _ _ h] at h3; exact h3
            obtain ⟨hlt, hget⟩ := hi.localWit r' p' h3'
            exact ⟨Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hget⟩
          · intro r' p' h17
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨rfl, rfl⟩
              simp only [iA', ↓reduceIte, upd2_self, hreads, hwrites]
              exact ⟨(hi.wait2Wit r' p' (by omega)).2.1, Nat.lt_succ_self _, getElem?_append_last ..⟩
            · simp only [st', upd2_ne _ _ h] at h17
              simp only [iA', ↓reduceIte, upd2_ne _ _ h]
              obtain ⟨hw, hlt, hget⟩ := hi.allWit r' p' h17
              exact ⟨hw, Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hget⟩
          · intro q k m hacc
            cases k <;> cases m <;> simp only [Occurrence.access] at hacc
            · rw [hreads] at hacc
              rcases hacc with rfl | rfl
              · exact .reduceBuf 0 p rfl (Or.inr ⟨r, rfl, rfl, by simp [iA'], by simp [st', hstNext, segNextStage]⟩)
              · exact .reduceBuf 1 p rfl (Or.inr ⟨r, rfl, rfl, by simp [iA'], by simp [st', hstNext, segNextStage]⟩)
            · rw [hwrites] at hacc
              rcases hacc with rfl
              exact .outBuf r p rfl rfl rfl (by simp [iA']) (by simp [st', hstNext, segNextStage])
        · -- Pure cuts: start, preWait, afterPre, poll0, poll1, postArrive, postWait
          obtain ⟨σ', hrun, hreads, hwrites, hcv', hcellEq, hlocOther, _⟩ :=
            cut_segment_pure hcurPC.1 hcurPC.2 ⟨hloc, hall⟩
          rw [hrun] at success; cases success
          have hst3 : ∀ r' p', 3 ≤ st' r' p' → 3 ≤ g.stage r' p' := by
            intro r' p' h3
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨rfl, rfl⟩; simp only [st', upd2_self, hstNext] at h3
              rcases hstCases with ⟨hst, rfl⟩ | ⟨_, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ |
                ⟨hst, _, rfl⟩ | ⟨hst, _, rfl⟩ | ⟨hst, _, rfl⟩ | ⟨hst, rfl⟩ | ⟨_, rfl⟩
              · simp [segNextStage] at h3
              · exact False.elim (hloc rfl)
              all_goals try exact False.elim (hall rfl)
              all_goals omega
            · simp only [st', upd2_ne _ _ h] at h3; exact h3
          have hst17 : ∀ r' p', st' r' p' = 17 → g.stage r' p' = 17 := by
            intro r' p' h17
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨rfl, rfl⟩; simp only [st', upd2_self, hstNext] at h17
              cases pc with
              | allreduce => exact False.elim (hall rfl)
              | afterPre => by_cases hp0 : p' = 0 <;> simp [segNextStage, hp0] at h17
              | _ => simp [segNextStage] at h17
            · simp only [st', upd2_ne _ _ h] at h17; exact h17
          refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro r' p' h0
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨rfl, rfl⟩; simp [st', nextStage] at h0; split at h0 <;> omega
            · simp only [st', upd2_ne _ _ h] at h0
              exact (cutGuard_of_sameLocal (r := r') (p := p') (pc := .start) (hlocOther _ (fun heq => h (cta_inj heq)))).mp (hi.view0 r' p' h0)
          · intro r' p' hlo hhi
            by_cases h : r' = r ∧ p' = p
            · rcases h with ⟨rfl, rfl⟩; exact hcv'
            · simp only [st', upd2_ne _ _ h] at hlo hhi
              exact (cutGuard_of_sameLocal (r := r') (p := p') (pc := .localReduce) (hlocOther _ (fun heq => h (cta_inj heq)))).mp (hi.viewCore r' p' hlo hhi)
          · intro r'; rw [hcellEq]; exact hi.gemmDone r'
          · intro r' k c; rw [hcellEq]; exact hi.gemmData r' k c
          · intro r'; rw [hcellEq, hi.topkDone r']; simp [htopEq r']
          · intro r' p' h3; rw [hcellEq]; exact hi.reduceBuf r' p' (hst3 r' p' h3)
          · intro r' p' h17; rw [hcellEq]; exact hi.outBuf r' p' (hst17 r' p' h17)
          · intro q hnw; rw [hcellEq]; exact hi.frame q hnw
          · intro r' p' h3
            simp only [iL', hloc, ↓reduceIte]
            obtain ⟨hlt, hget⟩ := hi.localWit r' p' (hst3 r' p' h3)
            exact ⟨Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hget⟩
          · intro r' p' h17
            simp only [iA', hall, ↓reduceIte]
            obtain ⟨hw, hlt, hget⟩ := hi.allWit r' p' (hst17 r' p' h17)
            exact ⟨hw, Nat.lt_succ_of_lt hlt, by rw [getElem?_append_old hlt]; exact hget⟩
          · intro q k m hacc
            cases k <;> cases m <;> simp only [Occurrence.access, hreads, hwrites] at hacc
            all_goals exact False.elim hacc
    -- Assemble RepInv for the segment step!
    obtain ⟨hv0, hvC, hgD, hgData, htop, hred, hout, hfr, hlocW, hallW, hnewAcc⟩ := hsegProps
    have hstBound4 : ∀ r' p', 4 ≤ st' r' p' → 4 ≤ g.stage r' p' := fun r' p' h => by
      have := harrEq r' p'; unfold arrCount at this
      by_cases h14 : 14 ≤ st' r' p' <;> by_cases h4 : 4 ≤ g.stage r' p' <;> simp [h14, h, h4] at this <;> try omega
      split at this <;> omega
    have hstBound6 : ∀ r' p', 6 ≤ st' r' p' → 6 ≤ g.stage r' p' := by
      intro r' p' h6
      by_cases h : r' = r ∧ p' = p
      · rcases h with ⟨rfl, rfl⟩
        simp only [st', upd2_self] at h6
        rcases hstCases with ⟨hst, _⟩ | ⟨hst, _⟩ | ⟨hst, _⟩ | ⟨hst, _⟩ |
          ⟨hst, _, _⟩ | ⟨hst, _, _⟩ | ⟨hst, _, _⟩ | ⟨hst, _⟩ | ⟨hst, _⟩ <;>
          simp [hst, nextStage] at h6 ⊢ <;> omega
      · simp only [st', upd2_ne _ _ h] at h6; exact h6
    have hstBound10 : ∀ r' target : Fin 2, (target = 0 → 10 ≤ st' r' 0) → (target = 1 → 12 ≤ st' r' 0) →
        (target = 0 → 10 ≤ g.stage r' 0) ∧ (target = 1 → 12 ≤ g.stage r' 0) := by
      intro r' target h0 h1
      by_cases h : r' = r ∧ (0 : Fin 2) = p
      · rcases h with ⟨rfl, hp0⟩; subst hp0
        simp only [st', upd2_self] at h0 h1
        rcases hstCases with ⟨hst, _⟩ | ⟨hst, _⟩ | ⟨hst, _⟩ | ⟨hst, _⟩ |
          ⟨hst, _, _⟩ | ⟨hst, _, _⟩ | ⟨hst, _, _⟩ | ⟨hst, _⟩ | ⟨hst, _⟩ <;>
          simp [hst, nextStage] at h0 h1 ⊢
        all_goals try exact ⟨h0, h1⟩
        all_goals try exact ⟨fun _ => by omega, h1⟩
        all_goals try exact ⟨fun _ => by omega, fun ht => absurd (h1 ht) (by omega)⟩
        all_goals try exact ⟨fun _ => by omega, fun _ => by omega⟩
        all_goals try exact fun ht => absurd (h1 ht) (by omega)
        all_goals exact ⟨fun ht => absurd (h0 ht) (by omega), fun ht => absurd (h1 ht) (by omega)⟩
      · simp only [st', upd2_ne _ _ h] at h0 h1; exact ⟨h0, h1⟩
    have hstBound14 : ∀ r' p', 14 ≤ st' r' p' → 14 ≤ g.stage r' p' := fun r' p' h => by
      have := harrEq r' p'; unfold arrCount at this
      by_cases h14 : 14 ≤ g.stage r' p'
      · exact h14
      · simp [h, h14] at this; split at this <;> omega
    have hstBound16 : ∀ r' p', 16 ≤ st' r' p' → 16 ≤ g.stage r' p' := by
      intro r' p' h16
      by_cases h : r' = r ∧ p' = p
      · rcases h with ⟨rfl, rfl⟩
        simp only [st', upd2_self] at h16
        rcases hstCases with ⟨hst, _⟩ | ⟨hst, _⟩ | ⟨hst, _⟩ | ⟨hst, _⟩ |
          ⟨hst, _, _⟩ | ⟨hst, _, _⟩ | ⟨hst, _, _⟩ | ⟨hst, _⟩ | ⟨hst, _⟩ <;>
          simp [hst, nextStage] at h16 ⊢ <;> try omega
        split at h16 <;> omega
      · simp only [st', upd2_ne _ _ h] at h16; exact h16
    have hiL_old : ∀ r' p', 3 ≤ g.stage r' p' → iL' r' p' = g.iLocal r' p' := by
      intro r' p' h3
      by_cases hloc : pc = .localReduce
      · subst hloc
        have hst2 : g.stage r p = 2 := by
          rcases hstCases with ⟨_, h⟩ | ⟨hst, _⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> try cases h
          exact hst
        have hne : ¬ (r' = r ∧ p' = p) := fun ⟨hr, hp⟩ => by subst hr; subst hp; omega
        simp [iL', hne]
      · simp [iL', hloc]
    have hiA_old : ∀ r' p', g.stage r' p' = 17 → iA' r' p' = g.iAll r' p' := by
      intro r' p' h17
      by_cases hall : pc = .allreduce
      · subst hall
        have hst16 : g.stage r p = 16 := by
          rcases hstCases with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, h⟩ | ⟨hst, _⟩ <;> try cases h
          exact hst
        have hne : ¬ (r' = r ∧ p' = p) := fun ⟨hr, hp⟩ => by subst hr; subst hp; omega
        simp [iA', hne]
      · simp [iA', hall]
    refine ⟨⟨st', iL', g.iArr1, g.iWait1, g.iPub, g.iPoll, g.iArr2, g.iWait2, iA'⟩, {
      valid := hval', pcAt := hpcUpd,
      dom := fun b hb => by
        by_cases hba : b = cta r p
        · subst hba; exact ⟨r, p, rfl⟩
        · simp only [Function.update_of_ne hba] at hb; exact hi.dom b hb,
      pending := hi.pending,
      noInit := fun x hx => by
        rcases List.mem_append.mp hx with hx | hx
        · exact hi.noInit x hx
        · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?],
      histOwner := fun x hx => by
        rcases List.mem_append.mp hx with hx | hx
        · exact hi.histOwner x hx
        · rw [List.mem_singleton] at hx; subst hx; exact ⟨r, p, rfl, rfl⟩,
      view0 := hv0, viewCore := hvC, gemmDone := hgD, gemmData := hgData,
      topkDone := htop, reduceBuf := hred, outBuf := hout, frame := hfr,
      arrTotal := fun r' p' => by
        rw [List.length_append, List.length_singleton, gridArrAt_full_append]
        simp [Occurrence.event?, hi.arrTotal r' p', harrEq r' p'],
      gridVal := fun r' => by
        change Counter.value (repairedLocalLaunch w).initialCount _ (gridBar r') = _
        rw [htr, hi.gridVal r', harrEq r' 0, harrEq r' 1],
      gridBumps := fun x hx ae b hev => by
        rcases List.mem_append.mp hx with hx | hx
        · exact hi.gridBumps x hx ae b hev
        · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?] at hev,
      localWit := fun r' p' h3 => by
        simpa [List.length_append] using hlocW r' p' h3,
      arr1Wit := fun r' p' h4 => by
        dsimp only at h4 ⊢
        have h4' := hstBound4 r' p' h4
        obtain ⟨h1, h2, h3, h5⟩ := hi.arr1Wit r' p' h4'
        refine ⟨by rw [hiL_old r' p' (by omega)]; exact h1, by simp; omega,
          by rw [getElem?_append_old h2]; exact h3,
          by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩,
      wait1Wit := fun r' p' h6 => by
        dsimp only at h6 ⊢
        have h6' := hstBound6 r' p' h6
        obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' h6'
        refine ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, fun q => ?_⟩
        obtain ⟨hq1, hq2, hq3⟩ := h4 q
        exact ⟨Nat.le_trans hq1 (hmono r' q), hq2, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩,
      pubWit := fun r' h8 => by
        dsimp only at h8 ⊢
        have h8' := (htopEq r').mp h8
        obtain ⟨h1, h2, h3⟩ := hi.pubWit r' h8'
        exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
      pollWit := fun r' target h0 h1 => by
        dsimp only at h0 h1 ⊢
        obtain ⟨h0', h1'⟩ := hstBound10 r' target h0 h1
        obtain ⟨hp, hlt1, hlt2, hget⟩ := hi.pollWit r' target h0' h1'
        exact ⟨Nat.le_trans hp (hmono target 0), hlt1, by simp; omega, by rw [getElem?_append_old hlt2]; exact hget⟩,
      arr2Wit := fun r' p' h14 => by
        dsimp only at h14 ⊢
        have h14' := hstBound14 r' p' h14
        obtain ⟨h1, h2, h3, h4, h5⟩ := hi.arr2Wit r' p' h14'
        exact ⟨h1, by simp; omega, h3, by rw [getElem?_append_old h2]; exact h4,
          by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩,
      wait2Wit := fun r' p' h16 => by
        dsimp only at h16 ⊢
        have h16' := hstBound16 r' p' h16
        obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' h16'
        refine ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, fun q => ?_⟩
        obtain ⟨hq1, hq2, hq3⟩ := h4 q
        exact ⟨Nat.le_trans hq1 (hmono r' q), hq2, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩,
      allWit := fun r' p' h17 => by
        simpa [List.length_append] using hallW r' p' h17,
      accessCls := fun idx x q k m hget hacc => by
        by_cases hlt : idx < s.history.length
        · rw [getElem?_append_old hlt] at hget
          exact accessCls_weaken_bound hmono hle17 hiL_old (fun _ _ => rfl) hiA_old (hi.accessCls idx x q k m hget hacc)
        · have hidx : idx = s.history.length := by
            have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
          subst hidx
          rw [getElem?_append_last] at hget; cases hget
          exact hnewAcc q k m hacc
    }, hmono, ⟨r, p, by simp only [st', upd2_self, nextStage]; split <;> omega⟩⟩
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨r, p, rfl⟩ := hi.dom a (by simp [atPC])
    have hpcCur := hi.pcAt r p
    rw [atPC] at hpcCur
    have hstCases := stage_wait_eq (hi.valid r p) hpcCur.symm
    have htNil : t = [] := by
      rcases hstCases with hst | hst | hst | ⟨hst, _⟩ | ⟨hst, _⟩ | ⟨hst, _⟩ | hst | hst <;>
        simp [expectedCursor, hst] at hpcCur <;> exact hpcCur.2.1
    subst htNil
    obtain ⟨mem', pend', v, hf, rfl⟩ := fireGroup_singleton events
    let st' := upd2 g.stage r p (g.stage r p + 1)
    have hmono : ∀ r' p', g.stage r' p' ≤ st' r' p' := fun r' p' => by
      by_cases h : r' = r ∧ p' = p
      · rcases h with ⟨rfl, rfl⟩; simp [st']
      · simp [st', h]
    have hval' : ∀ r' p', validStage p' (st' r' p') := fun r' p' => by
      by_cases h : r' = r ∧ p' = p
      · rcases h with ⟨rfl, rfl⟩
        rcases hstCases with hst | hst | hst | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | hst | hst <;>
          simp [st', hst, validStage] <;> try omega
        all_goals intro _ h; omega
      · simp only [st', upd2_ne _ _ h]; exact hi.valid r' p'
    have hle17 : ∀ r' p', st' r' p' ≤ 17 := fun r' p' => (hval' r' p').1
    -- Case-split on the 8 firing stages!
    have htr : ({ mem := mem', history := s.history ++ [.issued (cta r p) h], pending := pend' } : Machine).trace =
        s.trace ++ [(cta r p, h.event)] := by
      have hact : h.actor = cta r p := by
        rcases hstCases with hst | hst | hst | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | hst | hst <;>
          simp [expectedCursor, hst] at hpcCur <;> rw [hpcCur.1] <;> rfl
      simp [Machine.trace, List.filterMap_append, Occurrence.event?, hact]
    have hpcUpd : ∀ r' p',
        Function.update s.pc (cta r p) (some (.ready (k vs))) (cta r' p') = expectedCursor r' p' (st' r' p') := by
      intro r' p'
      by_cases h : r' = r ∧ p' = p
      · rcases h with ⟨rfl, rfl⟩
        simp only [Function.update_self, st', upd2_self]
        rcases hstCases with hst | hst | hst | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | hst | hst <;>
          simp [expectedCursor, hst] at hpcCur ⊢ <;> rw [hpcCur.2]
      · have hne : cta r' p' ≠ cta r p := fun heq => h (cta_inj heq)
        simp only [Function.update_of_ne hne, st', upd2_ne _ _ h]; exact hi.pcAt r' p'
    have hstEq17 : ∀ r' p', st' r' p' = 17 → g.stage r' p' = 17 := fun r' p' h17 => by
      by_cases h : r' = r ∧ p' = p
      · rcases h with ⟨rfl, rfl⟩
        rcases hstCases with hst | hst | hst | ⟨hst, _⟩ | ⟨hst, _⟩ | ⟨hst, _⟩ | hst | hst <;>
          simp [st', hst] at h17
      · simp only [st', upd2_ne _ _ h] at h17; exact h17
    have hstGe3 : ∀ r' p', 3 ≤ st' r' p' → 3 ≤ g.stage r' p' := fun r' p' h3 => by
      by_cases h : r' = r ∧ p' = p
      · rcases h with ⟨rfl, rfl⟩
        rcases hstCases with hst | hst | hst | ⟨hst, _⟩ | ⟨hst, _⟩ | ⟨hst, _⟩ | hst | hst <;>
          simp [st', hst] at h3 ⊢ <;> omega
      · simp only [st', upd2_ne _ _ h] at h3; exact h3
    have hstZero : ∀ r' p', st' r' p' = 0 → g.stage r' p' = 0 := fun r' p' h0 => by
      by_cases h : r' = r ∧ p' = p
      · rcases h with ⟨rfl, rfl⟩; simp [st'] at h0
      · simp only [st', upd2_ne _ _ h] at h0; exact h0
    have hstCore : ∀ r' p', 1 ≤ st' r' p' → st' r' p' ≤ 16 → 1 ≤ g.stage r' p' ∧ g.stage r' p' ≤ 16 := fun r' p' hlo hhi => by
      by_cases h : r' = r ∧ p' = p
      · rcases h with ⟨rfl, rfl⟩
        rcases hstCases with hst | hst | hst | ⟨hst, _⟩ | ⟨hst, _⟩ | ⟨hst, _⟩ | hst | hst <;>
          simp [st', hst] at hlo hhi ⊢ <;> omega
      · simp only [st', upd2_ne _ _ h] at hlo hhi; exact ⟨hlo, hhi⟩
    -- Helper to discharge the 8 concrete fire cases cleanly:
    rcases hstCases with hst | hst | hst | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | hst | hst
    · -- Stage 1: wait gemm_done_flag_ptr == 1
      simp only [expectedCursor, hst, Option.some.injEq, Cursor.waiting.injEq] at hpcCur
      obtain ⟨rfl, _, _⟩ := hpcCur
      cases hf with
      | wait _ _ _ _ _ _ _ _ =>
        refine ⟨⟨st', g.iLocal, g.iArr1, g.iWait1, g.iPub, g.iPoll, g.iArr2, g.iWait2, g.iAll⟩, {
          valid := hval', pcAt := hpcUpd,
          dom := fun b hb => by by_cases hba : b = cta r p; subst hba; exact ⟨r, p, rfl⟩; simp only [Function.update_of_ne hba] at hb; exact hi.dom b hb,
          pending := hi.pending,
          noInit := fun x hx => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.noInit x hx
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gWaitGemm, SiteEvent.emission],
          histOwner := fun x hx => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.histOwner x hx
            · rw [List.mem_singleton] at hx; subst hx; exact ⟨r, p, rfl, rfl⟩,
          view0 := fun r' p' h0 => hi.view0 r' p' (hstZero r' p' h0),
          viewCore := fun r' p' hlo hhi => hi.viewCore r' p' (hstCore r' p' hlo hhi).1 (hstCore r' p' hlo hhi).2,
          gemmDone := hi.gemmDone, gemmData := hi.gemmData,
          topkDone := fun r' => by
            dsimp only at *
            rw [hi.topkDone r']; congr 2; by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst],
          reduceBuf := fun r' p' h3 => hi.reduceBuf r' p' (hstGe3 r' p' h3),
          outBuf := fun r' p' h17 => hi.outBuf r' p' (hstEq17 r' p' h17),
          frame := hi.frame,
          arrTotal := fun r' p' => by
            dsimp only at *
            rw [List.length_append, List.length_singleton, gridArrAt_full_append, hi.arrTotal r' p']
            simp [Occurrence.event?, gWaitGemm, SiteEvent.emission, Event.bump?]
            by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst, arrCount],
          gridVal := fun r' => by
            dsimp only at *
            change Counter.value (repairedLocalLaunch w).initialCount _ (gridBar r') = _
            rw [htr, counter_value_append_one]
            simp only [gWaitGemm, SiteEvent.emission, Event.bump?, hi.gridVal r']
            have ha0 : arrCount (st' r' 0) = arrCount (g.stage r' 0) := by
              by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst, arrCount]
            have ha1 : arrCount (st' r' 1) = arrCount (g.stage r' 1) := by
              by_cases h' : r' = r ∧ (1 : Fin 2) = p <;> simp [st', h', hst, arrCount]
            rw [ha0, ha1],
          gridBumps := fun x hx ae b hev hb => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.gridBumps x hx ae b hev hb
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gWaitGemm, SiteEvent.emission] at hev; subst hev; simp [Event.bump?] at hb,
          localWit := fun r' p' h3 => by
            dsimp only at *
            obtain ⟨hlt, hget⟩ := hi.localWit r' p' (hstGe3 r' p' h3)
            exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hget⟩,
          arr1Wit := fun r' p' h4 => by
            dsimp only at *
            have h4' : 4 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst] at h4 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h5⟩ := hi.arr1Wit r' p' h4'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩,
          wait1Wit := fun r' p' h6 => by
            dsimp only at *
            have h6' : 6 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst] at h6 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' h6'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, fun q =>
              let ⟨hq1, hq2, hq3⟩ := h4 q
              ⟨Nat.le_trans hq1 (hmono r' q), hq2, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩⟩,
          pubWit := fun r' h8 => by
            dsimp only at *
            have h8' : 8 ≤ g.stage r' 0 := by by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst] at h8 ⊢ <;> omega
            obtain ⟨h1, h2, h3⟩ := hi.pubWit r' h8'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
          pollWit := fun r' target h0 h1 => by
            dsimp only at *
            have h0' : target = 0 → 10 ≤ g.stage r' 0 := fun ht => by
              have := h0 ht; by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst] at this ⊢ <;> omega
            have h1' : target = 1 → 12 ≤ g.stage r' 0 := fun ht => by
              have := h1 ht; by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst] at this ⊢ <;> omega
            obtain ⟨hp, hlt1, hlt2, hget⟩ := hi.pollWit r' target h0' h1'
            exact ⟨Nat.le_trans hp (hmono target 0), hlt1, by simp; omega, by rw [getElem?_append_old hlt2]; exact hget⟩,
          arr2Wit := fun r' p' h14 => by
            dsimp only at *
            have h14' : 14 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst] at h14 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4, h5⟩ := hi.arr2Wit r' p' h14'
            exact ⟨h1, by simp; omega, h3, by rw [getElem?_append_old h2]; exact h4, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩,
          wait2Wit := fun r' p' h16 => by
            dsimp only at *
            have h16' : 16 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst] at h16 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' h16'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, fun q =>
              let ⟨hq1, hq2, hq3⟩ := h4 q
              ⟨Nat.le_trans hq1 (hmono r' q), hq2, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩⟩,
          allWit := fun r' p' h17 => by
            dsimp only at *
            obtain ⟨h1, h2, h3⟩ := hi.allWit r' p' (hstEq17 r' p' h17)
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
          accessCls := fun idx x q k m hget hacc => by
            by_cases hlt : idx < s.history.length
            · rw [getElem?_append_old hlt] at hget
              exact accessCls_weaken_bound hmono hle17 (fun _ _ _ => rfl) (fun _ _ => rfl) (fun _ _ _ => rfl) (hi.accessCls idx x q k m hget hacc)
            · have hidx : idx = s.history.length := by have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
              subst hidx; rw [getElem?_append_last] at hget; cases hget
              simp [Occurrence.access, gWaitGemm, SiteEvent.emission, Event.accesses] at hacc
              obtain ⟨rfl, rfl, rfl⟩ := hacc
              exact .gemmDone r rfl rfl rfl
        }, hmono, ⟨r, p, by simp [st']⟩⟩
    · -- Stage 3: phase-1 barrier arrive (bump gridBar r +1 gpu/release)
      simp only [expectedCursor, hst, Option.some.injEq, Cursor.waiting.injEq] at hpcCur
      obtain ⟨rfl, _, _⟩ := hpcCur
      cases hf with
      | bump _ _ _ _ =>
        let iArr1' := upd2 g.iArr1 r p s.history.length
        refine ⟨⟨st', g.iLocal, iArr1', g.iWait1, g.iPub, g.iPoll, g.iArr2, g.iWait2, g.iAll⟩, {
          valid := hval', pcAt := hpcUpd,
          dom := fun b hb => by by_cases hba : b = cta r p; subst hba; exact ⟨r, p, rfl⟩; simp only [Function.update_of_ne hba] at hb; exact hi.dom b hb,
          pending := hi.pending,
          noInit := fun x hx => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.noInit x hx
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gBumpGrid, SiteEvent.emission],
          histOwner := fun x hx => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.histOwner x hx
            · rw [List.mem_singleton] at hx; subst hx; exact ⟨r, p, rfl, rfl⟩,
          view0 := fun r' p' h0 => hi.view0 r' p' (hstZero r' p' h0),
          viewCore := fun r' p' hlo hhi => hi.viewCore r' p' (hstCore r' p' hlo hhi).1 (hstCore r' p' hlo hhi).2,
          gemmDone := hi.gemmDone, gemmData := hi.gemmData,
          topkDone := fun r' => by change s.mem.cell (topkDoneCell r'.val) = _; rw [hi.topkDone r']; congr 2; by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst],
          reduceBuf := fun r' p' h3 => hi.reduceBuf r' p' (hstGe3 r' p' h3),
          outBuf := fun r' p' h17 => hi.outBuf r' p' (hstEq17 r' p' h17),
          frame := hi.frame,
          arrTotal := fun r' p' => by
            dsimp only at *
            rw [List.length_append, List.length_singleton, gridArrAt_full_append, hi.arrTotal r' p']
            simp only [Occurrence.event?, gBumpGrid, SiteEvent.emission, Event.bump?]
            by_cases h' : r' = r ∧ p' = p
            · rcases h' with ⟨rfl, rfl⟩; simp [st', hst, arrCount]
            · have hne : cta r p ≠ cta r' p' := fun heq => h' (cta_inj heq.symm)
              simp [st', h', hne],
          gridVal := fun r' => by
            dsimp only at *
            change Counter.value (repairedLocalLaunch w).initialCount _ (gridBar r') = _
            rw [htr, counter_value_append_one]
            simp only [gBumpGrid, SiteEvent.emission, Event.bump?, hi.gridVal r']
            by_cases hr : r = r'
            · subst hr; simp only [↓reduceIte, SignalOp.apply]
              by_cases hp0 : p = 0
              · subst hp0; simp [st', hst, arrCount]; omega
              · have hp1 : p = 1 := fin2_eq_one_of_ne_zero hp0; subst hp1; simp [st', hst, arrCount]
            · have hne : gridBar r ≠ gridBar r' := by fin_cases r <;> fin_cases r' <;> simp [gridBar] at hr ⊢
              simp [hne, st', Ne.symm hr],
          gridBumps := fun x hx ae b hev hb r' hbc => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.gridBumps x hx ae b hev hb r' hbc
            · rw [List.mem_singleton] at hx; subst hx
              simp [Occurrence.event?, gBumpGrid, SiteEvent.emission] at hev; subst hev
              simp [Event.bump?] at hb; subst hb
              have hrr : r = r' := by fin_cases r <;> fin_cases r' <;> simp [gridBar] at hbc ⊢
              subst hrr; exact ⟨p, rfl⟩,
          localWit := fun r' p' h3 => by
            dsimp only at *
            obtain ⟨hlt, hget⟩ := hi.localWit r' p' (hstGe3 r' p' h3)
            exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hget⟩,
          arr1Wit := fun r' p' h4 => by
            dsimp only at *
            by_cases h' : r' = r ∧ p' = p
            · rcases h' with ⟨rfl, rfl⟩
              have hloc := (hi.localWit r' p' (by omega)).1
              have hprev := hi.arrTotal r' p'; rw [hst] at hprev; simp [arrCount] at hprev
              simp only [iArr1', upd2_self]
              refine ⟨hloc, by simp, getElem?_append_last .., ?_⟩
              rw [gridArrAt_full_append, hprev]; simp [Occurrence.event?, gBumpGrid, SiteEvent.emission, Event.bump?]
            · simp only [st', upd2_ne _ _ h'] at h4
              obtain ⟨h1, h2, h3, h5⟩ := hi.arr1Wit r' p' h4
              simp only [iArr1', upd2, h', ↓reduceIte]
              exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3,
                by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩,
          wait1Wit := fun r' p' h6 => by
            dsimp only at *
            have h6' : 6 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst] at h6 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' h6'
            have hne1 : ¬ (r' = r ∧ p' = p) := fun ⟨hr, hp⟩ => by subst hr; subst hp; omega
            refine ⟨by simp [iArr1', hne1]; exact h1, by simp; omega,
              by rw [getElem?_append_old h2]; exact h3, fun q => ?_⟩
            obtain ⟨hq1, hq2, hq3⟩ := h4 q
            have hne2 : ¬ (r' = r ∧ q = p) := fun ⟨hr, hp⟩ => by subst hr; subst hp; omega
            exact ⟨Nat.le_trans hq1 (hmono r' q), by simp [iArr1', hne2]; exact hq2,
              by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩,
          pubWit := fun r' h8 => by
            dsimp only at *
            have h8' : 8 ≤ g.stage r' 0 := by by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst] at h8 ⊢ <;> omega
            obtain ⟨h1, h2, h3⟩ := hi.pubWit r' h8'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
          pollWit := fun r' target h0 h1 => by
            dsimp only at *
            have h0' : target = 0 → 10 ≤ g.stage r' 0 := fun ht => by
              have := h0 ht; by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst] at this ⊢ <;> omega
            have h1' : target = 1 → 12 ≤ g.stage r' 0 := fun ht => by
              have := h1 ht; by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst] at this ⊢ <;> omega
            obtain ⟨hp, hlt1, hlt2, hget⟩ := hi.pollWit r' target h0' h1'
            exact ⟨Nat.le_trans hp (hmono target 0), hlt1, by simp; omega, by rw [getElem?_append_old hlt2]; exact hget⟩,
          arr2Wit := fun r' p' h14 => by
            dsimp only at *
            have h14' : 14 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst] at h14 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4, h5⟩ := hi.arr2Wit r' p' h14'
            exact ⟨h1, by simp; omega, h3, by rw [getElem?_append_old h2]; exact h4, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩,
          wait2Wit := fun r' p' h16 => by
            dsimp only at *
            have h16' : 16 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst] at h16 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' h16'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, fun q =>
              let ⟨hq1, hq2, hq3⟩ := h4 q
              ⟨Nat.le_trans hq1 (hmono r' q), hq2, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩⟩,
          allWit := fun r' p' h17 => by
            dsimp only at *
            obtain ⟨h1, h2, h3⟩ := hi.allWit r' p' (hstEq17 r' p' h17)
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
          accessCls := fun idx x q k m hget hacc => by
            by_cases hlt : idx < s.history.length
            · rw [getElem?_append_old hlt] at hget
              exact accessCls_weaken_bound hmono hle17 (fun _ _ _ => rfl) (fun _ _ => rfl) (fun _ _ _ => rfl) (hi.accessCls idx x q k m hget hacc)
            · have hidx : idx = s.history.length := by have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
              subst hidx; rw [getElem?_append_last] at hget; cases hget
              simp [Occurrence.access, gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses, gridBar] at hacc
        }, hmono, ⟨r, p, by simp [st']⟩⟩
    · -- Stage 5: phase-1 barrier wait (gridBar r >= 2 gpu/acquire)
      simp only [expectedCursor, hst, Option.some.injEq, Cursor.waiting.injEq] at hpcCur
      obtain ⟨rfl, _, _⟩ := hpcCur
      cases hf with
      | wait _ _ _ _ _ old read enabled =>
        have hgv : old = arrCount (g.stage r 0) + arrCount (g.stage r 1) := by
          have hrc : s.toMachine.count? (repairedLocalLaunch w).initialCount (gridBar r) =
              some (Counter.value (repairedLocalLaunch w).initialCount s.trace (gridBar r)) := by
            fin_cases r <;> rfl
          rw [hrc, hi.gridVal r] at read; exact (Option.some.inj read).symm
        have hboth4 : ∀ q : Fin 2, 4 ≤ g.stage r q := by
          intro q
          have he : 2 ≤ arrCount (g.stage r 0) + arrCount (g.stage r 1) := by
            rw [← hgv]; exact enabled
          have hp_arr : arrCount (g.stage r p) = 1 := by simp [hst, arrCount]
          by_cases hp0 : p = 0
          · subst hp0
            by_cases hq0 : q = 0
            · subst hq0; omega
            · have hq1 : q = 1 := fin2_eq_one_of_ne_zero hq0; subst hq1
              by_contra hlt; have h0 : arrCount (g.stage r 1) = 0 := by simp [arrCount, show ¬ 14 ≤ g.stage r 1 by omega, hlt]
              rw [hp_arr, h0] at he; omega
          · have hp1 : p = 1 := fin2_eq_one_of_ne_zero hp0; subst hp1
            by_cases hq0 : q = 0
            · subst hq0
              by_contra hlt; have h0 : arrCount (g.stage r 0) = 0 := by simp [arrCount, show ¬ 14 ≤ g.stage r 0 by omega, hlt]
              rw [hp_arr, h0] at he; omega
            · have hq1 : q = 1 := fin2_eq_one_of_ne_zero hq0; subst hq1; omega
        let iWait1' := upd2 g.iWait1 r p s.history.length
        refine ⟨⟨st', g.iLocal, g.iArr1, iWait1', g.iPub, g.iPoll, g.iArr2, g.iWait2, g.iAll⟩, {
          valid := hval', pcAt := hpcUpd,
          dom := fun b hb => by by_cases hba : b = cta r p; subst hba; exact ⟨r, p, rfl⟩; simp only [Function.update_of_ne hba] at hb; exact hi.dom b hb,
          pending := hi.pending,
          noInit := fun x hx => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.noInit x hx
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gWaitGrid, SiteEvent.emission],
          histOwner := fun x hx => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.histOwner x hx
            · rw [List.mem_singleton] at hx; subst hx; exact ⟨r, p, rfl, rfl⟩,
          view0 := fun r' p' h0 => hi.view0 r' p' (hstZero r' p' h0),
          viewCore := fun r' p' hlo hhi => hi.viewCore r' p' (hstCore r' p' hlo hhi).1 (hstCore r' p' hlo hhi).2,
          gemmDone := hi.gemmDone, gemmData := hi.gemmData,
          topkDone := fun r' => by change s.mem.cell (topkDoneCell r'.val) = _; rw [hi.topkDone r']; congr 2; by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst],
          reduceBuf := fun r' p' h3 => hi.reduceBuf r' p' (hstGe3 r' p' h3),
          outBuf := fun r' p' h17 => hi.outBuf r' p' (hstEq17 r' p' h17),
          frame := hi.frame,
          arrTotal := fun r' p' => by
            dsimp only at *
            rw [List.length_append, List.length_singleton, gridArrAt_full_append, hi.arrTotal r' p']
            simp [Occurrence.event?, gWaitGrid, SiteEvent.emission, Event.bump?]
            by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst, arrCount],
          gridVal := fun r' => by
            dsimp only at *
            change Counter.value (repairedLocalLaunch w).initialCount _ (gridBar r') = _
            rw [htr, counter_value_append_one]
            simp only [gWaitGrid, SiteEvent.emission, Event.bump?, hi.gridVal r']
            have ha0 : arrCount (st' r' 0) = arrCount (g.stage r' 0) := by by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst, arrCount]
            have ha1 : arrCount (st' r' 1) = arrCount (g.stage r' 1) := by by_cases h' : r' = r ∧ (1 : Fin 2) = p <;> simp [st', h', hst, arrCount]
            rw [ha0, ha1],
          gridBumps := fun x hx ae b hev hb => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.gridBumps x hx ae b hev hb
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gWaitGrid, SiteEvent.emission] at hev; subst hev; simp [Event.bump?] at hb,
          localWit := fun r' p' h3 => by
            dsimp only at *
            obtain ⟨hlt, hget⟩ := hi.localWit r' p' (hstGe3 r' p' h3)
            exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hget⟩,
          arr1Wit := fun r' p' h4 => by
            dsimp only at *
            have h4' : 4 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst] at h4 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h5⟩ := hi.arr1Wit r' p' h4'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩,
          wait1Wit := fun r' p' h6 => by
            dsimp only at *
            by_cases h' : r' = r ∧ p' = p
            · rcases h' with ⟨rfl, rfl⟩
              simp only [iWait1', upd2_self]
              refine ⟨(hi.arr1Wit r' p' (by omega)).2.1, by simp, getElem?_append_last .., fun q => ?_⟩
              have hq4 := hboth4 q
              have hqArr := hi.arrTotal r' q
              refine ⟨Nat.le_trans hq4 (hmono r' q), (hi.arr1Wit r' q hq4).2.1, ?_⟩
              rw [gridArrAt_append_of_le _ _ _ _ _ (Nat.le_refl _), hqArr]
              simp only [arrCount]; by_cases h14 : 14 ≤ g.stage r' q <;> simp [h14, hq4]
            · simp only [st', upd2_ne _ _ h'] at h6
              obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' h6
              simp only [iWait1', upd2, h', ↓reduceIte]
              exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, fun q =>
                let ⟨hq1, hq2, hq3⟩ := h4 q
                ⟨Nat.le_trans hq1 (hmono r' q), hq2, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩⟩,
          pubWit := fun r' h8 => by
            dsimp only at *
            have h8' : 8 ≤ g.stage r' 0 := by by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst] at h8 ⊢ <;> omega
            have hne : ¬ (r' = r ∧ (0 : Fin 2) = p) := fun ⟨hr, hp⟩ => by subst hr; subst hp; omega
            obtain ⟨h1, h2, h3⟩ := hi.pubWit r' h8'
            exact ⟨by simp [iWait1', hne]; exact h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
          pollWit := fun r' target h0 h1 => by
            dsimp only at *
            have h0' : target = 0 → 10 ≤ g.stage r' 0 := fun ht => by
              have := h0 ht; by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst] at this ⊢ <;> omega
            have h1' : target = 1 → 12 ≤ g.stage r' 0 := fun ht => by
              have := h1 ht; by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst] at this ⊢ <;> omega
            obtain ⟨hp, hlt1, hlt2, hget⟩ := hi.pollWit r' target h0' h1'
            exact ⟨Nat.le_trans hp (hmono target 0), hlt1, by simp; omega, by rw [getElem?_append_old hlt2]; exact hget⟩,
          arr2Wit := fun r' p' h14 => by
            dsimp only at *
            have h14' : 14 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst] at h14 ⊢ <;> omega
            have hne : ¬ (r' = r ∧ p' = p) := fun ⟨hr, hp⟩ => by subst hr; subst hp; omega
            obtain ⟨h1, h2, h3, h4, h5⟩ := hi.arr2Wit r' p' h14'
            exact ⟨by simp [iWait1', hne]; exact h1, by simp; omega, h3,
              by rw [getElem?_append_old h2]; exact h4, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩,
          wait2Wit := fun r' p' h16 => by
            dsimp only at *
            have h16' : 16 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst] at h16 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' h16'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, fun q =>
              let ⟨hq1, hq2, hq3⟩ := h4 q
              ⟨Nat.le_trans hq1 (hmono r' q), hq2, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩⟩,
          allWit := fun r' p' h17 => by
            dsimp only at *
            obtain ⟨h1, h2, h3⟩ := hi.allWit r' p' (hstEq17 r' p' h17)
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
          accessCls := fun idx x q k m hget hacc => by
            by_cases hlt : idx < s.history.length
            · rw [getElem?_append_old hlt] at hget
              exact accessCls_weaken_bound hmono hle17 (fun _ _ _ => rfl) (fun _ _ => rfl) (fun _ _ _ => rfl) (hi.accessCls idx x q k m hget hacc)
            · have hidx : idx = s.history.length := by have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
              subst hidx; rw [getElem?_append_last] at hget; cases hget
              simp [Occurrence.access, gWaitGrid, SiteEvent.emission, Event.accesses, gridBar] at hacc
        }, hmono, ⟨r, p, by simp [st']⟩⟩
    · -- Stage 7 (p = 0): publish topk_done_ptr[0] := 1 (sys/release)
      simp only [expectedCursor, hst, Option.some.injEq, Cursor.waiting.injEq] at hpcCur
      obtain ⟨rfl, _, _⟩ := hpcCur
      cases hf with
      | store _ _ _ _ =>
        let iPub' := upd2 g.iPub r 0 s.history.length
        have hlocF : ∀ r' p', DistState.SameLocal (cta r' p') s.mem (w.put s.mem (topkDoneCell r.val) (.of .nat 1)) :=
          fun r' p' => w.local_frame s.mem (topkDoneCell r.val) (.of .nat 1) (cta r' p')
        refine ⟨⟨st', g.iLocal, g.iArr1, g.iWait1, iPub', g.iPoll, g.iArr2, g.iWait2, g.iAll⟩, {
          valid := hval', pcAt := hpcUpd,
          dom := fun b hb => by by_cases hba : b = cta r 0; subst hba; exact ⟨r, 0, rfl⟩; simp only [Function.update_of_ne hba] at hb; exact hi.dom b hb,
          pending := hi.pending,
          noInit := fun x hx => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.noInit x hx
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gStoreTopk, SiteEvent.emission],
          histOwner := fun x hx => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.histOwner x hx
            · rw [List.mem_singleton] at hx; subst hx; exact ⟨r, 0, rfl, rfl⟩,
          view0 := fun r' p' h0 => (cutGuard_of_sameLocal (pc := .start) (hlocF r' p')).mp (hi.view0 r' p' (hstZero r' p' h0)),
          viewCore := fun r' p' hlo hhi => (cutGuard_of_sameLocal (pc := .localReduce) (hlocF r' p')).mp
            (hi.viewCore r' p' (hstCore r' p' hlo hhi).1 (hstCore r' p' hlo hhi).2),
          gemmDone := fun r' => by dsimp only [repairedLocalLaunch]; rw [w.read_other _ _ _ _ (cell_ne_of_region (by simp [gemmDoneCell, topkDoneCell]))]; exact hi.gemmDone r',
          gemmData := fun r' k c => by dsimp only [repairedLocalLaunch]; rw [w.read_other _ _ _ _ (cell_ne_of_region (by simp [gemmCell, topkDoneCell]))]; exact hi.gemmData r' k c,
          topkDone := fun r' => by
            dsimp only [repairedLocalLaunch] at *
            by_cases hr : r' = r
            · subst hr; simp only [st', upd2_self, hst, show 8 ≤ 7 + 1 by omega, ↓reduceIte]; exact w.read_same ..
            · have hne : topkDoneCell r'.val ≠ topkDoneCell r.val := by fin_cases r <;> fin_cases r' <;> simp [topkDoneCell] at hr ⊢
              rw [w.read_other _ _ _ _ hne, hi.topkDone r']; simp [st', hr],
          reduceBuf := fun r' p' h3 => by dsimp only [repairedLocalLaunch]; rw [w.read_other _ _ _ _ (cell_ne_of_region (by simp [reduceCell, topkDoneCell]))]; exact hi.reduceBuf r' p' (hstGe3 r' p' h3),
          outBuf := fun r' p' h17 => by dsimp only [repairedLocalLaunch]; rw [w.read_other _ _ _ _ (cell_ne_of_region (by simp [outCell, topkDoneCell]))]; exact hi.outBuf r' p' (hstEq17 r' p' h17),
          frame := fun q hnw => by
            dsimp only [repairedLocalLaunch]
            rw [w.read_other _ _ _ _ (fun heq => hnw (by rw [heq]; exact consumerWritten_topk r))]; exact hi.frame q hnw,
          arrTotal := fun r' p' => by
            dsimp only at *
            rw [List.length_append, List.length_singleton, gridArrAt_full_append, hi.arrTotal r' p']
            simp [Occurrence.event?, gStoreTopk, SiteEvent.emission, Event.bump?]
            by_cases h' : r' = r ∧ p' = 0 <;> simp [st', h', hst, arrCount],
          gridVal := fun r' => by
            dsimp only at *
            change Counter.value (repairedLocalLaunch w).initialCount _ (gridBar r') = _
            rw [htr, counter_value_append_one]
            simp only [gStoreTopk, SiteEvent.emission, Event.bump?, hi.gridVal r']
            have ha0 : arrCount (st' r' 0) = arrCount (g.stage r' 0) := by by_cases h' : r' = r <;> simp [st', h', hst, arrCount]
            have ha1 : arrCount (st' r' 1) = arrCount (g.stage r' 1) := by simp [st']
            rw [ha0, ha1],
          gridBumps := fun x hx ae b hev hb => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.gridBumps x hx ae b hev hb
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gStoreTopk, SiteEvent.emission] at hev; subst hev; simp [Event.bump?] at hb,
          localWit := fun r' p' h3 => by
            dsimp only at *
            obtain ⟨hlt, hget⟩ := hi.localWit r' p' (hstGe3 r' p' h3)
            exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hget⟩,
          arr1Wit := fun r' p' h4 => by
            dsimp only at *
            have h4' : 4 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = 0 <;> simp [st', h', hst] at h4 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h5⟩ := hi.arr1Wit r' p' h4'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩,
          wait1Wit := fun r' p' h6 => by
            dsimp only at *
            have h6' : 6 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = 0 <;> simp [st', h', hst] at h6 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' h6'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, fun q =>
              let ⟨hq1, hq2, hq3⟩ := h4 q
              ⟨Nat.le_trans hq1 (hmono r' q), hq2, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩⟩,
          pubWit := fun r' h8 => by
            dsimp only at *
            by_cases hr : r' = r
            · subst hr; simp only [iPub', upd2_self]
              exact ⟨(hi.wait1Wit r' 0 (by omega)).2.1, by simp, getElem?_append_last ..⟩
            · simp only [st', upd2, hr, false_and, ↓reduceIte] at h8
              obtain ⟨h1, h2, h3⟩ := hi.pubWit r' h8
              simp only [iPub', upd2, hr, false_and, ↓reduceIte]
              exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
          pollWit := fun r' target h0 h1 => by
            dsimp only at *
            have h0' : target = 0 → 10 ≤ g.stage r' 0 := fun ht => by
              have := h0 ht; by_cases h' : r' = r <;> simp [st', h', hst] at this ⊢ <;> omega
            have h1' : target = 1 → 12 ≤ g.stage r' 0 := fun ht => by
              have := h1 ht; by_cases h' : r' = r <;> simp [st', h', hst] at this ⊢ <;> omega
            obtain ⟨hp, hlt1, hlt2, hget⟩ := hi.pollWit r' target h0' h1'
            have hne : target ≠ r := fun hr => by subst hr; omega
            exact ⟨Nat.le_trans hp (hmono target 0), by simp [iPub', hne]; exact hlt1,
              by simp; omega, by rw [getElem?_append_old hlt2]; exact hget⟩,
          arr2Wit := fun r' p' h14 => by
            dsimp only at *
            have h14' : 14 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = 0 <;> simp [st', h', hst] at h14 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4, h5⟩ := hi.arr2Wit r' p' h14'
            exact ⟨h1, by simp; omega, h3, by rw [getElem?_append_old h2]; exact h4, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩,
          wait2Wit := fun r' p' h16 => by
            dsimp only at *
            have h16' : 16 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = 0 <;> simp [st', h', hst] at h16 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' h16'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, fun q =>
              let ⟨hq1, hq2, hq3⟩ := h4 q
              ⟨Nat.le_trans hq1 (hmono r' q), hq2, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩⟩,
          allWit := fun r' p' h17 => by
            dsimp only at *
            obtain ⟨h1, h2, h3⟩ := hi.allWit r' p' (hstEq17 r' p' h17)
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
          accessCls := fun idx x q k m hget hacc => by
            by_cases hlt : idx < s.history.length
            · rw [getElem?_append_old hlt] at hget
              have hiP_old : ∀ r', 8 ≤ g.stage r' 0 → iPub' r' 0 = g.iPub r' 0 := fun r' h8 => by
                have hne : r' ≠ r := fun hr => by subst hr; omega
                simp [iPub', hne]
              exact accessCls_weaken_bound hmono hle17 (fun _ _ _ => rfl) hiP_old (fun _ _ _ => rfl) (hi.accessCls idx x q k m hget hacc)
            · have hidx : idx = s.history.length := by have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
              subst hidx; rw [getElem?_append_last] at hget; cases hget
              simp [Occurrence.access, gStoreTopk, SiteEvent.emission, Event.accesses] at hacc
              obtain ⟨rfl, rfl, rfl⟩ := hacc
              exact .topkDone r rfl (Or.inl ⟨rfl, rfl, by simp [iPub'], by simp [st', hst]⟩)
        }, hmono, ⟨r, 0, by simp [st']⟩⟩
    · -- Stage 9 (p = 0): poll topk_done_ptr[0] on rank 0 (sys/acquire)
      simp only [expectedCursor, hst, Option.some.injEq, Cursor.waiting.injEq] at hpcCur
      obtain ⟨rfl, _, _⟩ := hpcCur
      cases hf with
      | wait _ _ _ _ _ old read enabled =>
        have hpub0 : 8 ≤ g.stage 0 0 := by
          by_contra hlt
          have htk := hi.topkDone 0
          simp only [hlt, ↓reduceIte] at htk
          have h0 : s.toMachine.count? (repairedLocalLaunch w).initialCount (.word (topkDoneCell (0 : Fin 2).val)) = some 0 := by
            change (s.mem.cell (topkDoneCell (0 : Fin 2).val)).readAs .nat = some 0
            rw [htk]; rfl
          rw [h0] at read; cases read
          exact absurd enabled (by simp [Cmp.holds])
        let iPoll' := upd2 g.iPoll r 0 s.history.length
        refine ⟨⟨st', g.iLocal, g.iArr1, g.iWait1, g.iPub, iPoll', g.iArr2, g.iWait2, g.iAll⟩, {
          valid := hval', pcAt := hpcUpd,
          dom := fun b hb => by by_cases hba : b = cta r 0; subst hba; exact ⟨r, 0, rfl⟩; simp only [Function.update_of_ne hba] at hb; exact hi.dom b hb,
          pending := hi.pending,
          noInit := fun x hx => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.noInit x hx
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gPollTopk, SiteEvent.emission],
          histOwner := fun x hx => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.histOwner x hx
            · rw [List.mem_singleton] at hx; subst hx; exact ⟨r, 0, rfl, rfl⟩,
          view0 := fun r' p' h0 => hi.view0 r' p' (hstZero r' p' h0),
          viewCore := fun r' p' hlo hhi => hi.viewCore r' p' (hstCore r' p' hlo hhi).1 (hstCore r' p' hlo hhi).2,
          gemmDone := hi.gemmDone, gemmData := hi.gemmData,
          topkDone := fun r' => by change s.mem.cell (topkDoneCell r'.val) = _; rw [hi.topkDone r']; congr 2; by_cases h' : r' = r <;> simp [st', h', hst],
          reduceBuf := fun r' p' h3 => hi.reduceBuf r' p' (hstGe3 r' p' h3),
          outBuf := fun r' p' h17 => hi.outBuf r' p' (hstEq17 r' p' h17),
          frame := hi.frame,
          arrTotal := fun r' p' => by
            dsimp only at *
            rw [List.length_append, List.length_singleton, gridArrAt_full_append, hi.arrTotal r' p']
            simp [Occurrence.event?, gPollTopk, SiteEvent.emission, Event.bump?]
            by_cases h' : r' = r ∧ p' = 0 <;> simp [st', h', hst, arrCount],
          gridVal := fun r' => by
            dsimp only at *
            change Counter.value (repairedLocalLaunch w).initialCount _ (gridBar r') = _
            rw [htr, counter_value_append_one]
            simp only [gPollTopk, SiteEvent.emission, Event.bump?, hi.gridVal r']
            have ha0 : arrCount (st' r' 0) = arrCount (g.stage r' 0) := by by_cases h' : r' = r <;> simp [st', h', hst, arrCount]
            have ha1 : arrCount (st' r' 1) = arrCount (g.stage r' 1) := by simp [st']
            rw [ha0, ha1],
          gridBumps := fun x hx ae b hev hb => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.gridBumps x hx ae b hev hb
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gPollTopk, SiteEvent.emission] at hev; subst hev; simp [Event.bump?] at hb,
          localWit := fun r' p' h3 => by
            dsimp only at *
            obtain ⟨hlt, hget⟩ := hi.localWit r' p' (hstGe3 r' p' h3)
            exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hget⟩,
          arr1Wit := fun r' p' h4 => by
            dsimp only at *
            have h4' : 4 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = 0 <;> simp [st', h', hst] at h4 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h5⟩ := hi.arr1Wit r' p' h4'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩,
          wait1Wit := fun r' p' h6 => by
            dsimp only at *
            have h6' : 6 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = 0 <;> simp [st', h', hst] at h6 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' h6'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, fun q =>
              let ⟨hq1, hq2, hq3⟩ := h4 q
              ⟨Nat.le_trans hq1 (hmono r' q), hq2, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩⟩,
          pubWit := fun r' h8 => by
            dsimp only at *
            have h8' : 8 ≤ g.stage r' 0 := by by_cases h' : r' = r <;> simp [st', h', hst] at h8 ⊢ <;> omega
            obtain ⟨h1, h2, h3⟩ := hi.pubWit r' h8'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
          pollWit := fun r' target h0 h1 => by
            dsimp only at *
            by_cases h' : r' = r ∧ target = 0
            · rcases h' with ⟨rfl, rfl⟩
              simp only [iPoll', upd2_self]
              exact ⟨Nat.le_trans hpub0 (hmono 0 0), (hi.pubWit 0 hpub0).2.1, by simp, getElem?_append_last ..⟩
            · have h0' : target = 0 → 10 ≤ g.stage r' 0 := fun ht => by
                have := h0 ht; have hr : r' ≠ r := fun heq => h' ⟨heq, ht⟩; simp [st', hr] at this; exact this
              have h1' : target = 1 → 12 ≤ g.stage r' 0 := fun ht => by
                have := h1 ht; by_cases hr : r' = r <;> simp [st', hr, hst] at this ⊢ <;> omega
              obtain ⟨hp, hlt1, hlt2, hget⟩ := hi.pollWit r' target h0' h1'
              simp only [iPoll', upd2, h', ↓reduceIte]
              exact ⟨Nat.le_trans hp (hmono target 0), hlt1, by simp; omega, by rw [getElem?_append_old hlt2]; exact hget⟩,
          arr2Wit := fun r' p' h14 => by
            dsimp only at *
            have h14' : 14 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = 0 <;> simp [st', h', hst] at h14 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4, h5⟩ := hi.arr2Wit r' p' h14'
            refine ⟨h1, by simp; omega, fun hp0 => ?_, by rw [getElem?_append_old h2]; exact h4, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩
            subst hp0
            have hr : r' ≠ r := fun heq => by subst heq; omega
            simpa [iPoll', hr] using h3 rfl,
          wait2Wit := fun r' p' h16 => by
            dsimp only at *
            have h16' : 16 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = 0 <;> simp [st', h', hst] at h16 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' h16'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, fun q =>
              let ⟨hq1, hq2, hq3⟩ := h4 q
              ⟨Nat.le_trans hq1 (hmono r' q), hq2, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩⟩,
          allWit := fun r' p' h17 => by
            dsimp only at *
            obtain ⟨h1, h2, h3⟩ := hi.allWit r' p' (hstEq17 r' p' h17)
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
          accessCls := fun idx x q k m hget hacc => by
            by_cases hlt : idx < s.history.length
            · rw [getElem?_append_old hlt] at hget
              exact accessCls_weaken_bound hmono hle17 (fun _ _ _ => rfl) (fun _ _ => rfl) (fun _ _ _ => rfl) (hi.accessCls idx x q k m hget hacc)
            · have hidx : idx = s.history.length := by have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
              subst hidx; rw [getElem?_append_last] at hget; cases hget
              simp [Occurrence.access, gPollTopk, SiteEvent.emission, Event.accesses] at hacc
              obtain ⟨rfl, rfl, rfl⟩ := hacc
              exact .topkDone 0 rfl (Or.inr ⟨rfl, rfl⟩)
        }, hmono, ⟨r, 0, by simp [st']⟩⟩
    · -- Stage 11 (p = 0): poll topk_done_ptr[0] on rank 1 (sys/acquire)
      simp only [expectedCursor, hst, Option.some.injEq, Cursor.waiting.injEq] at hpcCur
      obtain ⟨rfl, _, _⟩ := hpcCur
      cases hf with
      | wait _ _ _ _ _ old read enabled =>
        have hpub1 : 8 ≤ g.stage 1 0 := by
          by_contra hlt
          have htk := hi.topkDone 1
          simp only [hlt, ↓reduceIte] at htk
          have h0 : s.toMachine.count? (repairedLocalLaunch w).initialCount (.word (topkDoneCell (1 : Fin 2).val)) = some 0 := by
            change (s.mem.cell (topkDoneCell (1 : Fin 2).val)).readAs .nat = some 0
            rw [htk]; rfl
          rw [h0] at read; cases read
          exact absurd enabled (by simp [Cmp.holds])
        let iPoll' := upd2 g.iPoll r 1 s.history.length
        refine ⟨⟨st', g.iLocal, g.iArr1, g.iWait1, g.iPub, iPoll', g.iArr2, g.iWait2, g.iAll⟩, {
          valid := hval', pcAt := hpcUpd,
          dom := fun b hb => by by_cases hba : b = cta r 0; subst hba; exact ⟨r, 0, rfl⟩; simp only [Function.update_of_ne hba] at hb; exact hi.dom b hb,
          pending := hi.pending,
          noInit := fun x hx => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.noInit x hx
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gPollTopk, SiteEvent.emission],
          histOwner := fun x hx => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.histOwner x hx
            · rw [List.mem_singleton] at hx; subst hx; exact ⟨r, 0, rfl, rfl⟩,
          view0 := fun r' p' h0 => hi.view0 r' p' (hstZero r' p' h0),
          viewCore := fun r' p' hlo hhi => hi.viewCore r' p' (hstCore r' p' hlo hhi).1 (hstCore r' p' hlo hhi).2,
          gemmDone := hi.gemmDone, gemmData := hi.gemmData,
          topkDone := fun r' => by change s.mem.cell (topkDoneCell r'.val) = _; rw [hi.topkDone r']; congr 2; by_cases h' : r' = r <;> simp [st', h', hst],
          reduceBuf := fun r' p' h3 => hi.reduceBuf r' p' (hstGe3 r' p' h3),
          outBuf := fun r' p' h17 => hi.outBuf r' p' (hstEq17 r' p' h17),
          frame := hi.frame,
          arrTotal := fun r' p' => by
            dsimp only at *
            rw [List.length_append, List.length_singleton, gridArrAt_full_append, hi.arrTotal r' p']
            simp [Occurrence.event?, gPollTopk, SiteEvent.emission, Event.bump?]
            by_cases h' : r' = r ∧ p' = 0 <;> simp [st', h', hst, arrCount],
          gridVal := fun r' => by
            dsimp only at *
            change Counter.value (repairedLocalLaunch w).initialCount _ (gridBar r') = _
            rw [htr, counter_value_append_one]
            simp only [gPollTopk, SiteEvent.emission, Event.bump?, hi.gridVal r']
            have ha0 : arrCount (st' r' 0) = arrCount (g.stage r' 0) := by by_cases h' : r' = r <;> simp [st', h', hst, arrCount]
            have ha1 : arrCount (st' r' 1) = arrCount (g.stage r' 1) := by simp [st']
            rw [ha0, ha1],
          gridBumps := fun x hx ae b hev hb => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.gridBumps x hx ae b hev hb
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gPollTopk, SiteEvent.emission] at hev; subst hev; simp [Event.bump?] at hb,
          localWit := fun r' p' h3 => by
            dsimp only at *
            obtain ⟨hlt, hget⟩ := hi.localWit r' p' (hstGe3 r' p' h3)
            exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hget⟩,
          arr1Wit := fun r' p' h4 => by
            dsimp only at *
            have h4' : 4 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = 0 <;> simp [st', h', hst] at h4 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h5⟩ := hi.arr1Wit r' p' h4'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩,
          wait1Wit := fun r' p' h6 => by
            dsimp only at *
            have h6' : 6 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = 0 <;> simp [st', h', hst] at h6 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' h6'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, fun q =>
              let ⟨hq1, hq2, hq3⟩ := h4 q
              ⟨Nat.le_trans hq1 (hmono r' q), hq2, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩⟩,
          pubWit := fun r' h8 => by
            dsimp only at *
            have h8' : 8 ≤ g.stage r' 0 := by by_cases h' : r' = r <;> simp [st', h', hst] at h8 ⊢ <;> omega
            obtain ⟨h1, h2, h3⟩ := hi.pubWit r' h8'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
          pollWit := fun r' target h0 h1 => by
            dsimp only at *
            by_cases h' : r' = r ∧ target = 1
            · rcases h' with ⟨rfl, rfl⟩
              simp only [iPoll', upd2_self]
              exact ⟨Nat.le_trans hpub1 (hmono 1 0), (hi.pubWit 1 hpub1).2.1, by simp, getElem?_append_last ..⟩
            · have h0' : target = 0 → 10 ≤ g.stage r' 0 := fun ht => by
                have := h0 ht; by_cases hr : r' = r <;> simp [st', hr, hst] at this ⊢ <;> omega
              have h1' : target = 1 → 12 ≤ g.stage r' 0 := fun ht => by
                have := h1 ht; have hr : r' ≠ r := fun heq => h' ⟨heq, ht⟩; simp [st', hr] at this; exact this
              obtain ⟨hp, hlt1, hlt2, hget⟩ := hi.pollWit r' target h0' h1'
              simp only [iPoll', upd2, h', ↓reduceIte]
              exact ⟨Nat.le_trans hp (hmono target 0), hlt1, by simp; omega, by rw [getElem?_append_old hlt2]; exact hget⟩,
          arr2Wit := fun r' p' h14 => by
            dsimp only at *
            have h14' : 14 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = 0 <;> simp [st', h', hst] at h14 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4, h5⟩ := hi.arr2Wit r' p' h14'
            refine ⟨h1, by simp; omega, fun hp0 => ?_, by rw [getElem?_append_old h2]; exact h4, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩
            subst hp0
            have hr : r' ≠ r := fun heq => by subst heq; omega
            simpa [iPoll', hr] using h3 rfl,
          wait2Wit := fun r' p' h16 => by
            dsimp only at *
            have h16' : 16 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = 0 <;> simp [st', h', hst] at h16 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' h16'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, fun q =>
              let ⟨hq1, hq2, hq3⟩ := h4 q
              ⟨Nat.le_trans hq1 (hmono r' q), hq2, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩⟩,
          allWit := fun r' p' h17 => by
            dsimp only at *
            obtain ⟨h1, h2, h3⟩ := hi.allWit r' p' (hstEq17 r' p' h17)
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
          accessCls := fun idx x q k m hget hacc => by
            by_cases hlt : idx < s.history.length
            · rw [getElem?_append_old hlt] at hget
              exact accessCls_weaken_bound hmono hle17 (fun _ _ _ => rfl) (fun _ _ => rfl) (fun _ _ _ => rfl) (hi.accessCls idx x q k m hget hacc)
            · have hidx : idx = s.history.length := by have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
              subst hidx; rw [getElem?_append_last] at hget; cases hget
              simp [Occurrence.access, gPollTopk, SiteEvent.emission, Event.accesses] at hacc
              obtain ⟨rfl, rfl, rfl⟩ := hacc
              exact .topkDone 1 rfl (Or.inr ⟨rfl, rfl⟩)
        }, hmono, ⟨r, 0, by simp [st']⟩⟩
    · -- Stage 13: phase-2 barrier arrive (bump gridBar r +1 gpu/release)
      simp only [expectedCursor, hst, Option.some.injEq, Cursor.waiting.injEq] at hpcCur
      obtain ⟨rfl, _, _⟩ := hpcCur
      cases hf with
      | bump _ _ _ _ =>
        let iArr2' := upd2 g.iArr2 r p s.history.length
        refine ⟨⟨st', g.iLocal, g.iArr1, g.iWait1, g.iPub, g.iPoll, iArr2', g.iWait2, g.iAll⟩, {
          valid := hval', pcAt := hpcUpd,
          dom := fun b hb => by by_cases hba : b = cta r p; subst hba; exact ⟨r, p, rfl⟩; simp only [Function.update_of_ne hba] at hb; exact hi.dom b hb,
          pending := hi.pending,
          noInit := fun x hx => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.noInit x hx
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gBumpGrid, SiteEvent.emission],
          histOwner := fun x hx => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.histOwner x hx
            · rw [List.mem_singleton] at hx; subst hx; exact ⟨r, p, rfl, rfl⟩,
          view0 := fun r' p' h0 => hi.view0 r' p' (hstZero r' p' h0),
          viewCore := fun r' p' hlo hhi => hi.viewCore r' p' (hstCore r' p' hlo hhi).1 (hstCore r' p' hlo hhi).2,
          gemmDone := hi.gemmDone, gemmData := hi.gemmData,
          topkDone := fun r' => by change s.mem.cell (topkDoneCell r'.val) = _; rw [hi.topkDone r']; congr 2; by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst],
          reduceBuf := fun r' p' h3 => hi.reduceBuf r' p' (hstGe3 r' p' h3),
          outBuf := fun r' p' h17 => hi.outBuf r' p' (hstEq17 r' p' h17),
          frame := hi.frame,
          arrTotal := fun r' p' => by
            dsimp only at *
            rw [List.length_append, List.length_singleton, gridArrAt_full_append, hi.arrTotal r' p']
            simp only [Occurrence.event?, gBumpGrid, SiteEvent.emission, Event.bump?]
            by_cases h' : r' = r ∧ p' = p
            · rcases h' with ⟨rfl, rfl⟩; simp [st', hst, arrCount]
            · have hne : cta r p ≠ cta r' p' := fun heq => h' (cta_inj heq.symm)
              simp [st', h', hne],
          gridVal := fun r' => by
            dsimp only at *
            change Counter.value (repairedLocalLaunch w).initialCount _ (gridBar r') = _
            rw [htr, counter_value_append_one]
            simp only [gBumpGrid, SiteEvent.emission, Event.bump?, hi.gridVal r']
            by_cases hr : r = r'
            · subst hr; simp only [↓reduceIte, SignalOp.apply]
              by_cases hp0 : p = 0
              · subst hp0; simp [st', hst, arrCount]; omega
              · have hp1 : p = 1 := fin2_eq_one_of_ne_zero hp0; subst hp1; simp [st', hst, arrCount]
            · have hne : gridBar r ≠ gridBar r' := by fin_cases r <;> fin_cases r' <;> simp [gridBar] at hr ⊢
              simp [hne, st', Ne.symm hr],
          gridBumps := fun x hx ae b hev hb r' hbc => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.gridBumps x hx ae b hev hb r' hbc
            · rw [List.mem_singleton] at hx; subst hx
              simp [Occurrence.event?, gBumpGrid, SiteEvent.emission] at hev; subst hev
              simp [Event.bump?] at hb; subst hb
              have hrr : r = r' := by fin_cases r <;> fin_cases r' <;> simp [gridBar] at hbc ⊢
              subst hrr; exact ⟨p, rfl⟩,
          localWit := fun r' p' h3 => by
            dsimp only at *
            obtain ⟨hlt, hget⟩ := hi.localWit r' p' (hstGe3 r' p' h3)
            exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hget⟩,
          arr1Wit := fun r' p' h4 => by
            dsimp only at *
            have h4' : 4 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst] at h4 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h5⟩ := hi.arr1Wit r' p' h4'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩,
          wait1Wit := fun r' p' h6 => by
            dsimp only at *
            have h6' : 6 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst] at h6 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' h6'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, fun q =>
              let ⟨hq1, hq2, hq3⟩ := h4 q
              ⟨Nat.le_trans hq1 (hmono r' q), hq2, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩⟩,
          pubWit := fun r' h8 => by
            dsimp only at *
            have h8' : 8 ≤ g.stage r' 0 := by by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst] at h8 ⊢ <;> omega
            obtain ⟨h1, h2, h3⟩ := hi.pubWit r' h8'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
          pollWit := fun r' target h0 h1 => by
            dsimp only at *
            have h0' : target = 0 → 10 ≤ g.stage r' 0 := fun ht => by
              have := h0 ht; by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst] at this ⊢ <;> omega
            have h1' : target = 1 → 12 ≤ g.stage r' 0 := fun ht => by
              have := h1 ht; by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst] at this ⊢ <;> omega
            obtain ⟨hp, hlt1, hlt2, hget⟩ := hi.pollWit r' target h0' h1'
            exact ⟨Nat.le_trans hp (hmono target 0), hlt1, by simp; omega, by rw [getElem?_append_old hlt2]; exact hget⟩,
          arr2Wit := fun r' p' h14 => by
            dsimp only at *
            by_cases h' : r' = r ∧ p' = p
            · rcases h' with ⟨rfl, rfl⟩
              have hw1 := (hi.wait1Wit r' p' (by omega)).2.1
              have hprev := hi.arrTotal r' p'; rw [hst] at hprev; simp [arrCount] at hprev
              simp only [iArr2', upd2_self]
              refine ⟨hw1, by simp, fun hp0 => ?_, getElem?_append_last .., ?_⟩
              · subst hp0
                simp only [upd2_self]
                exact ⟨(hi.pollWit r' 0 (fun _ => by omega) (fun h => absurd h (by decide))).2.2.1,
                       (hi.pollWit r' 1 (fun h => absurd h (by decide)) (fun _ => by omega)).2.2.1⟩
              · rw [gridArrAt_full_append, hprev]; simp [Occurrence.event?, gBumpGrid, SiteEvent.emission, Event.bump?]
            · simp only [st', upd2_ne _ _ h'] at h14
              obtain ⟨h1, h2, h3, h4, h5⟩ := hi.arr2Wit r' p' h14
              simp only [iArr2', upd2, h', ↓reduceIte]
              refine ⟨h1, by simp; omega, fun hp0 => ?_, by rw [getElem?_append_old h2]; exact h4,
                by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩
              subst hp0
              simpa [iArr2', upd2, h'] using h3 rfl,
          wait2Wit := fun r' p' h16 => by
            dsimp only at *
            have h16' : 16 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst] at h16 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' h16'
            have hne1 : ¬ (r' = r ∧ p' = p) := fun ⟨hr, hp⟩ => by subst hr; subst hp; omega
            refine ⟨by simp [iArr2', hne1]; exact h1, by simp; omega,
              by rw [getElem?_append_old h2]; exact h3, fun q => ?_⟩
            obtain ⟨hq1, hq2, hq3⟩ := h4 q
            have hne2 : ¬ (r' = r ∧ q = p) := fun ⟨hr, hp⟩ => by subst hr; subst hp; omega
            exact ⟨Nat.le_trans hq1 (hmono r' q), by simp [iArr2', hne2]; exact hq2,
              by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩,
          allWit := fun r' p' h17 => by
            dsimp only at *
            obtain ⟨h1, h2, h3⟩ := hi.allWit r' p' (hstEq17 r' p' h17)
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
          accessCls := fun idx x q k m hget hacc => by
            by_cases hlt : idx < s.history.length
            · rw [getElem?_append_old hlt] at hget
              exact accessCls_weaken_bound hmono hle17 (fun _ _ _ => rfl) (fun _ _ => rfl) (fun _ _ _ => rfl) (hi.accessCls idx x q k m hget hacc)
            · have hidx : idx = s.history.length := by have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
              subst hidx; rw [getElem?_append_last] at hget; cases hget
              simp [Occurrence.access, gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses, gridBar] at hacc
        }, hmono, ⟨r, p, by simp [st']⟩⟩
    · -- Stage 15: phase-2 barrier wait (gridBar r >= 4 gpu/acquire)
      simp only [expectedCursor, hst, Option.some.injEq, Cursor.waiting.injEq] at hpcCur
      obtain ⟨rfl, _, _⟩ := hpcCur
      cases hf with
      | wait _ _ _ _ _ old read enabled =>
        have hgv : old = arrCount (g.stage r 0) + arrCount (g.stage r 1) := by
          have hrc : s.toMachine.count? (repairedLocalLaunch w).initialCount (gridBar r) =
              some (Counter.value (repairedLocalLaunch w).initialCount s.trace (gridBar r)) := by
            fin_cases r <;> rfl
          rw [hrc, hi.gridVal r] at read; exact (Option.some.inj read).symm
        have hboth14 : ∀ q : Fin 2, 14 ≤ g.stage r q := by
          intro q
          have he : 4 ≤ arrCount (g.stage r 0) + arrCount (g.stage r 1) := by
            rw [← hgv]; exact enabled
          have hle2 : ∀ q', arrCount (g.stage r q') ≤ 2 := fun q' => by
            unfold arrCount; by_cases h14 : 14 ≤ g.stage r q' <;> simp [h14]; split <;> omega
          have h0 := hle2 0; have h1 := hle2 1
          have haq : arrCount (g.stage r q) = 2 := by
            by_cases hq0 : q = 0
            · subst hq0; omega
            · have hq1 := fin2_eq_one_of_ne_zero hq0; subst hq1; omega
          unfold arrCount at haq; split at haq <;> [assumption; (split at haq <;> omega)]
        let iWait2' := upd2 g.iWait2 r p s.history.length
        refine ⟨⟨st', g.iLocal, g.iArr1, g.iWait1, g.iPub, g.iPoll, g.iArr2, iWait2', g.iAll⟩, {
          valid := hval', pcAt := hpcUpd,
          dom := fun b hb => by by_cases hba : b = cta r p; subst hba; exact ⟨r, p, rfl⟩; simp only [Function.update_of_ne hba] at hb; exact hi.dom b hb,
          pending := hi.pending,
          noInit := fun x hx => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.noInit x hx
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gWaitGrid, SiteEvent.emission],
          histOwner := fun x hx => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.histOwner x hx
            · rw [List.mem_singleton] at hx; subst hx; exact ⟨r, p, rfl, rfl⟩,
          view0 := fun r' p' h0 => hi.view0 r' p' (hstZero r' p' h0),
          viewCore := fun r' p' hlo hhi => hi.viewCore r' p' (hstCore r' p' hlo hhi).1 (hstCore r' p' hlo hhi).2,
          gemmDone := hi.gemmDone, gemmData := hi.gemmData,
          topkDone := fun r' => by change s.mem.cell (topkDoneCell r'.val) = _; rw [hi.topkDone r']; congr 2; by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst],
          reduceBuf := fun r' p' h3 => hi.reduceBuf r' p' (hstGe3 r' p' h3),
          outBuf := fun r' p' h17 => hi.outBuf r' p' (hstEq17 r' p' h17),
          frame := hi.frame,
          arrTotal := fun r' p' => by
            dsimp only at *
            rw [List.length_append, List.length_singleton, gridArrAt_full_append, hi.arrTotal r' p']
            simp [Occurrence.event?, gWaitGrid, SiteEvent.emission, Event.bump?]
            by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst, arrCount],
          gridVal := fun r' => by
            dsimp only at *
            change Counter.value (repairedLocalLaunch w).initialCount _ (gridBar r') = _
            rw [htr, counter_value_append_one]
            simp only [gWaitGrid, SiteEvent.emission, Event.bump?, hi.gridVal r']
            have ha0 : arrCount (st' r' 0) = arrCount (g.stage r' 0) := by by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst, arrCount]
            have ha1 : arrCount (st' r' 1) = arrCount (g.stage r' 1) := by by_cases h' : r' = r ∧ (1 : Fin 2) = p <;> simp [st', h', hst, arrCount]
            rw [ha0, ha1],
          gridBumps := fun x hx ae b hev hb => by
            rcases List.mem_append.mp hx with hx | hx
            · exact hi.gridBumps x hx ae b hev hb
            · rw [List.mem_singleton] at hx; subst hx; simp [Occurrence.event?, gWaitGrid, SiteEvent.emission] at hev; subst hev; simp [Event.bump?] at hb,
          localWit := fun r' p' h3 => by
            dsimp only at *
            obtain ⟨hlt, hget⟩ := hi.localWit r' p' (hstGe3 r' p' h3)
            exact ⟨by simp; omega, by rw [getElem?_append_old hlt]; exact hget⟩,
          arr1Wit := fun r' p' h4 => by
            dsimp only at *
            have h4' : 4 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst] at h4 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h5⟩ := hi.arr1Wit r' p' h4'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩,
          wait1Wit := fun r' p' h6 => by
            dsimp only at *
            have h6' : 6 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst] at h6 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4⟩ := hi.wait1Wit r' p' h6'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, fun q =>
              let ⟨hq1, hq2, hq3⟩ := h4 q
              ⟨Nat.le_trans hq1 (hmono r' q), hq2, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩⟩,
          pubWit := fun r' h8 => by
            dsimp only at *
            have h8' : 8 ≤ g.stage r' 0 := by by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst] at h8 ⊢ <;> omega
            obtain ⟨h1, h2, h3⟩ := hi.pubWit r' h8'
            exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
          pollWit := fun r' target h0 h1 => by
            dsimp only at *
            have h0' : target = 0 → 10 ≤ g.stage r' 0 := fun ht => by
              have := h0 ht; by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst] at this ⊢ <;> omega
            have h1' : target = 1 → 12 ≤ g.stage r' 0 := fun ht => by
              have := h1 ht; by_cases h' : r' = r ∧ (0 : Fin 2) = p <;> simp [st', h', hst] at this ⊢ <;> omega
            obtain ⟨hp, hlt1, hlt2, hget⟩ := hi.pollWit r' target h0' h1'
            exact ⟨Nat.le_trans hp (hmono target 0), hlt1, by simp; omega, by rw [getElem?_append_old hlt2]; exact hget⟩,
          arr2Wit := fun r' p' h14 => by
            dsimp only at *
            have h14' : 14 ≤ g.stage r' p' := by by_cases h' : r' = r ∧ p' = p <;> simp [st', h', hst] at h14 ⊢ <;> omega
            obtain ⟨h1, h2, h3, h4, h5⟩ := hi.arr2Wit r' p' h14'
            exact ⟨h1, by simp; omega, h3, by rw [getElem?_append_old h2]; exact h4, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact h5⟩,
          wait2Wit := fun r' p' h16 => by
            dsimp only at *
            by_cases h' : r' = r ∧ p' = p
            · rcases h' with ⟨rfl, rfl⟩
              simp only [iWait2', upd2_self]
              refine ⟨(hi.arr2Wit r' p' (by omega)).2.1, by simp, getElem?_append_last .., fun q => ?_⟩
              have hq14 := hboth14 q
              have hqArr := hi.arrTotal r' q
              refine ⟨Nat.le_trans hq14 (hmono r' q), (hi.arr2Wit r' q hq14).2.1, ?_⟩
              rw [gridArrAt_append_of_le _ _ _ _ _ (Nat.le_refl _), hqArr]
              simp [arrCount, hq14]
            · simp only [st', upd2_ne _ _ h'] at h16
              obtain ⟨h1, h2, h3, h4⟩ := hi.wait2Wit r' p' h16
              simp only [iWait2', upd2, h', ↓reduceIte]
              exact ⟨h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3, fun q =>
                let ⟨hq1, hq2, hq3⟩ := h4 q
                ⟨Nat.le_trans hq1 (hmono r' q), hq2, by rw [gridArrAt_append_of_le _ _ _ _ _ (by omega)]; exact hq3⟩⟩,
          allWit := fun r' p' h17 => by
            dsimp only at *
            have h17' := hstEq17 r' p' h17
            have hne : ¬ (r' = r ∧ p' = p) := fun ⟨hr, hp⟩ => by subst hr; subst hp; omega
            obtain ⟨h1, h2, h3⟩ := hi.allWit r' p' h17'
            exact ⟨by simp [iWait2', hne]; exact h1, by simp; omega, by rw [getElem?_append_old h2]; exact h3⟩,
          accessCls := fun idx x q k m hget hacc => by
            by_cases hlt : idx < s.history.length
            · rw [getElem?_append_old hlt] at hget
              exact accessCls_weaken_bound hmono hle17 (fun _ _ _ => rfl) (fun _ _ => rfl) (fun _ _ _ => rfl) (hi.accessCls idx x q k m hget hacc)
            · have hidx : idx = s.history.length := by have := (List.getElem?_eq_some_iff.mp hget).1; simp at this; omega
              subst hidx; rw [getElem?_append_last] at hget; cases hget
              simp [Occurrence.access, gWaitGrid, SiteEvent.emission, Event.accesses, gridBar] at hacc
        }, hmono, ⟨r, p, by simp [st']⟩⟩

private theorem repInv_of_run {w : CellWrites} {inp : Inputs} {init : DistState}
    {sched : Schedule} {f : Config RepPC} (hv : ValidInit inp init)
    (run : Run (repairedLocalLaunch w) ((repairedLocalLaunch w).initial init) sched f) :
    RepInv w inp init f := by
  have go : ∀ {s t : Config RepPC} {cs}, Run (repairedLocalLaunch w) s cs t →
      RepInv w inp init s → RepInv w inp init t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons st _ ih =>
      rintro ⟨g, hi⟩
      obtain ⟨g', hi', _⟩ := repInvAt_step hi st
      exact ih ⟨g', hi'⟩
  exact go run ⟨initGhost, repInvAt_init hv⟩

/-- Program-order `HB` edge between two occurrences of the same CTA. -/
private theorem hb_po {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat} {x y : Occurrence} {a : Agent}
    (hx : h[i]? = some x) (hy : h[j]? = some y) (hlt : i < j)
    (hxp : x.program? = some a) (hyp : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hx, hy, hlt, Or.inl ⟨a, hxp, hyp⟩⟩

/-- Phase-1 single-counter `RoundEdge` (`k = 1`, `ge 2`) on `gridBar r` from CTA `p`'s arrival
to CTA `0`'s phase-1 barrier exit. -/
private theorem hb_round1 {P : Type} {l : Launch P} {w : CellWrites} {inp : Inputs} {init : DistState} {s : Config RepPC}
    {g : RepGhost} (hi : RepInvAt w inp init s g)
    (hreach : l.reach = (repairedLocalLaunch w).reach)
    (hrost : l.roster = (repairedLocalLaunch w).roster)
    (hinit : l.initialCount = (repairedLocalLaunch w).initialCount)
    (r p : Fin 2) (addr : Addr) (h6 : 6 ≤ g.stage r 0) :
    HB l s.history addr (g.iArr1 r p) (g.iWait1 r 0) := by
  obtain ⟨_, hltW, hgetW, hboth⟩ := hi.wait1Wit r 0 h6
  obtain ⟨hp4, hltAW, _⟩ := hboth p
  obtain ⟨_, _, hgetA, harr1⟩ := hi.arr1Wit r p hp4
  refine .single ⟨_, _, hgetA, hgetW, hltAW, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBar r, cta r p, cta r 0, .atomic .gpu .release, .atomic .gpu .acquire, [cta r 0, cta r 1], 1,
    ?_, by rw [hrost]; exact gridRoster_gridBar r, by simp [cta], by fin_cases p <;> simp, by simp,
    by rw [hinit]; rfl, by omega, hltAW,
    by rw [hgetA]; rfl, by rw [hgetW]; rfl, ?_, ?_, ?_⟩
  · fin_cases r <;> trivial
  · intro x hx ae hae b hb hbc
    obtain ⟨q, hq⟩ := hi.gridBumps x (List.mem_of_mem_take hx) ae b hae hb r hbc
    rw [hq]; exact ⟨by fin_cases q <;> simp, rfl⟩
  · refine ⟨harr1, fun who hwho => ?_⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hwho
    rcases hwho with rfl | rfl
    · exact (hboth 0).2.2
    · exact (hboth 1).2.2
  · rw [hreach]; exact ⟨rfl, rfl, rfl, rfl⟩

/-- Phase-2 single-counter `RoundEdge` (`k = 2`, `ge 4`) on `gridBar r'` from CTA `0`'s second arrival
to CTA `p`'s phase-2 barrier exit. -/
private theorem hb_round2 {P : Type} {l : Launch P} {w : CellWrites} {inp : Inputs} {init : DistState} {s : Config RepPC}
    {g : RepGhost} (hi : RepInvAt w inp init s g)
    (hreach : l.reach = (repairedLocalLaunch w).reach)
    (hrost : l.roster = (repairedLocalLaunch w).roster)
    (hinit : l.initialCount = (repairedLocalLaunch w).initialCount)
    (r' p : Fin 2) (addr : Addr) (h16 : 16 ≤ g.stage r' p) :
    HB l s.history addr (g.iArr2 r' 0) (g.iWait2 r' p) := by
  obtain ⟨_, hltW, hgetW, hboth⟩ := hi.wait2Wit r' p h16
  obtain ⟨h0_14, hltAW, _⟩ := hboth 0
  obtain ⟨_, _, _, hgetA, harr2⟩ := hi.arr2Wit r' 0 h0_14
  refine .single ⟨_, _, hgetA, hgetW, hltAW, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBar r', cta r' 0, cta r' p, .atomic .gpu .release, .atomic .gpu .acquire, [cta r' 0, cta r' 1], 2,
    ?_, by rw [hrost]; exact gridRoster_gridBar r', by simp [cta], by simp, by fin_cases p <;> simp,
    by rw [hinit]; rfl, by omega, hltAW,
    by rw [hgetA]; rfl, by rw [hgetW]; rfl, ?_, ?_, ?_⟩
  · fin_cases r' <;> trivial
  · intro x hx ae hae b hb hbc
    obtain ⟨q, hq⟩ := hi.gridBumps x (List.mem_of_mem_take hx) ae b hae hb r' hbc
    rw [hq]; exact ⟨by fin_cases q <;> simp, rfl⟩
  · refine ⟨harr2, fun who hwho => ?_⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hwho
    rcases hwho with rfl | rfl
    · exact (hboth 0).2.2
    · exact (hboth 1).2.2
  · rw [hreach]; exact ⟨rfl, rfl, rfl, rfl⟩

/-- Cross-rank `SyncEdge.hb_of_readsFrom` on `topk_done_ptr[0]` from `cta r 0`'s sys/release store
to `cta r' 0`'s sys/acquire poll (zero `CountingEdge`s). -/
private theorem hb_topk_sync {P : Type} {l : Launch P} {w : CellWrites} {inp : Inputs} {init : DistState} {s : Config RepPC}
    {g : RepGhost} (hi : RepInvAt w inp init s g)
    (hreach : l.reach = (repairedLocalLaunch w).reach)
    (r r' : Fin 2) (addr : Addr)
    (h0 : r = 0 → 10 ≤ g.stage r' 0) (h1 : r = 1 → 12 ≤ g.stage r' 0) :
    HB l s.history addr (g.iPub r 0) (g.iPoll r' r) := by
  obtain ⟨hpub, hlt, _, hgetPoll⟩ := hi.pollWit r' r h0 h1
  obtain ⟨_, _, hgetPub⟩ := hi.pubWit r hpub
  refine SyncEdge.hb_of_readsFrom
    (c := .word (topkDoneCell r.val)) (m := .atomic .sys .release)
    ⟨.word (topkDoneCell r.val), .atomic .sys .release, .atomic .sys .acquire, rfl, rfl, by rw [hreach]; exact ⟨rfl, rfl, trivial, trivial⟩⟩
    (by rw [hgetPub]; rfl) (by rw [hgetPoll]; rfl) rfl ?_
  refine ⟨hlt, fun k x hgt hlt' hget => ?_, by simp [Counter.IsBarrier]⟩
  intro ak md hacc hw
  have hcls := hi.accessCls k x (topkDoneCell r.val) ak md hget hacc
  cases hcls with
  | gemmDone r0 hq => exact absurd (congrArg Addr.region hq) (by simp [gemmDoneCell, topkDoneCell])
  | gemmData r0 c0 p0 hq => exact absurd (congrArg Addr.region hq) (by simp [gemmCell, topkDoneCell])
  | topkDone r0 hq hcase =>
    have hrr : r = r0 := by fin_cases r <;> fin_cases r0 <;> simp [topkDoneCell] at hq ⊢
    subst hrr
    rcases hcase with ⟨_, _, hkEq, _⟩ | ⟨rfl, _⟩
    · omega
    · simp [AccessKind.writes] at hw
  | reduceBuf r0 p0 hq => exact absurd (congrArg Addr.region hq) (by simp [reduceCell, topkDoneCell])
  | outBuf r0 p0 hq => exact absurd (congrArg Addr.region hq) (by simp [outCell, topkDoneCell])

/-- Full HB chain from `cta r p`'s `symm_reduce_buffer` store (`iLocal r p`) to `cta r' p`'s
`symm_reduce_buffer` load (`iAll r' p`) — PO on same rank, or the 7-edge chain
`localStore →PO→ arr1 →RoundEdge(k=1)→ wait1 →PO→ pub →SyncEdge(ReadsFrom)→ poll →PO→ arr2 →RoundEdge(k=2)→ wait2 →PO→ allreduce`
across ranks (zero `CountingEdge`s). -/
private theorem hb_local_to_allreduce {P : Type} {l : Launch P} {w : CellWrites} {inp : Inputs} {init : DistState} {s : Config RepPC}
    {g : RepGhost} (hi : RepInvAt w inp init s g)
    (hreach : l.reach = (repairedLocalLaunch w).reach)
    (hrost : l.roster = (repairedLocalLaunch w).roster)
    (hinit : l.initialCount = (repairedLocalLaunch w).initialCount)
    (r r' p : Fin 2) (h17 : g.stage r' p = 17) :
    3 ≤ g.stage r p ∧ g.iLocal r p < g.iAll r' p ∧
    HB l s.history (reduceCell r.val p.val) (g.iLocal r p) (g.iAll r' p) := by
  obtain ⟨hw2All, _, hgetAll⟩ := hi.allWit r' p h17
  obtain ⟨_, _, hgetW2, hboth2⟩ := hi.wait2Wit r' p (by omega)
  have h0_14 := (hboth2 0).1
  obtain ⟨_, _, hpollOrd, hgetA2, _⟩ := hi.arr2Wit r' 0 h0_14
  have hpoll0 : 10 ≤ g.stage r' 0 := by omega
  have hpoll1 : 12 ≤ g.stage r' 0 := by omega
  obtain ⟨hpub, _, _, hgetPoll⟩ := hi.pollWit r' r (fun _ => hpoll0) (fun _ => hpoll1)
  obtain ⟨hw1Pub, _, hgetPub⟩ := hi.pubWit r hpub
  obtain ⟨_, _, hgetW1, hboth1⟩ := hi.wait1Wit r 0 (by omega)
  have hp4 := (hboth1 p).1
  obtain ⟨hlocA1, _, hgetA1, _⟩ := hi.arr1Wit r p hp4
  obtain ⟨_, hgetLoc⟩ := hi.localWit r p (by omega)
  have h1 : HB l s.history (reduceCell r.val p.val) (g.iLocal r p) (g.iArr1 r p) :=
    hb_po hgetLoc hgetA1 hlocA1 rfl rfl
  have h2 : HB l s.history (reduceCell r.val p.val) (g.iArr1 r p) (g.iWait1 r 0) :=
    hb_round1 hi hreach hrost hinit r p (reduceCell r.val p.val) (by omega)
  have h3 : HB l s.history (reduceCell r.val p.val) (g.iWait1 r 0) (g.iPub r 0) :=
    hb_po hgetW1 hgetPub hw1Pub rfl rfl
  have h4 : HB l s.history (reduceCell r.val p.val) (g.iPub r 0) (g.iPoll r' r) :=
    hb_topk_sync hi hreach r r' (reduceCell r.val p.val) (fun _ => hpoll0) (fun _ => hpoll1)
  have h5 : HB l s.history (reduceCell r.val p.val) (g.iPoll r' r) (g.iArr2 r' 0) := by
    have hlt : g.iPoll r' r < g.iArr2 r' 0 := by
      fin_cases r; exact (hpollOrd rfl).1; exact (hpollOrd rfl).2
    exact hb_po hgetPoll hgetA2 hlt rfl rfl
  have h6 : HB l s.history (reduceCell r.val p.val) (g.iArr2 r' 0) (g.iWait2 r' p) :=
    hb_round2 hi hreach hrost hinit r' p (reduceCell r.val p.val) (by omega)
  have h7 : HB l s.history (reduceCell r.val p.val) (g.iWait2 r' p) (g.iAll r' p) :=
    hb_po hgetW2 hgetAll hw2All rfl rfl
  have hchain : HB l s.history (reduceCell r.val p.val) (g.iLocal r p) (g.iAll r' p) :=
    (((((h1.trans h2).trans h3).trans h4).trans h5).trans h6).trans h7
  exact ⟨by omega, hchain.lt, hchain⟩

private theorem not_dataRace_of_repInv_for {P : Type} {l : Launch P} {w : CellWrites} {inp : Inputs} {init : DistState}
    {s : Config RepPC} {g : RepGhost} (hi : RepInvAt w inp init s g)
    (hreach : l.reach = (repairedLocalLaunch w).reach)
    (hrost : l.roster = (repairedLocalLaunch w).roster)
    (hinit : l.initialCount = (repairedLocalLaunch w).initialCount) :
    ¬ DataRace l s.history := by
  rintro ⟨i, j, x, y, q, k, k', m, m', hij, hxi, hyj, hax, hay, hwr, hna, hnhb⟩
  have hcx := hi.accessCls i x q k m hxi hax
  have hcy := hi.accessCls j y q k' m' hyj hay
  cases hcx with
  | gemmDone r1 hq1 hk1 hm1 =>
    subst hk1; subst hm1
    cases hcy with
    | gemmDone _ _ hk2 _ => subst hk2; simp [AccessKind.writes] at hwr
    | gemmData _ _ _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [gemmDoneCell, gemmCell])
    | topkDone _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [gemmDoneCell, topkDoneCell])
    | reduceBuf _ _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [gemmDoneCell, reduceCell])
    | outBuf _ _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [gemmDoneCell, outCell])
  | gemmData r1 c1 p1 hq1 hk1 hm1 =>
    subst hk1; subst hm1
    cases hcy with
    | gemmDone _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [gemmCell, gemmDoneCell])
    | gemmData _ _ _ _ hk2 _ => subst hk2; simp [AccessKind.writes] at hwr
    | topkDone _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [gemmCell, topkDoneCell])
    | reduceBuf _ _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [gemmCell, reduceCell])
    | outBuf _ _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [gemmCell, outCell])
  | topkDone r1 hq1 hx3 =>
    cases hcy with
    | gemmDone _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [topkDoneCell, gemmDoneCell])
    | gemmData _ _ _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [topkDoneCell, gemmCell])
    | topkDone _ _ hy3 =>
      rcases hx3 with ⟨_, rfl, _⟩ | ⟨_, rfl⟩ <;> rcases hy3 with ⟨_, rfl, _⟩ | ⟨_, rfl⟩ <;>
        exact hna ⟨trivial, trivial⟩
    | reduceBuf _ _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [topkDoneCell, reduceCell])
    | outBuf _ _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [topkDoneCell, outCell])
  | reduceBuf r1 p1 hq1 hx4 =>
    cases hcy with
    | gemmDone _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [reduceCell, gemmDoneCell])
    | gemmData _ _ _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [reduceCell, gemmCell])
    | topkDone _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [reduceCell, topkDoneCell])
    | reduceBuf r2 p2 hq2 hy4 =>
      have heqRP : r1 = r2 ∧ p1 = p2 := by
        have h12 := hq1.symm.trans hq2
        fin_cases r1 <;> fin_cases p1 <;> fin_cases r2 <;> fin_cases p2 <;> simp [reduceCell] at h12 ⊢
      obtain ⟨rfl, rfl⟩ := heqRP
      rcases hx4 with ⟨rfl, rfl, hiEq, _⟩ | ⟨r', rfl, rfl, hiEq, h17⟩
      · rcases hy4 with ⟨rfl, rfl, hjEq, _⟩ | ⟨r', rfl, rfl, hjEq, h17⟩
        · omega
        · rw [hq1, hiEq, hjEq] at hnhb
          exact hnhb (hb_local_to_allreduce hi hreach hrost hinit r1 r' p1 h17).2.2
      · rcases hy4 with ⟨rfl, rfl, hjEq, _⟩ | ⟨_, rfl, rfl, _, _⟩
        · have hlt := (hb_local_to_allreduce hi hreach hrost hinit r1 r' p1 h17).2.1
          omega
        · simp [AccessKind.writes] at hwr
    | outBuf _ _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [reduceCell, outCell])
  | outBuf r1 p1 hq1 hk1 hm1 hiEq _ =>
    subst hk1; subst hm1
    cases hcy with
    | gemmDone _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [outCell, gemmDoneCell])
    | gemmData _ _ _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [outCell, gemmCell])
    | topkDone _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [outCell, topkDoneCell])
    | reduceBuf _ _ hq2 => exact absurd (congrArg Addr.region (hq1.symm.trans hq2)) (by simp [outCell, reduceCell])
    | outBuf r2 p2 hq2 _ _ hjEq _ =>
      have heqRP : r1 = r2 ∧ p1 = p2 := by
        have h12 := hq1.symm.trans hq2
        fin_cases r1 <;> fin_cases p1 <;> fin_cases r2 <;> fin_cases p2 <;> simp [outCell] at h12 ⊢
      obtain ⟨rfl, rfl⟩ := heqRP
      omega

/-- Every reachable prefix of `repairedLocalLaunch w` from `ValidInit inp init` is race-free
(using only PO + single-counter two-phase `RoundEdge` + `SyncEdge.hb_of_readsFrom`, zero `CountingEdge`s). -/
theorem repairedLocal_drf (w : CellWrites) {inp : Inputs} {init : DistState}
    (hv : ValidInit inp init) : DRF (repairedLocalLaunch w) init :=
  fun _ _ run => let ⟨_, hi⟩ := repInv_of_run hv run; not_dataRace_of_repInv_for hi rfl rfl rfl

/-- Helper: every ready segment at a `RepInv` state has an enabled `step`. -/
private theorem ready_step_of_repInv {w : CellWrites} {inp : Inputs} {init : DistState}
    {s : Config RepPC} {g : RepGhost} (hi : RepInvAt w inp init s g) (r p : Fin 2) (pc : RepPC)
    (atPC : s.pc (cta r p) = some (.ready pc)) :
    ∃ u, step (repairedLocalLaunch w) s (.agent (cta r p)) u := by
  have hpcCur := hi.pcAt r p
  rw [atPC] at hpcCur
  have hstCases := stage_pc_eq (hi.valid r p) hpcCur.symm
  have hcurPC : activePC p pc = Bool.true ∧ CutGuard r p pc (s.mem.view (cta r p)) := by
    rcases hstCases with ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ |
      ⟨hst, hp0, rfl⟩ | ⟨hst, hp0, rfl⟩ | ⟨hst, hp0, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩
    · exact ⟨rfl, hi.view0 r p hst⟩
    all_goals try subst hp0
    all_goals exact ⟨rfl, hi.viewCore r _ (by omega) (by omega)⟩
  have hnf := not_inFlight_of_noInit hi.noInit
  by_cases hloc : pc = .localReduce
  · subst hloc
    obtain ⟨σ', hrun, hreads, hwrites, _⟩ :=
      cut_segment_localReduce hcurPC.2 (hi.gemmData r 0 p) (hi.gemmData r 1 p)
    refine ⟨_, step.segment atPC rfl (by rw [localLaunch_program_cta]; rfl) ?_ (by rw [localLaunch_program_cta]; exact hrun)⟩
    intro q hq
    rw [localLaunch_program_cta, hreads, hwrites] at hq
    refine ⟨?_, hnf q⟩
    rcases hq with (rfl | rfl) | rfl <;> fin_cases r <;> fin_cases p <;>
      exact ⟨trivial, Or.inl rfl⟩
  · by_cases hall : pc = .allreduce
    · subst hall
      have hst16 : g.stage r p = 16 := by
        rcases hstCases with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, h⟩ | ⟨hst, _⟩ <;> try cases h
        exact hst
      have hredBoth : ∀ r0 : Fin 2, 3 ≤ g.stage r0 p := by
        intro r0
        have hw2 := hi.wait2Wit r p (by omega)
        have hq0 := (hw2.2.2.2 0).1
        have hpoll := hi.pollWit r r0 (fun _ => by omega) (fun _ => by omega)
        have hw1 := (hi.wait1Wit r0 0 (by have := hpoll.1; omega)).2.2.2 p
        omega
      obtain ⟨σ', hrun, hreads, hwrites, _⟩ :=
        cut_segment_allreduce hcurPC.2 (hi.reduceBuf 0 p (hredBoth 0)) (hi.reduceBuf 1 p (hredBoth 1))
      refine ⟨_, step.segment atPC rfl (by rw [localLaunch_program_cta]; rfl) ?_ (by rw [localLaunch_program_cta]; exact hrun)⟩
      intro q hq
      rw [localLaunch_program_cta, hreads, hwrites] at hq
      refine ⟨?_, hnf q⟩
      rcases hq with (rfl | rfl) | rfl
      · exact ⟨trivial, Or.inr rfl⟩
      · exact ⟨trivial, Or.inr rfl⟩
      · exact ⟨trivial, Or.inl rfl⟩
    · obtain ⟨σ', hrun, hreads, hwrites, _⟩ := cut_segment_pure hcurPC.1 hcurPC.2 ⟨hloc, hall⟩
      refine ⟨_, step.segment atPC rfl (by rw [localLaunch_program_cta]; rfl) ?_ (by rw [localLaunch_program_cta]; exact hrun)⟩
      intro q hq; rw [localLaunch_program_cta, hreads, hwrites] at hq; simp at hq

/-- Every waiting CTA at a `RepInv` state either has an enabled `step` or is legitimately `BlockedGroup`. -/
private theorem waiting_step_or_blocked {w : CellWrites} {inp : Inputs} {init : DistState}
    {s : Config RepPC} {g : RepGhost} (hi : RepInvAt w inp init s g) (r p : Fin 2) {h t k}
    (atPC : s.pc (cta r p) = some (.waiting h t k)) :
    (∃ u, step (repairedLocalLaunch w) s (.agent (cta r p)) u) ∨
      ((∀ x ∈ h :: t, x.actor.within (cta r p)) ∧ BlockedGroup (repairedLocalLaunch w) (cta r p) s.toMachine (h :: t)) := by
  have hpcCur := hi.pcAt r p
  rw [atPC] at hpcCur
  have hstCases := stage_wait_eq (hi.valid r p) hpcCur.symm
  have hnf := not_inFlight_of_noInit hi.noInit
  have hnoPend : ∀ x, ¬ PendingFence s.toMachine x := by
    intro x hf; rcases hf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hi.pending] at ho <;> cases ho
  have hselfW : (cta r p).within (cta r p) := by simp [cta, Agent.within, Agent.cta?]
  rcases hstCases with hst | hst | hst | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | ⟨hst, rfl⟩ | hst | hst
  · -- Stage 1: wait gemmDoneCell == 1 (always enabled!)
    simp only [expectedCursor, hst, Option.some.injEq, Cursor.waiting.injEq] at hpcCur
    obtain ⟨rfl, rfl, rfl⟩ := hpcCur
    left; refine ⟨_, step.fire atPC (by simp [gWaitGemm, SiteEvent.emission, hselfW])
      (.cons (by intro k' q m hq; simp [gWaitGemm, SiteEvent.emission, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
             (fun _ q _ _ => hnf q) (hnoPend _)
             (Fire.wait (cta r p) (.word (gemmDoneCell r.val)) .eq 1 (.atomic .gpu .acquire) 1
               (by change (s.mem.cell (gemmDoneCell r.val)).readAs .nat = some 1; rw [hi.gemmDone r]; rfl) rfl)
             (.nil _))⟩
  · -- Stage 3: bump gridBar r (always enabled!)
    simp only [expectedCursor, hst, Option.some.injEq, Cursor.waiting.injEq] at hpcCur
    obtain ⟨rfl, rfl, rfl⟩ := hpcCur
    left; refine ⟨_, step.fire atPC (by simp [gBumpGrid, SiteEvent.emission, hselfW])
      (.cons (by intro k' q m hq; simp [gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses, gridBar] at hq)
             (fun _ q _ _ => hnf q) (hnoPend _)
             (Fire.bump (cta r p) ⟨gridBar r, .add, 1, .atomic .gpu .release⟩
               (Counter.value (repairedLocalLaunch w).initialCount s.trace (gridBar r))
               (fun _ => by fin_cases r <;> rfl))
             (.nil _))⟩
  · -- Stage 5: wait gridBar r >= 2 (enabled iff count >= 2, else blocked!)
    simp only [expectedCursor, hst, Option.some.injEq, Cursor.waiting.injEq] at hpcCur
    obtain ⟨rfl, rfl, rfl⟩ := hpcCur
    have hread : s.toMachine.count? (repairedLocalLaunch w).initialCount (gridBar r) =
        some (Counter.value (repairedLocalLaunch w).initialCount s.trace (gridBar r)) := by fin_cases r <;> rfl
    by_cases hge : 2 ≤ Counter.value (repairedLocalLaunch w).initialCount s.trace (gridBar r)
    · left; refine ⟨_, step.fire atPC (by simp [gWaitGrid, SiteEvent.emission, hselfW])
        (.cons (by intro k' q m hq; simp [gWaitGrid, SiteEvent.emission, Event.accesses, gridBar] at hq)
               (fun _ q _ _ => hnf q) (hnoPend _)
               (Fire.wait (cta r p) (gridBar r) .ge 2 (.atomic .gpu .acquire) _ hread hge)
               (.nil _))⟩
    · right
      refine ⟨by simp [gWaitGrid, SiteEvent.emission, hselfW],
        [], _, [], s.toMachine, [], rfl, .nil _,
        by intro k' q m hq; simp [gWaitGrid, SiteEvent.emission, Event.accesses, gridBar] at hq,
        fun _ q _ _ => hnf q,
        Or.inr ⟨gridBar r, .ge, 2, .atomic .gpu .acquire, _, rfl, rfl, hread, hge⟩⟩
  · -- Stage 7 (p = 0): store topkDoneCell r := 1 (always enabled!)
    simp only [expectedCursor, hst, Option.some.injEq, Cursor.waiting.injEq] at hpcCur
    obtain ⟨rfl, rfl, rfl⟩ := hpcCur
    left; refine ⟨_, step.fire atPC (by simp [gStoreTopk, SiteEvent.emission, hselfW])
      (.cons (by intro k' q m hq; simp [gStoreTopk, SiteEvent.emission, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
             (fun _ q _ _ => hnf q) (hnoPend _)
             (Fire.store (cta r 0) (topkDoneCell r.val) (.atomic .sys .release) (.of .nat 1))
             (.nil _))⟩
  · -- Stage 9 (p = 0): poll topkDoneCell 0 == 1 (enabled iff 8 ≤ stage 0 0, else blocked!)
    simp only [expectedCursor, hst, Option.some.injEq, Cursor.waiting.injEq] at hpcCur
    obtain ⟨rfl, rfl, rfl⟩ := hpcCur
    have hread : s.toMachine.count? (repairedLocalLaunch w).initialCount (.word (topkDoneCell 0)) =
        some (if 8 ≤ g.stage 0 0 then 1 else 0) := by
      change (s.mem.cell (topkDoneCell (0 : Fin 2).val)).readAs .nat = _; rw [hi.topkDone 0]; split <;> rfl
    by_cases h8 : 8 ≤ g.stage 0 0
    · left; refine ⟨_, step.fire atPC (by simp [gPollTopk, SiteEvent.emission, hselfW])
        (.cons (by intro k' q m hq; simp [gPollTopk, SiteEvent.emission, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr rfl⟩)
               (fun _ q _ _ => hnf q) (hnoPend _)
               (Fire.wait (cta r 0) (.word (topkDoneCell 0)) .eq 1 (.atomic .sys .acquire) 1 (by simpa [h8] using hread) rfl)
               (.nil _))⟩
    · right
      refine ⟨by simp [gPollTopk, SiteEvent.emission, hselfW],
        [], _, [], s.toMachine, [], rfl, .nil _,
        by intro k' q m hq; simp [gPollTopk, SiteEvent.emission, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr rfl⟩,
        fun _ q _ _ => hnf q,
        Or.inr ⟨.word (topkDoneCell 0), .eq, 1, .atomic .sys .acquire, 0, rfl, rfl, by simpa [h8] using hread, by simp [Cmp.holds]⟩⟩
  · -- Stage 11 (p = 0): poll topkDoneCell 1 == 1 (enabled iff 8 ≤ stage 1 0, else blocked!)
    simp only [expectedCursor, hst, Option.some.injEq, Cursor.waiting.injEq] at hpcCur
    obtain ⟨rfl, rfl, rfl⟩ := hpcCur
    have hread : s.toMachine.count? (repairedLocalLaunch w).initialCount (.word (topkDoneCell 1)) =
        some (if 8 ≤ g.stage 1 0 then 1 else 0) := by
      change (s.mem.cell (topkDoneCell (1 : Fin 2).val)).readAs .nat = _; rw [hi.topkDone 1]; split <;> rfl
    by_cases h8 : 8 ≤ g.stage 1 0
    · left; refine ⟨_, step.fire atPC (by simp [gPollTopk, SiteEvent.emission, hselfW])
        (.cons (by intro k' q m hq; simp [gPollTopk, SiteEvent.emission, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr rfl⟩)
               (fun _ q _ _ => hnf q) (hnoPend _)
               (Fire.wait (cta r 0) (.word (topkDoneCell 1)) .eq 1 (.atomic .sys .acquire) 1 (by simpa [h8] using hread) rfl)
               (.nil _))⟩
    · right
      refine ⟨by simp [gPollTopk, SiteEvent.emission, hselfW],
        [], _, [], s.toMachine, [], rfl, .nil _,
        by intro k' q m hq; simp [gPollTopk, SiteEvent.emission, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr rfl⟩,
        fun _ q _ _ => hnf q,
        Or.inr ⟨.word (topkDoneCell 1), .eq, 1, .atomic .sys .acquire, 0, rfl, rfl, by simpa [h8] using hread, by simp [Cmp.holds]⟩⟩
  · -- Stage 13: phase-2 bump gridBar r (always enabled!)
    simp only [expectedCursor, hst, Option.some.injEq, Cursor.waiting.injEq] at hpcCur
    obtain ⟨rfl, rfl, rfl⟩ := hpcCur
    left; refine ⟨_, step.fire atPC (by simp [gBumpGrid, SiteEvent.emission, hselfW])
      (.cons (by intro k' q m hq; simp [gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses, gridBar] at hq)
             (fun _ q _ _ => hnf q) (hnoPend _)
             (Fire.bump (cta r p) ⟨gridBar r, .add, 1, .atomic .gpu .release⟩
               (Counter.value (repairedLocalLaunch w).initialCount s.trace (gridBar r))
               (fun _ => by fin_cases r <;> rfl))
             (.nil _))⟩
  · -- Stage 15: phase-2 wait gridBar r >= 4 (enabled iff count >= 4, else blocked!)
    simp only [expectedCursor, hst, Option.some.injEq, Cursor.waiting.injEq] at hpcCur
    obtain ⟨rfl, rfl, rfl⟩ := hpcCur
    have hread : s.toMachine.count? (repairedLocalLaunch w).initialCount (gridBar r) =
        some (Counter.value (repairedLocalLaunch w).initialCount s.trace (gridBar r)) := by fin_cases r <;> rfl
    by_cases hge : 4 ≤ Counter.value (repairedLocalLaunch w).initialCount s.trace (gridBar r)
    · left; refine ⟨_, step.fire atPC (by simp [gWaitGrid, SiteEvent.emission, hselfW])
        (.cons (by intro k' q m hq; simp [gWaitGrid, SiteEvent.emission, Event.accesses, gridBar] at hq)
               (fun _ q _ _ => hnf q) (hnoPend _)
               (Fire.wait (cta r p) (gridBar r) .ge 4 (.atomic .gpu .acquire) _ hread hge)
               (.nil _))⟩
    · right
      refine ⟨by simp [gWaitGrid, SiteEvent.emission, hselfW],
        [], _, [], s.toMachine, [], rfl, .nil _,
        by intro k' q m hq; simp [gWaitGrid, SiteEvent.emission, Event.accesses, gridBar] at hq,
        fun _ q _ _ => hnf q,
        Or.inr ⟨gridBar r, .ge, 4, .atomic .gpu .acquire, _, rfl, rfl, hread, hge⟩⟩

/-- No reachable configuration of `repairedLocalLaunch w` from `ValidInit inp init` faults. -/
theorem repairedLocal_no_fault (w : CellWrites) {inp : Inputs} {init : DistState}
    (hv : ValidInit inp init) :
    ∀ sched final, Run (repairedLocalLaunch w) ((repairedLocalLaunch w).initial init) sched final →
      ¬ Fault (repairedLocalLaunch w) final := by
  intro sched final run hfault
  obtain ⟨g, hi⟩ := repInv_of_run hv run
  rcases hfault with ⟨a, cur, atPC, hno, hwhy⟩ | ⟨o, ho, _⟩
  · obtain ⟨r, p, rfl⟩ := hi.dom a (by simp [atPC])
    cases cur with
    | ready pc => exact hno (ready_step_of_repInv hi r p pc atPC)
    | waiting h t k =>
      rcases waiting_step_or_blocked hi r p atPC with hstep | hblk
      · exact hno hstep
      · exact hwhy hblk
  · rw [hi.pending] at ho; cases ho

/-- Full `Safe` (unconditional `SoundLaunch`, `DRF`, and zero `Fault` on every reachable prefix). -/
theorem repairedLocal_safe (w : CellWrites) {inp : Inputs} {init : DistState}
    (hv : ValidInit inp init) : Safe (repairedLocalLaunch w) init :=
  ⟨repairedLocal_sound w, repairedLocal_drf w hv, repairedLocal_no_fault w hv⟩

/-- Progress measure for `CanCompleteFromEveryPrefix`: remaining stage steps across all 4 CTAs. -/
private def remSteps (stage : Fin 2 → Fin 2 → Nat) : Nat :=
  (17 - stage 0 0) + (17 - stage 0 1) + (17 - stage 1 0) + (17 - stage 1 1)

private theorem min_cta_exists (stage : Fin 2 → Fin 2 → Nat)
    (hpos : 0 < remSteps stage) :
    ∃ r p : Fin 2, stage r p < 17 ∧ ∀ r' p' : Fin 2, stage r p ≤ stage r' p' := by
  have hall : ∃ r p : Fin 2, stage r p < 17 := by
    by_contra h; push_neg at h
    have h00 := h 0 0; have h01 := h 0 1; have h10 := h 1 0; have h11 := h 1 1
    simp [remSteps] at hpos; omega
  -- Take the minimum over the 4 finite pairs (0,0), (0,1), (1,0), (1,1).
  have hle_all : ∀ v : Nat, v ≤ stage 0 0 → v ≤ stage 0 1 → v ≤ stage 1 0 → v ≤ stage 1 1 →
      ∀ r' p' : Fin 2, v ≤ stage r' p' := by
    intro v h0 h1 h2 h3 r' p'
    by_cases hr : r' = 0
    · subst hr
      by_cases hp : p' = 0
      · subst hp; exact h0
      · rw [fin2_eq_one_of_ne_zero hp]; exact h1
    · rw [fin2_eq_one_of_ne_zero hr]
      by_cases hp : p' = 0
      · subst hp; exact h2
      · rw [fin2_eq_one_of_ne_zero hp]; exact h3
  have hlt_of_min : ∀ r p : Fin 2, (∀ r' p' : Fin 2, stage r p ≤ stage r' p') → stage r p < 17 := by
    intro r p hmin; obtain ⟨r', p', hlt⟩ := hall; exact Nat.lt_of_le_of_lt (hmin r' p') hlt
  by_cases h00 : stage 0 0 ≤ stage 0 1 ∧ stage 0 0 ≤ stage 1 0 ∧ stage 0 0 ≤ stage 1 1
  · have hm := hle_all (stage 0 0) (Nat.le_refl _) h00.1 h00.2.1 h00.2.2
    exact ⟨0, 0, hlt_of_min 0 0 hm, hm⟩
  · by_cases h01 : stage 0 1 ≤ stage 0 0 ∧ stage 0 1 ≤ stage 1 0 ∧ stage 0 1 ≤ stage 1 1
    · have hm := hle_all (stage 0 1) h01.1 (Nat.le_refl _) h01.2.1 h01.2.2
      exact ⟨0, 1, hlt_of_min 0 1 hm, hm⟩
    · by_cases h10 : stage 1 0 ≤ stage 0 0 ∧ stage 1 0 ≤ stage 0 1 ∧ stage 1 0 ≤ stage 1 1
      · have hm := hle_all (stage 1 0) h10.1 h10.2.1 (Nat.le_refl _) h10.2.2
        exact ⟨1, 0, hlt_of_min 1 0 hm, hm⟩
      · have hm := hle_all (stage 1 1) (by omega) (by omega) (by omega) (Nat.le_refl _)
        exact ⟨1, 1, hlt_of_min 1 1 hm, hm⟩

/-- At any `RepInvAt` state with a minimum-stage CTA `< 17`, that CTA has an enabled `step`
strictly reducing `remSteps`. -/
private theorem min_cta_progress {w : CellWrites} {inp : Inputs} {init : DistState}
    {s : Config RepPC} {g : RepGhost} (hi : RepInvAt w inp init s g) (r p : Fin 2)
    (hlt : g.stage r p < 17) (hmin : ∀ r' p' : Fin 2, g.stage r p ≤ g.stage r' p') :
    ∃ u g', step (repairedLocalLaunch w) s (.agent (cta r p)) u ∧
      RepInvAt w inp init u g' ∧ remSteps g'.stage < remSteps g.stage := by
  have hst := hi.pcAt r p
  have hfin : ∀ u, step (repairedLocalLaunch w) s (.agent (cta r p)) u →
      ∃ g', RepInvAt w inp init u g' ∧ remSteps g'.stage < remSteps g.stage := by
    intro u st
    obtain ⟨g', hu, hmono, r0, p0, hstrict⟩ := repInvAt_step hi st
    refine ⟨g', hu, ?_⟩
    have hle : ∀ a b : Fin 2, g'.stage a b ≤ 17 := fun a b => (hu.valid a b).1
    have m00 := hmono 0 0; have m01 := hmono 0 1; have m10 := hmono 1 0; have m11 := hmono 1 1
    have b00 := hle 0 0; have b01 := hle 0 1; have b10 := hle 1 0; have b11 := hle 1 1
    by_cases hr : r0 = 0
    · subst hr
      by_cases hp : p0 = 0
      · subst hp; simp [remSteps]; omega
      · rw [fin2_eq_one_of_ne_zero hp] at hstrict; simp [remSteps]; omega
    · rw [fin2_eq_one_of_ne_zero hr] at hstrict
      by_cases hp : p0 = 0
      · subst hp; simp [remSteps]; omega
      · rw [fin2_eq_one_of_ne_zero hp] at hstrict; simp [remSteps]; omega
  cases hcur : s.pc (cta r p) with
  | none =>
    rw [hcur] at hst
    match hb : g.stage r p with
    | b =>
      rw [hb] at hst hlt
      interval_cases b <;> simp [expectedCursor] at hst
  | some cur =>
    cases cur with
    | ready pc =>
      obtain ⟨u, st⟩ := ready_step_of_repInv hi r p pc hcur
      obtain ⟨g', hu, hdec⟩ := hfin u st
      exact ⟨u, g', st, hu, hdec⟩
    | waiting h t k =>
      rcases waiting_step_or_blocked hi r p hcur with ⟨u, st⟩ | ⟨_, pre, x, post, mid, _, heq, hfg, _, _, hwhy⟩
      · obtain ⟨g', hu, hdec⟩ := hfin u st
        exact ⟨u, g', st, hu, hdec⟩
      · exfalso
        have hstCases := stage_wait_eq (hi.valid r p) (by rw [← hcur]; exact hst.symm)
        have htNil : t = [] := by
          rcases hstCases with h' | h' | h' | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | h' | h' <;>
            rw [h', hcur] at hst <;> simp [expectedCursor] at hst <;> exact hst.2.1
        subst htNil
        have hpre : mid = s.toMachine ∧ x = h := by
          cases pre with
          | nil => cases hfg; cases heq; exact ⟨rfl, rfl⟩
          | cons y ys =>
            simp only [List.cons_append, List.cons.injEq] at heq
            exact absurd heq.2 (by simp)
        rcases hpre with ⟨rfl, rfl⟩
        rcases hwhy with hpf | ⟨c, cmp, n, m', actual, _, hev, hread, hnh⟩
        · rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hi.pending] at ho <;> cases ho
        · rcases hstCases with h' | h' | h' | ⟨h', rfl⟩ | ⟨h', rfl⟩ | ⟨h', rfl⟩ | h' | h' <;>
            rw [h', hcur] at hst <;> simp [expectedCursor] at hst <;> rw [hst.1] at hev
          · simp [gWaitGemm, SiteEvent.emission] at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩
            have h1 : s.toMachine.count? (repairedLocalLaunch w).initialCount (.word (gemmDoneCell r.val)) = some 1 := by
              change (s.mem.cell (gemmDoneCell r.val)).readAs .nat = some 1; rw [hi.gemmDone r]; rfl
            rw [h1] at hread; cases hread; exact hnh rfl
          · simp [gBumpGrid, SiteEvent.emission] at hev
          · simp [gWaitGrid, SiteEvent.emission] at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩
            have hrc : s.toMachine.count? (repairedLocalLaunch w).initialCount (gridBar r) =
                some (Counter.value (repairedLocalLaunch w).initialCount s.trace (gridBar r)) := by fin_cases r <;> rfl
            rw [hrc, hi.gridVal r] at hread; cases hread
            have h0 : 5 ≤ g.stage r 0 := h' ▸ hmin r 0
            have h1 : 5 ≤ g.stage r 1 := h' ▸ hmin r 1
            have ha0 : 1 ≤ arrCount (g.stage r 0) := by
              simp only [arrCount]; by_cases h14 : 14 ≤ g.stage r 0 <;> simp [h14, show 4 ≤ g.stage r 0 by omega]
            have ha1 : 1 ≤ arrCount (g.stage r 1) := by
              simp only [arrCount]; by_cases h14 : 14 ≤ g.stage r 1 <;> simp [h14, show 4 ≤ g.stage r 1 by omega]
            exact hnh (by change 2 ≤ _; omega)
          · simp [gStoreTopk, SiteEvent.emission] at hev
          · simp [gPollTopk, SiteEvent.emission] at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩
            have h0 : 8 ≤ g.stage 0 0 := by have := hmin 0 0; omega
            have h1 : s.toMachine.count? (repairedLocalLaunch w).initialCount (.word (topkDoneCell 0)) = some 1 := by
              change (s.mem.cell (topkDoneCell 0)).readAs .nat = some 1
              have htk := hi.topkDone 0; dsimp at htk; rw [htk]; simp [h0]
            rw [h1] at hread; cases hread; exact hnh rfl
          · simp [gPollTopk, SiteEvent.emission] at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩
            have h1' : 8 ≤ g.stage 1 0 := by have := hmin 1 0; omega
            have h1 : s.toMachine.count? (repairedLocalLaunch w).initialCount (.word (topkDoneCell 1)) = some 1 := by
              change (s.mem.cell (topkDoneCell 1)).readAs .nat = some 1
              have htk := hi.topkDone 1; dsimp at htk; rw [htk]; simp [h1']
            rw [h1] at hread; cases hread; exact hnh rfl
          · simp [gBumpGrid, SiteEvent.emission] at hev
          · simp [gWaitGrid, SiteEvent.emission] at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩
            have hrc : s.toMachine.count? (repairedLocalLaunch w).initialCount (gridBar r) =
                some (Counter.value (repairedLocalLaunch w).initialCount s.trace (gridBar r)) := by fin_cases r <;> rfl
            rw [hrc, hi.gridVal r] at hread; cases hread
            have h0 : 15 ≤ g.stage r 0 := h' ▸ hmin r 0
            have h1 : 15 ≤ g.stage r 1 := h' ▸ hmin r 1
            have ha0 : arrCount (g.stage r 0) = 2 := by unfold arrCount; split <;> omega
            have ha1 : arrCount (g.stage r 1) = 2 := by unfold arrCount; split <;> omega
            exact hnh (by change 4 ≤ _; omega)

/-- Every reachable finite prefix of `repairedLocalLaunch w` admits a finite continuation
to `Complete` (deadlock freedom / liveness across all interleavings). -/
theorem repairedLocal_can_complete_from_every_prefix (w : CellWrites) {inp : Inputs} {init : DistState}
    (hv : ValidInit inp init) : CanCompleteFromEveryPrefix (repairedLocalLaunch w) init := by
  have go : ∀ n (s : Config RepPC) (g : RepGhost), RepInvAt w inp init s g → remSteps g.stage ≤ n →
      ∃ rest final, Run (repairedLocalLaunch w) s rest final ∧ Complete final := by
    intro n
    induction n with
    | zero =>
      intro s g hi hle
      refine ⟨[], s, .nil _, fun a => ?_, fun o ho => by rw [hi.pending] at ho; cases ho⟩
      by_cases h : s.pc a = none
      · exact h
      · obtain ⟨r, p, rfl⟩ := hi.dom a h
        have hst17 : g.stage r p = 17 := by
          have hv' := (hi.valid r p).1
          by_cases hr : r = 0
          · subst hr
            by_cases hp : p = 0
            · subst hp; simp [remSteps] at hle; omega
            · rw [fin2_eq_one_of_ne_zero hp] at hv' ⊢; simp [remSteps] at hle; omega
          · rw [fin2_eq_one_of_ne_zero hr] at hv' ⊢
            by_cases hp : p = 0
            · subst hp; simp [remSteps] at hle; omega
            · rw [fin2_eq_one_of_ne_zero hp] at hv' ⊢; simp [remSteps] at hle; omega
        rw [hi.pcAt r p, hst17]; rfl
    | succ n ih =>
      intro s g hi hle
      by_cases hpos : 0 < remSteps g.stage
      · obtain ⟨r, p, hlt, hmin⟩ := min_cta_exists g.stage hpos
        obtain ⟨u, g', st, hu, hdec⟩ := min_cta_progress hi r p hlt hmin
        obtain ⟨rest, final, run, hcomp⟩ := ih u g' hu (Nat.le_of_lt_succ (Nat.lt_of_lt_of_le hdec hle))
        exact ⟨.agent (cta r p) :: rest, final, .cons st run, hcomp⟩
      · exact ih s g hi (by omega)
  intro sched f run
  obtain ⟨g, hi⟩ := repInv_of_run hv run
  exact go (remSteps g.stage) f g hi (Nat.le_refl _)

/-- Non-vacuous completion witness (`Completes`) for `repairedLocalLaunch w`. -/
theorem repairedLocal_completes (w : CellWrites) {inp : Inputs} {init : DistState}
    (hv : ValidInit inp init) : Completes (repairedLocalLaunch w) init := by
  obtain ⟨sched, final, run, hcomp⟩ := repairedLocal_can_complete_from_every_prefix w hv [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, repairedLocal_drf w hv sched final run⟩

/-- Universal functional correctness (`ImplementsAll`) for `repairedLocalLaunch w`:
every completed schedule satisfies `consumerPost inp init final.mem` (exact S3 real
allreduce matching signed `Reference.output`, exact `symm_reduce_buffer` readback,
and exterior frame preservation). -/
theorem repairedLocal_implements_all (w : CellWrites) {inp : Inputs} {init : DistState}
    (hv : ValidInit inp init) :
    ImplementsAll (repairedLocalLaunch w) init (fun f => consumerPost inp init f.mem) := by
  refine ⟨repairedLocal_safe w hv, fun sched final run hcomp => ?_⟩
  obtain ⟨g, hi⟩ := repInv_of_run hv run
  have hall17 : ∀ r p : Fin 2, g.stage r p = 17 := by
    intro r p
    have hnone := hcomp.1 (cta r p)
    rw [hi.pcAt r p] at hnone
    have h17 := (hi.valid r p).1
    match hb : g.stage r p with
    | b =>
      rw [hb] at hnone h17
      interval_cases b <;> simp [expectedCursor] at hnone ⊢
  refine ⟨fun dst c => hi.outBuf dst c (hall17 dst c),
          fun r c => hi.reduceBuf r c (by rw [hall17 r c]; omega),
          hi.frame⟩

/-! ### Exact lockstep simulation with the raw `agentProgram` launch (`repairedSourceLaunch`) -/

/-- Raw `agentProgram`-backed launch of `arFixedBody` on 2 ranks × 2 CTAs with the exact
same cooperative grid barrier roster `gridRoster`. -/
noncomputable def repairedSourceLaunch (w : CellWrites) : Launch Cursor where
  program
    | .cta ⟨0, [0]⟩ => agentProgram (arArgs 0 0)
    | .cta ⟨0, [1]⟩ => agentProgram (arArgs 0 1)
    | .cta ⟨1, [0]⟩ => agentProgram (arArgs 1 0)
    | .cta ⟨1, [1]⟩ => agentProgram (arArgs 1 1)
    | a => { segment := fun _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ },
             next := fun _ _ => .finish }
  start
    | .cta ⟨0, [0]⟩ => some arFixedBody.start
    | .cta ⟨0, [1]⟩ => some arFixedBody.start
    | .cta ⟨1, [0]⟩ => some arFixedBody.start
    | .cta ⟨1, [1]⟩ => some arFixedBody.start
    | _ => none
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := gridRoster
  cells := w

private def mapCursor (r : Fin 2) : Option (Cursor RepPC) → Option (Cursor Cursor)
  | none => none
  | some (.ready pc) => some (.ready (cursorOf r pc))
  | some (.waiting h t k) => some (.waiting h t (fun vs => cursorOf r (k vs)))

private def SimConfig (sL : Config RepPC) (sS : Config Cursor) : Prop :=
  sS.toMachine = sL.toMachine ∧
  (∀ a, (¬ ∃ r p : Fin 2, a = cta r p) → sS.pc a = none) ∧
  (∀ r p : Fin 2, sS.pc (cta r p) = mapCursor r (sL.pc (cta r p)))

private theorem sourceLaunch_program_cta (w : CellWrites) (r p : Fin 2) :
    (repairedSourceLaunch w).program (cta r p) = agentProgram (arArgs r p) := by
  fin_cases r <;> fin_cases p <;> rfl

private theorem agentProgram_eq_local_of_numRanks {r p : Fin 2} {pc : Cursor} {σ : DistState}
    (hnum : σ.numRanks = 2) :
    ((agentProgram (arArgs r p)).segment pc).run σ = ((agentProgramLocal (arArgs r p)).segment pc).run σ ∧
    ((agentProgram (arArgs r p)).segment pc).reads σ = ((agentProgramLocal (arArgs r p)).segment pc).reads σ ∧
    ((agentProgram (arArgs r p)).segment pc).writes σ = ((agentProgramLocal (arArgs r p)).segment pc).writes σ ∧
    (agentProgram (arArgs r p)).next pc σ = (agentProgramLocal (arArgs r p)).next pc σ := by
  have hnr : σ.numRanks = (arArgs r p).numRanks := hnum
  refine ⟨by simp [agentProgram, agentProgramLocal, prepareLocal_eq_prepareIn hnr],
          by simp [agentProgram, agentProgramLocal, prepareLocal_eq_prepareIn hnr],
          by simp [agentProgram, agentProgramLocal, prepareLocal_eq_prepareIn hnr],
          (agentProgramLocal_next_eq_agentProgram hnr).symm⟩

private theorem resume_eq_cursorOf {r p : Fin 2} {pc : RepPC} {g : SiteGroup}
    (hfg : fixedGroup r p pc = some g) (vs : List (Option MemCell)) :
    (cursorOf r (fixedCont p pc)).resume g vs = cursorOf r (fixedCont p pc) := by
  cases pc <;> fin_cases p <;> simp [fixedGroup, gWaitGemm, gBumpGrid, gWaitGrid, gStoreTopk, gPollTopk] at hfg <;>
    subst hfg <;> rfl

private theorem numRanks_of_repInv {w : CellWrites} {inp : Inputs} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks) (hv : ValidInit inp init)
    {sched : Schedule} {f : Config RepPC}
    (run : Run (repairedLocalLaunch w) ((repairedLocalLaunch w).initial init) sched f) :
    f.mem.numRanks = 2 := by
  have go : ∀ {s t : Config RepPC} {cs}, Run (repairedLocalLaunch w) s cs t →
      RepInv w inp init s → s.mem.numRanks = 2 → t.mem.numRanks = 2 := by
    intro s t cs r
    induction r with
    | nil => exact fun _ h => h
    | @cons s0 _ _ _ _ st _ ih =>
      rintro ⟨g, hi⟩ hn
      obtain ⟨g', hi', _⟩ := repInvAt_step hi st
      apply ih ⟨g', hi'⟩
      cases st with
      | @segment a pc seg mem atPC hcode _ _ success =>
        subst hcode
        obtain ⟨r, p, rfl⟩ := hi.dom a (by simp [atPC])
        have hpcCur := hi.pcAt r p; rw [atPC] at hpcCur
        have hstCases := stage_pc_eq (hi.valid r p) hpcCur.symm
        have hcurPC : activePC p pc = Bool.true ∧ CutGuard r p pc (s0.mem.view (cta r p)) := by
          rcases hstCases with ⟨h, rfl⟩ | ⟨h, rfl⟩ | ⟨h, rfl⟩ | ⟨h, rfl⟩ |
            ⟨h, hp0, rfl⟩ | ⟨h, hp0, rfl⟩ | ⟨h, hp0, rfl⟩ | ⟨h, rfl⟩ | ⟨h, rfl⟩
          · exact ⟨rfl, hi.view0 r p h⟩
          all_goals try subst hp0
          all_goals exact ⟨rfl, hi.viewCore r _ (by omega) (by omega)⟩
        rw [localLaunch_program_cta, (localCtaProgram_of_guard hcurPC.1 hcurPC.2).1, Segment.ofStmts_run_view] at success
        obtain ⟨b', _, rfl⟩ := Option.map_eq_some_iff.mp success
        exact hn
      | @fire a h t k final vs atPC _ events =>
        obtain ⟨r, p, rfl⟩ := hi.dom a (by simp [atPC])
        have hpcCur := hi.pcAt r p; rw [atPC] at hpcCur
        have hstCases := stage_wait_eq (hi.valid r p) hpcCur.symm
        have htNil : t = [] := by
          rcases hstCases with h' | h' | h' | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | h' | h' <;>
            simp [expectedCursor, h'] at hpcCur <;> exact hpcCur.2.1
        subst htNil
        obtain ⟨mem', pend', v, hf, rfl⟩ := fireGroup_singleton events
        cases hf with
        | load _ _ _ => exact hn
        | fence _ _ => exact hn
        | wait _ _ _ _ _ _ _ _ => exact hn
        | initiate _ _ _ => exact hn
        | store _ _ _ _ => exact (hw _ _ _).trans hn
        | update _ _ _ _ => exact (hw _ _ _).trans hn
        | discardAdd _ _ _ _ _ _ => exact (hw _ _ _).trans hn
        | bump _ b _ _ =>
          cases b with
          | mk cnt op amt md =>
            cases cnt with
            | word q =>
              change (w.put s0.mem q _).numRanks = 2
              exact (hw _ _ _).trans hn
            | phase _ _ => exact hn
            | rendezvous _ => exact hn
            | delivered _ => exact hn
      | deliver outstanding _ _ _ _ _ _ => rw [hi.pending] at outstanding; simp at outstanding
  exact go run ⟨initGhost, repInvAt_init hv⟩ hv.1

private theorem simConfig_init (w : CellWrites) (init : DistState) :
    SimConfig ((repairedLocalLaunch w).initial init) ((repairedSourceLaunch w).initial init) := by
  refine ⟨rfl, fun a hna => ?_, fun r p => by fin_cases r <;> fin_cases p <;> rfl⟩
  cases a with
  | cta c =>
    rcases c with ⟨r, pid⟩
    match r, pid with
    | 0, [0] => exact False.elim (hna ⟨0, 0, rfl⟩)
    | 0, [1] => exact False.elim (hna ⟨0, 1, rfl⟩)
    | 1, [0] => exact False.elim (hna ⟨1, 0, rfl⟩)
    | 1, [1] => exact False.elim (hna ⟨1, 1, rfl⟩)
    | 0, [] | 0, _ :: _ :: _ | 0, (_ + 2) :: _
    | 1, [] | 1, _ :: _ :: _ | 1, (_ + 2) :: _
    | _ + 2, _ => simp [Launch.initial, repairedSourceLaunch]
  | rank _ => simp [Launch.initial, repairedSourceLaunch]
  | group _ _ => simp [Launch.initial, repairedSourceLaunch]
  | thread _ _ _ => simp [Launch.initial, repairedSourceLaunch]

private theorem fireGroup_transfer {P Q : Type} {l1 : Launch P} {l2 : Launch Q}
    (hsymm : l1.symm = l2.symm) (hinit : l1.initialCount = l2.initialCount) (hcells : l1.cells = l2.cells)
    {a : Agent} {s final : Machine} {es : List Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l1 a s es final vs) : FireGroup l2 a s es final vs := by
  induction fg with
  | nil => exact .nil _
  | cons acc avail ord fire _ ih =>
    refine .cons (by rw [← hsymm]; exact acc) avail ord ?_ ih
    cases fire with
    | load a p m => exact .load a p m
    | store a p m v => rw [hcells]; exact .store a p m v
    | update a p m f => rw [hcells]; exact .update a p m f
    | fence a m => exact .fence a m
    | wait a c cmp n m old read en => exact .wait a c cmp n m old (by rw [← hinit]; exact read) en
    | bump a b old read => rw [hcells]; exact .bump a b old (fun h => by rw [← hinit]; exact read h)
    | discardAdd a p n m old read => rw [hcells]; exact .discardAdd a p n m old (by rw [← hinit]; exact read)
    | initiate a t sz => exact .initiate a t sz

private theorem sim_step_forward {w : CellWrites} {inp : Inputs} {init : DistState}
    {sL uL : Config RepPC} {sS : Config Cursor} {ch : Choice}
    {g : RepGhost} (hi : RepInvAt w inp init sL g) (hnum : sL.mem.numRanks = 2) (hsim : SimConfig sL sS)
    (st : step (repairedLocalLaunch w) sL ch uL) :
    ∃ uS, step (repairedSourceLaunch w) sS ch uS ∧ SimConfig uL uS := by
  obtain ⟨hmach, hdomS, hpcS⟩ := hsim
  cases st with
  | @deliver pre post o b old outstanding =>
    rw [hi.pending] at outstanding; simp at outstanding
  | @segment a pc seg mem atPC hcode _ access success =>
    subst hcode
    obtain ⟨r, p, rfl⟩ := hi.dom a (by simp [atPC])
    have hpcCur := hi.pcAt r p; rw [atPC] at hpcCur
    have hstCases := stage_pc_eq (hi.valid r p) hpcCur.symm
    have hcurPC : activePC p pc = Bool.true ∧ CutGuard r p pc (sL.mem.view (cta r p)) := by
      rcases hstCases with ⟨h, rfl⟩ | ⟨h, rfl⟩ | ⟨h, rfl⟩ | ⟨h, rfl⟩ |
        ⟨h, hp0, rfl⟩ | ⟨h, hp0, rfl⟩ | ⟨h, hp0, rfl⟩ | ⟨h, rfl⟩ | ⟨h, rfl⟩
      · exact ⟨rfl, hi.view0 r p h⟩
      all_goals try subst hp0
      all_goals exact ⟨rfl, hi.viewCore r _ (by omega) (by omega)⟩
    obtain ⟨cut, hp, hcode, hnext⟩ := activePC_prepare hcurPC.1 hcurPC.2
    obtain ⟨hrunL, hreadsL, hwritesL, hnxL⟩ := agentProgramLocal_eq_of_prepare hp
    obtain ⟨hrunS, hreadsS, hwritesS, hnxS⟩ := agentProgram_eq_local_of_numRanks (r := r) (p := p) (pc := cursorOf r pc) hnum
    have hlocEq := localCtaProgram_of_guard hcurPC.1 hcurPC.2
    have hmemEq : sS.mem = sL.mem := congrArg Machine.mem hmach
    have htrEq : sS.trace = sL.trace := congrArg Machine.trace hmach
    have hatS : sS.pc (cta r p) = some (.ready (cursorOf r pc)) := by
      rw [hpcS r p, atPC]; rfl
    have hsegRunS : ((repairedSourceLaunch w).program (cta r p) |>.segment (cursorOf r pc)).run sS.mem = some mem := by
      rw [sourceLaunch_program_cta, hmemEq, hrunS, hrunL, hcode, ← hlocEq.1, ← localLaunch_program_cta w r p]; exact success
    have hreadsEq : ((repairedSourceLaunch w).program (cta r p) |>.segment (cursorOf r pc)).reads sS.mem =
        ((repairedLocalLaunch w).program (cta r p) |>.segment pc).reads sL.mem := by
      rw [sourceLaunch_program_cta, hmemEq, hreadsS, hreadsL, hcode, ← hlocEq.2.1, localLaunch_program_cta]
    have hwritesEq : ((repairedSourceLaunch w).program (cta r p) |>.segment (cursorOf r pc)).writes sS.mem =
        ((repairedLocalLaunch w).program (cta r p) |>.segment pc).writes sL.mem := by
      rw [sourceLaunch_program_cta, hmemEq, hwritesS, hwritesL, hcode, ← hlocEq.2.2.1, localLaunch_program_cta]
    have haccS : ∀ q, q ∈ (((repairedSourceLaunch w).program (cta r p)).segment (cursorOf r pc)).reads sS.mem ∪
        (((repairedSourceLaunch w).program (cta r p)).segment (cursorOf r pc)).writes sS.mem →
        AccessibleAt (repairedSourceLaunch w).symm (cta r p) q ∧ ¬ InFlight sS.trace q := by
      intro q hq; rw [hreadsEq, hwritesEq] at hq; rw [htrEq]; exact access q hq
    refine ⟨_, step.segment hatS rfl (by rw [sourceLaunch_program_cta]; rfl) haccS hsegRunS, ?_, ?_, ?_⟩
    · cases sS; cases sL; cases hmach
      simp [hreadsEq, hwritesEq]
    · intro b hnb
      have hba : b ≠ cta r p := fun heq => hnb ⟨r, p, heq⟩
      simp only [Function.update_of_ne hba]; exact hdomS b hnb
    · intro r' p'
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
        simp only [Function.update_self, sourceLaunch_program_cta, localLaunch_program_cta, hmemEq,
          hnxS, hnxL, hnext, hlocEq.2.2.2]
        cases hfg : fixedGroup r p pc with
        | none => rfl
        | some g =>
          have htail : g.tail = [] := by
            cases pc <;> fin_cases p <;> simp [fixedGroup] at hfg <;> subst hfg <;> rfl
          simp only [Option.map_some, Next.cursor, mapCursor, htail, List.map_nil]
          congr 2; funext vs; exact resume_eq_cursorOf hfg vs
      · simp only [Function.update_of_ne heq]; exact hpcS r' p'
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨r, p, rfl⟩ := hi.dom a (by simp [atPC])
    have hatS : sS.pc (cta r p) = some (.waiting h t (fun vs => cursorOf r (k vs))) := by
      rw [hpcS r p, atPC]; rfl
    have hevS : FireGroup (repairedSourceLaunch w) (cta r p) sS.toMachine (h :: t) final vs := by
      rw [hmach]
      exact fireGroup_transfer (l1 := repairedLocalLaunch w) (l2 := repairedSourceLaunch w) rfl (by funext c; cases c <;> rfl) rfl events
    refine ⟨_, step.fire hatS owned hevS, rfl, ?_, ?_⟩
    · intro b hnb
      have hba : b ≠ cta r p := fun heq => hnb ⟨r, p, heq⟩
      simp only [Function.update_of_ne hba]; exact hdomS b hnb
    · intro r' p'
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm; simp [mapCursor]
      · simp only [Function.update_of_ne heq]; exact hpcS r' p'

private theorem sim_step_backward {w : CellWrites} {inp : Inputs} {init : DistState}
    {sL : Config RepPC} {sS uS : Config Cursor} {ch : Choice}
    {g : RepGhost} (hi : RepInvAt w inp init sL g) (hnum : sL.mem.numRanks = 2) (hsim : SimConfig sL sS)
    (st : step (repairedSourceLaunch w) sS ch uS) :
    ∃ uL, step (repairedLocalLaunch w) sL ch uL ∧ SimConfig uL uS := by
  obtain ⟨hmach, hdomS, hpcS⟩ := hsim
  cases st with
  | @deliver pre post o b old outstanding =>
    have hp : sS.pending = [] := (congrArg Machine.pending hmach).trans hi.pending
    rw [hp] at outstanding; simp at outstanding
  | @segment a cur seg mem atPC hcode _ access success =>
    subst hcode
    have hdomA : ∃ r p : Fin 2, a = cta r p := by
      by_contra hna; exact absurd atPC (by rw [hdomS a hna]; simp)
    obtain ⟨r, p, rfl⟩ := hdomA
    have hmap := hpcS r p
    rw [atPC] at hmap
    cases hpcL : sL.pc (cta r p) with
    | none => rw [hpcL] at hmap; simp [mapCursor] at hmap
    | some cL =>
      rw [hpcL] at hmap
      cases cL with
      | waiting _ _ _ => simp [mapCursor] at hmap
      | ready pc =>
        simp only [mapCursor, Option.some.injEq, Cursor.ready.injEq] at hmap
        subst hmap
        have hpcCur := hi.pcAt r p; rw [hpcL] at hpcCur
        have hstCases := stage_pc_eq (hi.valid r p) hpcCur.symm
        have hcurPC : activePC p pc = Bool.true ∧ CutGuard r p pc (sL.mem.view (cta r p)) := by
          rcases hstCases with ⟨h, rfl⟩ | ⟨h, rfl⟩ | ⟨h, rfl⟩ | ⟨h, rfl⟩ |
            ⟨h, hp0, rfl⟩ | ⟨h, hp0, rfl⟩ | ⟨h, hp0, rfl⟩ | ⟨h, rfl⟩ | ⟨h, rfl⟩
          · exact ⟨rfl, hi.view0 r p h⟩
          all_goals try subst hp0
          all_goals exact ⟨rfl, hi.viewCore r _ (by omega) (by omega)⟩
        obtain ⟨cut, hp, hcode, hnext⟩ := activePC_prepare hcurPC.1 hcurPC.2
        obtain ⟨hrunL, hreadsL, hwritesL, hnxL⟩ := agentProgramLocal_eq_of_prepare hp
        obtain ⟨hrunS, hreadsS, hwritesS, hnxS⟩ := agentProgram_eq_local_of_numRanks (r := r) (p := p) (pc := cursorOf r pc) hnum
        have hlocEq := localCtaProgram_of_guard hcurPC.1 hcurPC.2
        have hmemEq : sS.mem = sL.mem := congrArg Machine.mem hmach
        have htrEq : sS.trace = sL.trace := congrArg Machine.trace hmach
        have hsegRunL : ((repairedLocalLaunch w).program (cta r p) |>.segment pc).run sL.mem = some mem := by
          rw [localLaunch_program_cta, hlocEq.1, ← hcode, ← hrunL, ← hrunS, ← hmemEq, ← sourceLaunch_program_cta w r p]; exact success
        have hreadsEq : ((repairedLocalLaunch w).program (cta r p) |>.segment pc).reads sL.mem =
            ((repairedSourceLaunch w).program (cta r p) |>.segment (cursorOf r pc)).reads sS.mem := by
          rw [sourceLaunch_program_cta, hmemEq, hreadsS, hreadsL, hcode, ← hlocEq.2.1, localLaunch_program_cta]
        have hwritesEq : ((repairedLocalLaunch w).program (cta r p) |>.segment pc).writes sL.mem =
            ((repairedSourceLaunch w).program (cta r p) |>.segment (cursorOf r pc)).writes sS.mem := by
          rw [sourceLaunch_program_cta, hmemEq, hwritesS, hwritesL, hcode, ← hlocEq.2.2.1, localLaunch_program_cta]
        have haccL : ∀ q, q ∈ (((repairedLocalLaunch w).program (cta r p)).segment pc).reads sL.mem ∪
            (((repairedLocalLaunch w).program (cta r p)).segment pc).writes sL.mem →
            AccessibleAt (repairedLocalLaunch w).symm (cta r p) q ∧ ¬ InFlight sL.trace q := by
          intro q hq; rw [hreadsEq, hwritesEq] at hq; rw [← htrEq]; exact access q hq
        refine ⟨_, step.segment hpcL rfl (by rw [localLaunch_program_cta]; rfl) haccL hsegRunL, ?_, ?_, ?_⟩
        · cases sS; cases sL; cases hmach
          simp [hreadsEq, hwritesEq]
        · intro b hnb
          have hba : b ≠ cta r p := fun heq => hnb ⟨r, p, heq⟩
          simp only [Function.update_of_ne hba]; exact hdomS b hnb
        · intro r' p'
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
            simp only [Function.update_self, sourceLaunch_program_cta, localLaunch_program_cta, hmemEq,
              hnxS, hnxL, hnext, hlocEq.2.2.2]
            cases hfg : fixedGroup r p pc with
            | none => rfl
            | some g =>
              have htail : g.tail = [] := by
                cases pc <;> fin_cases p <;> simp [fixedGroup] at hfg <;> subst hfg <;> rfl
              simp only [Option.map_some, Next.cursor, mapCursor, htail, List.map_nil]
              congr 2; funext vs; exact resume_eq_cursorOf hfg vs
          · simp only [Function.update_of_ne heq]; exact hpcS r' p'
  | @fire a h t kS final vs atPC owned events =>
    have hdomA : ∃ r p : Fin 2, a = cta r p := by
      by_contra hna; exact absurd atPC (by rw [hdomS a hna]; simp)
    obtain ⟨r, p, rfl⟩ := hdomA
    have hmap := hpcS r p
    rw [atPC] at hmap
    cases hpcL : sL.pc (cta r p) with
    | none => rw [hpcL] at hmap; simp [mapCursor] at hmap
    | some cL =>
      rw [hpcL] at hmap
      cases cL with
      | ready _ => simp [mapCursor] at hmap
      | waiting hL tL kL =>
        simp only [mapCursor, Option.some.injEq, Cursor.waiting.injEq] at hmap
        obtain ⟨rfl, rfl, rfl⟩ := hmap
        have hevL : FireGroup (repairedLocalLaunch w) (cta r p) sL.toMachine (h :: t) final vs := by
          rw [← hmach]
          exact fireGroup_transfer (l1 := repairedSourceLaunch w) (l2 := repairedLocalLaunch w) rfl (by funext c; cases c <;> rfl) rfl events
        refine ⟨_, step.fire hpcL owned hevL, rfl, ?_, ?_⟩
        · intro b hnb
          have hba : b ≠ cta r p := fun heq => hnb ⟨r, p, heq⟩
          simp only [Function.update_of_ne hba]; exact hdomS b hnb
        · intro r' p'
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm; simp [mapCursor]
          · simp only [Function.update_of_ne heq]; exact hpcS r' p'

private theorem run_snoc {P : Type} {l : Launch P} {s t u : Config P} {cs : Schedule} {ch : Choice}
    (r : Run l s cs t) (st : step l t ch u) : Run l s (cs ++ [ch]) u := by
  induction r with
  | nil => exact .cons st (.nil _)
  | cons st0 _ ih => exact .cons st0 (ih st)

private theorem sim_run_backward {w : CellWrites} {inp : Inputs} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks) (hv : ValidInit inp init)
    {sched : Schedule} {fS : Config Cursor}
    (runS : Run (repairedSourceLaunch w) ((repairedSourceLaunch w).initial init) sched fS) :
    ∃ fL, Run (repairedLocalLaunch w) ((repairedLocalLaunch w).initial init) sched fL ∧ SimConfig fL fS := by
  have go : ∀ {sS tS : Config Cursor} {cs}, Run (repairedSourceLaunch w) sS cs tS →
      ∀ {sL : Config RepPC} {pre}, Run (repairedLocalLaunch w) ((repairedLocalLaunch w).initial init) pre sL →
      SimConfig sL sS → ∃ tL, Run (repairedLocalLaunch w) sL cs tL ∧ SimConfig tL tS := by
    intro sS tS cs runS'
    induction runS' with
    | nil => intro sL _ _ hsim; exact ⟨sL, .nil _, hsim⟩
    | @cons _ _ _ ch _ st _ ih =>
      intro sL pre runPre hsim
      obtain ⟨g, hi⟩ := repInv_of_run hv runPre
      have hnum := numRanks_of_repInv hw hv runPre
      obtain ⟨uL, stL, hsim'⟩ := sim_step_backward hi hnum hsim st
      obtain ⟨tL, restL, hsimF⟩ := ih (run_snoc runPre stL) hsim'
      exact ⟨tL, .cons stL restL, hsimF⟩
  exact go runS (.nil _) (simConfig_init w init)

private theorem sim_run_forward {w : CellWrites} {inp : Inputs} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks) (hv : ValidInit inp init)
    {pre cs : Schedule} {sL tL : Config RepPC} {sS : Config Cursor}
    (runPre : Run (repairedLocalLaunch w) ((repairedLocalLaunch w).initial init) pre sL)
    (hsim : SimConfig sL sS)
    (runL : Run (repairedLocalLaunch w) sL cs tL) :
    ∃ tS, Run (repairedSourceLaunch w) sS cs tS ∧ SimConfig tL tS := by
  induction runL generalizing sS pre with
  | nil => exact ⟨sS, .nil _, hsim⟩
  | @cons _ _ _ ch _ st _ ih =>
    obtain ⟨g, hi⟩ := repInv_of_run hv runPre
    have hnum := numRanks_of_repInv hw hv runPre
    obtain ⟨uS, stS, hsim'⟩ := sim_step_forward hi hnum hsim st
    obtain ⟨tS, restS, hsimF⟩ := ih (run_snoc runPre st) hsim'
    exact ⟨tS, .cons stS restS, hsimF⟩

/-- Transferred `DRF` on the raw `agentProgram` launch `repairedSourceLaunch w`
(directly proved via PO + single-counter two-phase `RoundEdge` + `SyncEdge.hb_of_readsFrom`, zero `CountingEdge`s). -/
theorem repairedSource_drf {w : CellWrites} {inp : Inputs} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks) (hv : ValidInit inp init) :
    DRF (repairedSourceLaunch w) init := by
  intro sched final runS
  obtain ⟨fL, runL, hsim⟩ := sim_run_backward hw hv runS
  obtain ⟨_, hi⟩ := repInv_of_run hv runL
  have hhist : final.history = fL.history := congrArg Machine.history hsim.1
  rw [hhist]
  exact not_dataRace_of_repInv_for hi rfl rfl (by funext c; cases c <;> rfl)

/-- Transferred `¬ Fault` on every reachable prefix of the raw `agentProgram` launch. -/
theorem repairedSource_no_fault {w : CellWrites} {inp : Inputs} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks) (hv : ValidInit inp init) :
    ∀ sched final, Run (repairedSourceLaunch w) ((repairedSourceLaunch w).initial init) sched final →
      ¬ Fault (repairedSourceLaunch w) final := by
  intro sched final runS hfault
  obtain ⟨fL, runL, hsim⟩ := sim_run_backward hw hv runS
  obtain ⟨g, hi⟩ := repInv_of_run hv runL
  have hnum := numRanks_of_repInv hw hv runL
  have hnfL := repairedLocal_no_fault w hv sched fL runL
  apply hnfL
  rcases hfault with ⟨a, cur, atPC, hno, hwhy⟩ | ⟨o, ho, _⟩
  · have hdomA : ∃ r p : Fin 2, a = cta r p := by
      by_contra hna; rw [hsim.2.1 a hna] at atPC; cases atPC
    obtain ⟨r, p, rfl⟩ := hdomA
    have hmap := hsim.2.2 r p; rw [atPC] at hmap
    cases hpcL : fL.pc (cta r p) with
    | none => rw [hpcL] at hmap; simp [mapCursor] at hmap
    | some cL =>
      left
      refine ⟨cta r p, cL, hpcL, ?_, ?_⟩
      · rintro ⟨uL, stL⟩
        obtain ⟨uS, stS, _⟩ := sim_step_forward hi hnum hsim stL
        exact hno ⟨uS, stS⟩
      · cases cL with
        | ready _ => trivial
        | waiting h t k =>
          rw [hpcL] at hmap; simp only [mapCursor, Option.some.injEq] at hmap
          obtain ⟨rfl, rfl, rfl⟩ := hmap
          intro ⟨hown, pre, x, post, mid, vs, heq, hfg, hbm⟩
          apply hwhy
          refine ⟨hown, pre, x, post, mid, vs, heq, ?_, ?_⟩
          · rw [hsim.1]; exact fireGroup_transfer (l1 := repairedLocalLaunch w) (l2 := repairedSourceLaunch w) rfl (by funext c; cases c <;> rfl) rfl hfg
          · rcases hbm with ⟨hacc, hav, hpf | ⟨c, cmp, n, m', act, hd, hev, hread, hnh⟩⟩
            · exact ⟨hacc, hav, Or.inl hpf⟩
            · exact ⟨hacc, hav, Or.inr ⟨c, cmp, n, m', act, hd, hev, by
                have hinit : (repairedLocalLaunch w).initialCount = (repairedSourceLaunch w).initialCount := by
                  funext c; cases c <;> rfl
                rw [← hinit]; exact hread, hnh⟩⟩
  · have hp : final.pending = [] := (congrArg Machine.pending hsim.1).trans hi.pending
    rw [hp] at ho; cases ho

/-- Transferred `CanCompleteFromEveryPrefix` on the raw `agentProgram` launch. -/
theorem repairedSource_can_complete_from_every_prefix {w : CellWrites} {inp : Inputs} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks) (hv : ValidInit inp init) :
    CanCompleteFromEveryPrefix (repairedSourceLaunch w) init := by
  intro sched fS runS
  obtain ⟨fL, runL, hsim⟩ := sim_run_backward hw hv runS
  obtain ⟨rest, gL, runRestL, hcompL⟩ := repairedLocal_can_complete_from_every_prefix w hv sched fL runL
  obtain ⟨gS, runRestS, hsimG⟩ := sim_run_forward hw hv runL hsim runRestL
  refine ⟨rest, gS, runRestS, fun a => ?_, by rw [congrArg Machine.pending hsimG.1]; exact hcompL.2⟩
  by_cases h : ∃ r p : Fin 2, a = cta r p
  · obtain ⟨r, p, rfl⟩ := h; rw [hsimG.2.2 r p, hcompL.1 (cta r p)]; rfl
  · exact hsimG.2.1 a h

/-- Transferred `Completes` on the raw `agentProgram` launch. -/
theorem repairedSource_completes {w : CellWrites} {inp : Inputs} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks) (hv : ValidInit inp init) :
    Completes (repairedSourceLaunch w) init := by
  obtain ⟨sched, final, run, hcomp⟩ := repairedSource_can_complete_from_every_prefix hw hv [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, repairedSource_drf hw hv sched final run⟩

/-- Transferred universal functional postcondition on every completed schedule of the
raw `agentProgram` launch. -/
theorem repairedSource_post {w : CellWrites} {inp : Inputs} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks) (hv : ValidInit inp init) :
    ∀ sched final, Run (repairedSourceLaunch w) ((repairedSourceLaunch w).initial init) sched final →
      Complete final → consumerPost inp init final.mem := by
  intro sched final runS hcompS
  obtain ⟨fL, runL, hsim⟩ := sim_run_backward hw hv runS
  obtain ⟨g, hi⟩ := repInv_of_run hv runL
  have hcompL : Complete fL := by
    refine ⟨fun a => ?_, by rw [← congrArg Machine.pending hsim.1]; exact hcompS.2⟩
    by_cases h : fL.pc a = none
    · exact h
    · obtain ⟨r, p, rfl⟩ := hi.dom a h
      have h1 := hcompS.1 (cta r p); rw [hsim.2.2 r p] at h1
      cases h2 : fL.pc (cta r p) with
      | none => rfl
      | some c => cases c <;> simp [h2, mapCursor] at h1
  rw [congrArg Machine.mem hsim.1]
  exact (repairedLocal_implements_all w hv).2 sched fL runL hcompL

/-- Public next-group specification for `(repairedLocalLaunch w).program (cta r p)`
(used by compositional launches such as `UnifiedCompiled`). -/
theorem repairedLocal_program_next_spec (w : CellWrites) (r p : Fin 2) (pc : RepPC) (σ : DistState)
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → RepPC}
    (hnext : ((repairedLocalLaunch w).program (cta r p)).next pc σ = .emitGroup h t k) :
    t = [] ∧ h.actor = cta r p ∧
    match pc with
    | .start => h = (gWaitGemm r).head.emission (cta r p) ∧ ∀ vs, k vs = .localReduce
    | .localReduce => h = (gBumpGrid r).head.emission (cta r p) ∧ ∀ vs, k vs = .preWait
    | .preWait => h = (gWaitGrid r 2).head.emission (cta r p) ∧ ∀ vs, k vs = .afterPre
    | .afterPre =>
      if p = 0 then h = (gStoreTopk r).head.emission (cta r p) ∧ ∀ vs, k vs = .poll0
      else h = (gBumpGrid r).head.emission (cta r p) ∧ ∀ vs, k vs = .postWait
    | .poll0 => p = 0 ∧ h = (gPollTopk 0).head.emission (cta r p) ∧ ∀ vs, k vs = .poll1
    | .poll1 => p = 0 ∧ h = (gPollTopk 1).head.emission (cta r p) ∧ ∀ vs, k vs = .postArrive
    | .postArrive => p = 0 ∧ h = (gBumpGrid r).head.emission (cta r p) ∧ ∀ vs, k vs = .postWait
    | .postWait => h = (gWaitGrid r 4).head.emission (cta r p) ∧ ∀ vs, k vs = .allreduce
    | .allreduce => False := by
  rw [localLaunch_program_cta] at hnext
  by_cases hg : activePC p pc = Bool.true ∧ CutGuard r p pc (σ.view (cta r p))
  · rw [(localCtaProgram_of_guard hg.1 hg.2).2.2.2] at hnext
    cases pc with
    | start =>
      simp only [fixedGroup, fixedCont, Next.emitGroup.injEq] at hnext
      rcases hnext with ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, rfl, rfl, fun _ => rfl⟩
    | localReduce =>
      simp only [fixedGroup, fixedCont, Next.emitGroup.injEq] at hnext
      rcases hnext with ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, rfl, rfl, fun _ => rfl⟩
    | preWait =>
      simp only [fixedGroup, fixedCont, Next.emitGroup.injEq] at hnext
      rcases hnext with ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, rfl, rfl, fun _ => rfl⟩
    | afterPre =>
      by_cases hp : p = 0
      · subst hp
        simp only [fixedGroup, fixedCont, ↓reduceIte, Next.emitGroup.injEq] at hnext
        rcases hnext with ⟨rfl, rfl, rfl⟩
        exact ⟨rfl, rfl, by simp⟩
      · simp only [fixedGroup, fixedCont, hp, ↓reduceIte, Next.emitGroup.injEq] at hnext
        rcases hnext with ⟨rfl, rfl, rfl⟩
        exact ⟨rfl, rfl, by simp [hp]⟩
    | poll0 =>
      have hp : p = 0 := by simpa [activePC] using hg.1
      subst hp
      simp only [fixedGroup, fixedCont, ↓reduceIte, Next.emitGroup.injEq] at hnext
      rcases hnext with ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, rfl, rfl, rfl, fun _ => rfl⟩
    | poll1 =>
      have hp : p = 0 := by simpa [activePC] using hg.1
      subst hp
      simp only [fixedGroup, fixedCont, ↓reduceIte, Next.emitGroup.injEq] at hnext
      rcases hnext with ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, rfl, rfl, rfl, fun _ => rfl⟩
    | postArrive =>
      have hp : p = 0 := by simpa [activePC] using hg.1
      subst hp
      simp only [fixedGroup, fixedCont, ↓reduceIte, Next.emitGroup.injEq] at hnext
      rcases hnext with ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, rfl, rfl, rfl, fun _ => rfl⟩
    | postWait =>
      simp only [fixedGroup, fixedCont, Next.emitGroup.injEq] at hnext
      rcases hnext with ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, rfl, rfl, fun _ => rfl⟩
    | allreduce =>
      simp [fixedGroup] at hnext
  · simp [localCtaProgram, hg] at hnext

/-- Public footprint upper bounds for `((repairedLocalLaunch w).program (cta r p)).segment pc`
(unconditional over all `σ : DistState`). -/
theorem repairedLocal_program_footprint_subset (w : CellWrites) (r p : Fin 2) (pc : RepPC) (σ : DistState) :
    (((repairedLocalLaunch w).program (cta r p)).segment pc).reads σ ⊆
      (match pc with
       | .localReduce => {gemmCell r.val 0 p.val, gemmCell r.val 1 p.val}
       | .allreduce => {reduceCell 0 p.val, reduceCell 1 p.val}
       | _ => ∅) ∧
    (((repairedLocalLaunch w).program (cta r p)).segment pc).writes σ ⊆
      (match pc with
       | .localReduce => {reduceCell r.val p.val}
       | .allreduce => {outCell r.val p.val}
       | _ => ∅) := by
  rw [localLaunch_program_cta]
  by_cases hg : activePC p pc = Bool.true ∧ CutGuard r p pc (σ.view (cta r p))
  · cases pc with
    | localReduce =>
      have hred := localCtaProgram_of_guard hg.1 hg.2
      have hfootB := cut1_foot r p (σ.view (cta r p)) hg.2
      rw [hred.2.1, hred.2.2.1]
      constructor
      · intro q hq
        simp only [fixedCode, Segment.ofStmts, hfootB, Set.mem_setOf_eq, Set.mem_insert_iff,
          Set.mem_singleton_iff] at hq ⊢
        rcases hq with ⟨⟨reg, off⟩, hmem, rfl⟩
        rcases hmem with hmem | hmem <;> cases hmem
        · left; rw [viewAddr_plain r p _ _ (Or.inl rfl)]; simp [gemmCell]
        · right; rw [viewAddr_plain r p _ _ (Or.inl rfl)]; simp [gemmCell]
      · intro q hq
        simp only [fixedCode, Segment.ofStmts, hfootB, Set.mem_setOf_eq, Set.mem_singleton_iff] at hq ⊢
        rcases hq with ⟨⟨reg, off⟩, hmem, rfl⟩
        cases hmem; rw [viewAddr_plain r p _ _ (Or.inr (Or.inl rfl))]; rfl
    | allreduce =>
      have hred := localCtaProgram_of_guard hg.1 hg.2
      have hfootB := cut8_foot r p (σ.view (cta r p)) hg.2
      rw [hred.2.1, hred.2.2.1]
      constructor
      · intro q hq
        simp only [fixedCode, Segment.ofStmts, hfootB, Set.mem_setOf_eq, Set.mem_insert_iff,
          Set.mem_singleton_iff] at hq ⊢
        rcases hq with ⟨⟨reg, off⟩, hmem, rfl⟩
        rcases hmem with hmem | hmem <;> cases hmem
        · left; exact viewAddr_symmReduce r p 0
        · right; exact viewAddr_symmReduce r p 1
      · intro q hq
        simp only [fixedCode, Segment.ofStmts, hfootB, Set.mem_setOf_eq, Set.mem_singleton_iff] at hq ⊢
        rcases hq with ⟨⟨reg, off⟩, hmem, rfl⟩
        cases hmem; rw [viewAddr_plain r p _ _ (Or.inr (Or.inr rfl))]; rfl
    | start =>
      obtain ⟨_, _, hr, hw, _⟩ := cut_segment_pure hg.1 hg.2 ⟨by decide, by decide⟩
      simp [hr, hw]
    | preWait =>
      obtain ⟨_, _, hr, hw, _⟩ := cut_segment_pure hg.1 hg.2 ⟨by decide, by decide⟩
      simp [hr, hw]
    | afterPre =>
      obtain ⟨_, _, hr, hw, _⟩ := cut_segment_pure hg.1 hg.2 ⟨by decide, by decide⟩
      simp [hr, hw]
    | poll0 =>
      obtain ⟨_, _, hr, hw, _⟩ := cut_segment_pure hg.1 hg.2 ⟨by decide, by decide⟩
      simp [hr, hw]
    | poll1 =>
      obtain ⟨_, _, hr, hw, _⟩ := cut_segment_pure hg.1 hg.2 ⟨by decide, by decide⟩
      simp [hr, hw]
    | postArrive =>
      obtain ⟨_, _, hr, hw, _⟩ := cut_segment_pure hg.1 hg.2 ⟨by decide, by decide⟩
      simp [hr, hw]
    | postWait =>
      obtain ⟨_, _, hr, hw, _⟩ := cut_segment_pure hg.1 hg.2 ⟨by decide, by decide⟩
      simp [hr, hw]
  · simp [localCtaProgram, hg]

#axiomsClean repairedLocal_sound
#axiomsClean repairedLocal_drf
#axiomsClean repairedLocal_no_fault
#axiomsClean repairedLocal_safe
#axiomsClean repairedLocal_can_complete_from_every_prefix
#axiomsClean repairedLocal_completes
#axiomsClean repairedLocal_implements_all
#axiomsClean repairedSource_drf
#axiomsClean repairedSource_no_fault
#axiomsClean repairedSource_can_complete_from_every_prefix
#axiomsClean repairedSource_completes
#axiomsClean repairedSource_post

#print_trust_assumptions repairedLocal_sound
#print_trust_assumptions repairedLocal_drf
#print_trust_assumptions repairedLocal_safe
#print_trust_assumptions repairedLocal_can_complete_from_every_prefix
#print_trust_assumptions repairedLocal_completes
#print_trust_assumptions repairedLocal_implements_all
#print_trust_assumptions repairedSource_drf
#print_trust_assumptions repairedSource_completes
#print_trust_assumptions repairedSource_post

end VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer
