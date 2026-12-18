import bench.dist.moe.moe_reduce_ar.Proofs.RepairedSourceConsumer
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Scaled Compiled Consumer Proof for MoE D5 (`moe_reduce_ar`, `#188`)

Executes the verbatim compiled repaired consumer body
`RepairedSourceConsumer.arFixedBody` (`reduceTopkAllreduceFixedBody`,
`moe_reduce_ar_fixed.py:566-647`, BF16 cooperative specialization) at **parametric**
grid width `P ≥ 1` CTAs per rank (`NUM_COMM_SM = P`) and `N_CHUNKS ∈ {1, 2}`
(`twoChunks : Bool`, total columns `N = chunkCount twoChunks * P`, `N_per_chunk = P`,
`ntokens = 1`, `TOPK = 2`, `BLOCK_SIZE_M = BLOCK_SIZE_N = 1`, `num_ranks = 2`).

Directly covers on the same single-counter cooperative grid barrier `gridBar r`:
- `P = 2, N_CHUNKS = 2` (`N = 4`, 4 barrier phases with thresholds `2, 4, 6, 8`,
  chunk-0 and chunk-1 `gemm_done_flag_ptr[0..1]` and `topk_done_ptr[0..1]`);
- `P = 32, N_CHUNKS = 1` (`NUM_COMM_SM = 32`, `N = N_per_chunk = 32` with `16 ∣ 32`,
  2 barrier phases with thresholds `32, 64`);
- `P = 32, N_CHUNKS = 2` (`NUM_COMM_SM = 32`, `N_CHUNKS = 2`, `N = 64`,
  `N_per_chunk = 32` with `16 ∣ 32`, 4 barrier phases with thresholds `32, 64, 96, 128`).

Every launched CTA executes `arFixedBody` directly through `agentProgramLocal`
with zero `open private` and zero `CountingEdge`s. -/

namespace VeriTile.Bench.MoeReduceAR.ScaledConsumer
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR
open VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer

set_option linter.unusedVariables false

/-! ### Section 1: Parametric geometry, addresses, and functional specification -/

/-- Number of chunks (`1` when `twoChunks = false`, `2` when `twoChunks = true`). -/
def chunkCount (twoChunks : Bool) : Nat :=
  if twoChunks then 2 else 1

/-- Total hidden-dimension columns `N = N_CHUNKS * P` (`N_per_chunk = P`). -/
def totalCols (P : Nat) (twoChunks : Bool) : Nat :=
  chunkCount twoChunks * P

/-- Column index `ch * P + p` owned by CTA `p` in chunk `ch`. -/
def colOf (P : Nat) (twoChunks : Bool) (ch : Fin (chunkCount twoChunks)) (p : Fin P) :
    Fin (totalCols P twoChunks) :=
  ⟨ch.val * P + p.val, by
    have h1 : ch.val + 1 ≤ chunkCount twoChunks := ch.isLt
    have h2 : (ch.val + 1) * P ≤ chunkCount twoChunks * P := Nat.mul_le_mul_right P h1
    rw [Nat.add_mul, Nat.one_mul] at h2
    have hp := p.isLt
    unfold totalCols
    omega⟩

/-- Post-GEMM real input tensor: `inp r k c` is rank `r`, expert slot `k`, column `c`. -/
abbrev Inputs (P : Nat) (twoChunks : Bool) :=
  Fin 2 → Fin 2 → Fin (totalCols P twoChunks) → ℝ

/-- CTA `p` on rank `r` (1-D grid coordinate `[p.val]`). -/
def cta {P : Nat} (r : Fin 2) (p : Fin P) : Agent :=
  .cta ⟨r.val, [p.val]⟩

/-- Cooperative grid barrier roster for rank `r` with `P` CTAs. -/
def gridRoster (P : Nat) (r : Fin 2) : List Agent :=
  (List.finRange P).map (cta r)

/-- Address of `grouped_gemm_out_ptr[k * N + c]` on rank `r`. -/
def gemmCell (P : Nat) (twoChunks : Bool) (r k c : Nat) : Addr :=
  ⟨.global r, "grouped_gemm_out_ptr", k * totalCols P twoChunks + c⟩

/-- Address of `gemm_done_flag_ptr[ch]` on rank `r`. -/
def gemmDoneCell (r ch : Nat) : Addr :=
  ⟨.global r, "gemm_done_flag_ptr", ch⟩

/-- Address of `symm_reduce_buffer[c]` on rank `r`. -/
def reduceCell (r c : Nat) : Addr :=
  ⟨.global r, "symm_reduce_buffer", c⟩

/-- Address of `topk_done_ptr[ch]` on rank `r`. -/
def topkDoneCell (r ch : Nat) : Addr :=
  ⟨.global r, "topk_done_ptr", ch⟩

/-- Address of `symm_output_buffer[c]` on rank `r`. -/
def outCell (r c : Nat) : Addr :=
  ⟨.global r, "symm_output_buffer", c⟩

/-- Launch arguments for CTA `p` on rank `r` in a `P`-CTA cooperative grid. -/
def scaledArgs (P : Nat) (r : Fin 2) (p : Fin P) : LaunchArgs where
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
  cooperativeGrid := some (r.val, P)

/-- Scalar argument registers supplied by `run_moe_reduce_ar` for `P` CTAs per rank
and `N_CHUNKS = chunkCount twoChunks` (`N = N_CHUNKS * P`, `N_per_chunk = P`). -/
def scaledInitRegs (P : Nat) (twoChunks : Bool) (r : Nat) : RegFile :=
  let s : BlockState := default
  let s := s.setReg "ntokens" .int [] (Tile.scalar (1 : Int))
  let s := s.setReg "N" .int [] (Tile.scalar ((totalCols P twoChunks : Nat) : Int))
  let s := s.setReg "stride_m" .int [] (Tile.scalar ((totalCols P twoChunks : Nat) : Int))
  let s := s.setReg "stride_n" .int [] (Tile.scalar (1 : Int))
  let s := s.setReg "rank" .int [] (Tile.scalar (r : Int))
  let s := s.setReg "num_ranks" .int [] (Tile.scalar (2 : Int))
  let s := s.setReg "N_CHUNKS" .int [] (Tile.scalar ((chunkCount twoChunks : Nat) : Int))
  s.regs

/-- Addresses written by the scaled compiled repaired consumer kernel. -/
def ScaledWritten (P : Nat) (twoChunks : Bool) (q : Addr) : Prop :=
  (∃ (r : Fin 2) (c : Fin (totalCols P twoChunks)), q = reduceCell r.val c.val) ∨
  (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), q = topkDoneCell r.val ch.val) ∨
  (∃ (r : Fin 2) (c : Fin (totalCols P twoChunks)), q = outCell r.val c.val)

/-- Canonical covering reduction order `0 + 1` for signed S7.3 `Reference.output`. -/
def canonOrder (P : Nat) (twoChunks : Bool) :
    Fin 2 → Fin 1 × Fin (totalCols P twoChunks) → ReduceOrder (Fin 2) :=
  fun _ _ => .add (.input 0) (.input 1)

theorem canonOrder_covers (P : Nat) (twoChunks : Bool) (dst : Fin 2)
    (tc : Fin 1 × Fin (totalCols P twoChunks)) :
    (canonOrder P twoChunks dst tc).Covers := by
  refine ⟨by simp [canonOrder, ReduceOrder.leaves], fun q => ?_⟩
  fin_cases q <;> simp [canonOrder, ReduceOrder.leaves]

/-- Expected S3 real output at `(dst, c)` matching signed S7.3 `Reference.output`. -/
noncomputable def expectedOutput {P : Nat} {twoChunks : Bool}
    (inp : Inputs P twoChunks) (dst : Fin 2) (c : Fin (totalCols P twoChunks)) : ℝ :=
  Reference.output (canonOrder P twoChunks) (fun r _ k col => inp r k col) dst (0, c)

theorem expectedOutput_eq {P : Nat} {twoChunks : Bool}
    (inp : Inputs P twoChunks) (dst : Fin 2) (c : Fin (totalCols P twoChunks)) :
    expectedOutput inp dst c =
      (inp 0 0 c + inp 0 1 c) + (inp 1 0 c + inp 1 1 c) := by
  unfold expectedOutput
  rw [Reference.output_of_covers _ _ _ _ _ (canonOrder_covers P twoChunks dst (0, c))]
  simp [Fin.sum_univ_two]

/-- Initial-state precondition for the scaled compiled repaired consumer launch. -/
def ScaledValidInit (P : Nat) (twoChunks : Bool) (inp : Inputs P twoChunks) (init : DistState) : Prop :=
  init.numRanks = 2 ∧
  (∀ (r : Fin 2) (p : Fin P),
    init.context (cta r p) = ⟨scaledInitRegs P twoChunks r.val, fun _ _ => 0, fun ax => if ax = 0 then P else 1⟩) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    init.cell (gemmDoneCell r.val ch.val) = .of .nat 1) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    init.cell (topkDoneCell r.val ch.val) = .of .nat 0) ∧
  (∀ (r k : Fin 2) (c : Fin (totalCols P twoChunks)),
    init.cell (gemmCell P twoChunks r.val k.val c.val) = .of .bf16 (some (inp r k c)))

/-- Universal functional postcondition on every completed schedule of `scaledLaunch`. -/
def scaledPost (P : Nat) (twoChunks : Bool) (inp : Inputs P twoChunks) (init final : DistState) : Prop :=
  (∀ (dst : Fin 2) (c : Fin (totalCols P twoChunks)),
    final.cell (outCell dst.val c.val) = .of .bf16 (some (expectedOutput inp dst c))) ∧
  (∀ (r : Fin 2) (c : Fin (totalCols P twoChunks)),
    final.cell (reduceCell r.val c.val) = .of .bf16 (some (inp r 0 c + inp r 1 c))) ∧
  (∀ q : Addr, ¬ ScaledWritten P twoChunks q → final.cell q = init.cell q)

/-! ### Section 2: AST slices, compiled cursors, and symbolic cut preparation -/

private def preambleCode : List Stmt :=
  match (arFixedBody.nodes[0]? : Option Node) with | some (.code ss) => ss | _ => []

private def loopBody : List Node :=
  match (arFixedBody.nodes[1]? : Option Node) with | some (.loop _ _ b) => b | _ => []

private def waitArgsCode : List Stmt :=
  match (loopBody[0]? : Option Node) with | some (.code ss) => ss | _ => []

private def lb2Code : List Stmt :=
  match (loopBody[2]? : Option Node) with | some (.code ss) => ss | _ => []

private def lb4Code : List Stmt :=
  match (loopBody[4]? : Option Node) with | some (.code ss) => ss | _ => []

private def localStmts : List Stmt :=
  match (loopBody[6]? : Option Node) with | some (.code ss) => ss | _ => []

private def sLocalLoop : Stmt :=
  match localStmts with | [_, s, _, _] => s | _ => .assign .nat [] "x" (.constNat 0)

private def localLoopBody : List Stmt :=
  match sLocalLoop with | .forRangeInt _ _ _ _ body => body | _ => []

private def kLoopBody : List Stmt :=
  match (localLoopBody[7]? : Option Stmt) with | some (.forLoop _ _ body) => body | _ => []

private def lb8Code : List Stmt :=
  match (loopBody[8]? : Option Node) with | some (.code ss) => ss | _ => []

private def branchYes : List Node :=
  match (loopBody[9]? : Option Node) with | some (.branch _ y _) => y | _ => []

private def by0Code : List Stmt :=
  match (branchYes[0]? : Option Node) with | some (.code ss) => ss | _ => []

private def by2Code : List Stmt :=
  match (branchYes[2]? : Option Node) with | some (.code ss) => ss | _ => []

private def peerLoopBody : List Node :=
  match (branchYes[3]? : Option Node) with | some (.loop _ _ b) => b | _ => []

private def pl0Code : List Stmt :=
  match (peerLoopBody[0]? : Option Node) with | some (.code ss) => ss | _ => []

private def pl2Code : List Stmt :=
  match (peerLoopBody[2]? : Option Node) with | some (.code ss) => ss | _ => []

private def lb10Code : List Stmt :=
  match (loopBody[10]? : Option Node) with | some (.code ss) => ss | _ => []

private def lb12Code : List Stmt :=
  match (loopBody[12]? : Option Node) with | some (.code ss) => ss | _ => []

private def arLoopNodes : List Node :=
  match (loopBody[13]? : Option Node) with | some (.loop _ _ b) => b | _ => []

private def arCode0 : List Stmt :=
  match (arLoopNodes[0]? : Option Node) with | some (.code ss) => ss | _ => []

private def arRNodes : List Node :=
  match (arLoopNodes[1]? : Option Node) with | some (.loop _ _ b) => b | _ => []

private def arRPre : List Stmt :=
  match (arRNodes[0]? : Option Node) with | some (.code ss) => ss | _ => []

private def arInnerCode : List Stmt :=
  match (arRNodes[2]? : Option Node) with | some (.code ss) => ss | _ => []

private def arStoreCode : List Stmt :=
  match (arLoopNodes[2]? : Option Node) with | some (.code ss) => ss | _ => []

private def bind0Stmt : Stmt :=
  .assign .nat [] "__triton_dist_site0_result" (.constNat 0)

private def site1BindStmt : Stmt :=
  .assign .ptr [] "__triton_dist_site1_result" (.ref .ptr [] "__triton_dist_site1_arg0")

private def site2BindStmt : Stmt :=
  .assign .ptr [] "__triton_dist_site2_result" (.ref .ptr [] "__triton_dist_site2_arg0")

/-- Site groups emitted by `arFixedBody` for chunk `ch` at grid width `P`. -/
def gWaitGemmS (r : Fin 2) (ch : Nat) : SiteGroup :=
  { head := .mk (.wait (.word (gemmDoneCell r.val ch)) .eq 1 (.atomic .gpu .acquire)) none }

def gStoreTopkS (r : Fin 2) (ch : Nat) : SiteGroup :=
  { head := .mk (.access .store (topkDoneCell r.val ch) (.atomic .sys .release)) (some (.of .nat 1)) }

def gPollTopkS (peer : Fin 2) (ch : Nat) : SiteGroup :=
  { head := .mk (.wait (.word (topkDoneCell peer.val ch)) .eq 1 (.atomic .sys .acquire)) none }

private def symmTopkName (r peer : Fin 2) : RegionName :=
  ViewName.ofSpace (.cta ⟨r.val, [0]⟩) (.global peer.val) "topk_done_ptr"

private def symmReduceName (r peer : Fin 2) : RegionName :=
  ViewName.ofSpace (.cta ⟨r.val, [0]⟩) (.global peer.val) "symm_reduce_buffer"

private theorem symmTopkName_eq {P : Nat} (r peer : Fin 2) (p : Fin P) :
    ViewName.ofSpace (cta r p) (.global peer.val) "topk_done_ptr" = symmTopkName r peer := by
  fin_cases r <;> fin_cases peer <;> rfl

private theorem symmReduceName_eq {P : Nat} (r peer : Fin 2) (p : Fin P) :
    ViewName.ofSpace (cta r p) (.global peer.val) "symm_reduce_buffer" = symmReduceName r peer := by
  fin_cases r <;> fin_cases peer <;> rfl

private theorem symmReduceName_eq_name {P : Nat} (r peer : Fin 2) (p : Fin P) (off : Nat) :
    symmReduceName r peer = ViewName.name (cta r p) (reduceCell peer.val off) (ViewName.visible_global ..) := by
  fin_cases r <;> fin_cases peer <;> rfl

private theorem viewAddr_symmReduce {P : Nat} (r peer : Fin 2) (p : Fin P) (off : Nat) :
    ViewName.address (cta r p) (symmReduceName r peer) off = reduceCell peer.val off := by
  rw [symmReduceName_eq_name r peer p off]
  exact ViewName.address_name (cta r p) (reduceCell peer.val off) (ViewName.visible_global ..)

private theorem viewAddr_plain {P : Nat} (r : Fin 2) (p : Fin P) (reg : RegionName) (off : Nat)
    (h : reg = "grouped_gemm_out_ptr" ∨ reg = "symm_reduce_buffer" ∨ reg = "symm_output_buffer") :
    ViewName.address (cta r p) reg off = ⟨.global r.val, reg, off⟩ := by
  rcases h with rfl | rfl | rfl <;> fin_cases r <;> rfl

private def symmAtTopkStmt (r peer : Fin 2) : Stmt :=
  .assign .ptr [] "__triton_dist_site5_result"
    (.ptrAdd .nil (.ptrBase (symmTopkName r peer)) (.constNat 0))

private def symmAtReduceStmt (r peer : Fin 2) : Stmt :=
  .assign .ptr [] "__triton_dist_site8_result"
    (.ptrAdd .nil (.ptrBase (symmReduceName r peer)) (.constNat 0))

private def remChunkIters (twoChunks : Bool) (ch : Nat) : List Stmt :=
  if twoChunks && ch == 0 then [.assign .int [] "n_chunk" (.constInt 1)] else []

private def kLocalReduce (twoChunks : Bool) (ch : Nat) : Cursor :=
  { waits := List.replicate ch 0
    gridPhase := 2 * ch
    work := [.finishWait 0, .code [.code [bind0Stmt]], .code (loopBody.drop 2),
             .iterations (remChunkIters twoChunks ch) loopBody, .code []] }

private def kPreWait (P : Nat) (twoChunks : Bool) (r : Fin 2) (ch : Nat) : Cursor :=
  { waits := List.replicate (ch + 1) 0
    gridPhase := 2 * ch + 1
    work := [.emit (gWaitGrid r ((2 * ch + 1) * P)), .code (loopBody.drop 8),
             .iterations (remChunkIters twoChunks ch) loopBody, .code []] }

private def kAfterPre (twoChunks : Bool) (ch : Nat) : Cursor :=
  { waits := List.replicate (ch + 1) 0
    gridPhase := 2 * ch + 1
    work := [.code (loopBody.drop 8), .iterations (remChunkIters twoChunks ch) loopBody, .code []] }

private def kPoll0 (twoChunks : Bool) (ch : Nat) : Cursor :=
  { waits := List.replicate (ch + 1) 0
    gridPhase := 2 * ch + 1
    work := [.code (branchYes.drop 2), .code (loopBody.drop 10),
             .iterations (remChunkIters twoChunks ch) loopBody, .code []] }

private def kPoll1 (twoChunks : Bool) (ch : Nat) : Cursor :=
  { waits := List.replicate (ch + 1) 0
    gridPhase := 2 * ch + 1
    work := [.code [], .iterations [.assign .int [] "peer" (.constInt 1)] peerLoopBody,
             .code [], .code (loopBody.drop 10), .iterations (remChunkIters twoChunks ch) loopBody, .code []] }

private def kPostArrive (twoChunks : Bool) (ch : Nat) : Cursor :=
  { waits := List.replicate (ch + 1) 0
    gridPhase := 2 * ch + 1
    work := [.code [], .iterations [] peerLoopBody,
             .code [], .code (loopBody.drop 10), .iterations (remChunkIters twoChunks ch) loopBody, .code []] }

private def kPostWait (P : Nat) (twoChunks : Bool) (r : Fin 2) (ch : Nat) : Cursor :=
  { waits := List.replicate (ch + 1) 0
    gridPhase := 2 * ch + 2
    work := [.emit (gWaitGrid r ((2 * ch + 2) * P)), .code (loopBody.drop 12),
             .iterations (remChunkIters twoChunks ch) loopBody, .code []] }

private def kAllreduce (twoChunks : Bool) (ch : Nat) : Cursor :=
  { waits := List.replicate (ch + 1) 0
    gridPhase := 2 * ch + 2
    work := [.code (loopBody.drop 12), .iterations (remChunkIters twoChunks ch) loopBody, .code []] }

/-- Per-chunk cut stages of `arFixedBody`. -/
inductive ChunkStage where
  | localReduce
  | preWait
  | afterPre
  | poll0
  | poll1
  | postArrive
  | postWait
  | allreduce
  deriving DecidableEq

/-- Program counter indexing every compiled cut of `arFixedBody` for `N_CHUNKS ∈ {1, 2}`. -/
inductive ScaledPC (twoChunks : Bool) where
  | start
  | inChunk (ch : Fin (chunkCount twoChunks)) (st : ChunkStage)
  deriving DecidableEq

/-- Compiled `arFixedBody` cursor for each `ScaledPC twoChunks`. -/
def cursorOf (P : Nat) (twoChunks : Bool) (r : Fin 2) : ScaledPC twoChunks → Cursor
  | .start => arFixedBody.start
  | .inChunk ch .localReduce => kLocalReduce twoChunks ch.val
  | .inChunk ch .preWait => kPreWait P twoChunks r ch.val
  | .inChunk ch .afterPre => kAfterPre twoChunks ch.val
  | .inChunk ch .poll0 => kPoll0 twoChunks ch.val
  | .inChunk ch .poll1 => kPoll1 twoChunks ch.val
  | .inChunk ch .postArrive => kPostArrive twoChunks ch.val
  | .inChunk ch .postWait => kPostWait P twoChunks r ch.val
  | .inChunk ch .allreduce => kAllreduce twoChunks ch.val

def activePC {P : Nat} {twoChunks : Bool} (p : Fin P) : ScaledPC twoChunks → Bool
  | .inChunk _ .poll0 | .inChunk _ .poll1 | .inChunk _ .postArrive => decide (p.val = 0)
  | _ => Bool.true

def fixedGroup (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) :
    ScaledPC twoChunks → Option SiteGroup
  | .start => some (gWaitGemmS r 0)
  | .inChunk _ .localReduce => some (gBumpGrid r)
  | .inChunk ch .preWait => some (gWaitGrid r ((2 * ch.val + 1) * P))
  | .inChunk ch .afterPre => if p.val = 0 then some (gStoreTopkS r ch.val) else some (gBumpGrid r)
  | .inChunk ch .poll0 => some (gPollTopkS 0 ch.val)
  | .inChunk ch .poll1 => some (gPollTopkS 1 ch.val)
  | .inChunk _ .postArrive => some (gBumpGrid r)
  | .inChunk ch .postWait => some (gWaitGrid r ((2 * ch.val + 2) * P))
  | .inChunk ch .allreduce =>
    if ch.val + 1 < chunkCount twoChunks then some (gWaitGemmS r (ch.val + 1)) else none

def fixedCont {P : Nat} {twoChunks : Bool} (p : Fin P) :
    ScaledPC twoChunks → ScaledPC twoChunks
  | .start => .inChunk ⟨0, by cases twoChunks <;> simp [chunkCount]⟩ .localReduce
  | .inChunk ch .localReduce => .inChunk ch .preWait
  | .inChunk ch .preWait => .inChunk ch .afterPre
  | .inChunk ch .afterPre => if p.val = 0 then .inChunk ch .poll0 else .inChunk ch .postWait
  | .inChunk ch .poll0 => .inChunk ch .poll1
  | .inChunk ch .poll1 => .inChunk ch .postArrive
  | .inChunk ch .postArrive => .inChunk ch .postWait
  | .inChunk ch .postWait => .inChunk ch .allreduce
  | .inChunk ch .allreduce =>
    if h : ch.val + 1 < chunkCount twoChunks then
      .inChunk ⟨ch.val + 1, h⟩ .localReduce
    else
      .inChunk ch .allreduce

/-! ### Local register invariants and pure/memory-dependent statement helpers -/

def HasReg (b : BlockState) (nm : RegName) (dt : TileDType) (sh : TileShape) (v : Tile dt sh) : Prop :=
  b.regs dt sh nm = some v ∧ ∀ dt' sh', ¬ (dt' = dt ∧ sh' = sh) → b.regs dt' sh' nm = none

def InitView (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (b : BlockState) : Prop :=
  b.pids = DistState.programIds [p.val] ∧
  b.numPids = (fun ax => if ax = 0 then P else 1) ∧
  HasReg b "ntokens" .int [] (Tile.scalar (1 : Int)) ∧
  HasReg b "N" .int [] (Tile.scalar ((totalCols P twoChunks : Nat) : Int)) ∧
  HasReg b "stride_m" .int [] (Tile.scalar ((totalCols P twoChunks : Nat) : Int)) ∧
  HasReg b "stride_n" .int [] (Tile.scalar (1 : Int)) ∧
  HasReg b "rank" .int [] (Tile.scalar (r.val : Int)) ∧
  HasReg b "num_ranks" .int [] (Tile.scalar (2 : Int)) ∧
  HasReg b "N_CHUNKS" .int [] (Tile.scalar ((chunkCount twoChunks : Nat) : Int))

def CoreView (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : Prop :=
  InitView P twoChunks r p b ∧
  HasReg b "pid" .nat [] (Tile.scalar p.val) ∧
  HasReg b "npid" .nat [] (Tile.scalar P) ∧
  HasReg b "N_per_chunk" .int [] (Tile.scalar (P : Int)) ∧
  HasReg b "blocks_n_per_chunk" .int [] (Tile.scalar (P : Int)) ∧
  HasReg b "blocks_m" .int [] (Tile.scalar (1 : Int)) ∧
  HasReg b "n_chunk" .int [] (Tile.scalar (ch : Int))

def CutGuard (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) :
    ScaledPC twoChunks → BlockState → Prop
  | .start, b => InitView P twoChunks r p b
  | .inChunk ch _, b => CoreView P twoChunks r p ch.val b

theorem initView_of_sameLocal {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {σ₁ σ₂ : DistState} (hl : DistState.SameLocal (cta r p) σ₁ σ₂) :
    InitView P twoChunks r p (σ₁.view (cta r p)) ↔ InitView P twoChunks r p (σ₂.view (cta r p)) := by
  have hl' : { σ₁.view (cta r p) with mem := (σ₂.view (cta r p)).mem } = σ₂.view (cta r p) := hl
  have hr : (σ₁.view (cta r p)).regs = (σ₂.view (cta r p)).regs := by simpa using congrArg BlockState.regs hl'
  have hp : (σ₁.view (cta r p)).pids = (σ₂.view (cta r p)).pids := by simpa using congrArg BlockState.pids hl'
  have hn : (σ₁.view (cta r p)).numPids = (σ₂.view (cta r p)).numPids := by simpa using congrArg BlockState.numPids hl'
  simp only [InitView, HasReg, hr, hp, hn]

theorem coreView_of_sameLocal {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P} {ch : Nat}
    {σ₁ σ₂ : DistState} (hl : DistState.SameLocal (cta r p) σ₁ σ₂) :
    CoreView P twoChunks r p ch (σ₁.view (cta r p)) ↔ CoreView P twoChunks r p ch (σ₂.view (cta r p)) := by
  have hl' : { σ₁.view (cta r p) with mem := (σ₂.view (cta r p)).mem } = σ₂.view (cta r p) := hl
  have hr : (σ₁.view (cta r p)).regs = (σ₂.view (cta r p)).regs := by simpa using congrArg BlockState.regs hl'
  simp only [CoreView, HasReg, initView_of_sameLocal hl, hr]

private theorem cutGuard_of_sameLocal {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {pc : ScaledPC twoChunks} {σ₁ σ₂ : DistState} (hl : DistState.SameLocal (cta r p) σ₁ σ₂) :
    CutGuard P twoChunks r p pc (σ₁.view (cta r p)) ↔ CutGuard P twoChunks r p pc (σ₂.view (cta r p)) := by
  cases pc <;> simp only [CutGuard, initView_of_sameLocal hl, coreView_of_sameLocal hl]

private def withInitView (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (b : BlockState) : BlockState :=
  let s : BlockState :=
    { b with
      pids := DistState.programIds [p.val]
      numPids := fun ax => if ax = 0 then P else 1 }
  let s := s.setReg "ntokens" .int [] (Tile.scalar (1 : Int))
  let s := s.setReg "N" .int [] (Tile.scalar ((totalCols P twoChunks : Nat) : Int))
  let s := s.setReg "stride_m" .int [] (Tile.scalar ((totalCols P twoChunks : Nat) : Int))
  let s := s.setReg "stride_n" .int [] (Tile.scalar (1 : Int))
  let s := s.setReg "rank" .int [] (Tile.scalar (r.val : Int))
  let s := s.setReg "num_ranks" .int [] (Tile.scalar (2 : Int))
  let s := s.setReg "N_CHUNKS" .int [] (Tile.scalar ((chunkCount twoChunks : Nat) : Int))
  s

private def withCoreView (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  let s := withInitView P twoChunks r p b
  let s := s.setReg "pid" .nat [] (Tile.scalar p.val)
  let s := s.setReg "npid" .nat [] (Tile.scalar P)
  let s := s.setReg "N_per_chunk" .int [] (Tile.scalar (P : Int))
  let s := s.setReg "blocks_n_per_chunk" .int [] (Tile.scalar (P : Int))
  let s := s.setReg "blocks_m" .int [] (Tile.scalar (1 : Int))
  let s := s.setReg "n_chunk" .int [] (Tile.scalar (ch : Int))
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

private theorem withInitView_eq {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P} {b : BlockState}
    (h : InitView P twoChunks r p b) : withInitView P twoChunks r p b = b := by
  rcases h with ⟨hp, hn, h1, h2, h3, h4, h5, h6, h7⟩
  have hbase : ({ b with pids := DistState.programIds [p.val], numPids := fun ax => if ax = 0 then P else 1 } : BlockState) = b := by
    cases b; simp_all
  unfold withInitView; dsimp only
  rw [hbase, setReg_idempotent h1, setReg_idempotent h2, setReg_idempotent h3,
      setReg_idempotent h4, setReg_idempotent h5, setReg_idempotent h6, setReg_idempotent h7]

private theorem withCoreView_eq {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P} {ch : Nat} {b : BlockState}
    (h : CoreView P twoChunks r p ch b) : withCoreView P twoChunks r p ch b = b := by
  rcases h with ⟨hi, h1, h2, h3, h4, h5, h6⟩
  unfold withCoreView; dsimp only
  rw [withInitView_eq hi, setReg_idempotent h1, setReg_idempotent h2, setReg_idempotent h3,
      setReg_idempotent h4, setReg_idempotent h5, setReg_idempotent h6]

private theorem setReg_same (s : BlockState) (nm : RegName) (dt : TileDType) (sh : TileShape) (v : Tile dt sh) :
    (s.setReg nm dt sh v).regs dt sh nm = some v := by
  simp [BlockState.setReg]

private theorem setReg_ne (s : BlockState) {nm nm' : RegName} {dt dt' : TileDType} {sh sh' : TileShape}
    (v : Tile dt sh) (hne : nm' ≠ nm) :
    (s.setReg nm dt sh v).regs dt' sh' nm' = s.regs dt' sh' nm' := by
  simp [BlockState.setReg, hne]

private theorem hasReg_of_regs_eq {b b' : BlockState} {nm : RegName} {dt : TileDType}
    {sh : TileShape} {v : Tile dt sh}
    (heq : ∀ dt' sh', b'.regs dt' sh' nm = b.regs dt' sh' nm) (h : HasReg b nm dt sh v) :
    HasReg b' nm dt sh v :=
  ⟨(heq dt sh).trans h.1, fun dt' sh' hne => (heq dt' sh').trans (h.2 dt' sh' hne)⟩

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

private def coreNames : List RegName :=
  ["ntokens", "N", "stride_m", "stride_n", "rank", "num_ranks", "N_CHUNKS",
   "pid", "npid", "N_per_chunk", "blocks_n_per_chunk", "blocks_m", "n_chunk"]

private theorem setReg_regs_of_core {s : BlockState} {nm nm' : RegName} {dt dt' : TileDType}
    {sh sh' : TileShape} (v : Tile dt sh) (hnm' : coreNames.contains nm' = Bool.true)
    (hnm : coreNames.contains nm = Bool.false) :
    (s.setReg nm dt sh v).regs dt' sh' nm' = s.regs dt' sh' nm' :=
  setReg_ne s v (fun heq => by subst heq; rw [hnm] at hnm'; cases hnm')

private theorem coreView_withCoreView (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    CoreView P twoChunks r p ch (withCoreView P twoChunks r p ch b) := by
  refine ⟨⟨rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals
    unfold withCoreView withInitView
    dsimp only
    repeat (first | exact hasReg_setReg_same .. | apply hasReg_setReg_ne _ (by decide))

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

private def purePreservesCore : Stmt → Bool
  | .assign _ _ nm op => pureOp op && !(coreNames.contains nm)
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

private theorem stepStmts_cons {st : Stmt} {rest : List Stmt} {s s' : BlockState}
    (h : stepStmt st s = some s') :
    stepStmts (st :: rest) s = stepStmts rest s' := by rw [stepStmts, h]

private theorem stmtsFoot_cons {st : Stmt} {rest : List Stmt} {s s' : BlockState}
    (h : stepStmt st s = some s') :
    stmtsFoot (st :: rest) s = Foot.seq (stmtFoot st s) (stmtsFoot rest s') := by
  rw [stmtsFoot, h]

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
          have := (Bool.and_eq_true_iff.mp h.1).2; simpa using this
        simp only [stepStmt, bind, Option.bind_eq_some_iff, Option.some.injEq] at hst
        obtain ⟨v, _, rfl⟩ := hst
        refine ⟨hm, hp, hn, fun dt' sh' nm' hnm' => ?_⟩
        rw [hr dt' sh' nm' hnm']
        have hne : nm' ≠ nm := fun heq => by subst heq; rw [hnot] at hnm'; cases hnm'
        exact setReg_ne b v hne
      | _ => cases h.1

private theorem coreView_of_purePreservesCore {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P} {ch : Nat}
    {code : List Stmt} (h : code.all purePreservesCore = Bool.true) {b b' : BlockState}
    (hc : CoreView P twoChunks r p ch b) (hrun : stepStmts code b = some b') :
    CoreView P twoChunks r p ch b' ∧ b'.mem = b.mem := by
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

private theorem pureStmt_of_purePreservesCore {st : Stmt} (h : purePreservesCore st = Bool.true) :
    pureStmt st = Bool.true := by
  cases st with
  | assign _ _ _ op => exact (Bool.and_eq_true_iff.mp h).1
  | _ => cases h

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
    match sh' with
    | [1, 1] =>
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
            dsimp only; rw [evalOp_tile11 hp]; rfl
          · exact False.elim h
    | [] | [_] | 0 :: _ :: _ | (_ + 2) :: _ :: _ | 1 :: 0 :: _ | 1 :: (_ + 2) :: _ | 1 :: 1 :: _ :: _ =>
      simp only at h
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
    match sh' with
    | [1, 1] =>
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
            dsimp only; rw [evalOp_tile11 ho]; rfl
          · exact False.elim h
    | [] | [_] | 0 :: _ :: _ | (_ + 2) :: _ :: _ | 1 :: 0 :: _ | 1 :: (_ + 2) :: _ | 1 :: 1 :: _ :: _ =>
      simp only at h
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
    match sh with
    | [1, 1] =>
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
    | [] | [_] | 0 :: _ :: _ | (_ + 2) :: _ :: _ | 1 :: 0 :: _ | 1 :: (_ + 2) :: _ | 1 :: 1 :: _ :: _ =>
      simp only at h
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
    match sh with
    | [1, 1] =>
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
    | [] | [_] | 0 :: _ :: _ | (_ + 2) :: _ :: _ | 1 :: 0 :: _ | 1 :: (_ + 2) :: _ | 1 :: 1 :: _ :: _ =>
      simp only at h
  | _ => exact False.elim h

private theorem opt_some_bind {α β : Type} (a : α) (f : α → Option β) : (some a).bind f = f a := rfl

private theorem evalOp_full_real11 (e : Op .real []) (s : BlockState) :
    @evalOp .real [1, 1] (.full [1, 1] e) s = (evalOp e s).bind fun v => some ⟨fun _ => v.data PUnit.unit⟩ := by
  rw [evalOp]; rfl

private theorem evalOp_full_bf16_11 (e : Op .bf16 []) (s : BlockState) :
    @evalOp .bf16 [1, 1] (.full [1, 1] e) s = (evalOp e s).bind fun v => some ⟨fun _ => v.data PUnit.unit⟩ := by
  rw [evalOp]; rfl

private theorem evalOp_broadcast_bf16_11 (e : Op .bf16 []) (s : BlockState) :
    @evalOp .bf16 [1, 1] (.broadcast e [1, 1]) s = (evalOp e s).bind fun v => some ⟨fun _ => v.data PUnit.unit⟩ := by
  rw [evalOp]; rfl

private theorem evalOp_expandDim1_1 {dt : TileDType} (a : Op dt [1]) (s : BlockState) :
    @evalOp dt [1, 1] (Op.expandDim (shape := [1]) (1 : Fin (0 + 2)) a) s =
      (evalOp a s).bind fun va => some (Tile.expandDim (shape := [1]) (1 : Fin (0 + 2)) va) := by
  change evalOp (Op.expandDim (shape := [1]) (1 : Fin 2) a) s = _
  rw [evalOp_expandDim]; rfl

private theorem evalOp_expandDim0_1 {dt : TileDType} (a : Op dt [1]) (s : BlockState) :
    @evalOp dt [1, 1] (Op.expandDim (shape := [1]) (0 : Fin (1 + 1)) a) s =
      (evalOp a s).bind fun va => some (Tile.expandDim (shape := [1]) (0 : Fin (1 + 1)) va) := by
  change evalOp (Op.expandDim (shape := [1]) (0 : Fin 2) a) s = _
  rw [evalOp_expandDim]; rfl

private theorem evalOp_castFloat_bf16_real_11 (a : Op .bf16 [1, 1]) (s : BlockState) :
    @evalOp .real [1, 1] (.castFloat .bf16 .real a) s = (evalOp a s).bind fun va => some ⟨fun i => FloatDType.bf16.cast .real (va.data i)⟩ := by
  change evalOp (Op.castFloat FloatDType.bf16 FloatDType.real a) s = _
  rw [evalOp]; rfl

private theorem evalOp_castFloat_real_bf16_11 (a : Op .real [1, 1]) (s : BlockState) :
    @evalOp .bf16 [1, 1] (.castFloat .real .bf16 a) s = (evalOp a s).bind fun va => some ⟨fun i => FloatDType.real.cast .bf16 (va.data i)⟩ := by
  change evalOp (Op.castFloat FloatDType.real FloatDType.bf16 a) s = _
  rw [evalOp]; rfl

private theorem evalOp_add_real_11 (a b : Op .real [1, 1]) (s : BlockState) :
    @evalOp .real [1, 1] (.add .real (.consSame (.consSame .nil)) a b) s =
      (evalOp a s).bind fun va => (evalOp b s).bind fun vb =>
        some (Tile.bop NumericDType.real.add (.consSame (.consSame .nil)) va vb) := by
  change evalOp (Op.add NumericDType.real (.consSame (.consSame .nil)) a b) s = _
  rw [evalOp]; rfl

private theorem evalOp_withPrecision_real_11 (prec : IndexComputePrecision) (a : Op .real [1, 1]) (s : BlockState) :
    @evalOp .real [1, 1] (.withPrecision .real prec a) s = evalOp a s := by
  change evalOp (Op.withPrecision FloatDType.real prec a) s = _
  rw [evalOp]; rfl

private theorem evalOp_castFloat_real_bf16_0 (a : Op .real []) (s : BlockState) :
    @evalOp .bf16 [] (.castFloat .real .bf16 a) s = (evalOp a s).bind fun va => some ⟨fun i => FloatDType.real.cast .bf16 (va.data i)⟩ := by
  change evalOp (Op.castFloat FloatDType.real FloatDType.bf16 a) s = _
  rw [evalOp]; rfl

private theorem toNat_mul_add (a b c : Nat) : ((a : Int) * (b : Int) + (c : Int)).toNat = a * b + c := by
  rw [← Nat.cast_mul, ← Nat.cast_add, Int.toNat_natCast]

private theorem toNat_mul_add_mul_add (ch P k N q : Nat) :
    ((ch : Int) * (P : Int) + ((k : Int) * (N : Int) + (q : Int))).toNat = ch * P + (k * N + q) := by
  rw [← Nat.cast_mul, ← Nat.cast_mul, ← Nat.cast_add, ← Nat.cast_add, Int.toNat_natCast]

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
                                          | (whnf; arg @4; first
                                              | (rw [stepPrefixCode_eq]; tactic => exact $h)
                                              | (whnf; arg @4; rw [stepPrefixCode_eq]; tactic => exact $h)))))))))))))

/-! #### Pure list checks (independent of `P`, `p`, `twoChunks`) -/

private theorem preambleCode_pure : preambleCode.all pureStmt = Bool.true := by rfl'
private theorem waitArgsCode_pure : waitArgsCode.all purePreservesCore = Bool.true := by rfl'
private theorem lb8Code_pure : lb8Code.all purePreservesCore = Bool.true := by rfl'
private theorem by0Code_pure : by0Code.all purePreservesCore = Bool.true := by rfl'
private theorem by2Code_pure : by2Code.all purePreservesCore = Bool.true := by rfl'
private theorem pl0Code_pure : pl0Code.all purePreservesCore = Bool.true := by rfl'
private theorem pl2Code_pure : pl2Code.all purePreservesCore = Bool.true := by rfl'
private theorem lb10Code_pure : lb10Code.all purePreservesCore = Bool.true := by rfl'

/-! #### Cut 0 (`start`): preamble + `n_chunk = 0` + `dl.wait(gemm_done_flag_ptr + 0)` -/

private def cut0Code : List Stmt :=
  preambleCode ++ [.assign .int [] "n_chunk" (.constInt 0)] ++ waitArgsCode

private theorem cut0Code_pure : cut0Code.all pureStmt = Bool.true := by rfl'

private def cut0Pre (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (b : BlockState) : BlockState :=
  let s := (withInitView P twoChunks r p b).setReg "pid" .nat [] (Tile.scalar p.val)
  let s := s.setReg "npid" .nat [] (Tile.scalar P)
  let s := s.setReg "N_per_chunk" .int [] (Tile.scalar (P : Int))
  let s := s.setReg "N_per_chunk" .int [] (Tile.scalar (P : Int))
  let s := s.setReg "blocks_n_per_chunk" .int [] (Tile.scalar (P : Int))
  let s := s.setReg "blocks_m" .int [] (Tile.scalar (1 : Int))
  let s := s.setReg "__triton_dist_control_6_start" .int [] (Tile.scalar (0 : Int))
  let s := s.setReg "__triton_dist_control_6_stop" .int [] (Tile.scalar ((chunkCount twoChunks : Nat) : Int))
  s.setReg "__triton_dist_control_6_step" .nat [] (Tile.scalar (1 : Nat))

private def cut0S1 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (b : BlockState) : BlockState :=
  (cut0Pre P twoChunks r p b).setReg "n_chunk" .int [] (Tile.scalar (0 : Int))

private def waitArgsEnd (ch : Nat) (s : BlockState) : BlockState :=
  let s := s.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar ("gemm_done_flag_ptr", ch))
  let s := s.setReg "__triton_dist_site0_arg1" .nat [] (Tile.scalar (1 : Nat))
  s.setReg "__triton_dist_site0_arg2" .nat [] (Tile.scalar (1 : Nat))

private theorem preambleCode_step (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (b : BlockState) :
    stepStmts preambleCode (withInitView P twoChunks r p b) = some (cut0Pre P twoChunks r p b) := by
  have hl : preambleCode =
      [preambleCode[0]!, preambleCode[1]!, preambleCode[2]!, preambleCode[3]!,
       preambleCode[4]!, preambleCode[5]!, preambleCode[6]!, preambleCode[7]!,
       preambleCode[8]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .nat "pid" p.val (by
    refine ⟨rfl, ?_⟩; simp [evalOp, withInitView, DistState.programIds]))]
  rw [stepStmts_cons (step1_scalar _ _ .nat "npid" P (by
    refine ⟨rfl, ?_⟩; simp [evalOp, withInitView, BlockState.setReg]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "N_per_chunk" (P : Int) (by
    refine ⟨rfl, ?_⟩
    cases twoChunks
    · simp [evalOp, withInitView, totalCols, chunkCount, BlockState.setReg, Tile.bop,
        NumericDType.add, NumericDType.sub, IntegralDType.floorDiv, ComparableDType.lt]
    · simp [evalOp, withInitView, totalCols, chunkCount, BlockState.setReg, Tile.bop,
        NumericDType.add, NumericDType.sub, IntegralDType.floorDiv, ComparableDType.lt]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "N_per_chunk" (P : Int) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, BlockState.setReg]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "blocks_n_per_chunk" (P : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, BlockState.setReg, Tile.bop,
      NumericDType.add, NumericDType.sub, IntegralDType.floorDiv, ComparableDType.lt]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "blocks_m" (1 : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, withInitView, BlockState.setReg, Tile.bop,
      NumericDType.add, NumericDType.sub, IntegralDType.floorDiv, ComparableDType.lt]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_control_6_start" (0 : Int) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_control_6_stop" ((chunkCount twoChunks : Nat) : Int) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, withInitView, BlockState.setReg]))]
  rw [stepStmts_cons (step1_scalar _ _ .nat "__triton_dist_control_6_step" (1 : Nat) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts.nil]; rfl

private theorem waitArgsCode_step {ch : Nat} {s : BlockState}
    (hch : s.regs .int [] "n_chunk" = some (Tile.scalar (ch : Int))) :
    stepStmts waitArgsCode s = some (waitArgsEnd ch s) := by
  have hl : waitArgsCode = [waitArgsCode[0]!, waitArgsCode[1]!, waitArgsCode[2]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site0_arg0" ("gemm_done_flag_ptr", ch) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, hch, Tile.bop]))]
  rw [stepStmts_cons (step1_scalar _ _ .nat "__triton_dist_site0_arg1" 1 (by
    refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts_cons (step1_scalar _ _ .nat "__triton_dist_site0_arg2" 1 (by
    refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts.nil]; rfl

private theorem cut0_prepare_aux (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (sIn sPre sArg : BlockState)
    (hpre : stepStmts preambleCode sIn = some
      (((sPre.setReg "__triton_dist_control_6_start" .int [] (Tile.scalar (0 : Int)))
          |>.setReg "__triton_dist_control_6_stop" .int [] (Tile.scalar ((chunkCount twoChunks : Nat) : Int)))
          |>.setReg "__triton_dist_control_6_step" .nat [] (Tile.scalar (1 : Nat))))
    (hiter : stepStmts [.assign .int [] "n_chunk" (.constInt 0)]
      (((sPre.setReg "__triton_dist_control_6_start" .int [] (Tile.scalar (0 : Int)))
          |>.setReg "__triton_dist_control_6_stop" .int [] (Tile.scalar ((chunkCount twoChunks : Nat) : Int)))
          |>.setReg "__triton_dist_control_6_step" .nat [] (Tile.scalar (1 : Nat))) = some sArg)
    (hwait : stepStmts waitArgsCode sArg = some (waitArgsEnd 0 sArg)) :
    arFixedBody.start.prepare (scaledArgs P r p) sIn =
      some ⟨⟨waitArgsEnd 0 sArg, cut0Code⟩,
            some (gWaitGemmS r 0, kLocalReduce twoChunks 0)⟩ := by
  cases twoChunks <;> fin_cases r
  all_goals
    conv_lhs => step_code hpre
    conv_lhs => step_code hiter
    conv_lhs => step_code hwait
    rfl'

set_option maxHeartbeats 800000 in
private theorem cut0_coreView (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (b : BlockState) :
    CoreView P twoChunks r p 0 (waitArgsEnd 0 (cut0S1 P twoChunks r p b)) := by
  refine ⟨⟨rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals
    unfold waitArgsEnd cut0S1 cut0Pre withInitView
    dsimp only
    repeat (first | exact hasReg_setReg_same .. | apply hasReg_setReg_ne _ (by decide))

private theorem cut0_prepare (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (b : BlockState) (hi : InitView P twoChunks r p b) :
    arFixedBody.start.prepare (scaledArgs P r p) b =
      some ⟨⟨waitArgsEnd 0 (cut0S1 P twoChunks r p b), cut0Code⟩,
            some (gWaitGemmS r 0, kLocalReduce twoChunks 0)⟩ := by
  conv_lhs => rw [← withInitView_eq hi]
  have hpre := preambleCode_step P hP twoChunks r p b
  have hiter : stepStmts [.assign .int [] "n_chunk" (.constInt 0)] (cut0Pre P twoChunks r p b) =
      some (cut0S1 P twoChunks r p b) := by
    rw [stepStmts_cons (step1_scalar _ _ .int "n_chunk" (0 : Int) (by refine ⟨rfl, ?_⟩; simp [evalOp])),
        stepStmts.nil]; rfl
  have hwait : stepStmts waitArgsCode (cut0S1 P twoChunks r p b) =
      some (waitArgsEnd 0 (cut0S1 P twoChunks r p b)) :=
    waitArgsCode_step (by simp [cut0S1, BlockState.setReg])
  exact cut0_prepare_aux P twoChunks r p _ _ _ hpre hiter hwait

/-! #### Cut 1 (`localReduce`): local top-k reduction (`TOPK = 2`) and pre-publish barrier arrive -/

private def cut1Code : List Stmt :=
  [bind0Stmt] ++ lb2Code ++ [site1BindStmt] ++ lb4Code ++ [site2BindStmt] ++ localStmts

private def cut1S0 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  (withCoreView P twoChunks r p ch b).setReg "__triton_dist_site0_result" .nat [] (Tile.scalar 0)

private def cut1S2 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  let s := (cut1S0 P twoChunks r p ch b).setReg "token" .nat [] (Tile.scalar 0)
  let s := s.setReg "offs_n_chunk" .int [] (Tile.scalar ((ch * P : Nat) : Int))
  s.setReg "__triton_dist_site1_arg0" .ptr [] (Tile.scalar ("grouped_gemm_out_ptr", ch * P))

private def cut1S2b (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  (cut1S2 P twoChunks r p ch b).setReg "__triton_dist_site1_result" .ptr [] (Tile.scalar ("grouped_gemm_out_ptr", ch * P))

private def cut1S4 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  let s := (cut1S2b P twoChunks r p ch b).setReg "input_this_chunk_ptr" .ptr [] (Tile.scalar ("grouped_gemm_out_ptr", ch * P))
  s.setReg "__triton_dist_site2_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", ch * P))

private def cut1S4b (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  (cut1S4 P twoChunks r p ch b).setReg "__triton_dist_site2_result" .ptr [] (Tile.scalar ("symm_reduce_buffer", ch * P))

private def cut1PreLoop (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  (cut1S4b P twoChunks r p ch b).setReg "reduced_topk_this_chunk_ptr" .ptr [] (Tile.scalar ("symm_reduce_buffer", ch * P))

private def localVal (P : Nat) (twoChunks : Bool) (p : Fin P) (ch : Nat) (b : BlockState) : TileCarrier .bf16 :=
  let v0 := b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + p.val)
  let v1 := b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + (totalCols P twoChunks + p.val))
  let r0 := FloatDType.bf16.cast .real v0
  let r1 := FloatDType.bf16.cast .real v1
  FloatDType.bf16.ofReal (FloatDType.bf16.storeValue
    (FloatDType.real.cast .bf16
      (NumericDType.real.add (NumericDType.real.add (some 0) r0) r1)))

private theorem localVal_of_reals {P : Nat} {twoChunks : Bool} {p : Fin P} {ch : Nat} {b : BlockState} {x0 x1 : ℝ}
    (h0 : b.mem "grouped_gemm_out_ptr" (ch * P + p.val) = .of .bf16 (some x0))
    (h1 : b.mem "grouped_gemm_out_ptr" (ch * P + (totalCols P twoChunks + p.val)) = .of .bf16 (some x1)) :
    localVal P twoChunks p ch b = some (x0 + x1) := by
  unfold localVal BlockState.readMemAs
  rw [h0, h1]
  simp [MemCell.of, MemCell.readAs, FloatDType.ofReal, FloatDType.storeValue, FloatDType.cast,
    FloatDType.toWithBot, FloatDType.ofWithBot, NumericDType.add]

private noncomputable def cut1PreK (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  let s := (cut1PreLoop P twoChunks r p ch b).setReg "tile_id" .int [] (Tile.scalar (p.val : Int))
  let s := s.setReg "tid_m" .int [] (Tile.scalar (0 : Int))
  let s := s.setReg "tid_n" .int [] (Tile.scalar (p.val : Int))
  let s := s.setReg "offs_m" .int [1] ⟨fun _ => 0⟩
  let s := s.setReg "offs_n" .int [1] ⟨fun _ => (p.val : Int)⟩
  let s := s.setReg "mask_m" .bool [1] ⟨fun _ => Bool.true⟩
  let s := s.setReg "mask_n" .bool [1] ⟨fun _ => Bool.true⟩
  s.setReg "reduced_vals" .real [1, 1] ⟨fun _ => some (0 : ℝ)⟩

private noncomputable def cut1AfterK0 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  let v0 := b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + p.val)
  let r0 := FloatDType.bf16.cast .real v0
  let s := (cut1PreK P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 0)
  let s := s.setReg "expert_offset" .int [1] ⟨fun _ => 0⟩
  let s := s.setReg "expert_vals" .bf16 [1, 1] ⟨fun _ => v0⟩
  s.setReg "reduced_vals" .real [1, 1] ⟨fun _ => NumericDType.real.add (some 0) r0⟩

private noncomputable def cut1AfterK1 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  let v0 := b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + p.val)
  let v1 := b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + (totalCols P twoChunks + p.val))
  let r0 := FloatDType.bf16.cast .real v0
  let r1 := FloatDType.bf16.cast .real v1
  let s := (cut1AfterK0 P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 1)
  let s := s.setReg "expert_offset" .int [1] ⟨fun _ => 1⟩
  let s := s.setReg "expert_vals" .bf16 [1, 1] ⟨fun _ => v1⟩
  s.setReg "reduced_vals" .real [1, 1] ⟨fun _ => NumericDType.real.add (NumericDType.real.add (some 0) r0) r1⟩

private noncomputable def cut1AfterLoop (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  let v0 := b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + p.val)
  let v1 := b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + (totalCols P twoChunks + p.val))
  let r0 := FloatDType.bf16.cast .real v0
  let r1 := FloatDType.bf16.cast .real v1
  let s := (cut1AfterK1 P twoChunks r p ch b).setReg "local_offset" .int [1, 1] ⟨fun _ => (p.val : Int)⟩
  s.writeMemTyped .bf16 "symm_reduce_buffer" (ch * P + p.val)
    (FloatDType.real.cast .bf16 (NumericDType.real.add (NumericDType.real.add (some 0) r0) r1))

private noncomputable def cut1End (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  ((cut1AfterLoop P twoChunks r p ch b).setReg "__triton_dist_site3_arg0" .ptr [] (Tile.scalar ("grid_barrier_ptr", 0)))
    |>.setReg "__triton_dist_site3_arg1" .bool [] (Tile.scalar Bool.true)

private theorem cut1_s0_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts [bind0Stmt] (withCoreView P twoChunks r p ch b) = some (cut1S0 P twoChunks r p ch b) := by
  rw [stepStmts_cons (step1_scalar _ _ .nat "__triton_dist_site0_result" 0 (by refine ⟨rfl, ?_⟩; simp [evalOp])),
      stepStmts.nil]; rfl

private theorem cut1_s2_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts lb2Code (cut1S0 P twoChunks r p ch b) = some (cut1S2 P twoChunks r p ch b) := by
  have hl : lb2Code = [lb2Code[0]!, lb2Code[1]!, lb2Code[2]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .nat "token" 0 (by
    refine ⟨rfl, ?_⟩; simp [evalOp, cut1S0, BlockState.setReg]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "offs_n_chunk" ((ch * P : Nat) : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, cut1S0, withCoreView, withInitView, BlockState.setReg, Tile.bop, NumericDType.mul]))]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site1_arg0" ("grouped_gemm_out_ptr", ch * P) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, BlockState.setReg, Tile.bop, Tile.ptrAdd]; omega))]
  rw [stepStmts.nil]; rfl

private theorem cut1_s2b_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts [site1BindStmt] (cut1S2 P twoChunks r p ch b) = some (cut1S2b P twoChunks r p ch b) := by
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site1_result" ("grouped_gemm_out_ptr", ch * P) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, cut1S2, BlockState.setReg])),
      stepStmts.nil]; rfl

private theorem cut1_s4_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts lb4Code (cut1S2b P twoChunks r p ch b) = some (cut1S4 P twoChunks r p ch b) := by
  have hl : lb4Code = [lb4Code[0]!, lb4Code[1]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "input_this_chunk_ptr" ("grouped_gemm_out_ptr", ch * P) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, cut1S2b, BlockState.setReg]))]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site2_arg0" ("symm_reduce_buffer", ch * P) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, cut1S2b, cut1S2, BlockState.setReg, Tile.bop, Tile.ptrAdd]; omega))]
  rw [stepStmts.nil]; rfl

private theorem cut1_s4b_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts [site2BindStmt] (cut1S4 P twoChunks r p ch b) = some (cut1S4b P twoChunks r p ch b) := by
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site2_result" ("symm_reduce_buffer", ch * P) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, cut1S4, BlockState.setReg])),
      stepStmts.nil]; rfl

private theorem cut1PreK_mem (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    (cut1PreK P twoChunks r p ch b).mem = b.mem := by
  simp [cut1PreK, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView, withInitView, BlockState.setReg]

private theorem cut1AfterK0_mem (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    (cut1AfterK0 P twoChunks r p ch b).mem = b.mem := by
  simp [cut1AfterK0, cut1PreK_mem, BlockState.setReg]

set_option maxHeartbeats 800000 in
private theorem cut1_sLocalLoop_step (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Nat) (b : BlockState) :
    stepStmt sLocalLoop (cut1PreLoop P twoChunks r p ch b) = some (cut1AfterLoop P twoChunks r p ch b) := by
  have hpLt : p.val < P := p.isLt
  have h1 : stepStmt sLocalLoop (cut1PreLoop P twoChunks r p ch b) =
      stepForRangeIntAux "tile_id" (p.val : Int) (P : Int) P localLoopBody (cut1PreLoop P twoChunks r p ch b) := by
    have hdef : ∃ a1 a2 a3, sLocalLoop = .forRangeInt "tile_id" a1 a2 a3 localLoopBody ∧
        evalOp a1 (cut1PreLoop P twoChunks r p ch b) = some (Tile.scalar (p.val : Int)) ∧
        evalOp a2 (cut1PreLoop P twoChunks r p ch b) = some (Tile.scalar (P : Int)) ∧
        evalOp a3 (cut1PreLoop P twoChunks r p ch b) = some (Tile.scalar P) := by
      refine ⟨_, _, _, by rfl', ?_, ?_, ?_⟩
      · simp [evalOp, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView,
          BlockState.setReg]
      · simp [evalOp, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView,
          BlockState.setReg, Tile.bop, NumericDType.mul]
      · simp [evalOp, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView,
          BlockState.setReg]
    rcases hdef with ⟨a1, a2, a3, hEq, ha, hb, hc⟩
    rw [hEq, stepStmt]; simp only [ha, hb, hc, bind, Option.bind, Option.bind_some]; rfl
  rw [h1]; unfold stepForRangeIntAux
  have hPne : P ≠ 0 := Nat.ne_of_gt hP
  have hlt : (p.val : Int) < (P : Int) := by omega
  simp only [hPne, ↓reduceIte, hlt]
  have hbody : localLoopBody =
      [localLoopBody[0]!, localLoopBody[1]!, localLoopBody[2]!, localLoopBody[3]!,
       localLoopBody[4]!, localLoopBody[5]!, localLoopBody[6]!, .forLoop "k" 2 kLoopBody,
       localLoopBody[8]!, localLoopBody[9]!] := by rfl'
  have hkbody : kLoopBody = [kLoopBody[0]!, kLoopBody[1]!, kLoopBody[2]!] := by rfl'
  rw [hbody]
  rw [stepStmts_cons (step1_scalar _ _ .int "tid_m" (0 : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView,
      BlockState.setReg, Tile.bop,
      NumericDType.add, NumericDType.sub, IntegralDType.floorDiv, ComparableDType.lt, hP.ne']
    have hge : ¬ ((p.val : Int) < 0) := by omega
    simp [hge]
    exact Int.ediv_eq_zero_of_lt (by omega) (by omega)))]
  rw [stepStmts_cons (step1_scalar _ _ .int "tid_n" (p.val : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView,
      BlockState.setReg, Tile.bop,
      NumericDType.add, NumericDType.sub, NumericDType.mul, IntegralDType.floorDiv, ComparableDType.lt, hP.ne']
    have hge : ¬ ((p.val : Int) < 0) := by omega
    simp [hge, Int.ediv_eq_zero_of_lt (show (0 : Int) ≤ p.val by omega) (show (p.val : Int) < P by omega)]))]
  rw [stepStmts_cons (step1_1 _ _ .int "offs_m" (0 : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, BlockState.setReg, Tile.bop,
      NumericDType.add, NumericDType.mul]))]
  rw [stepStmts_cons (step1_1 _ _ .int "offs_n" (p.val : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, BlockState.setReg, Tile.bop,
      NumericDType.add, NumericDType.mul]))]
  rw [stepStmts_cons (step1_1 _ _ .bool "mask_m" Bool.true (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView, withInitView,
      BlockState.setReg, Tile.bop, ComparableDType.lt]))]
  rw [stepStmts_cons (step1_1 _ _ .bool "mask_n" Bool.true (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView,
      BlockState.setReg, Tile.bop, ComparableDType.lt, hlt]))]
  rw [stepStmts_cons (step1_11 _ _ .real "reduced_vals" (some 0) (by
    refine ⟨rfl, ?_⟩
    change (evalOp (Op.full [1, 1] (Op.const 0)) _).map _ = _
    rw [evalOp_full_real11, evalOp]; rfl))]
  have hk : stepStmt (.forLoop "k" 2 kLoopBody) (cut1PreK P twoChunks r p ch b) =
      some (cut1AfterK1 P twoChunks r p ch b) := by
    rw [stepStmt]
    conv_lhs => unfold stepForLoopAux
    simp only [show (0 : Nat) < 2 by omega, ↓reduceIte]
    rw [hkbody]
    rw [stepStmts_cons (step1_1 _ _ .int "expert_offset" (0 : Int) (by
      refine ⟨rfl, ?_⟩
      simp [evalOp, cut1PreK, BlockState.setReg, Tile.bop,
        NumericDType.add, NumericDType.mul]))]
    rw [stepStmts_cons (step1_11 _ _ .bf16 "expert_vals" (b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + p.val)) (by
      refine ⟨rfl, ?_⟩
      simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1PreK, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView, withInitView,
        BlockState.setReg, Tile.bop, Tile.expandDim, Tile.ptrAdd,
        NumericDType.add, NumericDType.mul, BlockState.readMemValue, BlockState.readMemAs,
        FloatDType.ofReal, FloatDType.storeValue, Int.toNat_natCast]))]
    rw [stepStmts_cons (step1_11 _ _ .real "reduced_vals"
        (NumericDType.real.add (some 0) (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + p.val)))) (by
      refine ⟨rfl, ?_⟩
      change (evalOp (Op.add NumericDType.real (.consSame (.consSame .nil)) _ _) _).map _ = _
      rw [evalOp_add_real_11]
      simp [evalOp_castFloat_bf16_real_11, evalOp_withPrecision_real_11, evalOp, FloatDType.toTileDType, bind, Option.bind, Option.bind_some, cut1PreK, BlockState.setReg, Tile.bop]))]
    rw [stepStmts.nil]
    change stepForLoopAux "k" 1 2 kLoopBody (cut1AfterK0 P twoChunks r p ch b) = _
    conv_lhs => unfold stepForLoopAux
    simp only [show (1 : Nat) < 2 by omega, ↓reduceIte]
    rw [hkbody]
    rw [stepStmts_cons (step1_1 _ _ .int "expert_offset" (1 : Int) (by
      refine ⟨rfl, ?_⟩
      simp [evalOp, cut1AfterK0, cut1PreK, BlockState.setReg, Tile.bop,
        NumericDType.add, NumericDType.mul]))]
    rw [stepStmts_cons (step1_11 _ _ .bf16 "expert_vals"
        (b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + (totalCols P twoChunks + p.val))) (by
      refine ⟨rfl, ?_⟩
      simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1AfterK0, cut1PreK, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0,
        withCoreView, withInitView, BlockState.setReg, Tile.bop, Tile.expandDim, Tile.ptrAdd,
        NumericDType.add, NumericDType.mul, BlockState.readMemValue, BlockState.readMemAs,
        FloatDType.ofReal, FloatDType.storeValue, ← Nat.cast_add, Int.toNat_natCast, Nat.add_assoc]))]
    rw [stepStmts_cons (step1_11 _ _ .real "reduced_vals"
        (NumericDType.real.add (NumericDType.real.add (some 0)
          (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + p.val))))
          (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + (totalCols P twoChunks + p.val))))) (by
      refine ⟨rfl, ?_⟩
      change (evalOp (Op.add NumericDType.real (.consSame (.consSame .nil)) _ _) _).map _ = _
      rw [evalOp_add_real_11]
      simp [evalOp_castFloat_bf16_real_11, evalOp_withPrecision_real_11, evalOp, FloatDType.toTileDType, bind, Option.bind, Option.bind_some, cut1AfterK0, BlockState.setReg, Tile.bop]))]
    rw [stepStmts.nil]
    unfold stepForLoopAux; simp [cut1AfterK1, cut1AfterK0]
  change (match stepStmts (.forLoop "k" 2 kLoopBody :: [localLoopBody[8]!, localLoopBody[9]!]) (cut1PreK P twoChunks r p ch b) with
    | some s' => _ | none => none) = _
  rw [stepStmts_cons hk]
  rw [stepStmts_cons (step1_11 _ _ .int "local_offset" (p.val : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1AfterK1, cut1AfterK0, cut1PreK, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0,
      withCoreView, withInitView, BlockState.setReg, Tile.bop, Tile.expandDim,
      NumericDType.add, NumericDType.mul]))]
  rw [stepStmts_cons (step1_store11_ptr _ _ .bf16 "symm_reduce_buffer" (ch * P + p.val)
      (FloatDType.real.cast .bf16 (NumericDType.real.add (NumericDType.real.add (some 0)
        (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + p.val))))
        (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + (totalCols P twoChunks + p.val)))))) (by
    refine ⟨?_, ?_, ?_⟩
    · simp [evalOp_castFloat_real_bf16_11, evalOp_withPrecision_real_11, evalOp, FloatDType.toTileDType, bind, Option.bind, Option.bind_some, cut1AfterK1, BlockState.setReg]
    · simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1AfterK1, cut1AfterK0, cut1PreK, BlockState.setReg, Tile.bop, Tile.expandDim]
    · simp [evalOp, bind, Option.bind, Option.bind_some, cut1AfterK1, cut1AfterK0, cut1PreK, cut1PreLoop, BlockState.setReg,
        Tile.bop, Tile.ptrAdd, Int.toNat_natCast]))]
  rw [stepStmts.nil]
  unfold stepForRangeIntAux
  have hge : ¬ ((p.val : Int) + (P : Nat) < (P : Int)) := by omega
  simp only [hPne, ↓reduceIte, hge]
  rfl

private theorem cut1_localStmts_step (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Nat) (b : BlockState) :
    stepStmts localStmts (cut1S4b P twoChunks r p ch b) = some (cut1End P twoChunks r p ch b) := by
  have hl : localStmts = [localStmts[0]!, sLocalLoop, localStmts[2]!, localStmts[3]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "reduced_topk_this_chunk_ptr" ("symm_reduce_buffer", ch * P) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, cut1S4b, BlockState.setReg]))]
  change stepStmts (sLocalLoop :: _) (cut1PreLoop P twoChunks r p ch b) = _
  rw [stepStmts_cons (cut1_sLocalLoop_step P hP twoChunks r p ch b)]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site3_arg0" ("grid_barrier_ptr", 0) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts_cons (step1_scalar _ _ .bool "__triton_dist_site3_arg1" Bool.true (by
    refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts.nil]; rfl

private theorem cut1_stepStmts (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Nat) (b : BlockState) (hc : CoreView P twoChunks r p ch b) :
    stepStmts cut1Code b = some (cut1End P twoChunks r p ch b) := by
  conv_lhs => rw [← withCoreView_eq hc, cut1Code]
  have h1 := stepStmts_append (cut1_s0_step P twoChunks r p ch b) (cut1_s2_step P twoChunks r p ch b)
  have h2 := stepStmts_append h1 (cut1_s2b_step P twoChunks r p ch b)
  have h3 := stepStmts_append h2 (cut1_s4_step P twoChunks r p ch b)
  have h4 := stepStmts_append h3 (cut1_s4b_step P twoChunks r p ch b)
  exact stepStmts_append h4 (cut1_localStmts_step P hP twoChunks r p ch b)

private theorem cut1_prepare_aux (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Fin (chunkCount twoChunks)) (sIn s0 s2 s2b s4 s4b sMid : BlockState)
    (h0 : stepStmts [bind0Stmt] sIn = some s0)
    (h2 : stepStmts lb2Code s0 = some s2)
    (h2b : stepStmts [site1BindStmt] s2 = some s2b)
    (h4 : stepStmts lb4Code s2b = some s4)
    (h4b : stepStmts [site2BindStmt] s4 = some s4b)
    (h6 : stepStmts localStmts s4b = some
      ((sMid.setReg "__triton_dist_site3_arg0" .ptr [] (Tile.scalar ("grid_barrier_ptr", 0)))
        |>.setReg "__triton_dist_site3_arg1" .bool [] (Tile.scalar Bool.true))) :
    (kLocalReduce twoChunks ch.val).prepare (scaledArgs P r p) sIn =
      some ⟨⟨((sMid.setReg "__triton_dist_site3_arg0" .ptr [] (Tile.scalar ("grid_barrier_ptr", 0)))
               |>.setReg "__triton_dist_site3_arg1" .bool [] (Tile.scalar Bool.true)),
             cut1Code⟩,
            some (gBumpGrid r, kPreWait P twoChunks r ch.val)⟩ := by
  obtain ⟨Pm1, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hP)
  have hchLt : ch.val < chunkCount twoChunks := ch.isLt
  cases twoChunks
  · have hch0 : ch.val = 0 := by change ch.val < 1 at hchLt; omega
    fin_cases r
    all_goals
      simp only [hch0]
      conv_lhs => step_code h0
      conv_lhs => step_code h2
      conv_lhs => step_code h2b
      conv_lhs => step_code h4
      conv_lhs => step_code h4b
      conv_lhs => step_code h6
      rfl'
  · have hch : ch.val = 0 ∨ ch.val = 1 := by change ch.val < 2 at hchLt; omega
    rcases hch with hch0 | hch1 <;> fin_cases r
    all_goals
      try simp only [hch0]
      try simp only [hch1]
      conv_lhs => step_code h0
      conv_lhs => step_code h2
      conv_lhs => step_code h2b
      conv_lhs => step_code h4
      conv_lhs => step_code h4b
      conv_lhs => step_code h6
      rfl'

private theorem cut1_prepare (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Fin (chunkCount twoChunks)) (b : BlockState) (hc : CoreView P twoChunks r p ch.val b) :
    (kLocalReduce twoChunks ch.val).prepare (scaledArgs P r p) b =
      some ⟨⟨cut1End P twoChunks r p ch.val b, cut1Code⟩,
            some (gBumpGrid r, kPreWait P twoChunks r ch.val)⟩ := by
  conv_lhs => rw [← withCoreView_eq hc]
  exact cut1_prepare_aux P hP twoChunks r p ch _ _ _ _ _ _ _
    (cut1_s0_step P twoChunks r p ch.val b) (cut1_s2_step P twoChunks r p ch.val b)
    (cut1_s2b_step P twoChunks r p ch.val b) (cut1_s4_step P twoChunks r p ch.val b)
    (cut1_s4b_step P twoChunks r p ch.val b) (cut1_localStmts_step P hP twoChunks r p ch.val b)

set_option maxHeartbeats 800000 in
private theorem cut1_foot (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Nat) (b : BlockState) (hc : CoreView P twoChunks r p ch b) :
    stmtsFoot cut1Code b =
      (({(("grouped_gemm_out_ptr" : RegionName), ch * P + p.val),
        (("grouped_gemm_out_ptr" : RegionName), ch * P + (totalCols P twoChunks + p.val))} : Set BlockCell),
       ({(("symm_reduce_buffer" : RegionName), ch * P + p.val)} : Set BlockCell)) := by
  conv_lhs => rw [← withCoreView_eq hc, cut1Code]
  have hp0 : [bind0Stmt].all pureStmt = Bool.true := by rfl'
  have hp2 : lb2Code.all pureStmt = Bool.true := by rfl'
  have hp2b : [site1BindStmt].all pureStmt = Bool.true := by rfl'
  have hp4 : lb4Code.all pureStmt = Bool.true := by rfl'
  have hp4b : [site2BindStmt].all pureStmt = Bool.true := by rfl'
  have h1 := stepStmts_append (cut1_s0_step P twoChunks r p ch b) (cut1_s2_step P twoChunks r p ch b)
  have h2 := stepStmts_append h1 (cut1_s2b_step P twoChunks r p ch b)
  have h3 := stepStmts_append h2 (cut1_s4_step P twoChunks r p ch b)
  have h4 := stepStmts_append h3 (cut1_s4b_step P twoChunks r p ch b)
  rw [stmtsFoot_append h4, stmtsFoot_append h3, stmtsFoot_append h2, stmtsFoot_append h1,
      stmtsFoot_append (cut1_s0_step P twoChunks r p ch b),
      stmtsFoot_of_pure _ hp0, stmtsFoot_of_pure _ hp2, stmtsFoot_of_pure _ hp2b,
      stmtsFoot_of_pure _ hp4, stmtsFoot_of_pure _ hp4b]
  simp only [Foot.seq, Set.empty_union]
  have hl : localStmts = [localStmts[0]!, sLocalLoop, localStmts[2]!, localStmts[3]!] := by rfl'
  rw [hl]
  have hpre0 : stepStmt (localStmts[0]!) (cut1S4b P twoChunks r p ch b) =
      some (cut1PreLoop P twoChunks r p ch b) :=
    step1_scalar _ _ .ptr "reduced_topk_this_chunk_ptr" ("symm_reduce_buffer", ch * P)
      (by refine ⟨rfl, ?_⟩; simp [evalOp, cut1S4b, BlockState.setReg])
  rw [stmtsFoot_cons hpre0, foot1_pure _ _ (by rfl')]
  rw [stmtsFoot_cons (cut1_sLocalLoop_step P hP twoChunks r p ch b)]
  have hpostPure : [localStmts[2]!, localStmts[3]!].all pureStmt = Bool.true := by rfl'
  rw [stmtsFoot_of_pure _ hpostPure]
  simp only [Foot.seq, Set.empty_union, Set.union_empty]
  have hPne : P ≠ 0 := Nat.ne_of_gt hP
  have hlt : (p.val : Int) < (P : Int) := by omega
  have hge : ¬ ((p.val : Int) + (P : Nat) < (P : Int)) := by omega
  have hloopFoot : stmtFoot sLocalLoop (cut1PreLoop P twoChunks r p ch b) =
      rangeIntFoot "tile_id" (p.val : Int) (P : Int) P localLoopBody (cut1PreLoop P twoChunks r p ch b) := by
    have hdef : ∃ a1 a2 a3, sLocalLoop = .forRangeInt "tile_id" a1 a2 a3 localLoopBody ∧
        pureOp a1 = Bool.true ∧ pureOp a2 = Bool.true ∧ pureOp a3 = Bool.true ∧
        evalOp a1 (cut1PreLoop P twoChunks r p ch b) = some (Tile.scalar (p.val : Int)) ∧
        evalOp a2 (cut1PreLoop P twoChunks r p ch b) = some (Tile.scalar (P : Int)) ∧
        evalOp a3 (cut1PreLoop P twoChunks r p ch b) = some (Tile.scalar P) := by
      refine ⟨_, _, _, by rfl', by rfl', by rfl', by rfl', ?_, ?_, ?_⟩
      · simp [evalOp, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView,
          BlockState.setReg]
      · simp [evalOp, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView,
          BlockState.setReg, Tile.bop, NumericDType.mul]
      · simp [evalOp, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView,
          BlockState.setReg]
    rcases hdef with ⟨a1, a2, a3, hEq, hp1, hp2, hp3, ha, hb, hc⟩
    rw [hEq, stmtFoot, opReads_of_pureOp a1 hp1, opReads_of_pureOp a2 hp2, opReads_of_pureOp a3 hp3,
        ha, hb, hc]
    simp [Foot.seq]
  rw [hloopFoot]
  unfold rangeIntFoot
  simp only [hPne, ↓reduceIte, hlt]
  have hpreK : stepStmts [localLoopBody[0]!, localLoopBody[1]!, localLoopBody[2]!, localLoopBody[3]!,
      localLoopBody[4]!, localLoopBody[5]!, localLoopBody[6]!]
      ((cut1PreLoop P twoChunks r p ch b).setReg "tile_id" .int [] (Tile.scalar (p.val : Int))) =
      some (cut1PreK P twoChunks r p ch b) := by
    rw [stepStmts_cons (step1_scalar _ _ .int "tid_m" (0 : Int) (by
      refine ⟨rfl, ?_⟩
      simp [evalOp, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView,
        BlockState.setReg, Tile.bop,
        NumericDType.add, NumericDType.sub, IntegralDType.floorDiv, ComparableDType.lt, hP.ne']
      have hge0 : ¬ ((p.val : Int) < 0) := by omega
      simp [hge0, Int.ediv_eq_zero_of_lt (show (0 : Int) ≤ p.val by omega) hlt]))]
    rw [stepStmts_cons (step1_scalar _ _ .int "tid_n" (p.val : Int) (by
      refine ⟨rfl, ?_⟩
      simp [evalOp, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView,
        BlockState.setReg, Tile.bop,
        NumericDType.add, NumericDType.sub, NumericDType.mul, IntegralDType.floorDiv, ComparableDType.lt, hP.ne']
      have hge0 : ¬ ((p.val : Int) < 0) := by omega
      simp [hge0, Int.ediv_eq_zero_of_lt (show (0 : Int) ≤ p.val by omega) hlt]))]
    rw [stepStmts_cons (step1_1 _ _ .int "offs_m" (0 : Int) (by
      refine ⟨rfl, ?_⟩
      simp [evalOp, BlockState.setReg, Tile.bop,
        NumericDType.add, NumericDType.mul]))]
    rw [stepStmts_cons (step1_1 _ _ .int "offs_n" (p.val : Int) (by
      refine ⟨rfl, ?_⟩
      simp [evalOp, BlockState.setReg, Tile.bop,
        NumericDType.add, NumericDType.mul]))]
    rw [stepStmts_cons (step1_1 _ _ .bool "mask_m" Bool.true (by
      refine ⟨rfl, ?_⟩
      simp [evalOp, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView, withInitView,
        BlockState.setReg, Tile.bop, ComparableDType.lt]))]
    rw [stepStmts_cons (step1_1 _ _ .bool "mask_n" Bool.true (by
      refine ⟨rfl, ?_⟩
      simp [evalOp, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView,
        BlockState.setReg, Tile.bop, ComparableDType.lt, hlt]))]
    rw [stepStmts_cons (step1_11 _ _ .real "reduced_vals" (some 0) (by
      refine ⟨rfl, ?_⟩
      change (evalOp (Op.full [1, 1] (Op.const 0)) _).map _ = _
      rw [evalOp_full_real11, evalOp]; rfl))]
    rw [stepStmts.nil]; rfl
  have hkRun : stepStmt (.forLoop "k" 2 kLoopBody) (cut1PreK P twoChunks r p ch b) =
      some (cut1AfterK1 P twoChunks r p ch b) := by
    rw [stepStmt]
    conv_lhs => unfold stepForLoopAux
    simp only [show (0 : Nat) < 2 by omega, ↓reduceIte]
    have hkbody : kLoopBody = [kLoopBody[0]!, kLoopBody[1]!, kLoopBody[2]!] := by rfl'
    rw [hkbody]
    rw [stepStmts_cons (step1_1 _ _ .int "expert_offset" (0 : Int) (by
      refine ⟨rfl, ?_⟩
      simp [evalOp, cut1PreK, BlockState.setReg, Tile.bop,
        NumericDType.add, NumericDType.mul]))]
    rw [stepStmts_cons (step1_11 _ _ .bf16 "expert_vals" (b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + p.val)) (by
      refine ⟨rfl, ?_⟩
      simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1PreK, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView, withInitView,
        BlockState.setReg, Tile.bop, Tile.expandDim, Tile.ptrAdd,
        NumericDType.add, NumericDType.mul, BlockState.readMemValue, BlockState.readMemAs,
        FloatDType.ofReal, FloatDType.storeValue, Int.toNat_natCast]))]
    rw [stepStmts_cons (step1_11 _ _ .real "reduced_vals"
        (NumericDType.real.add (some 0) (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + p.val)))) (by
      refine ⟨rfl, ?_⟩
      change (evalOp (Op.add NumericDType.real (.consSame (.consSame .nil)) _ _) _).map _ = _
      rw [evalOp_add_real_11]
      simp [evalOp_castFloat_bf16_real_11, evalOp_withPrecision_real_11, evalOp, FloatDType.toTileDType, bind, Option.bind, Option.bind_some, cut1PreK, BlockState.setReg, Tile.bop]))]
    rw [stepStmts.nil]
    change stepForLoopAux "k" 1 2 kLoopBody (cut1AfterK0 P twoChunks r p ch b) = _
    conv_lhs => unfold stepForLoopAux
    simp only [show (1 : Nat) < 2 by omega, ↓reduceIte]
    rw [hkbody]
    rw [stepStmts_cons (step1_1 _ _ .int "expert_offset" (1 : Int) (by
      refine ⟨rfl, ?_⟩
      simp [evalOp, cut1AfterK0, cut1PreK, BlockState.setReg, Tile.bop,
        NumericDType.add, NumericDType.mul]))]
    rw [stepStmts_cons (step1_11 _ _ .bf16 "expert_vals"
        (b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + (totalCols P twoChunks + p.val))) (by
      refine ⟨rfl, ?_⟩
      simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1AfterK0, cut1PreK, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0,
        withCoreView, withInitView, BlockState.setReg, Tile.bop, Tile.expandDim, Tile.ptrAdd,
        NumericDType.add, NumericDType.mul, BlockState.readMemValue, BlockState.readMemAs,
        FloatDType.ofReal, FloatDType.storeValue, ← Nat.cast_add, Int.toNat_natCast, Nat.add_assoc]))]
    rw [stepStmts_cons (step1_11 _ _ .real "reduced_vals"
        (NumericDType.real.add (NumericDType.real.add (some 0)
          (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + p.val))))
          (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + (totalCols P twoChunks + p.val))))) (by
      refine ⟨rfl, ?_⟩
      change (evalOp (Op.add NumericDType.real (.consSame (.consSame .nil)) _ _) _).map _ = _
      rw [evalOp_add_real_11]
      simp [evalOp_castFloat_bf16_real_11, evalOp_withPrecision_real_11, evalOp, FloatDType.toTileDType, bind, Option.bind, Option.bind_some, cut1AfterK0, BlockState.setReg, Tile.bop]))]
    rw [stepStmts.nil]
    unfold stepForLoopAux; simp [cut1AfterK1, cut1AfterK0]
  have hbodySplit : localLoopBody =
      [localLoopBody[0]!, localLoopBody[1]!, localLoopBody[2]!, localLoopBody[3]!,
       localLoopBody[4]!, localLoopBody[5]!, localLoopBody[6]!] ++
      [.forLoop "k" 2 kLoopBody, localLoopBody[8]!, localLoopBody[9]!] := by rfl'
  have hbodyRun : stepStmts localLoopBody ((cut1PreLoop P twoChunks r p ch b).setReg "tile_id" .int [] (Tile.scalar (p.val : Int))) =
      some (cut1AfterLoop P twoChunks r p ch b) := by
    rw [hbodySplit]
    refine stepStmts_append hpreK ?_
    rw [stepStmts_cons hkRun]
    rw [stepStmts_cons (step1_11 _ _ .int "local_offset" (p.val : Int) (by
      refine ⟨rfl, ?_⟩
      simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1AfterK1, cut1AfterK0, cut1PreK, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0,
        withCoreView, withInitView, BlockState.setReg, Tile.bop, Tile.expandDim,
        NumericDType.add, NumericDType.mul]))]
    rw [stepStmts_cons (step1_store11_ptr _ _ .bf16 "symm_reduce_buffer" (ch * P + p.val)
        (FloatDType.real.cast .bf16 (NumericDType.real.add (NumericDType.real.add (some 0)
          (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + p.val))))
          (FloatDType.bf16.cast .real (b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + (totalCols P twoChunks + p.val)))))) (by
      refine ⟨?_, ?_, ?_⟩
      · simp [evalOp_castFloat_real_bf16_11, evalOp_withPrecision_real_11, evalOp, FloatDType.toTileDType, bind, Option.bind, Option.bind_some, cut1AfterK1, BlockState.setReg]
      · simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1AfterK1, cut1AfterK0, cut1PreK, BlockState.setReg, Tile.bop, Tile.expandDim]
      · simp [evalOp, bind, Option.bind, Option.bind_some, cut1AfterK1, cut1AfterK0, cut1PreK, cut1PreLoop, BlockState.setReg,
          Tile.bop, Tile.ptrAdd, Int.toNat_natCast]))]
    rw [stepStmts.nil]; rfl
  rw [hbodyRun]
  dsimp only
  have hnextFoot : rangeIntFoot "tile_id" ((p.val : Int) + (P : Nat)) (P : Int) P localLoopBody
      (cut1AfterLoop P twoChunks r p ch b) = (∅, ∅) := by
    unfold rangeIntFoot; simp only [hPne, ↓reduceIte, hge]
  rw [hnextFoot]
  rw [hbodySplit, stmtsFoot_append hpreK]
  have hpreKPure : [localLoopBody[0]!, localLoopBody[1]!, localLoopBody[2]!, localLoopBody[3]!,
      localLoopBody[4]!, localLoopBody[5]!, localLoopBody[6]!].all pureStmt = Bool.true := by rfl'
  rw [stmtsFoot_of_pure _ hpreKPure]
  rw [stmtsFoot_cons hkRun]
  have hloc8 : stepStmt (localLoopBody[8]!) (cut1AfterK1 P twoChunks r p ch b) =
      some ((cut1AfterK1 P twoChunks r p ch b).setReg "local_offset" .int [1, 1] ⟨fun _ => (p.val : Int)⟩) :=
    step1_11 _ _ .int "local_offset" (p.val : Int) (by
      refine ⟨rfl, ?_⟩
      simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1AfterK1, cut1AfterK0, cut1PreK, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0,
        withCoreView, withInitView, BlockState.setReg, Tile.bop, Tile.expandDim,
        NumericDType.add, NumericDType.mul])
  rw [stmtsFoot_cons hloc8, foot1_pure (localLoopBody[8]!) _ (by rfl')]
  have hloc9 : stepStmt (localLoopBody[9]!)
      ((cut1AfterK1 P twoChunks r p ch b).setReg "local_offset" .int [1, 1] ⟨fun _ => (p.val : Int)⟩) =
      some (cut1AfterLoop P twoChunks r p ch b) :=
    step1_store11_ptr _ _ .bf16 "symm_reduce_buffer" (ch * P + p.val) _ (by
      refine ⟨?_, ?_, ?_⟩
      · simp [evalOp_castFloat_real_bf16_11, evalOp_withPrecision_real_11, evalOp, FloatDType.toTileDType, bind, Option.bind, Option.bind_some, cut1AfterK1, BlockState.setReg]
      · simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1AfterK1, cut1AfterK0, cut1PreK, BlockState.setReg, Tile.bop, Tile.expandDim]
      · simp [evalOp, bind, Option.bind, Option.bind_some, cut1AfterK1, cut1AfterK0, cut1PreK, cut1PreLoop, BlockState.setReg,
          Tile.bop, Tile.ptrAdd, Int.toNat_natCast])
  rw [stmtsFoot_cons hloc9, stmtsFoot]
  have hstoreF : stmtFoot (localLoopBody[9]!)
      ((cut1AfterK1 P twoChunks r p ch b).setReg "local_offset" .int [1, 1] ⟨fun _ => (p.val : Int)⟩) =
      (∅, ({(("symm_reduce_buffer" : RegionName), ch * P + p.val)} : Set BlockCell)) :=
    foot1_store11_ptr _ _ "symm_reduce_buffer" (ch * P + p.val) (by
      refine ⟨by rfl', by rfl', by rfl', ?_, ?_⟩
      · simp [evalOp, bind, Option.bind, Option.bind_some, cut1AfterK1, cut1AfterK0, cut1PreK, cut1PreLoop, BlockState.setReg,
          Tile.bop, Tile.ptrAdd, Int.toNat_natCast]
      · simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1AfterK1, cut1AfterK0, cut1PreK, BlockState.setReg, Tile.bop, Tile.expandDim])
  rw [hstoreF]
  have hkFoot : stmtFoot (.forLoop "k" 2 kLoopBody) (cut1PreK P twoChunks r p ch b) =
      (({(("grouped_gemm_out_ptr" : RegionName), ch * P + p.val),
        (("grouped_gemm_out_ptr" : RegionName), ch * P + (totalCols P twoChunks + p.val))} : Set BlockCell), ∅) := by
    rw [stmtFoot]
    conv_lhs => unfold loopFoot
    simp only [show (0 : Nat) < 2 by omega, ↓reduceIte]
    have hkbody : kLoopBody = [kLoopBody[0]!, kLoopBody[1]!, kLoopBody[2]!] := by rfl'
    have hkl0 : stepStmt (kLoopBody[0]!) ((cut1PreK P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 0)) =
        some (((cut1PreK P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 0)).setReg "expert_offset" .int [1] ⟨fun _ => 0⟩) :=
      step1_1 _ _ .int "expert_offset" (0 : Int) (by
        refine ⟨rfl, ?_⟩
        simp [evalOp, cut1PreK, BlockState.setReg, Tile.bop,
          NumericDType.add, NumericDType.mul])
    have hkl1 : stepStmt (kLoopBody[1]!) (((cut1PreK P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 0)).setReg "expert_offset" .int [1] ⟨fun _ => 0⟩) =
        some ((((cut1PreK P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 0)).setReg "expert_offset" .int [1] ⟨fun _ => 0⟩).setReg "expert_vals" .bf16 [1, 1] ⟨fun _ => b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + p.val)⟩) :=
      step1_11 _ _ .bf16 "expert_vals" _ (by
        refine ⟨rfl, ?_⟩
        simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1PreK, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView, withInitView,
          BlockState.setReg, Tile.bop, Tile.expandDim, Tile.ptrAdd,
          NumericDType.add, NumericDType.mul, BlockState.readMemValue, BlockState.readMemAs,
          FloatDType.ofReal, FloatDType.storeValue, Int.toNat_natCast])
    have hkl2 : stepStmt (kLoopBody[2]!) ((((cut1PreK P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 0)).setReg "expert_offset" .int [1] ⟨fun _ => 0⟩).setReg "expert_vals" .bf16 [1, 1] ⟨fun _ => b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + p.val)⟩) =
        some (cut1AfterK0 P twoChunks r p ch b) :=
      step1_11 _ _ .real "reduced_vals" _ (by
        refine ⟨rfl, ?_⟩
        change (evalOp (Op.add NumericDType.real (.consSame (.consSame .nil)) _ _) _).map _ = _
        rw [evalOp_add_real_11]
        simp [evalOp_castFloat_bf16_real_11, evalOp_withPrecision_real_11, evalOp, FloatDType.toTileDType, bind, Option.bind, Option.bind_some, cut1PreK, BlockState.setReg, Tile.bop])
    have hk0Run : stepStmts kLoopBody ((cut1PreK P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 0)) =
        some (cut1AfterK0 P twoChunks r p ch b) := by
      rw [hkbody, stepStmts_cons hkl0, stepStmts_cons hkl1, stepStmts_cons hkl2, stepStmts.nil]
    have hload0F : stmtFoot (kLoopBody[1]!) (((cut1PreK P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 0)).setReg "expert_offset" .int [1] ⟨fun _ => 0⟩) =
        (({(("grouped_gemm_out_ptr" : RegionName), ch * P + p.val)} : Set BlockCell), ∅) := by
      let sLoad0 := ((cut1PreK P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 0)).setReg "expert_offset" .int [1] ⟨fun _ => 0⟩
      have hform : ∃ ptr m pad, kLoopBody[1]! = .assign .bf16 [1, 1] "expert_vals" (.load .bf16 (.ptr ptr) (.mask m) pad) ∧
          pureOp ptr = Bool.true ∧ pureOp m = Bool.true ∧
          (evalOp ptr sLoad0).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (("grouped_gemm_out_ptr" : RegionName), ch * P + p.val) ∧
          (evalOp m sLoad0).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true := by
        refine ⟨_, _, _, by rfl', by rfl', by rfl', ?_, ?_⟩
        · simp [sLoad0, evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1PreK, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0, withCoreView, withInitView,
            BlockState.setReg, Tile.bop, Tile.expandDim, Tile.ptrAdd, NumericDType.add, NumericDType.mul, Int.toNat_natCast]
        · simp [sLoad0, evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1PreK, BlockState.setReg, Tile.bop, Tile.expandDim]
      rcases hform with ⟨ptr, m, pad, hEq, hpP, hmP, hpE, hmE⟩
      exact foot1_load11_mask hEq hpP hmP hpE hmE
    rw [hk0Run]
    dsimp only
    conv_lhs =>
      arg 1
      rw [hkbody, stmtsFoot_cons hkl0, foot1_pure (kLoopBody[0]!) _ (by rfl'), stmtsFoot_cons hkl1, hload0F,
          stmtsFoot_cons hkl2, foot1_pure (kLoopBody[2]!) _ (by rfl'), stmtsFoot]
    conv_lhs =>
      arg 2; unfold loopFoot
    simp only [show (0 : Nat) + 1 = 1 from rfl, show (1 : Nat) < 2 by omega, ↓reduceIte]
    have hkr0 : stepStmt (kLoopBody[0]!) ((cut1AfterK0 P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 1)) =
        some (((cut1AfterK0 P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 1)).setReg "expert_offset" .int [1] ⟨fun _ => 1⟩) :=
      step1_1 _ _ .int "expert_offset" (1 : Int) (by
        refine ⟨rfl, ?_⟩
        simp [evalOp, cut1AfterK0, cut1PreK, BlockState.setReg, Tile.bop,
          NumericDType.add, NumericDType.mul])
    have hkr1 : stepStmt (kLoopBody[1]!) (((cut1AfterK0 P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 1)).setReg "expert_offset" .int [1] ⟨fun _ => 1⟩) =
        some ((((cut1AfterK0 P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 1)).setReg "expert_offset" .int [1] ⟨fun _ => 1⟩).setReg "expert_vals" .bf16 [1, 1] ⟨fun _ => b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + (totalCols P twoChunks + p.val))⟩) :=
      step1_11 _ _ .bf16 "expert_vals" _ (by
        refine ⟨rfl, ?_⟩
        simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1AfterK0, cut1PreK, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0,
          withCoreView, withInitView, BlockState.setReg, Tile.bop, Tile.expandDim, Tile.ptrAdd,
          NumericDType.add, NumericDType.mul, BlockState.readMemValue, BlockState.readMemAs,
          FloatDType.ofReal, FloatDType.storeValue, ← Nat.cast_add, Int.toNat_natCast, Nat.add_assoc])
    have hkr2 : stepStmt (kLoopBody[2]!) ((((cut1AfterK0 P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 1)).setReg "expert_offset" .int [1] ⟨fun _ => 1⟩).setReg "expert_vals" .bf16 [1, 1] ⟨fun _ => b.readMemAs .bf16 "grouped_gemm_out_ptr" (ch * P + (totalCols P twoChunks + p.val))⟩) =
        some (cut1AfterK1 P twoChunks r p ch b) :=
      step1_11 _ _ .real "reduced_vals" _ (by
        refine ⟨rfl, ?_⟩
        change (evalOp (Op.add NumericDType.real (.consSame (.consSame .nil)) _ _) _).map _ = _
        rw [evalOp_add_real_11]
        simp [evalOp_castFloat_bf16_real_11, evalOp_withPrecision_real_11, evalOp, FloatDType.toTileDType, bind, Option.bind, Option.bind_some, cut1AfterK0, BlockState.setReg, Tile.bop])
    have hk1Run : stepStmts kLoopBody ((cut1AfterK0 P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 1)) =
        some (cut1AfterK1 P twoChunks r p ch b) := by
      rw [hkbody, stepStmts_cons hkr0, stepStmts_cons hkr1, stepStmts_cons hkr2, stepStmts.nil]
    have hload1F : stmtFoot (kLoopBody[1]!) (((cut1AfterK0 P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 1)).setReg "expert_offset" .int [1] ⟨fun _ => 1⟩) =
        (({(("grouped_gemm_out_ptr" : RegionName), ch * P + (totalCols P twoChunks + p.val))} : Set BlockCell), ∅) := by
      let sLoad1 := ((cut1AfterK0 P twoChunks r p ch b).setReg "k" .nat [] (Tile.scalar 1)).setReg "expert_offset" .int [1] ⟨fun _ => 1⟩
      have hform : ∃ ptr m pad, kLoopBody[1]! = .assign .bf16 [1, 1] "expert_vals" (.load .bf16 (.ptr ptr) (.mask m) pad) ∧
          pureOp ptr = Bool.true ∧ pureOp m = Bool.true ∧
          (evalOp ptr sLoad1).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (("grouped_gemm_out_ptr" : RegionName), ch * P + (totalCols P twoChunks + p.val)) ∧
          (evalOp m sLoad1).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true := by
        refine ⟨_, _, _, by rfl', by rfl', by rfl', ?_, ?_⟩
        · simp [sLoad1, evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1AfterK0, cut1PreK, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0,
            withCoreView, withInitView, BlockState.setReg, Tile.bop, Tile.expandDim, Tile.ptrAdd,
            NumericDType.add, NumericDType.mul, ← Nat.cast_add, Int.toNat_natCast, Nat.add_assoc]
        · simp [sLoad1, evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut1AfterK0, cut1PreK, BlockState.setReg, Tile.bop, Tile.expandDim]
      rcases hform with ⟨ptr, m, pad, hEq, hpP, hmP, hpE, hmE⟩
      exact foot1_load11_mask hEq hpP hmP hpE hmE
    rw [hk1Run]
    dsimp only
    conv_lhs =>
      arg 2; arg 1
      rw [hkbody, stmtsFoot_cons hkr0, foot1_pure (kLoopBody[0]!) _ (by rfl'), stmtsFoot_cons hkr1, hload1F,
          stmtsFoot_cons hkr2, foot1_pure (kLoopBody[2]!) _ (by rfl'), stmtsFoot]
    have hdone : loopFoot "k" 2 2 kLoopBody (cut1AfterK1 P twoChunks r p ch b) = (∅, ∅) := by
      unfold loopFoot; simp
    rw [show (1 : Nat) + 1 = 2 from rfl, hdone]
    simp [Foot.seq, Set.pair_comm]
  rw [hkFoot]
  simp [Foot.seq]

private theorem cut1End_mem (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    (cut1End P twoChunks r p ch b).mem "symm_reduce_buffer" (ch * P + p.val) =
      .of .bf16 (localVal P twoChunks p ch b) := by
  simp [cut1End, cut1AfterLoop, localVal, BlockState.setReg, BlockState.writeMemTyped, BlockState.writeMemAs]

set_option maxHeartbeats 800000 in
private theorem cut1End_coreView (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    CoreView P twoChunks r p ch (cut1End P twoChunks r p ch b) := by
  have h1 : ∀ dt sh nm, coreNames.contains nm = Bool.true →
      (cut1PreLoop P twoChunks r p ch b).regs dt sh nm = (withCoreView P twoChunks r p ch b).regs dt sh nm := by
    intro dt sh nm hnm
    unfold cut1PreLoop cut1S4b cut1S4 cut1S2b cut1S2 cut1S0
    generalize withCoreView P twoChunks r p ch b = base
    repeat (rw [setReg_regs_of_core _ hnm (by decide)])
  have h2 : ∀ dt sh nm, coreNames.contains nm = Bool.true →
      (cut1End P twoChunks r p ch b).regs dt sh nm = (cut1PreLoop P twoChunks r p ch b).regs dt sh nm := by
    intro dt sh nm hnm
    unfold cut1End cut1AfterLoop cut1AfterK1 cut1AfterK0 cut1PreK
    simp only [BlockState.writeMemTyped, BlockState.writeMemAs]
    generalize cut1PreLoop P twoChunks r p ch b = base
    repeat (rw [setReg_regs_of_core _ hnm (by decide)])
  have hreg : ∀ dt sh nm, coreNames.contains nm = Bool.true →
      (cut1End P twoChunks r p ch b).regs dt sh nm = (withCoreView P twoChunks r p ch b).regs dt sh nm :=
    fun dt sh nm hnm => (h2 dt sh nm hnm).trans (h1 dt sh nm hnm)
  have hpids : (cut1End P twoChunks r p ch b).pids = (withCoreView P twoChunks r p ch b).pids := by
    simp [cut1End, cut1AfterLoop, cut1AfterK1, cut1AfterK0, cut1PreK, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0,
      BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.setReg]
  have hnpids : (cut1End P twoChunks r p ch b).numPids = (withCoreView P twoChunks r p ch b).numPids := by
    simp [cut1End, cut1AfterLoop, cut1AfterK1, cut1AfterK0, cut1PreK, cut1PreLoop, cut1S4b, cut1S4, cut1S2b, cut1S2, cut1S0,
      BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.setReg]
  rcases coreView_withCoreView P twoChunks r p ch b with
    ⟨⟨hp0, hn0, r1, r2, r3, r4, r5, r6, r7⟩, r8, r9, r10, r11, r12, r13⟩
  refine ⟨⟨hpids.trans hp0, hnpids.trans hn0,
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

/-! #### Pure intermediate cuts (`2` preWait, `3` afterPre, `4` poll0, `5` poll1, `6` postArrive, `7` postWait) -/

private theorem cut2_prepare (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Fin (chunkCount twoChunks)) (b : BlockState) :
    (kPreWait P twoChunks r ch.val).prepare (scaledArgs P r p) b =
      some ⟨⟨b, []⟩, some (gWaitGrid r ((2 * ch.val + 1) * P), kAfterPre twoChunks ch.val)⟩ := by
  have hchLt : ch.val < chunkCount twoChunks := ch.isLt
  cases twoChunks
  · have hch0 : ch.val = 0 := by change ch.val < 1 at hchLt; omega
    fin_cases r; all_goals simp only [hch0]; rfl'
  · have hch : ch.val = 0 ∨ ch.val = 1 := by change ch.val < 2 at hchLt; omega
    rcases hch with hch0 | hch1 <;> fin_cases r
    all_goals try simp only [hch0]
    all_goals try simp only [hch1]
    all_goals rfl'

private def cut3P0Code : List Stmt := lb8Code ++ by0Code
private def cut3Pne0Code : List Stmt := lb8Code ++ lb10Code
private def cut4Code (r : Fin 2) : List Stmt :=
  by2Code ++ [.assign .int [] "peer" (.constInt 0)] ++ pl0Code ++ [symmAtTopkStmt r 0] ++ pl2Code
private def cut5Code (r : Fin 2) : List Stmt :=
  [.assign .int [] "peer" (.constInt 1)] ++ pl0Code ++ [symmAtTopkStmt r 1] ++ pl2Code
private def cut6Code : List Stmt := lb10Code

private theorem cut3P0Code_pure : cut3P0Code.all purePreservesCore = Bool.true := by rfl'
private theorem cut3Pne0Code_pure : cut3Pne0Code.all purePreservesCore = Bool.true := by rfl'
private theorem cut4Code_pure (r : Fin 2) : (cut4Code r).all purePreservesCore = Bool.true := by fin_cases r <;> rfl'
private theorem cut5Code_pure (r : Fin 2) : (cut5Code r).all purePreservesCore = Bool.true := by fin_cases r <;> rfl'
private theorem cut6Code_pure : cut6Code.all purePreservesCore = Bool.true := by rfl'

private theorem lb8Code_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts lb8Code (withCoreView P twoChunks r p ch b) =
      some ((withCoreView P twoChunks r p ch b).setReg "__triton_dist_control_6_0_16_condition" .bool []
        (Tile.scalar (decide (p.val = 0)))) := by
  have hl : lb8Code = [lb8Code[0]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .bool "__triton_dist_control_6_0_16_condition" (decide (p.val = 0)) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, withCoreView, BlockState.setReg, Tile.bop, ComparableDType.eq]))]
  rw [stepStmts.nil]

private theorem by0Code_step {ch : Nat} {s : BlockState}
    (hch : s.regs .int [] "n_chunk" = some (Tile.scalar (ch : Int))) :
    stepStmts by0Code s =
      some ((s.setReg "__triton_dist_site4_arg0" .ptr [] (Tile.scalar ("topk_done_ptr", ch)))
        |>.setReg "__triton_dist_site4_arg1" .int [] (Tile.scalar (1 : Int))) := by
  have hl : by0Code = [by0Code[0]!, by0Code[1]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site4_arg0" ("topk_done_ptr", ch) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, hch, Tile.bop]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_site4_arg1" (1 : Int) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts.nil]

private theorem lb10Code_step (s : BlockState) :
    stepStmts lb10Code s =
      some ((s.setReg "__triton_dist_site7_arg0" .ptr [] (Tile.scalar ("grid_barrier_ptr", 0)))
        |>.setReg "__triton_dist_site7_arg1" .bool [] (Tile.scalar Bool.true)) := by
  have hl : lb10Code = [lb10Code[0]!, lb10Code[1]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site7_arg0" ("grid_barrier_ptr", 0) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts_cons (step1_scalar _ _ .bool "__triton_dist_site7_arg1" Bool.true (by
    refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts.nil]

private theorem cut3_p0_prepare_aux (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Fin (chunkCount twoChunks)) (sIn s8 : BlockState)
    (h8 : stepStmts lb8Code sIn =
      some (s8.setReg "__triton_dist_control_6_0_16_condition" .bool [] (Tile.scalar Bool.true)))
    (hby0 : stepStmts by0Code
      (s8.setReg "__triton_dist_control_6_0_16_condition" .bool [] (Tile.scalar Bool.true)) =
      some (((s8.setReg "__triton_dist_control_6_0_16_condition" .bool [] (Tile.scalar Bool.true))
          |>.setReg "__triton_dist_site4_arg0" .ptr [] (Tile.scalar ("topk_done_ptr", ch.val)))
          |>.setReg "__triton_dist_site4_arg1" .int [] (Tile.scalar (1 : Int)))) :
    (kAfterPre twoChunks ch.val).prepare (scaledArgs P r p) sIn =
      some ⟨⟨(((s8.setReg "__triton_dist_control_6_0_16_condition" .bool [] (Tile.scalar Bool.true))
               |>.setReg "__triton_dist_site4_arg0" .ptr [] (Tile.scalar ("topk_done_ptr", ch.val)))
               |>.setReg "__triton_dist_site4_arg1" .int [] (Tile.scalar (1 : Int))),
             cut3P0Code⟩,
            some (gStoreTopkS r ch.val, kPoll0 twoChunks ch.val)⟩ := by
  have hchLt : ch.val < chunkCount twoChunks := ch.isLt
  cases twoChunks
  · have hch0 : ch.val = 0 := by change ch.val < 1 at hchLt; omega
    fin_cases r
    all_goals
      simp only [hch0] at hby0 ⊢
      conv_lhs => step_code h8
      conv_lhs => step_code hby0
      rfl'
  · have hch : ch.val = 0 ∨ ch.val = 1 := by change ch.val < 2 at hchLt; omega
    rcases hch with hch0 | hch1 <;> fin_cases r
    all_goals
      try simp only [hch0] at hby0 ⊢
      try simp only [hch1] at hby0 ⊢
      conv_lhs => step_code h8
      conv_lhs => step_code hby0
      rfl'

private theorem cut3_p0_prepare (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (hp0 : p.val = 0)
    (ch : Fin (chunkCount twoChunks)) (b : BlockState) (hc : CoreView P twoChunks r p ch.val b) :
    ∃ s',
      (kAfterPre twoChunks ch.val).prepare (scaledArgs P r p) b =
        some ⟨⟨s', cut3P0Code⟩, some (gStoreTopkS r ch.val, kPoll0 twoChunks ch.val)⟩ ∧
      CoreView P twoChunks r p ch.val s' ∧ s'.mem = b.mem := by
  have h8 : stepStmts lb8Code (withCoreView P twoChunks r p ch.val b) =
      some ((withCoreView P twoChunks r p ch.val b).setReg "__triton_dist_control_6_0_16_condition" .bool [] (Tile.scalar Bool.true)) := by
    simpa [hp0] using lb8Code_step P twoChunks r p ch.val b
  have hby0 := by0Code_step (ch := ch.val)
    (s := (withCoreView P twoChunks r p ch.val b).setReg "__triton_dist_control_6_0_16_condition" .bool [] (Tile.scalar Bool.true))
    (by simp [withCoreView, BlockState.setReg])
  have hp := by
    have h0 := cut3_p0_prepare_aux P twoChunks r p ch _ _ h8 hby0
    rw [withCoreView_eq hc] at h0; exact h0
  have hruns := Cursor.prepare_code_runs hp rfl
  obtain ⟨hc', hm⟩ := coreView_of_purePreservesCore cut3P0Code_pure hc hruns
  exact ⟨_, hp, hc', hm⟩

private theorem cut3_pne0_prepare_aux (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Fin (chunkCount twoChunks)) (sIn s8 : BlockState)
    (h8 : stepStmts lb8Code sIn =
      some (s8.setReg "__triton_dist_control_6_0_16_condition" .bool [] (Tile.scalar Bool.false)))
    (h10 : stepStmts lb10Code
      (s8.setReg "__triton_dist_control_6_0_16_condition" .bool [] (Tile.scalar Bool.false)) =
      some (((s8.setReg "__triton_dist_control_6_0_16_condition" .bool [] (Tile.scalar Bool.false))
          |>.setReg "__triton_dist_site7_arg0" .ptr [] (Tile.scalar ("grid_barrier_ptr", 0)))
          |>.setReg "__triton_dist_site7_arg1" .bool [] (Tile.scalar Bool.true))) :
    (kAfterPre twoChunks ch.val).prepare (scaledArgs P r p) sIn =
      some ⟨⟨(((s8.setReg "__triton_dist_control_6_0_16_condition" .bool [] (Tile.scalar Bool.false))
               |>.setReg "__triton_dist_site7_arg0" .ptr [] (Tile.scalar ("grid_barrier_ptr", 0)))
               |>.setReg "__triton_dist_site7_arg1" .bool [] (Tile.scalar Bool.true)),
             cut3Pne0Code⟩,
            some (gBumpGrid r, kPostWait P twoChunks r ch.val)⟩ := by
  obtain ⟨Pm1, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hP)
  have hchLt : ch.val < chunkCount twoChunks := ch.isLt
  cases twoChunks
  · have hch0 : ch.val = 0 := by change ch.val < 1 at hchLt; omega
    fin_cases r
    all_goals
      simp only [hch0]
      conv_lhs => step_code h8
      conv_lhs => step_code h10
      rfl'
  · have hch : ch.val = 0 ∨ ch.val = 1 := by change ch.val < 2 at hchLt; omega
    rcases hch with hch0 | hch1 <;> fin_cases r
    all_goals
      try simp only [hch0]
      try simp only [hch1]
      conv_lhs => step_code h8
      conv_lhs => step_code h10
      rfl'

private theorem cut3_pne0_prepare (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (hpne : p.val ≠ 0)
    (ch : Fin (chunkCount twoChunks)) (b : BlockState) (hc : CoreView P twoChunks r p ch.val b) :
    ∃ s',
      (kAfterPre twoChunks ch.val).prepare (scaledArgs P r p) b =
        some ⟨⟨s', cut3Pne0Code⟩, some (gBumpGrid r, kPostWait P twoChunks r ch.val)⟩ ∧
      CoreView P twoChunks r p ch.val s' ∧ s'.mem = b.mem := by
  have h8 : stepStmts lb8Code (withCoreView P twoChunks r p ch.val b) =
      some ((withCoreView P twoChunks r p ch.val b).setReg "__triton_dist_control_6_0_16_condition" .bool [] (Tile.scalar Bool.false)) := by
    simpa [hpne] using lb8Code_step P twoChunks r p ch.val b
  have h10 := lb10Code_step
    ((withCoreView P twoChunks r p ch.val b).setReg "__triton_dist_control_6_0_16_condition" .bool [] (Tile.scalar Bool.false))
  have hp := by
    have h0 := cut3_pne0_prepare_aux P hP twoChunks r p ch _ _ h8 h10
    rw [withCoreView_eq hc] at h0; exact h0
  have hruns := Cursor.prepare_code_runs hp rfl
  obtain ⟨hc', hm⟩ := coreView_of_purePreservesCore cut3Pne0Code_pure hc hruns
  exact ⟨_, hp, hc', hm⟩

private theorem by2Code_step {s : BlockState}
    (hnr : s.regs .int [] "num_ranks" = some (Tile.scalar (2 : Int))) :
    stepStmts by2Code s =
      some (((s.setReg "__triton_dist_control_6_0_16_0_3_start" .int [] (Tile.scalar (0 : Int)))
          |>.setReg "__triton_dist_control_6_0_16_0_3_stop" .int [] (Tile.scalar (2 : Int)))
          |>.setReg "__triton_dist_control_6_0_16_0_3_step" .nat [] (Tile.scalar (1 : Nat))) := by
  have hl : by2Code = [by2Code[0]!, by2Code[1]!, by2Code[2]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_control_6_0_16_0_3_start" (0 : Int) (by refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_control_6_0_16_0_3_stop" (2 : Int) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, BlockState.setReg, hnr]))]
  rw [stepStmts_cons (step1_scalar _ _ .nat "__triton_dist_control_6_0_16_0_3_step" (1 : Nat) (by refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts.nil]

private theorem pl0Code_step {peer : Fin 2} {s : BlockState}
    (hpeer : s.regs .int [] "peer" = some (Tile.scalar (peer.val : Int))) :
    stepStmts pl0Code s =
      some ((s.setReg "__triton_dist_site5_arg0" .ptr [] (Tile.scalar ("topk_done_ptr", 0)))
        |>.setReg "__triton_dist_site5_arg1" .int [] (Tile.scalar (peer.val : Int))) := by
  have hl : pl0Code = [pl0Code[0]!, pl0Code[1]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site5_arg0" ("topk_done_ptr", 0) (by refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_site5_arg1" (peer.val : Int) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, BlockState.setReg, hpeer]))]
  rw [stepStmts.nil]

private theorem pl2Code_step {r peer : Fin 2} {ch : Nat} {s : BlockState}
    (hres : s.regs .ptr [] "__triton_dist_site5_result" = some (Tile.scalar (symmTopkName r peer, 0)))
    (hch : s.regs .int [] "n_chunk" = some (Tile.scalar (ch : Int))) :
    stepStmts pl2Code s =
      some (((s.setReg "peer_topk_done_ptr" .ptr [] (Tile.scalar (symmTopkName r peer, 0)))
          |>.setReg "__triton_dist_site6_arg0" .ptr [] (Tile.scalar (symmTopkName r peer, ch)))
          |>.setReg "__triton_dist_site6_arg1" .nat [] (Tile.scalar (1 : Nat))) := by
  have hl : pl2Code = [pl2Code[0]!, pl2Code[1]!, pl2Code[2]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "peer_topk_done_ptr" (symmTopkName r peer, 0) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, hres]))]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site6_arg0" (symmTopkName r peer, ch) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, BlockState.setReg, hch, Tile.bop]))]
  rw [stepStmts_cons (step1_scalar _ _ .nat "__triton_dist_site6_arg1" (1 : Nat) (by refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts.nil]

private theorem cut4_prepare_aux (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Fin (chunkCount twoChunks)) (sIn s2 sP sPl0 sSym : BlockState)
    (h2 : stepStmts by2Code sIn = some
      (((s2.setReg "__triton_dist_control_6_0_16_0_3_start" .int [] (Tile.scalar (0 : Int)))
          |>.setReg "__triton_dist_control_6_0_16_0_3_stop" .int [] (Tile.scalar (2 : Int)))
          |>.setReg "__triton_dist_control_6_0_16_0_3_step" .nat [] (Tile.scalar (1 : Nat))))
    (hP0 : stepStmts [.assign .int [] "peer" (.constInt 0)]
      (((s2.setReg "__triton_dist_control_6_0_16_0_3_start" .int [] (Tile.scalar (0 : Int)))
          |>.setReg "__triton_dist_control_6_0_16_0_3_stop" .int [] (Tile.scalar (2 : Int)))
          |>.setReg "__triton_dist_control_6_0_16_0_3_step" .nat [] (Tile.scalar (1 : Nat))) = some sP)
    (hpl0 : stepStmts pl0Code sP = some
      ((sPl0.setReg "__triton_dist_site5_arg0" .ptr [] (Tile.scalar ("topk_done_ptr", 0)))
          |>.setReg "__triton_dist_site5_arg1" .int [] (Tile.scalar (0 : Int))))
    (hsym : stepStmts [symmAtTopkStmt r 0]
      ((sPl0.setReg "__triton_dist_site5_arg0" .ptr [] (Tile.scalar ("topk_done_ptr", 0)))
          |>.setReg "__triton_dist_site5_arg1" .int [] (Tile.scalar (0 : Int))) = some sSym)
    (hpl2 : stepStmts pl2Code sSym = some
      (((sSym.setReg "peer_topk_done_ptr" .ptr [] (Tile.scalar (symmTopkName r 0, 0)))
          |>.setReg "__triton_dist_site6_arg0" .ptr [] (Tile.scalar (symmTopkName r 0, ch.val)))
          |>.setReg "__triton_dist_site6_arg1" .nat [] (Tile.scalar (1 : Nat)))) :
    (kPoll0 twoChunks ch.val).prepare (scaledArgs P r p) sIn =
      some ⟨⟨(((sSym.setReg "peer_topk_done_ptr" .ptr [] (Tile.scalar (symmTopkName r 0, 0)))
               |>.setReg "__triton_dist_site6_arg0" .ptr [] (Tile.scalar (symmTopkName r 0, ch.val)))
               |>.setReg "__triton_dist_site6_arg1" .nat [] (Tile.scalar (1 : Nat))),
             cut4Code r⟩,
            some (gPollTopkS 0 ch.val, kPoll1 twoChunks ch.val)⟩ := by
  have hchLt : ch.val < chunkCount twoChunks := ch.isLt
  cases twoChunks
  · have hch0 : ch.val = 0 := by change ch.val < 1 at hchLt; omega
    fin_cases r
    all_goals
      simp only [hch0] at hpl2 ⊢
      conv_lhs => step_code h2
      conv_lhs => step_code hP0
      conv_lhs => step_code hpl0
      conv_lhs => step_code hsym
      conv_lhs => step_code hpl2
      rfl'
  · have hch : ch.val = 0 ∨ ch.val = 1 := by change ch.val < 2 at hchLt; omega
    rcases hch with hch0 | hch1 <;> fin_cases r
    all_goals
      try simp only [hch0] at hpl2 ⊢
      try simp only [hch1] at hpl2 ⊢
      conv_lhs => step_code h2
      conv_lhs => step_code hP0
      conv_lhs => step_code hpl0
      conv_lhs => step_code hsym
      conv_lhs => step_code hpl2
      rfl'

private theorem cut4_prepare (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Fin (chunkCount twoChunks)) (b : BlockState) (hc : CoreView P twoChunks r p ch.val b) :
    ∃ s',
      (kPoll0 twoChunks ch.val).prepare (scaledArgs P r p) b =
        some ⟨⟨s', cut4Code r⟩, some (gPollTopkS 0 ch.val, kPoll1 twoChunks ch.val)⟩ ∧
      CoreView P twoChunks r p ch.val s' ∧ s'.mem = b.mem := by
  have h2 := by2Code_step (s := withCoreView P twoChunks r p ch.val b)
    (by simp [withCoreView, withInitView, BlockState.setReg])
  set s2End := (((withCoreView P twoChunks r p ch.val b).setReg "__triton_dist_control_6_0_16_0_3_start" .int [] (Tile.scalar (0 : Int)))
    |>.setReg "__triton_dist_control_6_0_16_0_3_stop" .int [] (Tile.scalar (2 : Int)))
    |>.setReg "__triton_dist_control_6_0_16_0_3_step" .nat [] (Tile.scalar (1 : Nat))
  have hP0 : stepStmts [.assign .int [] "peer" (.constInt 0)] s2End =
      some (s2End.setReg "peer" .int [] (Tile.scalar (0 : Int))) := by
    rw [stepStmts_cons (step1_scalar _ _ .int "peer" (0 : Int) (by refine ⟨rfl, ?_⟩; simp [evalOp])), stepStmts.nil]
  have hpl0 := pl0Code_step (peer := 0) (s := s2End.setReg "peer" .int [] (Tile.scalar (0 : Int)))
    (by simp [BlockState.setReg])
  set sPl0End := ((s2End.setReg "peer" .int [] (Tile.scalar (0 : Int))).setReg "__triton_dist_site5_arg0" .ptr [] (Tile.scalar ("topk_done_ptr", 0)))
    |>.setReg "__triton_dist_site5_arg1" .int [] (Tile.scalar (0 : Int))
  have hsym : stepStmts [symmAtTopkStmt r 0] sPl0End =
      some (sPl0End.setReg "__triton_dist_site5_result" .ptr [] (Tile.scalar (symmTopkName r 0, 0))) := by
    rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site5_result" (symmTopkName r 0, 0) (by
      refine ⟨rfl, ?_⟩; simp [evalOp, Tile.bop])), stepStmts.nil]
  have hpl2 := pl2Code_step (r := r) (peer := 0) (ch := ch.val)
    (s := sPl0End.setReg "__triton_dist_site5_result" .ptr [] (Tile.scalar (symmTopkName r 0, 0)))
    (by simp [BlockState.setReg])
    (by simp [sPl0End, s2End, withCoreView, BlockState.setReg])
  have hp := by
    have h0 := cut4_prepare_aux P twoChunks r p ch _ _ _ _ _ h2 hP0 hpl0 hsym hpl2
    rw [withCoreView_eq hc] at h0; exact h0
  have hruns := Cursor.prepare_code_runs hp rfl
  obtain ⟨hc', hm⟩ := coreView_of_purePreservesCore (cut4Code_pure r) hc hruns
  exact ⟨_, hp, hc', hm⟩

private theorem cut5_prepare_aux (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Fin (chunkCount twoChunks)) (sIn sP sPl0 sSym : BlockState)
    (hP1 : stepStmts [.assign .int [] "peer" (.constInt 1)] sIn = some sP)
    (hpl0 : stepStmts pl0Code sP = some
      ((sPl0.setReg "__triton_dist_site5_arg0" .ptr [] (Tile.scalar ("topk_done_ptr", 0)))
          |>.setReg "__triton_dist_site5_arg1" .int [] (Tile.scalar (1 : Int))))
    (hsym : stepStmts [symmAtTopkStmt r 1]
      ((sPl0.setReg "__triton_dist_site5_arg0" .ptr [] (Tile.scalar ("topk_done_ptr", 0)))
          |>.setReg "__triton_dist_site5_arg1" .int [] (Tile.scalar (1 : Int))) = some sSym)
    (hpl2 : stepStmts pl2Code sSym = some
      (((sSym.setReg "peer_topk_done_ptr" .ptr [] (Tile.scalar (symmTopkName r 1, 0)))
          |>.setReg "__triton_dist_site6_arg0" .ptr [] (Tile.scalar (symmTopkName r 1, ch.val)))
          |>.setReg "__triton_dist_site6_arg1" .nat [] (Tile.scalar (1 : Nat)))) :
    (kPoll1 twoChunks ch.val).prepare (scaledArgs P r p) sIn =
      some ⟨⟨(((sSym.setReg "peer_topk_done_ptr" .ptr [] (Tile.scalar (symmTopkName r 1, 0)))
               |>.setReg "__triton_dist_site6_arg0" .ptr [] (Tile.scalar (symmTopkName r 1, ch.val)))
               |>.setReg "__triton_dist_site6_arg1" .nat [] (Tile.scalar (1 : Nat))),
             cut5Code r⟩,
            some (gPollTopkS 1 ch.val, kPostArrive twoChunks ch.val)⟩ := by
  have hchLt : ch.val < chunkCount twoChunks := ch.isLt
  cases twoChunks
  · have hch0 : ch.val = 0 := by change ch.val < 1 at hchLt; omega
    fin_cases r
    all_goals
      simp only [hch0] at hpl2 ⊢
      conv_lhs => step_code hP1
      conv_lhs => step_code hpl0
      conv_lhs => step_code hsym
      conv_lhs => step_code hpl2
      rfl'
  · have hch : ch.val = 0 ∨ ch.val = 1 := by change ch.val < 2 at hchLt; omega
    rcases hch with hch0 | hch1 <;> fin_cases r
    all_goals
      try simp only [hch0] at hpl2 ⊢
      try simp only [hch1] at hpl2 ⊢
      conv_lhs => step_code hP1
      conv_lhs => step_code hpl0
      conv_lhs => step_code hsym
      conv_lhs => step_code hpl2
      rfl'

private theorem cut5_prepare (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Fin (chunkCount twoChunks)) (b : BlockState) (hc : CoreView P twoChunks r p ch.val b) :
    ∃ s',
      (kPoll1 twoChunks ch.val).prepare (scaledArgs P r p) b =
        some ⟨⟨s', cut5Code r⟩, some (gPollTopkS 1 ch.val, kPostArrive twoChunks ch.val)⟩ ∧
      CoreView P twoChunks r p ch.val s' ∧ s'.mem = b.mem := by
  have hP1 : stepStmts [.assign .int [] "peer" (.constInt 1)] (withCoreView P twoChunks r p ch.val b) =
      some ((withCoreView P twoChunks r p ch.val b).setReg "peer" .int [] (Tile.scalar (1 : Int))) := by
    rw [stepStmts_cons (step1_scalar _ _ .int "peer" (1 : Int) (by refine ⟨rfl, ?_⟩; simp [evalOp])), stepStmts.nil]
  have hpl0 := pl0Code_step (peer := 1)
    (s := (withCoreView P twoChunks r p ch.val b).setReg "peer" .int [] (Tile.scalar (1 : Int)))
    (by simp [BlockState.setReg])
  set sPl0End := (((withCoreView P twoChunks r p ch.val b).setReg "peer" .int [] (Tile.scalar (1 : Int))).setReg "__triton_dist_site5_arg0" .ptr [] (Tile.scalar ("topk_done_ptr", 0)))
    |>.setReg "__triton_dist_site5_arg1" .int [] (Tile.scalar (1 : Int))
  have hsym : stepStmts [symmAtTopkStmt r 1] sPl0End =
      some (sPl0End.setReg "__triton_dist_site5_result" .ptr [] (Tile.scalar (symmTopkName r 1, 0))) := by
    rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site5_result" (symmTopkName r 1, 0) (by
      refine ⟨rfl, ?_⟩; simp [evalOp, Tile.bop])), stepStmts.nil]
  have hpl2 := pl2Code_step (r := r) (peer := 1) (ch := ch.val)
    (s := sPl0End.setReg "__triton_dist_site5_result" .ptr [] (Tile.scalar (symmTopkName r 1, 0)))
    (by simp [BlockState.setReg])
    (by simp [sPl0End, withCoreView, BlockState.setReg])
  have hp := by
    have h0 := cut5_prepare_aux P twoChunks r p ch _ _ _ _ hP1 hpl0 hsym hpl2
    rw [withCoreView_eq hc] at h0; exact h0
  have hruns := Cursor.prepare_code_runs hp rfl
  obtain ⟨hc', hm⟩ := coreView_of_purePreservesCore (cut5Code_pure r) hc hruns
  exact ⟨_, hp, hc', hm⟩

private theorem cut6_prepare_aux (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Fin (chunkCount twoChunks)) (sIn : BlockState)
    (h10 : stepStmts lb10Code sIn = some
      ((sIn.setReg "__triton_dist_site7_arg0" .ptr [] (Tile.scalar ("grid_barrier_ptr", 0)))
        |>.setReg "__triton_dist_site7_arg1" .bool [] (Tile.scalar Bool.true))) :
    (kPostArrive twoChunks ch.val).prepare (scaledArgs P r p) sIn =
      some ⟨⟨((sIn.setReg "__triton_dist_site7_arg0" .ptr [] (Tile.scalar ("grid_barrier_ptr", 0)))
              |>.setReg "__triton_dist_site7_arg1" .bool [] (Tile.scalar Bool.true)),
             cut6Code⟩,
            some (gBumpGrid r, kPostWait P twoChunks r ch.val)⟩ := by
  obtain ⟨Pm1, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hP)
  have hchLt : ch.val < chunkCount twoChunks := ch.isLt
  cases twoChunks
  · have hch0 : ch.val = 0 := by change ch.val < 1 at hchLt; omega
    fin_cases r
    all_goals
      simp only [hch0]
      conv_lhs => step_code h10
      rfl'
  · have hch : ch.val = 0 ∨ ch.val = 1 := by change ch.val < 2 at hchLt; omega
    rcases hch with hch0 | hch1 <;> fin_cases r
    all_goals
      try simp only [hch0]
      try simp only [hch1]
      conv_lhs => step_code h10
      rfl'

private theorem cut6_prepare (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Fin (chunkCount twoChunks)) (b : BlockState) (hc : CoreView P twoChunks r p ch.val b) :
    ∃ s',
      (kPostArrive twoChunks ch.val).prepare (scaledArgs P r p) b =
        some ⟨⟨s', cut6Code⟩, some (gBumpGrid r, kPostWait P twoChunks r ch.val)⟩ ∧
      CoreView P twoChunks r p ch.val s' ∧ s'.mem = b.mem := by
  have hp := cut6_prepare_aux P hP twoChunks r p ch b (lb10Code_step b)
  have hruns : stepStmts cut6Code b = some _ := Cursor.prepare_code_runs hp rfl
  obtain ⟨hc', hm⟩ := coreView_of_purePreservesCore cut6Code_pure hc hruns
  exact ⟨_, hp, hc', hm⟩

private theorem cut7_prepare (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Fin (chunkCount twoChunks)) (b : BlockState) :
    (kPostWait P twoChunks r ch.val).prepare (scaledArgs P r p) b =
      some ⟨⟨b, []⟩, some (gWaitGrid r ((2 * ch.val + 2) * P), kAllreduce twoChunks ch.val)⟩ := by
  have hchLt : ch.val < chunkCount twoChunks := ch.isLt
  cases twoChunks
  · have hch0 : ch.val = 0 := by change ch.val < 1 at hchLt; omega
    fin_cases r; all_goals simp only [hch0]; rfl'
  · have hch : ch.val = 0 ∨ ch.val = 1 := by change ch.val < 2 at hchLt; omega
    rcases hch with hch0 | hch1 <;> fin_cases r
    all_goals try simp only [hch0]
    all_goals try simp only [hch1]
    all_goals rfl'

/-! #### Cut 8 (`allreduce`): cross-rank allreduce + optional transition to chunk 1 -/

private def cut8CoreCode (P : Nat) (r : Fin 2) (p : Fin P) : List Stmt :=
  lb12Code ++ [.assign .int [] "tile_id" (.constInt ((p.val : Int) + (0 : Nat) * (P : Nat)))] ++ arCode0 ++
  [.assign .int [] "r" (.constInt 0)] ++ arRPre ++ [symmAtReduceStmt r 0] ++ arInnerCode ++
  [.assign .int [] "r" (.constInt 1)] ++ arRPre ++ [symmAtReduceStmt r 1] ++ arInnerCode ++ arStoreCode

private def cut8Code (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) : List Stmt :=
  if twoChunks && ch == 0 then
    cut8CoreCode P r p ++ [.assign .int [] "n_chunk" (.constInt 1)] ++ waitArgsCode
  else
    cut8CoreCode P r p

private def cut8S1 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  let s := (withCoreView P twoChunks r p ch b).setReg "__triton_dist_control_6_0_20_start" .int [] (Tile.scalar (p.val : Int))
  let s := s.setReg "__triton_dist_control_6_0_20_stop" .int [] (Tile.scalar (P : Int))
  s.setReg "__triton_dist_control_6_0_20_step" .nat [] (Tile.scalar P)

private def cut8S2 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  (cut8S1 P twoChunks r p ch b).setReg "tile_id" .int [] (Tile.scalar (p.val : Int))

private noncomputable def cut8S3 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  let s := (cut8S2 P twoChunks r p ch b).setReg "tid_m" .int [] (Tile.scalar (0 : Int))
  let s := s.setReg "tid_n" .int [] (Tile.scalar (p.val : Int))
  let s := s.setReg "offs_m" .int [1] ⟨fun _ => 0⟩
  let s := s.setReg "offs_n" .int [1] ⟨fun _ => (p.val : Int)⟩
  let s := s.setReg "mask_m" .bool [1] ⟨fun _ => Bool.true⟩
  let s := s.setReg "mask_n" .bool [1] ⟨fun _ => Bool.true⟩
  let s := s.setReg "mask" .bool [1, 1] ⟨fun _ => Bool.true⟩
  let s := s.setReg "offset" .int [1, 1] ⟨fun _ => ((ch * P + p.val : Nat) : Int)⟩
  let s := s.setReg "final_vals" .bf16 [1, 1] ⟨fun _ => FloatDType.bf16.ofReal 0⟩
  let s := s.setReg "__triton_dist_control_6_0_20_0_9_start" .int [] (Tile.scalar (0 : Int))
  let s := s.setReg "__triton_dist_control_6_0_20_0_9_stop" .int [] (Tile.scalar (2 : Int))
  s.setReg "__triton_dist_control_6_0_20_0_9_step" .nat [] (Tile.scalar (1 : Nat))

private noncomputable def cut8R0_0 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  (cut8S3 P twoChunks r p ch b).setReg "r" .int [] (Tile.scalar (0 : Int))

private noncomputable def cut8R0_1 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  ((cut8R0_0 P twoChunks r p ch b).setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0)))
    |>.setReg "__triton_dist_site8_arg1" .int [] (Tile.scalar (0 : Int))

private noncomputable def cut8R0_2 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  (cut8R0_1 P twoChunks r p ch b).setReg "__triton_dist_site8_result" .ptr [] (Tile.scalar (symmReduceName r 0, 0))

private noncomputable def cut8R0_3 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  let u0 := b.readMemAs .bf16 (symmReduceName r 0) (ch * P + p.val)
  let s := (cut8R0_2 P twoChunks r p ch b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 0, 0))
  let s := s.setReg "peer_vals" .bf16 [1, 1] ⟨fun _ => u0⟩
  s.setReg "final_vals" .bf16 [1, 1] ⟨fun _ => NumericDType.bf16.add (FloatDType.bf16.ofReal 0) u0⟩

private noncomputable def cut8R1_0 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  (cut8R0_3 P twoChunks r p ch b).setReg "r" .int [] (Tile.scalar (1 : Int))

private noncomputable def cut8R1_1 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  ((cut8R1_0 P twoChunks r p ch b).setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0)))
    |>.setReg "__triton_dist_site8_arg1" .int [] (Tile.scalar (1 : Int))

private noncomputable def cut8R1_2 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  (cut8R1_1 P twoChunks r p ch b).setReg "__triton_dist_site8_result" .ptr [] (Tile.scalar (symmReduceName r 1, 0))

private def allreduceRaw (P : Nat) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : TileCarrier .bf16 :=
  let u0 := b.readMemAs .bf16 (symmReduceName r 0) (ch * P + p.val)
  let u1 := b.readMemAs .bf16 (symmReduceName r 1) (ch * P + p.val)
  NumericDType.bf16.add (NumericDType.bf16.add (FloatDType.bf16.ofReal 0) u0) u1

private def allreduceVal (P : Nat) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : TileCarrier .bf16 :=
  FloatDType.bf16.ofReal (FloatDType.bf16.storeValue (allreduceRaw P r p ch b))

private theorem allreduceVal_of_reals {P : Nat} {r : Fin 2} {p : Fin P} {ch : Nat} {b : BlockState} {u0 u1 : ℝ}
    (h0 : b.mem (symmReduceName r 0) (ch * P + p.val) = .of .bf16 (some u0))
    (h1 : b.mem (symmReduceName r 1) (ch * P + p.val) = .of .bf16 (some u1)) :
    allreduceVal P r p ch b = some (u0 + u1) := by
  unfold allreduceVal allreduceRaw BlockState.readMemAs
  rw [h0, h1]
  simp [MemCell.of, MemCell.readAs, FloatDType.ofReal, FloatDType.storeValue, NumericDType.add]

private noncomputable def cut8R1_3 (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  let u1 := b.readMemAs .bf16 (symmReduceName r 1) (ch * P + p.val)
  let s := (cut8R1_2 P twoChunks r p ch b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 1, 0))
  let s := s.setReg "peer_vals" .bf16 [1, 1] ⟨fun _ => u1⟩
  s.setReg "final_vals" .bf16 [1, 1] ⟨fun _ => allreduceRaw P r p ch b⟩

private noncomputable def cut8CoreEnd (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) : BlockState :=
  (cut8R1_3 P twoChunks r p ch b).writeMemTyped .bf16 "symm_output_buffer" (ch * P + p.val) (allreduceRaw P r p ch b)

private noncomputable def cut8NextEnd (P : Nat) (r : Fin 2) (p : Fin P) (b : BlockState) : BlockState :=
  waitArgsEnd 1 ((cut8CoreEnd P Bool.true r p 0 b).setReg "n_chunk" .int [] (Tile.scalar (1 : Int)))

private theorem cut8_s1_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts lb12Code (withCoreView P twoChunks r p ch b) = some (cut8S1 P twoChunks r p ch b) := by
  have hl : lb12Code = [lb12Code[0]!, lb12Code[1]!, lb12Code[2]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_control_6_0_20_start" (p.val : Int) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, withCoreView, BlockState.setReg]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_control_6_0_20_stop" (P : Int) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, withCoreView, BlockState.setReg, Tile.bop, NumericDType.mul]))]
  rw [stepStmts_cons (step1_scalar _ _ .nat "__triton_dist_control_6_0_20_step" P (by
    refine ⟨rfl, ?_⟩; simp [evalOp, withCoreView, BlockState.setReg]))]
  rw [stepStmts.nil]; rfl

private theorem cut8_s2_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts [.assign .int [] "tile_id" (.constInt ((p.val : Int) + (0 : Nat) * (P : Nat)))]
      (cut8S1 P twoChunks r p ch b) = some (cut8S2 P twoChunks r p ch b) := by
  rw [stepStmts_cons (step1_scalar _ _ .int "tile_id" (p.val : Int) (by
    refine ⟨rfl, ?_⟩; simp [evalOp])), stepStmts.nil]; rfl

private theorem cut8_s3_step (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Nat) (b : BlockState) :
    stepStmts arCode0 (cut8S2 P twoChunks r p ch b) = some (cut8S3 P twoChunks r p ch b) := by
  have hlt : (p.val : Int) < (P : Int) := by have := p.isLt; omega
  have hl : arCode0 =
      [arCode0[0]!, arCode0[1]!, arCode0[2]!, arCode0[3]!, arCode0[4]!, arCode0[5]!,
       arCode0[6]!, arCode0[7]!, arCode0[8]!, arCode0[9]!, arCode0[10]!, arCode0[11]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .int "tid_m" (0 : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, cut8S2, cut8S1, withCoreView, BlockState.setReg, Tile.bop,
      NumericDType.add, NumericDType.sub, IntegralDType.floorDiv, ComparableDType.lt, hP.ne']
    have hge0 : ¬ ((p.val : Int) < 0) := by omega
    simp [hge0, Int.ediv_eq_zero_of_lt (show (0 : Int) ≤ p.val by omega) hlt]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "tid_n" (p.val : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, cut8S2, cut8S1, withCoreView, BlockState.setReg, Tile.bop,
      NumericDType.add, NumericDType.sub, NumericDType.mul, IntegralDType.floorDiv, ComparableDType.lt, hP.ne']
    have hge0 : ¬ ((p.val : Int) < 0) := by omega
    simp [hge0, Int.ediv_eq_zero_of_lt (show (0 : Int) ≤ p.val by omega) hlt]))]
  rw [stepStmts_cons (step1_1 _ _ .int "offs_m" (0 : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, BlockState.setReg, Tile.bop,
      NumericDType.add, NumericDType.mul]))]
  rw [stepStmts_cons (step1_1 _ _ .int "offs_n" (p.val : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, BlockState.setReg, Tile.bop,
      NumericDType.add, NumericDType.mul]))]
  rw [stepStmts_cons (step1_1 _ _ .bool "mask_m" Bool.true (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, cut8S2, cut8S1, withCoreView, withInitView, BlockState.setReg,
      Tile.bop, ComparableDType.lt]))]
  rw [stepStmts_cons (step1_1 _ _ .bool "mask_n" Bool.true (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, cut8S2, cut8S1, withCoreView, BlockState.setReg,
      Tile.bop, ComparableDType.lt, hlt]))]
  rw [stepStmts_cons (step1_11 _ _ .bool "mask" Bool.true (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, BlockState.setReg, Tile.bop, Tile.expandDim]))]
  rw [stepStmts_cons (step1_11 _ _ .int "offset" ((ch * P + p.val : Nat) : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind, Option.bind_some, pure, Option.pure_def, cut8S2, cut8S1, withCoreView, withInitView, BlockState.setReg,
      Tile.bop, Tile.expandDim, NumericDType.add, NumericDType.mul]))]
  rw [stepStmts_cons (step1_11 _ _ .bf16 "final_vals" (FloatDType.bf16.ofReal 0) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, evalOp_full_real11, evalOp_full_bf16_11, evalOp_castFloat_real_bf16_0, bind, Option.bind, Option.bind_some, FloatDType.ofReal, FloatDType.cast, FloatDType.toWithBot, FloatDType.ofWithBot]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_control_6_0_20_0_9_start" (0 : Int) (by refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_control_6_0_20_0_9_stop" (2 : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, cut8S2, cut8S1, withCoreView, withInitView, BlockState.setReg]))]
  rw [stepStmts_cons (step1_scalar _ _ .nat "__triton_dist_control_6_0_20_0_9_step" (1 : Nat) (by refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts.nil]; rfl

private theorem cut8_r0_0_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts [.assign .int [] "r" (.constInt 0)] (cut8S3 P twoChunks r p ch b) = some (cut8R0_0 P twoChunks r p ch b) := by
  rw [stepStmts_cons (step1_scalar _ _ .int "r" (0 : Int) (by refine ⟨rfl, ?_⟩; simp [evalOp])), stepStmts.nil]; rfl

private theorem cut8_r0_1_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts arRPre (cut8R0_0 P twoChunks r p ch b) = some (cut8R0_1 P twoChunks r p ch b) := by
  have hl : arRPre = [arRPre[0]!, arRPre[1]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site8_arg0" ("symm_reduce_buffer", 0) (by refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_site8_arg1" (0 : Int) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, cut8R0_0, BlockState.setReg]))]
  rw [stepStmts.nil]; rfl

private theorem cut8_r0_2_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts [symmAtReduceStmt r 0] (cut8R0_1 P twoChunks r p ch b) = some (cut8R0_2 P twoChunks r p ch b) := by
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site8_result" (symmReduceName r 0, 0) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, Tile.bop])), stepStmts.nil]; rfl

private theorem cut8_r0_3_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts arInnerCode (cut8R0_2 P twoChunks r p ch b) = some (cut8R0_3 P twoChunks r p ch b) := by
  have hl : arInnerCode = [arInnerCode[0]!, arInnerCode[1]!, arInnerCode[2]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "peer_ptr" (symmReduceName r 0, 0) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, cut8R0_2, BlockState.setReg]))]
  rw [stepStmts_cons (step1_11 _ _ .bf16 "peer_vals" (b.readMemAs .bf16 (symmReduceName r 0) (ch * P + p.val)) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, evalOp_broadcast_bf16_11, evalOp_castFloat_bf16_real_11, evalOp_castFloat_real_bf16_11, evalOp_castFloat_real_bf16_0, bind, Option.bind, Option.bind_some, cut8R0_2, cut8R0_1, cut8R0_0, cut8S3, cut8S2, cut8S1, withCoreView, withInitView,
      BlockState.setReg, Tile.bop, Tile.ptrAdd, BlockState.readMemValue, BlockState.readMemAs,
      FloatDType.ofReal, FloatDType.storeValue, toNat_mul_add]))]
  rw [stepStmts_cons (step1_11 _ _ .bf16 "final_vals"
      (NumericDType.bf16.add (FloatDType.bf16.ofReal 0) (b.readMemAs .bf16 (symmReduceName r 0) (ch * P + p.val))) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, bind, Option.bind, Option.bind_some, cut8R0_2, cut8R0_1, cut8R0_0, cut8S3, BlockState.setReg, Tile.bop]))]
  rw [stepStmts.nil]; rfl

private theorem cut8_r1_0_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts [.assign .int [] "r" (.constInt 1)] (cut8R0_3 P twoChunks r p ch b) = some (cut8R1_0 P twoChunks r p ch b) := by
  rw [stepStmts_cons (step1_scalar _ _ .int "r" (1 : Int) (by refine ⟨rfl, ?_⟩; simp [evalOp])), stepStmts.nil]; rfl

private theorem cut8_r1_1_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts arRPre (cut8R1_0 P twoChunks r p ch b) = some (cut8R1_1 P twoChunks r p ch b) := by
  have hl : arRPre = [arRPre[0]!, arRPre[1]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site8_arg0" ("symm_reduce_buffer", 0) (by refine ⟨rfl, ?_⟩; simp [evalOp, bind, Option.bind, Option.bind_some]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "__triton_dist_site8_arg1" (1 : Int) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, cut8R1_0, BlockState.setReg]))]
  rw [stepStmts.nil]; rfl

private theorem cut8_r1_2_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts [symmAtReduceStmt r 1] (cut8R1_1 P twoChunks r p ch b) = some (cut8R1_2 P twoChunks r p ch b) := by
  rw [stepStmts_cons (step1_scalar _ _ .ptr "__triton_dist_site8_result" (symmReduceName r 1, 0) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, Tile.bop])), stepStmts.nil]; rfl

private theorem cut8_r1_3_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts arInnerCode (cut8R1_2 P twoChunks r p ch b) = some (cut8R1_3 P twoChunks r p ch b) := by
  have hl : arInnerCode = [arInnerCode[0]!, arInnerCode[1]!, arInnerCode[2]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_scalar _ _ .ptr "peer_ptr" (symmReduceName r 1, 0) (by
    refine ⟨rfl, ?_⟩; simp [evalOp, cut8R1_2, BlockState.setReg]))]
  rw [stepStmts_cons (step1_11 _ _ .bf16 "peer_vals" (b.readMemAs .bf16 (symmReduceName r 1) (ch * P + p.val)) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, evalOp_broadcast_bf16_11, evalOp_castFloat_bf16_real_11, evalOp_castFloat_real_bf16_11, evalOp_castFloat_real_bf16_0, bind, Option.bind, Option.bind_some, cut8R1_2, cut8R1_1, cut8R1_0, cut8R0_3, cut8R0_2, cut8R0_1, cut8R0_0,
      cut8S3, cut8S2, cut8S1, withCoreView, withInitView,
      BlockState.setReg, Tile.bop, Tile.ptrAdd, BlockState.readMemValue, BlockState.readMemAs,
      FloatDType.ofReal, FloatDType.storeValue, toNat_mul_add]))]
  rw [stepStmts_cons (step1_11 _ _ .bf16 "final_vals" (allreduceRaw P r p ch b) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, bind, Option.bind, Option.bind_some, allreduceRaw, cut8R1_2, cut8R1_1, cut8R1_0, cut8R0_3, BlockState.setReg, Tile.bop]))]
  rw [stepStmts.nil]; rfl

private theorem cut8_store_step (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    stepStmts arStoreCode (cut8R1_3 P twoChunks r p ch b) = some (cut8CoreEnd P twoChunks r p ch b) := by
  have hl : arStoreCode = [arStoreCode[0]!] := by rfl'
  rw [hl]
  rw [stepStmts_cons (step1_store11_region _ _ .bf16 "symm_output_buffer" (ch * P + p.val) (allreduceRaw P r p ch b) (by
    refine ⟨by rfl', ?_, ?_, ?_⟩
    · simp [evalOp, cut8R1_3, BlockState.setReg]
    · simp [evalOp, cut8R1_3, cut8R1_2, cut8R1_1, cut8R1_0, cut8R0_3, cut8R0_2, cut8R0_1, cut8R0_0,
        cut8S3, BlockState.setReg]
    · simp [evalOp, bind, Option.bind, Option.bind_some, cut8R1_3, cut8R1_2, cut8R1_1, cut8R1_0, cut8R0_3, cut8R0_2, cut8R0_1, cut8R0_0,
        cut8S3, BlockState.setReg, toNat_mul_add]))]
  rw [stepStmts.nil]; rfl

private theorem cut8Core_stepStmts (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Nat) (b : BlockState) (hc : CoreView P twoChunks r p ch b) :
    stepStmts (cut8CoreCode P r p) b = some (cut8CoreEnd P twoChunks r p ch b) := by
  conv_lhs => rw [← withCoreView_eq hc, cut8CoreCode]
  have h1 := stepStmts_append (cut8_s1_step P twoChunks r p ch b) (cut8_s2_step P twoChunks r p ch b)
  have h2 := stepStmts_append h1 (cut8_s3_step P hP twoChunks r p ch b)
  have h3 := stepStmts_append h2 (cut8_r0_0_step P twoChunks r p ch b)
  have h4 := stepStmts_append h3 (cut8_r0_1_step P twoChunks r p ch b)
  have h5 := stepStmts_append h4 (cut8_r0_2_step P twoChunks r p ch b)
  have h6 := stepStmts_append h5 (cut8_r0_3_step P twoChunks r p ch b)
  have h7 := stepStmts_append h6 (cut8_r1_0_step P twoChunks r p ch b)
  have h8 := stepStmts_append h7 (cut8_r1_1_step P twoChunks r p ch b)
  have h9 := stepStmts_append h8 (cut8_r1_2_step P twoChunks r p ch b)
  have h10 := stepStmts_append h9 (cut8_r1_3_step P twoChunks r p ch b)
  exact stepStmts_append h10 (cut8_store_step P twoChunks r p ch b)

private theorem cut8_stepStmts_finish (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Fin (chunkCount twoChunks)) (hlast : ¬ (ch.val + 1 < chunkCount twoChunks))
    (b : BlockState) (hc : CoreView P twoChunks r p ch.val b) :
    stepStmts (cut8Code P twoChunks r p ch.val) b = some (cut8CoreEnd P twoChunks r p ch.val b) := by
  have hcond : (twoChunks && ch.val == 0) = Bool.false := by
    cases twoChunks <;> simp [chunkCount] at hlast ⊢ <;> omega
  simp only [cut8Code, hcond, Bool.false_eq_true, ↓reduceIte]
  exact cut8Core_stepStmts P hP twoChunks r p ch.val b hc

private theorem cut8_stepStmts_next (P : Nat) (hP : 0 < P) (r : Fin 2) (p : Fin P)
    (b : BlockState) (hc : CoreView P Bool.true r p 0 b) :
    stepStmts (cut8Code P Bool.true r p 0) b = some (cut8NextEnd P r p b) := by
  simp only [cut8Code, beq_self_eq_true, Bool.and_self, ↓reduceIte]
  have h1 := cut8Core_stepStmts P hP Bool.true r p 0 b hc
  have h2 : stepStmts [.assign .int [] "n_chunk" (.constInt 1)] (cut8CoreEnd P Bool.true r p 0 b) =
      some ((cut8CoreEnd P Bool.true r p 0 b).setReg "n_chunk" .int [] (Tile.scalar (1 : Int))) := by
    rw [stepStmts_cons (step1_scalar _ _ .int "n_chunk" (1 : Int) (by refine ⟨rfl, ?_⟩; simp [evalOp])), stepStmts.nil]
  have h3 := waitArgsCode_step (ch := 1)
    (s := (cut8CoreEnd P Bool.true r p 0 b).setReg "n_chunk" .int [] (Tile.scalar (1 : Int)))
    (by simp [BlockState.setReg])
  exact stepStmts_append (stepStmts_append h1 h2) h3

private theorem tile_count_eq_one {P : Nat} (hP : 0 < P) (p : Fin P) :
    (if P = 0 then 0 else ((↑P - (p.val : Int)).toNat + P - 1) / P) = 1 := by
  have hPne : P ≠ 0 := Nat.ne_of_gt hP
  simp only [hPne, ↓reduceIte]
  have hp : p.val < P := p.isLt
  have hsub : (↑P - (p.val : Int)).toNat = P - p.val := by omega
  rw [hsub]
  have h1 : P - p.val + P - 1 = P + (P - p.val - 1) := by omega
  rw [h1, Nat.add_div_left _ hP, Nat.div_eq_of_lt (by omega)]

private theorem cut8_prepare_finish_aux (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Fin (chunkCount twoChunks)) (hlast : ¬ (ch.val + 1 < chunkCount twoChunks))
    (sIn s12 sTid sAr0 sR0a sR0b sR0c sR0d sR1a sR1b sR1c sR1d sEnd : BlockState)
    (h12 : stepStmts lb12Code sIn = some
      (((s12.setReg "__triton_dist_control_6_0_20_start" .int [] (Tile.scalar (p.val : Int)))
          |>.setReg "__triton_dist_control_6_0_20_stop" .int [] (Tile.scalar (P : Int)))
          |>.setReg "__triton_dist_control_6_0_20_step" .nat [] (Tile.scalar P)))
    (htid : stepStmts [.assign .int [] "tile_id" (.constInt ((p.val : Int) + (0 : Nat) * (P : Nat)))]
      (((s12.setReg "__triton_dist_control_6_0_20_start" .int [] (Tile.scalar (p.val : Int)))
          |>.setReg "__triton_dist_control_6_0_20_stop" .int [] (Tile.scalar (P : Int)))
          |>.setReg "__triton_dist_control_6_0_20_step" .nat [] (Tile.scalar P)) = some sTid)
    (har0 : stepStmts arCode0 sTid = some
      (((sAr0.setReg "__triton_dist_control_6_0_20_0_9_start" .int [] (Tile.scalar (0 : Int)))
          |>.setReg "__triton_dist_control_6_0_20_0_9_stop" .int [] (Tile.scalar (2 : Int)))
          |>.setReg "__triton_dist_control_6_0_20_0_9_step" .nat [] (Tile.scalar (1 : Nat))))
    (hr0a : stepStmts [.assign .int [] "r" (.constInt 0)]
      (((sAr0.setReg "__triton_dist_control_6_0_20_0_9_start" .int [] (Tile.scalar (0 : Int)))
          |>.setReg "__triton_dist_control_6_0_20_0_9_stop" .int [] (Tile.scalar (2 : Int)))
          |>.setReg "__triton_dist_control_6_0_20_0_9_step" .nat [] (Tile.scalar (1 : Nat))) = some sR0a)
    (hr0b : stepStmts arRPre sR0a = some
      ((sR0b.setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0)))
          |>.setReg "__triton_dist_site8_arg1" .int [] (Tile.scalar (0 : Int))))
    (hr0c : stepStmts [symmAtReduceStmt r 0]
      ((sR0b.setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0)))
          |>.setReg "__triton_dist_site8_arg1" .int [] (Tile.scalar (0 : Int))) = some sR0c)
    (hr0d : stepStmts arInnerCode sR0c = some sR0d)
    (hr1a : stepStmts [.assign .int [] "r" (.constInt 1)] sR0d = some sR1a)
    (hr1b : stepStmts arRPre sR1a = some
      ((sR1b.setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0)))
          |>.setReg "__triton_dist_site8_arg1" .int [] (Tile.scalar (1 : Int))))
    (hr1c : stepStmts [symmAtReduceStmt r 1]
      ((sR1b.setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0)))
          |>.setReg "__triton_dist_site8_arg1" .int [] (Tile.scalar (1 : Int))) = some sR1c)
    (hr1d : stepStmts arInnerCode sR1c = some sR1d)
    (hst : stepStmts arStoreCode sR1d = some sEnd) :
    (kAllreduce twoChunks ch.val).prepare (scaledArgs P r p) sIn =
      some ⟨⟨sEnd, cut8Code P twoChunks r p ch.val⟩, none⟩ := by
  obtain ⟨Pm1, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hP)
  have hcnt : ((↑Pm1.succ - (p.val : Int)).toNat + Pm1.succ - 1) / Pm1.succ = 1 := by
    have hp : p.val < Pm1.succ := p.isLt
    have hsub : (↑Pm1.succ - (p.val : Int)).toNat = Pm1.succ - p.val := by omega
    rw [hsub]
    have h1 : Pm1.succ - p.val + Pm1.succ - 1 = Pm1.succ + (Pm1.succ - p.val - 1) := by omega
    rw [h1, Nat.add_div_left _ hP, Nat.div_eq_of_lt (by omega)]
  have hchLt : ch.val < chunkCount twoChunks := ch.isLt
  cases twoChunks
  · have hch0 : ch.val = 0 := by change ch.val < 1 at hchLt; omega
    fin_cases r
    all_goals
      simp only [hch0]
      conv_lhs => step_code h12
      conv_lhs =>
        whnf; arg @4; whnf; arg @4; whnf; arg @3; whnf
        arg 2; arg 1; simp only [castTile, Tile.scalar, Nat.succ_ne_zero, ↓reduceIte, hcnt]
      conv_lhs => step_code htid
      conv_lhs => step_code har0
      conv_lhs => step_code hr0a
      conv_lhs => step_code hr0b
      conv_lhs => step_code hr0c
      conv_lhs => step_code hr0d
      conv_lhs => step_code hr1a
      conv_lhs => step_code hr1b
      conv_lhs => step_code hr1c
      conv_lhs => step_code hr1d
      conv_lhs => step_code hst
      rfl'
  · have hch1 : ch.val = 1 := by change ch.val < 2 at hchLt; change ¬ (ch.val + 1 < 2) at hlast; omega
    fin_cases r
    all_goals
      simp only [hch1]
      conv_lhs => step_code h12
      conv_lhs =>
        whnf; arg @4; whnf; arg @4; whnf; arg @3; whnf
        arg 2; arg 1; simp only [castTile, Tile.scalar, Nat.succ_ne_zero, ↓reduceIte, hcnt]
      conv_lhs => step_code htid
      conv_lhs => step_code har0
      conv_lhs => step_code hr0a
      conv_lhs => step_code hr0b
      conv_lhs => step_code hr0c
      conv_lhs => step_code hr0d
      conv_lhs => step_code hr1a
      conv_lhs => step_code hr1b
      conv_lhs => step_code hr1c
      conv_lhs => step_code hr1d
      conv_lhs => step_code hst
      rfl'

private theorem cut8_prepare_next_aux (P : Nat) (hP : 0 < P) (r : Fin 2) (p : Fin P)
    (sIn s12 sTid sAr0 sR0a sR0b sR0c sR0d sR1a sR1b sR1c sR1d sEnd sCh1 : BlockState)
    (h12 : stepStmts lb12Code sIn = some
      (((s12.setReg "__triton_dist_control_6_0_20_start" .int [] (Tile.scalar (p.val : Int)))
          |>.setReg "__triton_dist_control_6_0_20_stop" .int [] (Tile.scalar (P : Int)))
          |>.setReg "__triton_dist_control_6_0_20_step" .nat [] (Tile.scalar P)))
    (htid : stepStmts [.assign .int [] "tile_id" (.constInt ((p.val : Int) + (0 : Nat) * (P : Nat)))]
      (((s12.setReg "__triton_dist_control_6_0_20_start" .int [] (Tile.scalar (p.val : Int)))
          |>.setReg "__triton_dist_control_6_0_20_stop" .int [] (Tile.scalar (P : Int)))
          |>.setReg "__triton_dist_control_6_0_20_step" .nat [] (Tile.scalar P)) = some sTid)
    (har0 : stepStmts arCode0 sTid = some
      (((sAr0.setReg "__triton_dist_control_6_0_20_0_9_start" .int [] (Tile.scalar (0 : Int)))
          |>.setReg "__triton_dist_control_6_0_20_0_9_stop" .int [] (Tile.scalar (2 : Int)))
          |>.setReg "__triton_dist_control_6_0_20_0_9_step" .nat [] (Tile.scalar (1 : Nat))))
    (hr0a : stepStmts [.assign .int [] "r" (.constInt 0)]
      (((sAr0.setReg "__triton_dist_control_6_0_20_0_9_start" .int [] (Tile.scalar (0 : Int)))
          |>.setReg "__triton_dist_control_6_0_20_0_9_stop" .int [] (Tile.scalar (2 : Int)))
          |>.setReg "__triton_dist_control_6_0_20_0_9_step" .nat [] (Tile.scalar (1 : Nat))) = some sR0a)
    (hr0b : stepStmts arRPre sR0a = some
      ((sR0b.setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0)))
          |>.setReg "__triton_dist_site8_arg1" .int [] (Tile.scalar (0 : Int))))
    (hr0c : stepStmts [symmAtReduceStmt r 0]
      ((sR0b.setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0)))
          |>.setReg "__triton_dist_site8_arg1" .int [] (Tile.scalar (0 : Int))) = some sR0c)
    (hr0d : stepStmts arInnerCode sR0c = some sR0d)
    (hr1a : stepStmts [.assign .int [] "r" (.constInt 1)] sR0d = some sR1a)
    (hr1b : stepStmts arRPre sR1a = some
      ((sR1b.setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0)))
          |>.setReg "__triton_dist_site8_arg1" .int [] (Tile.scalar (1 : Int))))
    (hr1c : stepStmts [symmAtReduceStmt r 1]
      ((sR1b.setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar ("symm_reduce_buffer", 0)))
          |>.setReg "__triton_dist_site8_arg1" .int [] (Tile.scalar (1 : Int))) = some sR1c)
    (hr1d : stepStmts arInnerCode sR1c = some sR1d)
    (hst : stepStmts arStoreCode sR1d = some sEnd)
    (hch1 : stepStmts [.assign .int [] "n_chunk" (.constInt 1)] sEnd = some sCh1)
    (hwait : stepStmts waitArgsCode sCh1 = some (waitArgsEnd 1 sCh1)) :
    (kAllreduce Bool.true 0).prepare (scaledArgs P r p) sIn =
      some ⟨⟨waitArgsEnd 1 sCh1, cut8Code P Bool.true r p 0⟩,
            some (gWaitGemmS r 1, kLocalReduce Bool.true 1)⟩ := by
  obtain ⟨Pm1, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hP)
  have hcnt : ((↑Pm1.succ - (p.val : Int)).toNat + Pm1.succ - 1) / Pm1.succ = 1 := by
    have hp : p.val < Pm1.succ := p.isLt
    have hsub : (↑Pm1.succ - (p.val : Int)).toNat = Pm1.succ - p.val := by omega
    rw [hsub]
    have h1 : Pm1.succ - p.val + Pm1.succ - 1 = Pm1.succ + (Pm1.succ - p.val - 1) := by omega
    rw [h1, Nat.add_div_left _ hP, Nat.div_eq_of_lt (by omega)]
  fin_cases r
  all_goals
    conv_lhs => step_code h12
    conv_lhs =>
      whnf; arg @4; whnf; arg @4; whnf; arg @3; whnf
      arg 2; arg 1; simp only [castTile, Tile.scalar, Nat.succ_ne_zero, ↓reduceIte, hcnt]
    conv_lhs => step_code htid
    conv_lhs => step_code har0
    conv_lhs => step_code hr0a
    conv_lhs => step_code hr0b
    conv_lhs => step_code hr0c
    conv_lhs => step_code hr0d
    conv_lhs => step_code hr1a
    conv_lhs => step_code hr1b
    conv_lhs => step_code hr1c
    conv_lhs => step_code hr1d
    conv_lhs => step_code hst
    conv_lhs => step_code hch1
    conv_lhs => step_code hwait
    rfl'

private theorem cut8_prepare_finish (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Fin (chunkCount twoChunks)) (hlast : ¬ (ch.val + 1 < chunkCount twoChunks))
    (b : BlockState) (hc : CoreView P twoChunks r p ch.val b) :
    (kAllreduce twoChunks ch.val).prepare (scaledArgs P r p) b =
      some ⟨⟨cut8CoreEnd P twoChunks r p ch.val b, cut8Code P twoChunks r p ch.val⟩, none⟩ := by
  conv_lhs => rw [← withCoreView_eq hc]
  exact cut8_prepare_finish_aux P hP twoChunks r p ch hlast _ _ _ _ _ _ _ _ _ _ _ _ _
    (cut8_s1_step P twoChunks r p ch.val b) (cut8_s2_step P twoChunks r p ch.val b)
    (cut8_s3_step P hP twoChunks r p ch.val b) (cut8_r0_0_step P twoChunks r p ch.val b)
    (cut8_r0_1_step P twoChunks r p ch.val b) (cut8_r0_2_step P twoChunks r p ch.val b)
    (cut8_r0_3_step P twoChunks r p ch.val b) (cut8_r1_0_step P twoChunks r p ch.val b)
    (cut8_r1_1_step P twoChunks r p ch.val b) (cut8_r1_2_step P twoChunks r p ch.val b)
    (cut8_r1_3_step P twoChunks r p ch.val b) (cut8_store_step P twoChunks r p ch.val b)

private theorem cut8_prepare_next (P : Nat) (hP : 0 < P) (r : Fin 2) (p : Fin P)
    (b : BlockState) (hc : CoreView P Bool.true r p 0 b) :
    (kAllreduce Bool.true 0).prepare (scaledArgs P r p) b =
      some ⟨⟨cut8NextEnd P r p b, cut8Code P Bool.true r p 0⟩,
            some (gWaitGemmS r 1, kLocalReduce Bool.true 1)⟩ := by
  conv_lhs => rw [← withCoreView_eq hc]
  have hch1 : stepStmts [.assign .int [] "n_chunk" (.constInt 1)] (cut8CoreEnd P Bool.true r p 0 b) =
      some ((cut8CoreEnd P Bool.true r p 0 b).setReg "n_chunk" .int [] (Tile.scalar (1 : Int))) := by
    rw [stepStmts_cons (step1_scalar _ _ .int "n_chunk" (1 : Int) (by refine ⟨rfl, ?_⟩; simp [evalOp])), stepStmts.nil]
  have hwait := waitArgsCode_step (ch := 1)
    (s := (cut8CoreEnd P Bool.true r p 0 b).setReg "n_chunk" .int [] (Tile.scalar (1 : Int)))
    (by simp [BlockState.setReg])
  exact cut8_prepare_next_aux P hP r p _ _ _ _ _ _ _ _ _ _ _ _ _ _
    (cut8_s1_step P Bool.true r p 0 b) (cut8_s2_step P Bool.true r p 0 b)
    (cut8_s3_step P hP Bool.true r p 0 b) (cut8_r0_0_step P Bool.true r p 0 b)
    (cut8_r0_1_step P Bool.true r p 0 b) (cut8_r0_2_step P Bool.true r p 0 b)
    (cut8_r0_3_step P Bool.true r p 0 b) (cut8_r1_0_step P Bool.true r p 0 b)
    (cut8_r1_1_step P Bool.true r p 0 b) (cut8_r1_2_step P Bool.true r p 0 b)
    (cut8_r1_3_step P Bool.true r p 0 b) (cut8_store_step P Bool.true r p 0 b)
    hch1 hwait

set_option maxHeartbeats 800000 in
private theorem cut8Core_foot (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Nat) (b : BlockState) (hc : CoreView P twoChunks r p ch b) :
    stmtsFoot (cut8CoreCode P r p) b =
      (({(symmReduceName r 0, ch * P + p.val), (symmReduceName r 1, ch * P + p.val)} : Set BlockCell),
       ({(("symm_output_buffer" : RegionName), ch * P + p.val)} : Set BlockCell)) := by
  conv_lhs => rw [← withCoreView_eq hc, cut8CoreCode]
  have h1 := stepStmts_append (cut8_s1_step P twoChunks r p ch b) (cut8_s2_step P twoChunks r p ch b)
  have h2 := stepStmts_append h1 (cut8_s3_step P hP twoChunks r p ch b)
  have h3 := stepStmts_append h2 (cut8_r0_0_step P twoChunks r p ch b)
  have h4 := stepStmts_append h3 (cut8_r0_1_step P twoChunks r p ch b)
  have h5 := stepStmts_append h4 (cut8_r0_2_step P twoChunks r p ch b)
  have h6 := stepStmts_append h5 (cut8_r0_3_step P twoChunks r p ch b)
  have h7 := stepStmts_append h6 (cut8_r1_0_step P twoChunks r p ch b)
  have h8 := stepStmts_append h7 (cut8_r1_1_step P twoChunks r p ch b)
  have h9 := stepStmts_append h8 (cut8_r1_2_step P twoChunks r p ch b)
  have h10 := stepStmts_append h9 (cut8_r1_3_step P twoChunks r p ch b)
  have hp1 : lb12Code.all pureStmt = Bool.true := by rfl'
  have hp2 : ([.assign .int [] "tile_id" (.constInt ((p.val : Int) + (0 : Nat) * (P : Nat)))] : List Stmt).all pureStmt = Bool.true := rfl
  have hp3 : arCode0.all pureStmt = Bool.true := by rfl'
  have hp4 : ([.assign .int [] "r" (.constInt 0)] : List Stmt).all pureStmt = Bool.true := rfl
  have hp5 : arRPre.all pureStmt = Bool.true := by rfl'
  have hp6 : [symmAtReduceStmt r 0].all pureStmt = Bool.true := by fin_cases r <;> rfl'
  have hp7 : ([.assign .int [] "r" (.constInt 1)] : List Stmt).all pureStmt = Bool.true := rfl
  have hp8 : [symmAtReduceStmt r 1].all pureStmt = Bool.true := by fin_cases r <;> rfl'
  rw [stmtsFoot_append h10, stmtsFoot_append h9, stmtsFoot_append h8, stmtsFoot_append h7,
      stmtsFoot_append h6, stmtsFoot_append h5, stmtsFoot_append h4, stmtsFoot_append h3,
      stmtsFoot_append h2, stmtsFoot_append h1, stmtsFoot_append (cut8_s1_step P twoChunks r p ch b),
      stmtsFoot_of_pure _ hp1, stmtsFoot_of_pure _ hp2, stmtsFoot_of_pure _ hp3,
      stmtsFoot_of_pure _ hp4, stmtsFoot_of_pure _ hp5, stmtsFoot_of_pure _ hp5, stmtsFoot_of_pure _ hp6,
      stmtsFoot_of_pure _ hp7, stmtsFoot_of_pure _ hp8]
  have hinner0 : stmtsFoot arInnerCode (cut8R0_2 P twoChunks r p ch b) =
      ({(symmReduceName r 0, ch * P + p.val)}, ∅) := by
    have hl : arInnerCode = [arInnerCode[0]!, arInnerCode[1]!, arInnerCode[2]!] := by rfl'
    rw [hl]
    have ha0 : stepStmt (arInnerCode[0]!) (cut8R0_2 P twoChunks r p ch b) =
        some ((cut8R0_2 P twoChunks r p ch b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 0, 0))) :=
      step1_scalar _ _ .ptr "peer_ptr" (symmReduceName r 0, 0) (by refine ⟨rfl, ?_⟩; simp [evalOp, cut8R0_2, BlockState.setReg])
    have ha1 : stepStmt (arInnerCode[1]!) ((cut8R0_2 P twoChunks r p ch b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 0, 0))) =
        some (((cut8R0_2 P twoChunks r p ch b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 0, 0))).setReg "peer_vals" .bf16 [1, 1] ⟨fun _ => b.readMemAs .bf16 (symmReduceName r 0) (ch * P + p.val)⟩) :=
      step1_11 _ _ .bf16 "peer_vals" _ (by
        refine ⟨rfl, ?_⟩
        simp [evalOp, evalOp_broadcast_bf16_11, evalOp_castFloat_bf16_real_11, evalOp_castFloat_real_bf16_11, evalOp_castFloat_real_bf16_0, bind, Option.bind, Option.bind_some, cut8R0_2, cut8R0_1, cut8R0_0, cut8S3, cut8S2, cut8S1, withCoreView, withInitView,
          BlockState.setReg, Tile.bop, Tile.ptrAdd, BlockState.readMemValue, BlockState.readMemAs,
          FloatDType.ofReal, FloatDType.storeValue, toNat_mul_add])
    have ha2 : stepStmt (arInnerCode[2]!) (((cut8R0_2 P twoChunks r p ch b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 0, 0))).setReg "peer_vals" .bf16 [1, 1] ⟨fun _ => b.readMemAs .bf16 (symmReduceName r 0) (ch * P + p.val)⟩) =
        some (cut8R0_3 P twoChunks r p ch b) :=
      step1_11 _ _ .bf16 "final_vals" _ (by
        refine ⟨rfl, ?_⟩
        simp [evalOp, bind, Option.bind, Option.bind_some, cut8R0_2, cut8R0_1, cut8R0_0, cut8S3, BlockState.setReg, Tile.bop])
    have hload : stmtFoot (arInnerCode[1]!) ((cut8R0_2 P twoChunks r p ch b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 0, 0))) =
        ({(symmReduceName r 0, ch * P + p.val)}, ∅) := by
      let sLoad0 := (cut8R0_2 P twoChunks r p ch b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 0, 0))
      have hform : ∃ ptr m oth pad, arInnerCode[1]! = .assign .bf16 [1, 1] "peer_vals" (.load .bf16 (.ptr ptr) (.maskOther m oth) pad) ∧
          pureOp ptr = Bool.true ∧ pureOp m = Bool.true ∧ pureOp oth = Bool.true ∧
          (evalOp ptr sLoad0).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (symmReduceName r 0, ch * P + p.val) ∧
          (evalOp m sLoad0).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true := by
        refine ⟨_, _, _, _, by rfl', by rfl', by rfl', by rfl', ?_, ?_⟩
        · simp [sLoad0, evalOp, bind, Option.bind, Option.bind_some, cut8R0_2, cut8R0_1, cut8R0_0, cut8S3, BlockState.setReg, Tile.bop, Tile.ptrAdd, toNat_mul_add]
        · simp [sLoad0, evalOp, cut8R0_2, cut8R0_1, cut8R0_0, cut8S3, BlockState.setReg]
      rcases hform with ⟨ptr, m, oth, pad, hEq, hpP, hmP, hoP, hpE, hmE⟩
      exact foot1_load11_maskOther hEq hpP hmP hoP hpE hmE
    rw [stmtsFoot_cons ha0, foot1_pure _ _ (by rfl'), stmtsFoot_cons ha1, hload,
        stmtsFoot_cons ha2, foot1_pure _ _ (by rfl'), stmtsFoot]
    simp [Foot.seq]
  have hinner1 : stmtsFoot arInnerCode (cut8R1_2 P twoChunks r p ch b) =
      ({(symmReduceName r 1, ch * P + p.val)}, ∅) := by
    have hl : arInnerCode = [arInnerCode[0]!, arInnerCode[1]!, arInnerCode[2]!] := by rfl'
    rw [hl]
    have ha0 : stepStmt (arInnerCode[0]!) (cut8R1_2 P twoChunks r p ch b) =
        some ((cut8R1_2 P twoChunks r p ch b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 1, 0))) :=
      step1_scalar _ _ .ptr "peer_ptr" (symmReduceName r 1, 0) (by refine ⟨rfl, ?_⟩; simp [evalOp, cut8R1_2, BlockState.setReg])
    have ha1 : stepStmt (arInnerCode[1]!) ((cut8R1_2 P twoChunks r p ch b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 1, 0))) =
        some (((cut8R1_2 P twoChunks r p ch b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 1, 0))).setReg "peer_vals" .bf16 [1, 1] ⟨fun _ => b.readMemAs .bf16 (symmReduceName r 1) (ch * P + p.val)⟩) :=
      step1_11 _ _ .bf16 "peer_vals" _ (by
        refine ⟨rfl, ?_⟩
        simp [evalOp, evalOp_broadcast_bf16_11, evalOp_castFloat_bf16_real_11, evalOp_castFloat_real_bf16_11, evalOp_castFloat_real_bf16_0, bind, Option.bind, Option.bind_some, cut8R1_2, cut8R1_1, cut8R1_0, cut8R0_3, cut8R0_2, cut8R0_1, cut8R0_0,
          cut8S3, cut8S2, cut8S1, withCoreView, withInitView,
          BlockState.setReg, Tile.bop, Tile.ptrAdd, BlockState.readMemValue, BlockState.readMemAs,
          FloatDType.ofReal, FloatDType.storeValue, toNat_mul_add])
    have ha2 : stepStmt (arInnerCode[2]!) (((cut8R1_2 P twoChunks r p ch b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 1, 0))).setReg "peer_vals" .bf16 [1, 1] ⟨fun _ => b.readMemAs .bf16 (symmReduceName r 1) (ch * P + p.val)⟩) =
        some (cut8R1_3 P twoChunks r p ch b) :=
      step1_11 _ _ .bf16 "final_vals" _ (by
        refine ⟨rfl, ?_⟩
        simp [evalOp, bind, Option.bind, Option.bind_some, allreduceRaw, cut8R1_2, cut8R1_1, cut8R1_0, cut8R0_3, BlockState.setReg, Tile.bop])
    have hload : stmtFoot (arInnerCode[1]!) ((cut8R1_2 P twoChunks r p ch b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 1, 0))) =
        ({(symmReduceName r 1, ch * P + p.val)}, ∅) := by
      let sLoad1 := (cut8R1_2 P twoChunks r p ch b).setReg "peer_ptr" .ptr [] (Tile.scalar (symmReduceName r 1, 0))
      have hform : ∃ ptr m oth pad, arInnerCode[1]! = .assign .bf16 [1, 1] "peer_vals" (.load .bf16 (.ptr ptr) (.maskOther m oth) pad) ∧
          pureOp ptr = Bool.true ∧ pureOp m = Bool.true ∧ pureOp oth = Bool.true ∧
          (evalOp ptr sLoad1).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (symmReduceName r 1, ch * P + p.val) ∧
          (evalOp m sLoad1).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true := by
        refine ⟨_, _, _, _, by rfl', by rfl', by rfl', by rfl', ?_, ?_⟩
        · simp [sLoad1, evalOp, bind, Option.bind, Option.bind_some, cut8R1_2, cut8R1_1, cut8R1_0, cut8R0_3, cut8R0_2, cut8R0_1, cut8R0_0,
            cut8S3, BlockState.setReg, Tile.bop, Tile.ptrAdd, toNat_mul_add]
        · simp [sLoad1, evalOp, cut8R1_2, cut8R1_1, cut8R1_0, cut8R0_3, cut8R0_2, cut8R0_1, cut8R0_0,
            cut8S3, BlockState.setReg]
      rcases hform with ⟨ptr, m, oth, pad, hEq, hpP, hmP, hoP, hpE, hmE⟩
      exact foot1_load11_maskOther hEq hpP hmP hoP hpE hmE
    rw [stmtsFoot_cons ha0, foot1_pure _ _ (by rfl'), stmtsFoot_cons ha1, hload,
        stmtsFoot_cons ha2, foot1_pure _ _ (by rfl'), stmtsFoot]
    simp [Foot.seq]
  have hstore : stmtsFoot arStoreCode (cut8R1_3 P twoChunks r p ch b) =
      (∅, ({(("symm_output_buffer" : RegionName), ch * P + p.val)} : Set BlockCell)) := by
    have hl : arStoreCode = [arStoreCode[0]!] := by rfl'
    rw [hl]
    have hst : stepStmt (arStoreCode[0]!) (cut8R1_3 P twoChunks r p ch b) = some (cut8CoreEnd P twoChunks r p ch b) :=
      step1_store11_region _ _ .bf16 "symm_output_buffer" (ch * P + p.val) (allreduceRaw P r p ch b) (by
        refine ⟨by rfl', ?_, ?_, ?_⟩
        · simp [evalOp, cut8R1_3, BlockState.setReg]
        · simp [evalOp, cut8R1_3, cut8R1_2, cut8R1_1, cut8R1_0, cut8R0_3, cut8R0_2, cut8R0_1, cut8R0_0,
            cut8S3, BlockState.setReg]
        · simp [evalOp, bind, Option.bind, Option.bind_some, cut8R1_3, cut8R1_2, cut8R1_1, cut8R1_0, cut8R0_3, cut8R0_2, cut8R0_1, cut8R0_0,
            cut8S3, BlockState.setReg, toNat_mul_add])
    have hsf : stmtFoot (arStoreCode[0]!) (cut8R1_3 P twoChunks r p ch b) =
        (∅, ({(("symm_output_buffer" : RegionName), ch * P + p.val)} : Set BlockCell)) :=
      foot1_store11_region _ _ "symm_output_buffer" (ch * P + p.val) (by
        refine ⟨by rfl', by rfl', by rfl', by rfl', ?_, ?_⟩
        · simp [evalOp, bind, Option.bind, Option.bind_some, cut8R1_3, cut8R1_2, cut8R1_1, cut8R1_0, cut8R0_3, cut8R0_2, cut8R0_1, cut8R0_0,
            cut8S3, BlockState.setReg, toNat_mul_add]
        · simp [evalOp, cut8R1_3, cut8R1_2, cut8R1_1, cut8R1_0, cut8R0_3, cut8R0_2, cut8R0_1, cut8R0_0,
            cut8S3, BlockState.setReg])
    rw [stmtsFoot_cons hst, hsf, stmtsFoot]; simp [Foot.seq]
  rw [hinner0, hinner1, hstore]
  simp [Foot.seq, Set.pair_comm]

private theorem cut8_foot (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (ch : Fin (chunkCount twoChunks)) (b : BlockState) (hc : CoreView P twoChunks r p ch.val b) :
    stmtsFoot (cut8Code P twoChunks r p ch.val) b =
      (({(symmReduceName r 0, ch.val * P + p.val), (symmReduceName r 1, ch.val * P + p.val)} : Set BlockCell),
       ({(("symm_output_buffer" : RegionName), ch.val * P + p.val)} : Set BlockCell)) := by
  unfold cut8Code
  split
  · rename_i hcond
    have htail : ([Stmt.assign .int [] "n_chunk" (.constInt 1)] ++ waitArgsCode).all pureStmt = Bool.true := by rfl'
    rw [List.append_assoc, stmtsFoot_append (cut8Core_stepStmts P hP twoChunks r p ch.val b hc),
        stmtsFoot_of_pure _ htail, cut8Core_foot P hP twoChunks r p ch.val b hc]
    simp [Foot.seq]
  · exact cut8Core_foot P hP twoChunks r p ch.val b hc

private theorem cut8CoreEnd_mem (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) (b : BlockState) :
    (cut8CoreEnd P twoChunks r p ch b).mem "symm_output_buffer" (ch * P + p.val) =
      .of .bf16 (allreduceVal P r p ch b) := by
  simp [cut8CoreEnd, allreduceVal, BlockState.writeMemTyped, BlockState.writeMemAs]

private theorem cut8NextEnd_mem (P : Nat) (r : Fin 2) (p : Fin P) (b : BlockState) :
    (cut8NextEnd P r p b).mem "symm_output_buffer" p.val =
      .of .bf16 (allreduceVal P r p 0 b) := by
  simpa [cut8NextEnd, waitArgsEnd, BlockState.setReg] using cut8CoreEnd_mem P Bool.true r p 0 b

private theorem cut8NextEnd_coreView (P : Nat) (r : Fin 2) (p : Fin P) (b : BlockState) :
    CoreView P Bool.true r p 1 (cut8NextEnd P r p b) := by
  have h1 : ∀ dt sh nm, coreNames.contains nm = Bool.true →
      (cut8CoreEnd P Bool.true r p 0 b).regs dt sh nm = (withCoreView P Bool.true r p 0 b).regs dt sh nm := by
    intro dt sh nm hnm
    unfold cut8CoreEnd cut8R1_3 cut8R1_2 cut8R1_1 cut8R1_0 cut8R0_3 cut8R0_2 cut8R0_1 cut8R0_0 cut8S3 cut8S2 cut8S1
    simp only [BlockState.writeMemTyped, BlockState.writeMemAs]
    generalize withCoreView P Bool.true r p 0 b = base
    repeat (rw [setReg_regs_of_core _ hnm (by decide)])
  have h2 : ∀ dt sh nm, coreNames.contains nm = Bool.true → nm ≠ "n_chunk" →
      (cut8NextEnd P r p b).regs dt sh nm = (withCoreView P Bool.true r p 0 b).regs dt sh nm := by
    intro dt sh nm hnm hne
    unfold cut8NextEnd waitArgsEnd
    dsimp only
    rw [setReg_regs_of_core _ hnm (by decide), setReg_regs_of_core _ hnm (by decide),
        setReg_regs_of_core _ hnm (by decide), setReg_ne _ _ hne, h1 dt sh nm hnm]
  have hnc : HasReg (cut8NextEnd P r p b) "n_chunk" .int [] (Tile.scalar (1 : Int)) := by
    unfold cut8NextEnd waitArgsEnd
    dsimp only
    repeat (first | exact hasReg_setReg_same .. | apply hasReg_setReg_ne _ (by decide))
  have hpids : (cut8NextEnd P r p b).pids = (withCoreView P Bool.true r p 0 b).pids := by
    simp [cut8NextEnd, waitArgsEnd, cut8CoreEnd, cut8R1_3, cut8R1_2, cut8R1_1, cut8R1_0,
      cut8R0_3, cut8R0_2, cut8R0_1, cut8R0_0, cut8S3, cut8S2, cut8S1,
      BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.setReg]
  have hnpids : (cut8NextEnd P r p b).numPids = (withCoreView P Bool.true r p 0 b).numPids := by
    simp [cut8NextEnd, waitArgsEnd, cut8CoreEnd, cut8R1_3, cut8R1_2, cut8R1_1, cut8R1_0,
      cut8R0_3, cut8R0_2, cut8R0_1, cut8R0_0, cut8S3, cut8S2, cut8S1,
      BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.setReg]
  rcases coreView_withCoreView P Bool.true r p 0 b with
    ⟨⟨hp0, hn0, r1, r2, r3, r4, r5, r6, r7⟩, r8, r9, r10, r11, r12, _⟩
  refine ⟨⟨hpids.trans hp0, hnpids.trans hn0,
    hasReg_of_regs_eq (fun dt' sh' => h2 dt' sh' _ (by decide) (by decide)) r1,
    hasReg_of_regs_eq (fun dt' sh' => h2 dt' sh' _ (by decide) (by decide)) r2,
    hasReg_of_regs_eq (fun dt' sh' => h2 dt' sh' _ (by decide) (by decide)) r3,
    hasReg_of_regs_eq (fun dt' sh' => h2 dt' sh' _ (by decide) (by decide)) r4,
    hasReg_of_regs_eq (fun dt' sh' => h2 dt' sh' _ (by decide) (by decide)) r5,
    hasReg_of_regs_eq (fun dt' sh' => h2 dt' sh' _ (by decide) (by decide)) r6,
    hasReg_of_regs_eq (fun dt' sh' => h2 dt' sh' _ (by decide) (by decide)) r7⟩,
    hasReg_of_regs_eq (fun dt' sh' => h2 dt' sh' _ (by decide) (by decide)) r8,
    hasReg_of_regs_eq (fun dt' sh' => h2 dt' sh' _ (by decide) (by decide)) r9,
    hasReg_of_regs_eq (fun dt' sh' => h2 dt' sh' _ (by decide) (by decide)) r10,
    hasReg_of_regs_eq (fun dt' sh' => h2 dt' sh' _ (by decide) (by decide)) r11,
    hasReg_of_regs_eq (fun dt' sh' => h2 dt' sh' _ (by decide) (by decide)) r12,
    hnc⟩

/-! ### Section 3: `agentProgramLocal`-backed `scaledLaunch` and unconditional 7-field `SoundLaunch` -/

private def fixedCode (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) : ScaledPC twoChunks → List Stmt
  | .start => cut0Code
  | .inChunk _ .localReduce => cut1Code
  | .inChunk _ .preWait => []
  | .inChunk _ .afterPre => if p.val = 0 then cut3P0Code else cut3Pne0Code
  | .inChunk _ .poll0 => cut4Code r
  | .inChunk _ .poll1 => cut5Code r
  | .inChunk _ .postArrive => cut6Code
  | .inChunk _ .postWait => []
  | .inChunk ch .allreduce => cut8Code P twoChunks r p ch.val

private theorem prepared_eq (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (pc : ScaledPC twoChunks) (b : BlockState)
    (hact : activePC p pc = Bool.true) (hg : CutGuard P twoChunks r p pc b) :
    ∃ s' nxt,
      (cursorOf P twoChunks r pc).prepare (scaledArgs P r p) b =
        some ⟨⟨s', fixedCode P twoChunks r p pc⟩, nxt⟩ ∧
      nxt.map Prod.fst = fixedGroup P twoChunks r p pc ∧
      (∀ g k, nxt = some (g, k) → k = cursorOf P twoChunks r (fixedCont p pc)) := by
  cases pc with
  | start =>
    refine ⟨_, _, cut0_prepare P hP twoChunks r p b hg, rfl, ?_⟩
    intro g k h; cases h; rfl
  | inChunk ch st =>
    cases st with
    | localReduce =>
      refine ⟨_, _, cut1_prepare P hP twoChunks r p ch b hg, rfl, ?_⟩
      intro g k h; cases h; rfl
    | preWait =>
      refine ⟨_, _, cut2_prepare P twoChunks r p ch b, rfl, ?_⟩
      intro g k h; cases h; rfl
    | afterPre =>
      by_cases hp0 : p.val = 0
      · obtain ⟨s', hp, _, _⟩ := cut3_p0_prepare P twoChunks r p hp0 ch b hg
        refine ⟨s', _, by simpa [cursorOf, fixedCode, hp0] using hp, by simp [fixedGroup, hp0], ?_⟩
        intro g k h; cases h; simp [fixedCont, hp0, cursorOf]
      · obtain ⟨s', hp, _, _⟩ := cut3_pne0_prepare P hP twoChunks r p hp0 ch b hg
        refine ⟨s', _, by simpa [cursorOf, fixedCode, hp0] using hp, by simp [fixedGroup, hp0], ?_⟩
        intro g k h; cases h; simp [fixedCont, hp0, cursorOf]
    | poll0 =>
      obtain ⟨s', hp, _, _⟩ := cut4_prepare P twoChunks r p ch b hg
      refine ⟨s', _, hp, rfl, ?_⟩
      intro g k h; cases h; rfl
    | poll1 =>
      obtain ⟨s', hp, _, _⟩ := cut5_prepare P twoChunks r p ch b hg
      refine ⟨s', _, hp, rfl, ?_⟩
      intro g k h; cases h; rfl
    | postArrive =>
      obtain ⟨s', hp, _, _⟩ := cut6_prepare P hP twoChunks r p ch b hg
      refine ⟨s', _, hp, rfl, ?_⟩
      intro g k h; cases h; rfl
    | postWait =>
      refine ⟨_, _, cut7_prepare P twoChunks r p ch b, rfl, ?_⟩
      intro g k h; cases h; rfl
    | allreduce =>
      have hchLt : ch.val < chunkCount twoChunks := ch.isLt
      cases twoChunks
      · have hlt : ¬ (ch.val + 1 < chunkCount Bool.false) := by change ch.val < 1 at hchLt; simp [chunkCount]
        have hp := cut8_prepare_finish P hP Bool.false r p ch hlt b hg
        refine ⟨_, _, hp, by simp [fixedGroup, chunkCount], ?_⟩
        intro g k h; cases h
      · have hch : ch.val = 0 ∨ ch.val = 1 := by change ch.val < 2 at hchLt; omega
        rcases hch with hch0 | hch1
        · have hlt : ch.val + 1 < chunkCount Bool.true := by simp [chunkCount, hch0]
          have hp := cut8_prepare_next P hP r p b (by simpa [CutGuard, hch0] using hg)
          refine ⟨_, _, by simpa [cursorOf, fixedCode, hch0] using hp, by simp [fixedGroup, chunkCount, hch0], ?_⟩
          intro g k h; cases h; simp [fixedCont, chunkCount, hch0, cursorOf]
        · have hlt : ¬ (ch.val + 1 < chunkCount Bool.true) := by simp [chunkCount, hch1]
          have hp := cut8_prepare_finish P hP Bool.true r p ch hlt b hg
          refine ⟨_, _, hp, by simp [fixedGroup, chunkCount, hch1], ?_⟩
          intro g k h; cases h

private theorem cursorOf_returned (P : Nat) (twoChunks : Bool) (r : Fin 2) (pc : ScaledPC twoChunks) :
    (cursorOf P twoChunks r pc).returned = none := by
  cases pc with
  | start => rfl
  | inChunk _ st => cases st <;> rfl

/-- Public reduction of `agentProgramLocal` from `Cursor.prepare` (zero `open private`). -/
private theorem agentProgramLocal_eq_of_prepare {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {pc : ScaledPC twoChunks} {σ : DistState} {cut : CutResult}
    (hp : (cursorOf P twoChunks r pc).prepare (scaledArgs P r p) (σ.view (cta r p)) = some cut) :
    ((agentProgramLocal (scaledArgs P r p)).segment (cursorOf P twoChunks r pc)).run σ =
      (Segment.ofStmts (cta r p) cut.evaluated.code).run σ ∧
    ((agentProgramLocal (scaledArgs P r p)).segment (cursorOf P twoChunks r pc)).reads σ =
      (Segment.ofStmts (cta r p) cut.evaluated.code).reads σ ∧
    ((agentProgramLocal (scaledArgs P r p)).segment (cursorOf P twoChunks r pc)).writes σ =
      (Segment.ofStmts (cta r p) cut.evaluated.code).writes σ ∧
    (agentProgramLocal (scaledArgs P r p)).next (cursorOf P twoChunks r pc) σ =
      match cut.next with
      | none => .finish
      | some (g, rest) => .emitGroup (g.head.emission (cta r p)) (g.tail.map (·.emission (cta r p))) (rest.resume g) := by
  have h1 : ((agentProgramLocal (scaledArgs P r p)).segment (cursorOf P twoChunks r pc)).run σ =
      ((cursorOf P twoChunks r pc).prepare (scaledArgs P r p) (σ.view (cta r p))).bind fun c =>
        (Segment.ofStmts (cta r p) c.evaluated.code).run σ := by
    cases pc with | start => rfl | inChunk _ st => cases st <;> rfl
  have h2 : ((agentProgramLocal (scaledArgs P r p)).segment (cursorOf P twoChunks r pc)).reads σ =
      match (cursorOf P twoChunks r pc).prepare (scaledArgs P r p) (σ.view (cta r p)), some σ with
      | some c, some start => (Segment.ofStmts (cta r p) c.evaluated.code).reads start
      | _, _ => ∅ := by
    cases pc with | start => rfl | inChunk _ st => cases st <;> rfl
  have h3 : ((agentProgramLocal (scaledArgs P r p)).segment (cursorOf P twoChunks r pc)).writes σ =
      match (cursorOf P twoChunks r pc).prepare (scaledArgs P r p) (σ.view (cta r p)), some σ with
      | some c, some start => (Segment.ofStmts (cta r p) c.evaluated.code).writes start
      | _, _ => ∅ := by
    cases pc with | start => rfl | inChunk _ st => cases st <;> rfl
  have h4 : (agentProgramLocal (scaledArgs P r p)).next (cursorOf P twoChunks r pc) σ =
      match ((cursorOf P twoChunks r pc).prepare (scaledArgs P r p) (σ.view (cta r p))).bind (·.next) with
      | none => .finish
      | some (g, rest) => .emitGroup (g.head.emission (cta r p)) (g.tail.map (·.emission (cta r p))) (rest.resume g) := rfl
  rw [h1, h2, h3, h4, hp]
  exact ⟨rfl, rfl, rfl, rfl⟩

/-- Exact per-CTA `Program (ScaledPC twoChunks)` delegating directly to
`agentProgramLocal (scaledArgs P r p)` whenever `activePC` and `CutGuard` hold. -/
private def mapNextPC {P : Nat} {twoChunks : Bool} (pc : ScaledPC twoChunks) (p : Fin P) :
    Next Cursor → Next (ScaledPC twoChunks)
  | .finish => .finish
  | .emitGroup h t _ => .emitGroup h t (fun _ => fixedCont p pc)

open Classical in
private noncomputable def scaledCtaProgram (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) :
    AgentProgram (ScaledPC twoChunks) where
  segment pc :=
    let base := (agentProgramLocal (scaledArgs P r p)).segment (cursorOf P twoChunks r pc)
    { agent := cta r p
      run := fun σ =>
        if activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (σ.view (cta r p)) then base.run σ else none
      reads := fun σ =>
        if activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (σ.view (cta r p)) then base.reads σ else ∅
      writes := fun σ =>
        if activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (σ.view (cta r p)) then base.writes σ else ∅ }
  next pc σ :=
    if activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (σ.view (cta r p)) then
      mapNextPC pc p ((agentProgramLocal (scaledArgs P r p)).next (cursorOf P twoChunks r pc) σ)
    else .finish

private theorem scaledCtaProgram_of_guard {P : Nat} {hP : 0 < P} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {pc : ScaledPC twoChunks} {σ : DistState}
    (hact : activePC p pc = Bool.true) (hg : CutGuard P twoChunks r p pc (σ.view (cta r p))) :
    ((scaledCtaProgram P twoChunks r p).segment pc).run σ =
      (Segment.ofStmts (cta r p) (fixedCode P twoChunks r p pc)).run σ ∧
    ((scaledCtaProgram P twoChunks r p).segment pc).reads σ =
      (Segment.ofStmts (cta r p) (fixedCode P twoChunks r p pc)).reads σ ∧
    ((scaledCtaProgram P twoChunks r p).segment pc).writes σ =
      (Segment.ofStmts (cta r p) (fixedCode P twoChunks r p pc)).writes σ ∧
    (scaledCtaProgram P twoChunks r p).next pc σ =
      match fixedGroup P twoChunks r p pc with
      | none => .finish
      | some g => .emitGroup (g.head.emission (cta r p)) [] (fun _ => fixedCont p pc) := by
  obtain ⟨s', nxt, hprep, hfg, hk⟩ := prepared_eq P hP twoChunks r p pc (σ.view (cta r p)) hact hg
  obtain ⟨hrun, hreads, hwrites, hnx⟩ := agentProgramLocal_eq_of_prepare hprep
  have hnextBase : (agentProgramLocal (scaledArgs P r p)).next (cursorOf P twoChunks r pc) σ =
      match fixedGroup P twoChunks r p pc with
      | none => .finish
      | some g => .emitGroup (g.head.emission (cta r p)) [] ((cursorOf P twoChunks r (fixedCont p pc)).resume g) := by
    rw [hnx]
    cases nxt with
    | none => simp only [Option.map_none] at hfg; rw [← hfg]
    | some gk =>
      rcases gk with ⟨g, k⟩
      simp only [Option.map_some] at hfg
      rw [← hfg]
      have hkEq := hk g k rfl
      have htail : g.tail = [] := by
        cases pc with
        | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; rfl
        | inChunk ch st =>
          cases st with
          | localReduce | postArrive => simp [fixedGroup, gBumpGrid] at hfg; subst hfg; rfl
          | preWait | postWait => simp [fixedGroup, gWaitGrid] at hfg; subst hfg; rfl
          | afterPre => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg <;> rfl
          | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; rfl
          | allreduce => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg; rfl
      simp [htail, hkEq]
  refine ⟨by simp [scaledCtaProgram, hact, hg, hrun],
          by simp [scaledCtaProgram, hact, hg, hreads],
          by simp [scaledCtaProgram, hact, hg, hwrites], ?_⟩
  simp only [scaledCtaProgram, hact, hg, and_self, ↓reduceIte, hnextBase]
  cases fixedGroup P twoChunks r p pc <;> rfl

private theorem scaledCtaProgram_nextLocal (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P) :
    (scaledCtaProgram P twoChunks r p).NextLocal := by
  intro pc σ τ _ hloc
  have hiff := cutGuard_of_sameLocal (P := P) (twoChunks := twoChunks) (r := r) (p := p) (pc := pc) hloc
  by_cases hg : activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (σ.view (cta r p))
  · have hg2 : activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (τ.view (cta r p)) := ⟨hg.1, hiff.mp hg.2⟩
    rw [(scaledCtaProgram_of_guard (hP := hP) hg.1 hg.2).2.2.2,
        (scaledCtaProgram_of_guard (hP := hP) hg2.1 hg2.2).2.2.2]
  · have hg2 : ¬ (activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (τ.view (cta r p))) :=
      fun h => hg ⟨h.1, hiff.mpr h.2⟩
    simp [scaledCtaProgram, hg, hg2]

private theorem scaledCtaProgram_footprintSound (P : Nat) (hP : 0 < P) (twoChunks : Bool) (r : Fin 2) (p : Fin P)
    (pc : ScaledPC twoChunks) :
    ((scaledCtaProgram P twoChunks r p).segment pc).FootprintSound := by
  have hseg : (Segment.ofStmts (cta r p) (fixedCode P twoChunks r p pc)).FootprintSound :=
    Segment.ofStmts_footprintSound_of_cta (c := ⟨r.val, [p.val]⟩) rfl _
  constructor
  · intro σ σ' hrun q hnw
    by_cases hg : activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (σ.view (cta r p))
    · have hred := scaledCtaProgram_of_guard (hP := hP) hg.1 hg.2
      rw [hred.1] at hrun; rw [hred.2.2.1] at hnw
      exact hseg.frame σ σ' hrun q hnw
    · simp [scaledCtaProgram, hg] at hrun
  · intro σ σ' hrun
    by_cases hg : activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (σ.view (cta r p))
    · have hred := scaledCtaProgram_of_guard (hP := hP) hg.1 hg.2
      rw [hred.1] at hrun
      exact hseg.confined σ σ' hrun
    · simp [scaledCtaProgram, hg] at hrun
  · intro σ₁ σ₂ hag hloc
    have hiff := cutGuard_of_sameLocal (P := P) (twoChunks := twoChunks) (r := r) (p := p) (pc := pc) hloc
    by_cases hg : activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (σ₁.view (cta r p))
    · have hg2 : activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (σ₂.view (cta r p)) := ⟨hg.1, hiff.mp hg.2⟩
      have h1 := scaledCtaProgram_of_guard (hP := hP) hg.1 hg.2
      have h2 := scaledCtaProgram_of_guard (hP := hP) hg2.1 hg2.2
      rw [h1.2.1] at hag
      obtain ⟨hr, hw, hdet⟩ := hseg.reads_determine σ₁ σ₂ hag hloc
      refine ⟨by rw [h1.2.1, h2.2.1]; exact hr, by rw [h1.2.2.1, h2.2.2.1]; exact hw, ?_⟩
      intro σ₁' hrun₁
      rw [h1.1] at hrun₁
      obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
      exact ⟨σ₂', by rw [h2.1]; exact hrun₂, by rw [h1.2.2.1]; exact hagW, hlocW⟩
    · have hg2 : ¬ (activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (σ₂.view (cta r p))) :=
        fun h => hg ⟨h.1, hiff.mpr h.2⟩
      refine ⟨by simp [scaledCtaProgram, hg, hg2], by simp [scaledCtaProgram, hg, hg2], ?_⟩
      intro σ₁' hrun₁; simp [scaledCtaProgram, hg] at hrun₁

private noncomputable def idleProgram {twoChunks : Bool} (a : Agent) : AgentProgram (ScaledPC twoChunks) where
  segment _ :=
    { agent := a
      run := fun _ => none
      reads := fun _ => ∅
      writes := fun _ => ∅ }
  next _ _ := .finish

private theorem idleProgram_footprintSound {twoChunks : Bool} (a : Agent) (pc : ScaledPC twoChunks) :
    ((idleProgram (twoChunks := twoChunks) a).segment pc).FootprintSound where
  frame _ _ hrun _ _ := by cases hrun
  confined _ _ hrun := by cases hrun
  reads_determine _ _ _ _ := ⟨rfl, rfl, fun _ hrun => by cases hrun⟩

/-- Compiled repaired consumer launch at arbitrary grid width `P ≥ 1` CTAs per rank
and `N_CHUNKS ∈ {1, 2}` (`twoChunks : Bool`), delegating every launched CTA directly
to `agentProgramLocal (scaledArgs P r p)`. -/
noncomputable def scaledLaunch (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) :
    Launch (ScaledPC twoChunks) where
  start a :=
    match a with
    | .cta ⟨r, [p]⟩ =>
      if hr : r < 2 then if hp : p < P then some .start else none else none
    | _ => none
  program a :=
    match a with
    | .cta ⟨r, [p]⟩ =>
      if hr : r < 2 then if hp : p < P then scaledCtaProgram P twoChunks ⟨r, hr⟩ ⟨p, hp⟩ else idleProgram a else idleProgram a
    | _ => idleProgram a
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  cells := w
  roster c :=
    match c with
    | .rendezvous 0 => some (gridRoster P 0)
    | .rendezvous 2 => some (gridRoster P 1)
    | _ => none

theorem cta_inj {P : Nat} {r₁ r₂ : Fin 2} {p₁ p₂ : Fin P}
    (h : cta r₁ p₁ = cta r₂ p₂) : r₁ = r₂ ∧ p₁ = p₂ := by
  unfold cta at h
  injection h with hc
  have hr : r₁.val = r₂.val := congrArg Cta.rank hc
  have hp : [p₁.val] = [p₂.val] := congrArg Cta.pid hc
  exact ⟨Fin.ext hr, Fin.ext (List.cons.inj hp).1⟩

theorem scaledLaunch_start_cta (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    (r : Fin 2) (p : Fin P) :
    (scaledLaunch P hP twoChunks w).start (cta r p) = some .start := by
  simp [scaledLaunch, cta, p.isLt]; exact Nat.le_of_lt_succ r.isLt

theorem scaledLaunch_program_cta (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    (r : Fin 2) (p : Fin P) :
    (scaledLaunch P hP twoChunks w).program (cta r p) = scaledCtaProgram P twoChunks r p := by
  unfold scaledLaunch cta
  dsimp only
  rw [dif_pos r.isLt, dif_pos p.isLt]

theorem scaledLaunch_start_iff (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) (a : Agent) :
    ((scaledLaunch P hP twoChunks w).start a).isSome ↔ ∃ (r : Fin 2) (p : Fin P), a = cta r p := by
  constructor
  · intro h
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match pid with
      | [p] =>
        simp only [scaledLaunch] at h
        split at h
        · rename_i hr
          split at h
          · rename_i hp; exact ⟨⟨r, hr⟩, ⟨p, hp⟩, rfl⟩
          · simp at h
        · simp at h
      | [] | _ :: _ :: _ => simp [scaledLaunch] at h
    | rank _ | group _ _ | thread _ _ _ => simp [scaledLaunch] at h
  · rintro ⟨r, p, rfl⟩; simp [scaledLaunch_start_cta]

theorem gridRoster_gridBar (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) (r : Fin 2) :
    (scaledLaunch P hP twoChunks w).roster (gridBar r) = some (gridRoster P r) := by
  fin_cases r <;> rfl

theorem gridRoster_length (P : Nat) (r : Fin 2) :
    (gridRoster P r).length = P := by
  simp [gridRoster]

theorem gridRoster_nodup (P : Nat) (r : Fin 2) :
    (gridRoster P r).Nodup := by
  unfold gridRoster
  exact List.Nodup.map (fun _ _ h => (cta_inj h).2) (List.nodup_finRange P)

theorem cta_mem_gridRoster {P : Nat} (r : Fin 2) (p : Fin P) :
    cta r p ∈ gridRoster P r :=
  List.mem_map.mpr ⟨p, List.mem_finRange p, rfl⟩

/-! #### Unconditional invariant for 7-field `SoundLaunch` (including M2 `RosterDiscipline`) -/

private theorem trace_arrivals_append_one (tr : Trace) (e : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [e]) who c =
      Trace.arrivals tr who c + if e.1 = who ∧ e.2.bump?.map Bump.counter = some c then 1 else 0 := by
  simp only [Trace.arrivals, List.countP_append, List.countP_cons, List.countP_nil]
  by_cases h : e.1 = who ∧ e.2.bump?.map Bump.counter = some c <;> simp [h]

private theorem rosterDiscipline_append_one {Q : Type} {l : Launch Q} {tr : Trace} {e : Agent × Event}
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

/-- Arrival and prior-wait predicate for each `ScaledPC` on `gridBar r`. -/
private def ArrProp (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (tr : Trace) :
    ScaledPC twoChunks → Prop
  | .start => Trace.arrivals tr (cta r p) (gridBar r) = 0
  | .inChunk ch .localReduce =>
    Trace.arrivals tr (cta r p) (gridBar r) = 2 * ch.val ∧
    (ch.val = 0 ∨ (cta r p, .wait (gridBar r) .ge ((2 * ch.val) * P) (.atomic .gpu .acquire)) ∈ tr)
  | .inChunk ch .preWait =>
    Trace.arrivals tr (cta r p) (gridBar r) = 2 * ch.val + 1
  | .inChunk ch .afterPre | .inChunk ch .poll0 | .inChunk ch .poll1 | .inChunk ch .postArrive =>
    Trace.arrivals tr (cta r p) (gridBar r) = 2 * ch.val + 1 ∧
    (cta r p, .wait (gridBar r) .ge ((2 * ch.val + 1) * P) (.atomic .gpu .acquire)) ∈ tr
  | .inChunk ch .postWait =>
    Trace.arrivals tr (cta r p) (gridBar r) = 2 * ch.val + 2
  | .inChunk ch .allreduce =>
    Trace.arrivals tr (cta r p) (gridBar r) = 2 * ch.val + 2 ∧
    (cta r p, .wait (gridBar r) .ge ((2 * ch.val + 2) * P) (.atomic .gpu .acquire)) ∈ tr

private theorem arrProp_append_left {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {tr : Trace} {x : Agent × Event} {pc : ScaledPC twoChunks}
    (harr : Trace.arrivals (tr ++ [x]) (cta r p) (gridBar r) = Trace.arrivals tr (cta r p) (gridBar r))
    (hp : ArrProp P twoChunks r p tr pc) :
    ArrProp P twoChunks r p (tr ++ [x]) pc := by
  cases pc with
  | start => simpa [ArrProp, harr] using hp
  | inChunk ch st =>
    cases st with
    | localReduce =>
      exact ⟨by simpa [harr] using hp.1, hp.2.imp id (fun h => List.mem_append_left _ h)⟩
    | preWait | postWait => simpa [ArrProp, harr] using hp
    | afterPre | poll0 | poll1 | postArrive | allreduce =>
      exact ⟨by simpa [harr] using hp.1, List.mem_append_left _ hp.2⟩

private def UncondInv (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    (s : Config (ScaledPC twoChunks)) : Prop :=
  (∀ x ∈ s.history, ∃ (r : Fin 2) (p : Fin P), x.program? = some (cta r p) ∧ x.owner = cta r p) ∧
  (∀ a, (s.pc a).isSome → ∃ (r : Fin 2) (p : Fin P), a = cta r p) ∧
  (∀ (r : Fin 2) (p : Fin P),
    match s.pc (cta r p) with
    | none => True
    | some (.ready pc) => activePC p pc = Bool.true ∧ ArrProp P twoChunks r p s.trace pc
    | some (.waiting h t k) =>
      t = [] ∧ h.actor = cta r p ∧
      ∃ pc g, activePC p pc = Bool.true ∧
        fixedGroup P twoChunks r p pc = some g ∧
        h = g.head.emission (cta r p) ∧
        (∀ vs, k vs = fixedCont p pc) ∧
        ArrProp P twoChunks r p s.trace pc) ∧
  s.pending = [] ∧
  RosterDiscipline (scaledLaunch P hP twoChunks w) s.trace

private theorem uncondInv_init (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) (init : DistState) :
    UncondInv P hP twoChunks w ((scaledLaunch P hP twoChunks w).initial init) := by
  refine ⟨by simp [Launch.initial], fun a ha => ?_, fun r p => ?_, rfl, ?_⟩
  · have hsome : ((scaledLaunch P hP twoChunks w).start a).isSome := by
      simp only [Launch.initial] at ha
      cases hs : (scaledLaunch P hP twoChunks w).start a <;> simp [hs] at ha ⊢
    exact (scaledLaunch_start_iff P hP twoChunks w a).mp hsome
  · simp [Launch.initial, scaledLaunch_start_cta, activePC, ArrProp, Trace.arrivals, Machine.trace]
  · intro pre x post h; cases pre <;> simp [Launch.initial, Machine.trace] at h

private theorem fireGroup_singleton {Q : Type} {l : Launch Q} {a : Agent} {m final : Machine}
    {e : Emission} {vs} (fg : FireGroup l a m [e] final vs) :
    ∃ mem pending v, Fire l m e mem pending v ∧
      final = { mem := mem, history := m.history ++ [.issued a e], pending := pending } := by
  cases fg with
  | cons _ _ _ f rest =>
    cases rest with
    | nil => exact ⟨_, _, _, f, rfl⟩

private theorem uncondInv_step {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {s u : Config (ScaledPC twoChunks)} {ch : Choice}
    (hi : UncondInv P hP twoChunks w s) (st : step (scaledLaunch P hP twoChunks w) s ch u) :
    UncondInv P hP twoChunks w u := by
  rcases hi with ⟨hhist, hdom, hpc, hpend, hrost⟩
  cases st with
  | @segment a pc seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨r, p, rfl⟩ := hdom a (by simp [atPC])
    have hact : activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (s.mem.view (cta r p)) := by
      rw [scaledLaunch_program_cta] at success
      by_contra hnot; simp [scaledCtaProgram, hnot] at success
    have hnx := (scaledCtaProgram_of_guard (hP := hP) hact.1 hact.2).2.2.2
    rw [← scaledLaunch_program_cta P hP twoChunks w r p] at hnx
    have htr : ({ mem := mem, history := s.history ++ [.segment (cta r p) (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc |>.reads s.mem) (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc |>.writes s.mem)], pending := s.pending } : Machine).trace = s.trace := by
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
        cases hfg : fixedGroup P twoChunks r p pc with
        | none => simp only [Next.cursor]
        | some g =>
          simp only [Next.cursor]
          refine ⟨trivial, ?_, pc, g, hact.1, hfg, rfl, fun _ => rfl, hcur.2⟩
          cases pc with
          | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; rfl
          | inChunk c st =>
            cases st with
            | localReduce | postArrive => simp [fixedGroup, gBumpGrid] at hfg; subst hfg; rfl
            | preWait | postWait => simp [fixedGroup, gWaitGrid] at hfg; subst hfg; rfl
            | afterPre => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg <;> rfl
            | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; rfl
            | allreduce => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg; rfl
      · simp only [Function.update_of_ne heq]
        simpa [htr] using hpc r' p'
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨r, p, rfl⟩ := hdom a (by simp [atPC])
    have hcur := hpc r p
    rw [atPC] at hcur
    rcases hcur with ⟨rfl, hactA, pc, g, hactPC, hfg, rfl, hkEq, harr⟩
    obtain ⟨mem', pend', v, hf, rfl⟩ := fireGroup_singleton events
    have hpend' : pend' = [] := by
      cases pc with
      | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; cases hf; exact hpend
      | inChunk c st =>
        cases st with
        | localReduce | postArrive => simp [fixedGroup, gBumpGrid] at hfg; subst hfg; cases hf; exact hpend
        | preWait | postWait => simp [fixedGroup, gWaitGrid] at hfg; subst hfg; cases hf; exact hpend
        | afterPre =>
          simp only [fixedGroup] at hfg
          split at hfg <;> (cases hfg; cases hf; exact hpend)
        | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; cases hf; exact hpend
        | allreduce =>
          simp only [fixedGroup] at hfg
          split at hfg <;> cases hfg; cases hf; exact hpend
    have htr : ({ mem := mem', history := s.history ++ [.issued (cta r p) (g.head.emission (cta r p))], pending := pend' } : Machine).trace =
        s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?, hactA]
    have hrost' : RosterDiscipline (scaledLaunch P hP twoChunks w)
        (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)]) := by
      apply rosterDiscipline_append_one hrost
      intro c hc
      constructor
      · intro b hb hbc
        cases pc with
        | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
        | inChunk ck st =>
          cases st with
          | localReduce =>
            simp [fixedGroup, gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
            subst hb; subst hbc
            refine ⟨gridRoster P r, .atomic .gpu .release, gridRoster_gridBar P hP twoChunks w r,
              gridRoster_nodup P r, rfl, cta_mem_gridRoster r p, rfl, ?_⟩
            rcases harr.2 with h0 | hwait
            · exact Or.inl (by simp [harr.1, h0])
            · exact Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using hwait⟩
          | preWait => simp [fixedGroup, gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
          | afterPre =>
            by_cases hp0 : p.val = 0
            · simp [fixedGroup, hp0, gStoreTopkS] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
            · simp [fixedGroup, hp0, gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
              subst hb; subst hbc
              refine ⟨gridRoster P r, .atomic .gpu .release, gridRoster_gridBar P hP twoChunks w r,
                gridRoster_nodup P r, rfl, cta_mem_gridRoster r p, rfl,
                Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using harr.2⟩⟩
          | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
          | postArrive =>
            simp [fixedGroup, gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
            subst hb; subst hbc
            refine ⟨gridRoster P r, .atomic .gpu .release, gridRoster_gridBar P hP twoChunks w r,
              gridRoster_nodup P r, rfl, cta_mem_gridRoster r p, rfl,
              Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using harr.2⟩⟩
          | postWait => simp [fixedGroup, gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
          | allreduce =>
            simp only [fixedGroup] at hfg
            split at hfg <;> cases hfg
            simp [SiteEvent.emission, Event.bump?, gWaitGemmS] at hb
      · intro cmp n m' members hev hros
        cases pc with
        | start =>
          simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; simp [SiteEvent.emission] at hev
          rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact False.elim hc
        | inChunk ck st =>
          cases st with
          | localReduce | postArrive => simp [fixedGroup, gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
          | preWait =>
            simp [fixedGroup, gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
            rcases hev with ⟨rfl, rfl, rfl, rfl⟩
            rw [gridRoster_gridBar] at hros; cases hros
            exact ⟨cta_mem_gridRoster r p, rfl, by unfold ArrProp at harr; rw [harr]; omega,
                   by unfold ArrProp at harr; rw [harr, gridRoster_length]⟩
          | afterPre =>
            by_cases hp0 : p.val = 0
            · simp [fixedGroup, hp0, gStoreTopkS] at hfg; subst hfg; simp [SiteEvent.emission] at hev
            · simp [fixedGroup, hp0, gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
          | poll0 | poll1 =>
            simp [fixedGroup, gPollTopkS] at hfg; subst hfg; simp [SiteEvent.emission] at hev
            rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact False.elim hc
          | postWait =>
            simp [fixedGroup, gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
            rcases hev with ⟨rfl, rfl, rfl, rfl⟩
            rw [gridRoster_gridBar] at hros; cases hros
            exact ⟨cta_mem_gridRoster r p, rfl, by unfold ArrProp at harr; rw [harr]; omega,
                   by unfold ArrProp at harr; rw [harr, gridRoster_length]⟩
          | allreduce =>
            simp only [fixedGroup] at hfg
            split at hfg <;> cases hfg
            simp [SiteEvent.emission, gWaitGemmS] at hev
            rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact False.elim hc
    have hhist' : ∀ x ∈ s.history ++ [.issued (cta r p) (g.head.emission (cta r p))],
        ∃ (r' : Fin 2) (p' : Fin P), x.program? = some (cta r' p') ∧ x.owner = cta r' p' := by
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
        simp only [Function.update_self, hkEq]
        cases pc with
        | start =>
          simp [fixedGroup, gWaitGemmS] at hfg; subst hfg
          refine ⟨by simp [fixedCont, activePC], ?_, Or.inl rfl⟩
          unfold ArrProp at harr
          simpa [SiteEvent.emission, Event.bump?, harr] using harrUpd
        | inChunk ck st =>
          cases st with
          | localReduce =>
            simp [fixedGroup, gBumpGrid] at hfg; subst hfg
            refine ⟨by simp [fixedCont, activePC], ?_⟩
            simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd
          | preWait =>
            simp [fixedGroup, gWaitGrid] at hfg; subst hfg
            refine ⟨by simp [fixedCont, activePC], ?_, ?_⟩
            · unfold ArrProp at harr; simpa [SiteEvent.emission, Event.bump?, harr] using harrUpd
            · exact List.mem_append_right _ (List.mem_singleton.mpr rfl)
          | afterPre =>
            by_cases hp0 : p.val = 0
            · simp [fixedGroup, hp0, gStoreTopkS] at hfg; subst hfg
              refine ⟨by simp [fixedCont, activePC, hp0], ?_⟩
              simp only [fixedCont, hp0, ArrProp]
              exact ⟨by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd, List.mem_append_left _ harr.2⟩
            · simp [fixedGroup, hp0, gBumpGrid] at hfg; subst hfg
              refine ⟨by simp [fixedCont, hp0, activePC], ?_⟩
              simpa [fixedCont, hp0, ArrProp, SiteEvent.emission, Event.bump?, harr.1] using harrUpd
          | poll0 =>
            simp [fixedGroup, gPollTopkS] at hfg; subst hfg
            exact ⟨by simpa [fixedCont, activePC] using hactPC, by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd, List.mem_append_left _ harr.2⟩
          | poll1 =>
            simp [fixedGroup, gPollTopkS] at hfg; subst hfg
            exact ⟨by simpa [fixedCont, activePC] using hactPC, by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd, List.mem_append_left _ harr.2⟩
          | postArrive =>
            simp [fixedGroup, gBumpGrid] at hfg; subst hfg
            exact ⟨by simp [fixedCont, activePC], by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd⟩
          | postWait =>
            simp [fixedGroup, gWaitGrid] at hfg; subst hfg
            unfold ArrProp at harr
            exact ⟨by simp [fixedCont, activePC], by simpa [SiteEvent.emission, Event.bump?, harr] using harrUpd, List.mem_append_right _ (List.mem_singleton.mpr rfl)⟩
          | allreduce =>
            simp only [fixedGroup] at hfg
            split at hfg
            · rename_i hlt
              cases hfg
              refine ⟨by simp [fixedCont, hlt, activePC], ?_⟩
              simp only [fixedCont, hlt, ArrProp]
              refine ⟨?_, Or.inr ?_⟩
              · simp only [SiteEvent.emission, gWaitGemmS] at harrUpd ⊢
                rw [harrUpd]; simp [Event.bump?, harr.1]; omega
              · have hmul : 2 * (ck.val + 1) * P = (2 * ck.val + 2) * P := by ring
                rw [hmul]
                exact List.mem_append_left _ harr.2
            · cases hfg
      · simp only [Function.update_of_ne heq]
        have harrSame : Trace.arrivals (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)]) (cta r' p') (gridBar r') =
            Trace.arrivals s.trace (cta r' p') (gridBar r') := by
          simp [harrUpd, Ne.symm heq]
        have hother := hpc r' p'
        cases hpc' : s.pc (cta r' p') with
        | none => simpa [hpc'] using hother
        | some cur =>
          rw [hpc'] at hother
          cases cur with
          | ready pc' => exact ⟨hother.1, arrProp_append_left harrSame hother.2⟩
          | waiting h' t' k' =>
            rcases hother with ⟨ht', ha', pc', g', hact', hfg', hh', hk', hrest⟩
            exact ⟨ht', ha', pc', g', hact', hfg', hh', hk', arrProp_append_left harrSame hrest⟩
  | @deliver pre post o b old outstanding =>
    simp [hpend] at outstanding

private theorem uncondInv_of_run {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {init : DistState} {sched : Schedule} {f : Config (ScaledPC twoChunks)}
    (run : Run (scaledLaunch P hP twoChunks w) ((scaledLaunch P hP twoChunks w).initial init) sched f) :
    UncondInv P hP twoChunks w f := by
  have go : ∀ {s t : Config (ScaledPC twoChunks)} {cs},
      Run (scaledLaunch P hP twoChunks w) s cs t → UncondInv P hP twoChunks w s → UncondInv P hP twoChunks w t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun hi => ih (uncondInv_step hi st)
  exact go run (uncondInv_init P hP twoChunks w init)

/-- Unconditional 7-field `SoundLaunch` for the parametric `P`-CTA × `N_CHUNKS ∈ {1, 2}`
compiled repaired consumer launch `scaledLaunch P hP twoChunks w` (including M2
`RosterDiscipline` on the single-counter cooperative grid barrier across all 2 or 4 phases). -/
theorem scaled_sound (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) :
    SoundLaunch (scaledLaunch P hP twoChunks w) where
  localNext a := by
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match pid with
      | [p] =>
        simp only [scaledLaunch]
        split
        · split
          · exact scaledCtaProgram_nextLocal P hP twoChunks ⟨r, _⟩ ⟨p, _⟩
          · intro _ _ _ _ _; rfl
        · intro _ _ _ _ _; rfl
      | [] | _ :: _ :: _ => intro _ _ _ _ _; rfl
    | rank _ | group _ _ | thread _ _ _ => intro _ _ _ _ _; rfl
  footprints a pc := by
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match pid with
      | [p] =>
        simp only [scaledLaunch]
        split
        · split
          · exact scaledCtaProgram_footprintSound P hP twoChunks ⟨r, _⟩ ⟨p, _⟩ pc
          · exact idleProgram_footprintSound _ pc
        · exact idleProgram_footprintSound _ pc
      | [] | _ :: _ :: _ => exact idleProgram_footprintSound _ pc
    | rank _ | group _ _ | thread _ _ _ => exact idleProgram_footprintSound _ pc
  pidLength a c hs hcta := by
    obtain ⟨r, p, rfl⟩ := (scaledLaunch_start_iff P hP twoChunks w a).mp hs
    simp [cta, Agent.cta?] at hcta
    subst hcta
    rfl
  groups a pc s h t k hnext := by
    by_cases hdom : ((scaledLaunch P hP twoChunks w).start a).isSome
    · obtain ⟨r, p, rfl⟩ := (scaledLaunch_start_iff P hP twoChunks w a).mp hdom
      rw [scaledLaunch_program_cta] at hnext
      by_cases hg : activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (s.view (cta r p))
      · rw [(scaledCtaProgram_of_guard (hP := hP) hg.1 hg.2).2.2.2] at hnext
        cases hfg : fixedGroup P twoChunks r p pc with
        | none => simp [hfg] at hnext
        | some g =>
          simp only [hfg, Next.emitGroup.injEq] at hnext
          obtain ⟨rfl, rfl, _⟩ := hnext
          refine ⟨Or.inl rfl, fun x hx => ?_⟩
          rw [List.mem_singleton.mp hx]
          have hact : (g.head.emission (cta r p)).actor = cta r p := by
            cases pc with
            | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; rfl
            | inChunk c st =>
              cases st with
              | localReduce | postArrive => simp [fixedGroup, gBumpGrid] at hfg; subst hfg; rfl
              | preWait | postWait => simp [fixedGroup, gWaitGrid] at hfg; subst hfg; rfl
              | afterPre => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg <;> rfl
              | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; rfl
              | allreduce => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg; rfl
          rw [hact]; simp [cta, Agent.within, Agent.cta?]
      · simp [scaledCtaProgram, hg] at hnext
    · have hfin : (scaledLaunch P hP twoChunks w).program a = idleProgram a := by
        cases a with
        | cta c =>
          rcases c with ⟨r, pid⟩
          match pid with
          | [p] =>
            by_cases hr : r < 2
            · by_cases hp : p < P
              · exfalso; apply hdom; unfold scaledLaunch; dsimp only; rw [dif_pos hr, dif_pos hp]; rfl
              · unfold scaledLaunch; dsimp only; rw [dif_pos hr, dif_neg hp]
            · unfold scaledLaunch; dsimp only; rw [dif_neg hr]
          | [] | _ :: _ :: _ => rfl
        | rank _ | group _ _ | thread _ _ _ => rfl
      rw [hfin] at hnext; cases hnext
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

#axiomsClean scaled_sound
#print_trust_assumptions scaled_sound

/-! ### Section 4: Public cut-segment bridge lemmas for Stage 2 distributed proofs -/

private theorem view_mem_addr {P : Nat} (σ : DistState) (r : Fin 2) (p : Fin P) (reg : RegionName) (off : Nat) :
    (σ.view (cta r p)).mem reg off = σ.cell (ViewName.address (cta r p) reg off) := by
  have ha : (cta r p).cta? = some ⟨r.val, [p.val]⟩ := rfl
  have h := DistState.subView_mem_visible σ ha (ViewName.address (cta r p) reg off)
    (ViewName.visible_address (cta r p) reg off)
  simpa only [DistState.view_eq_subView, ViewName.name_address] using h

private theorem setView_cell_addr {P : Nat} (σ : DistState) (r : Fin 2) (p : Fin P) (b : BlockState)
    (reg : RegionName) (off : Nat) :
    (σ.setView (cta r p) b).cell (ViewName.address (cta r p) reg off) = b.mem reg off := by
  have ha : (cta r p).cta? = some ⟨r.val, [p.val]⟩ := rfl
  rw [DistState.setView_eq_setSubView,
      DistState.cell_setSubView_of_visible σ ha b _ (ViewName.visible_address (cta r p) reg off),
      ViewName.name_address]
  rfl

theorem scaled_initView_of_validInit {P : Nat} {twoChunks : Bool} {inp : Inputs P twoChunks} {init : DistState}
    (hv : ScaledValidInit P twoChunks inp init) (r : Fin 2) (p : Fin P) :
    InitView P twoChunks r p (init.view (cta r p)) := by
  have hctx := hv.2.1 r p
  have hvEq : init.view (cta r p) =
      { mem := (init.view (cta r p)).mem
        regs := scaledInitRegs P twoChunks r.val
        pids := DistState.programIds [p.val]
        undef := fun _ _ => 0
        numPids := fun ax => if ax = 0 then P else 1 } := by
    apply BlockState.ext
    · intros; rfl
    · intro dt sh nm; exact congrArg (fun c => c.regs dt sh nm) hctx
    · intros; rfl
    · intro reg off; exact congrArg (fun c => c.undef reg off) hctx
    · intro ax; exact congrArg (fun c => c.numPids ax) hctx
  rw [hvEq]
  unfold InitView scaledInitRegs
  refine ⟨by funext ax; cases ax <;> simp [DistState.programIds], by funext ax; cases ax <;> rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals
    change HasReg _ _ _ _ _
    have hreg : ∀ dt sh nm, ({ mem := (init.view (cta r p)).mem, regs := (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg default "ntokens" .int [] (Tile.scalar (1 : Int))) "N" .int [] (Tile.scalar ((totalCols P twoChunks : Nat) : Int))) "stride_m" .int [] (Tile.scalar ((totalCols P twoChunks : Nat) : Int))) "stride_n" .int [] (Tile.scalar (1 : Int))) "rank" .int [] (Tile.scalar (r.val : Int))) "num_ranks" .int [] (Tile.scalar (2 : Int))) "N_CHUNKS" .int [] (Tile.scalar ((chunkCount twoChunks : Nat) : Int))).regs, pids := DistState.programIds [p.val], undef := fun _ _ => 0, numPids := fun ax => if ax = 0 then P else 1 } : BlockState).regs dt sh nm =
      (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg default "ntokens" .int [] (Tile.scalar (1 : Int))) "N" .int [] (Tile.scalar ((totalCols P twoChunks : Nat) : Int))) "stride_m" .int [] (Tile.scalar ((totalCols P twoChunks : Nat) : Int))) "stride_n" .int [] (Tile.scalar (1 : Int))) "rank" .int [] (Tile.scalar (r.val : Int))) "num_ranks" .int [] (Tile.scalar (2 : Int))) "N_CHUNKS" .int [] (Tile.scalar ((chunkCount twoChunks : Nat) : Int))).regs dt sh nm := fun _ _ _ => rfl
    apply hasReg_of_regs_eq (fun dt' sh' => hreg dt' sh' _)
    repeat (first | exact hasReg_setReg_same .. | apply hasReg_setReg_ne _ (by decide))

theorem scaled_prog_next_of_guard {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {r : Fin 2} {p : Fin P} {pc : ScaledPC twoChunks} {σ : DistState}
    (hact : activePC p pc = Bool.true) (hg : CutGuard P twoChunks r p pc (σ.view (cta r p))) :
    ((scaledLaunch P hP twoChunks w).program (cta r p)).next pc σ =
      match fixedGroup P twoChunks r p pc with
      | none => .finish
      | some g => .emitGroup (g.head.emission (cta r p)) [] (fun _ => fixedCont p pc) := by
  rw [scaledLaunch_program_cta]
  exact (scaledCtaProgram_of_guard (hP := hP) hact hg).2.2.2

theorem scaled_cut_segment_pure {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {r : Fin 2} {p : Fin P} {pc : ScaledPC twoChunks} {σ : DistState}
    (hact : activePC p pc = Bool.true) (hg : CutGuard P twoChunks r p pc (σ.view (cta r p)))
    (hpure : ∀ ch, pc ≠ .inChunk ch .localReduce ∧ pc ≠ .inChunk ch .allreduce) :
    ∃ σ',
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).run σ = some σ' ∧
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).reads σ = ∅ ∧
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).writes σ = ∅ ∧
      (match pc with
       | .start => CoreView P twoChunks r p 0 (σ'.view (cta r p))
       | .inChunk ch _ => CoreView P twoChunks r p ch.val (σ'.view (cta r p))) ∧
      (∀ q, σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ cta r p → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  rw [scaledLaunch_program_cta]
  have hred := scaledCtaProgram_of_guard (hP := hP) hact hg
  have hseg := Segment.ofStmts_footprintSound_of_cta (a := cta r p) (c := ⟨r.val, [p.val]⟩) rfl (fixedCode P twoChunks r p pc)
  have hcore_foot : ∃ b', stepStmts (fixedCode P twoChunks r p pc) (σ.view (cta r p)) = some b' ∧
      stmtsFoot (fixedCode P twoChunks r p pc) (σ.view (cta r p)) = (∅, ∅) ∧
      (match pc with
       | .start => CoreView P twoChunks r p 0 b'
       | .inChunk ch _ => CoreView P twoChunks r p ch.val b') := by
    cases pc with
    | start =>
      have hp := cut0_prepare P hP twoChunks r p (σ.view (cta r p)) hg
      have hrun : stepStmts cut0Code (σ.view (cta r p)) = some (waitArgsEnd 0 (cut0S1 P twoChunks r p (σ.view (cta r p)))) :=
        Cursor.prepare_code_runs hp rfl
      have hfp : cut0Code.all pureStmt = Bool.true := by rfl'
      exact ⟨_, hrun, stmtsFoot_of_pure _ hfp _, cut0_coreView P twoChunks r p (σ.view (cta r p))⟩
    | inChunk ch st =>
      cases st with
      | localReduce => exact False.elim ((hpure ch).1 rfl)
      | preWait => exact ⟨σ.view (cta r p), by simp [fixedCode], by simp [fixedCode, stmtsFoot], hg⟩
      | afterPre =>
        by_cases hp0 : p.val = 0
        · obtain ⟨s', hp, hcv, _⟩ := cut3_p0_prepare P twoChunks r p hp0 ch (σ.view (cta r p)) hg
          have hrun : stepStmts cut3P0Code (σ.view (cta r p)) = some s' := Cursor.prepare_code_runs hp rfl
          have hfp : cut3P0Code.all pureStmt = Bool.true := by rfl'
          exact ⟨s', by simpa [fixedCode, hp0] using hrun, by simpa [fixedCode, hp0] using stmtsFoot_of_pure _ hfp _, hcv⟩
        · obtain ⟨s', hp, hcv, _⟩ := cut3_pne0_prepare P hP twoChunks r p hp0 ch (σ.view (cta r p)) hg
          have hrun : stepStmts cut3Pne0Code (σ.view (cta r p)) = some s' := Cursor.prepare_code_runs hp rfl
          have hfp : cut3Pne0Code.all pureStmt = Bool.true := by rfl'
          exact ⟨s', by simpa [fixedCode, hp0] using hrun, by simpa [fixedCode, hp0] using stmtsFoot_of_pure _ hfp _, hcv⟩
      | poll0 =>
        obtain ⟨s', hp, hcv, _⟩ := cut4_prepare P twoChunks r p ch (σ.view (cta r p)) hg
        have hrun : stepStmts (cut4Code r) (σ.view (cta r p)) = some s' := Cursor.prepare_code_runs hp rfl
        have hfp : (cut4Code r).all pureStmt = Bool.true := by fin_cases r <;> rfl'
        exact ⟨s', hrun, stmtsFoot_of_pure _ hfp _, hcv⟩
      | poll1 =>
        obtain ⟨s', hp, hcv, _⟩ := cut5_prepare P twoChunks r p ch (σ.view (cta r p)) hg
        have hrun : stepStmts (cut5Code r) (σ.view (cta r p)) = some s' := Cursor.prepare_code_runs hp rfl
        have hfp : (cut5Code r).all pureStmt = Bool.true := by fin_cases r <;> rfl'
        exact ⟨s', hrun, stmtsFoot_of_pure _ hfp _, hcv⟩
      | postArrive =>
        obtain ⟨s', hp, hcv, _⟩ := cut6_prepare P hP twoChunks r p ch (σ.view (cta r p)) hg
        have hrun : stepStmts cut6Code (σ.view (cta r p)) = some s' := Cursor.prepare_code_runs hp rfl
        have hfp : cut6Code.all pureStmt = Bool.true := by rfl'
        exact ⟨s', hrun, stmtsFoot_of_pure _ hfp _, hcv⟩
      | postWait => exact ⟨σ.view (cta r p), by simp [fixedCode], by simp [fixedCode, stmtsFoot], hg⟩
      | allreduce => exact False.elim ((hpure ch).2 rfl)
  obtain ⟨b', hrunB, hfootB, hcv'⟩ := hcore_foot
  have hsegRun : (Segment.ofStmts (cta r p) (fixedCode P twoChunks r p pc)).run σ = some (σ.setView (cta r p) b') := by
    rw [Segment.ofStmts_run_view, hrunB]; rfl
  have hreadsE : (Segment.ofStmts (cta r p) (fixedCode P twoChunks r p pc)).reads σ = ∅ := by
    ext q; simp [Segment.ofStmts, hfootB]
  have hwritesE : (Segment.ofStmts (cta r p) (fixedCode P twoChunks r p pc)).writes σ = ∅ := by
    ext q; simp [Segment.ofStmts, hfootB]
  refine ⟨σ.setView (cta r p) b', by rw [hred.1, hsegRun], by rw [hred.2.1, hreadsE], by rw [hred.2.2.1, hwritesE], ?_, ?_, ?_, rfl⟩
  · have hv := DistState.view_setView_after_stepStmts (c := ⟨r.val, [p.val]⟩) rfl σ _ hrunB
    cases pc <;> simpa [hv] using hcv'
  · intro q; exact hseg.frame σ _ hsegRun q (by rw [hwritesE]; exact Set.notMem_empty q)
  · intro a hne; exact DistState.sameLocal_setView_ne σ hne b'

theorem scaled_cut_segment_localReduce {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {r : Fin 2} {p : Fin P} {ch : Fin (chunkCount twoChunks)} {σ : DistState} {x0 x1 : ℝ}
    (hg : CoreView P twoChunks r p ch.val (σ.view (cta r p)))
    (h0 : σ.cell (gemmCell P twoChunks r.val 0 (ch.val * P + p.val)) = .of .bf16 (some x0))
    (h1 : σ.cell (gemmCell P twoChunks r.val 1 (ch.val * P + p.val)) = .of .bf16 (some x1)) :
    ∃ σ',
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment (.inChunk ch .localReduce)).run σ = some σ' ∧
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment (.inChunk ch .localReduce)).reads σ =
        {gemmCell P twoChunks r.val 0 (ch.val * P + p.val), gemmCell P twoChunks r.val 1 (ch.val * P + p.val)} ∧
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment (.inChunk ch .localReduce)).writes σ =
        {reduceCell r.val (ch.val * P + p.val)} ∧
      CoreView P twoChunks r p ch.val (σ'.view (cta r p)) ∧
      σ'.cell (reduceCell r.val (ch.val * P + p.val)) = .of .bf16 (some (x0 + x1)) ∧
      (∀ q, q ≠ reduceCell r.val (ch.val * P + p.val) → σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ cta r p → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  rw [scaledLaunch_program_cta]
  have hred := scaledCtaProgram_of_guard (hP := hP) (r := r) (p := p) (pc := .inChunk ch .localReduce) (σ := σ) rfl hg
  have hrunB := cut1_stepStmts P hP twoChunks r p ch.val (σ.view (cta r p)) hg
  have hfootB := cut1_foot P hP twoChunks r p ch.val (σ.view (cta r p)) hg
  have hseg := Segment.ofStmts_footprintSound_of_cta (a := cta r p) (c := ⟨r.val, [p.val]⟩) rfl cut1Code
  have hsegRun : (Segment.ofStmts (cta r p) cut1Code).run σ =
      some (σ.setView (cta r p) (cut1End P twoChunks r p ch.val (σ.view (cta r p)))) := by
    rw [Segment.ofStmts_run_view, hrunB]; rfl
  have hidx1 : ch.val * P + (totalCols P twoChunks + p.val) = totalCols P twoChunks + (ch.val * P + p.val) := by omega
  have hreads : (Segment.ofStmts (cta r p) cut1Code).reads σ =
      {gemmCell P twoChunks r.val 0 (ch.val * P + p.val), gemmCell P twoChunks r.val 1 (ch.val * P + p.val)} := by
    ext q
    simp only [Segment.ofStmts, hfootB, Set.mem_setOf_eq, Set.mem_insert_iff, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨reg, off⟩, hmem, rfl⟩
      rcases hmem with hmem | hmem <;> cases hmem
      · left; rw [viewAddr_plain r p _ _ (Or.inl rfl)]; simp [gemmCell]
      · right; rw [viewAddr_plain r p _ _ (Or.inl rfl)]; simp [gemmCell, hidx1]
    · rintro (rfl | rfl)
      · exact ⟨("grouped_gemm_out_ptr", ch.val * P + p.val), Or.inl rfl,
          by rw [viewAddr_plain r p _ _ (Or.inl rfl)]; simp [gemmCell]⟩
      · exact ⟨("grouped_gemm_out_ptr", ch.val * P + (totalCols P twoChunks + p.val)), Or.inr rfl,
          by rw [viewAddr_plain r p _ _ (Or.inl rfl)]; simp [gemmCell, hidx1]⟩
  have hwrites : (Segment.ofStmts (cta r p) cut1Code).writes σ = {reduceCell r.val (ch.val * P + p.val)} := by
    ext q
    simp only [Segment.ofStmts, hfootB, Set.mem_setOf_eq, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨reg, off⟩, hmem, rfl⟩
      cases hmem; rw [viewAddr_plain r p _ _ (Or.inr (Or.inl rfl))]; rfl
    · rintro rfl
      exact ⟨("symm_reduce_buffer", ch.val * P + p.val), rfl,
        by rw [viewAddr_plain r p _ _ (Or.inr (Or.inl rfl))]; rfl⟩
  have hm0 : (σ.view (cta r p)).mem "grouped_gemm_out_ptr" (ch.val * P + p.val) = .of .bf16 (some x0) := by
    rw [view_mem_addr, viewAddr_plain r p _ _ (Or.inl rfl)]; simpa [gemmCell] using h0
  have hm1 : (σ.view (cta r p)).mem "grouped_gemm_out_ptr" (ch.val * P + (totalCols P twoChunks + p.val)) = .of .bf16 (some x1) := by
    rw [view_mem_addr, viewAddr_plain r p _ _ (Or.inl rfl), hidx1]; simpa [gemmCell] using h1
  refine ⟨σ.setView (cta r p) (cut1End P twoChunks r p ch.val (σ.view (cta r p))),
    by simpa [fixedCode] using hred.1.trans hsegRun,
    by simpa [fixedCode] using hred.2.1.trans hreads,
    by simpa [fixedCode] using hred.2.2.1.trans hwrites,
    ?_, ?_, ?_, fun a hne => DistState.sameLocal_setView_ne σ hne _, rfl⟩
  · rw [DistState.view_setView_after_stepStmts (c := ⟨r.val, [p.val]⟩) rfl σ _ hrunB]
    exact cut1End_coreView P twoChunks r p ch.val (σ.view (cta r p))
  · have haddr : ViewName.address (cta r p) "symm_reduce_buffer" (ch.val * P + p.val) = reduceCell r.val (ch.val * P + p.val) := by
      rw [viewAddr_plain r p _ _ (Or.inr (Or.inl rfl))]; rfl
    rw [← haddr, setView_cell_addr, cut1End_mem]
    simp [localVal_of_reals hm0 hm1]
  · intro q hne
    exact hseg.frame σ _ hsegRun q (by rw [hwrites]; exact hne)

theorem scaled_cut_segment_allreduce {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {r : Fin 2} {p : Fin P} {ch : Fin (chunkCount twoChunks)} {σ : DistState} {u0 u1 : ℝ}
    (hg : CoreView P twoChunks r p ch.val (σ.view (cta r p)))
    (h0 : σ.cell (reduceCell 0 (ch.val * P + p.val)) = .of .bf16 (some u0))
    (h1 : σ.cell (reduceCell 1 (ch.val * P + p.val)) = .of .bf16 (some u1)) :
    ∃ σ',
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment (.inChunk ch .allreduce)).run σ = some σ' ∧
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment (.inChunk ch .allreduce)).reads σ =
        {reduceCell 0 (ch.val * P + p.val), reduceCell 1 (ch.val * P + p.val)} ∧
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment (.inChunk ch .allreduce)).writes σ =
        {outCell r.val (ch.val * P + p.val)} ∧
      (ch.val + 1 < chunkCount twoChunks → CoreView P twoChunks r p (ch.val + 1) (σ'.view (cta r p))) ∧
      σ'.cell (outCell r.val (ch.val * P + p.val)) = .of .bf16 (some (u0 + u1)) ∧
      (∀ q, q ≠ outCell r.val (ch.val * P + p.val) → σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ cta r p → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  rw [scaledLaunch_program_cta]
  have hred := scaledCtaProgram_of_guard (hP := hP) (r := r) (p := p) (pc := .inChunk ch .allreduce) (σ := σ) rfl hg
  have hfootB := cut8_foot P hP twoChunks r p ch (σ.view (cta r p)) hg
  have hseg := Segment.ofStmts_footprintSound_of_cta (a := cta r p) (c := ⟨r.val, [p.val]⟩) rfl (cut8Code P twoChunks r p ch.val)
  have hreads : (Segment.ofStmts (cta r p) (cut8Code P twoChunks r p ch.val)).reads σ =
      {reduceCell 0 (ch.val * P + p.val), reduceCell 1 (ch.val * P + p.val)} := by
    ext q
    simp only [Segment.ofStmts, hfootB, Set.mem_setOf_eq, Set.mem_insert_iff, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨reg, off⟩, hmem, rfl⟩
      rcases hmem with hmem | hmem <;> cases hmem
      · left; exact viewAddr_symmReduce r 0 p (ch.val * P + p.val)
      · right; exact viewAddr_symmReduce r 1 p (ch.val * P + p.val)
    · rintro (rfl | rfl)
      · exact ⟨(symmReduceName r 0, ch.val * P + p.val), Or.inl rfl, viewAddr_symmReduce r 0 p (ch.val * P + p.val)⟩
      · exact ⟨(symmReduceName r 1, ch.val * P + p.val), Or.inr rfl, viewAddr_symmReduce r 1 p (ch.val * P + p.val)⟩
  have hwrites : (Segment.ofStmts (cta r p) (cut8Code P twoChunks r p ch.val)).writes σ =
      {outCell r.val (ch.val * P + p.val)} := by
    ext q
    simp only [Segment.ofStmts, hfootB, Set.mem_setOf_eq, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨reg, off⟩, hmem, rfl⟩
      cases hmem; rw [viewAddr_plain r p _ _ (Or.inr (Or.inr rfl))]; rfl
    · rintro rfl
      exact ⟨("symm_output_buffer", ch.val * P + p.val), rfl,
        by rw [viewAddr_plain r p _ _ (Or.inr (Or.inr rfl))]; rfl⟩
  have hm0 : (σ.view (cta r p)).mem (symmReduceName r 0) (ch.val * P + p.val) = .of .bf16 (some u0) := by
    rw [view_mem_addr, viewAddr_symmReduce r 0 p (ch.val * P + p.val)]; exact h0
  have hm1 : (σ.view (cta r p)).mem (symmReduceName r 1) (ch.val * P + p.val) = .of .bf16 (some u1) := by
    rw [view_mem_addr, viewAddr_symmReduce r 1 p (ch.val * P + p.val)]; exact h1
  have haddr : ViewName.address (cta r p) "symm_output_buffer" (ch.val * P + p.val) = outCell r.val (ch.val * P + p.val) := by
    rw [viewAddr_plain r p _ _ (Or.inr (Or.inr rfl))]; rfl
  by_cases hlt : ch.val + 1 < chunkCount twoChunks
  · have htwo : twoChunks = Bool.true := by cases twoChunks <;> simp [chunkCount] at hlt ⊢
    subst htwo
    have hch0 : ch.val = 0 := by have := ch.isLt; simp [chunkCount] at hlt this; omega
    have hrunB := cut8_stepStmts_next P hP r p (σ.view (cta r p)) (by simpa [hch0] using hg)
    have hrunB' : stepStmts (cut8Code P Bool.true r p ch.val) (σ.view (cta r p)) =
        some (cut8NextEnd P r p (σ.view (cta r p))) := by simpa [hch0] using hrunB
    have hsegRun : (Segment.ofStmts (cta r p) (cut8Code P Bool.true r p ch.val)).run σ =
        some (σ.setView (cta r p) (cut8NextEnd P r p (σ.view (cta r p)))) := by
      rw [Segment.ofStmts_run_view, hrunB']; rfl
    refine ⟨σ.setView (cta r p) (cut8NextEnd P r p (σ.view (cta r p))),
      by simpa [fixedCode] using hred.1.trans hsegRun,
      by simpa [fixedCode] using hred.2.1.trans hreads,
      by simpa [fixedCode] using hred.2.2.1.trans hwrites,
      ?_, ?_, ?_, fun a hne => DistState.sameLocal_setView_ne σ hne _, rfl⟩
    · intro _
      rw [DistState.view_setView_after_stepStmts (c := ⟨r.val, [p.val]⟩) rfl σ _ hrunB', hch0]
      exact cut8NextEnd_coreView P r p (σ.view (cta r p))
    · rw [← haddr, setView_cell_addr]
      have hmem := cut8NextEnd_mem P r p (σ.view (cta r p))
      simp only [hch0] at hm0 hm1
      simp only [hch0, Nat.zero_mul, Nat.zero_add] at hmem ⊢
      rw [hmem, allreduceVal_of_reals hm0 hm1]
    · intro q hne
      exact hseg.frame σ _ hsegRun q (by rw [hwrites]; exact hne)
  · have hrunB := cut8_stepStmts_finish P hP twoChunks r p ch hlt (σ.view (cta r p)) hg
    have hsegRun : (Segment.ofStmts (cta r p) (cut8Code P twoChunks r p ch.val)).run σ =
        some (σ.setView (cta r p) (cut8CoreEnd P twoChunks r p ch.val (σ.view (cta r p)))) := by
      rw [Segment.ofStmts_run_view, hrunB]; rfl
    refine ⟨σ.setView (cta r p) (cut8CoreEnd P twoChunks r p ch.val (σ.view (cta r p))),
      by simpa [fixedCode] using hred.1.trans hsegRun,
      by simpa [fixedCode] using hred.2.1.trans hreads,
      by simpa [fixedCode] using hred.2.2.1.trans hwrites,
      fun h => False.elim (hlt h), ?_, ?_, fun a hne => DistState.sameLocal_setView_ne σ hne _, rfl⟩
    · rw [← haddr, setView_cell_addr, cut8CoreEnd_mem, allreduceVal_of_reals hm0 hm1]
    · intro q hne
      exact hseg.frame σ _ hsegRun q (by rw [hwrites]; exact hne)

/-- Public bridge lemma: when `σ.numRanks = 2`, `activePC p pc = true`, and `CutGuard` holds,
the raw `agentProgram (scaledArgs P r p)` at `cursorOf P twoChunks r pc` agrees identically on
`run`, `reads`, `writes`, and `next` (with `cursorOf` on continuation) with
`(scaledLaunch P hP twoChunks w).program (cta r p)` at `pc`. -/
theorem scaled_program_eq_agentProgram_of_guard {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {r : Fin 2} {p : Fin P} {pc : ScaledPC twoChunks} {σ : DistState}
    (hnum : σ.numRanks = 2)
    (hact : activePC p pc = Bool.true) (hg : CutGuard P twoChunks r p pc (σ.view (cta r p))) :
    ((agentProgram (scaledArgs P r p)).segment (cursorOf P twoChunks r pc)).run σ =
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).run σ ∧
    ((agentProgram (scaledArgs P r p)).segment (cursorOf P twoChunks r pc)).reads σ =
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).reads σ ∧
    ((agentProgram (scaledArgs P r p)).segment (cursorOf P twoChunks r pc)).writes σ =
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).writes σ ∧
    (agentProgram (scaledArgs P r p)).next (cursorOf P twoChunks r pc) σ =
      match fixedGroup P twoChunks r p pc with
      | none => .finish
      | some g => .emitGroup (g.head.emission (cta r p)) [] (fun _ => cursorOf P twoChunks r (fixedCont p pc)) := by
  have hnr : σ.numRanks = (scaledArgs P r p).numRanks := hnum
  have hrunS : ((agentProgram (scaledArgs P r p)).segment (cursorOf P twoChunks r pc)).run σ =
      ((agentProgramLocal (scaledArgs P r p)).segment (cursorOf P twoChunks r pc)).run σ := by
    simp [agentProgram, agentProgramLocal, prepareLocal_eq_prepareIn hnr]
  have hreadsS : ((agentProgram (scaledArgs P r p)).segment (cursorOf P twoChunks r pc)).reads σ =
      ((agentProgramLocal (scaledArgs P r p)).segment (cursorOf P twoChunks r pc)).reads σ := by
    simp [agentProgram, agentProgramLocal, prepareLocal_eq_prepareIn hnr]
  have hwritesS : ((agentProgram (scaledArgs P r p)).segment (cursorOf P twoChunks r pc)).writes σ =
      ((agentProgramLocal (scaledArgs P r p)).segment (cursorOf P twoChunks r pc)).writes σ := by
    simp [agentProgram, agentProgramLocal, prepareLocal_eq_prepareIn hnr]
  obtain ⟨_, nxt, hprep, hfg, hk⟩ := prepared_eq P hP twoChunks r p pc (σ.view (cta r p)) hact hg
  obtain ⟨hrunL, hreadsL, hwritesL, hnxL⟩ := agentProgramLocal_eq_of_prepare hprep
  have hred := scaledCtaProgram_of_guard (hP := hP) hact hg
  rw [scaledLaunch_program_cta]
  refine ⟨by rw [hrunS, hrunL, hred.1], by rw [hreadsS, hreadsL, hred.2.1],
          by rw [hwritesS, hwritesL, hred.2.2.1], ?_⟩
  rw [← agentProgramLocal_next_eq_agentProgram hnr, hnxL]
  cases nxt with
  | none =>
    simp only [Option.map_none] at hfg
    rw [← hfg]
  | some gk =>
    rcases gk with ⟨g, k⟩
    simp only [Option.map_some] at hfg
    rw [← hfg]
    have hkEq := hk g k rfl
    have hgr : g.tail = [] ∧ g.readLane = none := by
      cases pc with
      | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; exact ⟨rfl, rfl⟩
      | inChunk ch st =>
        cases st with
        | localReduce | postArrive => simp [fixedGroup, gBumpGrid] at hfg; subst hfg; exact ⟨rfl, rfl⟩
        | preWait | postWait => simp [fixedGroup, gWaitGrid] at hfg; subst hfg; exact ⟨rfl, rfl⟩
        | afterPre => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg <;> exact ⟨rfl, rfl⟩
        | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; exact ⟨rfl, rfl⟩
        | allreduce =>
          simp only [fixedGroup] at hfg
          split at hfg
          · cases hfg; exact ⟨rfl, rfl⟩
          · cases hfg
    simp only [hgr.1, List.map_nil]
    congr 1
    funext vs
    simp [VeriTile.Dist.Frontend.TritonDist.Cursor.resume, hgr.2, hkEq]

/-- Public bridge lemma: any successful segment step of `(scaledLaunch P hP twoChunks w).program (cta r p)`
implies `activePC` and `CutGuard` before the step, preserves `activePC` and `CutGuard` at `fixedCont p pc`
whenever `fixedGroup` is `some`, preserves `SameLocal` for all other agents, and preserves `numRanks`. -/
theorem scaled_segment_preserves_guard {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {r : Fin 2} {p : Fin P} {pc : ScaledPC twoChunks} {σ σ' : DistState}
    (hrun : (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).run σ = some σ') :
    activePC p pc = Bool.true ∧
    CutGuard P twoChunks r p pc (σ.view (cta r p)) ∧
    ((fixedGroup P twoChunks r p pc).isSome →
      activePC p (fixedCont p pc) = Bool.true ∧
      CutGuard P twoChunks r p (fixedCont p pc) (σ'.view (cta r p))) ∧
    (∀ a, a ≠ cta r p → DistState.SameLocal a σ σ') ∧
    σ'.numRanks = σ.numRanks := by
  rw [scaledLaunch_program_cta] at hrun
  have hactG : activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (σ.view (cta r p)) := by
    by_contra hnot; simp [scaledCtaProgram, hnot] at hrun
  rcases hactG with ⟨hact, hg⟩
  have hred := scaledCtaProgram_of_guard (hP := hP) hact hg
  rw [hred.1, Segment.ofStmts_run_view] at hrun
  obtain ⟨b', hstep, hσ'⟩ := Option.map_eq_some_iff.mp hrun
  subst hσ'
  refine ⟨hact, hg, ?_, fun a hne => DistState.sameLocal_setView_ne σ hne b', rfl⟩
  intro hsome
  rw [DistState.view_setView_after_stepStmts (c := ⟨r.val, [p.val]⟩) rfl σ _ hstep]
  cases pc with
  | start =>
    have hp := cut0_prepare P hP twoChunks r p (σ.view (cta r p)) hg
    have hs := Cursor.prepare_code_runs hp rfl
    have hb := Option.some.inj (hstep.symm.trans hs)
    subst hb
    exact ⟨rfl, cut0_coreView P twoChunks r p (σ.view (cta r p))⟩
  | inChunk ch st =>
    cases st with
    | localReduce =>
      have hs := cut1_stepStmts P hP twoChunks r p ch.val (σ.view (cta r p)) hg
      have hb := Option.some.inj (hstep.symm.trans hs)
      subst hb
      exact ⟨rfl, cut1End_coreView P twoChunks r p ch.val (σ.view (cta r p))⟩
    | preWait =>
      simp [fixedCode] at hstep; subst hstep; exact ⟨rfl, hg⟩
    | afterPre =>
      by_cases hp0 : p.val = 0
      · obtain ⟨s', hp, hcv, _⟩ := cut3_p0_prepare P twoChunks r p hp0 ch (σ.view (cta r p)) hg
        have hs : stepStmts (fixedCode P twoChunks r p (.inChunk ch .afterPre)) (σ.view (cta r p)) = some s' := by
          simpa [fixedCode, hp0] using Cursor.prepare_code_runs hp rfl
        have hb := Option.some.inj (hstep.symm.trans hs); subst hb
        exact ⟨by simp [fixedCont, activePC, hp0], by simpa [fixedCont, hp0, CutGuard] using hcv⟩
      · obtain ⟨s', hp, hcv, _⟩ := cut3_pne0_prepare P hP twoChunks r p hp0 ch (σ.view (cta r p)) hg
        have hs : stepStmts (fixedCode P twoChunks r p (.inChunk ch .afterPre)) (σ.view (cta r p)) = some s' := by
          simpa [fixedCode, hp0] using Cursor.prepare_code_runs hp rfl
        have hb := Option.some.inj (hstep.symm.trans hs); subst hb
        exact ⟨by simp [fixedCont, activePC, hp0], by simpa [fixedCont, hp0, CutGuard] using hcv⟩
    | poll0 =>
      obtain ⟨s', hp, hcv, _⟩ := cut4_prepare P twoChunks r p ch (σ.view (cta r p)) hg
      have hb := Option.some.inj (hstep.symm.trans (Cursor.prepare_code_runs hp rfl)); subst hb
      exact ⟨by simpa [fixedCont, activePC] using hact, hcv⟩
    | poll1 =>
      obtain ⟨s', hp, hcv, _⟩ := cut5_prepare P twoChunks r p ch (σ.view (cta r p)) hg
      have hb := Option.some.inj (hstep.symm.trans (Cursor.prepare_code_runs hp rfl)); subst hb
      exact ⟨by simpa [fixedCont, activePC] using hact, hcv⟩
    | postArrive =>
      obtain ⟨s', hp, hcv, _⟩ := cut6_prepare P hP twoChunks r p ch (σ.view (cta r p)) hg
      have hb := Option.some.inj (hstep.symm.trans (Cursor.prepare_code_runs hp rfl)); subst hb
      exact ⟨rfl, hcv⟩
    | postWait =>
      simp [fixedCode] at hstep; subst hstep; exact ⟨rfl, hg⟩
    | allreduce =>
      have hlt : ch.val + 1 < chunkCount twoChunks := by
        simp only [fixedGroup] at hsome
        split at hsome
        · assumption
        · simp at hsome
      have htwo : twoChunks = Bool.true := by cases twoChunks <;> simp [chunkCount] at hlt ⊢
      subst htwo
      have hch0 : ch.val = 0 := by have := ch.isLt; simp [chunkCount] at hlt this; omega
      have hs := cut8_stepStmts_next P hP r p (σ.view (cta r p)) (by simpa [CutGuard, hch0] using hg)
      have hs' : stepStmts (fixedCode P Bool.true r p (.inChunk ch .allreduce)) (σ.view (cta r p)) =
          some (cut8NextEnd P r p (σ.view (cta r p))) := by
        simpa [fixedCode, hch0] using hs
      have hb := Option.some.inj (hstep.symm.trans hs'); subst hb
      simp only [fixedCont, dif_pos hlt, activePC, CutGuard, hch0]
      exact ⟨rfl, cut8NextEnd_coreView P r p (σ.view (cta r p))⟩

end VeriTile.Bench.MoeReduceAR.ScaledConsumer
