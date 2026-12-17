import bench.dist.moe.moe_reduce_rs.Kernels
import bench.dist.moe.moe_reduce_rs.Proofs.Reference
import bench.dist.moe.moe_reduce_ar.Proofs.Reference
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumer
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Reuse of the K-M.8 / D4 (`#187`) Reduce Segment in MoE D5 (`#1517`, Part 5)

Imports D4's compiled `VeriTile.Bench.MoeReduceRS.reduceTopkNoBiasBody`
(`moe_utils.py:396-435`, AST-checked against pinned `moe_utils.py` by
`bench/dist/moe/moe_reduce_rs/check_sources.py`) directly — with **zero**
re-transcription — and establishes:

1. **S7 mathematical reference reuse:** ties D4's per-rank top-k slot summation
   (`VeriTile.Bench.MoeReduceRS.Reference.output`) to D5's
   `VeriTile.Bench.MoeReduceAR.Reference.output` (`allReduce` over the exact same
   per-rank slot sum, agreeing on every rank's reduce-scatter shard).
2. **General multi-token (`M ≥ 1`, `N_per_chunk ≥ 1`, `stride_m : Nat`, `chunkBase : Nat`)
   compiled execution of `reduceTopkNoBiasBody`:** evaluates
   `VeriTile.Bench.MoeReduceRS.reduceTopkNoBiasBody "grouped_gemm_out_ptr" "symm_reduce_buffer" 2 1 1`
   (directly at `chunkBase = 0`, and with base-pointer shift `chunkBase = n_chunk * N_per_chunk`
   matching the caller's pointer arithmetic `ptr + offs_n_chunk`) through `Cursor.prepare`,
   `agentProgramLocal`, and `agentProgram`, proving exact read/write footprints, exact
   S3 real sum `v0 + v1`, frame preservation, and register invariant preservation.
3. **Exact behavioral equivalence to D5's compiled local top-k reduction segment:**
   proves that on D5's scaled chunk geometry (`M = 1`, `N = P`, `stride_m = totalCols P twoChunks`,
   `stride_n = 1`, `chunkBase = ch * P`, `TOPK = 2`, `BLOCK_SIZE_M = BLOCK_SIZE_N = 1`),
   D4's `reduceTopkNoBiasBody` has the exact same read footprint, the exact same write
   footprint, the exact same untouched-cell frame, and the exact same S3 dtype-erased
   real sum (`MemCell.eraseDType`: `v0 + v1 = 0 + v0 + v1`) as the local-reduce cut of
   `ScaledConsumer.scaledLaunch` (`RepairedSourceConsumer.arFixedBody`).
   - **Dtype-erased S3 boundary:** D4's `reduceTopkNoBiasBody` loads `.fp16`, accumulates
     in `.fp16` without an initial zero, and stores `.fp16`; D5's `arFixedBody` loads `.bf16`,
     accumulates in `.real` (modeling `fp32`) starting from `0`, and narrows to `.bf16` on
     store. Both compute the exact same real sum under S3 (`MemCell.eraseDType`), with no
     hardware floating-point rounding claim.
4. **Segment-level stride-mismatch negative control:** passing `stride_m ≠ N_total`
   causes `reduceTopkNoBiasBody` to read an out-of-slot address and store a different sum.

This module is unsigned and gate-checked; it sits **beside** the 11 unchanged signed D5
rows (`228–238`) and the 6 unchanged signed D4 rows (`272–277`). -/

namespace VeriTile.Bench.MoeReduceAR.ReuseReduceSegment

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR
open VeriTile.Bench.MoeReduceAR.ScaledConsumer
open scoped BigOperators

set_option linter.unusedVariables false

/-! ### Section 1: S7 mathematical reference reuse between D4 and D5 -/

/-- Per-rank expert slot sum shared by D4 (`MoeReduceRS.Reference.output`) and
D5 (`MoeReduceAR.Reference.output`). -/
noncomputable def sharedSlotSum {ranks tokens slots cols : Nat}
    (rows : Fin ranks → Fin tokens → Fin slots → Fin cols → ℝ) :
    RankTensor ranks (Fin tokens × Fin cols) :=
  fun q tc => ∑ k, rows q tc.1 k tc.2

/-- D4's S7.3 reference applies `reduceScatter` to `sharedSlotSum`. -/
theorem d4_reference_eq_reduceScatter_sharedSlotSum {ranks chunk slots cols : Nat}
    (order : Fin ranks → Fin chunk × Fin cols → ReduceOrder (Fin ranks))
    (rows : Fin ranks → Fin (ranks * chunk) → Fin slots → Fin cols → ℝ) :
    VeriTile.Bench.MoeReduceRS.Reference.output order rows =
      reduceScatter order (sharedSlotSum rows) := rfl

/-- D5's S7.3 reference applies `allReduce` to the exact same `sharedSlotSum`. -/
theorem d5_reference_eq_allReduce_sharedSlotSum {ranks tokens slots cols : Nat}
    (order : Fin ranks → Fin tokens × Fin cols → ReduceOrder (Fin ranks))
    (rows : Fin ranks → Fin tokens → Fin slots → Fin cols → ℝ) :
    VeriTile.Bench.MoeReduceAR.Reference.output order rows =
      allReduce order (sharedSlotSum rows) := rfl

/-- On every covering reduction order pair, D5's `allReduce` reference agrees with D4's
`reduceScatter` reference on every destination rank's token shard `finProdFinEquiv (dst, t)`. -/
theorem d5_reference_matches_d4_shard {ranks chunk slots cols : Nat}
    (arOrder : Fin ranks → Fin (ranks * chunk) × Fin cols → ReduceOrder (Fin ranks))
    (rsOrder : Fin ranks → Fin chunk × Fin cols → ReduceOrder (Fin ranks))
    (rows : Fin ranks → Fin (ranks * chunk) → Fin slots → Fin cols → ℝ)
    (dst : Fin ranks) (t : Fin chunk) (col : Fin cols)
    (hAR : (arOrder dst (finProdFinEquiv (dst, t), col)).Covers)
    (hRS : (rsOrder dst (t, col)).Covers) :
    VeriTile.Bench.MoeReduceAR.Reference.output arOrder rows dst (finProdFinEquiv (dst, t), col) =
      VeriTile.Bench.MoeReduceRS.Reference.output rsOrder rows dst (t, col) := by
  rw [VeriTile.Bench.MoeReduceAR.Reference.output_of_covers _ _ _ _ _ hAR,
      VeriTile.Bench.MoeReduceRS.Reference.output_of_covers _ _ _ _ _ hRS]

/-! ### Section 2: Direct import of D4's `reduceTopkNoBiasBody` and chunk base-pointer shift -/

/-- Direct reuse of D4's compiled `reduce_topk_non_tma_kernel` no-bias specialization
(`moe_utils.py:396-435`), instantiated on D5's buffer names (`grouped_gemm_out_ptr`,
`symm_reduce_buffer`), `TOPK = 2`, `BLOCK_SIZE_M = 1`, `BLOCK_SIZE_N = 1`. -/
def d4ReduceBody : Body :=
  VeriTile.Bench.MoeReduceRS.reduceTopkNoBiasBody
    "grouped_gemm_out_ptr" "symm_reduce_buffer" 2 1 1

/-- Purely structural base-pointer shift on `MemAccess` (matching `RingConsumerCuts.shiftAccess`). -/
def shiftAccess (shifts : RegionName → Nat) {d : TileDType} {sh : TileShape} :
    MemAccess d sh → MemAccess d sh
  | .region r off =>
    if shifts r = 0 then .region r off
    else
      match sh, off with
      | [], off => .region r (.add .nat .nil off (.constNat (shifts r)))
      | _ :: _, off => .region r (.add .nat .scalarR off (.constNat (shifts r)))
  | a => a

/-- Purely structural base-pointer shift on `Op`. -/
def shiftOp (shifts : RegionName → Nat) {d : TileDType} {sh : TileShape} : Op d sh → Op d sh
  | .ptrBase r =>
    if shifts r = 0 then .ptrBase r
    else .ptrAdd .nil (.ptrBase r) (.constNat (shifts r))
  | .ptrAdd bc p off => .ptrAdd bc (shiftOp shifts p) off
  | .load dt acc mask => .load dt (shiftAccess shifts acc) mask
  | e => e

/-- Purely structural base-pointer shift on leaf statements. -/
def shiftLeafStmt (shifts : RegionName → Nat) : Stmt → Stmt
  | .assign d sh n e => .assign d sh n (shiftOp shifts e)
  | .store d sh acc v m => .store d sh (shiftAccess shifts acc) (shiftOp shifts v) m
  | st => st

/-- Purely structural base-pointer shift on mid-level `forRange` loops. -/
def shiftMidStmt (shifts : RegionName → Nat) : Stmt → Stmt
  | .forRange idx a b c body => .forRange idx a b c (body.map (shiftLeafStmt shifts))
  | st => shiftLeafStmt shifts st

/-- Purely structural base-pointer shift on top-level `forRangeInt` loops. -/
def shiftTopStmt (shifts : RegionName → Nat) : Stmt → Stmt
  | .forRangeInt idx a b c body => .forRangeInt idx a b c (body.map (shiftMidStmt shifts))
  | st => shiftMidStmt shifts st

/-- Purely structural base-pointer shift on a `Node`. -/
def shiftNode (shifts : RegionName → Nat) : Node → Node
  | .code stmts => .code (stmts.map (shiftTopStmt shifts))
  | n => n

/-- Apply call-site base-pointer offsets (`ptr + chunkBase`) to a compiled `Body`. -/
def shiftBody (shifts : RegionName → Nat) (b : Body) : Body :=
  { b with nodes := b.nodes.map (shiftNode shifts) }

/-- Base-pointer shift table for chunk base offset `chunkBase = n_chunk * N_per_chunk`. -/
def chunkShift (chunkBase : Nat) (reg : RegionName) : Nat :=
  if reg == "grouped_gemm_out_ptr" || reg == "symm_reduce_buffer" then chunkBase else 0

/-- D4's compiled `reduceTopkNoBiasBody` shifted by `chunkBase` on its two payload pointers.
At `chunkBase = 0`, this is literally `d4ReduceBody` (`d4ChunkBody_zero`). -/
def d4ChunkBody (chunkBase : Nat) : Body :=
  shiftBody (chunkShift chunkBase) d4ReduceBody

/-- At `chunkBase = 0`, `d4ChunkBody 0` is definitionally `d4ReduceBody` (zero shift). -/
theorem d4ChunkBody_zero : d4ChunkBody 0 = d4ReduceBody := rfl

/-- Statement list of a single-code-node `Body`. -/
def bodyCode (b : Body) : List Stmt :=
  match b.nodes with
  | [.code stmts] => stmts
  | _ => []

/-- Launch arguments for executing `d4ChunkBody` on CTA `(r, pid)`. -/
def d4ReduceArgs (r : Fin 2) (pid : Nat) : LaunchArgs where
  agent := .cta ⟨r.val, [pid]⟩
  numRanks := 2
  symmetric := RepairedSourceConsumer.isSymm
  signalRegion := fun addr =>
    if addr.region == "gemm_done_flag_ptr" then some .int32
    else if addr.region == "topk_done_ptr" then some .int64
    else if addr.region == "grid_barrier_ptr" then some .int32
    else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  cooperativeGrid := none

/-- Register and grid-dimension precondition for D4's `reduceTopkNoBiasBody` on
D5 chunk parameters `(M = ntokens, N = N_per_chunk, stride_m, stride_n = 1)`. -/
def D4ReduceView (M N_per_chunk stride_m pid npid : Nat) (b : BlockState) : Prop :=
  b.pids = DistState.programIds [pid] ∧
  b.numPids = (fun ax => if ax = 0 then npid else 1) ∧
  HasReg b "M" .int [] (Tile.scalar (M : Int)) ∧
  HasReg b "N" .int [] (Tile.scalar (N_per_chunk : Int)) ∧
  HasReg b "stride_m" .int [] (Tile.scalar (stride_m : Int)) ∧
  HasReg b "stride_n" .int [] (Tile.scalar (1 : Int))

/-- Scalar register file supplying D4's `reduceTopkNoBiasSig` inputs for D5 chunk parameters. -/
def d4InitRegs (M N_per_chunk stride_m : Nat) : RegFile :=
  let s : BlockState := default
  let s := s.setReg "M" .int [] (Tile.scalar (M : Int))
  let s := s.setReg "N" .int [] (Tile.scalar (N_per_chunk : Int))
  let s := s.setReg "stride_m" .int [] (Tile.scalar (stride_m : Int))
  let s := s.setReg "stride_n" .int [] (Tile.scalar (1 : Int))
  s.regs

theorem d4ReduceView_of_sameLocal {M N_per_chunk stride_m pid npid : Nat} {a : Agent}
    {σ₁ σ₂ : DistState} (hl : DistState.SameLocal a σ₁ σ₂) :
    D4ReduceView M N_per_chunk stride_m pid npid (σ₁.view a) ↔
      D4ReduceView M N_per_chunk stride_m pid npid (σ₂.view a) := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hr : (σ₁.view a).regs = (σ₂.view a).regs := by simpa using congrArg BlockState.regs hl'
  have hp : (σ₁.view a).pids = (σ₂.view a).pids := by simpa using congrArg BlockState.pids hl'
  have hn : (σ₁.view a).numPids = (σ₂.view a).numPids := by simpa using congrArg BlockState.numPids hl'
  simp only [D4ReduceView, HasReg, hr, hp, hn]

/-! ### Section 3: Local evaluation and footprint helpers (zero `open private`) -/

private theorem setReg_idempotent {s : BlockState} {nm : RegName} {dt : TileDType} {sh : TileShape}
    {v : Tile dt sh} (h : HasReg s nm dt sh v) : s.setReg nm dt sh v = s := by
  cases s with
  | mk mem regs pids undef numPids =>
    simp only [BlockState.setReg]
    congr 1
    funext dt' sh' nm'
    by_cases hnm : nm' = nm
    · subst hnm
      by_cases hd : dt' = dt
      · subst hd
        by_cases hs : sh' = sh
        · subst hs; simpa using h.1.symm
        · simp [hs]; exact (h.2 _ sh' (fun hc => hs hc.2)).symm
      · simp [hd]; exact (h.2 dt' sh' (fun hc => hd hc.1)).symm
    · simp [hnm]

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

theorem d4ReduceView_of_initRegs {M N_per_chunk stride_m pid npid : Nat}
    {m : RegionName → Nat → MemCell} {u : RegionName → Nat → ℝ} :
    D4ReduceView M N_per_chunk stride_m pid npid
      { mem := m
        regs := d4InitRegs M N_per_chunk stride_m
        pids := DistState.programIds [pid]
        undef := u
        numPids := fun ax => if ax = 0 then npid else 1 } := by
  refine ⟨rfl, rfl, ?_, ?_, ?_, ?_⟩
  all_goals
    change HasReg _ _ _ _ _
    have hreg : ∀ dt sh nm,
        ({ mem := m, regs := d4InitRegs M N_per_chunk stride_m,
           pids := DistState.programIds [pid], undef := u,
           numPids := fun ax => if ax = 0 then npid else 1 } : BlockState).regs dt sh nm =
        (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg default
          "M" .int [] (Tile.scalar (M : Int)))
          "N" .int [] (Tile.scalar (N_per_chunk : Int)))
          "stride_m" .int [] (Tile.scalar (stride_m : Int)))
          "stride_n" .int [] (Tile.scalar (1 : Int))).regs dt sh nm := fun _ _ _ => rfl
    apply hasReg_of_regs_eq (fun dt' sh' => hreg dt' sh' _)
    repeat (first | exact hasReg_setReg_same .. | apply hasReg_setReg_ne _ (by decide))

private def withD4View (M N_per_chunk stride_m pid npid : Nat) (b : BlockState) : BlockState :=
  let s : BlockState := { b with pids := DistState.programIds [pid], numPids := fun ax => if ax = 0 then npid else 1 }
  let s := s.setReg "M" .int [] (Tile.scalar (M : Int))
  let s := s.setReg "N" .int [] (Tile.scalar (N_per_chunk : Int))
  let s := s.setReg "stride_m" .int [] (Tile.scalar (stride_m : Int))
  s.setReg "stride_n" .int [] (Tile.scalar (1 : Int))

private theorem withD4View_eq {M N_per_chunk stride_m pid npid : Nat} {b : BlockState}
    (h : D4ReduceView M N_per_chunk stride_m pid npid b) :
    withD4View M N_per_chunk stride_m pid npid b = b := by
  rcases h with ⟨hp, hn, h1, h2, h3, h4⟩
  have hbase : ({ b with pids := DistState.programIds [pid], numPids := fun ax => if ax = 0 then npid else 1 } : BlockState) = b := by
    cases b; simp_all
  unfold withD4View; dsimp only
  rw [hbase, setReg_idempotent h1, setReg_idempotent h2, setReg_idempotent h3, setReg_idempotent h4]

private theorem d4ReduceView_withD4View (M N_per_chunk stride_m pid npid : Nat) (b : BlockState) :
    D4ReduceView M N_per_chunk stride_m pid npid (withD4View M N_per_chunk stride_m pid npid b) := by
  refine ⟨rfl, rfl, ?_, ?_, ?_, ?_⟩
  all_goals
    unfold withD4View; dsimp only
    repeat (first | exact hasReg_setReg_same .. | apply hasReg_setReg_ne _ (by decide))

private theorem stepStmts_cons {st : Stmt} {rest : List Stmt} {s s' : BlockState}
    (h : stepStmt st s = some s') :
    stepStmts (st :: rest) s = stepStmts rest s' := by rw [stepStmts, h]

private theorem stmtsFoot_cons {st : Stmt} {rest : List Stmt} {s s' : BlockState}
    (h : stepStmt st s = some s') :
    stmtsFoot (st :: rest) s = Foot.seq (stmtFoot st s) (stmtsFoot rest s') := by
  rw [stmtsFoot, h]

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

private theorem step1_store11_region (st : Stmt) (s : BlockState) (dt : TileDType) (reg : RegionName) (off : Nat) (v : TileCarrier dt)
    (h : match st with
      | .store dt' [1, 1] (.region r opOff) val (.mask m) =>
        if hdt : dt' = dt then
          r = reg ∧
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

private def pureOp {d : TileDType} {sh : TileShape} : Op d sh → Bool
  | .const _ | .constFloat _ _ | .constNat _ | .constInt _ | .constBool _
  | .ref .. | .programId _ | .numPrograms _ | .ptrBase _ | .arange _ => Bool.true
  | .boolNot a | .full _ a | .broadcast a _ | .castNatToInt a | .castIntToNat a
  | .castFloat _ _ a | .withPrecision _ _ a | .expandDim _ a => pureOp a
  | .eq _ _ a b | .ne _ _ a b | .le _ _ a b | .ge _ _ a b | .gt _ _ a b | .lt _ _ a b
  | .boolAnd _ a b | .boolOr _ a b | .ptrAdd _ a b
  | .add _ _ a b | .sub _ _ a b | .mul _ _ a b
  | .floorDiv _ _ a b | .mod _ _ a b => pureOp a && pureOp b
  | .where c a b => pureOp c && pureOp a && pureOp b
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

private theorem foot1_pure (st : Stmt) (b : BlockState)
    (h : match st with | .assign _ _ _ op => pureOp op = Bool.true | _ => False) :
    stmtFoot st b = (∅, ∅) := by
  cases st with
  | assign _ _ _ op => simp [stmtFoot, opReads_of_pureOp op h]
  | _ => exact False.elim h

private theorem accessCells_ptr11 {dt : TileDType} {ptr : Op .ptr [1, 1]} {m : Op .bool [1, 1]}
    {s : BlockState} {reg : RegionName} {off : Nat}
    (hpE : (evalOp ptr s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some (reg, off))
    (hmE : (evalOp m s).map (·.data (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)) = some Bool.true) :
    accessCells (.ptr ptr : MemAccess dt [1, 1]) s (MaskOpt.Active s (.mask m : MaskOpt dt [1, 1])) = {(reg, off)} := by
  have hp := evalOp_tile11 hpE
  have hm := evalOp_tile11 hmE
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
      accessCells_ptr11 hptrE hmE]
  simp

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

private theorem evalOp_add_fp16_11 (a b : Op .fp16 [1, 1]) (s : BlockState) :
    @evalOp .fp16 [1, 1] (.add .fp16 (.consSame (.consSame .nil)) a b) s =
      (evalOp a s).bind fun va => (evalOp b s).bind fun vb =>
        some (Tile.bop NumericDType.fp16.add (.consSame (.consSame .nil)) va vb) := by
  rw [evalOp]; rfl

private theorem view_mem_addr_cta (σ : DistState) (r : Fin 2) (pid : Nat) (reg : RegionName) (off : Nat) :
    (σ.view (.cta ⟨r.val, [pid]⟩)).mem reg off =
      σ.cell (ViewName.address (.cta ⟨r.val, [pid]⟩) reg off) := rfl

private theorem setView_cell_addr_cta (σ : DistState) (r : Fin 2) (pid : Nat)
    (b' : BlockState) (reg : RegionName) (off : Nat) :
    (σ.setView (.cta ⟨r.val, [pid]⟩) b').cell (ViewName.address (.cta ⟨r.val, [pid]⟩) reg off) =
      b'.mem reg off := by
  have ha : (Agent.cta ⟨r.val, [pid]⟩).cta? = some ⟨r.val, [pid]⟩ := rfl
  rw [DistState.setView_eq_setSubView,
      DistState.cell_setSubView_of_visible σ ha b' _ (ViewName.visible_address _ reg off),
      ViewName.name_address]
  rfl

private theorem viewAddr_plain_cta (r : Fin 2) (pid : Nat) (reg : RegionName) (off : Nat)
    (h : reg = "grouped_gemm_out_ptr" ∨ reg = "symm_reduce_buffer" ∨ reg = "symm_output_buffer") :
    ViewName.address (.cta ⟨r.val, [pid]⟩) reg off = ⟨.global r.val, reg, off⟩ := by
  rcases h with rfl | rfl | rfl <;> fin_cases r <;> rfl

/-- FP16 real extraction helper: returns `x` on `.of .fp16 (some x)`, else `0`. -/
noncomputable def fp16ReadReal (c : MemCell) : ℝ :=
  match c.readAs .fp16 with
  | some (some x) => x
  | _ => 0

@[simp] theorem fp16ReadReal_of_fp16 (x : ℝ) :
    fp16ReadReal (.of .fp16 (some x)) = x := by
  simp [fp16ReadReal, MemCell.of, MemCell.readAs]

theorem readMemAs_fp16_eq (b : BlockState) (reg : RegionName) (off : Nat) :
    b.readMemAs .fp16 reg off = some (fp16ReadReal (b.mem reg off)) := by
  simp only [BlockState.readMemAs, fp16ReadReal, FloatDType.toTileDType]
  cases (b.mem reg off).readAs .fp16 with
  | none => rfl
  | some v =>
    cases v with
    | none => rfl
    | some x => rfl

/-- FP16 addition on `some x` and `some y` in S3 equals `some (x + y)`. -/
@[simp] theorem fp16_add_some (x y : ℝ) :
    NumericDType.fp16.add (some x) (some y) = some (x + y) := rfl

/-! ### Section 4: General multi-token (`M ≥ 1`, `N_per_chunk ≥ 1`, `stride_m`, `chunkBase`) evaluation -/

private def d4BaseStmts : List Stmt := bodyCode d4ReduceBody

private def d4BaseLoopStmt : Stmt :=
  match d4BaseStmts with
  | [_, _, _, _, _, s] => s
  | _ => .assign .nat [] "x" (.constNat 0)

private def d4BaseLoopBody : List Stmt :=
  match d4BaseLoopStmt with
  | .forRangeInt _ _ _ _ body => body
  | _ => []

private def d4BaseInnerBody : List Stmt :=
  match (d4BaseLoopBody[11]? : Option Stmt) with
  | some (.forRange _ _ _ _ body) => body
  | _ => []

private def d4Stmts (chunkBase : Nat) : List Stmt := bodyCode (d4ChunkBody chunkBase)

private theorem d4Stmts_eq (chunkBase : Nat) :
    d4Stmts chunkBase = d4BaseStmts.map (shiftTopStmt (chunkShift chunkBase)) := rfl

private theorem d4BaseStmts_len :
    d4BaseStmts = [d4BaseStmts[0]!, d4BaseStmts[1]!, d4BaseStmts[2]!,
                   d4BaseStmts[3]!, d4BaseStmts[4]!, d4BaseLoopStmt] := by rfl

private theorem d4BaseLoopBody_len :
    d4BaseLoopBody = [d4BaseLoopBody[0]!, d4BaseLoopBody[1]!, d4BaseLoopBody[2]!,
                      d4BaseLoopBody[3]!, d4BaseLoopBody[4]!, d4BaseLoopBody[5]!,
                      d4BaseLoopBody[6]!, d4BaseLoopBody[7]!, d4BaseLoopBody[8]!,
                      d4BaseLoopBody[9]!, d4BaseLoopBody[10]!,
                      .forRange "i" 1 2 1 d4BaseInnerBody,
                      d4BaseLoopBody[12]!] := by rfl

private theorem d4BaseInnerBody_len :
    d4BaseInnerBody = [d4BaseInnerBody[0]!, d4BaseInnerBody[1]!] := by rfl

/-- Symbolic pre-loop state after the 5 preamble assignments of `reduceTopkNoBiasBody`. -/
private def d4PreLoop (M N_per_chunk stride_m pid npid : Nat) (b : BlockState) : BlockState :=
  let s := (withD4View M N_per_chunk stride_m pid npid b).setReg "pid" .nat [] (Tile.scalar pid)
  let s := s.setReg "npid" .nat [] (Tile.scalar npid)
  let s := s.setReg "nblocks_n" .int [] (Tile.scalar (N_per_chunk : Int))
  let s := s.setReg "nblocks_m" .int [] (Tile.scalar (M : Int))
  s.setReg "nblocks" .int [] (Tile.scalar ((M * N_per_chunk : Nat) : Int))

/-- Symbolic state inside `for n` right before `reduced_topk = tl.load(...)`. -/
private def d4PreLoad0 (M N_per_chunk stride_m chunkBase pid : Nat) (b : BlockState) : BlockState :=
  let npid := M * N_per_chunk
  let m := pid / N_per_chunk
  let c := pid % N_per_chunk
  let off0 := m * stride_m * 2 + c
  let s := (d4PreLoop M N_per_chunk stride_m pid npid b).setReg "n" .int [] (Tile.scalar (pid : Int))
  let s := s.setReg "pid_m" .int [] (Tile.scalar (m : Int))
  let s := s.setReg "pid_n" .int [] (Tile.scalar (c : Int))
  let s := s.setReg "offs_m" .int [1] ⟨fun _ => (m : Int)⟩
  let s := s.setReg "mask_m" .bool [1] ⟨fun _ => Bool.true⟩
  let s := s.setReg "offs_n" .int [1] ⟨fun _ => (c : Int)⟩
  let s := s.setReg "mask_n" .bool [1] ⟨fun _ => Bool.true⟩
  let s := s.setReg "offs_in" .int [1, 1] ⟨fun _ => (off0 : Int)⟩
  let s := s.setReg "offs_out" .int [1, 1] ⟨fun _ => ((m * stride_m + c : Nat) : Int)⟩
  let s := s.setReg "inptrs" .ptr [1, 1] ⟨fun _ => ("grouped_gemm_out_ptr", chunkBase + off0)⟩
  s.setReg "mask" .bool [1, 1] ⟨fun _ => Bool.true⟩

/-- Symbolic state inside `for n` right before `for i in range(1, 2)`. -/
private noncomputable def d4PreInner (M N_per_chunk stride_m chunkBase pid : Nat) (b : BlockState) : BlockState :=
  let m := pid / N_per_chunk
  let c := pid % N_per_chunk
  let off0 := m * stride_m * 2 + c
  let v0 := b.readMemAs .fp16 "grouped_gemm_out_ptr" (chunkBase + off0)
  (d4PreLoad0 M N_per_chunk stride_m chunkBase pid b).setReg "reduced_topk" .fp16 [1, 1] ⟨fun _ => v0⟩

/-- Symbolic state after `for i in range(1, 2)` completes (`i = 1`). -/
private noncomputable def d4AfterInner (M N_per_chunk stride_m chunkBase pid : Nat) (b : BlockState) : BlockState :=
  let m := pid / N_per_chunk
  let c := pid % N_per_chunk
  let off0 := m * stride_m * 2 + c
  let v0 := b.readMemAs .fp16 "grouped_gemm_out_ptr" (chunkBase + off0)
  let v1 := b.readMemAs .fp16 "grouped_gemm_out_ptr" (chunkBase + off0 + stride_m)
  let s := (d4PreInner M N_per_chunk stride_m chunkBase pid b).setReg "i" .nat [] (Tile.scalar 1)
  let s := s.setReg "val" .fp16 [1, 1] ⟨fun _ => v1⟩
  s.setReg "reduced_topk" .fp16 [1, 1] ⟨fun _ => NumericDType.fp16.add v0 v1⟩

/-- Symbolic final state after executing `d4ChunkBody chunkBase`. -/
private noncomputable def d4EndState (M N_per_chunk stride_m chunkBase pid : Nat) (b : BlockState) : BlockState :=
  let m := pid / N_per_chunk
  let c := pid % N_per_chunk
  let off0 := m * stride_m * 2 + c
  let v0 := b.readMemAs .fp16 "grouped_gemm_out_ptr" (chunkBase + off0)
  let v1 := b.readMemAs .fp16 "grouped_gemm_out_ptr" (chunkBase + off0 + stride_m)
  (d4AfterInner M N_per_chunk stride_m chunkBase pid b).writeMemTyped .fp16
    "symm_reduce_buffer" (m * stride_m + c + chunkBase) (NumericDType.fp16.add v0 v1)

private theorem d4EndState_d4View (M N_per_chunk stride_m chunkBase pid : Nat) (b : BlockState) :
    D4ReduceView M N_per_chunk stride_m pid (M * N_per_chunk)
      (d4EndState M N_per_chunk stride_m chunkBase pid b) := by
  refine ⟨by simp [d4EndState, d4AfterInner, d4PreInner, d4PreLoad0, d4PreLoop, withD4View],
          by simp [d4EndState, d4AfterInner, d4PreInner, d4PreLoad0, d4PreLoop, withD4View],
          ?_, ?_, ?_, ?_⟩
  all_goals
    unfold d4EndState d4AfterInner d4PreInner d4PreLoad0 d4PreLoop
    dsimp only
    apply hasReg_of_regs_eq (fun _ _ => BlockState.writeMemTyped_regs ..)
    repeat (first | exact hasReg_setReg_same .. | apply hasReg_setReg_ne _ (by decide))
    try exact (d4ReduceView_withD4View M N_per_chunk stride_m pid (M * N_per_chunk) b).2.2.1
    try exact (d4ReduceView_withD4View M N_per_chunk stride_m pid (M * N_per_chunk) b).2.2.2.1
    try exact (d4ReduceView_withD4View M N_per_chunk stride_m pid (M * N_per_chunk) b).2.2.2.2.1
    try exact (d4ReduceView_withD4View M N_per_chunk stride_m pid (M * N_per_chunk) b).2.2.2.2.2

private theorem d4EndState_mem (M N_per_chunk stride_m chunkBase pid : Nat) (b : BlockState) :
    let m := pid / N_per_chunk
    let c := pid % N_per_chunk
    let off0 := m * stride_m * 2 + c
    (d4EndState M N_per_chunk stride_m chunkBase pid b).mem "symm_reduce_buffer" (m * stride_m + c + chunkBase) =
      .of .fp16 (some (fp16ReadReal (b.mem "grouped_gemm_out_ptr" (chunkBase + off0)) +
                       fp16ReadReal (b.mem "grouped_gemm_out_ptr" (chunkBase + off0 + stride_m)))) := by
  simp only [d4EndState, BlockState.writeMemTyped, BlockState.writeMemAs, readMemAs_fp16_eq,
    fp16_add_some, FloatDType.ofReal, FloatDType.storeValue, and_self, ↓reduceIte]
  rfl

private theorem d4PreLoad0_mem (M N_per_chunk stride_m chunkBase pid : Nat) (b : BlockState) :
    (d4PreLoad0 M N_per_chunk stride_m chunkBase pid b).mem = b.mem := by
  simp [d4PreLoad0, d4PreLoop, withD4View, BlockState.setReg]

private theorem d4PreInner_mem (M N_per_chunk stride_m chunkBase pid : Nat) (b : BlockState) :
    (d4PreInner M N_per_chunk stride_m chunkBase pid b).mem = b.mem := by
  simp [d4PreInner, d4PreLoad0_mem, BlockState.setReg]

private theorem chunkShift_gemm (chunkBase : Nat) :
    chunkShift chunkBase "grouped_gemm_out_ptr" = chunkBase := rfl

private theorem chunkShift_reduce (chunkBase : Nat) :
    chunkShift chunkBase "symm_reduce_buffer" = chunkBase := rfl

set_option maxHeartbeats 800000 in
private theorem d4PreLoop_step (M N_per_chunk stride_m chunkBase pid npid : Nat) (b : BlockState) :
    stepStmts
      ([d4BaseStmts[0]!, d4BaseStmts[1]!, d4BaseStmts[2]!, d4BaseStmts[3]!, d4BaseStmts[4]!].map
        (shiftTopStmt (chunkShift chunkBase)))
      (withD4View M N_per_chunk stride_m pid npid b) =
    some (d4PreLoop M N_per_chunk stride_m pid npid b) := by
  have hmap : [d4BaseStmts[0]!, d4BaseStmts[1]!, d4BaseStmts[2]!, d4BaseStmts[3]!, d4BaseStmts[4]!].map
      (shiftTopStmt (chunkShift chunkBase)) =
      [d4BaseStmts[0]!, d4BaseStmts[1]!, d4BaseStmts[2]!, d4BaseStmts[3]!, d4BaseStmts[4]!] := rfl
  rw [hmap]
  rw [stepStmts_cons (step1_scalar _ _ .nat "pid" pid (by
    refine ⟨rfl, ?_⟩; simp [withD4View, DistState.programIds]))]
  rw [stepStmts_cons (step1_scalar _ _ .nat "npid" npid (by
    refine ⟨rfl, ?_⟩; simp [withD4View]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "nblocks_n" (N_per_chunk : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, withD4View, BlockState.setReg, Tile.bop, NumericDType.add, NumericDType.sub,
      IntegralDType.floorDiv, ComparableDType.lt]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "nblocks_m" (M : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, withD4View, BlockState.setReg, Tile.bop, NumericDType.add, NumericDType.sub,
      IntegralDType.floorDiv, ComparableDType.lt]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "nblocks" ((M * N_per_chunk : Nat) : Int) (by
    refine ⟨rfl, ?_⟩
    simp [withD4View, BlockState.setReg, Tile.bop, NumericDType.mul]))]
  rw [stepStmts.nil]; rfl

set_option maxHeartbeats 800000 in
private theorem d4PreLoad0_step (M N_per_chunk stride_m chunkBase pid : Nat)
    (hN : 0 < N_per_chunk) (hpid : pid < M * N_per_chunk) (b : BlockState) :
    let loopB := d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase))
    stepStmts [loopB[0]!, loopB[1]!, loopB[2]!, loopB[3]!, loopB[4]!,
               loopB[5]!, loopB[6]!, loopB[7]!, loopB[8]!, loopB[9]!]
      ((d4PreLoop M N_per_chunk stride_m pid (M * N_per_chunk) b).setReg "n" .int [] (Tile.scalar (pid : Int))) =
    some (d4PreLoad0 M N_per_chunk stride_m chunkBase pid b) := by
  have hmLt : pid / N_per_chunk < M := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
  have hcLt : pid % N_per_chunk < N_per_chunk := Nat.mod_lt pid hN
  have hmap : let loopB := d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase))
      [loopB[0]!, loopB[1]!, loopB[2]!, loopB[3]!, loopB[4]!,
       loopB[5]!, loopB[6]!, loopB[7]!, loopB[8]!, loopB[9]!] =
      [d4BaseLoopBody[0]!, d4BaseLoopBody[1]!, d4BaseLoopBody[2]!, d4BaseLoopBody[3]!,
       d4BaseLoopBody[4]!, d4BaseLoopBody[5]!, d4BaseLoopBody[6]!, d4BaseLoopBody[7]!,
       shiftMidStmt (chunkShift chunkBase) d4BaseLoopBody[8]!, d4BaseLoopBody[9]!] := rfl
  dsimp only
  rw [hmap]
  rw [stepStmts_cons (step1_scalar _ _ .int "pid_m" ((pid / N_per_chunk : Nat) : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, d4PreLoop, withD4View, BlockState.setReg, Tile.bop,
      NumericDType.add, NumericDType.sub, IntegralDType.floorDiv, ComparableDType.lt]))]
  rw [stepStmts_cons (step1_scalar _ _ .int "pid_n" ((pid % N_per_chunk : Nat) : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, d4PreLoop, withD4View, BlockState.setReg, Tile.bop,
      NumericDType.add, NumericDType.sub, NumericDType.mul, IntegralDType.floorDiv, ComparableDType.lt]
    have hge : ¬ ((pid : Int) < 0) := by omega
    simp only [hge, ↓reduceIte]
    rw [← Int.natCast_ediv, ← Int.natCast_emod, ← Nat.cast_mul]
    have hdiv : (N_per_chunk : Int) * ((pid / N_per_chunk : Nat) : Int) + ((pid % N_per_chunk : Nat) : Int) = (pid : Int) := by
      exact_mod_cast Nat.div_add_mod pid N_per_chunk
    rw [Nat.cast_mul]
    linarith))]
  rw [stepStmts_cons (step1_1 _ _ .int "offs_m" ((pid / N_per_chunk : Nat) : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, BlockState.setReg, Tile.bop, NumericDType.add, NumericDType.mul]))]
  rw [stepStmts_cons (step1_1 _ _ .bool "mask_m" Bool.true (by
    refine ⟨rfl, ?_⟩
    simp [d4PreLoop, withD4View, BlockState.setReg, ComparableDType.lt]
    rw [← Int.natCast_ediv]
    exact Int.ofNat_lt.mpr hmLt))]
  rw [stepStmts_cons (step1_1 _ _ .int "offs_n" ((pid % N_per_chunk : Nat) : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, BlockState.setReg, Tile.bop, NumericDType.add, NumericDType.mul]))]
  rw [stepStmts_cons (step1_1 _ _ .bool "mask_n" Bool.true (by
    refine ⟨rfl, ?_⟩
    simp [d4PreLoop, withD4View, BlockState.setReg, ComparableDType.lt]
    rw [← Int.natCast_emod]
    exact Int.ofNat_lt.mpr hcLt))]
  rw [stepStmts_cons (step1_11 _ _ .int "offs_in" (((pid / N_per_chunk) * stride_m * 2 + pid % N_per_chunk : Nat) : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind,
      d4PreLoop, withD4View, BlockState.setReg, Tile.bop, Tile.expandDim,
      NumericDType.add, NumericDType.mul]))]
  rw [stepStmts_cons (step1_11 _ _ .int "offs_out" (((pid / N_per_chunk) * stride_m + pid % N_per_chunk : Nat) : Int) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind,
      d4PreLoop, withD4View, BlockState.setReg, Tile.bop, Tile.expandDim,
      NumericDType.add, NumericDType.mul]))]
  rw [stepStmts_cons (step1_11 _ _ .ptr "inptrs"
      ("grouped_gemm_out_ptr", chunkBase + ((pid / N_per_chunk) * stride_m * 2 + pid % N_per_chunk)) (by
    by_cases hcb : chunkBase = 0
    · subst hcb
      refine ⟨rfl, ?_⟩
      simp [shiftOp, chunkShift, evalOp, bind, Option.bind,
        BlockState.setReg, Tile.ptrAdd]
      rw [← Int.natCast_ediv, ← Int.natCast_emod, ← Nat.cast_mul,
          show (2 : Int) = ((2 : Nat) : Int) from rfl, ← Nat.cast_mul, ← Nat.cast_add,
          Int.toNat_natCast]
    · refine ⟨rfl, ?_⟩
      simp [shiftOp, chunkShift, hcb, evalOp, bind, Option.bind,
        BlockState.setReg, Tile.ptrAdd]
      rw [← Int.natCast_ediv, ← Int.natCast_emod, ← Nat.cast_mul,
          show (2 : Int) = ((2 : Nat) : Int) from rfl, ← Nat.cast_mul, ← Nat.cast_add,
          Int.toNat_natCast]))]
  rw [stepStmts_cons (step1_11 _ _ .bool "mask" Bool.true (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, evalOp_expandDim1_1, evalOp_expandDim0_1, bind, Option.bind,
      BlockState.setReg, Tile.bop, Tile.expandDim]))]
  rw [stepStmts.nil]; rfl

set_option maxHeartbeats 800000 in
private theorem d4Load0_step (M N_per_chunk stride_m chunkBase pid : Nat) (b : BlockState) :
    let loopB := d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase))
    stepStmt loopB[10]! (d4PreLoad0 M N_per_chunk stride_m chunkBase pid b) =
      some (d4PreInner M N_per_chunk stride_m chunkBase pid b) := by
  exact step1_11 _ _ .fp16 "reduced_topk"
    (b.readMemAs .fp16 "grouped_gemm_out_ptr" (chunkBase + ((pid / N_per_chunk) * stride_m * 2 + pid % N_per_chunk))) (by
    refine ⟨rfl, ?_⟩
    simp [shiftOp, shiftAccess, evalOp, bind, Option.bind,
      d4PreLoad0, d4PreLoop, withD4View, BlockState.setReg, BlockState.readMemValue, BlockState.readMemAs,
      FloatDType.ofReal, FloatDType.storeValue])

set_option maxHeartbeats 800000 in
private theorem d4Inner_step (M N_per_chunk stride_m chunkBase pid : Nat) (b : BlockState) :
    let innerB := d4BaseInnerBody.map (shiftLeafStmt (chunkShift chunkBase))
    stepStmt (.forRange "i" 1 2 1 innerB) (d4PreInner M N_per_chunk stride_m chunkBase pid b) =
      some (d4AfterInner M N_per_chunk stride_m chunkBase pid b) := by
  dsimp only
  rw [stepForRangeAux.forRange_unfold,
      stepForRangeAux.step_one_iter (by omega) (by omega) (by omega)]
  have hiLen : d4BaseInnerBody.map (shiftLeafStmt (chunkShift chunkBase)) =
      [d4BaseInnerBody[0]!, d4BaseInnerBody[1]!] := by
    rw [d4BaseInnerBody_len]; rfl
  rw [hiLen]
  rw [stepStmts_cons (step1_11 _ _ .fp16 "val"
      (b.readMemAs .fp16 "grouped_gemm_out_ptr"
        (chunkBase + ((pid / N_per_chunk) * stride_m * 2 + pid % N_per_chunk) + stride_m)) (by
    refine ⟨rfl, ?_⟩
    simp [evalOp, bind, Option.bind, d4PreInner, d4PreLoad0, d4PreLoop, withD4View,
      BlockState.setReg, Tile.bop, Tile.ptrAdd, NumericDType.mul, BlockState.readMemValue,
      BlockState.readMemAs, FloatDType.ofReal, FloatDType.storeValue, Int.toNat_natCast]))]
  rw [stepStmts_cons (step1_11 _ _ .fp16 "reduced_topk"
      (NumericDType.fp16.add
        (b.readMemAs .fp16 "grouped_gemm_out_ptr"
          (chunkBase + ((pid / N_per_chunk) * stride_m * 2 + pid % N_per_chunk)))
        (b.readMemAs .fp16 "grouped_gemm_out_ptr"
          (chunkBase + ((pid / N_per_chunk) * stride_m * 2 + pid % N_per_chunk) + stride_m))) (by
    refine ⟨rfl, ?_⟩
    change (evalOp (Op.add NumericDType.fp16 (.consSame (.consSame .nil)) _ _) _).map _ = _
    rw [evalOp_add_fp16_11]
    simp [Option.bind, d4PreInner, BlockState.setReg, Tile.bop]))]
  rw [stepStmts.nil]; rfl

set_option maxHeartbeats 800000 in
private theorem d4Store_step (M N_per_chunk stride_m chunkBase pid : Nat) (b : BlockState) :
    let loopB := d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase))
    stepStmt loopB[12]! (d4AfterInner M N_per_chunk stride_m chunkBase pid b) =
      some (d4EndState M N_per_chunk stride_m chunkBase pid b) := by
  dsimp only
  have h12 : (d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase)))[12]! =
      shiftMidStmt (chunkShift chunkBase) d4BaseLoopBody[12]! := rfl
  rw [h12]
  by_cases hcb : chunkBase = 0
  · subst hcb
    have h0 : shiftMidStmt (chunkShift 0) d4BaseLoopBody[12]! = d4BaseLoopBody[12]! := rfl
    rw [h0]
    exact step1_store11_region _ _ .fp16 "symm_reduce_buffer"
      ((pid / N_per_chunk) * stride_m + pid % N_per_chunk + 0)
      (NumericDType.fp16.add
        (b.readMemAs .fp16 "grouped_gemm_out_ptr"
          (0 + ((pid / N_per_chunk) * stride_m * 2 + pid % N_per_chunk)))
        (b.readMemAs .fp16 "grouped_gemm_out_ptr"
          (0 + ((pid / N_per_chunk) * stride_m * 2 + pid % N_per_chunk) + stride_m))) (by
      refine ⟨rfl, ?_, ?_, ?_⟩
      · simp [d4AfterInner, BlockState.setReg]
      · simp [d4AfterInner, d4PreInner, d4PreLoad0, BlockState.setReg]
      · simp [evalOp, d4AfterInner, d4PreInner, d4PreLoad0, BlockState.setReg]
        rw [← Int.natCast_ediv, ← Int.natCast_emod, ← Nat.cast_mul, ← Nat.cast_add, Int.toNat_natCast])
  · have hsh : shiftMidStmt (chunkShift chunkBase) d4BaseLoopBody[12]! =
        match d4BaseLoopBody[12]! with
        | .store d sh (.region r off) v m =>
          match sh, off with
          | _ :: _, off => .store d _ (.region r (.add .nat .scalarR off (.constNat chunkBase))) v m
          | [], off => .store d [] (.region r (.add .nat .nil off (.constNat chunkBase))) v m
        | s => s := by
      simp [shiftMidStmt, shiftLeafStmt, shiftAccess, chunkShift, hcb]; rfl
    rw [hsh]
    exact step1_store11_region _ _ .fp16 "symm_reduce_buffer"
      ((pid / N_per_chunk) * stride_m + pid % N_per_chunk + chunkBase)
      (NumericDType.fp16.add
        (b.readMemAs .fp16 "grouped_gemm_out_ptr"
          (chunkBase + ((pid / N_per_chunk) * stride_m * 2 + pid % N_per_chunk)))
        (b.readMemAs .fp16 "grouped_gemm_out_ptr"
          (chunkBase + ((pid / N_per_chunk) * stride_m * 2 + pid % N_per_chunk) + stride_m))) (by
      refine ⟨rfl, ?_, ?_, ?_⟩
      · simp [d4AfterInner, BlockState.setReg]
      · simp [d4AfterInner, d4PreInner, d4PreLoad0, BlockState.setReg]
      · simp [evalOp, d4AfterInner, d4PreInner, d4PreLoad0, BlockState.setReg, Tile.bop,
          NumericDType.add]
        rw [← Int.natCast_ediv, ← Int.natCast_emod, ← Nat.cast_mul, ← Nat.cast_add, Int.toNat_natCast])

private theorem stepStmts_append {c1 c2 : List Stmt} {s s1 s2 : BlockState}
    (h1 : stepStmts c1 s = some s1) (h2 : stepStmts c2 s1 = some s2) :
    stepStmts (c1 ++ c2) s = some s2 := by
  induction c1 generalizing s with
  | nil => rw [stepStmts] at h1; cases h1; exact h2
  | cons st rest ih =>
    rw [List.cons_append, stepStmts]; rw [stepStmts] at h1
    cases hst : stepStmt st s with
    | none => simp [hst] at h1
    | some s' => simp only [hst] at h1 ⊢; exact ih h1

private theorem stmtsFoot_append {c1 c2 : List Stmt} {s s1 : BlockState}
    (h1 : stepStmts c1 s = some s1) :
    stmtsFoot (c1 ++ c2) s = Foot.seq (stmtsFoot c1 s) (stmtsFoot c2 s1) := by
  induction c1 generalizing s with
  | nil => rw [stepStmts] at h1; cases h1; simp [stmtsFoot, Foot.seq]
  | cons st rest ih =>
    rw [List.cons_append, stmtsFoot]; rw [stepStmts] at h1
    cases hst : stepStmt st s with
    | none => simp [hst] at h1
    | some s' =>
      simp only [hst] at h1 ⊢
      rw [stmtsFoot, hst, ih h1]
      simp [Foot.seq, Set.union_assoc]

private theorem d4LoopBody_step (M N_per_chunk stride_m chunkBase pid : Nat)
    (hN : 0 < N_per_chunk) (hpid : pid < M * N_per_chunk) (b : BlockState) :
    stepStmts (d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase)))
      ((d4PreLoop M N_per_chunk stride_m pid (M * N_per_chunk) b).setReg "n" .int [] (Tile.scalar (pid : Int))) =
    some (d4EndState M N_per_chunk stride_m chunkBase pid b) := by
  have hbodySplit : d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase)) =
      let loopB := d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase))
      [loopB[0]!, loopB[1]!, loopB[2]!, loopB[3]!, loopB[4]!,
       loopB[5]!, loopB[6]!, loopB[7]!, loopB[8]!, loopB[9]!] ++
      [loopB[10]!, .forRange "i" 1 2 1 (d4BaseInnerBody.map (shiftLeafStmt (chunkShift chunkBase))),
       loopB[12]!] := by
    rw [d4BaseLoopBody_len]; rfl
  rw [hbodySplit]
  apply stepStmts_append (d4PreLoad0_step M N_per_chunk stride_m chunkBase pid hN hpid b)
  rw [stepStmts_cons (d4Load0_step M N_per_chunk stride_m chunkBase pid b)]
  rw [stepStmts_cons (d4Inner_step M N_per_chunk stride_m chunkBase pid b)]
  rw [stepStmts_cons (d4Store_step M N_per_chunk stride_m chunkBase pid b)]
  rw [stepStmts.nil]

private theorem d4Loop_step (M N_per_chunk stride_m chunkBase pid : Nat)
    (hN : 0 < N_per_chunk) (hpid : pid < M * N_per_chunk) (b : BlockState) :
    stepStmt (shiftTopStmt (chunkShift chunkBase) d4BaseLoopStmt)
      (d4PreLoop M N_per_chunk stride_m pid (M * N_per_chunk) b) =
    some (d4EndState M N_per_chunk stride_m chunkBase pid b) := by
  have hM : 0 < M := by
    rcases Nat.eq_zero_or_pos M with rfl | h
    · simp at hpid
    · exact h
  have hnpidNe : M * N_per_chunk ≠ 0 := Nat.ne_of_gt (Nat.mul_pos hM hN)
  have hdef : ∃ a1 a2 a3,
      shiftTopStmt (chunkShift chunkBase) d4BaseLoopStmt =
        .forRangeInt "n" a1 a2 a3 (d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase))) ∧
      evalOp a1 (d4PreLoop M N_per_chunk stride_m pid (M * N_per_chunk) b) = some (Tile.scalar (pid : Int)) ∧
      evalOp a2 (d4PreLoop M N_per_chunk stride_m pid (M * N_per_chunk) b) = some (Tile.scalar ((M * N_per_chunk : Nat) : Int)) ∧
      evalOp a3 (d4PreLoop M N_per_chunk stride_m pid (M * N_per_chunk) b) = some (Tile.scalar (M * N_per_chunk)) := by
    refine ⟨_, _, _, rfl, ?_, ?_, ?_⟩
    · simp [evalOp, d4PreLoop, BlockState.setReg]
    · simp [d4PreLoop, BlockState.setReg]
    · simp [d4PreLoop, BlockState.setReg]
  rcases hdef with ⟨a1, a2, a3, hEq, ha1, ha2, ha3⟩
  rw [hEq, stepForRangeIntAux.forRangeInt_unfold, ha1, ha2, ha3]
  simp only [Option.bind_some, Tile.scalar]
  rw [stepForRangeIntAux.step_lt hnpidNe (by exact_mod_cast hpid)]
  rw [d4LoopBody_step M N_per_chunk stride_m chunkBase pid hN hpid b, Option.bind_some]
  exact stepForRangeIntAux.step_ge hnpidNe (by omega)

set_option maxHeartbeats 800000 in
theorem d4Reduce_stepStmts_general (M N_per_chunk stride_m chunkBase pid : Nat)
    (hN : 0 < N_per_chunk) (hpid : pid < M * N_per_chunk) (b : BlockState)
    (hv : D4ReduceView M N_per_chunk stride_m pid (M * N_per_chunk) b) :
    stepStmts (bodyCode (d4ChunkBody chunkBase)) b =
      some (d4EndState M N_per_chunk stride_m chunkBase pid b) := by
  conv_lhs => rw [← withD4View_eq hv]
  change stepStmts (d4Stmts chunkBase) _ = _
  rw [d4Stmts_eq, d4BaseStmts_len]
  have hsplit : ([d4BaseStmts[0]!, d4BaseStmts[1]!, d4BaseStmts[2]!, d4BaseStmts[3]!,
      d4BaseStmts[4]!, d4BaseLoopStmt].map (shiftTopStmt (chunkShift chunkBase))) =
      ([d4BaseStmts[0]!, d4BaseStmts[1]!, d4BaseStmts[2]!, d4BaseStmts[3]!, d4BaseStmts[4]!].map
        (shiftTopStmt (chunkShift chunkBase))) ++ [shiftTopStmt (chunkShift chunkBase) d4BaseLoopStmt] := rfl
  rw [hsplit]
  apply stepStmts_append (d4PreLoop_step M N_per_chunk stride_m chunkBase pid (M * N_per_chunk) b)
  rw [stepStmts_cons (d4Loop_step M N_per_chunk stride_m chunkBase pid hN hpid b), stepStmts.nil]

private theorem d4PreLoad0_pure (chunkBase : Nat) (s : BlockState) :
    let loopB := d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase))
    stmtsFoot [loopB[0]!, loopB[1]!, loopB[2]!, loopB[3]!, loopB[4]!,
               loopB[5]!, loopB[6]!, loopB[7]!, loopB[8]!, loopB[9]!] s = (∅, ∅) := by
  have hmap : let loopB := d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase))
      [loopB[0]!, loopB[1]!, loopB[2]!, loopB[3]!, loopB[4]!,
       loopB[5]!, loopB[6]!, loopB[7]!, loopB[8]!, loopB[9]!] =
      [d4BaseLoopBody[0]!, d4BaseLoopBody[1]!, d4BaseLoopBody[2]!, d4BaseLoopBody[3]!,
       d4BaseLoopBody[4]!, d4BaseLoopBody[5]!, d4BaseLoopBody[6]!, d4BaseLoopBody[7]!,
       shiftMidStmt (chunkShift chunkBase) d4BaseLoopBody[8]!, d4BaseLoopBody[9]!] := rfl
  dsimp only
  rw [hmap]
  have h8pure : ∀ s0, stmtFoot (shiftMidStmt (chunkShift chunkBase) d4BaseLoopBody[8]!) s0 = (∅, ∅) := by
    intro s0
    by_cases hcb : chunkBase = 0
    · subst hcb; exact foot1_pure _ s0 rfl
    · apply foot1_pure
      change pureOp (Op.ptrAdd _ (if chunkBase = 0 then _ else _) _) = Bool.true
      rw [if_neg hcb]; rfl
  have go : ∀ (st : Stmt) (rest : List Stmt) (s0 : BlockState),
      (∀ t, stmtFoot st t = (∅, ∅)) → (∀ t, stmtsFoot rest t = (∅, ∅)) →
      stmtsFoot (st :: rest) s0 = (∅, ∅) := by
    intro st rest s0 h1 h2
    rw [stmtsFoot, h1]
    cases stepStmt st s0 <;> simp [h2, Foot.seq]
  apply go _ _ _ (fun _ => foot1_pure _ _ rfl); intro _
  apply go _ _ _ (fun _ => foot1_pure _ _ rfl); intro _
  apply go _ _ _ (fun _ => foot1_pure _ _ rfl); intro _
  apply go _ _ _ (fun _ => foot1_pure _ _ rfl); intro _
  apply go _ _ _ (fun _ => foot1_pure _ _ rfl); intro _
  apply go _ _ _ (fun _ => foot1_pure _ _ rfl); intro _
  apply go _ _ _ (fun _ => foot1_pure _ _ rfl); intro _
  apply go _ _ _ (fun _ => foot1_pure _ _ rfl); intro _
  apply go _ _ _ h8pure; intro _
  apply go _ _ _ (fun _ => foot1_pure _ _ rfl); intro _
  simp [stmtsFoot]

set_option maxHeartbeats 800000 in
theorem d4Reduce_foot_general (M N_per_chunk stride_m chunkBase pid : Nat)
    (hN : 0 < N_per_chunk) (hpid : pid < M * N_per_chunk) (b : BlockState)
    (hv : D4ReduceView M N_per_chunk stride_m pid (M * N_per_chunk) b) :
    let m := pid / N_per_chunk
    let c := pid % N_per_chunk
    let col := chunkBase + c
    stmtsFoot (bodyCode (d4ChunkBody chunkBase)) b =
      (({(("grouped_gemm_out_ptr" : RegionName), (m * 2 + 0) * stride_m + col),
         (("grouped_gemm_out_ptr" : RegionName), (m * 2 + 1) * stride_m + col)} : Set BlockCell),
       ({(("symm_reduce_buffer" : RegionName), m * stride_m + col)} : Set BlockCell)) := by
  intro m c col
  have hM : 0 < M := by
    rcases Nat.eq_zero_or_pos M with rfl | h
    · simp at hpid
    · exact h
  have hnpidNe : M * N_per_chunk ≠ 0 := Nat.ne_of_gt (Nat.mul_pos hM hN)
  conv_lhs => rw [← withD4View_eq hv]
  change stmtsFoot (d4Stmts chunkBase) _ = _
  rw [d4Stmts_eq, d4BaseStmts_len]
  have hprePure : ∀ s, stmtsFoot
      ([d4BaseStmts[0]!, d4BaseStmts[1]!, d4BaseStmts[2]!, d4BaseStmts[3]!, d4BaseStmts[4]!].map
        (shiftTopStmt (chunkShift chunkBase))) s = (∅, ∅) := by
    intro s
    have hmap : [d4BaseStmts[0]!, d4BaseStmts[1]!, d4BaseStmts[2]!, d4BaseStmts[3]!, d4BaseStmts[4]!].map
        (shiftTopStmt (chunkShift chunkBase)) =
        [d4BaseStmts[0]!, d4BaseStmts[1]!, d4BaseStmts[2]!, d4BaseStmts[3]!, d4BaseStmts[4]!] := rfl
    rw [hmap]
    have go : ∀ (st : Stmt) (rest : List Stmt) (s0 : BlockState),
        (∀ t, stmtFoot st t = (∅, ∅)) → (∀ t, stmtsFoot rest t = (∅, ∅)) →
        stmtsFoot (st :: rest) s0 = (∅, ∅) := by
      intro st rest s0 h1 h2
      rw [stmtsFoot, h1]
      cases stepStmt st s0 <;> simp [h2, Foot.seq]
    apply go _ _ _ (fun _ => foot1_pure _ _ rfl); intro _
    apply go _ _ _ (fun _ => foot1_pure _ _ rfl); intro _
    apply go _ _ _ (fun _ => foot1_pure _ _ rfl); intro _
    apply go _ _ _ (fun _ => foot1_pure _ _ rfl); intro _
    apply go _ _ _ (fun _ => foot1_pure _ _ rfl); intro _
    simp [stmtsFoot]
  have hsplit : ([d4BaseStmts[0]!, d4BaseStmts[1]!, d4BaseStmts[2]!, d4BaseStmts[3]!,
      d4BaseStmts[4]!, d4BaseLoopStmt].map (shiftTopStmt (chunkShift chunkBase))) =
      ([d4BaseStmts[0]!, d4BaseStmts[1]!, d4BaseStmts[2]!, d4BaseStmts[3]!, d4BaseStmts[4]!].map
        (shiftTopStmt (chunkShift chunkBase))) ++ [shiftTopStmt (chunkShift chunkBase) d4BaseLoopStmt] := rfl
  rw [hsplit, stmtsFoot_append (d4PreLoop_step M N_per_chunk stride_m chunkBase pid (M * N_per_chunk) b),
      hprePure, Foot.seq, Set.empty_union, Set.empty_union]
  rw [stmtsFoot_cons (d4Loop_step M N_per_chunk stride_m chunkBase pid hN hpid b), stmtsFoot,
      Foot.seq, Set.union_empty, Set.union_empty]
  have hloopFoot : stmtFoot (shiftTopStmt (chunkShift chunkBase) d4BaseLoopStmt)
      (d4PreLoop M N_per_chunk stride_m pid (M * N_per_chunk) b) =
      rangeIntFoot "n" (pid : Int) ((M * N_per_chunk : Nat) : Int) (M * N_per_chunk)
        (d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase)))
        (d4PreLoop M N_per_chunk stride_m pid (M * N_per_chunk) b) := by
    have hdef : ∃ a1 a2 a3,
        shiftTopStmt (chunkShift chunkBase) d4BaseLoopStmt =
          .forRangeInt "n" a1 a2 a3 (d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase))) ∧
        pureOp a1 = Bool.true ∧ pureOp a2 = Bool.true ∧ pureOp a3 = Bool.true ∧
        evalOp a1 (d4PreLoop M N_per_chunk stride_m pid (M * N_per_chunk) b) = some (Tile.scalar (pid : Int)) ∧
        evalOp a2 (d4PreLoop M N_per_chunk stride_m pid (M * N_per_chunk) b) = some (Tile.scalar ((M * N_per_chunk : Nat) : Int)) ∧
        evalOp a3 (d4PreLoop M N_per_chunk stride_m pid (M * N_per_chunk) b) = some (Tile.scalar (M * N_per_chunk)) := by
      refine ⟨_, _, _, rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
      · simp [evalOp, d4PreLoop, BlockState.setReg]
      · simp [d4PreLoop, BlockState.setReg]
      · simp [d4PreLoop, BlockState.setReg]
    rcases hdef with ⟨a1, a2, a3, hEq, hp1, hp2, hp3, ha1, ha2, ha3⟩
    rw [hEq, stmtFoot, opReads_of_pureOp a1 hp1, opReads_of_pureOp a2 hp2, opReads_of_pureOp a3 hp3,
        ha1, ha2, ha3]
    simp [Foot.seq]
  rw [hloopFoot]
  unfold rangeIntFoot
  simp only [hnpidNe, ↓reduceIte, show (pid : Int) < ((M * N_per_chunk : Nat) : Int) by exact_mod_cast hpid]
  rw [d4LoopBody_step M N_per_chunk stride_m chunkBase pid hN hpid b]
  dsimp only
  have hnextEmpty : rangeIntFoot "n" ((pid : Int) + (M * N_per_chunk : Nat))
      ((M * N_per_chunk : Nat) : Int) (M * N_per_chunk)
      (d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase)))
      (d4EndState M N_per_chunk stride_m chunkBase pid b) = (∅, ∅) := by
    unfold rangeIntFoot
    have hge : ¬ ((pid : Int) + (M * N_per_chunk : Nat) < ((M * N_per_chunk : Nat) : Int)) := by omega
    simp only [hnpidNe, ↓reduceIte, hge]
  rw [hnextEmpty, Foot.seq, Set.union_empty, Set.union_empty]
  have hbodySplit : d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase)) =
      let loopB := d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase))
      [loopB[0]!, loopB[1]!, loopB[2]!, loopB[3]!, loopB[4]!,
       loopB[5]!, loopB[6]!, loopB[7]!, loopB[8]!, loopB[9]!] ++
      [loopB[10]!, .forRange "i" 1 2 1 (d4BaseInnerBody.map (shiftLeafStmt (chunkShift chunkBase))),
       loopB[12]!] := by
    rw [d4BaseLoopBody_len]; rfl
  rw [hbodySplit, stmtsFoot_append (d4PreLoad0_step M N_per_chunk stride_m chunkBase pid hN hpid b),
      d4PreLoad0_pure, Foot.seq, Set.empty_union, Set.empty_union]
  rw [stmtsFoot_cons (d4Load0_step M N_per_chunk stride_m chunkBase pid b)]
  rw [stmtsFoot_cons (d4Inner_step M N_per_chunk stride_m chunkBase pid b)]
  rw [stmtsFoot_cons (d4Store_step M N_per_chunk stride_m chunkBase pid b)]
  rw [stmtsFoot]
  have hfootLoad0 : stmtFoot ((d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase)))[10]!)
      (d4PreLoad0 M N_per_chunk stride_m chunkBase pid b) =
      ({(("grouped_gemm_out_ptr" : RegionName), chunkBase + (m * stride_m * 2 + c))}, ∅) :=
    foot1_load11_mask rfl rfl rfl
      (by simp [d4PreLoad0, BlockState.setReg, m, c])
      (by simp [d4PreLoad0, BlockState.setReg])
  have hfootInner : stmtFoot (.forRange "i" 1 2 1 (d4BaseInnerBody.map (shiftLeafStmt (chunkShift chunkBase))))
      (d4PreInner M N_per_chunk stride_m chunkBase pid b) =
      ({(("grouped_gemm_out_ptr" : RegionName), chunkBase + (m * stride_m * 2 + c) + stride_m)}, ∅) := by
    rw [stmtFoot]
    conv_lhs => unfold rangeFoot
    simp only [show (1 : Nat) ≠ 0 by omega, show (1 : Nat) < 2 by omega, ↓reduceIte]
    have hiLen : d4BaseInnerBody.map (shiftLeafStmt (chunkShift chunkBase)) =
        [d4BaseInnerBody[0]!, d4BaseInnerBody[1]!] := by
      rw [d4BaseInnerBody_len]; rfl
    rw [hiLen]
    have hs1 : stepStmt d4BaseInnerBody[0]!
        ((d4PreInner M N_per_chunk stride_m chunkBase pid b).setReg "i" .nat [] (Tile.scalar 1)) =
        some (((d4PreInner M N_per_chunk stride_m chunkBase pid b).setReg "i" .nat [] (Tile.scalar 1)).setReg "val" .fp16 [1, 1]
          ⟨fun _ => b.readMemAs .fp16 "grouped_gemm_out_ptr" (chunkBase + (m * stride_m * 2 + c) + stride_m)⟩) :=
      step1_11 _ _ .fp16 "val" _ (by
        refine ⟨rfl, ?_⟩
        simp [evalOp, bind, Option.bind, d4PreInner, d4PreLoad0, d4PreLoop, withD4View,
          BlockState.setReg, Tile.bop, Tile.ptrAdd, NumericDType.mul, BlockState.readMemValue,
          BlockState.readMemAs, FloatDType.ofReal, FloatDType.storeValue, Int.toNat_natCast, m, c])
    have hs2 : stepStmt d4BaseInnerBody[1]!
        (((d4PreInner M N_per_chunk stride_m chunkBase pid b).setReg "i" .nat [] (Tile.scalar 1)).setReg "val" .fp16 [1, 1]
          ⟨fun _ => b.readMemAs .fp16 "grouped_gemm_out_ptr" (chunkBase + (m * stride_m * 2 + c) + stride_m)⟩) =
        some (d4AfterInner M N_per_chunk stride_m chunkBase pid b) :=
      step1_11 _ _ .fp16 "reduced_topk" _ (by
        refine ⟨rfl, ?_⟩
        change (evalOp (Op.add NumericDType.fp16 (.consSame (.consSame .nil)) _ _) _).map _ = _
        rw [evalOp_add_fp16_11]
        simp [Option.bind, d4PreInner, BlockState.setReg, Tile.bop, m, c])
    have hbodyI : stepStmts [d4BaseInnerBody[0]!, d4BaseInnerBody[1]!]
        ((d4PreInner M N_per_chunk stride_m chunkBase pid b).setReg "i" .nat [] (Tile.scalar 1)) =
        some (d4AfterInner M N_per_chunk stride_m chunkBase pid b) := by
      rw [stepStmts_cons hs1, stepStmts_cons hs2, stepStmts.nil]
    rw [hbodyI, stmtsFoot_cons hs1, stmtsFoot_cons hs2, stmtsFoot, foot1_pure d4BaseInnerBody[1]! _ rfl]
    dsimp only
    have hdone : rangeFoot "i" (1 + 1) 2 1 [d4BaseInnerBody[0]!, d4BaseInnerBody[1]!]
        (d4AfterInner M N_per_chunk stride_m chunkBase pid b) = (∅, ∅) := by
      unfold rangeFoot; simp
    rw [hdone]
    have hload1 : stmtFoot d4BaseInnerBody[0]!
        ((d4PreInner M N_per_chunk stride_m chunkBase pid b).setReg "i" .nat [] (Tile.scalar 1)) =
        ({(("grouped_gemm_out_ptr" : RegionName), chunkBase + (m * stride_m * 2 + c) + stride_m)}, ∅) :=
      foot1_load11_mask rfl rfl rfl
        (by simp [evalOp, bind, Option.bind, d4PreInner, d4PreLoad0, d4PreLoop,
          withD4View, BlockState.setReg, Tile.bop, Tile.ptrAdd, NumericDType.mul, Int.toNat_natCast, m, c])
        (by simp [d4PreInner, d4PreLoad0, BlockState.setReg])
    rw [hload1]
    simp [Foot.seq]
  have hfootStore : stmtFoot ((d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase)))[12]!)
      (d4AfterInner M N_per_chunk stride_m chunkBase pid b) =
      (∅, {(("symm_reduce_buffer" : RegionName), m * stride_m + c + chunkBase)}) := by
    have h12 : (d4BaseLoopBody.map (shiftMidStmt (chunkShift chunkBase)))[12]! =
        shiftMidStmt (chunkShift chunkBase) d4BaseLoopBody[12]! := rfl
    rw [h12]
    by_cases hcb : chunkBase = 0
    · subst hcb
      exact foot1_store11_region _ _ "symm_reduce_buffer" (m * stride_m + c + 0) (by
        refine ⟨rfl, rfl, rfl, rfl, ?_, ?_⟩
        · simp [evalOp, d4AfterInner, d4PreInner, d4PreLoad0, BlockState.setReg, m, c]
          rw [← Int.natCast_ediv, ← Int.natCast_emod, ← Nat.cast_mul, ← Nat.cast_add, Int.toNat_natCast]
        · simp [d4AfterInner, d4PreInner, d4PreLoad0, BlockState.setReg])
    · have hsh : shiftMidStmt (chunkShift chunkBase) d4BaseLoopBody[12]! =
          match d4BaseLoopBody[12]! with
          | .store d sh (.region r off) v m =>
            match sh, off with
            | _ :: _, off => .store d _ (.region r (.add .nat .scalarR off (.constNat chunkBase))) v m
            | [], off => .store d [] (.region r (.add .nat .nil off (.constNat chunkBase))) v m
          | s => s := by
        simp [shiftMidStmt, shiftLeafStmt, shiftAccess, chunkShift, hcb]; rfl
      rw [hsh]
      exact foot1_store11_region _ _ "symm_reduce_buffer" (m * stride_m + c + chunkBase) (by
        refine ⟨rfl, rfl, rfl, rfl, ?_, ?_⟩
        · simp [evalOp, d4AfterInner, d4PreInner, d4PreLoad0, BlockState.setReg, Tile.bop,
            NumericDType.add, m, c]
          rw [← Int.natCast_ediv, ← Int.natCast_emod, ← Nat.cast_mul, ← Nat.cast_add, Int.toNat_natCast]
        · simp [d4AfterInner, d4PreInner, d4PreLoad0, BlockState.setReg])
  rw [hfootLoad0, hfootInner, hfootStore]
  simp only [Foot.seq, Set.union_empty, Set.empty_union]
  have hi0 : chunkBase + (m * stride_m * 2 + c) = (m * 2 + 0) * stride_m + col := by
    simp only [col]; ring
  have hi1 : chunkBase + (m * stride_m * 2 + c) + stride_m = (m * 2 + 1) * stride_m + col := by
    simp only [col]; ring
  have ho : m * stride_m + c + chunkBase = m * stride_m + col := by
    simp only [col]; ring
  rw [hi1, hi0, ho]
  apply Prod.ext
  · ext x; simp [Set.mem_singleton_iff, Set.mem_insert_iff]; exact or_comm
  · rfl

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
                  | (whnf; arg @4; rw [stepPrefixCode_eq]; tactic => exact $h))))))

/-- `Cursor.prepare` on `(d4ChunkBody chunkBase).start` executes `d4ChunkBody chunkBase`
as a single pure-compute segment with zero synchronization events (`next = none`). -/
theorem d4Reduce_prepare_general (M N_per_chunk stride_m chunkBase : Nat) (r : Fin 2) (pid : Nat)
    (hN : 0 < N_per_chunk) (hpid : pid < M * N_per_chunk) (b : BlockState)
    (hv : D4ReduceView M N_per_chunk stride_m pid (M * N_per_chunk) b) :
    (d4ChunkBody chunkBase).start.prepare (d4ReduceArgs r pid) b =
      some ⟨⟨d4EndState M N_per_chunk stride_m chunkBase pid b, bodyCode (d4ChunkBody chunkBase)⟩, none⟩ := by
  have hstep := d4Reduce_stepStmts_general M N_per_chunk stride_m chunkBase pid hN hpid b hv
  fin_cases r
  all_goals
    conv_lhs => step_code hstep
    rfl

private theorem agentProgramLocal_d4_eq_of_prepare {r : Fin 2} {pid chunkBase : Nat}
    {σ : DistState} {cut : CutResult}
    (hp : (d4ChunkBody chunkBase).start.prepare (d4ReduceArgs r pid) (σ.view (.cta ⟨r.val, [pid]⟩)) = some cut) :
    ((agentProgramLocal (d4ReduceArgs r pid)).segment (d4ChunkBody chunkBase).start).run σ =
      (Segment.ofStmts (.cta ⟨r.val, [pid]⟩) cut.evaluated.code).run σ ∧
    ((agentProgramLocal (d4ReduceArgs r pid)).segment (d4ChunkBody chunkBase).start).reads σ =
      (Segment.ofStmts (.cta ⟨r.val, [pid]⟩) cut.evaluated.code).reads σ ∧
    ((agentProgramLocal (d4ReduceArgs r pid)).segment (d4ChunkBody chunkBase).start).writes σ =
      (Segment.ofStmts (.cta ⟨r.val, [pid]⟩) cut.evaluated.code).writes σ ∧
    (agentProgramLocal (d4ReduceArgs r pid)).next (d4ChunkBody chunkBase).start σ =
      match cut.next with
      | none => .finish
      | some (g, rest) =>
        .emitGroup (g.head.emission (.cta ⟨r.val, [pid]⟩))
          (g.tail.map (·.emission (.cta ⟨r.val, [pid]⟩))) (rest.resume g) := by
  have h1 : ((agentProgramLocal (d4ReduceArgs r pid)).segment (d4ChunkBody chunkBase).start).run σ =
      ((d4ChunkBody chunkBase).start.prepare (d4ReduceArgs r pid) (σ.view (.cta ⟨r.val, [pid]⟩))).bind fun c =>
        (Segment.ofStmts (.cta ⟨r.val, [pid]⟩) c.evaluated.code).run σ := rfl
  have h2 : ((agentProgramLocal (d4ReduceArgs r pid)).segment (d4ChunkBody chunkBase).start).reads σ =
      match (d4ChunkBody chunkBase).start.prepare (d4ReduceArgs r pid) (σ.view (.cta ⟨r.val, [pid]⟩)), some σ with
      | some c, some start => (Segment.ofStmts (.cta ⟨r.val, [pid]⟩) c.evaluated.code).reads start
      | _, _ => ∅ := rfl
  have h3 : ((agentProgramLocal (d4ReduceArgs r pid)).segment (d4ChunkBody chunkBase).start).writes σ =
      match (d4ChunkBody chunkBase).start.prepare (d4ReduceArgs r pid) (σ.view (.cta ⟨r.val, [pid]⟩)), some σ with
      | some c, some start => (Segment.ofStmts (.cta ⟨r.val, [pid]⟩) c.evaluated.code).writes start
      | _, _ => ∅ := rfl
  have h4 : (agentProgramLocal (d4ReduceArgs r pid)).next (d4ChunkBody chunkBase).start σ =
      match ((d4ChunkBody chunkBase).start.prepare (d4ReduceArgs r pid) (σ.view (.cta ⟨r.val, [pid]⟩))).bind (·.next) with
      | none => .finish
      | some (g, rest) =>
        .emitGroup (g.head.emission (.cta ⟨r.val, [pid]⟩))
          (g.tail.map (·.emission (.cta ⟨r.val, [pid]⟩))) (rest.resume g) := rfl
  rw [h1, h2, h3, h4, hp]
  exact ⟨rfl, rfl, rfl, rfl⟩

/-- **Headline Theorem 1 (General Multi-Token Compiled D4 Reduce Segment Execution):**
For arbitrary `M ≥ 1` (`ntokens`), `N_per_chunk ≥ 1`, `stride_m : Nat`, `chunkBase : Nat`,
`r : Fin 2`, and `pid < M * N_per_chunk`, executing D4's compiled `reduceTopkNoBiasBody`
(`d4ChunkBody chunkBase`, literally `VeriTile.Bench.MoeReduceRS.reduceTopkNoBiasBody` at
`chunkBase = 0`) through `agentProgramLocal (d4ReduceArgs r pid)`:
- reads exact expert slots `(m * 2 + 0) * stride_m + col` and `(m * 2 + 1) * stride_m + col`
  of `grouped_gemm_out_ptr` (where `m = pid / N_per_chunk`, `col = chunkBase + pid % N_per_chunk`);
- writes exact output slot `m * stride_m + col` of `symm_reduce_buffer`;
- stores `.of .fp16 (some (fp16ReadReal slot0 + fp16ReadReal slot1))`;
- preserves every untouched memory cell, `SameLocal` for all other agents, `D4ReduceView`
  for this CTA, and `numRanks`;
- and has `next = .finish` (pure compute segment). -/
theorem d4Reduce_segment_general
    (M N_per_chunk stride_m chunkBase : Nat) (r : Fin 2) (pid : Nat)
    (hN : 0 < N_per_chunk) (hpid : pid < M * N_per_chunk) (σ : DistState)
    (hv : D4ReduceView M N_per_chunk stride_m pid (M * N_per_chunk) (σ.view (.cta ⟨r.val, [pid]⟩))) :
    let m := pid / N_per_chunk
    let col := chunkBase + pid % N_per_chunk
    let a0 : Addr := ⟨.global r.val, "grouped_gemm_out_ptr", (m * 2 + 0) * stride_m + col⟩
    let a1 : Addr := ⟨.global r.val, "grouped_gemm_out_ptr", (m * 2 + 1) * stride_m + col⟩
    let aOut : Addr := ⟨.global r.val, "symm_reduce_buffer", m * stride_m + col⟩
    let seg := (agentProgramLocal (d4ReduceArgs r pid)).segment (d4ChunkBody chunkBase).start
    ∃ σ',
      seg.run σ = some σ' ∧
      seg.reads σ = {a0, a1} ∧
      seg.writes σ = {aOut} ∧
      σ'.cell aOut = .of .fp16 (some (fp16ReadReal (σ.cell a0) + fp16ReadReal (σ.cell a1))) ∧
      (∀ q, q ≠ aOut → σ'.cell q = σ.cell q) ∧
      D4ReduceView M N_per_chunk stride_m pid (M * N_per_chunk) (σ'.view (.cta ⟨r.val, [pid]⟩)) ∧
      (∀ a, a ≠ .cta ⟨r.val, [pid]⟩ → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks ∧
      (agentProgramLocal (d4ReduceArgs r pid)).next (d4ChunkBody chunkBase).start σ = .finish := by
  intro m col a0 a1 aOut seg
  have hprep := d4Reduce_prepare_general M N_per_chunk stride_m chunkBase r pid hN hpid _ hv
  obtain ⟨hrunL, hreadsL, hwritesL, hnextL⟩ := agentProgramLocal_d4_eq_of_prepare hprep
  have hstep := d4Reduce_stepStmts_general M N_per_chunk stride_m chunkBase pid hN hpid _ hv
  have hfoot := d4Reduce_foot_general M N_per_chunk stride_m chunkBase pid hN hpid _ hv
  have hseg := Segment.ofStmts_footprintSound_of_cta (a := .cta ⟨r.val, [pid]⟩) (c := ⟨r.val, [pid]⟩) rfl
    (bodyCode (d4ChunkBody chunkBase))
  have hsegRun : (Segment.ofStmts (.cta ⟨r.val, [pid]⟩) (bodyCode (d4ChunkBody chunkBase))).run σ =
      some (σ.setView (.cta ⟨r.val, [pid]⟩) (d4EndState M N_per_chunk stride_m chunkBase pid (σ.view (.cta ⟨r.val, [pid]⟩)))) := by
    rw [Segment.ofStmts_run_view, hstep]; rfl
  have hreads : (Segment.ofStmts (.cta ⟨r.val, [pid]⟩) (bodyCode (d4ChunkBody chunkBase))).reads σ = {a0, a1} := by
    ext q
    simp only [Segment.ofStmts, hfoot, Set.mem_setOf_eq, Set.mem_insert_iff, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨reg, off⟩, hmem, rfl⟩
      rcases hmem with hmem | hmem <;> cases hmem
      · left; exact viewAddr_plain_cta r pid _ _ (Or.inl rfl)
      · right; exact viewAddr_plain_cta r pid _ _ (Or.inl rfl)
    · rintro (rfl | rfl)
      · exact ⟨("grouped_gemm_out_ptr", (m * 2 + 0) * stride_m + col), Or.inl rfl,
          viewAddr_plain_cta r pid _ _ (Or.inl rfl)⟩
      · exact ⟨("grouped_gemm_out_ptr", (m * 2 + 1) * stride_m + col), Or.inr rfl,
          viewAddr_plain_cta r pid _ _ (Or.inl rfl)⟩
  have hwrites : (Segment.ofStmts (.cta ⟨r.val, [pid]⟩) (bodyCode (d4ChunkBody chunkBase))).writes σ = {aOut} := by
    ext q
    simp only [Segment.ofStmts, hfoot, Set.mem_setOf_eq, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨reg, off⟩, hmem, rfl⟩
      cases hmem; exact viewAddr_plain_cta r pid _ _ (Or.inr (Or.inl rfl))
    · rintro rfl
      exact ⟨("symm_reduce_buffer", m * stride_m + col), rfl,
        viewAddr_plain_cta r pid _ _ (Or.inr (Or.inl rfl))⟩
  refine ⟨σ.setView (.cta ⟨r.val, [pid]⟩) (d4EndState M N_per_chunk stride_m chunkBase pid (σ.view (.cta ⟨r.val, [pid]⟩))),
    hrunL.trans hsegRun, hreadsL.trans hreads, hwritesL.trans hwrites, ?_, ?_, ?_,
    fun a hne => DistState.sameLocal_setView_ne σ hne _, rfl, hnextL⟩
  · have haddrOut : ViewName.address (.cta ⟨r.val, [pid]⟩) "symm_reduce_buffer" (m * stride_m + col) = aOut :=
      viewAddr_plain_cta r pid _ _ (Or.inr (Or.inl rfl))
    have haddr0 : ViewName.address (.cta ⟨r.val, [pid]⟩) "grouped_gemm_out_ptr" (chunkBase + (m * stride_m * 2 + pid % N_per_chunk)) = a0 := by
      have hi0 : chunkBase + (m * stride_m * 2 + pid % N_per_chunk) = (m * 2 + 0) * stride_m + col := by ring
      rw [hi0]; exact viewAddr_plain_cta r pid _ _ (Or.inl rfl)
    have haddr1 : ViewName.address (.cta ⟨r.val, [pid]⟩) "grouped_gemm_out_ptr" (chunkBase + (m * stride_m * 2 + pid % N_per_chunk) + stride_m) = a1 := by
      have hi1 : chunkBase + (m * stride_m * 2 + pid % N_per_chunk) + stride_m = (m * 2 + 1) * stride_m + col := by ring
      rw [hi1]; exact viewAddr_plain_cta r pid _ _ (Or.inl rfl)
    have ho : m * stride_m + pid % N_per_chunk + chunkBase = m * stride_m + col := by ring
    rw [← haddrOut, setView_cell_addr_cta, ← ho, d4EndState_mem]
    rw [view_mem_addr_cta, view_mem_addr_cta, haddr0, haddr1]
  · intro q hne
    exact hseg.frame σ _ hsegRun q (by rw [hwrites]; exact hne)
  · rw [DistState.view_setView_after_stepStmts (c := ⟨r.val, [pid]⟩) rfl σ _ hstep]
    exact d4EndState_d4View M N_per_chunk stride_m chunkBase pid _

/-- Raw `agentProgram` agrees identically with `agentProgramLocal` on `d4ChunkBody` when
`σ.numRanks = 2`. -/
theorem d4Reduce_agentProgram_eq_local
    (chunkBase : Nat) (r : Fin 2) (pid : Nat) {σ : DistState} (hnum : σ.numRanks = 2) :
    ((agentProgram (d4ReduceArgs r pid)).segment (d4ChunkBody chunkBase).start).run σ =
      ((agentProgramLocal (d4ReduceArgs r pid)).segment (d4ChunkBody chunkBase).start).run σ ∧
    ((agentProgram (d4ReduceArgs r pid)).segment (d4ChunkBody chunkBase).start).reads σ =
      ((agentProgramLocal (d4ReduceArgs r pid)).segment (d4ChunkBody chunkBase).start).reads σ ∧
    ((agentProgram (d4ReduceArgs r pid)).segment (d4ChunkBody chunkBase).start).writes σ =
      ((agentProgramLocal (d4ReduceArgs r pid)).segment (d4ChunkBody chunkBase).start).writes σ ∧
    (agentProgram (d4ReduceArgs r pid)).next (d4ChunkBody chunkBase).start σ =
      (agentProgramLocal (d4ReduceArgs r pid)).next (d4ChunkBody chunkBase).start σ := by
  have hnr : σ.numRanks = (d4ReduceArgs r pid).numRanks := hnum
  refine ⟨by simp [agentProgram, agentProgramLocal, prepareLocal_eq_prepareIn hnr],
          by simp [agentProgram, agentProgramLocal, prepareLocal_eq_prepareIn hnr],
          by simp [agentProgram, agentProgramLocal, prepareLocal_eq_prepareIn hnr],
          (agentProgramLocal_next_eq_agentProgram hnr).symm⟩

/-! ### Section 5: Exact behavioral equivalence between D4's `reduceTopkNoBiasBody` and D5's compiled local reduction -/

/-- **Headline Theorem 2 (Exact Segment Equivalence: D4 `reduceTopkNoBiasBody` ↔ D5 `ScaledConsumer.localReduce`):**
On D5's scaled chunk parameters (`M = 1`, `N = P`, `stride_m = totalCols P twoChunks`,
`stride_n = 1`, `chunkBase = ch * P`, `TOPK = 2`, `BLOCK_SIZE_M = BLOCK_SIZE_N = 1`),
D4's compiled `VeriTile.Bench.MoeReduceRS.reduceTopkNoBiasBody` (`d4ChunkBody (ch.val * P)`,
literally unmodified `d4ReduceBody` at `ch = 0`) and D5's compiled `arFixedBody` local top-k
reduction cut (`(scaledLaunch P hP twoChunks w).program (cta r p)` at `.inChunk ch .localReduce`)
satisfy:
1. **Exact read footprint equality:** both read `{gemmCell P twoChunks r 0 col, gemmCell P twoChunks r 1 col}`;
2. **Exact write footprint equality:** both write `{reduceCell r col}`;
3. **Exact S3 real value equality (`MemCell.eraseDType`):** for any reals `x0, x1`, D4 stores
   `.of .fp16 (some (x0 + x1))` while D5 stores `.of .bf16 (some (0 + x0 + x1))` = `.of .bf16 (some (x0 + x1))`,
   so `MemCell.eraseDType` of both outputs equals `MemCell.real (x0 + x1)` (`x0 + x1 = 0 + x0 + x1`);
4. **Exact frame preservation:** every cell outside `{reduceCell r col}` is untouched by both segments.

**Dtype-erased S3 boundary:** D4 accumulates in `.fp16` without an initial zero while D5
accumulates in `.real` (modeling `fp32`) from `0` and narrows to `.bf16` on store. Under S3
(`MemCell.eraseDType`) both compute the exact real sum `x0 + x1`; no hardware FP rounding
equivalence is claimed. -/
theorem d4_eq_d5_localReduce_segment
    (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks))
    (σ τ : DistState) (x0 x1 : ℝ)
    (hD4 : D4ReduceView 1 P (totalCols P twoChunks) p.val P (σ.view (cta r p)))
    (hD5 : CoreView P twoChunks r p ch.val (τ.view (cta r p)))
    (hσ0 : σ.cell (gemmCell P twoChunks r.val 0 (ch.val * P + p.val)) = .of .fp16 (some x0))
    (hσ1 : σ.cell (gemmCell P twoChunks r.val 1 (ch.val * P + p.val)) = .of .fp16 (some x1))
    (hτ0 : τ.cell (gemmCell P twoChunks r.val 0 (ch.val * P + p.val)) = .of .bf16 (some x0))
    (hτ1 : τ.cell (gemmCell P twoChunks r.val 1 (ch.val * P + p.val)) = .of .bf16 (some x1)) :
    let d4Seg := (agentProgramLocal (d4ReduceArgs r p.val)).segment (d4ChunkBody (ch.val * P)).start
    let d5Seg := ((scaledLaunch P hP twoChunks w).program (cta r p)).segment (.inChunk ch .localReduce)
    let col := ch.val * P + p.val
    d4Seg.reads σ = d5Seg.reads τ ∧
    d4Seg.reads σ = {gemmCell P twoChunks r.val 0 col, gemmCell P twoChunks r.val 1 col} ∧
    d4Seg.writes σ = d5Seg.writes τ ∧
    d4Seg.writes σ = {reduceCell r.val col} ∧
    ∃ σ' τ',
      d4Seg.run σ = some σ' ∧
      d5Seg.run τ = some τ' ∧
      σ'.cell (reduceCell r.val col) = .of .fp16 (some (x0 + x1)) ∧
      τ'.cell (reduceCell r.val col) = .of .bf16 (some (x0 + x1)) ∧
      MemCell.eraseDType (σ'.cell (reduceCell r.val col)) =
        MemCell.eraseDType (τ'.cell (reduceCell r.val col)) ∧
      MemCell.eraseDType (σ'.cell (reduceCell r.val col)) = MemCell.real (x0 + x1) ∧
      x0 + x1 = 0 + x0 + x1 ∧
      (∀ q, q ≠ reduceCell r.val col → σ'.cell q = σ.cell q ∧ τ'.cell q = τ.cell q) := by
  intro d4Seg d5Seg col
  have hpid : p.val < 1 * P := by simp [p.isLt]
  have hdiv : p.val / P = 0 := Nat.div_eq_of_lt p.isLt
  have hmod : p.val % P = p.val := Nat.mod_eq_of_lt p.isLt
  have hD4' : D4ReduceView 1 P (totalCols P twoChunks) p.val (1 * P) (σ.view (.cta ⟨r.val, [p.val]⟩)) := by
    simpa [cta] using hD4
  obtain ⟨σ', hrun4, hreads4, hwrites4, hval4, hframe4, _, _, _, _⟩ :=
    d4Reduce_segment_general 1 P (totalCols P twoChunks) (ch.val * P) r p.val hP hpid σ hD4'
  obtain ⟨τ', hrun5, hreads5, hwrites5, _, hval5, hframe5, _, _⟩ :=
    scaled_cut_segment_localReduce (hP := hP) (w := w) hD5 hτ0 hτ1
  have hreads4' : d4Seg.reads σ = {gemmCell P twoChunks r.val 0 col, gemmCell P twoChunks r.val 1 col} := by
    simpa [d4Seg, hdiv, hmod, gemmCell, col] using hreads4
  have hwrites4' : d4Seg.writes σ = {reduceCell r.val col} := by
    simpa [d4Seg, hdiv, hmod, reduceCell, col] using hwrites4
  have hval4' : σ'.cell (reduceCell r.val col) = .of .fp16 (some (x0 + x1)) := by
    have hv := hval4
    simp only [hdiv, hmod, Nat.zero_mul, Nat.zero_add, Nat.one_mul] at hv
    have h0' : σ.cell ⟨.global r.val, "grouped_gemm_out_ptr", ch.val * P + p.val⟩ = .of .fp16 (some x0) := by
      simpa [gemmCell] using hσ0
    have h1' : σ.cell ⟨.global r.val, "grouped_gemm_out_ptr", totalCols P twoChunks + (ch.val * P + p.val)⟩ = .of .fp16 (some x1) := by
      simpa [gemmCell] using hσ1
    rw [h0', h1', fp16ReadReal_of_fp16, fp16ReadReal_of_fp16] at hv
    simpa [reduceCell, col] using hv
  have hframe4' : ∀ q, q ≠ reduceCell r.val col → σ'.cell q = σ.cell q := by
    simpa [hdiv, hmod, reduceCell, col] using hframe4
  refine ⟨hreads4'.trans hreads5.symm, hreads4', hwrites4'.trans hwrites5.symm, hwrites4',
    σ', τ', hrun4, hrun5, hval4', hval5, ?_, ?_, by ring, fun q hne => ⟨hframe4' q hne, hframe5 q hne⟩⟩
  · rw [hval4', hval5]; rfl
  · rw [hval4']; rfl

/-- Raw `agentProgram` counterpart of `d4_eq_d5_localReduce_segment` when `σ.numRanks = 2`
and `τ.numRanks = 2`. -/
theorem d4_agentProgram_eq_d5_localReduce_segment
    (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks))
    (σ τ : DistState) (x0 x1 : ℝ)
    (hnumσ : σ.numRanks = 2) (hnumτ : τ.numRanks = 2)
    (hD4 : D4ReduceView 1 P (totalCols P twoChunks) p.val P (σ.view (cta r p)))
    (hD5 : CoreView P twoChunks r p ch.val (τ.view (cta r p)))
    (hσ0 : σ.cell (gemmCell P twoChunks r.val 0 (ch.val * P + p.val)) = .of .fp16 (some x0))
    (hσ1 : σ.cell (gemmCell P twoChunks r.val 1 (ch.val * P + p.val)) = .of .fp16 (some x1))
    (hτ0 : τ.cell (gemmCell P twoChunks r.val 0 (ch.val * P + p.val)) = .of .bf16 (some x0))
    (hτ1 : τ.cell (gemmCell P twoChunks r.val 1 (ch.val * P + p.val)) = .of .bf16 (some x1)) :
    let d4Seg := (agentProgram (d4ReduceArgs r p.val)).segment (d4ChunkBody (ch.val * P)).start
    let d5Seg := (agentProgram (scaledArgs P r p)).segment (cursorOf P twoChunks r (.inChunk ch .localReduce))
    let col := ch.val * P + p.val
    d4Seg.reads σ = d5Seg.reads τ ∧
    d4Seg.writes σ = d5Seg.writes τ ∧
    ∃ σ' τ',
      d4Seg.run σ = some σ' ∧
      d5Seg.run τ = some τ' ∧
      MemCell.eraseDType (σ'.cell (reduceCell r.val col)) =
        MemCell.eraseDType (τ'.cell (reduceCell r.val col)) ∧
      MemCell.eraseDType (σ'.cell (reduceCell r.val col)) = MemCell.real (x0 + x1) := by
  have h4 := d4Reduce_agentProgram_eq_local (ch.val * P) r p.val hnumσ
  have h5 := scaled_program_eq_agentProgram_of_guard (P := P) (hP := hP) (twoChunks := twoChunks) (w := w)
    (r := r) (p := p) (pc := .inChunk ch .localReduce) hnumτ rfl hD5
  obtain ⟨hrEq, _, hwEq, _, σ', τ', hrun4, hrun5, _, _, hErEq, hErVal, _, _⟩ :=
    d4_eq_d5_localReduce_segment P hP twoChunks w r p ch σ τ x0 x1 hD4 hD5 hσ0 hσ1 hτ0 hτ1
  exact ⟨by rw [h4.2.1, h5.2.1]; exact hrEq,
         by rw [h4.2.2.1, h5.2.2.1]; exact hwEq,
         σ', τ', by rw [h4.1]; exact hrun4, by rw [h5.1]; exact hrun5, hErEq, hErVal⟩

/-! ### Section 6: Segment-level stride-mismatch negative control -/

/-- **Segment-level Negative Control (Stride Mismatch):**
If the caller supplies `stride_m ≠ totalCols P twoChunks` to D4's `reduceTopkNoBiasBody`,
the second expert-slot read misses `gemmCell P twoChunks r 1 col` (reading offset
`stride_m + col` instead of `totalCols P twoChunks + col`), so the read footprint differs
from D5's local reduction and the stored value differs from `x0 + x1` whenever the
wrong-stride cell holds a value `xBad ≠ x1`. -/
theorem d4_stride_mismatch_wrong_slot_and_sum
    (P : Nat) (hP : 0 < P) (twoChunks : Bool) (stride_m : Nat)
    (hBadStride : stride_m ≠ totalCols P twoChunks)
    (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks))
    (σ : DistState) (x0 x1 xBad : ℝ) (hDiff : xBad ≠ x1)
    (hD4 : D4ReduceView 1 P stride_m p.val P (σ.view (cta r p)))
    (hσ0 : σ.cell (gemmCell P twoChunks r.val 0 (ch.val * P + p.val)) = .of .fp16 (some x0))
    (hσBad : σ.cell ⟨.global r.val, "grouped_gemm_out_ptr", stride_m + (ch.val * P + p.val)⟩ = .of .fp16 (some xBad)) :
    let d4Seg := (agentProgramLocal (d4ReduceArgs r p.val)).segment (d4ChunkBody (ch.val * P)).start
    let col := ch.val * P + p.val
    let wrongAddr : Addr := ⟨.global r.val, "grouped_gemm_out_ptr", stride_m + col⟩
    wrongAddr ∈ d4Seg.reads σ ∧
    wrongAddr ≠ gemmCell P twoChunks r.val 1 col ∧
    ∃ σ',
      d4Seg.run σ = some σ' ∧
      σ'.cell (reduceCell r.val col) = .of .fp16 (some (x0 + xBad)) ∧
      σ'.cell (reduceCell r.val col) ≠ .of .fp16 (some (x0 + x1)) := by
  intro d4Seg col wrongAddr
  have hpid : p.val < 1 * P := by simp [p.isLt]
  have hdiv : p.val / P = 0 := Nat.div_eq_of_lt p.isLt
  have hmod : p.val % P = p.val := Nat.mod_eq_of_lt p.isLt
  have hD4' : D4ReduceView 1 P stride_m p.val (1 * P) (σ.view (.cta ⟨r.val, [p.val]⟩)) := by
    simpa [cta] using hD4
  obtain ⟨σ', hrun, hreads, _, hval, _, _, _, _, _⟩ :=
    d4Reduce_segment_general 1 P stride_m (ch.val * P) r p.val hP hpid σ hD4'
  have hmem : wrongAddr ∈ d4Seg.reads σ := by
    rw [hreads]; simp [hdiv, hmod, wrongAddr, col]
  have hneAddr : wrongAddr ≠ gemmCell P twoChunks r.val 1 col := by
    intro h
    have hoff : stride_m + col = 1 * totalCols P twoChunks + col := congrArg Addr.offset h
    omega
  have hval' : σ'.cell (reduceCell r.val col) = .of .fp16 (some (x0 + xBad)) := by
    have hv := hval
    simp only [hdiv, hmod, Nat.zero_mul, Nat.zero_add, Nat.one_mul] at hv
    have h0' : σ.cell ⟨.global r.val, "grouped_gemm_out_ptr", ch.val * P + p.val⟩ = .of .fp16 (some x0) := by
      simpa [gemmCell] using hσ0
    rw [h0', hσBad, fp16ReadReal_of_fp16, fp16ReadReal_of_fp16] at hv
    simpa [reduceCell, col] using hv
  refine ⟨hmem, hneAddr, σ', hrun, hval', ?_⟩
  rw [hval']
  intro hEq
  have h1 : (some (x0 + xBad) : TileCarrier .fp16) = some (x0 + x1) := by
    have hEq' := congrArg (fun c => c.readAs .fp16) hEq
    simp only [MemCell.of, MemCell.readAs, ↓reduceDIte, cast_eq, Option.some.injEq] at hEq'
    exact hEq'
  have h2 : x0 + xBad = x0 + x1 := Option.some.inj h1
  exact hDiff (by linarith)

/-! ### Section 7: Axiom and trust-assumption pins -/

#axiomsClean d4_reference_eq_reduceScatter_sharedSlotSum
#axiomsClean d5_reference_eq_allReduce_sharedSlotSum
#axiomsClean d5_reference_matches_d4_shard
#axiomsClean d4ChunkBody_zero
#axiomsClean d4Reduce_stepStmts_general
#axiomsClean d4Reduce_foot_general
#axiomsClean d4Reduce_prepare_general
#axiomsClean d4Reduce_segment_general
#axiomsClean d4Reduce_agentProgram_eq_local
#axiomsClean d4_eq_d5_localReduce_segment
#axiomsClean d4_agentProgram_eq_d5_localReduce_segment
#axiomsClean d4_stride_mismatch_wrong_slot_and_sum

/--
info: Trust assumptions used by d4_reference_eq_reduceScatter_sharedSlotSum:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_reference_eq_reduceScatter_sharedSlotSum

/--
info: Trust assumptions used by d5_reference_eq_allReduce_sharedSlotSum:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_reference_eq_allReduce_sharedSlotSum

/--
info: Trust assumptions used by d5_reference_matches_d4_shard:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_reference_matches_d4_shard

/--
info: Trust assumptions used by d4Reduce_segment_general:
  none
-/
#guard_msgs in
#print_trust_assumptions d4Reduce_segment_general

/--
info: Trust assumptions used by d4_eq_d5_localReduce_segment:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_eq_d5_localReduce_segment

/--
info: Trust assumptions used by d4_agentProgram_eq_d5_localReduce_segment:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_agentProgram_eq_d5_localReduce_segment

/--
info: Trust assumptions used by d4_stride_mismatch_wrong_slot_and_sum:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_stride_mismatch_wrong_slot_and_sum

end VeriTile.Bench.MoeReduceAR.ReuseReduceSegment
