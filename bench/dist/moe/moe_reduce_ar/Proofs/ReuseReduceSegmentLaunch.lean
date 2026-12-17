import bench.dist.moe.moe_reduce_ar.Proofs.ReuseReduceSegment
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumerProofs
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Composed D5 Consumer Launch Directly Executing D4's `reduceTopkNoBiasBody` (`#1517`, Part 5)

Constructs the unsigned parametric D5 consumer launch
`d5SharedReduceLaunch P hP twoChunks withPreBarrier w` (`P ≥ 1` CTAs per rank,
`N_CHUNKS ∈ {1, 2}`, `N = chunkCount twoChunks * P`, `reach = .global`, zero `CountingEdge`s,
zero `open private`), whose local top-k reduction phase **literally executes** D4's compiled
`VeriTile.Bench.MoeReduceRS.reduceTopkNoBiasBody` (`d4ChunkBody (ch.val * P)` through
`agentProgramLocal (d4ReduceArgs r p.val)`), followed by:
- D5's repaired pre-publish cooperative grid barrier (`barrier_on_this_grid`, phase `2*ch + 1`,
  when `withPreBarrier = true`),
- `pid == 0`'s `topk_done_ptr[ch]` system-scope release store and peer acquire polls,
- post-poll cooperative grid barrier (`barrier_on_this_grid`, phase `2*ch + 2`), and
- FP16 cross-rank allreduce reading peer `symm_reduce_buffer` cells written by D4's
  `reduceTopkNoBiasBody` and storing into `symm_output_buffer`.

Proves for arbitrary `P ≥ 1`, `twoChunks : Bool`, and `w : CellWrites`:
- `d5SharedReduce_sound`: unconditional 7-field `SoundLaunch` (including M2 `RosterDiscipline`);
- `d5SharedReduce_drf`: zero-`CountingEdge` all-schedules `DRF`;
- `d5SharedReduce_no_fault`: `∀ sched final, Run ... final → ¬ Fault ... final`;
- `d5SharedReduce_safe`: `Safe`;
- `d5SharedReduce_can_complete_from_every_prefix` and `d5SharedReduce_completes`;
- `d5SharedReduce_implements_all`: `ImplementsAll` against signed S7.3 `Reference.output`,
  exact `symm_reduce_buffer` readback, and exterior frame preservation.

Also proves two load-bearing must-fail negative controls on the exact same launch family:
1. `d5SharedReduce_no_preBarrier_not_drf`: setting `withPreBarrier = false` (omitting the
   pre-publish grid barrier after D4's `reduceTopkNoBiasBody`) from any `SharedValidInit`
   state (`P ≥ 2`) exhibits a reachable `DataRace` on `reduceCell 0 1` (`¬ DRF`).
2. `d5SharedReduce_stride_mismatch_not_implements_all`: supplying a mismatched `stride_m`
   register (`stride_m ≠ totalCols P twoChunks`) to the exact same repaired launch
   `d5SharedReduceLaunch P hP twoChunks Bool.true w` reaches a completed state with wrong
   `symm_reduce_buffer` and wrong `symm_output_buffer`, refuting `ImplementsAll ... sharedPost`.

Sits **beside** the 11 unchanged signed D5 rows (`228–238`) and 6 unchanged signed D4 rows
(`272–277`). -/

namespace VeriTile.Bench.MoeReduceAR.ReuseReduceSegment

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR
open VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer (gBumpGrid gWaitGrid gridBar)
open VeriTile.Bench.MoeReduceAR.ScaledConsumer
open VeriTile.Bench.MoeReduceRS.RingConsumerCuts (bodyCode)

set_option linter.unusedVariables false

noncomputable section

/-! ### Section 1: Valid initial state, postcondition, and FP16 cross-rank allreduce segment -/

/-- Valid initial state for `d5SharedReduceLaunch` with configurable `stride_m` register
(equals `totalCols P twoChunks` in `SharedValidInit`). -/
def SharedValidInitWithStride (P : Nat) (twoChunks : Bool) (stride_m : Nat)
    (inp : Inputs P twoChunks) (init : DistState) : Prop :=
  init.numRanks = 2 ∧
  (∀ (r : Fin 2) (p : Fin P),
    init.context (cta r p) = ⟨d4InitRegs 1 P stride_m, fun _ _ => 0, fun ax => if ax = 0 then P else 1⟩) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    init.cell (gemmDoneCell r.val ch.val) = .of .nat 1) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    init.cell (topkDoneCell r.val ch.val) = .of .nat 0) ∧
  (∀ (r k : Fin 2) (c : Fin (totalCols P twoChunks)),
    init.cell (gemmCell P twoChunks r.val k.val c.val) = .of .fp16 (some (inp r k c)))

/-- Valid initial state for `d5SharedReduceLaunch` (`stride_m = totalCols P twoChunks`). -/
def SharedValidInit (P : Nat) (twoChunks : Bool) (inp : Inputs P twoChunks) (init : DistState) : Prop :=
  SharedValidInitWithStride P twoChunks (totalCols P twoChunks) inp init

/-- Universal postcondition on every completed schedule of `d5SharedReduceLaunch`:
1. Every `(dst, c)` in `symm_output_buffer` equals signed S7.3 `Reference.output` (`.fp16` carrier);
2. Every `(r, c)` in `symm_reduce_buffer` equals the local top-k sum written by D4's `reduceTopkNoBiasBody`;
3. Every cell outside `ScaledWritten P twoChunks` retains its initial value. -/
def sharedPost (P : Nat) (twoChunks : Bool) (inp : Inputs P twoChunks) (init final : DistState) : Prop :=
  (∀ (dst : Fin 2) (c : Fin (totalCols P twoChunks)),
    final.cell (outCell dst.val c.val) = .of .fp16 (some (expectedOutput inp dst c))) ∧
  (∀ (r : Fin 2) (c : Fin (totalCols P twoChunks)),
    final.cell (reduceCell r.val c.val) = .of .fp16 (some (inp r 0 c + inp r 1 c))) ∧
  (∀ q : Addr, ¬ ScaledWritten P twoChunks q → final.cell q = init.cell q)

/-- Canonical view name of rank `peer`'s `symm_reduce_buffer` from any CTA on rank `r`. -/
def symmReduceView (r peer : Fin 2) : RegionName :=
  ViewName.ofSpace (.cta ⟨r.val, [0]⟩) (.global peer.val) "symm_reduce_buffer"

private theorem viewAddr_symmReduceView {P : Nat} (r peer : Fin 2) (p : Fin P) (off : Nat) :
    ViewName.address (cta r p) (symmReduceView r peer) off = reduceCell peer.val off := by
  have hname : symmReduceView r peer = ViewName.name (cta r p) (reduceCell peer.val off) (ViewName.visible_global ..) := by
    fin_cases r <;> fin_cases peer <;> rfl
  rw [hname]
  exact ViewName.address_name (cta r p) (reduceCell peer.val off) (ViewName.visible_global ..)

private theorem viewAddr_out {P : Nat} (r : Fin 2) (p : Fin P) (off : Nat) :
    ViewName.address (cta r p) "symm_output_buffer" off = outCell r.val off := by
  fin_cases r <;> rfl

/-- Four-statement FP16 cross-rank allreduce segment reading `symm_reduce_buffer[col]`
from ranks `0` and `1` (written by D4's `reduceTopkNoBiasBody`) and storing their sum into
local `symm_output_buffer[col]`. -/
def fp16AllReduceStmts (r : Fin 2) (col : Nat) : List Stmt :=
  [ .assign .fp16 [] "ar_v0" (.load .fp16 (.region (symmReduceView r 0) (.constNat col)) .none .zero),
    .assign .fp16 [] "ar_v1" (.load .fp16 (.region (symmReduceView r 1) (.constNat col)) .none .zero),
    .assign .fp16 [] "ar_sum" (.add .fp16 .nil (.ref .fp16 [] "ar_v0") (.ref .fp16 [] "ar_v1")),
    .store .fp16 [] (.region "symm_output_buffer" (.constNat col)) (.ref .fp16 [] "ar_sum") .none ]

private theorem evalOp_constNat_scalar (n : Nat) (b : BlockState) :
    evalOp (.constNat n) b = some (Tile.scalar n) := by
  unfold evalOp; rfl

private theorem evalOp_ref_scalar (dt : TileDType) (nm : RegName) (b : BlockState) :
    evalOp (.ref dt [] nm) b = b.regs dt [] nm := by
  unfold evalOp; rfl

private theorem evalOp_load_fp16_scalar (reg : RegionName) (col : Nat) (b : BlockState) :
    evalOp (.load .fp16 (.region reg (.constNat col)) .none .zero) b =
      some (Tile.scalar (b.readMemAs .fp16 reg col)) := by
  unfold evalOp
  simp only [evalOp_constNat_scalar, Region.cast, BlockState.readMemValue]
  rfl

private theorem evalOp_add_fp16_scalar (n1 n2 : RegName) (v1 v2 : TileCarrier .fp16) (b : BlockState)
    (h1 : b.regs .fp16 [] n1 = some (Tile.scalar v1))
    (h2 : b.regs .fp16 [] n2 = some (Tile.scalar v2)) :
    evalOp (.add .fp16 .nil (.ref .fp16 [] n1) (.ref .fp16 [] n2)) b =
      some (Tile.scalar (NumericDType.fp16.add v1 v2)) := by
  unfold evalOp
  rw [evalOp_ref_scalar, evalOp_ref_scalar, h1, h2]
  rfl

private theorem stepStmt_assign_scalar {dt : TileDType} (nm : RegName) (op : Op dt []) (b : BlockState)
    (v : TileCarrier dt) (h : evalOp op b = some (Tile.scalar v)) :
    stepStmt (.assign dt [] nm op) b = some (b.setReg nm dt [] (Tile.scalar v)) := by
  unfold stepStmt; rw [h]; rfl

private theorem stepStmt_store_fp16_scalar (reg : RegionName) (col : Nat) (nm : RegName)
    (v : TileCarrier .fp16) (b : BlockState)
    (hv : b.regs .fp16 [] nm = some (Tile.scalar v)) :
    stepStmt (.store .fp16 [] (.region reg (.constNat col)) (.ref .fp16 [] nm) .none) b =
      some (b.writeMemTyped .fp16 reg col v) := by
  unfold stepStmt
  rw [evalOp_ref_scalar, hv]
  simp only [Bind.bind, Option.bind, evalOp_constNat_scalar, TileShape.allIndices, List.foldl_cons,
    List.foldl_nil, ↓reduceIte, Region.cast, Tile.scalar]

private theorem stepStmts_cons_eq {st : Stmt} {rest : List Stmt} {s s1 : BlockState}
    (h : stepStmt st s = some s1) :
    stepStmts (st :: rest) s = stepStmts rest s1 := by
  simp [stepStmts, h]

private theorem stmtsFoot_cons_eq {st : Stmt} {rest : List Stmt} {s s1 : BlockState}
    (h : stepStmt st s = some s1) :
    stmtsFoot (st :: rest) s = Foot.seq (stmtFoot st s) (stmtsFoot rest s1) := by
  simp [stmtsFoot, h]

private theorem fp16AllReduce_step (r : Fin 2) (col : Nat) (b : BlockState) :
    let v0 : TileCarrier .fp16 := b.readMemAs .fp16 (symmReduceView r 0) col
    let v1 : TileCarrier .fp16 := b.readMemAs .fp16 (symmReduceView r 1) col
    let s1 := b.setReg "ar_v0" .fp16 [] (Tile.scalar v0)
    let s2 := s1.setReg "ar_v1" .fp16 [] (Tile.scalar v1)
    let s3 := s2.setReg "ar_sum" .fp16 [] (Tile.scalar (NumericDType.fp16.add v0 v1))
    stepStmts (fp16AllReduceStmts r col) b =
      some (s3.writeMemTyped .fp16 "symm_output_buffer" col (NumericDType.fp16.add v0 v1)) := by
  intro v0 v1 s1 s2 s3
  have h1 := stepStmt_assign_scalar (dt := .fp16) "ar_v0" _ b v0 (evalOp_load_fp16_scalar (symmReduceView r 0) col b)
  have h2 := stepStmt_assign_scalar (dt := .fp16) "ar_v1" _ s1 v1 (evalOp_load_fp16_scalar (symmReduceView r 1) col s1)
  have h3 := stepStmt_assign_scalar (dt := .fp16) "ar_sum" _ s2 (NumericDType.fp16.add v0 v1)
    (evalOp_add_fp16_scalar "ar_v0" "ar_v1" v0 v1 s2 (by simp [s2, s1, BlockState.setReg]) (by simp [s2, BlockState.setReg]))
  have h4 := stepStmt_store_fp16_scalar "symm_output_buffer" col "ar_sum" (NumericDType.fp16.add v0 v1) s3
    (by simp [s3, BlockState.setReg])
  unfold fp16AllReduceStmts
  rw [stepStmts_cons_eq h1, stepStmts_cons_eq h2, stepStmts_cons_eq h3, stepStmts_cons_eq h4]
  simp

private theorem fp16AllReduce_foot (r : Fin 2) (col : Nat) (b : BlockState) :
    stmtsFoot (fp16AllReduceStmts r col) b =
      (({(symmReduceView r 0, col), (symmReduceView r 1, col)} : Set (RegionName × Nat)),
       ({(("symm_output_buffer" : RegionName), col)} : Set (RegionName × Nat))) := by
  let v0 : TileCarrier .fp16 := b.readMemAs .fp16 (symmReduceView r 0) col
  let v1 : TileCarrier .fp16 := b.readMemAs .fp16 (symmReduceView r 1) col
  let s1 := b.setReg "ar_v0" .fp16 [] (Tile.scalar v0)
  let s2 := s1.setReg "ar_v1" .fp16 [] (Tile.scalar v1)
  let s3 := s2.setReg "ar_sum" .fp16 [] (Tile.scalar (NumericDType.fp16.add v0 v1))
  have h1 := stepStmt_assign_scalar (dt := .fp16) "ar_v0" _ b v0 (evalOp_load_fp16_scalar (symmReduceView r 0) col b)
  have h2 := stepStmt_assign_scalar (dt := .fp16) "ar_v1" _ s1 v1 (evalOp_load_fp16_scalar (symmReduceView r 1) col s1)
  have h3 := stepStmt_assign_scalar (dt := .fp16) "ar_sum" _ s2 (NumericDType.fp16.add v0 v1)
    (evalOp_add_fp16_scalar "ar_v0" "ar_v1" v0 v1 s2 (by simp [s2, s1, BlockState.setReg]) (by simp [s2, BlockState.setReg]))
  have h4 := stepStmt_store_fp16_scalar "symm_output_buffer" col "ar_sum" (NumericDType.fp16.add v0 v1) s3
    (by simp [s3, BlockState.setReg])
  have hfLoad : ∀ (reg : RegionName) (nm : RegName) (st : BlockState),
      stmtFoot (.assign .fp16 [] nm (.load .fp16 (.region reg (.constNat col)) .none .zero)) st =
        (({(reg, col)} : Set (RegionName × Nat)), ∅) := by
    intro reg nm st
    apply Prod.ext
    · ext ⟨rg, off⟩
      simp only [stmtFoot, opReads, accessCells, MaskOpt.Active,
        evalOp_constNat_scalar, Region.cast, Tile.scalar, Option.some.injEq, exists_eq_left',
        Set.empty_union, Set.mem_setOf_eq, Set.mem_singleton_iff, Prod.mk.injEq,
        exists_const, true_and]
    · simp [stmtFoot]
  have hf1 := hfLoad (symmReduceView r 0) "ar_v0" b
  have hf2 := hfLoad (symmReduceView r 1) "ar_v1" s1
  have hf3 : stmtFoot (.assign .fp16 [] "ar_sum" (.add .fp16 .nil (.ref .fp16 [] "ar_v0") (.ref .fp16 [] "ar_v1"))) s2 =
      (∅, ∅) := by
    simp [stmtFoot, opReads]
  have hf4 : stmtFoot (.store .fp16 [] (.region "symm_output_buffer" (.constNat col)) (.ref .fp16 [] "ar_sum") .none) s3 =
      (∅, ({(("symm_output_buffer" : RegionName), col)} : Set (RegionName × Nat))) := by
    apply Prod.ext
    · ext x; simp [stmtFoot, opReads, memReads, maskReads]
    · ext ⟨rg, off⟩
      simp only [stmtFoot, accessCells, MaskOpt.Active, evalOp_constNat_scalar, Region.cast,
        Tile.scalar, Option.some.injEq, exists_eq_left', Set.mem_setOf_eq, Set.mem_singleton_iff,
        Prod.mk.injEq, exists_const, true_and]
  unfold fp16AllReduceStmts
  rw [stmtsFoot_cons_eq h1, hf1, stmtsFoot_cons_eq h2, hf2, stmtsFoot_cons_eq h3, hf3,
      stmtsFoot_cons_eq h4, hf4]
  simp only [stmtsFoot, Foot.seq, Set.union_empty, Set.empty_union]
  apply Prod.ext
  · ext x; simp [Set.mem_singleton_iff, Set.mem_insert_iff]; tauto
  · rfl

private theorem fp16AllReduce_segment {P : Nat} (r : Fin 2) (p : Fin P) (col : Nat) (σ : DistState)
    {sm : Nat} (hv : D4ReduceView 1 P sm p.val P (σ.view (cta r p))) :
    let seg := Segment.ofStmts (cta r p) (fp16AllReduceStmts r col)
    ∃ σ',
      seg.run σ = some σ' ∧
      seg.reads σ = {reduceCell 0 col, reduceCell 1 col} ∧
      seg.writes σ = {outCell r.val col} ∧
      σ'.cell (outCell r.val col) =
        .of .fp16 (some (fp16ReadReal (σ.cell (reduceCell 0 col)) + fp16ReadReal (σ.cell (reduceCell 1 col)))) ∧
      (∀ q, q ≠ outCell r.val col → σ'.cell q = σ.cell q) ∧
      D4ReduceView 1 P sm p.val P (σ'.view (cta r p)) ∧
      (∀ a, a ≠ cta r p → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  intro seg
  let v0 : TileCarrier .fp16 := (σ.view (cta r p)).readMemAs .fp16 (symmReduceView r 0) col
  let v1 : TileCarrier .fp16 := (σ.view (cta r p)).readMemAs .fp16 (symmReduceView r 1) col
  let b3 := (((σ.view (cta r p)).setReg "ar_v0" .fp16 [] (Tile.scalar v0)).setReg "ar_v1" .fp16 [] (Tile.scalar v1)).setReg
    "ar_sum" .fp16 [] (Tile.scalar (NumericDType.fp16.add v0 v1))
  let bOut := b3.writeMemTyped .fp16 "symm_output_buffer" col (NumericDType.fp16.add v0 v1)
  have hstep : stepStmts (fp16AllReduceStmts r col) (σ.view (cta r p)) = some bOut :=
    fp16AllReduce_step r col (σ.view (cta r p))
  have hfoot := fp16AllReduce_foot r col (σ.view (cta r p))
  have hseg := Segment.ofStmts_footprintSound_of_cta (a := cta r p) (c := ⟨r.val, [p.val]⟩) rfl (fp16AllReduceStmts r col)
  have hrun : seg.run σ = some (σ.setView (cta r p) bOut) := by
    rw [Segment.ofStmts_run_view, hstep]; rfl
  have hreads : seg.reads σ = {reduceCell 0 col, reduceCell 1 col} := by
    ext q
    simp only [seg, Segment.ofStmts, hfoot, Set.mem_setOf_eq, Set.mem_insert_iff, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨reg, off⟩, hmem, rfl⟩
      rcases hmem with hmem | hmem <;> cases hmem
      · left; exact viewAddr_symmReduceView r 0 p col
      · right; exact viewAddr_symmReduceView r 1 p col
    · rintro (rfl | rfl)
      · exact ⟨(symmReduceView r 0, col), Or.inl rfl, viewAddr_symmReduceView r 0 p col⟩
      · exact ⟨(symmReduceView r 1, col), Or.inr rfl, viewAddr_symmReduceView r 1 p col⟩
  have hwrites : seg.writes σ = {outCell r.val col} := by
    ext q
    simp only [seg, Segment.ofStmts, hfoot, Set.mem_setOf_eq, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨reg, off⟩, hmem, rfl⟩; cases hmem; exact viewAddr_out r p col
    · rintro rfl; exact ⟨("symm_output_buffer", col), rfl, viewAddr_out r p col⟩
  refine ⟨_, hrun, hreads, hwrites, ?_, ?_, ?_, fun a hne => DistState.sameLocal_setView_ne σ hne _, rfl⟩
  · have haddrOut : ViewName.address (cta r p) "symm_output_buffer" col = outCell r.val col := viewAddr_out r p col
    have hha : (cta r p).cta? = some ⟨r.val, [p.val]⟩ := rfl
    have hm0 : (σ.view (cta r p)).mem (symmReduceView r 0) col = σ.cell (reduceCell 0 col) := by
      have h1 := DistState.subView_mem_visible σ hha (ViewName.address (cta r p) (symmReduceView r 0) col) (ViewName.visible_address ..)
      rw [ViewName.name_address, viewAddr_symmReduceView] at h1
      exact h1
    have hm1 : (σ.view (cta r p)).mem (symmReduceView r 1) col = σ.cell (reduceCell 1 col) := by
      have h1 := DistState.subView_mem_visible σ hha (ViewName.address (cta r p) (symmReduceView r 1) col) (ViewName.visible_address ..)
      rw [ViewName.name_address, viewAddr_symmReduceView] at h1
      exact h1
    rw [← haddrOut, DistState.setView_eq_setSubView,
        DistState.cell_setSubView_of_visible σ hha _ _ (ViewName.visible_address ..), ViewName.name_address]
    simp only [bOut, b3, v0, v1, BlockState.writeMemTyped, BlockState.writeMemAs, readMemAs_fp16_eq,
      fp16_add_some, FloatDType.ofReal, FloatDType.storeValue, FloatDType.ofWithBot, FloatDType.toWithBot,
      ViewName.address, hm0, hm1, and_self, ↓reduceIte]
    rfl
  · intro q hne; exact hseg.frame σ _ hrun q (by rw [hwrites]; exact hne)
  · rw [DistState.view_setView_after_stepStmts (c := ⟨r.val, [p.val]⟩) rfl σ _ hstep]
    rcases hv with ⟨hp, hn, hM, hN, hsm, hsn⟩
    refine ⟨by simpa using hp, by simpa using hn, ?_, ?_, ?_, ?_⟩
    all_goals
      refine ⟨?_, ?_⟩
      · simp only [bOut, b3, BlockState.writeMemTyped_regs, BlockState.setReg]
        first | exact hM.1 | exact hN.1 | exact hsm.1 | exact hsn.1
      · intro dt' sh' hne
        simp only [bOut, b3, BlockState.writeMemTyped_regs, BlockState.setReg]
        first | exact hM.2 dt' sh' hne | exact hN.2 dt' sh' hne | exact hsm.2 dt' sh' hne | exact hsn.2 dt' sh' hne

/-! ### Section 2: Composed D5 launch executing D4's `reduceTopkNoBiasBody` directly -/

/-- Register guard for `d5SharedReduceLaunch`: accepts ANY `stride_m : Nat` so that the
exact same launch executes both the valid `stride_m = totalCols P twoChunks` case and the
mismatched-`stride_m` negative control. -/
def SharedGuard (P : Nat) (p : Fin P) (b : BlockState) : Prop :=
  ∃ stride_m : Nat, D4ReduceView 1 P stride_m p.val P b

theorem sharedGuard_of_sameLocal {P : Nat} {r : Fin 2} {p : Fin P} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal (cta r p) σ₁ σ₂) :
    SharedGuard P p (σ₁.view (cta r p)) ↔ SharedGuard P p (σ₂.view (cta r p)) := by
  constructor
  · rintro ⟨sm, h⟩; exact ⟨sm, (d4ReduceView_of_sameLocal hl).mp h⟩
  · rintro ⟨sm, h⟩; exact ⟨sm, (d4ReduceView_of_sameLocal hl).mpr h⟩

/-- Emission group for `d5SharedReduceLaunch`: identical to `ScaledConsumer.fixedGroup` when
`withPreBarrier = true`, and omits the pre-publish grid barrier after `.localReduce` when
`withPreBarrier = false`. -/
def sharedGroup (P : Nat) (twoChunks : Bool) (withPreBarrier : Bool) (r : Fin 2) (p : Fin P) :
    ScaledPC twoChunks → Option SiteGroup
  | .start => some (gWaitGemmS r 0)
  | .inChunk ch .localReduce =>
    if withPreBarrier then some (gBumpGrid r)
    else if p.val = 0 then some (gStoreTopkS r ch.val)
    else some (gBumpGrid r)
  | .inChunk ch .preWait => some (gWaitGrid r ((2 * ch.val + 1) * P))
  | .inChunk ch .afterPre => if p.val = 0 then some (gStoreTopkS r ch.val) else some (gBumpGrid r)
  | .inChunk ch .poll0 => some (gPollTopkS 0 ch.val)
  | .inChunk ch .poll1 => some (gPollTopkS 1 ch.val)
  | .inChunk _ .postArrive => some (gBumpGrid r)
  | .inChunk ch .postWait =>
    some (gWaitGrid r (if withPreBarrier then (2 * ch.val + 2) * P else (ch.val + 1) * P))
  | .inChunk ch .allreduce =>
    if ch.val + 1 < chunkCount twoChunks then some (gWaitGemmS r (ch.val + 1)) else none

/-- Continuation PC for `d5SharedReduceLaunch`: identical to `ScaledConsumer.fixedCont` when
`withPreBarrier = true`. -/
def sharedCont {P : Nat} {twoChunks : Bool} (withPreBarrier : Bool) (p : Fin P) :
    ScaledPC twoChunks → ScaledPC twoChunks
  | .start => .inChunk ⟨0, by cases twoChunks <;> simp [chunkCount]⟩ .localReduce
  | .inChunk ch .localReduce =>
    if withPreBarrier then .inChunk ch .preWait
    else if p.val = 0 then .inChunk ch .poll0
    else .inChunk ch .postWait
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

theorem sharedGroup_true (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (pc : ScaledPC twoChunks) :
    sharedGroup P twoChunks Bool.true r p pc = fixedGroup P twoChunks r p pc := by
  cases pc with
  | start => rfl
  | inChunk ch st => cases st <;> rfl

theorem sharedCont_true {P : Nat} {twoChunks : Bool} (p : Fin P) (pc : ScaledPC twoChunks) :
    sharedCont Bool.true p pc = fixedCont p pc := by
  cases pc with
  | start => rfl
  | inChunk ch st => cases st <;> rfl

open Classical in
/-- Active-CTA program for `d5SharedReduceLaunch`:
- `.inChunk ch .localReduce` **literally executes** D4's compiled
  `VeriTile.Bench.MoeReduceRS.reduceTopkNoBiasBody` via
  `(agentProgramLocal (d4ReduceArgs r p.val)).segment (d4ChunkBody (ch.val * P)).start`;
- `.inChunk ch .allreduce` executes `Segment.ofStmts (cta r p) (fp16AllReduceStmts r (ch.val * P + p.val))`;
- all other active cuts execute the empty pure segment `Segment.ofStmts (cta r p) []`. -/
def sharedCtaProgram (P : Nat) (twoChunks : Bool) (withPreBarrier : Bool) (r : Fin 2) (p : Fin P) :
    AgentProgram (ScaledPC twoChunks) where
  segment pc :=
    let base : Segment :=
      match pc with
      | .inChunk ch .localReduce =>
        (agentProgramLocal (d4ReduceArgs r p.val)).segment (d4ChunkBody (ch.val * P)).start
      | .inChunk ch .allreduce =>
        Segment.ofStmts (cta r p) (fp16AllReduceStmts r (ch.val * P + p.val))
      | _ => Segment.ofStmts (cta r p) []
    { agent := cta r p
      run := fun σ =>
        if activePC p pc = Bool.true ∧ SharedGuard P p (σ.view (cta r p)) then base.run σ else none
      reads := fun σ =>
        if activePC p pc = Bool.true ∧ SharedGuard P p (σ.view (cta r p)) then base.reads σ else ∅
      writes := fun σ =>
        if activePC p pc = Bool.true ∧ SharedGuard P p (σ.view (cta r p)) then base.writes σ else ∅ }
  next pc σ :=
    if activePC p pc = Bool.true ∧ SharedGuard P p (σ.view (cta r p)) then
      match sharedGroup P twoChunks withPreBarrier r p pc with
      | none => .finish
      | some g => .emitGroup (g.head.emission (cta r p)) [] (fun _ => sharedCont withPreBarrier p pc)
    else .finish

private def sharedIdleProgram {twoChunks : Bool} (a : Agent) : AgentProgram (ScaledPC twoChunks) where
  segment _ := { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next _ _ := .finish

/-- Composed D5 consumer `Dist.Launch` directly reusing D4's compiled `reduceTopkNoBiasBody`
(`moe_utils.py:396-435`) for local top-k reduction at parametric grid width `P ≥ 1` and
`N_CHUNKS ∈ {1, 2}`. -/
def d5SharedReduceLaunch (P : Nat) (hP : 0 < P) (twoChunks : Bool) (withPreBarrier : Bool)
    (w : CellWrites) : Launch (ScaledPC twoChunks) where
  start a :=
    match a with
    | .cta ⟨r, [p]⟩ =>
      if hr : r < 2 then if hp : p < P then some .start else none else none
    | _ => none
  program a :=
    match a with
    | .cta ⟨r, [p]⟩ =>
      if hr : r < 2 then
        if hp : p < P then sharedCtaProgram P twoChunks withPreBarrier ⟨r, hr⟩ ⟨p, hp⟩
        else sharedIdleProgram a
      else sharedIdleProgram a
    | _ => sharedIdleProgram a
  symm := RepairedSourceConsumer.isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  cells := w
  roster c :=
    match c with
    | .rendezvous 0 => some (gridRoster P 0)
    | .rendezvous 2 => some (gridRoster P 1)
    | _ => none

theorem d5SharedReduceLaunch_start_cta (P : Nat) (hP : 0 < P) (twoChunks wp : Bool) (w : CellWrites)
    (r : Fin 2) (p : Fin P) :
    (d5SharedReduceLaunch P hP twoChunks wp w).start (cta r p) = some .start := by
  simp [d5SharedReduceLaunch, cta, p.isLt]; exact Nat.le_of_lt_succ r.isLt

theorem d5SharedReduceLaunch_program_cta (P : Nat) (hP : 0 < P) (twoChunks wp : Bool) (w : CellWrites)
    (r : Fin 2) (p : Fin P) :
    (d5SharedReduceLaunch P hP twoChunks wp w).program (cta r p) =
      sharedCtaProgram P twoChunks wp r p := by
  unfold d5SharedReduceLaunch cta
  dsimp only
  rw [dif_pos r.isLt, dif_pos p.isLt]

theorem d5SharedReduceLaunch_start_iff (P : Nat) (hP : 0 < P) (twoChunks wp : Bool) (w : CellWrites) (a : Agent) :
    ((d5SharedReduceLaunch P hP twoChunks wp w).start a).isSome ↔
      ∃ (r : Fin 2) (p : Fin P), a = cta r p := by
  simpa [d5SharedReduceLaunch, scaledLaunch] using scaledLaunch_start_iff P hP twoChunks w a

/-! ### Section 3: Unconditional 7-field `SoundLaunch` for `d5SharedReduceLaunch` -/

private theorem sharedCtaProgram_localReduce_eq_ofStmts {P : Nat} (hP : 0 < P)
    (r : Fin 2) (p : Fin P) (chBase : Nat) {σ : DistState}
    (hg : SharedGuard P p (σ.view (cta r p))) :
    ((agentProgramLocal (d4ReduceArgs r p.val)).segment (d4ChunkBody chBase).start).run σ =
      (Segment.ofStmts (cta r p) (bodyCode (d4ChunkBody chBase))).run σ ∧
    ((agentProgramLocal (d4ReduceArgs r p.val)).segment (d4ChunkBody chBase).start).reads σ =
      (Segment.ofStmts (cta r p) (bodyCode (d4ChunkBody chBase))).reads σ ∧
    ((agentProgramLocal (d4ReduceArgs r p.val)).segment (d4ChunkBody chBase).start).writes σ =
      (Segment.ofStmts (cta r p) (bodyCode (d4ChunkBody chBase))).writes σ := by
  obtain ⟨sm, hsm⟩ := hg
  have hpid : p.val < 1 * P := by simp [p.isLt]
  have hprep := d4Reduce_prepare_general 1 P sm chBase r p.val hP hpid (σ.view (cta r p)) (by simpa [cta] using hsm)
  have h1 : ((agentProgramLocal (d4ReduceArgs r p.val)).segment (d4ChunkBody chBase).start).run σ =
      ((d4ChunkBody chBase).start.prepare (d4ReduceArgs r p.val) (σ.view (cta r p))).bind fun c =>
        (Segment.ofStmts (cta r p) c.evaluated.code).run σ := rfl
  have h2 : ((agentProgramLocal (d4ReduceArgs r p.val)).segment (d4ChunkBody chBase).start).reads σ =
      match (d4ChunkBody chBase).start.prepare (d4ReduceArgs r p.val) (σ.view (cta r p)), some σ with
      | some c, some start => (Segment.ofStmts (cta r p) c.evaluated.code).reads start
      | _, _ => ∅ := rfl
  have h3 : ((agentProgramLocal (d4ReduceArgs r p.val)).segment (d4ChunkBody chBase).start).writes σ =
      match (d4ChunkBody chBase).start.prepare (d4ReduceArgs r p.val) (σ.view (cta r p)), some σ with
      | some c, some start => (Segment.ofStmts (cta r p) c.evaluated.code).writes start
      | _, _ => ∅ := rfl
  rw [h1, h2, h3, hprep]
  exact ⟨rfl, rfl, rfl⟩

private theorem sharedCtaProgram_footprintSound (P : Nat) (hP : 0 < P) (twoChunks wp : Bool)
    (r : Fin 2) (p : Fin P) (pc : ScaledPC twoChunks) :
    ((sharedCtaProgram P twoChunks wp r p).segment pc).FootprintSound := by
  let code : List Stmt :=
    match pc with
    | .inChunk ch .localReduce => bodyCode (d4ChunkBody (ch.val * P))
    | .inChunk ch .allreduce => fp16AllReduceStmts r (ch.val * P + p.val)
    | _ => []
  have hseg : (Segment.ofStmts (cta r p) code).FootprintSound :=
    Segment.ofStmts_footprintSound_of_cta (a := cta r p) (c := ⟨r.val, [p.val]⟩) rfl code
  have hred : ∀ σ, activePC p pc = Bool.true → SharedGuard P p (σ.view (cta r p)) →
      ((sharedCtaProgram P twoChunks wp r p).segment pc).run σ = (Segment.ofStmts (cta r p) code).run σ ∧
      ((sharedCtaProgram P twoChunks wp r p).segment pc).reads σ = (Segment.ofStmts (cta r p) code).reads σ ∧
      ((sharedCtaProgram P twoChunks wp r p).segment pc).writes σ = (Segment.ofStmts (cta r p) code).writes σ := by
    intro σ hact hg
    simp only [sharedCtaProgram, hact, hg, and_self, ↓reduceIte]
    cases pc with
    | start => exact ⟨rfl, rfl, rfl⟩
    | inChunk ch st =>
      cases st with
      | localReduce => exact sharedCtaProgram_localReduce_eq_ofStmts hP r p (ch.val * P) hg
      | allreduce => exact ⟨rfl, rfl, rfl⟩
      | _ => exact ⟨rfl, rfl, rfl⟩
  constructor
  · intro σ σ' hrun q hnw
    by_cases hg : activePC p pc = Bool.true ∧ SharedGuard P p (σ.view (cta r p))
    · obtain ⟨hr, _, hw⟩ := hred σ hg.1 hg.2
      rw [hr] at hrun; rw [hw] at hnw
      exact hseg.frame σ σ' hrun q hnw
    · simp [sharedCtaProgram, hg] at hrun
  · intro σ σ' hrun
    by_cases hg : activePC p pc = Bool.true ∧ SharedGuard P p (σ.view (cta r p))
    · obtain ⟨hr, _, _⟩ := hred σ hg.1 hg.2
      rw [hr] at hrun
      exact hseg.confined σ σ' hrun
    · simp [sharedCtaProgram, hg] at hrun
  · intro σ₁ σ₂ hag hloc
    have hiff := sharedGuard_of_sameLocal (P := P) (r := r) (p := p) hloc
    by_cases hg : activePC p pc = Bool.true ∧ SharedGuard P p (σ₁.view (cta r p))
    · have hg2 : activePC p pc = Bool.true ∧ SharedGuard P p (σ₂.view (cta r p)) := ⟨hg.1, hiff.mp hg.2⟩
      obtain ⟨h1r, h1rd, h1w⟩ := hred σ₁ hg.1 hg.2
      obtain ⟨h2r, h2rd, h2w⟩ := hred σ₂ hg2.1 hg2.2
      rw [h1rd] at hag
      obtain ⟨hr, hw, hdet⟩ := hseg.reads_determine σ₁ σ₂ hag hloc
      refine ⟨by rw [h1rd, h2rd]; exact hr, by rw [h1w, h2w]; exact hw, ?_⟩
      intro σ₁' hrun₁
      rw [h1r] at hrun₁
      obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
      exact ⟨σ₂', by rw [h2r]; exact hrun₂, by rw [h1w]; exact hagW, hlocW⟩
    · have hg2 : ¬ (activePC p pc = Bool.true ∧ SharedGuard P p (σ₂.view (cta r p))) :=
        fun h => hg ⟨h.1, hiff.mpr h.2⟩
      refine ⟨by simp [sharedCtaProgram, hg, hg2], by simp [sharedCtaProgram, hg, hg2], ?_⟩
      intro σ₁' hrun₁; simp [sharedCtaProgram, hg] at hrun₁

private theorem sharedCtaProgram_nextLocal (P : Nat) (twoChunks wp : Bool) (r : Fin 2) (p : Fin P) :
    (sharedCtaProgram P twoChunks wp r p).NextLocal := by
  intro pc σ τ _ hloc
  have hiff := sharedGuard_of_sameLocal (P := P) (r := r) (p := p) hloc
  by_cases hg : activePC p pc = Bool.true ∧ SharedGuard P p (σ.view (cta r p))
  · have hg2 : activePC p pc = Bool.true ∧ SharedGuard P p (τ.view (cta r p)) := ⟨hg.1, hiff.mp hg.2⟩
    simp [sharedCtaProgram, hg, hg2]
  · have hg2 : ¬ (activePC p pc = Bool.true ∧ SharedGuard P p (τ.view (cta r p))) :=
      fun h => hg ⟨h.1, hiff.mpr h.2⟩
    simp [sharedCtaProgram, hg, hg2]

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

private def ArrProp (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (tr : Trace) :
    ScaledPC twoChunks → Prop
  | .start => Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 0
  | .inChunk ch .localReduce =>
    Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 2 * ch.val ∧
    (ch.val = 0 ∨ (cta r p, .wait (RepairedSourceConsumer.gridBar r) .ge ((2 * ch.val) * P) (.atomic .gpu .acquire)) ∈ tr)
  | .inChunk ch .preWait =>
    Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 2 * ch.val + 1
  | .inChunk ch .afterPre | .inChunk ch .poll0 | .inChunk ch .poll1 | .inChunk ch .postArrive =>
    Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 2 * ch.val + 1 ∧
    (cta r p, .wait (RepairedSourceConsumer.gridBar r) .ge ((2 * ch.val + 1) * P) (.atomic .gpu .acquire)) ∈ tr
  | .inChunk ch .postWait =>
    Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 2 * ch.val + 2
  | .inChunk ch .allreduce =>
    Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 2 * ch.val + 2 ∧
    (cta r p, .wait (RepairedSourceConsumer.gridBar r) .ge ((2 * ch.val + 2) * P) (.atomic .gpu .acquire)) ∈ tr

private theorem arrProp_append_left {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {tr : Trace} {x : Agent × Event} {pc : ScaledPC twoChunks}
    (harr : Trace.arrivals (tr ++ [x]) (cta r p) (RepairedSourceConsumer.gridBar r) =
      Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r))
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

private def SharedUncondInv (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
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
  RosterDiscipline (d5SharedReduceLaunch P hP twoChunks Bool.true w) s.trace

private theorem fireGroup_singleton {Q : Type} {l : Launch Q} {a : Agent} {m final : Machine}
    {e : Emission} {vs} (fg : FireGroup l a m [e] final vs) :
    ∃ mem pending v, Fire l m e mem pending v ∧
      vs = [v] ∧
      final = { mem := mem, history := m.history ++ [.issued a e], pending := pending } := by
  cases fg with
  | cons _ _ _ f rest =>
    cases rest with
    | nil => exact ⟨_, _, _, f, rfl, rfl⟩

private theorem fixedGroup_actor_eq {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {pc : ScaledPC twoChunks} {g : SiteGroup} (hfg : fixedGroup P twoChunks r p pc = some g) :
    (g.head.emission (cta r p)).actor = cta r p := by
  cases pc with
  | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; rfl
  | inChunk c st =>
    cases st with
    | localReduce | postArrive => simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; rfl
    | preWait | postWait => simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; rfl
    | afterPre => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg <;> rfl
    | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; rfl
    | allreduce => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg; rfl

private theorem sharedUncondInv_init (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) (init : DistState) :
    SharedUncondInv P hP twoChunks w ((d5SharedReduceLaunch P hP twoChunks Bool.true w).initial init) := by
  refine ⟨by simp [Launch.initial], fun a ha => ?_, fun r p => ?_, rfl, ?_⟩
  · have hsome : ((d5SharedReduceLaunch P hP twoChunks Bool.true w).start a).isSome := by
      simp only [Launch.initial] at ha
      cases hs : (d5SharedReduceLaunch P hP twoChunks Bool.true w).start a <;> simp [hs] at ha ⊢
    exact (d5SharedReduceLaunch_start_iff P hP twoChunks Bool.true w a).mp hsome
  · simp [Launch.initial, d5SharedReduceLaunch_start_cta, activePC, ArrProp, Trace.arrivals, Machine.trace]
  · intro pre x post h; cases pre <;> simp [Launch.initial, Machine.trace] at h

private theorem sharedUncondInv_step {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {s u : Config (ScaledPC twoChunks)} {ch : Choice}
    (hi : SharedUncondInv P hP twoChunks w s)
    (st : step (d5SharedReduceLaunch P hP twoChunks Bool.true w) s ch u) :
    SharedUncondInv P hP twoChunks w u := by
  rcases hi with ⟨hhist, hdom, hpc, hpend, hrost⟩
  cases st with
  | @segment a pc seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨r, p, rfl⟩ := hdom a (by simp [atPC])
    have hact : activePC p pc = Bool.true ∧ SharedGuard P p (s.mem.view (cta r p)) := by
      rw [d5SharedReduceLaunch_program_cta] at success
      by_contra hnot; simp [sharedCtaProgram, hnot] at success
    have hnx : ((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).next pc s.mem =
        match fixedGroup P twoChunks r p pc with
        | none => .finish
        | some g => .emitGroup (g.head.emission (cta r p)) [] (fun _ => fixedCont p pc) := by
      rw [d5SharedReduceLaunch_program_cta]
      simp [sharedCtaProgram, hact.1, hact.2, sharedGroup_true, sharedCont_true]
    have htr : ({ mem := mem, history := s.history ++ [.segment (cta r p) ((((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment pc).reads s.mem) ((((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment pc).writes s.mem)], pending := s.pending } : Machine).trace = s.trace := by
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
          exact ⟨trivial, fixedGroup_actor_eq hfg, pc, g, hact.1, hfg, rfl, fun _ => rfl, hcur.2⟩
      · simp only [Function.update_of_ne heq]
        simpa [htr] using hpc r' p'
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨r, p, rfl⟩ := hdom a (by simp [atPC])
    have hcur := hpc r p
    rw [atPC] at hcur
    rcases hcur with ⟨rfl, hactA, pc, g, hactPC, hfg, rfl, hkEq, harr⟩
    obtain ⟨mem', pend', v, hf, rfl, rfl⟩ := fireGroup_singleton events
    have hpend' : pend' = [] := by
      cases pc with
      | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; cases hf; exact hpend
      | inChunk c st =>
        cases st with
        | localReduce | postArrive => simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; cases hf; exact hpend
        | preWait | postWait => simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; cases hf; exact hpend
        | afterPre => simp only [fixedGroup] at hfg; split at hfg <;> (cases hfg; cases hf; exact hpend)
        | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; cases hf; exact hpend
        | allreduce => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg; cases hf; exact hpend
    have htr : ({ mem := mem', history := s.history ++ [.issued (cta r p) (g.head.emission (cta r p))], pending := pend' } : Machine).trace =
        s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?, hactA]
    have hrostEq : ∀ r0 : Fin 2,
        (d5SharedReduceLaunch P hP twoChunks Bool.true w).roster (RepairedSourceConsumer.gridBar r0) = some (gridRoster P r0) := by
      intro r0; fin_cases r0 <;> rfl
    have hrost' : RosterDiscipline (d5SharedReduceLaunch P hP twoChunks Bool.true w)
        (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)]) := by
      apply rosterDiscipline_append_one hrost
      intro c hc
      cases pc with
      | start =>
        simp [fixedGroup, gWaitGemmS] at hfg; subst hfg
        exact ⟨fun b hb _ => by simp [SiteEvent.emission, Event.bump?] at hb,
               fun cmp n m members hw _ => by simp [SiteEvent.emission] at hw; rcases hw with ⟨rfl, _⟩; cases hc⟩
      | inChunk ck st =>
        cases st with
        | localReduce =>
          simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
          refine ⟨fun b hb hbc => ?_, fun cmp n m members hw _ => by simp [SiteEvent.emission] at hw⟩
          simp only [SiteEvent.emission, Event.bump?, Option.some.injEq] at hb
          subst hb; subst hbc
          refine ⟨gridRoster P r, .atomic .gpu .release, hrostEq r, gridRoster_nodup P r, rfl,
            cta_mem_gridRoster r p, rfl, ?_⟩
          rcases harr.2 with h0 | hmem
          · exact Or.inl (by simp [harr.1, h0])
          · exact Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using hmem⟩
        | preWait =>
          simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
          refine ⟨fun b hb _ => by simp [SiteEvent.emission, Event.bump?] at hb, fun cmp n m members hw hrm => ?_⟩
          simp only [SiteEvent.emission, Event.wait.injEq] at hw
          rcases hw with ⟨rfl, rfl, rfl, rfl⟩
          have hmemEq : members = gridRoster P r := Option.some.inj (hrm.symm.trans (hrostEq r))
          subst hmemEq
          exact ⟨cta_mem_gridRoster r p, rfl, by rw [harr]; omega, by rw [harr, gridRoster_length]⟩
        | afterPre =>
          simp only [fixedGroup] at hfg
          split at hfg
          · cases hfg
            exact ⟨fun b hb _ => by simp [gStoreTopkS, SiteEvent.emission, Event.bump?] at hb,
                   fun cmp n m members hw _ => by simp [gStoreTopkS, SiteEvent.emission] at hw⟩
          · cases hfg
            refine ⟨fun b hb hbc => ?_, fun cmp n m members hw _ => by simp [gBumpGrid, SiteEvent.emission] at hw⟩
            simp only [gBumpGrid, SiteEvent.emission, Event.bump?, Option.some.injEq] at hb
            subst hb; subst hbc
            exact ⟨gridRoster P r, .atomic .gpu .release, hrostEq r, gridRoster_nodup P r, rfl,
              cta_mem_gridRoster r p, rfl,
              Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using harr.2⟩⟩
        | poll0 | poll1 =>
          simp [fixedGroup, gPollTopkS] at hfg; subst hfg
          exact ⟨fun b hb _ => by simp [SiteEvent.emission, Event.bump?] at hb,
                 fun cmp n m members hw _ => by simp [SiteEvent.emission] at hw; rcases hw with ⟨rfl, _⟩; cases hc⟩
        | postArrive =>
          simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
          refine ⟨fun b hb hbc => ?_, fun cmp n m members hw _ => by simp [SiteEvent.emission] at hw⟩
          simp only [SiteEvent.emission, Event.bump?, Option.some.injEq] at hb
          subst hb; subst hbc
          exact ⟨gridRoster P r, .atomic .gpu .release, hrostEq r, gridRoster_nodup P r, rfl,
            cta_mem_gridRoster r p, rfl,
            Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using harr.2⟩⟩
        | postWait =>
          simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
          refine ⟨fun b hb _ => by simp [SiteEvent.emission, Event.bump?] at hb, fun cmp n m members hw hrm => ?_⟩
          simp only [SiteEvent.emission, Event.wait.injEq] at hw
          rcases hw with ⟨rfl, rfl, rfl, rfl⟩
          have hmemEq : members = gridRoster P r := Option.some.inj (hrm.symm.trans (hrostEq r))
          subst hmemEq
          exact ⟨cta_mem_gridRoster r p, rfl, by rw [harr]; omega, by rw [harr, gridRoster_length]⟩
        | allreduce =>
          simp only [fixedGroup] at hfg
          split at hfg
          · cases hfg
            exact ⟨fun b hb _ => by simp [gWaitGemmS, SiteEvent.emission, Event.bump?] at hb,
                   fun cmp n m members hw _ => by simp [gWaitGemmS, SiteEvent.emission] at hw; rcases hw with ⟨rfl, _⟩; cases hc⟩
          · cases hfg
    refine ⟨?_, ?_, ?_, hpend', by simpa [htr] using hrost'⟩
    · intro x hx
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hhist x hx
      · exact ⟨r, p, rfl, hactA⟩
    · intro b hb
      by_cases hba : b = cta r p
      · subst hba; exact ⟨r, p, rfl⟩
      · simp only [Function.update_of_ne hba] at hb; exact hdom b hb
    · intro r' p'
      rw [htr]
      have harrUpd := trace_arrivals_append_one s.trace (cta r p, (g.head.emission (cta r p)).event) (cta r' p') (RepairedSourceConsumer.gridBar r')
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
        simp only [Function.update_self, hkEq]
        cases pc with
        | start =>
          simp [fixedGroup, gWaitGemmS] at hfg; subst hfg
          refine ⟨rfl, ?_, Or.inl rfl⟩
          dsimp only [ArrProp] at harr ⊢
          rw [harrUpd, harr]; simp [SiteEvent.emission, Event.bump?]
        | inChunk ck st =>
          cases st with
          | localReduce =>
            simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
            exact ⟨rfl, by simpa [ArrProp, SiteEvent.emission, Event.bump?, harr.1] using harrUpd⟩
          | preWait =>
            simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
            refine ⟨rfl, ?_, List.mem_append_right _ (List.mem_singleton.mpr rfl)⟩
            dsimp only [ArrProp] at harr ⊢
            rw [harrUpd, harr]; simp [SiteEvent.emission, Event.bump?]
          | afterPre =>
            simp only [fixedGroup] at hfg
            split at hfg
            · rename_i hp0
              cases hfg
              refine ⟨by simp [fixedCont, hp0, activePC], ?_⟩
              simp only [fixedCont, hp0, ↓reduceIte, ArrProp]
              exact ⟨by rw [harrUpd]; simp [gStoreTopkS, SiteEvent.emission, Event.bump?, harr.1],
                     List.mem_append_left _ harr.2⟩
            · rename_i hp0
              cases hfg
              refine ⟨by simp [fixedCont, hp0, activePC], ?_⟩
              simp only [fixedCont, hp0, ↓reduceIte, ArrProp]
              rw [harrUpd]; simp [gBumpGrid, SiteEvent.emission, Event.bump?, harr.1]
          | poll0 =>
            simp [fixedGroup, gPollTopkS] at hfg; subst hfg
            refine ⟨by simpa [fixedCont, activePC] using hactPC, ?_, List.mem_append_left _ harr.2⟩
            rw [harrUpd]; simp [SiteEvent.emission, Event.bump?, harr.1]
          | poll1 =>
            simp [fixedGroup, gPollTopkS] at hfg; subst hfg
            refine ⟨by simpa [fixedCont, activePC] using hactPC, ?_, List.mem_append_left _ harr.2⟩
            rw [harrUpd]; simp [SiteEvent.emission, Event.bump?, harr.1]
          | postArrive =>
            simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
            exact ⟨rfl, by simpa [ArrProp, SiteEvent.emission, Event.bump?, harr.1] using harrUpd⟩
          | postWait =>
            simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
            refine ⟨rfl, ?_, List.mem_append_right _ (List.mem_singleton.mpr rfl)⟩
            dsimp only [ArrProp] at harr ⊢
            rw [harrUpd, harr]; simp [SiteEvent.emission, Event.bump?]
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
        have harrSame : Trace.arrivals (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)]) (cta r' p') (RepairedSourceConsumer.gridBar r') =
            Trace.arrivals s.trace (cta r' p') (RepairedSourceConsumer.gridBar r') := by
          simp [harrUpd, Ne.symm heq]
        have hother := hpc r' p'
        cases hpc' : s.pc (cta r' p') with
        | none => simp [hpc'] at hother ⊢
        | some cur =>
          rw [hpc'] at hother
          cases cur with
          | ready pc' => exact ⟨hother.1, arrProp_append_left harrSame hother.2⟩
          | waiting h' t' k' =>
            rcases hother with ⟨ht', ha', pc', g', hact', hfg', hh', hk', hrest⟩
            exact ⟨ht', ha', pc', g', hact', hfg', hh', hk', arrProp_append_left harrSame hrest⟩
  | @deliver _ _ _ _ _ outstanding =>
    simp [hpend] at outstanding

private theorem sharedUncondInv_of_run {P : Nat} {hP : 0 < P} {twoChunks : Bool} {w : CellWrites}
    {init : DistState} {sched : Schedule} {f : Config (ScaledPC twoChunks)}
    (run : Run (d5SharedReduceLaunch P hP twoChunks Bool.true w)
      ((d5SharedReduceLaunch P hP twoChunks Bool.true w).initial init) sched f) :
    SharedUncondInv P hP twoChunks w f := by
  have go : ∀ {s t : Config (ScaledPC twoChunks)} {cs},
      Run (d5SharedReduceLaunch P hP twoChunks Bool.true w) s cs t →
      SharedUncondInv P hP twoChunks w s → SharedUncondInv P hP twoChunks w t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun hi => ih (sharedUncondInv_step hi st)
  exact go run (sharedUncondInv_init P hP twoChunks w init)

/-- **Headline Theorem 3 (Unconditional 7-field `SoundLaunch`):**
`d5SharedReduceLaunch P hP twoChunks Bool.true w` satisfies unconditional 7-field `SoundLaunch`
(including M2 `RosterDiscipline` on the single-counter cooperative grid barrier across all
2 or 4 phases) from any initial `DistState`. -/
theorem d5SharedReduce_sound (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) :
    SoundLaunch (d5SharedReduceLaunch P hP twoChunks Bool.true w) where
  localNext a := by
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match pid with
      | [p] =>
        simp only [d5SharedReduceLaunch]
        split
        · split
          · exact sharedCtaProgram_nextLocal P twoChunks Bool.true ⟨r, _⟩ ⟨p, _⟩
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
        simp only [d5SharedReduceLaunch]
        split
        · split
          · exact sharedCtaProgram_footprintSound P hP twoChunks Bool.true ⟨r, _⟩ ⟨p, _⟩ pc
          · exact ⟨(fun _ _ h => nomatch h), (fun _ _ h => nomatch h), (fun _ _ _ _ => ⟨rfl, rfl, fun _ h => nomatch h⟩)⟩
        · exact ⟨(fun _ _ h => nomatch h), (fun _ _ h => nomatch h), (fun _ _ _ _ => ⟨rfl, rfl, fun _ h => nomatch h⟩)⟩
      | [] | _ :: _ :: _ =>
        exact ⟨(fun _ _ h => nomatch h), (fun _ _ h => nomatch h), (fun _ _ _ _ => ⟨rfl, rfl, fun _ h => nomatch h⟩)⟩
    | rank _ | group _ _ | thread _ _ _ =>
      exact ⟨(fun _ _ h => nomatch h), (fun _ _ h => nomatch h), (fun _ _ _ _ => ⟨rfl, rfl, fun _ h => nomatch h⟩)⟩
  pidLength a c hs hcta := by
    obtain ⟨r, p, rfl⟩ := (d5SharedReduceLaunch_start_iff P hP twoChunks Bool.true w a).mp hs
    cases hcta; rfl
  groups a pc s h t k hnext := by
    by_cases hdom : ((d5SharedReduceLaunch P hP twoChunks Bool.true w).start a).isSome
    · obtain ⟨r, p, rfl⟩ := (d5SharedReduceLaunch_start_iff P hP twoChunks Bool.true w a).mp hdom
      rw [d5SharedReduceLaunch_program_cta] at hnext
      by_cases hg : activePC p pc = Bool.true ∧ SharedGuard P p (s.view (cta r p))
      · simp only [sharedCtaProgram, hg, sharedGroup_true] at hnext
        cases hfg : fixedGroup P twoChunks r p pc with
        | none => simp [hfg] at hnext
        | some g =>
          simp only [hfg] at hnext
          cases hnext
          refine ⟨Or.inl rfl, fun x hx => ?_⟩
          rw [List.mem_singleton.mp hx, fixedGroup_actor_eq hfg]
          simp [cta, Agent.within, Agent.cta?]
      · simp [sharedCtaProgram, hg] at hnext
    · have hfin : (d5SharedReduceLaunch P hP twoChunks Bool.true w).program a = sharedIdleProgram a := by
        cases a with
        | cta c =>
          rcases c with ⟨r, pid⟩
          match pid with
          | [p] =>
            by_cases hr : r < 2
            · by_cases hp : p < P
              · exfalso; apply hdom; unfold d5SharedReduceLaunch; dsimp only; rw [dif_pos hr, dif_pos hp]; rfl
              · unfold d5SharedReduceLaunch; dsimp only; rw [dif_pos hr, dif_neg hp]
            · unfold d5SharedReduceLaunch; dsimp only; rw [dif_neg hr]
          | [] | _ :: _ :: _ => rfl
        | rank _ | group _ _ | thread _ _ _ => rfl
      rw [hfin] at hnext; cases hnext
  nestedPath s sched f run x hx y hy a hxa hya := by
    have hhist := (sharedUncondInv_of_run run).1
    obtain ⟨rx, px, hxp, hxo⟩ := hhist x hx
    obtain ⟨ry, py, hyp, hyo⟩ := hhist y hy
    have hxa' : cta rx px = a := Option.some.inj (hxp.symm.trans hxa)
    have hya' : cta ry py = a := Option.some.inj (hyp.symm.trans hya)
    rw [hxo, hyo, hxa', hya', ← hxa']
    exact Or.inl (by simp [cta, Agent.within, Agent.cta?])
  uniqueThreadPath s sched f run x hx _ _ c g t hxo _ _ _ _ _ := by
    obtain ⟨rx, px, _, hxo'⟩ := (sharedUncondInv_of_run run).1 x hx
    rw [hxo] at hxo'; cases hxo'
  rosters s sched f run := (sharedUncondInv_of_run run).2.2.2.2

/-! ### Section 4: Bidirectional lockstep simulation with `ScaledConsumer.scaledLaunch` -/

/-- Effective post-GEMM inputs read by `d4ReduceBody` under arbitrary `stride_m : Nat`:
slot 0 reads `grouped_gemm_out_ptr[c]`, slot 1 reads `grouped_gemm_out_ptr[stride_m + c]`. -/
def effectiveInputs (P : Nat) (twoChunks : Bool) (stride_m : Nat) (init : DistState) :
    Inputs P twoChunks :=
  fun r k c =>
    if k.val = 0 then
      fp16ReadReal (init.cell ⟨.global r.val, "grouped_gemm_out_ptr", c.val⟩)
    else
      fp16ReadReal (init.cell ⟨.global r.val, "grouped_gemm_out_ptr", stride_m + c.val⟩)

private theorem effectiveInputs_eq_inp {P : Nat} {twoChunks : Bool}
    {inp : Inputs P twoChunks} {init : DistState}
    (hv : SharedValidInit P twoChunks inp init) :
    effectiveInputs P twoChunks (totalCols P twoChunks) init = inp := by
  funext r k c
  unfold effectiveInputs
  fin_cases k
  · have h0 := hv.2.2.2.2 r 0 c
    simp only [gemmCell, Fin.val_zero, Nat.zero_mul, Nat.zero_add] at h0
    simp [h0, fp16ReadReal_of_fp16]
  · have h1 := hv.2.2.2.2 r 1 c
    simp only [gemmCell, Fin.val_one, Nat.one_mul] at h1
    simp [h1, fp16ReadReal_of_fp16]

/-- Build the BF16 shadow initial state for `ScaledConsumer.scaledLaunch` from a
`d5SharedReduceLaunch` initial state `init` (retagging `grouped_gemm_out_ptr` via
`effInp` and `symm_reduce_buffer` via `fp16ReadReal`, preserving all flags and exterior cells). -/
def shadowInit (P : Nat) (twoChunks : Bool) (effInp : Inputs P twoChunks) (init : DistState) : DistState where
  numRanks := 2
  context a :=
    match a with
    | .cta ⟨r, [p]⟩ =>
      if r < 2 ∧ p < P then
        ⟨scaledInitRegs P twoChunks r, fun _ _ => 0, fun ax => if ax = 0 then P else 1⟩
      else init.context a
    | _ => init.context a
  cell q :=
    match q with
    | ⟨.global r, ⟨"grouped_gemm_out_ptr"⟩, off⟩ =>
      if hr : r < 2 then
        if h0 : off < totalCols P twoChunks then
          .of .bf16 (some (effInp ⟨r, hr⟩ 0 ⟨off, h0⟩))
        else if h1 : off < 2 * totalCols P twoChunks then
          .of .bf16 (some (effInp ⟨r, hr⟩ 1 ⟨off - totalCols P twoChunks, by omega⟩))
        else init.cell q
      else init.cell q
    | ⟨.global r, ⟨"symm_reduce_buffer"⟩, off⟩ =>
      if r < 2 ∧ off < totalCols P twoChunks then
        .of .bf16 (some (fp16ReadReal (init.cell q)))
      else init.cell q
    | _ => init.cell q

private theorem shadowInit_valid {P : Nat} {twoChunks : Bool} {stride_m : Nat}
    {inp : Inputs P twoChunks} {init : DistState}
    (hv : SharedValidInitWithStride P twoChunks stride_m inp init)
    (effInp : Inputs P twoChunks) :
    ScaledValidInit P twoChunks effInp (shadowInit P twoChunks effInp init) := by
  refine ⟨rfl, fun r p => ?_, fun r ch => ?_, fun r ch => ?_, fun r k c => ?_⟩
  · simp only [shadowInit, cta, r.isLt, p.isLt, and_self, ↓reduceIte]
  · simpa [shadowInit, gemmDoneCell] using hv.2.2.1 r ch
  · simpa [shadowInit, topkDoneCell] using hv.2.2.2.1 r ch
  · fin_cases k
    · simp only [shadowInit, gemmCell, Nat.zero_mul, Nat.zero_add,
        r.isLt, c.isLt, ↓reduceDIte]
      rfl
    · have hnot0 : ¬ (1 * totalCols P twoChunks + c.val < totalCols P twoChunks) := by omega
      have h1 : 1 * totalCols P twoChunks + c.val < 2 * totalCols P twoChunks := by
        have := c.isLt; omega
      simp only [shadowInit, gemmCell, r.isLt, hnot0, h1, ↓reduceDIte]
      have hsub : (⟨1 * totalCols P twoChunks + c.val - totalCols P twoChunks, by omega⟩ : Fin (totalCols P twoChunks)) = c := by
        apply Fin.ext; dsimp only; omega
      rw [hsub]
      rfl

/-- Public helper: establish `D4ReduceView 1 P stride_m p.val P (σ.view (cta r p))` directly from
`σ.context (cta r p)` without unfolding private `DistState.project`. -/
theorem d4ReduceView_of_context {P stride_m : Nat} {r : Fin 2} {p : Fin P} {σ : DistState}
    (hctx : σ.context (cta r p) =
      { regs := d4InitRegs 1 P stride_m, undef := fun _ _ => 0, numPids := fun ax => if ax = 0 then P else 1 }) :
    D4ReduceView 1 P stride_m p.val P (σ.view (cta r p)) := by
  have hvEq : σ.view (cta r p) =
      { mem := (σ.view (cta r p)).mem
        regs := d4InitRegs 1 P stride_m
        pids := DistState.programIds [p.val]
        undef := fun _ _ => 0
        numPids := fun ax => if ax = 0 then P else 1 } := by
    apply BlockState.ext
    · intros; rfl
    · intro dt sh nm; exact congrArg (fun c => c.regs dt sh nm) hctx
    · intros; rfl
    · intro reg off; exact congrArg (fun c => c.undef reg off) hctx
    · intro ax; exact congrArg (fun c => c.numPids ax) hctx
  rw [hvEq]; exact d4ReduceView_of_initRegs

private def pcPassedLocal (twoChunks : Bool) (cur : Option (Cursor (ScaledPC twoChunks)))
    (ch : Fin (chunkCount twoChunks)) : Prop :=
  match cur with
  | none => True
  | some (.ready .start) => False
  | some (.waiting _ _ k) =>
    match k [] with
    | .inChunk ch' .localReduce => ch.val < ch'.val
    | .inChunk ch' _ => ch.val ≤ ch'.val
    | .start => False
  | some (.ready (.inChunk ch' .localReduce)) => ch.val < ch'.val
  | some (.ready (.inChunk ch' _)) => ch.val ≤ ch'.val

private def pcPassedAllReduce (twoChunks : Bool) (cur : Option (Cursor (ScaledPC twoChunks)))
    (ch : Fin (chunkCount twoChunks)) : Prop :=
  match cur with
  | none => True
  | some (.ready .start) => False
  | some (.waiting _ _ k) =>
    match k [] with
    | .inChunk ch' .localReduce => ch.val < ch'.val
    | .inChunk ch' _ => ch.val < ch'.val
    | .start => False
  | some (.ready (.inChunk ch' _)) => ch.val < ch'.val

private theorem not_inFlight_of_noInit {tr : Trace}
    (hno : ∀ e ∈ tr, ∀ t, e.2 ≠ .initiate t) (q : Addr) : ¬ InFlight tr q := by
  rintro ⟨t, hpos, _⟩
  have hz : tr.countP (fun x => x.2 = .initiate t) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx; simpa using hno x hx t
  simp [Transfer.pending, hz] at hpos

private theorem fixedGroup_not_initiate {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {pc : ScaledPC twoChunks} {g : SiteGroup} (hfg : fixedGroup P twoChunks r p pc = some g) :
    ∀ tr, (g.head.emission (cta r p)).event ≠ .initiate tr := by
  intro tr
  cases pc with
  | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; simp [SiteEvent.emission]
  | inChunk ck st =>
    cases st with
    | localReduce | postArrive => simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission]
    | preWait | postWait => simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission]
    | afterPre => simp only [fixedGroup] at hfg; split at hfg <;> (cases hfg; simp [SiteEvent.emission, gStoreTopkS, RepairedSourceConsumer.gBumpGrid])
    | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; simp [SiteEvent.emission]
    | allreduce => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg; simp [SiteEvent.emission, gWaitGemmS]

/-- Bidirectional lockstep simulation invariant relating a configuration `s` of
`d5SharedReduceLaunch P hP twoChunks Bool.true w` (with arbitrary `stride_m`) and a
configuration `t` of `ScaledConsumer.scaledLaunch P hP twoChunks w` (under `effInp`).
When `stride_m = totalCols P twoChunks`, `s.history = t.history` identically. -/
private structure SimCfg (P : Nat) (hP : 0 < P) (twoChunks : Bool) (stride_m : Nat)
    (effInp : Inputs P twoChunks) (init : DistState)
    (s t : Config (ScaledPC twoChunks)) : Prop where
  pcEq : s.pc = t.pc
  traceEq : s.trace = t.trace
  histEq : stride_m = totalCols P twoChunks → s.history = t.history
  noInit : ∀ e ∈ s.trace, ∀ tr, e.2 ≠ .initiate tr
  pendS : s.pending = []
  pendT : t.pending = []
  pcDom : ∀ a, (s.pc a).isSome → ∃ (r : Fin 2) (p : Fin P), a = cta r p
  d4View : ∀ (r : Fin 2) (p : Fin P), D4ReduceView 1 P stride_m p.val P (s.mem.view (cta r p))
  tGuard : ∀ (r : Fin 2) (p : Fin P),
    match t.pc (cta r p) with
    | none => True
    | some (.ready pc) => activePC p pc = Bool.true ∧ CutGuard P twoChunks r p pc (t.mem.view (cta r p))
    | some (.waiting h tr k) =>
      ∃ pc g, activePC p pc = Bool.true ∧
        fixedGroup P twoChunks r p pc = some g ∧
        h = g.head.emission (cta r p) ∧ tr = [] ∧
        (∀ vs, k vs = fixedCont p pc) ∧
        CutGuard P twoChunks r p (fixedCont p pc) (t.mem.view (cta r p))
  gemmCells : ∀ (r : Fin 2) (c : Fin (totalCols P twoChunks)),
    fp16ReadReal (s.mem.cell ⟨.global r.val, "grouped_gemm_out_ptr", c.val⟩) = effInp r 0 c ∧
    fp16ReadReal (s.mem.cell ⟨.global r.val, "grouped_gemm_out_ptr", stride_m + c.val⟩) = effInp r 1 c ∧
    t.mem.cell (gemmCell P twoChunks r.val 0 c.val) = .of .bf16 (some (effInp r 0 c)) ∧
    t.mem.cell (gemmCell P twoChunks r.val 1 c.val) = .of .bf16 (some (effInp r 1 c))
  gemmDoneEq : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    s.mem.cell (gemmDoneCell r.val ch.val) = t.mem.cell (gemmDoneCell r.val ch.val)
  topkDoneEq : ∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    s.mem.cell (topkDoneCell r.val ch.val) = t.mem.cell (topkDoneCell r.val ch.val)
  reduceRel : ∀ (r : Fin 2) (c : Fin (totalCols P twoChunks)),
    t.mem.cell (reduceCell r.val c.val) = .of .bf16 (some (fp16ReadReal (s.mem.cell (reduceCell r.val c.val))))
  reduceWritten : ∀ (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)),
    pcPassedLocal twoChunks (s.pc (cta r p)) ch →
    ∃ u : ℝ,
      s.mem.cell (reduceCell r.val (ch.val * P + p.val)) = .of .fp16 (some u) ∧
      t.mem.cell (reduceCell r.val (ch.val * P + p.val)) = .of .bf16 (some u)
  outWritten : ∀ (r : Fin 2) (p : Fin P) (ch : Fin (chunkCount twoChunks)),
    pcPassedAllReduce twoChunks (s.pc (cta r p)) ch →
    ∃ u : ℝ,
      s.mem.cell (outCell r.val (ch.val * P + p.val)) = .of .fp16 (some u) ∧
      t.mem.cell (outCell r.val (ch.val * P + p.val)) = .of .bf16 (some u)
  frameUnwritten : ∀ q : Addr, ¬ ScaledWritten P twoChunks q → s.mem.cell q = init.cell q

private theorem simCfg_init {P : Nat} {hP : 0 < P} {twoChunks : Bool} {stride_m : Nat} {w : CellWrites}
    {inp : Inputs P twoChunks} {init : DistState}
    (hv : SharedValidInitWithStride P twoChunks stride_m inp init) :
    let effInp := effectiveInputs P twoChunks stride_m init
    SimCfg P hP twoChunks stride_m effInp init
      ((d5SharedReduceLaunch P hP twoChunks Bool.true w).initial init)
      ((scaledLaunch P hP twoChunks w).initial (shadowInit P twoChunks effInp init)) := by
  intro effInp
  have hshV := shadowInit_valid hv effInp
  refine ⟨?_, rfl, fun _ => rfl, by simp [Launch.initial, Machine.trace], rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, fun _ _ => rfl⟩
  · funext a
    simp only [Launch.initial]
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match pid with
      | [p] =>
        simp [d5SharedReduceLaunch, scaledLaunch]
      | [] | _ :: _ :: _ => rfl
    | _ => rfl
  · intro a ha
    have hsome : ((d5SharedReduceLaunch P hP twoChunks Bool.true w).start a).isSome := by
      simp only [Launch.initial] at ha
      cases hs : (d5SharedReduceLaunch P hP twoChunks Bool.true w).start a <;> simp [hs] at ha ⊢
    exact (d5SharedReduceLaunch_start_iff P hP twoChunks Bool.true w a).mp hsome
  · intro r p
    exact d4ReduceView_of_context (hv.2.1 r p)
  · intro r p
    simp only [Launch.initial, scaledLaunch_start_cta, Option.map_some, activePC, CutGuard, true_and]
    exact scaled_initView_of_validInit hshV r p
  · intro r c
    refine ⟨rfl, rfl, hshV.2.2.2.2 r 0 c, hshV.2.2.2.2 r 1 c⟩
  · intro r ch; simp [Launch.initial, shadowInit, gemmDoneCell]
  · intro r ch; simp [Launch.initial, shadowInit, topkDoneCell]
  · intro r c; dsimp only [Launch.initial, shadowInit, reduceCell]; simp [r.isLt, c.isLt]
  · intro r p ch hpass; simp [Launch.initial, d5SharedReduceLaunch_start_cta, pcPassedLocal] at hpass
  · intro r p ch hpass; simp [Launch.initial, d5SharedReduceLaunch_start_cta, pcPassedAllReduce] at hpass

private theorem addr_ne_gemm_of_reduce (P : Nat) (twoChunks : Bool) (r r' : Fin 2) (off off' : Nat) :
    reduceCell r.val off ≠ ⟨.global r'.val, "grouped_gemm_out_ptr", off'⟩ := by
  intro h; have := congrArg Addr.region h; simp [reduceCell] at this

private theorem addr_ne_gemm_of_out (P : Nat) (twoChunks : Bool) (r r' : Fin 2) (off off' : Nat) :
    outCell r.val off ≠ ⟨.global r'.val, "grouped_gemm_out_ptr", off'⟩ := by
  intro h; have := congrArg Addr.region h; simp [outCell] at this

private theorem addr_ne_gemmDone_of_reduce (r r' : Fin 2) (off ch : Nat) :
    reduceCell r.val off ≠ gemmDoneCell r'.val ch := by
  intro h; have := congrArg Addr.region h; simp [reduceCell, gemmDoneCell] at this

private theorem addr_ne_topkDone_of_reduce (r r' : Fin 2) (off ch : Nat) :
    reduceCell r.val off ≠ topkDoneCell r'.val ch := by
  intro h; have := congrArg Addr.region h; simp [reduceCell, topkDoneCell] at this

private theorem addr_ne_out_of_reduce (r r' : Fin 2) (off off' : Nat) :
    reduceCell r.val off ≠ outCell r'.val off' := by
  intro h; have := congrArg Addr.region h; simp [reduceCell, outCell] at this

private theorem addr_ne_gemmDone_of_out (r r' : Fin 2) (off ch : Nat) :
    outCell r.val off ≠ gemmDoneCell r'.val ch := by
  intro h; have := congrArg Addr.region h; simp [outCell, gemmDoneCell] at this

private theorem addr_ne_topkDone_of_out (r r' : Fin 2) (off ch : Nat) :
    outCell r.val off ≠ topkDoneCell r'.val ch := by
  intro h; have := congrArg Addr.region h; simp [outCell, topkDoneCell] at this

private theorem colOf_val_lt {P : Nat} {twoChunks : Bool} (ch : Fin (chunkCount twoChunks)) (p : Fin P) :
    ch.val * P + p.val < totalCols P twoChunks := (colOf P twoChunks ch p).isLt

private theorem reduceCell_written {P : Nat} {twoChunks : Bool} (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (p : Fin P) :
    ScaledWritten P twoChunks (reduceCell r.val (ch.val * P + p.val)) :=
  Or.inl ⟨r, colOf P twoChunks ch p, rfl⟩

private theorem outCell_written {P : Nat} {twoChunks : Bool} (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (p : Fin P) :
    ScaledWritten P twoChunks (outCell r.val (ch.val * P + p.val)) :=
  Or.inr (Or.inr ⟨r, colOf P twoChunks ch p, rfl⟩)

private theorem topkDoneCell_written {P : Nat} {twoChunks : Bool} (r : Fin 2) (ch : Fin (chunkCount twoChunks)) :
    ScaledWritten P twoChunks (topkDoneCell r.val ch.val) :=
  Or.inr (Or.inl ⟨r, ch, rfl⟩)

private theorem simCfg_count_eq {P : Nat} {hP : 0 < P} {twoChunks : Bool} {stride_m : Nat}
    {effInp : Inputs P twoChunks} {init : DistState} {w : CellWrites}
    {s t : Config (ScaledPC twoChunks)} (hsim : SimCfg P hP twoChunks stride_m effInp init s t)
    {c : Counter}
    (hc : (∀ p, c ≠ .word p) ∨ (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
            c = .word (gemmDoneCell r.val ch.val) ∨ c = .word (topkDoneCell r.val ch.val))) :
    s.toMachine.count? (d5SharedReduceLaunch P hP twoChunks Bool.true w).initialCount c =
      t.toMachine.count? (scaledLaunch P hP twoChunks w).initialCount c := by
  rcases hc with hnw | ⟨r, ch, rfl | rfl⟩
  · cases c with
    | word p => exact False.elim (hnw p rfl)
    | phase _ _ | rendezvous _ | delivered _ =>
      simp only [Machine.count?, hsim.traceEq]; rfl
  · simp [Machine.count?, hsim.gemmDoneEq r ch]
  · simp [Machine.count?, hsim.topkDoneEq r ch]

private theorem accessibleAt_local_global (r : Fin 2) (p : Fin P) (reg : RegionName) (off : Nat) :
    AccessibleAt RepairedSourceConsumer.isSymm (cta r p) ⟨.global r.val, reg, off⟩ :=
  ⟨trivial, Or.inl rfl⟩

private theorem accessibleAt_symm_reduce (r r' : Fin 2) (p : Fin P) (off : Nat) :
    AccessibleAt RepairedSourceConsumer.isSymm (cta r p) (reduceCell r'.val off) :=
  ⟨trivial, Or.inr (by simp [reduceCell, RepairedSourceConsumer.isSymm])⟩

private theorem sim_segment_step_both {P : Nat} {hP : 0 < P} {twoChunks : Bool} {stride_m : Nat}
    {effInp : Inputs P twoChunks} {init : DistState} {w : CellWrites}
    {s t : Config (ScaledPC twoChunks)} {r : Fin 2} {p : Fin P} {pc : ScaledPC twoChunks}
    (hsim : SimCfg P hP twoChunks stride_m effInp init s t)
    (atPC : s.pc (cta r p) = some (.ready pc)) :
    ∃ s' t',
      step (d5SharedReduceLaunch P hP twoChunks Bool.true w) s (.agent (cta r p)) s' ∧
      step (scaledLaunch P hP twoChunks w) t (.agent (cta r p)) t' ∧
      SimCfg P hP twoChunks stride_m effInp init s' t' ∧
      (∀ s'', step (d5SharedReduceLaunch P hP twoChunks Bool.true w) s (.agent (cta r p)) s'' → s'' = s') ∧
      (∀ t'', step (scaledLaunch P hP twoChunks w) t (.agent (cta r p)) t'' → t'' = t') := by
  have atPCT : t.pc (cta r p) = some (.ready pc) := by rw [← hsim.pcEq]; exact atPC
  have htg := hsim.tGuard r p
  rw [atPCT] at htg
  rcases htg with ⟨hact, hgT⟩
  have hdv := hsim.d4View r p
  have hsg : SharedGuard P p (s.mem.view (cta r p)) := ⟨stride_m, hdv⟩
  have hnextS : ((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).next pc s.mem =
      match fixedGroup P twoChunks r p pc with
      | none => .finish
      | some g => .emitGroup (g.head.emission (cta r p)) [] (fun _ => fixedCont p pc) := by
    rw [d5SharedReduceLaunch_program_cta]
    simp [sharedCtaProgram, hact, hsg, sharedGroup_true, sharedCont_true]
  have hnextT := scaled_prog_next_of_guard (P := P) (hP := hP) (twoChunks := twoChunks) (w := w) hact hgT
  have hpcUpd : Function.update s.pc (cta r p) ((((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).next pc s.mem).cursor) =
      Function.update t.pc (cta r p) ((((scaledLaunch P hP twoChunks w).program (cta r p)).next pc t.mem).cursor) := by
    rw [hsim.pcEq, hnextS, hnextT]
    cases fixedGroup P twoChunks r p pc <;> rfl
  have hnoInFlightS : ∀ q, ¬ InFlight s.trace q := not_inFlight_of_noInit hsim.noInit
  have hnoInFlightT : ∀ q, ¬ InFlight t.trace q := by rw [← hsim.traceEq]; exact hnoInFlightS
  have huniqS : ∀ (memS : DistState) (rdS wrS : Set Addr),
      (((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment pc).run s.mem = some memS →
      (((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment pc).reads s.mem = rdS →
      (((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment pc).writes s.mem = wrS →
      ∀ s'', step (d5SharedReduceLaunch P hP twoChunks Bool.true w) s (.agent (cta r p)) s'' →
        s'' = { s with mem := memS, history := s.history ++ [.segment (cta r p) rdS wrS],
                       pc := Function.update s.pc (cta r p) ((((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).next pc s.mem).cursor) } := by
    intro memS rdS wrS hrunS hrdS hwrS s'' hst
    cases hst with
    | @segment _ pc' seg' mem' atPC' hcode' _ _ hrun' =>
      rw [atPC] at atPC'; cases atPC'; subst hcode'
      have hmEq : mem' = memS := Option.some.inj (hrun'.symm.trans hrunS)
      subst hmEq; rw [hrdS, hwrS]
    | fire atPC' _ _ => rw [atPC] at atPC'; cases atPC'
  have huniqT : ∀ (memT : DistState) (rdT wrT : Set Addr),
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).run t.mem = some memT →
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).reads t.mem = rdT →
      (((scaledLaunch P hP twoChunks w).program (cta r p)).segment pc).writes t.mem = wrT →
      ∀ t'', step (scaledLaunch P hP twoChunks w) t (.agent (cta r p)) t'' →
        t'' = { t with mem := memT, history := t.history ++ [.segment (cta r p) rdT wrT],
                       pc := Function.update t.pc (cta r p) ((((scaledLaunch P hP twoChunks w).program (cta r p)).next pc t.mem).cursor) } := by
    intro memT rdT wrT hrunT hrdT hwrT t'' hst
    cases hst with
    | @segment _ pc' seg' mem' atPC' hcode' _ _ hrun' =>
      rw [atPCT] at atPC'; cases atPC'; subst hcode'
      have hmEq : mem' = memT := Option.some.inj (hrun'.symm.trans hrunT)
      subst hmEq; rw [hrdT, hwrT]
    | fire atPC' _ _ => rw [atPCT] at atPC'; cases atPC'
  have hnextGuardT : ∀ tMem',
      (match pc with
       | .start => CoreView P twoChunks r p 0 (tMem'.view (cta r p))
       | .inChunk ck .allreduce => ck.val + 1 < chunkCount twoChunks → CoreView P twoChunks r p (ck.val + 1) (tMem'.view (cta r p))
       | .inChunk ck _ => CoreView P twoChunks r p ck.val (tMem'.view (cta r p))) →
      (∀ a', a' ≠ cta r p → DistState.SameLocal a' t.mem tMem') →
      ∀ (r' : Fin 2) (p' : Fin P),
        match Function.update t.pc (cta r p) ((((scaledLaunch P hP twoChunks w).program (cta r p)).next pc t.mem).cursor) (cta r' p') with
        | none => True
        | some (.ready pc') => activePC p' pc' = Bool.true ∧ CutGuard P twoChunks r' p' pc' (tMem'.view (cta r' p'))
        | some (.waiting h tr k) =>
          ∃ pc' g, activePC p' pc' = Bool.true ∧ fixedGroup P twoChunks r' p' pc' = some g ∧
            h = g.head.emission (cta r' p') ∧ tr = [] ∧ (∀ vs, k vs = fixedCont p' pc') ∧
            CutGuard P twoChunks r' p' (fixedCont p' pc') (tMem'.view (cta r' p')) := by
    intro tMem' hcv' hother r' p'
    by_cases heq : cta r' p' = cta r p
    · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
      simp only [Function.update_self, hnextT]
      cases hfg : fixedGroup P twoChunks r p pc with
      | none => trivial
      | some g =>
        refine ⟨pc, g, hact, hfg, rfl, rfl, fun _ => rfl, ?_⟩
        cases pc with
        | start => simpa [fixedCont, CutGuard] using hcv'
        | inChunk ck st =>
          cases st with
          | localReduce | preWait | poll0 | poll1 | postArrive | postWait =>
            simpa [fixedCont, CutGuard] using hcv'
          | afterPre =>
            by_cases hp0 : p.val = 0 <;> simpa [fixedCont, hp0, CutGuard] using hcv'
          | allreduce =>
            have hlt : ck.val + 1 < chunkCount twoChunks := by
              simp only [fixedGroup] at hfg; split at hfg
              · rename_i hlt'; exact hlt'
              · cases hfg
            simpa [fixedCont, hlt, CutGuard] using hcv' hlt
    · simp only [Function.update_of_ne heq]
      have hloc := hother (cta r' p') heq
      have ho := hsim.tGuard r' p'
      cases hpc' : t.pc (cta r' p') with
      | none => trivial
      | some cur =>
        rw [hpc'] at ho
        cases cur with
        | ready pc' =>
          refine ⟨ho.1, ?_⟩
          cases pc' with
          | start => exact (initView_of_sameLocal hloc).mp ho.2
          | inChunk ck _ => exact (coreView_of_sameLocal hloc).mp ho.2
        | waiting h' tr' k' =>
          rcases ho with ⟨pc', g', hact', hfg', hh', htr', hk', hcg'⟩
          refine ⟨pc', g', hact', hfg', hh', htr', hk', ?_⟩
          cases hfc : fixedCont p' pc' with
          | start => rw [hfc] at hcg'; exact (initView_of_sameLocal hloc).mp hcg'
          | inChunk ck _ => rw [hfc] at hcg'; exact (coreView_of_sameLocal hloc).mp hcg'
  have htrSeg : ∀ (m : DistState) (rd wr : Set Addr),
      ({ mem := m, history := s.history ++ [.segment (cta r p) rd wr], pending := s.pending } : Machine).trace = s.trace := by
    intro m rd wr; simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have htrSegT : ∀ (m : DistState) (rd wr : Set Addr),
      ({ mem := m, history := t.history ++ [.segment (cta r p) rd wr], pending := t.pending } : Machine).trace = t.trace := by
    intro m rd wr; simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  cases pc with
  | start =>
    have hrunS : (((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment .start).run s.mem = some s.mem := by
      rw [d5SharedReduceLaunch_program_cta]
      simp only [sharedCtaProgram, hact, hsg, and_self, ↓reduceIte, Segment.ofStmts_run_view, stepStmts, Option.map_some, DistState.setView_view]
    have hrdS : (((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment .start).reads s.mem = ∅ := by
      rw [d5SharedReduceLaunch_program_cta]; simp [sharedCtaProgram, hact, Segment.ofStmts, stmtsFoot]
    have hwrS : (((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment .start).writes s.mem = ∅ := by
      rw [d5SharedReduceLaunch_program_cta]; simp [sharedCtaProgram, hact, Segment.ofStmts, stmtsFoot]
    obtain ⟨tMem', hrunT, hrdT, hwrT, hcv', hcellT, hotherT, _⟩ :=
      scaled_cut_segment_pure (P := P) (hP := hP) (twoChunks := twoChunks) (w := w) hact hgT (fun _ => ⟨(fun h => by cases h), (fun h => by cases h)⟩)
    have hstepS : step (d5SharedReduceLaunch P hP twoChunks Bool.true w) s (.agent (cta r p))
        { s with mem := s.mem, history := s.history ++ [.segment (cta r p) ∅ ∅],
                 pc := Function.update s.pc (cta r p) ((((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).next .start s.mem).cursor) } := by
      have hst' := step.segment (l := d5SharedReduceLaunch P hP twoChunks Bool.true w) (s := s) (a := cta r p) (pc := .start)
        (seg := ((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment .start) (mem := s.mem)
        atPC rfl (by rw [d5SharedReduceLaunch_program_cta]; rfl) (by rw [hrdS, hwrS]; intro q hq; rcases hq with hq | hq <;> cases hq) hrunS
      simpa [hrdS, hwrS] using hst'
    have hstepT : step (scaledLaunch P hP twoChunks w) t (.agent (cta r p))
        { t with mem := tMem', history := t.history ++ [.segment (cta r p) ∅ ∅],
                 pc := Function.update t.pc (cta r p) ((((scaledLaunch P hP twoChunks w).program (cta r p)).next .start t.mem).cursor) } := by
      have hst' := step.segment (l := scaledLaunch P hP twoChunks w) (s := t) (a := cta r p) (pc := .start)
        (seg := ((scaledLaunch P hP twoChunks w).program (cta r p)).segment .start) (mem := tMem')
        atPCT rfl (by rw [scaledLaunch_program_cta]; rfl) (by rw [hrdT, hwrT]; intro q hq; rcases hq with hq | hq <;> cases hq) hrunT
      simpa [hrdT, hwrT] using hst'
    refine ⟨_, _, hstepS, hstepT, ?_, huniqS s.mem ∅ ∅ hrunS hrdS hwrS, huniqT tMem' ∅ ∅ hrunT hrdT hwrT⟩
    refine ⟨hpcUpd, by rw [htrSeg, htrSegT, hsim.traceEq], fun hsm => by rw [hsim.histEq hsm],
      by rw [htrSeg]; exact hsim.noInit, hsim.pendS, hsim.pendT, ?_, hsim.d4View,
      hnextGuardT tMem' hcv' hotherT, ?_, ?_, ?_, ?_, ?_, ?_, hsim.frameUnwritten⟩
    · intro b hb
      by_cases hba : b = cta r p
      · subst hba; exact ⟨r, p, rfl⟩
      · simp only [Function.update_of_ne hba] at hb; exact hsim.pcDom b hb
    · intro r' c; rw [hcellT, hcellT]; exact hsim.gemmCells r' c
    · intro r' ck; rw [hcellT]; exact hsim.gemmDoneEq r' ck
    · intro r' ck; rw [hcellT]; exact hsim.topkDoneEq r' ck
    · intro r' c; rw [hcellT]; exact hsim.reduceRel r' c
    · intro r' p' ck hpass
      rw [hcellT]
      apply hsim.reduceWritten r' p' ck
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
        simp [Function.update_self, hnextS, fixedGroup, fixedCont, Next.cursor, pcPassedLocal] at hpass
      · simpa [Function.update_of_ne heq] using hpass
    · intro r' p' ck hpass
      rw [hcellT]
      apply hsim.outWritten r' p' ck
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
        simp [Function.update_self, hnextS, fixedGroup, fixedCont, Next.cursor, pcPassedAllReduce] at hpass
      · simpa [Function.update_of_ne heq] using hpass
  | inChunk ck st =>
    by_cases hlr : st = .localReduce
    · subst hlr
      have hpid : p.val < 1 * P := by simp [p.isLt]
      have hdiv : p.val / P = 0 := Nat.div_eq_of_lt p.isLt
      have hmod : p.val % P = p.val := Nat.mod_eq_of_lt p.isLt
      obtain ⟨σ', hrun4, hrd4, hwr4, hval4, hframe4, hdv', hother4, _, _⟩ :=
        d4Reduce_segment_general 1 P stride_m (ck.val * P) r p.val hP hpid s.mem (by simpa [cta] using hdv)
      have hrunS : (((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment (.inChunk ck .localReduce)).run s.mem = some σ' := by
        rw [d5SharedReduceLaunch_program_cta]; simp only [sharedCtaProgram, hact, hsg, and_self, ↓reduceIte]; exact hrun4
      have hrdS : (((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment (.inChunk ck .localReduce)).reads s.mem =
          {⟨.global r.val, "grouped_gemm_out_ptr", ck.val * P + p.val⟩,
           ⟨.global r.val, "grouped_gemm_out_ptr", stride_m + (ck.val * P + p.val)⟩} := by
        rw [d5SharedReduceLaunch_program_cta]; simp only [sharedCtaProgram, hact, hsg, and_self, ↓reduceIte]
        simpa [hdiv, hmod, Nat.zero_mul, Nat.zero_add, Nat.one_mul] using hrd4
      have hwrS : (((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment (.inChunk ck .localReduce)).writes s.mem =
          {reduceCell r.val (ck.val * P + p.val)} := by
        rw [d5SharedReduceLaunch_program_cta]; simp only [sharedCtaProgram, hact, hsg, and_self, ↓reduceIte]
        simpa [hdiv, hmod, reduceCell] using hwr4
      let colF : Fin (totalCols P twoChunks) := colOf P twoChunks ck p
      have hgc := hsim.gemmCells r colF
      obtain ⟨tMem', hrunT, hrdT, hwrT, hcv', hvalT, hframeT, hotherT, _⟩ :=
        scaled_cut_segment_localReduce (P := P) (hP := hP) (twoChunks := twoChunks) (w := w) hgT hgc.2.2.1 hgc.2.2.2
      have hvalS : σ'.cell (reduceCell r.val (ck.val * P + p.val)) = .of .fp16 (some (effInp r 0 colF + effInp r 1 colF)) := by
        have hv := hval4
        simp only [hdiv, hmod, Nat.zero_mul, Nat.zero_add, Nat.one_mul] at hv
        have hgc1 : fp16ReadReal (s.mem.cell ⟨.global r.val, "grouped_gemm_out_ptr", ck.val * P + p.val⟩) = effInp r 0 colF := by
          simpa [colF, colOf] using hgc.1
        have hgc2 : fp16ReadReal (s.mem.cell ⟨.global r.val, "grouped_gemm_out_ptr", stride_m + (ck.val * P + p.val)⟩) = effInp r 1 colF := by
          simpa [colF, colOf] using hgc.2.1
        rw [hgc1, hgc2] at hv
        simpa [reduceCell] using hv
      have hframeS : ∀ q, q ≠ reduceCell r.val (ck.val * P + p.val) → σ'.cell q = s.mem.cell q := by
        simpa [hdiv, hmod, reduceCell] using hframe4
      have hstepS : step (d5SharedReduceLaunch P hP twoChunks Bool.true w) s (.agent (cta r p))
          { s with mem := σ',
                   history := s.history ++ [.segment (cta r p)
                     {⟨.global r.val, "grouped_gemm_out_ptr", ck.val * P + p.val⟩,
                      ⟨.global r.val, "grouped_gemm_out_ptr", stride_m + (ck.val * P + p.val)⟩}
                     {reduceCell r.val (ck.val * P + p.val)}],
                   pc := Function.update s.pc (cta r p) ((((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).next (.inChunk ck .localReduce) s.mem).cursor) } := by
        have hst' := step.segment (l := d5SharedReduceLaunch P hP twoChunks Bool.true w) (s := s) (a := cta r p) (pc := .inChunk ck .localReduce)
          (seg := ((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment (.inChunk ck .localReduce)) (mem := σ')
          atPC rfl (by rw [d5SharedReduceLaunch_program_cta]; rfl)
          (by
            rw [hrdS, hwrS]; intro q hq
            refine ⟨?_, hnoInFlightS q⟩
            rcases hq with (rfl | rfl) | rfl
            · exact accessibleAt_local_global r p _ _
            · exact accessibleAt_local_global r p _ _
            · exact accessibleAt_local_global r p _ _)
          hrunS
        simpa [hrdS, hwrS] using hst'
      have hstepT : step (scaledLaunch P hP twoChunks w) t (.agent (cta r p))
          { t with mem := tMem',
                   history := t.history ++ [.segment (cta r p)
                     {gemmCell P twoChunks r.val 0 (ck.val * P + p.val), gemmCell P twoChunks r.val 1 (ck.val * P + p.val)}
                     {reduceCell r.val (ck.val * P + p.val)}],
                   pc := Function.update t.pc (cta r p) ((((scaledLaunch P hP twoChunks w).program (cta r p)).next (.inChunk ck .localReduce) t.mem).cursor) } := by
        have hst' := step.segment (l := scaledLaunch P hP twoChunks w) (s := t) (a := cta r p) (pc := .inChunk ck .localReduce)
          (seg := ((scaledLaunch P hP twoChunks w).program (cta r p)).segment (.inChunk ck .localReduce)) (mem := tMem')
          atPCT rfl (by rw [scaledLaunch_program_cta]; rfl)
          (by
            rw [hrdT, hwrT]; intro q hq
            refine ⟨?_, hnoInFlightT q⟩
            rcases hq with (rfl | rfl) | rfl
            · exact accessibleAt_local_global r p _ _
            · exact accessibleAt_local_global r p _ _
            · exact accessibleAt_local_global r p _ _)
          hrunT
        simpa [hrdT, hwrT] using hst'
      refine ⟨_, _, hstepS, hstepT, ?_,
        huniqS σ' _ _ hrunS hrdS hwrS, huniqT tMem' _ _ hrunT hrdT hwrT⟩
      refine ⟨hpcUpd, by rw [htrSeg, htrSegT, hsim.traceEq], ?_,
        by rw [htrSeg]; exact hsim.noInit, hsim.pendS, hsim.pendT, ?_, ?_,
        hnextGuardT tMem' hcv' hotherT, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro hsm; subst hsm; rw [hsim.histEq rfl]; simp [gemmCell]
      · intro b hb
        by_cases hba : b = cta r p
        · subst hba; exact ⟨r, p, rfl⟩
        · simp only [Function.update_of_ne hba] at hb; exact hsim.pcDom b hb
      · intro r' p'
        by_cases heq : cta r' p' = cta r p
        · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm; simpa [cta] using hdv'
        · exact (d4ReduceView_of_sameLocal (hother4 (cta r' p') heq)).mp (hsim.d4View r' p')
      · intro r' c
        rw [hframeS _ (Ne.symm (addr_ne_gemm_of_reduce P twoChunks r r' _ _)),
            hframeS _ (Ne.symm (addr_ne_gemm_of_reduce P twoChunks r r' _ _)),
            hframeT _ (by simpa [gemmCell] using Ne.symm (addr_ne_gemm_of_reduce P twoChunks r r' (ck.val * P + p.val) (0 * totalCols P twoChunks + c.val))),
            hframeT _ (by simpa [gemmCell] using Ne.symm (addr_ne_gemm_of_reduce P twoChunks r r' (ck.val * P + p.val) (1 * totalCols P twoChunks + c.val)))]
        exact hsim.gemmCells r' c
      · intro r' ck'
        rw [hframeS _ (Ne.symm (addr_ne_gemmDone_of_reduce r r' _ _)),
            hframeT _ (Ne.symm (addr_ne_gemmDone_of_reduce r r' _ _))]
        exact hsim.gemmDoneEq r' ck'
      · intro r' ck'
        rw [hframeS _ (Ne.symm (addr_ne_topkDone_of_reduce r r' _ _)),
            hframeT _ (Ne.symm (addr_ne_topkDone_of_reduce r r' _ _))]
        exact hsim.topkDoneEq r' ck'
      · intro r' c
        by_cases hq : reduceCell r'.val c.val = reduceCell r.val (ck.val * P + p.val)
        · rw [hq, hvalS, hvalT, fp16ReadReal_of_fp16]
        · rw [hframeS _ hq, hframeT _ hq]; exact hsim.reduceRel r' c
      · intro r' p' ck' hpass
        by_cases hq : reduceCell r'.val (ck'.val * P + p'.val) = reduceCell r.val (ck.val * P + p.val)
        · rw [hq]; exact ⟨effInp r 0 colF + effInp r 1 colF, hvalS, hvalT⟩
        · rw [hframeS _ hq, hframeT _ hq]
          apply hsim.reduceWritten r' p' ck'
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
            simp only [Function.update_self, hnextS, fixedGroup, fixedCont, Next.cursor, pcPassedLocal] at hpass
            have hneCk : ck'.val ≠ ck.val := fun hck => hq (by rw [hck])
            simp only [atPC, pcPassedLocal]; omega
          · simpa [Function.update_of_ne heq] using hpass
      · intro r' p' ck' hpass
        rw [hframeS _ (Ne.symm (addr_ne_out_of_reduce r r' _ _)),
            hframeT _ (Ne.symm (addr_ne_out_of_reduce r r' _ _))]
        apply hsim.outWritten r' p' ck'
        by_cases heq : cta r' p' = cta r p
        · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
          simp only [Function.update_self, hnextS, fixedGroup, fixedCont, Next.cursor, pcPassedAllReduce] at hpass
          simpa [atPC, pcPassedAllReduce] using hpass
        · simpa [Function.update_of_ne heq] using hpass
      · intro q hnw
        have hne : q ≠ reduceCell r.val (ck.val * P + p.val) := fun h => hnw (h ▸ reduceCell_written r ck p)
        rw [hframeS q hne]; exact hsim.frameUnwritten q hnw
    · by_cases har : st = .allreduce
      · subst har
        let colF : Fin (totalCols P twoChunks) := colOf P twoChunks ck p
        obtain ⟨σ', hrunAR, hrdAR, hwrAR, hvalAR, hframeAR, hdv', hotherAR, _⟩ :=
          fp16AllReduce_segment r p (ck.val * P + p.val) s.mem hdv
        have hrunS : (((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment (.inChunk ck .allreduce)).run s.mem = some σ' := by
          rw [d5SharedReduceLaunch_program_cta]; simp only [sharedCtaProgram, hact, hsg, and_self, ↓reduceIte]; exact hrunAR
        have hrdS : (((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment (.inChunk ck .allreduce)).reads s.mem =
            {reduceCell 0 (ck.val * P + p.val), reduceCell 1 (ck.val * P + p.val)} := by
          rw [d5SharedReduceLaunch_program_cta]; simp only [sharedCtaProgram, hact, hsg, and_self, ↓reduceIte]; exact hrdAR
        have hwrS : (((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment (.inChunk ck .allreduce)).writes s.mem =
            {outCell r.val (ck.val * P + p.val)} := by
          rw [d5SharedReduceLaunch_program_cta]; simp only [sharedCtaProgram, hact, hsg, and_self, ↓reduceIte]; exact hwrAR
        have hr0 := hsim.reduceRel 0 colF
        have hr1 := hsim.reduceRel 1 colF
        obtain ⟨tMem', hrunT, hrdT, hwrT, hcv', hvalT, hframeT, hotherT, _⟩ :=
          scaled_cut_segment_allreduce (P := P) (hP := hP) (twoChunks := twoChunks) (w := w) hgT hr0 hr1
        have hstepS : step (d5SharedReduceLaunch P hP twoChunks Bool.true w) s (.agent (cta r p))
            { s with mem := σ',
                     history := s.history ++ [.segment (cta r p)
                       {reduceCell 0 (ck.val * P + p.val), reduceCell 1 (ck.val * P + p.val)}
                       {outCell r.val (ck.val * P + p.val)}],
                     pc := Function.update s.pc (cta r p) ((((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).next (.inChunk ck .allreduce) s.mem).cursor) } := by
          have hst' := step.segment (l := d5SharedReduceLaunch P hP twoChunks Bool.true w) (s := s) (a := cta r p) (pc := .inChunk ck .allreduce)
            (seg := ((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment (.inChunk ck .allreduce)) (mem := σ')
            atPC rfl (by rw [d5SharedReduceLaunch_program_cta]; rfl)
            (by
              rw [hrdS, hwrS]; intro q hq
              refine ⟨?_, hnoInFlightS q⟩
              rcases hq with (rfl | rfl) | rfl
              · exact accessibleAt_symm_reduce r 0 p _
              · exact accessibleAt_symm_reduce r 1 p _
              · exact accessibleAt_local_global r p _ _)
            hrunS
          simpa [hrdS, hwrS] using hst'
        have hstepT : step (scaledLaunch P hP twoChunks w) t (.agent (cta r p))
            { t with mem := tMem',
                     history := t.history ++ [.segment (cta r p)
                       {reduceCell 0 (ck.val * P + p.val), reduceCell 1 (ck.val * P + p.val)}
                       {outCell r.val (ck.val * P + p.val)}],
                     pc := Function.update t.pc (cta r p) ((((scaledLaunch P hP twoChunks w).program (cta r p)).next (.inChunk ck .allreduce) t.mem).cursor) } := by
          have hst' := step.segment (l := scaledLaunch P hP twoChunks w) (s := t) (a := cta r p) (pc := .inChunk ck .allreduce)
            (seg := ((scaledLaunch P hP twoChunks w).program (cta r p)).segment (.inChunk ck .allreduce)) (mem := tMem')
            atPCT rfl (by rw [scaledLaunch_program_cta]; rfl)
            (by
              rw [hrdT, hwrT]; intro q hq
              refine ⟨?_, hnoInFlightT q⟩
              rcases hq with (rfl | rfl) | rfl
              · exact accessibleAt_symm_reduce r 0 p _
              · exact accessibleAt_symm_reduce r 1 p _
              · exact accessibleAt_local_global r p _ _)
            hrunT
          simpa [hrdT, hwrT] using hst'
        refine ⟨_, _, hstepS, hstepT, ?_,
          huniqS σ' _ _ hrunS hrdS hwrS, huniqT tMem' _ _ hrunT hrdT hwrT⟩
        refine ⟨hpcUpd, by rw [htrSeg, htrSegT, hsim.traceEq], fun hsm => by rw [hsim.histEq hsm],
          by rw [htrSeg]; exact hsim.noInit, hsim.pendS, hsim.pendT, ?_, ?_,
          hnextGuardT tMem' hcv' hotherT, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
        · intro b hb
          by_cases hba : b = cta r p
          · subst hba; exact ⟨r, p, rfl⟩
          · simp only [Function.update_of_ne hba] at hb; exact hsim.pcDom b hb
        · intro r' p'
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm; exact hdv'
          · exact (d4ReduceView_of_sameLocal (hotherAR (cta r' p') heq)).mp (hsim.d4View r' p')
        · intro r' c
          rw [hframeAR _ (Ne.symm (addr_ne_gemm_of_out P twoChunks r r' _ _)),
              hframeAR _ (Ne.symm (addr_ne_gemm_of_out P twoChunks r r' _ _)),
              hframeT _ (by simpa [gemmCell] using Ne.symm (addr_ne_gemm_of_out P twoChunks r r' (ck.val * P + p.val) (0 * totalCols P twoChunks + c.val))),
              hframeT _ (by simpa [gemmCell] using Ne.symm (addr_ne_gemm_of_out P twoChunks r r' (ck.val * P + p.val) (1 * totalCols P twoChunks + c.val)))]
          exact hsim.gemmCells r' c
        · intro r' ck'
          rw [hframeAR _ (Ne.symm (addr_ne_gemmDone_of_out r r' _ _)),
              hframeT _ (Ne.symm (addr_ne_gemmDone_of_out r r' _ _))]
          exact hsim.gemmDoneEq r' ck'
        · intro r' ck'
          rw [hframeAR _ (Ne.symm (addr_ne_topkDone_of_out r r' _ _)),
              hframeT _ (Ne.symm (addr_ne_topkDone_of_out r r' _ _))]
          exact hsim.topkDoneEq r' ck'
        · intro r' c
          rw [hframeAR _ (addr_ne_out_of_reduce r' r _ _), hframeT _ (addr_ne_out_of_reduce r' r _ _)]
          exact hsim.reduceRel r' c
        · intro r' p' ck' hpass
          rw [hframeAR _ (addr_ne_out_of_reduce r' r _ _), hframeT _ (addr_ne_out_of_reduce r' r _ _)]
          apply hsim.reduceWritten r' p' ck'
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
            by_cases hlt : ck.val + 1 < chunkCount twoChunks
            · simp only [Function.update_self, hnextS, fixedGroup, hlt, ↓reduceIte, ↓reduceDIte,
                Next.cursor, pcPassedLocal, fixedCont] at hpass
              simp only [atPC, pcPassedLocal]; omega
            · have hlt' := ck'.isLt
              simp only [atPC, pcPassedLocal]; omega
          · simpa [Function.update_of_ne heq] using hpass
        · intro r' p' ck' hpass
          by_cases hq : outCell r'.val (ck'.val * P + p'.val) = outCell r.val (ck.val * P + p.val)
          · rw [hq]
            exact ⟨fp16ReadReal (s.mem.cell (reduceCell 0 (ck.val * P + p.val))) +
                   fp16ReadReal (s.mem.cell (reduceCell 1 (ck.val * P + p.val))), hvalAR, hvalT⟩
          · rw [hframeAR _ hq, hframeT _ hq]
            apply hsim.outWritten r' p' ck'
            by_cases heq : cta r' p' = cta r p
            · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
              have hneCk : ck'.val ≠ ck.val := fun hck => hq (by rw [hck])
              by_cases hlt : ck.val + 1 < chunkCount twoChunks
              · simp only [Function.update_self, hnextS, fixedGroup, hlt, ↓reduceIte, ↓reduceDIte,
                  Next.cursor, pcPassedAllReduce, fixedCont] at hpass
                simp only [atPC, pcPassedAllReduce]; omega
              · have hlt' := ck'.isLt
                simp only [atPC, pcPassedAllReduce]; omega
            · simpa [Function.update_of_ne heq] using hpass
        · intro q hnw
          have hne : q ≠ outCell r.val (ck.val * P + p.val) := fun h => hnw (h ▸ outCell_written r ck p)
          rw [hframeAR q hne]; exact hsim.frameUnwritten q hnw
      · have hpure : ∀ ck', ScaledPC.inChunk ck st ≠ .inChunk ck' .localReduce ∧
            ScaledPC.inChunk ck st ≠ .inChunk ck' .allreduce := by
          intro _; constructor <;> intro h <;> cases h <;> first | exact hlr rfl | exact har rfl
        have hrunS : (((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment (.inChunk ck st)).run s.mem = some s.mem := by
          rw [d5SharedReduceLaunch_program_cta]
          cases st with
          | localReduce => exact False.elim (hlr rfl)
          | allreduce => exact False.elim (har rfl)
          | preWait | afterPre | poll0 | poll1 | postArrive | postWait =>
            simp only [sharedCtaProgram, hact, hsg, and_self, ↓reduceIte, Segment.ofStmts_run_view, stepStmts, Option.map_some, DistState.setView_view]
        have hrdS : (((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment (.inChunk ck st)).reads s.mem = ∅ := by
          rw [d5SharedReduceLaunch_program_cta]
          cases st with
          | localReduce => exact False.elim (hlr rfl)
          | allreduce => exact False.elim (har rfl)
          | preWait | afterPre | poll0 | poll1 | postArrive | postWait =>
            simp [sharedCtaProgram, hact, Segment.ofStmts, stmtsFoot]
        have hwrS : (((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment (.inChunk ck st)).writes s.mem = ∅ := by
          rw [d5SharedReduceLaunch_program_cta]
          cases st with
          | localReduce => exact False.elim (hlr rfl)
          | allreduce => exact False.elim (har rfl)
          | preWait | afterPre | poll0 | poll1 | postArrive | postWait =>
            simp [sharedCtaProgram, hact, Segment.ofStmts, stmtsFoot]
        obtain ⟨tMem', hrunT, hrdT, hwrT, hcv', hcellT, hotherT, _⟩ :=
          scaled_cut_segment_pure (P := P) (hP := hP) (twoChunks := twoChunks) (w := w) hact hgT hpure
        have hstepS : step (d5SharedReduceLaunch P hP twoChunks Bool.true w) s (.agent (cta r p))
            { s with mem := s.mem, history := s.history ++ [.segment (cta r p) ∅ ∅],
                     pc := Function.update s.pc (cta r p) ((((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).next (.inChunk ck st) s.mem).cursor) } := by
          have hst' := step.segment (l := d5SharedReduceLaunch P hP twoChunks Bool.true w) (s := s) (a := cta r p) (pc := .inChunk ck st)
            (seg := ((d5SharedReduceLaunch P hP twoChunks Bool.true w).program (cta r p)).segment (.inChunk ck st)) (mem := s.mem)
            atPC rfl (by rw [d5SharedReduceLaunch_program_cta]; rfl) (by rw [hrdS, hwrS]; intro q hq; rcases hq with hq | hq <;> cases hq) hrunS
          simpa [hrdS, hwrS] using hst'
        have hstepT : step (scaledLaunch P hP twoChunks w) t (.agent (cta r p))
            { t with mem := tMem', history := t.history ++ [.segment (cta r p) ∅ ∅],
                     pc := Function.update t.pc (cta r p) ((((scaledLaunch P hP twoChunks w).program (cta r p)).next (.inChunk ck st) t.mem).cursor) } := by
          have hst' := step.segment (l := scaledLaunch P hP twoChunks w) (s := t) (a := cta r p) (pc := .inChunk ck st)
            (seg := ((scaledLaunch P hP twoChunks w).program (cta r p)).segment (.inChunk ck st)) (mem := tMem')
            atPCT rfl (by rw [scaledLaunch_program_cta]; rfl) (by rw [hrdT, hwrT]; intro q hq; rcases hq with hq | hq <;> cases hq) hrunT
          simpa [hrdT, hwrT] using hst'
        refine ⟨_, _, hstepS, hstepT, ?_, huniqS s.mem ∅ ∅ hrunS hrdS hwrS, huniqT tMem' ∅ ∅ hrunT hrdT hwrT⟩
        refine ⟨hpcUpd, by rw [htrSeg, htrSegT, hsim.traceEq], fun hsm => by rw [hsim.histEq hsm],
          by rw [htrSeg]; exact hsim.noInit, hsim.pendS, hsim.pendT, ?_, hsim.d4View,
          hnextGuardT tMem' (by cases st with | localReduce => exact False.elim (hlr rfl) | allreduce => exact False.elim (har rfl) | preWait | afterPre | poll0 | poll1 | postArrive | postWait => exact hcv') hotherT,
          ?_, ?_, ?_, ?_, ?_, ?_, hsim.frameUnwritten⟩
        · intro b hb
          by_cases hba : b = cta r p
          · subst hba; exact ⟨r, p, rfl⟩
          · simp only [Function.update_of_ne hba] at hb; exact hsim.pcDom b hb
        · intro r' c; rw [hcellT, hcellT]; exact hsim.gemmCells r' c
        · intro r' ck'; rw [hcellT]; exact hsim.gemmDoneEq r' ck'
        · intro r' ck'; rw [hcellT]; exact hsim.topkDoneEq r' ck'
        · intro r' c; rw [hcellT]; exact hsim.reduceRel r' c
        · intro r' p' ck' hpass
          rw [hcellT]
          apply hsim.reduceWritten r' p' ck'
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
            simp only [Function.update_self, hnextS] at hpass
            cases st with
            | localReduce => exact False.elim (hlr rfl)
            | allreduce => exact False.elim (har rfl)
            | preWait | poll0 | poll1 | postArrive | postWait =>
              simpa [fixedGroup, fixedCont, Next.cursor, pcPassedLocal, atPC] using hpass
            | afterPre =>
              by_cases hp0 : p.val = 0 <;>
                simpa [fixedGroup, fixedCont, hp0, Next.cursor, pcPassedLocal, atPC] using hpass
          · simpa [Function.update_of_ne heq] using hpass
        · intro r' p' ck' hpass
          rw [hcellT]
          apply hsim.outWritten r' p' ck'
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
            simp only [Function.update_self, hnextS] at hpass
            cases st with
            | localReduce => exact False.elim (hlr rfl)
            | allreduce => exact False.elim (har rfl)
            | preWait | poll0 | poll1 | postArrive | postWait =>
              simpa [fixedGroup, fixedCont, Next.cursor, pcPassedAllReduce, atPC] using hpass
            | afterPre =>
              by_cases hp0 : p.val = 0 <;>
                simpa [fixedGroup, fixedCont, hp0, Next.cursor, pcPassedAllReduce, atPC] using hpass
          · simpa [Function.update_of_ne heq] using hpass

private theorem sim_fire_preserve {P : Nat} {hP : 0 < P} {twoChunks : Bool} {stride_m : Nat}
    {effInp : Inputs P twoChunks} {init : DistState} {w : CellWrites}
    {s t : Config (ScaledPC twoChunks)} {r : Fin 2} {p : Fin P} {pc : ScaledPC twoChunks} {g : SiteGroup}
    {k : List (Option MemCell) → ScaledPC twoChunks} {memS' memT' : DistState} {v : Option MemCell}
    (hsim : SimCfg P hP twoChunks stride_m effInp init s t)
    (atPC : s.pc (cta r p) = some (.waiting (g.head.emission (cta r p)) [] k))
    (hact : activePC p pc = Bool.true)
    (hfg : fixedGroup P twoChunks r p pc = some g)
    (hkEq : ∀ vs, k vs = fixedCont p pc)
    (hcgNext : CutGuard P twoChunks r p (fixedCont p pc) (t.mem.view (cta r p)))
    (hlocST : ∀ a', DistState.SameLocal a' s.mem memS' ∧ DistState.SameLocal a' t.mem memT')
    (hmemCase : (memS' = s.mem ∧ memT' = t.mem) ∨
      ∃ (r0 : Fin 2) (ck0 : Fin (chunkCount twoChunks)),
        memS' = w.put s.mem (topkDoneCell r0.val ck0.val) (.of .nat 1) ∧
        memT' = w.put t.mem (topkDoneCell r0.val ck0.val) (.of .nat 1)) :
    SimCfg P hP twoChunks stride_m effInp init
      { mem := memS', history := s.history ++ [.issued (cta r p) (g.head.emission (cta r p))],
        pending := [], pc := Function.update s.pc (cta r p) (some (.ready (k [v]))) }
      { mem := memT', history := t.history ++ [.issued (cta r p) (g.head.emission (cta r p))],
        pending := [], pc := Function.update t.pc (cta r p) (some (.ready (k [v]))) } := by
  have hactNext : activePC p (fixedCont p pc) = Bool.true := by
    cases pc with
    | start => rfl
    | inChunk ck st =>
      cases st with
      | localReduce | preWait | postArrive | postWait => rfl
      | afterPre => by_cases hp0 : p.val = 0 <;> simp [fixedCont, activePC, hp0]
      | poll0 | poll1 => simpa [fixedCont, activePC] using hact
      | allreduce =>
        simp only [fixedGroup] at hfg; split at hfg
        · rename_i hlt; simp [fixedCont, hlt, activePC]
        · cases hfg
  have htrS : ({ mem := memS', history := s.history ++ [.issued (cta r p) (g.head.emission (cta r p))], pending := [] } : Machine).trace =
      s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?, fixedGroup_actor_eq hfg]
  have htrT : ({ mem := memT', history := t.history ++ [.issued (cta r p) (g.head.emission (cta r p))], pending := [] } : Machine).trace =
      t.trace ++ [(cta r p, (g.head.emission (cta r p)).event)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?, fixedGroup_actor_eq hfg]
  refine ⟨by rw [hsim.pcEq], by rw [htrS, htrT, hsim.traceEq], fun hsm => by rw [hsim.histEq hsm], ?_, rfl, rfl,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [htrS]; intro e he tr
    rcases List.mem_append.mp he with he | he
    · exact hsim.noInit e he tr
    · rw [List.mem_singleton.mp he]; exact fixedGroup_not_initiate hfg tr
  · intro b hb
    by_cases hba : b = cta r p
    · subst hba; exact ⟨r, p, rfl⟩
    · simp only [Function.update_of_ne hba] at hb; exact hsim.pcDom b hb
  · intro r' p'
    exact (d4ReduceView_of_sameLocal (hlocST (cta r' p')).1).mp (hsim.d4View r' p')
  · intro r' p'
    by_cases heq : cta r' p' = cta r p
    · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
      simp only [Function.update_self, hkEq]
      refine ⟨hactNext, ?_⟩
      cases hfc : fixedCont p pc with
      | start => rw [hfc] at hcgNext; exact (initView_of_sameLocal (hlocST (cta r p)).2).mp hcgNext
      | inChunk ck _ => rw [hfc] at hcgNext; exact (coreView_of_sameLocal (hlocST (cta r p)).2).mp hcgNext
    · simp only [Function.update_of_ne heq]
      have ho := hsim.tGuard r' p'
      cases hpc' : t.pc (cta r' p') with
      | none => trivial
      | some cur =>
        rw [hpc'] at ho
        cases cur with
        | ready pc' =>
          refine ⟨ho.1, ?_⟩
          cases pc' with
          | start => exact (initView_of_sameLocal (hlocST (cta r' p')).2).mp ho.2
          | inChunk ck _ => exact (coreView_of_sameLocal (hlocST (cta r' p')).2).mp ho.2
        | waiting h' tr' k' =>
          rcases ho with ⟨pc', g', hact', hfg', hh', htr', hk', hcg'⟩
          refine ⟨pc', g', hact', hfg', hh', htr', hk', ?_⟩
          cases hfc : fixedCont p' pc' with
          | start => rw [hfc] at hcg'; exact (initView_of_sameLocal (hlocST (cta r' p')).2).mp hcg'
          | inChunk ck _ => rw [hfc] at hcg'; exact (coreView_of_sameLocal (hlocST (cta r' p')).2).mp hcg'
  · intro r' c
    rcases hmemCase with ⟨rfl, rfl⟩ | ⟨r0, ck0, rfl, rfl⟩
    · exact hsim.gemmCells r' c
    · have hne1 : (⟨.global r'.val, "grouped_gemm_out_ptr", c.val⟩ : Addr) ≠ topkDoneCell r0.val ck0.val := by
        intro h; have := congrArg Addr.region h; simp [topkDoneCell] at this
      have hne2 : (⟨.global r'.val, "grouped_gemm_out_ptr", stride_m + c.val⟩ : Addr) ≠ topkDoneCell r0.val ck0.val := by
        intro h; have := congrArg Addr.region h; simp [topkDoneCell] at this
      have hne3 : gemmCell P twoChunks r'.val 1 c.val ≠ topkDoneCell r0.val ck0.val := by
        intro h; have := congrArg Addr.region h; simp [gemmCell, topkDoneCell] at this
      rw [w.read_other _ _ _ _ hne1, w.read_other _ _ _ _ hne2,
          w.read_other _ _ _ _ (by simpa [gemmCell] using hne1),
          w.read_other _ _ _ _ hne3]
      exact hsim.gemmCells r' c
  · intro r' ck'
    rcases hmemCase with ⟨rfl, rfl⟩ | ⟨r0, ck0, rfl, rfl⟩
    · exact hsim.gemmDoneEq r' ck'
    · have hne : gemmDoneCell r'.val ck'.val ≠ topkDoneCell r0.val ck0.val := by
        intro h; have := congrArg Addr.region h; simp [gemmDoneCell, topkDoneCell] at this
      rw [w.read_other _ _ _ _ hne, w.read_other _ _ _ _ hne]; exact hsim.gemmDoneEq r' ck'
  · intro r' ck'
    rcases hmemCase with ⟨rfl, rfl⟩ | ⟨r0, ck0, rfl, rfl⟩
    · exact hsim.topkDoneEq r' ck'
    · by_cases hq : topkDoneCell r'.val ck'.val = topkDoneCell r0.val ck0.val
      · rw [hq, w.read_same, w.read_same]
      · rw [w.read_other _ _ _ _ hq, w.read_other _ _ _ _ hq]; exact hsim.topkDoneEq r' ck'
  · intro r' c
    rcases hmemCase with ⟨rfl, rfl⟩ | ⟨r0, ck0, rfl, rfl⟩
    · exact hsim.reduceRel r' c
    · have hne := addr_ne_topkDone_of_reduce r' r0 c.val ck0.val
      rw [w.read_other _ _ _ _ hne, w.read_other _ _ _ _ hne]; exact hsim.reduceRel r' c
  · intro r' p' ck' hpass
    have hpass0 : pcPassedLocal twoChunks (s.pc (cta r' p')) ck' := by
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
        simp only [Function.update_self, hkEq] at hpass
        cases hfc : fixedCont p pc with
        | start => rw [hfc] at hpass; cases hpass
        | inChunk c0 st0 =>
          rw [hfc] at hpass
          cases st0 <;> simpa [atPC, pcPassedLocal, hkEq, hfc] using hpass
      · simpa [Function.update_of_ne heq] using hpass
    obtain ⟨u, huS, huT⟩ := hsim.reduceWritten r' p' ck' hpass0
    rcases hmemCase with ⟨rfl, rfl⟩ | ⟨r0, ck0, rfl, rfl⟩
    · exact ⟨u, huS, huT⟩
    · have hne := addr_ne_topkDone_of_reduce r' r0 (ck'.val * P + p'.val) ck0.val
      rw [w.read_other _ _ _ _ hne, w.read_other _ _ _ _ hne]; exact ⟨u, huS, huT⟩
  · intro r' p' ck' hpass
    have hpass0 : pcPassedAllReduce twoChunks (s.pc (cta r' p')) ck' := by
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
        simp only [Function.update_self, hkEq] at hpass
        cases hfc : fixedCont p pc with
        | start => rw [hfc] at hpass; cases hpass
        | inChunk c0 st0 =>
          rw [hfc] at hpass
          cases st0 <;> simpa [atPC, pcPassedAllReduce, hkEq, hfc] using hpass
      · simpa [Function.update_of_ne heq] using hpass
    obtain ⟨u, huS, huT⟩ := hsim.outWritten r' p' ck' hpass0
    rcases hmemCase with ⟨rfl, rfl⟩ | ⟨r0, ck0, rfl, rfl⟩
    · exact ⟨u, huS, huT⟩
    · have hne := addr_ne_topkDone_of_out r' r0 (ck'.val * P + p'.val) ck0.val
      rw [w.read_other _ _ _ _ hne, w.read_other _ _ _ _ hne]; exact ⟨u, huS, huT⟩
  · intro q hnw
    rcases hmemCase with ⟨rfl, rfl⟩ | ⟨r0, ck0, rfl, rfl⟩
    · exact hsim.frameUnwritten q hnw
    · have hne : q ≠ topkDoneCell r0.val ck0.val := fun h => hnw (h ▸ topkDoneCell_written r0 ck0)
      rw [w.read_other _ _ _ _ hne]; exact hsim.frameUnwritten q hnw

private theorem sim_step_forward {P : Nat} {hP : 0 < P} {twoChunks : Bool} {stride_m : Nat}
    {effInp : Inputs P twoChunks} {init : DistState} {w : CellWrites}
    {s t s' : Config (ScaledPC twoChunks)} {ch : Choice}
    (hsim : SimCfg P hP twoChunks stride_m effInp init s t)
    (hst : step (d5SharedReduceLaunch P hP twoChunks Bool.true w) s ch s') :
    ∃ t', step (scaledLaunch P hP twoChunks w) t ch t' ∧
      SimCfg P hP twoChunks stride_m effInp init s' t' := by
  cases hst with
  | @segment a pc segS memS atPC hcode hown hacc hrunS =>
    obtain ⟨r, p, rfl⟩ := hsim.pcDom a (by simp [atPC])
    obtain ⟨s0, t0, _, hstepT, hsim', huniqS, _⟩ := sim_segment_step_both hsim atPC
    have hEq := huniqS _ (step.segment atPC hcode hown hacc hrunS)
    subst hEq; exact ⟨t0, hstepT, hsim'⟩
  | @fire a h tr k finalS vs atPC owned events =>
    obtain ⟨r, p, rfl⟩ := hsim.pcDom a (by simp [atPC])
    have atPCT : t.pc (cta r p) = some (.waiting h tr k) := by rw [← hsim.pcEq]; exact atPC
    have htg := hsim.tGuard r p
    rw [atPCT] at htg
    rcases htg with ⟨pc, g, hact, hfg, rfl, rfl, hkEq, hcgNext⟩
    obtain ⟨memS', pendS', v, hfS, rfl, rfl⟩ := fireGroup_singleton events
    cases events with
    | cons haccS hfreeS hordS _ _ =>
      have hfireT : ∃ memT',
          Fire (scaledLaunch P hP twoChunks w) t.toMachine (g.head.emission (cta r p)) memT' [] v ∧
          pendS' = [] ∧
          (∀ a', DistState.SameLocal a' s.mem memS' ∧ DistState.SameLocal a' t.mem memT') ∧
          ((memS' = s.mem ∧ memT' = t.mem) ∨
           ∃ (r0 : Fin 2) (ck0 : Fin (chunkCount twoChunks)),
             memS' = w.put s.mem (topkDoneCell r0.val ck0.val) (.of .nat 1) ∧
             memT' = w.put t.mem (topkDoneCell r0.val ck0.val) (.of .nat 1)) := by
        cases pc with
        | start =>
          simp [fixedGroup, gWaitGemmS] at hfg; subst hfg
          cases hfS with | wait _ _ _ _ _ old hread hena =>
            have hreadT := (simCfg_count_eq (w := w) hsim (Or.inr ⟨r, ⟨0, by cases twoChunks <;> simp [chunkCount]⟩, Or.inl rfl⟩)).symm.trans hread
            exact ⟨t.mem, hsim.pendT ▸ .wait _ _ _ _ _ old hreadT hena, hsim.pendS, fun _ => ⟨rfl, rfl⟩, Or.inl ⟨rfl, rfl⟩⟩
        | inChunk ck st =>
          cases st with
          | localReduce | postArrive =>
            simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
            cases hfS with | bump _ _ old hread =>
              have hreadT : ∀ h, t.toMachine.count? (scaledLaunch P hP twoChunks w).initialCount (RepairedSourceConsumer.gridBar r) = some old :=
                fun h => (simCfg_count_eq (w := w) hsim (Or.inl (fun p h0 => by cases h0))).symm.trans (hread h)
              exact ⟨t.mem, hsim.pendT ▸ .bump _ _ old hreadT, hsim.pendS, fun _ => ⟨rfl, rfl⟩, Or.inl ⟨rfl, rfl⟩⟩
          | preWait | postWait =>
            simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
            cases hfS with | wait _ _ _ _ _ old hread hena =>
              have hreadT := (simCfg_count_eq (w := w) hsim (Or.inl (fun p h0 => by cases h0))).symm.trans hread
              exact ⟨t.mem, hsim.pendT ▸ .wait _ _ _ _ _ old hreadT hena, hsim.pendS, fun _ => ⟨rfl, rfl⟩, Or.inl ⟨rfl, rfl⟩⟩
          | afterPre =>
            simp only [fixedGroup] at hfg; split at hfg
            · cases hfg; cases hfS with | store =>
                exact ⟨w.put t.mem (topkDoneCell r.val ck.val) (.of .nat 1), hsim.pendT ▸ .store _ _ _ _,
                  hsim.pendS, fun a' => ⟨w.local_frame .., w.local_frame ..⟩, Or.inr ⟨r, ck, rfl, rfl⟩⟩
            · cases hfg; cases hfS with | bump _ _ old hread =>
                have hreadT : ∀ h, t.toMachine.count? (scaledLaunch P hP twoChunks w).initialCount (RepairedSourceConsumer.gridBar r) = some old :=
                  fun h => (simCfg_count_eq (w := w) hsim (Or.inl (fun p h0 => by cases h0))).symm.trans (hread h)
                exact ⟨t.mem, hsim.pendT ▸ .bump _ _ old hreadT, hsim.pendS, fun _ => ⟨rfl, rfl⟩, Or.inl ⟨rfl, rfl⟩⟩
          | poll0 =>
            simp [fixedGroup, gPollTopkS] at hfg; subst hfg
            cases hfS with | wait _ _ _ _ _ old hread hena =>
              have hreadT := (simCfg_count_eq (w := w) hsim (Or.inr ⟨0, ck, Or.inr rfl⟩)).symm.trans hread
              exact ⟨t.mem, hsim.pendT ▸ .wait _ _ _ _ _ old hreadT hena, hsim.pendS, fun _ => ⟨rfl, rfl⟩, Or.inl ⟨rfl, rfl⟩⟩
          | poll1 =>
            simp [fixedGroup, gPollTopkS] at hfg; subst hfg
            cases hfS with | wait _ _ _ _ _ old hread hena =>
              have hreadT := (simCfg_count_eq (w := w) hsim (Or.inr ⟨1, ck, Or.inr rfl⟩)).symm.trans hread
              exact ⟨t.mem, hsim.pendT ▸ .wait _ _ _ _ _ old hreadT hena, hsim.pendS, fun _ => ⟨rfl, rfl⟩, Or.inl ⟨rfl, rfl⟩⟩
          | allreduce =>
            simp only [fixedGroup] at hfg; split at hfg
            · rename_i hlt; cases hfg; cases hfS with | wait _ _ _ _ _ old hread hena =>
                have hreadT := (simCfg_count_eq (w := w) hsim (Or.inr ⟨r, ⟨ck.val + 1, hlt⟩, Or.inl rfl⟩)).symm.trans hread
                exact ⟨t.mem, hsim.pendT ▸ .wait _ _ _ _ _ old hreadT hena, hsim.pendS, fun _ => ⟨rfl, rfl⟩, Or.inl ⟨rfl, rfl⟩⟩
            · cases hfg
      obtain ⟨memT', hfT, rfl, hlocST, hmemCase⟩ := hfireT
      have hfgT : FireGroup (scaledLaunch P hP twoChunks w) (cta r p) t.toMachine [g.head.emission (cta r p)]
          { mem := memT', history := t.history ++ [.issued (cta r p) (g.head.emission (cta r p))], pending := [] } [v] :=
        .cons haccS (by simpa [hsim.traceEq] using hfreeS)
          (by intro hpf; rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> simp [hsim.pendT] at ho)
          hfT (.nil _)
      exact ⟨_, .fire atPCT owned hfgT, sim_fire_preserve (v := v) hsim atPC hact hfg hkEq hcgNext hlocST hmemCase⟩
  | @deliver _ _ _ _ _ outstanding =>
    simp [hsim.pendS] at outstanding

private theorem sim_step_backward {P : Nat} {hP : 0 < P} {twoChunks : Bool} {stride_m : Nat}
    {effInp : Inputs P twoChunks} {init : DistState} {w : CellWrites}
    {s t t' : Config (ScaledPC twoChunks)} {ch : Choice}
    (hsim : SimCfg P hP twoChunks stride_m effInp init s t)
    (hst : step (scaledLaunch P hP twoChunks w) t ch t') :
    ∃ s', step (d5SharedReduceLaunch P hP twoChunks Bool.true w) s ch s' ∧
      SimCfg P hP twoChunks stride_m effInp init s' t' := by
  cases hst with
  | @segment a pc segT memT atPCT hcode hown hacc hrunT =>
    have atPC : s.pc a = some (.ready pc) := by rw [hsim.pcEq]; exact atPCT
    obtain ⟨r, p, rfl⟩ := hsim.pcDom a (by simp [atPC])
    obtain ⟨s0, t0, hstepS, _, hsim', _, huniqT⟩ := sim_segment_step_both hsim atPC
    have hEq := huniqT _ (step.segment atPCT hcode hown hacc hrunT)
    subst hEq; exact ⟨s0, hstepS, hsim'⟩
  | @fire a h tr k finalT vs atPCT owned events =>
    have atPC : s.pc a = some (.waiting h tr k) := by rw [hsim.pcEq]; exact atPCT
    obtain ⟨r, p, rfl⟩ := hsim.pcDom a (by simp [atPC])
    have htg := hsim.tGuard r p
    rw [atPCT] at htg
    rcases htg with ⟨pc, g, hact, hfg, rfl, rfl, hkEq, hcgNext⟩
    obtain ⟨memT', pendT', v, hfT, rfl, rfl⟩ := fireGroup_singleton events
    cases events with
    | cons haccT hfreeT hordT _ _ =>
      have hfireS : ∃ memS',
          Fire (d5SharedReduceLaunch P hP twoChunks Bool.true w) s.toMachine (g.head.emission (cta r p)) memS' [] v ∧
          pendT' = [] ∧
          (∀ a', DistState.SameLocal a' s.mem memS' ∧ DistState.SameLocal a' t.mem memT') ∧
          ((memS' = s.mem ∧ memT' = t.mem) ∨
           ∃ (r0 : Fin 2) (ck0 : Fin (chunkCount twoChunks)),
             memS' = w.put s.mem (topkDoneCell r0.val ck0.val) (.of .nat 1) ∧
             memT' = w.put t.mem (topkDoneCell r0.val ck0.val) (.of .nat 1)) := by
        cases pc with
        | start =>
          simp [fixedGroup, gWaitGemmS] at hfg; subst hfg
          cases hfT with | wait _ _ _ _ _ old hread hena =>
            have hreadS := (simCfg_count_eq (w := w) hsim (Or.inr ⟨r, ⟨0, by cases twoChunks <;> simp [chunkCount]⟩, Or.inl rfl⟩)).trans hread
            exact ⟨s.mem, hsim.pendS ▸ .wait _ _ _ _ _ old hreadS hena, hsim.pendT, fun _ => ⟨rfl, rfl⟩, Or.inl ⟨rfl, rfl⟩⟩
        | inChunk ck st =>
          cases st with
          | localReduce | postArrive =>
            simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
            cases hfT with | bump _ _ old hread =>
              have hreadS : ∀ h, s.toMachine.count? (d5SharedReduceLaunch P hP twoChunks Bool.true w).initialCount (RepairedSourceConsumer.gridBar r) = some old :=
                fun h => (simCfg_count_eq (w := w) hsim (Or.inl (fun p h0 => by cases h0))).trans (hread h)
              exact ⟨s.mem, hsim.pendS ▸ .bump _ _ old hreadS, hsim.pendT, fun _ => ⟨rfl, rfl⟩, Or.inl ⟨rfl, rfl⟩⟩
          | preWait | postWait =>
            simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
            cases hfT with | wait _ _ _ _ _ old hread hena =>
              have hreadS := (simCfg_count_eq (w := w) hsim (Or.inl (fun p h0 => by cases h0))).trans hread
              exact ⟨s.mem, hsim.pendS ▸ .wait _ _ _ _ _ old hreadS hena, hsim.pendT, fun _ => ⟨rfl, rfl⟩, Or.inl ⟨rfl, rfl⟩⟩
          | afterPre =>
            simp only [fixedGroup] at hfg; split at hfg
            · cases hfg; cases hfT with | store =>
                exact ⟨w.put s.mem (topkDoneCell r.val ck.val) (.of .nat 1), hsim.pendS ▸ .store _ _ _ _,
                  hsim.pendT, fun a' => ⟨w.local_frame .., w.local_frame ..⟩, Or.inr ⟨r, ck, rfl, rfl⟩⟩
            · cases hfg; cases hfT with | bump _ _ old hread =>
                have hreadS : ∀ h, s.toMachine.count? (d5SharedReduceLaunch P hP twoChunks Bool.true w).initialCount (RepairedSourceConsumer.gridBar r) = some old :=
                  fun h => (simCfg_count_eq (w := w) hsim (Or.inl (fun p h0 => by cases h0))).trans (hread h)
                exact ⟨s.mem, hsim.pendS ▸ .bump _ _ old hreadS, hsim.pendT, fun _ => ⟨rfl, rfl⟩, Or.inl ⟨rfl, rfl⟩⟩
          | poll0 =>
            simp [fixedGroup, gPollTopkS] at hfg; subst hfg
            cases hfT with | wait _ _ _ _ _ old hread hena =>
              have hreadS := (simCfg_count_eq (w := w) hsim (Or.inr ⟨0, ck, Or.inr rfl⟩)).trans hread
              exact ⟨s.mem, hsim.pendS ▸ .wait _ _ _ _ _ old hreadS hena, hsim.pendT, fun _ => ⟨rfl, rfl⟩, Or.inl ⟨rfl, rfl⟩⟩
          | poll1 =>
            simp [fixedGroup, gPollTopkS] at hfg; subst hfg
            cases hfT with | wait _ _ _ _ _ old hread hena =>
              have hreadS := (simCfg_count_eq (w := w) hsim (Or.inr ⟨1, ck, Or.inr rfl⟩)).trans hread
              exact ⟨s.mem, hsim.pendS ▸ .wait _ _ _ _ _ old hreadS hena, hsim.pendT, fun _ => ⟨rfl, rfl⟩, Or.inl ⟨rfl, rfl⟩⟩
          | allreduce =>
            simp only [fixedGroup] at hfg; split at hfg
            · rename_i hlt; cases hfg; cases hfT with | wait _ _ _ _ _ old hread hena =>
                have hreadS := (simCfg_count_eq (w := w) hsim (Or.inr ⟨r, ⟨ck.val + 1, hlt⟩, Or.inl rfl⟩)).trans hread
                exact ⟨s.mem, hsim.pendS ▸ .wait _ _ _ _ _ old hreadS hena, hsim.pendT, fun _ => ⟨rfl, rfl⟩, Or.inl ⟨rfl, rfl⟩⟩
            · cases hfg
      obtain ⟨memS', hfS, rfl, hlocST, hmemCase⟩ := hfireS
      have hfgS : FireGroup (d5SharedReduceLaunch P hP twoChunks Bool.true w) (cta r p) s.toMachine [g.head.emission (cta r p)]
          { mem := memS', history := s.history ++ [.issued (cta r p) (g.head.emission (cta r p))], pending := [] } [v] :=
        .cons haccT (by simpa [← hsim.traceEq] using hfreeT)
          (by intro hpf; rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> simp [hsim.pendS] at ho)
          hfS (.nil _)
      exact ⟨_, .fire atPC owned hfgS, sim_fire_preserve (v := v) hsim atPC hact hfg hkEq hcgNext hlocST hmemCase⟩
  | @deliver _ _ _ _ _ outstanding =>
    simp [hsim.pendT] at outstanding

private theorem sim_run_forward {P : Nat} {hP : 0 < P} {twoChunks : Bool} {stride_m : Nat}
    {effInp : Inputs P twoChunks} {init : DistState} {w : CellWrites}
    {s t f : Config (ScaledPC twoChunks)} {sched : Schedule}
    (hsim : SimCfg P hP twoChunks stride_m effInp init s t)
    (hrun : Run (d5SharedReduceLaunch P hP twoChunks Bool.true w) s sched f) :
    ∃ tFinal, Run (scaledLaunch P hP twoChunks w) t sched tFinal ∧
      SimCfg P hP twoChunks stride_m effInp init f tFinal := by
  induction hrun generalizing t with
  | nil _ => exact ⟨t, .nil _, hsim⟩
  | cons st _ ih =>
    obtain ⟨t1, hst1, hsim1⟩ := sim_step_forward hsim st
    obtain ⟨tf, hrf, hsimf⟩ := ih hsim1
    exact ⟨tf, .cons hst1 hrf, hsimf⟩

private theorem sim_run_backward {P : Nat} {hP : 0 < P} {twoChunks : Bool} {stride_m : Nat}
    {effInp : Inputs P twoChunks} {init : DistState} {w : CellWrites}
    {s t tFinal : Config (ScaledPC twoChunks)} {sched : Schedule}
    (hsim : SimCfg P hP twoChunks stride_m effInp init s t)
    (hrun : Run (scaledLaunch P hP twoChunks w) t sched tFinal) :
    ∃ f, Run (d5SharedReduceLaunch P hP twoChunks Bool.true w) s sched f ∧
      SimCfg P hP twoChunks stride_m effInp init f tFinal := by
  induction hrun generalizing s with
  | nil _ => exact ⟨s, .nil _, hsim⟩
  | cons st _ ih =>
    obtain ⟨s1, hst1, hsim1⟩ := sim_step_backward hsim st
    obtain ⟨f, hrf, hsimf⟩ := ih hsim1
    exact ⟨f, .cons hst1 hrf, hsimf⟩

/-! ### Section 5: Composed launch judgments (`DRF`, `¬ Fault`, `Safe`, `Completes`, `CanCompleteFromEveryPrefix`, `ImplementsAll`) -/

private theorem launch_meta_eq (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) :
    (d5SharedReduceLaunch P hP twoChunks Bool.true w).reach = (scaledLaunch P hP twoChunks w).reach ∧
    (d5SharedReduceLaunch P hP twoChunks Bool.true w).roster = (scaledLaunch P hP twoChunks w).roster ∧
    (d5SharedReduceLaunch P hP twoChunks Bool.true w).initialCount = (scaledLaunch P hP twoChunks w).initialCount :=
  ⟨rfl, rfl, by funext c; cases c <;> rfl⟩

private theorem dataRace_d5SharedReduce_iff_scaled (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    (h : History) :
    DataRace (d5SharedReduceLaunch P hP twoChunks Bool.true w) h ↔
      DataRace (scaledLaunch P hP twoChunks w) h := by
  have ⟨hreach, hrost, hinit⟩ := launch_meta_eq P hP twoChunks w
  have hround : ∀ p i j, RoundEdge (d5SharedReduceLaunch P hP twoChunks Bool.true w) h p i j ↔
      RoundEdge (scaledLaunch P hP twoChunks w) h p i j := by
    intro p i j; simp only [RoundEdge, hreach, hrost, hinit]
  have hcount : ∀ p i j, CountingEdge (d5SharedReduceLaunch P hP twoChunks Bool.true w) h p i j ↔
      CountingEdge (scaledLaunch P hP twoChunks w) h p i j := by
    intro p i j; simp only [CountingEdge, hreach]
  have hbar : ∀ p i j, BarrierCompletionEdge (d5SharedReduceLaunch P hP twoChunks Bool.true w) h p i j ↔
      BarrierCompletionEdge (scaledLaunch P hP twoChunks w) h p i j := by
    intro p i j; simp only [BarrierCompletionEdge, hround]
  have hquiet : ∀ p i j, QuietCompletionEdge (d5SharedReduceLaunch P hP twoChunks Bool.true w) h p i j ↔
      QuietCompletionEdge (scaledLaunch P hP twoChunks w) h p i j := by
    intro p i j
    simp only [QuietCompletionEdge, hreach, hcount]
    have hcG : ∀ p' i' j',
        CountingEdge { d5SharedReduceLaunch P hP twoChunks Bool.true w with reach := .global } h p' i' j' ↔
        CountingEdge { scaledLaunch P hP twoChunks w with reach := .global } h p' i' j' := by
      intro p' i' j'; simp only [CountingEdge]
    simp only [hcG]
  have hdirect : ∀ p i j, DirectHB (d5SharedReduceLaunch P hP twoChunks Bool.true w) h p i j ↔
      DirectHB (scaledLaunch P hP twoChunks w) h p i j := by
    intro p i j; simp only [DirectHB, hreach, hround, hcount, hbar, hquiet]
  have hhb : ∀ p i j, HB (d5SharedReduceLaunch P hP twoChunks Bool.true w) h p i j ↔
      HB (scaledLaunch P hP twoChunks w) h p i j := by
    intro p i j
    have hfun : DirectHB (d5SharedReduceLaunch P hP twoChunks Bool.true w) h p =
        DirectHB (scaledLaunch P hP twoChunks w) h p := by
      funext a b; exact propext (hdirect p a b)
    simp only [HB, hfun]
  simp only [DataRace, hhb]

/-- **Headline Theorem 4 (`DRF`):**
`d5SharedReduceLaunch P hP twoChunks Bool.true w` is data-race-free on every reachable prefix
(zero `CountingEdge`s; inherits the repaired single-counter `RoundEdge` + release/acquire `ReadsFrom` proof). -/
theorem d5SharedReduce_drf (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState} (hv : SharedValidInit P twoChunks inp init) :
    DRF (d5SharedReduceLaunch P hP twoChunks Bool.true w) init := by
  intro sched f hrun
  obtain ⟨tFinal, hrunT, hsimF⟩ := sim_run_forward (simCfg_init hv) hrun
  rw [hsimF.histEq rfl, dataRace_d5SharedReduce_iff_scaled]
  exact scaled_drf P hP twoChunks w (shadowInit_valid hv (effectiveInputs P twoChunks (totalCols P twoChunks) init)) sched tFinal hrunT

/-- **Headline Theorem 5 (`¬ Fault`):**
Every reachable configuration of `d5SharedReduceLaunch P hP twoChunks Bool.true w` is fault-free. -/
theorem d5SharedReduce_no_fault (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState} (hv : SharedValidInit P twoChunks inp init) :
    ∀ sched final, Run (d5SharedReduceLaunch P hP twoChunks Bool.true w)
      ((d5SharedReduceLaunch P hP twoChunks Bool.true w).initial init) sched final →
      ¬ Fault (d5SharedReduceLaunch P hP twoChunks Bool.true w) final := by
  intro sched final hrun hfault
  obtain ⟨tFinal, hrunT, hsimF⟩ := sim_run_forward (simCfg_init hv) hrun
  apply scaled_no_fault P hP twoChunks w (shadowInit_valid hv (effectiveInputs P twoChunks (totalCols P twoChunks) init)) sched tFinal hrunT
  rcases hfault with ⟨a, cursor, hpc, hnoStep, hbad⟩ | ⟨o, ho, _⟩
  · left
    refine ⟨a, cursor, by rw [← hsimF.pcEq]; exact hpc, ?_, ?_⟩
    · rintro ⟨nextT, hstT⟩
      obtain ⟨nextS, hstS, _⟩ := sim_step_backward hsimF hstT
      exact hnoStep ⟨nextS, hstS⟩
    · cases cursor with
      | ready _ => trivial
      | waiting h tr k =>
        intro ⟨hown, hblkT⟩
        apply hbad
        refine ⟨hown, ?_⟩
        obtain ⟨r, p, rfl⟩ := hsimF.pcDom a (by simp [hpc])
        have hpcT : tFinal.pc (cta r p) = some (.waiting h tr k) := by rw [← hsimF.pcEq]; exact hpc
        have htg := hsimF.tGuard r p
        rw [hpcT] at htg
        rcases htg with ⟨pc, g, hact, hfg, rfl, rfl, _, _⟩
        rcases hblkT with ⟨pre, x, post, mid, vs, heq, hpre, hacc, hfree, hwhy⟩
        cases pre with
        | nil =>
          cases heq
          cases hpre
          refine ⟨[], g.head.emission (cta r p), [], final.toMachine, [], rfl, .nil _, hacc,
            by simpa [← hsimF.traceEq] using hfree, ?_⟩
          rcases hwhy with hpf | ⟨c, cmp, n, m, actual, hdata, hev, hread, hdis⟩
          · exfalso; rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> simp [hsimF.pendT] at ho
          · right
            refine ⟨c, cmp, n, m, actual, hdata, hev, ?_, hdis⟩
            have hcOK : (∀ p0, c ≠ .word p0) ∨ (∃ (r0 : Fin 2) (ch0 : Fin (chunkCount twoChunks)),
                c = .word (gemmDoneCell r0.val ch0.val) ∨ c = .word (topkDoneCell r0.val ch0.val)) := by
              cases pc with
              | start =>
                simp [fixedGroup, gWaitGemmS, SiteEvent.emission] at hfg hev; subst hfg
                cases hev; exact Or.inr ⟨r, ⟨0, by cases twoChunks <;> simp [chunkCount]⟩, Or.inl rfl⟩
              | inChunk ck st =>
                cases st with
                | localReduce | postArrive => simp [fixedGroup, RepairedSourceConsumer.gBumpGrid, SiteEvent.emission] at hfg hev; subst hfg; cases hev
                | preWait | postWait =>
                  simp [fixedGroup, RepairedSourceConsumer.gWaitGrid, SiteEvent.emission] at hfg hev; subst hfg; cases hev
                  exact Or.inl (fun p0 h0 => by cases h0)
                | afterPre =>
                  simp only [fixedGroup] at hfg; split at hfg <;> (cases hfg; simp [SiteEvent.emission, gStoreTopkS, RepairedSourceConsumer.gBumpGrid] at hev)
                | poll0 =>
                  simp [fixedGroup, gPollTopkS, SiteEvent.emission] at hfg hev; subst hfg; cases hev
                  exact Or.inr ⟨0, ck, Or.inr rfl⟩
                | poll1 =>
                  simp [fixedGroup, gPollTopkS, SiteEvent.emission] at hfg hev; subst hfg; cases hev
                  exact Or.inr ⟨1, ck, Or.inr rfl⟩
                | allreduce =>
                  simp only [fixedGroup] at hfg; split at hfg
                  · rename_i hlt; cases hfg; simp only [SiteEvent.emission, gWaitGemmS, Event.wait.injEq] at hev
                    rcases hev with ⟨rfl, _, _, _⟩
                    exact Or.inr ⟨r, ⟨ck.val + 1, hlt⟩, Or.inl rfl⟩
                  · cases hfg
            exact (simCfg_count_eq (w := w) hsimF hcOK).trans hread
        | cons y ys =>
          simp only [List.cons_append, List.cons.injEq] at heq
          cases ys <;> simp at heq
  · simp [hsimF.pendS] at ho

/-- **Headline Theorem 6 (`Safe`):**
`d5SharedReduceLaunch P hP twoChunks Bool.true w` is `Safe` (`SoundLaunch ∧ DRF ∧ ¬ Fault`). -/
theorem d5SharedReduce_safe (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState} (hv : SharedValidInit P twoChunks inp init) :
    Safe (d5SharedReduceLaunch P hP twoChunks Bool.true w) init :=
  ⟨d5SharedReduce_sound P hP twoChunks w,
   d5SharedReduce_drf P hP twoChunks w hv,
   d5SharedReduce_no_fault P hP twoChunks w hv⟩

/-- **Headline Theorem 7 (`CanCompleteFromEveryPrefix`):**
Every reachable prefix of `d5SharedReduceLaunch P hP twoChunks Bool.true w` can be extended
to a completed run. -/
theorem d5SharedReduce_can_complete_from_every_prefix (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState} (hv : SharedValidInit P twoChunks inp init) :
    CanCompleteFromEveryPrefix (d5SharedReduceLaunch P hP twoChunks Bool.true w) init := by
  intro sched f hrun
  obtain ⟨t, hrunT, hsim⟩ := sim_run_forward (simCfg_init hv) hrun
  obtain ⟨rest, tFinal, hrunRestT, hcompT⟩ :=
    scaled_can_complete_from_every_prefix P hP twoChunks w
      (shadowInit_valid hv (effectiveInputs P twoChunks (totalCols P twoChunks) init)) sched t hrunT
  obtain ⟨fFinal, hrunRestS, hsimFinal⟩ := sim_run_backward hsim hrunRestT
  refine ⟨rest, fFinal, hrunRestS, ?_, fun o ho => by simp [hsimFinal.pendS] at ho⟩
  intro a; rw [hsimFinal.pcEq]; exact hcompT.1 a

/-- **Headline Theorem 8 (`Completes`):**
`d5SharedReduceLaunch P hP twoChunks Bool.true w` admits a completing, race-free execution. -/
theorem d5SharedReduce_completes (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState} (hv : SharedValidInit P twoChunks inp init) :
    Completes (d5SharedReduceLaunch P hP twoChunks Bool.true w) init := by
  obtain ⟨rest, final, hrun, hcomp⟩ :=
    d5SharedReduce_can_complete_from_every_prefix P hP twoChunks w hv [] _ (Run.nil _)
  exact ⟨rest, final, hrun, hcomp, d5SharedReduce_drf P hP twoChunks w hv rest final hrun⟩

private theorem colDecomp {P : Nat} (hP : 0 < P) (twoChunks : Bool) (c : Fin (totalCols P twoChunks)) :
    ∃ (ch : Fin (chunkCount twoChunks)) (p : Fin P), c.val = ch.val * P + p.val := by
  have hlt : c.val < chunkCount twoChunks * P := c.isLt
  have hch : c.val / P < chunkCount twoChunks :=
    Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
  refine ⟨⟨c.val / P, hch⟩, ⟨c.val % P, Nat.mod_lt _ hP⟩, ?_⟩
  have hdm := Nat.div_add_mod c.val P
  rw [Nat.mul_comm] at hdm
  exact hdm.symm

/-- **Headline Theorem 9 (`ImplementsAll`):**
Every completed run of `d5SharedReduceLaunch P hP twoChunks Bool.true w` (literally executing
D4's compiled `VeriTile.Bench.MoeReduceRS.reduceTopkNoBiasBody` as its local top-k reduction
segment) produces the exact signed S7.3 `Reference.output` in `symm_output_buffer`, the exact
local top-k sum in `symm_reduce_buffer`, and preserves all exterior cells (`sharedPost`). -/
theorem d5SharedReduce_implements_all (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState} (hv : SharedValidInit P twoChunks inp init) :
    ImplementsAll (d5SharedReduceLaunch P hP twoChunks Bool.true w) init
      (fun f => sharedPost P twoChunks inp init f.mem) := by
  refine ⟨d5SharedReduce_safe P hP twoChunks w hv, fun sched f hrun hcomp => ?_⟩
  obtain ⟨tFinal, hrunT, hsimF⟩ := sim_run_forward (simCfg_init hv) hrun
  have hcompT : Complete tFinal :=
    ⟨fun a => by rw [← hsimF.pcEq]; exact hcomp.1 a, fun o ho => by simp [hsimF.pendT] at ho⟩
  have hEffEq : effectiveInputs P twoChunks (totalCols P twoChunks) init = inp := effectiveInputs_eq_inp hv
  have hpostT := (scaled_implements_all P hP twoChunks w
    (shadowInit_valid hv (effectiveInputs P twoChunks (totalCols P twoChunks) init))).2 sched tFinal hrunT hcompT
  rw [hEffEq] at hpostT
  refine ⟨?_, ?_, hsimF.frameUnwritten⟩
  · intro dst c
    obtain ⟨ch, p, hcEq⟩ := colDecomp hP twoChunks c
    have hpass : pcPassedAllReduce twoChunks (f.pc (cta dst p)) ch := by
      rw [hcomp.1 (cta dst p)]; trivial
    obtain ⟨u, huS, huT⟩ := hsimF.outWritten dst p ch hpass
    have hrefT := hpostT.1 dst c
    rw [hcEq] at hrefT ⊢
    rw [huT] at hrefT
    have huEq : u = expectedOutput inp dst c := by
      have h1 : (MemCell.of .bf16 (some u)).readAs .bf16 = (MemCell.of .bf16 (some (expectedOutput inp dst c))).readAs .bf16 :=
        congrArg (fun cell => cell.readAs .bf16) hrefT
      simp only [MemCell.readAs, MemCell.of, ↓reduceDIte, cast_eq] at h1
      exact Option.some.inj (Option.some.inj h1)
    rw [huS, huEq]
  · intro r c
    obtain ⟨ch, p, hcEq⟩ := colDecomp hP twoChunks c
    have hpass : pcPassedLocal twoChunks (f.pc (cta r p)) ch := by
      rw [hcomp.1 (cta r p)]; trivial
    obtain ⟨u, huS, huT⟩ := hsimF.reduceWritten r p ch hpass
    have hrefT := hpostT.2.1 r c
    rw [hcEq] at hrefT ⊢
    rw [huT] at hrefT
    have huEq : u = inp r 0 c + inp r 1 c := by
      have h1 : (MemCell.of .bf16 (some u)).readAs .bf16 = (MemCell.of .bf16 (some (inp r 0 c + inp r 1 c))).readAs .bf16 :=
        congrArg (fun cell => cell.readAs .bf16) hrefT
      simp only [MemCell.readAs, MemCell.of, ↓reduceDIte, cast_eq] at h1
      exact Option.some.inj (Option.some.inj h1)
    rw [huS, huEq]

/-! ### Section 6: Two load-bearing must-fail negative controls on the exact same shared-reduce launch -/

/-- **Negative Control 2 (Launch-level stride mismatch refutes `ImplementsAll`):**
On the exact same repaired launch `d5SharedReduceLaunch P hP twoChunks Bool.true w`, if the
caller initializes `stride_m` to any value whose slot-1 cell differs from `inp 0 1 0` (e.g.
passing `stride_m = 0` or `stride_m = N_per_chunk` instead of `stride_m = totalCols P twoChunks`),
a completed run still finishes cleanly but stores the wrong sum into `symm_reduce_buffer`,
refuting `ImplementsAll ... sharedPost`. -/
theorem d5SharedReduce_stride_mismatch_not_implements_all
    (P : Nat) (hP : 0 < P) (twoChunks : Bool) (stride_m : Nat) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState}
    (hv : SharedValidInitWithStride P twoChunks stride_m inp init)
    (hne : fp16ReadReal (init.cell ⟨.global 0, "grouped_gemm_out_ptr", stride_m⟩) ≠
           inp 0 1 ⟨0, by cases twoChunks <;> simp [totalCols, chunkCount] <;> omega⟩) :
    ¬ ImplementsAll (d5SharedReduceLaunch P hP twoChunks Bool.true w) init
      (fun f => sharedPost P twoChunks inp init f.mem) := by
  intro himp
  let effInp := effectiveInputs P twoChunks stride_m init
  have hshV := shadowInit_valid hv effInp
  obtain ⟨sched, tFinal, hrunT, hcompT, _⟩ := scaled_completes P hP twoChunks w hshV
  obtain ⟨fFinal, hrunS, hsimF⟩ := sim_run_backward (simCfg_init hv) hrunT
  have hcompS : Complete fFinal :=
    ⟨fun a => by rw [hsimF.pcEq]; exact hcompT.1 a, fun o ho => by simp [hsimF.pendS] at ho⟩
  have hpostS := himp.2 sched fFinal hrunS hcompS
  have hpostT := (scaled_implements_all P hP twoChunks w hshV).2 sched tFinal hrunT hcompT
  let ch0 : Fin (chunkCount twoChunks) := ⟨0, by cases twoChunks <;> simp [chunkCount]⟩
  let p0 : Fin P := ⟨0, hP⟩
  let c0 : Fin (totalCols P twoChunks) := ⟨0, by cases twoChunks <;> simp [totalCols, chunkCount] <;> omega⟩
  have hpass : pcPassedLocal twoChunks (fFinal.pc (cta 0 p0)) ch0 := by
    rw [hcompS.1 (cta 0 p0)]; trivial
  obtain ⟨u, huS, huT⟩ := hsimF.reduceWritten 0 p0 ch0 hpass
  have hS0 := hpostS.2.1 0 c0
  have hT0 := hpostT.2.1 0 c0
  simp only [ch0, p0, c0, Nat.zero_mul, Nat.zero_add] at huS huT hS0 hT0
  rw [huS] at hS0
  rw [huT] at hT0
  have huEq1 : u = inp 0 0 c0 + inp 0 1 c0 := by
    have h1 := congrArg (fun cell => cell.readAs .fp16) hS0
    simp only [MemCell.readAs, MemCell.of, ↓reduceDIte, cast_eq] at h1
    exact Option.some.inj (Option.some.inj h1)
  have huEq2 : u = effInp 0 0 c0 + effInp 0 1 c0 := by
    have h1 := congrArg (fun cell => cell.readAs .bf16) hT0
    simp only [MemCell.readAs, MemCell.of, ↓reduceDIte, cast_eq] at h1
    exact Option.some.inj (Option.some.inj h1)
  have h0Eq : effInp 0 0 c0 = inp 0 0 c0 := by
    have h0 := hv.2.2.2.2 0 0 c0
    simp only [effInp, effectiveInputs, Fin.val_zero, ↓reduceIte, c0]
    simp only [gemmCell, Fin.val_zero, Nat.zero_mul, Nat.zero_add, c0] at h0
    rw [h0, fp16ReadReal_of_fp16]
  have h1Eq : effInp 0 1 c0 = fp16ReadReal (init.cell ⟨.global 0, "grouped_gemm_out_ptr", stride_m⟩) := by
    simp [effInp, effectiveInputs, c0]
  have hsumEq : inp 0 0 c0 + inp 0 1 c0 = inp 0 0 c0 + fp16ReadReal (init.cell ⟨.global 0, "grouped_gemm_out_ptr", stride_m⟩) := by
    rw [← huEq1, huEq2, h0Eq, h1Eq]
  exact hne (add_left_cancel hsumEq).symm

private abbrev idx1 {P : Nat} (hP2 : 2 ≤ P) : Fin P :=
  ⟨1, Nat.lt_of_lt_of_le (by decide) hP2⟩

/-- Lightweight invariant for the unrepaired (`withPreBarrier = false`) race witness construction. -/
private structure NoPreState (P : Nat) (hP2 : 2 ≤ P) (twoChunks : Bool) (w : CellWrites)
    (s : Config (ScaledPC twoChunks)) : Prop where
  pendNil : s.pending = []
  noInit : ∀ e ∈ s.trace, ∀ tr, e.2 ≠ .initiate tr
  noDeliv : ∀ x ∈ s.history, ∀ a tr st, x ≠ .delivered a tr st
  noGemmRel : ∀ x ∈ s.history, ∀ e c m, x.event? = some e → e.2.releaseOf? = some (c, m) →
    c ≠ .word (gemmDoneCell 0 0)
  noGemmBump : ∀ x ∈ s.history, ∀ e b, x.event? = some e → e.2.bump? = some b →
    b.counter ≠ .word (gemmDoneCell 0 0)
  noProg01 : ∀ x ∈ s.history, x.program? ≠ some (cta 0 (idx1 hP2))
  d4View : ∀ (r : Fin 2) (p : Fin P), D4ReduceView 1 P (totalCols P twoChunks) p.val P (s.mem.view (cta r p))
  gemmDone0 : ∀ r : Fin 2, s.mem.cell (gemmDoneCell r.val 0) = .of .nat 1
  pc01 : s.pc (cta 0 (idx1 hP2)) = some (.ready .start)

private theorem noPreState_init (P : Nat) (hP2 : 2 ≤ P) (twoChunks : Bool) (w : CellWrites)
    {inp : Inputs P twoChunks} {init : DistState} (hv : SharedValidInit P twoChunks inp init) :
    NoPreState P hP2 twoChunks w ((d5SharedReduceLaunch P (by omega) twoChunks Bool.false w).initial init) := by
  refine ⟨rfl, by simp [Launch.initial, Machine.trace], by simp [Launch.initial],
    by simp [Launch.initial], by simp [Launch.initial], by simp [Launch.initial], ?_,
    fun r => hv.2.2.1 r ⟨0, by cases twoChunks <;> simp [chunkCount]⟩,
    by simp [Launch.initial, d5SharedReduceLaunch_start_cta]⟩
  intro r p
  exact d4ReduceView_of_context (hv.2.1 r p)

private theorem noPre_step_pure {P : Nat} {hP2 : 2 ≤ P} {twoChunks : Bool} {w : CellWrites}
    {s : Config (ScaledPC twoChunks)} {r : Fin 2} {p : Fin P} {pc : ScaledPC twoChunks}
    (hs : NoPreState P hP2 twoChunks w s)
    (hne01 : cta r p ≠ cta 0 (idx1 hP2))
    (hact : activePC p pc = Bool.true)
    (hpure : ∀ ck, pc ≠ .inChunk ck .localReduce ∧ pc ≠ .inChunk ck .allreduce)
    (atPC : s.pc (cta r p) = some (.ready pc)) :
    ∃ s', step (d5SharedReduceLaunch P (by omega) twoChunks Bool.false w) s (.agent (cta r p)) s' ∧
      NoPreState P hP2 twoChunks w s' ∧
      s'.mem = s.mem ∧ s'.trace = s.trace ∧
      s'.pc = Function.update s.pc (cta r p) (match sharedGroup P twoChunks Bool.false r p pc with
        | none => none
        | some g => some (.waiting (g.head.emission (cta r p)) [] (fun _ => sharedCont Bool.false p pc))) := by
  have hsg : SharedGuard P p (s.mem.view (cta r p)) := ⟨totalCols P twoChunks, hs.d4View r p⟩
  have hrunS : (((d5SharedReduceLaunch P (by omega) twoChunks Bool.false w).program (cta r p)).segment pc).run s.mem = some s.mem := by
    rw [d5SharedReduceLaunch_program_cta]
    cases pc with
    | start => simp only [sharedCtaProgram, hact, hsg, and_self, ↓reduceIte, Segment.ofStmts_run_view, stepStmts, Option.map_some, DistState.setView_view]
    | inChunk ck st =>
      cases st with
      | localReduce => exact False.elim ((hpure ck).1 rfl)
      | allreduce => exact False.elim ((hpure ck).2 rfl)
      | preWait | afterPre | poll0 | poll1 | postArrive | postWait =>
        simp only [sharedCtaProgram, hact, hsg, and_self, ↓reduceIte, Segment.ofStmts_run_view, stepStmts, Option.map_some, DistState.setView_view]
  have hrdS : (((d5SharedReduceLaunch P (by omega) twoChunks Bool.false w).program (cta r p)).segment pc).reads s.mem = ∅ := by
    rw [d5SharedReduceLaunch_program_cta]
    cases pc with
    | start => simp [sharedCtaProgram, hact, Segment.ofStmts, stmtsFoot]
    | inChunk ck st =>
      cases st with
      | localReduce => exact False.elim ((hpure ck).1 rfl)
      | allreduce => exact False.elim ((hpure ck).2 rfl)
      | preWait | afterPre | poll0 | poll1 | postArrive | postWait =>
        simp [sharedCtaProgram, hact, Segment.ofStmts, stmtsFoot]
  have hwrS : (((d5SharedReduceLaunch P (by omega) twoChunks Bool.false w).program (cta r p)).segment pc).writes s.mem = ∅ := by
    rw [d5SharedReduceLaunch_program_cta]
    cases pc with
    | start => simp [sharedCtaProgram, hact, Segment.ofStmts, stmtsFoot]
    | inChunk ck st =>
      cases st with
      | localReduce => exact False.elim ((hpure ck).1 rfl)
      | allreduce => exact False.elim ((hpure ck).2 rfl)
      | preWait | afterPre | poll0 | poll1 | postArrive | postWait =>
        simp [sharedCtaProgram, hact, Segment.ofStmts, stmtsFoot]
  have hst := step.segment (l := d5SharedReduceLaunch P (by omega) twoChunks Bool.false w) (s := s) (a := cta r p) (pc := pc)
    (seg := ((d5SharedReduceLaunch P (by omega) twoChunks Bool.false w).program (cta r p)).segment pc) (mem := s.mem)
    atPC rfl (by rw [d5SharedReduceLaunch_program_cta]; rfl) (by rw [hrdS, hwrS]; intro q hq; rcases hq with hq | hq <;> cases hq) hrunS
  have htr : ({ mem := s.mem, history := s.history ++ [.segment (cta r p) ((((d5SharedReduceLaunch P (by omega) twoChunks Bool.false w).program (cta r p)).segment pc).reads s.mem) ((((d5SharedReduceLaunch P (by omega) twoChunks Bool.false w).program (cta r p)).segment pc).writes s.mem)], pending := s.pending } : Machine).trace = s.trace := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  refine ⟨_, hst, ?_, rfl, htr, ?_⟩
  · refine ⟨hs.pendNil, by rw [htr]; exact hs.noInit, ?_, ?_, ?_, ?_, hs.d4View, hs.gemmDone0, ?_⟩
    · intro x hx a tr st'
      rcases List.mem_append.mp hx with hx | hx
      · exact hs.noDeliv x hx a tr st'
      · rw [List.mem_singleton.mp hx]; intro hc; cases hc
    · intro x hx e c m he
      rcases List.mem_append.mp hx with hx | hx
      · exact hs.noGemmRel x hx e c m he
      · rw [List.mem_singleton.mp hx] at he; cases he
    · intro x hx e b he
      rcases List.mem_append.mp hx with hx | hx
      · exact hs.noGemmBump x hx e b he
      · rw [List.mem_singleton.mp hx] at he; cases he
    · intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact hs.noProg01 x hx
      · rw [List.mem_singleton.mp hx]; simp [Occurrence.program?, hne01]
    · simp [Function.update_of_ne (Ne.symm hne01), hs.pc01]
  · rw [d5SharedReduceLaunch_program_cta]
    simp only [sharedCtaProgram, hact, hsg, and_self, ↓reduceIte]
    cases sharedGroup P twoChunks Bool.false r p pc <;> rfl

private theorem noPre_step_localReduce {P : Nat} {hP2 : 2 ≤ P} {twoChunks : Bool} {w : CellWrites}
    {s : Config (ScaledPC twoChunks)} {r : Fin 2} {p : Fin P}
    (hs : NoPreState P hP2 twoChunks w s)
    (hne01 : cta r p ≠ cta 0 (idx1 hP2))
    (atPC : s.pc (cta r p) = some (.ready (.inChunk ⟨0, by cases twoChunks <;> simp [chunkCount]⟩ .localReduce))) :
    ∃ s', step (d5SharedReduceLaunch P (by omega) twoChunks Bool.false w) s (.agent (cta r p)) s' ∧
      NoPreState P hP2 twoChunks w s' ∧
      s'.trace = s.trace ∧
      (∀ (r' : Fin 2) (ch' : Fin (chunkCount twoChunks)), s'.mem.cell (topkDoneCell r'.val ch'.val) = s.mem.cell (topkDoneCell r'.val ch'.val)) ∧
      s'.pc = Function.update s.pc (cta r p) (match sharedGroup P twoChunks Bool.false r p (.inChunk ⟨0, by cases twoChunks <;> simp [chunkCount]⟩ .localReduce) with
        | none => none
        | some g => some (.waiting (g.head.emission (cta r p)) [] (fun _ => sharedCont Bool.false p (.inChunk ⟨0, by cases twoChunks <;> simp [chunkCount]⟩ .localReduce)))) := by
  have hP : 0 < P := by omega
  have hdv := hs.d4View r p
  have hsg : SharedGuard P p (s.mem.view (cta r p)) := ⟨totalCols P twoChunks, hdv⟩
  have hpid : p.val < 1 * P := by simp [p.isLt]
  have hdiv : p.val / P = 0 := Nat.div_eq_of_lt p.isLt
  have hmod : p.val % P = p.val := Nat.mod_eq_of_lt p.isLt
  obtain ⟨σ', hrun4, hrd4, hwr4, _, hframe4, hdv', hother4, _, _⟩ :=
    d4Reduce_segment_general 1 P (totalCols P twoChunks) (0 * P) r p.val hP hpid s.mem (by simpa [cta] using hdv)
  let ch0 : Fin (chunkCount twoChunks) := ⟨0, by cases twoChunks <;> simp [chunkCount]⟩
  have hch0 : ch0.val = 0 := rfl
  have hrunS : (((d5SharedReduceLaunch P hP twoChunks Bool.false w).program (cta r p)).segment (.inChunk ch0 .localReduce)).run s.mem = some σ' := by
    rw [d5SharedReduceLaunch_program_cta]; dsimp only [sharedCtaProgram]; rw [if_pos ⟨rfl, hsg⟩, hch0]; exact hrun4
  have hrdS : (((d5SharedReduceLaunch P hP twoChunks Bool.false w).program (cta r p)).segment (.inChunk ch0 .localReduce)).reads s.mem =
      {⟨.global r.val, "grouped_gemm_out_ptr", 0 * P + p.val⟩,
       ⟨.global r.val, "grouped_gemm_out_ptr", totalCols P twoChunks + (0 * P + p.val)⟩} := by
    rw [d5SharedReduceLaunch_program_cta]; dsimp only [sharedCtaProgram]; rw [if_pos ⟨rfl, hsg⟩, hch0]
    simpa [hdiv, hmod, Nat.zero_mul, Nat.zero_add, Nat.one_mul] using hrd4
  have hwrS : (((d5SharedReduceLaunch P hP twoChunks Bool.false w).program (cta r p)).segment (.inChunk ch0 .localReduce)).writes s.mem =
      {reduceCell r.val (0 * P + p.val)} := by
    rw [d5SharedReduceLaunch_program_cta]; dsimp only [sharedCtaProgram]; rw [if_pos ⟨rfl, hsg⟩, hch0]
    simpa [hdiv, hmod, reduceCell] using hwr4
  have hframeS : ∀ q, q ≠ reduceCell r.val (0 * P + p.val) → σ'.cell q = s.mem.cell q := by
    simpa [hdiv, hmod, reduceCell] using hframe4
  have hst := step.segment (l := d5SharedReduceLaunch P hP twoChunks Bool.false w) (s := s) (a := cta r p) (pc := .inChunk ch0 .localReduce)
    (seg := ((d5SharedReduceLaunch P hP twoChunks Bool.false w).program (cta r p)).segment (.inChunk ch0 .localReduce)) (mem := σ')
    atPC rfl (by rw [d5SharedReduceLaunch_program_cta]; rfl)
    (by
      rw [hrdS, hwrS]; intro q hq
      refine ⟨?_, not_inFlight_of_noInit hs.noInit q⟩
      rcases hq with (rfl | rfl) | rfl <;> exact accessibleAt_local_global r p _ _)
    hrunS
  have htr : ({ mem := σ', history := s.history ++ [.segment (cta r p) ((((d5SharedReduceLaunch P hP twoChunks Bool.false w).program (cta r p)).segment (.inChunk ch0 .localReduce)).reads s.mem) ((((d5SharedReduceLaunch P hP twoChunks Bool.false w).program (cta r p)).segment (.inChunk ch0 .localReduce)).writes s.mem)], pending := s.pending } : Machine).trace = s.trace := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  refine ⟨_, hst, ?_, htr, fun r' ch' => hframeS _ (Ne.symm (addr_ne_topkDone_of_reduce r r' _ _)), ?_⟩
  · refine ⟨hs.pendNil, by rw [htr]; exact hs.noInit, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro x hx a tr st'
      rcases List.mem_append.mp hx with hx | hx
      · exact hs.noDeliv x hx a tr st'
      · rw [List.mem_singleton.mp hx]; intro hc; cases hc
    · intro x hx e c m he
      rcases List.mem_append.mp hx with hx | hx
      · exact hs.noGemmRel x hx e c m he
      · rw [List.mem_singleton.mp hx] at he; cases he
    · intro x hx e b he
      rcases List.mem_append.mp hx with hx | hx
      · exact hs.noGemmBump x hx e b he
      · rw [List.mem_singleton.mp hx] at he; cases he
    · intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact hs.noProg01 x hx
      · rw [List.mem_singleton.mp hx]; simp [Occurrence.program?, hne01]
    · intro r' p'
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm; simpa [cta] using hdv'
      · exact (d4ReduceView_of_sameLocal (hother4 (cta r' p') heq)).mp (hs.d4View r' p')
    · intro r'; rw [hframeS _ (Ne.symm (addr_ne_gemmDone_of_reduce r r' _ _))]; exact hs.gemmDone0 r'
    · simp [Function.update_of_ne (Ne.symm hne01), hs.pc01]
  · rw [d5SharedReduceLaunch_program_cta]
    simp only [sharedCtaProgram, activePC, hsg, and_self, ↓reduceIte]
    cases sharedGroup P twoChunks Bool.false r p (.inChunk ch0 .localReduce) <;> rfl

private def waitRetVal (c : Counter) (old : Nat) : Option MemCell :=
  match c with | .word _ => some (.of .nat old) | _ => none

private theorem count_word_nat {initF : Counter → Nat} {m : Machine} {p : Addr} {n : Nat}
    (h : m.mem.cell p = .of .nat n) :
    m.count? initF (.word p) = some n := by
  unfold Machine.count?
  dsimp only
  rw [h]
  simp [MemCell.readAs, MemCell.of]

private theorem noPre_step_fire_wait {P : Nat} {hP2 : 2 ≤ P} {twoChunks : Bool} {w : CellWrites}
    {s : Config (ScaledPC twoChunks)} {r : Fin 2} {p : Fin P}
    {c : Counter} {cmp : Cmp} {n : Nat} {m : Mode} {k : List (Option MemCell) → ScaledPC twoChunks} {old : Nat}
    (hs : NoPreState P hP2 twoChunks w s)
    (hne01 : cta r p ≠ cta 0 (idx1 hP2))
    (atPC : s.pc (cta r p) = some (.waiting ⟨cta r p, .wait c cmp n m, .noValue⟩ [] k))
    (hacc : (Event.wait c cmp n m).AccessibleBy RepairedSourceConsumer.isSymm (cta r p))
    (hread : s.toMachine.count? (d5SharedReduceLaunch P (by omega) twoChunks Bool.false w).initialCount c = some old)
    (hena : cmp.holds old n) :
    ∃ s', step (d5SharedReduceLaunch P (by omega) twoChunks Bool.false w) s (.agent (cta r p)) s' ∧
      NoPreState P hP2 twoChunks w s' ∧
      s'.mem = s.mem ∧
      s'.trace = s.trace ++ [(cta r p, .wait c cmp n m)] ∧
      s'.pc = Function.update s.pc (cta r p) (some (.ready (k [waitRetVal c old]))) := by
  have hfg : FireGroup (d5SharedReduceLaunch P (by omega) twoChunks Bool.false w) (cta r p) s.toMachine
      [⟨cta r p, .wait c cmp n m, .noValue⟩]
      { mem := s.mem, history := s.history ++ [.issued (cta r p) ⟨cta r p, .wait c cmp n m, .noValue⟩], pending := s.pending }
      [waitRetVal c old] :=
    .cons hacc (fun _ q _ _ => not_inFlight_of_noInit hs.noInit q)
      (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> simp [hs.pendNil] at ho)
      (.wait (cta r p) c cmp n m old hread hena) (.nil _)
  have hown : ∀ x ∈ ([⟨cta r p, .wait c cmp n m, .noValue⟩] : List Emission), x.actor.within (cta r p) := by
    intro x hx; rw [List.mem_singleton.mp hx]; simp [cta, Agent.within, Agent.cta?]
  have hst := step.fire atPC hown hfg
  have htr : ({ mem := s.mem, history := s.history ++ [.issued (cta r p) ⟨cta r p, .wait c cmp n m, .noValue⟩], pending := s.pending } : Machine).trace =
      s.trace ++ [(cta r p, .wait c cmp n m)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  refine ⟨_, hst, ?_, rfl, htr, rfl⟩
  refine ⟨hs.pendNil, ?_, ?_, ?_, ?_, ?_, hs.d4View, hs.gemmDone0, by simp [Function.update_of_ne (Ne.symm hne01), hs.pc01]⟩
  · rw [htr]; intro e he tr
    rcases List.mem_append.mp he with he | he
    · exact hs.noInit e he tr
    · rw [List.mem_singleton.mp he]; simp
  · intro x hx a tr st'
    rcases List.mem_append.mp hx with hx | hx
    · exact hs.noDeliv x hx a tr st'
    · rw [List.mem_singleton.mp hx]; intro hc; cases hc
  · intro x hx e c' m' he hrel
    rcases List.mem_append.mp hx with hx | hx
    · exact hs.noGemmRel x hx e c' m' he hrel
    · rw [List.mem_singleton.mp hx] at he; cases he; simp [Event.releaseOf?] at hrel
  · intro x hx e b he hb
    rcases List.mem_append.mp hx with hx | hx
    · exact hs.noGemmBump x hx e b he hb
    · rw [List.mem_singleton.mp hx] at he; cases he; simp [Event.bump?] at hb
  · intro x hx
    rcases List.mem_append.mp hx with hx | hx
    · exact hs.noProg01 x hx
    · rw [List.mem_singleton.mp hx]; simp [Occurrence.program?, hne01]

private theorem noPre_step_fire_storeTopk {P : Nat} {hP2 : 2 ≤ P} {twoChunks : Bool} {w : CellWrites}
    {s : Config (ScaledPC twoChunks)} {r : Fin 2} {p : Fin P}
    {k : List (Option MemCell) → ScaledPC twoChunks}
    (hs : NoPreState P hP2 twoChunks w s)
    (hne01 : cta r p ≠ cta 0 (idx1 hP2))
    (atPC : s.pc (cta r p) = some (.waiting ((gStoreTopkS r 0).head.emission (cta r p)) [] k)) :
    ∃ s', step (d5SharedReduceLaunch P (by omega) twoChunks Bool.false w) s (.agent (cta r p)) s' ∧
      NoPreState P hP2 twoChunks w s' ∧
      s'.mem = w.put s.mem (topkDoneCell r.val 0) (.of .nat 1) ∧
      s'.trace = s.trace ++ [(cta r p, ((gStoreTopkS r 0).head.emission (cta r p)).event)] ∧
      s'.pc = Function.update s.pc (cta r p) (some (.ready (k [none]))) := by
  have hacc : (((gStoreTopkS r 0).head.emission (cta r p)).event).AccessibleBy RepairedSourceConsumer.isSymm (cta r p) := by
    intro _ q _ hq
    simp only [gStoreTopkS, SiteEvent.emission, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hq
    rcases hq with ⟨_, rfl, _⟩; exact accessibleAt_local_global r p _ _
  have hfg : FireGroup (d5SharedReduceLaunch P (by omega) twoChunks Bool.false w) (cta r p) s.toMachine
      [(gStoreTopkS r 0).head.emission (cta r p)]
      { mem := w.put s.mem (topkDoneCell r.val 0) (.of .nat 1),
        history := s.history ++ [.issued (cta r p) ((gStoreTopkS r 0).head.emission (cta r p))],
        pending := s.pending } [none] :=
    .cons hacc (fun _ q _ _ => not_inFlight_of_noInit hs.noInit q)
      (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> simp [hs.pendNil] at ho)
      (.store _ _ _ _) (.nil _)
  have hown : ∀ x ∈ [(gStoreTopkS r 0).head.emission (cta r p)], x.actor.within (cta r p) := by
    intro x hx; rw [List.mem_singleton.mp hx]; simp [cta, Agent.within, Agent.cta?, SiteEvent.emission, gStoreTopkS]
  have hst := step.fire atPC hown hfg
  have htr : ({ mem := w.put s.mem (topkDoneCell r.val 0) (.of .nat 1), history := s.history ++ [.issued (cta r p) ((gStoreTopkS r 0).head.emission (cta r p))], pending := s.pending } : Machine).trace =
      s.trace ++ [(cta r p, ((gStoreTopkS r 0).head.emission (cta r p)).event)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?, SiteEvent.emission, gStoreTopkS]
  refine ⟨_, hst, ?_, rfl, htr, rfl⟩
  refine ⟨hs.pendNil, ?_, ?_, ?_, ?_, ?_, fun r' p' => (d4ReduceView_of_sameLocal (w.local_frame ..)).mp (hs.d4View r' p'),
    fun r' => by rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; simp [gemmDoneCell, topkDoneCell] at this)]; exact hs.gemmDone0 r',
    by simp [Function.update_of_ne (Ne.symm hne01), hs.pc01]⟩
  · rw [htr]; intro e he tr
    rcases List.mem_append.mp he with he | he
    · exact hs.noInit e he tr
    · rw [List.mem_singleton.mp he]; simp [gStoreTopkS, SiteEvent.emission]
  · intro x hx a tr st'
    rcases List.mem_append.mp hx with hx | hx
    · exact hs.noDeliv x hx a tr st'
    · rw [List.mem_singleton.mp hx]; intro hc; cases hc
  · intro x hx e c' m' he hrel
    rcases List.mem_append.mp hx with hx | hx
    · exact hs.noGemmRel x hx e c' m' he hrel
    · rw [List.mem_singleton.mp hx] at he; cases he
      simp only [gStoreTopkS, SiteEvent.emission, Event.releaseOf?, AccessKind.writes,
        ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hrel
      rcases hrel with ⟨rfl, _⟩
      intro hc; have := congrArg Addr.region (Counter.word.inj hc); simp [topkDoneCell, gemmDoneCell] at this
  · intro x hx e b he hb
    rcases List.mem_append.mp hx with hx | hx
    · exact hs.noGemmBump x hx e b he hb
    · rw [List.mem_singleton.mp hx] at he; cases he; simp [gStoreTopkS, SiteEvent.emission, Event.bump?] at hb
  · intro x hx
    rcases List.mem_append.mp hx with hx | hx
    · exact hs.noProg01 x hx
    · rw [List.mem_singleton.mp hx]; simp [Occurrence.program?, hne01]

private theorem noPre_step_fire_bumpGrid {P : Nat} {hP2 : 2 ≤ P} {twoChunks : Bool} {w : CellWrites}
    {s : Config (ScaledPC twoChunks)} {r : Fin 2} {p : Fin P}
    {k : List (Option MemCell) → ScaledPC twoChunks}
    (hs : NoPreState P hP2 twoChunks w s)
    (hne01 : cta r p ≠ cta 0 (idx1 hP2))
    (atPC : s.pc (cta r p) = some (.waiting ((gBumpGrid r).head.emission (cta r p)) [] k)) :
    ∃ s', step (d5SharedReduceLaunch P (by omega) twoChunks Bool.false w) s (.agent (cta r p)) s' ∧
      NoPreState P hP2 twoChunks w s' ∧
      s'.mem = s.mem ∧
      s'.trace = s.trace ++ [(cta r p, ((gBumpGrid r).head.emission (cta r p)).event)] ∧
      s'.pc = Function.update s.pc (cta r p) (some (.ready (k [none]))) := by
  have hacc : (((gBumpGrid r).head.emission (cta r p)).event).AccessibleBy RepairedSourceConsumer.isSymm (cta r p) := by
    intro _ q _ hq; simp [gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses, gridBar] at hq
  let old := Counter.value (d5SharedReduceLaunch P (by omega) twoChunks Bool.false w).initialCount s.trace (gridBar r)
  have hread : SignalOp.add = SignalOp.add → s.toMachine.count? (d5SharedReduceLaunch P (by omega) twoChunks Bool.false w).initialCount (gridBar r) = some old :=
    fun _ => rfl
  have hfg : FireGroup (d5SharedReduceLaunch P (by omega) twoChunks Bool.false w) (cta r p) s.toMachine
      [(gBumpGrid r).head.emission (cta r p)]
      { mem := s.mem, history := s.history ++ [.issued (cta r p) ((gBumpGrid r).head.emission (cta r p))],
        pending := s.pending } [none] :=
    .cons hacc (fun _ q _ _ => not_inFlight_of_noInit hs.noInit q)
      (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> simp [hs.pendNil] at ho)
      (.bump _ _ old hread) (.nil _)
  have hown : ∀ x ∈ [(gBumpGrid r).head.emission (cta r p)], x.actor.within (cta r p) := by
    intro x hx; rw [List.mem_singleton.mp hx]; simp [cta, Agent.within, Agent.cta?, SiteEvent.emission, gBumpGrid]
  have hst := step.fire atPC hown hfg
  have htr : ({ mem := s.mem, history := s.history ++ [.issued (cta r p) ((gBumpGrid r).head.emission (cta r p))], pending := s.pending } : Machine).trace =
      s.trace ++ [(cta r p, ((gBumpGrid r).head.emission (cta r p)).event)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?, SiteEvent.emission, gBumpGrid]
  refine ⟨_, hst, ?_, rfl, htr, rfl⟩
  refine ⟨hs.pendNil, ?_, ?_, ?_, ?_, ?_, hs.d4View, hs.gemmDone0, by simp [Function.update_of_ne (Ne.symm hne01), hs.pc01]⟩
  · rw [htr]; intro e he tr
    rcases List.mem_append.mp he with he | he
    · exact hs.noInit e he tr
    · rw [List.mem_singleton.mp he]; simp [gBumpGrid, SiteEvent.emission]
  · intro x hx a tr st'
    rcases List.mem_append.mp hx with hx | hx
    · exact hs.noDeliv x hx a tr st'
    · rw [List.mem_singleton.mp hx]; intro hc; cases hc
  · intro x hx e c' m' he hrel
    rcases List.mem_append.mp hx with hx | hx
    · exact hs.noGemmRel x hx e c' m' he hrel
    · rw [List.mem_singleton.mp hx] at he; cases he
      simp [gBumpGrid, SiteEvent.emission, Event.releaseOf?] at hrel
      rcases hrel with ⟨rfl, _⟩; intro hc; cases hc
  · intro x hx e b he hb
    rcases List.mem_append.mp hx with hx | hx
    · exact hs.noGemmBump x hx e b he hb
    · rw [List.mem_singleton.mp hx] at he; cases he
      simp [gBumpGrid, SiteEvent.emission, Event.bump?] at hb
      subst hb; intro hc; cases hc
  · intro x hx
    rcases List.mem_append.mp hx with hx | hx
    · exact hs.noProg01 x hx
    · rw [List.mem_singleton.mp hx]; simp [Occurrence.program?, hne01]

private theorem counter_value_append_one (init : Counter → Nat) (tr : Trace) (x : Agent × Event) (c : Counter) :
    Counter.value init (tr ++ [x]) c =
      match x.2.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount else Counter.value init tr c
      | none => Counter.value init tr c := by
  unfold Counter.value
  rw [List.foldl_append]
  rfl

private theorem run_append {Q : Type} {l : Launch Q} {s t u : Config Q} {c1 c2 : Schedule}
    (r1 : Run l s c1 t) (r2 : Run l t c2 u) : Run l s (c1 ++ c2) u := by
  induction r1 with
  | nil _ => exact r2
  | cons st _ ih => exact .cons st (ih r2)

private theorem pure_ne_lr_ar {twoChunks : Bool} (ch : Fin (chunkCount twoChunks)) (st : ChunkStage)
    (h1 : st ≠ .localReduce) (h2 : st ≠ .allreduce) :
    ∀ ck, ScaledPC.inChunk ch st ≠ .inChunk ck .localReduce ∧ ScaledPC.inChunk ch st ≠ .inChunk ck .allreduce :=
  fun _ => ⟨fun h => h1 (by cases h; rfl), fun h => h2 (by cases h; rfl)⟩

/-- **Negative Control 1 (Omitting the pre-publish grid barrier after D4's `reduceTopkNoBiasBody` → `¬ DRF`):**
For any `P ≥ 2`, `twoChunks : Bool`, `w : CellWrites`, and any valid initial state `SharedValidInit P twoChunks inp init`,
setting `withPreBarrier = false` on `d5SharedReduceLaunch` admits a concrete reachable execution where
rank 1 CTA 1 reads `symm_reduce_buffer[rank=0, col=1]` in `.allreduce` before rank 0 CTA 1 writes it
in D4's `reduceTopkNoBiasBody`, with zero happens-before path between them (`DataRace` → `¬ DRF`). -/
theorem d5SharedReduce_no_preBarrier_not_drf (P : Nat) (hP2 : 2 ≤ P) (twoChunks : Bool)
    (w : CellWrites) {inp : Inputs P twoChunks} {init : DistState}
    (hv : SharedValidInit P twoChunks inp init) :
    ¬ DRF (d5SharedReduceLaunch P (by omega) twoChunks Bool.false w) init := by
  intro hdrf
  have hP : 0 < P := by omega
  let l := d5SharedReduceLaunch P hP twoChunks Bool.false w
  let ch0 : Fin (chunkCount twoChunks) := ⟨0, by cases twoChunks <;> simp [chunkCount]⟩
  have hch0 : ch0.val = 0 := rfl
  let p0 : Fin P := ⟨0, hP⟩
  let p1 : Fin P := idx1 hP2
  have hne00_01 : cta 0 p0 ≠ cta 0 p1 := by intro h; have := (cta_inj h).2; simp [p0, p1] at this
  have hne1_01 : ∀ q : Fin P, cta 1 q ≠ cta 0 p1 := by intro q h; have := (cta_inj h).1; simp at this
  let s0 := l.initial init
  have hs0 : NoPreState P hP2 twoChunks w s0 := noPreState_init P hP2 twoChunks w hv
  have hpc0 : ∀ (r : Fin 2) (q : Fin P), s0.pc (cta r q) = some (.ready .start) := fun r q => by
    simp [s0, l, Launch.initial, d5SharedReduceLaunch_start_cta]
  have haccGemm : ∀ (r : Fin 2) (q : Fin P),
      (Event.wait (.word (gemmDoneCell r.val 0)) .eq 1 (.atomic .gpu .acquire)).AccessibleBy RepairedSourceConsumer.isSymm (cta r q) := by
    intro r q _ addr _ hmem
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
    rcases hmem with ⟨_, rfl, _⟩; exact accessibleAt_local_global r q _ _
  have haccTopk : ∀ (r peer : Fin 2) (q : Fin P),
      (Event.wait (.word (topkDoneCell peer.val 0)) .eq 1 (.atomic .sys .acquire)).AccessibleBy RepairedSourceConsumer.isSymm (cta r q) := by
    intro r peer q _ addr _ hmem
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
    rcases hmem with ⟨_, rfl, _⟩
    exact ⟨trivial, Or.inr (by simp [topkDoneCell, RepairedSourceConsumer.isSymm])⟩
  -- Step 1: Rank 0 CTA 0 runs .start (seg+fire) -> .localReduce (seg + fire storeTopk(0,0)=1).
  obtain ⟨s1, st01, hs1, hmem1, htr1, hpc1⟩ :=
    noPre_step_pure (hP2 := hP2) hs0 hne00_01 rfl (fun _ => ⟨(fun h => by cases h), (fun h => by cases h)⟩) (hpc0 0 p0)
  obtain ⟨s2, st12, hs2, hmem2, htr2, hpc2⟩ :=
    noPre_step_fire_wait (hP2 := hP2) (k := fun _ => sharedCont Bool.false p0 .start) hs1 hne00_01
      (by rw [hpc1, Function.update_self]; rfl)
      (haccGemm 0 p0) (count_word_nat (by rw [hmem1]; exact hs0.gemmDone0 0)) rfl
  obtain ⟨s3, st23, hs3, htr3, htk3, hpc3⟩ :=
    noPre_step_localReduce (hP2 := hP2) hs2 hne00_01 (by rw [hpc2, Function.update_self]; rfl)
  obtain ⟨s4, st34, hs4, hmem4, htr4, hpc4⟩ :=
    noPre_step_fire_storeTopk (hP2 := hP2) (k := fun _ => sharedCont Bool.false p0 (.inChunk ch0 .localReduce)) hs3 hne00_01
      (by rw [hpc3, Function.update_self]; rfl)
  have htk0_s4 : s4.mem.cell (topkDoneCell 0 0) = .of .nat 1 := by
    rw [hmem4]; exact w.read_same s3.mem (topkDoneCell 0 0) (.of .nat 1)
  have hpc1_s4 : ∀ q : Fin P, s4.pc (cta 1 q) = some (.ready .start) := by
    intro q
    have hne : cta 1 q ≠ cta 0 p0 := by intro h; have := (cta_inj h).1; simp at this
    rw [hpc4, Function.update_of_ne hne, hpc3, Function.update_of_ne hne,
        hpc2, Function.update_of_ne hne, hpc1, Function.update_of_ne hne, hpc0]
  have hgb1_s4 : Counter.value l.initialCount s4.trace (gridBar 1) = 0 := by
    rw [htr4, counter_value_append_one, htr3, htr2, counter_value_append_one, htr1]
    simp [s0, Launch.initial, Machine.trace, Counter.value, gStoreTopkS, SiteEvent.emission, Event.bump?]
    rfl
  -- Step 2: Rank 1 CTA 0 runs .start -> .localReduce (stores topkDoneCell 1 0 = 1) -> .poll0 -> .poll1 -> .postArrive (gridBar 1 := 1) -> .postWait.
  obtain ⟨s5, st45, hs5, hmem5, htr5, hpc5⟩ :=
    noPre_step_pure (hP2 := hP2) hs4 (hne1_01 p0) rfl (fun _ => ⟨(fun h => by cases h), (fun h => by cases h)⟩) (hpc1_s4 p0)
  obtain ⟨s6, st56, hs6, hmem6, htr6, hpc6⟩ :=
    noPre_step_fire_wait (hP2 := hP2) (k := fun _ => sharedCont Bool.false p0 .start) hs5 (hne1_01 p0)
      (by rw [hpc5, Function.update_self]; rfl)
      (haccGemm 1 p0) (count_word_nat (by rw [hmem5]; exact hs4.gemmDone0 1)) rfl
  obtain ⟨s7, st67, hs7, htr7, htk7, hpc7⟩ :=
    noPre_step_localReduce (hP2 := hP2) hs6 (hne1_01 p0) (by rw [hpc6, Function.update_self]; rfl)
  obtain ⟨s8, st78, hs8, hmem8, htr8, hpc8⟩ :=
    noPre_step_fire_storeTopk (hP2 := hP2) (k := fun _ => sharedCont Bool.false p0 (.inChunk ch0 .localReduce)) hs7 (hne1_01 p0)
      (by rw [hpc7, Function.update_self]; rfl)
  have htk0_s8 : s8.mem.cell (topkDoneCell 0 0) = .of .nat 1 := by
    rw [hmem8, w.read_other _ _ _ _ (by intro h; have := congrArg Addr.space h; simp [topkDoneCell] at this)]
    have h70 : s7.mem.cell (topkDoneCell 0 0) = s6.mem.cell (topkDoneCell 0 0) := by
      simpa [hch0] using htk7 0 ch0
    rw [h70, hmem6, hmem5, htk0_s4]
  have htk1_s8 : s8.mem.cell (topkDoneCell 1 0) = .of .nat 1 := by
    rw [hmem8]; exact w.read_same s7.mem (topkDoneCell 1 0) (.of .nat 1)
  obtain ⟨s9, st89, hs9, hmem9, htr9, hpc9⟩ :=
    noPre_step_pure (hP2 := hP2) hs8 (hne1_01 p0) (by simp [activePC, p0]) (pure_ne_lr_ar ch0 .poll0 (by decide) (by decide))
      (by rw [hpc8, Function.update_self]; rfl)
  obtain ⟨s10, st910, hs10, hmem10, htr10, hpc10⟩ :=
    noPre_step_fire_wait (hP2 := hP2) (k := fun _ => sharedCont Bool.false p0 (.inChunk ch0 .poll0)) hs9 (hne1_01 p0)
      (by rw [hpc9, Function.update_self]; rfl)
      (haccTopk 1 0 p0) (count_word_nat (by rw [hmem9]; exact htk0_s8)) rfl
  obtain ⟨s11, st1011, hs11, hmem11, htr11, hpc11⟩ :=
    noPre_step_pure (hP2 := hP2) hs10 (hne1_01 p0) (by simp [activePC, p0]) (pure_ne_lr_ar ch0 .poll1 (by decide) (by decide))
      (by rw [hpc10, Function.update_self]; rfl)
  obtain ⟨s12, st1112, hs12, hmem12, htr12, hpc12⟩ :=
    noPre_step_fire_wait (hP2 := hP2) (k := fun _ => sharedCont Bool.false p0 (.inChunk ch0 .poll1)) hs11 (hne1_01 p0)
      (by rw [hpc11, Function.update_self]; rfl)
      (haccTopk 1 1 p0) (count_word_nat (by rw [hmem11, hmem10, hmem9]; exact htk1_s8)) rfl
  obtain ⟨s13, st1213, hs13, hmem13, htr13, hpc13⟩ :=
    noPre_step_pure (hP2 := hP2) hs12 (hne1_01 p0) rfl (pure_ne_lr_ar ch0 .postArrive (by decide) (by decide))
      (by rw [hpc12, Function.update_self]; rfl)
  obtain ⟨s14, st1314, hs14, hmem14, htr14, hpc14⟩ :=
    noPre_step_fire_bumpGrid (hP2 := hP2) (k := fun _ => sharedCont Bool.false p0 (.inChunk ch0 .postArrive)) hs13 (hne1_01 p0)
      (by rw [hpc13, Function.update_self]; rfl)
  have hgb1_s14 : Counter.value l.initialCount s14.trace (gridBar 1) = 1 := by
    rw [htr14, counter_value_append_one, htr13, htr12, counter_value_append_one, htr11,
        htr10, counter_value_append_one, htr9, htr8, counter_value_append_one, htr7,
        htr6, counter_value_append_one, htr5, hgb1_s4]
    simp [gBumpGrid, gStoreTopkS, SiteEvent.emission, Event.bump?, SignalOp.apply]
  have hpc1_s14 : ∀ q : Fin P, 1 ≤ q.val → s14.pc (cta 1 q) = some (.ready .start) := by
    intro q hq
    have hne : cta 1 q ≠ cta 1 p0 := by
      intro h; have := congrArg Fin.val (cta_inj h).2; simp [p0] at this; omega
    rw [hpc14, Function.update_of_ne hne, hpc13, Function.update_of_ne hne,
        hpc12, Function.update_of_ne hne, hpc11, Function.update_of_ne hne,
        hpc10, Function.update_of_ne hne, hpc9, Function.update_of_ne hne,
        hpc8, Function.update_of_ne hne, hpc7, Function.update_of_ne hne,
        hpc6, Function.update_of_ne hne, hpc5, Function.update_of_ne hne, hpc1_s4 q]
  -- Step 3: Loop over remaining rank-1 CTAs `1 ≤ j < P` so each arrives at `gridBar 1` and lands at `.postWait`.
  have hloop : ∀ k : Nat, 1 ≤ k → k ≤ P →
      ∃ schedK sK, Run l s14 schedK sK ∧
        NoPreState P hP2 twoChunks w sK ∧
        Counter.value l.initialCount sK.trace (gridBar 1) = k ∧
        (∀ q : Fin P, 1 ≤ q.val → q.val < k → sK.pc (cta 1 q) = some (.ready (.inChunk ch0 .postWait))) ∧
        (∀ q : Fin P, k ≤ q.val → sK.pc (cta 1 q) = some (.ready .start)) := by
    intro k hk1 hkP
    induction k with
    | zero => omega
    | succ m ih =>
      by_cases hm0 : m = 0
      · subst hm0
        exact ⟨[], s14, .nil _, hs14, hgb1_s14, fun q h1 h2 => by omega, fun q hq => hpc1_s14 q hq⟩
      · obtain ⟨schM, sM, hrunM, hsM, hgbM, hdoneM, hremM⟩ := ih (by omega) (by omega)
        let qm : Fin P := ⟨m, by omega⟩
        have hqmNe0 : qm.val ≠ 0 := by simp [qm]; omega
        obtain ⟨u1, stM1, hu1, hmu1, htru1, hpcu1⟩ :=
          noPre_step_pure (hP2 := hP2) hsM (hne1_01 qm) rfl (fun _ => ⟨(fun h => by cases h), (fun h => by cases h)⟩) (hremM qm (Nat.le_refl _))
        obtain ⟨u2, st12', hu2, hmu2, htru2, hpcu2⟩ :=
          noPre_step_fire_wait (hP2 := hP2) (k := fun _ => sharedCont Bool.false qm .start) hu1 (hne1_01 qm)
            (by rw [hpcu1, Function.update_self]; rfl)
            (haccGemm 1 qm) (count_word_nat (by rw [hmu1]; exact hsM.gemmDone0 1)) rfl
        obtain ⟨u3, st23', hu3, htru3, _, hpcu3⟩ :=
          noPre_step_localReduce (hP2 := hP2) hu2 (hne1_01 qm) (by rw [hpcu2, Function.update_self]; rfl)
        obtain ⟨u4, st34', hu4, _, htru4, hpcu4⟩ :=
          noPre_step_fire_bumpGrid (hP2 := hP2) (k := fun _ => sharedCont Bool.false qm (.inChunk ch0 .localReduce)) hu3 (hne1_01 qm)
            (by rw [hpcu3, Function.update_self]; simp [sharedGroup, hqmNe0, ch0])
        refine ⟨schM ++ [.agent (cta 1 qm), .agent (cta 1 qm), .agent (cta 1 qm), .agent (cta 1 qm)], u4,
          run_append hrunM (.cons stM1 (.cons st12' (.cons st23' (.cons st34' (.nil _))))), hu4, ?_, ?_, ?_⟩
        · rw [htru4, counter_value_append_one, htru3, htru2, counter_value_append_one, htru1, hgbM]
          simp [gBumpGrid, SiteEvent.emission, Event.bump?, SignalOp.apply]
        · intro q hq1 hqLt
          by_cases hqm : q = qm
          · subst hqm; rw [hpcu4]; simp [sharedCont, hqmNe0, ch0]
          · have hne : cta 1 q ≠ cta 1 qm := fun h => hqm (cta_inj h).2
            rw [hpcu4, Function.update_of_ne hne, hpcu3, Function.update_of_ne hne,
                hpcu2, Function.update_of_ne hne, hpcu1, Function.update_of_ne hne]
            exact hdoneM q hq1 (by have : q.val ≠ m := fun h => hqm (Fin.ext h); omega)
        · intro q hqGe
          have hne : cta 1 q ≠ cta 1 qm := by
            intro h; have := congrArg Fin.val (cta_inj h).2; simp [qm] at this; omega
          rw [hpcu4, Function.update_of_ne hne, hpcu3, Function.update_of_ne hne,
              hpcu2, Function.update_of_ne hne, hpcu1, Function.update_of_ne hne]
          exact hremM q (by omega)
  obtain ⟨schedLoop, sLoop, hrunLoop, hsLoop, hgbLoop, hdoneLoop, _⟩ := hloop P (by omega) (Nat.le_refl P)
  -- Step 4: Rank 1 CTA 1 (`p1`, since `2 ≤ P`) passes `.postWait` (`gridBar 1 == P ≥ 1 * P`) and executes `.allreduce` (reading `reduceCell 0 1`)!
  have hpc11 : sLoop.pc (cta 1 p1) = some (.ready (.inChunk ch0 .postWait)) := hdoneLoop p1 (by simp [p1]) (by simp [p1]; omega)
  obtain ⟨s15, stL15, hs15, hmem15, htr15, hpc15⟩ :=
    noPre_step_pure (hP2 := hP2) hsLoop (hne1_01 p1) rfl (pure_ne_lr_ar ch0 .postWait (by decide) (by decide)) hpc11
  have haccGrid : (Event.wait (gridBar 1) .ge ((ch0.val + 1) * P) (.atomic .gpu .acquire)).AccessibleBy RepairedSourceConsumer.isSymm (cta 1 p1) := by
    intro _ q _ hq; simp [Event.accesses, gridBar] at hq
  obtain ⟨s16, st1516, hs16, hmem16, htr16, hpc16⟩ :=
    noPre_step_fire_wait (hP2 := hP2) (k := fun _ => sharedCont Bool.false p1 (.inChunk ch0 .postWait)) hs15 (hne1_01 p1)
      (by rw [hpc15, Function.update_self]; rfl)
      haccGrid (by change some (Counter.value l.initialCount s15.trace (gridBar 1)) = some P; rw [htr15, hgbLoop])
      (by simp [Cmp.holds, ch0])
  -- Execute `.allreduce` segment on Rank 1 CTA 1: reads `{reduceCell 0 1, reduceCell 1 1}`, writes `{outCell 1 1}`!
  have hpc16_ar : s16.pc (cta 1 p1) = some (.ready (.inChunk ch0 .allreduce)) := by
    rw [hpc16, Function.update_self]; rfl
  have hdv11 := hs16.d4View 1 p1
  have hsg11 : SharedGuard P p1 (s16.mem.view (cta 1 p1)) := ⟨totalCols P twoChunks, hdv11⟩
  obtain ⟨σAR, hrunAR, hrdAR, hwrAR, _, hframeAR, hdv11', hotherAR, _⟩ :=
    fp16AllReduce_segment 1 p1 (0 * P + p1.val) s16.mem hdv11
  have hrunAR' : ((l.program (cta 1 p1)).segment (.inChunk ch0 .allreduce)).run s16.mem = some σAR := by
    rw [d5SharedReduceLaunch_program_cta]; simp only [sharedCtaProgram, activePC, hsg11, and_self, ↓reduceIte, hch0]; exact hrunAR
  have hrdAR' : ((l.program (cta 1 p1)).segment (.inChunk ch0 .allreduce)).reads s16.mem =
      {reduceCell 0 1, reduceCell 1 1} := by
    rw [d5SharedReduceLaunch_program_cta]; simp only [sharedCtaProgram, activePC, hsg11, and_self, ↓reduceIte, hch0]
    simpa [p1] using hrdAR
  have hwrAR' : ((l.program (cta 1 p1)).segment (.inChunk ch0 .allreduce)).writes s16.mem =
      {outCell 1 1} := by
    rw [d5SharedReduceLaunch_program_cta]; simp only [sharedCtaProgram, activePC, hsg11, and_self, ↓reduceIte, hch0]
    simpa [p1] using hwrAR
  let sAR : Config (ScaledPC twoChunks) :=
    { s16 with mem := σAR,
               history := s16.history ++ [.segment (cta 1 p1) {reduceCell 0 1, reduceCell 1 1} {outCell 1 1}],
               pc := Function.update s16.pc (cta 1 p1) (((l.program (cta 1 p1)).next (.inChunk ch0 .allreduce) s16.mem).cursor) }
  have st16AR : step l s16 (.agent (cta 1 p1)) sAR := by
    have hst := step.segment (l := l) (s := s16) (a := cta 1 p1) (pc := .inChunk ch0 .allreduce)
      (seg := (l.program (cta 1 p1)).segment (.inChunk ch0 .allreduce)) (mem := σAR)
      hpc16_ar rfl (by rw [d5SharedReduceLaunch_program_cta]; rfl)
      (by
        rw [hrdAR', hwrAR']; intro q hq
        refine ⟨?_, not_inFlight_of_noInit hs16.noInit q⟩
        rcases hq with (rfl | rfl) | rfl
        · exact accessibleAt_symm_reduce 1 0 p1 _
        · exact accessibleAt_symm_reduce 1 1 p1 _
        · exact accessibleAt_local_global 1 p1 _ _)
      hrunAR'
    simpa [sAR, hrdAR', hwrAR'] using hst
  have htrAR : sAR.trace = s16.trace := by simp [sAR, Machine.trace, List.filterMap_append, Occurrence.event?]
  have hdv01_AR : D4ReduceView 1 P (totalCols P twoChunks) p1.val P (sAR.mem.view (cta 0 p1)) :=
    (d4ReduceView_of_sameLocal (hotherAR (cta 0 p1) (Ne.symm (hne1_01 p1)))).mp (hs16.d4View 0 p1)
  have hgemm00_AR : sAR.mem.cell (gemmDoneCell 0 0) = .of .nat 1 := by
    change σAR.cell (gemmDoneCell 0 0) = .of .nat 1
    have hne : gemmDoneCell 0 0 ≠ outCell (1 : Fin 2).val (0 * P + p1.val) := by
      intro h; have := congrArg Addr.region h; simp [gemmDoneCell, outCell] at this
    rw [hframeAR _ hne]
    exact hs16.gemmDone0 0
  have hpc01_AR : sAR.pc (cta 0 p1) = some (.ready .start) := by
    simp only [sAR, Function.update_of_ne (Ne.symm (hne1_01 p1))]
    exact hs16.pc01
  -- Step 5: FINALLY Rank 0 CTA 1 (`cta 0 p1`) runs .start (seg+fire) and .localReduce (D4's `reduceTopkNoBiasBody`, writing `reduceCell 0 1`)!
  have hsg01 : SharedGuard P p1 (sAR.mem.view (cta 0 p1)) := ⟨totalCols P twoChunks, hdv01_AR⟩
  have hrun01_start : ((l.program (cta 0 p1)).segment .start).run sAR.mem = some sAR.mem := by
    rw [d5SharedReduceLaunch_program_cta]
    simp only [sharedCtaProgram, activePC, hsg01, and_self, ↓reduceIte, Segment.ofStmts_run_view, stepStmts, Option.map_some, DistState.setView_view]
  have hrd01_start : ((l.program (cta 0 p1)).segment .start).reads sAR.mem = ∅ := by
    rw [d5SharedReduceLaunch_program_cta]; simp [sharedCtaProgram, activePC, Segment.ofStmts, stmtsFoot]
  have hwr01_start : ((l.program (cta 0 p1)).segment .start).writes sAR.mem = ∅ := by
    rw [d5SharedReduceLaunch_program_cta]; simp [sharedCtaProgram, activePC, Segment.ofStmts, stmtsFoot]
  let sA : Config (ScaledPC twoChunks) :=
    { sAR with history := sAR.history ++ [.segment (cta 0 p1) ∅ ∅],
               pc := Function.update sAR.pc (cta 0 p1) (some (.waiting ((gWaitGemmS 0 0).head.emission (cta 0 p1)) [] (fun _ => .inChunk ch0 .localReduce))) }
  have stAR_A : step l sAR (.agent (cta 0 p1)) sA := by
    have hst := step.segment (l := l) (s := sAR) (a := cta 0 p1) (pc := .start)
      (seg := (l.program (cta 0 p1)).segment .start) (mem := sAR.mem)
      hpc01_AR rfl (by rw [d5SharedReduceLaunch_program_cta]; rfl) (by rw [hrd01_start, hwr01_start]; intro q hq; rcases hq with hq | hq <;> cases hq) hrun01_start
    have hnx : ((l.program (cta 0 p1)).next .start sAR.mem).cursor =
        some (.waiting ((gWaitGemmS 0 0).head.emission (cta 0 p1)) [] (fun _ => .inChunk ch0 .localReduce)) := by
      rw [d5SharedReduceLaunch_program_cta]; simp [sharedCtaProgram, activePC, hsg01, sharedGroup, sharedCont, Next.cursor, ch0]
    simpa [sA, hrd01_start, hwr01_start, hnx] using hst
  have htrA : sA.trace = s16.trace := by
    have h1 : sA.trace = sAR.trace := by simp [sA, Machine.trace, List.filterMap_append, Occurrence.event?]
    exact h1.trans htrAR
  let sB : Config (ScaledPC twoChunks) :=
    { sA with history := sA.history ++ [.issued (cta 0 p1) ((gWaitGemmS 0 0).head.emission (cta 0 p1))],
              pc := Function.update sA.pc (cta 0 p1) (some (.ready (.inChunk ch0 .localReduce))) }
  have stA_B : step l sA (.agent (cta 0 p1)) sB := by
    have hfg : FireGroup l (cta 0 p1) sA.toMachine [(gWaitGemmS 0 0).head.emission (cta 0 p1)]
        { mem := sA.mem, history := sA.history ++ [.issued (cta 0 p1) ((gWaitGemmS 0 0).head.emission (cta 0 p1))], pending := sA.pending } [some (.of .nat 1)] :=
      .cons (haccGemm 0 p1) (fun _ q _ _ => by rw [htrA]; exact not_inFlight_of_noInit hs16.noInit q)
        (fun hpf => by rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> simp [sA, sAR, hs16.pendNil] at ho)
        (.wait (cta 0 p1) (.word (gemmDoneCell 0 0)) .eq 1 (.atomic .gpu .acquire) 1 (count_word_nat hgemm00_AR) rfl) (.nil _)
    have hown : ∀ x ∈ [(gWaitGemmS 0 0).head.emission (cta 0 p1)], x.actor.within (cta 0 p1) := by
      intro x hx; rw [List.mem_singleton.mp hx]; simp [cta, Agent.within, Agent.cta?, gWaitGemmS, SiteEvent.emission]
    exact step.fire (k := fun _ => .inChunk ch0 .localReduce) (by simp [sA]) hown hfg
  have htrB : sB.trace = s16.trace ++ [(cta 0 p1, ((gWaitGemmS 0 0).head.emission (cta 0 p1)).event)] := by
    have h1 : sB.trace = sA.trace ++ [(cta 0 p1, ((gWaitGemmS 0 0).head.emission (cta 0 p1)).event)] := by
      simp [sB, Machine.trace, List.filterMap_append, Occurrence.event?, gWaitGemmS, SiteEvent.emission]
    rw [h1, htrA]
  have hpid01 : p1.val < 1 * P := by simp [p1.isLt]
  have hdiv01 : p1.val / P = 0 := Nat.div_eq_of_lt p1.isLt
  have hmod01 : p1.val % P = p1.val := Nat.mod_eq_of_lt p1.isLt
  obtain ⟨σLR, hrunLR, hrdLR, hwrLR, _, _, _, _, _, _⟩ :=
    d4Reduce_segment_general 1 P (totalCols P twoChunks) (0 * P) 0 p1.val hP hpid01 sB.mem (by simpa [sB, sA, cta] using hdv01_AR)
  have hrunLR' : ((l.program (cta 0 p1)).segment (.inChunk ch0 .localReduce)).run sB.mem = some σLR := by
    rw [d5SharedReduceLaunch_program_cta]; dsimp only [sharedCtaProgram]; rw [if_pos ⟨rfl, hsg01⟩, hch0]; exact hrunLR
  have hrdLR' : ((l.program (cta 0 p1)).segment (.inChunk ch0 .localReduce)).reads sB.mem =
      {⟨.global 0, "grouped_gemm_out_ptr", 1⟩, ⟨.global 0, "grouped_gemm_out_ptr", totalCols P twoChunks + 1⟩} := by
    rw [d5SharedReduceLaunch_program_cta]; dsimp only [sharedCtaProgram]; rw [if_pos ⟨rfl, hsg01⟩, hch0]
    simpa [hdiv01, hmod01, p1, Nat.zero_mul, Nat.zero_add, Nat.one_mul] using hrdLR
  have hwrLR' : ((l.program (cta 0 p1)).segment (.inChunk ch0 .localReduce)).writes sB.mem = {reduceCell 0 1} := by
    rw [d5SharedReduceLaunch_program_cta]; dsimp only [sharedCtaProgram]; rw [if_pos ⟨rfl, hsg01⟩, hch0]
    simpa [hdiv01, hmod01, p1, reduceCell] using hwrLR
  let sFinal : Config (ScaledPC twoChunks) :=
    { sB with mem := σLR,
              history := sB.history ++ [.segment (cta 0 p1)
                {⟨.global 0, "grouped_gemm_out_ptr", 1⟩, ⟨.global 0, "grouped_gemm_out_ptr", totalCols P twoChunks + 1⟩}
                {reduceCell 0 1}],
              pc := Function.update sB.pc (cta 0 p1) (((l.program (cta 0 p1)).next (.inChunk ch0 .localReduce) sB.mem).cursor) }
  have stB_Fin : step l sB (.agent (cta 0 p1)) sFinal := by
    have hst := step.segment (l := l) (s := sB) (a := cta 0 p1) (pc := .inChunk ch0 .localReduce)
      (seg := (l.program (cta 0 p1)).segment (.inChunk ch0 .localReduce)) (mem := σLR)
      (by simp [sB]) rfl (by rw [d5SharedReduceLaunch_program_cta]; rfl)
      (by
        rw [hrdLR', hwrLR']; intro q hq
        have hnoInfB : ¬ InFlight sB.trace q := by
          apply not_inFlight_of_noInit
          rw [htrB]; intro e he tr
          rcases List.mem_append.mp he with he | he
          · exact hs16.noInit e he tr
          · rw [List.mem_singleton.mp he]; simp [gWaitGemmS, SiteEvent.emission]
        refine ⟨?_, hnoInfB⟩
        rcases hq with (rfl | rfl) | rfl <;> exact accessibleAt_local_global 0 p1 _ _)
      hrunLR'
    simpa [sFinal, hrdLR', hwrLR'] using hst
  -- Assemble the complete reachable run `s0 ->* sFinal`.
  have hrunPre : Run l s0 _ s14 :=
    .cons st01 (.cons st12 (.cons st23 (.cons st34
      (.cons st45 (.cons st56 (.cons st67 (.cons st78
        (.cons st89 (.cons st910 (.cons st1011 (.cons st1112
          (.cons st1213 (.cons st1314 (.nil _))))))))))))))
  have hrunAll : Run l s0 _ sFinal :=
    run_append (run_append hrunPre hrunLoop)
      (.cons stL15 (.cons st1516 (.cons st16AR (.cons stAR_A (.cons stA_B (.cons stB_Fin (.nil _)))))))
  -- Show `DataRace l sFinal.history` between `i = s16.history.length` (rank 1 CTA 1 `.allreduce` load of `reduceCell 0 1`)
  -- and `j = sAR.history.length + 2` (rank 0 CTA 1 `.localReduce` store of `reduceCell 0 1`).
  apply hdrf _ sFinal hrunAll
  let i := s16.history.length
  let nAR := sAR.history.length
  let j := nAR + 2
  have hhistFin : sFinal.history =
      sAR.history ++ [.segment (cta 0 p1) ∅ ∅,
                      .issued (cta 0 p1) ((gWaitGemmS 0 0).head.emission (cta 0 p1)),
                      .segment (cta 0 p1)
                        {⟨.global 0, "grouped_gemm_out_ptr", 1⟩, ⟨.global 0, "grouped_gemm_out_ptr", totalCols P twoChunks + 1⟩}
                        {reduceCell 0 1}] := by
    simp [sFinal, sB, sA, List.append_assoc]
  have hiLt : i < nAR := by simp [i, nAR, sAR]
  have hij : i < j := by omega
  have hgetI : sFinal.history[i]? = some (.segment (cta 1 p1) {reduceCell 0 1, reduceCell 1 1} {outCell 1 1}) := by
    rw [hhistFin, List.getElem?_append_left hiLt]
    simp [i, sAR]
  have hgetJ : sFinal.history[j]? = some (.segment (cta 0 p1)
      {⟨.global 0, "grouped_gemm_out_ptr", 1⟩, ⟨.global 0, "grouped_gemm_out_ptr", totalCols P twoChunks + 1⟩}
      {reduceCell 0 1}) := by
    rw [hhistFin, List.getElem?_append_right (by omega : nAR ≤ j)]
    have : j - nAR = 2 := by omega
    rw [this]; rfl
  -- Prove no direct HB edge enters `{nAR, nAR + 1, nAR + 2}` from `< nAR`.
  have hnoEntry : ∀ u v, DirectHB l sFinal.history (reduceCell 0 1) u v → nAR ≤ v → nAR ≤ u := by
    intro u v hdir hvGe
    rcases hdir with ⟨x, y, hx, hy, huv, hcase⟩
    have hvLt : v < nAR + 3 := by
      have hlen := (List.getElem?_eq_some_iff.mp hy).1
      rw [hhistFin] at hlen; simp at hlen; omega
    have hyCase : (v = nAR ∧ y = .segment (cta 0 p1) ∅ ∅) ∨
        (v = nAR + 1 ∧ y = .issued (cta 0 p1) ((gWaitGemmS 0 0).head.emission (cta 0 p1))) ∨
        (v = nAR + 2 ∧ y = .segment (cta 0 p1)
          {⟨.global 0, "grouped_gemm_out_ptr", 1⟩, ⟨.global 0, "grouped_gemm_out_ptr", totalCols P twoChunks + 1⟩}
          {reduceCell 0 1}) := by
      rw [hhistFin, List.getElem?_append_right hvGe] at hy
      have hsub : v - nAR = 0 ∨ v - nAR = 1 ∨ v - nAR = 2 := by omega
      rcases hsub with hs | hs | hs
      · rw [hs] at hy; exact Or.inl ⟨by omega, Option.some.inj hy.symm⟩
      · rw [hs] at hy; exact Or.inr (Or.inl ⟨by omega, Option.some.inj hy.symm⟩)
      · rw [hs] at hy; exact Or.inr (Or.inr ⟨by omega, Option.some.inj hy.symm⟩)
    by_contra huLt
    have huLt' : u < nAR := by omega
    have hxAR : sAR.history[u]? = some x := by rw [hhistFin, List.getElem?_append_left huLt'] at hx; exact hx
    have hxMemAR : x ∈ sAR.history := List.mem_of_getElem? hxAR
    have hxNo01 : x.program? ≠ some (cta 0 p1) := by
      simp only [sAR, List.mem_append, List.mem_singleton] at hxMemAR
      rcases hxMemAR with hx16 | rfl
      · exact hs16.noProg01 x hx16
      · simp [Occurrence.program?, hne1_01 p1]
    have hxNoDeliv : ∀ a tr st', x ≠ .delivered a tr st' := by
      simp only [sAR, List.mem_append, List.mem_singleton] at hxMemAR
      rcases hxMemAR with hx16 | rfl
      · exact hs16.noDeliv x hx16
      · intro _ _ _ h; cases h
    have hxNoGemmRel : ∀ e c m, x.event? = some e → e.2.releaseOf? = some (c, m) → c ≠ .word (gemmDoneCell 0 0) := by
      simp only [sAR, List.mem_append, List.mem_singleton] at hxMemAR
      rcases hxMemAR with hx16 | rfl
      · exact hs16.noGemmRel x hx16
      · intro _ _ _ h; cases h
    have hxNoGemmBump : ∀ e b, x.event? = some e → e.2.bump? = some b → b.counter ≠ .word (gemmDoneCell 0 0) := by
      simp only [sAR, List.mem_append, List.mem_singleton] at hxMemAR
      rcases hxMemAR with hx16 | rfl
      · exact hs16.noGemmBump x hx16
      · intro _ _ h; cases h
    rcases hcase with ⟨a, hxp, hyp⟩ | hround | ⟨_, _, _, rfl⟩ | ⟨ea, eb, c, m, hea, heb, hrel, _, hsync⟩ | hcnt | hbar | hquiet
    · have haEq : a = cta 0 p1 := by
        rcases hyCase with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> simp [Occurrence.program?] at hyp <;> exact hyp.symm
      subst haEq; exact hxNo01 hxp
    · obtain ⟨c, _, _, _, _, _, _, hcBar, _, _, _, _, _, _, _, _, hwait, _, _, _⟩ := hround
      rw [hy] at hwait
      rcases hyCase with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
      · simp [Occurrence.event?] at hwait
      · simp [Occurrence.event?, gWaitGemmS, SiteEvent.emission] at hwait
      · simp [Occurrence.event?] at hwait
    · rcases hyCase with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> cases h
    · rcases hyCase with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
      · simp [Occurrence.event?] at heb
      · simp [Occurrence.event?, gWaitGemmS, SiteEvent.emission] at heb; subst heb
        obtain ⟨c', m1, m2, hrel', hacq', _⟩ := hsync
        simp [Event.acquireOf?] at hacq'
        rw [hrel] at hrel'; cases hrel'; cases hacq'.1
        exact hxNoGemmRel ea _ _ hea hrel rfl
      · simp [Occurrence.event?] at heb
    · obtain ⟨a, ev, b, c, amt, m, cmp, n, m', _, hsrc, hbmp, hdst, _⟩ := hcnt
      rw [hx] at hsrc; rw [hy] at hdst
      rcases hyCase with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
      · simp [Occurrence.event?] at hdst
      · simp [Occurrence.event?, gWaitGemmS, SiteEvent.emission] at hdst
        rcases hdst with ⟨_, rfl, _, _, _⟩
        exact hxNoGemmBump (a, ev) _ hsrc hbmp rfl
      · simp [Occurrence.event?] at hdst
    · obtain ⟨a, tr, st', hdel⟩ := hbar.delivered
      rw [hx] at hdel; exact hxNoDeliv a tr st' (Option.some.inj hdel)
    · obtain ⟨a, tr, st', hdel⟩ := hquiet.delivered
      rw [hx] at hdel; exact hxNoDeliv a tr st' (Option.some.inj hdel)
  have hnoHB : ¬ HB l sFinal.history (reduceCell 0 1) i j := by
    have hback : ∀ u v, HB l sFinal.history (reduceCell 0 1) u v → nAR ≤ v → nAR ≤ u := by
      intro u v hhb
      induction hhb with
      | single hd => exact hnoEntry _ _ hd
      | tail _ hd ih => intro hv; exact ih (hnoEntry _ _ hd hv)
    intro hhb; have := hback i j hhb (by omega); omega
  exact ⟨i, j, _, _, reduceCell 0 1, .load, .store, .plain, .plain, hij, hgetI, hgetJ,
    Or.inl rfl, rfl, Or.inr rfl, by simp [Mode.AtomicFor], hnoHB⟩

/-! ### Section 7: Axiom and trust-assumption pins for every headline theorem -/

#axiomsClean d5SharedReduce_sound
#axiomsClean d5SharedReduce_drf
#axiomsClean d5SharedReduce_no_fault
#axiomsClean d5SharedReduce_safe
#axiomsClean d5SharedReduce_can_complete_from_every_prefix
#axiomsClean d5SharedReduce_completes
#axiomsClean d5SharedReduce_implements_all
#axiomsClean d5SharedReduce_stride_mismatch_not_implements_all
#axiomsClean d5SharedReduce_no_preBarrier_not_drf

/--
info: Trust assumptions used by d5SharedReduce_sound:
  none
-/
#guard_msgs in #print_trust_assumptions d5SharedReduce_sound
/--
info: Trust assumptions used by d5SharedReduce_drf:
  none
-/
#guard_msgs in #print_trust_assumptions d5SharedReduce_drf
/--
info: Trust assumptions used by d5SharedReduce_no_fault:
  none
-/
#guard_msgs in #print_trust_assumptions d5SharedReduce_no_fault
/--
info: Trust assumptions used by d5SharedReduce_safe:
  none
-/
#guard_msgs in #print_trust_assumptions d5SharedReduce_safe
/--
info: Trust assumptions used by d5SharedReduce_can_complete_from_every_prefix:
  none
-/
#guard_msgs in #print_trust_assumptions d5SharedReduce_can_complete_from_every_prefix
/--
info: Trust assumptions used by d5SharedReduce_completes:
  none
-/
#guard_msgs in #print_trust_assumptions d5SharedReduce_completes
/--
info: Trust assumptions used by d5SharedReduce_implements_all:
  none
-/
#guard_msgs in #print_trust_assumptions d5SharedReduce_implements_all
/--
info: Trust assumptions used by d5SharedReduce_stride_mismatch_not_implements_all:
  none
-/
#guard_msgs in #print_trust_assumptions d5SharedReduce_stride_mismatch_not_implements_all
/--
info: Trust assumptions used by d5SharedReduce_no_preBarrier_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions d5SharedReduce_no_preBarrier_not_drf

end
end VeriTile.Bench.MoeReduceAR.ReuseReduceSegment
