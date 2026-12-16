import bench.dist.moe.moe_reduce_ar.Proofs.CounterRepair
import bench.dist.moe.moe_reduce_ar.Proofs.RepairedSourceConsumer
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Unified Compiled Producer + Consumer Launch for MoE D5 (`moe_reduce_ar`, `#188`)

Combines into a **single** `VeriTile.Dist.Launch` (`unifiedLaunch persistent inp w`):
1. **Compiled repaired elected producer branches** (`CounterRepair.nonPersistentElected`
   for `persistent = false`, `moe_reduce_ar_fixed.py:401-404`, and
   `CounterRepair.persistentElected` for `persistent = true`,
   `moe_reduce_ar_fixed.py:482-485`) — 4 producer actors (`prod r k`, `r k : Fin 2`),
   each writing its 2 BF16 GEMM output cells (`grouped_gemm_out_ptr[2*k + c]`) via
   `Segment.ofStmts` and executing all synchronization, conditional publication,
   and counter-reset cuts (`atomic_add(gemm_counter[0], 1, acq_rel, gpu)`,
   last-CTA `atomic_add(gemm_done_flag_ptr[0], 1, release, sys)`, and last-CTA
   plain `tl.store(gemm_counter[0], 0)`) directly through `agentProgramLocal`.
2. **Compiled repaired consumer CTAs** (`RepairedSourceConsumer.arFixedBody` =
   `reduceTopkAllreduceFixedBody`, `moe_reduce_ar_fixed.py:566-647`, BF16 cooperative
   specialization) — 4 consumer CTAs (`cta r p`, `r p : Fin 2`) delegating directly
   to `(RepairedSourceConsumer.repairedLocalLaunch w).program (cta r p)` (which
   executes `arFixedBody` through `agentProgramLocal` with the frontend's single-counter
   two-phase `barrier_on_this_grid` lowering on `gridBar r`). -/

namespace VeriTile.Bench.MoeReduceAR.UnifiedCompiled
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR
open VeriTile.Bench.MoeReduceAR.CounterRepair
open VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer

set_option linter.unusedVariables false

noncomputable section

/-! ### Section 1: Actors, addresses, and compiled producer cuts -/

/-- Producer elected-thread agent for rank `r`, tile/slot `k` (`pid = [2 + k]`,
thread 0, disjoint from consumer CTAs `cta r p` at `pid = [p]`). -/
def prod (r k : Fin 2) : Agent := .thread ⟨r.val, [2 + k.val]⟩ 0 0

/-- Producer arrival counter word `gemm_counter[0]` on rank `r`. -/
def cntCell (r : Nat) : Addr := ⟨.global r, "gemm_counter", 0⟩

/-- Compiled repaired elected producer body (`persistent = false`: `nonPersistentElected`;
`persistent = true`: `persistentElected`), bound to `"gemm_counter"` and `"gemm_done_flag_ptr"`. -/
def prodBody (persistent : Bool) : Body :=
  (if persistent then persistentElected else nonPersistentElected)
    "gemm_counter" "gemm_done_flag_ptr"

private theorem prodBody_eq (persistent : Bool) :
    prodBody persistent = nonPersistentElected "gemm_counter" "gemm_done_flag_ptr" := by
  cases persistent <;> rfl

/-- Producer launch arguments for `prod r k` on rank `r` with typed `int32`
`"gemm_counter"` and `"gemm_done_flag_ptr"` signal regions. -/
def prodArgs (r k : Fin 2) : LaunchArgs where
  agent := prod r k
  numRanks := 2
  symmetric := isSymm
  signalRegion := fun p =>
    if p.region == "gemm_counter" || p.region == "gemm_done_flag_ptr" then some .int32 else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false

/-- Initial scalar registers for a 2-tile producer group (`group_id = 0`,
`num_block_m = 1`, `tiles_n_this_group = 2`). -/
def prodInitRegs : RegFile :=
  let s : BlockState := default
  let s := s.setReg "group_id" .int [] (Tile.scalar 0)
  let s := s.setReg "num_block_m" .int [] (Tile.scalar 1)
  let s := s.setReg "tiles_n_this_group" .int [] (Tile.scalar 2)
  s.regs

/-- Post-GEMM BF16 tile store statements writing `grouped_gemm_out_ptr[2*k + 0]`
and `grouped_gemm_out_ptr[2*k + 1]` for rank `r`, expert slot `k`. -/
def gemmTileStmts (inp : Inputs) (r k : Fin 2) : List Stmt :=
  [ .store .bf16 [] (.region ⟨"grouped_gemm_out_ptr"⟩ (.constNat (2 * k.val)))
      (.constFloat .bf16 (inp r k 0)) .none,
    .store .bf16 [] (.region ⟨"grouped_gemm_out_ptr"⟩ (.constNat (2 * k.val + 1)))
      (.constFloat .bf16 (inp r k 1)) .none ]

/-- Addresses written by any producer or consumer step of `unifiedLaunch`. -/
def UnifiedWritten (q : Addr) : Prop :=
  (∃ r k c : Fin 2, q = gemmCell r.val k.val c.val) ∨
  (∃ r : Fin 2, q = cntCell r.val) ∨
  (∃ r : Fin 2, q = gemmDoneCell r.val) ∨
  ConsumerWritten q

/-- Initial-state precondition for the unified compiled producer + consumer launch. -/
def UnifiedValidInit (init : DistState) : Prop :=
  init.numRanks = 2 ∧
  (∀ r p : Fin 2, init.context (cta r p) = ⟨initRegs r.val, fun _ _ => 0, fun ax => if ax = 0 then 2 else 1⟩) ∧
  (∀ r k : Fin 2, init.context (prod r k) = ⟨prodInitRegs, fun _ _ => 0, fun _ => 1⟩) ∧
  (∀ r : Fin 2, init.cell (cntCell r.val) = .of .nat 0) ∧
  (∀ r : Fin 2, init.cell (gemmDoneCell r.val) = .of .nat 0) ∧
  (∀ r : Fin 2, init.cell (topkDoneCell r.val) = .of .nat 0)

/-- Universal functional postcondition on every completed schedule of `unifiedLaunch`. -/
def unifiedPost (inp : Inputs) (init final : DistState) : Prop :=
  (∀ dst c : Fin 2, final.cell (outCell dst.val c.val) = .of .bf16 (some (expectedOutput inp dst c))) ∧
  (∀ r c : Fin 2, final.cell (reduceCell r.val c.val) = .of .bf16 (some (inp r 0 c + inp r 1 c))) ∧
  (∀ r k c : Fin 2, final.cell (gemmCell r.val k.val c.val) = .of .bf16 (some (inp r k c))) ∧
  (∀ r : Fin 2,
    final.cell (cntCell r.val) = .of .int 0 ∧
    final.cell (gemmDoneCell r.val) = .of .nat 1) ∧
  (∀ q, ¬ UnifiedWritten q → final.cell q = init.cell q)

/-- Program counter for each compiled producer actor. -/
inductive ProdPC where
  | counter
  | afterFirst
  | afterLast
  | reset
  deriving DecidableEq

/-- Unified program counter: `Sum.inl` for compiled producers, `Sum.inr` for compiled consumers. -/
abbrev UnifiedPC := ProdPC ⊕ RepPC

private def HasReg (b : BlockState) (nm : RegName) (dt : TileDType) (sh : TileShape) (v : Tile dt sh) : Prop :=
  b.regs dt sh nm = some v ∧ ∀ dt' sh', ¬ (dt' = dt ∧ sh' = sh) → b.regs dt' sh' nm = none

private def ProdGuard (b : BlockState) : Prop :=
  HasReg b "group_id" .int [] (Tile.scalar (0 : Int)) ∧
  HasReg b "num_block_m" .int [] (Tile.scalar (1 : Int)) ∧
  HasReg b "tiles_n_this_group" .int [] (Tile.scalar (2 : Int))

private def withProdGuard (b : BlockState) : BlockState :=
  let s := b.setReg "group_id" .int [] (Tile.scalar (0 : Int))
  let s := s.setReg "num_block_m" .int [] (Tile.scalar (1 : Int))
  s.setReg "tiles_n_this_group" .int [] (Tile.scalar (2 : Int))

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

private theorem withProdGuard_eq {b : BlockState} (h : ProdGuard b) :
    withProdGuard b = b := by
  rcases h with ⟨h1, h2, h3⟩
  unfold withProdGuard
  dsimp only
  rw [setReg_idempotent h1, setReg_idempotent h2, setReg_idempotent h3]

private theorem prodGuard_of_sameLocal {a : Agent} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) :
    ProdGuard (σ₁.view a) ↔ ProdGuard (σ₂.view a) := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hr : (σ₁.view a).regs = (σ₂.view a).regs := by simpa using congrArg BlockState.regs hl'
  simp only [ProdGuard, HasReg, hr]

private theorem prodGuard_initRegs (b : BlockState) (h : b.regs = prodInitRegs) : ProdGuard b := by
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · rw [h]; rfl
  · intro dt' sh' hne; rw [h]; simp [prodInitRegs, BlockState.setReg]
    intro hd hs; exact False.elim (hne ⟨hd, hs⟩)
  · rw [h]; rfl
  · intro dt' sh' hne; rw [h]; simp [prodInitRegs, BlockState.setReg]
    intro hd hs; exact False.elim (hne ⟨hd, hs⟩)
  · rw [h]; rfl
  · intro dt' sh' hne; rw [h]; simp [prodInitRegs, BlockState.setReg]
    intro hd hs; exact False.elim (hne ⟨hd, hs⟩)

private def prodBaseBody : Body :=
  nonPersistentElected "gemm_counter" "gemm_done_flag_ptr"

private def prodBranchYes : List Node :=
  match (prodBaseBody.nodes[3]? : Option Node) with
  | some (.branch _ yes _) => yes
  | _ => []

/-- Exact producer `SiteGroup` emitted at Cut 0: GPU `acq_rel` atomic add `+1` on `gemm_counter[0]`. -/
def gProdCounter (r : Fin 2) : SiteGroup :=
  { head := .atomic (cntCell r.val) (.atomic .gpu .acqRel) (.add .nat 1)
    readLane := some { dest := { name := "__triton_dist_site0_result", dtype := .int, shape := [] }
                       lane := 0, last := Bool.true, counting := some .int32 } }

/-- Exact producer `SiteGroup` emitted at Cut 1 (last CTA): SYS `release` atomic add `+1`
on `gemm_done_flag_ptr[0]`. -/
def gProdBarrier (r : Fin 2) : SiteGroup :=
  { head := .atomic (gemmDoneCell r.val) (.atomic .sys .release) (.add .nat 1) }

private def prodAfterCounterCursor : Cursor :=
  { work := [.code (prodBaseBody.nodes.drop 2)] }

private def prodAfterFirstCursor (r : Fin 2) : Cursor :=
  prodAfterCounterCursor.resume (gProdCounter r) [some (.of .nat 0)]

private def prodAfterLastCursor (r : Fin 2) : Cursor :=
  prodAfterCounterCursor.resume (gProdCounter r) [some (.of .nat 1)]

private def prodAfterBarrierCursor : Cursor :=
  { work := [.code (prodBranchYes.drop 2), .code []] }

private def prodResetCursor (r : Fin 2) : Cursor :=
  prodAfterBarrierCursor.resume (gProdBarrier r) [some (.of .nat 0)]

/-- Exact compiled `prodBody persistent` cursor for each `ProdPC`. -/
def prodCursorOf (persistent : Bool) (r : Fin 2) : ProdPC → Cursor
  | .counter => (prodBody persistent).start
  | .afterFirst => prodAfterFirstCursor r
  | .afterLast => prodAfterLastCursor r
  | .reset => prodResetCursor r

private theorem prodCursorOf_eq (persistent : Bool) (r : Fin 2) (pc : ProdPC) :
    prodCursorOf persistent r pc = prodCursorOf Bool.false r pc := by
  cases pc <;> simp [prodCursorOf, prodBody_eq]

private def prodEntry : BlockState := withProdGuard default

private def prodCut0Code : List Stmt :=
  match prodBaseBody.start.prepare (prodArgs 0 0) prodEntry with
  | some c => c.evaluated.code
  | none => []

private def prodCut1FirstCode : List Stmt :=
  match (prodAfterFirstCursor 0).prepare (prodArgs 0 0) prodEntry with
  | some c => c.evaluated.code
  | none => []

private def prodCut1LastCode : List Stmt :=
  match (prodAfterLastCursor 0).prepare (prodArgs 0 0) prodEntry with
  | some c => c.evaluated.code
  | none => []

private def prodResetStmts : List Stmt :=
  match (prodBranchYes[2]? : Option Node) with
  | some (.code stmts) => stmts
  | _ => []

private def prodCut2ResetCode : List Stmt := prodResetStmts

set_option maxRecDepth 20000 in
private theorem prod_cut0_prepare (persistent : Bool) (r k : Fin 2) (b : BlockState)
    (hg : ProdGuard b) :
    ∃ cut,
      (prodCursorOf persistent r .counter).prepare (prodArgs r k) b = some cut ∧
      cut.evaluated.code = prodCut0Code ∧
      cut.next = some (gProdCounter r, prodAfterCounterCursor) := by
  rw [prodCursorOf_eq, ← withProdGuard_eq hg]
  have hnx : ((prodCursorOf Bool.false r .counter).prepare (prodArgs r k) (withProdGuard b)).map
      (fun c => (c.evaluated.code, c.next)) =
      some (prodCut0Code, some (gProdCounter r, prodAfterCounterCursor)) := by
    fin_cases r <;> fin_cases k <;> rfl'
  cases h : (prodCursorOf Bool.false r .counter).prepare (prodArgs r k) (withProdGuard b) with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
private theorem prod_cut1_first_prepare (persistent : Bool) (r k : Fin 2) (b : BlockState)
    (hg : ProdGuard b) :
    ∃ cut,
      (prodCursorOf persistent r .afterFirst).prepare (prodArgs r k) b = some cut ∧
      cut.evaluated.code = prodCut1FirstCode ∧
      cut.next = none := by
  rw [prodCursorOf_eq, ← withProdGuard_eq hg]
  have hnx : ((prodCursorOf Bool.false r .afterFirst).prepare (prodArgs r k) (withProdGuard b)).map
      (fun c => (c.evaluated.code, c.next)) =
      some (prodCut1FirstCode, none) := by
    fin_cases r <;> fin_cases k <;> rfl'
  cases h : (prodCursorOf Bool.false r .afterFirst).prepare (prodArgs r k) (withProdGuard b) with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
private theorem prod_cut1_last_prepare (persistent : Bool) (r k : Fin 2) (b : BlockState)
    (hg : ProdGuard b) :
    ∃ cut,
      (prodCursorOf persistent r .afterLast).prepare (prodArgs r k) b = some cut ∧
      cut.evaluated.code = prodCut1LastCode ∧
      cut.next = some (gProdBarrier r, prodAfterBarrierCursor) := by
  rw [prodCursorOf_eq, ← withProdGuard_eq hg]
  have hnx : ((prodCursorOf Bool.false r .afterLast).prepare (prodArgs r k) (withProdGuard b)).map
      (fun c => (c.evaluated.code, c.next)) =
      some (prodCut1LastCode, some (gProdBarrier r, prodAfterBarrierCursor)) := by
    fin_cases r <;> fin_cases k <;> rfl'
  cases h : (prodCursorOf Bool.false r .afterLast).prepare (prodArgs r k) (withProdGuard b) with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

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

private def isPureAssign : Stmt → Bool
  | .assign _ _ _ op => pureOp op
  | _ => Bool.false

private theorem opReads_pureOp :
    ∀ {d : TileDType} {sh : TileShape} (o : Op d sh), pureOp o = Bool.true → ∀ b, opReads o b = ∅
  | _, _, .const _, _, _ | _, _, .constFloat _ _, _, _ | _, _, .constNat _, _, _
  | _, _, .constInt _, _, _ | _, _, .constBool _, _, _
  | _, _, .ref .., _, _ | _, _, .programId _, _, _ | _, _, .numPrograms _, _, _
  | _, _, .ptrBase _, _, _ | _, _, .arange _, _, _ => by rw [opReads]
  | _, _, .boolNot a, h, b | _, _, .full _ a, h, b | _, _, .broadcast a _, h, b
  | _, _, .castNatToInt a, h, b | _, _, .castIntToNat a, h, b
  | _, _, .castFloat _ _ a, h, b | _, _, .withPrecision _ _ a, h, b
  | _, _, .expandDim _ a, h, b => by rw [opReads]; exact opReads_pureOp a h b
  | _, _, .eq _ _ a c, h, b | _, _, .ne _ _ a c, h, b | _, _, .le _ _ a c, h, b
  | _, _, .ge _ _ a c, h, b | _, _, .gt _ _ a c, h, b | _, _, .lt _ _ a c, h, b
  | _, _, .boolAnd _ a c, h, b | _, _, .boolOr _ a c, h, b | _, _, .ptrAdd _ a c, h, b
  | _, _, .add _ _ a c, h, b | _, _, .sub _ _ a c, h, b | _, _, .mul _ _ a c, h, b
  | _, _, .floorDiv _ _ a c, h, b | _, _, .mod _ _ a c, h, b => by
    have ⟨ha, hc⟩ := Bool.and_eq_true_iff.mp h
    rw [opReads, opReads_pureOp a ha b, opReads_pureOp c hc b, Set.empty_union]
  | _, _, .where c x y, h, b => by
    have ⟨h1, hy⟩ := Bool.and_eq_true_iff.mp h
    have ⟨hc, hx⟩ := Bool.and_eq_true_iff.mp h1
    rw [opReads, opReads_pureOp c hc b, opReads_pureOp x hx b, opReads_pureOp y hy b,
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

private theorem stmtsFoot_of_pureAssign (code : List Stmt) (h : code.all isPureAssign = Bool.true)
    (b : BlockState) : stmtsFoot code b = (∅, ∅) := by
  induction code generalizing b with
  | nil => simp [stmtsFoot]
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    cases st with
    | assign d sh nm op =>
      have hr : opReads op b = ∅ := opReads_pureOp op h.1 b
      rw [stmtsFoot]; simp only [stmtFoot, hr, Foot.seq]
      cases stepStmt (.assign d sh nm op) b <;> simp [ih h.2]
    | _ => simp [isPureAssign] at h

private theorem stepStmts_pureAssign_preserves {code : List Stmt} (h : code.all isPureAssign = Bool.true)
    {b b' : BlockState} (hrun : stepStmts code b = some b') :
    b'.pids = b.pids ∧ b'.undef = b.undef ∧ b'.numPids = b.numPids := by
  induction code generalizing b with
  | nil => rw [stepStmts] at hrun; cases hrun; exact ⟨rfl, rfl, rfl⟩
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    rw [stepStmts] at hrun
    cases hst : stepStmt st b with
    | none => simp [hst] at hrun
    | some mid =>
      simp only [hst] at hrun
      obtain ⟨hp, hu, hn⟩ := ih h.2 hrun
      cases st with
      | assign d sh nm op =>
        simp only [stepStmt, bind, Option.bind_eq_some_iff, Option.some.injEq] at hst
        obtain ⟨_, _, rfl⟩ := hst
        exact ⟨hp, hu, hn⟩
      | _ => simp [isPureAssign] at h

private def isPureAssignGuardPres : Stmt → Bool
  | .assign _ _ nm op =>
    pureOp op && (nm != "group_id") && (nm != "num_block_m") && (nm != "tiles_n_this_group")
  | _ => Bool.false

private theorem stepStmts_pureAssignGuardPres {code : List Stmt}
    (h : code.all isPureAssignGuardPres = Bool.true)
    {b b' : BlockState} (hrun : stepStmts code b = some b') :
    ∀ dt sh nm, (nm = "group_id" ∨ nm = "num_block_m" ∨ nm = "tiles_n_this_group") →
      b'.regs dt sh nm = b.regs dt sh nm := by
  induction code generalizing b with
  | nil =>
    rw [stepStmts] at hrun; cases hrun; intro _ _ _ _; rfl
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    rw [stepStmts] at hrun
    cases hst : stepStmt st b with
    | none => simp [hst] at hrun
    | some mid =>
      simp only [hst] at hrun
      intro dt sh nm hnm
      rw [ih h.2 hrun dt sh nm hnm]
      cases st with
      | assign d s n op =>
        simp only [isPureAssignGuardPres, Bool.and_eq_true, bne_iff_ne] at h
        simp only [stepStmt, bind, Option.bind_eq_some_iff, Option.some.injEq] at hst
        obtain ⟨_, _, rfl⟩ := hst
        have hne : nm ≠ n := by
          rcases hnm with rfl | rfl | rfl
          · exact Ne.symm h.1.1.1.2
          · exact Ne.symm h.1.1.2
          · exact Ne.symm h.1.2
        simp [BlockState.setReg, hne]
      | _ => simp [isPureAssignGuardPres] at h

set_option maxRecDepth 20000 in
private theorem prodCut0_guardPres :
    prodCut0Code.all isPureAssignGuardPres = Bool.true := by rfl'

set_option maxRecDepth 20000 in
private theorem prodCut1Last_guardPres :
    prodCut1LastCode.all isPureAssignGuardPres = Bool.true := by rfl'

private theorem prod_enter_afterFirst (r : Fin 2) (b : BlockState) :
    (prodAfterFirstCursor r).enter b =
      some (b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int))) := by
  fin_cases r <;> rfl'

private theorem prod_enter_afterLast (r : Fin 2) (b : BlockState) :
    (prodAfterLastCursor r).enter b =
      some (b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))) := by
  fin_cases r <;> rfl'

private def prodResetOff : Op .nat [] :=
  match prodResetStmts with
  | [.store .int [] (.region _ off) _ .none] => off
  | _ => .constNat 0

private def prodResetVal : Op .int [] :=
  match prodResetStmts with
  | [.store .int [] (.region _ _) val .none] => val
  | _ => .constInt 0

set_option maxRecDepth 20000 in
private theorem prodResetStmts_eq :
    prodResetStmts = [.store .int [] (.region ⟨"gemm_counter"⟩ prodResetOff) prodResetVal .none] := by
  rfl'

set_option maxRecDepth 20000 in
private theorem prodResetOff_pure : pureOp prodResetOff = Bool.true := by rfl'

set_option maxRecDepth 20000 in
private theorem prodResetVal_pure : pureOp prodResetVal = Bool.true := by rfl'

set_option maxRecDepth 20000 in
private theorem prodResetOff_eval (b : BlockState) :
    evalOp prodResetOff (withProdGuard b) = some (Tile.scalar (0 : Nat)) := by rfl'

set_option maxRecDepth 20000 in
private theorem prodResetVal_eval (b : BlockState) :
    evalOp prodResetVal (withProdGuard b) = some (Tile.scalar (0 : Int)) := by
  have h : prodResetVal = (Op.lt ComparableDType.nat Broadcast.nil
      (Op.mul NumericDType.nat Broadcast.nil (Op.full [] (Op.constNat 2))
        (Op.mod IntegralDType.nat Broadcast.nil
          (Op.mod IntegralDType.int Broadcast.nil (Op.constInt (Int.ofNat 0))
              (Op.full [] (Op.constInt (Int.ofNat 4294967296)))).castIntToNat
          (Op.full [] (Op.constNat 4294967296))))
      (Op.full [] (Op.constNat 4294967296))).where
    (Op.mod IntegralDType.nat Broadcast.nil
        (Op.mod IntegralDType.int Broadcast.nil (Op.constInt (Int.ofNat 0))
            (Op.full [] (Op.constInt (Int.ofNat 4294967296)))).castIntToNat
        (Op.full [] (Op.constNat 4294967296))).castNatToInt
    (Op.sub NumericDType.int Broadcast.nil
      (Op.mod IntegralDType.nat Broadcast.nil
          (Op.mod IntegralDType.int Broadcast.nil (Op.constInt (Int.ofNat 0))
              (Op.full [] (Op.constInt (Int.ofNat 4294967296)))).castIntToNat
          (Op.full [] (Op.constNat 4294967296))).castNatToInt
      (Op.full [] (Op.constInt (Int.ofNat 4294967296)))) := by rfl'
  rw [h]
  simp [evalOp, -Tile.scalar_eta]
  ext ⟨⟩; rfl

private theorem prod_cut2_reset_step (b : BlockState) (hg : ProdGuard b) :
    stepStmts prodResetStmts b =
      some (b.writeMemTyped .int "gemm_counter" 0 0) ∧
    stmtsFoot prodResetStmts b = (∅, {(("gemm_counter" : RegionName), 0)}) := by
  have heq := withProdGuard_eq hg
  rw [← heq, prodResetStmts_eq]
  have heOff := prodResetOff_eval b
  have heVal := prodResetVal_eval b
  constructor
  · rw [stepStmts, stepStmt]
    simp only [heOff, heVal, bind, Option.bind_some, TileShape.allIndices, List.foldl_cons,
      List.foldl_nil, Tile.scalar, ↓reduceIte, stepStmts]
    rfl
  · rw [stmtsFoot, stmtFoot]
    simp only [memReads, maskReads, accessCells, MaskOpt.Active,
      opReads_pureOp prodResetOff prodResetOff_pure,
      opReads_pureOp prodResetVal prodResetVal_pure,
      heOff, Foot.seq, Set.empty_union, Set.union_empty]
    simp only [stepStmt, heOff, heVal, bind, Option.bind_some, TileShape.allIndices,
      List.foldl_cons, List.foldl_nil, Tile.scalar, ↓reduceIte, stmtsFoot, Set.union_empty]
    ext ⟨reg, idx⟩
    · simp
    · simp only [Set.mem_setOf_eq, Set.mem_singleton_iff, Prod.mk.injEq,
        Option.some.injEq, exists_eq_left']
      constructor
      · rintro ⟨_, _, h1, h2⟩; exact ⟨h1, h2⟩
      · rintro ⟨rfl, rfl⟩; exact ⟨PUnit.unit, trivial, rfl, rfl⟩

/-- Canonical `pids` map for producer CTA `(r, k)` (matches `DistState.view (prod r k)`). -/
def prodPids (k : Fin 2) : Nat → Nat :=
  fun i => ([2 + k.val][i]?).getD 0

/-- Canonical initial block state for producer `(r, k)` on default memory. -/
noncomputable def prodInitBlock (k : Fin 2) : BlockState :=
  { withProdGuard default with pids := prodPids k }

/-- Deterministic block state of producer `(r, k)` after executing `prodCut0Code`. -/
noncomputable def prodAfterCut0Block (k : Fin 2) : BlockState :=
  match (prodCursorOf Bool.false 0 .counter).prepare (prodArgs 0 k) (prodInitBlock k) with
  | some c => c.evaluated.state
  | none => default

/-- Deterministic block state of producer `(r, k)` upon reaching `.reset` (after
receiving counter reply `1` and executing `prodCut1LastCode`). -/
noncomputable def prodResetBlock (k : Fin 2) : BlockState :=
  match (prodCursorOf Bool.false 0 .afterLast).prepare (prodArgs 0 k) (prodAfterCut0Block k) with
  | some c => c.evaluated.state
  | none => default

/-- Local register/context guard at `.reset`: agrees on all local state with
`prodResetBlock k` (memory is arbitrary). -/
def ProdResetGuard (k : Fin 2) (b : BlockState) : Prop :=
  BlockAgree ∅ (prodResetBlock k) b

private theorem prodAfterCut0Block_step (k : Fin 2) :
    stepStmts prodCut0Code (prodInitBlock k) = some (prodAfterCut0Block k) := by
  obtain ⟨cut, hp, hcode, _⟩ := prod_cut0_prepare Bool.false 0 k (prodInitBlock k)
    (prodGuard_initRegs (prodInitBlock k) rfl)
  have heq : prodAfterCut0Block k = cut.evaluated.state := by
    simp [prodAfterCut0Block, hp]
  rw [heq, ← hcode]
  exact Cursor.prepare_code_runs hp rfl

private theorem prodResetBlock_step (k : Fin 2) :
    stepStmts prodCut1LastCode
      ((prodAfterCut0Block k).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))) =
      some (prodResetBlock k) := by
  have hg1 : ProdGuard (prodAfterCut0Block k) := by
    have h0 : ProdGuard (prodInitBlock k) := prodGuard_initRegs (prodInitBlock k) rfl
    have hpres := stepStmts_pureAssignGuardPres prodCut0_guardPres (prodAfterCut0Block_step k)
    rcases h0 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
    refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
    · rw [hpres .int [] "group_id" (.inl rfl)]; exact h1a
    · intro dt' sh' hne; rw [hpres dt' sh' "group_id" (.inl rfl)]; exact h1b dt' sh' hne
    · rw [hpres .int [] "num_block_m" (.inr (.inl rfl))]; exact h2a
    · intro dt' sh' hne; rw [hpres dt' sh' "num_block_m" (.inr (.inl rfl))]; exact h2b dt' sh' hne
    · rw [hpres .int [] "tiles_n_this_group" (.inr (.inr rfl))]; exact h3a
    · intro dt' sh' hne; rw [hpres dt' sh' "tiles_n_this_group" (.inr (.inr rfl))]; exact h3b dt' sh' hne
  obtain ⟨cut, hp, hcode, _⟩ := prod_cut1_last_prepare Bool.false 0 k (prodAfterCut0Block k) hg1
  have heq : prodResetBlock k = cut.evaluated.state := by
    simp [prodResetBlock, hp]
  rw [heq, ← hcode]
  exact Cursor.prepare_code_runs hp (prod_enter_afterLast 0 (prodAfterCut0Block k))

private theorem prodResetBlock_guard (k : Fin 2) : ProdGuard (prodResetBlock k) := by
  have hg0 : ProdGuard (prodInitBlock k) := prodGuard_initRegs (prodInitBlock k) rfl
  have hp0 := stepStmts_pureAssignGuardPres prodCut0_guardPres (prodAfterCut0Block_step k)
  have hp1 := stepStmts_pureAssignGuardPres prodCut1Last_guardPres (prodResetBlock_step k)
  have hkeep : ∀ dt sh nm,
      (nm = "group_id" ∨ nm = "num_block_m" ∨ nm = "tiles_n_this_group") →
      (prodResetBlock k).regs dt sh nm = (prodInitBlock k).regs dt sh nm := by
    intro dt sh nm hnm
    have h1 := hp1 dt sh nm hnm
    have h2 : ((prodAfterCut0Block k).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))).regs dt sh nm =
        (prodAfterCut0Block k).regs dt sh nm := by
      rcases hnm with rfl | rfl | rfl <;> simp [BlockState.setReg]
    have h3 := hp0 dt sh nm hnm
    exact h1.trans (h2.trans h3)
  rcases hg0 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · rw [hkeep _ _ _ (.inl rfl)]; exact h1a
  · intro dt' sh' hne; rw [hkeep _ _ _ (.inl rfl)]; exact h1b dt' sh' hne
  · rw [hkeep _ _ _ (.inr (.inl rfl))]; exact h2a
  · intro dt' sh' hne; rw [hkeep _ _ _ (.inr (.inl rfl))]; exact h2b dt' sh' hne
  · rw [hkeep _ _ _ (.inr (.inr rfl))]; exact h3a
  · intro dt' sh' hne; rw [hkeep _ _ _ (.inr (.inr rfl))]; exact h3b dt' sh' hne

private theorem prodResetGuard_to_prodGuard {k : Fin 2} {b : BlockState}
    (hg : ProdResetGuard k b) : ProdGuard b := by
  have h0 := prodResetBlock_guard k
  have hregs : (prodResetBlock k).regs = b.regs := hg.2.1
  rcases h0 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
  exact ⟨⟨by rw [← hregs]; exact h1a, fun dt' sh' hne => by rw [← hregs]; exact h1b dt' sh' hne⟩,
         ⟨by rw [← hregs]; exact h2a, fun dt' sh' hne => by rw [← hregs]; exact h2b dt' sh' hne⟩,
         ⟨by rw [← hregs]; exact h3a, fun dt' sh' hne => by rw [← hregs]; exact h3b dt' sh' hne⟩⟩

private theorem prodResetGuard_of_sameLocal {a : Agent} {k : Fin 2} {σ₁ σ₂ : DistState}
    (h : DistState.SameLocal a σ₁ σ₂) :
    ProdResetGuard k (σ₁.view a) ↔ ProdResetGuard k (σ₂.view a) := by
  have hl : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := h
  have hr : (σ₁.view a).regs = (σ₂.view a).regs := by simpa using congrArg BlockState.regs hl
  have hp : (σ₁.view a).pids = (σ₂.view a).pids := by simpa using congrArg BlockState.pids hl
  have hu : (σ₁.view a).undef = (σ₂.view a).undef := by simpa using congrArg BlockState.undef hl
  have hn : (σ₁.view a).numPids = (σ₂.view a).numPids := by simpa using congrArg BlockState.numPids hl
  constructor <;> intro ⟨_, r, p, u, n⟩
  · exact ⟨fun _ _ hp' => False.elim hp', r.trans hr, p.trans hp, u.trans hu, n.trans hn⟩
  · exact ⟨fun _ _ hp' => False.elim hp', r.trans hr.symm, p.trans hp.symm, u.trans hu.symm, n.trans hn.symm⟩

set_option maxRecDepth 20000 in
private theorem prod_cut2_reset_prepare_closed (r k : Fin 2) :
    ∃ cut,
      (prodCursorOf Bool.false r .reset).prepare (prodArgs r k) (prodResetBlock k) = some cut ∧
      cut.evaluated.code = prodCut2ResetCode ∧
      cut.next = none := by
  have hnx : ((prodCursorOf Bool.false r .reset).prepare (prodArgs r k) (prodResetBlock k)).map
      (fun c => (c.evaluated.code, c.next)) = some (prodCut2ResetCode, none) := by
    fin_cases r <;> fin_cases k <;> rfl'
  cases h : (prodCursorOf Bool.false r .reset).prepare (prodArgs r k) (prodResetBlock k) with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

private theorem prod_cut2_reset_prepare (persistent : Bool) (r k : Fin 2) (b : BlockState)
    (hg : ProdResetGuard k b) :
    ∃ cut,
      (prodCursorOf persistent r .reset).prepare (prodArgs r k) b = some cut ∧
      cut.evaluated.code = prodCut2ResetCode ∧
      cut.next = none := by
  rw [prodCursorOf_eq]
  obtain ⟨cut0, hp0, hcode0, hnext0⟩ := prod_cut2_reset_prepare_closed r k
  have henter0 : (prodCursorOf Bool.false r .reset).enter (prodResetBlock k) =
      some (prodResetBlock k) := by
    fin_cases r <;> rfl
  have hcov : (stmtsFoot cut0.evaluated.code (prodResetBlock k)).1 ⊆ ∅ := by
    rw [hcode0]
    have hfoot := (prod_cut2_reset_step (prodResetBlock k) (prodResetBlock_guard k)).2
    have heq : prodCut2ResetCode = prodResetStmts := rfl
    rw [heq, hfoot]
  have hres : (prodArgs r k).ByteRangeRespects ∅ := fun _ _ _ _ _ _ => rfl
  obtain ⟨cut', hp', hnext', hcode', _⟩ :=
    Cursor.prepare_frame hres hp0 henter0 hg hcov
  exact ⟨cut', hp', hcode'.trans hcode0, hnext'.trans hnext0⟩

/-! ### Section 2: Producer program, unified launch, and unconditional `SoundLaunch` -/

private theorem sameLocal_trans {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h1 : DistState.SameLocal a σ₁ σ₂) (h2 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at *
  have h1' := congrArg (fun b => { b with mem := (σ₃.view a).mem }) h1
  dsimp only at h1'
  exact h1'.trans h2

private def prodEntered (r k : Fin 2) (v : Int) (σ : DistState) : DistState :=
  σ.setView (prod r k) ((σ.view (prod r k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v))

private theorem setView_numRanks (σ : DistState) (a : Agent) (b : BlockState) :
    (σ.setView a b).numRanks = σ.numRanks := by
  cases a <;> rfl

private theorem prodEntered_props (r k : Fin 2) (σ : DistState) (v : Int) :
    (∀ q, (prodEntered r k v σ).cell q = σ.cell q) ∧
    (∀ a, a ≠ prod r k → DistState.SameLocal a σ (prodEntered r k v σ)) ∧
    (prodEntered r k v σ).numRanks = σ.numRanks := by
  have hseg := Segment.ofStmts_footprintSound_of_cta (a := prod r k) (c := ⟨r.val, [2 + k.val]⟩) rfl
    [.assign .int [] "__triton_dist_site0_result" (.constInt v)]
  have hrun : (Segment.ofStmts (prod r k) [.assign .int [] "__triton_dist_site0_result" (.constInt v)]).run σ =
      some (prodEntered r k v σ) := by
    rw [Segment.ofStmts_run_view]
    simp [stepStmts, stepStmt, evalOp, prodEntered]
  have hwrites : (Segment.ofStmts (prod r k) [.assign .int [] "__triton_dist_site0_result" (.constInt v)]).writes σ = ∅ := by
    ext q; simp [Segment.ofStmts, stmtFoot, opReads]
  exact ⟨fun q => hseg.frame σ _ hrun q (by rw [hwrites]; exact Set.notMem_empty q),
         fun a hne => DistState.sameLocal_setView_ne σ hne _, setView_numRanks ..⟩

private theorem prodEntered_sameLocal_congr (r k : Fin 2) {σ₁ σ₂ : DistState} (v : Int)
    (hl : DistState.SameLocal (prod r k) σ₁ σ₂) :
    DistState.SameLocal (prod r k) (prodEntered r k v σ₁) (prodEntered r k v σ₂) := by
  have hv1 : (prodEntered r k v σ₁).view (prod r k) =
      (σ₁.view (prod r k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v) :=
    DistState.view_setView (c := ⟨r.val, [2 + k.val]⟩) rfl σ₁ _ rfl rfl rfl
  have hv2 : (prodEntered r k v σ₂).view (prod r k) =
      (σ₂.view (prod r k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v) :=
    DistState.view_setView (c := ⟨r.val, [2 + k.val]⟩) rfl σ₂ _ rfl rfl rfl
  have hl' : { σ₁.view (prod r k) with mem := (σ₂.view (prod r k)).mem } = σ₂.view (prod r k) := hl
  have hr : (σ₁.view (prod r k)).regs = (σ₂.view (prod r k)).regs := by simpa using congrArg BlockState.regs hl'
  have hp : (σ₁.view (prod r k)).pids = (σ₂.view (prod r k)).pids := by simpa using congrArg BlockState.pids hl'
  have hu : (σ₁.view (prod r k)).undef = (σ₂.view (prod r k)).undef := by simpa using congrArg BlockState.undef hl'
  have hn : (σ₁.view (prod r k)).numPids = (σ₂.view (prod r k)).numPids := by simpa using congrArg BlockState.numPids hl'
  unfold DistState.SameLocal
  rw [hv1, hv2]
  simp only [BlockState.setReg]
  cases h1 : σ₁.view (prod r k)
  cases h2 : σ₂.view (prod r k)
  rw [h1, h2] at hr hp hu hn
  dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn
  rfl

private theorem setView_prodEntered_eq (r k : Fin 2) (σ : DistState) (v : Int) (b : BlockState)
    (hp : b.pids = DistState.programIds [2 + k.val])
    (hu : b.undef = (σ.context (prod r k)).undef)
    (hn : b.numPids = (σ.context (prod r k)).numPids)
    (hcell1 : ∀ q, ((prodEntered r k v σ).setView (prod r k) b).cell q = (prodEntered r k v σ).cell q)
    (hcell2 : ∀ q, (σ.setView (prod r k) b).cell q = σ.cell q) :
    (prodEntered r k v σ).setView (prod r k) b = σ.setView (prod r k) b := by
  have hvEnt : (prodEntered r k v σ).view (prod r k) =
      (σ.view (prod r k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v) :=
    DistState.view_setView (a := prod r k) (c := ⟨r.val, [2 + k.val]⟩) rfl σ _ rfl rfl rfl
  have huEnt : ((prodEntered r k v σ).context (prod r k)).undef = (σ.context (prod r k)).undef := by
    have h := congrArg BlockState.undef hvEnt
    change ((prodEntered r k v σ).context (prod r k)).undef = _ at h
    exact h
  have hnEnt : ((prodEntered r k v σ).context (prod r k)).numPids = (σ.context (prod r k)).numPids := by
    have h := congrArg BlockState.numPids hvEnt
    change ((prodEntered r k v σ).context (prod r k)).numPids = _ at h
    exact h
  have hvA : ((prodEntered r k v σ).setView (prod r k) b).view (prod r k) = b :=
    DistState.view_setView (a := prod r k) (c := ⟨r.val, [2 + k.val]⟩) rfl (prodEntered r k v σ) b
      hp (hu.trans huEnt.symm) (hn.trans hnEnt.symm)
  have hvB : (σ.setView (prod r k) b).view (prod r k) = b :=
    DistState.view_setView (a := prod r k) (c := ⟨r.val, [2 + k.val]⟩) rfl σ b hp hu hn
  have hnum : ((prodEntered r k v σ).setView (prod r k) b).numRanks = (σ.setView (prod r k) b).numRanks := by
    rw [setView_numRanks, setView_numRanks]; exact (prodEntered_props r k σ v).2.2
  have hcell : ((prodEntered r k v σ).setView (prod r k) b).cell = (σ.setView (prod r k) b).cell := by
    funext q; rw [hcell1 q, (prodEntered_props r k σ v).1 q, hcell2 q]
  have hctx : ((prodEntered r k v σ).setView (prod r k) b).context = (σ.setView (prod r k) b).context := by
    funext y
    by_cases hy : y = prod r k
    · subst hy
      have hr : (((prodEntered r k v σ).setView (prod r k) b).context (prod r k)).regs =
          ((σ.setView (prod r k) b).context (prod r k)).regs :=
        (congrArg BlockState.regs hvA).trans (congrArg BlockState.regs hvB).symm
      have hu' : (((prodEntered r k v σ).setView (prod r k) b).context (prod r k)).undef =
          ((σ.setView (prod r k) b).context (prod r k)).undef :=
        (congrArg BlockState.undef hvA).trans (congrArg BlockState.undef hvB).symm
      have hn' : (((prodEntered r k v σ).setView (prod r k) b).context (prod r k)).numPids =
          ((σ.setView (prod r k) b).context (prod r k)).numPids :=
        (congrArg BlockState.numPids hvA).trans (congrArg BlockState.numPids hvB).symm
      cases c1 : ((prodEntered r k v σ).setView (prod r k) b).context (prod r k)
      cases c2 : (σ.setView (prod r k) b).context (prod r k)
      rw [c1, c2] at hr hu' hn'
      simp only at hr hu' hn'
      cases hr; cases hu'; cases hn'; rfl
    · have hctx_ne : ∀ (τ : DistState) (b' : BlockState), (τ.setView (prod r k) b').context y = τ.context y := by
        intro τ b'
        change Function.update τ.context (prod r k) _ y = τ.context y
        exact Function.update_of_ne hy _ _
      rw [hctx_ne, hctx_ne]; unfold prodEntered; exact hctx_ne σ _
  cases hA : (prodEntered r k v σ).setView (prod r k) b
  cases hB : σ.setView (prod r k) b
  rw [hA, hB] at hnum hcell hctx
  simp only at hnum hcell hctx
  subst hnum; subst hcell; subst hctx; rfl

set_option maxRecDepth 20000 in
private theorem prodCut1_allPure (code : List Stmt) (hcode : code = prodCut1FirstCode ∨ code = prodCut1LastCode) :
    code.all isPureAssign = Bool.true := by
  rcases hcode with rfl | rfl <;> rfl'

private theorem prodCut1_pure_foot (code : List Stmt) (hcode : code = prodCut1FirstCode ∨ code = prodCut1LastCode)
    (b : BlockState) : stmtsFoot code b = (∅, ∅) :=
  stmtsFoot_of_pureAssign code (prodCut1_allPure code hcode) b

private def mapProdNext (pc : ProdPC) : Next Cursor → Next ProdPC
  | .finish => .finish
  | .emitGroup h t _ =>
    match pc with
    | .counter => .emitGroup h t (fun vs => match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)
    | .afterLast => .emitGroup h t (fun _ => .reset)
    | .afterFirst | .reset => .finish

private theorem prod_seg_afterFirst_eq (persistent : Bool) (r k : Fin 2) (σ : DistState)
    (hg : ProdGuard (σ.view (prod r k))) :
    ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .afterFirst)).run σ =
      (Segment.ofStmts (prod r k) prodCut1FirstCode).run (prodEntered r k 0 σ) ∧
    ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .afterFirst)).reads σ =
      (Segment.ofStmts (prod r k) prodCut1FirstCode).reads (prodEntered r k 0 σ) ∧
    ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .afterFirst)).writes σ =
      (Segment.ofStmts (prod r k) prodCut1FirstCode).writes (prodEntered r k 0 σ) ∧
    (agentProgramLocal (prodArgs r k)).next (prodCursorOf persistent r .afterFirst) σ = .finish := by
  obtain ⟨cut, hp, hcode, hnext⟩ := prod_cut1_first_prepare persistent r k (σ.view (prod r k)) hg
  have hent' : (prodCursorOf persistent r .afterFirst).enter (σ.view (prod r k)) =
      some ((σ.view (prod r k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int))) := by
    rw [prodCursorOf_eq]; exact prod_enter_afterFirst r (σ.view (prod r k))
  have h1 : ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .afterFirst)).run σ =
      ((prodCursorOf persistent r .afterFirst).prepare (prodArgs r k) (σ.view (prod r k))).bind fun c =>
        ((prodCursorOf persistent r .afterFirst).enter (σ.view (prod r k))).bind fun ent =>
          (Segment.ofStmts (prod r k) c.evaluated.code).run (σ.setView (prod r k) ent) := by
    rw [prodCursorOf_eq]; fin_cases r <;> rfl
  have h2 : ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .afterFirst)).reads σ =
      match (prodCursorOf persistent r .afterFirst).prepare (prodArgs r k) (σ.view (prod r k)),
            ((prodCursorOf persistent r .afterFirst).enter (σ.view (prod r k))).map (σ.setView (prod r k)) with
      | some c, some st => (Segment.ofStmts (prod r k) c.evaluated.code).reads st
      | _, _ => ∅ := by
    rw [prodCursorOf_eq]; fin_cases r <;> rfl
  have h3 : ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .afterFirst)).writes σ =
      match (prodCursorOf persistent r .afterFirst).prepare (prodArgs r k) (σ.view (prod r k)),
            ((prodCursorOf persistent r .afterFirst).enter (σ.view (prod r k))).map (σ.setView (prod r k)) with
      | some c, some st => (Segment.ofStmts (prod r k) c.evaluated.code).writes st
      | _, _ => ∅ := by
    rw [prodCursorOf_eq]; fin_cases r <;> rfl
  have h4 : (agentProgramLocal (prodArgs r k)).next (prodCursorOf persistent r .afterFirst) σ =
      match ((prodCursorOf persistent r .afterFirst).prepare (prodArgs r k) (σ.view (prod r k))).bind (·.next) with
      | none => .finish
      | some (group, rest) =>
        .emitGroup (group.head.emission (prod r k)) (group.tail.map (SiteEvent.emission (prod r k))) (rest.resume group) := rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [h1, hp, Option.bind_some, hent', Option.bind_some, hcode]; rfl
  · rw [h2, hp, hent', Option.map_some]; dsimp only; rw [hcode]; rfl
  · rw [h3, hp, hent', Option.map_some]; dsimp only; rw [hcode]; rfl
  · rw [h4, hp, Option.bind_some, hnext]

private theorem prod_seg_afterLast_eq (persistent : Bool) (r k : Fin 2) (σ : DistState)
    (hg : ProdGuard (σ.view (prod r k))) :
    ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .afterLast)).run σ =
      (Segment.ofStmts (prod r k) prodCut1LastCode).run (prodEntered r k 1 σ) ∧
    ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .afterLast)).reads σ =
      (Segment.ofStmts (prod r k) prodCut1LastCode).reads (prodEntered r k 1 σ) ∧
    ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .afterLast)).writes σ =
      (Segment.ofStmts (prod r k) prodCut1LastCode).writes (prodEntered r k 1 σ) ∧
    (agentProgramLocal (prodArgs r k)).next (prodCursorOf persistent r .afterLast) σ =
      .emitGroup ((gProdBarrier r).head.emission (prod r k)) []
        (prodAfterBarrierCursor.resume (gProdBarrier r)) := by
  obtain ⟨cut, hp, hcode, hnext⟩ := prod_cut1_last_prepare persistent r k (σ.view (prod r k)) hg
  have hent' : (prodCursorOf persistent r .afterLast).enter (σ.view (prod r k)) =
      some ((σ.view (prod r k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))) := by
    rw [prodCursorOf_eq]; exact prod_enter_afterLast r (σ.view (prod r k))
  have h1 : ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .afterLast)).run σ =
      ((prodCursorOf persistent r .afterLast).prepare (prodArgs r k) (σ.view (prod r k))).bind fun c =>
        ((prodCursorOf persistent r .afterLast).enter (σ.view (prod r k))).bind fun ent =>
          (Segment.ofStmts (prod r k) c.evaluated.code).run (σ.setView (prod r k) ent) := by
    rw [prodCursorOf_eq]; fin_cases r <;> rfl
  have h2 : ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .afterLast)).reads σ =
      match (prodCursorOf persistent r .afterLast).prepare (prodArgs r k) (σ.view (prod r k)),
            ((prodCursorOf persistent r .afterLast).enter (σ.view (prod r k))).map (σ.setView (prod r k)) with
      | some c, some st => (Segment.ofStmts (prod r k) c.evaluated.code).reads st
      | _, _ => ∅ := by
    rw [prodCursorOf_eq]; fin_cases r <;> rfl
  have h3 : ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .afterLast)).writes σ =
      match (prodCursorOf persistent r .afterLast).prepare (prodArgs r k) (σ.view (prod r k)),
            ((prodCursorOf persistent r .afterLast).enter (σ.view (prod r k))).map (σ.setView (prod r k)) with
      | some c, some st => (Segment.ofStmts (prod r k) c.evaluated.code).writes st
      | _, _ => ∅ := by
    rw [prodCursorOf_eq]; fin_cases r <;> rfl
  have h4 : (agentProgramLocal (prodArgs r k)).next (prodCursorOf persistent r .afterLast) σ =
      match ((prodCursorOf persistent r .afterLast).prepare (prodArgs r k) (σ.view (prod r k))).bind (·.next) with
      | none => .finish
      | some (group, rest) =>
        .emitGroup (group.head.emission (prod r k)) (group.tail.map (SiteEvent.emission (prod r k))) (rest.resume group) := rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [h1, hp, Option.bind_some, hent', Option.bind_some, hcode]; rfl
  · rw [h2, hp, hent', Option.map_some]; dsimp only; rw [hcode]; rfl
  · rw [h3, hp, hent', Option.map_some]; dsimp only; rw [hcode]; rfl
  · rw [h4, hp, Option.bind_some, hnext]; rfl

private theorem prod_seg_reset_eq (persistent : Bool) (r k : Fin 2) (σ : DistState)
    (hg : ProdResetGuard k (σ.view (prod r k))) :
    ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .reset)).run σ =
      (Segment.ofStmts (prod r k) prodCut2ResetCode).run σ ∧
    ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .reset)).reads σ =
      (Segment.ofStmts (prod r k) prodCut2ResetCode).reads σ ∧
    ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .reset)).writes σ =
      (Segment.ofStmts (prod r k) prodCut2ResetCode).writes σ ∧
    (agentProgramLocal (prodArgs r k)).next (prodCursorOf persistent r .reset) σ = .finish := by
  obtain ⟨cut, hp, hcode, hnext⟩ := prod_cut2_reset_prepare persistent r k (σ.view (prod r k)) hg
  have h1 : ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .reset)).run σ =
      ((prodCursorOf persistent r .reset).prepare (prodArgs r k) (σ.view (prod r k))).bind fun c =>
        (Segment.ofStmts (prod r k) c.evaluated.code).run σ := by
    rw [prodCursorOf_eq]; fin_cases r <;> rfl
  have h2 : ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .reset)).reads σ =
      match (prodCursorOf persistent r .reset).prepare (prodArgs r k) (σ.view (prod r k)), some σ with
      | some c, some st => (Segment.ofStmts (prod r k) c.evaluated.code).reads st
      | _, _ => ∅ := by
    rw [prodCursorOf_eq]; fin_cases r <;> rfl
  have h3 : ((agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r .reset)).writes σ =
      match (prodCursorOf persistent r .reset).prepare (prodArgs r k) (σ.view (prod r k)), some σ with
      | some c, some st => (Segment.ofStmts (prod r k) c.evaluated.code).writes st
      | _, _ => ∅ := by
    rw [prodCursorOf_eq]; fin_cases r <;> rfl
  have h4 : (agentProgramLocal (prodArgs r k)).next (prodCursorOf persistent r .reset) σ =
      match ((prodCursorOf persistent r .reset).prepare (prodArgs r k) (σ.view (prod r k))).bind (·.next) with
      | none => .finish
      | some (group, rest) =>
        .emitGroup (group.head.emission (prod r k)) (group.tail.map (SiteEvent.emission (prod r k))) (rest.resume group) := rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [h1, hp, Option.bind_some, hcode]
  · rw [h2, hp]; dsimp only; rw [hcode]
  · rw [h3, hp]; dsimp only; rw [hcode]
  · rw [h4, hp, Option.bind_some, hnext]

private theorem prod_next_counter_eq (persistent : Bool) (r k : Fin 2) (σ : DistState)
    (hg : ProdGuard (σ.view (prod r k))) :
    (agentProgramLocal (prodArgs r k)).next (prodCursorOf persistent r .counter) σ =
      .emitGroup ((gProdCounter r).head.emission (prod r k)) []
        (prodAfterCounterCursor.resume (gProdCounter r)) := by
  obtain ⟨cut, hp, _, hnext⟩ := prod_cut0_prepare persistent r k (σ.view (prod r k)) hg
  have h4 : (agentProgramLocal (prodArgs r k)).next (prodCursorOf persistent r .counter) σ =
      match ((prodCursorOf persistent r .counter).prepare (prodArgs r k) (σ.view (prod r k))).bind (·.next) with
      | none => .finish
      | some (group, rest) =>
        .emitGroup (group.head.emission (prod r k)) (group.tail.map (SiteEvent.emission (prod r k))) (rest.resume group) := rfl
  rw [h4, hp, Option.bind_some, hnext]; rfl

/-- Per-PC local guard for producer `(r, k)`. -/
def ProdPcGuard (k : Fin 2) : ProdPC → BlockState → Prop
  | .reset, b => ProdResetGuard k b
  | _, b => ProdGuard b

private theorem prodPcGuard_of_sameLocal {a : Agent} {k : Fin 2} {pc : ProdPC} {σ₁ σ₂ : DistState}
    (h : DistState.SameLocal a σ₁ σ₂) :
    ProdPcGuard k pc (σ₁.view a) ↔ ProdPcGuard k pc (σ₂.view a) := by
  cases pc with
  | reset => exact prodResetGuard_of_sameLocal h
  | _ => exact prodGuard_of_sameLocal h

open Classical in
/-- Compiled producer agent program for `(persistent, inp, r, k)`. -/
def prodProgram (persistent : Bool) (inp : Inputs) (r k : Fin 2) : AgentProgram ProdPC where
  segment pc :=
    match pc with
    | .counter =>
      let seg := Segment.ofStmts (prod r k) (gemmTileStmts inp r k ++ prodCut0Code)
      { agent := prod r k
        run := fun σ => if ProdGuard (σ.view (prod r k)) then seg.run σ else none
        reads := fun σ => if ProdGuard (σ.view (prod r k)) then seg.reads σ else ∅
        writes := fun σ => if ProdGuard (σ.view (prod r k)) then seg.writes σ else ∅ }
    | pc =>
      let base := (agentProgramLocal (prodArgs r k)).segment (prodCursorOf persistent r pc)
      { agent := prod r k
        run := fun σ => if ProdPcGuard k pc (σ.view (prod r k)) then base.run σ else none
        reads := fun σ => if ProdPcGuard k pc (σ.view (prod r k)) then base.reads σ else ∅
        writes := fun σ => if ProdPcGuard k pc (σ.view (prod r k)) then base.writes σ else ∅ }
  next pc σ :=
    if ProdPcGuard k pc (σ.view (prod r k)) then
      mapProdNext pc ((agentProgramLocal (prodArgs r k)).next (prodCursorOf persistent r pc) σ)
    else .finish

private theorem prodProgram_next_of_guard (persistent : Bool) (inp : Inputs) (r k : Fin 2)
    (pc : ProdPC) (σ : DistState) (hg : ProdPcGuard k pc (σ.view (prod r k))) :
    (prodProgram persistent inp r k).next pc σ =
      match pc with
      | .counter => .emitGroup ((gProdCounter r).head.emission (prod r k)) []
          (fun vs => match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)
      | .afterFirst => .finish
      | .afterLast => .emitGroup ((gProdBarrier r).head.emission (prod r k)) [] (fun _ => .reset)
      | .reset => .finish := by
  cases pc with
  | counter =>
    simp only [prodProgram, hg, ↓reduceIte, prod_next_counter_eq persistent r k σ hg, mapProdNext]
  | afterFirst =>
    have h := prod_seg_afterFirst_eq persistent r k σ hg
    simp only [prodProgram, hg, ↓reduceIte, h.2.2.2, mapProdNext]
  | afterLast =>
    have h := prod_seg_afterLast_eq persistent r k σ hg
    simp only [prodProgram, hg, ↓reduceIte, h.2.2.2, mapProdNext]
  | reset =>
    have h := prod_seg_reset_eq persistent r k σ hg
    simp only [prodProgram, hg, ↓reduceIte, h.2.2.2, mapProdNext]

private theorem prodProgram_nextLocal (persistent : Bool) (inp : Inputs) (r k : Fin 2) :
    (prodProgram persistent inp r k).NextLocal := by
  intro pc σ τ _ hloc
  have hiff := prodPcGuard_of_sameLocal (a := prod r k) (k := k) (pc := pc) (by cases pc <;> exact hloc)
  by_cases hg : ProdPcGuard k pc (σ.view (prod r k))
  · have hg2 := hiff.mp hg
    rw [prodProgram_next_of_guard persistent inp r k pc σ hg,
        prodProgram_next_of_guard persistent inp r k pc τ hg2]
    cases pc <;> rfl
  · have hg2 : ¬ ProdPcGuard k pc (τ.view (prod r k)) := fun h => hg (hiff.mpr h)
    simp [prodProgram, hg, hg2]

private theorem entered_pure_footprintSound (r k : Fin 2) (v : Int) (code : List Stmt)
    (hcode : code = prodCut1FirstCode ∨ code = prodCut1LastCode) :
    ({ agent := prod r k
       run := fun σ => (Segment.ofStmts (prod r k) code).run (prodEntered r k v σ)
       reads := fun σ => (Segment.ofStmts (prod r k) code).reads (prodEntered r k v σ)
       writes := fun σ => (Segment.ofStmts (prod r k) code).writes (prodEntered r k v σ) } : Segment).FootprintSound := by
  have hseg := Segment.ofStmts_footprintSound_of_cta (a := prod r k) (c := ⟨r.val, [2 + k.val]⟩) rfl code
  constructor
  · intro σ σ' hrun q hq
    exact (hseg.frame (prodEntered r k v σ) σ' hrun q hq).trans ((prodEntered_props r k σ v).1 q)
  · intro σ σ' hrun
    constructor
    · rw [Segment.ofStmts_run_view] at hrun
      obtain ⟨b', hb', rfl⟩ := Option.map_eq_some_iff.mp hrun
      have hv0 : (prodEntered r k v σ).view (prod r k) =
          (σ.view (prod r k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v) :=
        DistState.view_setView (c := ⟨r.val, [2 + k.val]⟩) rfl σ _ rfl rfl rfl
      have hpres := stepStmts_pureAssign_preserves (prodCut1_allPure code hcode) hb'
      rw [hv0] at hpres
      have hwA : (Segment.ofStmts (prod r k) code).writes (prodEntered r k v σ) = ∅ := by
        ext q; simp [Segment.ofStmts, prodCut1_pure_foot code hcode]
      have hcell1 : ∀ q, ((prodEntered r k v σ).setView (prod r k) b').cell q = (prodEntered r k v σ).cell q :=
        fun q => hseg.frame (prodEntered r k v σ) _ (by rw [Segment.ofStmts_run_view, hb']; rfl) q (by rw [hwA]; exact Set.notMem_empty q)
      have hcell2 : ∀ q, (σ.setView (prod r k) b').cell q = σ.cell q := by
        have hstep2 : stepStmts (.assign .int [] "__triton_dist_site0_result" (.constInt v) :: code) (σ.view (prod r k)) = some b' := by
          rw [stepStmts]
          have hs0 : stepStmt (.assign .int [] "__triton_dist_site0_result" (.constInt v)) (σ.view (prod r k)) =
              some ((σ.view (prod r k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v)) := by
            simp [stepStmt, evalOp]
          rw [hs0]; dsimp only; rw [← hv0]; exact hb'
        have hseg2 := Segment.ofStmts_footprintSound_of_cta (a := prod r k) (c := ⟨r.val, [2 + k.val]⟩) rfl
          (.assign .int [] "__triton_dist_site0_result" (.constInt v) :: code)
        have hrun2 : (Segment.ofStmts (prod r k) (.assign .int [] "__triton_dist_site0_result" (.constInt v) :: code)).run σ =
            some (σ.setView (prod r k) b') := by
          rw [Segment.ofStmts_run_view, hstep2]; rfl
        have hw2 : (Segment.ofStmts (prod r k) (.assign .int [] "__triton_dist_site0_result" (.constInt v) :: code)).writes σ = ∅ := by
          ext q; simp [Segment.ofStmts, stmtsFoot, stmtFoot, opReads, stepStmt, evalOp, Foot.seq, prodCut1_pure_foot code hcode]
        exact fun q => hseg2.frame σ _ hrun2 q (by rw [hw2]; exact Set.notMem_empty q)
      exact ⟨b', setView_prodEntered_eq r k σ v b' hpres.1 hpres.2.1 hpres.2.2 hcell1 hcell2⟩
    · intro b hb1 hb2
      have hne : b ≠ prod r k := fun heq => hb1 (by subst heq; simp [prod, Agent.within])
      exact sameLocal_trans ((prodEntered_props r k σ v).2.1 b hne)
        ((hseg.confined (prodEntered r k v σ) σ' hrun).2 b hb1 hb2)
  · intro σ₁ σ₂ hag hloc
    have hag' : DistState.AgreesOn ((Segment.ofStmts (prod r k) code).reads (prodEntered r k v σ₁))
        (prodEntered r k v σ₁) (prodEntered r k v σ₂) := fun q hq => by
      rw [(prodEntered_props r k σ₁ v).1 q, (prodEntered_props r k σ₂ v).1 q]
      exact hag q hq
    exact hseg.reads_determine (prodEntered r k v σ₁) (prodEntered r k v σ₂) hag'
      (prodEntered_sameLocal_congr r k v hloc)

open Classical in
private theorem guarded_footprintSound (a : Agent) (P : DistState → Prop)
    (hP : ∀ σ₁ σ₂, DistState.SameLocal a σ₁ σ₂ → (P σ₁ ↔ P σ₂))
    (base : Segment) (hagent : base.agent = a) (hfs : base.FootprintSound) :
    ({ agent := a
       run := fun σ => if P σ then base.run σ else none
       reads := fun σ => if P σ then base.reads σ else ∅
       writes := fun σ => if P σ then base.writes σ else ∅ } : Segment).FootprintSound := by
  constructor
  · intro σ σ' hrun q hq
    by_cases hp : P σ
    · simp only [hp, ↓reduceIte] at hrun hq
      exact hfs.frame σ σ' hrun q hq
    · simp [hp] at hrun
  · intro σ σ' hrun
    by_cases hp : P σ
    · simp only [hp, ↓reduceIte] at hrun
      have hc := hfs.confined σ σ' hrun
      simpa [hagent] using hc
    · simp [hp] at hrun
  · intro σ₁ σ₂ hag hloc
    have hiff := hP σ₁ σ₂ hloc
    by_cases hp : P σ₁
    · have hp2 := hiff.mp hp
      simp only [hp, hp2, ↓reduceIte] at hag ⊢
      have hloc' : DistState.SameLocal base.agent σ₁ σ₂ := by simpa [hagent] using hloc
      obtain ⟨hr, hw, hdet⟩ := hfs.reads_determine σ₁ σ₂ hag hloc'
      exact ⟨hr, hw, fun σ₁' hrun₁ => by
        obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
        exact ⟨σ₂', hrun₂, hagW, by simpa [hagent] using hlocW⟩⟩
    · have hp2 : ¬ P σ₂ := fun h => hp (hiff.mpr h)
      refine ⟨by simp [hp, hp2], by simp [hp, hp2], fun σ₁' hrun₁ => by simp [hp] at hrun₁⟩

open Classical in
private theorem prodProgram_footprintSound (persistent : Bool) (inp : Inputs) (r k : Fin 2)
    (pc : ProdPC) :
    ((prodProgram persistent inp r k).segment pc).FootprintSound := by
  have hP : ∀ σ₁ σ₂, DistState.SameLocal (prod r k) σ₁ σ₂ →
      (ProdGuard (σ₁.view (prod r k)) ↔ ProdGuard (σ₂.view (prod r k))) :=
    fun _ _ hl => prodGuard_of_sameLocal hl
  cases pc with
  | counter =>
    exact guarded_footprintSound (prod r k) (fun σ => ProdGuard (σ.view (prod r k))) hP
      (Segment.ofStmts (prod r k) (gemmTileStmts inp r k ++ prodCut0Code)) rfl
      (Segment.ofStmts_footprintSound_of_cta (c := ⟨r.val, [2 + k.val]⟩) rfl _)
  | afterFirst =>
    have heq : (prodProgram persistent inp r k).segment .afterFirst =
        { agent := prod r k
          run := fun σ => if ProdGuard (σ.view (prod r k)) then
            (Segment.ofStmts (prod r k) prodCut1FirstCode).run (prodEntered r k 0 σ) else none
          reads := fun σ => if ProdGuard (σ.view (prod r k)) then
            (Segment.ofStmts (prod r k) prodCut1FirstCode).reads (prodEntered r k 0 σ) else ∅
          writes := fun σ => if ProdGuard (σ.view (prod r k)) then
            (Segment.ofStmts (prod r k) prodCut1FirstCode).writes (prodEntered r k 0 σ) else ∅ } := by
      simp only [prodProgram, ProdPcGuard]
      congr 1 <;> (funext σ; by_cases hg : ProdGuard (σ.view (prod r k)) <;>
        simp [hg, prod_seg_afterFirst_eq persistent r k σ])
    rw [heq]
    exact guarded_footprintSound (prod r k) (fun σ => ProdGuard (σ.view (prod r k))) hP _ rfl
      (entered_pure_footprintSound r k 0 prodCut1FirstCode (.inl rfl))
  | afterLast =>
    have heq : (prodProgram persistent inp r k).segment .afterLast =
        { agent := prod r k
          run := fun σ => if ProdGuard (σ.view (prod r k)) then
            (Segment.ofStmts (prod r k) prodCut1LastCode).run (prodEntered r k 1 σ) else none
          reads := fun σ => if ProdGuard (σ.view (prod r k)) then
            (Segment.ofStmts (prod r k) prodCut1LastCode).reads (prodEntered r k 1 σ) else ∅
          writes := fun σ => if ProdGuard (σ.view (prod r k)) then
            (Segment.ofStmts (prod r k) prodCut1LastCode).writes (prodEntered r k 1 σ) else ∅ } := by
      simp only [prodProgram, ProdPcGuard]
      congr 1 <;> (funext σ; by_cases hg : ProdGuard (σ.view (prod r k)) <;>
        simp [hg, prod_seg_afterLast_eq persistent r k σ])
    rw [heq]
    exact guarded_footprintSound (prod r k) (fun σ => ProdGuard (σ.view (prod r k))) hP _ rfl
      (entered_pure_footprintSound r k 1 prodCut1LastCode (.inr rfl))
  | reset =>
    have hPr : ∀ σ₁ σ₂, DistState.SameLocal (prod r k) σ₁ σ₂ →
        (ProdResetGuard k (σ₁.view (prod r k)) ↔ ProdResetGuard k (σ₂.view (prod r k))) :=
      fun _ _ hl => prodResetGuard_of_sameLocal hl
    have heq : (prodProgram persistent inp r k).segment .reset =
        { agent := prod r k
          run := fun σ => if ProdResetGuard k (σ.view (prod r k)) then
            (Segment.ofStmts (prod r k) prodCut2ResetCode).run σ else none
          reads := fun σ => if ProdResetGuard k (σ.view (prod r k)) then
            (Segment.ofStmts (prod r k) prodCut2ResetCode).reads σ else ∅
          writes := fun σ => if ProdResetGuard k (σ.view (prod r k)) then
            (Segment.ofStmts (prod r k) prodCut2ResetCode).writes σ else ∅ } := by
      simp only [prodProgram, ProdPcGuard]
      congr 1 <;> (funext σ; by_cases hg : ProdResetGuard k (σ.view (prod r k)) <;>
        simp [hg, prod_seg_reset_eq persistent r k σ])
    rw [heq]
    exact guarded_footprintSound (prod r k) (fun σ => ProdResetGuard k (σ.view (prod r k))) hPr _ rfl
      (Segment.ofStmts_footprintSound_of_cta (c := ⟨r.val, [2 + k.val]⟩) rfl _)

/-- Lift a `ProdPC` program to `UnifiedPC` (`Sum.inl`). -/
def liftLeft (p : AgentProgram ProdPC) (a : Agent) : AgentProgram UnifiedPC where
  segment
    | .inl pc => p.segment pc
    | .inr _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next
    | .inl pc, σ => match p.next pc σ with
      | .finish => .finish
      | .emitGroup h t k => .emitGroup h t (fun vs => .inl (k vs))
    | .inr _, _ => .finish

/-- Lift a `RepPC` consumer program to `UnifiedPC` (`Sum.inr`). -/
def liftRight (q : AgentProgram RepPC) (a : Agent) : AgentProgram UnifiedPC where
  segment
    | .inr pc => q.segment pc
    | .inl _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next
    | .inr pc, σ => match q.next pc σ with
      | .finish => .finish
      | .emitGroup h t k => .emitGroup h t (fun vs => .inr (k vs))
    | .inl _, _ => .finish

private def idleUnified (a : Agent) : AgentProgram UnifiedPC where
  segment _ := { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next _ _ := .finish

private theorem liftLeft_nextLocal {p : AgentProgram ProdPC} {a : Agent}
    (hp : p.NextLocal) : (liftLeft p a).NextLocal := by
  intro pc σ τ hag hloc
  cases pc with
  | inl pc =>
    have heq := hp pc σ τ hag hloc
    simp [liftLeft, heq]
  | inr _ => rfl

private theorem liftRight_nextLocal {q : AgentProgram RepPC} {a : Agent}
    (hq : q.NextLocal) : (liftRight q a).NextLocal := by
  intro pc σ τ hag hloc
  cases pc with
  | inl _ => rfl
  | inr pc =>
    have heq := hq pc σ τ hag hloc
    simp [liftRight, heq]

private theorem liftLeft_footprintSound {p : AgentProgram ProdPC} {a : Agent}
    (hp : ∀ pc, (p.segment pc).FootprintSound) (pc : UnifiedPC) :
    ((liftLeft p a).segment pc).FootprintSound := by
  cases pc with
  | inl pc => exact hp pc
  | inr _ => exact emptySegment_footprintSound a

private theorem liftRight_footprintSound {q : AgentProgram RepPC} {a : Agent}
    (hq : ∀ pc, (q.segment pc).FootprintSound) (pc : UnifiedPC) :
    ((liftRight q a).segment pc).FootprintSound := by
  cases pc with
  | inl _ => exact emptySegment_footprintSound a
  | inr pc => exact hq pc

/-- **Unified compiled producer + consumer `Dist.Launch`** on 2 ranks × (2 producer
actors + 2 consumer CTAs), combining `CounterRepair.nonPersistentElected`
(`persistent = false`) or `CounterRepair.persistentElected` (`persistent = true`)
with `RepairedSourceConsumer.repairedLocalLaunch` (`reduceTopkAllreduceFixedBody`). -/
def unifiedLaunch (persistent : Bool) (inp : Inputs) (w : CellWrites) : Launch UnifiedPC where
  program
    | .thread ⟨0, [2]⟩ 0 0 => liftLeft (prodProgram persistent inp 0 0) (prod 0 0)
    | .thread ⟨0, [3]⟩ 0 0 => liftLeft (prodProgram persistent inp 0 1) (prod 0 1)
    | .thread ⟨1, [2]⟩ 0 0 => liftLeft (prodProgram persistent inp 1 0) (prod 1 0)
    | .thread ⟨1, [3]⟩ 0 0 => liftLeft (prodProgram persistent inp 1 1) (prod 1 1)
    | .cta ⟨0, [0]⟩ => liftRight ((repairedLocalLaunch w).program (cta 0 0)) (cta 0 0)
    | .cta ⟨0, [1]⟩ => liftRight ((repairedLocalLaunch w).program (cta 0 1)) (cta 0 1)
    | .cta ⟨1, [0]⟩ => liftRight ((repairedLocalLaunch w).program (cta 1 0)) (cta 1 0)
    | .cta ⟨1, [1]⟩ => liftRight ((repairedLocalLaunch w).program (cta 1 1)) (cta 1 1)
    | a => idleUnified a
  start
    | .thread ⟨0, [2]⟩ 0 0 => some (.inl .counter)
    | .thread ⟨0, [3]⟩ 0 0 => some (.inl .counter)
    | .thread ⟨1, [2]⟩ 0 0 => some (.inl .counter)
    | .thread ⟨1, [3]⟩ 0 0 => some (.inl .counter)
    | .cta ⟨0, [0]⟩ => some (.inr .start)
    | .cta ⟨0, [1]⟩ => some (.inr .start)
    | .cta ⟨1, [0]⟩ => some (.inr .start)
    | .cta ⟨1, [1]⟩ => some (.inr .start)
    | _ => none
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := gridRoster
  cells := w

private theorem unifiedLaunch_program_prod (persistent : Bool) (inp : Inputs) (w : CellWrites)
    (r k : Fin 2) :
    (unifiedLaunch persistent inp w).program (prod r k) =
      liftLeft (prodProgram persistent inp r k) (prod r k) := by
  fin_cases r <;> fin_cases k <;> rfl

private theorem unifiedLaunch_program_cta (persistent : Bool) (inp : Inputs) (w : CellWrites)
    (r p : Fin 2) :
    (unifiedLaunch persistent inp w).program (cta r p) =
      liftRight ((repairedLocalLaunch w).program (cta r p)) (cta r p) := by
  fin_cases r <;> fin_cases p <;> rfl

private theorem unifiedLaunch_start_prod (persistent : Bool) (inp : Inputs) (w : CellWrites)
    (r k : Fin 2) :
    (unifiedLaunch persistent inp w).start (prod r k) = some (.inl .counter) := by
  fin_cases r <;> fin_cases k <;> rfl

private theorem unifiedLaunch_start_cta (persistent : Bool) (inp : Inputs) (w : CellWrites)
    (r p : Fin 2) :
    (unifiedLaunch persistent inp w).start (cta r p) = some (.inr .start) := by
  fin_cases r <;> fin_cases p <;> rfl

private theorem prod_ne_cta (r k r' p : Fin 2) : prod r k ≠ cta r' p := by
  simp [prod, cta]

private theorem prod_inj {r1 k1 r2 k2 : Fin 2} (h : prod r1 k1 = prod r2 k2) :
    r1 = r2 ∧ k1 = k2 := by
  fin_cases r1 <;> fin_cases k1 <;> fin_cases r2 <;> fin_cases k2 <;> simp [prod] at h ⊢

private theorem cta_inj' {r1 p1 r2 p2 : Fin 2} (h : cta r1 p1 = cta r2 p2) :
    r1 = r2 ∧ p1 = p2 := by
  fin_cases r1 <;> fin_cases p1 <;> fin_cases r2 <;> fin_cases p2 <;> simp [cta] at h ⊢

private theorem unifiedLaunch_program_idle (persistent : Bool) (inp : Inputs) (w : CellWrites)
    (a : Agent) (h : ¬ ((∃ r k : Fin 2, a = prod r k) ∨ (∃ r p : Fin 2, a = cta r p))) :
    (unifiedLaunch persistent inp w).program a = idleUnified a := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pid⟩
    match r, pid with
    | 0, [0] => exact False.elim (h (.inr ⟨0, 0, rfl⟩))
    | 0, [1] => exact False.elim (h (.inr ⟨0, 1, rfl⟩))
    | 1, [0] => exact False.elim (h (.inr ⟨1, 0, rfl⟩))
    | 1, [1] => exact False.elim (h (.inr ⟨1, 1, rfl⟩))
    | 0, [] | 0, _ :: _ :: _ | 0, (_ + 2) :: _
    | 1, [] | 1, _ :: _ :: _ | 1, (_ + 2) :: _
    | _ + 2, _ => simp [unifiedLaunch]
  | thread c g t =>
    rcases c with ⟨r, pid⟩
    match r, pid, g, t with
    | 0, [2], 0, 0 => exact False.elim (h (.inl ⟨0, 0, rfl⟩))
    | 0, [3], 0, 0 => exact False.elim (h (.inl ⟨0, 1, rfl⟩))
    | 1, [2], 0, 0 => exact False.elim (h (.inl ⟨1, 0, rfl⟩))
    | 1, [3], 0, 0 => exact False.elim (h (.inl ⟨1, 1, rfl⟩))
    | 0, [], _, _ | 0, [0], _, _ | 0, [1], _, _ | 0, (_ + 4) :: _, _, _ | 0, _ :: _ :: _, _, _
    | 0, [2], _ + 1, _ | 0, [2], 0, _ + 1 | 0, [3], _ + 1, _ | 0, [3], 0, _ + 1
    | 1, [], _, _ | 1, [0], _, _ | 1, [1], _, _ | 1, (_ + 4) :: _, _, _ | 1, _ :: _ :: _, _, _
    | 1, [2], _ + 1, _ | 1, [2], 0, _ + 1 | 1, [3], _ + 1, _ | 1, [3], 0, _ + 1
    | _ + 2, _, _, _ => simp [unifiedLaunch]
  | rank _ | group _ _ => rfl

private theorem unifiedLaunch_start_iff (persistent : Bool) (inp : Inputs) (w : CellWrites) (a : Agent) :
    ((unifiedLaunch persistent inp w).start a).isSome ↔
      (∃ r k : Fin 2, a = prod r k) ∨ (∃ r p : Fin 2, a = cta r p) := by
  constructor
  · intro h
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match r, pid with
      | 0, [0] => exact .inr ⟨0, 0, rfl⟩
      | 0, [1] => exact .inr ⟨0, 1, rfl⟩
      | 1, [0] => exact .inr ⟨1, 0, rfl⟩
      | 1, [1] => exact .inr ⟨1, 1, rfl⟩
      | 0, [] | 0, _ :: _ :: _ | 0, (_ + 2) :: _
      | 1, [] | 1, _ :: _ :: _ | 1, (_ + 2) :: _
      | _ + 2, _ => simp [unifiedLaunch] at h
    | thread c g t =>
      rcases c with ⟨r, pid⟩
      match r, pid, g, t with
      | 0, [2], 0, 0 => exact .inl ⟨0, 0, rfl⟩
      | 0, [3], 0, 0 => exact .inl ⟨0, 1, rfl⟩
      | 1, [2], 0, 0 => exact .inl ⟨1, 0, rfl⟩
      | 1, [3], 0, 0 => exact .inl ⟨1, 1, rfl⟩
      | 0, [], _, _ | 0, [0], _, _ | 0, [1], _, _ | 0, (_ + 4) :: _, _, _ | 0, _ :: _ :: _, _, _
      | 0, [2], _ + 1, _ | 0, [2], 0, _ + 1 | 0, [3], _ + 1, _ | 0, [3], 0, _ + 1
      | 1, [], _, _ | 1, [0], _, _ | 1, [1], _, _ | 1, (_ + 4) :: _, _, _ | 1, _ :: _ :: _, _, _
      | 1, [2], _ + 1, _ | 1, [2], 0, _ + 1 | 1, [3], _ + 1, _ | 1, [3], 0, _ + 1
      | _ + 2, _, _, _ => simp [unifiedLaunch] at h
    | rank _ | group _ _ => simp [unifiedLaunch] at h
  · rintro (⟨r, k, rfl⟩ | ⟨r, p, rfl⟩)
    · rw [unifiedLaunch_start_prod]; rfl
    · rw [unifiedLaunch_start_cta]; rfl

/-! ### Unconditional invariant for `SoundLaunch` (`nestedPath`, `uniqueThreadPath`, `rosters`) -/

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

private theorem fireGroup_singleton {l : Launch P} {a : Agent} {m final : Machine} {e : Emission} {vs}
    (fg : FireGroup l a m [e] final vs) :
    ∃ mem pending v, Fire l m e mem pending v ∧ vs = [v] ∧
      final = { mem := mem, history := m.history ++ [.issued a e], pending := pending } := by
  cases fg with
  | cons _ _ _ f rest =>
    cases rest with
    | nil => exact ⟨_, _, _, f, rfl, rfl⟩

private def consExpectedArr (tr : Trace) (r p : Fin 2) : RepPC → Prop
  | .start | .localReduce => Trace.arrivals tr (cta r p) (gridBar r) = 0
  | .preWait => Trace.arrivals tr (cta r p) (gridBar r) = 1
  | .afterPre | .poll0 | .poll1 | .postArrive =>
      Trace.arrivals tr (cta r p) (gridBar r) = 1 ∧
      (cta r p, .wait (gridBar r) .ge 2 (.atomic .gpu .acquire)) ∈ tr
  | .postWait | .allreduce => Trace.arrivals tr (cta r p) (gridBar r) = 2

private def UncondUniInv (persistent : Bool) (inp : Inputs) (w : CellWrites)
    (s : Config UnifiedPC) : Prop :=
  (∀ x ∈ s.history,
    (∃ r k : Fin 2, x.program? = some (prod r k) ∧ x.owner = prod r k) ∨
    (∃ r p : Fin 2, x.program? = some (cta r p) ∧ x.owner = cta r p)) ∧
  (∀ a, s.pc a ≠ none → (∃ r k : Fin 2, a = prod r k) ∨ (∃ r p : Fin 2, a = cta r p)) ∧
  (∀ r k : Fin 2,
    match s.pc (prod r k) with
    | none => True
    | some (.ready pc) => ∃ ppc, pc = .inl ppc
    | some (.waiting h t k') =>
      t = [] ∧ h.actor = prod r k ∧
      (h.event = .access .update (cntCell r.val) (.atomic .gpu .acqRel) ∨
       h.event = .access .update (gemmDoneCell r.val) (.atomic .sys .release)) ∧
      ∀ vs, ∃ ppc, k' vs = .inl ppc) ∧
  (∀ r p : Fin 2,
    match s.pc (cta r p) with
    | none => True
    | some (.ready pc) => ∃ rpc, pc = .inr rpc ∧ consExpectedArr s.trace r p rpc
    | some (.waiting h t k') =>
      t = [] ∧ h.actor = cta r p ∧
      ∃ rpc, consExpectedArr s.trace r p rpc ∧
      match rpc with
      | .start => h = (gWaitGemm r).head.emission (cta r p) ∧ ∀ vs, k' vs = .inr .localReduce
      | .localReduce => h = (gBumpGrid r).head.emission (cta r p) ∧ ∀ vs, k' vs = .inr .preWait
      | .preWait => h = (gWaitGrid r 2).head.emission (cta r p) ∧ ∀ vs, k' vs = .inr .afterPre
      | .afterPre =>
        if p = 0 then h = (gStoreTopk r).head.emission (cta r p) ∧ ∀ vs, k' vs = .inr .poll0
        else h = (gBumpGrid r).head.emission (cta r p) ∧ ∀ vs, k' vs = .inr .postWait
      | .poll0 => p = 0 ∧ h = (gPollTopk 0).head.emission (cta r p) ∧ ∀ vs, k' vs = .inr .poll1
      | .poll1 => p = 0 ∧ h = (gPollTopk 1).head.emission (cta r p) ∧ ∀ vs, k' vs = .inr .postArrive
      | .postArrive => p = 0 ∧ h = (gBumpGrid r).head.emission (cta r p) ∧ ∀ vs, k' vs = .inr .postWait
      | .postWait => h = (gWaitGrid r 4).head.emission (cta r p) ∧ ∀ vs, k' vs = .inr .allreduce
      | .allreduce => False) ∧
  s.pending = [] ∧
  RosterDiscipline (unifiedLaunch persistent inp w) s.trace

private theorem uncondUniInv_init (persistent : Bool) (inp : Inputs) (w : CellWrites)
    (init : DistState) :
    UncondUniInv persistent inp w ((unifiedLaunch persistent inp w).initial init) := by
  refine ⟨by simp [Launch.initial], fun a ha => ?_, fun r k => ?_, fun r p => ?_, rfl, ?_⟩
  · have hs : ((unifiedLaunch persistent inp w).start a).isSome := by
      simp only [Launch.initial] at ha
      cases h : (unifiedLaunch persistent inp w).start a <;> simp [h] at ha ⊢
    exact (unifiedLaunch_start_iff persistent inp w a).mp hs
  · simp [Launch.initial, unifiedLaunch_start_prod]
  · simp [Launch.initial, unifiedLaunch_start_cta, consExpectedArr, Trace.arrivals, Machine.trace]
  · intro pre x post h; cases pre <;> simp [Launch.initial, Machine.trace] at h

private theorem consExpectedArr_mono {tr : Trace} {e : Agent × Event} {r p : Fin 2} {rpc : RepPC}
    (hne : e.1 ≠ cta r p) (h : consExpectedArr tr r p rpc) :
    consExpectedArr (tr ++ [e]) r p rpc := by
  have harr : Trace.arrivals (tr ++ [e]) (cta r p) (gridBar r) = Trace.arrivals tr (cta r p) (gridBar r) := by
    rw [trace_arrivals_append_one]; simp [hne]
  cases rpc <;> simp only [consExpectedArr] at h ⊢
  all_goals try rw [harr]; exact h
  all_goals exact ⟨by rw [harr]; exact h.1, List.mem_append_left _ h.2⟩

private theorem uncondUniInv_step {persistent : Bool} {inp : Inputs} {w : CellWrites}
    {s u : Config UnifiedPC} {c : Choice}
    (hi : UncondUniInv persistent inp w s) (st : step (unifiedLaunch persistent inp w) s c u) :
    UncondUniInv persistent inp w u := by
  rcases hi with ⟨hhist, hdom, hprod, hcons, hpend, hrost⟩
  cases st with
  | @segment a pc seg mem atPC hcode _ _ success =>
    have htr : (s.history ++ [Occurrence.segment a (seg.reads s.mem) (seg.writes s.mem)]).filterMap Occurrence.event? =
        s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    subst hcode
    rcases hdom a (by simp [atPC]) with ⟨r, k, rfl⟩ | ⟨r, p, rfl⟩
    · have hp0 := hprod r k; rw [atPC] at hp0
      obtain ⟨ppc, rfl⟩ := hp0
      refine ⟨fun x hx => ?_, fun a' ha' => ?_, ?_, ?_, hpend, by simpa [Machine.trace, htr] using hrost⟩
      · rcases List.mem_append.mp hx with hx | hx
        · exact hhist x hx
        · simp at hx; subst hx; exact .inl ⟨r, k, rfl, rfl⟩
      · by_cases he : a' = prod r k
        · subst he; exact .inl ⟨r, k, rfl⟩
        · simp [he] at ha'; exact hdom a' ha'
      · intro r' k'
        by_cases he : prod r' k' = prod r k
        · obtain ⟨rfl, rfl⟩ := prod_inj he.symm
          simp only [Function.update_self, unifiedLaunch_program_prod, liftLeft]
          by_cases hg : ProdPcGuard k ppc (s.mem.view (prod r k))
          · rw [prodProgram_next_of_guard persistent inp r k ppc s.mem hg]
            cases ppc with
            | counter =>
              simp [Next.cursor, gProdCounter, SiteEvent.emission]
            | afterFirst => simp [Next.cursor]
            | afterLast =>
              simp [Next.cursor, gProdBarrier, SiteEvent.emission]
            | reset => simp [Next.cursor]
          · simp [prodProgram, hg, Next.cursor]
        · simp only [Function.update_of_ne he]
          exact hprod r' k'
      · intro r' p'
        simp only [Function.update_of_ne (prod_ne_cta r k r' p').symm, Machine.trace, htr]
        exact hcons r' p'
    · have hc0 := hcons r p; rw [atPC] at hc0
      obtain ⟨rpc, rfl, harr⟩ := hc0
      refine ⟨fun x hx => ?_, fun a' ha' => ?_, ?_, ?_, hpend, by simpa [Machine.trace, htr] using hrost⟩
      · rcases List.mem_append.mp hx with hx | hx
        · exact hhist x hx
        · simp at hx; subst hx; exact .inr ⟨r, p, rfl, rfl⟩
      · by_cases he : a' = cta r p
        · subst he; exact .inr ⟨r, p, rfl⟩
        · simp [he] at ha'; exact hdom a' ha'
      · intro r' k'
        simp only [Function.update_of_ne (prod_ne_cta r' k' r p)]
        exact hprod r' k'
      · intro r' p'
        by_cases he : cta r' p' = cta r p
        · obtain ⟨rfl, rfl⟩ := cta_inj' he.symm
          simp only [Function.update_self, unifiedLaunch_program_cta, liftRight, Machine.trace]
          cases hnx : ((repairedLocalLaunch w).program (cta r p)).next rpc s.mem with
          | finish => simp [Next.cursor]
          | emitGroup h t k' =>
            simp only [Next.cursor]
            obtain ⟨ht, hact, hspec⟩ := repairedLocal_program_next_spec w r p rpc s.mem hnx
            refine ⟨ht, hact, rpc, by simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using harr, ?_⟩
            cases rpc with
            | start => exact ⟨hspec.1, fun vs => by simp [hspec.2 vs]⟩
            | localReduce => exact ⟨hspec.1, fun vs => by simp [hspec.2 vs]⟩
            | preWait => exact ⟨hspec.1, fun vs => by simp [hspec.2 vs]⟩
            | afterPre =>
              by_cases hp0 : p = 0
              · simp only [hp0, ↓reduceIte] at hspec ⊢
                exact ⟨hspec.1, fun vs => by simp [hspec.2 vs]⟩
              · simp only [hp0, ↓reduceIte] at hspec ⊢
                exact ⟨hspec.1, fun vs => by simp [hspec.2 vs]⟩
            | poll0 => exact ⟨hspec.1, hspec.2.1, fun vs => by simp [hspec.2.2 vs]⟩
            | poll1 => exact ⟨hspec.1, hspec.2.1, fun vs => by simp [hspec.2.2 vs]⟩
            | postArrive => exact ⟨hspec.1, hspec.2.1, fun vs => by simp [hspec.2.2 vs]⟩
            | postWait => exact ⟨hspec.1, fun vs => by simp [hspec.2 vs]⟩
            | allreduce => exact False.elim hspec
        · simp only [Function.update_of_ne he, Machine.trace, htr]
          exact hcons r' p'
  | @fire a h t k' final vs atPC _ events =>
    rcases hdom a (by simp [atPC]) with ⟨r, k, rfl⟩ | ⟨r, p, rfl⟩
    · have hp0 := hprod r k; rw [atPC] at hp0
      rcases hp0 with ⟨rfl, hact, hev, hk⟩
      obtain ⟨mem', pend', v, hf, rfl, hfin⟩ := fireGroup_singleton events
      have hpend' : pend' = [] := by
        cases hf <;> try exact hpend
        all_goals (rcases hev with h1 | h1 <;> simp at h1)
      have htr : final.trace = s.trace ++ [(prod r k, h.event)] := by
        rw [hfin]; simp [Machine.trace, List.filterMap_append, Occurrence.event?, hact]
      refine ⟨fun x hx => ?_, fun a' ha' => ?_, ?_, ?_, by rw [hfin]; exact hpend', ?_⟩
      · rw [hfin] at hx
        rcases List.mem_append.mp hx with hx | hx
        · exact hhist x hx
        · simp at hx; subst hx; exact .inl ⟨r, k, rfl, hact⟩
      · by_cases he : a' = prod r k
        · subst he; exact .inl ⟨r, k, rfl⟩
        · simp [he] at ha'; exact hdom a' ha'
      · intro r' k''
        by_cases he : prod r' k'' = prod r k
        · obtain ⟨rfl, rfl⟩ := prod_inj he
          simp only [Function.update_self]; exact hk [v]
        · simp only [Function.update_of_ne he]; exact hprod r' k''
      · intro r' p'
        simp only [Function.update_of_ne (prod_ne_cta r k r' p').symm, htr]
        have hc := hcons r' p'
        cases hpc' : s.pc (cta r' p') with
        | none => trivial
        | some cur =>
          rw [hpc'] at hc
          cases cur with
          | ready pc' =>
            rcases hc with ⟨rpc, rfl, ha⟩
            exact ⟨rpc, rfl, consExpectedArr_mono (prod_ne_cta r k r' p') ha⟩
          | waiting h' t' k'' =>
            rcases hc with ⟨ht', hact', rpc, ha, hrest⟩
            exact ⟨ht', hact', rpc, consExpectedArr_mono (prod_ne_cta r k r' p') ha, hrest⟩
      · rw [htr]
        apply rosterDiscipline_append_one hrost
        intro c hc
        rcases hev with hev | hev <;> simp [hev, Event.bump?]
    · have hc0 := hcons r p; rw [atPC] at hc0
      rcases hc0 with ⟨rfl, hact, rpc, harr, hspec⟩
      obtain ⟨mem', pend', v, hf, rfl, hfin⟩ := fireGroup_singleton events
      have htr : final.trace = s.trace ++ [(cta r p, h.event)] := by
        rw [hfin]; simp [Machine.trace, List.filterMap_append, Occurrence.event?, hact]
      have hpend' : pend' = [] := by
        have hnotInit : ∀ tr, h.event ≠ .initiate tr := by
          cases rpc <;> try (rcases hspec with ⟨rfl, _⟩; intro tr he; cases he)
          · by_cases hp0 : p = 0
            · simp [hp0] at hspec; rcases hspec with ⟨rfl, _⟩; intro tr he; cases he
            · simp [hp0] at hspec; rcases hspec with ⟨rfl, _⟩; intro tr he; cases he
          · rcases hspec with ⟨_, rfl, _⟩; intro tr he; cases he
          · rcases hspec with ⟨_, rfl, _⟩; intro tr he; cases he
          · rcases hspec with ⟨_, rfl, _⟩; intro tr he; cases he
          · exact False.elim hspec
        cases hf <;> try exact hpend
        exact False.elim (hnotInit _ rfl)
      have hmem : cta r p ∈ [cta r 0, cta r 1] := by fin_cases p <;> simp
      have hnodup : ([cta r 0, cta r 1] : List Agent).Nodup := by
        fin_cases r <;> simp [cta]
      have hgr : (unifiedLaunch persistent inp w).roster (gridBar r) = some [cta r 0, cta r 1] := by
        fin_cases r <;> rfl
      refine ⟨fun x hx => ?_, fun a' ha' => ?_, ?_, ?_, by rw [hfin]; exact hpend', ?_⟩
      · rw [hfin] at hx
        rcases List.mem_append.mp hx with hx | hx
        · exact hhist x hx
        · simp at hx; subst hx; exact .inr ⟨r, p, rfl, hact⟩
      · by_cases he : a' = cta r p
        · subst he; exact .inr ⟨r, p, rfl⟩
        · simp [he] at ha'; exact hdom a' ha'
      · intro r' k'
        simp only [Function.update_of_ne (prod_ne_cta r' k' r p)]
        exact hprod r' k'
      · intro r' p'
        by_cases he : cta r' p' = cta r p
        · obtain ⟨rfl, rfl⟩ := cta_inj' he.symm
          simp only [Function.update_self, htr]
          cases rpc with
          | start =>
            rcases hspec with ⟨rfl, hk⟩
            refine ⟨.localReduce, hk [v], ?_⟩
            simp only [consExpectedArr, gWaitGemm, SiteEvent.emission, trace_arrivals_append_one,
              Event.bump?] at harr ⊢
            simpa using harr
          | localReduce =>
            rcases hspec with ⟨rfl, hk⟩
            refine ⟨.preWait, hk [v], ?_⟩
            simp only [consExpectedArr, gBumpGrid, SiteEvent.emission, trace_arrivals_append_one,
              Event.bump?, Option.map_some, and_self, ↓reduceIte] at harr ⊢
            omega
          | preWait =>
            rcases hspec with ⟨rfl, hk⟩
            refine ⟨.afterPre, hk [v], ?_⟩
            simp only [consExpectedArr, gWaitGrid, SiteEvent.emission, trace_arrivals_append_one,
              Event.bump?] at harr ⊢
            exact ⟨by simpa using harr, List.mem_append_right _ (List.mem_singleton_self _)⟩
          | afterPre =>
            by_cases hp0 : p = 0
            · simp only [hp0, ↓reduceIte] at hspec
              rcases hspec with ⟨rfl, hk⟩
              refine ⟨.poll0, hk [v], ?_⟩
              simp only [consExpectedArr, gStoreTopk, SiteEvent.emission, trace_arrivals_append_one,
                Event.bump?] at harr ⊢
              exact ⟨by simpa using harr.1, List.mem_append_left _ harr.2⟩
            · simp only [hp0, ↓reduceIte] at hspec
              rcases hspec with ⟨rfl, hk⟩
              refine ⟨.postWait, hk [v], ?_⟩
              simp only [consExpectedArr, gBumpGrid, SiteEvent.emission, trace_arrivals_append_one,
                Event.bump?, Option.map_some, and_self, ↓reduceIte] at harr ⊢
              have := harr.1; omega
          | poll0 =>
            rcases hspec with ⟨_, rfl, hk⟩
            refine ⟨.poll1, hk [v], ?_⟩
            simp only [consExpectedArr, gPollTopk, SiteEvent.emission, trace_arrivals_append_one,
              Event.bump?] at harr ⊢
            exact ⟨by simpa using harr.1, List.mem_append_left _ harr.2⟩
          | poll1 =>
            rcases hspec with ⟨_, rfl, hk⟩
            refine ⟨.postArrive, hk [v], ?_⟩
            simp only [consExpectedArr, gPollTopk, SiteEvent.emission, trace_arrivals_append_one,
              Event.bump?] at harr ⊢
            exact ⟨by simpa using harr.1, List.mem_append_left _ harr.2⟩
          | postArrive =>
            rcases hspec with ⟨_, rfl, hk⟩
            refine ⟨.postWait, hk [v], ?_⟩
            simp only [consExpectedArr, gBumpGrid, SiteEvent.emission, trace_arrivals_append_one,
              Event.bump?, Option.map_some, and_self, ↓reduceIte] at harr ⊢
            have := harr.1; omega
          | postWait =>
            rcases hspec with ⟨rfl, hk⟩
            refine ⟨.allreduce, hk [v], ?_⟩
            simp only [consExpectedArr, gWaitGrid, SiteEvent.emission, trace_arrivals_append_one,
              Event.bump?] at harr ⊢
            simpa using harr
          | allreduce => exact False.elim hspec
        · simp only [Function.update_of_ne he, htr]
          have hc := hcons r' p'
          cases hpc' : s.pc (cta r' p') with
          | none => trivial
          | some cur =>
            rw [hpc'] at hc
            cases cur with
            | ready pc' =>
              rcases hc with ⟨rpc', rfl, ha⟩
              exact ⟨rpc', rfl, consExpectedArr_mono (Ne.symm he) ha⟩
            | waiting h' t' k'' =>
              rcases hc with ⟨ht', hact', rpc', ha, hrest⟩
              exact ⟨ht', hact', rpc', consExpectedArr_mono (Ne.symm he) ha, hrest⟩
      · rw [htr]
        apply rosterDiscipline_append_one hrost
        intro c hc
        cases rpc with
        | start =>
          rcases hspec with ⟨rfl, _⟩
          simp [gWaitGemm, SiteEvent.emission, Event.bump?]
          intro cmp n m members heq _
          cases heq; simp [Counter.IsBarrier] at hc
        | localReduce =>
          rcases hspec with ⟨rfl, _⟩
          simp only [gBumpGrid, SiteEvent.emission, Event.bump?, Option.some.injEq]
          refine ⟨fun b hb hbc => ?_, fun _ _ _ _ heq => by cases heq⟩
          subst hb; subst hbc
          exact ⟨[cta r 0, cta r 1], .atomic .gpu .release, hgr, hnodup, rfl, hmem, rfl, .inl harr⟩
        | preWait =>
          rcases hspec with ⟨rfl, _⟩
          simp only [gWaitGrid, SiteEvent.emission, Event.bump?, reduceCtorEq, false_implies,
            implies_true, true_and]
          intro cmp n m members heq hrm
          injection heq with hcEq hcmp hn hm
          subst hcEq hcmp hn hm
          rw [hgr] at hrm; injection hrm with hmemEq; subst hmemEq
          simp only [consExpectedArr] at harr
          exact ⟨hmem, rfl, by omega, by simp [harr]⟩
        | afterPre =>
          by_cases hp0 : p = 0
          · simp only [hp0, ↓reduceIte] at hspec
            rcases hspec with ⟨rfl, _⟩
            simp [gStoreTopk, SiteEvent.emission, Event.bump?]
          · simp only [hp0, ↓reduceIte] at hspec
            rcases hspec with ⟨rfl, _⟩
            simp only [gBumpGrid, SiteEvent.emission, Event.bump?, Option.some.injEq]
            refine ⟨fun b hb hbc => ?_, fun _ _ _ _ heq => by cases heq⟩
            subst hb; subst hbc
            exact ⟨[cta r 0, cta r 1], .atomic .gpu .release, hgr, hnodup, rfl, hmem, rfl,
              .inr ⟨.atomic .gpu .acquire, by simpa [harr.1] using harr.2⟩⟩
        | poll0 =>
          rcases hspec with ⟨_, rfl, _⟩
          simp [gPollTopk, SiteEvent.emission, Event.bump?]
          intro cmp n m members heq _
          cases heq; simp [Counter.IsBarrier] at hc
        | poll1 =>
          rcases hspec with ⟨_, rfl, _⟩
          simp [gPollTopk, SiteEvent.emission, Event.bump?]
          intro cmp n m members heq _
          cases heq; simp [Counter.IsBarrier] at hc
        | postArrive =>
          rcases hspec with ⟨_, rfl, _⟩
          simp only [gBumpGrid, SiteEvent.emission, Event.bump?, Option.some.injEq]
          refine ⟨fun b hb hbc => ?_, fun _ _ _ _ heq => by cases heq⟩
          subst hb; subst hbc
          exact ⟨[cta r 0, cta r 1], .atomic .gpu .release, hgr, hnodup, rfl, hmem, rfl,
            .inr ⟨.atomic .gpu .acquire, by simpa [harr.1] using harr.2⟩⟩
        | postWait =>
          rcases hspec with ⟨rfl, _⟩
          simp only [gWaitGrid, SiteEvent.emission, Event.bump?, reduceCtorEq, false_implies,
            implies_true, true_and]
          intro cmp n m members heq hrm
          injection heq with hcEq hcmp hn hm
          subst hcEq hcmp hn hm
          rw [hgr] at hrm; injection hrm with hmemEq; subst hmemEq
          simp only [consExpectedArr] at harr
          exact ⟨hmem, rfl, by omega, by simp [harr]⟩
        | allreduce => exact False.elim hspec
  | @deliver pre post o b old outstanding =>
    simp [hpend] at outstanding

private theorem uncondUniInv_of_run {persistent : Bool} {inp : Inputs} {w : CellWrites}
    {init : DistState} {sched : Schedule} {f : Config UnifiedPC}
    (run : Run (unifiedLaunch persistent inp w) ((unifiedLaunch persistent inp w).initial init) sched f) :
    UncondUniInv persistent inp w f := by
  have go : ∀ {s t : Config UnifiedPC} {cs},
      Run (unifiedLaunch persistent inp w) s cs t →
      UncondUniInv persistent inp w s → UncondUniInv persistent inp w t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun hi => ih (uncondUniInv_step hi st)
  exact go run (uncondUniInv_init persistent inp w init)

/-- **Unconditional 7-field `SoundLaunch`** for `unifiedLaunch persistent inp w`
(both non-persistent `persistent = false` and persistent `persistent = true`,
including M2 `RosterDiscipline` on the frontend's single-counter two-phase `gridBar r`). -/
theorem unified_sound (persistent : Bool) (inp : Inputs) (w : CellWrites) :
    SoundLaunch (unifiedLaunch persistent inp w) where
  localNext a := by
    by_cases h : (∃ r k : Fin 2, a = prod r k) ∨ (∃ r p : Fin 2, a = cta r p)
    · rcases h with ⟨r, k, rfl⟩ | ⟨r, p, rfl⟩
      · rw [unifiedLaunch_program_prod]
        exact liftLeft_nextLocal (prodProgram_nextLocal persistent inp r k)
      · rw [unifiedLaunch_program_cta]
        exact liftRight_nextLocal ((repairedLocal_sound w).localNext (cta r p))
    · rw [unifiedLaunch_program_idle persistent inp w a h]; intro _ _ _ _ _; rfl
  footprints a pc := by
    by_cases h : (∃ r k : Fin 2, a = prod r k) ∨ (∃ r p : Fin 2, a = cta r p)
    · rcases h with ⟨r, k, rfl⟩ | ⟨r, p, rfl⟩
      · rw [unifiedLaunch_program_prod]
        exact liftLeft_footprintSound (prodProgram_footprintSound persistent inp r k) pc
      · rw [unifiedLaunch_program_cta]
        exact liftRight_footprintSound ((repairedLocal_sound w).footprints (cta r p)) pc
    · rw [unifiedLaunch_program_idle persistent inp w a h]; exact emptySegment_footprintSound a
  pidLength a c hs hcta := by
    rcases (unifiedLaunch_start_iff persistent inp w a).mp hs with ⟨r, k, rfl⟩ | ⟨r, p, rfl⟩
    · simp [prod, Agent.cta?] at hcta; subst hcta; rfl
    · simp [cta, Agent.cta?] at hcta; subst hcta; rfl
  groups a pc s h t k hnext := by
    by_cases hdom : (∃ r k : Fin 2, a = prod r k) ∨ (∃ r p : Fin 2, a = cta r p)
    · rcases hdom with ⟨r, k', rfl⟩ | ⟨r, p, rfl⟩
      · rw [unifiedLaunch_program_prod] at hnext
        cases pc with
        | inr _ => simp [liftLeft] at hnext
        | inl ppc =>
          simp only [liftLeft] at hnext
          by_cases hg : ProdPcGuard k' ppc (s.view (prod r k'))
          · rw [prodProgram_next_of_guard persistent inp r k' ppc s hg] at hnext
            cases ppc with
            | counter =>
              simp only [Next.emitGroup.injEq] at hnext
              rcases hnext with ⟨rfl, rfl, _⟩
              exact ⟨.inl rfl, fun x hx => by simp at hx; subst hx; simp [gProdCounter, SiteEvent.emission, prod, Agent.within]⟩
            | afterLast =>
              simp only [Next.emitGroup.injEq] at hnext
              rcases hnext with ⟨rfl, rfl, _⟩
              exact ⟨.inl rfl, fun x hx => by simp at hx; subst hx; simp [gProdBarrier, SiteEvent.emission, prod, Agent.within]⟩
            | afterFirst | reset => simp at hnext
          · simp [prodProgram, hg] at hnext
      · rw [unifiedLaunch_program_cta] at hnext
        cases pc with
        | inl _ => simp [liftRight] at hnext
        | inr rpc =>
          simp only [liftRight] at hnext
          cases hnx : ((repairedLocalLaunch w).program (cta r p)).next rpc s with
          | finish => simp [hnx] at hnext
          | emitGroup h' t' k' =>
            simp only [hnx, Next.emitGroup.injEq] at hnext
            rcases hnext with ⟨rfl, rfl, _⟩
            exact (repairedLocal_sound w).groups (cta r p) rpc s h' t' k' hnx
    · rw [unifiedLaunch_program_idle persistent inp w a hdom] at hnext; cases hnext
  nestedPath s sched f run x hx y hy a hpx hpy := by
    have hi := (uncondUniInv_of_run run).1
    rcases hi x hx with ⟨r1, k1, hpx1, hox1⟩ | ⟨r1, p1, hpx1, hox1⟩ <;>
    rcases hi y hy with ⟨r2, k2, hpy1, hoy1⟩ | ⟨r2, p2, hpy1, hoy1⟩
    · rw [hpx1] at hpx; rw [hpy1] at hpy
      have heq : prod r1 k1 = prod r2 k2 := (Option.some.inj hpx).trans (Option.some.inj hpy).symm
      rw [hox1, hoy1, heq]; left; simp [prod, Agent.within]
    · rw [hpx1] at hpx; rw [hpy1] at hpy
      exact False.elim (prod_ne_cta r1 k1 r2 p2 ((Option.some.inj hpx).trans (Option.some.inj hpy).symm))
    · rw [hpx1] at hpx; rw [hpy1] at hpy
      exact False.elim (prod_ne_cta r2 k2 r1 p1 ((Option.some.inj hpy).trans (Option.some.inj hpx).symm))
    · rw [hpx1] at hpx; rw [hpy1] at hpy
      have heq : cta r1 p1 = cta r2 p2 := (Option.some.inj hpx).trans (Option.some.inj hpy).symm
      rw [hox1, hoy1, heq]; left; simp [cta, Agent.within, Agent.cta?]
  uniqueThreadPath s sched f run x hx y hy c g t hox hoy a b hpx hpy := by
    have hi := (uncondUniInv_of_run run).1
    rcases hi x hx with ⟨r1, k1, hpx1, hox1⟩ | ⟨r1, p1, hpx1, hox1⟩
    · rcases hi y hy with ⟨r2, k2, hpy1, hoy1⟩ | ⟨r2, p2, hpy1, hoy1⟩
      · rw [hox1] at hox; rw [hoy1] at hoy
        have heq : prod r1 k1 = prod r2 k2 := hox.trans hoy.symm
        rw [hpx1] at hpx; rw [hpy1] at hpy
        cases Option.some.inj hpx; cases Option.some.inj hpy
        exact heq
      · rw [hoy1] at hoy; simp [cta] at hoy
    · rw [hox1] at hox; simp [cta] at hox
  rosters s sched f run := (uncondUniInv_of_run run).2.2.2.2.2

/-! ### Section 3: Compositional projection, zero-`CountingEdge` DRF, liveness, both CTA orders, and `ImplementsAll` -/

/-- Consumer-side initial cell map: overlays `gemmDoneCell r = 1` and
`gemmCell r k c = inp r k c` on top of `init` so `repairedLocalLaunch w`
starts directly from a `ValidInit inp` state. -/
def consInitCell (inp : Inputs) (init : DistState) (q : Addr) : MemCell :=
  if q = gemmDoneCell 0 ∨ q = gemmDoneCell 1 then .of .nat 1
  else if q = gemmCell 0 0 0 then .of .bf16 (some (inp 0 0 0))
  else if q = gemmCell 0 0 1 then .of .bf16 (some (inp 0 0 1))
  else if q = gemmCell 0 1 0 then .of .bf16 (some (inp 0 1 0))
  else if q = gemmCell 0 1 1 then .of .bf16 (some (inp 0 1 1))
  else if q = gemmCell 1 0 0 then .of .bf16 (some (inp 1 0 0))
  else if q = gemmCell 1 0 1 then .of .bf16 (some (inp 1 0 1))
  else if q = gemmCell 1 1 0 then .of .bf16 (some (inp 1 1 0))
  else if q = gemmCell 1 1 1 then .of .bf16 (some (inp 1 1 1))
  else init.cell q

/-- Projected consumer initial state for `repairedLocalLaunch w`. -/
def consInit (inp : Inputs) (init : DistState) : DistState :=
  { init with cell := consInitCell inp init }

private theorem gemmCell_ne_gemmDone (r k c r' : Fin 2) :
    gemmCell r.val k.val c.val ≠ gemmDoneCell r'.val := by
  fin_cases r <;> fin_cases k <;> fin_cases c <;> fin_cases r' <;> decide

private theorem gemmCell_inj {r1 k1 c1 r2 k2 c2 : Fin 2}
    (h : gemmCell r1.val k1.val c1.val = gemmCell r2.val k2.val c2.val) :
    r1 = r2 ∧ k1 = k2 ∧ c1 = c2 := by
  fin_cases r1 <;> fin_cases k1 <;> fin_cases c1 <;>
  fin_cases r2 <;> fin_cases k2 <;> fin_cases c2 <;> simp_all [gemmCell]

private theorem cntCell_ne_gemmDone (r r' : Fin 2) : cntCell r.val ≠ gemmDoneCell r'.val := by
  fin_cases r <;> fin_cases r' <;> decide

private theorem cntCell_ne_gemmCell (r r' k c : Fin 2) : cntCell r.val ≠ gemmCell r'.val k.val c.val := by
  fin_cases r <;> fin_cases r' <;> fin_cases k <;> fin_cases c <;> decide

private theorem cntCell_ne_topkDone (r r' : Fin 2) : cntCell r.val ≠ topkDoneCell r'.val := by
  fin_cases r <;> fin_cases r' <;> decide

private theorem gemmDone_ne_topkDone (r r' : Fin 2) : gemmDoneCell r.val ≠ topkDoneCell r'.val := by
  fin_cases r <;> fin_cases r' <;> decide

private theorem gemmCell_ne_topkDone (r k c r' : Fin 2) : gemmCell r.val k.val c.val ≠ topkDoneCell r'.val := by
  fin_cases r <;> fin_cases k <;> fin_cases c <;> fin_cases r' <;> decide

private theorem cntCell_inj {r1 r2 : Fin 2} (h : cntCell r1.val = cntCell r2.val) : r1 = r2 := by
  fin_cases r1 <;> fin_cases r2 <;> simp_all [cntCell]

private theorem gemmDone_inj {r1 r2 : Fin 2} (h : gemmDoneCell r1.val = gemmDoneCell r2.val) : r1 = r2 := by
  fin_cases r1 <;> fin_cases r2 <;> simp_all [gemmDoneCell]

private theorem topkDone_inj {r1 r2 : Fin 2} (h : topkDoneCell r1.val = topkDoneCell r2.val) : r1 = r2 := by
  fin_cases r1 <;> fin_cases r2 <;> simp_all [topkDoneCell]

private theorem cntCell_ne_reduceCell (r r' c : Fin 2) : cntCell r.val ≠ reduceCell r'.val c.val := by
  fin_cases r <;> fin_cases r' <;> fin_cases c <;> decide

private theorem cntCell_ne_outCell (r r' c : Fin 2) : cntCell r.val ≠ outCell r'.val c.val := by
  fin_cases r <;> fin_cases r' <;> fin_cases c <;> decide

private theorem gemmDone_ne_reduceCell (r r' c : Fin 2) : gemmDoneCell r.val ≠ reduceCell r'.val c.val := by
  fin_cases r <;> fin_cases r' <;> fin_cases c <;> decide

private theorem gemmDone_ne_outCell (r r' c : Fin 2) : gemmDoneCell r.val ≠ outCell r'.val c.val := by
  fin_cases r <;> fin_cases r' <;> fin_cases c <;> decide

private theorem gemmCell_ne_reduceCell (r k c r' c' : Fin 2) :
    gemmCell r.val k.val c.val ≠ reduceCell r'.val c'.val := by
  fin_cases r <;> fin_cases k <;> fin_cases c <;> fin_cases r' <;> fin_cases c' <;> decide

private theorem gemmCell_ne_outCell (r k c r' c' : Fin 2) :
    gemmCell r.val k.val c.val ≠ outCell r'.val c'.val := by
  fin_cases r <;> fin_cases k <;> fin_cases c <;> fin_cases r' <;> fin_cases c' <;> decide

private theorem consInit_cell_other {inp : Inputs} {init : DistState} {q : Addr}
    (h1 : ∀ r : Fin 2, q ≠ gemmDoneCell r.val)
    (h2 : ∀ r k c : Fin 2, q ≠ gemmCell r.val k.val c.val) :
    (consInit inp init).cell q = init.cell q := by
  simp only [consInit, consInitCell]
  have hd0 : q ≠ gemmDoneCell 0 := h1 0
  have hd1 : q ≠ gemmDoneCell 1 := h1 1
  have hg000 : q ≠ gemmCell 0 0 0 := h2 0 0 0
  have hg001 : q ≠ gemmCell 0 0 1 := h2 0 0 1
  have hg010 : q ≠ gemmCell 0 1 0 := h2 0 1 0
  have hg011 : q ≠ gemmCell 0 1 1 := h2 0 1 1
  have hg100 : q ≠ gemmCell 1 0 0 := h2 1 0 0
  have hg101 : q ≠ gemmCell 1 0 1 := h2 1 0 1
  have hg110 : q ≠ gemmCell 1 1 0 := h2 1 1 0
  have hg111 : q ≠ gemmCell 1 1 1 := h2 1 1 1
  simp [hd0, hd1, hg000, hg001, hg010, hg011, hg100, hg101, hg110, hg111]

private theorem consInit_validInit {inp : Inputs} {init : DistState}
    (hv : UnifiedValidInit init) : ValidInit inp (consInit inp init) := by
  rcases hv with ⟨hranks, hcta, _, _, _, htopk⟩
  refine ⟨hranks, hcta, ?_, ?_, ?_⟩
  · intro r; fin_cases r <;> simp [consInit, consInitCell]
  · intro r
    have h1 := consInit_cell_other (inp := inp) (init := init) (q := topkDoneCell r.val)
      (fun r' => (gemmDone_ne_topkDone r' r).symm)
      (fun r' k c => (gemmCell_ne_topkDone r' k c r).symm)
    exact h1.trans (htopk r)
  · intro r k c
    fin_cases r <;> fin_cases k <;> fin_cases c <;>
      simp [consInit, consInitCell, gemmDoneCell, gemmCell]

private theorem consInit_sameLocal (inp : Inputs) (init : DistState) (a : Agent) :
    DistState.SameLocal a init (consInit inp init) := by
  cases a <;> rfl

/-- Pure operations evaluate identically on `BlockAgree ∅` states. -/
private theorem evalOp_blockAgree_of_pureOp :
    ∀ {d : TileDType} {sh : TileShape} (o : Op d sh), pureOp o = Bool.true →
      ∀ {s₁ s₂ : BlockState}, BlockAgree ∅ s₁ s₂ → evalOp o s₁ = evalOp o s₂
  | _, _, .const _, _, _, _, _ | _, _, .constFloat _ _, _, _, _, _ | _, _, .constNat _, _, _, _, _
  | _, _, .constInt _, _, _, _, _ | _, _, .constBool _, _, _, _, _
  | _, _, .ptrBase _, _, _, _, _ | _, _, .arange _, _, _, _, _ => by simp [evalOp]
  | _, _, .ref .., _, _, _, h => by simp [evalOp, h.2.1]
  | _, _, .programId _, _, _, _, h => by simp [evalOp, h.2.2.1]
  | _, _, .numPrograms _, _, _, _, h => by simp [evalOp, h.2.2.2.2]
  | _, _, .boolNot a, hp, s₁, s₂, h | _, _, .full _ a, hp, s₁, s₂, h
  | _, _, .broadcast a _, hp, s₁, s₂, h | _, _, .castNatToInt a, hp, s₁, s₂, h
  | _, _, .castIntToNat a, hp, s₁, s₂, h | _, _, .castFloat _ _ a, hp, s₁, s₂, h
  | _, _, .withPrecision _ _ a, hp, s₁, s₂, h | _, _, .expandDim _ a, hp, s₁, s₂, h => by
    simp only [evalOp, evalOp_blockAgree_of_pureOp a hp h]
  | _, _, .eq _ _ a c, hp, s₁, s₂, h | _, _, .ne _ _ a c, hp, s₁, s₂, h
  | _, _, .le _ _ a c, hp, s₁, s₂, h | _, _, .ge _ _ a c, hp, s₁, s₂, h
  | _, _, .gt _ _ a c, hp, s₁, s₂, h | _, _, .lt _ _ a c, hp, s₁, s₂, h
  | _, _, .boolAnd _ a c, hp, s₁, s₂, h | _, _, .boolOr _ a c, hp, s₁, s₂, h
  | _, _, .ptrAdd _ a c, hp, s₁, s₂, h | _, _, .add _ _ a c, hp, s₁, s₂, h
  | _, _, .sub _ _ a c, hp, s₁, s₂, h | _, _, .mul _ _ a c, hp, s₁, s₂, h
  | _, _, .floorDiv _ _ a c, hp, s₁, s₂, h | _, _, .mod _ _ a c, hp, s₁, s₂, h => by
    have ⟨ha, hc⟩ := Bool.and_eq_true_iff.mp hp
    simp only [evalOp, evalOp_blockAgree_of_pureOp a ha h, evalOp_blockAgree_of_pureOp c hc h]
  | _, _, .where c x y, hp, s₁, s₂, h => by
    have ⟨h1, hy⟩ := Bool.and_eq_true_iff.mp hp
    have ⟨hc, hx⟩ := Bool.and_eq_true_iff.mp h1
    simp only [evalOp, evalOp_blockAgree_of_pureOp c hc h, evalOp_blockAgree_of_pureOp x hx h,
      evalOp_blockAgree_of_pureOp y hy h]
  | _, _, .negInf, h, _, _, _ | _, _, .rand .., h, _, _, _ | _, _, .randTensor .., h, _, _, _
  | _, _, .philox4x32 .., h, _, _, _ | _, _, .uniform32 .., h, _, _, _ | _, _, .negFloat .., h, _, _, _
  | _, _, .absFloat .., h, _, _, _ | _, _, .floatToInt .., h, _, _, _ | _, _, .floatToNat .., h, _, _, _
  | _, _, .castRealToInt8 .., h, _, _, _ | _, _, .decodeFloat8E5 .., h, _, _, _ | _, _, .div .., h, _, _, _
  | _, _, .divRN .., h, _, _, _ | _, _, .bitAnd .., h, _, _, _ | _, _, .bitOr .., h, _, _, _
  | _, _, .bitXor .., h, _, _, _ | _, _, .shiftLeft .., h, _, _, _ | _, _, .shiftRight .., h, _, _, _
  | _, _, .exp .., h, _, _, _ | _, _, .libdeviceExp .., h, _, _, _ | _, _, .libdeviceLog .., h, _, _, _
  | _, _, .libdeviceExpm1 .., h, _, _, _ | _, _, .libdeviceLog1p .., h, _, _, _ | _, _, .libdeviceTanh .., h, _, _, _
  | _, _, .exp2 .., h, _, _, _ | _, _, .log .., h, _, _, _ | _, _, .log2 .., h, _, _, _
  | _, _, .sigmoid .., h, _, _, _ | _, _, .sqrt .., h, _, _, _ | _, _, .rsqrt .., h, _, _, _
  | _, _, .libdeviceRsqrt .., h, _, _, _ | _, _, .tanh .., h, _, _, _ | _, _, .sin .., h, _, _, _
  | _, _, .cos .., h, _, _, _ | _, _, .tan .., h, _, _, _ | _, _, .atan .., h, _, _, _
  | _, _, .cosh .., h, _, _, _ | _, _, .sinh .., h, _, _, _ | _, _, .erf .., h, _, _, _
  | _, _, .minPosInf .., h, _, _, _ | _, _, .max2 .., h, _, _, _ | _, _, .maximumFloat .., h, _, _, _
  | _, _, .pow .., h, _, _, _ | _, _, .libdevicePowi .., h, _, _, _ | _, _, .ite .., h, _, _, _
  | _, _, .reduceMin .., h, _, _, _ | _, _, .reduceMax .., h, _, _, _ | _, _, .reduceMaxNat .., h, _, _, _
  | _, _, .reduceMaxInt .., h, _, _, _ | _, _, .reduceSum .., h, _, _, _ | _, _, .reduceSumBool .., h, _, _, _
  | _, _, .reduceSumTyped .., h, _, _, _ | _, _, .reduceMaxTyped .., h, _, _, _ | _, _, .scan .., h, _, _, _
  | _, _, .argMax .., h, _, _, _ | _, _, .argMaxInt .., h, _, _, _ | _, _, .indexedMaxValue .., h, _, _, _
  | _, _, .argMaxTyped .., h, _, _, _ | _, _, .argMin .., h, _, _, _ | _, _, .sort .., h, _, _, _
  | _, _, .dot .., h, _, _, _ | _, _, .dotTyped .., h, _, _, _ | _, _, .dotAcc .., h, _, _, _
  | _, _, .dotInt .., h, _, _, _ | _, _, .transpose .., h, _, _, _ | _, _, .reshape .., h, _, _, _
  | _, _, .remap .., h, _, _, _ | _, _, .join .., h, _, _, _ | _, _, .split .., h, _, _, _
  | _, _, .ptrSub .., h, _, _, _ | _, _, .makeBlockPtr .., h, _, _, _ | _, _, .makeBlockPtrDyn .., h, _, _, _
  | _, _, .makeBlockPtrDynOffsets .., h, _, _, _ | _, _, .makeBlockPtrDynMetadata .., h, _, _, _
  | _, _, .advanceBlockPtr .., h, _, _, _ | _, _, .advanceBlockPtrDyn .., h, _, _, _ | _, _, .load .., h, _, _, _
  | _, _, .natToReal .., h, _, _, _ | _, _, .intToReal .., h, _, _, _ | _, _, .minimumFloat .., h, _, _, _ =>
    Bool.noConfusion h

/-- Pure register-assignment sequences preserve `BlockAgree ∅` and leave memory untouched. -/
private theorem stepStmts_blockAgree_of_pureAssign {code : List Stmt}
    (hp : code.all isPureAssign = Bool.true) :
    ∀ {s₁ s₂ s₁' : BlockState}, BlockAgree ∅ s₁ s₂ → stepStmts code s₁ = some s₁' →
      ∃ s₂', stepStmts code s₂ = some s₂' ∧ BlockAgree ∅ s₁' s₂' ∧ s₂'.mem = s₂.mem := by
  induction code with
  | nil =>
    intro s₁ s₂ s₁' hag hrun
    rw [stepStmts] at hrun; cases hrun
    exact ⟨s₂, by simp [stepStmts], hag, rfl⟩
  | cons st rest ih =>
    intro s₁ s₂ s₁' hag hrun
    simp only [List.all_cons, Bool.and_eq_true] at hp
    rw [stepStmts] at hrun
    cases st with
    | assign d sh nm op =>
      simp only [isPureAssign] at hp
      cases he : evalOp op s₁ with
      | none => simp [stepStmt, he] at hrun
      | some v =>
        have he2 : evalOp op s₂ = some v := (evalOp_blockAgree_of_pureOp op hp.1 hag).symm.trans he
        have hs1 : stepStmt (.assign d sh nm op) s₁ = some (s₁.setReg nm d sh v) := by simp [stepStmt, he]
        have hs2 : stepStmt (.assign d sh nm op) s₂ = some (s₂.setReg nm d sh v) := by simp [stepStmt, he2]
        rw [hs1] at hrun; dsimp only at hrun
        have hag' : BlockAgree ∅ (s₁.setReg nm d sh v) (s₂.setReg nm d sh v) := by
          refine ⟨fun _ _ h => False.elim h, ?_, hag.2.2.1, hag.2.2.2.1, hag.2.2.2.2⟩
          simp only [BlockState.setReg, hag.2.1]
        obtain ⟨s₂', hr2, hag2, hm2⟩ := ih hp.2 hag' hrun
        refine ⟨s₂', ?_, hag2, hm2⟩
        rw [stepStmts, hs2]; exact hr2
    | _ => simp [isPureAssign] at hp

set_option maxRecDepth 20000 in
private theorem prodCut0_allPure : prodCut0Code.all isPureAssign = Bool.true := by rfl'

private theorem prodCut0_pure_foot (b : BlockState) : stmtsFoot prodCut0Code b = (∅, ∅) :=
  stmtsFoot_of_pureAssign prodCut0Code prodCut0_allPure b

private theorem stepStmts_append (xs ys : List Stmt) (b : BlockState) :
    stepStmts (xs ++ ys) b = (stepStmts xs b).bind (stepStmts ys) := by
  induction xs generalizing b with
  | nil => simp [stepStmts]
  | cons x rest ih =>
    simp only [List.cons_append, stepStmts]
    cases stepStmt x b with
    | none => rfl
    | some mid => exact ih mid

private theorem stmtsFoot_append (xs ys : List Stmt) (b : BlockState) :
    stmtsFoot (xs ++ ys) b =
      match stepStmts xs b with
      | none => stmtsFoot xs b
      | some mid => Foot.seq (stmtsFoot xs b) (stmtsFoot ys mid) := by
  induction xs generalizing b with
  | nil => simp [stmtsFoot, stepStmts, Foot.seq]
  | cons x rest ih =>
    simp only [List.cons_append, stmtsFoot, stepStmts]
    cases hst : stepStmt x b with
    | none => rfl
    | some mid =>
      dsimp only
      rw [ih mid]
      cases stepStmts rest mid with
      | none => rfl
      | some fin =>
        simp only [Foot.seq, Set.union_assoc]

private theorem gemmTileStmts_step (inp : Inputs) (r k : Fin 2) (b : BlockState) :
    stepStmts (gemmTileStmts inp r k) b =
      some ((b.writeMemTyped .bf16 "grouped_gemm_out_ptr" (2 * k.val) (some (inp r k 0))).writeMemTyped
        .bf16 "grouped_gemm_out_ptr" (2 * k.val + 1) (some (inp r k 1))) ∧
    stmtsFoot (gemmTileStmts inp r k) b =
      (∅, {(("grouped_gemm_out_ptr" : RegionName), 2 * k.val),
           (("grouped_gemm_out_ptr" : RegionName), 2 * k.val + 1)}) := by
  have hcf : ∀ (x : ℝ) (s : BlockState),
      @evalOp TileDType.bf16 [] (.constFloat .bf16 x) s = some (Tile.scalar (dtype := .bf16) (some x)) := by
    intro x s; unfold evalOp FloatDType.ofReal FloatDType.ofWithBot; rfl
  have hcn : ∀ (n : Nat) (s : BlockState),
      evalOp (.constNat n) s = some (Tile.scalar (dtype := .nat) n) := by
    intro n s; unfold evalOp; rfl
  constructor
  · simp only [gemmTileStmts, stepStmts, stepStmt, hcf, hcn, bind, Option.bind_some,
      TileShape.allIndices, List.foldl_cons, List.foldl_nil, Tile.scalar, ↓reduceIte]
    rfl
  · simp only [gemmTileStmts, stmtsFoot, stmtFoot, memReads, maskReads, accessCells, MaskOpt.Active,
      opReads, stepStmt, hcf, hcn, bind, Option.bind_some, TileShape.allIndices, List.foldl_cons,
      List.foldl_nil, ↓reduceIte, Foot.seq, Set.empty_union, Set.union_empty, Tile.scalar]
    ext ⟨reg, idx⟩
    · have hopr : ∀ (x : ℝ) (s : BlockState),
          @opReads TileDType.bf16 [] (.constFloat .bf16 x) s = ∅ := by
        intro x s; unfold opReads; rfl
      simp [hopr]
    · simp only [Set.mem_union, Set.mem_setOf_eq, Set.mem_insert_iff, Set.mem_singleton_iff,
        Option.some.injEq, exists_eq_left', Prod.mk.injEq]
      constructor
      · rintro (⟨_, _, h1, h2⟩ | ⟨_, _, h1, h2⟩)
        · left; exact ⟨h1, h2⟩
        · right; exact ⟨h1, h2⟩
      · rintro (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩)
        · left; exact ⟨PUnit.unit, trivial, rfl, rfl⟩
        · right; exact ⟨PUnit.unit, trivial, rfl, rfl⟩

private theorem prod_viewAddr_plain (r k : Fin 2) (reg : RegionName) (off : Nat)
    (hns : reg = "grouped_gemm_out_ptr" ∨ reg = "gemm_counter") :
    ViewName.address (prod r k) reg off = ⟨.global r.val, reg, off⟩ := by
  rcases hns with rfl | rfl <;> fin_cases r <;> fin_cases k <;> rfl

private theorem setView_cell_of_write (a : Agent) (c : Cta) (hcta : a.cta? = some c)
    (σ : DistState) (b : BlockState) (reg : RegionName) (off : Nat)
    (haddr : ViewName.address a reg off = ⟨.global c.rank, reg, off⟩)
    (hp : b.pids = DistState.programIds c.pid) (hu : b.undef = (σ.context a).undef)
    (hg : b.numPids = (σ.context a).numPids) :
    (σ.setView a b).cell ⟨.global c.rank, reg, off⟩ = b.mem reg off := by
  have hv := DistState.view_setView hcta σ b hp hu hg
  have hm := congrArg (fun s => s.mem reg off) hv
  rw [← haddr]
  cases a with
  | rank _ => simp [Agent.cta?] at hcta
  | cta c' => simpa [DistState.view, DistState.subView, DistState.block] using hm
  | group c' _ => simpa [DistState.view, DistState.subView, Agent.cta?] using hm
  | thread c' _ _ => simpa [DistState.view, DistState.subView, Agent.cta?] using hm

private theorem prod_seg_counter_exec (persistent : Bool) (inp : Inputs) (r k : Fin 2)
    (σ : DistState) (hag : BlockAgree ∅ (prodInitBlock k) (σ.view (prod r k))) :
    ∃ σ',
      ((prodProgram persistent inp r k).segment .counter).run σ = some σ' ∧
      ((prodProgram persistent inp r k).segment .counter).reads σ = ∅ ∧
      ((prodProgram persistent inp r k).segment .counter).writes σ =
        {gemmCell r.val k.val 0, gemmCell r.val k.val 1} ∧
      σ'.cell (gemmCell r.val k.val 0) = .of .bf16 (some (inp r k 0)) ∧
      σ'.cell (gemmCell r.val k.val 1) = .of .bf16 (some (inp r k 1)) ∧
      (∀ q, q ≠ gemmCell r.val k.val 0 → q ≠ gemmCell r.val k.val 1 → σ'.cell q = σ.cell q) ∧
      BlockAgree ∅ (prodAfterCut0Block k) (σ'.view (prod r k)) ∧
      (∀ a, a ≠ prod r k → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have hg : ProdGuard (σ.view (prod r k)) := prodGuard_initRegs _ hag.2.1.symm
  let b1 : BlockState :=
    ((σ.view (prod r k)).writeMemTyped .bf16 "grouped_gemm_out_ptr" (2 * k.val) (some (inp r k 0))).writeMemTyped
      .bf16 "grouped_gemm_out_ptr" (2 * k.val + 1) (some (inp r k 1))
  have hgemm := gemmTileStmts_step inp r k (σ.view (prod r k))
  have hag1 : BlockAgree ∅ (prodInitBlock k) b1 :=
    ⟨fun _ _ h => False.elim h, hag.2.1, hag.2.2.1, hag.2.2.2.1, hag.2.2.2.2⟩
  obtain ⟨b2, hb2, hag2, hm2⟩ := stepStmts_blockAgree_of_pureAssign prodCut0_allPure hag1 (prodAfterCut0Block_step k)
  have hstepAll : stepStmts (gemmTileStmts inp r k ++ prodCut0Code) (σ.view (prod r k)) = some b2 := by
    rw [stepStmts_append, hgemm.1]; exact hb2
  have hfootAll : stmtsFoot (gemmTileStmts inp r k ++ prodCut0Code) (σ.view (prod r k)) =
      (∅, {(("grouped_gemm_out_ptr" : RegionName), 2 * k.val),
           (("grouped_gemm_out_ptr" : RegionName), 2 * k.val + 1)}) := by
    rw [stmtsFoot_append, hgemm.1, hgemm.2]
    dsimp only
    rw [prodCut0_pure_foot]
    simp [Foot.seq]
  have hseg := Segment.ofStmts_footprintSound_of_cta (a := prod r k) (c := ⟨r.val, [2 + k.val]⟩) rfl
    (gemmTileStmts inp r k ++ prodCut0Code)
  let σ' := σ.setView (prod r k) b2
  have hrunBase : (Segment.ofStmts (prod r k) (gemmTileStmts inp r k ++ prodCut0Code)).run σ = some σ' := by
    rw [Segment.ofStmts_run_view, hstepAll]; rfl
  have hrBase : (Segment.ofStmts (prod r k) (gemmTileStmts inp r k ++ prodCut0Code)).reads σ = ∅ := by
    ext q; simp [Segment.ofStmts, hfootAll]
  have hwBase : (Segment.ofStmts (prod r k) (gemmTileStmts inp r k ++ prodCut0Code)).writes σ =
      {gemmCell r.val k.val 0, gemmCell r.val k.val 1} := by
    ext q
    simp only [Segment.ofStmts, hfootAll, Set.mem_setOf_eq, Set.mem_insert_iff, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨reg, off⟩, hmem, rfl⟩
      rcases hmem with hmem | hmem <;> cases hmem
      · left; exact prod_viewAddr_plain r k _ _ (.inl rfl)
      · right; exact prod_viewAddr_plain r k _ _ (.inl rfl)
    · rintro (rfl | rfl)
      · exact ⟨⟨"grouped_gemm_out_ptr", 2 * k.val⟩, .inl rfl, by simpa [gemmCell] using (prod_viewAddr_plain r k _ _ (.inl rfl)).symm⟩
      · exact ⟨⟨"grouped_gemm_out_ptr", 2 * k.val + 1⟩, .inr rfl, by simpa [gemmCell] using (prod_viewAddr_plain r k _ _ (.inl rfl)).symm⟩
  have hpres := stepStmts_pureAssign_preserves prodCut0_allPure hb2
  have hview' : σ'.view (prod r k) = b2 :=
    DistState.view_setView (c := ⟨r.val, [2 + k.val]⟩) rfl σ b2
      (hpres.1.trans rfl) (hpres.2.1.trans rfl) (hpres.2.2.trans rfl)
  refine ⟨σ', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, setView_numRanks ..⟩
  · simp only [prodProgram, hg, ↓reduceIte]; exact hrunBase
  · simp only [prodProgram, hg, ↓reduceIte]; exact hrBase
  · simp only [prodProgram, hg, ↓reduceIte]; exact hwBase
  · have hcell := setView_cell_of_write (prod r k) ⟨r.val, [2 + k.val]⟩ rfl σ b2
      "grouped_gemm_out_ptr" (2 * k.val) (prod_viewAddr_plain r k _ _ (.inl rfl))
      (hpres.1.trans rfl) (hpres.2.1.trans rfl) (hpres.2.2.trans rfl)
    change σ'.cell ⟨.global r.val, "grouped_gemm_out_ptr", 2 * k.val⟩ = _
    rw [hcell, hm2]
    simp [b1, BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.writeMem,
      FloatDType.ofReal, FloatDType.ofWithBot, FloatDType.storeValue, FloatDType.toWithBot]
  · have hcell := setView_cell_of_write (prod r k) ⟨r.val, [2 + k.val]⟩ rfl σ b2
      "grouped_gemm_out_ptr" (2 * k.val + 1) (prod_viewAddr_plain r k _ _ (.inl rfl))
      (hpres.1.trans rfl) (hpres.2.1.trans rfl) (hpres.2.2.trans rfl)
    change σ'.cell ⟨.global r.val, "grouped_gemm_out_ptr", 2 * k.val + 1⟩ = _
    rw [hcell, hm2]
    simp [b1, BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.writeMem,
      FloatDType.ofReal, FloatDType.ofWithBot, FloatDType.storeValue, FloatDType.toWithBot]
  · intro q hq0 hq1
    exact hseg.frame σ σ' hrunBase q (by rw [hwBase]; simp [hq0, hq1])
  · rw [hview']; exact hag2
  · intro a hne; exact DistState.sameLocal_setView_ne σ hne b2

private theorem prod_seg_afterFirst_exec (persistent : Bool) (inp : Inputs) (r k : Fin 2)
    (σ : DistState) (hg : ProdGuard (σ.view (prod r k))) :
    ∃ σ',
      ((prodProgram persistent inp r k).segment .afterFirst).run σ = some σ' ∧
      ((prodProgram persistent inp r k).segment .afterFirst).reads σ = ∅ ∧
      ((prodProgram persistent inp r k).segment .afterFirst).writes σ = ∅ ∧
      (∀ q, σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ prod r k → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have heq := prod_seg_afterFirst_eq persistent r k σ hg
  obtain ⟨cut, hp, hcode, _⟩ := prod_cut1_first_prepare persistent r k (σ.view (prod r k)) hg
  have hv0 : (prodEntered r k 0 σ).view (prod r k) =
      (σ.view (prod r k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int)) :=
    DistState.view_setView (c := ⟨r.val, [2 + k.val]⟩) rfl σ _ rfl rfl rfl
  have hruns : stepStmts prodCut1FirstCode ((prodEntered r k 0 σ).view (prod r k)) = some cut.evaluated.state := by
    rw [hv0, ← hcode]
    exact Cursor.prepare_code_runs hp (by rw [prodCursorOf_eq]; exact prod_enter_afterFirst r _)
  let σ' := (prodEntered r k 0 σ).setView (prod r k) cut.evaluated.state
  have hrunBase : (Segment.ofStmts (prod r k) prodCut1FirstCode).run (prodEntered r k 0 σ) = some σ' := by
    rw [Segment.ofStmts_run_view, hruns]; rfl
  have hrBase : (Segment.ofStmts (prod r k) prodCut1FirstCode).reads (prodEntered r k 0 σ) = ∅ := by
    ext q; simp [Segment.ofStmts, prodCut1_pure_foot prodCut1FirstCode (.inl rfl)]
  have hwBase : (Segment.ofStmts (prod r k) prodCut1FirstCode).writes (prodEntered r k 0 σ) = ∅ := by
    ext q; simp [Segment.ofStmts, prodCut1_pure_foot prodCut1FirstCode (.inl rfl)]
  have hseg := Segment.ofStmts_footprintSound_of_cta (a := prod r k) (c := ⟨r.val, [2 + k.val]⟩) rfl prodCut1FirstCode
  refine ⟨σ', ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte, heq.1]; exact hrunBase
  · simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte, heq.2.1]; exact hrBase
  · simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte, heq.2.2.1]; exact hwBase
  · intro q
    exact (hseg.frame (prodEntered r k 0 σ) σ' hrunBase q (by rw [hwBase]; exact Set.notMem_empty q)).trans
      ((prodEntered_props r k σ 0).1 q)
  · intro a hne
    exact sameLocal_trans ((prodEntered_props r k σ 0).2.1 a hne)
      (DistState.sameLocal_setView_ne (prodEntered r k 0 σ) hne _)
  · exact (setView_numRanks ..).trans (prodEntered_props r k σ 0).2.2

private theorem prod_seg_afterLast_exec (persistent : Bool) (inp : Inputs) (r k : Fin 2)
    (σ : DistState) (hag : BlockAgree ∅ (prodAfterCut0Block k) (σ.view (prod r k))) :
    ∃ σ',
      ((prodProgram persistent inp r k).segment .afterLast).run σ = some σ' ∧
      ((prodProgram persistent inp r k).segment .afterLast).reads σ = ∅ ∧
      ((prodProgram persistent inp r k).segment .afterLast).writes σ = ∅ ∧
      (∀ q, σ'.cell q = σ.cell q) ∧
      ProdResetGuard k (σ'.view (prod r k)) ∧
      (∀ a, a ≠ prod r k → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have hg0 : ProdGuard (prodAfterCut0Block k) := by
    have h0 := prodGuard_initRegs (prodInitBlock k) rfl
    have hpres := stepStmts_pureAssignGuardPres prodCut0_guardPres (prodAfterCut0Block_step k)
    rcases h0 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
    refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
    · rw [hpres .int [] "group_id" (.inl rfl)]; exact h1a
    · intro dt' sh' hne; rw [hpres dt' sh' "group_id" (.inl rfl)]; exact h1b dt' sh' hne
    · rw [hpres .int [] "num_block_m" (.inr (.inl rfl))]; exact h2a
    · intro dt' sh' hne; rw [hpres dt' sh' "num_block_m" (.inr (.inl rfl))]; exact h2b dt' sh' hne
    · rw [hpres .int [] "tiles_n_this_group" (.inr (.inr rfl))]; exact h3a
    · intro dt' sh' hne; rw [hpres dt' sh' "tiles_n_this_group" (.inr (.inr rfl))]; exact h3b dt' sh' hne
  have hg : ProdGuard (σ.view (prod r k)) := by
    have hr : (prodAfterCut0Block k).regs = (σ.view (prod r k)).regs := hag.2.1
    rcases hg0 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
    exact ⟨⟨by rw [← hr]; exact h1a, fun dt' sh' hne => by rw [← hr]; exact h1b dt' sh' hne⟩,
           ⟨by rw [← hr]; exact h2a, fun dt' sh' hne => by rw [← hr]; exact h2b dt' sh' hne⟩,
           ⟨by rw [← hr]; exact h3a, fun dt' sh' hne => by rw [← hr]; exact h3b dt' sh' hne⟩⟩
  have heq := prod_seg_afterLast_eq persistent r k σ hg
  have hv0 : (prodEntered r k 1 σ).view (prod r k) =
      (σ.view (prod r k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int)) :=
    DistState.view_setView (c := ⟨r.val, [2 + k.val]⟩) rfl σ _ rfl rfl rfl
  have hagEnt : BlockAgree ∅
      ((prodAfterCut0Block k).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int)))
      ((prodEntered r k 1 σ).view (prod r k)) := by
    rw [hv0]
    refine ⟨fun _ _ h => False.elim h, ?_, hag.2.2.1, hag.2.2.2.1, hag.2.2.2.2⟩
    simp only [BlockState.setReg, hag.2.1]
  obtain ⟨b2, hb2, hag2, _⟩ :=
    stepStmts_blockAgree_of_pureAssign (prodCut1_allPure prodCut1LastCode (.inr rfl)) hagEnt (prodResetBlock_step k)
  let σ' := (prodEntered r k 1 σ).setView (prod r k) b2
  have hrunBase : (Segment.ofStmts (prod r k) prodCut1LastCode).run (prodEntered r k 1 σ) = some σ' := by
    rw [Segment.ofStmts_run_view, hb2]; rfl
  have hrBase : (Segment.ofStmts (prod r k) prodCut1LastCode).reads (prodEntered r k 1 σ) = ∅ := by
    ext q; simp [Segment.ofStmts, prodCut1_pure_foot prodCut1LastCode (.inr rfl)]
  have hwBase : (Segment.ofStmts (prod r k) prodCut1LastCode).writes (prodEntered r k 1 σ) = ∅ := by
    ext q; simp [Segment.ofStmts, prodCut1_pure_foot prodCut1LastCode (.inr rfl)]
  have hseg := Segment.ofStmts_footprintSound_of_cta (a := prod r k) (c := ⟨r.val, [2 + k.val]⟩) rfl prodCut1LastCode
  have hpres := stepStmts_pureAssign_preserves (prodCut1_allPure prodCut1LastCode (.inr rfl)) hb2
  have hview' : σ'.view (prod r k) = b2 :=
    DistState.view_setView (c := ⟨r.val, [2 + k.val]⟩) rfl (prodEntered r k 1 σ) b2
      hpres.1 hpres.2.1 hpres.2.2
  refine ⟨σ', ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte, heq.1]; exact hrunBase
  · simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte, heq.2.1]; exact hrBase
  · simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte, heq.2.2.1]; exact hwBase
  · intro q
    exact (hseg.frame (prodEntered r k 1 σ) σ' hrunBase q (by rw [hwBase]; exact Set.notMem_empty q)).trans
      ((prodEntered_props r k σ 1).1 q)
  · rw [hview']; exact hag2
  · intro a hne
    exact sameLocal_trans ((prodEntered_props r k σ 1).2.1 a hne)
      (DistState.sameLocal_setView_ne (prodEntered r k 1 σ) hne _)
  · exact (setView_numRanks ..).trans (prodEntered_props r k σ 1).2.2

private theorem prod_seg_reset_exec (persistent : Bool) (inp : Inputs) (r k : Fin 2)
    (σ : DistState) (hg : ProdResetGuard k (σ.view (prod r k))) :
    ∃ σ',
      ((prodProgram persistent inp r k).segment .reset).run σ = some σ' ∧
      ((prodProgram persistent inp r k).segment .reset).reads σ = ∅ ∧
      ((prodProgram persistent inp r k).segment .reset).writes σ = {cntCell r.val} ∧
      σ'.cell (cntCell r.val) = .of .int 0 ∧
      (∀ q, q ≠ cntCell r.val → σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ prod r k → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have heq := prod_seg_reset_eq persistent r k σ hg
  have hstep := prod_cut2_reset_step (σ.view (prod r k)) (prodResetGuard_to_prodGuard hg)
  let b' := (σ.view (prod r k)).writeMemTyped .int "gemm_counter" 0 0
  let σ' := σ.setView (prod r k) b'
  have hrunBase : (Segment.ofStmts (prod r k) prodCut2ResetCode).run σ = some σ' := by
    rw [Segment.ofStmts_run_view]
    change (stepStmts prodResetStmts (σ.view (prod r k))).map _ = some _
    rw [hstep.1]; rfl
  have hrBase : (Segment.ofStmts (prod r k) prodCut2ResetCode).reads σ = ∅ := by
    ext q
    change q ∈ (Segment.ofStmts (prod r k) prodResetStmts).reads σ ↔ q ∈ ∅
    simp [Segment.ofStmts, hstep.2]
  have hwBase : (Segment.ofStmts (prod r k) prodCut2ResetCode).writes σ = {cntCell r.val} := by
    ext q
    change q ∈ (Segment.ofStmts (prod r k) prodResetStmts).writes σ ↔ q ∈ {cntCell r.val}
    simp only [Segment.ofStmts, hstep.2, Set.mem_setOf_eq, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨reg, off⟩, hmem, rfl⟩
      cases hmem; exact prod_viewAddr_plain r k _ _ (.inr rfl)
    · rintro rfl
      exact ⟨⟨"gemm_counter", 0⟩, rfl, (prod_viewAddr_plain r k _ _ (.inr rfl)).symm⟩
  have hseg := Segment.ofStmts_footprintSound_of_cta (a := prod r k) (c := ⟨r.val, [2 + k.val]⟩) rfl prodCut2ResetCode
  refine ⟨σ', ?_, ?_, ?_, ?_, ?_, ?_, setView_numRanks ..⟩
  · simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte, heq.1]; exact hrunBase
  · simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte, heq.2.1]; exact hrBase
  · simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte, heq.2.2.1]; exact hwBase
  · have hcell := setView_cell_of_write (prod r k) ⟨r.val, [2 + k.val]⟩ rfl σ b'
      "gemm_counter" 0 (prod_viewAddr_plain r k _ _ (.inr rfl)) rfl rfl rfl
    change σ'.cell ⟨.global r.val, "gemm_counter", 0⟩ = _
    rw [hcell]
    simp [b', BlockState.writeMemTyped, BlockState.writeMem]
  · intro q hne
    exact hseg.frame σ σ' hrunBase q (by rw [hwBase]; simpa using hne)
  · intro a hne; exact DistState.sameLocal_setView_ne σ hne b'

/-- Lift a consumer `Cursor RepPC` into `Cursor UnifiedPC`. -/
private def liftCursorRight : Dist.Cursor RepPC → Dist.Cursor UnifiedPC
  | .ready pc => .ready (.inr pc)
  | .waiting h t k => .waiting h t (fun vs => .inr (k vs))

/-- Predicate identifying a producer occurrence in `unifiedLaunch`'s history. -/
private def IsProdOcc (x : Occurrence) : Prop :=
  ∃ r k : Fin 2,
    ((x = .segment (prod r k) ∅ {gemmCell r.val k.val 0, gemmCell r.val k.val 1}) ∨
     (x = .segment (prod r k) ∅ ∅) ∨
     (x = .segment (prod r k) ∅ {cntCell r.val})) ∨
    ((x = .issued (prod r k) ((gProdCounter r).head.emission (prod r k))) ∨
     (x = .issued (prod r k) ((gProdBarrier r).head.emission (prod r k))))

/-- Predicate identifying a consumer occurrence in `repairedLocalLaunch`'s history. -/
private def IsConsOcc (x : Occurrence) : Prop :=
  ∃ r p : Fin 2,
    x.program? = some (cta r p) ∧
    (∀ a t, x.event? ≠ some (a, .initiate t)) ∧
    (∀ a t s, x ≠ .delivered a t s) ∧
    (∀ r' : Fin 2, ∀ ak m, x.access (gemmDoneCell r'.val) ak m →
      m = .atomic .gpu .acquire ∧ x.owner.rankOf = r'.val) ∧
    (∀ c m, x.event?.bind (·.2.releaseOf?) = some (c, m) →
      (∀ r' : Fin 2, c ≠ .word (cntCell r'.val) ∧ c ≠ .word (gemmDoneCell r'.val)) ∧
      (∀ r' k c' : Fin 2, c ≠ .word (gemmCell r'.val k.val c'.val))) ∧
    (∀ b, x.event?.bind (·.2.bump?) = some b → b.counter.IsBarrier)

/-- Predicate classifying every consumer waiting emission produced by `repairedLocalLaunch`. -/
private def IsConsWait (r p : Fin 2) (h : Emission) : Prop :=
  (h = (gWaitGemm r).head.emission (cta r p) ∨
   h = (gBumpGrid r).head.emission (cta r p) ∨
   (∃ thr : Nat, h = (gWaitGrid r thr).head.emission (cta r p))) ∨
  (h = (gStoreTopk r).head.emission (cta r p) ∨
   (∃ peer : Fin 2, h = (gPollTopk peer).head.emission (cta r p)))

private theorem isConsOcc_of_segment {w : CellWrites} {r p : Fin 2} {pc : RepPC} {σ : DistState} :
    IsConsOcc (.segment (cta r p) ((((repairedLocalLaunch w).program (cta r p)).segment pc).reads σ)
      ((((repairedLocalLaunch w).program (cta r p)).segment pc).writes σ)) := by
  have hsub := repairedLocal_program_footprint_subset w r p pc σ
  refine ⟨r, p, rfl, (fun _ _ h => by cases h), (fun _ _ _ h => by cases h), ?_,
    (fun _ _ h => by cases h), (fun _ h => by cases h)⟩
  intro r' ak m hacc
  cases ak <;> cases m <;> simp only [Occurrence.access] at hacc
  · have h1 := hsub.1 hacc
    cases pc <;> simp only [Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false] at h1
    · rcases h1 with h1 | h1
      · exact False.elim (gemmCell_ne_gemmDone r 0 p r' h1.symm)
      · exact False.elim (gemmCell_ne_gemmDone r 1 p r' h1.symm)
    · rcases h1 with h1 | h1
      · exact False.elim (gemmDone_ne_reduceCell r' 0 p h1)
      · exact False.elim (gemmDone_ne_reduceCell r' 1 p h1)
  · have h1 := hsub.2 hacc
    cases pc <;> simp only [Set.mem_singleton_iff, Set.mem_empty_iff_false] at h1
    · exact False.elim (gemmDone_ne_reduceCell r' r p h1)
    · exact False.elim (gemmDone_ne_outCell r' r p h1)

private theorem isConsOcc_of_wait {r p : Fin 2} {hC : Emission} (hshape : IsConsWait r p hC) :
    IsConsOcc (.issued (cta r p) hC) := by
  rcases hshape with (rfl | rfl | ⟨thr, rfl⟩) | (rfl | ⟨peer, rfl⟩)
  · exact ⟨r, p, rfl, (fun _ _ h => by simp [Occurrence.event?, gWaitGemm, SiteEvent.emission] at h),
      (fun _ _ _ h => by cases h),
      (fun r' ak m h => by
        simp only [Occurrence.access, gWaitGemm, SiteEvent.emission, Event.accesses,
          List.mem_singleton, Prod.mk.injEq] at h
        rcases h with ⟨_, hcell, rfl⟩
        have hrEq := gemmDone_inj hcell
        subst hrEq
        exact ⟨rfl, by simp [Occurrence.owner, gWaitGemm, SiteEvent.emission, cta, Agent.rankOf]⟩),
      (fun _ _ h => by simp [Occurrence.event?, gWaitGemm, SiteEvent.emission, Event.releaseOf?] at h),
      (fun _ h => by simp [Occurrence.event?, gWaitGemm, SiteEvent.emission, Event.bump?] at h)⟩
  · exact ⟨r, p, rfl, (fun _ _ h => by simp [Occurrence.event?, gBumpGrid, SiteEvent.emission] at h),
      (fun _ _ _ h => by cases h),
      (fun _ _ _ h => by simp [Occurrence.access, gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses, gridBar] at h),
      (fun c m h => by
        simp only [Occurrence.event?, Option.bind_some, gBumpGrid, SiteEvent.emission,
          Event.releaseOf?, Option.some.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, _⟩
        exact ⟨fun r' => ⟨by simp [gridBar], by simp [gridBar]⟩, fun _ _ _ => by simp [gridBar]⟩),
      (fun b h => by
        simp only [Occurrence.event?, Option.bind_some, gBumpGrid, SiteEvent.emission,
          Event.bump?, Option.some.injEq] at h
        rw [← h]
        fin_cases r <;> trivial)⟩
  · exact ⟨r, p, rfl, (fun _ _ h => by simp [Occurrence.event?, gWaitGrid, SiteEvent.emission] at h),
      (fun _ _ _ h => by cases h),
      (fun _ _ _ h => by simp [Occurrence.access, gWaitGrid, SiteEvent.emission, Event.accesses, gridBar] at h),
      (fun _ _ h => by simp [Occurrence.event?, gWaitGrid, SiteEvent.emission, Event.releaseOf?] at h),
      (fun _ h => by simp [Occurrence.event?, gWaitGrid, SiteEvent.emission, Event.bump?] at h)⟩
  · exact ⟨r, p, rfl, (fun _ _ h => by simp [Occurrence.event?, gStoreTopk, SiteEvent.emission] at h),
      (fun _ _ _ h => by cases h),
      (fun r' _ _ h => by
        simp only [Occurrence.access, gStoreTopk, SiteEvent.emission, Event.accesses,
          List.mem_singleton, Prod.mk.injEq] at h
        exact False.elim (gemmDone_ne_topkDone r' r h.2.1)),
      (fun c m h => by
        simp only [Occurrence.event?, Option.bind_some, gStoreTopk, SiteEvent.emission,
          Event.releaseOf?, Option.some.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, _⟩
        exact ⟨fun r' => ⟨fun hc => cntCell_ne_topkDone r' r (Counter.word.inj hc).symm,
                          fun hc => gemmDone_ne_topkDone r' r (Counter.word.inj hc).symm⟩,
               fun r' k' c' hc => gemmCell_ne_topkDone r' k' c' r (Counter.word.inj hc).symm⟩),
      (fun b h => by
        simp [Occurrence.event?, gStoreTopk, SiteEvent.emission, Event.bump?] at h)⟩
  · exact ⟨r, p, rfl, (fun _ _ h => by simp [Occurrence.event?, gPollTopk, SiteEvent.emission] at h),
      (fun _ _ _ h => by cases h),
      (fun r' _ _ h => by
        simp only [Occurrence.access, gPollTopk, SiteEvent.emission, Event.accesses,
          List.mem_singleton, Prod.mk.injEq] at h
        exact False.elim (gemmDone_ne_topkDone r' peer h.2.1)),
      (fun _ _ h => by simp [Occurrence.event?, gPollTopk, SiteEvent.emission, Event.releaseOf?] at h),
      (fun _ h => by simp [Occurrence.event?, gPollTopk, SiteEvent.emission, Event.bump?] at h)⟩

private theorem isProdOcc_no_bump {x : Occurrence} (hp : IsProdOcc x) :
    x.event?.bind (·.2.bump?) = none := by
  rcases hp with ⟨r, k, (rfl | rfl | rfl) | (rfl | rfl)⟩ <;>
    simp [Occurrence.event?, gProdCounter, gProdBarrier, SiteEvent.emission, Event.bump?]

private theorem isProdOcc_no_deliver {x : Occurrence} (hp : IsProdOcc x) :
    ∀ a t s, x ≠ .delivered a t s := by
  rcases hp with ⟨r, k, (rfl | rfl | rfl) | (rfl | rfl)⟩ <;> intro _ _ _ h <;> cases h

private theorem isProdOcc_extendsRelease {x : Occurrence} (hp : IsProdOcc x) {c : Counter}
    (hc1 : ∀ r' : Fin 2, c ≠ .word (cntCell r'.val) ∧ c ≠ .word (gemmDoneCell r'.val))
    (hc2 : ∀ r' k c' : Fin 2, c ≠ .word (gemmCell r'.val k.val c'.val)) :
    x.extendsRelease c := by
  cases c with
  | word q =>
    rcases hp with ⟨r, k, (rfl | rfl | rfl) | (rfl | rfl)⟩
    · intro ak m hacc hwr
      cases ak <;> cases m <;> simp only [Occurrence.access, AccessKind.writes, Set.mem_empty_iff_false,
        Set.mem_insert_iff, Set.mem_singleton_iff, reduceCtorEq] at hacc hwr
      rcases hacc with rfl | rfl
      · exact False.elim (hc2 r k 0 rfl)
      · exact False.elim (hc2 r k 1 rfl)
    · intro ak m hacc _; cases ak <;> cases m <;> simp [Occurrence.access] at hacc
    · intro ak m hacc hwr
      cases ak <;> cases m <;> simp only [Occurrence.access, AccessKind.writes, Set.mem_empty_iff_false,
        Set.mem_singleton_iff, reduceCtorEq] at hacc hwr
      subst hacc; exact False.elim ((hc1 r).1 rfl)
    · intro ak m hacc _
      simp only [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hacc
      rcases hacc with ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, .gpu, .acqRel, rfl⟩
    · intro ak m hacc _
      simp only [Occurrence.access, gProdBarrier, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hacc
      rcases hacc with ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, .sys, .release, rfl⟩
  | phase _ | rendezvous _ | delivered _ =>
    intro e he b hb _
    have hnone := isProdOcc_no_bump hp
    rw [he] at hnone; simp at hnone; rw [hb] at hnone; cases hnone

private theorem isProdOcc_onlyAddsTo {x : Occurrence} (hp : IsProdOcc x) {c : Counter}
    (hc1 : ∀ r' : Fin 2, c ≠ .word (cntCell r'.val) ∧ c ≠ .word (gemmDoneCell r'.val))
    (hc2 : ∀ r' k c' : Fin 2, c ≠ .word (gemmCell r'.val k.val c'.val)) :
    x.onlyAddsTo c := by
  rcases hp with ⟨r, k, (rfl | rfl | rfl) | (rfl | rfl)⟩
  · intro q hq hmem
    rcases hmem with rfl | rfl
    · exact hc2 r k 0 hq
    · exact hc2 r k 1 hq
  · intro _ _ hm; exact hm
  · intro q hq hmem; cases hmem; exact (hc1 r).1 hq
  · intro hq; exact False.elim ((hc1 r).1 hq)
  · intro hq; exact False.elim ((hc1 r).2 hq)

private theorem isProdOcc_program {x : Occurrence} (hp : IsProdOcc x) :
    ∃ r k : Fin 2, x.program? = some (prod r k) := by
  rcases hp with ⟨r, k, (rfl | rfl | rfl) | (rfl | rfl)⟩ <;> exact ⟨r, k, rfl⟩

/-- History embedding from consumer history `hC` into unified history `hU`:
`idx` is a strictly increasing list of indices in `hU` matching `hC` entry-for-entry,
while every non-embedded entry in `hU` is a producer occurrence. -/
private structure HistEmbed (hC hU : History) (idx : List Nat) : Prop where
  len : idx.length = hC.length
  lt : ∀ i (hi : i < idx.length), idx[i] < hU.length
  mono : ∀ i j (hi : i < idx.length) (hj : j < idx.length), i < j → idx[i] < idx[j]
  agree : ∀ i (hi : i < hC.length), hU[idx[i]'(by rw [len]; exact hi)]? = hC[i]?
  cons : ∀ (i : Nat) (x : Occurrence), hC[i]? = some x → IsConsOcc x
  compl : ∀ (j : Nat) (x : Occurrence), hU[j]? = some x → (∃ i, ∃ hi : i < idx.length, idx[i] = j) ∨ IsProdOcc x

private theorem histEmbed_nil : HistEmbed [] [] [] where
  len := rfl
  lt i hi := by simp at hi
  mono i j hi := by simp at hi
  agree i hi := by simp at hi
  cons i x hx := by simp at hx
  compl j x hx := by simp at hx

private theorem histEmbed_append_prod {hC hU : History} {idx : List Nat} {x : Occurrence}
    (he : HistEmbed hC hU idx) (hp : IsProdOcc x) :
    HistEmbed hC (hU ++ [x]) idx where
  len := he.len
  lt i hi := Nat.lt_trans (he.lt i hi) (by simp)
  mono := he.mono
  agree i hi := by
    have hlt := he.lt i (by rw [he.len]; exact hi)
    rw [List.getElem?_append_left hlt]; exact he.agree i hi
  cons := he.cons
  compl j y hy := by
    by_cases hlt : j < hU.length
    · rw [List.getElem?_append_left hlt] at hy
      exact he.compl j y hy
    · have hjeq : j = hU.length := by
        have hlen : j < (hU ++ [x]).length := by
          by_contra hge
          rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hy; cases hy
        simp only [List.length_append, List.length_singleton] at hlen; omega
      subst hjeq
      rw [List.getElem?_append_right (Nat.le_refl _)] at hy
      simp at hy; subst hy; exact .inr hp

private theorem histEmbed_append_cons {hC hU : History} {idx : List Nat} {x : Occurrence}
    (he : HistEmbed hC hU idx) (hc : IsConsOcc x) :
    HistEmbed (hC ++ [x]) (hU ++ [x]) (idx ++ [hU.length]) where
  len := by simp [he.len]
  lt i hi := by
    simp only [List.length_append, List.length_singleton] at hi ⊢
    by_cases h1 : i < idx.length
    · rw [List.getElem_append_left h1]; exact Nat.lt_trans (he.lt i h1) (Nat.lt_succ_self _)
    · have h2 : i = idx.length := by omega
      subst h2; rw [List.getElem_append_right (Nat.le_refl _)]; simp
  mono i j hi hj hij := by
    simp only [List.length_append, List.length_singleton] at hi hj
    by_cases h2 : j < idx.length
    · have h1 : i < idx.length := Nat.lt_trans hij h2
      rw [List.getElem_append_left h1, List.getElem_append_left h2]
      exact he.mono i j h1 h2 hij
    · have hj' : j = idx.length := by omega
      subst hj'
      have h1 : i < idx.length := hij
      rw [List.getElem_append_left h1, List.getElem_append_right (Nat.le_refl _)]
      simp only [Nat.sub_self, List.getElem_singleton]
      exact he.lt i h1
  agree i hi := by
    simp only [List.length_append, List.length_singleton] at hi
    by_cases h1 : i < hC.length
    · have h1' : i < idx.length := by rw [he.len]; exact h1
      rw [List.getElem_append_left h1', List.getElem?_append_left (he.lt i h1'),
          List.getElem?_append_left h1]
      exact he.agree i h1
    · have hi' : i = hC.length := by omega
      subst hi'
      have hlen' : hC.length = idx.length := he.len.symm
      rw [List.getElem_append_right (by omega)]
      simp [hlen', List.getElem?_append_right]
  cons i y hy := by
    by_cases h1 : i < hC.length
    · rw [List.getElem?_append_left h1] at hy; exact he.cons i y hy
    · have hlt : i < (hC ++ [x]).length := by
        by_contra hge; rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hy; cases hy
      simp only [List.length_append, List.length_singleton] at hlt
      have hi' : i = hC.length := by omega
      subst hi'; rw [List.getElem?_append_right (Nat.le_refl _)] at hy
      simp at hy; subst hy; exact hc
  compl j y hy := by
    by_cases h1 : j < hU.length
    · rw [List.getElem?_append_left h1] at hy
      rcases he.compl j y hy with ⟨i, hi, hidx⟩ | hp
      · left; refine ⟨i, by simp; omega, ?_⟩
        rw [List.getElem_append_left hi]; exact hidx
      · exact .inr hp
    · have hlt : j < (hU ++ [x]).length := by
        by_contra hge; rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hy; cases hy
      simp only [List.length_append, List.length_singleton] at hlt
      have hj' : j = hU.length := by omega
      subst hj'
      left; refine ⟨idx.length, by simp, ?_⟩
      rw [List.getElem_append_right (Nat.le_refl _)]; simp

private theorem histEmbed_idx_lt_iff {hC hU : History} {idx : List Nat}
    (he : HistEmbed hC hU idx) {i j : Nat} (hi : i < idx.length) (hj : j < idx.length) :
    idx[i] < idx[j] ↔ i < j := by
  constructor
  · intro hlt
    by_contra hge
    have hle : j ≤ i := Nat.le_of_not_lt hge
    rcases Nat.eq_or_lt_of_le hle with rfl | hgt
    · exact Nat.lt_irrefl _ hlt
    · exact Nat.lt_asymm hlt (he.mono j i hj hi hgt)
  · exact he.mono i j hi hj

private theorem histEmbed_idx_inj {hC hU : History} {idx : List Nat}
    (he : HistEmbed hC hU idx) {i j : Nat} (hi : i < idx.length) (hj : j < idx.length)
    (heq : idx[i] = idx[j]) : i = j := by
  rcases Nat.lt_trichotomy i j with h | rfl | h
  · exact False.elim (Nat.ne_of_lt (he.mono i j hi hj h) heq)
  · rfl
  · exact False.elim (Nat.ne_of_gt (he.mono j i hj hi h) heq)

/-- Count of bump events in `h.take n` equals the count over indices `< n` matching the predicate. -/
private theorem countP_take_filterMap_eq (h : History) (n : Nat) (P : Agent × Event → Bool) :
    ((h.take n).filterMap Occurrence.event?).countP P =
      ((List.range (min n h.length)).filter fun k =>
        match h[k]?.bind Occurrence.event? with
        | some ae => P ae
        | none => Bool.false).length := by
  induction n generalizing h with
  | zero => simp
  | succ m ih =>
    cases h with
    | nil => simp
    | cons x xs =>
      have hmin : min (m + 1) (xs.length + 1) = min m xs.length + 1 := by omega
      simp only [List.take_succ_cons, List.length_cons, hmin, List.range_succ_eq_map,
        List.filter_cons, List.filter_map, List.length_map]
      have htail :
          (List.filter ((fun k => match (x :: xs)[k]?.bind Occurrence.event? with
              | some ae => P ae | none => Bool.false) ∘ Nat.succ)
            (List.range (min m xs.length))).length =
          (List.filter (fun k => match xs[k]?.bind Occurrence.event? with
              | some ae => P ae | none => Bool.false)
            (List.range (min m xs.length))).length := rfl
      cases hx : x.event? with
      | none =>
        simp only [List.filterMap_cons_none hx, List.getElem?_cons_zero, Option.bind_some, hx,
          Bool.false_eq_true, ↓reduceIte, List.length_map, htail]
        exact ih xs
      | some ae =>
        simp only [List.filterMap_cons_some hx, List.countP_cons, List.getElem?_cons_zero,
          Option.bind_some, hx, ih xs]
        cases P ae <;> simp [List.length_map, htail]

private theorem histEmbed_arrivals_eq {hC hU : History} {idx : List Nat}
    (he : HistEmbed hC hU idx) (m : Nat) (hm : m < idx.length)
    (who : Agent) (c : Counter) (mode : Mode) (delta : Nat) (hd : delta ≤ 1) :
    let P := fun ae : Agent × Event => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, mode⟩)
    ((hU.take (idx[m] + delta)).filterMap Occurrence.event?).countP P =
    ((hC.take (m + delta)).filterMap Occurrence.event?).countP P := by
  intro P
  rw [countP_take_filterMap_eq, countP_take_filterMap_eq]
  have hmC : m < hC.length := by rw [← he.len]; exact hm
  have hltU : idx[m] < hU.length := he.lt m hm
  have hminU : min (idx[m] + delta) hU.length = idx[m] + delta := Nat.min_eq_left (by omega)
  have hminC : min (m + delta) hC.length = m + delta := Nat.min_eq_left (by omega)
  rw [hminU, hminC]
  have hcard :
      ((Finset.range (idx[m] + delta)).filter (fun k =>
        (match hU[k]?.bind Occurrence.event? with | some ae => P ae | none => Bool.false) = Bool.true)).card =
      ((Finset.range (m + delta)).filter (fun i =>
        (match hC[i]?.bind Occurrence.event? with | some ae => P ae | none => Bool.false) = Bool.true)).card := by
    symm
    refine Finset.card_bij (fun i hi => idx[i]'(by
        simp only [Finset.mem_filter, Finset.mem_range] at hi
        omega)) ?_ ?_ ?_
    · intro i hi
      simp only [Finset.mem_filter, Finset.mem_range] at hi ⊢
      have hiIdx : i < idx.length := by omega
      have hiC : i < hC.length := by rw [← he.len]; exact hiIdx
      refine ⟨?_, ?_⟩
      · rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ (by omega : i < m + 1)) with rfl | hlt
        · omega
        · exact Nat.lt_of_lt_of_le (he.mono i m hiIdx hm hlt) (Nat.le_add_right _ _)
      · rw [he.agree i hiC]; exact hi.2
    · intro i1 hi1 i2 hi2 heq
      simp only [Finset.mem_filter, Finset.mem_range] at hi1 hi2
      exact histEmbed_idx_inj he (by omega) (by omega) heq
    · intro k hk
      simp only [Finset.mem_filter, Finset.mem_range] at hk
      have hkU : k < hU.length := by omega
      cases hxk : hU[k]? with
      | none => rw [List.getElem?_eq_none_iff] at hxk; omega
      | some x =>
        rw [hxk] at hk
        rcases he.compl k x hxk with ⟨i, hiIdx, rfl⟩ | hp
        · have hiC : i < hC.length := by rw [← he.len]; exact hiIdx
          have hiLt : i < m + delta := by
            rcases Nat.eq_or_lt_of_le (Nat.le_of_not_lt (fun hgt : m < i =>
              have := he.mono m i hm hiIdx hgt; by omega)) with rfl | hlt
            · rcases Nat.eq_or_lt_of_le hd with rfl | h0
              · omega
              · have : delta = 0 := by omega
                subst this; exact False.elim (Nat.lt_irrefl _ hk.1)
            · omega
          refine ⟨i, ?_, rfl⟩
          simp only [Finset.mem_filter, Finset.mem_range]
          refine ⟨hiLt, ?_⟩
          rw [← he.agree i hiC, hxk]; exact hk.2
        · have hnb := isProdOcc_no_bump hp
          simp only [Option.bind_some] at hk
          cases hxev : x.event? with
          | none => simp [hxev] at hk
          | some ae =>
            rw [hxev] at hnb hk
            simp only [Option.bind_some] at hnb
            simp [P, hnb] at hk
  have hlistFin : ∀ (n : Nat) (Q : Nat → Bool),
      ((List.range n).filter Q).length = ((Finset.range n).filter (fun k => Q k = Bool.true)).card := by
    intro n Q
    induction n with
    | zero => simp
    | succ n ih =>
      rw [List.range_succ, List.filter_append, List.length_append, Finset.range_add_one,
          Finset.filter_insert, ih]
      cases hq : Q n <;> simp [hq]
  rw [hlistFin, hlistFin]
  exact hcard

/-- Lift any `DirectHB` edge in `repairedLocalLaunch w` along `HistEmbed` into
`unifiedLaunch persistent inp w` (without adding any `CountingEdge`s). -/
private theorem directHB_lift {persistent : Bool} {inp : Inputs} {w : CellWrites}
    {hC hU : History} {idx : List Nat} (he : HistEmbed hC hU idx)
    {p : Addr} {i j : Nat}
    (h : DirectHB (repairedLocalLaunch w) hC p i j) :
    ∃ (hi : i < idx.length) (hj : j < idx.length),
      DirectHB (unifiedLaunch persistent inp w) hU p idx[i] idx[j] := by
  rcases h with ⟨x, y, hx, hy, hij, hkind⟩
  have hiC : i < hC.length := by by_contra hge; rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hx; cases hx
  have hjC : j < hC.length := by by_contra hge; rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hy; cases hy
  have hi : i < idx.length := by rw [he.len]; exact hiC
  have hj : j < idx.length := by rw [he.len]; exact hjC
  have hxU : hU[idx[i]]? = some x := (he.agree i hiC).trans hx
  have hyU : hU[idx[j]]? = some y := (he.agree j hjC).trans hy
  have hltU : idx[i] < idx[j] := he.mono i j hi hj hij
  refine ⟨hi, hj, x, y, hxU, hyU, hltU, ?_⟩
  rcases hkind with hpo | hround | hdel | hsync | hcnt | hbar | hquiet
  · exact .inl hpo
  · right; left
    rcases hround with ⟨c, a, b, m, m', members, k, hbarC, hrost, hnodup, ham, hbm, hinit, hk0, _, hbi, hwj, hall, ⟨ha1, ha2⟩, hpairs⟩
    refine ⟨c, a, b, m, m', members, k, hbarC, hrost, hnodup, ham, hbm, hinit, hk0, hltU,
      by simp [hxU]; simpa [hx] using hbi,
      by simp [hyU]; simpa [hy] using hwj, ?_, ?_, hpairs⟩
    · intro z hz ae hae bump hbump hbc
      rw [List.mem_iff_getElem] at hz
      obtain ⟨t, ht, rfl⟩ := hz
      have htLen : t < hU.length := Nat.lt_of_lt_of_le (by simp at ht; exact ht.1) (Nat.le_of_lt (he.lt j hj))
      have htLtJ : t < idx[j] := by simp at ht; exact ht.1
      have hget : hU[t]? = some (hU.take idx[j])[t] := by
        rw [List.getElem_take, List.getElem?_eq_getElem htLen]
      rcases he.compl t _ hget with ⟨u, huIdx, rfl⟩ | hp
      · have huLt : u < j := (histEmbed_idx_lt_iff he huIdx hj).mp htLtJ
        have huC : u < hC.length := by rw [← he.len]; exact huIdx
        have hmemC : (hU.take idx[j])[idx[u]] ∈ hC.take j := by
          rw [List.mem_iff_getElem]
          refine ⟨u, by simp [huLt, huC], ?_⟩
          have h1 := (he.agree u huC).symm.trans hget
          rw [List.getElem?_eq_getElem huC] at h1
          simpa [List.getElem_take] using Option.some.inj h1
        exact hall _ hmemC ae hae bump hbump hbc
      · have hnb := isProdOcc_no_bump hp
        rw [hae] at hnb; simp only [Option.bind_some] at hnb; rw [hbump] at hnb; cases hnb
    · dsimp only
      constructor
      · rw [histEmbed_arrivals_eq he i hi a c m 1 (Nat.le_refl 1)]; exact ha1
      · intro who hwho
        have h0 := histEmbed_arrivals_eq he j hj who c m 0 (Nat.zero_le 1)
        simp only [Nat.add_zero] at h0
        rw [h0]; exact ha2 who hwho
  · rcases hdel with ⟨a, t, -, rfl⟩
    rcases he.cons j _ hy with ⟨_, _, _, _, hnoDel, _⟩
    exact False.elim (hnoDel a t i rfl)
  · right; right; right; left
    rcases hsync with ⟨a, b, c, m, hxa, hyb, hrel, ⟨_, hrf, hnb⟩, hedge⟩
    rcases he.cons i x hx with ⟨_, _, _, _, _, _, hrelCons, _⟩
    have hrelEq : x.event?.bind (·.2.releaseOf?) = some (c, m) := by simp [hxa, hrel]
    have ⟨hc1, hc2⟩ := hrelCons c m hrelEq
    refine ⟨a, b, c, m, hxa, hyb, hrel, ⟨hltU, ?_, hnb⟩, hedge⟩
    intro u z hu1 hu2 huz
    rcases he.compl u z huz with ⟨v, hvIdx, rfl⟩ | hp
    · have hv1 : i < v := (histEmbed_idx_lt_iff he hi hvIdx).mp hu1
      have hv2 : v < j := (histEmbed_idx_lt_iff he hvIdx hj).mp hu2
      have hvC : v < hC.length := by rw [← he.len]; exact hvIdx
      exact hrf v z hv1 hv2 ((he.agree v hvC).symm.trans huz)
    · exact isProdOcc_extendsRelease hp hc1 hc2
  · rcases hcnt with ⟨a, ev, b, c, amt, m, cmp, n, m', _, hxa, hbump, _, _, hnb, _, _⟩
    rcases he.cons i x hx with ⟨_, _, _, _, _, _, _, hbumpCons⟩
    have hbumpEq : x.event?.bind (·.2.bump?) = some ⟨c, .add, amt, m⟩ := by
      have hx' : x.event? = some (a, ev) := by simpa [hx] using hxa
      simp [hx', hbump]
    exact False.elim (hnb (hbumpCons _ hbumpEq))
  · rcases hbar with ⟨a, t, s, _, _, _, hdel, _⟩
    rw [hx] at hdel; cases hdel
    rcases he.cons i _ hx with ⟨_, _, _, _, hnoDel, _⟩
    exact False.elim (hnoDel a t s rfl)
  · rcases hquiet with ⟨a, t, s, _, _, _, _, _, hdel, _⟩
    rw [hx] at hdel; cases hdel
    rcases he.cons i _ hx with ⟨_, _, _, _, hnoDel, _⟩
    exact False.elim (hnoDel a t s rfl)

private theorem hb_lift {persistent : Bool} {inp : Inputs} {w : CellWrites}
    {hC hU : History} {idx : List Nat} (he : HistEmbed hC hU idx)
    {p : Addr} {i j : Nat}
    (h : HB (repairedLocalLaunch w) hC p i j) :
    ∃ (hi : i < idx.length) (hj : j < idx.length),
      HB (unifiedLaunch persistent inp w) hU p idx[i] idx[j] := by
  induction h with
  | single hd =>
    obtain ⟨hi, hj, hd'⟩ := directHB_lift (persistent := persistent) (inp := inp) he hd
    exact ⟨hi, hj, .single hd'⟩
  | tail _ hd ih =>
    obtain ⟨hi, hk, h1⟩ := ih
    obtain ⟨hk', hj, h2⟩ := directHB_lift (persistent := persistent) (inp := inp) he hd
    exact ⟨hi, hj, .tail h1 h2⟩

/-- Per-rank producer progress ghost state. -/
private structure RankProdGhost where
  stage : Fin 2 → Nat
  firstIdx : Option (Fin 2)
  lastIdx : Option (Fin 2)
  iSeg : Fin 2 → Nat
  iCnt : Fin 2 → Nat
  iBar : Nat
  iRst : Nat

/-- Full ghost state for the compositional projection invariant `UniInv`. -/
private structure UniGhost where
  rp : Fin 2 → RankProdGhost
  hasWaited : Fin 2 → Fin 2 → Bool
  iWait : Fin 2 → Fin 2 → Nat
  schedC : Schedule
  fC : Config RepPC
  idx : List Nat

private def initRankProdGhost : RankProdGhost where
  stage := fun _ => 0
  firstIdx := none
  lastIdx := none
  iSeg := fun _ => 0
  iCnt := fun _ => 0
  iBar := 0
  iRst := 0

private def initUniGhost (inp : Inputs) (w : CellWrites) (init : DistState) : UniGhost where
  rp := fun _ => initRankProdGhost
  hasWaited := fun _ _ => Bool.false
  iWait := fun _ _ => 0
  schedC := []
  fC := (repairedLocalLaunch w).initial (consInit inp init)
  idx := []

/-- Expected producer cursor for rank `r`, slot `k`, at producer stage `0..6`. -/
private def prodCursorAtStage (r k : Fin 2) : Nat → Option (Dist.Cursor UnifiedPC)
  | 0 => some (.ready (.inl .counter))
  | 1 => some (.waiting ((gProdCounter r).head.emission (prod r k)) []
           (fun vs => .inl (match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)))
  | 2 => some (.ready (.inl .afterFirst))
  | 3 => some (.ready (.inl .afterLast))
  | 4 => some (.waiting ((gProdBarrier r).head.emission (prod r k)) [] (fun _ => .inl .reset))
  | 5 => some (.ready (.inl .reset))
  | _ => none

/-- Producer publication barrier has fired on rank `r`. -/
private def rankBarFired (g : RankProdGhost) : Prop :=
  ∃ k1 : Fin 2, g.lastIdx = some k1 ∧ 5 ≤ g.stage k1

/-- Compositional projection invariant for `unifiedLaunch persistent inp w`. -/
private structure UniInv (persistent : Bool) (inp : Inputs) (w : CellWrites)
    (init : DistState) (fU : Config UnifiedPC) (g : UniGhost) : Prop where
  runC : Run (repairedLocalLaunch w) ((repairedLocalLaunch w).initial (consInit inp init)) g.schedC g.fC
  embed : HistEmbed g.fC.history fU.history g.idx
  pendingU : fU.pending = []
  pendingC : g.fC.pending = []
  dom : ∀ a, fU.pc a ≠ none → (∃ r k : Fin 2, a = prod r k) ∨ (∃ r p : Fin 2, a = cta r p)
  ctaPC : ∀ r p : Fin 2, fU.pc (cta r p) = (g.fC.pc (cta r p)).map liftCursorRight
  ctaWaitShape : ∀ r p : Fin 2, ∀ h t k, g.fC.pc (cta r p) = some (.waiting h t k) →
    t = [] ∧ IsConsWait r p h
  ctaLocal : ∀ r p : Fin 2, DistState.SameLocal (cta r p) fU.mem g.fC.mem
  cntEq : ∀ c : Counter, c.IsBarrier →
    Counter.value (repairedLocalLaunch w).initialCount fU.toMachine.trace c =
    Counter.value (repairedLocalLaunch w).initialCount g.fC.toMachine.trace c
  prodPC : ∀ r k : Fin 2, fU.pc (prod r k) = prodCursorAtStage r k ((g.rp r).stage k)
  prodStageLe : ∀ r k : Fin 2, (g.rp r).stage k ≤ 6
  prodLocal0 : ∀ r k : Fin 2, (g.rp r).stage k = 0 →
    BlockAgree ∅ (prodInitBlock k) (fU.mem.view (prod r k))
  prodLocal1 : ∀ r k : Fin 2, ((g.rp r).stage k = 1 ∨ (g.rp r).stage k = 2 ∨ (g.rp r).stage k = 3) →
    BlockAgree ∅ (prodAfterCut0Block k) (fU.mem.view (prod r k))
  prodLocal4 : ∀ r k : Fin 2, ((g.rp r).stage k = 4 ∨ (g.rp r).stage k = 5) →
    ProdResetGuard k (fU.mem.view (prod r k))
  prodOrder : ∀ r : Fin 2,
    ((g.rp r).firstIdx = none ∧ (g.rp r).lastIdx = none ∧
      (∀ k : Fin 2, (g.rp r).stage k ≤ 1) ∧ fU.mem.cell (cntCell r.val) = .of .nat 0) ∨
    (∃ k0 : Fin 2, (g.rp r).firstIdx = some k0 ∧ (g.rp r).lastIdx = none ∧
      ((g.rp r).stage k0 = 2 ∨ (g.rp r).stage k0 = 6) ∧
      (∀ k1 : Fin 2, k1 ≠ k0 → (g.rp r).stage k1 ≤ 1) ∧
      fU.mem.cell (cntCell r.val) = .of .nat 1) ∨
    (∃ k0 k1 : Fin 2, k0 ≠ k1 ∧ (g.rp r).firstIdx = some k0 ∧ (g.rp r).lastIdx = some k1 ∧
      ((g.rp r).stage k0 = 2 ∨ (g.rp r).stage k0 = 6) ∧
      (3 ≤ (g.rp r).stage k1 ∧ (g.rp r).stage k1 ≤ 6) ∧
      (g.rp r).iCnt k0 < (g.rp r).iCnt k1 ∧
      ((g.rp r).stage k1 < 6 → fU.mem.cell (cntCell r.val) = .of .nat 2) ∧
      ((g.rp r).stage k1 = 6 → fU.mem.cell (cntCell r.val) = .of .int 0))
  gemmWritten : ∀ r k : Fin 2, 1 ≤ (g.rp r).stage k →
    (∀ c : Fin 2, fU.mem.cell (gemmCell r.val k.val c.val) = .of .bf16 (some (inp r k c))) ∧
    (g.rp r).iSeg k < fU.history.length ∧
    fU.history[(g.rp r).iSeg k]? =
      some (.segment (prod r k) ∅ {gemmCell r.val k.val 0, gemmCell r.val k.val 1})
  cntRec : ∀ r k : Fin 2, 2 ≤ (g.rp r).stage k →
    (g.rp r).iSeg k < (g.rp r).iCnt k ∧ (g.rp r).iCnt k < fU.history.length ∧
    fU.history[(g.rp r).iCnt k]? = some (.issued (prod r k) ((gProdCounter r).head.emission (prod r k)))
  barRec : ∀ r k1 : Fin 2, (g.rp r).lastIdx = some k1 → 5 ≤ (g.rp r).stage k1 →
    (g.rp r).iCnt k1 < (g.rp r).iBar ∧ (g.rp r).iBar < fU.history.length ∧
    fU.history[(g.rp r).iBar]? = some (.issued (prod r k1) ((gProdBarrier r).head.emission (prod r k1)))
  rstRec : ∀ r k1 : Fin 2, (g.rp r).lastIdx = some k1 → (g.rp r).stage k1 = 6 →
    (g.rp r).iBar < (g.rp r).iRst ∧ (g.rp r).iRst < fU.history.length ∧
    fU.history[(g.rp r).iRst]? = some (.segment (prod r k1) ∅ {cntCell r.val})
  cntCellOnly : ∀ r : Fin 2, ∀ j x, fU.history[j]? = some x →
    (∃ ak m, x.access (cntCell r.val) ak m) →
    (∃ k : Fin 2, 2 ≤ (g.rp r).stage k ∧ j = (g.rp r).iCnt k) ∨
    (∃ k1 : Fin 2, (g.rp r).lastIdx = some k1 ∧ (g.rp r).stage k1 = 6 ∧ j = (g.rp r).iRst)
  gemmDoneCellVal : ∀ r : Fin 2,
    (rankBarFired (g.rp r) → fU.mem.cell (gemmDoneCell r.val) = .of .nat 1) ∧
    (¬ rankBarFired (g.rp r) → fU.mem.cell (gemmDoneCell r.val) = .of .nat 0)
  gemmDoneOnly : ∀ r : Fin 2, ∀ j x, fU.history[j]? = some x →
    (∃ ak m, x.access (gemmDoneCell r.val) ak m ∧ ak.writes = Bool.true) →
    ∃ k1 : Fin 2, (g.rp r).lastIdx = some k1 ∧ 5 ≤ (g.rp r).stage k1 ∧ j = (g.rp r).iBar
  gemmCellOnly : ∀ r k c : Fin 2, ∀ j x, fU.history[j]? = some x →
    (∃ ak m, x.access (gemmCell r.val k.val c.val) ak m) →
    (1 ≤ (g.rp r).stage k ∧ j = (g.rp r).iSeg k) ∨
    (∃ p : Fin 2, g.hasWaited r p = Bool.true ∧ g.iWait r p < j ∧
      x.program? = some (cta r p) ∧ ∀ ak m, x.access (gemmCell r.val k.val c.val) ak m → ak.writes = Bool.false)
  waitGate : ∀ r p : Fin 2,
    (g.hasWaited r p = Bool.false →
      g.fC.pc (cta r p) = some (.ready .start) ∨
      g.fC.pc (cta r p) = none ∨
      ∃ kcont, g.fC.pc (cta r p) = some (.waiting ((gWaitGemm r).head.emission (cta r p)) [] kcont)) ∧
    (g.hasWaited r p = Bool.true →
      rankBarFired (g.rp r) ∧ (g.rp r).iBar < g.iWait r p ∧ g.iWait r p < fU.history.length ∧
      fU.history[g.iWait r p]? = some (.issued (cta r p) ((gWaitGemm r).head.emission (cta r p))))
  consGemm : ∀ r k c : Fin 2, g.fC.mem.cell (gemmCell r.val k.val c.val) = .of .bf16 (some (inp r k c))
  consGemmDone : ∀ r : Fin 2, g.fC.mem.cell (gemmDoneCell r.val) = .of .nat 1
  cellAgreeOther : ∀ q,
    (∀ r : Fin 2, q ≠ cntCell r.val ∧ q ≠ gemmDoneCell r.val) →
    (∀ r k c : Fin 2, q ≠ gemmCell r.val k.val c.val) →
    fU.mem.cell q = g.fC.mem.cell q

private theorem rankBarFired_both_gemm {persistent : Bool} {inp : Inputs} {w : CellWrites}
    {init : DistState} {fU : Config UnifiedPC} {g : UniGhost}
    (hi : UniInv persistent inp w init fU g) {r : Fin 2} (hb : rankBarFired (g.rp r)) (k c : Fin 2) :
    1 ≤ (g.rp r).stage k ∧
    fU.mem.cell (gemmCell r.val k.val c.val) = .of .bf16 (some (inp r k c)) := by
  rcases hb with ⟨k1, hlast, hst1⟩
  rcases hi.prodOrder r with ⟨_, hnone, _⟩ | ⟨_, _, hnone, _⟩ | ⟨k0, k1', _, _, hlast', hst0, _, _⟩
  · rw [hlast] at hnone; cases hnone
  · rw [hlast] at hnone; cases hnone
  · have hk1 : k1' = k1 := Option.some.inj (hlast'.symm.trans hlast)
    subst hk1
    have hge : 1 ≤ (g.rp r).stage k := by
      by_cases hk : k = k1'
      · subst hk; omega
      · have hk0 : k = k0 := by fin_cases k <;> fin_cases k0 <;> fin_cases k1' <;> simp_all
        subst hk0; rcases hst0 with h | h <;> omega
    exact ⟨hge, (hi.gemmWritten r k hge).1 c⟩

private theorem no_inFlight_of_no_init {tr : Trace} (hno : ∀ ae ∈ tr, ∀ t, ae.2 ≠ .initiate t)
    (p : Addr) : ¬ InFlight tr p := by
  rintro ⟨t, hpos, _⟩
  have hzero : tr.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae; simp [hno ae hae t]
  simp [Transfer.pending, hzero] at hpos

private theorem no_inFlight_of_embed {hC hU : History} {idx : List Nat}
    (he : HistEmbed hC hU idx) (p : Addr) :
    ¬ InFlight (hU.filterMap Occurrence.event?) p := by
  refine no_inFlight_of_no_init (fun ae hmem t heq => ?_) p
  rw [List.mem_filterMap] at hmem
  obtain ⟨x, hxmem, hxev⟩ := hmem
  rw [List.mem_iff_getElem] at hxmem
  obtain ⟨j, hj, rfl⟩ := hxmem
  have hget : hU[j]? = some hU[j] := List.getElem?_eq_getElem hj
  have hxev' : hU[j].event? = some (ae.1, .initiate t) := by rw [hxev, ← heq]
  rcases he.compl j _ hget with ⟨i, hiIdx, hidx⟩ | hp
  · have hiC : i < hC.length := by rw [← he.len]; exact hiIdx
    have hgetC : hC[i]? = some hU[j] := by rw [← he.agree i hiC, hidx]; exact hget
    rcases he.cons i _ hgetC with ⟨_, _, _, hnoInit, _⟩
    exact hnoInit ae.1 t hxev'
  · rcases hp with ⟨r, k, (h | h | h) | (h | h)⟩ <;> rw [h] at hxev' <;>
      simp [Occurrence.event?, gProdCounter, gProdBarrier, SiteEvent.emission] at hxev'

private theorem no_inFlight_cons {hC hU : History} {idx : List Nat}
    (he : HistEmbed hC hU idx) (p : Addr) :
    ¬ InFlight (hC.filterMap Occurrence.event?) p := by
  refine no_inFlight_of_no_init (fun ae hmem t heq => ?_) p
  rw [List.mem_filterMap] at hmem
  obtain ⟨x, hxmem, hxev⟩ := hmem
  rw [List.mem_iff_getElem] at hxmem
  obtain ⟨i, hi, rfl⟩ := hxmem
  rcases he.cons i _ (List.getElem?_eq_getElem hi) with ⟨_, _, _, hnoInit, _⟩
  exact hnoInit ae.1 t (by rw [hxev, ← heq])

private theorem no_pendingFence_of_nil {s : Machine} (h : s.pending = []) (x : Emission) :
    ¬ PendingFence s x := by
  rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;> rw [h] at hold <;> cases hold

private theorem counter_value_append_no_bump (init : Counter → Nat) (tr : Trace) (ae : Agent × Event)
    (hnb : ae.2.bump? = none) (c : Counter) :
    Counter.value init (tr ++ [ae]) c = Counter.value init tr c := by
  simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil, hnb]

private theorem counter_value_append_same (init : Counter → Nat) (tr1 tr2 : Trace) (ae : Agent × Event)
    (c : Counter) (heq : Counter.value init tr1 c = Counter.value init tr2 c) :
    Counter.value init (tr1 ++ [ae]) c = Counter.value init (tr2 ++ [ae]) c := by
  simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil] at heq ⊢
  cases hb : ae.2.bump? with
  | none => exact heq
  | some b =>
    rw [heq]

private theorem run_append {P : Type} {l : Launch P} {x y z : Config P} {xs ys : Schedule}
    (r1 : Run l x xs y) (r2 : Run l y ys z) : Run l x (xs ++ ys) z := by
  induction r1 with
  | nil _ => exact r2
  | cons s _ ih => exact .cons s (ih r2)

private theorem fin2_eq_or_eq {k0 k1 k : Fin 2} (hne : k0 ≠ k1) : k = k0 ∨ k = k1 := by
  fin_cases k0 <;> fin_cases k1 <;> fin_cases k <;> first | exact .inl rfl | exact .inr rfl | exact False.elim (hne rfl)

private theorem occ_access_segment_empty_reads {p : Addr} {a : Agent} {W : Set Addr} {k : AccessKind} {m : Mode}
    (h : Occurrence.access p (.segment a ∅ W) k m) : k = .store ∧ m = .plain ∧ p ∈ W := by
  cases k <;> cases m <;> simp only [Occurrence.access, Set.mem_empty_iff_false] at h
  exact ⟨rfl, rfl, h⟩

private theorem repairedLocal_start_cta (w : CellWrites) (r p : Fin 2) :
    (repairedLocalLaunch w).start (cta r p) = some .start := by
  fin_cases r <;> fin_cases p <;> rfl

private theorem repairedLocal_start_idle (w : CellWrites) (a : Agent)
    (h : ¬ ∃ r p : Fin 2, a = cta r p) :
    (repairedLocalLaunch w).start a = none := by
  cases a with
  | rank _ | group _ _ | thread _ _ _ => rfl
  | cta c =>
    cases c with
    | mk rk pids =>
      cases rk with
      | zero =>
        match pids with
        | [0] => exact False.elim (h ⟨0, 0, rfl⟩)
        | [1] => exact False.elim (h ⟨0, 1, rfl⟩)
        | [] => rfl
        | [Nat.succ (Nat.succ _)] => rfl
        | 0 :: _ :: _ | 1 :: _ :: _ | (Nat.succ (Nat.succ _)) :: _ :: _ => rfl
      | succ rk' =>
        cases rk' with
        | zero =>
          match pids with
          | [0] => exact False.elim (h ⟨1, 0, rfl⟩)
          | [1] => exact False.elim (h ⟨1, 1, rfl⟩)
          | [] => rfl
          | [Nat.succ (Nat.succ _)] => rfl
          | 0 :: _ :: _ | 1 :: _ :: _ | (Nat.succ (Nat.succ _)) :: _ :: _ => rfl
        | succ _ => rfl

private theorem fin2_other_eq {k0 k1 k : Fin 2} (h1 : k1 ≠ k0) (h2 : k ≠ k0) : k = k1 := by
  fin_cases k0 <;> fin_cases k1 <;> fin_cases k <;> simp_all

private theorem uniInv_init (persistent : Bool) (inp : Inputs) (w : CellWrites) {init : DistState}
    (hv : UnifiedValidInit init) :
    UniInv persistent inp w init ((unifiedLaunch persistent inp w).initial init) (initUniGhost inp w init) := by
  rcases hv with ⟨hranks, hcta, hprod, hcnt, hgd, htd⟩
  refine
    { runC := .nil _
      embed := histEmbed_nil
      pendingU := rfl
      pendingC := rfl
      dom := fun a hne => by
        by_cases hp : ∃ r k : Fin 2, a = prod r k
        · exact .inl hp
        · by_cases hc : ∃ r p : Fin 2, a = cta r p
          · exact .inr hc
          · have hst := (unifiedLaunch_start_iff persistent inp w a).mp (by
              cases hs : (unifiedLaunch persistent inp w).start a with
              | none => exact False.elim (hne (by simp [Launch.initial, hs]))
              | some _ => rfl)
            rcases hst with h1 | h2
            · exact False.elim (hp h1)
            · exact False.elim (hc h2)
      ctaPC := fun r p => by
        simp only [initUniGhost, Launch.initial, unifiedLaunch_start_cta, repairedLocal_start_cta,
          Option.map_some, liftCursorRight]
      ctaWaitShape := fun r p h t k hpc => by
        simp only [initUniGhost, Launch.initial, repairedLocal_start_cta, Option.map_some] at hpc; cases hpc
      ctaLocal := fun r p => consInit_sameLocal inp init (cta r p)
      cntEq := fun _ _ => rfl
      prodPC := fun r k => by
        simp only [Launch.initial, unifiedLaunch_start_prod, initUniGhost, initRankProdGhost, prodCursorAtStage, Option.map_some]
      prodStageLe := fun _ _ => by simp [initUniGhost, initRankProdGhost]
      prodLocal0 := fun r k _ => by
        refine ⟨fun _ _ h => False.elim h, ?_, ?_, ?_, ?_⟩
        · change (prodInitBlock k).regs = (init.context (prod r k)).regs
          rw [hprod r k]; rfl
        · rfl
        · change (prodInitBlock k).undef = (init.context (prod r k)).undef
          rw [hprod r k]; rfl
        · change (prodInitBlock k).numPids = (init.context (prod r k)).numPids
          rw [hprod r k]; rfl
      prodLocal1 := fun _ _ h => by simp [initUniGhost, initRankProdGhost] at h
      prodLocal4 := fun _ _ h => by simp [initUniGhost, initRankProdGhost] at h
      prodOrder := fun r => .inl ⟨rfl, rfl, fun _ => Nat.zero_le 1, hcnt r⟩
      gemmWritten := fun _ _ h => by simp [initUniGhost, initRankProdGhost] at h
      cntRec := fun _ _ h => by simp [initUniGhost, initRankProdGhost] at h
      barRec := fun _ _ h _ => by simp [initUniGhost, initRankProdGhost] at h
      rstRec := fun _ _ h _ => by simp [initUniGhost, initRankProdGhost] at h
      cntCellOnly := fun _ _ _ h _ => by simp [Launch.initial] at h
      gemmDoneCellVal := fun r =>
        ⟨fun ⟨_, h, _⟩ => by simp [initUniGhost, initRankProdGhost] at h, fun _ => hgd r⟩
      gemmDoneOnly := fun _ _ _ h _ => by simp [Launch.initial] at h
      gemmCellOnly := fun _ _ _ _ _ h _ => by simp [Launch.initial] at h
      waitGate := fun r p =>
        ⟨fun _ => .inl (by simp [initUniGhost, Launch.initial, repairedLocal_start_cta]),
         fun h => by simp [initUniGhost] at h⟩
      consGemm := fun r k c => by
        fin_cases r <;> fin_cases k <;> fin_cases c <;>
          simp [initUniGhost, Launch.initial, consInit, consInitCell, gemmDoneCell, gemmCell]
      consGemmDone := fun r => by
        fin_cases r <;> simp [initUniGhost, Launch.initial, consInit, consInitCell]
      cellAgreeOther := fun q h1 h2 => (consInit_cell_other (fun r => (h1 r).2) h2).symm }

private theorem put_cell_eq {w : CellWrites} (σ : DistState) (p q : Addr) (v : MemCell) :
    (q = p → (w.put σ p v).cell q = v) ∧ (q ≠ p → (w.put σ p v).cell q = σ.cell q) :=
  ⟨fun h => by rw [h]; exact w.read_same σ p v, fun h => w.read_other σ p q v h⟩

private theorem put_sameLocal {w : CellWrites} (σ : DistState) (p : Addr) (v : MemCell) (a : Agent) :
    DistState.SameLocal a σ (w.put σ p v) :=
  w.local_frame σ p v a

private theorem sameLocal_symm {a : Agent} {σ₁ σ₂ : DistState}
    (h : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a σ₂ σ₁ := by
  unfold DistState.SameLocal at *
  have h' := congrArg (fun b => { b with mem := (σ₁.view a).mem }) h
  dsimp only at h'
  exact h'.symm

private theorem blockAgree_empty_of_sameLocal {a : Agent} {s : BlockState} {σ₁ σ₂ : DistState}
    (h : DistState.SameLocal a σ₁ σ₂) (hag : BlockAgree ∅ s (σ₁.view a)) :
    BlockAgree ∅ s (σ₂.view a) := by
  have hl : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := h
  have hr : (σ₁.view a).regs = (σ₂.view a).regs := by simpa using congrArg BlockState.regs hl
  have hp : (σ₁.view a).pids = (σ₂.view a).pids := by simpa using congrArg BlockState.pids hl
  have hu : (σ₁.view a).undef = (σ₂.view a).undef := by simpa using congrArg BlockState.undef hl
  have hn : (σ₁.view a).numPids = (σ₂.view a).numPids := by simpa using congrArg BlockState.numPids hl
  exact ⟨fun _ _ hp' => False.elim hp', hag.2.1.trans hr, hag.2.2.1.trans hp,
         hag.2.2.2.1.trans hu, hag.2.2.2.2.trans hn⟩

/-- Helper: `cellAgree` on all reads of a consumer segment `(cta r p, rpc)` from `UniInv`. -/
private theorem cons_agreesOn_reads {persistent : Bool} {inp : Inputs} {w : CellWrites}
    {init : DistState} {fU : Config UnifiedPC} {g : UniGhost}
    (hi : UniInv persistent inp w init fU g) {r p : Fin 2} {rpc : RepPC}
    (hpc : g.fC.pc (cta r p) = some (.ready rpc)) :
    DistState.AgreesOn ((((repairedLocalLaunch w).program (cta r p)).segment rpc).reads fU.mem) fU.mem g.fC.mem := by
  intro q hq
  have hsub := (repairedLocal_program_footprint_subset w r p rpc fU.mem).1 hq
  cases rpc with
  | localReduce =>
    have hw : g.hasWaited r p = Bool.true := by
      by_cases h : g.hasWaited r p = Bool.true
      · exact h
      · have hf : g.hasWaited r p = Bool.false := Bool.eq_false_iff.mpr h
        rcases (hi.waitGate r p).1 hf with h1 | h1 | ⟨_, h1⟩ <;> rw [hpc] at h1 <;> cases h1
    have hbar := ((hi.waitGate r p).2 hw).1
    simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hsub
    rcases hsub with rfl | rfl
    · exact ((rankBarFired_both_gemm hi hbar 0 p).2).trans (hi.consGemm r 0 p).symm
    · exact ((rankBarFired_both_gemm hi hbar 1 p).2).trans (hi.consGemm r 1 p).symm
  | allreduce =>
    simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hsub
    rcases hsub with rfl | rfl
    · exact hi.cellAgreeOther _
        (fun r' => ⟨fun h => cntCell_ne_reduceCell r' 0 p h.symm, fun h => gemmDone_ne_reduceCell r' 0 p h.symm⟩)
        (fun r' k c => fun h => gemmCell_ne_reduceCell r' k c 0 p h.symm)
    · exact hi.cellAgreeOther _
        (fun r' => ⟨fun h => cntCell_ne_reduceCell r' 1 p h.symm, fun h => gemmDone_ne_reduceCell r' 1 p h.symm⟩)
        (fun r' k c => fun h => gemmCell_ne_reduceCell r' k c 1 p h.symm)
  | start | preWait | afterPre | poll0 | poll1 | postArrive | postWait =>
    exact False.elim hsub

set_option maxHeartbeats 1200000 in
private theorem uniInv_step {persistent : Bool} {inp : Inputs} {w : CellWrites}
    {init : DistState} {fU fU' : Config UnifiedPC} {g : UniGhost} {ch : Choice}
    (hi : UniInv persistent inp w init fU g)
    (hstep : step (unifiedLaunch persistent inp w) fU ch fU') :
    ∃ g', UniInv persistent inp w init fU' g' ∧
      (∀ r p : Fin 2, ch = .agent (cta r p) →
        step (repairedLocalLaunch w) g.fC (.agent (cta r p)) g'.fC) := by
  cases hstep with
  | deliver outstanding =>
    have h := hi.pendingU.symm.trans outstanding
    have hlen := congrArg List.length h
    simp at hlen
  | segment atPC hcode hown hacc hrunSeg =>
    rename_i a pc seg s'
    subst hcode
    have hdom := hi.dom a (by simp [atPC])
    rcases hdom with ⟨r, k, rfl⟩ | ⟨r, p, rfl⟩
    · -- Producer segment step
      rw [hi.prodPC r k] at atPC
      rw [unifiedLaunch_program_prod] at hrunSeg
      cases pc with
      | inr _ => simp [liftLeft] at hrunSeg
      | inl ppc =>
        simp only [liftLeft] at hrunSeg
        cases ppc with
        | counter =>
          have hst0 : (g.rp r).stage k = 0 := by
            have hle := hi.prodStageLe r k
            match hs : (g.rp r).stage k with
            | 0 => rfl
            | 1 => rw [hs] at atPC; simp [prodCursorAtStage] at atPC
            | 2 => rw [hs] at atPC; simp [prodCursorAtStage] at atPC
            | 3 => rw [hs] at atPC; simp [prodCursorAtStage] at atPC
            | 4 => rw [hs] at atPC; simp [prodCursorAtStage] at atPC
            | 5 => rw [hs] at atPC; simp [prodCursorAtStage] at atPC
            | n + 6 => rw [hs] at atPC; simp [prodCursorAtStage] at atPC
          obtain ⟨s1, hs1, hr1, hw1, hgc0, hgc1, hframe, hag1, hsl1, hnr1⟩ :=
            prod_seg_counter_exec persistent inp r k fU.mem (hi.prodLocal0 r k hst0)
          have hsEq : s' = s1 := Option.some.inj (hrunSeg.symm.trans hs1)
          subst hsEq
          have hg0 : ProdPcGuard k .counter (fU.mem.view (prod r k)) :=
            prodGuard_initRegs _ (hi.prodLocal0 r k hst0).2.1.symm
          have hnxEq := prodProgram_next_of_guard persistent inp r k .counter fU.mem hg0
          let rp' : Fin 2 → RankProdGhost :=
            Function.update g.rp r
              { g.rp r with
                stage := Function.update (g.rp r).stage k 1
                iSeg := Function.update (g.rp r).iSeg k fU.history.length }
          let g' : UniGhost := { g with rp := rp' }
          have hocc : IsProdOcc (.segment (prod r k) ∅ {gemmCell r.val k.val 0, gemmCell r.val k.val 1}) :=
            ⟨r, k, .inl (.inl rfl)⟩
          have hlenInc : fU.history.length < (fU.history ++ [Occurrence.segment (prod r k) ∅ {gemmCell r.val k.val 0, gemmCell r.val k.val 1}]).length := by simp
          refine ⟨g',
            { runC := hi.runC
              embed := by simp only [unifiedLaunch_program_prod, liftLeft, hr1, hw1]; exact histEmbed_append_prod hi.embed hocc
              pendingU := hi.pendingU
              pendingC := hi.pendingC
              dom := fun a' hne => by
                dsimp only at hne
                by_cases ha : a' = prod r k
                · exact .inl ⟨r, k, ha⟩
                · rw [Function.update_of_ne ha] at hne; exact hi.dom a' hne
              ctaPC := fun r' p' => by
                dsimp only
                rw [Function.update_of_ne (prod_ne_cta r k r' p').symm]; exact hi.ctaPC r' p'
              ctaWaitShape := hi.ctaWaitShape
              ctaLocal := fun r' p' =>
                sameLocal_trans (sameLocal_symm (hsl1 (cta r' p') (prod_ne_cta r k r' p').symm)) (hi.ctaLocal r' p')
              cntEq := fun c hc => by
                simp only [Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
                  Occurrence.event?, List.filterMap_nil, List.append_nil]
                exact hi.cntEq c hc
              prodPC := fun r' k' => by
                dsimp only
                by_cases he : r' = r ∧ k' = k
                · rcases he with ⟨rfl, rfl⟩
                  simp only [Function.update_self, unifiedLaunch_program_prod, liftLeft, g', rp',
                    prodCursorAtStage, hnxEq, Next.cursor]
                · have hne : prod r' k' ≠ prod r k := fun h => he (prod_inj h)
                  rw [Function.update_of_ne hne, hi.prodPC r' k']
                  by_cases hr' : r' = r
                  · subst r'
                    have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩
                    simp [g', rp', hk']
                  · simp [g', rp', hr']
              prodStageLe := fun r' k' => by
                by_cases hr' : r' = r
                · subst r'
                  by_cases hk' : k' = k
                  · subst k'; simp [g', rp']
                  · simp [g', rp', hk']; exact hi.prodStageLe r k'
                · simp [g', rp', hr']; exact hi.prodStageLe r' k'
              prodLocal0 := fun r' k' hs' => by
                by_cases hr' : r' = r
                · subst r'
                  by_cases hk' : k' = k
                  · subst k'; simp [g', rp'] at hs'
                  · simp [g', rp', hk'] at hs'
                    exact blockAgree_empty_of_sameLocal (hsl1 _ (fun h => hk' (prod_inj h).2))
                      (hi.prodLocal0 r k' hs')
                · simp [g', rp', hr'] at hs'
                  exact blockAgree_empty_of_sameLocal (hsl1 _ (fun h => hr' (prod_inj h).1))
                    (hi.prodLocal0 r' k' hs')
              prodLocal1 := fun r' k' hs' => by
                by_cases hr' : r' = r
                · subst r'
                  by_cases hk' : k' = k
                  · subst k'; exact hag1
                  · simp [g', rp', hk'] at hs'
                    exact blockAgree_empty_of_sameLocal (hsl1 _ (fun h => hk' (prod_inj h).2))
                      (hi.prodLocal1 r k' hs')
                · simp [g', rp', hr'] at hs'
                  exact blockAgree_empty_of_sameLocal (hsl1 _ (fun h => hr' (prod_inj h).1))
                    (hi.prodLocal1 r' k' hs')
              prodLocal4 := fun r' k' hs' => by
                by_cases hr' : r' = r
                · subst r'
                  by_cases hk' : k' = k
                  · subst k'; simp [g', rp'] at hs'
                  · simp [g', rp', hk'] at hs'
                    exact (prodResetGuard_of_sameLocal (hsl1 _ (fun h => hk' (prod_inj h).2))).mp
                      (hi.prodLocal4 r k' hs')
                · simp [g', rp', hr'] at hs'
                  exact (prodResetGuard_of_sameLocal (hsl1 _ (fun h => hr' (prod_inj h).1))).mp
                    (hi.prodLocal4 r' k' hs')
              prodOrder := fun r' => by
                have hcntEq : s'.cell (cntCell r'.val) = fU.mem.cell (cntCell r'.val) :=
                  hframe _ (cntCell_ne_gemmCell r' r k 0) (cntCell_ne_gemmCell r' r k 1)
                rw [hcntEq]
                by_cases hr' : r' = r
                · subst r'
                  rcases hi.prodOrder r with ⟨hf, hl, hle, hval⟩ | ⟨k0, hf, hl, hst0, hle, hval⟩ | ⟨k0, k1, hne, hf, hl, hst0, hst1, hlt, hv1, hv2⟩
                  · left; refine ⟨by simp [g', rp', hf], by simp [g', rp', hl], fun k' => ?_, hval⟩
                    by_cases hk' : k' = k
                    · subst k'; simp [g', rp', hle]
                    · simp [g', rp', hk', hle]
                  · right; left
                    have hkNe : k ≠ k0 := by intro heq; subst heq; rcases hst0 with h | h <;> omega
                    refine ⟨k0, by simp [g', rp', hf], by simp [g', rp', hl],
                      by simp [g', rp', hkNe.symm]; exact hst0, fun k1 hk1 => ?_, hval⟩
                    by_cases hk' : k1 = k
                    · subst k1; simp [g', rp', hle k hk1]
                    · simp [g', rp', hk', hle k1 hk1]
                  · right; right
                    have hkNe0 : k ≠ k0 := by intro heq; subst heq; rcases hst0 with h | h <;> omega
                    have hkNe1 : k ≠ k1 := by intro heq; subst heq; omega
                    exact False.elim (hkNe1 (fin2_other_eq hne.symm hkNe0))
                · simp only [g', rp', Function.update_of_ne hr']; exact hi.prodOrder r'
              gemmWritten := fun r' k' hge => by
                by_cases he : r' = r ∧ k' = k
                · rcases he with ⟨rfl, rfl⟩
                  refine ⟨fun c => by fin_cases c <;> assumption, ?_, ?_⟩
                  · simp [g', rp']
                  · simp [g', rp', unifiedLaunch_program_prod, liftLeft, hr1, hw1]
                · have hne : ∀ c : Fin 2, gemmCell r'.val k'.val c.val ≠ gemmCell r.val k.val 0 ∧
                      gemmCell r'.val k'.val c.val ≠ gemmCell r.val k.val 1 := fun c =>
                    ⟨fun h => he (let ⟨h1, h2, _⟩ := gemmCell_inj (c2 := 0) h; ⟨h1, h2⟩),
                     fun h => he (let ⟨h1, h2, _⟩ := gemmCell_inj (c2 := 1) h; ⟨h1, h2⟩)⟩
                  have hge' : 1 ≤ (g.rp r').stage k' := by
                    by_cases hr' : r' = r
                    · subst r'
                      have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩
                      simpa [g', rp', hk'] using hge
                    · simpa [g', rp', hr'] using hge
                  have hiSegEq : (g'.rp r').iSeg k' = (g.rp r').iSeg k' := by
                    by_cases hr' : r' = r
                    · subst r'
                      have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩
                      simp [g', rp', hk']
                    · simp [g', rp', hr']
                  obtain ⟨hval, hlt, hget⟩ := hi.gemmWritten r' k' hge'
                  refine ⟨fun c => (hframe _ (hne c).1 (hne c).2).trans (hval c),
                    by rw [hiSegEq]; simp; omega,
                    by rw [hiSegEq, List.getElem?_append_left hlt]; exact hget⟩
              cntRec := fun r' k' hge => by
                have hne : ¬ (r' = r ∧ k' = k) := by
                  rintro ⟨rfl, rfl⟩; simp [g', rp'] at hge
                have hge' : 2 ≤ (g.rp r').stage k' := by
                  by_cases hr' : r' = r
                  · subst r'; have hk' : k' ≠ k := fun h => hne ⟨rfl, h⟩; simpa [g', rp', hk'] using hge
                  · simpa [g', rp', hr'] using hge
                have h1 : (g'.rp r').iSeg k' = (g.rp r').iSeg k' ∧ (g'.rp r').iCnt k' = (g.rp r').iCnt k' := by
                  by_cases hr' : r' = r
                  · subst r'; have hk' : k' ≠ k := fun h => hne ⟨rfl, h⟩; simp [g', rp', hk']
                  · simp [g', rp', hr']
                obtain ⟨h1', h2', h3'⟩ := hi.cntRec r' k' hge'
                exact ⟨by rw [h1.1, h1.2]; exact h1', by rw [h1.2]; simp; omega,
                       by rw [h1.2, List.getElem?_append_left h2']; exact h3'⟩
              barRec := fun r' k1 hl hge => by
                have hne : ¬ (r' = r ∧ k1 = k) := by
                  rintro ⟨rfl, rfl⟩; simp [g', rp'] at hge
                have hl' : (g.rp r').lastIdx = some k1 := if hr' : r' = r then by subst r'; simpa [g', rp'] using hl else by simpa [g', rp', hr'] using hl
                have hge' : 5 ≤ (g.rp r').stage k1 := by
                  by_cases hr' : r' = r
                  · subst r'; have hk' : k1 ≠ k := fun h => hne ⟨rfl, h⟩; simpa [g', rp', hk'] using hge
                  · simpa [g', rp', hr'] using hge
                have heq : (g'.rp r').iCnt k1 = (g.rp r').iCnt k1 ∧ (g'.rp r').iBar = (g.rp r').iBar := by
                  by_cases hr' : r' = r
                  · subst r'; simp [g', rp']
                  · simp [g', rp', hr']
                obtain ⟨h1', h2', h3'⟩ := hi.barRec r' k1 hl' hge'
                exact ⟨by rw [heq.1, heq.2]; exact h1', by rw [heq.2]; simp; omega,
                       by rw [heq.2, List.getElem?_append_left h2']; exact h3'⟩
              rstRec := fun r' k1 hl hge => by
                have hne : ¬ (r' = r ∧ k1 = k) := by
                  rintro ⟨rfl, rfl⟩; simp [g', rp'] at hge
                have hl' : (g.rp r').lastIdx = some k1 := if hr' : r' = r then by subst r'; simpa [g', rp'] using hl else by simpa [g', rp', hr'] using hl
                have hge' : (g.rp r').stage k1 = 6 := by
                  by_cases hr' : r' = r
                  · subst r'; have hk' : k1 ≠ k := fun h => hne ⟨rfl, h⟩; simpa [g', rp', hk'] using hge
                  · simpa [g', rp', hr'] using hge
                have heq : (g'.rp r').iBar = (g.rp r').iBar ∧ (g'.rp r').iRst = (g.rp r').iRst := by
                  by_cases hr' : r' = r
                  · subst r'; simp [g', rp']
                  · simp [g', rp', hr']
                obtain ⟨h1', h2', h3'⟩ := hi.rstRec r' k1 hl' hge'
                exact ⟨by rw [heq.1, heq.2]; exact h1', by rw [heq.2]; simp; omega,
                       by rw [heq.2, List.getElem?_append_left h2']; exact h3'⟩
              cntCellOnly := fun r' j x hj hacc => by
                by_cases hlt : j < fU.history.length
                · rw [List.getElem?_append_left hlt] at hj
                  rcases hi.cntCellOnly r' j x hj hacc with ⟨k', hge, rfl⟩ | ⟨k1, hl, hst, rfl⟩
                  · left; refine ⟨k', ?_, ?_⟩
                    · by_cases hr' : r' = r
                      · subst r'
                        have hk' : k' ≠ k := by intro heq; subst heq; omega
                        simp [g', rp', hk', hge]
                      · simp [g', rp', hr', hge]
                    · by_cases hr' : r' = r
                      · subst r'; simp [g', rp']
                      · simp [g', rp', hr']
                  · right; refine ⟨k1, if hr' : r' = r then by subst r'; simp [g', rp', hl] else by simp [g', rp', hr', hl], ?_,
                      if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']⟩
                    by_cases hr' : r' = r
                    · subst r'; have hk' : k1 ≠ k := by intro heq; subst heq; omega
                      simp [g', rp', hk', hst]
                    · simp [g', rp', hr', hst]
                · have hjeq : j = fU.history.length := by
                    have hlen : j < fU.history.length + 1 := by
                      by_contra hge
                      rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                    omega
                  subst hjeq
                  rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                  subst hj
                  rcases hacc with ⟨ak, m, hacc⟩
                  rw [unifiedLaunch_program_prod, liftLeft, hr1, hw1] at hacc
                  cases ak <;> cases m <;> simp only [Occurrence.access, Set.mem_empty_iff_false, Set.mem_insert_iff,
                    Set.mem_singleton_iff] at hacc
                  rcases hacc with h | h
                  · exact False.elim (cntCell_ne_gemmCell r' r k 0 h)
                  · exact False.elim (cntCell_ne_gemmCell r' r k 1 h)
              gemmDoneCellVal := fun r' => by
                have hgdEq : s'.cell (gemmDoneCell r'.val) = fU.mem.cell (gemmDoneCell r'.val) :=
                  hframe _ (gemmCell_ne_gemmDone r k 0 r').symm (gemmCell_ne_gemmDone r k 1 r').symm
                have hbarIff : rankBarFired (g'.rp r') ↔ rankBarFired (g.rp r') := by
                  by_cases hr' : r' = r
                  · subst r'
                    constructor <;> rintro ⟨k1, hl, hst⟩
                    · have hk1 : k1 ≠ k := by intro heq; subst heq; simp [g', rp'] at hst
                      exact ⟨k1, by simpa [g', rp'] using hl, by simpa [g', rp', hk1] using hst⟩
                    · have hk1 : k1 ≠ k := by intro heq; subst heq; omega
                      exact ⟨k1, by simpa [g', rp'] using hl, by simpa [g', rp', hk1] using hst⟩
                  · simp [rankBarFired, g', rp', hr']
                rw [hgdEq]
                exact ⟨fun h => (hi.gemmDoneCellVal r').1 (hbarIff.mp h),
                       fun h => (hi.gemmDoneCellVal r').2 (fun h' => h (hbarIff.mpr h'))⟩
              gemmDoneOnly := fun r' j x hj hacc => by
                by_cases hlt : j < fU.history.length
                · rw [List.getElem?_append_left hlt] at hj
                  obtain ⟨k1, hl, hst, rfl⟩ := hi.gemmDoneOnly r' j x hj hacc
                  refine ⟨k1, if hr' : r' = r then by subst r'; simp [g', rp', hl] else by simp [g', rp', hr', hl], ?_,
                    if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']⟩
                  by_cases hr' : r' = r
                  · subst r'; have hk1 : k1 ≠ k := by intro heq; subst heq; omega
                    simp [g', rp', hk1, hst]
                  · simp [g', rp', hr', hst]
                · have hjeq : j = fU.history.length := by
                    have hlen : j < fU.history.length + 1 := by
                      by_contra hge
                      rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                    omega
                  subst hjeq
                  rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                  subst hj
                  rcases hacc with ⟨ak, m, hacc, _⟩
                  rw [unifiedLaunch_program_prod, liftLeft, hr1, hw1] at hacc
                  cases ak <;> cases m <;> simp only [Occurrence.access, Set.mem_empty_iff_false, Set.mem_insert_iff,
                    Set.mem_singleton_iff] at hacc
                  rcases hacc with h | h
                  · exact False.elim (gemmCell_ne_gemmDone r k 0 r' h.symm)
                  · exact False.elim (gemmCell_ne_gemmDone r k 1 r' h.symm)
              gemmCellOnly := fun r' k' c' j x hj hacc => by
                by_cases hlt : j < fU.history.length
                · rw [List.getElem?_append_left hlt] at hj
                  rcases hi.gemmCellOnly r' k' c' j x hj hacc with ⟨hge, rfl⟩ | hcons
                  · left
                    have hne : ¬ (r' = r ∧ k' = k) := by rintro ⟨rfl, rfl⟩; omega
                    by_cases hr' : r' = r
                    · subst r'; have hk' : k' ≠ k := fun h => hne ⟨rfl, h⟩
                      simp [g', rp', hk', hge]
                    · simp [g', rp', hr', hge]
                  · exact .inr hcons
                · have hjeq : j = fU.history.length := by
                    have hlen : j < fU.history.length + 1 := by
                      by_contra hge
                      rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                    omega
                  subst hjeq
                  rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                  subst hj
                  rcases hacc with ⟨ak, m, hacc⟩
                  rw [unifiedLaunch_program_prod, liftLeft, hr1, hw1] at hacc
                  cases ak <;> cases m <;> simp only [Occurrence.access, Set.mem_empty_iff_false, Set.mem_insert_iff,
                    Set.mem_singleton_iff] at hacc
                  rcases hacc with h | h
                  · obtain ⟨rfl, rfl, _⟩ := gemmCell_inj (c2 := 0) h
                    left; simp [g', rp']
                  · obtain ⟨rfl, rfl, _⟩ := gemmCell_inj (c2 := 1) h
                    left; simp [g', rp']
              waitGate := fun r' p' => by
                refine ⟨(hi.waitGate r' p').1, fun hw => ?_⟩
                obtain ⟨hbar, hltB, hltL, hget⟩ := (hi.waitGate r' p').2 hw
                have hbar' : rankBarFired (g'.rp r') := by
                  rcases hbar with ⟨k1, hl, hst⟩
                  by_cases hr' : r' = r
                  · subst r'; have hk1 : k1 ≠ k := by intro heq; subst heq; omega
                    exact ⟨k1, by simpa [g', rp'] using hl, by simpa [g', rp', hk1] using hst⟩
                  · exact ⟨k1, by simpa [g', rp', hr'] using hl, by simpa [g', rp', hr'] using hst⟩
                have hiBarEq : (g'.rp r').iBar = (g.rp r').iBar := by
                  by_cases hr' : r' = r
                  · subst r'; simp [g', rp']
                  · simp [g', rp', hr']
                exact ⟨hbar', by rw [hiBarEq]; exact hltB, by simp [g']; omega,
                       by rw [List.getElem?_append_left hltL]; exact hget⟩
              consGemm := hi.consGemm
              consGemmDone := hi.consGemmDone
              cellAgreeOther := fun q h1 h2 =>
                (hframe q (h2 r k 0) (h2 r k 1)).trans (hi.cellAgreeOther q h1 h2) },
            fun r' p' heq => False.elim (prod_ne_cta r k r' p' (Choice.agent.inj heq))⟩
        | afterFirst =>
          have hst2 : (g.rp r).stage k = 2 := by
            match hs : (g.rp r).stage k with
            | 2 => rfl
            | 0 | 1 | 3 | 4 | 5 | _ + 6 => rw [hs] at atPC; simp [prodCursorAtStage] at atPC
          have hag := hi.prodLocal1 r k (.inr (.inl hst2))
          have hg0 : ProdGuard (fU.mem.view (prod r k)) := by
            have h0 := prodGuard_initRegs (prodInitBlock k) rfl
            have hpres := stepStmts_pureAssignGuardPres prodCut0_guardPres (prodAfterCut0Block_step k)
            have hr : (prodAfterCut0Block k).regs = (fU.mem.view (prod r k)).regs := hag.2.1
            rcases h0 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
            exact ⟨⟨by rw [← hr, hpres .int [] "group_id" (.inl rfl)]; exact h1a,
                    fun dt' sh' hne => by rw [← hr, hpres dt' sh' "group_id" (.inl rfl)]; exact h1b dt' sh' hne⟩,
                   ⟨by rw [← hr, hpres .int [] "num_block_m" (.inr (.inl rfl))]; exact h2a,
                    fun dt' sh' hne => by rw [← hr, hpres dt' sh' "num_block_m" (.inr (.inl rfl))]; exact h2b dt' sh' hne⟩,
                   ⟨by rw [← hr, hpres .int [] "tiles_n_this_group" (.inr (.inr rfl))]; exact h3a,
                    fun dt' sh' hne => by rw [← hr, hpres dt' sh' "tiles_n_this_group" (.inr (.inr rfl))]; exact h3b dt' sh' hne⟩⟩
          obtain ⟨s1, hs1, hr1, hw1, hcells, hsl1, hnr1⟩ :=
            prod_seg_afterFirst_exec persistent inp r k fU.mem hg0
          have hsEq : s' = s1 := Option.some.inj (hrunSeg.symm.trans hs1)
          subst hsEq
          have hnxEq := prodProgram_next_of_guard persistent inp r k .afterFirst fU.mem hg0
          let rp' : Fin 2 → RankProdGhost :=
            Function.update g.rp r { g.rp r with stage := Function.update (g.rp r).stage k 6 }
          let g' : UniGhost := { g with rp := rp' }
          have hocc : IsProdOcc (.segment (prod r k) ∅ ∅) := ⟨r, k, .inl (.inr (.inl rfl))⟩
          have hkNotLast : (g.rp r).lastIdx ≠ some k := by
            intro hlast
            rcases hi.prodOrder r with ⟨_, hnone, _⟩ | ⟨_, _, hnone, _⟩ | ⟨k0, k1, hne, _, hl', _, hst1, _⟩
            · rw [hlast] at hnone; cases hnone
            · rw [hlast] at hnone; cases hnone
            · cases Option.some.inj (hl'.symm.trans hlast); omega
          refine ⟨g',
            { runC := hi.runC
              embed := by simp only [unifiedLaunch_program_prod, liftLeft, hr1, hw1]; exact histEmbed_append_prod hi.embed hocc
              pendingU := hi.pendingU
              pendingC := hi.pendingC
              dom := fun a' hne => by
                dsimp only at hne
                by_cases ha : a' = prod r k
                · exact .inl ⟨r, k, ha⟩
                · rw [Function.update_of_ne ha] at hne; exact hi.dom a' hne
              ctaPC := fun r' p' => by
                dsimp only
                rw [Function.update_of_ne (prod_ne_cta r k r' p').symm]; exact hi.ctaPC r' p'
              ctaWaitShape := hi.ctaWaitShape
              ctaLocal := fun r' p' =>
                sameLocal_trans (sameLocal_symm (hsl1 (cta r' p') (prod_ne_cta r k r' p').symm)) (hi.ctaLocal r' p')
              cntEq := fun c hc => by
                simp only [Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
                  Occurrence.event?, List.filterMap_nil, List.append_nil]
                exact hi.cntEq c hc
              prodPC := fun r' k' => by
                dsimp only
                by_cases he : r' = r ∧ k' = k
                · rcases he with ⟨rfl, rfl⟩
                  simp only [Function.update_self, unifiedLaunch_program_prod, liftLeft, g', rp',
                    prodCursorAtStage, hnxEq, Next.cursor]
                · have hne : prod r' k' ≠ prod r k := fun h => he (prod_inj h)
                  rw [Function.update_of_ne hne, hi.prodPC r' k']
                  by_cases hr' : r' = r
                  · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simp [g', rp', hk']
                  · simp [g', rp', hr']
              prodStageLe := fun r' k' => by
                by_cases hr' : r' = r
                · subst r'
                  by_cases hk' : k' = k
                  · subst k'; simp [g', rp', hi.prodStageLe r k]
                  · simp [g', rp', hk', hi.prodStageLe r k']
                · simp [g', rp', hr', hi.prodStageLe r' k']
              prodLocal0 := fun r' k' hs' => by
                by_cases hr' : r' = r
                · subst r'
                  by_cases hk' : k' = k
                  · subst k'; simp [g', rp'] at hs'
                  · simp [g', rp', hk'] at hs'
                    exact blockAgree_empty_of_sameLocal (hsl1 _ (fun h => hk' (prod_inj h).2))
                      (hi.prodLocal0 r k' hs')
                · simp [g', rp', hr'] at hs'
                  exact blockAgree_empty_of_sameLocal (hsl1 _ (fun h => hr' (prod_inj h).1))
                    (hi.prodLocal0 r' k' hs')
              prodLocal1 := fun r' k' hs' => by
                by_cases hr' : r' = r
                · subst r'
                  by_cases hk' : k' = k
                  · subst k'; simp [g', rp'] at hs'
                  · simp [g', rp', hk'] at hs'
                    exact blockAgree_empty_of_sameLocal (hsl1 _ (fun h => hk' (prod_inj h).2))
                      (hi.prodLocal1 r k' hs')
                · simp [g', rp', hr'] at hs'
                  exact blockAgree_empty_of_sameLocal (hsl1 _ (fun h => hr' (prod_inj h).1))
                    (hi.prodLocal1 r' k' hs')
              prodLocal4 := fun r' k' hs' => by
                by_cases hr' : r' = r
                · subst r'
                  by_cases hk' : k' = k
                  · subst k'; simp [g', rp'] at hs'
                  · simp [g', rp', hk'] at hs'
                    exact (prodResetGuard_of_sameLocal (hsl1 _ (fun h => hk' (prod_inj h).2))).mp
                      (hi.prodLocal4 r k' hs')
                · simp [g', rp', hr'] at hs'
                  exact (prodResetGuard_of_sameLocal (hsl1 _ (fun h => hr' (prod_inj h).1))).mp
                    (hi.prodLocal4 r' k' hs')
              prodOrder := fun r' => by
                rw [hcells]
                by_cases hr' : r' = r
                · subst r'
                  rcases hi.prodOrder r with ⟨_, _, hle, _⟩ | ⟨k0, hf, hl, hst0, hle, hval⟩ | ⟨k0, k1, hne, hf, hl, hst0, hst1, hlt, hv1, hv2⟩
                  · have := hle k; omega
                  · right; left
                    have hkEq : k = k0 := by by_contra hne; have := hle k hne; omega
                    subst hkEq
                    exact ⟨k, by simp [g', rp', hf], by simp [g', rp', hl],
                      .inr (by simp [g', rp']), fun k1 hk1 => by simp [g', rp', hk1, hle k1 hk1], hval⟩
                  · right; right
                    have hkNe1 : k ≠ k1 := fun h => hkNotLast (h ▸ hl)
                    have hkEq : k = k0 := by fin_cases k <;> fin_cases k0 <;> fin_cases k1 <;> simp_all
                    subst hkEq
                    exact ⟨k, k1, hne, by simp [g', rp', hf], by simp [g', rp', hl],
                      .inr (by simp [g', rp']), by simp [g', rp', hne.symm]; exact hst1,
                      by simp [g', rp']; exact hlt,
                      fun h => hv1 (by simpa [g', rp', hne.symm] using h),
                      fun h => hv2 (by simpa [g', rp', hne.symm] using h)⟩
                · simp only [g', rp', Function.update_of_ne hr']; exact hi.prodOrder r'
              gemmWritten := fun r' k' hge => by
                have hge' : 1 ≤ (g.rp r').stage k' := by
                  by_cases he : r' = r ∧ k' = k
                  · rcases he with ⟨rfl, rfl⟩; omega
                  · by_cases hr' : r' = r
                    · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simpa [g', rp', hk'] using hge
                    · simpa [g', rp', hr'] using hge
                obtain ⟨hval, hlt, hget⟩ := hi.gemmWritten r' k' hge'
                have hiSeg : (g'.rp r').iSeg k' = (g.rp r').iSeg k' := if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']
                exact ⟨fun c => (hcells _).trans (hval c), by rw [hiSeg]; simp; omega,
                       by rw [hiSeg, List.getElem?_append_left hlt]; exact hget⟩
              cntRec := fun r' k' hge => by
                have hge' : 2 ≤ (g.rp r').stage k' := by
                  by_cases he : r' = r ∧ k' = k
                  · rcases he with ⟨rfl, rfl⟩; omega
                  · by_cases hr' : r' = r
                    · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simpa [g', rp', hk'] using hge
                    · simpa [g', rp', hr'] using hge
                obtain ⟨h1', h2', h3'⟩ := hi.cntRec r' k' hge'
                have heq : (g'.rp r').iSeg k' = (g.rp r').iSeg k' ∧ (g'.rp r').iCnt k' = (g.rp r').iCnt k' := by
                  by_cases hr' : r' = r
                  · subst r'; simp [g', rp']
                  · simp [g', rp', hr']
                exact ⟨by rw [heq.1, heq.2]; exact h1', by rw [heq.2]; simp; omega,
                       by rw [heq.2, List.getElem?_append_left h2']; exact h3'⟩
              barRec := fun r' k1 hl hge => by
                have hl' : (g.rp r').lastIdx = some k1 := if hr' : r' = r then by subst r'; simpa [g', rp'] using hl else by simpa [g', rp', hr'] using hl
                have hne : ¬ (r' = r ∧ k1 = k) := by rintro ⟨rfl, rfl⟩; exact hkNotLast hl'
                have hge' : 5 ≤ (g.rp r').stage k1 := by
                  by_cases hr' : r' = r
                  · subst r'; have hk1 : k1 ≠ k := fun h => hne ⟨rfl, h⟩; simpa [g', rp', hk1] using hge
                  · simpa [g', rp', hr'] using hge
                obtain ⟨h1', h2', h3'⟩ := hi.barRec r' k1 hl' hge'
                have heq : (g'.rp r').iCnt k1 = (g.rp r').iCnt k1 ∧ (g'.rp r').iBar = (g.rp r').iBar := by
                  by_cases hr' : r' = r
                  · subst r'; simp [g', rp']
                  · simp [g', rp', hr']
                exact ⟨by rw [heq.1, heq.2]; exact h1', by rw [heq.2]; simp; omega,
                       by rw [heq.2, List.getElem?_append_left h2']; exact h3'⟩
              rstRec := fun r' k1 hl hge => by
                have hl' : (g.rp r').lastIdx = some k1 := if hr' : r' = r then by subst r'; simpa [g', rp'] using hl else by simpa [g', rp', hr'] using hl
                have hne : ¬ (r' = r ∧ k1 = k) := by rintro ⟨rfl, rfl⟩; exact hkNotLast hl'
                have hge' : (g.rp r').stage k1 = 6 := by
                  by_cases hr' : r' = r
                  · subst r'; have hk1 : k1 ≠ k := fun h => hne ⟨rfl, h⟩; simpa [g', rp', hk1] using hge
                  · simpa [g', rp', hr'] using hge
                obtain ⟨h1', h2', h3'⟩ := hi.rstRec r' k1 hl' hge'
                have heq : (g'.rp r').iBar = (g.rp r').iBar ∧ (g'.rp r').iRst = (g.rp r').iRst := by
                  by_cases hr' : r' = r
                  · subst r'; simp [g', rp']
                  · simp [g', rp', hr']
                exact ⟨by rw [heq.1, heq.2]; exact h1', by rw [heq.2]; simp; omega,
                       by rw [heq.2, List.getElem?_append_left h2']; exact h3'⟩
              cntCellOnly := fun r' j x hj hacc => by
                by_cases hlt : j < fU.history.length
                · rw [List.getElem?_append_left hlt] at hj
                  rcases hi.cntCellOnly r' j x hj hacc with ⟨k', hge, rfl⟩ | ⟨k1, hl, hst, rfl⟩
                  · left; refine ⟨k', ?_, if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']⟩
                    by_cases hr' : r' = r
                    · subst r'
                      by_cases hk' : k' = k
                      · subst k'; simp [g', rp', hge]
                      · simp [g', rp', hk', hge]
                    · simp [g', rp', hr', hge]
                  · right; refine ⟨k1, if hr' : r' = r then by subst r'; simp [g', rp', hl] else by simp [g', rp', hr', hl], ?_,
                      if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']⟩
                    by_cases hr' : r' = r
                    · subst r'; have hk1 : k1 ≠ k := fun h => hkNotLast (h ▸ hl)
                      simp [g', rp', hk1, hst]
                    · simp [g', rp', hr', hst]
                · have hjeq : j = fU.history.length := by
                    have hlen : j < fU.history.length + 1 := by
                      by_contra hge
                      rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                    omega
                  subst hjeq
                  rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                  subst hj
                  rcases hacc with ⟨ak, m, hacc⟩
                  rw [unifiedLaunch_program_prod, liftLeft, hr1, hw1] at hacc
                  cases ak <;> cases m <;> simp [Occurrence.access] at hacc
              gemmDoneCellVal := fun r' => by
                rw [hcells]
                have hbarIff : rankBarFired (g'.rp r') ↔ rankBarFired (g.rp r') := by
                  by_cases hr' : r' = r
                  · subst r'
                    constructor <;> rintro ⟨k1, hl, hst⟩
                    · have hl' : (g.rp r).lastIdx = some k1 := by simpa [g', rp'] using hl
                      have hk1 : k1 ≠ k := fun h => hkNotLast (h ▸ hl')
                      exact ⟨k1, hl', by simpa [g', rp', hk1] using hst⟩
                    · have hk1 : k1 ≠ k := fun h => hkNotLast (h ▸ hl)
                      exact ⟨k1, by simpa [g', rp'] using hl, by simpa [g', rp', hk1] using hst⟩
                  · simp [rankBarFired, g', rp', hr']
                exact ⟨fun h => (hi.gemmDoneCellVal r').1 (hbarIff.mp h),
                       fun h => (hi.gemmDoneCellVal r').2 (fun h' => h (hbarIff.mpr h'))⟩
              gemmDoneOnly := fun r' j x hj hacc => by
                by_cases hlt : j < fU.history.length
                · rw [List.getElem?_append_left hlt] at hj
                  obtain ⟨k1, hl, hst, rfl⟩ := hi.gemmDoneOnly r' j x hj hacc
                  refine ⟨k1, if hr' : r' = r then by subst r'; simp [g', rp', hl] else by simp [g', rp', hr', hl], ?_,
                    if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']⟩
                  by_cases hr' : r' = r
                  · subst r'; have hk1 : k1 ≠ k := fun h => hkNotLast (h ▸ hl)
                    simp [g', rp', hk1, hst]
                  · simp [g', rp', hr', hst]
                · have hjeq : j = fU.history.length := by
                    have hlen : j < fU.history.length + 1 := by
                      by_contra hge
                      rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                    omega
                  subst hjeq
                  rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                  subst hj
                  rcases hacc with ⟨ak, m, hacc, _⟩
                  rw [unifiedLaunch_program_prod, liftLeft, hr1, hw1] at hacc
                  cases ak <;> cases m <;> simp [Occurrence.access] at hacc
              gemmCellOnly := fun r' k' c' j x hj hacc => by
                by_cases hlt : j < fU.history.length
                · rw [List.getElem?_append_left hlt] at hj
                  rcases hi.gemmCellOnly r' k' c' j x hj hacc with ⟨hge, rfl⟩ | hcons
                  · left
                    by_cases hr' : r' = r
                    · subst r'
                      by_cases hk' : k' = k
                      · subst k'; simp [g', rp', hge]
                      · simp [g', rp', hk', hge]
                    · simp [g', rp', hr', hge]
                  · exact .inr hcons
                · have hjeq : j = fU.history.length := by
                    have hlen : j < fU.history.length + 1 := by
                      by_contra hge
                      rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                    omega
                  subst hjeq
                  rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                  subst hj
                  rcases hacc with ⟨ak, m, hacc⟩
                  rw [unifiedLaunch_program_prod, liftLeft, hr1, hw1] at hacc
                  cases ak <;> cases m <;> simp [Occurrence.access] at hacc
              waitGate := fun r' p' => by
                refine ⟨(hi.waitGate r' p').1, fun hw => ?_⟩
                obtain ⟨hbar, hltB, hltL, hget⟩ := (hi.waitGate r' p').2 hw
                have hbar' : rankBarFired (g'.rp r') := by
                  rcases hbar with ⟨k1, hl, hst⟩
                  by_cases hr' : r' = r
                  · subst r'; have hk1 : k1 ≠ k := fun h => hkNotLast (h ▸ hl)
                    exact ⟨k1, by simpa [g', rp'] using hl, by simpa [g', rp', hk1] using hst⟩
                  · exact ⟨k1, by simpa [g', rp', hr'] using hl, by simpa [g', rp', hr'] using hst⟩
                have hiBarEq : (g'.rp r').iBar = (g.rp r').iBar := if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']
                exact ⟨hbar', by rw [hiBarEq]; exact hltB, by simp [g']; omega,
                       by rw [List.getElem?_append_left hltL]; exact hget⟩
              consGemm := hi.consGemm
              consGemmDone := hi.consGemmDone
              cellAgreeOther := fun q h1 h2 => (hcells q).trans (hi.cellAgreeOther q h1 h2) },
            fun r' p' heq => False.elim (prod_ne_cta r k r' p' (Choice.agent.inj heq))⟩
        | afterLast =>
          have hst3 : (g.rp r).stage k = 3 := by
            match hs : (g.rp r).stage k with
            | 3 => rfl
            | 0 | 1 | 2 | 4 | 5 | _ + 6 => rw [hs] at atPC; simp [prodCursorAtStage] at atPC
          have hag := hi.prodLocal1 r k (.inr (.inr hst3))
          obtain ⟨s1, hs1, hr1, hw1, hcells, hrst1, hsl1, hnr1⟩ :=
            prod_seg_afterLast_exec persistent inp r k fU.mem hag
          have hsEq : s' = s1 := Option.some.inj (hrunSeg.symm.trans hs1)
          subst hsEq
          have hg0 : ProdPcGuard k .afterLast (fU.mem.view (prod r k)) := by
            have h0 := prodGuard_initRegs (prodInitBlock k) rfl
            have hpres := stepStmts_pureAssignGuardPres prodCut0_guardPres (prodAfterCut0Block_step k)
            have hr : (prodAfterCut0Block k).regs = (fU.mem.view (prod r k)).regs := hag.2.1
            rcases h0 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
            exact ⟨⟨by rw [← hr, hpres .int [] "group_id" (.inl rfl)]; exact h1a,
                    fun dt' sh' hne => by rw [← hr, hpres dt' sh' "group_id" (.inl rfl)]; exact h1b dt' sh' hne⟩,
                   ⟨by rw [← hr, hpres .int [] "num_block_m" (.inr (.inl rfl))]; exact h2a,
                    fun dt' sh' hne => by rw [← hr, hpres dt' sh' "num_block_m" (.inr (.inl rfl))]; exact h2b dt' sh' hne⟩,
                   ⟨by rw [← hr, hpres .int [] "tiles_n_this_group" (.inr (.inr rfl))]; exact h3a,
                    fun dt' sh' hne => by rw [← hr, hpres dt' sh' "tiles_n_this_group" (.inr (.inr rfl))]; exact h3b dt' sh' hne⟩⟩
          have hnxEq := prodProgram_next_of_guard persistent inp r k .afterLast fU.mem hg0
          let rp' : Fin 2 → RankProdGhost :=
            Function.update g.rp r { g.rp r with stage := Function.update (g.rp r).stage k 4 }
          let g' : UniGhost := { g with rp := rp' }
          have hocc : IsProdOcc (.segment (prod r k) ∅ ∅) := ⟨r, k, .inl (.inr (.inl rfl))⟩
          have hkIsLast : (g.rp r).lastIdx = some k := by
            rcases hi.prodOrder r with ⟨_, _, hle, _⟩ | ⟨k0, _, _, hst0, hle, _⟩ | ⟨k0, k1, hne, _, hl', hst0, _, _⟩
            · have := hle k; omega
            · by_cases hk : k = k0
              · subst hk; rcases hst0 with h | h <;> omega
              · have := hle k hk; omega
            · by_cases hk : k = k1
              · subst hk; exact hl'
              · have hk0 : k = k0 := by fin_cases k <;> fin_cases k0 <;> fin_cases k1 <;> simp_all
                subst hk0; rcases hst0 with h | h <;> omega
          refine ⟨g',
            { runC := hi.runC
              embed := by simp only [unifiedLaunch_program_prod, liftLeft, hr1, hw1]; exact histEmbed_append_prod hi.embed hocc
              pendingU := hi.pendingU
              pendingC := hi.pendingC
              dom := fun a' hne => by
                dsimp only at hne
                by_cases ha : a' = prod r k
                · exact .inl ⟨r, k, ha⟩
                · rw [Function.update_of_ne ha] at hne; exact hi.dom a' hne
              ctaPC := fun r' p' => by
                dsimp only
                rw [Function.update_of_ne (prod_ne_cta r k r' p').symm]; exact hi.ctaPC r' p'
              ctaWaitShape := hi.ctaWaitShape
              ctaLocal := fun r' p' =>
                sameLocal_trans (sameLocal_symm (hsl1 (cta r' p') (prod_ne_cta r k r' p').symm)) (hi.ctaLocal r' p')
              cntEq := fun c hc => by
                simp only [Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
                  Occurrence.event?, List.filterMap_nil, List.append_nil]
                exact hi.cntEq c hc
              prodPC := fun r' k' => by
                dsimp only
                by_cases he : r' = r ∧ k' = k
                · rcases he with ⟨rfl, rfl⟩
                  simp only [Function.update_self, unifiedLaunch_program_prod, liftLeft, g', rp',
                    prodCursorAtStage, hnxEq, Next.cursor]
                · have hne : prod r' k' ≠ prod r k := fun h => he (prod_inj h)
                  rw [Function.update_of_ne hne, hi.prodPC r' k']
                  by_cases hr' : r' = r
                  · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simp [g', rp', hk']
                  · simp [g', rp', hr']
              prodStageLe := fun r' k' => by
                by_cases hr' : r' = r
                · subst r'
                  by_cases hk' : k' = k
                  · subst k'; simp [g', rp', hi.prodStageLe r k]
                  · simp [g', rp', hk', hi.prodStageLe r k']
                · simp [g', rp', hr', hi.prodStageLe r' k']
              prodLocal0 := fun r' k' hs' => by
                by_cases hr' : r' = r
                · subst r'
                  by_cases hk' : k' = k
                  · subst k'; simp [g', rp'] at hs'
                  · simp [g', rp', hk'] at hs'
                    exact blockAgree_empty_of_sameLocal (hsl1 _ (fun h => hk' (prod_inj h).2))
                      (hi.prodLocal0 r k' hs')
                · simp [g', rp', hr'] at hs'
                  exact blockAgree_empty_of_sameLocal (hsl1 _ (fun h => hr' (prod_inj h).1))
                    (hi.prodLocal0 r' k' hs')
              prodLocal1 := fun r' k' hs' => by
                by_cases hr' : r' = r
                · subst r'
                  by_cases hk' : k' = k
                  · subst k'; simp [g', rp'] at hs'
                  · simp [g', rp', hk'] at hs'
                    exact blockAgree_empty_of_sameLocal (hsl1 _ (fun h => hk' (prod_inj h).2))
                      (hi.prodLocal1 r k' hs')
                · simp [g', rp', hr'] at hs'
                  exact blockAgree_empty_of_sameLocal (hsl1 _ (fun h => hr' (prod_inj h).1))
                    (hi.prodLocal1 r' k' hs')
              prodLocal4 := fun r' k' hs' => by
                by_cases hr' : r' = r
                · subst r'
                  by_cases hk' : k' = k
                  · subst k'; exact hrst1
                  · simp [g', rp', hk'] at hs'
                    exact (prodResetGuard_of_sameLocal (hsl1 _ (fun h => hk' (prod_inj h).2))).mp
                      (hi.prodLocal4 r k' hs')
                · simp [g', rp', hr'] at hs'
                  exact (prodResetGuard_of_sameLocal (hsl1 _ (fun h => hr' (prod_inj h).1))).mp
                    (hi.prodLocal4 r' k' hs')
              prodOrder := fun r' => by
                rw [hcells]
                by_cases hr' : r' = r
                · subst r'
                  rcases hi.prodOrder r with ⟨_, hnone, _⟩ | ⟨_, _, hnone, _⟩ | ⟨k0, k1, hne, hf, hl, hst0, _, hlt, hv1, _⟩
                  · rw [hkIsLast] at hnone; cases hnone
                  · rw [hkIsLast] at hnone; cases hnone
                  · cases Option.some.inj (hl.symm.trans hkIsLast)
                    right; right
                    exact ⟨k0, k, hne, by simp [g', rp', hf], by simp [g', rp', hl],
                      by simp [g', rp', hne]; exact hst0, by simp [g', rp'],
                      by simp [g', rp']; exact hlt,
                      fun _ => hv1 (by omega), fun h => by simp [g', rp'] at h⟩
                · simp only [g', rp', Function.update_of_ne hr']; exact hi.prodOrder r'
              gemmWritten := fun r' k' hge => by
                have hge' : 1 ≤ (g.rp r').stage k' := by
                  by_cases he : r' = r ∧ k' = k
                  · rcases he with ⟨rfl, rfl⟩; omega
                  · by_cases hr' : r' = r
                    · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simpa [g', rp', hk'] using hge
                    · simpa [g', rp', hr'] using hge
                obtain ⟨hval, hlt, hget⟩ := hi.gemmWritten r' k' hge'
                have hiSeg : (g'.rp r').iSeg k' = (g.rp r').iSeg k' := if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']
                exact ⟨fun c => (hcells _).trans (hval c), by rw [hiSeg]; simp; omega,
                       by rw [hiSeg, List.getElem?_append_left hlt]; exact hget⟩
              cntRec := fun r' k' hge => by
                have hge' : 2 ≤ (g.rp r').stage k' := by
                  by_cases he : r' = r ∧ k' = k
                  · rcases he with ⟨rfl, rfl⟩; omega
                  · by_cases hr' : r' = r
                    · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simpa [g', rp', hk'] using hge
                    · simpa [g', rp', hr'] using hge
                obtain ⟨h1', h2', h3'⟩ := hi.cntRec r' k' hge'
                have heq : (g'.rp r').iSeg k' = (g.rp r').iSeg k' ∧ (g'.rp r').iCnt k' = (g.rp r').iCnt k' := by
                  by_cases hr' : r' = r
                  · subst r'; simp [g', rp']
                  · simp [g', rp', hr']
                exact ⟨by rw [heq.1, heq.2]; exact h1', by rw [heq.2]; simp; omega,
                       by rw [heq.2, List.getElem?_append_left h2']; exact h3'⟩
              barRec := fun r' k1 hl hge => by
                have hl' : (g.rp r').lastIdx = some k1 := if hr' : r' = r then by subst r'; simpa [g', rp'] using hl else by simpa [g', rp', hr'] using hl
                have hne : ¬ (r' = r ∧ k1 = k) := by rintro ⟨rfl, rfl⟩; simp [g', rp'] at hge
                have hge' : 5 ≤ (g.rp r').stage k1 := by
                  by_cases hr' : r' = r
                  · subst r'; have hk1 : k1 ≠ k := fun h => hne ⟨rfl, h⟩; simpa [g', rp', hk1] using hge
                  · simpa [g', rp', hr'] using hge
                obtain ⟨h1', h2', h3'⟩ := hi.barRec r' k1 hl' hge'
                have heq : (g'.rp r').iCnt k1 = (g.rp r').iCnt k1 ∧ (g'.rp r').iBar = (g.rp r').iBar := by
                  by_cases hr' : r' = r
                  · subst r'; simp [g', rp']
                  · simp [g', rp', hr']
                exact ⟨by rw [heq.1, heq.2]; exact h1', by rw [heq.2]; simp; omega,
                       by rw [heq.2, List.getElem?_append_left h2']; exact h3'⟩
              rstRec := fun r' k1 hl hge => by
                have hl' : (g.rp r').lastIdx = some k1 := if hr' : r' = r then by subst r'; simpa [g', rp'] using hl else by simpa [g', rp', hr'] using hl
                have hne : ¬ (r' = r ∧ k1 = k) := by rintro ⟨rfl, rfl⟩; simp [g', rp'] at hge
                have hge' : (g.rp r').stage k1 = 6 := by
                  by_cases hr' : r' = r
                  · subst r'; have hk1 : k1 ≠ k := fun h => hne ⟨rfl, h⟩; simpa [g', rp', hk1] using hge
                  · simpa [g', rp', hr'] using hge
                obtain ⟨h1', h2', h3'⟩ := hi.rstRec r' k1 hl' hge'
                have heq : (g'.rp r').iBar = (g.rp r').iBar ∧ (g'.rp r').iRst = (g.rp r').iRst := by
                  by_cases hr' : r' = r
                  · subst r'; simp [g', rp']
                  · simp [g', rp', hr']
                exact ⟨by rw [heq.1, heq.2]; exact h1', by rw [heq.2]; simp; omega,
                       by rw [heq.2, List.getElem?_append_left h2']; exact h3'⟩
              cntCellOnly := fun r' j x hj hacc => by
                by_cases hlt : j < fU.history.length
                · rw [List.getElem?_append_left hlt] at hj
                  rcases hi.cntCellOnly r' j x hj hacc with ⟨k', hge, rfl⟩ | ⟨k1, hl, hst, rfl⟩
                  · left; refine ⟨k', ?_, if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']⟩
                    by_cases hr' : r' = r
                    · subst r'
                      by_cases hk' : k' = k
                      · subst k'; simp [g', rp', hge]
                      · simp [g', rp', hk', hge]
                    · simp [g', rp', hr', hge]
                  · right; refine ⟨k1, if hr' : r' = r then by subst r'; simp [g', rp', hl] else by simp [g', rp', hr', hl], ?_,
                      if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']⟩
                    by_cases hr' : r' = r
                    · subst r'; have hk1 : k1 ≠ k := by intro heq; subst heq; omega
                      simp [g', rp', hk1, hst]
                    · simp [g', rp', hr', hst]
                · have hjeq : j = fU.history.length := by
                    have hlen : j < fU.history.length + 1 := by
                      by_contra hge
                      rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                    omega
                  subst hjeq
                  rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                  subst hj
                  rcases hacc with ⟨ak, m, hacc⟩
                  rw [unifiedLaunch_program_prod, liftLeft, hr1, hw1] at hacc
                  cases ak <;> cases m <;> simp [Occurrence.access] at hacc
              gemmDoneCellVal := fun r' => by
                rw [hcells]
                have hbarIff : rankBarFired (g'.rp r') ↔ rankBarFired (g.rp r') := by
                  by_cases hr' : r' = r
                  · subst r'
                    constructor <;> rintro ⟨k1, hl, hst⟩
                    · have hl' : (g.rp r).lastIdx = some k1 := by simpa [g', rp'] using hl
                      cases Option.some.inj (hl'.symm.trans hkIsLast); simp [g', rp'] at hst
                    · cases Option.some.inj (hl.symm.trans hkIsLast); omega
                  · simp [rankBarFired, g', rp', hr']
                exact ⟨fun h => (hi.gemmDoneCellVal r').1 (hbarIff.mp h),
                       fun h => (hi.gemmDoneCellVal r').2 (fun h' => h (hbarIff.mpr h'))⟩
              gemmDoneOnly := fun r' j x hj hacc => by
                by_cases hlt : j < fU.history.length
                · rw [List.getElem?_append_left hlt] at hj
                  obtain ⟨k1, hl, hst, rfl⟩ := hi.gemmDoneOnly r' j x hj hacc
                  refine ⟨k1, if hr' : r' = r then by subst r'; simp [g', rp', hl] else by simp [g', rp', hr', hl], ?_,
                    if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']⟩
                  by_cases hr' : r' = r
                  · subst r'; cases Option.some.inj (hl.symm.trans hkIsLast); omega
                  · simp [g', rp', hr', hst]
                · have hjeq : j = fU.history.length := by
                    have hlen : j < fU.history.length + 1 := by
                      by_contra hge
                      rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                    omega
                  subst hjeq
                  rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                  subst hj
                  rcases hacc with ⟨ak, m, hacc, _⟩
                  rw [unifiedLaunch_program_prod, liftLeft, hr1, hw1] at hacc
                  cases ak <;> cases m <;> simp [Occurrence.access] at hacc
              gemmCellOnly := fun r' k' c' j x hj hacc => by
                by_cases hlt : j < fU.history.length
                · rw [List.getElem?_append_left hlt] at hj
                  rcases hi.gemmCellOnly r' k' c' j x hj hacc with ⟨hge, rfl⟩ | hcons
                  · left
                    by_cases hr' : r' = r
                    · subst r'
                      by_cases hk' : k' = k
                      · subst k'; simp [g', rp', hge]
                      · simp [g', rp', hk', hge]
                    · simp [g', rp', hr', hge]
                  · exact .inr hcons
                · have hjeq : j = fU.history.length := by
                    have hlen : j < fU.history.length + 1 := by
                      by_contra hge
                      rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                    omega
                  subst hjeq
                  rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                  subst hj
                  rcases hacc with ⟨ak, m, hacc⟩
                  rw [unifiedLaunch_program_prod, liftLeft, hr1, hw1] at hacc
                  cases ak <;> cases m <;> simp [Occurrence.access] at hacc
              waitGate := fun r' p' => by
                refine ⟨(hi.waitGate r' p').1, fun hw => ?_⟩
                obtain ⟨hbar, hltB, hltL, hget⟩ := (hi.waitGate r' p').2 hw
                have hbar' : rankBarFired (g'.rp r') := by
                  rcases hbar with ⟨k1, hl, hst⟩
                  by_cases hr' : r' = r
                  · subst r'; cases Option.some.inj (hl.symm.trans hkIsLast); omega
                  · exact ⟨k1, by simpa [g', rp', hr'] using hl, by simpa [g', rp', hr'] using hst⟩
                have hiBarEq : (g'.rp r').iBar = (g.rp r').iBar := if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']
                exact ⟨hbar', by rw [hiBarEq]; exact hltB, by simp [g']; omega,
                       by rw [List.getElem?_append_left hltL]; exact hget⟩
              consGemm := hi.consGemm
              consGemmDone := hi.consGemmDone
              cellAgreeOther := fun q h1 h2 => (hcells q).trans (hi.cellAgreeOther q h1 h2) },
            fun r' p' heq => False.elim (prod_ne_cta r k r' p' (Choice.agent.inj heq))⟩
        | reset =>
          have hst5 : (g.rp r).stage k = 5 := by
            match hs : (g.rp r).stage k with
            | 5 => rfl
            | 0 | 1 | 2 | 3 | 4 | _ + 6 => rw [hs] at atPC; simp [prodCursorAtStage] at atPC
          have hrg := hi.prodLocal4 r k (.inr hst5)
          obtain ⟨s1, hs1, hr1, hw1, hcnt0, hframe, hsl1, hnr1⟩ :=
            prod_seg_reset_exec persistent inp r k fU.mem hrg
          have hsEq : s' = s1 := Option.some.inj (hrunSeg.symm.trans hs1)
          subst hsEq
          have hnxEq := prodProgram_next_of_guard persistent inp r k .reset fU.mem hrg
          let rp' : Fin 2 → RankProdGhost :=
            Function.update g.rp r
              { g.rp r with
                stage := Function.update (g.rp r).stage k 6
                iRst := fU.history.length }
          let g' : UniGhost := { g with rp := rp' }
          have hocc : IsProdOcc (.segment (prod r k) ∅ {cntCell r.val}) := ⟨r, k, .inl (.inr (.inr rfl))⟩
          have hkIsLast : (g.rp r).lastIdx = some k := by
            rcases hi.prodOrder r with ⟨_, _, hle, _⟩ | ⟨k0, _, _, hst0, hle, _⟩ | ⟨k0, k1, hne, _, hl', hst0, _, _⟩
            · have := hle k; omega
            · by_cases hk : k = k0
              · subst hk; rcases hst0 with h | h <;> omega
              · have := hle k hk; omega
            · by_cases hk : k = k1
              · subst hk; exact hl'
              · have hk0 : k = k0 := by fin_cases k <;> fin_cases k0 <;> fin_cases k1 <;> simp_all
                subst hk0; rcases hst0 with h | h <;> omega
          have hbarLt : (g.rp r).iBar < fU.history.length :=
            (hi.barRec r k hkIsLast (by omega)).2.1
          refine ⟨g',
            { runC := hi.runC
              embed := by simp only [unifiedLaunch_program_prod, liftLeft, hr1, hw1]; exact histEmbed_append_prod hi.embed hocc
              pendingU := hi.pendingU
              pendingC := hi.pendingC
              dom := fun a' hne => by
                dsimp only at hne
                by_cases ha : a' = prod r k
                · exact .inl ⟨r, k, ha⟩
                · rw [Function.update_of_ne ha] at hne; exact hi.dom a' hne
              ctaPC := fun r' p' => by
                dsimp only
                rw [Function.update_of_ne (prod_ne_cta r k r' p').symm]; exact hi.ctaPC r' p'
              ctaWaitShape := hi.ctaWaitShape
              ctaLocal := fun r' p' =>
                sameLocal_trans (sameLocal_symm (hsl1 (cta r' p') (prod_ne_cta r k r' p').symm)) (hi.ctaLocal r' p')
              cntEq := fun c hc => by
                simp only [Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
                  Occurrence.event?, List.filterMap_nil, List.append_nil]
                exact hi.cntEq c hc
              prodPC := fun r' k' => by
                dsimp only
                by_cases he : r' = r ∧ k' = k
                · rcases he with ⟨rfl, rfl⟩
                  simp only [Function.update_self, unifiedLaunch_program_prod, liftLeft, g', rp',
                    prodCursorAtStage, hnxEq, Next.cursor]
                · have hne : prod r' k' ≠ prod r k := fun h => he (prod_inj h)
                  rw [Function.update_of_ne hne, hi.prodPC r' k']
                  by_cases hr' : r' = r
                  · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simp [g', rp', hk']
                  · simp [g', rp', hr']
              prodStageLe := fun r' k' => by
                by_cases hr' : r' = r
                · subst r'
                  by_cases hk' : k' = k
                  · subst k'; simp [g', rp', hi.prodStageLe r k]
                  · simp [g', rp', hk', hi.prodStageLe r k']
                · simp [g', rp', hr', hi.prodStageLe r' k']
              prodLocal0 := fun r' k' hs' => by
                by_cases hr' : r' = r
                · subst r'
                  by_cases hk' : k' = k
                  · subst k'; simp [g', rp'] at hs'
                  · simp [g', rp', hk'] at hs'
                    exact blockAgree_empty_of_sameLocal (hsl1 _ (fun h => hk' (prod_inj h).2))
                      (hi.prodLocal0 r k' hs')
                · simp [g', rp', hr'] at hs'
                  exact blockAgree_empty_of_sameLocal (hsl1 _ (fun h => hr' (prod_inj h).1))
                    (hi.prodLocal0 r' k' hs')
              prodLocal1 := fun r' k' hs' => by
                by_cases hr' : r' = r
                · subst r'
                  by_cases hk' : k' = k
                  · subst k'; simp [g', rp'] at hs'
                  · simp [g', rp', hk'] at hs'
                    exact blockAgree_empty_of_sameLocal (hsl1 _ (fun h => hk' (prod_inj h).2))
                      (hi.prodLocal1 r k' hs')
                · simp [g', rp', hr'] at hs'
                  exact blockAgree_empty_of_sameLocal (hsl1 _ (fun h => hr' (prod_inj h).1))
                    (hi.prodLocal1 r' k' hs')
              prodLocal4 := fun r' k' hs' => by
                by_cases hr' : r' = r
                · subst r'
                  by_cases hk' : k' = k
                  · subst k'; simp [g', rp'] at hs'
                  · simp [g', rp', hk'] at hs'
                    exact (prodResetGuard_of_sameLocal (hsl1 _ (fun h => hk' (prod_inj h).2))).mp
                      (hi.prodLocal4 r k' hs')
                · simp [g', rp', hr'] at hs'
                  exact (prodResetGuard_of_sameLocal (hsl1 _ (fun h => hr' (prod_inj h).1))).mp
                    (hi.prodLocal4 r' k' hs')
              prodOrder := fun r' => by
                by_cases hr' : r' = r
                · subst r'
                  rcases hi.prodOrder r with ⟨_, hnone, _⟩ | ⟨_, _, hnone, _⟩ | ⟨k0, k1, hne, hf, hl, hst0, _, hlt, _, _⟩
                  · rw [hkIsLast] at hnone; cases hnone
                  · rw [hkIsLast] at hnone; cases hnone
                  · cases Option.some.inj (hl.symm.trans hkIsLast)
                    right; right
                    exact ⟨k0, k, hne, by simp [g', rp', hf], by simp [g', rp', hl],
                      by simp [g', rp', hne]; exact hst0, by simp [g', rp'],
                      by simp [g', rp']; exact hlt,
                      fun h => by simp [g', rp'] at h, fun _ => hcnt0⟩
                · rw [hframe _ (fun h => hr' (cntCell_inj h))]
                  simp only [g', rp', Function.update_of_ne hr']; exact hi.prodOrder r'
              gemmWritten := fun r' k' hge => by
                have hge' : 1 ≤ (g.rp r').stage k' := by
                  by_cases he : r' = r ∧ k' = k
                  · rcases he with ⟨rfl, rfl⟩; omega
                  · by_cases hr' : r' = r
                    · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simpa [g', rp', hk'] using hge
                    · simpa [g', rp', hr'] using hge
                obtain ⟨hval, hlt, hget⟩ := hi.gemmWritten r' k' hge'
                have hiSeg : (g'.rp r').iSeg k' = (g.rp r').iSeg k' := if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']
                exact ⟨fun c => (hframe _ (cntCell_ne_gemmCell r r' k' c).symm).trans (hval c),
                       by rw [hiSeg]; simp; omega,
                       by rw [hiSeg, List.getElem?_append_left hlt]; exact hget⟩
              cntRec := fun r' k' hge => by
                have hge' : 2 ≤ (g.rp r').stage k' := by
                  by_cases he : r' = r ∧ k' = k
                  · rcases he with ⟨rfl, rfl⟩; omega
                  · by_cases hr' : r' = r
                    · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simpa [g', rp', hk'] using hge
                    · simpa [g', rp', hr'] using hge
                obtain ⟨h1', h2', h3'⟩ := hi.cntRec r' k' hge'
                have heq : (g'.rp r').iSeg k' = (g.rp r').iSeg k' ∧ (g'.rp r').iCnt k' = (g.rp r').iCnt k' := by
                  by_cases hr' : r' = r
                  · subst r'; simp [g', rp']
                  · simp [g', rp', hr']
                exact ⟨by rw [heq.1, heq.2]; exact h1', by rw [heq.2]; simp; omega,
                       by rw [heq.2, List.getElem?_append_left h2']; exact h3'⟩
              barRec := fun r' k1 hl hge => by
                have hl' : (g.rp r').lastIdx = some k1 := if hr' : r' = r then by subst r'; simpa [g', rp'] using hl else by simpa [g', rp', hr'] using hl
                have hge' : 5 ≤ (g.rp r').stage k1 := by
                  by_cases he : r' = r ∧ k1 = k
                  · rcases he with ⟨rfl, rfl⟩; omega
                  · by_cases hr' : r' = r
                    · subst r'; have hk1 : k1 ≠ k := fun h => he ⟨rfl, h⟩; simpa [g', rp', hk1] using hge
                    · simpa [g', rp', hr'] using hge
                obtain ⟨h1', h2', h3'⟩ := hi.barRec r' k1 hl' hge'
                have heq : (g'.rp r').iCnt k1 = (g.rp r').iCnt k1 ∧ (g'.rp r').iBar = (g.rp r').iBar := by
                  by_cases hr' : r' = r
                  · subst r'; simp [g', rp']
                  · simp [g', rp', hr']
                exact ⟨by rw [heq.1, heq.2]; exact h1', by rw [heq.2]; simp; omega,
                       by rw [heq.2, List.getElem?_append_left h2']; exact h3'⟩
              rstRec := fun r' k1 hl hge => by
                by_cases hr' : r' = r
                · subst r'
                  have hl' : (g.rp r).lastIdx = some k1 := by simpa [g', rp'] using hl
                  cases Option.some.inj (hl'.symm.trans hkIsLast)
                  refine ⟨by simp [g', rp', hbarLt], by simp [g', rp'], by simp [g', rp', unifiedLaunch_program_prod, liftLeft, hr1, hw1]⟩
                · have hl' : (g.rp r').lastIdx = some k1 := by simpa [g', rp', hr'] using hl
                  have hge' : (g.rp r').stage k1 = 6 := by simpa [g', rp', hr'] using hge
                  obtain ⟨h1', h2', h3'⟩ := hi.rstRec r' k1 hl' hge'
                  exact ⟨by simp [g', rp', hr', h1'], by simp [g', rp', hr']; omega,
                         by simp [g', rp', hr', List.getElem?_append_left h2', h3']⟩
              cntCellOnly := fun r' j x hj hacc => by
                by_cases hlt : j < fU.history.length
                · rw [List.getElem?_append_left hlt] at hj
                  rcases hi.cntCellOnly r' j x hj hacc with ⟨k', hge, rfl⟩ | ⟨k1, hl, hst, rfl⟩
                  · left; refine ⟨k', ?_, if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']⟩
                    by_cases hr' : r' = r
                    · subst r'
                      by_cases hk' : k' = k
                      · subst k'; simp [g', rp', hge]
                      · simp [g', rp', hk', hge]
                    · simp [g', rp', hr', hge]
                  · right
                    have hrNe : r' ≠ r := by
                      intro heq; subst heq; cases Option.some.inj (hl.symm.trans hkIsLast); omega
                    exact ⟨k1, by simp [g', rp', hrNe, hl], by simp [g', rp', hrNe, hst], by simp [g', rp', hrNe]⟩
                · have hjeq : j = fU.history.length := by
                    have hlen : j < fU.history.length + 1 := by
                      by_contra hge
                      rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                    omega
                  subst hjeq
                  rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                  subst hj
                  rcases hacc with ⟨ak, m, hacc⟩
                  rw [unifiedLaunch_program_prod, liftLeft, hr1, hw1] at hacc
                  cases ak <;> cases m <;> simp only [Occurrence.access, Set.mem_empty_iff_false, Set.mem_singleton_iff] at hacc
                  have hrEq := cntCell_inj hacc
                  subst hrEq
                  right; exact ⟨k, by simp [g', rp', hkIsLast], by simp [g', rp'], by simp [g', rp']⟩
              gemmDoneCellVal := fun r' => by
                rw [hframe _ (cntCell_ne_gemmDone r r').symm]
                have hbarIff : rankBarFired (g'.rp r') ↔ rankBarFired (g.rp r') := by
                  by_cases hr' : r' = r
                  · subst r'
                    constructor <;> rintro ⟨k1, hl, hst⟩
                    · have hl' : (g.rp r).lastIdx = some k1 := by simpa [g', rp'] using hl
                      cases Option.some.inj (hl'.symm.trans hkIsLast)
                      exact ⟨k, hkIsLast, by omega⟩
                    · cases Option.some.inj (hl.symm.trans hkIsLast)
                      exact ⟨k, by simpa [g', rp'] using hkIsLast, by simp [g', rp']⟩
                  · simp [rankBarFired, g', rp', hr']
                exact ⟨fun h => (hi.gemmDoneCellVal r').1 (hbarIff.mp h),
                       fun h => (hi.gemmDoneCellVal r').2 (fun h' => h (hbarIff.mpr h'))⟩
              gemmDoneOnly := fun r' j x hj hacc => by
                by_cases hlt : j < fU.history.length
                · rw [List.getElem?_append_left hlt] at hj
                  obtain ⟨k1, hl, hst, rfl⟩ := hi.gemmDoneOnly r' j x hj hacc
                  refine ⟨k1, if hr' : r' = r then by subst r'; simp [g', rp', hl] else by simp [g', rp', hr', hl], ?_,
                    if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']⟩
                  by_cases hr' : r' = r
                  · subst r'; cases Option.some.inj (hl.symm.trans hkIsLast); simp [g', rp']
                  · simp [g', rp', hr', hst]
                · have hjeq : j = fU.history.length := by
                    have hlen : j < fU.history.length + 1 := by
                      by_contra hge
                      rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                    omega
                  subst hjeq
                  rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                  subst hj
                  rcases hacc with ⟨ak, m, hacc, _⟩
                  rw [unifiedLaunch_program_prod, liftLeft, hr1, hw1] at hacc
                  cases ak <;> cases m <;> simp only [Occurrence.access, Set.mem_empty_iff_false, Set.mem_singleton_iff] at hacc
                  exact False.elim (cntCell_ne_gemmDone r r' hacc.symm)
              gemmCellOnly := fun r' k' c' j x hj hacc => by
                by_cases hlt : j < fU.history.length
                · rw [List.getElem?_append_left hlt] at hj
                  rcases hi.gemmCellOnly r' k' c' j x hj hacc with ⟨hge, rfl⟩ | hcons
                  · left
                    by_cases hr' : r' = r
                    · subst r'
                      by_cases hk' : k' = k
                      · subst k'; simp [g', rp', hge]
                      · simp [g', rp', hk', hge]
                    · simp [g', rp', hr', hge]
                  · exact .inr hcons
                · have hjeq : j = fU.history.length := by
                    have hlen : j < fU.history.length + 1 := by
                      by_contra hge
                      rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                    omega
                  subst hjeq
                  rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                  simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                  subst hj
                  rcases hacc with ⟨ak, m, hacc⟩
                  rw [unifiedLaunch_program_prod, liftLeft, hr1, hw1] at hacc
                  cases ak <;> cases m <;> simp only [Occurrence.access, Set.mem_empty_iff_false, Set.mem_singleton_iff] at hacc
                  exact False.elim (cntCell_ne_gemmCell r r' k' c' hacc.symm)
              waitGate := fun r' p' => by
                refine ⟨(hi.waitGate r' p').1, fun hw => ?_⟩
                obtain ⟨hbar, hltB, hltL, hget⟩ := (hi.waitGate r' p').2 hw
                have hbar' : rankBarFired (g'.rp r') := by
                  rcases hbar with ⟨k1, hl, hst⟩
                  by_cases hr' : r' = r
                  · subst r'; cases Option.some.inj (hl.symm.trans hkIsLast)
                    exact ⟨k, by simpa [g', rp'] using hkIsLast, by simp [g', rp']⟩
                  · exact ⟨k1, by simpa [g', rp', hr'] using hl, by simpa [g', rp', hr'] using hst⟩
                have hiBarEq : (g'.rp r').iBar = (g.rp r').iBar := if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']
                exact ⟨hbar', by rw [hiBarEq]; exact hltB, by simp [g']; omega,
                       by rw [List.getElem?_append_left hltL]; exact hget⟩
              consGemm := hi.consGemm
              consGemmDone := hi.consGemmDone
              cellAgreeOther := fun q h1 h2 => (hframe q (h1 r).1).trans (hi.cellAgreeOther q h1 h2) },
            fun r' p' heq => False.elim (prod_ne_cta r k r' p' (Choice.agent.inj heq))⟩
    · -- Consumer segment step: project identically to `repairedLocalLaunch w`!
      rw [hi.ctaPC r p] at atPC
      rw [unifiedLaunch_program_cta] at hrunSeg
      cases pc with
      | inl _ => simp [liftRight] at hrunSeg
      | inr rpc =>
        simp only [liftRight] at hrunSeg
        have hpcC : g.fC.pc (cta r p) = some (.ready rpc) := by
          cases h : g.fC.pc (cta r p) with
          | none => simp [h] at atPC
          | some cur =>
            rw [h] at atPC
            cases cur with
            | ready rpc' => simp [liftCursorRight] at atPC; subst atPC; rfl
            | waiting _ _ _ => simp [liftCursorRight] at atPC
        have hownA : (((repairedLocalLaunch w).program (cta r p)).segment rpc).agent = cta r p := by
          simpa [unifiedLaunch_program_cta, liftRight] using hown
        have hagR := cons_agreesOn_reads hi hpcC
        have hfs := (repairedLocal_sound w).footprints (cta r p) rpc
        have hloc : DistState.SameLocal (((repairedLocalLaunch w).program (cta r p)).segment rpc).agent fU.mem g.fC.mem :=
          hownA.symm ▸ hi.ctaLocal r p
        obtain ⟨hrEq, hwEq, hdet⟩ := hfs.reads_determine fU.mem g.fC.mem hagR hloc
        obtain ⟨sC', hrunC', hagW, hlocW⟩ := hdet s' hrunSeg
        have hnxEq : ((repairedLocalLaunch w).program (cta r p)).next rpc fU.mem =
            ((repairedLocalLaunch w).program (cta r p)).next rpc g.fC.mem :=
          (repairedLocal_sound w).localNext (cta r p) rpc fU.mem g.fC.mem hagR hloc
        have hstepC : step (repairedLocalLaunch w) g.fC (.agent (cta r p))
            { g.fC with
              mem := sC'
              pc := Function.update g.fC.pc (cta r p)
                (((repairedLocalLaunch w).program (cta r p)).next rpc g.fC.mem).cursor
              history := g.fC.history ++ [Occurrence.segment (cta r p)
                ((((repairedLocalLaunch w).program (cta r p)).segment rpc).reads g.fC.mem)
                ((((repairedLocalLaunch w).program (cta r p)).segment rpc).writes g.fC.mem)] } :=
          step.segment hpcC rfl hownA
            (fun q hq => by
              have hqU : q ∈ (((repairedLocalLaunch w).program (cta r p)).segment rpc).reads fU.mem ∪
                  (((repairedLocalLaunch w).program (cta r p)).segment rpc).writes fU.mem := by
                rw [← hrEq, ← hwEq]; exact hq
              exact ⟨(hacc q (by simpa [unifiedLaunch_program_cta, liftRight] using hqU)).1, no_inFlight_cons hi.embed q⟩)
            hrunC'
        have hrunCNext : Run (repairedLocalLaunch w) ((repairedLocalLaunch w).initial (consInit inp init))
            (g.schedC ++ [.agent (cta r p)]) _ :=
          run_append hi.runC (.cons hstepC (.nil _))
        have hfootSub := repairedLocal_program_footprint_subset w r p rpc fU.mem
        have hnotW : ∀ q,
            ((∃ r' : Fin 2, q = cntCell r'.val ∨ q = gemmDoneCell r'.val) ∨
             (∃ r' k c : Fin 2, q = gemmCell r'.val k.val c.val)) →
            q ∉ (((repairedLocalLaunch w).program (cta r p)).segment rpc).writes fU.mem := by
          intro q hq hm
          have h1 := hfootSub.2 hm
          cases rpc <;> simp only [Set.mem_singleton_iff, Set.mem_empty_iff_false] at h1
          · rcases hq with ⟨r', rfl | rfl⟩ | ⟨r', k, c, rfl⟩
            · exact cntCell_ne_reduceCell r' r p h1
            · exact gemmDone_ne_reduceCell r' r p h1
            · exact gemmCell_ne_reduceCell r' k c r p h1
          · rcases hq with ⟨r', rfl | rfl⟩ | ⟨r', k, c, rfl⟩
            · exact cntCell_ne_outCell r' r p h1
            · exact gemmDone_ne_outCell r' r p h1
            · exact gemmCell_ne_outCell r' k c r p h1
        have hnotWC : ∀ q,
            ((∃ r' : Fin 2, q = cntCell r'.val ∨ q = gemmDoneCell r'.val) ∨
             (∃ r' k c : Fin 2, q = gemmCell r'.val k.val c.val)) →
            q ∉ (((repairedLocalLaunch w).program (cta r p)).segment rpc).writes g.fC.mem := by
          rw [hwEq]; exact hnotW
        have hconfU := hfs.confined fU.mem s' hrunSeg
        have hconfC := hfs.confined g.fC.mem sC' hrunC'
        have hcurLift : ∀ n : Next RepPC,
            (match n with | Next.finish => Next.finish | Next.emitGroup h t k => Next.emitGroup h t (fun vs => Sum.inr (k vs))).cursor =
            n.cursor.map liftCursorRight := by
          intro n; cases n <;> rfl
        let fC' := { g.fC with
              mem := sC'
              pc := Function.update g.fC.pc (cta r p)
                (((repairedLocalLaunch w).program (cta r p)).next rpc g.fC.mem).cursor
              history := g.fC.history ++ [Occurrence.segment (cta r p)
                ((((repairedLocalLaunch w).program (cta r p)).segment rpc).reads g.fC.mem)
                ((((repairedLocalLaunch w).program (cta r p)).segment rpc).writes g.fC.mem)] }
        let g' : UniGhost :=
          { g with
            schedC := g.schedC ++ [.agent (cta r p)]
            fC := fC'
            idx := g.idx ++ [fU.history.length] }
        refine ⟨g',
          { runC := hrunCNext
            embed := by
              simp only [unifiedLaunch_program_cta, liftRight, ← hrEq, ← hwEq]
              exact histEmbed_append_cons hi.embed isConsOcc_of_segment
            pendingU := hi.pendingU
            pendingC := hi.pendingC
            dom := fun a' hne => by
              dsimp only at hne
              by_cases ha : a' = cta r p
              · exact .inr ⟨r, p, ha⟩
              · rw [Function.update_of_ne ha] at hne; exact hi.dom a' hne
            ctaPC := fun r' p' => by
              dsimp only
              by_cases he : r' = r ∧ p' = p
              · rcases he with ⟨hr, hp⟩; subst r'; subst p'
                simp only [Function.update_self, unifiedLaunch_program_cta, liftRight, g', fC', hnxEq, hcurLift]
              · have hne : cta r' p' ≠ cta r p := fun h => he (cta_inj' h)
                simp only [Function.update_of_ne hne, g', fC']
                exact hi.ctaPC r' p'
            ctaWaitShape := fun r' p' h' t' k' hpc' => by
              by_cases he : r' = r ∧ p' = p
              · rcases he with ⟨hr, hp⟩; subst r'; subst p'
                simp only [g', fC', Function.update_self] at hpc'
                cases hnx : ((repairedLocalLaunch w).program (cta r p)).next rpc g.fC.mem with
                | finish => simp [hnx, Next.cursor] at hpc'
                | emitGroup h1 t1 k1 =>
                  simp only [hnx, Next.cursor, Option.some.injEq, Dist.Cursor.waiting.injEq] at hpc'
                  rcases hpc' with ⟨h1eq, t1eq, _⟩
                  subst h1eq; subst t1eq
                  obtain ⟨htNil, _, hspec⟩ := repairedLocal_program_next_spec w r p rpc g.fC.mem hnx
                  refine ⟨htNil, ?_⟩
                  cases rpc with
                  | start => exact .inl (.inl hspec.1)
                  | localReduce => exact .inl (.inr (.inl hspec.1))
                  | preWait => exact .inl (.inr (.inr ⟨2, hspec.1⟩))
                  | afterPre =>
                    by_cases hp0 : p = 0
                    · simp only [hp0, ↓reduceIte] at hspec; exact .inr (.inl (by simpa [hp0] using hspec.1))
                    · simp only [hp0, ↓reduceIte] at hspec; exact .inl (.inr (.inl hspec.1))
                  | poll0 => exact .inr (.inr ⟨0, hspec.2.1⟩)
                  | poll1 => exact .inr (.inr ⟨1, hspec.2.1⟩)
                  | postArrive => exact .inl (.inr (.inl hspec.2.1))
                  | postWait => exact .inl (.inr (.inr ⟨4, hspec.1⟩))
                  | allreduce => exact False.elim hspec
              · have hne : cta r' p' ≠ cta r p := fun h => he (cta_inj' h)
                simp only [g', fC', Function.update_of_ne hne] at hpc'
                exact hi.ctaWaitShape r' p' h' t' k' hpc'
            ctaLocal := fun r' p' => by
              by_cases he : r' = r ∧ p' = p
              · rcases he with ⟨hr, hp⟩; subst r'; subst p'
                exact hownA ▸ hlocW
              · have hne : cta r' p' ≠ cta r p := fun h => he (cta_inj' h)
                have hnw1 : ¬ (cta r' p').within (((repairedLocalLaunch w).program (cta r p)).segment rpc).agent := by
                  rw [hownA]; simp [cta, Agent.within, Agent.cta?]; intro h1 h2
                  exact he ⟨Fin.ext h1, Fin.ext h2⟩
                have hnw2 : ¬ (((repairedLocalLaunch w).program (cta r p)).segment rpc).agent.within (cta r' p') := by
                  rw [hownA]; simp [cta, Agent.within, Agent.cta?]; intro h1 h2
                  exact he ⟨Fin.ext h1.symm, Fin.ext h2.symm⟩
                exact sameLocal_trans (sameLocal_symm (hconfU.2 (cta r' p') hnw1 hnw2))
                  (sameLocal_trans (hi.ctaLocal r' p') (hconfC.2 (cta r' p') hnw1 hnw2))
            cntEq := fun c hc => by
              simp only [Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
                Occurrence.event?, List.filterMap_nil, List.append_nil, g', fC']
              exact hi.cntEq c hc
            prodPC := fun r' k' => by
              dsimp only; rw [Function.update_of_ne (prod_ne_cta r' k' r p)]; exact hi.prodPC r' k'
            prodStageLe := hi.prodStageLe
            prodLocal0 := fun r' k' hs' => by
              have hnw1 : ¬ (prod r' k').within (((repairedLocalLaunch w).program (cta r p)).segment rpc).agent := by
                rw [hownA]; simp [prod, cta, Agent.within, Agent.cta?]; omega
              have hnw2 : ¬ (((repairedLocalLaunch w).program (cta r p)).segment rpc).agent.within (prod r' k') := by
                rw [hownA]; simp [prod, cta, Agent.within, Agent.cta?]
              exact blockAgree_empty_of_sameLocal (hconfU.2 (prod r' k') hnw1 hnw2) (hi.prodLocal0 r' k' hs')
            prodLocal1 := fun r' k' hs' => by
              have hnw1 : ¬ (prod r' k').within (((repairedLocalLaunch w).program (cta r p)).segment rpc).agent := by
                rw [hownA]; simp [prod, cta, Agent.within, Agent.cta?]; omega
              have hnw2 : ¬ (((repairedLocalLaunch w).program (cta r p)).segment rpc).agent.within (prod r' k') := by
                rw [hownA]; simp [prod, cta, Agent.within, Agent.cta?]
              exact blockAgree_empty_of_sameLocal (hconfU.2 (prod r' k') hnw1 hnw2) (hi.prodLocal1 r' k' hs')
            prodLocal4 := fun r' k' hs' => by
              have hnw1 : ¬ (prod r' k').within (((repairedLocalLaunch w).program (cta r p)).segment rpc).agent := by
                rw [hownA]; simp [prod, cta, Agent.within, Agent.cta?]; omega
              have hnw2 : ¬ (((repairedLocalLaunch w).program (cta r p)).segment rpc).agent.within (prod r' k') := by
                rw [hownA]; simp [prod, cta, Agent.within, Agent.cta?]
              exact (prodResetGuard_of_sameLocal (hconfU.2 (prod r' k') hnw1 hnw2)).mp (hi.prodLocal4 r' k' hs')
            prodOrder := fun r' => by
              rw [hfs.frame fU.mem s' hrunSeg _ (hnotW _ (.inl ⟨r', .inl rfl⟩))]
              exact hi.prodOrder r'
            gemmWritten := fun r' k' hge => by
              obtain ⟨hval, hlt, hget⟩ := hi.gemmWritten r' k' hge
              exact ⟨fun c => (hfs.frame fU.mem s' hrunSeg _ (hnotW _ (.inr ⟨r', k', c, rfl⟩))).trans (hval c),
                     by simp [g']; omega, by rw [List.getElem?_append_left hlt]; exact hget⟩
            cntRec := fun r' k' hge => by
              obtain ⟨h1', h2', h3'⟩ := hi.cntRec r' k' hge
              exact ⟨h1', by simp [g']; omega, by rw [List.getElem?_append_left h2']; exact h3'⟩
            barRec := fun r' k1 hl hge => by
              obtain ⟨h1', h2', h3'⟩ := hi.barRec r' k1 hl hge
              exact ⟨h1', by simp [g']; omega, by rw [List.getElem?_append_left h2']; exact h3'⟩
            rstRec := fun r' k1 hl hge => by
              obtain ⟨h1', h2', h3'⟩ := hi.rstRec r' k1 hl hge
              exact ⟨h1', by simp [g']; omega, by rw [List.getElem?_append_left h2']; exact h3'⟩
            cntCellOnly := fun r' j x hj hacc => by
              by_cases hlt : j < fU.history.length
              · rw [List.getElem?_append_left hlt] at hj; exact hi.cntCellOnly r' j x hj hacc
              · have hjeq : j = fU.history.length := by
                  have hlen : j < fU.history.length + 1 := by
                    by_contra hge
                    rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                  omega
                subst hjeq
                rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                subst hj
                rcases hacc with ⟨ak, m, hacc⟩
                rw [unifiedLaunch_program_cta, liftRight] at hacc
                cases ak <;> cases m <;> simp only [Occurrence.access] at hacc
                · have h1 := hfootSub.1 hacc
                  cases rpc <;> simp only [Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false] at h1
                  · rcases h1 with h1 | h1
                    · exact False.elim (cntCell_ne_gemmCell r' r 0 p h1)
                    · exact False.elim (cntCell_ne_gemmCell r' r 1 p h1)
                  · rcases h1 with h1 | h1
                    · exact False.elim (cntCell_ne_reduceCell r' 0 p h1)
                    · exact False.elim (cntCell_ne_reduceCell r' 1 p h1)
                · exact False.elim (hnotW _ (.inl ⟨r', .inl rfl⟩) hacc)
            gemmDoneCellVal := fun r' => by
              rw [hfs.frame fU.mem s' hrunSeg _ (hnotW _ (.inl ⟨r', .inr rfl⟩))]
              exact hi.gemmDoneCellVal r'
            gemmDoneOnly := fun r' j x hj hacc => by
              by_cases hlt : j < fU.history.length
              · rw [List.getElem?_append_left hlt] at hj; exact hi.gemmDoneOnly r' j x hj hacc
              · have hjeq : j = fU.history.length := by
                  have hlen : j < fU.history.length + 1 := by
                    by_contra hge
                    rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                  omega
                subst hjeq
                rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                subst hj
                rcases hacc with ⟨ak, m, hacc, hwr⟩
                rw [unifiedLaunch_program_cta, liftRight] at hacc
                cases ak <;> cases m <;> simp only [Occurrence.access] at hacc
                · cases hwr
                · exact False.elim (hnotW _ (.inl ⟨r', .inr rfl⟩) hacc)
            gemmCellOnly := fun r' k' c' j x hj hacc => by
              by_cases hlt : j < fU.history.length
              · rw [List.getElem?_append_left hlt] at hj; exact hi.gemmCellOnly r' k' c' j x hj hacc
              · have hjeq : j = fU.history.length := by
                  have hlen : j < fU.history.length + 1 := by
                    by_contra hge
                    rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                  omega
                subst hjeq
                rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                subst hj
                rcases hacc with ⟨ak, m, hacc⟩
                rw [unifiedLaunch_program_cta, liftRight] at hacc
                cases ak <;> cases m <;> simp only [Occurrence.access] at hacc
                · have h1 := hfootSub.1 hacc
                  cases rpc <;> simp only [Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false] at h1
                  · have hrr : r' = r := by
                      rcases h1 with h1 | h1
                      · exact (gemmCell_inj (k2 := 0) h1).1
                      · exact (gemmCell_inj (k2 := 1) h1).1
                    subst r'
                    have hw : g.hasWaited r p = Bool.true := by
                      by_cases h : g.hasWaited r p = Bool.true
                      · exact h
                      · have hf : g.hasWaited r p = Bool.false := Bool.eq_false_iff.mpr h
                        rcases (hi.waitGate r p).1 hf with h2 | h2 | ⟨_, h2⟩ <;> rw [hpcC] at h2 <;> cases h2
                    right
                    refine ⟨p, hw, ((hi.waitGate r p).2 hw).2.2.1, rfl, fun ak' m' hacc' => ?_⟩
                    rw [unifiedLaunch_program_cta, liftRight] at hacc'
                    cases ak' <;> cases m' <;> simp only [Occurrence.access] at hacc'
                    · rfl
                    · exact False.elim (hnotW _ (.inr ⟨r, k', c', rfl⟩) hacc')
                  · rcases h1 with h1 | h1
                    · exact False.elim (gemmCell_ne_reduceCell r' k' c' 0 p h1)
                    · exact False.elim (gemmCell_ne_reduceCell r' k' c' 1 p h1)
                · exact False.elim (hnotW _ (.inr ⟨r', k', c', rfl⟩) hacc)
            waitGate := fun r' p' => by
              refine ⟨fun hf => ?_, fun hw => ?_⟩
              · by_cases he : r' = r ∧ p' = p
                · rcases he with ⟨hr, hp⟩; subst r'; subst p'
                  rcases (hi.waitGate r p).1 hf with hst | hnone | ⟨_, hwt⟩
                  · have hrpc : rpc = .start := by rw [hpcC] at hst; cases hst; rfl
                    subst hrpc
                    cases hnx : ((repairedLocalLaunch w).program (cta r p)).next .start g.fC.mem with
                    | finish =>
                      right; left; simp [g', fC', hnx, Next.cursor]
                    | emitGroup h1 t1 k1 =>
                      obtain ⟨htNil, _, h1Eq, _⟩ := repairedLocal_program_next_spec w r p .start g.fC.mem hnx
                      right; right; refine ⟨k1, ?_⟩
                      simp [g', fC', hnx, Next.cursor, htNil, h1Eq]
                  · rw [hpcC] at hnone; cases hnone
                  · rw [hpcC] at hwt; cases hwt
                · have hne : cta r' p' ≠ cta r p := fun h => he (cta_inj' h)
                  simp only [g', fC', Function.update_of_ne hne]
                  exact (hi.waitGate r' p').1 hf
              · obtain ⟨hbar, hltB, hltL, hget⟩ := (hi.waitGate r' p').2 hw
                exact ⟨hbar, hltB, by simp [g']; omega, by rw [List.getElem?_append_left hltL]; exact hget⟩
            consGemm := fun r' k' c' =>
              (hfs.frame g.fC.mem sC' hrunC' _ (hnotWC _ (.inr ⟨r', k', c', rfl⟩))).trans (hi.consGemm r' k' c')
            consGemmDone := fun r' =>
              (hfs.frame g.fC.mem sC' hrunC' _ (hnotWC _ (.inl ⟨r', .inr rfl⟩))).trans (hi.consGemmDone r')
            cellAgreeOther := fun q h1 h2 => by
              by_cases hmq : q ∈ (((repairedLocalLaunch w).program (cta r p)).segment rpc).writes fU.mem
              · exact hagW q hmq
              · have hmqC : q ∉ (((repairedLocalLaunch w).program (cta r p)).segment rpc).writes g.fC.mem := by
                  rw [hwEq]; exact hmq
                exact (hfs.frame fU.mem s' hrunSeg q hmq).trans
                  ((hi.cellAgreeOther q h1 h2).trans (hfs.frame g.fC.mem sC' hrunC' q hmqC).symm) },
          fun r' p' heq => by
            obtain ⟨rfl, rfl⟩ := cta_inj' (Choice.agent.inj heq); exact hstepC⟩
  | fire atPC howned hfg =>
    rename_i a h t kcont mid vs
    have hdom := hi.dom a (by simp [atPC])
    rcases hdom with ⟨r, k, rfl⟩ | ⟨r, p, rfl⟩
    · -- Producer group step: either stage 1 (counter RMW) or stage 4 (barrier RMW)
      rw [hi.prodPC r k] at atPC
      match hst : (g.rp r).stage k with
      | 0 | 2 | 3 | 5 | _ + 6 => rw [hst] at atPC; simp [prodCursorAtStage] at atPC
      | 1 =>
        rw [hst] at atPC
        simp only [prodCursorAtStage, Option.some.injEq, Dist.Cursor.waiting.injEq] at atPC
        rcases atPC with ⟨rfl, rfl, rfl⟩
        cases hfg with
        | cons _ _ _ hfire hrest =>
          cases hrest
          cases hfire with
          | update _ _ _ _ =>
            have hocc : IsProdOcc (.issued (prod r k) ((gProdCounter r).head.emission (prod r k))) :=
              ⟨r, k, .inr (.inl rfl)⟩
            have hnoBump : ((gProdCounter r).head.emission (prod r k)).event.bump? = none := by
              simp [gProdCounter, SiteEvent.emission, Event.bump?]
            have hiSegLt : (g.rp r).iSeg k < fU.history.length := (hi.gemmWritten r k (by omega)).2.1
            rcases hi.prodOrder r with ⟨hfNone, hlNone, hle, hcnt0⟩ | ⟨k0, hf0, hlNone, hst0, hle, hcnt1⟩ | ⟨k0, k1, hne, _, _, hst0, hst1, _⟩
            · -- First producer on rank r: cntCell r : 0 → 1, stage k : 1 → 2
              have hval : fU.mem.cell (cntCell r.val) = .of .nat 0 := hcnt0
              have hput1 : (w.put fU.mem (cntCell r.val)
                  ((AtomicOp.add .nat 1).apply (fU.mem.cell (cntCell r.val)))).cell (cntCell r.val) = .of .nat 1 := by
                rw [w.read_same, hval]; rfl
              let rp' : Fin 2 → RankProdGhost :=
                Function.update g.rp r
                  { g.rp r with
                    stage := Function.update (g.rp r).stage k 2
                    firstIdx := some k
                    iCnt := Function.update (g.rp r).iCnt k fU.history.length }
              let g' : UniGhost := { g with rp := rp' }
              refine ⟨g',
                { runC := hi.runC
                  embed := histEmbed_append_prod hi.embed hocc
                  pendingU := hi.pendingU
                  pendingC := hi.pendingC
                  dom := fun a' hne => by
                    by_cases ha : a' = prod r k
                    · exact .inl ⟨r, k, ha⟩
                    · dsimp only at hne; rw [Function.update_of_ne ha] at hne; exact hi.dom a' hne
                  ctaPC := fun r' p' => by
                    dsimp only; rw [Function.update_of_ne (prod_ne_cta r k r' p').symm]; exact hi.ctaPC r' p'
                  ctaWaitShape := hi.ctaWaitShape
                  ctaLocal := fun r' p' =>
                    sameLocal_trans (sameLocal_symm (put_sameLocal ..)) (hi.ctaLocal r' p')
                  cntEq := fun c hc => by
                    simp only [Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
                      Occurrence.event?, List.filterMap_nil]
                    rw [counter_value_append_no_bump _ _ _ hnoBump]
                    exact hi.cntEq c hc
                  prodPC := fun r' k' => by
                    by_cases he : r' = r ∧ k' = k
                    · rcases he with ⟨rfl, rfl⟩
                      dsimp only; simp only [Function.update_self, g', rp', prodCursorAtStage, hval, MemCell.of]
                    · have hne : prod r' k' ≠ prod r k := fun h => he (prod_inj h)
                      dsimp only; rw [Function.update_of_ne hne, hi.prodPC r' k']
                      by_cases hr' : r' = r
                      · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simp [g', rp', hk']
                      · simp [g', rp', hr']
                  prodStageLe := fun r' k' => by
                    by_cases hr' : r' = r
                    · subst r'
                      by_cases hk' : k' = k
                      · subst k'; simp [g', rp', hi.prodStageLe r k]
                      · simp [g', rp', hk', hi.prodStageLe r k']
                    · simp [g', rp', hr', hi.prodStageLe r' k']
                  prodLocal0 := fun r' k' hs' => by
                    by_cases hr' : r' = r
                    · subst r'
                      by_cases hk' : k' = k
                      · subst k'; simp [g', rp'] at hs'
                      · simp [g', rp', hk'] at hs'
                        exact blockAgree_empty_of_sameLocal (put_sameLocal ..) (hi.prodLocal0 r k' hs')
                    · simp [g', rp', hr'] at hs'
                      exact blockAgree_empty_of_sameLocal (put_sameLocal ..) (hi.prodLocal0 r' k' hs')
                  prodLocal1 := fun r' k' hs' => by
                    by_cases hr' : r' = r
                    · subst r'
                      by_cases hk' : k' = k
                      · subst k'
                        exact blockAgree_empty_of_sameLocal (put_sameLocal ..) (hi.prodLocal1 r k (.inl hst))
                      · simp [g', rp', hk'] at hs'
                        exact blockAgree_empty_of_sameLocal (put_sameLocal ..) (hi.prodLocal1 r k' hs')
                    · simp [g', rp', hr'] at hs'
                      exact blockAgree_empty_of_sameLocal (put_sameLocal ..) (hi.prodLocal1 r' k' hs')
                  prodLocal4 := fun r' k' hs' => by
                    by_cases hr' : r' = r
                    · subst r'
                      by_cases hk' : k' = k
                      · subst k'; simp [g', rp'] at hs'
                      · simp [g', rp', hk'] at hs'
                        exact (prodResetGuard_of_sameLocal (put_sameLocal ..)).mp (hi.prodLocal4 r k' hs')
                    · simp [g', rp', hr'] at hs'
                      exact (prodResetGuard_of_sameLocal (put_sameLocal ..)).mp (hi.prodLocal4 r' k' hs')
                  prodOrder := fun r' => by
                    by_cases hr' : r' = r
                    · subst r'
                      right; left
                      exact ⟨k, by simp [g', rp'], by simp [g', rp', hlNone], .inl (by simp [g', rp']),
                        fun k1 hk1 => by simp [g', rp', hk1, hle k1], hput1⟩
                    · dsimp only [unifiedLaunch]; rw [w.read_other _ _ _ _ (fun h => hr' (cntCell_inj h))]
                      simp only [g', rp', Function.update_of_ne hr']; exact hi.prodOrder r'
                  gemmWritten := fun r' k' hge => by
                    have hge' : 1 ≤ (g.rp r').stage k' := by
                      by_cases he : r' = r ∧ k' = k
                      · rcases he with ⟨rfl, rfl⟩; omega
                      · by_cases hr' : r' = r
                        · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simpa [g', rp', hk'] using hge
                        · simpa [g', rp', hr'] using hge
                    obtain ⟨hval', hlt, hget⟩ := hi.gemmWritten r' k' hge'
                    have hiSeg : (g'.rp r').iSeg k' = (g.rp r').iSeg k' := if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']
                    exact ⟨fun c => (w.read_other _ _ _ _ (cntCell_ne_gemmCell r r' k' c).symm).trans (hval' c),
                           by rw [hiSeg]; simp; omega,
                           by rw [hiSeg, List.getElem?_append_left hlt]; exact hget⟩
                  cntRec := fun r' k' hge => by
                    by_cases he : r' = r ∧ k' = k
                    · rcases he with ⟨rfl, rfl⟩
                      exact ⟨by simp [g', rp', hiSegLt], by simp [g', rp'], by simp [g', rp']⟩
                    · have hge' : 2 ≤ (g.rp r').stage k' := by
                        by_cases hr' : r' = r
                        · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simpa [g', rp', hk'] using hge
                        · simpa [g', rp', hr'] using hge
                      obtain ⟨h1', h2', h3'⟩ := hi.cntRec r' k' hge'
                      have heq : (g'.rp r').iSeg k' = (g.rp r').iSeg k' ∧ (g'.rp r').iCnt k' = (g.rp r').iCnt k' := by
                        by_cases hr' : r' = r
                        · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simp [g', rp', hk']
                        · simp [g', rp', hr']
                      exact ⟨by rw [heq.1, heq.2]; exact h1', by rw [heq.2]; simp; omega,
                             by rw [heq.2, List.getElem?_append_left h2']; exact h3'⟩
                  barRec := fun r' k1 hl hge => by
                    have hl' : (g.rp r').lastIdx = some k1 := if hr' : r' = r then by subst r'; simpa [g', rp'] using hl else by simpa [g', rp', hr'] using hl
                    have hrNe : r' ≠ r := by intro heq; subst heq; rw [hlNone] at hl'; cases hl'
                    obtain ⟨h1', h2', h3'⟩ := hi.barRec r' k1 hl' (by simpa [g', rp', hrNe] using hge)
                    exact ⟨by simp [g', rp', hrNe, h1'], by simp [g', rp', hrNe]; omega,
                           by simp [g', rp', hrNe, List.getElem?_append_left h2', h3']⟩
                  rstRec := fun r' k1 hl hge => by
                    have hl' : (g.rp r').lastIdx = some k1 := if hr' : r' = r then by subst r'; simpa [g', rp'] using hl else by simpa [g', rp', hr'] using hl
                    have hrNe : r' ≠ r := by intro heq; subst heq; rw [hlNone] at hl'; cases hl'
                    obtain ⟨h1', h2', h3'⟩ := hi.rstRec r' k1 hl' (by simpa [g', rp', hrNe] using hge)
                    exact ⟨by simp [g', rp', hrNe, h1'], by simp [g', rp', hrNe]; omega,
                           by simp [g', rp', hrNe, List.getElem?_append_left h2', h3']⟩
                  cntCellOnly := fun r' j x hj hacc => by
                    by_cases hlt : j < fU.history.length
                    · rw [List.getElem?_append_left hlt] at hj
                      rcases hi.cntCellOnly r' j x hj hacc with ⟨k', hge, rfl⟩ | ⟨k1, hl, hst', rfl⟩
                      · have hrNe : r' ≠ r := by intro heq; subst heq; have := hle k'; omega
                        left; exact ⟨k', by simp [g', rp', hrNe, hge], by simp [g', rp', hrNe]⟩
                      · have hrNe : r' ≠ r := by intro heq; subst heq; rw [hlNone] at hl; cases hl
                        right; exact ⟨k1, by simp [g', rp', hrNe, hl], by simp [g', rp', hrNe, hst'], by simp [g', rp', hrNe]⟩
                    · have hjeq : j = fU.history.length := by
                        have hlen : j < fU.history.length + 1 := by
                          by_contra hge
                          rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                        omega
                      subst hjeq
                      rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                      simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                      subst hj
                      rcases hacc with ⟨ak, m, hacc⟩
                      simp only [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses,
                        List.mem_singleton, Prod.mk.injEq] at hacc
                      have hrEq := cntCell_inj hacc.2.1
                      subst hrEq
                      left; exact ⟨k, by simp [g', rp'], by simp [g', rp']⟩
                  gemmDoneCellVal := fun r' => by
                    dsimp only [unifiedLaunch]; rw [w.read_other _ _ _ _ (cntCell_ne_gemmDone r r').symm]
                    have hbarIff : rankBarFired (g'.rp r') ↔ rankBarFired (g.rp r') := by
                      by_cases hr' : r' = r
                      · subst r'; simp [rankBarFired, g', rp', hlNone]
                      · simp [rankBarFired, g', rp', hr']
                    exact ⟨fun h => (hi.gemmDoneCellVal r').1 (hbarIff.mp h),
                           fun h => (hi.gemmDoneCellVal r').2 (fun h' => h (hbarIff.mpr h'))⟩
                  gemmDoneOnly := fun r' j x hj hacc => by
                    by_cases hlt : j < fU.history.length
                    · rw [List.getElem?_append_left hlt] at hj
                      obtain ⟨k1, hl, hst', rfl⟩ := hi.gemmDoneOnly r' j x hj hacc
                      have hrNe : r' ≠ r := by intro heq; subst heq; rw [hlNone] at hl; cases hl
                      exact ⟨k1, by simp [g', rp', hrNe, hl], by simp [g', rp', hrNe, hst'], by simp [g', rp', hrNe]⟩
                    · have hjeq : j = fU.history.length := by
                        have hlen : j < fU.history.length + 1 := by
                          by_contra hge
                          rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                        omega
                      subst hjeq
                      rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                      simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                      subst hj
                      rcases hacc with ⟨ak, m, hacc, _⟩
                      simp only [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses,
                        List.mem_singleton, Prod.mk.injEq] at hacc
                      exact False.elim (cntCell_ne_gemmDone r r' hacc.2.1.symm)
                  gemmCellOnly := fun r' k' c' j x hj hacc => by
                    by_cases hlt : j < fU.history.length
                    · rw [List.getElem?_append_left hlt] at hj
                      rcases hi.gemmCellOnly r' k' c' j x hj hacc with ⟨hge, rfl⟩ | hcons
                      · left; by_cases hr' : r' = r
                        · subst r'
                          by_cases hk' : k' = k
                          · subst k'; simp [g', rp', hge]
                          · simp [g', rp', hk', hge]
                        · simp [g', rp', hr', hge]
                      · exact .inr hcons
                    · have hjeq : j = fU.history.length := by
                        have hlen : j < fU.history.length + 1 := by
                          by_contra hge
                          rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                        omega
                      subst hjeq
                      rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                      simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                      subst hj
                      rcases hacc with ⟨ak, m, hacc⟩
                      simp only [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses,
                        List.mem_singleton, Prod.mk.injEq] at hacc
                      exact False.elim (cntCell_ne_gemmCell r r' k' c' hacc.2.1.symm)
                  waitGate := fun r' p' => by
                    refine ⟨(hi.waitGate r' p').1, fun hw => ?_⟩
                    obtain ⟨hbar, hltB, hltL, hget⟩ := (hi.waitGate r' p').2 hw
                    have hrNe : r' ≠ r := by
                      intro heq; subst heq; rcases hbar with ⟨_, hl, _⟩; rw [hlNone] at hl; cases hl
                    exact ⟨by simpa [rankBarFired, g', rp', hrNe] using hbar,
                           by simp [g', rp', hrNe, hltB], by simp [g']; omega,
                           by rw [List.getElem?_append_left hltL]; exact hget⟩
                  consGemm := hi.consGemm
                  consGemmDone := hi.consGemmDone
                  cellAgreeOther := fun q h1 h2 =>
                    (w.read_other _ _ _ _ (h1 r).1).trans (hi.cellAgreeOther q h1 h2) },
                fun r' p' heq => False.elim (prod_ne_cta r k r' p' (Choice.agent.inj heq))⟩
            · -- Second (last) producer on rank r: cntCell r : 1 → 2, stage k : 1 → 3
              have hkNe0 : k ≠ k0 := by intro heq; subst heq; rcases hst0 with h | h <;> omega
              have hval : fU.mem.cell (cntCell r.val) = .of .nat 1 := hcnt1
              have hput2 : (w.put fU.mem (cntCell r.val)
                  ((AtomicOp.add .nat 1).apply (fU.mem.cell (cntCell r.val)))).cell (cntCell r.val) = .of .nat 2 := by
                rw [w.read_same, hval]; rfl
              have hiCnt0Lt : (g.rp r).iCnt k0 < fU.history.length :=
                (hi.cntRec r k0 (by rcases hst0 with h | h <;> omega)).2.1
              let rp' : Fin 2 → RankProdGhost :=
                Function.update g.rp r
                  { g.rp r with
                    stage := Function.update (g.rp r).stage k 3
                    lastIdx := some k
                    iCnt := Function.update (g.rp r).iCnt k fU.history.length }
              let g' : UniGhost := { g with rp := rp' }
              refine ⟨g',
                { runC := hi.runC
                  embed := histEmbed_append_prod hi.embed hocc
                  pendingU := hi.pendingU
                  pendingC := hi.pendingC
                  dom := fun a' hne => by
                    by_cases ha : a' = prod r k
                    · exact .inl ⟨r, k, ha⟩
                    · dsimp only at hne; rw [Function.update_of_ne ha] at hne; exact hi.dom a' hne
                  ctaPC := fun r' p' => by
                    dsimp only; rw [Function.update_of_ne (prod_ne_cta r k r' p').symm]; exact hi.ctaPC r' p'
                  ctaWaitShape := hi.ctaWaitShape
                  ctaLocal := fun r' p' =>
                    sameLocal_trans (sameLocal_symm (put_sameLocal ..)) (hi.ctaLocal r' p')
                  cntEq := fun c hc => by
                    simp only [Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
                      Occurrence.event?, List.filterMap_nil]
                    rw [counter_value_append_no_bump _ _ _ hnoBump]
                    exact hi.cntEq c hc
                  prodPC := fun r' k' => by
                    by_cases he : r' = r ∧ k' = k
                    · rcases he with ⟨rfl, rfl⟩
                      dsimp only; simp only [Function.update_self, g', rp', prodCursorAtStage, hval, MemCell.of]
                    · have hne : prod r' k' ≠ prod r k := fun h => he (prod_inj h)
                      dsimp only; rw [Function.update_of_ne hne, hi.prodPC r' k']
                      by_cases hr' : r' = r
                      · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simp [g', rp', hk']
                      · simp [g', rp', hr']
                  prodStageLe := fun r' k' => by
                    by_cases hr' : r' = r
                    · subst r'
                      by_cases hk' : k' = k
                      · subst k'; simp [g', rp', hi.prodStageLe r k]
                      · simp [g', rp', hk', hi.prodStageLe r k']
                    · simp [g', rp', hr', hi.prodStageLe r' k']
                  prodLocal0 := fun r' k' hs' => by
                    by_cases hr' : r' = r
                    · subst r'
                      by_cases hk' : k' = k
                      · subst k'; simp [g', rp'] at hs'
                      · simp [g', rp', hk'] at hs'
                        exact blockAgree_empty_of_sameLocal (put_sameLocal ..) (hi.prodLocal0 r k' hs')
                    · simp [g', rp', hr'] at hs'
                      exact blockAgree_empty_of_sameLocal (put_sameLocal ..) (hi.prodLocal0 r' k' hs')
                  prodLocal1 := fun r' k' hs' => by
                    by_cases hr' : r' = r
                    · subst r'
                      by_cases hk' : k' = k
                      · subst k'
                        exact blockAgree_empty_of_sameLocal (put_sameLocal ..) (hi.prodLocal1 r k (.inl hst))
                      · simp [g', rp', hk'] at hs'
                        exact blockAgree_empty_of_sameLocal (put_sameLocal ..) (hi.prodLocal1 r k' hs')
                    · simp [g', rp', hr'] at hs'
                      exact blockAgree_empty_of_sameLocal (put_sameLocal ..) (hi.prodLocal1 r' k' hs')
                  prodLocal4 := fun r' k' hs' => by
                    by_cases hr' : r' = r
                    · subst r'
                      by_cases hk' : k' = k
                      · subst k'; simp [g', rp'] at hs'
                      · simp [g', rp', hk'] at hs'
                        exact (prodResetGuard_of_sameLocal (put_sameLocal ..)).mp (hi.prodLocal4 r k' hs')
                    · simp [g', rp', hr'] at hs'
                      exact (prodResetGuard_of_sameLocal (put_sameLocal ..)).mp (hi.prodLocal4 r' k' hs')
                  prodOrder := fun r' => by
                    by_cases hr' : r' = r
                    · subst r'
                      right; right
                      exact ⟨k0, k, hkNe0.symm, by simp [g', rp', hf0], by simp [g', rp'],
                        by simp [g', rp', hkNe0.symm]; exact hst0, by simp [g', rp'],
                        by simp [g', rp', hkNe0.symm, hiCnt0Lt],
                        fun _ => hput2, fun h => by simp [g', rp'] at h⟩
                    · dsimp only [unifiedLaunch]; rw [w.read_other _ _ _ _ (fun h => hr' (cntCell_inj h))]
                      simp only [g', rp', Function.update_of_ne hr']; exact hi.prodOrder r'
                  gemmWritten := fun r' k' hge => by
                    have hge' : 1 ≤ (g.rp r').stage k' := by
                      by_cases he : r' = r ∧ k' = k
                      · rcases he with ⟨rfl, rfl⟩; omega
                      · by_cases hr' : r' = r
                        · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simpa [g', rp', hk'] using hge
                        · simpa [g', rp', hr'] using hge
                    obtain ⟨hval', hlt, hget⟩ := hi.gemmWritten r' k' hge'
                    have hiSeg : (g'.rp r').iSeg k' = (g.rp r').iSeg k' := if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']
                    exact ⟨fun c => (w.read_other _ _ _ _ (cntCell_ne_gemmCell r r' k' c).symm).trans (hval' c),
                           by rw [hiSeg]; simp; omega,
                           by rw [hiSeg, List.getElem?_append_left hlt]; exact hget⟩
                  cntRec := fun r' k' hge => by
                    by_cases he : r' = r ∧ k' = k
                    · rcases he with ⟨rfl, rfl⟩
                      exact ⟨by simp [g', rp', hiSegLt], by simp [g', rp'], by simp [g', rp']⟩
                    · have hge' : 2 ≤ (g.rp r').stage k' := by
                        by_cases hr' : r' = r
                        · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simpa [g', rp', hk'] using hge
                        · simpa [g', rp', hr'] using hge
                      obtain ⟨h1', h2', h3'⟩ := hi.cntRec r' k' hge'
                      have heq : (g'.rp r').iSeg k' = (g.rp r').iSeg k' ∧ (g'.rp r').iCnt k' = (g.rp r').iCnt k' := by
                        by_cases hr' : r' = r
                        · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simp [g', rp', hk']
                        · simp [g', rp', hr']
                      exact ⟨by rw [heq.1, heq.2]; exact h1', by rw [heq.2]; simp; omega,
                             by rw [heq.2, List.getElem?_append_left h2']; exact h3'⟩
                  barRec := fun r' k1 hl hge => by
                    have hrNe : r' ≠ r := by
                      intro heq; subst heq
                      have hk1 : k1 = k := (by simpa [g', rp'] using hl : k = k1).symm
                      subst hk1; simp [g', rp'] at hge
                    obtain ⟨h1', h2', h3'⟩ := hi.barRec r' k1 (by simpa [g', rp', hrNe] using hl)
                      (by simpa [g', rp', hrNe] using hge)
                    exact ⟨by simp [g', rp', hrNe, h1'], by simp [g', rp', hrNe]; omega,
                           by simp [g', rp', hrNe, List.getElem?_append_left h2', h3']⟩
                  rstRec := fun r' k1 hl hge => by
                    have hrNe : r' ≠ r := by
                      intro heq; subst heq
                      have hk1 : k1 = k := (by simpa [g', rp'] using hl : k = k1).symm
                      subst hk1; simp [g', rp'] at hge
                    obtain ⟨h1', h2', h3'⟩ := hi.rstRec r' k1 (by simpa [g', rp', hrNe] using hl)
                      (by simpa [g', rp', hrNe] using hge)
                    exact ⟨by simp [g', rp', hrNe, h1'], by simp [g', rp', hrNe]; omega,
                           by simp [g', rp', hrNe, List.getElem?_append_left h2', h3']⟩
                  cntCellOnly := fun r' j x hj hacc => by
                    by_cases hlt : j < fU.history.length
                    · rw [List.getElem?_append_left hlt] at hj
                      rcases hi.cntCellOnly r' j x hj hacc with ⟨k', hge, rfl⟩ | ⟨k1, hl, hst', rfl⟩
                      · left; refine ⟨k', ?_, ?_⟩
                        · by_cases hr' : r' = r
                          · subst r'; have hk' : k' ≠ k := by intro heq; subst heq; omega
                            simp [g', rp', hk', hge]
                          · simp [g', rp', hr', hge]
                        · by_cases hr' : r' = r
                          · subst r'; have hk' : k' ≠ k := by intro heq; subst heq; omega
                            simp [g', rp', hk']
                          · simp [g', rp', hr']
                      · have hrNe : r' ≠ r := by intro heq; subst heq; rw [hlNone] at hl; cases hl
                        right; exact ⟨k1, by simp [g', rp', hrNe, hl], by simp [g', rp', hrNe, hst'], by simp [g', rp', hrNe]⟩
                    · have hjeq : j = fU.history.length := by
                        have hlen : j < fU.history.length + 1 := by
                          by_contra hge
                          rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                        omega
                      subst hjeq
                      rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                      simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                      subst hj
                      rcases hacc with ⟨ak, m, hacc⟩
                      simp only [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses,
                        List.mem_singleton, Prod.mk.injEq] at hacc
                      have hrEq := cntCell_inj hacc.2.1
                      subst hrEq
                      left; exact ⟨k, by simp [g', rp'], by simp [g', rp']⟩
                  gemmDoneCellVal := fun r' => by
                    dsimp only [unifiedLaunch]; rw [w.read_other _ _ _ _ (cntCell_ne_gemmDone r r').symm]
                    have hbarIff : rankBarFired (g'.rp r') ↔ rankBarFired (g.rp r') := by
                      by_cases hr' : r' = r
                      · subst r'
                        constructor
                        · rintro ⟨k1, hl, hst'⟩
                          have hk1 : k1 = k := (by simpa [g', rp'] using hl : k = k1).symm
                          subst hk1; simp [g', rp'] at hst'
                        · rintro ⟨_, hl, _⟩; rw [hlNone] at hl; cases hl
                      · simp [rankBarFired, g', rp', hr']
                    exact ⟨fun h => (hi.gemmDoneCellVal r').1 (hbarIff.mp h),
                           fun h => (hi.gemmDoneCellVal r').2 (fun h' => h (hbarIff.mpr h'))⟩
                  gemmDoneOnly := fun r' j x hj hacc => by
                    by_cases hlt : j < fU.history.length
                    · rw [List.getElem?_append_left hlt] at hj
                      obtain ⟨k1, hl, hst', rfl⟩ := hi.gemmDoneOnly r' j x hj hacc
                      have hrNe : r' ≠ r := by intro heq; subst heq; rw [hlNone] at hl; cases hl
                      exact ⟨k1, by simp [g', rp', hrNe, hl], by simp [g', rp', hrNe, hst'], by simp [g', rp', hrNe]⟩
                    · have hjeq : j = fU.history.length := by
                        have hlen : j < fU.history.length + 1 := by
                          by_contra hge
                          rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                        omega
                      subst hjeq
                      rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                      simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                      subst hj
                      rcases hacc with ⟨ak, m, hacc, _⟩
                      simp only [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses,
                        List.mem_singleton, Prod.mk.injEq] at hacc
                      exact False.elim (cntCell_ne_gemmDone r r' hacc.2.1.symm)
                  gemmCellOnly := fun r' k' c' j x hj hacc => by
                    by_cases hlt : j < fU.history.length
                    · rw [List.getElem?_append_left hlt] at hj
                      rcases hi.gemmCellOnly r' k' c' j x hj hacc with ⟨hge, rfl⟩ | hcons
                      · left; by_cases hr' : r' = r
                        · subst r'
                          by_cases hk' : k' = k
                          · subst k'; simp [g', rp', hge]
                          · simp [g', rp', hk', hge]
                        · simp [g', rp', hr', hge]
                      · exact .inr hcons
                    · have hjeq : j = fU.history.length := by
                        have hlen : j < fU.history.length + 1 := by
                          by_contra hge
                          rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                        omega
                      subst hjeq
                      rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                      simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                      subst hj
                      rcases hacc with ⟨ak, m, hacc⟩
                      simp only [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses,
                        List.mem_singleton, Prod.mk.injEq] at hacc
                      exact False.elim (cntCell_ne_gemmCell r r' k' c' hacc.2.1.symm)
                  waitGate := fun r' p' => by
                    refine ⟨(hi.waitGate r' p').1, fun hw => ?_⟩
                    obtain ⟨hbar, hltB, hltL, hget⟩ := (hi.waitGate r' p').2 hw
                    have hrNe : r' ≠ r := by
                      intro heq; subst heq; rcases hbar with ⟨_, hl, _⟩; rw [hlNone] at hl; cases hl
                    exact ⟨by simpa [rankBarFired, g', rp', hrNe] using hbar,
                           by simp [g', rp', hrNe, hltB], by simp [g']; omega,
                           by rw [List.getElem?_append_left hltL]; exact hget⟩
                  consGemm := hi.consGemm
                  consGemmDone := hi.consGemmDone
                  cellAgreeOther := fun q h1 h2 =>
                    (w.read_other _ _ _ _ (h1 r).1).trans (hi.cellAgreeOther q h1 h2) },
                fun r' p' heq => False.elim (prod_ne_cta r k r' p' (Choice.agent.inj heq))⟩
            · -- Impossible: both producers already past stage 1
              have : k = k0 ∨ k = k1 := fin2_eq_or_eq hne
              rcases this with rfl | rfl
              · rcases hst0 with h | h <;> omega
              · omega
      | 4 =>
        -- Last producer fires barrier release atomic add on gemmDoneCell r : 0 → 1
        rw [hst] at atPC
        simp only [prodCursorAtStage, Option.some.injEq, Dist.Cursor.waiting.injEq] at atPC
        rcases atPC with ⟨rfl, rfl, rfl⟩
        cases hfg with
        | cons _ _ _ hfire hrest =>
          cases hrest
          cases hfire with
          | update _ _ _ _ =>
            have hocc : IsProdOcc (.issued (prod r k) ((gProdBarrier r).head.emission (prod r k))) :=
              ⟨r, k, .inr (.inr rfl)⟩
            have hnoBump : ((gProdBarrier r).head.emission (prod r k)).event.bump? = none := by
              simp [gProdBarrier, SiteEvent.emission, Event.bump?]
            have hkIsLast : (g.rp r).lastIdx = some k := by
              rcases hi.prodOrder r with ⟨_, _, hle, _⟩ | ⟨k0, _, _, hst0, hle, _⟩ | ⟨k0, k1, hne, _, hl', hst0, _, _⟩
              · have := hle k; omega
              · by_cases hk : k = k0
                · subst hk; rcases hst0 with h | h <;> omega
                · have := hle k hk; omega
              · by_cases hk : k = k1
                · subst hk; exact hl'
                · have hk0 : k = k0 := (fin2_eq_or_eq hne).resolve_right hk
                  subst k; rcases hst0 with h | h <;> omega
            have hnotBar : ¬ rankBarFired (g.rp r) := by
              rintro ⟨k1, hl, hst1⟩; cases Option.some.inj (hl.symm.trans hkIsLast); omega
            have hgd0 : fU.mem.cell (gemmDoneCell r.val) = .of .nat 0 := (hi.gemmDoneCellVal r).2 hnotBar
            have hput1 : (w.put fU.mem (gemmDoneCell r.val)
                ((AtomicOp.add .nat 1).apply (fU.mem.cell (gemmDoneCell r.val)))).cell (gemmDoneCell r.val) = .of .nat 1 := by
              rw [w.read_same, hgd0]; rfl
            have hiCntLt : (g.rp r).iCnt k < fU.history.length := (hi.cntRec r k (by omega)).2.1
            let rp' : Fin 2 → RankProdGhost :=
              Function.update g.rp r
                { g.rp r with
                  stage := Function.update (g.rp r).stage k 5
                  iBar := fU.history.length }
            let g' : UniGhost := { g with rp := rp' }
            refine ⟨g',
              { runC := hi.runC
                embed := histEmbed_append_prod hi.embed hocc
                pendingU := hi.pendingU
                pendingC := hi.pendingC
                dom := fun a' hne => by
                  by_cases ha : a' = prod r k
                  · exact .inl ⟨r, k, ha⟩
                  · dsimp only at hne; rw [Function.update_of_ne ha] at hne; exact hi.dom a' hne
                ctaPC := fun r' p' => by
                  dsimp only; rw [Function.update_of_ne (prod_ne_cta r k r' p').symm]; exact hi.ctaPC r' p'
                ctaWaitShape := hi.ctaWaitShape
                ctaLocal := fun r' p' =>
                  sameLocal_trans (sameLocal_symm (put_sameLocal ..)) (hi.ctaLocal r' p')
                cntEq := fun c hc => by
                  simp only [Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
                    Occurrence.event?, List.filterMap_nil]
                  rw [counter_value_append_no_bump _ _ _ hnoBump]
                  exact hi.cntEq c hc
                prodPC := fun r' k' => by
                  by_cases he : r' = r ∧ k' = k
                  · rcases he with ⟨rfl, rfl⟩
                    dsimp only; simp only [Function.update_self, g', rp', prodCursorAtStage]
                  · have hne : prod r' k' ≠ prod r k := fun h => he (prod_inj h)
                    dsimp only; rw [Function.update_of_ne hne, hi.prodPC r' k']
                    by_cases hr' : r' = r
                    · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simp [g', rp', hk']
                    · simp [g', rp', hr']
                prodStageLe := fun r' k' => by
                  by_cases hr' : r' = r
                  · subst r'
                    by_cases hk' : k' = k
                    · subst k'; simp [g', rp', hi.prodStageLe r k]
                    · simp [g', rp', hk', hi.prodStageLe r k']
                  · simp [g', rp', hr', hi.prodStageLe r' k']
                prodLocal0 := fun r' k' hs' => by
                  by_cases hr' : r' = r
                  · subst r'
                    by_cases hk' : k' = k
                    · subst k'; simp [g', rp'] at hs'
                    · simp [g', rp', hk'] at hs'
                      exact blockAgree_empty_of_sameLocal (put_sameLocal ..) (hi.prodLocal0 r k' hs')
                  · simp [g', rp', hr'] at hs'
                    exact blockAgree_empty_of_sameLocal (put_sameLocal ..) (hi.prodLocal0 r' k' hs')
                prodLocal1 := fun r' k' hs' => by
                  by_cases hr' : r' = r
                  · subst r'
                    by_cases hk' : k' = k
                    · subst k'; simp [g', rp'] at hs'
                    · simp [g', rp', hk'] at hs'
                      exact blockAgree_empty_of_sameLocal (put_sameLocal ..) (hi.prodLocal1 r k' hs')
                  · simp [g', rp', hr'] at hs'
                    exact blockAgree_empty_of_sameLocal (put_sameLocal ..) (hi.prodLocal1 r' k' hs')
                prodLocal4 := fun r' k' hs' => by
                  by_cases hr' : r' = r
                  · subst r'
                    by_cases hk' : k' = k
                    · subst k'
                      exact (prodResetGuard_of_sameLocal (put_sameLocal ..)).mp (hi.prodLocal4 r k (.inl hst))
                    · simp [g', rp', hk'] at hs'
                      exact (prodResetGuard_of_sameLocal (put_sameLocal ..)).mp (hi.prodLocal4 r k' hs')
                  · simp [g', rp', hr'] at hs'
                    exact (prodResetGuard_of_sameLocal (put_sameLocal ..)).mp (hi.prodLocal4 r' k' hs')
                prodOrder := fun r' => by
                  dsimp only [unifiedLaunch]
                  rw [w.read_other _ _ _ _ (cntCell_ne_gemmDone r' r)]
                  by_cases hr' : r' = r
                  · subst r'
                    rcases hi.prodOrder r with ⟨_, hnone, _⟩ | ⟨_, _, hnone, _⟩ | ⟨k0, k1, hne, hf, hl, hst0, _, hlt, hv1, _⟩
                    · rw [hkIsLast] at hnone; cases hnone
                    · rw [hkIsLast] at hnone; cases hnone
                    · cases Option.some.inj (hl.symm.trans hkIsLast)
                      right; right
                      exact ⟨k0, k, hne, by simp [g', rp', hf], by simp [g', rp', hl],
                        by simp [g', rp', hne]; exact hst0, by simp [g', rp'],
                        by simp [g', rp']; exact hlt,
                        fun _ => hv1 (by omega), fun h => by simp [g', rp'] at h⟩
                  · simp only [g', rp', Function.update_of_ne hr']; exact hi.prodOrder r'
                gemmWritten := fun r' k' hge => by
                  have hge' : 1 ≤ (g.rp r').stage k' := by
                    by_cases he : r' = r ∧ k' = k
                    · rcases he with ⟨rfl, rfl⟩; omega
                    · by_cases hr' : r' = r
                      · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simpa [g', rp', hk'] using hge
                      · simpa [g', rp', hr'] using hge
                  obtain ⟨hval', hlt, hget⟩ := hi.gemmWritten r' k' hge'
                  have hiSeg : (g'.rp r').iSeg k' = (g.rp r').iSeg k' := if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']
                  exact ⟨fun c => (w.read_other _ _ _ _ (gemmCell_ne_gemmDone r' k' c r)).trans (hval' c),
                         by rw [hiSeg]; simp; omega,
                         by rw [hiSeg, List.getElem?_append_left hlt]; exact hget⟩
                cntRec := fun r' k' hge => by
                  have hge' : 2 ≤ (g.rp r').stage k' := by
                    by_cases he : r' = r ∧ k' = k
                    · rcases he with ⟨rfl, rfl⟩; omega
                    · by_cases hr' : r' = r
                      · subst r'; have hk' : k' ≠ k := fun h => he ⟨rfl, h⟩; simpa [g', rp', hk'] using hge
                      · simpa [g', rp', hr'] using hge
                  obtain ⟨h1', h2', h3'⟩ := hi.cntRec r' k' hge'
                  have heq : (g'.rp r').iSeg k' = (g.rp r').iSeg k' ∧ (g'.rp r').iCnt k' = (g.rp r').iCnt k' := by
                    by_cases hr' : r' = r
                    · subst r'; simp [g', rp']
                    · simp [g', rp', hr']
                  exact ⟨by rw [heq.1, heq.2]; exact h1', by rw [heq.2]; simp; omega,
                         by rw [heq.2, List.getElem?_append_left h2']; exact h3'⟩
                barRec := fun r' k1 hl hge => by
                  by_cases hr' : r' = r
                  · subst r'
                    have hl' : (g.rp r).lastIdx = some k1 := by simpa [g', rp'] using hl
                    cases Option.some.inj (hl'.symm.trans hkIsLast)
                    exact ⟨by simp [g', rp', hiCntLt], by simp [g', rp'], by simp [g', rp']⟩
                  · obtain ⟨h1', h2', h3'⟩ := hi.barRec r' k1 (by simpa [g', rp', hr'] using hl)
                      (by simpa [g', rp', hr'] using hge)
                    exact ⟨by simp [g', rp', hr', h1'], by simp [g', rp', hr']; omega,
                           by simp [g', rp', hr', List.getElem?_append_left h2', h3']⟩
                rstRec := fun r' k1 hl hge => by
                  have hrNe : r' ≠ r := by
                    intro heq; subst r'
                    have hl' : (g.rp r).lastIdx = some k1 := by simpa [g', rp'] using hl
                    cases Option.some.inj (hl'.symm.trans hkIsLast); simp [g', rp'] at hge
                  obtain ⟨h1', h2', h3'⟩ := hi.rstRec r' k1 (by simpa [g', rp', hrNe] using hl)
                    (by simpa [g', rp', hrNe] using hge)
                  exact ⟨by simp [g', rp', hrNe, h1'], by simp [g', rp', hrNe]; omega,
                         by simp [g', rp', hrNe, List.getElem?_append_left h2', h3']⟩
                cntCellOnly := fun r' j x hj hacc => by
                  by_cases hlt : j < fU.history.length
                  · rw [List.getElem?_append_left hlt] at hj
                    rcases hi.cntCellOnly r' j x hj hacc with ⟨k', hge, rfl⟩ | ⟨k1, hl, hst', rfl⟩
                    · left; refine ⟨k', ?_, if hr' : r' = r then by subst r'; simp [g', rp'] else by simp [g', rp', hr']⟩
                      by_cases hr' : r' = r
                      · subst r'
                        by_cases hk' : k' = k
                        · subst k'; simp [g', rp', hge]
                        · simp [g', rp', hk', hge]
                      · simp [g', rp', hr', hge]
                    · have hrNe : r' ≠ r := by
                        intro heq; subst heq; cases Option.some.inj (hl.symm.trans hkIsLast); omega
                      right; exact ⟨k1, by simp [g', rp', hrNe, hl], by simp [g', rp', hrNe, hst'], by simp [g', rp', hrNe]⟩
                  · have hjeq : j = fU.history.length := by
                      have hlen : j < fU.history.length + 1 := by
                        by_contra hge
                        rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                      omega
                    subst hjeq
                    rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                    subst hj
                    rcases hacc with ⟨ak, m, hacc⟩
                    simp only [Occurrence.access, gProdBarrier, SiteEvent.emission, Event.accesses,
                      List.mem_singleton, Prod.mk.injEq] at hacc
                    exact False.elim (cntCell_ne_gemmDone r' r hacc.2.1)
                gemmDoneCellVal := fun r' => by
                  by_cases hr' : r' = r
                  · subst r'
                    exact ⟨fun _ => hput1, fun hnb => False.elim (hnb ⟨k, by simp [g', rp', hkIsLast], by simp [g', rp']⟩)⟩
                  · dsimp only [unifiedLaunch]
                    rw [w.read_other _ _ _ _ (fun h => hr' (gemmDone_inj h))]
                    simpa [rankBarFired, g', rp', hr'] using hi.gemmDoneCellVal r'
                gemmDoneOnly := fun r' j x hj hacc => by
                  by_cases hlt : j < fU.history.length
                  · rw [List.getElem?_append_left hlt] at hj
                    obtain ⟨k1, hl, hst', rfl⟩ := hi.gemmDoneOnly r' j x hj hacc
                    have hrNe : r' ≠ r := by
                      intro heq; subst heq; cases Option.some.inj (hl.symm.trans hkIsLast); omega
                    exact ⟨k1, by simp [g', rp', hrNe, hl], by simp [g', rp', hrNe, hst'], by simp [g', rp', hrNe]⟩
                  · have hjeq : j = fU.history.length := by
                      have hlen : j < fU.history.length + 1 := by
                        by_contra hge
                        rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                      omega
                    subst hjeq
                    rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                    subst hj
                    rcases hacc with ⟨ak, m, hacc, _⟩
                    simp only [Occurrence.access, gProdBarrier, SiteEvent.emission, Event.accesses,
                      List.mem_singleton, Prod.mk.injEq] at hacc
                    have hrEq := gemmDone_inj hacc.2.1
                    subst hrEq
                    exact ⟨k, by simp [g', rp', hkIsLast], by simp [g', rp'], by simp [g', rp']⟩
                gemmCellOnly := fun r' k' c' j x hj hacc => by
                  by_cases hlt : j < fU.history.length
                  · rw [List.getElem?_append_left hlt] at hj
                    rcases hi.gemmCellOnly r' k' c' j x hj hacc with ⟨hge, rfl⟩ | hcons
                    · left; by_cases hr' : r' = r
                      · subst r'
                        by_cases hk' : k' = k
                        · subst k'; simp [g', rp', hge]
                        · simp [g', rp', hk', hge]
                      · simp [g', rp', hr', hge]
                    · exact .inr hcons
                  · have hjeq : j = fU.history.length := by
                      have hlen : j < fU.history.length + 1 := by
                        by_contra hge
                        rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                      omega
                    subst hjeq
                    rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                    subst hj
                    rcases hacc with ⟨ak, m, hacc⟩
                    simp only [Occurrence.access, gProdBarrier, SiteEvent.emission, Event.accesses,
                      List.mem_singleton, Prod.mk.injEq] at hacc
                    exact False.elim (gemmCell_ne_gemmDone r' k' c' r hacc.2.1)
                waitGate := fun r' p' => by
                  refine ⟨(hi.waitGate r' p').1, fun hw => ?_⟩
                  obtain ⟨hbar, hltB, hltL, hget⟩ := (hi.waitGate r' p').2 hw
                  have hrNe : r' ≠ r := by intro heq; subst heq; exact hnotBar hbar
                  exact ⟨by simpa [rankBarFired, g', rp', hrNe] using hbar,
                         by simp [g', rp', hrNe, hltB], by simp [g']; omega,
                         by rw [List.getElem?_append_left hltL]; exact hget⟩
                consGemm := hi.consGemm
                consGemmDone := hi.consGemmDone
                cellAgreeOther := fun q h1 h2 =>
                  (w.read_other _ _ _ _ (h1 r).2).trans (hi.cellAgreeOther q h1 h2) },
              fun r' p' heq => False.elim (prod_ne_cta r k r' p' (Choice.agent.inj heq))⟩
    · -- Consumer group step: project identically to `repairedLocalLaunch w`!
      rw [hi.ctaPC r p] at atPC
      cases hpcC : g.fC.pc (cta r p) with
      | none => simp [hpcC] at atPC
      | some curC =>
        rw [hpcC] at atPC
        cases curC with
        | ready _ => simp [liftCursorRight] at atPC
        | waiting hC tC kC =>
          simp only [liftCursorRight, Option.map_some, Option.some.injEq, Dist.Cursor.waiting.injEq] at atPC
          rcases atPC with ⟨rfl, rfl, rfl⟩
          obtain ⟨rfl, hshape⟩ := hi.ctaWaitShape r p hC tC kC hpcC
          cases hfg with
          | cons hacc havail hord hfire hrest =>
            rename_i mem pending v _
            cases hrest
            -- Transfer Fire from fU to fC, case-splitting on the 5 possible consumer emissions
            have hconsOcc : IsConsOcc (.issued (cta r p) hC) := isConsOcc_of_wait hshape
            have hfireC : ∃ memC',
                Fire (repairedLocalLaunch w) g.fC.toMachine hC memC' [] v ∧
                (∀ q, (∀ r' : Fin 2, q ≠ cntCell r'.val ∧ q ≠ gemmDoneCell r'.val) →
                      (∀ r' k' c' : Fin 2, q ≠ gemmCell r'.val k'.val c'.val) → mem.cell q = memC'.cell q) ∧
                (∀ r' : Fin 2, mem.cell (cntCell r'.val) = fU.mem.cell (cntCell r'.val) ∧
                               mem.cell (gemmDoneCell r'.val) = fU.mem.cell (gemmDoneCell r'.val)) ∧
                (∀ r' k' c' : Fin 2, mem.cell (gemmCell r'.val k'.val c'.val) = fU.mem.cell (gemmCell r'.val k'.val c'.val)) ∧
                (∀ r' k' c' : Fin 2, memC'.cell (gemmCell r'.val k'.val c'.val) = g.fC.mem.cell (gemmCell r'.val k'.val c'.val)) ∧
                (∀ r' : Fin 2, memC'.cell (gemmDoneCell r'.val) = g.fC.mem.cell (gemmDoneCell r'.val)) ∧
                (∀ a', DistState.SameLocal a' fU.mem mem) ∧
                (∀ a', DistState.SameLocal a' g.fC.mem memC') ∧
                pending = [] := by
              rcases hshape with (rfl | rfl | ⟨thr, rfl⟩) | (rfl | ⟨peer, rfl⟩)
              · -- gWaitGemm r
                cases hfire with
                | wait _ _ _ _ _ old hread hena =>
                  have hold1 : old = 1 := by simpa [Cmp.holds] using hena
                  subst hold1
                  have hreadC : g.fC.toMachine.count? (repairedLocalLaunch w).initialCount (.word (gemmDoneCell r.val)) = some 1 := by
                    simp only [Machine.count?, Config.toMachine]; rw [hi.consGemmDone r]; rfl
                  refine ⟨g.fC.mem, by simp only [gWaitGemm, SiteEvent.emission]; rw [← hi.pendingC]; exact Fire.wait (cta r p) (.word (gemmDoneCell r.val)) .eq 1 (.atomic .gpu .acquire) 1 hreadC hena,
                    fun q h1 h2 => hi.cellAgreeOther q h1 h2,
                    fun _ => ⟨rfl, rfl⟩, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ => rfl,
                    fun _ => rfl, fun _ => rfl, hi.pendingU⟩
              · -- gBumpGrid r
                cases hfire with
                | bump _ _ old hread =>
                  have hreadC : (Bump.mk (gridBar r) .add 1 (.atomic .gpu .release)).op = .add →
                      g.fC.toMachine.count? (repairedLocalLaunch w).initialCount (gridBar r) = some old := by
                    intro hop
                    have hr1 := hread hop
                    have heq := (hi.cntEq (gridBar r) trivial).symm
                    simp only [Machine.count?, Config.toMachine, gridBar] at hr1 ⊢
                    exact (congrArg some heq).trans hr1
                  refine ⟨g.fC.mem, by simp only [gBumpGrid, SiteEvent.emission]; rw [← hi.pendingC]; exact Fire.bump (cta r p) ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ old hreadC,
                    fun q h1 h2 => hi.cellAgreeOther q h1 h2,
                    fun _ => ⟨rfl, rfl⟩, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ => rfl,
                    fun _ => rfl, fun _ => rfl, hi.pendingU⟩
              · -- gWaitGrid r thr
                cases hfire with
                | wait _ _ _ _ _ old hread hena =>
                  have hreadC : g.fC.toMachine.count? (repairedLocalLaunch w).initialCount (gridBar r) = some old := by
                    have heq := (hi.cntEq (gridBar r) trivial).symm
                    simp only [Machine.count?, Config.toMachine, gridBar] at hread ⊢
                    exact (congrArg some heq).trans hread
                  refine ⟨g.fC.mem, by simp only [gWaitGrid, SiteEvent.emission]; rw [← hi.pendingC]; exact Fire.wait (cta r p) (gridBar r) .ge thr (.atomic .gpu .acquire) old hreadC hena,
                    fun q h1 h2 => hi.cellAgreeOther q h1 h2,
                    fun _ => ⟨rfl, rfl⟩, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ => rfl,
                    fun _ => rfl, fun _ => rfl, hi.pendingU⟩
              · -- gStoreTopk r
                cases hfire with
                | store _ _ _ _ =>
                  refine ⟨w.put g.fC.mem (topkDoneCell r.val) (.of .nat 1),
                    by
                      simp only [gStoreTopk, SiteEvent.emission]; rw [← hi.pendingC]
                      exact Fire.store (cta r p) (topkDoneCell r.val) (.atomic .sys .release) (.of .nat 1),
                    fun q h1 h2 => by
                      dsimp only [unifiedLaunch]
                      by_cases hq : q = topkDoneCell r.val
                      · subst hq; simp [w.read_same]
                      · simp [w.read_other _ _ _ _ hq, hi.cellAgreeOther q h1 h2],
                    fun r' => ⟨w.read_other _ _ _ _ (cntCell_ne_topkDone r' r), w.read_other _ _ _ _ (gemmDone_ne_topkDone r' r)⟩,
                    fun r' k' c' => w.read_other _ _ _ _ (gemmCell_ne_topkDone r' k' c' r),
                    fun r' k' c' => w.read_other _ _ _ _ (gemmCell_ne_topkDone r' k' c' r),
                    fun r' => w.read_other _ _ _ _ (gemmDone_ne_topkDone r' r),
                    fun a' => put_sameLocal .., fun a' => put_sameLocal ..,
                    hi.pendingU⟩
              · -- gPollTopk peer
                cases hfire with
                | wait _ _ _ _ _ old hread hena =>
                  have hcellEq : fU.mem.cell (topkDoneCell peer.val) = g.fC.mem.cell (topkDoneCell peer.val) :=
                    hi.cellAgreeOther _
                      (fun r' => ⟨cntCell_ne_topkDone r' peer |>.symm, gemmDone_ne_topkDone r' peer |>.symm⟩)
                      (fun r' k' c' => (gemmCell_ne_topkDone r' k' c' peer).symm)
                  have hreadC : g.fC.toMachine.count? (repairedLocalLaunch w).initialCount (.word (topkDoneCell peer.val)) = some old := by
                    simpa [Machine.count?, Config.toMachine, hcellEq] using hread
                  refine ⟨g.fC.mem, by simp only [gPollTopk, SiteEvent.emission]; rw [← hi.pendingC]; exact Fire.wait (cta r p) (.word (topkDoneCell peer.val)) .eq 1 (.atomic .sys .acquire) old hreadC hena,
                    fun q h1 h2 => hi.cellAgreeOther q h1 h2,
                    fun _ => ⟨rfl, rfl⟩, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ => rfl,
                    fun _ => rfl, fun _ => rfl, hi.pendingU⟩
            obtain ⟨memC', hfireC', hcellOther, hcntGdU, hgemmU, hgemmC, hgdC, hslU, hslC, hpendU⟩ := hfireC
            have hfgC : FireGroup (repairedLocalLaunch w) (cta r p) g.fC.toMachine [hC]
                ⟨memC', g.fC.history ++ [.issued (cta r p) hC], []⟩ [v] :=
              .cons hacc (fun _ q _ _ => no_inFlight_cons hi.embed q)
                (no_pendingFence_of_nil hi.pendingC hC) hfireC' (.nil _)
            have hstepC : step (repairedLocalLaunch w) g.fC (.agent (cta r p))
                { mem := memC'
                  history := g.fC.history ++ [.issued (cta r p) hC]
                  pending := []
                  pc := Function.update g.fC.pc (cta r p) (some (.ready (kC [v]))) } :=
              step.fire hpcC howned hfgC
            have hrunCNext := run_append hi.runC (.cons hstepC (.nil _))
            let isWG : Bool := @decide (hC = (gWaitGemm r).head.emission (cta r p)) (Classical.propDecidable _)
            have hbarIfWG : isWG = Bool.true → rankBarFired (g.rp r) := by
              intro hwg
              have heqH : hC = (gWaitGemm r).head.emission (cta r p) := @of_decide_eq_true _ (Classical.propDecidable _) hwg
              subst heqH
              simp only [gWaitGemm, SiteEvent.emission] at hfire
              cases hfire with
              | wait _ _ _ _ _ old hread hena =>
                have hold1 : old = 1 := by simpa [Cmp.holds] using hena
                subst hold1
                by_contra hnb
                have h0 := (hi.gemmDoneCellVal r).2 hnb
                simp only [Machine.count?, Config.toMachine] at hread
                rw [h0] at hread
                cases hread
            let fC' : Config RepPC :=
              { mem := memC'
                history := g.fC.history ++ [.issued (cta r p) hC]
                pending := []
                pc := Function.update g.fC.pc (cta r p) (some (.ready (kC [v]))) }
            let g' : UniGhost :=
              { g with
                hasWaited := fun r' p' => if r' = r ∧ p' = p ∧ isWG = Bool.true then Bool.true else g.hasWaited r' p'
                iWait := fun r' p' =>
                  if r' = r ∧ p' = p ∧ isWG = Bool.true ∧ g.hasWaited r p = Bool.false
                  then fU.history.length else g.iWait r' p'
                schedC := g.schedC ++ [.agent (cta r p)]
                fC := fC'
                idx := g.idx ++ [fU.history.length] }
            refine ⟨g',
              { runC := hrunCNext
                embed := histEmbed_append_cons hi.embed hconsOcc
                pendingU := hpendU
                pendingC := rfl
                dom := fun a' hne => by
                  by_cases ha : a' = cta r p
                  · exact .inr ⟨r, p, ha⟩
                  · dsimp only at hne; rw [Function.update_of_ne ha] at hne; exact hi.dom a' hne
                ctaPC := fun r' p' => by
                  by_cases he : r' = r ∧ p' = p
                  · rcases he with ⟨rfl, rfl⟩; dsimp only; simp [g', fC', liftCursorRight]
                  · have hne : cta r' p' ≠ cta r p := fun h => he (cta_inj' h)
                    dsimp only; simp [g', fC', Function.update_of_ne hne, hi.ctaPC r' p']
                ctaWaitShape := fun r' p' h' t' k' hpc' => by
                  by_cases he : r' = r ∧ p' = p
                  · rcases he with ⟨rfl, rfl⟩; simp [g', fC'] at hpc'
                  · have hne : cta r' p' ≠ cta r p := fun h => he (cta_inj' h)
                    simp only [g', fC', Function.update_of_ne hne] at hpc'
                    exact hi.ctaWaitShape r' p' h' t' k' hpc'
                ctaLocal := fun r' p' =>
                  sameLocal_trans (sameLocal_symm (hslU (cta r' p')))
                    (sameLocal_trans (hi.ctaLocal r' p') (hslC (cta r' p')))
                cntEq := fun c hc => by
                  simp only [Config.toMachine, Machine.trace, List.filterMap_append, List.filterMap_cons,
                    Occurrence.event?, List.filterMap_nil, g', fC']
                  exact counter_value_append_same _ _ _ _ c (hi.cntEq c hc)
                prodPC := fun r' k' => by
                  dsimp only; rw [Function.update_of_ne (prod_ne_cta r' k' r p)]; exact hi.prodPC r' k'
                prodStageLe := hi.prodStageLe
                prodLocal0 := fun r' k' hs' =>
                  blockAgree_empty_of_sameLocal (hslU (prod r' k')) (hi.prodLocal0 r' k' hs')
                prodLocal1 := fun r' k' hs' =>
                  blockAgree_empty_of_sameLocal (hslU (prod r' k')) (hi.prodLocal1 r' k' hs')
                prodLocal4 := fun r' k' hs' =>
                  (prodResetGuard_of_sameLocal (hslU (prod r' k'))).mp (hi.prodLocal4 r' k' hs')
                prodOrder := fun r' => by rw [(hcntGdU r').1]; exact hi.prodOrder r'
                gemmWritten := fun r' k' hge => by
                  obtain ⟨hval', hlt, hget⟩ := hi.gemmWritten r' k' hge
                  exact ⟨fun c => (hgemmU r' k' c).trans (hval' c),
                         by simp [g']; omega, by rw [List.getElem?_append_left hlt]; exact hget⟩
                cntRec := fun r' k' hge => by
                  obtain ⟨h1', h2', h3'⟩ := hi.cntRec r' k' hge
                  exact ⟨h1', by simp [g']; omega, by rw [List.getElem?_append_left h2']; exact h3'⟩
                barRec := fun r' k1 hl hge => by
                  obtain ⟨h1', h2', h3'⟩ := hi.barRec r' k1 hl hge
                  exact ⟨h1', by simp [g']; omega, by rw [List.getElem?_append_left h2']; exact h3'⟩
                rstRec := fun r' k1 hl hge => by
                  obtain ⟨h1', h2', h3'⟩ := hi.rstRec r' k1 hl hge
                  exact ⟨h1', by simp [g']; omega, by rw [List.getElem?_append_left h2']; exact h3'⟩
                cntCellOnly := fun r' j x hj hacc => by
                  by_cases hlt : j < fU.history.length
                  · rw [List.getElem?_append_left hlt] at hj; exact hi.cntCellOnly r' j x hj hacc
                  · have hjeq : j = fU.history.length := by
                      have hlen : j < fU.history.length + 1 := by
                        by_contra hge
                        rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                      omega
                    subst hjeq
                    rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                    subst hj
                    rcases hacc with ⟨ak, m, hacc⟩
                    rcases hshape with (rfl | rfl | ⟨thr, rfl⟩) | (rfl | ⟨peer, rfl⟩)
                    · simp [Occurrence.access, gWaitGemm, SiteEvent.emission, Event.accesses] at hacc
                      exact False.elim (cntCell_ne_gemmDone r' r hacc.2.1)
                    · simp [Occurrence.access, gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses, gridBar] at hacc
                    · simp [Occurrence.access, gWaitGrid, SiteEvent.emission, Event.accesses, gridBar] at hacc
                    · simp [Occurrence.access, gStoreTopk, SiteEvent.emission, Event.accesses] at hacc
                      exact False.elim (cntCell_ne_topkDone r' r hacc.2.1)
                    · simp [Occurrence.access, gPollTopk, SiteEvent.emission, Event.accesses] at hacc
                      exact False.elim (cntCell_ne_topkDone r' peer hacc.2.1)
                gemmDoneCellVal := fun r' => by rw [(hcntGdU r').2]; exact hi.gemmDoneCellVal r'
                gemmDoneOnly := fun r' j x hj hacc => by
                  by_cases hlt : j < fU.history.length
                  · rw [List.getElem?_append_left hlt] at hj; exact hi.gemmDoneOnly r' j x hj hacc
                  · have hjeq : j = fU.history.length := by
                      have hlen : j < fU.history.length + 1 := by
                        by_contra hge
                        rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                      omega
                    subst hjeq
                    rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                    subst hj
                    rcases hacc with ⟨ak, m, hacc, hwr⟩
                    rcases hshape with (rfl | rfl | ⟨thr, rfl⟩) | (rfl | ⟨peer, rfl⟩)
                    · simp [Occurrence.access, gWaitGemm, SiteEvent.emission, Event.accesses] at hacc
                      rcases hacc with ⟨rfl, _⟩; cases hwr
                    · simp [Occurrence.access, gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses, gridBar] at hacc
                    · simp [Occurrence.access, gWaitGrid, SiteEvent.emission, Event.accesses, gridBar] at hacc
                    · simp [Occurrence.access, gStoreTopk, SiteEvent.emission, Event.accesses] at hacc
                      exact False.elim (gemmDone_ne_topkDone r' r hacc.2.1)
                    · simp [Occurrence.access, gPollTopk, SiteEvent.emission, Event.accesses] at hacc
                      exact False.elim (gemmDone_ne_topkDone r' peer hacc.2.1)
                gemmCellOnly := fun r' k' c' j x hj hacc => by
                  by_cases hlt : j < fU.history.length
                  · rw [List.getElem?_append_left hlt] at hj
                    rcases hi.gemmCellOnly r' k' c' j x hj hacc with h1 | ⟨p', hw', hlt', hpr, hnw⟩
                    · exact .inl h1
                    · right
                      have hneCase : ¬ (r' = r ∧ p' = p ∧ isWG = Bool.true ∧ g.hasWaited r p = Bool.false) := by
                        rintro ⟨rfl, rfl, _, hf⟩; rw [hw'] at hf; cases hf
                      exact ⟨p', by simp [g', hw'], by simp [g', hneCase, hlt'], hpr, hnw⟩
                  · have hjeq : j = fU.history.length := by
                      have hlen : j < fU.history.length + 1 := by
                        by_contra hge
                        rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hge)] at hj; cases hj
                      omega
                    subst hjeq
                    rw [List.getElem?_append_right (Nat.le_refl _)] at hj
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hj
                    subst hj
                    rcases hacc with ⟨ak, m, hacc⟩
                    rcases hshape with (rfl | rfl | ⟨thr, rfl⟩) | (rfl | ⟨peer, rfl⟩)
                    · simp [Occurrence.access, gWaitGemm, SiteEvent.emission, Event.accesses] at hacc
                      exact False.elim (gemmCell_ne_gemmDone r' k' c' r hacc.2.1)
                    · simp [Occurrence.access, gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses, gridBar] at hacc
                    · simp [Occurrence.access, gWaitGrid, SiteEvent.emission, Event.accesses, gridBar] at hacc
                    · simp [Occurrence.access, gStoreTopk, SiteEvent.emission, Event.accesses] at hacc
                      exact False.elim (gemmCell_ne_topkDone r' k' c' r hacc.2.1)
                    · simp [Occurrence.access, gPollTopk, SiteEvent.emission, Event.accesses] at hacc
                      exact False.elim (gemmCell_ne_topkDone r' k' c' peer hacc.2.1)
                waitGate := fun r' p' => by
                  by_cases he : r' = r ∧ p' = p
                  · rcases he with ⟨hr, hp⟩; subst r'; subst p'
                    by_cases hwg : isWG = Bool.true
                    · have hbar := hbarIfWG hwg
                      have heqH : hC = (gWaitGemm r).head.emission (cta r p) := @of_decide_eq_true _ (Classical.propDecidable _) hwg
                      by_cases hw0 : g.hasWaited r p = Bool.true
                      · obtain ⟨hbar', hltB, hltL, hget⟩ := (hi.waitGate r p).2 hw0
                        exact ⟨fun h => by simp [g', hwg] at h,
                               fun _ => ⟨hbar', by simp [g', hwg, hw0, hltB], by simp [g', hwg, hw0]; omega,
                                         by simp [g', hwg, hw0, List.getElem?_append_left hltL, hget]⟩⟩
                      · have hw0F : g.hasWaited r p = Bool.false := Bool.eq_false_iff.mpr hw0
                        rcases hbar with ⟨k1, hl, hst1⟩
                        have hltB : (g.rp r).iBar < fU.history.length := (hi.barRec r k1 hl hst1).2.1
                        exact ⟨fun h => by simp [g', hwg] at h,
                               fun _ => ⟨⟨k1, hl, hst1⟩, by simp [g', hwg, hw0F, hltB], by simp [g', hwg, hw0F],
                                         by simp [g', hwg, hw0F, heqH]⟩⟩
                    · have hwgF : isWG = Bool.false := Bool.eq_false_iff.mpr hwg
                      have halready : g.hasWaited r p = Bool.true := by
                        by_cases hw : g.hasWaited r p = Bool.true
                        · exact hw
                        · have hwF : g.hasWaited r p = Bool.false := Bool.eq_false_iff.mpr hw
                          rcases (hi.waitGate r p).1 hwF with hst | hnone | ⟨_, hwt⟩
                          · rw [hpcC] at hst; cases hst
                          · rw [hpcC] at hnone; cases hnone
                          · rw [hpcC] at hwt
                            simp only [Option.some.injEq, Dist.Cursor.waiting.injEq] at hwt
                            have : isWG = Bool.true := by
                              simp only [isWG]; exact @decide_eq_true _ (Classical.propDecidable _) hwt.1
                            rw [this] at hwgF; cases hwgF
                      obtain ⟨hbar, hltB, hltL, hget⟩ := (hi.waitGate r p).2 halready
                      exact ⟨fun h => by simp [g', hwgF, halready] at h,
                             fun _ => ⟨hbar, by simp [g', hwgF, hltB], by simp [g', hwgF]; omega,
                                       by simp [g', hwgF, List.getElem?_append_left hltL, hget]⟩⟩
                  · have hne : cta r' p' ≠ cta r p := fun h => he (cta_inj' h)
                    have hne1 : ¬ (r' = r ∧ p' = p ∧ isWG = Bool.true) := fun h => he ⟨h.1, h.2.1⟩
                    have hne2 : ¬ (r' = r ∧ p' = p ∧ isWG = Bool.true ∧ g.hasWaited r p = Bool.false) := fun h => he ⟨h.1, h.2.1⟩
                    refine ⟨fun hf => ?_, fun hw => ?_⟩
                    · simp only [g', fC', Function.update_of_ne hne]
                      exact (hi.waitGate r' p').1 (by simpa [g', hne1] using hf)
                    · obtain ⟨hbar, hltB, hltL, hget⟩ := (hi.waitGate r' p').2 (by simpa [g', hne1] using hw)
                      exact ⟨hbar, by simp [g', hne2, hltB], by simp [g', hne2]; omega,
                             by simp [g', hne2, List.getElem?_append_left hltL, hget]⟩
                consGemm := fun r' k' c' => (hgemmC r' k' c').trans (hi.consGemm r' k' c')
                consGemmDone := fun r' => (hgdC r').trans (hi.consGemmDone r')
                cellAgreeOther := hcellOther },
              fun r' p' heq => by
                obtain ⟨rfl, rfl⟩ := cta_inj' (Choice.agent.inj heq); exact hstepC⟩

private theorem uniInv_of_run {persistent : Bool} {inp : Inputs} {w : CellWrites}
    {init : DistState} (hv : UnifiedValidInit init)
    {sched : Schedule} {fU : Config UnifiedPC}
    (run : Run (unifiedLaunch persistent inp w) ((unifiedLaunch persistent inp w).initial init) sched fU) :
    ∃ g, UniInv persistent inp w init fU g := by
  have go : ∀ {s f : Config UnifiedPC} {sc : Schedule},
      Run (unifiedLaunch persistent inp w) s sc f →
      (∃ g, UniInv persistent inp w init s g) →
      ∃ g', UniInv persistent inp w init f g' := by
    intro s f sc hrun
    induction hrun with
    | nil _ => exact id
    | cons hst _ ih =>
      rintro ⟨g, hi⟩
      obtain ⟨g', hi', _⟩ := uniInv_step hi hst
      exact ih ⟨g', hi'⟩
  exact go run ⟨initUniGhost inp w init, uniInv_init persistent inp w hv⟩

/-- Zero-`CountingEdge` data-race freedom for `unifiedLaunch persistent inp w`:
- consumer–consumer pairs lift directly from `repairedLocal_drf` via `hb_lift`;
- producer–producer pairs on `cntCell r` are ordered by the repaired GPU `acq_rel`
  `SyncEdge` (`iCnt r k0 → iCnt r k1`) plus program order (`iCnt r k1 → iRst r`);
- producer–consumer pairs on `gemmCell r k c` are ordered by producer program order,
  repaired GPU `acq_rel` `SyncEdge` on `cntCell r` (when `k = firstIdx`), SYS release /
  GPU acquire `SyncEdge` on `gemmDoneCell r` (`iBar r → iWait r p`), and consumer PO. -/
theorem unified_drf (persistent : Bool) (inp : Inputs) (w : CellWrites)
    {init : DistState} (hv : UnifiedValidInit init) :
    DRF (unifiedLaunch persistent inp w) init := by
  intro sched fU run
  obtain ⟨g, hi⟩ := uniInv_of_run hv run
  intro hRace
  rcases hRace with ⟨i, j, x, y, p, kx, ky, mx, my, hij, hxi, hyj, hax, hay, hconf, hna, hnhb⟩
  -- Helper for PO edge
  have mkPO : ∀ {u v : Nat} {a : Agent} {xu xv : Occurrence},
      u < v → fU.history[u]? = some xu → fU.history[v]? = some xv →
      xu.program? = some a → xv.program? = some a →
      HB (unifiedLaunch persistent inp w) fU.history p u v := by
    intro u v a xu xv huv h1 h2 hp1 hp2
    exact .single ⟨xu, xv, h1, h2, huv, .inl ⟨a, hp1, hp2⟩⟩
  -- Helper for GPU acq_rel SyncEdge on cntCell r (first → last)
  have mkCntSync : ∀ (r k0 k1 : Fin 2), k0 ≠ k1 →
      (g.rp r).firstIdx = some k0 → (g.rp r).lastIdx = some k1 →
      ((g.rp r).stage k0 = 2 ∨ (g.rp r).stage k0 = 6) →
      (3 ≤ (g.rp r).stage k1 ∧ (g.rp r).stage k1 ≤ 6) →
      (g.rp r).iCnt k0 < (g.rp r).iCnt k1 →
      HB (unifiedLaunch persistent inp w) fU.history p ((g.rp r).iCnt k0) ((g.rp r).iCnt k1) := by
    intro r k0 k1 hne hf hl hst0 hst1 hlt
    have hc0 := hi.cntRec r k0 (by rcases hst0 with h | h <;> omega)
    have hc1 := hi.cntRec r k1 (by omega)
    refine .single ⟨_, _, hc0.2.2, hc1.2.2, hlt, .inr (.inr (.inr (.inl ?_)))⟩
    refine ⟨(prod r k0, ((gProdCounter r).head.emission (prod r k0)).event),
            (prod r k1, ((gProdCounter r).head.emission (prod r k1)).event),
            .word (cntCell r.val), .atomic .gpu .acqRel, rfl, rfl,
            by simp [gProdCounter, SiteEvent.emission, Event.releaseOf?, AccessKind.writes], ⟨hlt, ?_, by simp [Counter.IsBarrier]⟩, ?_⟩
    · intro u z hu1 hu2 huz
      intro ak m hacc _
      rcases hi.cntCellOnly r u z huz ⟨ak, m, hacc⟩ with ⟨k', hge', rfl⟩ | ⟨k1', hl', hst1', rfl⟩
      · have : k' = k0 ∨ k' = k1 := fin2_eq_or_eq hne
        rcases this with rfl | rfl <;> omega
      · cases Option.some.inj (hl'.symm.trans hl)
        have hbar := hi.barRec r k1 hl (by omega)
        have hrst := hi.rstRec r k1 hl hst1'
        omega
    · refine ⟨.word (cntCell r.val), .atomic .gpu .acqRel, .atomic .gpu .acqRel,
        by simp [gProdCounter, SiteEvent.emission, Event.releaseOf?, AccessKind.writes],
        by simp [gProdCounter, SiteEvent.emission, Event.acquireOf?, AccessKind.reads], ?_⟩
      simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, prod, Agent.rankOf]
  -- Helper for SYS release → GPU acquire SyncEdge on gemmDoneCell r (iBar r → iWait r p')
  have mkBarSync : ∀ (r k1 p' : Fin 2),
      (g.rp r).lastIdx = some k1 → 5 ≤ (g.rp r).stage k1 →
      g.hasWaited r p' = Bool.true →
      HB (unifiedLaunch persistent inp w) fU.history p (g.rp r).iBar (g.iWait r p') := by
    intro r k1 p' hl hst1 hw
    have hbar := hi.barRec r k1 hl hst1
    have hwt := (hi.waitGate r p').2 hw
    refine .single ⟨_, _, hbar.2.2, hwt.2.2.2, hwt.2.1, .inr (.inr (.inr (.inl ?_)))⟩
    refine ⟨(prod r k1, ((gProdBarrier r).head.emission (prod r k1)).event),
            (cta r p', ((gWaitGemm r).head.emission (cta r p')).event),
            .word (gemmDoneCell r.val), .atomic .sys .release, rfl, rfl,
            by simp [gProdBarrier, SiteEvent.emission, Event.releaseOf?, AccessKind.writes], ⟨hwt.2.1, ?_, by simp [Counter.IsBarrier]⟩, ?_⟩
    · intro u z hu1 hu2 huz ak m hacc hwr
      obtain ⟨k1', hl', hst1', rfl⟩ := hi.gemmDoneOnly r u z huz ⟨ak, m, hacc, hwr⟩
      omega
    · refine ⟨.word (gemmDoneCell r.val), .atomic .sys .release, .atomic .gpu .acquire,
        by simp [gProdBarrier, SiteEvent.emission, Event.releaseOf?, AccessKind.writes],
        by simp [gWaitGemm, SiteEvent.emission, Event.acquireOf?, AccessKind.reads], ?_⟩
      simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, prod, cta, Agent.rankOf]
  -- Classify i and j via HistEmbed!
  rcases hi.embed.compl i x hxi with ⟨iC, hiC, rfl⟩ | hpx <;>
  rcases hi.embed.compl j y hyj with ⟨jC, hjC, rfl⟩ | hpy
  · -- Case 1: Consumer vs Consumer -> lift repairedLocal_drf!
    have hijC : iC < jC := (histEmbed_idx_lt_iff hi.embed hiC hjC).mp hij
    have hiLen : iC < g.fC.history.length := by rw [← hi.embed.len]; exact hiC
    have hjLen : jC < g.fC.history.length := by rw [← hi.embed.len]; exact hjC
    have hxiC : g.fC.history[iC]? = some x := (hi.embed.agree iC hiLen).symm.trans hxi
    have hyjC : g.fC.history[jC]? = some y := (hi.embed.agree jC hjLen).symm.trans hyj
    have hnoRaceC := repairedLocal_drf w (consInit_validInit hv) g.schedC g.fC hi.runC
    apply hnoRaceC
    refine ⟨iC, jC, x, y, p, kx, ky, mx, my, hijC, hxiC, hyjC, hax, hay, hconf, hna, fun hhbC => ?_⟩
    obtain ⟨_, _, hhbU⟩ := hb_lift (persistent := persistent) (inp := inp) hi.embed hhbC
    exact hnhb hhbU
  · -- Case 2: Consumer i, Producer j (i < j): impossible for any conflicting address!
    rcases hpy with ⟨r, k, (rfl | rfl | rfl) | (rfl | rfl)⟩
    · -- Producer writes gemmCell r k 0..1 at j = iSeg r k, so i < iSeg r k; consumer can only read gemmCell after iWait > iBar > iCnt > iSeg!
      obtain ⟨rfl, rfl, hmemY⟩ := occ_access_segment_empty_reads hay
      simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hmemY
      rcases hmemY with rfl | rfl
      · rcases hi.gemmCellOnly r k 0 g.idx[iC] x hxi ⟨kx, mx, hax⟩ with ⟨_, heqSeg⟩ | ⟨p', hw, hltW, _, _⟩
        · have hiC' : iC < g.fC.history.length := by rw [← hi.embed.len]; exact hiC
          have hcons := hi.embed.cons iC x ((hi.embed.agree iC hiC').symm.trans hxi)
          have hseg := (hi.gemmWritten r k (by omega)).2.2
          rw [← heqSeg, hxi] at hseg; cases Option.some.inj hseg
          rcases hcons with ⟨r', p', hpr, _⟩; simp [Occurrence.program?] at hpr
          exact False.elim (prod_ne_cta r k r' p' hpr)
        · rcases hi.gemmCellOnly r k 0 j _ hyj ⟨.store, .plain, by simp [Occurrence.access]⟩ with ⟨hge, hjSeg⟩ | ⟨_, _, _, hpr, _⟩
          · obtain ⟨⟨k1, hl, hst1⟩, hltB, _, _⟩ := (hi.waitGate r p').2 hw
            have hbar := hi.barRec r k1 hl hst1
            rcases hi.prodOrder r with ⟨_, hnone, _⟩ | ⟨_, _, hnone, _⟩ | ⟨k0, k1', hne, _, hl', hst0, _, hltCnt, _⟩
            · rw [hl] at hnone; cases hnone
            · rw [hl] at hnone; cases hnone
            · cases Option.some.inj (hl'.symm.trans hl)
              by_cases hk : k = k1
              · subst hk; have hc := hi.cntRec r k (by omega); omega
              · have hk0 : k = k0 := (fin2_eq_or_eq hne).resolve_right hk
                subst k; have hc0 := hi.cntRec r k0 (by rcases hst0 with h | h <;> omega); omega
          · simp [Occurrence.program?] at hpr
            exact False.elim (prod_ne_cta r k r _ hpr)
      · rcases hi.gemmCellOnly r k 1 g.idx[iC] x hxi ⟨kx, mx, hax⟩ with ⟨_, heqSeg⟩ | ⟨p', hw, hltW, _, _⟩
        · have hiC' : iC < g.fC.history.length := by rw [← hi.embed.len]; exact hiC
          have hcons := hi.embed.cons iC x ((hi.embed.agree iC hiC').symm.trans hxi)
          have hseg := (hi.gemmWritten r k (by omega)).2.2
          rw [← heqSeg, hxi] at hseg; cases Option.some.inj hseg
          rcases hcons with ⟨r', p', hpr, _⟩; simp [Occurrence.program?] at hpr
          exact False.elim (prod_ne_cta r k r' p' hpr)
        · rcases hi.gemmCellOnly r k 1 j _ hyj ⟨.store, .plain, by simp [Occurrence.access]⟩ with ⟨hge, hjSeg⟩ | ⟨_, _, _, hpr, _⟩
          · obtain ⟨⟨k1, hl, hst1⟩, hltB, _, _⟩ := (hi.waitGate r p').2 hw
            have hbar := hi.barRec r k1 hl hst1
            rcases hi.prodOrder r with ⟨_, hnone, _⟩ | ⟨_, _, hnone, _⟩ | ⟨k0, k1', hne, _, hl', hst0, _, hltCnt, _⟩
            · rw [hl] at hnone; cases hnone
            · rw [hl] at hnone; cases hnone
            · cases Option.some.inj (hl'.symm.trans hl)
              by_cases hk : k = k1
              · subst hk; have hc := hi.cntRec r k (by omega); omega
              · have hk0 : k = k0 := (fin2_eq_or_eq hne).resolve_right hk
                subst k; have hc0 := hi.cntRec r k0 (by rcases hst0 with h | h <;> omega); omega
          · simp [Occurrence.program?] at hpr
            exact False.elim (prod_ne_cta r k r _ hpr)
    · exact False.elim (occ_access_segment_empty_reads hay).2.2
    · -- Producer writes cntCell r: consumer never accesses cntCell r!
      obtain ⟨rfl, rfl, hmemY⟩ := occ_access_segment_empty_reads hay
      simp only [Set.mem_singleton_iff] at hmemY
      rcases hmemY with rfl
      · have hiC' : iC < g.fC.history.length := by rw [← hi.embed.len]; exact hiC
        rcases hi.embed.cons iC x ((hi.embed.agree iC hiC').symm.trans hxi) with ⟨r', p', hpr, _⟩
        rcases hi.cntCellOnly r g.idx[iC] x hxi ⟨kx, mx, hax⟩ with ⟨k', hge', heq⟩ | ⟨k1, hl', hst', heq⟩
        · have hget := (hi.cntRec r k' hge').2.2
          rw [← heq, hxi] at hget; cases Option.some.inj hget
          simp [Occurrence.program?] at hpr; exact False.elim (prod_ne_cta r k' r' p' hpr)
        · have hget := (hi.rstRec r k1 hl' hst').2.2
          rw [← heq, hxi] at hget; cases Option.some.inj hget
          simp [Occurrence.program?] at hpr; exact False.elim (prod_ne_cta r k1 r' p' hpr)
    · -- Producer counter RMW on cntCell r: consumer never accesses cntCell r!
      simp only [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hay
      rcases hay with ⟨rfl, rfl, rfl⟩
      have hiC' : iC < g.fC.history.length := by rw [← hi.embed.len]; exact hiC
      rcases hi.embed.cons iC x ((hi.embed.agree iC hiC').symm.trans hxi) with ⟨r', p', hpr, _⟩
      rcases hi.cntCellOnly r g.idx[iC] x hxi ⟨kx, mx, hax⟩ with ⟨k', hge', heq⟩ | ⟨k1, hl', hst', heq⟩
      · have hget := (hi.cntRec r k' hge').2.2
        rw [← heq, hxi] at hget; cases Option.some.inj hget
        simp [Occurrence.program?] at hpr; exact False.elim (prod_ne_cta r k' r' p' hpr)
      · have hget := (hi.rstRec r k1 hl' hst').2.2
        rw [← heq, hxi] at hget; cases Option.some.inj hget
        simp [Occurrence.program?] at hpr; exact False.elim (prod_ne_cta r k1 r' p' hpr)
    · -- Producer barrier RMW on gemmDoneCell r: consumer only accesses gemmDoneCell via GPU acquire on rank r!
      simp only [Occurrence.access, gProdBarrier, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hay
      rcases hay with ⟨rfl, rfl, rfl⟩
      have hiC' : iC < g.fC.history.length := by rw [← hi.embed.len]; exact hiC
      have hcons := hi.embed.cons iC x ((hi.embed.agree iC hiC').symm.trans hxi)
      rcases hcons with ⟨_, _, _, _, _, hgd, _⟩
      obtain ⟨rfl, hrank⟩ := hgd r kx mx hax
      exact hna (by
        simp only [Mode.AtomicFor, Scope.covers]
        refine ⟨?_, trivial⟩
        rw [hrank]; simp [Occurrence.owner, gProdBarrier, SiteEvent.emission, prod, Agent.rankOf])
  · -- Case 3: Producer i, Consumer j (i < j)
    rcases hpx with ⟨r, k, (rfl | rfl | rfl) | (rfl | rfl)⟩
    · -- Producer writes gemmCell r k 0..1 at i, consumer reads gemmCell at j!
      obtain ⟨rfl, rfl, hmemX⟩ := occ_access_segment_empty_reads hax
      simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hmemX
      rcases hmemX with rfl | rfl
      · rcases hi.gemmCellOnly r k 0 i _ hxi ⟨.store, .plain, by simp [Occurrence.access]⟩ with ⟨hgeI, hiSeg⟩ | ⟨_, _, _, hpr, _⟩
        · rcases hi.gemmCellOnly r k 0 g.idx[jC] y hyj ⟨ky, my, hay⟩ with ⟨hgeJ, hjSeg⟩ | ⟨p', hw, hltW, hprY, _⟩
          · omega
          · obtain ⟨⟨k1, hl, hst1⟩, hltB, hltL, hgetW⟩ := (hi.waitGate r p').2 hw
            have hbar := hi.barRec r k1 hl hst1
            have hpoC := mkPO hltW hgetW hyj rfl hprY
            have hsyncBar := mkBarSync r k1 p' hl hst1 hw
            rcases hi.prodOrder r with ⟨_, hnone, _⟩ | ⟨_, _, hnone, _⟩ | ⟨k0, k1', hne, hf, hl', hst0, hst1', hltCnt, _⟩
            · rw [hl] at hnone; cases hnone
            · rw [hl] at hnone; cases hnone
            · cases Option.some.inj (hl'.symm.trans hl)
              by_cases hk : k = k1
              · subst hk
                have hc1 := hi.cntRec r k (by omega)
                have hpo1 := mkPO (by rw [hiSeg]; exact hc1.1) hxi hc1.2.2 rfl rfl
                have hpo2 := mkPO hbar.1 hc1.2.2 hbar.2.2 rfl rfl
                exact hnhb (hpo1.trans (hpo2.trans (hsyncBar.trans hpoC)))
              · have hk0 : k = k0 := (fin2_eq_or_eq hne).resolve_right hk
                subst k
                have hc0 := hi.cntRec r k0 (by rcases hst0 with h | h <;> omega)
                have hc1 := hi.cntRec r k1 (by omega)
                have hpo0 := mkPO (by rw [hiSeg]; exact hc0.1) hxi hc0.2.2 rfl rfl
                have hsyncCnt := mkCntSync r k0 k1 hne hf hl hst0 hst1' hltCnt
                have hpo1 := mkPO hbar.1 hc1.2.2 hbar.2.2 rfl rfl
                exact hnhb (hpo0.trans (hsyncCnt.trans (hpo1.trans (hsyncBar.trans hpoC))))
        · simp [Occurrence.program?] at hpr; exact False.elim (prod_ne_cta r k r _ hpr)
      · rcases hi.gemmCellOnly r k 1 i _ hxi ⟨.store, .plain, by simp [Occurrence.access]⟩ with ⟨hgeI, hiSeg⟩ | ⟨_, _, _, hpr, _⟩
        · rcases hi.gemmCellOnly r k 1 g.idx[jC] y hyj ⟨ky, my, hay⟩ with ⟨hgeJ, hjSeg⟩ | ⟨p', hw, hltW, hprY, _⟩
          · omega
          · obtain ⟨⟨k1, hl, hst1⟩, hltB, hltL, hgetW⟩ := (hi.waitGate r p').2 hw
            have hbar := hi.barRec r k1 hl hst1
            have hpoC := mkPO hltW hgetW hyj rfl hprY
            have hsyncBar := mkBarSync r k1 p' hl hst1 hw
            rcases hi.prodOrder r with ⟨_, hnone, _⟩ | ⟨_, _, hnone, _⟩ | ⟨k0, k1', hne, hf, hl', hst0, hst1', hltCnt, _⟩
            · rw [hl] at hnone; cases hnone
            · rw [hl] at hnone; cases hnone
            · cases Option.some.inj (hl'.symm.trans hl)
              by_cases hk : k = k1
              · subst hk
                have hc1 := hi.cntRec r k (by omega)
                have hpo1 := mkPO (by rw [hiSeg]; exact hc1.1) hxi hc1.2.2 rfl rfl
                have hpo2 := mkPO hbar.1 hc1.2.2 hbar.2.2 rfl rfl
                exact hnhb (hpo1.trans (hpo2.trans (hsyncBar.trans hpoC)))
              · have hk0 : k = k0 := (fin2_eq_or_eq hne).resolve_right hk
                subst k
                have hc0 := hi.cntRec r k0 (by rcases hst0 with h | h <;> omega)
                have hc1 := hi.cntRec r k1 (by omega)
                have hpo0 := mkPO (by rw [hiSeg]; exact hc0.1) hxi hc0.2.2 rfl rfl
                have hsyncCnt := mkCntSync r k0 k1 hne hf hl hst0 hst1' hltCnt
                have hpo1 := mkPO hbar.1 hc1.2.2 hbar.2.2 rfl rfl
                exact hnhb (hpo0.trans (hsyncCnt.trans (hpo1.trans (hsyncBar.trans hpoC))))
        · simp [Occurrence.program?] at hpr; exact False.elim (prod_ne_cta r k r _ hpr)
    · exact False.elim (occ_access_segment_empty_reads hax).2.2
    · -- Producer writes cntCell r: consumer never accesses cntCell r
      obtain ⟨rfl, rfl, hmemX⟩ := occ_access_segment_empty_reads hax
      simp only [Set.mem_singleton_iff] at hmemX
      rcases hmemX with rfl
      · have hjC' : jC < g.fC.history.length := by rw [← hi.embed.len]; exact hjC
        rcases hi.embed.cons jC y ((hi.embed.agree jC hjC').symm.trans hyj) with ⟨r', p', hpr, _⟩
        rcases hi.cntCellOnly r g.idx[jC] y hyj ⟨ky, my, hay⟩ with ⟨k', hge', heq⟩ | ⟨k1, hl', hst', heq⟩
        · have hget := (hi.cntRec r k' hge').2.2
          rw [← heq, hyj] at hget; cases Option.some.inj hget
          simp [Occurrence.program?] at hpr; exact False.elim (prod_ne_cta r k' r' p' hpr)
        · have hget := (hi.rstRec r k1 hl' hst').2.2
          rw [← heq, hyj] at hget; cases Option.some.inj hget
          simp [Occurrence.program?] at hpr; exact False.elim (prod_ne_cta r k1 r' p' hpr)
    · -- Producer counter RMW on cntCell r: consumer never accesses cntCell r
      simp only [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hax
      rcases hax with ⟨rfl, rfl, rfl⟩
      have hjC' : jC < g.fC.history.length := by rw [← hi.embed.len]; exact hjC
      rcases hi.embed.cons jC y ((hi.embed.agree jC hjC').symm.trans hyj) with ⟨r', p', hpr, _⟩
      rcases hi.cntCellOnly r g.idx[jC] y hyj ⟨ky, my, hay⟩ with ⟨k', hge', heq⟩ | ⟨k1, hl', hst', heq⟩
      · have hget := (hi.cntRec r k' hge').2.2
        rw [← heq, hyj] at hget; cases Option.some.inj hget
        simp [Occurrence.program?] at hpr; exact False.elim (prod_ne_cta r k' r' p' hpr)
      · have hget := (hi.rstRec r k1 hl' hst').2.2
        rw [← heq, hyj] at hget; cases Option.some.inj hget
        simp [Occurrence.program?] at hpr; exact False.elim (prod_ne_cta r k1 r' p' hpr)
    · -- Producer barrier RMW on gemmDoneCell r: consumer only accesses gemmDoneCell via GPU acquire on rank r!
      simp only [Occurrence.access, gProdBarrier, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hax
      rcases hax with ⟨rfl, rfl, rfl⟩
      have hjC' : jC < g.fC.history.length := by rw [← hi.embed.len]; exact hjC
      have hcons := hi.embed.cons jC y ((hi.embed.agree jC hjC').symm.trans hyj)
      rcases hcons with ⟨_, _, _, _, _, hgd, _⟩
      obtain ⟨rfl, hrank⟩ := hgd r ky my hay
      exact hna (by
        simp only [Mode.AtomicFor, Scope.covers]
        refine ⟨trivial, ?_⟩
        rw [hrank]; simp [Occurrence.owner, gProdBarrier, SiteEvent.emission, prod, Agent.rankOf])
  · -- Case 4: Producer i, Producer j (i < j)
    rcases hpx with ⟨r1, k1, (rfl | rfl | rfl) | (rfl | rfl)⟩ <;>
    rcases hpy with ⟨r2, k2, (rfl | rfl | rfl) | (rfl | rfl)⟩
    · -- Both gemmCell writes: unique (r, k) per gemmCell, so i = j = iSeg r k, contradicting i < j!
      obtain ⟨rfl, rfl, hmemX⟩ := occ_access_segment_empty_reads hax
      obtain ⟨rfl, rfl, hmemY⟩ := occ_access_segment_empty_reads hay
      simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hmemX hmemY
      rcases hmemX with rfl | rfl
      · rcases hmemY with h | h
        · obtain ⟨rfl, rfl, _⟩ := gemmCell_inj (c1 := 0) (c2 := 0) h
          exact hnhb (mkPO hij hxi hyj rfl rfl)
        · obtain ⟨_, _, h01⟩ := gemmCell_inj (c1 := 0) (c2 := 1) h; cases h01
      · rcases hmemY with h | h
        · obtain ⟨_, _, h10⟩ := gemmCell_inj (c1 := 1) (c2 := 0) h; cases h10
        · obtain ⟨rfl, rfl, _⟩ := gemmCell_inj (c1 := 1) (c2 := 1) h
          exact hnhb (mkPO hij hxi hyj rfl rfl)
    · exact False.elim (occ_access_segment_empty_reads hay).2.2
    · obtain ⟨rfl, rfl, hmemX⟩ := occ_access_segment_empty_reads hax
      obtain ⟨rfl, rfl, hmemY⟩ := occ_access_segment_empty_reads hay
      simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hmemX hmemY
      rcases hmemX with rfl | rfl
      · exact False.elim (cntCell_ne_gemmCell r2 r1 k1 0 hmemY.symm)
      · exact False.elim (cntCell_ne_gemmCell r2 r1 k1 1 hmemY.symm)
    · obtain ⟨rfl, rfl, hmemX⟩ := occ_access_segment_empty_reads hax
      simp only [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hay
      rcases hay with ⟨_, rfl, _⟩
      simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hmemX
      rcases hmemX with h | h
      · exact False.elim (cntCell_ne_gemmCell r2 r1 k1 0 h)
      · exact False.elim (cntCell_ne_gemmCell r2 r1 k1 1 h)
    · obtain ⟨rfl, rfl, hmemX⟩ := occ_access_segment_empty_reads hax
      simp only [Occurrence.access, gProdBarrier, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hay
      rcases hay with ⟨_, rfl, _⟩
      simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hmemX
      rcases hmemX with h | h
      · exact False.elim (gemmCell_ne_gemmDone r1 k1 0 r2 h.symm)
      · exact False.elim (gemmCell_ne_gemmDone r1 k1 1 r2 h.symm)
    · exact False.elim (occ_access_segment_empty_reads hax).2.2
    · exact False.elim (occ_access_segment_empty_reads hax).2.2
    · exact False.elim (occ_access_segment_empty_reads hax).2.2
    · exact False.elim (occ_access_segment_empty_reads hax).2.2
    · exact False.elim (occ_access_segment_empty_reads hax).2.2
    · obtain ⟨rfl, rfl, hmemX⟩ := occ_access_segment_empty_reads hax
      obtain ⟨rfl, rfl, hmemY⟩ := occ_access_segment_empty_reads hay
      simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hmemX hmemY
      rcases hmemX with rfl
      rcases hmemY with h | h
      · exact False.elim (cntCell_ne_gemmCell r1 r2 k2 0 h)
      · exact False.elim (cntCell_ne_gemmCell r1 r2 k2 1 h)
    · exact False.elim (occ_access_segment_empty_reads hay).2.2
    · -- Both plain reset on cntCell: at most one reset per rank (same actor -> PO!)
      obtain ⟨rfl, rfl, hmemX⟩ := occ_access_segment_empty_reads hax
      obtain ⟨rfl, rfl, hmemY⟩ := occ_access_segment_empty_reads hay
      simp only [Set.mem_singleton_iff] at hmemX hmemY
      rcases hmemX with rfl
      have hr := cntCell_inj hmemY; subst hr
      rcases hi.cntCellOnly r1 i _ hxi ⟨.store, .plain, by simp [Occurrence.access]⟩ with ⟨k', hge', hiC'⟩ | ⟨k1', hl1, hst1, hiR1⟩
      · have hget := (hi.cntRec r1 k' hge').2.2; rw [← hiC', hxi] at hget; cases hget
      · rcases hi.cntCellOnly r1 j _ hyj ⟨.store, .plain, by simp [Occurrence.access]⟩ with ⟨k', hge', hjC'⟩ | ⟨k2', hl2, hst2, hjR2⟩
        · have hget := (hi.cntRec r1 k' hge').2.2; rw [← hjC', hyj] at hget; cases hget
        · omega
    · -- Reset at i, counter RMW at j: impossible since iRst > iBar > iCnt k1 > iCnt k0!
      obtain ⟨rfl, rfl, hmemX⟩ := occ_access_segment_empty_reads hax
      simp only [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hay
      rcases hay with ⟨_, rfl, _⟩
      simp only [Set.mem_singleton_iff] at hmemX
      have hr := cntCell_inj hmemX; subst hr
      rcases hi.cntCellOnly r2 i _ hxi ⟨.store, .plain, by simp [Occurrence.access]⟩ with ⟨k', hge', hiC'⟩ | ⟨k1', hl1, hst1, hiR1⟩
      · have hget := (hi.cntRec r2 k' hge').2.2; rw [← hiC', hxi] at hget; cases hget
      · rcases hi.cntCellOnly r2 j _ hyj ⟨.update, .atomic .gpu .acqRel, by simp [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses]⟩ with ⟨k', hge', hjC'⟩ | ⟨k2', hl2, hst2, hjR2⟩
        · have hbar := hi.barRec r2 k1' hl1 (by omega)
          have hrst := hi.rstRec r2 k1' hl1 hst1
          rcases hi.prodOrder r2 with ⟨_, hnone, _⟩ | ⟨_, _, hnone, _⟩ | ⟨k0, k1'', hne, _, hl'', hst0, _, hltCnt, _⟩
          · rw [hl1] at hnone; cases hnone
          · rw [hl1] at hnone; cases hnone
          · cases Option.some.inj (hl''.symm.trans hl1)
            by_cases hk' : k' = k1'
            · subst hk'; omega
            · have hk0 : k' = k0 := (fin2_eq_or_eq hne).resolve_right hk'
              subst hk0; omega
        · omega
    · obtain ⟨rfl, rfl, hmemX⟩ := occ_access_segment_empty_reads hax
      simp only [Occurrence.access, gProdBarrier, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hay
      rcases hay with ⟨_, rfl, _⟩
      simp only [Set.mem_singleton_iff] at hmemX
      exact False.elim (cntCell_ne_gemmDone r1 r2 hmemX.symm)
    · obtain ⟨rfl, rfl, hmemY⟩ := occ_access_segment_empty_reads hay
      simp only [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hax
      rcases hax with ⟨_, rfl, _⟩
      simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hmemY
      rcases hmemY with h | h
      · exact False.elim (cntCell_ne_gemmCell r1 r2 k2 0 h)
      · exact False.elim (cntCell_ne_gemmCell r1 r2 k2 1 h)
    · exact False.elim (occ_access_segment_empty_reads hay).2.2
    · -- Counter RMW at i, reset at j on cntCell r1:
      -- If k1 = k2 (last CTA): PO!
      -- If k1 ≠ k2 (first CTA → last CTA): repaired GPU acq_rel SyncEdge (iCnt k0 → iCnt k1) + PO (iCnt k1 → iRst)!
      obtain ⟨rfl, rfl, hmemY⟩ := occ_access_segment_empty_reads hay
      simp only [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hax
      rcases hax with ⟨_, rfl, _⟩
      simp only [Set.mem_singleton_iff] at hmemY
      have hr := cntCell_inj hmemY; subst hr
      by_cases hk : k1 = k2
      · subst hk; exact hnhb (mkPO hij hxi hyj rfl rfl)
      · rcases hi.cntCellOnly r1 j _ hyj ⟨.store, .plain, by simp [Occurrence.access]⟩ with ⟨k', hge', hjC'⟩ | ⟨kLast, hl, hstLast, hjR⟩
        · have hget := (hi.cntRec r1 k' hge').2.2; rw [← hjC', hyj] at hget; cases hget
        · have hkLast : kLast = k2 := by
            have hget := (hi.rstRec r1 kLast hl hstLast).2.2
            rw [← hjR, hyj] at hget
            exact (prod_inj (congrArg Occurrence.owner (Option.some.inj hget))).2.symm
          subst kLast
          rcases hi.prodOrder r1 with ⟨_, hnone, _⟩ | ⟨_, _, hnone, _⟩ | ⟨k0, k1', hne, hf, hl', hst0, hst1', hltCnt, _⟩
          · rw [hl] at hnone; cases hnone
          · rw [hl] at hnone; cases hnone
          · have hk1Eq : k1' = k2 := Option.some.inj (hl'.symm.trans hl)
            subst k1'
            have hk0 : k1 = k0 := (fin2_eq_or_eq hne).resolve_right hk
            subst k1
            rcases hi.cntCellOnly r1 i _ hxi ⟨.update, .atomic .gpu .acqRel, by simp [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses]⟩ with ⟨k', hge', hiC'⟩ | ⟨k'', hl'', hst'', hiR''⟩
            · have hk' : k' = k0 := by
                have hget := (hi.cntRec r1 k' hge').2.2
                rw [← hiC', hxi] at hget
                exact (prod_inj (congrArg Occurrence.owner (Option.some.inj hget))).2.symm
              subst k'
              have hsync := mkCntSync r1 k0 k2 hne hf hl hst0 hst1' hltCnt
              have hc2 := hi.cntRec r1 k2 (by omega)
              have hbar := hi.barRec r1 k2 hl (by omega)
              have hrst := hi.rstRec r1 k2 hl hstLast
              have hpo := mkPO (by rw [hjR]; exact Nat.lt_trans hbar.1 hrst.1) hc2.2.2 hyj rfl rfl
              rw [hiC'] at hnhb
              exact hnhb (hsync.trans hpo)
            · have hget := (hi.rstRec r1 k'' hl'' hst'').2.2; rw [← hiR'', hxi] at hget; cases hget
    · -- Both atomic counter RMWs on same cntCell -> same rank -> AtomicFor contradicts hna!
      simp only [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hax hay
      rcases hax with ⟨rfl, rfl, rfl⟩; rcases hay with ⟨_, hcell, rfl⟩
      have hr := cntCell_inj hcell; subst hr
      exact hna (by simp [Mode.AtomicFor, Scope.covers, Occurrence.owner, gProdCounter, SiteEvent.emission, prod, Agent.rankOf])
    · simp only [Occurrence.access, gProdCounter, gProdBarrier, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hax hay
      rcases hax with ⟨_, rfl, _⟩; rcases hay with ⟨_, hcell, _⟩
      exact False.elim (cntCell_ne_gemmDone r1 r2 hcell)
    · obtain ⟨rfl, rfl, hmemY⟩ := occ_access_segment_empty_reads hay
      simp only [Occurrence.access, gProdBarrier, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hax
      rcases hax with ⟨_, rfl, _⟩
      simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hmemY
      rcases hmemY with h | h
      · exact False.elim (gemmCell_ne_gemmDone r2 k2 0 r1 h.symm)
      · exact False.elim (gemmCell_ne_gemmDone r2 k2 1 r1 h.symm)
    · exact False.elim (occ_access_segment_empty_reads hay).2.2
    · obtain ⟨rfl, rfl, hmemY⟩ := occ_access_segment_empty_reads hay
      simp only [Occurrence.access, gProdBarrier, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hax
      rcases hax with ⟨_, rfl, _⟩
      simp only [Set.mem_singleton_iff] at hmemY
      exact False.elim (cntCell_ne_gemmDone r2 r1 hmemY.symm)
    · simp only [Occurrence.access, gProdBarrier, gProdCounter, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hax hay
      rcases hax with ⟨_, rfl, _⟩; rcases hay with ⟨_, hcell, _⟩
      exact False.elim (cntCell_ne_gemmDone r2 r1 hcell.symm)
    · simp only [Occurrence.access, gProdBarrier, SiteEvent.emission, Event.accesses,
        List.mem_singleton, Prod.mk.injEq] at hax hay
      rcases hax with ⟨rfl, rfl, rfl⟩; rcases hay with ⟨_, _, rfl⟩
      exact hna (by simp [Mode.AtomicFor, Scope.covers, Occurrence.owner])

/-- Helper: every unfinished producer `(r, k)` at a `UniInv` state has an enabled step. -/
private theorem prod_step_of_uniInv {persistent : Bool} {inp : Inputs} {w : CellWrites}
    {init : DistState} {fU : Config UnifiedPC} {g : UniGhost}
    (hi : UniInv persistent inp w init fU g) (r k : Fin 2) (h : (g.rp r).stage k < 6) :
    ∃ u, step (unifiedLaunch persistent inp w) fU (.agent (prod r k)) u := by
  have hpc := hi.prodPC r k
  match hs : (g.rp r).stage k with
  | 0 =>
    rw [hs] at hpc
    obtain ⟨s', hrun, hr, hw, _⟩ := prod_seg_counter_exec persistent inp r k fU.mem (hi.prodLocal0 r k hs)
    refine ⟨_, step.segment hpc rfl (by rw [unifiedLaunch_program_prod]; rfl) (fun q hq => ?_)
      (by simpa [unifiedLaunch_program_prod, liftLeft] using hrun)⟩
    simp only [unifiedLaunch_program_prod, liftLeft, hr, hw, Set.empty_union, Set.mem_insert_iff,
      Set.mem_singleton_iff] at hq
    refine ⟨?_, no_inFlight_of_embed hi.embed q⟩
    rcases hq with rfl | rfl <;> simp [AccessibleAt, Accessible, gemmCell, prod, Agent.rankOf]
  | 1 =>
    rw [hs] at hpc
    have hacc : ((gProdCounter r).head.emission (prod r k)).event.AccessibleBy isSymm (prod r k) := by
      simp only [gProdCounter, SiteEvent.emission, Event.AccessibleBy, Event.accesses,
        List.mem_singleton, Prod.mk.injEq]
      rintro _ _ _ ⟨rfl, rfl, rfl⟩
      simp [AccessibleAt, Accessible, isSymm, cntCell, prod, Agent.rankOf]
    have hfire : Fire (unifiedLaunch persistent inp w) fU.toMachine
        ((gProdCounter r).head.emission (prod r k))
        (w.put fU.mem (cntCell r.val) ((AtomicOp.add .nat 1).apply (fU.mem.cell (cntCell r.val))))
        [] (some (fU.mem.cell (cntCell r.val))) := by
      simp only [gProdCounter, SiteEvent.emission]; rw [← hi.pendingU]
      exact Fire.update (prod r k) (cntCell r.val) (.atomic .gpu .acqRel) (AtomicOp.add .nat 1).apply
    exact ⟨_, step.fire hpc
      (fun x hx => by simp at hx; subst hx; simp [gProdCounter, SiteEvent.emission, prod, Agent.within, Agent.cta?])
      (.cons hacc (fun _ q _ _ => no_inFlight_of_embed hi.embed q)
        (no_pendingFence_of_nil hi.pendingU _) hfire (.nil _))⟩
  | 2 =>
    rw [hs] at hpc
    have hag := hi.prodLocal1 r k (.inr (.inl hs))
    have hg0 : ProdGuard (fU.mem.view (prod r k)) := by
      have h0 := prodGuard_initRegs (prodInitBlock k) rfl
      have hpres := stepStmts_pureAssignGuardPres prodCut0_guardPres (prodAfterCut0Block_step k)
      have hr : (prodAfterCut0Block k).regs = (fU.mem.view (prod r k)).regs := hag.2.1
      rcases h0 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
      exact ⟨⟨by rw [← hr, hpres .int [] "group_id" (.inl rfl)]; exact h1a,
              fun dt' sh' hne => by rw [← hr, hpres dt' sh' "group_id" (.inl rfl)]; exact h1b dt' sh' hne⟩,
             ⟨by rw [← hr, hpres .int [] "num_block_m" (.inr (.inl rfl))]; exact h2a,
              fun dt' sh' hne => by rw [← hr, hpres dt' sh' "num_block_m" (.inr (.inl rfl))]; exact h2b dt' sh' hne⟩,
             ⟨by rw [← hr, hpres .int [] "tiles_n_this_group" (.inr (.inr rfl))]; exact h3a,
              fun dt' sh' hne => by rw [← hr, hpres dt' sh' "tiles_n_this_group" (.inr (.inr rfl))]; exact h3b dt' sh' hne⟩⟩
    obtain ⟨s', hrun, hr, hw, _⟩ := prod_seg_afterFirst_exec persistent inp r k fU.mem hg0
    exact ⟨_, step.segment hpc rfl (by rw [unifiedLaunch_program_prod]; rfl)
      (fun q hq => by simp [unifiedLaunch_program_prod, liftLeft, hr, hw] at hq)
      (by simpa [unifiedLaunch_program_prod, liftLeft] using hrun)⟩
  | 3 =>
    rw [hs] at hpc
    obtain ⟨s', hrun, hr, hw, _⟩ := prod_seg_afterLast_exec persistent inp r k fU.mem (hi.prodLocal1 r k (.inr (.inr hs)))
    exact ⟨_, step.segment hpc rfl (by rw [unifiedLaunch_program_prod]; rfl)
      (fun q hq => by simp [unifiedLaunch_program_prod, liftLeft, hr, hw] at hq)
      (by simpa [unifiedLaunch_program_prod, liftLeft] using hrun)⟩
  | 4 =>
    rw [hs] at hpc
    have hacc : ((gProdBarrier r).head.emission (prod r k)).event.AccessibleBy isSymm (prod r k) := by
      simp only [gProdBarrier, SiteEvent.emission, Event.AccessibleBy, Event.accesses,
        List.mem_singleton, Prod.mk.injEq]
      rintro _ _ _ ⟨rfl, rfl, rfl⟩
      simp [AccessibleAt, Accessible, isSymm, gemmDoneCell, prod, Agent.rankOf]
    have hfire : Fire (unifiedLaunch persistent inp w) fU.toMachine
        ((gProdBarrier r).head.emission (prod r k))
        (w.put fU.mem (gemmDoneCell r.val) ((AtomicOp.add .nat 1).apply (fU.mem.cell (gemmDoneCell r.val))))
        [] (some (fU.mem.cell (gemmDoneCell r.val))) := by
      simp only [gProdBarrier, SiteEvent.emission]; rw [← hi.pendingU]
      exact Fire.update (prod r k) (gemmDoneCell r.val) (.atomic .sys .release) (AtomicOp.add .nat 1).apply
    exact ⟨_, step.fire hpc
      (fun x hx => by simp at hx; subst hx; simp [gProdBarrier, SiteEvent.emission, prod, Agent.within, Agent.cta?])
      (.cons hacc (fun _ q _ _ => no_inFlight_of_embed hi.embed q)
        (no_pendingFence_of_nil hi.pendingU _) hfire (.nil _))⟩
  | 5 =>
    rw [hs] at hpc
    obtain ⟨s', hrun, hr, hw, _⟩ := prod_seg_reset_exec persistent inp r k fU.mem (hi.prodLocal4 r k (.inr hs))
    refine ⟨_, step.segment hpc rfl (by rw [unifiedLaunch_program_prod]; rfl) (fun q hq => ?_)
      (by simpa [unifiedLaunch_program_prod, liftLeft] using hrun)⟩
    simp only [unifiedLaunch_program_prod, liftLeft, hr, hw, Set.empty_union, Set.mem_singleton_iff] at hq
    subst hq
    exact ⟨by simp [AccessibleAt, Accessible, cntCell, prod, Agent.rankOf], no_inFlight_of_embed hi.embed _⟩
  | n + 6 => omega

/-- Helper: lift an enabled consumer step from `g.fC` to `fU` whenever `rankBarFired` holds
on the stepping consumer's rank (or the step is not waiting on `gWaitGemm`). -/
private theorem lift_cons_step {persistent : Bool} {inp : Inputs} {w : CellWrites}
    {init : DistState} {fU : Config UnifiedPC} {g : UniGhost}
    (hi : UniInv persistent inp w init fU g) {r p : Fin 2} {fC' : Config RepPC}
    (hstepC : step (repairedLocalLaunch w) g.fC (.agent (cta r p)) fC')
    (hreadyBar : rankBarFired (g.rp r) ∨
      ∀ kcont, g.fC.pc (cta r p) ≠ some (.waiting ((gWaitGemm r).head.emission (cta r p)) [] kcont)) :
    ∃ fU', step (unifiedLaunch persistent inp w) fU (.agent (cta r p)) fU' := by
  cases hstepC with
  | segment atPC hcode hown haccC hrunC =>
    rename_i rpc segC sC'
    subst hcode
    have hpcU : fU.pc (cta r p) = some (.ready (.inr rpc)) := by
      rw [hi.ctaPC r p, atPC]; rfl
    have hagR := cons_agreesOn_reads hi atPC
    have hfs := (repairedLocal_sound w).footprints (cta r p) rpc
    have hownA : (((repairedLocalLaunch w).program (cta r p)).segment rpc).agent = cta r p := hown
    have hloc : DistState.SameLocal (((repairedLocalLaunch w).program (cta r p)).segment rpc).agent fU.mem g.fC.mem :=
      hownA.symm ▸ hi.ctaLocal r p
    obtain ⟨hrEq, hwEq, _⟩ := hfs.reads_determine fU.mem g.fC.mem hagR hloc
    have hagRSym : DistState.AgreesOn ((((repairedLocalLaunch w).program (cta r p)).segment rpc).reads g.fC.mem) g.fC.mem fU.mem := by
      rw [hrEq]; exact fun q hq => (hagR q hq).symm
    obtain ⟨_, _, hdet⟩ := hfs.reads_determine g.fC.mem fU.mem hagRSym (sameLocal_symm hloc)
    obtain ⟨sU', hrunU', _, _⟩ := hdet sC' hrunC
    exact ⟨_, step.segment hpcU rfl (by simpa [unifiedLaunch_program_cta, liftRight] using hown)
      (fun q hq => by
        have hqC : q ∈ (((repairedLocalLaunch w).program (cta r p)).segment rpc).reads g.fC.mem ∪
            (((repairedLocalLaunch w).program (cta r p)).segment rpc).writes g.fC.mem := by
          rw [hrEq, hwEq]; simpa [unifiedLaunch_program_cta, liftRight] using hq
        exact ⟨(haccC q hqC).1, no_inFlight_of_embed hi.embed q⟩)
      (by simpa [unifiedLaunch_program_cta, liftRight] using hrunU')⟩
  | fire atPC howned hfgC =>
    rename_i hC tC kC midC vsC
    obtain ⟨rfl, hshape⟩ := hi.ctaWaitShape r p hC tC kC atPC
    have hpcU : fU.pc (cta r p) = some (.waiting hC [] (fun vs => .inr (kC vs))) := by
      rw [hi.ctaPC r p, atPC]; rfl
    cases hfgC with
    | cons hacc _ _ hfireC hrestC =>
      cases hrestC
      have hfireU : ∃ memU' vU, Fire (unifiedLaunch persistent inp w) fU.toMachine hC memU' [] vU := by
        rcases hshape with (rfl | rfl | ⟨thr, rfl⟩) | (rfl | ⟨peer, rfl⟩)
        · cases hfireC with
          | wait _ _ _ _ _ old _ hena =>
            have hold1 : old = 1 := by simpa [Cmp.holds] using hena
            subst hold1
            have hbar : rankBarFired (g.rp r) := by
              rcases hreadyBar with h | h
              · exact h
              · exact False.elim (h kC atPC)
            have hgd1 := (hi.gemmDoneCellVal r).1 hbar
            have hreadU : fU.toMachine.count? (unifiedLaunch persistent inp w).initialCount (.word (gemmDoneCell r.val)) = some 1 := by
              simp only [Machine.count?, Config.toMachine]; rw [hgd1]; rfl
            exact ⟨fU.mem, some (.of .nat 1), by
              simp only [gWaitGemm, SiteEvent.emission]; rw [← hi.pendingU]
              exact Fire.wait (cta r p) (.word (gemmDoneCell r.val)) .eq 1 (.atomic .gpu .acquire) 1 hreadU hena⟩
        · cases hfireC with
          | bump _ _ old hreadC =>
            have hreadU : (Bump.mk (gridBar r) .add 1 (.atomic .gpu .release)).op = .add →
                fU.toMachine.count? (unifiedLaunch persistent inp w).initialCount (gridBar r) = some old := by
              intro hop
              have hr1 := hreadC hop
              have heq := hi.cntEq (gridBar r) trivial
              simp only [Machine.count?, Config.toMachine, gridBar] at hr1 ⊢
              exact (congrArg some heq).trans hr1
            exact ⟨_, _, by
              simp only [gBumpGrid, SiteEvent.emission]; rw [← hi.pendingU]
              exact Fire.bump (cta r p) ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ old hreadU⟩
        · cases hfireC with
          | wait _ _ _ _ _ old hreadC hena =>
            have hreadU : fU.toMachine.count? (unifiedLaunch persistent inp w).initialCount (gridBar r) = some old := by
              have heq := hi.cntEq (gridBar r) trivial
              simp only [Machine.count?, Config.toMachine, gridBar] at hreadC ⊢
              exact (congrArg some heq).trans hreadC
            exact ⟨_, _, by
              simp only [gWaitGrid, SiteEvent.emission]; rw [← hi.pendingU]
              exact Fire.wait (cta r p) (gridBar r) .ge thr (.atomic .gpu .acquire) old hreadU hena⟩
        · cases hfireC with
          | store _ _ _ _ =>
            exact ⟨_, _, by
              simp only [gStoreTopk, SiteEvent.emission]; rw [← hi.pendingU]
              exact Fire.store (cta r p) (topkDoneCell r.val) (.atomic .sys .release) (.of .nat 1)⟩
        · cases hfireC with
          | wait _ _ _ _ _ old hreadC hena =>
            have hcellEq : fU.mem.cell (topkDoneCell peer.val) = g.fC.mem.cell (topkDoneCell peer.val) :=
              hi.cellAgreeOther _
                (fun r' => ⟨cntCell_ne_topkDone r' peer |>.symm, gemmDone_ne_topkDone r' peer |>.symm⟩)
                (fun r' k' c' => (gemmCell_ne_topkDone r' k' c' peer).symm)
            have hreadU : fU.toMachine.count? (unifiedLaunch persistent inp w).initialCount (.word (topkDoneCell peer.val)) = some old := by
              simpa [Machine.count?, Config.toMachine, hcellEq] using hreadC
            exact ⟨_, _, by
              simp only [gPollTopk, SiteEvent.emission]; rw [← hi.pendingU]
              exact Fire.wait (cta r p) (.word (topkDoneCell peer.val)) .eq 1 (.atomic .sys .acquire) old hreadU hena⟩
      obtain ⟨memU', vU, hfireU'⟩ := hfireU
      exact ⟨_, step.fire hpcU howned
        (.cons hacc (fun _ q _ _ => no_inFlight_of_embed hi.embed q)
          (no_pendingFence_of_nil hi.pendingU _) hfireU' (.nil _))⟩

/-- Fault freedom for `unifiedLaunch persistent inp w`. -/
theorem unified_no_fault (persistent : Bool) (inp : Inputs) (w : CellWrites)
    {init : DistState} (hv : UnifiedValidInit init) :
    ∀ sched final, Run (unifiedLaunch persistent inp w) ((unifiedLaunch persistent inp w).initial init) sched final →
      ¬ Fault (unifiedLaunch persistent inp w) final := by
  intro sched fU run hfault
  obtain ⟨g, hi⟩ := uniInv_of_run hv run
  rcases hfault with ⟨a, cur, atPC, hno, hwhy⟩ | ⟨o, ho, _⟩
  · rcases hi.dom a (by simp [atPC]) with ⟨r, k, rfl⟩ | ⟨r, p, rfl⟩
    · -- Producer cursor: every non-none cursor has stage < 6 and therefore an enabled step!
      have hlt : (g.rp r).stage k < 6 := by
        have hle := hi.prodStageLe r k
        by_contra hge
        have heq : (g.rp r).stage k = 6 := by omega
        rw [hi.prodPC r k, heq] at atPC; simp [prodCursorAtStage] at atPC
      exact hno (prod_step_of_uniInv hi r k hlt)
    · -- Consumer cursor: either blocked wait on gemmDoneCell = 0, or lifted from repairedLocal_no_fault!
      rw [hi.ctaPC r p] at atPC
      cases hpcC : g.fC.pc (cta r p) with
      | none => simp [hpcC] at atPC
      | some curC =>
        rw [hpcC] at atPC
        simp only [Option.map_some, Option.some.injEq] at atPC
        subst atPC
        cases curC with
        | ready rpc =>
          -- If consumer is ready, repairedLocal_no_fault guarantees a step in fC, which lifts to fU!
          have hnfC := repairedLocal_no_fault w (consInit_validInit hv) g.schedC g.fC hi.runC
          have hstepC : ∃ u, step (repairedLocalLaunch w) g.fC (.agent (cta r p)) u := by
            by_contra hnoC
            exact hnfC (.inl ⟨cta r p, .ready rpc, hpcC, hnoC, trivial⟩)
          obtain ⟨fC', hfC'⟩ := hstepC
          exact hno (lift_cons_step hi hfC' (.inr fun _ h => by rw [hpcC] at h; cases h))
        | waiting hC tC kC =>
          obtain ⟨rfl, hshape⟩ := hi.ctaWaitShape r p hC tC kC hpcC
          by_cases hwg : hC = (gWaitGemm r).head.emission (cta r p) ∧ ¬ rankBarFired (g.rp r)
          · -- Blocked waiting on gemmDoneCell r == 1 while gemmDoneCell r = 0: valid BlockedGroup!
            rcases hwg with ⟨rfl, hnb⟩
            have h0 := (hi.gemmDoneCellVal r).2 hnb
            apply hwhy
            refine ⟨fun x hx => by simp at hx; subst hx; simp [gWaitGemm, SiteEvent.emission, cta, Agent.within, Agent.cta?],
                    [], (gWaitGemm r).head.emission (cta r p), [], fU.toMachine, [], rfl, .nil _, ?_⟩
            refine ⟨by
                      simp only [gWaitGemm, SiteEvent.emission, Event.AccessibleBy, Event.accesses,
                        List.mem_singleton, Prod.mk.injEq]
                      rintro _ _ _ ⟨rfl, rfl, rfl⟩
                      simp [AccessibleAt, Accessible, isSymm, gemmDoneCell, cta, Agent.rankOf],
                    fun _ q _ _ => no_inFlight_of_embed hi.embed q,
                    .inr ⟨.word (gemmDoneCell r.val), .eq, 1, .atomic .gpu .acquire, 0, rfl, rfl,
                          by simp only [Machine.count?, Config.toMachine]; rw [h0]; rfl, by simp [Cmp.holds]⟩⟩
          · -- Otherwise either bar fired or not gWaitGemm: if fC can step, lift it; else BlockedGroup transfers!
            have hreadyBar : rankBarFired (g.rp r) ∨
                ∀ kcont, g.fC.pc (cta r p) ≠ some (.waiting ((gWaitGemm r).head.emission (cta r p)) [] kcont) := by
              by_cases hb : rankBarFired (g.rp r)
              · exact .inl hb
              · right; intro kcont heq
                rw [hpcC] at heq
                simp only [Option.some.injEq, Dist.Cursor.waiting.injEq] at heq
                exact hwg ⟨heq.1, hb⟩
            by_cases hexC : ∃ u, step (repairedLocalLaunch w) g.fC (.agent (cta r p)) u
            · obtain ⟨fC', hfC'⟩ := hexC
              exact hno (lift_cons_step hi hfC' hreadyBar)
            · have hnfC := repairedLocal_no_fault w (consInit_validInit hv) g.schedC g.fC hi.runC
              have hblkC : (∀ x ∈ [hC], x.actor.within (cta r p)) ∧ BlockedGroup (repairedLocalLaunch w) (cta r p) g.fC.toMachine [hC] := by
                by_contra hnbC
                exact hnfC (.inl ⟨cta r p, .waiting hC [] kC, hpcC, hexC, hnbC⟩)
              apply hwhy
              refine ⟨hblkC.1, [], hC, [], fU.toMachine, [], rfl, .nil _, ?_⟩
              rcases hblkC.2 with ⟨pre, x, post, mid, vs, hsplit, hfg0, hbm⟩
              have hpreNil : pre = [] ∧ x = hC ∧ post = [] := by
                cases pre with
                | nil => simp only [List.nil_append, List.cons.injEq] at hsplit; exact ⟨rfl, hsplit.1.symm, hsplit.2.symm⟩
                | cons _ pre' => simp at hsplit
              rcases hpreNil with ⟨rfl, rfl, rfl⟩
              cases hfg0
              rcases hbm with ⟨hacc, _, hpf | ⟨c, cmp, n, m, actual, hdata, hev, hcnt, hnh⟩⟩
              · exact False.elim (no_pendingFence_of_nil hi.pendingC x hpf)
              · refine ⟨hacc, fun _ q _ _ => no_inFlight_of_embed hi.embed q,
                        .inr ⟨c, cmp, n, m, actual, hdata, hev, ?_, hnh⟩⟩
                rcases hshape with (rfl | rfl | ⟨thr, rfl⟩) | (rfl | ⟨peer, rfl⟩)
                · simp [gWaitGemm, SiteEvent.emission] at hev
                  rcases hev with ⟨rfl, rfl, rfl, rfl⟩
                  have hbar : rankBarFired (g.rp r) := by
                    rcases hreadyBar with h | h
                    · exact h
                    · exact False.elim (h kC hpcC)
                  have hgd1 := (hi.gemmDoneCellVal r).1 hbar
                  have hgdC := hi.consGemmDone r
                  simp only [Machine.count?, Config.toMachine] at hcnt ⊢
                  rw [hgdC] at hcnt; rw [hgd1]; exact hcnt
                · simp [gBumpGrid, SiteEvent.emission] at hev
                · simp [gWaitGrid, SiteEvent.emission] at hev
                  rcases hev with ⟨rfl, rfl, rfl, rfl⟩
                  have heq := hi.cntEq (gridBar r) trivial
                  simp only [Machine.count?, Config.toMachine, gridBar] at hcnt ⊢
                  exact (congrArg some heq).trans hcnt
                · simp [gStoreTopk, SiteEvent.emission] at hev
                · simp [gPollTopk, SiteEvent.emission] at hev
                  rcases hev with ⟨rfl, rfl, rfl, rfl⟩
                  have hcellEq := hi.cellAgreeOther (topkDoneCell peer.val)
                    (fun r' => ⟨(cntCell_ne_topkDone r' peer).symm, (gemmDone_ne_topkDone r' peer).symm⟩)
                    (fun r' k' c' => (gemmCell_ne_topkDone r' k' c' peer).symm)
                  simpa [Machine.count?, Config.toMachine, hcellEq] using hcnt
  · rw [hi.pendingU] at ho; cases ho

/-- Combined safety (`DRF` + `¬ Fault`) for `unifiedLaunch persistent inp w`. -/
theorem unified_safe (persistent : Bool) (inp : Inputs) (w : CellWrites)
    {init : DistState} (hv : UnifiedValidInit init) :
    Safe (unifiedLaunch persistent inp w) init :=
  ⟨unified_sound persistent inp w, unified_drf persistent inp w hv, unified_no_fault persistent inp w hv⟩

/-- Remaining producer steps measure: strictly decreases on every producer step. -/
private def prodRemSteps (g : UniGhost) : Nat :=
  (6 - (g.rp 0).stage 0) + (6 - (g.rp 0).stage 1) +
  (6 - (g.rp 1).stage 0) + (6 - (g.rp 1).stage 1)

/-- Stepping an unfinished producer `(r, k)` strictly decreases `prodRemSteps`. -/
private theorem prod_step_decreases {persistent : Bool} {inp : Inputs} {w : CellWrites}
    {init : DistState} {fU : Config UnifiedPC} {g : UniGhost}
    (hi : UniInv persistent inp w init fU g) (r k : Fin 2) (h : (g.rp r).stage k < 6) :
    ∃ fU' g', step (unifiedLaunch persistent inp w) fU (.agent (prod r k)) fU' ∧
      UniInv persistent inp w init fU' g' ∧ prodRemSteps g' < prodRemSteps g := by
  obtain ⟨fU', hstep⟩ := prod_step_of_uniInv hi r k h
  obtain ⟨g', hi', _⟩ := uniInv_step hi hstep
  have hlt : prodRemSteps g' < prodRemSteps g := by
    -- Inspect how stage changes on step by prod r k: other producers' PCs unchanged so their stages unchanged,
    -- while prod r k advances strictly!
    have hother : ∀ r' k' : Fin 2, ¬ (r' = r ∧ k' = k) → (g'.rp r').stage k' = (g.rp r').stage k' := by
      intro r' k' hne
      have hpcEq : fU'.pc (prod r' k') = fU.pc (prod r' k') := by
        cases hstep with
        | segment _ _ _ _ _ => exact Function.update_of_ne (fun he => hne (prod_inj he)) ..
        | fire _ _ _ => exact Function.update_of_ne (fun he => hne (prod_inj he)) ..
      rw [hi'.prodPC r' k', hi.prodPC r' k'] at hpcEq
      have hle1 := hi'.prodStageLe r' k'
      have hle2 := hi.prodStageLe r' k'
      match hs1 : (g'.rp r').stage k', hs2 : (g.rp r').stage k' with
      | 0, 0 | 1, 1 | 2, 2 | 3, 3 | 4, 4 | 5, 5 | 6, 6 => rfl
      | 0, 1 | 0, 2 | 0, 3 | 0, 4 | 0, 5 | 0, 6
      | 1, 0 | 1, 2 | 1, 3 | 1, 4 | 1, 5 | 1, 6
      | 2, 0 | 2, 1 | 2, 3 | 2, 4 | 2, 5 | 2, 6
      | 3, 0 | 3, 1 | 3, 2 | 3, 4 | 3, 5 | 3, 6
      | 4, 0 | 4, 1 | 4, 2 | 4, 3 | 4, 5 | 4, 6
      | 5, 0 | 5, 1 | 5, 2 | 5, 3 | 5, 4 | 5, 6
      | 6, 0 | 6, 1 | 6, 2 | 6, 3 | 6, 4 | 6, 5 =>
        rw [hs1, hs2] at hpcEq; simp [prodCursorAtStage, gProdCounter, gProdBarrier, SiteEvent.emission] at hpcEq
      | _ + 7, _ | _, _ + 7 => omega
    have hinc : (g.rp r).stage k < (g'.rp r).stage k := by
      have hpc1 := hi.prodPC r k
      have hpc2 := hi'.prodPC r k
      have hle' := hi'.prodStageLe r k
      cases hstep with
      | segment atPC hcode _ _ hrunSeg =>
        rename_i pc _ _
        subst hcode
        rw [hpc1] at atPC
        simp only [Function.update_self] at hpc2
        rw [unifiedLaunch_program_prod] at hrunSeg
        match hs : (g.rp r).stage k with
        | 0 =>
          rw [hs] at atPC; simp [prodCursorAtStage] at atPC; subst atPC
          have hg0 : ProdPcGuard k .counter (fU.mem.view (prod r k)) :=
            prodGuard_initRegs _ (hi.prodLocal0 r k hs).2.1.symm
          have hnx := prodProgram_next_of_guard persistent inp r k .counter fU.mem hg0
          simp only [unifiedLaunch_program_prod, liftLeft, hnx, Next.cursor] at hpc2
          match hs' : (g'.rp r).stage k with
          | 1 => omega
          | 0 | 2 | 3 | 4 | 5 | _ + 6 => rw [hs'] at hpc2; simp [prodCursorAtStage, gProdCounter, gProdBarrier, SiteEvent.emission] at hpc2
        | 2 =>
          rw [hs] at atPC; simp [prodCursorAtStage] at atPC; subst atPC
          have hag := hi.prodLocal1 r k (.inr (.inl hs))
          have hg0 : ProdPcGuard k .afterFirst (fU.mem.view (prod r k)) := by
            have h0 := prodGuard_initRegs (prodInitBlock k) rfl
            have hpres := stepStmts_pureAssignGuardPres prodCut0_guardPres (prodAfterCut0Block_step k)
            have hr : (prodAfterCut0Block k).regs = (fU.mem.view (prod r k)).regs := hag.2.1
            rcases h0 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
            exact ⟨⟨by rw [← hr, hpres .int [] "group_id" (.inl rfl)]; exact h1a,
                    fun dt' sh' hne => by rw [← hr, hpres dt' sh' "group_id" (.inl rfl)]; exact h1b dt' sh' hne⟩,
                   ⟨by rw [← hr, hpres .int [] "num_block_m" (.inr (.inl rfl))]; exact h2a,
                    fun dt' sh' hne => by rw [← hr, hpres dt' sh' "num_block_m" (.inr (.inl rfl))]; exact h2b dt' sh' hne⟩,
                   ⟨by rw [← hr, hpres .int [] "tiles_n_this_group" (.inr (.inr rfl))]; exact h3a,
                    fun dt' sh' hne => by rw [← hr, hpres dt' sh' "tiles_n_this_group" (.inr (.inr rfl))]; exact h3b dt' sh' hne⟩⟩
          have hnx := prodProgram_next_of_guard persistent inp r k .afterFirst fU.mem hg0
          simp only [unifiedLaunch_program_prod, liftLeft, hnx, Next.cursor] at hpc2
          match hs' : (g'.rp r).stage k with
          | 6 => omega
          | 0 | 1 | 2 | 3 | 4 | 5 => rw [hs'] at hpc2; simp [prodCursorAtStage] at hpc2
          | _ + 7 => omega
        | 3 =>
          rw [hs] at atPC; simp [prodCursorAtStage] at atPC; subst atPC
          have hag := hi.prodLocal1 r k (.inr (.inr hs))
          have hg0 : ProdPcGuard k .afterLast (fU.mem.view (prod r k)) := by
            have h0 := prodGuard_initRegs (prodInitBlock k) rfl
            have hpres := stepStmts_pureAssignGuardPres prodCut0_guardPres (prodAfterCut0Block_step k)
            have hr : (prodAfterCut0Block k).regs = (fU.mem.view (prod r k)).regs := hag.2.1
            rcases h0 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
            exact ⟨⟨by rw [← hr, hpres .int [] "group_id" (.inl rfl)]; exact h1a,
                    fun dt' sh' hne => by rw [← hr, hpres dt' sh' "group_id" (.inl rfl)]; exact h1b dt' sh' hne⟩,
                   ⟨by rw [← hr, hpres .int [] "num_block_m" (.inr (.inl rfl))]; exact h2a,
                    fun dt' sh' hne => by rw [← hr, hpres dt' sh' "num_block_m" (.inr (.inl rfl))]; exact h2b dt' sh' hne⟩,
                   ⟨by rw [← hr, hpres .int [] "tiles_n_this_group" (.inr (.inr rfl))]; exact h3a,
                    fun dt' sh' hne => by rw [← hr, hpres dt' sh' "tiles_n_this_group" (.inr (.inr rfl))]; exact h3b dt' sh' hne⟩⟩
          have hnx := prodProgram_next_of_guard persistent inp r k .afterLast fU.mem hg0
          simp only [unifiedLaunch_program_prod, liftLeft, hnx, Next.cursor] at hpc2
          match hs' : (g'.rp r).stage k with
          | 4 => omega
          | 0 | 1 | 2 | 3 | 5 | _ + 6 => rw [hs'] at hpc2; simp [prodCursorAtStage, gProdCounter, gProdBarrier, SiteEvent.emission] at hpc2
        | 5 =>
          rw [hs] at atPC; simp [prodCursorAtStage] at atPC; subst atPC
          have hnx := prodProgram_next_of_guard persistent inp r k .reset fU.mem (hi.prodLocal4 r k (.inr hs))
          simp only [unifiedLaunch_program_prod, liftLeft, hnx, Next.cursor] at hpc2
          match hs' : (g'.rp r).stage k with
          | 6 => omega
          | 0 | 1 | 2 | 3 | 4 | 5 => rw [hs'] at hpc2; simp [prodCursorAtStage] at hpc2
          | _ + 7 => omega
        | 1 | 4 => rw [hs] at atPC; simp [prodCursorAtStage] at atPC
        | _ + 6 => omega
      | fire atPC _ hfg =>
        rw [hpc1] at atPC
        simp only [Function.update_self] at hpc2
        match hs : (g.rp r).stage k with
        | 1 =>
          rw [hs] at atPC; simp [prodCursorAtStage] at atPC
          rcases atPC with ⟨rfl, rfl, rfl⟩
          cases hfg with
          | cons _ _ _ hfire hrest =>
            cases hrest; cases hfire
            match hs' : (g'.rp r).stage k with
            | 2 | 3 => omega
            | 0 | 1 | 4 | 5 | _ + 6 =>
              rw [hs'] at hpc2
              cases hcell : fU.mem.cell (cntCell r.val) with
              | mk dt v =>
                cases dt <;> simp [prodCursorAtStage, hcell] at hpc2
                try (
                  cases v with
                  | zero => simp [prodCursorAtStage] at hpc2
                  | succ n =>
                    cases n <;> simp [prodCursorAtStage] at hpc2)
        | 4 =>
          rw [hs] at atPC; simp [prodCursorAtStage] at atPC
          rcases atPC with ⟨rfl, rfl, rfl⟩
          cases hfg with
          | cons _ _ _ hfire hrest =>
            cases hrest; cases hfire
            match hs' : (g'.rp r).stage k with
            | 5 => omega
            | 0 | 1 | 2 | 3 | 4 | _ + 6 => rw [hs'] at hpc2; simp [prodCursorAtStage] at hpc2
        | 0 | 2 | 3 | 5 => rw [hs] at atPC; simp [prodCursorAtStage] at atPC
        | _ + 6 => omega
    have hle00 := hi.prodStageLe 0 0; have hle01 := hi.prodStageLe 0 1
    have hle10 := hi.prodStageLe 1 0; have hle11 := hi.prodStageLe 1 1
    have hle00' := hi'.prodStageLe 0 0; have hle01' := hi'.prodStageLe 0 1
    have hle10' := hi'.prodStageLe 1 0; have hle11' := hi'.prodStageLe 1 1
    fin_cases r <;> fin_cases k
    · have h01 := hother 0 1 (by decide); have h10 := hother 1 0 (by decide); have h11 := hother 1 1 (by decide)
      simp only [prodRemSteps, h01, h10, h11] at *; simp only [Fin.zero_eta] at hinc; omega
    · have h00 := hother 0 0 (by decide); have h10 := hother 1 0 (by decide); have h11 := hother 1 1 (by decide)
      simp only [prodRemSteps, h00, h10, h11] at *; simp only [Fin.zero_eta, Fin.mk_one] at hinc; omega
    · have h00 := hother 0 0 (by decide); have h01 := hother 0 1 (by decide); have h11 := hother 1 1 (by decide)
      simp only [prodRemSteps, h00, h01, h11] at *; simp only [Fin.zero_eta, Fin.mk_one] at hinc; omega
    · have h00 := hother 0 0 (by decide); have h01 := hother 0 1 (by decide); have h10 := hother 1 0 (by decide)
      simp only [prodRemSteps, h00, h01, h10] at *; simp only [Fin.mk_one] at hinc; omega
  exact ⟨fU', g', hstep, hi', hlt⟩

/-- Drain all remaining producer steps from any `UniInv` state until every producer has `stage = 6`. -/
private theorem drain_producers {persistent : Bool} {inp : Inputs} {w : CellWrites}
    {init : DistState} :
    ∀ n (fU : Config UnifiedPC) (g : UniGhost),
      UniInv persistent inp w init fU g → prodRemSteps g ≤ n →
      ∃ rest fU' g', Run (unifiedLaunch persistent inp w) fU rest fU' ∧
        UniInv persistent inp w init fU' g' ∧ (∀ r k : Fin 2, (g'.rp r).stage k = 6) := by
  intro n
  induction n with
  | zero =>
    intro fU g hi hle
    refine ⟨[], fU, g, .nil _, hi, fun r k => ?_⟩
    have hle6 := hi.prodStageLe r k
    fin_cases r <;> fin_cases k <;> simp only [prodRemSteps, Fin.zero_eta, Fin.mk_one] at hle hle6 ⊢ <;> omega
  | succ n ih =>
    intro fU g hi hle
    by_cases hall : ∀ r k : Fin 2, (g.rp r).stage k = 6
    · exact ⟨[], fU, g, .nil _, hi, hall⟩
    · have hex : ∃ r k : Fin 2, (g.rp r).stage k < 6 := by
        by_contra hnone; apply hall; intro r k
        have h1 := hi.prodStageLe r k
        have h2 : ¬ (g.rp r).stage k < 6 := fun hlt => hnone ⟨r, k, hlt⟩
        omega
      obtain ⟨r, k, hlt⟩ := hex
      obtain ⟨fU1, g1, hst, hi1, hdec⟩ := prod_step_decreases hi r k hlt
      obtain ⟨rest, fU2, g2, hrun, hi2, hall2⟩ := ih fU1 g1 hi1 (by omega)
      exact ⟨.agent (prod r k) :: rest, fU2, g2, .cons hst hrun, hi2, hall2⟩

/-- Determinism of `Fire` for a fixed machine state and emission. -/
private theorem fire_det {P : Type} {l : Launch P} {s : Machine} {x : Emission}
    {m1 m2 : DistState} {p1 p2 : List Outstanding} {v1 v2 : Option MemCell}
    (f1 : Fire l s x m1 p1 v1) (f2 : Fire l s x m2 p2 v2) :
    m1 = m2 ∧ p1 = p2 ∧ v1 = v2 := by
  cases f1 <;> cases f2 <;> try exact ⟨rfl, rfl, rfl⟩
  case wait.wait old1 r1 _ old2 r2 _ =>
    cases Option.some.inj (r1.symm.trans r2); exact ⟨rfl, rfl, rfl⟩
  case bump.bump b old1 r1 old2 r2 =>
    cases b with
    | mk cnt op amt mode =>
      cases op with
      | add =>
        cases Option.some.inj ((r1 rfl).symm.trans (r2 rfl)); exact ⟨rfl, rfl, rfl⟩
      | set =>
        cases cnt <;> exact ⟨rfl, rfl, rfl⟩
  case discardAdd.discardAdd old1 r1 old2 r2 =>
    cases Option.some.inj (r1.symm.trans r2); exact ⟨rfl, rfl, rfl⟩

/-- Determinism of `FireGroup` for a fixed machine state and emission list. -/
private theorem fireGroup_det {P : Type} {l : Launch P} {a : Agent} {es : List Emission} :
    ∀ {s f1 f2 : Machine} {vs1 vs2 : List (Option MemCell)},
      FireGroup l a s es f1 vs1 → FireGroup l a s es f2 vs2 → f1 = f2 ∧ vs1 = vs2 := by
  induction es with
  | nil =>
    intro s f1 f2 vs1 vs2 h1 h2; cases h1; cases h2; exact ⟨rfl, rfl⟩
  | cons x xs ih =>
    intro s f1 f2 vs1 vs2 h1 h2
    cases h1 with
    | cons _ _ _ hf1 hr1 =>
      cases h2 with
      | cons _ _ _ hf2 hr2 =>
        obtain ⟨rfl, rfl, rfl⟩ := fire_det hf1 hf2
        obtain ⟨rfl, rfl⟩ := ih hr1 hr2
        exact ⟨rfl, rfl⟩

/-- Determinism of an agent step `step l s (.agent a)`. -/
private theorem step_agent_det {P : Type} {l : Launch P} {s t1 t2 : Config P} {a : Agent}
    (h1 : step l s (.agent a) t1) (h2 : step l s (.agent a) t2) : t1 = t2 := by
  cases h1 with
  | segment at1 hc1 _ _ hr1 =>
    cases h2 with
    | segment at2 hc2 _ _ hr2 =>
      rw [at1] at at2; cases at2
      subst hc1; subst hc2
      rw [hr1] at hr2; cases hr2; rfl
    | fire at2 _ _ => rw [at1] at at2; cases at2
  | fire at1 _ fg1 =>
    cases h2 with
    | segment at2 _ _ _ _ => rw [at1] at at2; cases at2
    | fire at2 _ fg2 =>
      rw [at1] at at2; cases at2
      obtain ⟨rfl, rfl⟩ := fireGroup_det fg1 fg2
      rfl

/-- Lift any consumer `Run` of `repairedLocalLaunch w` onto `fU` once all producers are at stage 6. -/
private theorem lift_cons_run {persistent : Bool} {inp : Inputs} {w : CellWrites}
    {init : DistState} {rest : Schedule} :
    ∀ {fC1 fC2 : Config RepPC} {fU1 : Config UnifiedPC} {g1 : UniGhost},
      UniInv persistent inp w init fU1 g1 →
      g1.fC = fC1 →
      (∀ r k : Fin 2, (g1.rp r).stage k = 6) →
      Run (repairedLocalLaunch w) fC1 rest fC2 →
      ∃ fU2 g2, Run (unifiedLaunch persistent inp w) fU1 rest fU2 ∧
        UniInv persistent inp w init fU2 g2 ∧
        (∀ r k : Fin 2, (g2.rp r).stage k = 6) ∧
        g2.fC.pc = fC2.pc ∧ g2.fC.pending = fC2.pending := by
  intro fC1 fC2 fU1 g1 hi hfEq hall6 hrun
  induction hrun generalizing fU1 g1 with
  | nil _ =>
    subst hfEq
    exact ⟨fU1, g1, .nil _, hi, hall6, rfl, rfl⟩
  | @cons s1 s2 s3 ch cs hstepC hrest ih =>
    subst hfEq
    cases ch with
    | delivery id =>
      cases hstepC with
      | deliver hout =>
        have h := hi.pendingC.symm.trans hout
        have hlen := congrArg List.length h
        simp at hlen
    | agent a =>
      have hdomC : ∃ r p : Fin 2, a = cta r p := by
        by_contra hna
        have hnone : ∀ {sc : Schedule} {fc : Config RepPC},
            Run (repairedLocalLaunch w) ((repairedLocalLaunch w).initial (consInit inp init)) sc fc →
            fc.pc a = none := by
          intro sc fc hr
          have go : ∀ {x y : Config RepPC} {sc' : Schedule}, Run (repairedLocalLaunch w) x sc' y →
              x.pc a = none → y.pc a = none := by
            intro x y sc' hrun'
            induction hrun' with
            | nil _ => exact id
            | cons hst' _ ih' =>
              intro hx
              apply ih'
              cases hst' with
              | @segment a' _ _ _ atPC' _ _ _ _ =>
                have hne : a ≠ a' := by intro he; subst he; rw [hx] at atPC'; cases atPC'
                dsimp only; rw [Function.update_of_ne hne]; exact hx
              | @fire a' _ _ _ _ _ atPC' _ _ =>
                have hne : a ≠ a' := by intro he; subst he; rw [hx] at atPC'; cases atPC'
                dsimp only; rw [Function.update_of_ne hne]; exact hx
              | deliver => exact hx
          exact go hr (by simp [Launch.initial, repairedLocal_start_idle w a hna])
        have hpcNone := hnone hi.runC
        cases hstepC with
        | segment atPC _ _ _ _ => rw [hpcNone] at atPC; cases atPC
        | fire atPC _ _ => rw [hpcNone] at atPC; cases atPC
      rcases hdomC with ⟨r, p, rfl⟩
      have hbar : rankBarFired (g1.rp r) := by
        rcases hi.prodOrder r with ⟨_, _, hle, _⟩ | ⟨k0, _, _, _, hle, _⟩ | ⟨k0, k1, _, _, hl, _, _, _⟩
        · have := hle 0; have := hall6 r 0; omega
        · have hne : (if k0 = 0 then (1 : Fin 2) else 0) ≠ k0 := by fin_cases k0 <;> decide
          have := hle _ hne; have := hall6 r (if k0 = 0 then 1 else 0); omega
        · exact ⟨k1, hl, by rw [hall6 r k1]; omega⟩
      obtain ⟨fUmid, hstepU⟩ := lift_cons_step hi hstepC (.inl hbar)
      obtain ⟨gMid, hiMid, hstepC'⟩ := uniInv_step hi hstepU
      have hall6Mid : ∀ r' k' : Fin 2, (gMid.rp r').stage k' = 6 := by
        intro r' k'
        have hpcNone : fUmid.pc (prod r' k') = none := by
          cases hstepU with
          | segment _ _ _ _ _ =>
            dsimp only; rw [Function.update_of_ne (prod_ne_cta r' k' r p), hi.prodPC r' k', hall6 r' k']; rfl
          | fire _ _ _ =>
            dsimp only; rw [Function.update_of_ne (prod_ne_cta r' k' r p), hi.prodPC r' k', hall6 r' k']; rfl
        rw [hiMid.prodPC r' k'] at hpcNone
        have hle := hiMid.prodStageLe r' k'
        match hs : (gMid.rp r').stage k' with
        | 6 => rfl
        | 0 | 1 | 2 | 3 | 4 | 5 => rw [hs] at hpcNone; simp [prodCursorAtStage] at hpcNone
        | _ + 7 => omega
      have hdet : gMid.fC = s2 := step_agent_det (hstepC' r p rfl) hstepC
      obtain ⟨fU2, g2, hrunU, hi2, hall6', hpc2, hpnd2⟩ := ih hiMid hdet hall6Mid
      exact ⟨fU2, g2, .cons hstepU hrunU, hi2, hall6', hpc2, hpnd2⟩

/-- Every reachable prefix of `unifiedLaunch persistent inp w` can complete! -/
theorem unified_can_complete_from_every_prefix (persistent : Bool) (inp : Inputs) (w : CellWrites)
    {init : DistState} (hv : UnifiedValidInit init) :
    CanCompleteFromEveryPrefix (unifiedLaunch persistent inp w) init := by
  intro sched fU run
  obtain ⟨g, hi⟩ := uniInv_of_run hv run
  obtain ⟨restP, fU1, g1, hrunP, hi1, hall6⟩ := drain_producers (prodRemSteps g) fU g hi (Nat.le_refl _)
  obtain ⟨restC, fC2, hrunC, hcompC⟩ :=
    repairedLocal_can_complete_from_every_prefix w (consInit_validInit hv) g1.schedC g1.fC hi1.runC
  obtain ⟨fU2, g2, hrunU, hi2, hall6', hpc2, hpnd2⟩ := lift_cons_run hi1 rfl hall6 hrunC
  refine ⟨restP ++ restC, fU2, run_append hrunP hrunU, fun a => ?_, fun o ho => by rw [hi2.pendingU] at ho; cases ho⟩
  by_cases ha : fU2.pc a = none
  · exact ha
  · rcases hi2.dom a ha with ⟨r, k, rfl⟩ | ⟨r, p, rfl⟩
    · rw [hi2.prodPC r k, hall6' r k]; rfl
    · rw [hi2.ctaPC r p, hpc2, hcompC.1 (cta r p)]; rfl

/-- Existential completion + race freedom for `unifiedLaunch persistent inp w`. -/
theorem unified_completes (persistent : Bool) (inp : Inputs) (w : CellWrites)
    {init : DistState} (hv : UnifiedValidInit init) :
    Completes (unifiedLaunch persistent inp w) init := by
  obtain ⟨sched, final, run, hcomp⟩ :=
    unified_can_complete_from_every_prefix persistent inp w hv [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, unified_drf persistent inp w hv sched final run⟩

/-- Universal functional correctness (`ImplementsAll`) for `unifiedLaunch persistent inp w`:
every completed schedule satisfies `unifiedPost inp init final.mem` — exact S7.3
`Reference.output`, exact `symm_reduce_buffer` and `grouped_gemm_out_ptr` readback,
`gemm_counter[0] = .of .int 0` reset, `gemm_done_flag_ptr[0] = 1`, and exterior frame
preservation. -/
theorem unified_implements_all (persistent : Bool) (inp : Inputs) (w : CellWrites)
    {init : DistState} (hv : UnifiedValidInit init) :
    ImplementsAll (unifiedLaunch persistent inp w) init (fun f => unifiedPost inp init f.mem) := by
  refine ⟨unified_safe persistent inp w hv, fun sched fU run hcomp => ?_⟩
  obtain ⟨g, hi⟩ := uniInv_of_run hv run
  have hall6 : ∀ r k : Fin 2, (g.rp r).stage k = 6 := by
    intro r k
    have hnone := hcomp.1 (prod r k)
    rw [hi.prodPC r k] at hnone
    have hle := hi.prodStageLe r k
    match hs : (g.rp r).stage k with
    | 6 => rfl
    | 0 | 1 | 2 | 3 | 4 | 5 => rw [hs] at hnone; simp [prodCursorAtStage] at hnone
    | _ + 7 => omega
  have hcompC : Complete g.fC := by
    refine ⟨fun a => ?_, fun o ho => by rw [hi.pendingC] at ho; cases ho⟩
    by_cases ha : ∃ r p : Fin 2, a = cta r p
    · rcases ha with ⟨r, p, rfl⟩
      have hnone := hcomp.1 (cta r p)
      rw [hi.ctaPC r p] at hnone
      cases h : g.fC.pc (cta r p) with
      | none => rfl
      | some _ => simp [h] at hnone
    · have go : ∀ {x y : Config RepPC} {sc : Schedule}, Run (repairedLocalLaunch w) x sc y →
          x.pc a = none → y.pc a = none := by
        intro x y sc hrun'
        induction hrun' with
        | nil _ => exact id
        | cons hst' _ ih' =>
          intro hx; apply ih'
          cases hst' with
          | @segment a' _ _ _ atPC' _ _ _ _ =>
            have hne : a ≠ a' := by intro he; subst he; rw [hx] at atPC'; cases atPC'
            dsimp only; rw [Function.update_of_ne hne]; exact hx
          | @fire a' _ _ _ _ _ atPC' _ _ =>
            have hne : a ≠ a' := by intro he; subst he; rw [hx] at atPC'; cases atPC'
            dsimp only; rw [Function.update_of_ne hne]; exact hx
          | deliver => exact hx
      exact go hi.runC (by simp [Launch.initial, repairedLocal_start_idle w a ha])
  have hpostC := (repairedLocal_implements_all w (consInit_validInit hv)).2 g.schedC g.fC hi.runC hcompC
  rcases hpostC with ⟨hout, hred, hframeC⟩
  have hbarAll : ∀ r : Fin 2, rankBarFired (g.rp r) ∧ fU.mem.cell (cntCell r.val) = .of .int 0 := by
    intro r
    rcases hi.prodOrder r with ⟨_, _, hle, _⟩ | ⟨k0, _, _, _, hle, _⟩ | ⟨k0, k1, _, _, hl, _, _, _, _, hv0⟩
    · have := hle 0; have := hall6 r 0; omega
    · have hne : (if k0 = 0 then (1 : Fin 2) else 0) ≠ k0 := by fin_cases k0 <;> decide
      have := hle _ hne; have := hall6 r (if k0 = 0 then 1 else 0); omega
    · exact ⟨⟨k1, hl, by rw [hall6 r k1]; omega⟩, hv0 (hall6 r k1)⟩
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro dst c
    rw [hi.cellAgreeOther (outCell dst.val c.val)
      (fun r' => ⟨(cntCell_ne_outCell r' dst c).symm, (gemmDone_ne_outCell r' dst c).symm⟩)
      (fun r' k' c' => (gemmCell_ne_outCell r' k' c' dst c).symm)]
    exact hout dst c
  · intro r c
    rw [hi.cellAgreeOther (reduceCell r.val c.val)
      (fun r' => ⟨(cntCell_ne_reduceCell r' r c).symm, (gemmDone_ne_reduceCell r' r c).symm⟩)
      (fun r' k' c' => (gemmCell_ne_reduceCell r' k' c' r c).symm)]
    exact hred r c
  · intro r k c
    exact (hi.gemmWritten r k (by rw [hall6 r k]; omega)).1 c
  · intro r
    exact ⟨(hbarAll r).2, (hi.gemmDoneCellVal r).1 (hbarAll r).1⟩
  · intro q hnw
    have hnotGemm : ∀ r k c : Fin 2, q ≠ gemmCell r.val k.val c.val :=
      fun r k c h => hnw (.inl ⟨r, k, c, h⟩)
    have hnotCnt : ∀ r : Fin 2, q ≠ cntCell r.val :=
      fun r h => hnw (.inr (.inl ⟨r, h⟩))
    have hnotGd : ∀ r : Fin 2, q ≠ gemmDoneCell r.val :=
      fun r h => hnw (.inr (.inr (.inl ⟨r, h⟩)))
    have hnotCons : ¬ ConsumerWritten q :=
      fun h => hnw (.inr (.inr (.inr h)))
    rw [hi.cellAgreeOther q (fun r => ⟨hnotCnt r, hnotGd r⟩) hnotGemm,
        hframeC q hnotCons,
        consInit_cell_other hnotGd hnotGemm]

private theorem run_history_prefix {P : Type} {l : Launch P} {s f : Config P} {sc : Schedule}
    (run : Run l s sc f) : ∃ suffix, f.history = s.history ++ suffix := by
  induction run with
  | nil _ => exact ⟨[], by simp⟩
  | cons hst _ ih =>
    obtain ⟨suf, hsuf⟩ := ih
    cases hst with
    | segment _ _ _ _ _ => exact ⟨_ :: suf, by rw [hsuf, List.append_assoc]; rfl⟩
    | fire _ _ hfg =>
      have hfgPref : ∀ {m1 m2 : Machine} {a : Agent} {es : List Emission} {vs : List (Option MemCell)},
          FireGroup l a m1 es m2 vs → ∃ p, m2.history = m1.history ++ p := by
        intro m1 m2 a es vs h
        induction h with
        | nil _ => exact ⟨[], by simp⟩
        | cons _ _ _ _ _ ihf =>
          obtain ⟨p, hp⟩ := ihf
          exact ⟨_ :: p, by rw [hp, List.append_assoc]; rfl⟩
      obtain ⟨p, hp⟩ := hfgPref hfg
      exact ⟨p ++ suf, by rw [hsuf, hp, List.append_assoc]⟩
    | deliver => exact ⟨_ :: suf, by rw [hsuf, List.append_assoc]; rfl⟩

/-- Helper: execute the 8 producer steps on rank `r` with `kFirst` arriving first and
`kLast` arriving second (publishing `gemmDoneCell r` and resetting `cntCell r` to `0`). -/
private theorem run_rank_producers_in_order {persistent : Bool} {inp : Inputs} {w : CellWrites}
    {init : DistState} {f0 : Config UnifiedPC} {g0 : UniGhost}
    (hi0 : UniInv persistent inp w init f0 g0) (r kFirst kLast : Fin 2) (hne : kFirst ≠ kLast)
    (h0First : (g0.rp r).stage kFirst = 0) (h0Last : (g0.rp r).stage kLast = 0) :
    ∃ sc f8 g8,
      Run (unifiedLaunch persistent inp w) f0 sc f8 ∧
      UniInv persistent inp w init f8 g8 ∧
      (∀ k' : Fin 2, (g8.rp r).stage k' = 6) ∧
      (∀ r' : Fin 2, r' ≠ r → ∀ k' : Fin 2, (g8.rp r').stage k' = (g0.rp r').stage k') ∧
      (∃ iFirst iLast iBar iRst,
        iFirst < iLast ∧ iLast < iBar ∧ iBar < iRst ∧ iRst < f8.history.length ∧
        f8.history[iFirst]? = some (.issued (prod r kFirst) ((gProdCounter r).head.emission (prod r kFirst))) ∧
        f8.history[iLast]? = some (.issued (prod r kLast) ((gProdCounter r).head.emission (prod r kLast))) ∧
        f8.history[iBar]? = some (.issued (prod r kLast) ((gProdBarrier r).head.emission (prod r kLast))) ∧
        f8.history[iRst]? = some (.segment (prod r kLast) ∅ {cntCell r.val})) := by
  -- Helper: extract exact post-stage after a single producer step on (r, k)
  have stepProd : ∀ {f : Config UnifiedPC} {g : UniGhost} (hi : UniInv persistent inp w init f g)
      (k : Fin 2) (hlt : (g.rp r).stage k < 6),
      ∃ f' g', step (unifiedLaunch persistent inp w) f (.agent (prod r k)) f' ∧
        UniInv persistent inp w init f' g' ∧
        (∀ r' k' : Fin 2, ¬ (r' = r ∧ k' = k) → (g'.rp r').stage k' = (g.rp r').stage k') := by
    intro f g hi k hlt
    obtain ⟨f', hst⟩ := prod_step_of_uniInv hi r k hlt
    obtain ⟨g', hi', _⟩ := uniInv_step hi hst
    refine ⟨f', g', hst, hi', fun r' k' hne' => ?_⟩
    have hpcEq : f'.pc (prod r' k') = f.pc (prod r' k') := by
      cases hst with
      | segment _ _ _ _ _ => exact Function.update_of_ne (fun he => hne' (prod_inj he)) ..
      | fire _ _ _ => exact Function.update_of_ne (fun he => hne' (prod_inj he)) ..
    rw [hi'.prodPC r' k', hi.prodPC r' k'] at hpcEq
    have hle1 := hi'.prodStageLe r' k'; have hle2 := hi.prodStageLe r' k'
    match hs1 : (g'.rp r').stage k', hs2 : (g.rp r').stage k' with
    | 0, 0 | 1, 1 | 2, 2 | 3, 3 | 4, 4 | 5, 5 | 6, 6 => rfl
    | 0, 1 | 0, 2 | 0, 3 | 0, 4 | 0, 5 | 0, 6 | 1, 0 | 1, 2 | 1, 3 | 1, 4 | 1, 5 | 1, 6
    | 2, 0 | 2, 1 | 2, 3 | 2, 4 | 2, 5 | 2, 6 | 3, 0 | 3, 1 | 3, 2 | 3, 4 | 3, 5 | 3, 6
    | 4, 0 | 4, 1 | 4, 2 | 4, 3 | 4, 5 | 4, 6 | 5, 0 | 5, 1 | 5, 2 | 5, 3 | 5, 4 | 5, 6
    | 6, 0 | 6, 1 | 6, 2 | 6, 3 | 6, 4 | 6, 5 => rw [hs1, hs2] at hpcEq; simp [prodCursorAtStage, gProdCounter, gProdBarrier, SiteEvent.emission] at hpcEq
    | _ + 7, _ | _, _ + 7 => omega
  -- Helper: inspect exact new stage after a producer step
  have nextStage : ∀ {f f' : Config UnifiedPC} {g g' : UniGhost}
      (hi : UniInv persistent inp w init f g) (hi' : UniInv persistent inp w init f' g')
      (k : Fin 2) (hst : step (unifiedLaunch persistent inp w) f (.agent (prod r k)) f'),
      ((g.rp r).stage k = 0 → (g'.rp r).stage k = 1) ∧
      ((g.rp r).stage k = 1 → (g.rp r).firstIdx = none → (g'.rp r).stage k = 2 ∧ (g'.rp r).firstIdx = some k) ∧
      ((g.rp r).stage k = 1 → (g.rp r).firstIdx = some kFirst → k = kLast →
        (g'.rp r).stage k = 3 ∧ (g'.rp r).firstIdx = some kFirst ∧ (g'.rp r).lastIdx = some kLast) ∧
      ((g.rp r).stage k = 2 → (g'.rp r).stage k = 6) ∧
      ((g.rp r).stage k = 3 → (g'.rp r).stage k = 4) ∧
      ((g.rp r).stage k = 4 → (g'.rp r).stage k = 5) ∧
      ((g.rp r).stage k = 5 → (g'.rp r).stage k = 6) := by
    intro f f' g g' hi hi' k hst
    have hpc1 := hi.prodPC r k; have hpc2 := hi'.prodPC r k; have hle' := hi'.prodStageLe r k
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro h0
      cases hst with
      | segment atPC _ _ _ _ =>
        rename_i pc _ _
        rw [hpc1, h0] at atPC; simp [prodCursorAtStage] at atPC; subst atPC
        have hg := prodGuard_initRegs _ (hi.prodLocal0 r k h0).2.1.symm
        have hnx := prodProgram_next_of_guard persistent inp r k .counter f.mem hg
        simp only [Function.update_self, unifiedLaunch_program_prod, liftLeft, hnx, Next.cursor] at hpc2
        match hs' : (g'.rp r).stage k with
        | 1 => rfl
        | 0 | 2 | 3 | 4 | 5 | _ + 6 => rw [hs'] at hpc2; simp [prodCursorAtStage, gProdCounter, gProdBarrier, SiteEvent.emission] at hpc2
      | fire atPC _ _ => rw [hpc1, h0] at atPC; simp [prodCursorAtStage] at atPC
    · intro h1 hfNone
      have hcnt0 : f.mem.cell (cntCell r.val) = .of .nat 0 := by
        rcases hi.prodOrder r with ⟨_, _, _, hv⟩ | ⟨_, hf, _⟩ | ⟨_, _, _, hf, _⟩
        · exact hv
        · rw [hfNone] at hf; cases hf
        · rw [hfNone] at hf; cases hf
      cases hst with
      | segment atPC _ _ _ _ => rw [hpc1, h1] at atPC; simp [prodCursorAtStage] at atPC
      | fire atPC _ hfg =>
        rw [hpc1, h1] at atPC; simp [prodCursorAtStage] at atPC; rcases atPC with ⟨rfl, rfl, rfl⟩
        cases hfg with
        | cons _ _ _ hfire hrest =>
          cases hrest; cases hfire
          simp only [Function.update_self, hcnt0, MemCell.of] at hpc2
          have hst2 : (g'.rp r).stage k = 2 := by
            match hs' : (g'.rp r).stage k with
            | 2 => rfl
            | 0 | 1 | 3 | 4 | 5 | _ + 6 => rw [hs'] at hpc2; simp [prodCursorAtStage, gProdCounter, gProdBarrier, SiteEvent.emission] at hpc2
          refine ⟨hst2, ?_⟩
          rcases hi'.prodOrder r with ⟨_, _, hle, _⟩ | ⟨k0, hf, _, hst0, hle, _⟩ | ⟨k0, k1, hne01, hf, _, hst0, hst1, _⟩
          · have := hle k; omega
          · have hkEq : k = k0 := by by_contra hne'; have := hle k hne'; omega
            subst hkEq; exact hf
          · have hkEq : k = k0 := by
              rcases fin2_eq_or_eq hne01 (k := k) with rfl | rfl
              · rfl
              · omega
            subst hkEq; exact hf
    · intro h1 hfFirst hkLast
      subst k
      have hcnt1 : f.mem.cell (cntCell r.val) = .of .nat 1 := by
        rcases hi.prodOrder r with ⟨hf, _⟩ | ⟨k0, hf, _, _, _, hv⟩ | ⟨k0, k1, hne01, hf, _, hst0, hst1, _⟩
        · rw [hfFirst] at hf; cases hf
        · exact hv
        · cases Option.some.inj (hf.symm.trans hfFirst)
          have hk1Eq : kLast = k1 := (fin2_eq_or_eq hne01 (k := kLast)).resolve_left hne.symm
          rw [hk1Eq] at h1; omega
      cases hst with
      | segment atPC _ _ _ _ => rw [hpc1, h1] at atPC; simp [prodCursorAtStage] at atPC
      | fire atPC _ hfg =>
        rw [hpc1, h1] at atPC; simp [prodCursorAtStage] at atPC; rcases atPC with ⟨rfl, rfl, rfl⟩
        cases hfg with
        | cons _ _ _ hfire hrest =>
          cases hrest; cases hfire
          simp only [Function.update_self, hcnt1, MemCell.of] at hpc2
          have hst3 : (g'.rp r).stage kLast = 3 := by
            match hs' : (g'.rp r).stage kLast with
            | 3 => rfl
            | 0 | 1 | 2 | 4 | 5 | _ + 6 => rw [hs'] at hpc2; simp [prodCursorAtStage, gProdCounter, gProdBarrier, SiteEvent.emission] at hpc2
          rcases hi'.prodOrder r with ⟨_, _, hle, _⟩ | ⟨k0, _, _, hst0, hle, _⟩ | ⟨k0, k1, hne', hf', hl', hst0, hst1, _⟩
          · have := hle kLast; omega
          · by_cases hk : kLast = k0
            · subst hk; rcases hst0 with h | h <;> omega
            · have := hle kLast hk; omega
          · have hk1 : kLast = k1 := by
              by_contra hne1
              have hk0 : kLast = k0 := (fin2_eq_or_eq hne').resolve_right hne1
              rcases hk0 with rfl; rcases hst0 with h | h <;> omega
            subst hk1
            have hk0 : kFirst = k0 := (fin2_eq_or_eq hne').resolve_right hne
            rcases hk0 with rfl; exact ⟨hst3, hf', hl'⟩
    · intro h2
      cases hst with
      | segment atPC _ _ _ _ =>
        rename_i pc _ _
        rw [hpc1, h2] at atPC; simp [prodCursorAtStage] at atPC; subst atPC
        have hag := hi.prodLocal1 r k (.inr (.inl h2))
        have hg : ProdPcGuard k .afterFirst (f.mem.view (prod r k)) := by
          have h0 := prodGuard_initRegs (prodInitBlock k) rfl
          have hpres := stepStmts_pureAssignGuardPres prodCut0_guardPres (prodAfterCut0Block_step k)
          have hr : (prodAfterCut0Block k).regs = (f.mem.view (prod r k)).regs := hag.2.1
          rcases h0 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
          exact ⟨⟨by rw [← hr, hpres .int [] "group_id" (.inl rfl)]; exact h1a,
                  fun dt' sh' hne' => by rw [← hr, hpres dt' sh' "group_id" (.inl rfl)]; exact h1b dt' sh' hne'⟩,
                 ⟨by rw [← hr, hpres .int [] "num_block_m" (.inr (.inl rfl))]; exact h2a,
                  fun dt' sh' hne' => by rw [← hr, hpres dt' sh' "num_block_m" (.inr (.inl rfl))]; exact h2b dt' sh' hne'⟩,
                 ⟨by rw [← hr, hpres .int [] "tiles_n_this_group" (.inr (.inr rfl))]; exact h3a,
                  fun dt' sh' hne' => by rw [← hr, hpres dt' sh' "tiles_n_this_group" (.inr (.inr rfl))]; exact h3b dt' sh' hne'⟩⟩
        have hnx := prodProgram_next_of_guard persistent inp r k .afterFirst f.mem hg
        simp only [Function.update_self, unifiedLaunch_program_prod, liftLeft, hnx, Next.cursor] at hpc2
        match hs' : (g'.rp r).stage k with
        | 6 => rfl
        | 0 | 1 | 2 | 3 | 4 | 5 => rw [hs'] at hpc2; simp [prodCursorAtStage] at hpc2
        | _ + 7 => omega
      | fire atPC _ _ => rw [hpc1, h2] at atPC; simp [prodCursorAtStage] at atPC
    · intro h3
      cases hst with
      | segment atPC _ _ _ _ =>
        rename_i pc _ _
        rw [hpc1, h3] at atPC; simp [prodCursorAtStage] at atPC; subst atPC
        have hag := hi.prodLocal1 r k (.inr (.inr h3))
        have hg : ProdPcGuard k .afterLast (f.mem.view (prod r k)) := by
          have h0 := prodGuard_initRegs (prodInitBlock k) rfl
          have hpres := stepStmts_pureAssignGuardPres prodCut0_guardPres (prodAfterCut0Block_step k)
          have hr : (prodAfterCut0Block k).regs = (f.mem.view (prod r k)).regs := hag.2.1
          rcases h0 with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
          exact ⟨⟨by rw [← hr, hpres .int [] "group_id" (.inl rfl)]; exact h1a,
                  fun dt' sh' hne' => by rw [← hr, hpres dt' sh' "group_id" (.inl rfl)]; exact h1b dt' sh' hne'⟩,
                 ⟨by rw [← hr, hpres .int [] "num_block_m" (.inr (.inl rfl))]; exact h2a,
                  fun dt' sh' hne' => by rw [← hr, hpres dt' sh' "num_block_m" (.inr (.inl rfl))]; exact h2b dt' sh' hne'⟩,
                 ⟨by rw [← hr, hpres .int [] "tiles_n_this_group" (.inr (.inr rfl))]; exact h3a,
                  fun dt' sh' hne' => by rw [← hr, hpres dt' sh' "tiles_n_this_group" (.inr (.inr rfl))]; exact h3b dt' sh' hne'⟩⟩
        have hnx := prodProgram_next_of_guard persistent inp r k .afterLast f.mem hg
        simp only [Function.update_self, unifiedLaunch_program_prod, liftLeft, hnx, Next.cursor] at hpc2
        match hs' : (g'.rp r).stage k with
        | 4 => rfl
        | 0 | 1 | 2 | 3 | 5 | _ + 6 => rw [hs'] at hpc2; simp [prodCursorAtStage, gProdCounter, gProdBarrier, SiteEvent.emission] at hpc2
      | fire atPC _ _ => rw [hpc1, h3] at atPC; simp [prodCursorAtStage] at atPC
    · intro h4
      cases hst with
      | segment atPC _ _ _ _ => rw [hpc1, h4] at atPC; simp [prodCursorAtStage] at atPC
      | fire atPC _ hfg =>
        rw [hpc1, h4] at atPC; simp [prodCursorAtStage] at atPC; rcases atPC with ⟨rfl, rfl, rfl⟩
        cases hfg with
        | cons _ _ _ hfire hrest =>
          cases hrest; cases hfire
          simp only [Function.update_self] at hpc2
          match hs' : (g'.rp r).stage k with
          | 5 => rfl
          | 0 | 1 | 2 | 3 | 4 | _ + 6 => rw [hs'] at hpc2; simp [prodCursorAtStage] at hpc2
    · intro h5
      cases hst with
      | segment atPC _ _ _ _ =>
        rename_i pc _ _
        rw [hpc1, h5] at atPC; simp [prodCursorAtStage] at atPC; subst atPC
        have hnx := prodProgram_next_of_guard persistent inp r k .reset f.mem (hi.prodLocal4 r k (.inr h5))
        simp only [Function.update_self, unifiedLaunch_program_prod, liftLeft, hnx, Next.cursor] at hpc2
        match hs' : (g'.rp r).stage k with
        | 6 => rfl
        | 0 | 1 | 2 | 3 | 4 | 5 => rw [hs'] at hpc2; simp [prodCursorAtStage] at hpc2
        | _ + 7 => omega
      | fire atPC _ _ => rw [hpc1, h5] at atPC; simp [prodCursorAtStage] at atPC
  -- Execute the 8 steps in order: kFirst (0->1->2->6), then kLast (0->1->3->4->5->6)!
  obtain ⟨f1, g1, s1, hi1, ho1⟩ := stepProd hi0 kFirst (by omega)
  have h1F : (g1.rp r).stage kFirst = 1 := (nextStage hi0 hi1 kFirst s1).1 h0First
  have h1L : (g1.rp r).stage kLast = 0 := (ho1 r kLast (fun h => hne h.2.symm)).trans h0Last
  have h1None : (g1.rp r).firstIdx = none := by
    rcases hi1.prodOrder r with ⟨hf, _⟩ | ⟨k0, _, _, hst0, _⟩ | ⟨k0, _, _, _, _, hst0, _⟩
    · exact hf
    · have : k0 = kFirst ∨ k0 = kLast := fin2_eq_or_eq hne
      rcases this with rfl | rfl <;> rcases hst0 with h | h <;> omega
    · have : k0 = kFirst ∨ k0 = kLast := fin2_eq_or_eq hne
      rcases this with rfl | rfl <;> rcases hst0 with h | h <;> omega
  obtain ⟨f2, g2, s2, hi2, ho2⟩ := stepProd hi1 kFirst (by omega)
  obtain ⟨h2F, h2First⟩ := (nextStage hi1 hi2 kFirst s2).2.1 h1F h1None
  have h2L : (g2.rp r).stage kLast = 0 := (ho2 r kLast (fun h => hne h.2.symm)).trans h1L
  obtain ⟨f3, g3, s3, hi3, ho3⟩ := stepProd hi2 kFirst (by omega)
  have h3F : (g3.rp r).stage kFirst = 6 := (nextStage hi2 hi3 kFirst s3).2.2.2.1 h2F
  have h3L : (g3.rp r).stage kLast = 0 := (ho3 r kLast (fun h => hne h.2.symm)).trans h2L
  obtain ⟨f4, g4, s4, hi4, ho4⟩ := stepProd hi3 kLast (by omega)
  have h4L : (g4.rp r).stage kLast = 1 := (nextStage hi3 hi4 kLast s4).1 h3L
  have h4F : (g4.rp r).stage kFirst = 6 := (ho4 r kFirst (fun h => hne h.2)).trans h3F
  have h4First : (g4.rp r).firstIdx = some kFirst := by
    rcases hi4.prodOrder r with ⟨_, _, hle, _⟩ | ⟨k0, hf, _, hst0, hle, _⟩ | ⟨k0, k1, hne01, hf, _, hst0, hst1, _⟩
    · have := hle kFirst; omega
    · have hk0 : kFirst = k0 := by by_contra hne'; have := hle kFirst hne'; omega
      subst hk0; exact hf
    · have hk1 : kLast = k1 := by
        rcases fin2_eq_or_eq hne01 (k := kLast) with rfl | rfl
        · rcases hst0 with h | h <;> omega
        · rfl
      subst hk1; omega
  obtain ⟨f5, g5, s5, hi5, ho5⟩ := stepProd hi4 kLast (by omega)
  obtain ⟨h5L, _, _⟩ := (nextStage hi4 hi5 kLast s5).2.2.1 h4L h4First rfl
  have h5F : (g5.rp r).stage kFirst = 6 := (ho5 r kFirst (fun h => hne h.2)).trans h4F
  obtain ⟨f6, g6, s6, hi6, ho6⟩ := stepProd hi5 kLast (by omega)
  have h6L : (g6.rp r).stage kLast = 4 := (nextStage hi5 hi6 kLast s6).2.2.2.2.1 h5L
  have h6F : (g6.rp r).stage kFirst = 6 := (ho6 r kFirst (fun h => hne h.2)).trans h5F
  obtain ⟨f7, g7, s7, hi7, ho7⟩ := stepProd hi6 kLast (by omega)
  have h7L : (g7.rp r).stage kLast = 5 := (nextStage hi6 hi7 kLast s7).2.2.2.2.2.1 h6L
  have h7F : (g7.rp r).stage kFirst = 6 := (ho7 r kFirst (fun h => hne h.2)).trans h6F
  obtain ⟨f8, g8, s8, hi8, ho8⟩ := stepProd hi7 kLast (by omega)
  have h8L : (g8.rp r).stage kLast = 6 := (nextStage hi7 hi8 kLast s8).2.2.2.2.2.2 h7L
  have h8F : (g8.rp r).stage kFirst = 6 := (ho8 r kFirst (fun h => hne h.2)).trans h7F
  have hallR : ∀ k' : Fin 2, (g8.rp r).stage k' = 6 := fun k' => by
    rcases fin2_eq_or_eq hne (k := k') with rfl | rfl
    · exact h8F
    · exact h8L
  have hother8 : ∀ r' : Fin 2, r' ≠ r → ∀ k' : Fin 2, (g8.rp r').stage k' = (g0.rp r').stage k' := fun r' hr' k' => by
    have h1 := ho8 r' k' (fun h => hr' h.1); have h2 := ho7 r' k' (fun h => hr' h.1)
    have h3 := ho6 r' k' (fun h => hr' h.1); have h4 := ho5 r' k' (fun h => hr' h.1)
    have h5 := ho4 r' k' (fun h => hr' h.1); have h6 := ho3 r' k' (fun h => hr' h.1)
    have h7 := ho2 r' k' (fun h => hr' h.1); have h8 := ho1 r' k' (fun h => hr' h.1)
    omega
  -- Read off the exact ordered history witnesses from hi8!
  -- Wait: how do we know g8.rp r has firstIdx = some kFirst and lastIdx = some kLast?
  -- From `f2` (counter RMW of kFirst) and `f5` (counter RMW of kLast), history grew monotonically!
  -- Even simpler: check `hi5` had `firstIdx = some kFirst ∧ lastIdx = some kLast`, and `g8.rp r` only has
  -- `kFirst` and `kLast`: we know `f2.history` already recorded `kFirst`'s counter RMW (at `< f2.history.length`),
  -- while `kLast` had NOT run its counter RMW until `s5` (at `≥ f4.history.length > f2.history.length`),
  -- so `iCnt kFirst < iCnt kLast`, hence in `hi8.prodOrder r`, `firstIdx = some kFirst` and `lastIdx = some kLast`!
  have h8Order : (g8.rp r).firstIdx = some kFirst ∧ (g8.rp r).lastIdx = some kLast ∧
      (g8.rp r).iCnt kFirst < (g8.rp r).iCnt kLast := by
    have hcnt2 := hi2.cntRec r kFirst (by omega)
    -- kFirst's counter RMW already happened at `< f2.history.length`, whereas at `f4` kLast had stage 1
    -- so at `f4`, kLast's counter RMW had NOT happened yet; therefore in `f8`, kFirst's iCnt < f2.history.length ≤ kLast's iCnt!
    rcases hi8.prodOrder r with ⟨_, _, hle, _⟩ | ⟨k0, _, _, _, hle, _⟩ | ⟨k0, k1, hne', hf', hl', _, _, hlt', _⟩
    · have := hle kFirst; omega
    · have hne0 : (if k0 = 0 then (1 : Fin 2) else 0) ≠ k0 := by fin_cases k0 <;> decide
      have := hle _ hne0; have := hallR (if k0 = 0 then 1 else 0); omega
    · by_cases hk : k0 = kFirst
      · subst k0
        have hk1 : k1 = kLast := fin2_other_eq hne.symm hne'.symm
        subst k1; exact ⟨hf', hl', hlt'⟩
      · -- Contradiction: if k0 = kLast and k1 = kFirst, then at f8, iCnt kLast < iCnt kFirst;
        -- yet f2 already had kFirst's counter RMW at some j < f2.history.length, and f2 is a prefix of f8!
        have hk0 : k0 = kLast := fin2_other_eq hne.symm hk
        subst k0
        have hk1 : k1 = kFirst := (fin2_eq_or_eq hne).resolve_right hne'.symm
        subst k1
        have hrun28 : Run (unifiedLaunch persistent inp w) f2 _ f8 :=
          .cons s3 (.cons s4 (.cons s5 (.cons s6 (.cons s7 (.cons s8 (.nil _))))))
        obtain ⟨suf, hsuf⟩ := run_history_prefix hrun28
        have hget28 : f8.history[(g2.rp r).iCnt kFirst]? =
            some (.issued (prod r kFirst) ((gProdCounter r).head.emission (prod r kFirst))) := by
          rw [hsuf, List.getElem?_append_left hcnt2.2.1]; exact hcnt2.2.2
        have hcntFirstEq : (g2.rp r).iCnt kFirst = (g8.rp r).iCnt kFirst := by
          rcases hi8.cntCellOnly r ((g2.rp r).iCnt kFirst) _ hget28
            ⟨.update, .atomic .gpu .acqRel, by simp [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses]⟩ with
            ⟨k', hge', heq⟩ | ⟨k'', hl'', hst'', heq⟩
          · have hrec := (hi8.cntRec r k' hge').2.2
            rw [← heq, hget28] at hrec
            have hk' : k' = kFirst := (prod_inj (congrArg Occurrence.owner (Option.some.inj hrec))).2.symm
            subst k'; exact heq
          · have hrec := (hi8.rstRec r k'' hl'' hst'').2.2
            rw [← heq, hget28] at hrec; cases hrec
        -- And at f2, iCnt kLast < iCnt kFirst = (g2.rp r).iCnt kFirst < f2.history.length,
        -- so kLast's counter RMW would ALREADY be in f2.history — contradicting hi2.cntCellOnly since kLast is at stage 0!
        have hlt2 : (g8.rp r).iCnt kLast < f2.history.length := by omega
        have hrecLast := (hi8.cntRec r kLast (by omega)).2.2
        rw [hsuf, List.getElem?_append_left hlt2] at hrecLast
        rcases hi2.cntCellOnly r ((g8.rp r).iCnt kLast) _ hrecLast
          ⟨.update, .atomic .gpu .acqRel, by simp [Occurrence.access, gProdCounter, SiteEvent.emission, Event.accesses]⟩ with
          ⟨k', hge', heq⟩ | ⟨k'', hl'', hst'', heq⟩
        · have hrec2 := (hi2.cntRec r k' hge').2.2
          rw [← heq, hrecLast] at hrec2
          have hk' : k' = kLast := (prod_inj (congrArg Occurrence.owner (Option.some.inj hrec2))).2.symm
          subst k'; omega
        · have hrec2 := (hi2.rstRec r k'' hl'' hst'').2.2
          rw [← heq, hrecLast] at hrec2; cases hrec2
  obtain ⟨hf8, hl8, hltCnt⟩ := h8Order
  have hcF := hi8.cntRec r kFirst (by omega)
  have hcL := hi8.cntRec r kLast (by omega)
  have hbar := hi8.barRec r kLast hl8 (by omega)
  have hrst := hi8.rstRec r kLast hl8 h8L
  exact ⟨_, f8, g8, .cons s1 (.cons s2 (.cons s3 (.cons s4 (.cons s5 (.cons s6 (.cons s7 (.cons s8 (.nil _)))))))),
         hi8, hallR, hother8,
         (g8.rp r).iCnt kFirst, (g8.rp r).iCnt kLast, (g8.rp r).iBar, (g8.rp r).iRst,
         hltCnt, hbar.1, hrst.1, hrst.2.1, hcF.2.2, hcL.2.2, hbar.2.2, hrst.2.2⟩

/-- Explicit schedule witnessing completion in BOTH producer CTA arrival orders
(`swapped = false`: `k = 0` arrives first, `k = 1` publishes and resets;
`swapped = true`: `k = 1` arrives first, `k = 0` publishes and resets)
for both `persistent = false` (non-persistent) and `persistent = true` (persistent). -/
theorem unified_completes_both_orders (persistent swapped : Bool) (inp : Inputs) (w : CellWrites)
    {init : DistState} (hv : UnifiedValidInit init) :
    ∃ sched final,
      Run (unifiedLaunch persistent inp w) ((unifiedLaunch persistent inp w).initial init) sched final ∧
      Complete final ∧
      ¬ DataRace (unifiedLaunch persistent inp w) final.history ∧
      unifiedPost inp init final.mem ∧
      (∀ r : Fin 2, ∃ iFirst iLast iBar iRst,
        iFirst < iLast ∧ iLast < iBar ∧ iBar < iRst ∧ iRst < final.history.length ∧
        final.history[iFirst]? = some (.issued (prod r (if swapped then 1 else 0))
          ((gProdCounter r).head.emission (prod r (if swapped then 1 else 0)))) ∧
        final.history[iLast]? = some (.issued (prod r (if swapped then 0 else 1))
          ((gProdCounter r).head.emission (prod r (if swapped then 0 else 1)))) ∧
        final.history[iBar]? = some (.issued (prod r (if swapped then 0 else 1))
          ((gProdBarrier r).head.emission (prod r (if swapped then 0 else 1)))) ∧
        final.history[iRst]? = some (.segment (prod r (if swapped then 0 else 1)) ∅ {cntCell r.val})) := by
  let kF : Fin 2 := if swapped then 1 else 0
  let kL : Fin 2 := if swapped then 0 else 1
  have hne : kF ≠ kL := by cases swapped <;> decide
  have hi0 := uniInv_init persistent inp w hv
  obtain ⟨sc0, f1, g1, hrun1, hi1, _, hoth1, iF0, iL0, iB0, iR0, h01, h02, h03, h04, hf0, hl0, hb0, hr0⟩ :=
    run_rank_producers_in_order hi0 0 kF kL hne rfl rfl
  obtain ⟨sc1, f2, g2, hrun2, hi2, _, _, iF1, iL1, iB1, iR1, h11, h12, h13, h14, hf1, hl1, hb1, hr1⟩ :=
    run_rank_producers_in_order hi1 1 kF kL hne
      ((hoth1 1 (by decide) kF).trans rfl) ((hoth1 1 (by decide) kL).trans rfl)
  have hrun02 := run_append hrun1 hrun2
  obtain ⟨rest, final, hrunRest, hcomp⟩ :=
    unified_can_complete_from_every_prefix persistent inp w hv (sc0 ++ sc1) f2 hrun02
  have hrunAll := run_append hrun02 hrunRest
  obtain ⟨suf1, hsuf1⟩ := run_history_prefix (run_append hrun2 hrunRest)
  obtain ⟨suf2, hsuf2⟩ := run_history_prefix hrunRest
  refine ⟨(sc0 ++ sc1) ++ rest, final, hrunAll, hcomp,
    unified_drf persistent inp w hv _ final hrunAll,
    (unified_implements_all persistent inp w hv).2 _ final hrunAll hcomp, fun r => ?_⟩
  fin_cases r
  · refine ⟨iF0, iL0, iB0, iR0, h01, h02, h03, by rw [hsuf1]; simp; omega, ?_, ?_, ?_, ?_⟩
    · rw [hsuf1, List.getElem?_append_left (by omega)]; exact hf0
    · rw [hsuf1, List.getElem?_append_left (by omega)]; exact hl0
    · rw [hsuf1, List.getElem?_append_left (by omega)]; exact hb0
    · rw [hsuf1, List.getElem?_append_left h04]; exact hr0
  · refine ⟨iF1, iL1, iB1, iR1, h11, h12, h13, by rw [hsuf2]; simp; omega, ?_, ?_, ?_, ?_⟩
    · rw [hsuf2, List.getElem?_append_left (by omega)]; exact hf1
    · rw [hsuf2, List.getElem?_append_left (by omega)]; exact hl1
    · rw [hsuf2, List.getElem?_append_left (by omega)]; exact hb1
    · rw [hsuf2, List.getElem?_append_left h14]; exact hr1

#axiomsClean unified_sound
#axiomsClean unified_drf
#axiomsClean unified_no_fault
#axiomsClean unified_safe
#axiomsClean unified_can_complete_from_every_prefix
#axiomsClean unified_completes
#axiomsClean unified_completes_both_orders
#axiomsClean unified_implements_all

#print_trust_assumptions unified_sound
#print_trust_assumptions unified_drf
#print_trust_assumptions unified_no_fault
#print_trust_assumptions unified_safe
#print_trust_assumptions unified_can_complete_from_every_prefix
#print_trust_assumptions unified_completes
#print_trust_assumptions unified_completes_both_orders
#print_trust_assumptions unified_implements_all

end
end VeriTile.Bench.MoeReduceAR.UnifiedCompiled

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.UnifiedCompiled.unified_implements_all ⊆
  [VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.UnifiedPC,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.UnifiedValidInit,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.unifiedLaunch,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.unifiedPost, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.ImplementsAll, VeriTile.Dist.Machine.mem]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.UnifiedCompiled.unified_completes ⊆
  [VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.UnifiedPC,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.UnifiedValidInit,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.unifiedLaunch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.UnifiedCompiled.unified_can_complete_from_every_prefix ⊆
  [VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer.Inputs,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.UnifiedPC,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.UnifiedValidInit,
   VeriTile.Bench.MoeReduceAR.UnifiedCompiled.unifiedLaunch,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.DistState]
