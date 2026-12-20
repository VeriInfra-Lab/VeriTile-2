import VeriTile.Equiv.CrossFrontend
import VeriTile.Equiv.CrossFrontendSegments
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Shared Cross-Frontend Equivalence Infrastructure for nanoGPT Batch 2 (#223)

Common helpers used across the five nanoGPT Batch-2 kernel-equivalence families
(Attention Forward & Backward, Cross-Entropy, AdamW, Gradient Clipping, and
Multi-Rank DDP Allreduce):

1. `failStmt` and `stepStmtR_failStmt`: rounding-model-independent failing
   statement for guarded `AlgKernel` projections when a TileLang/Triton launch
   is called out of domain.
2. Scalar real-channel `evalOpR` and `storeRealAt` lemmas (all rounding-model
   independent, holding for every `R : RoundingModel`).
3. `crossFrontend_outputs_agree_of_run` and `distCrossFrontend_complete_matches`:
   universal projection-independent refutation engines used to prove `∀ P₂`
   negative controls across all five families.

Zero `open private`, zero `native_decide`, zero `sorry`.
-/

namespace VeriTile.Bench.NanoGPT.Equiv.Batch2

open VeriTile.Triton VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend

noncomputable section

/-- Rounding-model-independent failing statement (`floatToInt none` always returns `none`). -/
def failStmt : Stmt :=
  .assign .int [] "__batch2_fail" (.floatToInt none .real 32 (.const 0))

theorem evalOpR_failStmt_none (R : RoundingModel) (s : BlockState) :
    @evalOpR .int [] R (.floatToInt none .real 32 (.const 0)) s = none := by
  conv_lhs => unfold evalOpR

theorem stepStmtR_failStmt (R : RoundingModel) (s : BlockState) :
    stepStmtR R failStmt s = none := by
  simp [failStmt, stepStmtR, evalOpR_failStmt_none]

theorem stepStmtsR_failStmt (R : RoundingModel) (rest : List Stmt) (s : BlockState) :
    stepStmtsR R (failStmt :: rest) s = none := by
  simp [stepStmtsR, stepStmtR_failStmt]

/-- Standard `CellWrites` backed by `DistState.putCell`. -/
def stdCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s _ _ a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-! ## Rounding-model-independent scalar `.real` / `.int` `evalOpR` helpers -/

theorem evalOpR_constReal (R : RoundingModel) (x : ℝ) (s : BlockState) :
    evalOpR R (.const x) s = some (Tile.scalar (some x)) := by
  simp [-Tile.scalar_eta, evalOpR]

theorem evalOpR_constInt (R : RoundingModel) (x : Int) (s : BlockState) :
    evalOpR R (.constInt x) s = some (Tile.scalar x) := by
  simp [-Tile.scalar_eta, evalOpR]

theorem evalOpR_refScalar (R : RoundingModel) (dt : TileDType) (name : RegName) (s : BlockState) :
    evalOpR R (.ref dt [] name) s = s.regs dt [] name := by
  simp [-Tile.scalar_eta, evalOpR]

theorem evalOpR_loadReal (R : RoundingModel) (reg : RegionName) (off : Nat) (s : BlockState) :
    evalOpR R (.load .real (.region reg (.constNat off)) .none) s =
      some (Tile.scalar (some (s.readMem reg off))) := by
  simp [-Tile.scalar_eta, evalOpR, Region.cast, BlockState.readMemValue,
    BlockState.readMem, Tile.scalar]

theorem evalOpR_loadInt (R : RoundingModel) (reg : RegionName) (off : Nat) (s : BlockState) :
    evalOpR R (.load .int (.region reg (.constNat off)) .none) s =
      some (Tile.scalar (s.readMemValue .int reg off)) := by
  simp [-Tile.scalar_eta, evalOpR, Region.cast, Tile.scalar]

theorem evalOpR_addReal (R : RoundingModel) {a b : Op .real []} {s : BlockState} {x y : ℝ}
    (ha : evalOpR R a s = some (Tile.scalar (some x)))
    (hb : evalOpR R b s = some (Tile.scalar (some y))) :
    evalOpR R (.add .real .nil a b) s = some (Tile.scalar (some (x + y))) := by
  simp [-Tile.scalar_eta, evalOpR, ha, hb, Tile.bop, NumericDType.add, Tile.scalar,
    Broadcast.leftIndex, Broadcast.rightIndex, WithBot.realAdd]

theorem evalOpR_subReal (R : RoundingModel) {a b : Op .real []} {s : BlockState} {x y : ℝ}
    (ha : evalOpR R a s = some (Tile.scalar (some x)))
    (hb : evalOpR R b s = some (Tile.scalar (some y))) :
    evalOpR R (.sub .real .nil a b) s = some (Tile.scalar (some (x - y))) := by
  simp [-Tile.scalar_eta, evalOpR, ha, hb, Tile.bop, NumericDType.sub, Tile.scalar,
    Broadcast.leftIndex, Broadcast.rightIndex, WithBot.realSub]

theorem evalOpR_mulReal (R : RoundingModel) {a b : Op .real []} {s : BlockState} {x y : ℝ}
    (ha : evalOpR R a s = some (Tile.scalar (some x)))
    (hb : evalOpR R b s = some (Tile.scalar (some y))) :
    evalOpR R (.mul .real .nil a b) s = some (Tile.scalar (some (x * y))) := by
  simp [-Tile.scalar_eta, evalOpR, ha, hb, Tile.bop, NumericDType.mul, Tile.scalar,
    Broadcast.leftIndex, Broadcast.rightIndex, WithBot.realMul]

theorem evalOpR_divReal (R : RoundingModel) {a b : Op .real []} {s : BlockState} {x y : ℝ}
    (ha : evalOpR R a s = some (Tile.scalar (some x)))
    (hb : evalOpR R b s = some (Tile.scalar (some y))) :
    evalOpR R (.div .real .nil a b) s = some (Tile.scalar (some (x / y))) := by
  simp [-Tile.scalar_eta, evalOpR, ha, hb, Tile.bop, NumericDType.div, Tile.scalar,
    Broadcast.leftIndex, Broadcast.rightIndex, WithBot.realDiv]

theorem evalOpR_expReal (R : RoundingModel) {a : Op .real []} {s : BlockState} {x : ℝ}
    (ha : evalOpR R a s = some (Tile.scalar (some x))) :
    evalOpR R (.exp a) s = some (Tile.scalar (some (Real.exp x))) := by
  simp [-Tile.scalar_eta, evalOpR, ha, Tile.uop, Tile.scalar, WithBot.realExp]

theorem evalOpR_logReal (R : RoundingModel) {a : Op .real []} {s : BlockState} {x : ℝ}
    (ha : evalOpR R a s = some (Tile.scalar (some x))) :
    evalOpR R (.log a) s = some (Tile.scalar (some (Real.log x))) := by
  simp [-Tile.scalar_eta, evalOpR, ha, Tile.uop, Tile.scalar, WithBot.realLog]

theorem evalOpR_sqrtReal (R : RoundingModel) {a : Op .real []} {s : BlockState} {x : ℝ}
    (ha : evalOpR R a s = some (Tile.scalar (some x))) :
    evalOpR R (.sqrt a) s = some (Tile.scalar (some (Real.sqrt x))) := by
  simp [-Tile.scalar_eta, evalOpR, ha, Tile.uop, Tile.scalar, WithBot.realSqrt]

theorem evalOpR_leReal (R : RoundingModel) {a b : Op .real []} {s : BlockState} {x y : ℝ}
    (ha : evalOpR R a s = some (Tile.scalar (some x)))
    (hb : evalOpR R b s = some (Tile.scalar (some y))) :
    evalOpR R (.le .real .nil a b) s = some (Tile.scalar (decide (x ≤ y))) := by
  simp [-Tile.scalar_eta, evalOpR, ha, hb, Tile.cop, ComparableDType.le, Tile.scalar,
    Broadcast.leftIndex, Broadcast.rightIndex]
  funext _
  exact decide_eq_decide.mpr WithBot.coe_le_coe

theorem evalOpR_eqInt (R : RoundingModel) {a b : Op .int []} {s : BlockState} {x y : Int}
    (ha : evalOpR R a s = some (Tile.scalar x))
    (hb : evalOpR R b s = some (Tile.scalar y)) :
    evalOpR R (.eq .int .nil a b) s = some (Tile.scalar (decide (x = y))) := by
  simp [-Tile.scalar_eta, evalOpR, ha, hb, Tile.cop, ComparableDType.eq, Tile.scalar,
    Broadcast.leftIndex, Broadcast.rightIndex]

theorem evalOpR_neInt (R : RoundingModel) {a b : Op .int []} {s : BlockState} {x y : Int}
    (ha : evalOpR R a s = some (Tile.scalar x))
    (hb : evalOpR R b s = some (Tile.scalar y)) :
    evalOpR R (.ne .int .nil a b) s = some (Tile.scalar (decide (x ≠ y))) := by
  simp [-Tile.scalar_eta, evalOpR, ha, hb, Tile.cop, ComparableDType.ne, Tile.scalar,
    Broadcast.leftIndex, Broadcast.rightIndex]

theorem evalOpR_whereReal (R : RoundingModel) {c : Op .bool []} {a b : Op .real []}
    {s : BlockState} {cond : Bool} {x y : ℝ}
    (hc : evalOpR R c s = some (Tile.scalar cond))
    (ha : evalOpR R a s = some (Tile.scalar (some x)))
    (hb : evalOpR R b s = some (Tile.scalar (some y))) :
    evalOpR R (.where c a b) s = some (Tile.scalar (some (if cond then x else y))) := by
  cases cond <;>
    simp [-Tile.scalar_eta, evalOpR, hc, ha, hb, Tile.select, Tile.scalar]

/-- A single scalar `.real` store `reg[off] := val` (exact real, independent of `R`). -/
def storeRealAt (reg : RegionName) (off : Nat) (val : Op .real []) : Stmt :=
  .store .real [] (.region reg (.constNat off)) val .none

theorem stepStmtR_storeRealAt (R : RoundingModel) (reg : RegionName) (off : Nat)
    (val : Op .real []) (s : BlockState) {v : ℝ}
    (hv : evalOpR R val s = some (Tile.scalar (some v))) :
    stepStmtR R (storeRealAt reg off val) s = some (s.writeMem reg off v) := by
  simp [-Tile.scalar_eta, storeRealAt, stepStmtR, evalOpR, hv, BlockState.writeMemTypedR,
    BlockState.writeMemTyped, BlockState.writeMem, Region.cast, TileShape.allIndices,
    Tile.scalar, MemCell.real, MemCell.of]

/-- Functional memory update writing a list of `(region, offset, realValue)` entries in order. -/
def applyRealWrites (writes : List (RegionName × Nat × ℝ)) (s : BlockState) : BlockState :=
  writes.foldl (fun acc w => acc.writeMem w.1 w.2.1 w.2.2) s

theorem applyRealWrites_mem_other (writes : List (RegionName × Nat × ℝ)) (s : BlockState)
    (r : RegionName) (o : Nat) (h : ∀ w ∈ writes, w.1 ≠ r ∨ w.2.1 ≠ o) :
    (applyRealWrites writes s).mem r o = s.mem r o := by
  induction writes generalizing s with
  | nil => rfl
  | cons hd tl ih =>
    unfold applyRealWrites
    rw [List.foldl_cons]
    change (applyRealWrites tl (s.writeMem hd.1 hd.2.1 hd.2.2)).mem r o = s.mem r o
    rw [ih (s.writeMem hd.1 hd.2.1 hd.2.2) (fun w hw => h w (List.mem_cons_of_mem _ hw))]
    have hne : ¬ (r = hd.1 ∧ o = hd.2.1) := by
      rintro ⟨rfl, rfl⟩
      rcases h hd List.mem_cons_self with h1 | h2
      · exact h1 rfl
      · exact h2 rfl
    simp [BlockState.writeMem, hne]

theorem applyRealWrites_mem_of_nodup (writes : List (RegionName × Nat × ℝ))
    (hnd : (writes.map fun w => (w.1, w.2.1)).Nodup) (s : BlockState)
    {r : RegionName} {o : Nat} {v : ℝ} (hmem : (r, o, v) ∈ writes) :
    (applyRealWrites writes s).mem r o = MemCell.real v := by
  induction writes generalizing s with
  | nil => cases hmem
  | cons hd tl ih =>
    simp only [List.map_cons, List.nodup_cons] at hnd
    obtain ⟨hnotmem, hnd_tl⟩ := hnd
    unfold applyRealWrites
    rw [List.foldl_cons]
    change (applyRealWrites tl (s.writeMem hd.1 hd.2.1 hd.2.2)).mem r o = MemCell.real v
    rcases List.mem_cons.mp hmem with rfl | htl
    · rw [applyRealWrites_mem_other tl (s.writeMem r o v) r o]
      · simp [BlockState.writeMem]
      · intro w hw
        by_contra h
        push Not at h
        exact hnotmem (List.mem_map.mpr ⟨w, hw, Prod.ext h.1 h.2⟩)
    · exact ih hnd_tl (s.writeMem hd.1 hd.2.1 hd.2.2) htl

/-- Helper: two `MemCell.real` cells with distinct real numbers are distinct. -/
theorem memCell_real_ne {x y : ℝ} (hne : x ≠ y) : MemCell.real x ≠ MemCell.real y := by
  intro heq
  have h := congrArg (fun c : MemCell => c.readAs .real) heq
  simp [MemCell.real, MemCell.of, MemCell.readAs] at h
  exact hne (Option.some.inj h)

/-- Helper: `readMem` of `MemCell.real x` is `x`. -/
@[simp] theorem readMem_of_mem_real {s : BlockState} {r : RegionName} {o : Nat} {x : ℝ}
    (h : s.mem r o = MemCell.real x) : s.readMem r o = x := by
  unfold BlockState.readMem
  rw [h]
  rfl

/-- Helper: `CrossFrontendEquiv` implies that at every output port and offset,
the left and right source executions agree on `MemCell` (via `Projection.adequate`
and `GridEquiv` at `.single`). This is the universal engine behind all `∀ P₂` refutations! -/
theorem crossFrontend_outputs_agree_of_run
    {A B : Type} {a : FrontendSemantics A} {b : FrontendSemantics B}
    {left : Projection a} {right : Projection b}
    {p : A} {q : B} {R : RoundingModel} {s u v : BlockState}
    (heq : CrossFrontendEquiv left right p q R s)
    (hu : a.run p R s = some u) (hv : b.run q R s = some v)
    (i : Fin (a.outputs p).length) (off : Nat) :
    u.mem ((a.outputs p).get i) off = v.mem ((a.outputs p).get i) off := by
  rcases heq with ⟨k, l, hl, hr, -, -, -, -, hgrid⟩
  have hadL := left.adequate p k hl R s
  have hadR := right.adequate q l hr R s
  rw [hu, Option.map_some] at hadL
  rw [hv, Option.map_some] at hadR
  cases hk : execR R k s with
  | none => simp [hk] at hadL
  | some fk =>
    cases hll : execR R l s with
    | none => simp [hll] at hadR
    | some fl =>
      simp only [hk, Option.map_some, Option.some.injEq] at hadL
      simp only [hll, Option.map_some, Option.some.injEq] at hadR
      have hL : GridOutput R k .single s (fun m j n => m ((a.outputs p).get j) n)
          (fun j n => fk.mem ((a.outputs p).get j) n) :=
        (ambientOutput R k s _).mpr ⟨fk, hk, rfl⟩
      have hR := (hgrid _).mp hL
      obtain ⟨fl', hll', hobs⟩ := (ambientOutput R l s _).mp hR
      rw [hll, Option.some.injEq] at hll'
      subst hll'
      have hcell := congrFun (congrFun hobs i) off
      rw [hadL, hadR] at hcell
      exact hcell.symm

/-- Helper: `DistCrossFrontendEquiv` implies that every complete left memory
matches some complete right memory at every declared output address. This is
the universal engine behind `∀ P₂` distributed refutations! -/
theorem distCrossFrontend_complete_matches
    {A B P Q : Type} {a : DistFrontendSemantics A} {b : DistFrontendSemantics B}
    {left : DistSegmentProjection (P := P) a} {right : DistSegmentProjection (P := Q) b}
    {p : A} {q : B} {s : DistState} {mem₁ : Addr → MemCell}
    (heq : DistCrossFrontendEquiv left right p q s)
    (h1 : a.complete p s mem₁) :
    ∃ mem₂, b.complete q s mem₂ ∧
      ∀ i : Fin (a.outputs p).length, mem₁ ((a.outputs p).get i) = mem₂ ((a.outputs p).get i) := by
  rcases heq with ⟨l₁, l₂, hl, hr, -, -, -, hdist⟩
  have hco1 : CompleteOutput l₁ s (fun m i => m ((a.outputs p).get i))
      (fun i => mem₁ ((a.outputs p).get i)) := by
    obtain ⟨sched, final, run, comp, hmem⟩ := (left.adequate p l₁ hl s mem₁).mpr h1
    exact ⟨sched, final, run, comp, by rw [hmem]⟩
  obtain ⟨sched₂, final₂, run₂, comp₂, hobs⟩ := (hdist _).mp hco1
  have h2 : b.complete q s final₂.mem.cell :=
    (right.adequate q l₂ hr s final₂.mem.cell).mp ⟨sched₂, final₂, run₂, comp₂, rfl⟩
  exact ⟨final₂.mem.cell, h2, fun i => (congrFun hobs i).symm⟩

#axiomsClean stepStmtR_failStmt
#axiomsClean stepStmtR_storeRealAt
#axiomsClean crossFrontend_outputs_agree_of_run
#axiomsClean distCrossFrontend_complete_matches

end
end VeriTile.Bench.NanoGPT.Equiv.Batch2
