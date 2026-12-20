import VeriTile.Equiv.CrossFrontend
import VeriTile.Equiv.Grid
import VeriTile.TileLang.DSL.Expr
import VeriTile.TileLang.Ops.Reduce
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Shared V2.1 `CrossFrontendEquiv` infrastructure for nanoGPT Batch-1
(`bench/nanogpt/equiv/Batch1.lean`, #222).

Provides:
1. Exact-real and `RoundingModel`-faithful `AlgKernel` building blocks (`failStmt`,
   `roundVia`, `guardRoundStmt`, `guardConstExact`, `guardVecExact`, `guardIntRangeStmt`,
   `stepForLoopAuxR` induction helpers) that allow AST-driven TileLang `Projection.adequate`
   proofs to hold for EVERY `RoundingModel R` and EVERY `BlockState s` without introducing
   any new floating-point rule.
2. Shared `CrossFrontendEquiv` introduction (`crossFrontendEquiv_of_execR_agree`) and
   universal (`∀ right : Projection b`) refutation lemmas
   (`not_crossFrontendEquiv_of_run_disagree`, `not_crossFrontendEquiv_of_right_fails`).
3. `DistState` ↔ `BlockState` cell readback lemmas (`storeCell_readFloat`).

Claim boundary: exact real arithmetic (`RoundingModel.triv`) for cross-frontend
equivalence; IEEE-754 floating-point rounding bounds are tracked separately (#1677–#1691). -/
namespace VeriTile.Bench.NanoGPT.Equiv.Batch1

open Lean VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton

noncomputable section

/-! ## 1. `CrossFrontendEquiv` introduction and universal refutation -/

/-- Build frozen V2.1 `CrossFrontendEquiv` once both sides lower, expose identical
ports, and execute to `BlockState`s whose memories agree on every declared output
region. -/
theorem crossFrontendEquiv_of_execR_agree
    {A B : Type} {a : FrontendSemantics A} {b : FrontendSemantics B}
    (left : Projection a) (right : Projection b) (p : A) (q : B)
    (R : RoundingModel) (s : BlockState)
    {k l : AlgKernel} {fT fL : BlockState}
    (hL : left.lower p = some k)
    (hR : right.lower q = some l)
    (hIn : a.inputs p = b.inputs q)
    (hOut : a.outputs p = b.outputs q)
    (hExecT : execR R k s = some fT)
    (hExecL : execR R l s = some fL)
    (hAgree : ∀ (i : Fin (a.outputs p).length) (n : Nat),
      fT.mem ((a.outputs p).get i) n = fL.mem ((a.outputs p).get i) n) :
    CrossFrontendEquiv left right p q R s := by
  have hSrcT : ∃ u, a.run p R s = some u := by
    have had := left.adequate p k hL R s
    rw [hExecT] at had
    cases h : a.run p R s with
    | none => simp [h] at had
    | some u => exact ⟨u, rfl⟩
  have hSrcL : ∃ v, b.run q R s = some v := by
    have had := right.adequate q l hR R s
    rw [hExecL] at had
    cases h : b.run q R s with
    | none => simp [h] at had
    | some v => exact ⟨v, rfl⟩
  refine ⟨k, l, hL, hR, hIn, hOut, hSrcT, hSrcL, ?_⟩
  intro obs
  rw [ambientOutput, ambientOutput]
  simp only [hExecT, hExecL, Option.some.injEq, exists_eq_left']
  have hfun : (fun i n => fT.mem ((a.outputs p).get i) n) =
      (fun i n => fL.mem ((a.outputs p).get i) n) := by
    funext i n
    exact hAgree i n
  rw [hfun]

/-- Universal (`∀ right : Projection b`) V2.1 refutation: if the left projection
lowers and executes to `fT`, while the right `FrontendSemantics` executes to `fL`
whose memory disagrees with `fT` at any declared output cell, then NO `Projection`
of `b` can witness `CrossFrontendEquiv left right p q R s`. -/
theorem not_crossFrontendEquiv_of_run_disagree
    {A B : Type} {a : FrontendSemantics A} {b : FrontendSemantics B}
    (left : Projection a) (p : A) (q : B)
    (R : RoundingModel) (s : BlockState)
    {k : AlgKernel} {fT fL : BlockState}
    (hL : left.lower p = some k)
    (hExecT : execR R k s = some fT)
    (hRunR : b.run q R s = some fL)
    (idx : Fin (a.outputs p).length) (off : Nat)
    (hNe : fT.mem ((a.outputs p).get idx) off ≠ fL.mem ((a.outputs p).get idx) off) :
    ∀ right : Projection b, ¬ CrossFrontendEquiv left right p q R s := by
  intro right hEq
  rcases hEq with ⟨k', l, hlp, hrq, _, _, _, _, hGrid⟩
  have hk : k' = k := Option.some.inj (hlp.symm.trans hL)
  subst hk
  have had := right.adequate q l hrq R s
  rw [hRunR] at had
  cases hExecL : execR R l s with
  | none => simp [hExecL] at had
  | some vL =>
    simp only [hExecL, Option.map_some, Option.some.injEq] at had
    have hObs := hGrid (fun i n => fT.mem ((a.outputs p).get i) n)
    simp only [ambientOutput, hExecT, hExecL, Option.some.injEq, exists_eq_left'] at hObs
    have hEqObs : (fun i n => fT.mem ((a.outputs p).get i) n) =
        (fun i n => vL.mem ((a.outputs p).get i) n) := (hObs.mp trivial).symm
    have hCell : fT.mem ((a.outputs p).get idx) off = vL.mem ((a.outputs p).get idx) off :=
      congrFun (congrFun hEqObs idx) off
    rw [had] at hCell
    exact hNe hCell

/-- Universal (`∀ right : Projection b`) V2.1 refutation when the right frontend fails
to execute `q` on `(R, s)`. -/
theorem not_crossFrontendEquiv_of_right_fails
    {A B : Type} {a : FrontendSemantics A} {b : FrontendSemantics B}
    (left : Projection a) (p : A) (q : B)
    (R : RoundingModel) (s : BlockState)
    (hFail : b.run q R s = none) :
    ∀ right : Projection b, ¬ CrossFrontendEquiv left right p q R s := by
  intro right hEq
  rcases hEq with ⟨_, _, _, _, _, _, _, ⟨v, hv⟩, _⟩
  rw [hFail] at hv
  cases hv

/-! ## 2. `RoundingModel`-faithful `AlgKernel` building blocks -/

/-- A statement whose `stepStmtR R` unconditionally fails (`none`) for every `R` and `s`. -/
def failStmt : Stmt :=
  .assign .int [] "__fail" (.floatToInt none .real 32 (.const 0))

theorem evalOpR_floatToInt_none (R : RoundingModel) (s : BlockState) :
    @evalOpR .int [] R (.floatToInt none .real 32 (.const 0)) s = none := by
  conv_lhs => unfold evalOpR

theorem stepStmtR_failStmt (R : RoundingModel) (s : BlockState) :
    stepStmtR R failStmt s = none := by
  simp [failStmt, stepStmtR, evalOpR_floatToInt_none]

/-- Round a `.real` scalar expression through float dtype `d` and cast back to `.real`. -/
def roundVia (d : FloatDType) (e : Op .real []) : Op .real [] :=
  .castFloat d .real (.castFloat .real d e)

theorem evalOpR_roundVia (R : RoundingModel) (d : FloatDType) (e : Op .real [])
    (s : BlockState) (v : ℝ)
    (he : evalOpR R e s = some (Tile.scalar (some v))) :
    evalOpR R (roundVia d e) s = some (Tile.scalar (some (R.round d v))) := by
  unfold roundVia
  have h1 : evalOpR R (.castFloat .real d e) s =
      some ⟨fun _ => R.cast .real d (some v)⟩ := by
    refine (evalOpR_castFloat R .real d e s).trans ?_
    erw [he]
    rfl
  refine (evalOpR_castFloat R d .real (.castFloat .real d e) s).trans ?_
  rw [h1]
  simp only [bind, Option.bind, Tile.scalar, RoundingModel.cast,
    FloatDType.toWithBot, RoundingModel.roundW, WithBot.map]
  congr 1
  ext ⟨⟩
  cases d <;> simp [FloatDType.ofWithBot, RoundingModel.round_real_apply]

/-- Guard statement checking `R.round d v = v` on a scalar `.real` expression `e`:
succeeds without changing `s` when representable, and fails (`none`) otherwise. -/
def guardRoundStmt (d : FloatDType) (e : Op .real []) : Stmt :=
  .ifThenElse (.eq .real .nil (roundVia d e) e) [] [failStmt]

theorem stepStmtR_guardRoundStmt (R : RoundingModel) (d : FloatDType) (e : Op .real [])
    (s : BlockState) (v : ℝ)
    (he : evalOpR R e s = some (Tile.scalar (some v))) :
    stepStmtR R (guardRoundStmt d e) s =
      if R.round d v = v then some s else none := by
  unfold guardRoundStmt
  have hrv := evalOpR_roundVia R d e s v he
  have hcmp : evalOpR R (.eq .real .nil (roundVia d e) e) s =
      some (Tile.scalar (decide (R.round d v = v))) := by
    conv_lhs => unfold evalOpR
    rw [hrv, he]
    simp only [bind, Option.bind, Tile.cop, ComparableDType.eq,
      Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
    congr 1
    ext ⟨⟩
    dsimp only
    by_cases h : R.round d v = v
    · simp [h]
    · simp only [h, decide_false, decide_eq_false_iff_not]
      exact fun hs => h (Option.some.inj hs)
  simp only [stepStmtR, hcmp, bind, Option.bind, Tile.scalar]
  by_cases h : R.round d v = v
  · simp [h, stepStmtsR]
  · simp [h, stepStmtsR, stepStmtR_failStmt]

/-- Guard checking that a constant `c : ℝ` is exact under `R.round d`. -/
def guardConstExact (d : FloatDType) (c : ℝ) : Stmt :=
  guardRoundStmt d (.const c)

theorem stepStmtR_guardConstExact (R : RoundingModel) (d : FloatDType) (c : ℝ)
    (s : BlockState) :
    stepStmtR R (guardConstExact d c) s =
      if R.round d c = c then some s else none := by
  exact stepStmtR_guardRoundStmt R d (.const c) s c (by simp only [evalOpR, Tile.scalar])

/-- Guard loop checking `∀ i < n, R.round d (s.readMem reg i) = s.readMem reg i`. -/
def guardVecExact (d : FloatDType) (reg : RegionName) (n : Nat) : Stmt :=
  .forLoop "__gi" n
    [guardRoundStmt d (.load .real (.region reg (.ref .nat [] "__gi")) .none)]

theorem stepForLoopAuxR_guardVecExact (R : RoundingModel) (d : FloatDType)
    (reg : RegionName) (n : Nat) :
    ∀ (k : Nat) (_hk : k ≤ n) (s : BlockState),
      (∃ s', stepForLoopAuxR R "__gi" k n
          [guardRoundStmt d (.load .real (.region reg (.ref .nat [] "__gi")) .none)] s = some s' ∧
          s'.mem = s.mem) ∧
      (∀ i, k ≤ i → i < n → R.round d (s.readMem reg i) = s.readMem reg i)
      ∨
      (stepForLoopAuxR R "__gi" k n
          [guardRoundStmt d (.load .real (.region reg (.ref .nat [] "__gi")) .none)] s = none ∧
       ∃ i, k ≤ i ∧ i < n ∧ R.round d (s.readMem reg i) ≠ s.readMem reg i) := by
  intro k hk s
  induction hrem : n - k generalizing k s with
  | zero =>
    have hkeq : k = n := by omega
    subst hkeq
    left
    refine ⟨⟨s, ?_, rfl⟩, fun i h1 h2 => by omega⟩
    unfold stepForLoopAuxR
    simp
  | succ rem ih =>
    have hlt : k < n := by omega
    have hload : evalOpR R (.load .real (.region reg (.ref .nat [] "__gi")) .none)
        (s.setReg "__gi" .nat [] (Tile.scalar k)) =
        some (Tile.scalar (some (s.readMem reg k))) := by
      simp [evalOpR, BlockState.setReg, BlockState.readMemValue, BlockState.readMemAs,
        BlockState.readMem, -Tile.scalar_eta]
      cases hc : (s.mem reg k).readAs .real with
      | none => rfl
      | some v =>
        cases v with
        | none => rfl
        | some r => rfl
    have hstep := stepStmtR_guardRoundStmt R d
      (.load .real (.region reg (.ref .nat [] "__gi")) .none)
      (s.setReg "__gi" .nat [] (Tile.scalar k)) (s.readMem reg k) hload
    by_cases hcur : R.round d (s.readMem reg k) = s.readMem reg k
    · have hbody : stepStmtsR R
          [guardRoundStmt d (.load .real (.region reg (.ref .nat [] "__gi")) .none)]
          (s.setReg "__gi" .nat [] (Tile.scalar k)) =
          some (s.setReg "__gi" .nat [] (Tile.scalar k)) := by
        simp [stepStmtsR, hstep, hcur]
      have hrec := ih (k + 1) (by omega) (s.setReg "__gi" .nat [] (Tile.scalar k)) (by omega)
      rcases hrec with ⟨⟨s', hs', hmem'⟩, hall⟩ | ⟨hnone, ⟨i, hi1, hi2, hne⟩⟩
      · left
        refine ⟨⟨s', ?_, hmem'⟩, ?_⟩
        · unfold stepForLoopAuxR
          simp [hlt, hbody, hs']
        · intro i hi1 hi2
          by_cases hik : i = k
          · subst hik; exact hcur
          · exact hall i (by omega) hi2
      · right
        refine ⟨?_, ⟨i, by omega, hi2, hne⟩⟩
        unfold stepForLoopAuxR
        simp [hlt, hbody, hnone]
    · right
      refine ⟨?_, ⟨k, le_refl k, hlt, hcur⟩⟩
      unfold stepForLoopAuxR
      simp [hlt, stepStmtsR, hstep, hcur]

theorem stepStmtR_guardVecExact_ok (R : RoundingModel) (d : FloatDType)
    (reg : RegionName) (n : Nat) (s : BlockState)
    (hAll : ∀ i : Fin n, R.round d (s.readMem reg i.val) = s.readMem reg i.val) :
    ∃ s', stepStmtR R (guardVecExact d reg n) s = some s' ∧ s'.mem = s.mem := by
  rcases stepForLoopAuxR_guardVecExact R d reg n 0 (Nat.zero_le n) s with
    ⟨⟨s', hs', hmem'⟩, _⟩ | ⟨_, ⟨i, _, hi, hne⟩⟩
  · refine ⟨s', ?_, hmem'⟩
    simpa [guardVecExact, stepStmtR] using hs'
  · exact absurd (hAll ⟨i, hi⟩) hne

theorem stepStmtR_guardVecExact_fail (R : RoundingModel) (d : FloatDType)
    (reg : RegionName) (n : Nat) (s : BlockState)
    (hFail : ¬ ∀ i : Fin n, R.round d (s.readMem reg i.val) = s.readMem reg i.val) :
    stepStmtR R (guardVecExact d reg n) s = none := by
  rcases stepForLoopAuxR_guardVecExact R d reg n 0 (Nat.zero_le n) s with
    ⟨_, hall⟩ | ⟨hnone, _⟩
  · exact absurd (fun (i : Fin n) => hall i.val (Nat.zero_le _) i.isLt) hFail
  · simpa [guardVecExact, stepStmtR] using hnone

/-- Guard loop checking `∀ n < N, 0 ≤ s.readMemValue .int reg n ∧ s.readMemValue .int reg n < V`. -/
def guardIntRangeStmt (reg : RegionName) (N V : Nat) : Stmt :=
  .forLoop "__gn" N
    [ .assign .int [] "__gid" (.load .int (.region reg (.ref .nat [] "__gn")) .none),
      .ifThenElse (.le .int .nil (.constInt 0) (.ref .int [] "__gid")) [] [failStmt],
      .ifThenElse (.lt .int .nil (.ref .int [] "__gid") (.constInt (V : Int))) [] [failStmt] ]

theorem stepForLoopAuxR_guardIntRange (R : RoundingModel) (reg : RegionName) (N V : Nat) :
    ∀ (k : Nat) (_hk : k ≤ N) (s : BlockState),
      (∃ s', stepForLoopAuxR R "__gn" k N
          [ .assign .int [] "__gid" (.load .int (.region reg (.ref .nat [] "__gn")) .none),
            .ifThenElse (.le .int .nil (.constInt 0) (.ref .int [] "__gid")) [] [failStmt],
            .ifThenElse (.lt .int .nil (.ref .int [] "__gid") (.constInt (V : Int))) [] [failStmt] ] s = some s' ∧
          s'.mem = s.mem) ∧
      (∀ i, k ≤ i → i < N → 0 ≤ s.readMemValue .int reg i ∧ s.readMemValue .int reg i < (V : Int))
      ∨
      (stepForLoopAuxR R "__gn" k N
          [ .assign .int [] "__gid" (.load .int (.region reg (.ref .nat [] "__gn")) .none),
            .ifThenElse (.le .int .nil (.constInt 0) (.ref .int [] "__gid")) [] [failStmt],
            .ifThenElse (.lt .int .nil (.ref .int [] "__gid") (.constInt (V : Int))) [] [failStmt] ] s = none ∧
       ∃ i, k ≤ i ∧ i < N ∧ ¬ (0 ≤ s.readMemValue .int reg i ∧ s.readMemValue .int reg i < (V : Int))) := by
  intro k hk s
  induction hrem : N - k generalizing k s with
  | zero =>
    have hkeq : k = N := by omega
    subst hkeq
    left
    refine ⟨⟨s, ?_, rfl⟩, fun i h1 h2 => by omega⟩
    unfold stepForLoopAuxR
    simp
  | succ rem ih =>
    have hlt : k < N := by omega
    let s0 := s.setReg "__gn" .nat [] (Tile.scalar k)
    let s1 := s0.setReg "__gid" .int [] (Tile.scalar (s.readMemValue .int reg k))
    have hload : evalOpR R (.load .int (.region reg (.ref .nat [] "__gn")) .none) s0 =
        some (Tile.scalar (s.readMemValue .int reg k)) := by
      simp [s0, evalOpR, BlockState.setReg, Tile.scalar, -Tile.scalar_eta]
      rfl
    have hst1 : stepStmtR R
        (.assign .int [] "__gid" (.load .int (.region reg (.ref .nat [] "__gn")) .none)) s0 = some s1 := by
      conv_lhs => unfold stepStmtR
      rw [hload]
      rfl
    have href : evalOpR R (.ref .int [] "__gid") s1 = some (Tile.scalar (s.readMemValue .int reg k)) := by
      simp [s1, evalOpR, BlockState.setReg]
    by_cases hlo : (0 : Int) ≤ s.readMemValue .int reg k
    · have hst2 : stepStmtR R
          (.ifThenElse (.le .int .nil (.constInt 0) (.ref .int [] "__gid")) [] [failStmt]) s1 = some s1 := by
        simp [stepStmtR, evalOpR, href, Tile.cop, ComparableDType.le,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, hlo, stepStmtsR, -Tile.scalar_eta]
      by_cases hhi : s.readMemValue .int reg k < (V : Int)
      · have hst3 : stepStmtR R
            (.ifThenElse (.lt .int .nil (.ref .int [] "__gid") (.constInt (V : Int))) [] [failStmt]) s1 = some s1 := by
          simp [stepStmtR, evalOpR, href, Tile.cop, ComparableDType.lt,
            Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, hhi, stepStmtsR, -Tile.scalar_eta]
        have hbody : stepStmtsR R
            [ .assign .int [] "__gid" (.load .int (.region reg (.ref .nat [] "__gn")) .none),
              .ifThenElse (.le .int .nil (.constInt 0) (.ref .int [] "__gid")) [] [failStmt],
              .ifThenElse (.lt .int .nil (.ref .int [] "__gid") (.constInt (V : Int))) [] [failStmt] ] s0 = some s1 := by
          simp [stepStmtsR, hst1, hst2, hst3]
        have hmem1 : s1.mem = s.mem := rfl
        have hrec := ih (k + 1) (by omega) s1 (by omega)
        rcases hrec with ⟨⟨s', hs', hmem'⟩, hall⟩ | ⟨hnone, ⟨i, hi1, hi2, hne⟩⟩
        · left
          refine ⟨⟨s', ?_, hmem'.trans hmem1⟩, ?_⟩
          · unfold stepForLoopAuxR
            simp [hlt, s0, hbody, hs']
          · intro i hi1 hi2
            by_cases hik : i = k
            · subst hik; exact ⟨hlo, hhi⟩
            · exact hall i (by omega) hi2
        · right
          refine ⟨?_, ⟨i, by omega, hi2, hne⟩⟩
          unfold stepForLoopAuxR
          simp [hlt, s0, hbody, hnone]
      · right
        have hst3 : stepStmtR R
            (.ifThenElse (.lt .int .nil (.ref .int [] "__gid") (.constInt (V : Int))) [] [failStmt]) s1 = none := by
          simp [stepStmtR, evalOpR, href, Tile.cop, ComparableDType.lt,
            Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, hhi, stepStmtsR,
            stepStmtR_failStmt, -Tile.scalar_eta]
        refine ⟨?_, ⟨k, le_refl k, hlt, fun h => hhi h.2⟩⟩
        unfold stepForLoopAuxR
        simp [hlt, s0, stepStmtsR, hst1, hst2, hst3]
    · right
      have hst2 : stepStmtR R
          (.ifThenElse (.le .int .nil (.constInt 0) (.ref .int [] "__gid")) [] [failStmt]) s1 = none := by
        simp [stepStmtR, evalOpR, href, Tile.cop, ComparableDType.le,
          Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, hlo, stepStmtsR,
          stepStmtR_failStmt, -Tile.scalar_eta]
      refine ⟨?_, ⟨k, le_refl k, hlt, fun h => hlo h.1⟩⟩
      unfold stepForLoopAuxR
      simp [hlt, s0, stepStmtsR, hst1, hst2]

theorem stepStmtR_guardIntRange_ok (R : RoundingModel) (reg : RegionName) (N V : Nat)
    (s : BlockState)
    (hAll : ∀ i : Fin N, 0 ≤ s.readMemValue .int reg i.val ∧ s.readMemValue .int reg i.val < (V : Int)) :
    ∃ s', stepStmtR R (guardIntRangeStmt reg N V) s = some s' ∧ s'.mem = s.mem := by
  rcases stepForLoopAuxR_guardIntRange R reg N V 0 (Nat.zero_le N) s with
    ⟨⟨s', hs', hmem'⟩, _⟩ | ⟨_, ⟨i, _, hi, hne⟩⟩
  · refine ⟨s', ?_, hmem'⟩
    simpa [guardIntRangeStmt, stepStmtR] using hs'
  · exact absurd (hAll ⟨i, hi⟩) hne

theorem stepStmtR_guardIntRange_fail (R : RoundingModel) (reg : RegionName) (N V : Nat)
    (s : BlockState)
    (hFail : ¬ ∀ i : Fin N, 0 ≤ s.readMemValue .int reg i.val ∧ s.readMemValue .int reg i.val < (V : Int)) :
    stepStmtR R (guardIntRangeStmt reg N V) s = none := by
  rcases stepForLoopAuxR_guardIntRange R reg N V 0 (Nat.zero_le N) s with
    ⟨_, hall⟩ | ⟨hnone, _⟩
  · exact absurd (fun (i : Fin N) => hall i.val (Nat.zero_le _) i.isLt) hFail
  · simpa [guardIntRangeStmt, stepStmtR] using hnone

/-! ## 3. `DistState` ↔ `BlockState` readback helpers -/

/-- Global rank-0 `Addr` for TileLang buffer `name` at offset `off`. -/
def globalAddr (name : Name) (off : Nat) : Addr :=
  ⟨.global 0, ⟨name.toString⟩, off⟩

/-- In-kernel case split for `(Lean.Name.str .anonymous s).toString`: either unescaped `s`
or guillemet-escaped `«s»`. -/
theorem simpleName_toString_cases (s : String) :
    (Lean.Name.str .anonymous s).toString = s ∨
      (Lean.Name.str .anonymous s).toString =
        Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString := by
  unfold Lean.Name.toString Lean.Name.toStringWithToken
  suffices h : ∀ esc : Bool,
      Lean.Name.toStringWithSep "." esc (.str .anonymous s) = s ∨
        Lean.Name.toStringWithSep "." esc (.str .anonymous s) =
          Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString from h _
  intro esc
  cases esc with
  | «false» => exact Or.inl rfl
  | «true» =>
    change (Lean.Name.escapePart s Bool.false).getD s = s ∨
      (Lean.Name.escapePart s Bool.false).getD s =
        Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString
    unfold Lean.Name.escapePart
    split
    · split
      · exact Or.inl rfl
      · split
        · exact Or.inl rfl
        · exact Or.inr rfl
    · exact Or.inr rfl

/-- In-kernel inequality `(Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString`. -/
theorem simpleName_toString_ne {s₁ s₂ : String}
    (h1 : s₁ ≠ s₂)
    (h2 : s₁ ≠ Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString)
    (h3 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠ s₂)
    (h4 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠
          Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString) :
    (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString := by
  rcases simpleName_toString_cases s₁ with ha | ha <;>
    rcases simpleName_toString_cases s₂ with hb | hb <;>
    rw [ha, hb]
  · exact h1
  · exact h2
  · exact h3
  · exact h4

theorem simpleName_region_ne {s₁ s₂ : String}
    (h1 : s₁ ≠ s₂)
    (h2 : s₁ ≠ Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString)
    (h3 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠ s₂)
    (h4 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠
          Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString) :
    (⟨(Lean.Name.str .anonymous s₁).toString⟩ : RegionName) ≠
      ⟨(Lean.Name.str .anonymous s₂).toString⟩ :=
  fun h => simpleName_toString_ne h1 h2 h3 h4 (by injection h)

/-- Exact readback of `Expr.storeCell R (.global 0) d src (some v)` through `readFloat d`. -/
theorem storeCell_readFloat (R : RoundingModel) (d src : FloatDType) (v : ℝ) :
    readFloat d (Expr.storeCell R (.global 0) d src (some v)) = some (R.round d v) := by
  cases d <;>
    simp [Expr.storeCell, readFloat, FloatDType.ofReal, FloatDType.ofWithBot,
      FloatDType.toWithBot, FloatDType.storeValue, RoundingModel.storeValue,
      MemCell.readAs, MemCell.of, RoundingModel.round_real_apply]

/-- Overwrite a contiguous range `out[0..n)` of `s.mem` with `.real` cells read from
TileLang buffer `tlBuf` of dtype `d` in `σ`, leaving every other cell equal to `s.mem`. -/
def projectVecOut (s : BlockState) (out : RegionName) (tlBuf : Name)
    (d : FloatDType) (n : Nat) (σ : DistState) : BlockState :=
  { s with
    mem := fun r o =>
      if r = out ∧ o < n then
        MemCell.of .real (readFloat d (σ.cell (globalAddr tlBuf o)))
      else
        s.mem r o }

/-- Generic loop-based vector store `for i in 0..n: out[i] = val(i)` execution lemma. -/
theorem stepForLoopAuxR_vecStore (R : RoundingModel)
    (idx : RegName) (out : RegionName) (n : Nat)
    (body : List Stmt) (val : Nat → ℝ) (s0 : BlockState)
    (hstep : ∀ (i : Nat) (_hi : i < n) (st : BlockState),
        (∀ r o, (r ≠ out ∨ i ≤ o) → st.mem r o = s0.mem r o) →
        ∃ st', stepStmtsR R body (st.setReg idx .nat [] (Tile.scalar i)) = some st' ∧
          st'.mem out i = MemCell.of .real (some (val i)) ∧
          ∀ r o, (r ≠ out ∨ o ≠ i) → st'.mem r o = st.mem r o) :
    ∀ (k : Nat) (_hk : k ≤ n) (st : BlockState),
      (∀ i < k, st.mem out i = MemCell.of .real (some (val i))) →
      (∀ r o, (r ≠ out ∨ k ≤ o) → st.mem r o = s0.mem r o) →
      ∃ sf, stepForLoopAuxR R idx k n body st = some sf ∧
        (∀ i < n, sf.mem out i = MemCell.of .real (some (val i))) ∧
        (∀ r o, (r ≠ out ∨ n ≤ o) → sf.mem r o = s0.mem r o) := by
  intro k hk st hprev hrest
  induction hrem : n - k generalizing k st with
  | zero =>
    have hkeq : k = n := by omega
    subst hkeq
    refine ⟨st, ?_, hprev, hrest⟩
    unfold stepForLoopAuxR
    simp
  | succ rem ih =>
    have hlt : k < n := by omega
    obtain ⟨st', hbody, hcur, hpres⟩ := hstep k hlt st hrest
    have hprev' : ∀ i < k + 1, st'.mem out i = MemCell.of .real (some (val i)) := by
      intro i hi
      by_cases hik : i = k
      · subst hik; exact hcur
      · rw [hpres out i (Or.inr hik)]
        exact hprev i (by omega)
    have hrest' : ∀ r o, (r ≠ out ∨ k + 1 ≤ o) → st'.mem r o = s0.mem r o := by
      intro r o hcond
      have hne : r ≠ out ∨ o ≠ k := by
        rcases hcond with hr | ho
        · exact Or.inl hr
        · exact Or.inr (by omega)
      rw [hpres r o hne]
      exact hrest r o (by rcases hcond with hr | ho; exact Or.inl hr; exact Or.inr (by omega))
    obtain ⟨sf, hloop, hfin, hout⟩ := ih (k + 1) (by omega) st' hprev' hrest' (by omega)
    refine ⟨sf, ?_, hfin, hout⟩
    unfold stepForLoopAuxR
    simp [hlt, hbody, hloop]

/-- Build a `BlockState` from a total `RegionName → Nat → MemCell` memory map (with pids 0). -/
def mkBlockState (m : RegionName → Nat → MemCell) (p0 : Nat := 0) (p1 : Nat := 0) : BlockState :=
  { (default : BlockState) with
    pids := fun i => if i = 0 then p0 else if i = 1 then p1 else 0
    mem := m }

/-- Helper: `readMem` of `MemCell.of .real (some v)` is `v`. -/
theorem readMem_of_real (s : BlockState) (r : RegionName) (o : Nat) (v : ℝ)
    (h : s.mem r o = MemCell.of .real (some v)) :
    s.readMem r o = v := by
  unfold BlockState.readMem
  rw [h]
  rfl

/-- Helper: `readMemValue .int` of `MemCell.of .int z` is `z`. -/
theorem readMemValue_int_of_int (s : BlockState) (r : RegionName) (o : Nat) (z : ℤ)
    (h : s.mem r o = MemCell.of .int z) :
    s.readMemValue .int r o = z := by
  unfold BlockState.readMemValue BlockState.readMemTyped
  rw [h]
  rfl

/-- Reusable `.real` scalar load evaluation under any `RoundingModel R`. -/
theorem evalOpR_load_real (R : RoundingModel) (reg : RegionName) (idx : Op .nat [])
    (s : BlockState) (off : Nat)
    (hi : evalOpR R idx s = some (Tile.scalar off)) :
    evalOpR R (.load .real (.region reg idx) .none) s =
      some (Tile.scalar (some (s.readMem reg off))) := by
  conv_lhs => unfold evalOpR
  dsimp only [bind, Option.bind]
  rw [hi]
  simp only [Tile.scalar, Region.cast, ↓reduceIte, BlockState.readMemValue,
    BlockState.readMemAs, BlockState.readMem]
  congr 1; ext ⟨⟩
  dsimp only
  cases reg with | mk nm =>
  dsimp only [FloatDType.toTileDType]
  cases (s.mem ⟨nm⟩ off).readAs .real with
  | none => rfl
  | some v => cases v <;> rfl

/-- Reusable `.real` scalar store evaluation under any `RoundingModel R`. -/
theorem stepStmtR_store_real (R : RoundingModel) (out : RegionName) (idx : Op .nat [])
    (val : Op .real []) (s : BlockState) (off : Nat) (v : ℝ)
    (hi : evalOpR R idx s = some (Tile.scalar off))
    (hv : evalOpR R val s = some (Tile.scalar (some v))) :
    stepStmtR R (.store .real [] (.region out idx) val .none) s =
      some (s.writeMemTyped .real out off (some v)) := by
  conv_lhs => unfold stepStmtR
  rw [hv]
  dsimp only [bind, Option.bind]
  rw [hi]
  simp only [Tile.scalar, TileShape.allIndices, List.foldl_cons, List.foldl_nil,
    ↓reduceIte, Region.cast, BlockState.writeMemTypedR, BlockState.writeMemTyped,
    BlockState.writeMemAs, FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot]

theorem writeMemTyped_real_hit (s : BlockState) (out : RegionName) (off : Nat) (v : ℝ) :
    (s.writeMemTyped .real out off (some v)).mem out off = MemCell.of .real (some v) := by
  simp [BlockState.writeMemTyped, BlockState.writeMemAs]

theorem writeMemTyped_real_miss (s : BlockState) (out r : RegionName) (off o : Nat) (v : ℝ)
    (hne : r ≠ out ∨ o ≠ off) :
    (s.writeMemTyped .real out off (some v)).mem r o = s.mem r o := by
  rcases hne with hr | ho
  · simp [BlockState.writeMemTyped, BlockState.writeMemAs, hr]
  · simp [BlockState.writeMemTyped, BlockState.writeMemAs, ho]

/-- `execR R` on a single-statement `forLoop` `Kernel`. -/
theorem execR_forLoop_single (R : RoundingModel) (ins outs : List RegionName)
    (idx : RegName) (n : Nat) (body : List Stmt) (s : BlockState) :
    execR R ⟨ins, outs, [.forLoop idx n body]⟩ s = stepForLoopAuxR R idx 0 n body s := by
  unfold execR stepStmtsR stepStmtR
  cases h : stepForLoopAuxR R idx 0 n body s <;> simp [stepStmtsR]

#axiomsClean crossFrontendEquiv_of_execR_agree
#axiomsClean not_crossFrontendEquiv_of_run_disagree
#axiomsClean not_crossFrontendEquiv_of_right_fails
#axiomsClean stepStmtR_guardVecExact_ok
#axiomsClean stepStmtR_guardVecExact_fail
#axiomsClean stepStmtR_guardIntRange_ok
#axiomsClean stepStmtR_guardIntRange_fail
#axiomsClean storeCell_readFloat
#axiomsClean stepForLoopAuxR_vecStore

end
end VeriTile.Bench.NanoGPT.Equiv.Batch1
