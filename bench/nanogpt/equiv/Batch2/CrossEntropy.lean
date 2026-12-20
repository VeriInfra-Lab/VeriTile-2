import bench.nanogpt.equiv.Batch2.Common
import bench.nanogpt.cross_entropy.triton.GridCorrect
import bench.nanogpt.cross_entropy.tilelang.Correct

/-!
# Cross-Frontend Equivalence for nanoGPT Cross-Entropy (#223 Batch 2)

Proves frozen `VeriTile.Equiv.CrossFrontendEquiv` (`original ≡[R] candidate`,
`RoundingModel.triv`) between:
- **Triton** (`bench/nanogpt/cross_entropy/triton/GridCorrect.lean`):
  the three-stage `AlgorithmExecution` (`fullStages`, `rowFwdSource` → `meanSource` → `bwdSource`)
  proved correct in `crossEntropy_nanoGPT_ordinary_correct`, and
- **TileLang** (`bench/nanogpt/cross_entropy/tilelang/{Kernels,Correct}.lean`):
  the quoted `Program` triple `(rowFwdBound N V, meanBound N, bwdBound N V)` (bound from
  `rowFwdKernel`, `meanKernel`, `bwdKernel` via `*_bind`), executed through the landed
  A5.2/A5.5/A5.7 contract runner `execFull` (`full_active_correct`, `full_allIgnored_correct`).

Covers **both** active batches (`0 < activeCount`) and all-ignored batches (`activeCount = 0`).

Includes:
- `crossEntropy_crossFrontend_equiv` and `crossEntropy_crossFrontend_equiv_of_bind` (universal over
  all `N > 0`, `0 < V < 2^31`, `V ≤ BLOCK_V`, `N ≤ CHUNKS * TILE`, arbitrary `Nodup` covering
  schedules/permutations, and every valid `BlockState s`),
- `crossEntropy_countAll_not_crossFrontend`: universal (`∀ P₂`) cross-frontend refutation showing
  that replacing `meanBound 2` with the landed count-all kernel `meanCountAllBound 2` (dividing by
  `N` instead of `activeCount`) breaks `CrossFrontendEquiv` on a mixed active/ignored batch
  `ceNegInit`,
- `crossEntropy_negInit_positive`: passing positive witness on the exact same `ceNegInit` state.

Zero `open private`, zero `native_decide`, zero `sorry`, `#print_trust_assumptions: none`.
-/

namespace VeriTile.Bench.NanoGPT.Equiv.Batch2.CrossEntropy

open VeriTile.Triton VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.Bench.NanoGPT.CrossEntropy
open VeriTile.Bench.NanoGPT.Equiv.Batch2
open scoped BigOperators

noncomputable section

set_option maxRecDepth 4096
set_option maxHeartbeats 4000000

/-! ## Section 1: Shared Canonical Input-Reading `AlgKernel` (`crossEntropyCanonAlg`) -/

private theorem evalOpR_leInt (R : RoundingModel) {a b : Op .int []} {s : BlockState} {x y : Int}
    (ha : evalOpR R a s = some (Tile.scalar x))
    (hb : evalOpR R b s = some (Tile.scalar y)) :
    evalOpR R (.le .int .nil a b) s = some (Tile.scalar (decide (x ≤ y))) := by
  simp [-Tile.scalar_eta, evalOpR, ha, hb, Tile.cop, ComparableDType.le, Tile.scalar,
    Broadcast.leftIndex, Broadcast.rightIndex]

private theorem evalOpR_ltInt (R : RoundingModel) {a b : Op .int []} {s : BlockState} {x y : Int}
    (ha : evalOpR R a s = some (Tile.scalar x))
    (hb : evalOpR R b s = some (Tile.scalar y)) :
    evalOpR R (.lt .int .nil a b) s = some (Tile.scalar (decide (x < y))) := by
  simp [-Tile.scalar_eta, evalOpR, ha, hb, Tile.cop, ComparableDType.lt, Tile.scalar,
    Broadcast.leftIndex, Broadcast.rightIndex]

private theorem evalOpR_foldl_add {α : Type} (R : RoundingModel) (s : BlockState)
    (l : List α) (fOp : α → Op .real []) (fVal : α → ℝ)
    (hf : ∀ a ∈ l, evalOpR R (fOp a) s = some (Tile.scalar (some (fVal a)))) :
    ∀ (initOp : Op .real []) (initVal : ℝ),
      evalOpR R initOp s = some (Tile.scalar (some initVal)) →
      evalOpR R (l.foldl (fun acc a => .add .real .nil acc (fOp a)) initOp) s =
        some (Tile.scalar (some (initVal + (l.map fVal).sum))) := by
  induction l with
  | nil =>
    intro initOp initVal hinit
    simpa using hinit
  | cons a rest ih =>
    intro initOp initVal hinit
    have ha := hf a List.mem_cons_self
    have hstep := evalOpR_addReal R hinit ha
    have hrest := ih (fun b hb => hf b (List.mem_cons_of_mem a hb))
      (.add .real .nil initOp (fOp a)) (initVal + fVal a) hstep
    simpa [List.foldl_cons, List.map_cons, List.sum_cons, add_assoc] using hrest

private theorem stepStmtsR_append_ce (R : RoundingModel) (a b : List Stmt) (s : BlockState) :
    stepStmtsR R (a ++ b) s = (stepStmtsR R a s).bind (stepStmtsR R b) := by
  induction a generalizing s with
  | nil => simp [stepStmtsR]
  | cons st ss ih =>
    simp only [List.cons_append, stepStmtsR]
    cases stepStmtR R st s <;> simp [ih]

/-- Guard statement checking `targets[i] = -1 ∨ (0 ≤ targets[i] ∧ targets[i] < V)`. -/
def checkTargetStmt (targetsReg : RegionName) (V : Nat) (i : Nat) : Stmt :=
  let t : Op .int [] := .load .int (.region targetsReg (.constNat i)) .none
  .ifThenElse (.eq .int .nil t (.constInt ignoreIndex)) []
    [.ifThenElse (.le .int .nil (.constInt 0) t)
      [.ifThenElse (.lt .int .nil t (.constInt (V : Int))) [] [failStmt]]
      [failStmt]]

def checkAllTargetsStmts (targetsReg : RegionName) (N V : Nat) : List Stmt :=
  (List.finRange N).map fun i => checkTargetStmt targetsReg V i.val

private theorem stepStmtR_checkTargetStmt_ok (R : RoundingModel) (targetsReg : RegionName)
    (V i : Nat) (s : BlockState)
    (hv : s.readMemValue .int targetsReg i ≠ ignoreIndex →
      0 ≤ s.readMemValue .int targetsReg i ∧ s.readMemValue .int targetsReg i < (V : Int)) :
    stepStmtR R (checkTargetStmt targetsReg V i) s = some s := by
  set t := s.readMemValue .int targetsReg i
  have hload : evalOpR R (.load .int (.region targetsReg (.constNat i)) .none) s =
      some (Tile.scalar t) := evalOpR_loadInt R targetsReg i s
  have heq := evalOpR_eqInt R hload (evalOpR_constInt R ignoreIndex s)
  unfold checkTargetStmt
  by_cases hign : t = ignoreIndex
  · simp [-Tile.scalar_eta, stepStmtR, heq, Tile.scalar, hign, stepStmtsR]
  · obtain ⟨h0, hlt⟩ := hv hign
    have hle := evalOpR_leInt R (evalOpR_constInt R 0 s) hload
    have hltOp := evalOpR_ltInt R hload (evalOpR_constInt R (V : Int) s)
    simp [-Tile.scalar_eta, stepStmtR, heq, hle, hltOp, Tile.scalar, hign, h0, hlt, stepStmtsR]

private theorem stepStmtR_checkTargetStmt_fail (R : RoundingModel) (targetsReg : RegionName)
    (V i : Nat) (s : BlockState)
    (hbad : s.readMemValue .int targetsReg i ≠ ignoreIndex ∧
      ¬ (0 ≤ s.readMemValue .int targetsReg i ∧ s.readMemValue .int targetsReg i < (V : Int))) :
    stepStmtR R (checkTargetStmt targetsReg V i) s = none := by
  set t := s.readMemValue .int targetsReg i
  have hload : evalOpR R (.load .int (.region targetsReg (.constNat i)) .none) s =
      some (Tile.scalar t) := evalOpR_loadInt R targetsReg i s
  have heq := evalOpR_eqInt R hload (evalOpR_constInt R ignoreIndex s)
  have hle := evalOpR_leInt R (evalOpR_constInt R 0 s) hload
  have hltOp := evalOpR_ltInt R hload (evalOpR_constInt R (V : Int) s)
  unfold checkTargetStmt
  by_cases h0 : (0 : Int) ≤ t
  · have hnotlt : ¬ t < (V : Int) := fun h => hbad.2 ⟨h0, h⟩
    simp [-Tile.scalar_eta, stepStmtR, heq, hle, hltOp, Tile.scalar, hbad.1, h0, hnotlt, stepStmtsR, stepStmtR_failStmt]
  · simp [-Tile.scalar_eta, stepStmtR, heq, hle, Tile.scalar, hbad.1, h0, stepStmtsR, stepStmtR_failStmt]

private theorem stepStmtsR_checkAllTargets_ok (R : RoundingModel) (targetsReg : RegionName)
    (N V : Nat) (s : BlockState)
    (hvalid : TargetsValid V ignoreIndex (fun i : Fin N => s.readMemValue .int targetsReg i.val)) :
    stepStmtsR R (checkAllTargetsStmts targetsReg N V) s = some s := by
  have go : ∀ l : List (Fin N),
      (∀ i ∈ l, s.readMemValue .int targetsReg i.val ≠ ignoreIndex →
        0 ≤ s.readMemValue .int targetsReg i.val ∧ s.readMemValue .int targetsReg i.val < (V : Int)) →
      stepStmtsR R (l.map fun i => checkTargetStmt targetsReg V i.val) s = some s := by
    intro l
    induction l with
    | nil => intro _; simp [stepStmtsR]
    | cons i rest ih =>
      intro hv
      simp only [List.map_cons, stepStmtsR,
        stepStmtR_checkTargetStmt_ok R targetsReg V i.val s (hv i List.mem_cons_self)]
      exact ih (fun j hj => hv j (List.mem_cons_of_mem i hj))
  exact go (List.finRange N) (fun i _ => hvalid i)

private theorem stepStmtsR_checkAllTargets_fail (R : RoundingModel) (targetsReg : RegionName)
    (N V : Nat) (s : BlockState)
    (hbad : ¬ TargetsValid V ignoreIndex (fun i : Fin N => s.readMemValue .int targetsReg i.val)) :
    stepStmtsR R (checkAllTargetsStmts targetsReg N V) s = none := by
  have hex : ∃ i ∈ List.finRange N,
      s.readMemValue .int targetsReg i.val ≠ ignoreIndex ∧
      ¬ (0 ≤ s.readMemValue .int targetsReg i.val ∧ s.readMemValue .int targetsReg i.val < (V : Int)) := by
    unfold TargetsValid at hbad
    push Not at hbad
    obtain ⟨i, hact, hnr⟩ := hbad
    exact ⟨i, List.mem_finRange i, hact, fun h => by
      have := hnr h.1; exact not_lt.mpr this h.2⟩
  have go : ∀ l : List (Fin N),
      (∃ i ∈ l, s.readMemValue .int targetsReg i.val ≠ ignoreIndex ∧
        ¬ (0 ≤ s.readMemValue .int targetsReg i.val ∧ s.readMemValue .int targetsReg i.val < (V : Int))) →
      stepStmtsR R (l.map fun i => checkTargetStmt targetsReg V i.val) s = none := by
    intro l
    induction l with
    | nil => rintro ⟨_, h, _⟩; cases h
    | cons j rest ih =>
      intro h
      by_cases hj : s.readMemValue .int targetsReg j.val ≠ ignoreIndex ∧
          ¬ (0 ≤ s.readMemValue .int targetsReg j.val ∧ s.readMemValue .int targetsReg j.val < (V : Int))
      · simp only [List.map_cons, stepStmtsR, stepStmtR_checkTargetStmt_fail R targetsReg V j.val s hj]
      · have hok : s.readMemValue .int targetsReg j.val ≠ ignoreIndex →
            0 ≤ s.readMemValue .int targetsReg j.val ∧ s.readMemValue .int targetsReg j.val < (V : Int) := by
          intro hact; by_contra hc; exact hj ⟨hact, hc⟩
        simp only [List.map_cons, stepStmtsR, stepStmtR_checkTargetStmt_ok R targetsReg V j.val s hok]
        obtain ⟨i, hi, hbi⟩ := h
        rcases List.mem_cons.mp hi with rfl | hrest
        · exact absurd hbi hj
        · exact ih ⟨i, hrest, hbi⟩
  exact go (List.finRange N) hex

/-- Exact `∑_c exp(logits[i, c])` op. -/
def rowSumExpOp (logitsReg : RegionName) (V i : Nat) : Op .real [] :=
  (List.finRange V).foldl
    (fun acc c => .add .real .nil acc (.exp (.load .real (.region logitsReg (.constNat (i * V + c.val))) .none)))
    (.const 0)

private theorem evalOpR_rowSumExpOp (R : RoundingModel) (logitsReg : RegionName) (V i : Nat)
    (s : BlockState) :
    evalOpR R (rowSumExpOp logitsReg V i) s =
      some (Tile.scalar (some (sumExp (fun c : Fin V => s.readMem logitsReg (i * V + c.val))))) := by
  have hf : ∀ c ∈ List.finRange V,
      evalOpR R (.exp (.load .real (.region logitsReg (.constNat (i * V + c.val))) .none)) s =
        some (Tile.scalar (some (Real.exp (s.readMem logitsReg (i * V + c.val))))) :=
    fun c _ => evalOpR_expReal R (evalOpR_loadReal R logitsReg (i * V + c.val) s)
  have h := evalOpR_foldl_add R s (List.finRange V)
    (fun c => .exp (.load .real (.region logitsReg (.constNat (i * V + c.val))) .none))
    (fun c => Real.exp (s.readMem logitsReg (i * V + c.val)))
    hf (.const 0) 0 (evalOpR_constReal R 0 s)
  have hsum : ((List.finRange V).map fun c : Fin V => Real.exp (s.readMem logitsReg (i * V + c.val))).sum =
      sumExp (fun c : Fin V => s.readMem logitsReg (i * V + c.val)) := by
    simp [sumExp, List.finRange, List.map_ofFn, List.sum_ofFn, Function.comp]
  simpa [rowSumExpOp, hsum] using h

/-- Exact target logit selection `∑_c (if c = target[i] then logits[i, c] else 0)` op. -/
def rowTargetValOp (logitsReg targetsReg : RegionName) (V i : Nat) : Op .real [] :=
  (List.finRange V).foldl
    (fun acc c =>
      .add .real .nil acc
        (.where (.eq .int .nil (.constInt (c.val : Int)) (.load .int (.region targetsReg (.constNat i)) .none))
          (.load .real (.region logitsReg (.constNat (i * V + c.val))) .none)
          (.const 0)))
    (.const 0)

private theorem evalOpR_rowTargetValOp (R : RoundingModel) (logitsReg targetsReg : RegionName)
    (V i : Nat) (s : BlockState)
    {k : Fin V} (hk : (k.val : Int) = s.readMemValue .int targetsReg i) :
    evalOpR R (rowTargetValOp logitsReg targetsReg V i) s =
      some (Tile.scalar (some (s.readMem logitsReg (i * V + k.val)))) := by
  let t := s.readMemValue .int targetsReg i
  have hf : ∀ c ∈ List.finRange V,
      evalOpR R (.where (.eq .int .nil (.constInt (c.val : Int)) (.load .int (.region targetsReg (.constNat i)) .none))
          (.load .real (.region logitsReg (.constNat (i * V + c.val))) .none)
          (.const 0)) s =
        some (Tile.scalar (some (if decide ((c.val : Int) = t) then s.readMem logitsReg (i * V + c.val) else 0))) := by
    intro c _
    have heq := evalOpR_eqInt R (evalOpR_constInt R (c.val : Int) s) (evalOpR_loadInt R targetsReg i s)
    exact evalOpR_whereReal R heq (evalOpR_loadReal R logitsReg (i * V + c.val) s) (evalOpR_constReal R 0 s)
  have h := evalOpR_foldl_add R s (List.finRange V)
    (fun c => .where (.eq .int .nil (.constInt (c.val : Int)) (.load .int (.region targetsReg (.constNat i)) .none))
      (.load .real (.region logitsReg (.constNat (i * V + c.val))) .none) (.const 0))
    (fun c => if decide ((c.val : Int) = t) then s.readMem logitsReg (i * V + c.val) else 0)
    hf (.const 0) 0 (evalOpR_constReal R 0 s)
  have hsum : ((List.finRange V).map fun c : Fin V =>
      if decide ((c.val : Int) = t) then s.readMem logitsReg (i * V + c.val) else 0).sum =
      s.readMem logitsReg (i * V + k.val) := by
    have h1 : ((List.finRange V).map fun c : Fin V =>
        if decide ((c.val : Int) = t) then s.readMem logitsReg (i * V + c.val) else 0).sum =
        ∑ c : Fin V, if decide ((c.val : Int) = t) then s.readMem logitsReg (i * V + c.val) else 0 := by
      simp [List.finRange, List.map_ofFn, List.sum_ofFn, Function.comp]
    rw [h1, Finset.sum_eq_single k]
    · simp [t, hk]
    · intro c _ hck
      have hne : (c.val : Int) ≠ t := by
        intro heq
        have heq' : (c.val : Int) = (k.val : Int) := heq.trans hk.symm
        exact hck (Fin.ext (Int.ofNat.inj heq'))
      simp [hne]
    · intro hnot; exact absurd (Finset.mem_univ k) hnot
  rw [hsum, zero_add] at h
  exact h

def rowIsActiveOp (targetsReg : RegionName) (i : Nat) : Op .bool [] :=
  .ne .int .nil (.load .int (.region targetsReg (.constNat i)) .none) (.constInt ignoreIndex)

def maskedRowLossOp (logitsReg targetsReg : RegionName) (V i : Nat) : Op .real [] :=
  .where (rowIsActiveOp targetsReg i)
    (.sub .real .nil (.log (rowSumExpOp logitsReg V i)) (rowTargetValOp logitsReg targetsReg V i))
    (.const 0)

def totalLossOp (logitsReg targetsReg : RegionName) (N V : Nat) : Op .real [] :=
  (List.finRange N).foldl
    (fun acc i => .add .real .nil acc (maskedRowLossOp logitsReg targetsReg V i.val))
    (.const 0)

def totalCountOp (targetsReg : RegionName) (N : Nat) : Op .real [] :=
  (List.finRange N).foldl
    (fun acc i => .add .real .nil acc (.where (rowIsActiveOp targetsReg i.val) (.const 1) (.const 0)))
    (.const 0)

private theorem evalOpR_maskedRowLossOp (R : RoundingModel) (logitsReg targetsReg : RegionName)
    {N V : Nat} (s : BlockState)
    (hvalid : TargetsValid V ignoreIndex (fun i : Fin N => s.readMemValue .int targetsReg i.val))
    (i : Fin N) :
    evalOpR R (maskedRowLossOp logitsReg targetsReg V i.val) s =
      some (Tile.scalar (some (maskedRowLoss ignoreIndex
        (fun c : Fin V => s.readMem logitsReg (i.val * V + c.val))
        (s.readMemValue .int targetsReg i.val)))) := by
  let t := s.readMemValue .int targetsReg i.val
  have hactOp : evalOpR R (rowIsActiveOp targetsReg i.val) s =
      some (Tile.scalar (decide (t ≠ ignoreIndex))) :=
    evalOpR_neInt R (evalOpR_loadInt R targetsReg i.val s) (evalOpR_constInt R ignoreIndex s)
  have hlse : evalOpR R (.log (rowSumExpOp logitsReg V i.val)) s =
      some (Tile.scalar (some (logSumExp (fun c : Fin V => s.readMem logitsReg (i.val * V + c.val))))) :=
    evalOpR_logReal R (evalOpR_rowSumExpOp R logitsReg V i.val s)
  by_cases hact : t ≠ ignoreIndex
  · obtain ⟨k, hsome, hk⟩ := targetIndex?_isSome_of_valid hvalid hact
    have htgt := evalOpR_rowTargetValOp R logitsReg targetsReg V i.val s hk
    have hsub := evalOpR_subReal R hlse htgt
    have hw := evalOpR_whereReal R hactOp hsub (evalOpR_constReal R 0 s)
    simpa [maskedRowLossOp, maskedRowLoss, hsome, rowLoss, hact] using hw
  · push Not at hact
    -- Even when ignored, `rowTargetValOp` evaluates to a real value (0).
    have hf : ∀ c ∈ List.finRange V,
        evalOpR R (.where (.eq .int .nil (.constInt (c.val : Int)) (.load .int (.region targetsReg (.constNat i.val)) .none))
            (.load .real (.region logitsReg (.constNat (i.val * V + c.val))) .none)
            (.const 0)) s =
          some (Tile.scalar (some (if decide ((c.val : Int) = t) then s.readMem logitsReg (i.val * V + c.val) else 0))) := by
      intro c _
      exact evalOpR_whereReal R
        (evalOpR_eqInt R (evalOpR_constInt R (c.val : Int) s) (evalOpR_loadInt R targetsReg i.val s))
        (evalOpR_loadReal R logitsReg (i.val * V + c.val) s) (evalOpR_constReal R 0 s)
    have htgt := evalOpR_foldl_add R s (List.finRange V)
      (fun c => .where (.eq .int .nil (.constInt (c.val : Int)) (.load .int (.region targetsReg (.constNat i.val)) .none))
        (.load .real (.region logitsReg (.constNat (i.val * V + c.val))) .none) (.const 0))
      (fun c => if decide ((c.val : Int) = t) then s.readMem logitsReg (i.val * V + c.val) else 0)
      hf (.const 0) 0 (evalOpR_constReal R 0 s)
    have hsub := evalOpR_subReal R hlse htgt
    have hw := evalOpR_whereReal R hactOp hsub (evalOpR_constReal R 0 s)
    unfold maskedRowLossOp rowTargetValOp maskedRowLoss
    have hact' : s.readMemValue .int targetsReg i.val = ignoreIndex := hact
    rw [hact', targetIndex?_eq_none_of_ignore]
    simpa [t, hact'] using hw

private theorem evalOpR_totalLossOp (R : RoundingModel) (logitsReg targetsReg : RegionName)
    {N V : Nat} (s : BlockState)
    (hvalid : TargetsValid V ignoreIndex (fun i : Fin N => s.readMemValue .int targetsReg i.val)) :
    evalOpR R (totalLossOp logitsReg targetsReg N V) s =
      some (Tile.scalar (some (∑ i : Fin N, maskedRowLoss ignoreIndex
        (fun c : Fin V => s.readMem logitsReg (i.val * V + c.val))
        (s.readMemValue .int targetsReg i.val)))) := by
  have hf : ∀ i ∈ List.finRange N,
      evalOpR R (maskedRowLossOp logitsReg targetsReg V i.val) s =
        some (Tile.scalar (some (maskedRowLoss ignoreIndex
          (fun c : Fin V => s.readMem logitsReg (i.val * V + c.val))
          (s.readMemValue .int targetsReg i.val)))) :=
    fun i _ => evalOpR_maskedRowLossOp R logitsReg targetsReg s hvalid i
  have h := evalOpR_foldl_add R s (List.finRange N) _ _ hf (.const 0) 0 (evalOpR_constReal R 0 s)
  have hsum : ((List.finRange N).map fun i : Fin N => maskedRowLoss ignoreIndex
      (fun c : Fin V => s.readMem logitsReg (i.val * V + c.val))
      (s.readMemValue .int targetsReg i.val)).sum =
      ∑ i : Fin N, maskedRowLoss ignoreIndex
        (fun c : Fin V => s.readMem logitsReg (i.val * V + c.val))
        (s.readMemValue .int targetsReg i.val) := by
    simp [List.finRange, List.map_ofFn, List.sum_ofFn, Function.comp]
  simpa [totalLossOp, hsum] using h

private theorem evalOpR_totalCountOp (R : RoundingModel) (targetsReg : RegionName)
    (N : Nat) (s : BlockState) :
    evalOpR R (totalCountOp targetsReg N) s =
      some (Tile.scalar (some (activeCount ignoreIndex
        (fun i : Fin N => s.readMemValue .int targetsReg i.val) : ℝ))) := by
  have hf : ∀ i ∈ List.finRange N,
      evalOpR R (.where (rowIsActiveOp targetsReg i.val) (.const 1) (.const 0)) s =
        some (Tile.scalar (some (if s.readMemValue .int targetsReg i.val ≠ ignoreIndex then (1 : ℝ) else 0))) := by
    intro i _
    have hactOp := evalOpR_neInt R (evalOpR_loadInt R targetsReg i.val s) (evalOpR_constInt R ignoreIndex s)
    simpa using evalOpR_whereReal R hactOp (evalOpR_constReal R 1 s) (evalOpR_constReal R 0 s)
  have h := evalOpR_foldl_add R s (List.finRange N)
    (fun i => .where (rowIsActiveOp targetsReg i.val) (.const 1) (.const 0))
    (fun i => if s.readMemValue .int targetsReg i.val ≠ ignoreIndex then (1 : ℝ) else 0)
    hf (.const 0) 0 (evalOpR_constReal R 0 s)
  have hsum : ((List.finRange N).map fun i : Fin N =>
      if s.readMemValue .int targetsReg i.val ≠ ignoreIndex then (1 : ℝ) else 0).sum =
      (activeCount ignoreIndex (fun i : Fin N => s.readMemValue .int targetsReg i.val) : ℝ) := by
    have h1 : ((List.finRange N).map fun i : Fin N =>
        if s.readMemValue .int targetsReg i.val ≠ ignoreIndex then (1 : ℝ) else 0).sum =
        ∑ i : Fin N, if s.readMemValue .int targetsReg i.val ≠ ignoreIndex then (1 : ℝ) else 0 := by
      simp [List.finRange, List.map_ofFn, List.sum_ofFn, Function.comp]
    rw [h1, activeCount, Finset.sum_boole]
  rw [hsum, zero_add] at h
  exact h

/-- Single `(i, c)` backward gradient op reading `"dloss"` and `"tot_cnt"` from registers. -/
def bwdEntryOp (logitsReg targetsReg : RegionName) (V i c : Nat) : Op .real [] :=
  let prob : Op .real [] :=
    .div .real .nil
      (.exp (.load .real (.region logitsReg (.constNat (i * V + c))) .none))
      (rowSumExpOp logitsReg V i)
  let oneHot : Op .real [] :=
    .where (.eq .int .nil (.constInt (c : Int)) (.load .int (.region targetsReg (.constNat i)) .none))
      (.const 1) (.const 0)
  let grad : Op .real [] :=
    .div .real .nil (.mul .real .nil (.ref .real [] "dloss") (.sub .real .nil prob oneHot))
      (.ref .real [] "tot_cnt")
  .where (rowIsActiveOp targetsReg i) grad (.const 0)

def dLogitsRowStmts (logitsReg targetsReg dLogitsReg : RegionName) (V i : Nat) : List Stmt :=
  (List.finRange V).map fun c =>
    storeRealAt dLogitsReg (i * V + c.val) (bwdEntryOp logitsReg targetsReg V i c.val)

def dLogitsAllStmts (logitsReg targetsReg dLogitsReg : RegionName) (N V : Nat) : List Stmt :=
  (List.finRange N).flatMap fun i => dLogitsRowStmts logitsReg targetsReg dLogitsReg V i.val

/-- Shared canonical input-reading `AlgKernel` for nanoGPT cross-entropy forward + backward. -/
def crossEntropyCanonAlg (logitsReg targetsReg dLossReg outReg outCountReg dLogitsReg : RegionName)
    (N V : Nat) : AlgKernel :=
  ⟨[logitsReg, targetsReg, dLossReg],
   [outReg, outCountReg, dLogitsReg],
   checkAllTargetsStmts targetsReg N V ++
   [ .assign .real [] "tot_loss" (totalLossOp logitsReg targetsReg N V),
     .assign .real [] "tot_cnt" (totalCountOp targetsReg N),
     .assign .real [] "dloss" (.load .real (.region dLossReg (.constNat 0)) .none),
     storeRealAt outReg 0 (.div .real .nil (.ref .real [] "tot_loss") (.ref .real [] "tot_cnt")),
     storeRealAt outCountReg 0 (.ref .real [] "tot_cnt") ] ++
   dLogitsAllStmts logitsReg targetsReg dLogitsReg N V⟩

/-- Canonical final `BlockState` memory for cross-entropy: writes `outReg[0]`, `outCountReg[0]`,
and `dLogitsReg[i * V + c]`, preserving every other cell of `base`. -/
def crossEntropyCanonMem (outReg outCountReg dLogitsReg : RegionName) (N V : Nat)
    (outVal countVal : ℝ) (dLogitsVals : Fin N → Fin V → ℝ)
    (base : RegionName → Nat → MemCell) : RegionName → Nat → MemCell := fun r o =>
  if r = outReg ∧ o = 0 then MemCell.real outVal
  else if r = outCountReg ∧ o = 0 then MemCell.real countVal
  else if h : r = dLogitsReg ∧ o < N * V ∧ 0 < V then
    let i : Fin N := ⟨o / V, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact h.2.1)⟩
    let c : Fin V := ⟨o % V, Nat.mod_lt o h.2.2⟩
    MemCell.real (dLogitsVals i c)
  else base r o

private theorem crossEntropyCanonMem_out (outReg outCountReg dLogitsReg : RegionName)
    (N V : Nat) (outVal countVal : ℝ) (dLogitsVals : Fin N → Fin V → ℝ)
    (base : RegionName → Nat → MemCell) :
    crossEntropyCanonMem outReg outCountReg dLogitsReg N V outVal countVal dLogitsVals base outReg 0 =
      MemCell.real outVal := by
  simp [crossEntropyCanonMem]

private theorem crossEntropyCanonMem_outCount (outReg outCountReg dLogitsReg : RegionName)
    (hOC : outReg ≠ outCountReg) (N V : Nat) (outVal countVal : ℝ)
    (dLogitsVals : Fin N → Fin V → ℝ) (base : RegionName → Nat → MemCell) :
    crossEntropyCanonMem outReg outCountReg dLogitsReg N V outVal countVal dLogitsVals base outCountReg 0 =
      MemCell.real countVal := by
  simp [crossEntropyCanonMem, hOC.symm]

private theorem crossEntropyCanonMem_dLogits (outReg outCountReg dLogitsReg : RegionName)
    (hOD : outReg ≠ dLogitsReg) (hCD : outCountReg ≠ dLogitsReg)
    {N V : Nat} (hV : 0 < V) (outVal countVal : ℝ) (dLogitsVals : Fin N → Fin V → ℝ)
    (base : RegionName → Nat → MemCell) (i : Fin N) (c : Fin V) :
    crossEntropyCanonMem outReg outCountReg dLogitsReg N V outVal countVal dLogitsVals base
        dLogitsReg (i.val * V + c.val) =
      MemCell.real (dLogitsVals i c) := by
  have hlt : i.val * V + c.val < N * V := by
    calc i.val * V + c.val < i.val * V + V := Nat.add_lt_add_left c.isLt _
      _ = (i.val + 1) * V := by rw [Nat.succ_mul]
      _ ≤ N * V := Nat.mul_le_mul_right V i.isLt
  have hdiv : (i.val * V + c.val) / V = i.val := by
    rw [Nat.mul_comm, Nat.mul_add_div hV, Nat.div_eq_of_lt c.isLt, Nat.add_zero]
  have hmod : (i.val * V + c.val) % V = c.val := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt c.isLt]
  unfold crossEntropyCanonMem
  have h1 : ¬ (dLogitsReg = outReg ∧ i.val * V + c.val = 0) := fun h => hOD h.1.symm
  have h2 : ¬ (dLogitsReg = outCountReg ∧ i.val * V + c.val = 0) := fun h => hCD h.1.symm
  rw [if_neg h1, if_neg h2, dif_pos ⟨rfl, hlt, hV⟩]
  have hi : (⟨(i.val * V + c.val) / V, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm V N]; exact hlt)⟩ : Fin N) = i :=
    Fin.ext hdiv
  have hc : (⟨(i.val * V + c.val) % V, Nat.mod_lt _ hV⟩ : Fin V) = c :=
    Fin.ext hmod
  rw [hi, hc]

private theorem crossEntropyCanonMem_other (outReg outCountReg dLogitsReg : RegionName)
    (N V : Nat) (outVal countVal : ℝ) (dLogitsVals : Fin N → Fin V → ℝ)
    (base : RegionName → Nat → MemCell) (r : RegionName) (o : Nat)
    (hO : r ≠ outReg ∨ o ≠ 0) (hC : r ≠ outCountReg ∨ o ≠ 0) (hD : r ≠ dLogitsReg ∨ N * V ≤ o) :
    crossEntropyCanonMem outReg outCountReg dLogitsReg N V outVal countVal dLogitsVals base r o =
      base r o := by
  unfold crossEntropyCanonMem
  have h1 : ¬ (r = outReg ∧ o = 0) := by
    rintro ⟨rfl, rfl⟩; rcases hO with h | h <;> exact h rfl
  have h2 : ¬ (r = outCountReg ∧ o = 0) := by
    rintro ⟨rfl, rfl⟩; rcases hC with h | h <;> exact h rfl
  have h3 : ¬ (r = dLogitsReg ∧ o < N * V ∧ 0 < V) := by
    rintro ⟨rfl, hlt, _⟩; rcases hD with h | h
    · exact h rfl
    · omega
  rw [if_neg h1, if_neg h2, dif_neg h3]

/-- Disjointness bundle for the 6 cross-entropy I/O regions. -/
structure CrossEntropyIORegs where
  logits : RegionName
  targets : RegionName
  dLoss : RegionName
  out : RegionName
  outCount : RegionName
  dLogits : RegionName
  hOut_ne_Logits : out ≠ logits
  hOut_ne_Targets : out ≠ targets
  hOut_ne_DLoss : out ≠ dLoss
  hOut_ne_OutCount : out ≠ outCount
  hOut_ne_DLogits : out ≠ dLogits
  hOutCount_ne_Logits : outCount ≠ logits
  hOutCount_ne_Targets : outCount ≠ targets
  hOutCount_ne_DLoss : outCount ≠ dLoss
  hOutCount_ne_DLogits : outCount ≠ dLogits
  hDLogits_ne_Logits : dLogits ≠ logits
  hDLogits_ne_Targets : dLogits ≠ targets
  hDLogits_ne_DLoss : dLogits ≠ dLoss

private theorem evalOpR_bwdEntryOp (R : RoundingModel) (regs : CrossEntropyIORegs)
    {N V : Nat} (s : BlockState)
    (hvalid : TargetsValid V ignoreIndex (fun i : Fin N => s.readMemValue .int regs.targets i.val))
    (dLoss : ℝ)
    (hdloss : s.regs .real [] "dloss" = some (Tile.scalar (some dLoss)))
    (hcnt : s.regs .real [] "tot_cnt" =
      some (Tile.scalar (some (activeCount ignoreIndex
        (fun i : Fin N => s.readMemValue .int regs.targets i.val) : ℝ))))
    (i : Fin N) (c : Fin V) :
    evalOpR R (bwdEntryOp regs.logits regs.targets V i.val c.val) s =
      some (Tile.scalar (some (backward
        (fun r j => s.readMem regs.logits (r.val * V + j.val))
        (fun r => s.readMemValue .int regs.targets r.val)
        dLoss i c))) := by
  let logits : Logits N V := fun r j => s.readMem regs.logits (r.val * V + j.val)
  let targets : Targets N := fun r => s.readMemValue .int regs.targets r.val
  have hexp := evalOpR_expReal R (evalOpR_loadReal R regs.logits (i.val * V + c.val) s)
  have hse := evalOpR_rowSumExpOp R regs.logits V i.val s
  have hprob := evalOpR_divReal R hexp hse
  have hoh := evalOpR_whereReal R
    (evalOpR_eqInt R (evalOpR_constInt R (c.val : Int) s) (evalOpR_loadInt R regs.targets i.val s))
    (evalOpR_constReal R 1 s) (evalOpR_constReal R 0 s)
  have hdiff := evalOpR_subReal R hprob hoh
  have hdlRef : evalOpR R (.ref .real [] "dloss") s = some (Tile.scalar (some dLoss)) := by
    rw [evalOpR_refScalar]; exact hdloss
  have hcntRef : evalOpR R (.ref .real [] "tot_cnt") s =
      some (Tile.scalar (some (activeCount ignoreIndex targets : ℝ))) := by
    rw [evalOpR_refScalar]; exact hcnt
  have hmul := evalOpR_mulReal R hdlRef hdiff
  have hdiv := evalOpR_divReal R hmul hcntRef
  have hactOp := evalOpR_neInt R (evalOpR_loadInt R regs.targets i.val s) (evalOpR_constInt R ignoreIndex s)
  have hw := evalOpR_whereReal R hactOp hdiv (evalOpR_constReal R 0 s)
  unfold bwdEntryOp rowIsActiveOp
  rw [hw]
  congr 2
  by_cases h0 : activeCount ignoreIndex targets = 0
  · simp [backward, backwardWith, h0, div_zero]
    split_ifs <;> rfl
  · by_cases hact : targets i ≠ ignoreIndex
    · obtain ⟨k, hsome, hk⟩ := targetIndex?_isSome_of_valid hvalid hact
      have hdec : decide ((c.val : Int) = targets i) = decide (c = k) := by
        have hk' : (k.val : Int) = targets i := hk
        have h1 : (c.val : Int) = targets i ↔ c = k := by
          rw [← hk']
          exact ⟨fun h => Fin.ext (Int.ofNat.inj h), fun h => by subst h; rfl⟩
        exact decide_eq_decide.mpr h1
      simp [backward, backwardWith, h0, hsome, hact, hdec, rowGrad, softmax, targets]
    · push Not at hact
      simp [backward, backwardWith, h0, hact, targetIndex?_eq_none_of_ignore, targets]

private theorem stepStmtsR_dLogitsRow (R : RoundingModel) (regs : CrossEntropyIORegs)
    {N V : Nat} (dLoss : ℝ) (i : Fin N) :
    ∀ (l : List (Fin V)) (_hnd : l.Nodup) (s : BlockState)
      (_hvalid : TargetsValid V ignoreIndex (fun r : Fin N => s.readMemValue .int regs.targets r.val))
      (_hdloss : s.regs .real [] "dloss" = some (Tile.scalar (some dLoss)))
      (_hcnt : s.regs .real [] "tot_cnt" =
        some (Tile.scalar (some (activeCount ignoreIndex
          (fun r : Fin N => s.readMemValue .int regs.targets r.val) : ℝ)))),
      ∃ f, stepStmtsR R (l.map fun c => storeRealAt regs.dLogits (i.val * V + c.val)
            (bwdEntryOp regs.logits regs.targets V i.val c.val)) s = some f ∧
        f.regs = s.regs ∧
        (∀ c ∈ l, f.mem regs.dLogits (i.val * V + c.val) =
          MemCell.real (backward
            (fun r j => s.readMem regs.logits (r.val * V + j.val))
            (fun r => s.readMemValue .int regs.targets r.val) dLoss i c)) ∧
        (∀ r o, (r ≠ regs.dLogits ∨ ∀ c ∈ l, o ≠ i.val * V + c.val) → f.mem r o = s.mem r o) := by
  intro l
  induction l with
  | nil =>
    intro _ s _ _ _
    exact ⟨s, by simp [stepStmtsR], rfl, fun _ h => absurd h List.not_mem_nil, fun _ _ _ => rfl⟩
  | cons c rest ih =>
    intro hnd s hvalid hdloss hcnt
    obtain ⟨hcNotMem, hndRest⟩ := List.nodup_cons.mp hnd
    have hop := evalOpR_bwdEntryOp R regs s hvalid dLoss hdloss hcnt i c
    have hst := stepStmtR_storeRealAt R regs.dLogits (i.val * V + c.val) _ s hop
    set s1 := s.writeMem regs.dLogits (i.val * V + c.val)
      (backward (fun r j => s.readMem regs.logits (r.val * V + j.val))
        (fun r => s.readMemValue .int regs.targets r.val) dLoss i c)
    have hmemLog : ∀ o, s1.readMem regs.logits o = s.readMem regs.logits o := fun o => by
      unfold BlockState.readMem
      simp [s1, BlockState.writeMem, regs.hDLogits_ne_Logits.symm]
    have hmemTgt : ∀ o, s1.readMemValue .int regs.targets o = s.readMemValue .int regs.targets o := fun o => by
      unfold BlockState.readMemValue BlockState.readMemTyped
      simp [s1, BlockState.writeMem, regs.hDLogits_ne_Targets.symm]
    have hvalid1 : TargetsValid V ignoreIndex (fun r : Fin N => s1.readMemValue .int regs.targets r.val) := by
      intro r; simpa [hmemTgt] using hvalid r
    have hcnt1 : s1.regs .real [] "tot_cnt" =
        some (Tile.scalar (some (activeCount ignoreIndex
          (fun r : Fin N => s1.readMemValue .int regs.targets r.val) : ℝ))) := by
      have ht : (fun r : Fin N => s1.readMemValue .int regs.targets r.val) =
          (fun r : Fin N => s.readMemValue .int regs.targets r.val) := funext fun r => hmemTgt r.val
      rw [ht]; exact hcnt
    obtain ⟨f, hf, hfregs, hfmem, hfframe⟩ := ih hndRest s1 hvalid1 hdloss hcnt1
    refine ⟨f, ?_, hfregs, ?_, ?_⟩
    · simp only [List.map_cons, stepStmtsR, hst, hf]
    · intro c' hc'
      rcases List.mem_cons.mp hc' with rfl | hc'r
      · rw [hfframe regs.dLogits (i.val * V + c'.val) (Or.inr fun k hk heq => by
          have : c'.val = k.val := Nat.add_left_cancel heq
          exact hcNotMem (Fin.ext this ▸ hk))]
        simp [s1, BlockState.writeMem]
      · have hlogEq : (fun (r : Fin N) (j : Fin V) => s1.readMem regs.logits (r.val * V + j.val)) =
            (fun (r : Fin N) (j : Fin V) => s.readMem regs.logits (r.val * V + j.val)) :=
          funext fun r => funext fun j => hmemLog _
        have htgtEq : (fun r : Fin N => s1.readMemValue .int regs.targets r.val) =
            (fun r : Fin N => s.readMemValue .int regs.targets r.val) := funext fun r => hmemTgt r.val
        simpa [hlogEq, htgtEq] using hfmem c' hc'r
    · intro r o hout
      rw [hfframe r o (hout.imp_right fun h k hk => h k (List.mem_cons_of_mem c hk))]
      have hne : ¬ (r = regs.dLogits ∧ o = i.val * V + c.val) := by
        rintro ⟨rfl, rfl⟩
        rcases hout with h | h
        · exact h rfl
        · exact h c List.mem_cons_self rfl
      simp [s1, BlockState.writeMem, hne]

private theorem stepStmtsR_dLogitsAll (R : RoundingModel) (regs : CrossEntropyIORegs)
    {N V : Nat} (hV : 0 < V) (dLoss : ℝ) :
    ∀ (l : List (Fin N)) (_hnd : l.Nodup) (s : BlockState)
      (_hvalid : TargetsValid V ignoreIndex (fun r : Fin N => s.readMemValue .int regs.targets r.val))
      (_hdloss : s.regs .real [] "dloss" = some (Tile.scalar (some dLoss)))
      (_hcnt : s.regs .real [] "tot_cnt" =
        some (Tile.scalar (some (activeCount ignoreIndex
          (fun r : Fin N => s.readMemValue .int regs.targets r.val) : ℝ)))),
      ∃ f, stepStmtsR R (l.flatMap fun i => dLogitsRowStmts regs.logits regs.targets regs.dLogits V i.val) s = some f ∧
        (∀ i ∈ l, ∀ c : Fin V, f.mem regs.dLogits (i.val * V + c.val) =
          MemCell.real (backward
            (fun r j => s.readMem regs.logits (r.val * V + j.val))
            (fun r => s.readMemValue .int regs.targets r.val) dLoss i c)) ∧
        (∀ r o, (r ≠ regs.dLogits ∨ ∀ i ∈ l, ∀ c : Fin V, o ≠ i.val * V + c.val) → f.mem r o = s.mem r o) := by
  intro l
  induction l with
  | nil =>
    intro _ s _ _ _
    exact ⟨s, by simp [stepStmtsR], fun _ h => absurd h List.not_mem_nil, fun _ _ _ => rfl⟩
  | cons i rest ih =>
    intro hnd s hvalid hdloss hcnt
    obtain ⟨hiNotMem, hndRest⟩ := List.nodup_cons.mp hnd
    obtain ⟨s1, hs1, hs1regs, hs1mem, hs1frame⟩ :=
      stepStmtsR_dLogitsRow R regs dLoss i (List.finRange V) (List.nodup_finRange V) s hvalid hdloss hcnt
    have hmemLog : ∀ o, s1.readMem regs.logits o = s.readMem regs.logits o := fun o => by
      unfold BlockState.readMem
      rw [hs1frame regs.logits o (Or.inl regs.hDLogits_ne_Logits.symm)]
    have hmemTgt : ∀ o, s1.readMemValue .int regs.targets o = s.readMemValue .int regs.targets o := fun o => by
      unfold BlockState.readMemValue BlockState.readMemTyped
      rw [hs1frame regs.targets o (Or.inl regs.hDLogits_ne_Targets.symm)]
    have hvalid1 : TargetsValid V ignoreIndex (fun r : Fin N => s1.readMemValue .int regs.targets r.val) := by
      intro r; simpa [hmemTgt] using hvalid r
    have hcnt1 : s1.regs .real [] "tot_cnt" =
        some (Tile.scalar (some (activeCount ignoreIndex
          (fun r : Fin N => s1.readMemValue .int regs.targets r.val) : ℝ))) := by
      have ht : (fun r : Fin N => s1.readMemValue .int regs.targets r.val) =
          (fun r : Fin N => s.readMemValue .int regs.targets r.val) := funext fun r => hmemTgt r.val
      rw [hs1regs, ht]; exact hcnt
    obtain ⟨f, hf, hfmem, hfframe⟩ := ih hndRest s1 hvalid1 (by rw [hs1regs]; exact hdloss) hcnt1
    refine ⟨f, ?_, ?_, ?_⟩
    · simp only [List.flatMap_cons, stepStmtsR_append_ce, dLogitsRowStmts, hs1, Option.bind_some]
      exact hf
    · intro j hj c
      rcases List.mem_cons.mp hj with rfl | hjr
      · rw [hfframe regs.dLogits (j.val * V + c.val) (Or.inr fun k hk c' heq => by
          have hd := congrArg (· / V) heq
          simp only [Nat.mul_comm _ V, Nat.mul_add_div hV, Nat.div_eq_of_lt c.isLt,
            Nat.div_eq_of_lt c'.isLt, Nat.add_zero] at hd
          exact hiNotMem (Fin.ext hd ▸ hk))]
        exact hs1mem c (List.mem_finRange c)
      · have hlogEq : (fun (r : Fin N) (j : Fin V) => s1.readMem regs.logits (r.val * V + j.val)) =
            (fun (r : Fin N) (j : Fin V) => s.readMem regs.logits (r.val * V + j.val)) :=
          funext fun r => funext fun j => hmemLog _
        have htgtEq : (fun r : Fin N => s1.readMemValue .int regs.targets r.val) =
            (fun r : Fin N => s.readMemValue .int regs.targets r.val) := funext fun r => hmemTgt r.val
        simpa [hlogEq, htgtEq] using hfmem j hjr c
    · intro r o hout
      rw [hfframe r o (hout.imp_right fun h k hk c => h k (List.mem_cons_of_mem i hk) c)]
      exact hs1frame r o (hout.imp_right fun h c _ => h i List.mem_cons_self c)

/-- Exact scalar loss value: `forward` when `activeCount > 0`, `0` when `activeCount = 0`. -/
def canonicalLossVal {N V : Nat} (logits : Logits N V) (targets : Targets N) : ℝ :=
  (∑ i : Fin N, maskedRowLoss ignoreIndex (logits i) (targets i)) /
    (activeCount ignoreIndex targets : ℝ)

theorem canonicalLossVal_active {N V : Nat} (logits : Logits N V) (targets : Targets N)
    (hpos : 0 < activeCount ignoreIndex targets) :
    forward logits targets = some (canonicalLossVal logits targets) := by
  simp [forward, forwardWith, canonicalLossVal, Nat.ne_of_gt hpos]

theorem canonicalLossVal_allIgnored {N V : Nat} (logits : Logits N V) (targets : Targets N)
    (hzero : activeCount ignoreIndex targets = 0) :
    canonicalLossVal logits targets = 0 := by
  simp [canonicalLossVal, hzero]

/-- Exact rounding-model-independent execution of `crossEntropyCanonAlg` on valid states. -/
theorem crossEntropyCanonAlg_execR_valid (R : RoundingModel) (regs : CrossEntropyIORegs)
    {N V : Nat} (hV : 0 < V) (s : BlockState)
    (hvalid : TargetsValid V ignoreIndex (fun i : Fin N => s.readMemValue .int regs.targets i.val)) :
    let logits : Logits N V := fun i c => s.readMem regs.logits (i.val * V + c.val)
    let targets : Targets N := fun i => s.readMemValue .int regs.targets i.val
    let dLoss : ℝ := s.readMem regs.dLoss 0
    ∃ f, execR R (crossEntropyCanonAlg regs.logits regs.targets regs.dLoss
        regs.out regs.outCount regs.dLogits N V) s = some f ∧
      f.mem = crossEntropyCanonMem regs.out regs.outCount regs.dLogits N V
        (canonicalLossVal logits targets) (activeCount ignoreIndex targets : ℝ)
        (backward logits targets dLoss) s.mem := by
  intro logits targets dLoss
  have hchk := stepStmtsR_checkAllTargets_ok R regs.targets N V s hvalid
  have htotL := evalOpR_totalLossOp R regs.logits regs.targets s hvalid
  set totLoss : ℝ := ∑ i : Fin N, maskedRowLoss ignoreIndex (logits i) (targets i)
  set s1 := s.setReg "tot_loss" .real [] (Tile.scalar (some totLoss))
  have hst1 : stepStmtR R (.assign .real [] "tot_loss" (totalLossOp regs.logits regs.targets N V)) s = some s1 := by
    unfold stepStmtR; rw [htotL]; rfl
  have htotC : evalOpR R (totalCountOp regs.targets N) s1 =
      some (Tile.scalar (some (activeCount ignoreIndex targets : ℝ))) :=
    evalOpR_totalCountOp R regs.targets N s1
  set s2 := s1.setReg "tot_cnt" .real [] (Tile.scalar (some (activeCount ignoreIndex targets : ℝ)))
  have hst2 : stepStmtR R (.assign .real [] "tot_cnt" (totalCountOp regs.targets N)) s1 = some s2 := by
    unfold stepStmtR; rw [htotC]; rfl
  have hdlOp : evalOpR R (.load .real (.region regs.dLoss (.constNat 0)) .none) s2 =
      some (Tile.scalar (some dLoss)) := evalOpR_loadReal R regs.dLoss 0 s2
  set s3 := s2.setReg "dloss" .real [] (Tile.scalar (some dLoss))
  have hst3 : stepStmtR R (.assign .real [] "dloss" (.load .real (.region regs.dLoss (.constNat 0)) .none)) s2 =
      some s3 := by
    unfold stepStmtR; rw [hdlOp]; rfl
  have hdivOp : evalOpR R (.div .real .nil (.ref .real [] "tot_loss") (.ref .real [] "tot_cnt")) s3 =
      some (Tile.scalar (some (canonicalLossVal logits targets))) := by
    have hL3 : evalOpR R (.ref .real [] "tot_loss") s3 = some (Tile.scalar (some totLoss)) := by
      simp [s3, s2, s1, evalOpR_refScalar, BlockState.setReg]
    have hC3 : evalOpR R (.ref .real [] "tot_cnt") s3 =
        some (Tile.scalar (some (activeCount ignoreIndex targets : ℝ))) := by
      simp [s3, s2, evalOpR_refScalar, BlockState.setReg]
    exact evalOpR_divReal R hL3 hC3
  have hst4 := stepStmtR_storeRealAt R regs.out 0 _ s3 hdivOp
  set s4 := s3.writeMem regs.out 0 (canonicalLossVal logits targets)
  have hC4 : evalOpR R (.ref .real [] "tot_cnt") s4 =
      some (Tile.scalar (some (activeCount ignoreIndex targets : ℝ))) := by
    simp [s4, s3, s2, evalOpR_refScalar, BlockState.writeMem, BlockState.setReg]
  have hst5 := stepStmtR_storeRealAt R regs.outCount 0 _ s4 hC4
  set s5 := s4.writeMem regs.outCount 0 (activeCount ignoreIndex targets : ℝ)
  have hmemLog5 : ∀ o, s5.readMem regs.logits o = s.readMem regs.logits o := fun o => by
    unfold BlockState.readMem
    simp [s5, s4, s3, s2, s1, BlockState.writeMem, BlockState.setReg,
      regs.hOutCount_ne_Logits.symm, regs.hOut_ne_Logits.symm]
  have hmemTgt5 : ∀ o, s5.readMemValue .int regs.targets o = s.readMemValue .int regs.targets o := fun o => by
    unfold BlockState.readMemValue BlockState.readMemTyped
    simp [s5, s4, s3, s2, s1, BlockState.writeMem, BlockState.setReg,
      regs.hOutCount_ne_Targets.symm, regs.hOut_ne_Targets.symm]
  have hvalid5 : TargetsValid V ignoreIndex (fun i : Fin N => s5.readMemValue .int regs.targets i.val) := by
    intro i; simpa [hmemTgt5] using hvalid i
  have hdl5 : s5.regs .real [] "dloss" = some (Tile.scalar (some dLoss)) := by
    simp [s5, s4, s3, BlockState.writeMem, BlockState.setReg]
  have hcnt5 : s5.regs .real [] "tot_cnt" =
      some (Tile.scalar (some (activeCount ignoreIndex
        (fun i : Fin N => s5.readMemValue .int regs.targets i.val) : ℝ))) := by
    have ht : (fun i : Fin N => s5.readMemValue .int regs.targets i.val) = targets :=
      funext fun i => hmemTgt5 i.val
    rw [ht]; simp [s5, s4, s3, s2, BlockState.writeMem, BlockState.setReg]
  obtain ⟨f, hf, hfmem, hfframe⟩ :=
    stepStmtsR_dLogitsAll R regs hV dLoss (List.finRange N) (List.nodup_finRange N) s5 hvalid5 hdl5 hcnt5
  have hexec : execR R (crossEntropyCanonAlg regs.logits regs.targets regs.dLoss
      regs.out regs.outCount regs.dLogits N V) s = some f := by
    unfold execR crossEntropyCanonAlg
    rw [stepStmtsR_append_ce, stepStmtsR_append_ce, hchk, Option.bind_some]
    simp only [stepStmtsR, hst1, hst2, hst3, hst4, hst5, Option.bind_some, dLogitsAllStmts]
    exact hf
  refine ⟨f, hexec, ?_⟩
  funext r o
  by_cases hO : r = regs.out ∧ o = 0
  · rcases hO with ⟨hr, ho⟩
    rw [hr, ho, crossEntropyCanonMem_out,
      hfframe regs.out 0 (Or.inl regs.hOut_ne_DLogits)]
    simp [s5, s4, BlockState.writeMem, regs.hOut_ne_OutCount]
  · by_cases hC : r = regs.outCount ∧ o = 0
    · rcases hC with ⟨hr, ho⟩
      rw [hr, ho, crossEntropyCanonMem_outCount _ _ _ regs.hOut_ne_OutCount,
        hfframe regs.outCount 0 (Or.inl regs.hOutCount_ne_DLogits)]
      simp [s5, BlockState.writeMem]
    · by_cases hD : r = regs.dLogits ∧ o < N * V
      · rcases hD with ⟨hr, hlt⟩
        let i : Fin N := ⟨o / V, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hlt)⟩
        let c : Fin V := ⟨o % V, Nat.mod_lt o hV⟩
        have hoEq : o = i.val * V + c.val := by
          dsimp only [i, c]; rw [Nat.mul_comm]; exact (Nat.div_add_mod o V).symm
        rw [hr, hoEq, crossEntropyCanonMem_dLogits _ _ _ regs.hOut_ne_DLogits regs.hOutCount_ne_DLogits hV]
        have hlogEq : (fun (r' : Fin N) (j : Fin V) => s5.readMem regs.logits (r'.val * V + j.val)) = logits :=
          funext fun r' => funext fun j => hmemLog5 _
        have htgtEq : (fun r' : Fin N => s5.readMemValue .int regs.targets r'.val) = targets :=
          funext fun r' => hmemTgt5 r'.val
        simpa [hlogEq, htgtEq] using hfmem i (List.mem_finRange i) c
      · have hO' : r ≠ regs.out ∨ o ≠ 0 := by
          by_contra hc; push Not at hc; exact hO hc
        have hC' : r ≠ regs.outCount ∨ o ≠ 0 := by
          by_contra hc; push Not at hc; exact hC hc
        have hD' : r ≠ regs.dLogits ∨ N * V ≤ o := by
          by_contra hc; push Not at hc; exact hD ⟨hc.1, hc.2⟩
        rw [crossEntropyCanonMem_other _ _ _ _ _ _ _ _ _ r o hO' hC' hD']
        rw [hfframe r o (hD'.imp_right fun hge i _ c heq => by
          have hlt : i.val * V + c.val < N * V := by
            calc i.val * V + c.val < i.val * V + V := Nat.add_lt_add_left c.isLt _
              _ = (i.val + 1) * V := by rw [Nat.succ_mul]
              _ ≤ N * V := Nat.mul_le_mul_right V i.isLt
          omega)]
        have h1 : ¬ (r = regs.outCount ∧ o = 0) := hC
        have h2 : ¬ (r = regs.out ∧ o = 0) := hO
        simp [s5, s4, s3, s2, s1, BlockState.writeMem, BlockState.setReg, h1, h2]

theorem crossEntropyCanonAlg_execR_invalid (R : RoundingModel) (regs : CrossEntropyIORegs)
    {N V : Nat} (s : BlockState)
    (hbad : ¬ TargetsValid V ignoreIndex (fun i : Fin N => s.readMemValue .int regs.targets i.val)) :
    execR R (crossEntropyCanonAlg regs.logits regs.targets regs.dLoss
      regs.out regs.outCount regs.dLogits N V) s = none := by
  unfold execR crossEntropyCanonAlg
  rw [stepStmtsR_append_ce, stepStmtsR_append_ce, stepStmtsR_checkAllTargets_fail R regs.targets N V s hbad]
  rfl

/-! ## Section 2: Triton Multi-Stage Cross-Entropy Frontend & Projection -/

/-- Bundled Triton cross-entropy launch specification. -/
structure TritonCrossEntropySpec where
  regions : CrossEntropyBuffer → RegionName
  hInj : Function.Injective regions
  N : Nat
  V : Nat
  BLOCK_V : Nat
  TILE : Nat
  CHUNKS : Nat
  hV : 0 < V
  hVB : V ≤ BLOCK_V
  hcover : N ≤ CHUNKS * TILE

def TritonCrossEntropySpec.ioRegs (spec : TritonCrossEntropySpec) : CrossEntropyIORegs where
  logits := spec.regions .logits
  targets := spec.regions .targets
  dLoss := spec.regions .dLoss
  out := spec.regions .out
  outCount := spec.regions .outCount
  dLogits := spec.regions .dLogits
  hOut_ne_Logits := fun h => by cases spec.hInj h
  hOut_ne_Targets := fun h => by cases spec.hInj h
  hOut_ne_DLoss := fun h => by cases spec.hInj h
  hOut_ne_OutCount := fun h => by cases spec.hInj h
  hOut_ne_DLogits := fun h => by cases spec.hInj h
  hOutCount_ne_Logits := fun h => by cases spec.hInj h
  hOutCount_ne_Targets := fun h => by cases spec.hInj h
  hOutCount_ne_DLoss := fun h => by cases spec.hInj h
  hOutCount_ne_DLogits := fun h => by cases spec.hInj h
  hDLogits_ne_Logits := fun h => by cases spec.hInj h
  hDLogits_ne_Targets := fun h => by cases spec.hInj h
  hDLogits_ne_DLoss := fun h => by cases spec.hInj h

/-- Helper extracting `final.readMem (regions .out) 0 = canonicalLossVal logits targets`
for BOTH active and all-ignored batches directly from the landed Stage 1/2/3 theorems. -/
private theorem triton_fullStages_out_canonical (spec : TritonCrossEntropySpec) (s : BlockState)
    (hvalid : TargetsValid spec.V ignoreIndex
      (fun i : Fin spec.N => s.readMemValue .int (spec.regions .targets) i.val))
    {final : BlockState}
    (hExec : AlgorithmExecution
      (fullStages spec.regions ignoreIndex spec.N spec.V spec.BLOCK_V spec.TILE spec.CHUNKS)
      s final) :
    let logits : Logits spec.N spec.V :=
      fun i c => s.readMem (spec.regions .logits) (i.val * spec.V + c.val)
    let targets : Targets spec.N :=
      fun i => s.readMemValue .int (spec.regions .targets) i.val
    final.readMem (spec.regions .out) 0 = canonicalLossVal logits targets := by
  intro logits targets
  by_cases hpos : 0 < activeCount ignoreIndex targets
  · have ⟨_, hAll⟩ := crossEntropy_nanoGPT_ordinary_correct spec.regions spec.hInj
      spec.hV spec.hVB spec.hcover s hvalid
    have hfwd := (hAll final hExec).2.1 hpos
    rw [canonicalLossVal_active logits targets hpos] at hfwd
    exact (Option.some.inj hfwd).symm
  · have hzero : activeCount ignoreIndex targets = 0 := Nat.eq_zero_of_not_pos hpos
    rw [canonicalLossVal_allIgnored logits targets hzero]
    -- Unpack the 3-stage execution to observe `Out[0] = totLoss / 0 = 0` from Stage 2.
    unfold fullStages forwardStages at hExec
    cases hExec with
    | @cons _ _ _ mid1 _ hS1 hRest1 =>
      cases hRest1 with
      | @cons _ _ _ mid2 _ hS2 hRest2 =>
        cases hRest2 with
        | cons hS3 hNil =>
          cases hNil
          rcases hS1 with ⟨hOrd1⟩
          rcases hS2 with ⟨hOrd2⟩
          rcases hS3 with ⟨hOrd3⟩
          have hRLAct : spec.regions .rowLoss ≠ spec.regions .active := fun h => by cases spec.hInj h
          have hOutSep : spec.regions .out ≠ spec.regions .outCount := fun h => by cases spec.hInj h
          have hOutDL : spec.regions .out ≠ spec.regions .dLogits := fun h => by cases spec.hInj h
          have hTgtSep1 : spec.regions .targets ≠ spec.regions .rowLoss := fun h => by cases spec.hInj h
          have hTgtSep2 : spec.regions .targets ≠ spec.regions .active := fun h => by cases spec.hInj h
          have hTgtSep3 : spec.regions .targets ≠ spec.regions .out := fun h => by cases spec.hInj h
          have hTgtSep4 : spec.regions .targets ≠ spec.regions .outCount := fun h => by cases spec.hInj h
          obtain ⟨_, hAll1⟩ := rowFwd_grid_launched_ordinary (spec.regions .logits)
            (spec.regions .targets) (spec.regions .rowLoss) (spec.regions .active) hRLAct
            ignoreIndex spec.hV spec.hVB s hvalid
          obtain ⟨_, hAct1, hF1⟩ := hAll1 mid1 hOrd1
          obtain ⟨_, hAll2⟩ := mean_grid_launched_ordinary (spec.regions .rowLoss)
            (spec.regions .active) (spec.regions .out) (spec.regions .outCount) hOutSep spec.hcover mid1
          obtain ⟨hOutCnt2, hOut2, hF2⟩ := hAll2 mid2 hOrd2
          have hSumAct : (∑ i : Fin spec.N, mid1.readMem (spec.regions .active) i.val) = 0 := by
            have hall := (activeCount_eq_zero_iff ignoreIndex targets).mp hzero
            have hact0 : ∀ i : Fin spec.N, mid1.readMem (spec.regions .active) i.val = 0 := fun i => by
              have hcell := hAct1 i
              simp [hall i, targets] at hcell
              exact readMem_of_mem_real hcell
            simp [hact0]
          have hValid2 : TargetsValid spec.V ignoreIndex
              (fun i : Fin spec.N => mid2.readMemValue .int (spec.regions .targets) i.val) := by
            intro i
            have heq : mid2.mem (spec.regions .targets) i.val = s.mem (spec.regions .targets) i.val :=
              (hF2 _ _ (Or.inl hTgtSep3) (Or.inl hTgtSep4)).trans
                (hF1 _ _ (Or.inl hTgtSep1) (Or.inl hTgtSep2))
            have hv : mid2.readMemValue .int (spec.regions .targets) i.val = targets i := by
              simp [BlockState.readMemValue, BlockState.readMemTyped, heq, targets]
            dsimp only
            rw [hv]; exact hvalid i
          have hCntNN2 : 0 ≤ mid2.readMem (spec.regions .outCount) 0 := by
            rw [readMem_of_mem_real hOutCnt2, hSumAct]
          obtain ⟨_, hAll3⟩ := bwd_grid_launched_ordinary (spec.regions .logits)
            (spec.regions .targets) (spec.regions .dLoss) (spec.regions .outCount)
            (spec.regions .dLogits) ignoreIndex spec.hV spec.hVB mid2 hValid2 hCntNN2
          obtain ⟨_, hF3⟩ := hAll3 final hOrd3
          have hmemOut : final.mem (spec.regions .out) 0 = mid2.mem (spec.regions .out) 0 :=
            hF3 _ _ (Or.inl hOutDL)
          rw [BlockState.readMem, hmemOut, ← BlockState.readMem, readMem_of_mem_real hOut2, hSumAct, div_zero]

/-- Bench-local `FrontendSemantics` wrapping Triton's landed three-stage `AlgorithmExecution`
(`fullStages`) with canonical I/O observation on `[out, outCount, dLogits]`. -/
def tritonCrossEntropyFrontend : FrontendSemantics TritonCrossEntropySpec where
  inputs spec := [spec.regions .logits, spec.regions .targets, spec.regions .dLoss]
  outputs spec := [spec.regions .out, spec.regions .outCount, spec.regions .dLogits]
  run spec _ s :=
    open Classical in
    if TargetsValid spec.V ignoreIndex
        (fun i : Fin spec.N => s.readMemValue .int (spec.regions .targets) i.val) then
      if h : ∃ final, Nonempty (AlgorithmExecution
          (fullStages spec.regions ignoreIndex spec.N spec.V spec.BLOCK_V spec.TILE spec.CHUNKS)
          s final) then
        let final := Classical.choose h
        some { s with
          mem := crossEntropyCanonMem (spec.regions .out) (spec.regions .outCount)
            (spec.regions .dLogits) spec.N spec.V
            (final.readMem (spec.regions .out) 0)
            (final.readMem (spec.regions .outCount) 0)
            (fun i c => final.readMem (spec.regions .dLogits) (i.val * spec.V + c.val))
            s.mem }
      else none
    else none

/-- Genuine non-vacuous `Projection` for Triton Cross-Entropy onto `crossEntropyCanonAlg`,
with `Projection.adequate` proved directly via landed `crossEntropy_nanoGPT_ordinary_correct`. -/
def tritonCrossEntropyProjection : Projection tritonCrossEntropyFrontend where
  lower spec :=
    some (crossEntropyCanonAlg (spec.regions .logits) (spec.regions .targets)
      (spec.regions .dLoss) (spec.regions .out) (spec.regions .outCount)
      (spec.regions .dLogits) spec.N spec.V)
  ports spec k h := by
    cases h; exact ⟨rfl, rfl⟩
  adequate spec k h R s := by
    cases h
    by_cases hvalid : TargetsValid spec.V ignoreIndex
        (fun i : Fin spec.N => s.readMemValue .int (spec.regions .targets) i.val)
    · obtain ⟨f, hf, hmem⟩ := crossEntropyCanonAlg_execR_valid R spec.ioRegs spec.hV s hvalid
      obtain ⟨hex, hAll⟩ := crossEntropy_nanoGPT_ordinary_correct spec.regions spec.hInj
        spec.hV spec.hVB spec.hcover s hvalid
      change (execR R (crossEntropyCanonAlg spec.ioRegs.logits spec.ioRegs.targets spec.ioRegs.dLoss
          spec.ioRegs.out spec.ioRegs.outCount spec.ioRegs.dLogits spec.N spec.V) s).map BlockState.mem =
        (tritonCrossEntropyFrontend.run spec R s).map BlockState.mem
      rw [hf]
      simp only [tritonCrossEntropyFrontend, hvalid, ↓reduceIte, hex, ↓reduceDIte,
        Option.map_some, Option.some.injEq]
      have hFinalExec : AlgorithmExecution
          (fullStages spec.regions ignoreIndex spec.N spec.V spec.BLOCK_V spec.TILE spec.CHUNKS)
          s (Classical.choose hex) := Classical.choice (Classical.choose_spec hex)
      obtain ⟨hCnt, _, _, hBwd, _⟩ := hAll (Classical.choose hex) hFinalExec
      have hOut := triton_fullStages_out_canonical spec s hvalid hFinalExec
      have hBwdFun : (fun i c => (Classical.choose hex).readMem (spec.regions .dLogits) (i.val * spec.V + c.val)) =
          backward (fun i c => s.readMem (spec.regions .logits) (i.val * spec.V + c.val))
            (fun i => s.readMemValue .int (spec.regions .targets) i.val)
            (s.readMem (spec.regions .dLoss) 0) := funext fun i => funext fun c => hBwd i c
      rw [hmem, hOut, hCnt, hBwdFun]
      rfl
    · change (execR R (crossEntropyCanonAlg spec.ioRegs.logits spec.ioRegs.targets spec.ioRegs.dLoss
          spec.ioRegs.out spec.ioRegs.outCount spec.ioRegs.dLogits spec.N spec.V) s).map BlockState.mem =
        (tritonCrossEntropyFrontend.run spec R s).map BlockState.mem
      rw [crossEntropyCanonAlg_execR_invalid R spec.ioRegs s hvalid]
      simp [tritonCrossEntropyFrontend, hvalid]

/-! ## Section 3: AST-Driven TileLang Cross-Entropy Frontend & Projection -/

/-- Bundled TileLang cross-entropy execution context (schedules, permutations, regions, bounds). -/
structure TileLangCrossEntropyCtx where
  io : CrossEntropyIORegs
  N : Nat
  V : Nat
  hN : 0 < N
  hV : 0 < V
  hV31 : V < 2 ^ 31
  assignExp : Fin N → List Nat → Agent
  assignTgt : Fin N → List Nat → Agent
  assignBwd : Fin N → List Nat → Agent
  hAE : ∀ i is, (assignExp i is).cta? = some ⟨0, [i.val]⟩
  hAT : ∀ i is, (assignTgt i is).cta? = some ⟨0, [i.val]⟩
  hAB : ∀ i is, (assignBwd i is).cta? = some ⟨0, [i.val]⟩
  ordExp : Fin N → List (List Nat)
  ordTgt : Fin N → List (List Nat)
  ordBwd : Fin N → List (List Nat)
  hPExp : ∀ i, (ordExp i).Perm ((List.range V).map fun c => [c])
  hPTgt : ∀ i, (ordTgt i).Perm ((List.range V).map fun c => [c])
  hPB : ∀ i, (ordBwd i).Perm ((List.range V).map fun c => [c])
  schedFwd : List (Fin N)
  schedBwd : List (Fin N)
  hndF : schedFwd.Nodup
  hcovF : ∀ i : Fin N, i ∈ schedFwd
  hndB : schedBwd.Nodup
  hcovB : ∀ i : Fin N, i ∈ schedBwd

/-- Bench-local state serialization from `BlockState` into TileLang Cross-Entropy `DistState`:
maps `io.logits → Logits`, `io.targets → Targets`, `io.dLoss → DLoss`, and installs exact
`Consts = [log2e, ln2]`. -/
def ceBlockToDist (ctx : TileLangCrossEntropyCtx) (s : BlockState) : DistState :=
  { numRanks := 1
    cell := fun p =>
      if p.space = .global 0 ∧ p.region = ⟨(`Logits).toString⟩ then
        .of .fp32 (some (s.readMem ctx.io.logits p.offset))
      else if p.space = .global 0 ∧ p.region = ⟨(`Targets).toString⟩ then
        .of .int (s.readMemValue .int ctx.io.targets p.offset)
      else if p.space = .global 0 ∧ p.region = ⟨(`DLoss).toString⟩ then
        .of .fp32 (some (s.readMem ctx.io.dLoss p.offset))
      else if p = TileLang.globalAddr `Consts 0 then
        .of .fp32 (some TileLang.log2e)
      else if p = TileLang.globalAddr `Consts 1 then
        .of .fp32 (some TileLang.ln2)
      else .of .fp32 (some 0)
    context := fun _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩ }

private theorem ceBlockToDist_logits (ctx : TileLangCrossEntropyCtx) (s : BlockState) :
    TileLang.LogitsMatches (N := ctx.N) (V := ctx.V) (ceBlockToDist ctx s)
      (fun (i : Fin ctx.N) (c : Fin ctx.V) => s.readMem ctx.io.logits (i.val * ctx.V + c.val)) := by
  intro i c
  simp [ceBlockToDist, TileLang.globalAddr]

private theorem ceBlockToDist_targets (ctx : TileLangCrossEntropyCtx) (s : BlockState) :
    TileLang.TargetsMatches (N := ctx.N) (ceBlockToDist ctx s)
      (fun (i : Fin ctx.N) => s.readMemValue .int ctx.io.targets i.val) := by
  intro i
  have h1 : (⟨(`Targets).toString⟩ : RegionName) ≠ ⟨(`Logits).toString⟩ := fun h =>
    TileLang.name_str_toString_ne (by decide) (by decide) (by decide) (by decide)
      (congrArg (fun r => r.name) h)
  simp [ceBlockToDist, TileLang.globalAddr, h1]

private theorem ceBlockToDist_dLoss (ctx : TileLangCrossEntropyCtx) (s : BlockState) :
    (ceBlockToDist ctx s).cell (TileLang.globalAddr `DLoss 0) =
      .of .fp32 (some (s.readMem ctx.io.dLoss 0)) := by
  have h1 : (⟨(`DLoss).toString⟩ : RegionName) ≠ ⟨(`Logits).toString⟩ := fun h =>
    TileLang.name_str_toString_ne (by decide) (by decide) (by decide) (by decide)
      (congrArg (fun r => r.name) h)
  have h2 : (⟨(`DLoss).toString⟩ : RegionName) ≠ ⟨(`Targets).toString⟩ := fun h =>
    TileLang.name_str_toString_ne (by decide) (by decide) (by decide) (by decide)
      (congrArg (fun r => r.name) h)
  simp [ceBlockToDist, TileLang.globalAddr, h1, h2]

private theorem ceBlockToDist_consts (ctx : TileLangCrossEntropyCtx) (s : BlockState) :
    TileLang.ConstsMatches (ceBlockToDist ctx s) := by
  have h1 : (⟨(`Consts).toString⟩ : RegionName) ≠ ⟨(`Logits).toString⟩ := fun h =>
    TileLang.name_str_toString_ne (by decide) (by decide) (by decide) (by decide)
      (congrArg (fun r => r.name) h)
  have h2 : (⟨(`Consts).toString⟩ : RegionName) ≠ ⟨(`Targets).toString⟩ := fun h =>
    TileLang.name_str_toString_ne (by decide) (by decide) (by decide) (by decide)
      (congrArg (fun r => r.name) h)
  have h3 : (⟨(`Consts).toString⟩ : RegionName) ≠ ⟨(`DLoss).toString⟩ := fun h =>
    TileLang.name_str_toString_ne (by decide) (by decide) (by decide) (by decide)
      (congrArg (fun r => r.name) h)
  exact ⟨by simp [ceBlockToDist, TileLang.globalAddr, h1, h2, h3],
         by simp [ceBlockToDist, TileLang.globalAddr, h1, h2, h3]⟩

/-- AST-parsed variant of a TileLang cross-entropy 3-stage `Program` triple:
either `.masked` (`meanBound N`, dividing by `activeCount`) or `.countAll`
(`meanCountAllBound N`, dividing by total `N`). Every AST field of all three quoted `Program`s
(`rowFwdBound N V`, `meanBound N` / `meanCountAllBound N`, `bwdBound N V`) is checked! -/
inductive TileLangCEKind where
  | masked
  | countAll
  deriving DecidableEq

def parseTileLangCE (N V : Nat)
    (progs : TileLang.Program × TileLang.Program × TileLang.Program) :
    Option TileLangCEKind :=
  open Classical in
  if progs.1 = TileLang.rowFwdBound N V ∧ progs.2.2 = TileLang.bwdBound N V then
    if progs.2.1 = TileLang.meanBound N then some .masked
    else if progs.2.1 = TileLang.meanCountAllBound N then some .countAll
    else none
  else none

private theorem meanBound_ne_meanCountAllBound (N : Nat) :
    TileLang.meanBound N ≠ TileLang.meanCountAllBound N := by
  intro h
  have hnm := congrArg (fun p => match p.definition with | .direct d => d.name | _ => .anonymous) h
  dsimp only [TileLang.meanBound, TileLang.meanCountAllBound] at hnm
  exact absurd hnm (by decide)

private theorem parseTileLangCE_masked (N V : Nat) :
    parseTileLangCE N V (TileLang.rowFwdBound N V, TileLang.meanBound N, TileLang.bwdBound N V) =
      some .masked := by
  simp [parseTileLangCE]

private theorem parseTileLangCE_countAll (N V : Nat) :
    parseTileLangCE N V (TileLang.rowFwdBound N V, TileLang.meanCountAllBound N, TileLang.bwdBound N V) =
      some .countAll := by
  have hne : TileLang.meanCountAllBound N ≠ TileLang.meanBound N :=
    (meanBound_ne_meanCountAllBound N).symm
  simp [parseTileLangCE, hne]

/-- AST-driven TileLang Cross-Entropy `FrontendSemantics` over `Program × Program × Program`
`(pFwd, pMean, pBwd)`: validates the three quoted `Program` ASTs and executes the landed
A5.2/A5.5/A5.7 contract runners `execFull` (for `meanBound N`) or `execFullCountAll`
(for `meanCountAllBound N`). -/
def tilelangCrossEntropyFrontend (ctx : TileLangCrossEntropyCtx) :
    FrontendSemantics (TileLang.Program × TileLang.Program × TileLang.Program) where
  inputs _ := [ctx.io.logits, ctx.io.targets, ctx.io.dLoss]
  outputs _ := [ctx.io.out, ctx.io.outCount, ctx.io.dLogits]
  run progs _ s :=
    open Classical in
    if TargetsValid ctx.V ignoreIndex
        (fun i : Fin ctx.N => s.readMemValue .int ctx.io.targets i.val) then
      match parseTileLangCE ctx.N ctx.V progs with
      | none => none
      | some kind =>
        let runOpt :=
          match kind with
          | .masked =>
            TileLang.execFull .triv ctx.N ctx.V ctx.assignExp ctx.assignTgt ctx.assignBwd
              ctx.ordExp ctx.ordTgt ctx.ordBwd ctx.schedFwd ctx.schedBwd (ceBlockToDist ctx s)
          | .countAll =>
            TileLang.execFullCountAll .triv ctx.N ctx.V ctx.assignExp ctx.assignTgt ctx.assignBwd
              ctx.ordExp ctx.ordTgt ctx.ordBwd ctx.schedFwd ctx.schedBwd (ceBlockToDist ctx s)
        match runOpt with
        | none => none
        | some σ' =>
          some { s with
            mem := crossEntropyCanonMem ctx.io.out ctx.io.outCount ctx.io.dLogits ctx.N ctx.V
              ((TileLang.Ops.readFloat .fp32 (σ'.cell (TileLang.globalAddr `Out 0))).unbotD 0)
              ((TileLang.Ops.readFloat .fp32 (σ'.cell (TileLang.globalAddr `ActiveCount 0))).unbotD 0)
              (fun i c => (TileLang.Ops.readFloat .fp32
                (σ'.cell (TileLang.globalAddr `DLogits (i.val * ctx.V + c.val)))).unbotD 0)
              s.mem }
    else none

/-- Genuine non-vacuous `Projection` for TileLang Cross-Entropy onto `crossEntropyCanonAlg`,
validating `(rowFwdBound N V, meanBound N, bwdBound N V)` and proving `Projection.adequate`
for BOTH active (`full_active_correct`) and all-ignored (`full_allIgnored_correct`) batches. -/
def tilelangCrossEntropyProjection (ctx : TileLangCrossEntropyCtx) :
    Projection (tilelangCrossEntropyFrontend ctx) where
  lower progs :=
    match parseTileLangCE ctx.N ctx.V progs with
    | some .masked =>
      some (crossEntropyCanonAlg ctx.io.logits ctx.io.targets ctx.io.dLoss
        ctx.io.out ctx.io.outCount ctx.io.dLogits ctx.N ctx.V)
    | _ => none
  ports progs k h := by
    cases hp : parseTileLangCE ctx.N ctx.V progs with
    | none => simp [hp] at h
    | some kind =>
      cases kind
      · simp only [hp, Option.some.injEq] at h; subst h; exact ⟨rfl, rfl⟩
      · simp [hp] at h
  adequate progs k h R s := by
    cases hp : parseTileLangCE ctx.N ctx.V progs with
    | none => simp [hp] at h
    | some kind =>
      cases kind
      · simp only [hp, Option.some.injEq] at h
        subst h
        by_cases hvalid : TargetsValid ctx.V ignoreIndex
            (fun i : Fin ctx.N => s.readMemValue .int ctx.io.targets i.val)
        · obtain ⟨f, hf, hmem⟩ := crossEntropyCanonAlg_execR_valid R ctx.io ctx.hV s hvalid
          rw [hf]
          let logits : Logits ctx.N ctx.V :=
            fun i c => s.readMem ctx.io.logits (i.val * ctx.V + c.val)
          let targets : Targets ctx.N :=
            fun i => s.readMemValue .int ctx.io.targets i.val
          let dLoss : ℝ := s.readMem ctx.io.dLoss 0
          by_cases hpos : 0 < activeCount ignoreIndex targets
          · obtain ⟨σ', val, hrun, hfwd, hOut, hAC, hDL, _⟩ :=
              TileLang.full_active_correct .triv (fun _ => rfl) ctx.hN ctx.hV ctx.hV31
                logits targets hvalid hpos dLoss
                ctx.assignExp ctx.assignTgt ctx.assignBwd ctx.hAE ctx.hAT ctx.hAB
                ctx.ordExp ctx.ordTgt ctx.ordBwd ctx.hPExp ctx.hPTgt ctx.hPB
                ctx.schedFwd ctx.schedBwd ctx.hndF ctx.hcovF ctx.hndB ctx.hcovB
                (ceBlockToDist ctx s) (ceBlockToDist_logits ctx s)
                (ceBlockToDist_targets ctx s) (ceBlockToDist_dLoss ctx s)
                (ceBlockToDist_consts ctx s)
            have hvalEq : val = canonicalLossVal logits targets := by
              rw [canonicalLossVal_active logits targets hpos] at hfwd
              exact (Option.some.inj hfwd).symm
            simp only [tilelangCrossEntropyFrontend, hvalid, ↓reduceIte, hp, hrun,
              Option.map_some, Option.some.injEq]
            rw [hmem, hOut, hAC, hvalEq]
            have hDLFun : (fun i c => (TileLang.Ops.readFloat .fp32
                (σ'.cell (TileLang.globalAddr `DLogits (i.val * ctx.V + c.val)))).unbotD 0) =
                backward logits targets dLoss := by
              funext i c; rw [hDL i c]; rfl
            rw [hDLFun]
            rfl
          · have hzero : activeCount ignoreIndex targets = 0 := Nat.eq_zero_of_not_pos hpos
            obtain ⟨σ', hrun, _, hOut, hAC, hDL, _⟩ :=
              TileLang.full_allIgnored_correct .triv (fun _ => rfl) ctx.hN ctx.hV ctx.hV31
                logits targets hzero dLoss
                ctx.assignExp ctx.assignTgt ctx.assignBwd ctx.hAE ctx.hAT ctx.hAB
                ctx.ordExp ctx.ordTgt ctx.ordBwd ctx.hPExp ctx.hPTgt ctx.hPB
                ctx.schedFwd ctx.schedBwd ctx.hndF ctx.hcovF ctx.hndB ctx.hcovB
                (ceBlockToDist ctx s) (ceBlockToDist_logits ctx s)
                (ceBlockToDist_targets ctx s) (ceBlockToDist_dLoss ctx s)
                (ceBlockToDist_consts ctx s)
            simp only [tilelangCrossEntropyFrontend, hvalid, ↓reduceIte, hp, hrun,
              Option.map_some, Option.some.injEq]
            rw [hmem, hOut, hAC, canonicalLossVal_allIgnored logits targets hzero, hzero]
            have hDLFun : (fun i c => (TileLang.Ops.readFloat .fp32
                (σ'.cell (TileLang.globalAddr `DLogits (i.val * ctx.V + c.val)))).unbotD 0) =
                backward logits targets dLoss := by
              funext i c; rw [(hDL i c).1, (hDL i c).2]; rfl
            rw [hDLFun]
            simp
            rfl
        · rw [crossEntropyCanonAlg_execR_invalid R ctx.io s hvalid]
          simp [tilelangCrossEntropyFrontend, hvalid]
      · simp [hp] at h

/-! ## Section 4: Headline Cross-Frontend Equivalence Theorems -/

/-- **V2.1 Headline Theorem (Cross-Entropy, Frozen `CrossFrontendEquiv`):**
For any Triton `specT` and TileLang `ctxL` sharing batch size `N > 0`, vocab `0 < V < 2^31`,
and aligned I/O regions, and for EVERY valid `BlockState s` (both active `0 < activeCount` and
all-ignored `activeCount = 0`), Triton's 3-stage `fullStages` and TileLang's
`(rowFwdBound N V, meanBound N, bwdBound N V)` satisfy frozen `VeriTile.Equiv.CrossFrontendEquiv`
under `RoundingModel.triv`. -/
theorem crossEntropy_crossFrontend_equiv
    (specT : TritonCrossEntropySpec) (ctxL : TileLangCrossEntropyCtx)
    (hN : specT.N = ctxL.N) (hV : specT.V = ctxL.V)
    (hLogits : specT.regions .logits = ctxL.io.logits)
    (hTargets : specT.regions .targets = ctxL.io.targets)
    (hDLoss : specT.regions .dLoss = ctxL.io.dLoss)
    (hOut : specT.regions .out = ctxL.io.out)
    (hOutCount : specT.regions .outCount = ctxL.io.outCount)
    (hDLogits : specT.regions .dLogits = ctxL.io.dLogits)
    (s : BlockState)
    (hvalid : TargetsValid specT.V ignoreIndex
      (fun i : Fin specT.N => s.readMemValue .int (specT.regions .targets) i.val)) :
    CrossFrontendEquiv tritonCrossEntropyProjection (tilelangCrossEntropyProjection ctxL)
      specT (TileLang.rowFwdBound ctxL.N ctxL.V, TileLang.meanBound ctxL.N, TileLang.bwdBound ctxL.N ctxL.V)
      .triv s := by
  obtain ⟨f, hf, _⟩ := crossEntropyCanonAlg_execR_valid .triv specT.ioRegs specT.hV s hvalid
  have hL_low : (tilelangCrossEntropyProjection ctxL).lower
      (TileLang.rowFwdBound ctxL.N ctxL.V, TileLang.meanBound ctxL.N, TileLang.bwdBound ctxL.N ctxL.V) =
      some (crossEntropyCanonAlg (specT.regions .logits) (specT.regions .targets)
        (specT.regions .dLoss) (specT.regions .out) (specT.regions .outCount)
        (specT.regions .dLogits) specT.N specT.V) := by
    simp only [tilelangCrossEntropyProjection, parseTileLangCE_masked,
      hN, hV, hLogits, hTargets, hDLoss, hOut, hOutCount, hDLogits]
  exact crossFrontend_of_sameAlg tritonCrossEntropyProjection (tilelangCrossEntropyProjection ctxL)
    rfl hL_low hf

/-- Direct corollary from the parameterized `rowFwdKernel`, `meanKernel`, `bwdKernel` quotations
via `rowFwdKernel_bind`, `meanKernel_bind`, and `bwdKernel_bind`. -/
theorem crossEntropy_crossFrontend_equiv_of_bind
    (specT : TritonCrossEntropySpec) (ctxL : TileLangCrossEntropyCtx)
    (hN : specT.N = ctxL.N) (hV : specT.V = ctxL.V)
    (hLogits : specT.regions .logits = ctxL.io.logits)
    (hTargets : specT.regions .targets = ctxL.io.targets)
    (hDLoss : specT.regions .dLoss = ctxL.io.dLoss)
    (hOut : specT.regions .out = ctxL.io.out)
    (hOutCount : specT.regions .outCount = ctxL.io.outCount)
    (hDLogits : specT.regions .dLogits = ctxL.io.dLogits)
    (s : BlockState)
    (hvalid : TargetsValid specT.V ignoreIndex
      (fun i : Fin specT.N => s.readMemValue .int (specT.regions .targets) i.val)) :
    ∃ pFwd pMean pBwd,
      TileLang.rowFwdKernel.bind [(`N, .integer ctxL.N), (`V, .integer ctxL.V)] = .ok pFwd ∧
      TileLang.meanKernel.bind [(`N, .integer ctxL.N)] = .ok pMean ∧
      TileLang.bwdKernel.bind [(`N, .integer ctxL.N), (`V, .integer ctxL.V)] = .ok pBwd ∧
      CrossFrontendEquiv tritonCrossEntropyProjection (tilelangCrossEntropyProjection ctxL)
        specT (pFwd, pMean, pBwd) .triv s :=
  ⟨TileLang.rowFwdBound ctxL.N ctxL.V, TileLang.meanBound ctxL.N, TileLang.bwdBound ctxL.N ctxL.V,
   TileLang.rowFwdKernel_bind ctxL.N ctxL.V, TileLang.meanKernel_bind ctxL.N,
   TileLang.bwdKernel_bind ctxL.N ctxL.V,
   crossEntropy_crossFrontend_equiv specT ctxL hN hV hLogits hTargets hDLoss hOut hOutCount hDLogits s hvalid⟩

/-! ## Section 5: Universal (`∀ P₂`) Discriminating Negative Control & Same-State Positive -/

def ceNegRegions : CrossEntropyBuffer → RegionName
  | .logits => "ce_logits"
  | .targets => "ce_targets"
  | .rowLoss => "ce_row_loss"
  | .active => "ce_active"
  | .out => "ce_out"
  | .outCount => "ce_out_count"
  | .dLoss => "ce_dloss"
  | .dLogits => "ce_dlogits"

private theorem ceNegRegions_inj : Function.Injective ceNegRegions := by
  intro a b h
  cases a <;> cases b <;> first | rfl | (simp [ceNegRegions] at h)

/-- Concrete Triton spec for the discriminating negative control (`N = 2, V = 2`). -/
def ceNegTritonSpec : TritonCrossEntropySpec where
  regions := ceNegRegions
  hInj := ceNegRegions_inj
  N := 2
  V := 2
  BLOCK_V := 2
  TILE := 2
  CHUNKS := 1
  hV := by decide
  hVB := by decide
  hcover := by decide

/-- Concrete TileLang context for the discriminating negative control (`N = 2, V = 2`). -/
def ceNegTileLangCtx : TileLangCrossEntropyCtx where
  io := ceNegTritonSpec.ioRegs
  N := 2
  V := 2
  hN := by decide
  hV := by decide
  hV31 := by decide
  assignExp := fun i _ => .cta ⟨0, [i.val]⟩
  assignTgt := fun i _ => .cta ⟨0, [i.val]⟩
  assignBwd := fun i _ => .cta ⟨0, [i.val]⟩
  hAE := fun _ _ => rfl
  hAT := fun _ _ => rfl
  hAB := fun _ _ => rfl
  ordExp := fun _ => [[0], [1]]
  ordTgt := fun _ => [[0], [1]]
  ordBwd := fun _ => [[0], [1]]
  hPExp := fun _ => by simp [List.range, List.range.loop]
  hPTgt := fun _ => by simp [List.range, List.range.loop]
  hPB := fun _ => by simp [List.range, List.range.loop]
  schedFwd := [⟨0, by decide⟩, ⟨1, by decide⟩]
  schedBwd := [⟨0, by decide⟩, ⟨1, by decide⟩]
  hndF := by decide
  hcovF := fun i => by fin_cases i <;> decide
  hndB := by decide
  hcovB := fun i => by fin_cases i <;> decide

/-- Shared discriminating initial state (`N = 2, V = 2`, zero logits, targets `[0, -1]`, `dLoss = 1`):
- Masked Cross-Entropy (`meanBound 2` & Triton) computes `activeCount = 1` and `Out[0] = log 2`.
- Count-All Cross-Entropy (`meanCountAllBound 2`) divides by `N = 2`, writing `Out[0] = log 2 / 2 < log 2`. -/
def ceNegInit : BlockState :=
  { (default : BlockState) with
    mem := fun r o =>
      if r = "ce_targets" then
        MemCell.of .int (if o = 0 then (0 : Int) else (-1 : Int))
      else if r = "ce_dloss" ∧ o = 0 then MemCell.real 1
      else MemCell.real 0 }

private theorem ceNegInit_targets :
    (fun i : Fin 2 => ceNegInit.readMemValue .int (ceNegRegions .targets) i.val) =
      (fun i : Fin 2 => if i.val = 0 then (0 : Int) else (-1 : Int)) := by
  funext i; fin_cases i <;> simp [ceNegInit, ceNegRegions, BlockState.readMemValue, BlockState.readMemTyped]

private theorem ceNegInit_valid :
    TargetsValid 2 ignoreIndex
      (fun i : Fin 2 => ceNegInit.readMemValue .int (ceNegRegions .targets) i.val) := by
  rw [ceNegInit_targets]
  intro i hact
  fin_cases i
  · decide
  · exact absurd rfl hact

private theorem ceNegInit_activeCount :
    activeCount ignoreIndex
      (fun i : Fin 2 => ceNegInit.readMemValue .int (ceNegRegions .targets) i.val) = 1 := by
  rw [ceNegInit_targets]
  unfold activeCount ignoreIndex
  decide

/-- Concrete execution witness: `(rowFwdBound 2 2, meanCountAllBound 2, bwdBound 2 2)` SUCCEEDS
on `ceNegInit` and writes a strictly smaller loss `badLoss < goodLoss` to `ce_out[0]`. -/
theorem crossEntropy_countAll_runs_on_negInit :
    ∃ (v : BlockState) (badLoss goodLoss : ℝ),
      (tilelangCrossEntropyFrontend ceNegTileLangCtx).run
        (TileLang.rowFwdBound 2 2, TileLang.meanCountAllBound 2, TileLang.bwdBound 2 2)
        .triv ceNegInit = some v ∧
      forward (fun (i : Fin 2) (c : Fin 2) => ceNegInit.readMem (ceNegRegions .logits) (i.val * 2 + c.val))
        (fun i : Fin 2 => ceNegInit.readMemValue .int (ceNegRegions .targets) i.val) = some goodLoss ∧
      v.mem (ceNegRegions .out) 0 = MemCell.real badLoss ∧
      badLoss < goodLoss := by
  let logits : Logits 2 2 :=
    fun i c => ceNegInit.readMem (ceNegRegions .logits) (i.val * 2 + c.val)
  let targets : Targets 2 :=
    fun i => ceNegInit.readMemValue .int (ceNegRegions .targets) i.val
  let dLoss : ℝ := ceNegInit.readMem (ceNegRegions .dLoss) 0
  have hdLoss : dLoss ≠ 0 := by
    simp [dLoss, ceNegInit, ceNegRegions, BlockState.readMem]
  have hpos : 0 < activeCount ignoreIndex targets := by rw [ceNegInit_activeCount]; decide
  have hlt2 : activeCount ignoreIndex targets < 2 := by rw [ceNegInit_activeCount]; decide
  obtain ⟨σ', badLoss, goodLoss, hrun, hfwd, hOut, hlt, _, _⟩ :=
    TileLang.meanCountAll_disagrees_forward_and_backward .triv (fun _ => rfl)
      (by decide) (by decide) logits targets ceNegInit_valid hpos hlt2 dLoss hdLoss
      ceNegTileLangCtx.assignExp ceNegTileLangCtx.assignTgt ceNegTileLangCtx.assignBwd
      ceNegTileLangCtx.hAE ceNegTileLangCtx.hAT ceNegTileLangCtx.hAB
      ceNegTileLangCtx.ordExp ceNegTileLangCtx.ordTgt ceNegTileLangCtx.ordBwd
      ceNegTileLangCtx.hPExp ceNegTileLangCtx.hPTgt ceNegTileLangCtx.hPB
      ceNegTileLangCtx.schedFwd ceNegTileLangCtx.schedBwd
      ceNegTileLangCtx.hndF ceNegTileLangCtx.hcovF ceNegTileLangCtx.hndB ceNegTileLangCtx.hcovB
      (ceBlockToDist ceNegTileLangCtx ceNegInit)
      (ceBlockToDist_logits ceNegTileLangCtx ceNegInit)
      (ceBlockToDist_targets ceNegTileLangCtx ceNegInit)
      (ceBlockToDist_dLoss ceNegTileLangCtx ceNegInit)
      (ceBlockToDist_consts ceNegTileLangCtx ceNegInit)
  refine ⟨{ ceNegInit with
      mem := crossEntropyCanonMem (ceNegRegions .out) (ceNegRegions .outCount) (ceNegRegions .dLogits) 2 2
        ((TileLang.Ops.readFloat .fp32 (σ'.cell (TileLang.globalAddr `Out 0))).unbotD 0)
        ((TileLang.Ops.readFloat .fp32 (σ'.cell (TileLang.globalAddr `ActiveCount 0))).unbotD 0)
        (fun i c => (TileLang.Ops.readFloat .fp32
          (σ'.cell (TileLang.globalAddr `DLogits (i.val * 2 + c.val)))).unbotD 0)
        ceNegInit.mem }, badLoss, goodLoss, ?_, hfwd, ?_, hlt⟩
  · unfold tilelangCrossEntropyFrontend
    simp only [ceNegTileLangCtx, ceNegTritonSpec, TritonCrossEntropySpec.ioRegs,
      ceNegInit_valid, ↓reduceIte, parseTileLangCE_countAll]
    change (match TileLang.execFullCountAll .triv 2 2 ceNegTileLangCtx.assignExp ceNegTileLangCtx.assignTgt
        ceNegTileLangCtx.assignBwd ceNegTileLangCtx.ordExp ceNegTileLangCtx.ordTgt
        ceNegTileLangCtx.ordBwd ceNegTileLangCtx.schedFwd ceNegTileLangCtx.schedBwd
        (ceBlockToDist ceNegTileLangCtx ceNegInit) with
      | none => none | some σ' => some _) = some _
    rw [hrun]
  · dsimp only
    rw [crossEntropyCanonMem_out, hOut]
    rfl

/-- **Universal (`∀ P₂`) Cross-Frontend Refutation (Cross-Entropy Count-All vs Masked Mean):**
For **every** `Projection P₂` of `tilelangCrossEntropyFrontend ceNegTileLangCtx`, replacing
`meanBound 2` with `meanCountAllBound 2` breaks frozen `CrossFrontendEquiv` against Triton on
`ceNegInit` (`badLoss < goodLoss`). -/
theorem crossEntropy_countAll_not_crossFrontend
    (P₂ : Projection (tilelangCrossEntropyFrontend ceNegTileLangCtx)) :
    ¬ CrossFrontendEquiv tritonCrossEntropyProjection P₂
      ceNegTritonSpec
      (TileLang.rowFwdBound 2 2, TileLang.meanCountAllBound 2, TileLang.bwdBound 2 2)
      .triv ceNegInit := by
  intro heq
  obtain ⟨hex, _⟩ := crossEntropy_nanoGPT_ordinary_correct ceNegTritonSpec.regions
    ceNegTritonSpec.hInj ceNegTritonSpec.hV ceNegTritonSpec.hVB ceNegTritonSpec.hcover
    ceNegInit ceNegInit_valid
  have hu : tritonCrossEntropyFrontend.run ceNegTritonSpec .triv ceNegInit =
      some { ceNegInit with
        mem := crossEntropyCanonMem (ceNegRegions .out) (ceNegRegions .outCount)
          (ceNegRegions .dLogits) 2 2
          ((Classical.choose hex).readMem (ceNegRegions .out) 0)
          ((Classical.choose hex).readMem (ceNegRegions .outCount) 0)
          (fun i c => (Classical.choose hex).readMem (ceNegRegions .dLogits) (i.val * 2 + c.val))
          ceNegInit.mem } := by
    unfold tritonCrossEntropyFrontend
    simp only [ceNegTritonSpec, ceNegInit_valid, ↓reduceIte]
    exact dif_pos hex
  obtain ⟨v, badLoss, goodLoss, hv, hfwd, hvOut, hlt⟩ := crossEntropy_countAll_runs_on_negInit
  have hOutEq := crossFrontend_outputs_agree_of_run heq hu hv ⟨0, by decide⟩ 0
  have hPort0 : (tritonCrossEntropyFrontend.outputs ceNegTritonSpec).get ⟨0, by decide⟩ =
      ceNegRegions .out := rfl
  rw [hPort0, hvOut] at hOutEq
  have hFinalExec : AlgorithmExecution
      (fullStages ceNegTritonSpec.regions ignoreIndex 2 2 2 2 1)
      ceNegInit (Classical.choose hex) := Classical.choice (Classical.choose_spec hex)
  have hTOut : (Classical.choose hex).readMem (ceNegRegions .out) 0 =
      canonicalLossVal
        (fun (i : Fin 2) (c : Fin 2) => ceNegInit.readMem (ceNegRegions .logits) (i.val * 2 + c.val))
        (fun i : Fin 2 => ceNegInit.readMemValue .int (ceNegRegions .targets) i.val) :=
    triton_fullStages_out_canonical ceNegTritonSpec ceNegInit ceNegInit_valid hFinalExec
  have hgoodEq : goodLoss = canonicalLossVal
      (fun (i : Fin 2) (c : Fin 2) => ceNegInit.readMem (ceNegRegions .logits) (i.val * 2 + c.val))
      (fun i : Fin 2 => ceNegInit.readMemValue .int (ceNegRegions .targets) i.val) := by
    have hpos : 0 < activeCount ignoreIndex
        (fun i : Fin 2 => ceNegInit.readMemValue .int (ceNegRegions .targets) i.val) := by
      rw [ceNegInit_activeCount]; decide
    rw [canonicalLossVal_active _ _ hpos] at hfwd
    exact (Option.some.inj hfwd).symm
  have hOutEq' : crossEntropyCanonMem (ceNegRegions .out) (ceNegRegions .outCount)
      (ceNegRegions .dLogits) 2 2
      ((Classical.choose hex).readMem (ceNegRegions .out) 0)
      ((Classical.choose hex).readMem (ceNegRegions .outCount) 0)
      (fun i c => (Classical.choose hex).readMem (ceNegRegions .dLogits) (i.val * 2 + c.val))
      ceNegInit.mem (ceNegRegions .out) 0 = MemCell.real badLoss := hOutEq
  rw [crossEntropyCanonMem_out, hTOut, ← hgoodEq] at hOutEq'
  exact memCell_real_ne hlt.ne' hOutEq'

/-- **Same-State Positive Witness (Cross-Entropy):**
On the exact same `ceNegInit` state where `meanCountAllBound 2` fails for every `P₂`,
the genuine masked `(rowFwdBound 2 2, meanBound 2, bwdBound 2 2)` PASSES frozen `CrossFrontendEquiv`! -/
theorem crossEntropy_negInit_positive :
    CrossFrontendEquiv tritonCrossEntropyProjection (tilelangCrossEntropyProjection ceNegTileLangCtx)
      ceNegTritonSpec (TileLang.rowFwdBound 2 2, TileLang.meanBound 2, TileLang.bwdBound 2 2)
      .triv ceNegInit :=
  crossEntropy_crossFrontend_equiv ceNegTritonSpec ceNegTileLangCtx
    rfl rfl rfl rfl rfl rfl rfl rfl ceNegInit ceNegInit_valid

/-! ## Section 6: Axiom and Trust-Assumption Audits -/

#axiomsClean crossEntropy_crossFrontend_equiv
#axiomsClean crossEntropy_crossFrontend_equiv_of_bind
#axiomsClean crossEntropy_countAll_runs_on_negInit
#axiomsClean crossEntropy_countAll_not_crossFrontend
#axiomsClean crossEntropy_negInit_positive

#print_trust_assumptions crossEntropy_crossFrontend_equiv
#print_trust_assumptions crossEntropy_countAll_not_crossFrontend
#print_trust_assumptions crossEntropy_negInit_positive

end
end VeriTile.Bench.NanoGPT.Equiv.Batch2.CrossEntropy
