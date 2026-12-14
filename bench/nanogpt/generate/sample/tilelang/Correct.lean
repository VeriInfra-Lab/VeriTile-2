import bench.nanogpt.generate.sample.tilelang.Kernels
import bench.nanogpt.generate.sample.Spec
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Triton.Random.Values

/-! Real-semantics correctness of the TileLang `sample_step` kernel (#226) and
its iterated whole-row composition against the shared inverse-CDF specification
`Spec.lean` relative to a uniform draw `u ∈ [0, 1)` (including deterministic
`Random.randReal`). Makes no claim of equality with `torch.multinomial` or GPU
execution; the autoregressive generation loop stays host code in the trust base. -/
namespace VeriTile.Bench.NanoGPT.Generate.Sample.Tile
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 1500000

def addr (n : Lean.Name) (off : Nat := 0) : Addr := ⟨.global 0, ⟨n.toString⟩, off⟩

private def stateView : Expr.Scalar :=
  .region { base := addr `State 0, axes := [⟨4, 1⟩], dtype := .fp32 }

private def outView : Expr.Scalar :=
  .region { base := addr `Out 0, axes := [⟨1, 1⟩], dtype := .fp32 }

private def frame (R : RoundingModel) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`b, .integer 0), (`State, stateView), (`Out, outView)]
    fixed := [`State, `Out, `b]
    floats := some (.real R) }

private def body (op : Binary) : List Statement :=
  [.assign (.variable `cdf) cdfExpr,
   .assign (.index `Out [.atIndex (.integer 0)]) (stepExpr op)]

open private deviceStep from VeriTile.TileLang.DSL.Expr in
private theorem runBody (R : RoundingModel) (_fast : kernel.fastMath = some false)
    (s : DistState) (hr : 0 < s.numRanks) :
    kernel.evalFloatThread R ⟨0, [0]⟩ 0 s =
      (do
        let f ← (body .le).foldlM Expr.step (frame R s)
        pure f.memory : Except String DistState) := by
  unfold Program.evalFloatThread Program.evalExprThread
  simp only [show decide (0 < s.numRanks) = true from decide_eq_true hr]
  with_unfolding_all rfl

open private read from VeriTile.TileLang.DSL.Expr in
private def readFpCell (R : RoundingModel) (v : MemCell) : Except String Expr.Scalar :=
  read (frame R { DistState.single default with cell := fun _ => v })
    { base := addr `State 0, axes := [], dtype := .fp32 }

private def cdfFrame (R : RoundingModel) (s : DistState) (c : ℝ) : Expr.Frame :=
  { frame R s with names := (`cdf, Expr.Scalar.float .fp32 (some c)) :: (frame R s).names }

private theorem cdfAssign (R : RoundingModel) (_fast : kernel.fastMath = some false)
    (s : DistState) (prev prob : ℝ)
    (hprev : s.cell (addr `State 0) = .of .fp32 (some prev))
    (hprob : s.cell (addr `State 1) = .of .fp32 (some prob)) :
    Expr.step (frame R s) (.assign (.variable `cdf) cdfExpr) =
      .ok (cdfFrame R s (prev + prob)) := by
  have left : Expr.eval (frame R s) (stateAt 0) = readFpCell R (s.cell (addr `State 0)) := by
    with_unfolding_all rfl
  have right : Expr.eval (frame R s) (stateAt 1) = readFpCell R (s.cell (addr `State 1)) := by
    with_unfolding_all rfl
  rw [Expr.step, cdfExpr, Expr.eval, left, right, hprev, hprob]
  · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem evalState3 (R : RoundingModel) (s : DistState) (c acc : ℝ)
    (hacc : s.cell (addr `State 3) = .of .fp32 (some acc)) :
    Expr.eval (cdfFrame R s c) (stateAt 3) = .ok (.float .fp32 (some acc)) := by
  have hread : Expr.eval (cdfFrame R s c) (stateAt 3) = readFpCell R (s.cell (addr `State 3)) := by
    with_unfolding_all rfl
  rw [hread, hacc]
  with_unfolding_all rfl

private theorem evalAccPlusOne (R : RoundingModel) (s : DistState) (c acc : ℝ)
    (hacc : s.cell (addr `State 3) = .of .fp32 (some acc)) :
    Expr.eval (cdfFrame R s c) (.binary .add (stateAt 3) (.decimal "1.0")) =
      .ok (.float .fp32 (some (acc + 1))) := by
  have ha := evalState3 R s c acc hacc
  have hone : Expr.eval (cdfFrame R s c) (.decimal "1.0") =
      .ok (.float .real (some (OfScientific.ofScientific 10 true 1 : ℝ))) := by
    with_unfolding_all rfl
  rw [Expr.eval, ha, hone]
  · have h1 : (OfScientific.ofScientific 10 true 1 : ℝ) = 1 := by norm_num
    rw [h1]
    with_unfolding_all rfl
  all_goals intro h; cases h

private theorem evalStepLe (R : RoundingModel) (_fast : kernel.fastMath = some false)
    (s : DistState) (c u acc : ℝ)
    (hu : s.cell (addr `State 2) = .of .fp32 (some u))
    (hacc : s.cell (addr `State 3) = .of .fp32 (some acc)) :
    Expr.eval (cdfFrame R s c) (stepExpr .le) =
      .ok (.float .fp32 (some (if c ≤ u then acc + 1 else acc))) := by
  have right : Expr.eval (cdfFrame R s c) (stateAt 2) = readFpCell R (s.cell (addr `State 2)) := by
    with_unfolding_all rfl
  have cmp : Expr.eval (cdfFrame R s c) (.binary .le (.ident `cdf) (stateAt 2)) =
      .ok (.boolean (!(Expr.Floats.real R).lt (some u) (some c))) := by
    rw [Expr.eval, right, hu]
    · with_unfolding_all rfl
    all_goals intro h; cases h
  rw [stepExpr, Expr.eval, cmp]
  have hcond : (!(Expr.Floats.real R).lt (some u) (some c)) = decide (c ≤ u) := by
    change (!decide ((u : WithBot ℝ) < (c : WithBot ℝ))) = decide (c ≤ u)
    by_cases hle : c ≤ u
    · have hnot : ¬((u : WithBot ℝ) < (c : WithBot ℝ)) := by
        rw [WithBot.coe_lt_coe]; exact not_lt.mpr hle
      simp [hle, hnot]
    · have hlt : (u : WithBot ℝ) < (c : WithBot ℝ) := by
        rw [WithBot.coe_lt_coe]; exact lt_of_not_ge hle
      simp [hle, hlt]
  have ha := evalState3 R s c acc hacc
  have hs := evalAccPlusOne R s c acc hacc
  with_unfolding_all
  change (if !(Expr.Floats.real R).lt (some u) (some c) then
      Expr.eval (cdfFrame R s c) (.binary .add (stateAt 3) (.decimal "1.0"))
    else Expr.eval (cdfFrame R s c) (stateAt 3)) = _
  rw [hcond, hs, ha]
  by_cases hle : c ≤ u <;> simp [hle]

open private assign from VeriTile.TileLang.DSL.Expr in
/-- Single-step execution of the complete TileLang `sample_step` program.
Holds for every `RoundingModel R`; the global store rounds at `fp32` via
`Expr.storeCell`. -/
theorem sample_step_eval (R : RoundingModel) (fast : kernel.fastMath = some false)
    (s : DistState) (hr : 0 < s.numRanks) (prev prob u acc : ℝ)
    (hprev : s.cell (addr `State 0) = .of .fp32 (some prev))
    (hprob : s.cell (addr `State 1) = .of .fp32 (some prob))
    (hu : s.cell (addr `State 2) = .of .fp32 (some u))
    (hacc : s.cell (addr `State 3) = .of .fp32 (some acc)) :
    kernel.evalFloatThread R ⟨0, [0]⟩ 0 s =
      .ok (s.putCell (addr `Out 0) (Expr.storeCell R (.global 0) .fp32 .fp32
        (some (if prev + prob ≤ u then acc + 1 else acc)))) := by
  rw [runBody R fast s hr]
  unfold body
  simp only [List.foldlM_cons, List.foldlM_nil]
  rw [cdfAssign R fast s prev prob hprev hprob]
  let g := cdfFrame R s (prev + prob)
  with_unfolding_all change (do
    let out ← (do
      let h ← (do
        let v ← Expr.eval g (stepExpr .le)
        assign g (.index `Out [.atIndex (.integer 0)]) v)
      pure h)
    pure out.memory : Except String DistState) = _
  rw [evalStepLe R fast s (prev + prob) u acc hu hacc]
  with_unfolding_all rfl

/-- Per-bin correctness: when `State` holds `[cumProb p j, p j, u, countCdfLePrefix p u j]`,
one launch of `sample_step` writes `countCdfLePrefix p u (j + 1)` to `Out[0]`
(through `Expr.storeCell R`). Holds for every `RoundingModel R`. -/
theorem sample_step_bin (R : RoundingModel) (fast : kernel.fastMath = some false)
    (s : DistState) (hr : 0 < s.numRanks)
    {V : Nat} (p : Fin V → ℝ) (j : Fin V) (u : ℝ)
    (hprev : s.cell (addr `State 0) = .of .fp32 (some (cumProb p j.val)))
    (hprob : s.cell (addr `State 1) = .of .fp32 (some (p j)))
    (hu : s.cell (addr `State 2) = .of .fp32 (some u))
    (hacc : s.cell (addr `State 3) = .of .fp32 (some (countCdfLePrefix p u j.val : ℝ))) :
    kernel.evalFloatThread R ⟨0, [0]⟩ 0 s =
      .ok (s.putCell (addr `Out 0) (Expr.storeCell R (.global 0) .fp32 .fp32
        (some (countCdfLePrefix p u (j.val + 1) : ℝ)))) := by
  rw [sample_step_eval R fast s hr (cumProb p j.val) (p j) u (countCdfLePrefix p u j.val : ℝ)
    hprev hprob hu hacc]
  rw [← cumProb_succ p j, countCdfLePrefix_succ p u j]
  split_ifs <;> simp

/-- Host-staged input preparation for step `j` of a row scan over `p` with draw `u`:
packs `[cumProb p j, p j, u, prevOut]` into `State[0..3]`. Because the four
elements sit at distinct offsets `0, 1, 2, 3` of `State`, no assumption on region
name strings is needed. -/
def loadStep (sPrev : DistState) {V : Nat} (p : Fin V → ℝ) (u : ℝ) (j : Fin V) : DistState :=
  let prevOut := sPrev.cell (addr `Out 0)
  { sPrev with
    cell := fun a =>
      if a = addr `State 0 then .of .fp32 (some (cumProb p j.val))
      else if a = addr `State 1 then .of .fp32 (some (p j))
      else if a = addr `State 2 then .of .fp32 (some u)
      else if a = addr `State 3 then prevOut
      else sPrev.cell a }

/-- Iterated whole-row execution of `kernel.evalFloatThread` over the first `m`
bins (`0 ≤ m ≤ V`), starting from `Out[0] = 0.0`. -/
def iterRow (R : RoundingModel) (s0 : DistState) {V : Nat} (p : Fin V → ℝ) (u : ℝ) :
    (m : Nat) → m ≤ V → Except String DistState
  | 0, _ => .ok (s0.putCell (addr `Out 0) (.of .fp32 (some 0)))
  | m + 1, hm => do
      let sPrev ← iterRow R s0 p u m (Nat.le_of_succ_le hm)
      kernel.evalFloatThread R ⟨0, [0]⟩ 0 (loadStep sPrev p u ⟨m, hm⟩)

private theorem state_addr_ne {i j : Nat} (h : i ≠ j) : addr `State i ≠ addr `State j := by
  intro heq
  exact h (congrArg Addr.offset heq)

private theorem storeCell_fp32_exact (R : RoundingModel) (x : ℝ)
    (hx : R.round .fp32 x = x) :
    Expr.storeCell R (.global 0) .fp32 .fp32 (some x) = .of .fp32 (some x) := by
  change MemCell.of .fp32 (some (R.round .fp32 x)) = MemCell.of .fp32 (some x)
  rw [hx]

private theorem iterRow_prefix (R : RoundingModel) (fast : kernel.fastMath = some false)
    (s0 : DistState) (hr : 0 < s0.numRanks)
    {V : Nat} (p : Fin V → ℝ) (u : ℝ)
    (hIntExact : ∀ n : Nat, n ≤ V → R.round .fp32 (n : ℝ) = (n : ℝ)) :
    ∀ (m : Nat) (hm : m ≤ V),
      ∃ s, iterRow R s0 p u m hm = .ok s ∧
        s.numRanks = s0.numRanks ∧
        s.cell (addr `Out 0) = .of .fp32 (some (countCdfLePrefix p u m : ℝ)) := by
  intro m
  induction m with
  | zero =>
    intro _
    refine ⟨s0.putCell (addr `Out 0) (.of .fp32 (some 0)), rfl, rfl, ?_⟩
    simp [DistState.putCell, countCdfLePrefix_zero]
  | succ m ih =>
    intro hm
    obtain ⟨sPrev, hPrev, hRanks, hOut⟩ := ih (Nat.le_of_succ_le hm)
    let j : Fin V := ⟨m, hm⟩
    let sIn := loadStep sPrev p u j
    have hInRanks : 0 < sIn.numRanks := by
      change 0 < sPrev.numRanks
      omega
    have hprev : sIn.cell (addr `State 0) = .of .fp32 (some (cumProb p j.val)) := by
      simp [sIn, loadStep]
    have hprob : sIn.cell (addr `State 1) = .of .fp32 (some (p j)) := by
      simp [sIn, loadStep, state_addr_ne (by decide : 1 ≠ 0)]
    have hu : sIn.cell (addr `State 2) = .of .fp32 (some u) := by
      simp [sIn, loadStep, state_addr_ne (by decide : 2 ≠ 0), state_addr_ne (by decide : 2 ≠ 1)]
    have hacc : sIn.cell (addr `State 3) = .of .fp32 (some (countCdfLePrefix p u j.val : ℝ)) := by
      simp [sIn, loadStep, hOut, j,
        state_addr_ne (by decide : 3 ≠ 0),
        state_addr_ne (by decide : 3 ≠ 1),
        state_addr_ne (by decide : 3 ≠ 2)]
    have hstep := sample_step_bin R fast sIn hInRanks p j u hprev hprob hu hacc
    have hexact := storeCell_fp32_exact R (countCdfLePrefix p u (j.val + 1) : ℝ)
      (hIntExact _ (countCdfLePrefix_le p u (j.val + 1)))
    rw [hexact] at hstep
    refine ⟨sIn.putCell (addr `Out 0) (.of .fp32 (some (countCdfLePrefix p u (j.val + 1) : ℝ))),
      ?_, ?_, ?_⟩
    · simp only [iterRow, hPrev, bind, Except.bind]
      exact hstep
    · simpa [sIn, loadStep, DistState.putCell] using hRanks
    · simp [DistState.putCell, j]

/-- **Headline (TileLang).** Iterating `sample_step` (`kernel.evalFloatThread`)
across all `V` bins for any probability distribution `p`, any uniform draw
`u < 1`, and any rounding model `R` that represents integers `0..V` exactly in
FP32 (satisfied by `RoundingModel.triv` and by IEEE FP32 for `V < 2^24`)
succeeds and writes `Out[0] = sampleIndex p u`, satisfying `IsInverseCDFSample p u`. -/
theorem sample_row_iter (R : RoundingModel) (fast : kernel.fastMath = some false)
    (s0 : DistState) (hr : 0 < s0.numRanks)
    {V : Nat} (p : Fin V → ℝ) (hp : IsProbDist p) {u : ℝ} (hu : u < 1)
    (hIntExact : ∀ n : Nat, n ≤ V → R.round .fp32 (n : ℝ) = (n : ℝ)) :
    ∃ sFinal, iterRow R s0 p u V le_rfl = .ok sFinal ∧
      sFinal.cell (addr `Out 0) = .of .fp32 (some (sampleIndex p u : ℝ)) ∧
      ∃ hlt : sampleIndex p u < V, IsInverseCDFSample p u ⟨sampleIndex p u, hlt⟩ := by
  obtain ⟨sFinal, hIter, _, hOut⟩ := iterRow_prefix R fast s0 hr p u hIntExact V le_rfl
  rw [countCdfLePrefix_full, ← sampleIndex_eq_countCdfLe hp hu] at hOut
  exact ⟨sFinal, hIter, hOut, sampleIndex_lt hp hu, sampleIndex_spec hp hu⟩

/-- Corollary instantiating `sample_row_iter` with deterministic Philox `rand`
(`u = Random.randReal seed row .bits32 10 ∈ [0, 1)`). -/
theorem sample_row_iter_rand (R : RoundingModel) (fast : kernel.fastMath = some false)
    (s0 : DistState) (hr : 0 < s0.numRanks)
    {V : Nat} (p : Fin V → ℝ) (hp : IsProbDist p)
    (hIntExact : ∀ n : Nat, n ≤ V → R.round .fp32 (n : ℝ) = (n : ℝ))
    (seed row : Int) :
    let u := Random.randReal seed row .bits32 10
    ∃ sFinal, iterRow R s0 p u V le_rfl = .ok sFinal ∧
      sFinal.cell (addr `Out 0) = .of .fp32 (some (sampleIndex p u : ℝ)) ∧
      ∃ hlt : sampleIndex p u < V, IsInverseCDFSample p u ⟨sampleIndex p u, hlt⟩ :=
  sample_row_iter R fast s0 hr p hp (Random.randReal_range seed row .bits32 10).2.2 hIntExact

/-- Negative control: at an exact CDF boundary (`cdf = u`), replacing `<=` in
the actual kernel RHS `stepExpr` by `<` fails to increment `Acc`. The
distinction holds before any lossy global store, for every rounding model `R`. -/
theorem lt_misses_boundary (R : RoundingModel) (fast : kernel.fastMath = some false)
    (s : DistState) (u acc : ℝ)
    (hu : s.cell (addr `State 2) = .of .fp32 (some u))
    (hacc : s.cell (addr `State 3) = .of .fp32 (some acc)) :
    Expr.eval (cdfFrame R s u) (stepExpr .le) = .ok (.float .fp32 (some (acc + 1))) ∧
    Expr.eval (cdfFrame R s u) (stepExpr .lt) = .ok (.float .fp32 (some acc)) := by
  constructor
  · rw [evalStepLe R fast s u u acc hu hacc, if_pos le_rfl]
  have right : Expr.eval (cdfFrame R s u) (stateAt 2) = readFpCell R (s.cell (addr `State 2)) := by
    with_unfolding_all rfl
  have cmp : Expr.eval (cdfFrame R s u) (.binary .lt (.ident `cdf) (stateAt 2)) =
      .ok (.boolean ((Expr.Floats.real R).lt (some u) (some u))) := by
    rw [Expr.eval, right, hu]
    · with_unfolding_all rfl
    all_goals intro h; cases h
  have ha := evalState3 R s u acc hacc
  rw [stepExpr, Expr.eval, cmp]
  simp only [Expr.Floats.real, lt_self_iff_false, decide_false]
  with_unfolding_all simpa using ha

#axiomsClean sample_step_eval
#axiomsClean sample_step_bin
#axiomsClean sample_row_iter
#axiomsClean sample_row_iter_rand
#axiomsClean lt_misses_boundary
#print_trust_assumptions sample_step_eval
#print_trust_assumptions sample_row_iter
#print_trust_assumptions sample_row_iter_rand
#print_trust_assumptions lt_misses_boundary

end
end VeriTile.Bench.NanoGPT.Generate.Sample.Tile
