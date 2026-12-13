import bench.equiv.softmax_fusion.Kernels
import bench.equiv.softmax_fusion.Exec
import bench.equiv.softmax_fusion.Frames
import bench.equiv.softmax_fusion.Equiv
import VeriTile.Staging.Equiv.EquivLibSpec
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Public Client for V3.1 (#249): Naive 4-Pass Softmax ≡ Fused Softmax

Zero `open private`. Directly exercises:
1. Three iterative applications of `#240`'s `VeriTile.Equiv.Optimization.fusion`
   (`max + exp` → `maxExpStaged`, `maxExpStaged + sum` → `maxExpSumStaged`,
   `maxExpSumStaged + div` → `fourPassStaged`), chained with whole-grid scratch
   elimination (`fourPassStaged_gridEquiv_fused`) to establish the full
   `FourPassOutput ↔ GridOutput fusedAlg` equivalence for arbitrary `RoundingModel R`.
2. Whole-grid reuse of `SoftmaxStable` and `OnlineSoftmax` at `R = .triv`.
3. Non-vacuous concrete 2-row (`M = 2, B = 2`) readback at both `.triv` and
   `fp16OverflowModel`.
4. Negative control showing that omitting max subtraction (`fusedNoMaxKernel`)
   is not equivalent under `fp16OverflowModel` (which satisfies `MonoRounding`,
   `OddRounding`, and `GridNested`), while agreeing at `R = .triv`.
-/

namespace VeriTile.Tests.Equiv.SoftmaxFusion

open VeriTile.Triton
open VeriTile.Equiv
open VeriTile.Bench.Equiv.SoftmaxFusion

noncomputable section

/-! ## Bridging `GridAccessFrame` to `#240`'s `Optimization.LocalEffect` -/

private theorem localEffect_of_frame (R : RoundingModel) (k : AlgKernel) (g : Grid)
    (s : BlockState) (F : GridAccessFrame R k g s)
    (total : ∀ (i : GridIndex g) (m : Memory),
      ∃ f, execR R k ({ s with mem := m }.withGridIndex i) = some f)
    (i : GridIndex g) :
    Optimization.LocalEffect (Optimization.visit R k s i) (F.reads i) (F.writes i) := by
  constructor
  · intro m
    obtain ⟨f, hf⟩ := total i m
    refine ⟨f.mem, by simp [Optimization.visit, hf], ?_⟩
    rintro ⟨r, n⟩ hnot
    exact F.frame i m f hf r n hnot
  · intro m n fm fn hfm hfn agree
    simp only [Optimization.visit, Option.map_eq_some_iff] at hfm hfn
    obtain ⟨fm', hfm', rfl⟩ := hfm
    obtain ⟨fn', hfn', rfl⟩ := hfn
    have hAgree : ∀ r o, (r, o) ∈ F.reads i → m r o = n r o := fun r o h => agree (r, o) h
    obtain ⟨t', ht', hsame⟩ := F.determined i m n hAgree fm' hfm'
    have hEq : t' = fn' := Option.some.inj (ht'.symm.trans hfn')
    subst hEq
    rintro ⟨r, o⟩ hw
    exact hsame r o hw

private theorem localEffect_bind {P C : Memory → Option Memory} {ra wa rb wb : Optimization.CellSet}
    (hP : Optimization.LocalEffect P ra wa) (hC : Optimization.LocalEffect C rb wb) :
    Optimization.LocalEffect (fun m => (P m).bind C) (ra ∪ rb) (wa ∪ wb) := by
  constructor
  · intro m
    obtain ⟨p, hp, hpFrame⟩ := hP.1 m
    obtain ⟨q, hq, hqFrame⟩ := hC.1 p
    refine ⟨q, by simp [hp, hq], ?_⟩
    intro c hc
    rw [hqFrame c (fun h => hc (Or.inr h)), hpFrame c (fun h => hc (Or.inl h))]
  · intro m n fm fn hfm hfn agree c hc
    obtain ⟨p1, hp1, hp1Frame⟩ := hP.1 m
    obtain ⟨p2, hp2, hp2Frame⟩ := hP.1 n
    dsimp only at hfm hfn
    rw [hp1, Option.bind_some] at hfm
    rw [hp2, Option.bind_some] at hfn
    have hpAgreeW : ∀ c' ∈ wa, p1 c'.1 c'.2 = p2 c'.1 c'.2 :=
      hP.2 m n p1 p2 hp1 hp2 (fun c' hc' => agree c' (Or.inl hc'))
    have hpAgreeRb : ∀ c' ∈ rb, p1 c'.1 c'.2 = p2 c'.1 c'.2 := by
      intro c' hc'
      by_cases hw : c' ∈ wa
      · exact hpAgreeW c' hw
      · rw [hp1Frame c' hw, hp2Frame c' hw, agree c' (Or.inr hc')]
    by_cases hwb : c ∈ wb
    · exact hC.2 p1 p2 fm fn hfm hfn hpAgreeRb c hwb
    · have hwa : c ∈ wa := hc.resolve_right hwb
      obtain ⟨q1, hq1, hq1Frame⟩ := hC.1 p1
      obtain ⟨q2, hq2, hq2Frame⟩ := hC.1 p2
      have hEq1 : fm = q1 := Option.some.inj (hfm.symm.trans hq1)
      have hEq2 : fn = q2 := Option.some.inj (hfn.symm.trans hq2)
      subst hEq1; subst hEq2
      rw [hq1Frame c hwb, hq2Frame c hwb, hpAgreeW c hwa]

/-! ## Per-block step composition lemmas for `#240` `Optimization.fusion` -/

private theorem combine_max_exp (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) (i : GridIndex (rowGrid M)) (m : Memory) :
    Optimization.visit R (maxExpStagedAlg "x" "m" "e" B) s i m =
      (Optimization.visit R (maxAlg "x" "m" B) s i m).bind
        (Optimization.visit R (expAlg "x" "m" "e" B) s i) := by
  obtain ⟨f12, hf12, hm12, _⟩ :=
    maxExpStagedAlg_execR R "x" "m" "e" hB ({ s with mem := m }.withGridIndex i)
  obtain ⟨f1, hf1, hm1, _⟩ :=
    maxAlg_execR R "x" "m" hB ({ s with mem := m }.withGridIndex i)
  obtain ⟨f2, hf2, hm2, _⟩ :=
    expAlg_execR R "x" "m" "e" B ({ s with mem := f1.mem }.withGridIndex i)
  simp only [Optimization.visit, hf12, hf1, Option.map_some, Option.bind_some, hf2]
  simp [hm12, hm2, hm1]

private theorem combine_maxExp_sum (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) (i : GridIndex (rowGrid M)) (m : Memory) :
    Optimization.visit R (maxExpSumStagedAlg "x" "m" "e" "s" B) s i m =
      (Optimization.visit R (maxExpStagedAlg "x" "m" "e" B) s i m).bind
        (Optimization.visit R (sumAlg "e" "s" B) s i) := by
  obtain ⟨f123, hf123, hm123, _⟩ :=
    maxExpSumStagedAlg_execR R "x" "m" "e" "s" hB ({ s with mem := m }.withGridIndex i)
  obtain ⟨f12, hf12, hm12, _⟩ :=
    maxExpStagedAlg_execR R "x" "m" "e" hB ({ s with mem := m }.withGridIndex i)
  obtain ⟨f3, hf3, hm3, _⟩ :=
    sumAlg_execR R "e" "s" B ({ s with mem := f12.mem }.withGridIndex i)
  simp only [Optimization.visit, hf123, hf12, Option.map_some, Option.bind_some, hf3]
  simp [hm123, hm3, hm12]

private theorem combine_maxExpSum_div (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) (i : GridIndex (rowGrid M)) (m : Memory) :
    Optimization.visit R (fourPassStagedAlg "x" "m" "e" "s" "y" B) s i m =
      (Optimization.visit R (maxExpSumStagedAlg "x" "m" "e" "s" B) s i m).bind
        (Optimization.visit R (divAlg "e" "s" "y" B) s i) := by
  obtain ⟨f4, hf4, hm4, _⟩ :=
    fourPassStagedAlg_execR R "x" "m" "e" "s" "y" hB ({ s with mem := m }.withGridIndex i)
  obtain ⟨f123, hf123, hm123, _⟩ :=
    maxExpSumStagedAlg_execR R "x" "m" "e" "s" hB ({ s with mem := m }.withGridIndex i)
  obtain ⟨fd, hfd, hmd, _⟩ :=
    divAlg_execR R "e" "s" "y" B ({ s with mem := f123.mem }.withGridIndex i)
  simp only [Optimization.visit, hf4, hf123, Option.map_some, Option.bind_some, hfd]
  simp [hm4, hmd, hm123]

/-! ## Disjointness helper for row-partitioned cell sets across distinct rows -/

private theorem rowOrScalar_disjoint (B : Nat) {M : Nat} {i j : GridIndex (rowGrid M)} (hne : i ≠ j)
    (c : RegionName × Nat)
    (h1 : c ∈ scalarCell "m" i ∨ c ∈ rowCells "e" B i ∨ c ∈ scalarCell "s" i ∨ c ∈ rowCells "y" B i)
    (h2 : c ∈ rowCells "x" B j ∨ c ∈ scalarCell "m" j ∨ c ∈ rowCells "e" B j ∨
          c ∈ scalarCell "s" j ∨ c ∈ rowCells "y" B j) : False := by
  have regNe : ∀ (r1 r2 : RegionName), c.1 = r1 → c.1 = r2 → r1 ≠ r2 → False :=
    fun _ _ hr1 hr2 h => h (hr1.symm.trans hr2)
  have scFst : ∀ {r : RegionName} {k : GridIndex (rowGrid M)}, c ∈ scalarCell r k → c.1 = r :=
    fun h => congrArg Prod.fst (Set.mem_singleton_iff.mp h)
  rcases h1 with h1 | h1 | h1 | h1
  · rcases h2 with h2 | h2 | h2 | h2 | h2
    · exact regNe "m" "x" (scFst h1) h2.1 (by decide)
    · exact Set.disjoint_left.mp (scalarCell_disjoint hne) h1 h2
    · exact regNe "m" "e" (scFst h1) h2.1 (by decide)
    · exact regNe "m" "s" (scFst h1) (scFst h2) (by decide)
    · exact regNe "m" "y" (scFst h1) h2.1 (by decide)
  · rcases h2 with h2 | h2 | h2 | h2 | h2
    · exact regNe "e" "x" h1.1 h2.1 (by decide)
    · exact regNe "e" "m" h1.1 (scFst h2) (by decide)
    · exact Set.disjoint_left.mp (rowCells_disjoint hne) h1 h2
    · exact regNe "e" "s" h1.1 (scFst h2) (by decide)
    · exact regNe "e" "y" h1.1 h2.1 (by decide)
  · rcases h2 with h2 | h2 | h2 | h2 | h2
    · exact regNe "s" "x" (scFst h1) h2.1 (by decide)
    · exact regNe "s" "m" (scFst h1) (scFst h2) (by decide)
    · exact regNe "s" "e" (scFst h1) h2.1 (by decide)
    · exact Set.disjoint_left.mp (scalarCell_disjoint hne) h1 h2
    · exact regNe "s" "y" (scFst h1) h2.1 (by decide)
  · rcases h2 with h2 | h2 | h2 | h2 | h2
    · exact regNe "y" "x" h1.1 h2.1 (by decide)
    · exact regNe "y" "m" h1.1 (scFst h2) (by decide)
    · exact regNe "y" "e" h1.1 h2.1 (by decide)
    · exact regNe "y" "s" h1.1 (scFst h2) (by decide)
    · exact Set.disjoint_left.mp (rowCells_disjoint hne) h1 h2

/-! ## Three iterative applications of `#240`'s `VeriTile.Equiv.Optimization.fusion` -/

/-- Step 1 via `#240` `Optimization.fusion`: fuse `maxAlg` + `expAlg` into `maxExpStagedAlg`. -/
theorem step1_fusion_max_exp (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) {O : Type} (observe : Memory → O) :
    Optimization.AllOrders R (maxAlg "x" "m" B) (.grid (rowGrid M)) s ∧
    (∀ m, Optimization.AllOrders R (expAlg "x" "m" "e" B) (.grid (rowGrid M)) { s with mem := m }) ∧
    Optimization.AllOrders R (maxExpStagedAlg "x" "m" "e" B) (.grid (rowGrid M)) s ∧
    (∀ out,
      Optimization.TwoPassOutput R (maxAlg "x" "m" B) (expAlg "x" "m" "e" B) (rowGrid M) s
        observe out ↔
      GridOutput R (maxExpStagedAlg "x" "m" "e" B) (.grid (rowGrid M)) s observe out) := by
  have hMax := localEffect_of_frame R (maxAlg "x" "m" B) (rowGrid M) s
    (maxFrame R "x" "m" M hB s)
    (fun i m => let ⟨f, hf, _, _⟩ := maxAlg_execR R "x" "m" hB ({ s with mem := m }.withGridIndex i); ⟨f, hf⟩)
  have hExp := localEffect_of_frame R (expAlg "x" "m" "e" B) (rowGrid M) s
    (expFrame R "x" "m" "e" M B s)
    (fun i m => let ⟨f, hf, _, _⟩ := expAlg_execR R "x" "m" "e" B ({ s with mem := m }.withGridIndex i); ⟨f, hf⟩)
  have hApart : Optimization.BlockIndependent
      (fun i => (maxFrame R "x" "m" M hB s).reads i ∪ (expFrame R "x" "m" "e" M B s).reads i)
      (fun i => (maxFrame R "x" "m" M hB s).writes i ∪ (expFrame R "x" "m" "e" M B s).writes i) := by
    intro i j hne
    refine Set.disjoint_left.mpr fun c hc1 hc2 => ?_
    refine rowOrScalar_disjoint B hne c ?_ ?_
    · rcases hc1 with hm | he
      · exact Or.inl hm
      · exact Or.inr (Or.inl he)
    · rcases hc2 with (hx | (hx | hm)) | (hm | he)
      · exact Or.inl hx
      · exact Or.inl hx
      · exact Or.inr (Or.inl hm)
      · exact Or.inr (Or.inl hm)
      · exact Or.inr (Or.inr (Or.inl he))
  exact Optimization.fusion R (maxAlg "x" "m" B) (expAlg "x" "m" "e" B)
    (maxExpStagedAlg "x" "m" "e" B) (rowGrid M) s _ _ _ _ observe
    hMax hExp hApart (combine_max_exp R M hB s)

/-- Step 2 via `#240` `Optimization.fusion`: fuse `maxExpStagedAlg` + `sumAlg` into
`maxExpSumStagedAlg`. -/
theorem step2_fusion_maxExp_sum (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) {O : Type} (observe : Memory → O) :
    Optimization.AllOrders R (maxExpStagedAlg "x" "m" "e" B) (.grid (rowGrid M)) s ∧
    (∀ m, Optimization.AllOrders R (sumAlg "e" "s" B) (.grid (rowGrid M)) { s with mem := m }) ∧
    Optimization.AllOrders R (maxExpSumStagedAlg "x" "m" "e" "s" B) (.grid (rowGrid M)) s ∧
    (∀ out,
      Optimization.TwoPassOutput R (maxExpStagedAlg "x" "m" "e" B) (sumAlg "e" "s" B)
        (rowGrid M) s observe out ↔
      GridOutput R (maxExpSumStagedAlg "x" "m" "e" "s" B) (.grid (rowGrid M)) s observe out) := by
  have hMax := localEffect_of_frame R (maxAlg "x" "m" B) (rowGrid M) s
    (maxFrame R "x" "m" M hB s)
    (fun i m => let ⟨f, hf, _, _⟩ := maxAlg_execR R "x" "m" hB ({ s with mem := m }.withGridIndex i); ⟨f, hf⟩)
  have hExp := localEffect_of_frame R (expAlg "x" "m" "e" B) (rowGrid M) s
    (expFrame R "x" "m" "e" M B s)
    (fun i m => let ⟨f, hf, _, _⟩ := expAlg_execR R "x" "m" "e" B ({ s with mem := m }.withGridIndex i); ⟨f, hf⟩)
  have hMaxExp : ∀ i, Optimization.LocalEffect
      (Optimization.visit R (maxExpStagedAlg "x" "m" "e" B) s i)
      ((maxFrame R "x" "m" M hB s).reads i ∪ (expFrame R "x" "m" "e" M B s).reads i)
      ((maxFrame R "x" "m" M hB s).writes i ∪ (expFrame R "x" "m" "e" M B s).writes i) := by
    intro i
    rw [funext (combine_max_exp R M hB s i)]
    exact localEffect_bind (hMax i) (hExp i)
  have hSum := localEffect_of_frame R (sumAlg "e" "s" B) (rowGrid M) s
    (sumFrame R "e" "s" M B s)
    (fun i m => let ⟨f, hf, _, _⟩ := sumAlg_execR R "e" "s" B ({ s with mem := m }.withGridIndex i); ⟨f, hf⟩)
  have hApart : Optimization.BlockIndependent
      (fun i => ((maxFrame R "x" "m" M hB s).reads i ∪ (expFrame R "x" "m" "e" M B s).reads i) ∪
                (sumFrame R "e" "s" M B s).reads i)
      (fun i => ((maxFrame R "x" "m" M hB s).writes i ∪ (expFrame R "x" "m" "e" M B s).writes i) ∪
                (sumFrame R "e" "s" M B s).writes i) := by
    intro i j hne
    refine Set.disjoint_left.mpr fun c hc1 hc2 => ?_
    refine rowOrScalar_disjoint B hne c ?_ ?_
    · rcases hc1 with (hm | he) | hs
      · exact Or.inl hm
      · exact Or.inr (Or.inl he)
      · exact Or.inr (Or.inr (Or.inl hs))
    · rcases hc2 with ((hx | (hx | hm)) | he) | ((hm | he) | hs)
      · exact Or.inl hx
      · exact Or.inl hx
      · exact Or.inr (Or.inl hm)
      · exact Or.inr (Or.inr (Or.inl he))
      · exact Or.inr (Or.inl hm)
      · exact Or.inr (Or.inr (Or.inl he))
      · exact Or.inr (Or.inr (Or.inr (Or.inl hs)))
  exact Optimization.fusion R (maxExpStagedAlg "x" "m" "e" B) (sumAlg "e" "s" B)
    (maxExpSumStagedAlg "x" "m" "e" "s" B) (rowGrid M) s _ _ _ _ observe
    hMaxExp hSum hApart (combine_maxExp_sum R M hB s)

/-- Step 3 via `#240` `Optimization.fusion`: fuse `maxExpSumStagedAlg` + `divAlg` into
`fourPassStagedAlg`. -/
theorem step3_fusion_maxExpSum_div (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) {O : Type} (observe : Memory → O) :
    Optimization.AllOrders R (maxExpSumStagedAlg "x" "m" "e" "s" B) (.grid (rowGrid M)) s ∧
    (∀ m, Optimization.AllOrders R (divAlg "e" "s" "y" B) (.grid (rowGrid M)) { s with mem := m }) ∧
    Optimization.AllOrders R (fourPassStagedAlg "x" "m" "e" "s" "y" B) (.grid (rowGrid M)) s ∧
    (∀ out,
      Optimization.TwoPassOutput R (maxExpSumStagedAlg "x" "m" "e" "s" B) (divAlg "e" "s" "y" B)
        (rowGrid M) s observe out ↔
      GridOutput R (fourPassStagedAlg "x" "m" "e" "s" "y" B) (.grid (rowGrid M)) s observe out) := by
  have hMax := localEffect_of_frame R (maxAlg "x" "m" B) (rowGrid M) s
    (maxFrame R "x" "m" M hB s)
    (fun i m => let ⟨f, hf, _, _⟩ := maxAlg_execR R "x" "m" hB ({ s with mem := m }.withGridIndex i); ⟨f, hf⟩)
  have hExp := localEffect_of_frame R (expAlg "x" "m" "e" B) (rowGrid M) s
    (expFrame R "x" "m" "e" M B s)
    (fun i m => let ⟨f, hf, _, _⟩ := expAlg_execR R "x" "m" "e" B ({ s with mem := m }.withGridIndex i); ⟨f, hf⟩)
  have hMaxExp : ∀ i, Optimization.LocalEffect
      (Optimization.visit R (maxExpStagedAlg "x" "m" "e" B) s i)
      ((maxFrame R "x" "m" M hB s).reads i ∪ (expFrame R "x" "m" "e" M B s).reads i)
      ((maxFrame R "x" "m" M hB s).writes i ∪ (expFrame R "x" "m" "e" M B s).writes i) := by
    intro i
    rw [funext (combine_max_exp R M hB s i)]
    exact localEffect_bind (hMax i) (hExp i)
  have hSum := localEffect_of_frame R (sumAlg "e" "s" B) (rowGrid M) s
    (sumFrame R "e" "s" M B s)
    (fun i m => let ⟨f, hf, _, _⟩ := sumAlg_execR R "e" "s" B ({ s with mem := m }.withGridIndex i); ⟨f, hf⟩)
  have hMaxExpSum : ∀ i, Optimization.LocalEffect
      (Optimization.visit R (maxExpSumStagedAlg "x" "m" "e" "s" B) s i)
      (((maxFrame R "x" "m" M hB s).reads i ∪ (expFrame R "x" "m" "e" M B s).reads i) ∪
        (sumFrame R "e" "s" M B s).reads i)
      (((maxFrame R "x" "m" M hB s).writes i ∪ (expFrame R "x" "m" "e" M B s).writes i) ∪
        (sumFrame R "e" "s" M B s).writes i) := by
    intro i
    rw [funext (combine_maxExp_sum R M hB s i)]
    exact localEffect_bind (hMaxExp i) (hSum i)
  have hDiv := localEffect_of_frame R (divAlg "e" "s" "y" B) (rowGrid M) s
    (divFrame R "e" "s" "y" M B s)
    (fun i m => let ⟨f, hf, _, _⟩ := divAlg_execR R "e" "s" "y" B ({ s with mem := m }.withGridIndex i); ⟨f, hf⟩)
  have hApart : Optimization.BlockIndependent
      (fun i => (((maxFrame R "x" "m" M hB s).reads i ∪ (expFrame R "x" "m" "e" M B s).reads i) ∪
                 (sumFrame R "e" "s" M B s).reads i) ∪
                (divFrame R "e" "s" "y" M B s).reads i)
      (fun i => (((maxFrame R "x" "m" M hB s).writes i ∪ (expFrame R "x" "m" "e" M B s).writes i) ∪
                 (sumFrame R "e" "s" M B s).writes i) ∪
                (divFrame R "e" "s" "y" M B s).writes i) := by
    intro i j hne
    refine Set.disjoint_left.mpr fun c hc1 hc2 => ?_
    refine rowOrScalar_disjoint B hne c ?_ ?_
    · rcases hc1 with ((hm | he) | hs) | hy
      · exact Or.inl hm
      · exact Or.inr (Or.inl he)
      · exact Or.inr (Or.inr (Or.inl hs))
      · exact Or.inr (Or.inr (Or.inr hy))
    · rcases hc2 with (((hx | (hx | hm)) | he) | (he | hs)) | (((hm | he) | hs) | hy)
      · exact Or.inl hx
      · exact Or.inl hx
      · exact Or.inr (Or.inl hm)
      · exact Or.inr (Or.inr (Or.inl he))
      · exact Or.inr (Or.inr (Or.inl he))
      · exact Or.inr (Or.inr (Or.inr (Or.inl hs)))
      · exact Or.inr (Or.inl hm)
      · exact Or.inr (Or.inr (Or.inl he))
      · exact Or.inr (Or.inr (Or.inr (Or.inl hs)))
      · exact Or.inr (Or.inr (Or.inr (Or.inr hy)))
  exact Optimization.fusion R (maxExpSumStagedAlg "x" "m" "e" "s" B) (divAlg "e" "s" "y" B)
    (fourPassStagedAlg "x" "m" "e" "s" "y" B) (rowGrid M) s _ _ _ _ observe
    hMaxExpSum hDiv hApart (combine_maxExpSum_div R M hB s)

/-! ## Client Headline Theorems -/

/-- **Client Theorem 1:** Derives the whole-grid 4-pass ≡ fused softmax equivalence
directly through three iterative applications of `#240`'s `VeriTile.Equiv.Optimization.fusion`
followed by whole-grid scratch elimination (`fourPassStaged_gridEquiv_fused`) for an
arbitrary `RoundingModel R`. -/
theorem client_four_pass_equiv_fused_via_opt_fusion (R : RoundingModel) (M : Nat)
    {B : Nat} (hB : 0 < B) (s : BlockState) :
    Optimization.AllOrders R (maxAlg "x" "m" B) (.grid (rowGrid M)) s ∧
    (∀ m, Optimization.AllOrders R (expAlg "x" "m" "e" B) (.grid (rowGrid M)) { s with mem := m }) ∧
    (∀ m, Optimization.AllOrders R (sumAlg "e" "s" B) (.grid (rowGrid M)) { s with mem := m }) ∧
    (∀ m, Optimization.AllOrders R (divAlg "e" "s" "y" B) (.grid (rowGrid M)) { s with mem := m }) ∧
    Optimization.AllOrders R (fourPassStagedAlg "x" "m" "e" "s" "y" B) (.grid (rowGrid M)) s ∧
    GridEquiv R (fourPassStagedAlg "x" "m" "e" "s" "y" B) (fusedAlg "x" "y" B)
      (.grid (rowGrid M)) (.grid (rowGrid M)) s (observeRows "y" M B) ∧
    (∀ out,
      FourPassOutput R (maxAlg "x" "m" B) (expAlg "x" "m" "e" B)
        (sumAlg "e" "s" B) (divAlg "e" "s" "y" B) (rowGrid M) s (observeRows "y" M B) out ↔
      GridOutput R (fusedAlg "x" "y" B) (.grid (rowGrid M)) s (observeRows "y" M B) out) := by
  have h1 := step1_fusion_max_exp R M hB s (fun m : Memory => m)
  have h2 := step2_fusion_maxExp_sum R M hB s (fun m : Memory => m)
  have h3 := step3_fusion_maxExpSum_div R M hB s (observeRows "y" M B)
  have hElim := fourPassStaged_gridEquiv_fused R M hB s
  refine ⟨h1.1, h1.2.1, h2.2.1, h3.2.1, h3.2.2.1, hElim, ?_⟩
  intro out
  constructor
  · rintro ⟨o1, o2, o3, o4, s1, s2, s3, s4, r1, r2, r3, r4, hobs⟩
    have hTwo1 : Optimization.TwoPassOutput R (maxAlg "x" "m" B) (expAlg "x" "m" "e" B)
        (rowGrid M) s (fun m => m) s2.mem :=
      ⟨o1, o2, s1, s2, r1, r2, rfl⟩
    obtain ⟨o12, s12, r12, hm12⟩ := (h1.2.2.2 s2.mem).mp hTwo1
    have hTwo2 : Optimization.TwoPassOutput R (maxExpStagedAlg "x" "m" "e" B) (sumAlg "e" "s" B)
        (rowGrid M) s (fun m => m) s3.mem :=
      ⟨o12, o3, s12, s3, r12, by simpa [hm12] using r3, rfl⟩
    obtain ⟨o123, s123, r123, hm123⟩ := (h2.2.2.2 s3.mem).mp hTwo2
    have hTwo3 : Optimization.TwoPassOutput R (maxExpSumStagedAlg "x" "m" "e" "s" B)
        (divAlg "e" "s" "y" B) (rowGrid M) s (observeRows "y" M B) out :=
      ⟨o123, o4, s123, s4, r123, by simpa [hm123] using r4, hobs⟩
    exact (hElim out).mp ((h3.2.2.2 out).mp hTwo3)
  · intro hFused
    have hStaged : GridOutput R (fourPassStagedAlg "x" "m" "e" "s" "y" B)
        (.grid (rowGrid M)) s (observeRows "y" M B) out :=
      (hElim out).mpr hFused
    obtain ⟨o123, o4, s123, s4, r123, r4, hobs⟩ := (h3.2.2.2 out).mpr hStaged
    have hG123 : GridOutput R (maxExpSumStagedAlg "x" "m" "e" "s" B)
        (.grid (rowGrid M)) s (fun m => m) s123.mem :=
      ⟨o123, s123, r123, rfl⟩
    obtain ⟨o12, o3, s12, s3, r12, r3, hm3⟩ := (h2.2.2.2 s123.mem).mpr hG123
    have hG12 : GridOutput R (maxExpStagedAlg "x" "m" "e" B)
        (.grid (rowGrid M)) s (fun m => m) s12.mem :=
      ⟨o12, s12, r12, rfl⟩
    obtain ⟨o1, o2, s1, s2, r1, r2, hm2⟩ := (h1.2.2.2 s12.mem).mpr hG12
    exact ⟨o1, o2, o3, o4, s1, s2, s3, s4, r1, r2,
      by simpa [hm2] using r3, by simpa [hm3] using r4, hobs⟩

/-- **Client Theorem 2:** Reuses `SoftmaxStable` and `OnlineSoftmax` at `R = .triv`,
equating the fused kernel and four-pass pipeline to all three existing reference kernels
over all legal block orders of `rowGrid M`. -/
theorem client_reuses_softmaxStable_and_onlineSoftmax (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) :
    GridEquiv .triv (fusedAlg "x" "y" B) (reusedBatchStableAlg "x" "y" B)
      (.grid (rowGrid M)) (.grid (rowGrid M)) s (observeRows "y" M B) ∧
    GridEquiv .triv (fusedAlg "x" "y" B) (reusedOnlineSoftmaxAlg "x" "y" B)
      (.grid (rowGrid M)) (.grid (rowGrid M)) s (observeRows "y" M B) ∧
    GridEquiv .triv (fusedAlg "x" "y" B) (reusedSoftmaxStableErasedAlg "x" "y" B)
      (.grid (rowGrid M)) (.grid (rowGrid M)) s (observeRows "y" M B) ∧
    (∀ out,
      FourPassOutput .triv (maxAlg "x" "m" B) (expAlg "x" "m" "e" B)
        (sumAlg "e" "s" B) (divAlg "e" "s" "y" B) (rowGrid M) s (observeRows "y" M B) out ↔
      GridOutput .triv (reusedOnlineSoftmaxAlg "x" "y" B)
        (.grid (rowGrid M)) s (observeRows "y" M B) out) :=
  fused_equiv_softmaxStable_and_onlineSoftmax M hB s

/-- **Client Theorem 3:** Non-vacuous concrete 2-row (`M = 2, B = 2`) readback producing
exact entries `(1/2, 1/2)` and `(1/4, 3/4)` under both `RoundingModel.triv` and
`fp16OverflowModel`. -/
theorem client_concrete_two_row_readback :
    FourPassOutput .triv (maxAlg "x" "m" 2) (expAlg "x" "m" "e" 2)
      (sumAlg "e" "s" 2) (divAlg "e" "s" "y" 2) (rowGrid 2) twoRowState
      (observeRows "y" 2 2) twoRowExpected ∧
    GridOutput .triv (fusedAlg "x" "y" 2) (.grid (rowGrid 2)) twoRowState
      (observeRows "y" 2 2) twoRowExpected ∧
    GridOutput .triv (reusedBatchStableAlg "x" "y" 2) (.grid (rowGrid 2)) twoRowState
      (observeRows "y" 2 2) twoRowExpected ∧
    GridOutput .triv (reusedOnlineSoftmaxAlg "x" "y" 2) (.grid (rowGrid 2)) twoRowState
      (observeRows "y" 2 2) twoRowExpected ∧
    FourPassOutput fp16OverflowModel (maxAlg "x" "m" 2) (expAlg "x" "m" "e" 2)
      (sumAlg "e" "s" 2) (divAlg "e" "s" "y" 2) (rowGrid 2) twoRowState
      (observeRows "y" 2 2) twoRowExpected ∧
    GridOutput fp16OverflowModel (fusedAlg "x" "y" 2) (.grid (rowGrid 2)) twoRowState
      (observeRows "y" 2 2) twoRowExpected ∧
    twoRowExpected ⟨0, by decide⟩ ⟨0, by decide⟩ = MemCell.real (1 / 2) ∧
    twoRowExpected ⟨0, by decide⟩ ⟨1, by decide⟩ = MemCell.real (1 / 2) ∧
    twoRowExpected ⟨1, by decide⟩ ⟨0, by decide⟩ = MemCell.real (1 / 4) ∧
    twoRowExpected ⟨1, by decide⟩ ⟨1, by decide⟩ = MemCell.real (3 / 4) :=
  concrete_two_row_softmax_readback

/-- **Client Theorem 4 (negative control):** Under the monotone, odd, grid-nested FP16
overflow rounding model `fp16OverflowModel`, omitting max subtraction (`fusedNoMaxKernel`)
fails equivalence against both `fusedKernel` and the 4-pass pipeline on concrete row
`[17, 16]`, whereas at `RoundingModel.triv` they remain equivalent. -/
theorem client_no_max_negative_control :
    MonoRounding fp16OverflowModel ∧
    OddRounding fp16OverflowModel ∧
    GridNested fp16OverflowModel ∧
    ¬ GridEquiv fp16OverflowModel (fusedAlg "x" "y" 2) (fusedNoMaxAlg "x" "y" 2)
      (.grid (rowGrid 2)) (.grid (rowGrid 2)) overflowState (observeRows "y" 2 2) ∧
    ¬ (∀ out,
      FourPassOutput fp16OverflowModel (maxAlg "x" "m" 2) (expAlg "x" "m" "e" 2)
        (sumAlg "e" "s" 2) (divAlg "e" "s" "y" 2) (rowGrid 2) overflowState
        (observeRows "y" 2 2) out ↔
      GridOutput fp16OverflowModel (fusedNoMaxAlg "x" "y" 2) (.grid (rowGrid 2)) overflowState
        (observeRows "y" 2 2) out) ∧
    GridEquiv .triv (fusedAlg "x" "y" 2) (fusedNoMaxAlg "x" "y" 2)
      (.grid (rowGrid 2)) (.grid (rowGrid 2)) overflowState (observeRows "y" 2 2) :=
  ⟨inferInstance, inferInstance, inferInstance,
    fused_no_max_not_equiv_under_overflow.2.1,
    fused_no_max_not_equiv_under_overflow.2.2,
    fused_no_max_equiv_at_triv 2 (by decide) overflowState⟩

/-! ## Axiom and trust-assumption audits on every client theorem -/

#axiomsClean step1_fusion_max_exp
#axiomsClean step2_fusion_maxExp_sum
#axiomsClean step3_fusion_maxExpSum_div
#axiomsClean client_four_pass_equiv_fused_via_opt_fusion
#axiomsClean client_reuses_softmaxStable_and_onlineSoftmax
#axiomsClean client_concrete_two_row_readback
#axiomsClean client_no_max_negative_control

#print_trust_assumptions step1_fusion_max_exp
#print_trust_assumptions step2_fusion_maxExp_sum
#print_trust_assumptions step3_fusion_maxExpSum_div
#print_trust_assumptions client_four_pass_equiv_fused_via_opt_fusion
#print_trust_assumptions client_reuses_softmaxStable_and_onlineSoftmax
#print_trust_assumptions client_concrete_two_row_readback
#print_trust_assumptions client_no_max_negative_control

end
end VeriTile.Tests.Equiv.SoftmaxFusion
