import bench.nanogpt.grad_clip.tilelang.Correct

/-! Closed zero-binder witnesses for nanoGPT L2 gradient clipping in TileLang (#219).

Every witness theorem in this file has zero external hypotheses and zero `#guard`-only
region-name premises: every region-name inequality is proved in-kernel via
`simpleName_toString_cases` / `simpleName_toString_ne` using standard axioms only
(`#axiomsClean` and `#print_trust_assumptions: none`).

Exercises:
1. `witness_clip_protocol_active_clip`: 2-tensor (`[3, 0, 0]` and `[4, 0]`, `block = 2`,
   non-divisible tail, multi-pass tree reduction `3 → 2 → 1`), reversed CTA schedules,
   `maxNorm = 1 < 5 + epsilon` (active clamping), verifying returned norm `5`, clamped
   gradients `3 / (5 + epsilon)` and `4 / (5 + epsilon)` strictly less than originals,
   `Norm[0] = 5`, `Coeff[0] = 1 / (5 + epsilon)`, preserved padding cell `Grad0[3] = 77`,
   and preserved exterior sentinel `Sentinel[0] = 99`.
2. `witness_clip_protocol_no_clip`: same 2-tensor reversed-schedule geometry with
   `maxNorm = 10 ≥ 5 + epsilon`, verifying all gradient entries stay unchanged, returned
   norm `5`, `Coeff[0] = 1`, and preserved sentinel `Sentinel[0] = 99`.
3. `witness_unclamped_coefficient_disagrees`: direct `unclampedCoefficientKernel.evalFloatThread`
   on `sumSquares = 25, maxNorm = 10` writes `10 / (5 + epsilon) > 1`, strictly disagreeing
   with `Spec.coefficient 10 5 = 1` and inflating `Grad0[0]`.
4. `witness_unsquared_pass1_disagrees`: running `reduce_tile` with `sq = false` on `[3, 4]`
   yields `7 ≠ 25 = tensorSumSquares [3, 4]`.
5. `witness_dropped_tensor_disagrees`: dropping Tensor 1 (`[4, 0]`) yields norm `3 < 5` and
   strictly over-scales `Grad0[0]` at `maxNorm = 1`.
6. `witness_frontend_admission_and_tileOps`: closed frontend admission, `fastMath = some false`,
   `bind`, `expand`, A3.6 `tileOps`, and A3.5 `loops` witness across all three kernels. -/
namespace VeriTile.Bench.NanoGPT.GradClip.TileLang.Tests
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton
open VeriTile.Bench.NanoGPT.GradClip
open VeriTile.Bench.NanoGPT.GradClip.TileLang

/-! ### In-kernel region disjointness for concrete 2-tensor witness layout -/

/-- Scratch region name for auxiliary passes `k ≥ 3`: starts with `'_'` and encodes `k`
by string length, making it provably injective and disjoint from all simple kernel names. -/
private def extraScratchName (k : Nat) : String :=
  String.ofList ('_' :: List.replicate k 'x')

private theorem extraScratchName_injective : Function.Injective extraScratchName := by
  intro k₁ k₂ h
  have hlist : ('_' :: List.replicate k₁ 'x') = ('_' :: List.replicate k₂ 'x') := by
    have := congrArg String.toList h
    simpa [extraScratchName] using this
  have hlen := congrArg List.length hlist
  simp at hlen
  exact hlen

private theorem simpleName_ne_extraScratch {s : String}
    (h1 : s.toList.head? ≠ some '_')
    (h2 : (Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString).toList.head? ≠ some '_')
    (k : Nat) :
    (Lean.Name.str .anonymous s).toString ≠ extraScratchName k := by
  intro h
  have hhead : (extraScratchName k).toList.head? = some '_' := by
    simp [extraScratchName]
  rcases simpleName_toString_cases s with hs | hs
  · rw [hs] at h
    exact h1 (h ▸ hhead)
  · rw [hs] at h
    exact h2 (h ▸ hhead)

/-- Concrete region assignment for the 2-tensor, 2-tree-pass witness (`3 → 2 → 1`):
`scratch 2` is `Total` so Pass 2 lands directly where `coefficientKernel` reads `Total[0]`. -/
def wRegions : ClipBuf 2 → RegionName
  | .grad ⟨0, _⟩ => ⟨(`Grad0).toString⟩
  | .grad ⟨1, _⟩ => ⟨(`Grad1).toString⟩
  | .scratch 0 => ⟨(`Scratch0).toString⟩
  | .scratch 1 => ⟨(`Scratch1).toString⟩
  | .scratch 2 => ⟨(`Total).toString⟩
  | .scratch (k + 3) => ⟨extraScratchName k⟩
  | .maxNorm => ⟨(`MaxNorm).toString⟩
  | .norm => ⟨(`Norm).toString⟩
  | .coeff => ⟨(`Coeff).toString⟩

def wSentinelReg : RegionName := ⟨(`Sentinel).toString⟩

private theorem reg_ne_of_simple {s₁ s₂ : String}
    (h1 : s₁ ≠ s₂)
    (h2 : s₁ ≠ Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString)
    (h3 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠ s₂)
    (h4 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠
      Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString) :
    (⟨(Lean.Name.str .anonymous s₁).toString⟩ : RegionName) ≠
      ⟨(Lean.Name.str .anonymous s₂).toString⟩ :=
  fun h => simpleName_toString_ne h1 h2 h3 h4 (congrArg (fun r : RegionName => r.name) h)

private theorem reg_ne_extra {s : String}
    (h1 : s.toList.head? ≠ some '_')
    (h2 : (Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString).toList.head? ≠ some '_')
    (k : Nat) :
    (⟨(Lean.Name.str .anonymous s).toString⟩ : RegionName) ≠ ⟨extraScratchName k⟩ :=
  fun h => simpleName_ne_extraScratch h1 h2 k (congrArg (fun r : RegionName => r.name) h)

private theorem wRegions_injective : Function.Injective wRegions := by
  intro a b h
  have hname : (wRegions a).name = (wRegions b).name := congrArg (fun r : RegionName => r.name) h
  cases a with
  | grad i =>
    fin_cases i
    · cases b with
      | grad j =>
        fin_cases j
        · rfl
        · exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | scratch k =>
        match k with
        | 0 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
        | 1 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
        | 2 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
        | k + 3 => exact absurd hname (simpleName_ne_extraScratch (by decide) (by decide) k)
      | maxNorm => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | norm => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | coeff => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
    · cases b with
      | grad j =>
        fin_cases j
        · exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
        · rfl
      | scratch k =>
        match k with
        | 0 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
        | 1 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
        | 2 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
        | k + 3 => exact absurd hname (simpleName_ne_extraScratch (by decide) (by decide) k)
      | maxNorm => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | norm => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | coeff => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
  | scratch k₁ =>
    match k₁ with
    | 0 =>
      cases b with
      | grad j =>
        fin_cases j <;>
          exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | scratch k₂ =>
        match k₂ with
        | 0 => rfl
        | 1 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
        | 2 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
        | k₂ + 3 => exact absurd hname (simpleName_ne_extraScratch (by decide) (by decide) k₂)
      | maxNorm => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | norm => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | coeff => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
    | 1 =>
      cases b with
      | grad j =>
        fin_cases j <;>
          exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | scratch k₂ =>
        match k₂ with
        | 0 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
        | 1 => rfl
        | 2 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
        | k₂ + 3 => exact absurd hname (simpleName_ne_extraScratch (by decide) (by decide) k₂)
      | maxNorm => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | norm => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | coeff => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
    | 2 =>
      cases b with
      | grad j =>
        fin_cases j <;>
          exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | scratch k₂ =>
        match k₂ with
        | 0 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
        | 1 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
        | 2 => rfl
        | k₂ + 3 => exact absurd hname (simpleName_ne_extraScratch (by decide) (by decide) k₂)
      | maxNorm => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | norm => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | coeff => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
    | k₁ + 3 =>
      cases b with
      | grad j =>
        fin_cases j <;>
          exact absurd hname.symm (simpleName_ne_extraScratch (by decide) (by decide) k₁)
      | scratch k₂ =>
        match k₂ with
        | 0 => exact absurd hname.symm (simpleName_ne_extraScratch (by decide) (by decide) k₁)
        | 1 => exact absurd hname.symm (simpleName_ne_extraScratch (by decide) (by decide) k₁)
        | 2 => exact absurd hname.symm (simpleName_ne_extraScratch (by decide) (by decide) k₁)
        | k₂ + 3 =>
          have hk := extraScratchName_injective hname
          rw [hk]
      | maxNorm => exact absurd hname.symm (simpleName_ne_extraScratch (by decide) (by decide) k₁)
      | norm => exact absurd hname.symm (simpleName_ne_extraScratch (by decide) (by decide) k₁)
      | coeff => exact absurd hname.symm (simpleName_ne_extraScratch (by decide) (by decide) k₁)
  | maxNorm =>
    cases b with
    | grad j =>
      fin_cases j <;>
        exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
    | scratch k₂ =>
      match k₂ with
      | 0 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | 1 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | 2 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | k₂ + 3 => exact absurd hname (simpleName_ne_extraScratch (by decide) (by decide) k₂)
    | maxNorm => rfl
    | norm => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
    | coeff => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
  | norm =>
    cases b with
    | grad j =>
      fin_cases j <;>
        exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
    | scratch k₂ =>
      match k₂ with
      | 0 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | 1 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | 2 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | k₂ + 3 => exact absurd hname (simpleName_ne_extraScratch (by decide) (by decide) k₂)
    | maxNorm => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
    | norm => rfl
    | coeff => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
  | coeff =>
    cases b with
    | grad j =>
      fin_cases j <;>
        exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
    | scratch k₂ =>
      match k₂ with
      | 0 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | 1 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | 2 => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
      | k₂ + 3 => exact absurd hname (simpleName_ne_extraScratch (by decide) (by decide) k₂)
    | maxNorm => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
    | norm => exact absurd hname (simpleName_toString_ne (by decide) (by decide) (by decide) (by decide))
    | coeff => rfl

private theorem wSentinel_ne_wRegions (b : ClipBuf 2) : wSentinelReg ≠ wRegions b := by
  cases b with
  | grad j =>
    fin_cases j <;> exact reg_ne_of_simple (by decide) (by decide) (by decide) (by decide)
  | scratch k =>
    match k with
    | 0 => exact reg_ne_of_simple (by decide) (by decide) (by decide) (by decide)
    | 1 => exact reg_ne_of_simple (by decide) (by decide) (by decide) (by decide)
    | 2 => exact reg_ne_of_simple (by decide) (by decide) (by decide) (by decide)
    | k + 3 => exact reg_ne_extra (by decide) (by decide) k
  | maxNorm => exact reg_ne_of_simple (by decide) (by decide) (by decide) (by decide)
  | norm => exact reg_ne_of_simple (by decide) (by decide) (by decide) (by decide)
  | coeff => exact reg_ne_of_simple (by decide) (by decide) (by decide) (by decide)

/-! ### Concrete 2-tensor, multi-tile, reversed-schedule witness geometry -/

def wLengths : Fin 2 → Nat
  | ⟨0, _⟩ => 3
  | ⟨1, _⟩ => 2

noncomputable def wGrads : Gradients wLengths
  | ⟨0, _⟩, ⟨0, _⟩ => 3
  | ⟨0, _⟩, ⟨1, _⟩ => 0
  | ⟨0, _⟩, ⟨2, _⟩ => 0
  | ⟨1, _⟩, ⟨0, _⟩ => 4
  | ⟨1, _⟩, ⟨1, _⟩ => 0

def wReduceScheds : Fin 2 → List Nat
  | ⟨0, _⟩ => [1, 0]
  | ⟨1, _⟩ => [0]

def wTreeScheds : Nat → List Nat
  | 0 => [1, 0]
  | 1 => [0]
  | _ => []

def wScaleScheds : Fin 2 → List Nat
  | ⟨0, _⟩ => [1, 0]
  | ⟨1, _⟩ => [0]

noncomputable def wInitState (maxNorm : ℝ) : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a = gAddr (wRegions (.grad 0)) 0 then floatCell .fp32 (some 3)
      else if a = gAddr (wRegions (.grad 0)) 1 then floatCell .fp32 (some 0)
      else if a = gAddr (wRegions (.grad 0)) 2 then floatCell .fp32 (some 0)
      else if a = gAddr (wRegions (.grad 0)) 3 then floatCell .fp32 (some 77)
      else if a = gAddr (wRegions (.grad 1)) 0 then floatCell .fp32 (some 4)
      else if a = gAddr (wRegions (.grad 1)) 1 then floatCell .fp32 (some 0)
      else if a = nameAddr `MaxNorm 0 then floatCell .fp32 (some maxNorm)
      else if a = gAddr wSentinelReg 0 then floatCell .fp32 (some 99)
      else floatCell .fp32 (some 0) }

private theorem wGrads_sumSquares : sumSquares wGrads = 25 := by
  unfold sumSquares tensorSumSquares
  rw [Fin.sum_univ_two]
  change (∑ i : Fin 3, wGrads ⟨0, by decide⟩ i ^ 2) +
    (∑ i : Fin 2, wGrads ⟨1, by decide⟩ i ^ 2) = 25
  rw [Fin.sum_univ_three, Fin.sum_univ_two]
  simp only [wGrads]
  norm_num

private theorem wGrads_globalNorm : globalNorm wGrads = 5 := by
  unfold globalNorm
  rw [wGrads_sumSquares]
  rw [show (25 : ℝ) = 5 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]

private theorem wFirstTileCount :
    firstTileCount wLengths 2 (List.finRange 2) = 3 := by
  decide

private theorem wTreeFinalPass :
    treeFinalPass 2 (by decide) 0 (firstTileCount wLengths 2 (List.finRange 2)) = 2 := by
  rw [wFirstTileCount]
  unfold treeFinalPass
  simp only [show 1 < 3 by decide, ↓reduceDIte, show tileCount 3 2 = 2 by decide]
  unfold treeFinalPass
  simp only [show 1 < 2 by decide, ↓reduceDIte, show tileCount 2 2 = 1 by decide]
  unfold treeFinalPass
  simp only [show ¬ (1 < 1) by decide, ↓reduceDIte]

private theorem wTreeSchedOk :
    TreeSchedOk 2 (by decide) wTreeScheds 0 (firstTileCount wLengths 2 (List.finRange 2)) := by
  rw [wFirstTileCount]
  unfold TreeSchedOk
  simp only [show 1 < 3 by decide, ↓reduceDIte, show tileCount 3 2 = 2 by decide]
  refine ⟨by decide, fun i => by simp [wTreeScheds]; omega, ?_⟩
  unfold TreeSchedOk
  simp only [show 1 < 2 by decide, ↓reduceDIte, show tileCount 2 2 = 1 by decide]
  refine ⟨by decide, fun i => by simp [wTreeScheds], ?_⟩
  unfold TreeSchedOk
  simp only [show ¬ (1 < 1) by decide, ↓reduceDIte]

private theorem wAddr_ne_of_reg {r₁ r₂ : RegionName} (h : r₁ ≠ r₂) (o₁ o₂ : Nat) :
    gAddr r₁ o₁ ≠ gAddr r₂ o₂ :=
  fun heq => h (congrArg Addr.region heq)

private theorem wAddr_ne_of_off {r : RegionName} {o₁ o₂ : Nat} (h : o₁ ≠ o₂) :
    gAddr r o₁ ≠ gAddr r o₂ :=
  fun heq => h (congrArg Addr.offset heq)

private theorem wInitState_grads (maxNorm : ℝ) :
    ∀ t (i : Fin (wLengths t)),
      (wInitState maxNorm).cell (gAddr (wRegions (.grad t)) i.val) =
        floatCell .fp32 (some (wGrads t i)) := by
  have hg10 : wRegions (.grad 1) ≠ wRegions (.grad 0) :=
    fun h => by cases wRegions_injective h
  intro t i
  fin_cases t
  · fin_cases i
    · simp [wInitState, wGrads]
    · simp [wInitState, wGrads, wAddr_ne_of_off (by decide : 1 ≠ 0)]
    · simp [wInitState, wGrads, wAddr_ne_of_off (by decide : 2 ≠ 0),
        wAddr_ne_of_off (by decide : 2 ≠ 1)]
  · fin_cases i
    · simp [wInitState, wGrads, wAddr_ne_of_reg hg10]
    · simp [wInitState, wGrads, wAddr_ne_of_reg hg10, wAddr_ne_of_off (by decide : 1 ≠ 0)]

private theorem wInitState_maxNorm (maxNorm : ℝ) :
    (wInitState maxNorm).cell (nameAddr `MaxNorm 0) = floatCell .fp32 (some maxNorm) := by
  have hm0 : wRegions .maxNorm ≠ wRegions (.grad 0) :=
    fun h => by cases wRegions_injective h
  have hm1 : wRegions .maxNorm ≠ wRegions (.grad 1) :=
    fun h => by cases wRegions_injective h
  have h0 : ∀ o, nameAddr `MaxNorm 0 ≠ gAddr (wRegions (.grad 0)) o :=
    fun o => wAddr_ne_of_reg hm0 0 o
  have h1 : ∀ o, nameAddr `MaxNorm 0 ≠ gAddr (wRegions (.grad 1)) o :=
    fun o => wAddr_ne_of_reg hm1 0 o
  simp [wInitState, h0, h1]

private theorem wInitState_pad (maxNorm : ℝ) :
    (wInitState maxNorm).cell (gAddr (wRegions (.grad 0)) 3) =
      floatCell .fp32 (some 77) := by
  simp [wInitState, wAddr_ne_of_off (by decide : 3 ≠ 0),
    wAddr_ne_of_off (by decide : 3 ≠ 1), wAddr_ne_of_off (by decide : 3 ≠ 2)]

private theorem wInitState_sentinel (maxNorm : ℝ) :
    (wInitState maxNorm).cell (gAddr wSentinelReg 0) = floatCell .fp32 (some 99) := by
  have hs0 := wSentinel_ne_wRegions (.grad 0)
  have hs1 := wSentinel_ne_wRegions (.grad 1)
  have hsm := wSentinel_ne_wRegions .maxNorm
  simp [wInitState, wAddr_ne_of_reg hs0, wAddr_ne_of_reg hs1,
    show gAddr wSentinelReg 0 ≠ nameAddr `MaxNorm 0 from wAddr_ne_of_reg hsm 0 0]

/-! ### Witness 1: Active multi-tensor, multi-tile, reversed-schedule clipping -/

/-- Closed zero-binder active-clipping witness: 2 tensors (`[3, 0, 0]` and `[4, 0]`,
`block = 2`, non-divisible tail, 2-pass tree reduction `3 → 2 → 1`), reversed CTA
schedules, `maxNorm = 1 < 5 + epsilon`. Verifies returned norm `5`, strictly shrunk
clamped gradients, `Norm[0] = 5`, `Coeff[0] = 1 / (5 + epsilon)`, preserved padding cell
`Grad0[3] = 77`, and preserved exterior sentinel `Sentinel[0] = 99`. -/
theorem witness_clip_protocol_active_clip :
    ∃ σ', runClipProtocol wRegions wLengths 2 (by decide)
        wReduceScheds wTreeScheds wScaleScheds (wInitState 1) = some (5, σ') ∧
      σ'.cell (gAddr (wRegions (.grad ⟨0, by decide⟩)) 0) =
        floatCell .fp32 (some (3 / (5 + epsilon))) ∧
      σ'.cell (gAddr (wRegions (.grad ⟨0, by decide⟩)) 1) = floatCell .fp32 (some 0) ∧
      σ'.cell (gAddr (wRegions (.grad ⟨0, by decide⟩)) 2) = floatCell .fp32 (some 0) ∧
      σ'.cell (gAddr (wRegions (.grad ⟨1, by decide⟩)) 0) =
        floatCell .fp32 (some (4 / (5 + epsilon))) ∧
      σ'.cell (gAddr (wRegions (.grad ⟨1, by decide⟩)) 1) = floatCell .fp32 (some 0) ∧
      3 / (5 + epsilon) < 3 ∧
      4 / (5 + epsilon) < 4 ∧
      σ'.cell (nameAddr `Norm 0) = floatCell .fp32 (some 5) ∧
      σ'.cell (nameAddr `Coeff 0) = floatCell .fp32 (some (1 / (5 + epsilon))) ∧
      σ'.cell (gAddr (wRegions (.grad ⟨0, by decide⟩)) 3) = floatCell .fp32 (some 77) ∧
      σ'.cell (gAddr wSentinelReg 0) = floatCell .fp32 (some 99) := by
  have hndR : ∀ t, (wReduceScheds t).Nodup := fun t => by fin_cases t <;> decide
  have hcovR : ∀ t p, p ∈ wReduceScheds t ↔ p < tileCount (wLengths t) 2 := fun t p => by
    fin_cases t
    · simp [wReduceScheds, wLengths, tileCount]; omega
    · simp [wReduceScheds, wLengths, tileCount]
  have hndS : ∀ t, (wScaleScheds t).Nodup := fun t => by fin_cases t <;> decide
  have hcovS : ∀ t p, p ∈ wScaleScheds t ↔ p < tileCount (wLengths t) 2 := fun t p => by
    fin_cases t
    · simp [wScaleScheds, wLengths, tileCount]; omega
    · simp [wScaleScheds, wLengths, tileCount]
  have hTotal : wRegions (.scratch (treeFinalPass 2 (by decide) 0
      (firstTileCount wLengths 2 (List.finRange 2)))) = ⟨(`Total).toString⟩ := by
    rw [wTreeFinalPass]; rfl
  obtain ⟨σ', hrun, hclip, hnc, hframe⟩ := clip_protocol_correct wGrads wRegions wRegions_injective
    2 (by decide) 1 wReduceScheds wTreeScheds wScaleScheds hndR hcovR wTreeSchedOk hndS hcovS
    hTotal rfl rfl rfl (wInitState 1) (by decide) (wInitState_grads 1) (wInitState_maxNorm 1)
  rw [wGrads_globalNorm] at hrun hnc
  have hcoeff1 : coefficient 1 5 = 1 / (5 + epsilon) := by
    unfold coefficient epsilon
    norm_num
  have hlt3 : 3 / (5 + epsilon) < 3 := by
    unfold epsilon; norm_num
  have hlt4 : 4 / (5 + epsilon) < 4 := by
    unfold epsilon; norm_num
  obtain ⟨hNorm, hCoeff⟩ := hnc (by rw [wFirstTileCount]; decide)
  rw [hcoeff1] at hCoeff
  have hg00 := hclip ⟨0, by decide⟩ ⟨0, by decide⟩
  have hg01 := hclip ⟨0, by decide⟩ ⟨1, by decide⟩
  have hg02 := hclip ⟨0, by decide⟩ ⟨2, by decide⟩
  have hg10 := hclip ⟨1, by decide⟩ ⟨0, by decide⟩
  have hg11 := hclip ⟨1, by decide⟩ ⟨1, by decide⟩
  simp only [clipped, wGrads_globalNorm, hcoeff1, wGrads] at hg00 hg01 hg02 hg10 hg11
  have hpad : σ'.cell (gAddr (wRegions (.grad ⟨0, by decide⟩)) 3) = floatCell .fp32 (some 77) := by
    rw [hframe _ _ (fun k h => by cases wRegions_injective h)
        (fun h => by cases wRegions_injective h) (fun h => by cases wRegions_injective h)
        (fun t => by
          fin_cases t
          · exact Or.inr (by decide)
          · exact Or.inl (fun h => by cases wRegions_injective h))]
    exact wInitState_pad 1
  have hsent : σ'.cell (gAddr wSentinelReg 0) = floatCell .fp32 (some 99) := by
    rw [hframe _ _ (fun k => wSentinel_ne_wRegions (.scratch k))
        (wSentinel_ne_wRegions .norm) (wSentinel_ne_wRegions .coeff)
        (fun t => Or.inl (wSentinel_ne_wRegions (.grad t)))]
    exact wInitState_sentinel 1
  refine ⟨σ', hrun, ?_, ?_, ?_, ?_, ?_, hlt3, hlt4, hNorm, hCoeff, hpad, hsent⟩
  · simpa [div_eq_mul_inv, mul_comm] using hg00
  · simpa using hg01
  · simpa using hg02
  · simpa [div_eq_mul_inv, mul_comm] using hg10
  · simpa using hg11

/-! ### Witness 2: No-clip witness (`globalNorm g + epsilon ≤ maxNorm`) -/

/-- Closed zero-binder no-clip witness: on the same 2-tensor reversed-schedule geometry with
`maxNorm = 10` (`5 + epsilon ≤ 10`), every gradient entry is unchanged, returned norm is `5`,
`Coeff[0] = 1`, and exterior sentinel `Sentinel[0] = 99` is preserved. -/
theorem witness_clip_protocol_no_clip :
    ∃ σ', runClipProtocol wRegions wLengths 2 (by decide)
        wReduceScheds wTreeScheds wScaleScheds (wInitState 10) = some (5, σ') ∧
      (∀ t (i : Fin (wLengths t)),
        σ'.cell (gAddr (wRegions (.grad t)) i.val) = floatCell .fp32 (some (wGrads t i))) ∧
      σ'.cell (nameAddr `Norm 0) = floatCell .fp32 (some 5) ∧
      σ'.cell (nameAddr `Coeff 0) = floatCell .fp32 (some 1) ∧
      σ'.cell (gAddr wSentinelReg 0) = floatCell .fp32 (some 99) := by
  have hndR : ∀ t, (wReduceScheds t).Nodup := fun t => by fin_cases t <;> decide
  have hcovR : ∀ t p, p ∈ wReduceScheds t ↔ p < tileCount (wLengths t) 2 := fun t p => by
    fin_cases t
    · simp [wReduceScheds, wLengths, tileCount]; omega
    · simp [wReduceScheds, wLengths, tileCount]
  have hndS : ∀ t, (wScaleScheds t).Nodup := fun t => by fin_cases t <;> decide
  have hcovS : ∀ t p, p ∈ wScaleScheds t ↔ p < tileCount (wLengths t) 2 := fun t p => by
    fin_cases t
    · simp [wScaleScheds, wLengths, tileCount]; omega
    · simp [wScaleScheds, wLengths, tileCount]
  have hTotal : wRegions (.scratch (treeFinalPass 2 (by decide) 0
      (firstTileCount wLengths 2 (List.finRange 2)))) = ⟨(`Total).toString⟩ := by
    rw [wTreeFinalPass]; rfl
  obtain ⟨σ', hrun, hclip, hnc, hframe⟩ := clip_protocol_correct wGrads wRegions wRegions_injective
    2 (by decide) 10 wReduceScheds wTreeScheds wScaleScheds hndR hcovR wTreeSchedOk hndS hcovS
    hTotal rfl rfl rfl (wInitState 10) (by decide) (wInitState_grads 10) (wInitState_maxNorm 10)
  have hnoClip : globalNorm wGrads + epsilon ≤ 10 := by
    rw [wGrads_globalNorm]; unfold epsilon; norm_num
  have hcoeff10 : coefficient 10 5 = 1 := by
    unfold coefficient epsilon; norm_num
  rw [wGrads_globalNorm] at hrun hnc
  obtain ⟨hNorm, hCoeff⟩ := hnc (by rw [wFirstTileCount]; decide)
  rw [hcoeff10] at hCoeff
  have hsent : σ'.cell (gAddr wSentinelReg 0) = floatCell .fp32 (some 99) := by
    rw [hframe _ _ (fun k => wSentinel_ne_wRegions (.scratch k))
        (wSentinel_ne_wRegions .norm) (wSentinel_ne_wRegions .coeff)
        (fun t => Or.inl (wSentinel_ne_wRegions (.grad t)))]
    exact wInitState_sentinel 10
  refine ⟨σ', hrun, fun t i => ?_, hNorm, hCoeff, hsent⟩
  rw [hclip t i, unchanged_of_norm_add_epsilon_le wGrads hnoClip]

/-! ### Witness 3–5: Closed negative-control witnesses -/

/-- Closed negative witness (a): omitting `T.min(1.0, ...)` (`unclampedCoefficientKernel`)
at `sumSquares = 25, maxNorm = 10` directly evaluates to `10 / (5 + epsilon) > 1`, strictly
disagreeing with `Spec.coefficient 10 5 = 1` and strictly inflating `wGrads 0 0 = 3`. -/
theorem witness_unclamped_coefficient_disagrees :
    let σ₀ : DistState :=
      { DistState.single default with
        cell := fun a =>
          if a = nameAddr `Total 0 then floatCell .fp32 (some 25)
          else if a = nameAddr `MaxNorm 0 then floatCell .fp32 (some 10)
          else floatCell .fp32 (some 0) }
    ∃ σ', unclampedCoefficientKernel.evalFloatThread .triv ⟨0, [0]⟩ 0 σ₀ = .ok σ' ∧
      σ'.cell (nameAddr `Coeff 0) = floatCell .fp32 (some (10 / (5 + epsilon))) ∧
      1 < 10 / (5 + epsilon) ∧
      (10 / (5 + epsilon)) * wGrads ⟨0, by decide⟩ ⟨0, by decide⟩ ≠
        clipped wGrads 10 ⟨0, by decide⟩ ⟨0, by decide⟩ := by
  dsimp only
  let σ₀ : DistState :=
    { DistState.single default with
      cell := fun a =>
        if a = nameAddr `Total 0 then floatCell .fp32 (some 25)
        else if a = nameAddr `MaxNorm 0 then floatCell .fp32 (some 10)
        else floatCell .fp32 (some 0) }
  have hT : σ₀.cell (nameAddr `Total 0) = floatCell .fp32 (some (sumSquares wGrads)) := by
    rw [wGrads_sumSquares]; simp [σ₀]
  have hM : σ₀.cell (nameAddr `MaxNorm 0) = floatCell .fp32 (some 10) := by
    have hne : nameAddr `MaxNorm 0 ≠ nameAddr `Total 0 := fun h =>
      total_toString_ne_maxNorm (congrArg (fun a => a.region.name) h).symm
    simp [σ₀, hne]
  have hlt : globalNorm wGrads + epsilon < 10 := by
    rw [wGrads_globalNorm]; unfold epsilon; norm_num
  obtain ⟨σ', hrun, hC, hgt1, _, hdis⟩ :=
    unclamped_coefficient_disagrees_spec wGrads hlt σ₀ (by decide) hT hM
  rw [wGrads_globalNorm] at hC hgt1 hdis
  exact ⟨σ', hrun, hC, hgt1, hdis ⟨0, by decide⟩ ⟨0, by decide⟩ (by simp [wGrads])⟩

/-- Closed negative witness (b1): running `reduce_tile` with `sq = false` on `[3, 4]`
computes `3 + 4 = 7 ≠ 25 = tensorSumSquares [3, 4]`. -/
theorem witness_unsquared_pass1_disagrees :
    let x : Fin 2 → ℝ := fun i => if i.val = 0 then 3 else 4
    let σ₀ : DistState :=
      { DistState.single default with
        cell := fun a =>
          if a = gAddr ⟨"Src"⟩ 0 then floatCell .fp32 (some 3)
          else if a = gAddr ⟨"Src"⟩ 1 then floatCell .fp32 (some 4)
          else floatCell .fp32 (some 0) }
    ∃ σ', runReduceGrid .triv ⟨"Src"⟩ ⟨"Dst"⟩ 2 2 0 false [0] σ₀ = some σ' ∧
      spanSum σ' ⟨"Dst"⟩ 0 (tileCount 2 2) ≠ tensorSumSquares x := by
  dsimp only
  let x : Fin 2 → ℝ := fun i => if i.val = 0 then 3 else 4
  let σ₀ : DistState :=
    { DistState.single default with
      cell := fun a =>
        if a = gAddr ⟨"Src"⟩ 0 then floatCell .fp32 (some 3)
        else if a = gAddr ⟨"Src"⟩ 1 then floatCell .fp32 (some 4)
        else floatCell .fp32 (some 0) }
  have hdiff : ∑ i : Fin 2, x i ≠ tensorSumSquares x := by
    simp only [tensorSumSquares, Fin.sum_univ_two, x]
    norm_num
  have hsep : (⟨"Src"⟩ : RegionName) ≠ ⟨"Dst"⟩ := by decide
  have hx : ∀ i : Fin 2, σ₀.cell (gAddr ⟨"Src"⟩ i.val) = floatCell .fp32 (some (x i)) := by
    intro i; fin_cases i
    · simp [σ₀, x]
    · simp [σ₀, x, wAddr_ne_of_off (by decide : 1 ≠ 0)]
  exact unsquared_pass1_disagrees_spec x hdiff ⟨"Src"⟩ ⟨"Dst"⟩ hsep 2 (by decide) [0]
    (by decide) (fun p => by simp [tileCount]) σ₀ hx

/-- Closed negative witness (b2): dropping Tensor 1 (`[4, 0]`) from `wGrads` strictly
underestimates `globalNorm wGrads = 5` (getting `3 < 5`) and strictly disagrees with
`Spec.clipped wGrads 1` on `Grad0[0] = 3`. -/
theorem witness_dropped_tensor_disagrees :
    let droppedSumSq : ℝ := ∑ t ∈ Finset.univ.erase (⟨1, by decide⟩ : Fin 2),
      tensorSumSquares (wGrads t)
    droppedSumSq = 9 ∧
    Real.sqrt droppedSumSq = 3 ∧
    Real.sqrt droppedSumSq < globalNorm wGrads ∧
    coefficient 1 (globalNorm wGrads) < coefficient 1 (Real.sqrt droppedSumSq) ∧
    coefficient 1 (Real.sqrt droppedSumSq) * wGrads ⟨0, by decide⟩ ⟨0, by decide⟩ ≠
      clipped wGrads 1 ⟨0, by decide⟩ ⟨0, by decide⟩ := by
  dsimp only
  have hpos : 0 < tensorSumSquares (wGrads ⟨1, by decide⟩) := by
    unfold tensorSumSquares
    change 0 < ∑ i : Fin 2, wGrads ⟨1, by decide⟩ i ^ 2
    rw [Fin.sum_univ_two]
    simp only [wGrads]
    norm_num
  obtain ⟨_, hltNorm, hrest⟩ := dropped_tensor_disagrees_spec wGrads ⟨1, by decide⟩ hpos
  have hltMax : (1 : ℝ) < globalNorm wGrads + epsilon := by
    rw [wGrads_globalNorm]; unfold epsilon; norm_num
  obtain ⟨hcoeffLt, hdis⟩ := hrest (by norm_num) hltMax
  have hdrop9 : (∑ t ∈ Finset.univ.erase (⟨1, by decide⟩ : Fin 2),
      tensorSumSquares (wGrads t)) = 9 := by
    have herase : Finset.univ.erase (⟨1, by decide⟩ : Fin 2) = {⟨0, by decide⟩} := by decide
    rw [herase, Finset.sum_singleton]
    unfold tensorSumSquares
    change (∑ i : Fin 3, wGrads ⟨0, by decide⟩ i ^ 2) = 9
    rw [Fin.sum_univ_three]
    simp only [wGrads]
    norm_num
  have hsqrt9 : Real.sqrt (∑ t ∈ Finset.univ.erase (⟨1, by decide⟩ : Fin 2),
      tensorSumSquares (wGrads t)) = 3 := by
    rw [hdrop9, show (9 : ℝ) = 3 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  exact ⟨hdrop9, hsqrt9, hltNorm, hcoeffLt,
    hdis ⟨0, by decide⟩ ⟨0, by decide⟩ (by simp [wGrads])⟩

/-! ### Witness 6: Frontend admission, fastMath, bind, expand, tileOps, and loops -/

/-- Closed frontend witness confirming admission, `fastMath = some false`, `Program.bind`,
A3.6 `tileOps`, and A3.5 `loops` across `reduce_tile`, `coefficient`, and `scale`. -/
theorem witness_frontend_admission_and_tileOps :
    reduceTileKernel.accepted = true ∧
    reduceTileKernel.fastMath = some false ∧
    coefficientKernel.accepted = true ∧
    coefficientKernel.fastMath = some false ∧
    scaleKernel.accepted = true ∧
    scaleKernel.fastMath = some false ∧
    reduceTileKernel.bind [
      (`N, .integer 3), (`BLOCK, .integer 2), (`BASE, .integer 0),
      (`NUM_BLOCKS, .integer 2), (`OUT_LEN, .integer 3), (`SQUARE, .boolean true)] =
      .ok (reduceTileBound 3 2 0 2 3 true) ∧
    (reduceTileExpanded 3 2 0 2 3 true).accepted = true ∧
    (reduceTileExpanded 3 2 0 2 3 true).tileOps = .ok (reduceTileExpectedOps 0) ∧
    (reduceTileExpanded 3 2 0 2 3 true).loops =
      .ok [⟨.parallel, [⟨`i, .integer 0, .integer 2, .integer 1⟩],
        reduceTileExpandedLoopBody 3 2 true⟩] ∧
    scaleKernel.bind [(`N, .integer 3), (`BLOCK, .integer 2), (`NUM_BLOCKS, .integer 2)] =
      .ok (scaleBound 3 2 2) ∧
    (scaleBound 3 2 2).accepted = true ∧
    (scaleBound 3 2 2).loops =
      .ok [⟨.parallel, [⟨`i, .integer 0, .integer 2, .integer 1⟩],
        scaleLoopBody 3 2⟩] :=
  ⟨reduceTileKernel_accepted, reduceTileKernel_fastMath,
   coefficientKernel_accepted, coefficientKernel_fastMath,
   scaleKernel_accepted, scaleKernel_fastMath,
   reduceTileKernel_bind 3 2 0 2 3 true,
   reduceTileExpanded_accepted 3 2 0 2 3 true,
   reduceTileExpanded_tileOps 3 2 0 2 3 true,
   reduceTileExpanded_loops 3 2 0 2 3 true,
   scaleKernel_bind 3 2 2,
   scaleBound_accepted 3 2 2,
   scaleBound_loops 3 2 2⟩

/-! ### Axiom and trust-assumption audits -/

#axiomsClean witness_clip_protocol_active_clip
#axiomsClean witness_clip_protocol_no_clip
#axiomsClean witness_unclamped_coefficient_disagrees
#axiomsClean witness_unsquared_pass1_disagrees
#axiomsClean witness_dropped_tensor_disagrees
#axiomsClean witness_frontend_admission_and_tileOps

#print_trust_assumptions witness_clip_protocol_active_clip
#print_trust_assumptions witness_clip_protocol_no_clip
#print_trust_assumptions witness_unclamped_coefficient_disagrees
#print_trust_assumptions witness_unsquared_pass1_disagrees
#print_trust_assumptions witness_dropped_tensor_disagrees
#print_trust_assumptions witness_frontend_admission_and_tileOps

end VeriTile.Bench.NanoGPT.GradClip.TileLang.Tests
