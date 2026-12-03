import bench.nanogpt.grad_clip.triton.Proofs.ProtocolCorrect
import VeriTile.Triton.Memory.AlgorithmProgramIO

namespace VeriTile.Bench.NanoGPT.GradClip.TritonSource

open VeriTile.Triton
open scoped BigOperators

noncomputable section

private theorem tileCount_covers (n extra : Nat) : n ≤ tileCount n extra * (extra + 1) := by
  have hm : (n + extra) % (extra + 1) < extra + 1 :=
    Nat.mod_lt _ (by omega)
  have hd := Nat.div_add_mod (n + extra) (extra + 1)
  unfold tileCount
  rw [Nat.mul_comm ((n + extra) / (extra + 1))]
  omega

theorem scale_span_run (grad coeff : RegionName) (distinct : grad ≠ coeff)
    (length extra : Nat) (s : BlockState) :
    ∃ t, runGrid (scaleMath grad coeff length (extra + 1)) (List.range (tileCount length extra)) s =
        some t ∧
      (∀ i : Fin length, t.readMem grad i.val = s.readMem coeff 0 * s.readMem grad i.val) ∧
      ∀ r o, (r ≠ grad ∨ length ≤ o) → t.mem r o = s.mem r o := by
  let block := extra + 1
  obtain ⟨t, run, vals, frame⟩ := scale_grid_run grad coeff distinct length block
    (List.range (tileCount length extra)) (List.nodup_range) s
  refine ⟨t, run, ?_, ?_⟩
  · intro i
    have hB : 0 < block := Nat.succ_pos extra
    let lane : Fin block := ⟨i.val % block, Nat.mod_lt _ hB⟩
    have hp : i.val / block < tileCount length extra :=
      (Nat.div_lt_iff_lt_mul hB).mpr (i.isLt.trans_le (tileCount_covers length extra))
    have address : i.val / block * block + lane.val = i.val := by
      simpa only [lane, Nat.mul_comm _ block] using Nat.div_add_mod i.val block
    have hactive : i.val / block * block + lane.val < length := by
      rw [address]
      exact i.isLt
    simpa only [address] using vals (i.val / block) (List.mem_range.mpr hp) lane hactive
  · intro r o outside
    exact frame r o (outside.imp_right fun h _ _ _ active => ne_of_gt (active.trans_le h))

/-- Launch one in-place grid for each present tensor. Zero lengths launch no
CTAs, and every active grid reads the same read-only coefficient. -/
def runScale {count : Nat} (grad : Fin count → RegionName) (lengths : Fin count → Nat)
    (coeff : RegionName) (extra : Nat) : List (Fin count) → BlockState → Option BlockState
  | [], s => some s
  | t :: tail, s => do
    let u ← runGrid (scaleMath (grad t) coeff (lengths t) (extra + 1))
      (List.range (tileCount (lengths t) extra)) s
    runScale grad lengths coeff extra tail u

theorem runScale_correct {count : Nat} (grad : Fin count → RegionName) (lengths : Fin count → Nat)
    (coeff : RegionName) (distinct : Function.Injective grad) (coeffApart : ∀ t, grad t ≠ coeff)
    (extra : Nat) (order : List (Fin count)) (unique : order.Nodup) (s : BlockState) :
    ∃ u, runScale grad lengths coeff extra order s = some u ∧
      (∀ t ∈ order, ∀ i : Fin (lengths t),
        u.readMem (grad t) i.val = s.readMem coeff 0 * s.readMem (grad t) i.val) ∧
      ∀ r o, (∀ t ∈ order, r ≠ grad t ∨ lengths t ≤ o) → u.mem r o = s.mem r o := by
  induction order generalizing s with
  | nil => exact ⟨s, rfl, by simp, by simp⟩
  | cons t tail ih =>
    obtain ⟨headNotInTail, tailUnique⟩ := List.nodup_cons.mp unique
    obtain ⟨middle, hgrid, hval, hframe⟩ :=
      scale_span_run (grad t) coeff (coeffApart t) (lengths t) extra s
    obtain ⟨last, htail, vals, frame⟩ := ih tailUnique middle
    have hcoeff : middle.readMem coeff 0 = s.readMem coeff 0 :=
      readMem_congr (hframe coeff 0 (Or.inl (coeffApart t).symm))
    refine ⟨last, by simp only [runScale, hgrid]; exact htail, ?_, ?_⟩
    · intro a ha i
      by_cases later : a ∈ tail
      · have saved : middle.readMem (grad a) i.val = s.readMem (grad a) i.val :=
          readMem_congr (hframe (grad a) i.val (Or.inl fun e => headNotInTail (distinct e ▸ later)))
        simpa only [saved, hcoeff] using vals a later i
      · have eq : a = t := (List.mem_cons.mp ha).resolve_right later
        subst a
        exact (readMem_congr (frame (grad t) i.val (fun a ha => Or.inl fun e =>
          later ((distinct e).symm ▸ ha)))).trans (hval i)
    · intro r o outside
      exact (frame r o (fun t ht => outside t (List.mem_cons_of_mem _ ht))).trans
        (hframe r o (outside t List.mem_cons_self))

/-- The regional proof uses separate allocations for the gradients,
the reduction passes and the two scalar outputs. The host checks that the
gradient views are disjoint and allocates all remaining buffers itself. -/
inductive Buffer (count : Nat) where
  | grad (tensor : Fin count)
  | scratch (pass : Nat)
  | norm
  | coeff

def runClip {count : Nat} (regions : Buffer count → RegionName) (lengths : Fin count → Nat)
    (extra : Nat) (he : 0 < extra) (maxNorm : ℝ) (s : BlockState) : Option (ℝ × BlockState) := do
  let order := List.finRange count
  let countPartials := firstTileCount lengths extra order
  if countPartials = 0 then return (0, s)
  let first ← runFirst (fun t => regions (.grad t)) lengths (regions (.scratch 0)) extra 0 order s
  let (pass, reduced) ← runPartials (fun k => regions (.scratch k)) extra he 0 countPartials first
  let scalars ← exec (coefficientMath (regions (.scratch pass)) (regions .norm) (regions .coeff)
    maxNorm) reduced
  let result ← runScale (fun t => regions (.grad t)) lengths (regions .coeff) extra order scalars
  return (result.readMem (regions .norm) 0, result)

/-- Exact-real correctness of the composition of the actual source kernels.
The result is the pre-clip norm. The frame includes the padding of input
gradient regions and every location outside the launch's scratch and result
allocations. -/
theorem clip_correct {count : Nat} {lengths : Fin count → Nat} (g : Gradients lengths)
    (regions : Buffer count → RegionName) (disjoint : Function.Injective regions)
    (extra : Nat) (he : 0 < extra) (maxNorm : ℝ) (s : BlockState)
    (input : ∀ t i, s.readMem (regions (.grad t)) (i : Fin (lengths t)).val = g t i) :
    ∃ result, runClip regions lengths extra he maxNorm s = some (globalNorm g, result) ∧
      (∀ t i, result.readMem (regions (.grad t)) (i : Fin (lengths t)).val = clipped g maxNorm t i) ∧
      ∀ r o, (∀ k, r ≠ regions (.scratch k)) → r ≠ regions .norm → r ≠ regions .coeff →
        (∀ t, r ≠ regions (.grad t) ∨ lengths t ≤ o) → result.mem r o = s.mem r o := by
  let order := List.finRange count
  let blocks := firstTileCount lengths extra order
  have hsep (t : Fin count) (pass : Nat) : regions (.grad t) ≠ regions (.scratch pass) :=
    fun e => by cases disjoint e
  have hlist : (order.map fun t => tensorSumSquares (g t)).sum = sumSquares g := by
    simp [order, List.finRange, List.map_ofFn, List.sum_ofFn, Function.comp, sumSquares]
  obtain ⟨first, runFirst', firstSum, firstFrame⟩ :=
    runFirst_correct (fun t => regions (.grad t)) lengths (regions (.scratch 0)) extra
      (fun t => hsep t 0) g order 0 s input
  rw [hlist] at firstSum
  change spanSum first (regions (.scratch 0)) 0 blocks = sumSquares g at firstSum
  by_cases empty : blocks = 0
  · have hsum : sumSquares g = 0 := by
      rw [empty] at firstSum
      simpa [spanSum] using firstSum.symm
    have hnorm : globalNorm g = 0 := by simp [globalNorm, hsum]
    refine ⟨s, by simp [runClip, order, blocks, empty, hnorm], ?_, by simp⟩
    intro t i
    have hi : (g t i)^2 ≤ tensorSumSquares (g t) :=
      Finset.single_le_sum (fun j _ => sq_nonneg (g t j)) (Finset.mem_univ i)
    have ht : tensorSumSquares (g t) ≤ sumSquares g :=
      Finset.single_le_sum (fun t _ => tensorSumSquares_nonneg (g t)) (Finset.mem_univ t)
    have hz : g t i = 0 := by
      have := hi.trans ht
      rw [hsum] at this
      nlinarith
    rw [input]
    simp [clipped, hz]
  · have sfresh : Function.Injective (fun k => regions (.scratch k)) :=
      fun _ _ eq => Buffer.scratch.inj (disjoint eq)
    obtain ⟨p, reduced, runPartials', total, reductionFrame⟩ :=
      runPartials_correct (fun k => regions (.scratch k)) sfresh extra he 0 blocks
        (Nat.pos_of_ne_zero empty) first
    have total' : reduced.readMem (regions (.scratch p)) 0 = sumSquares g := total.trans firstSum
    have hd : regions .norm ≠ regions .coeff := fun e => by cases disjoint e
    obtain ⟨scalars, runCoeff, normVal, coeffVal, coeffFrame⟩ :=
      coefficient_run (regions (.scratch p)) (regions .norm) (regions .coeff) maxNorm reduced hd
    have gradIn (t : Fin count) (i : Fin (lengths t)) :
        scalars.readMem (regions (.grad t)) i.val = g t i :=
      (readMem_congr ((coeffFrame _ _ (Or.inl fun e => by cases disjoint e)
        (Or.inl fun e => by cases disjoint e)).trans
        ((reductionFrame _ _ (hsep t)).trans (firstFrame _ _ (Or.inl (hsep t 0)))))).trans
        (input t i)
    obtain ⟨result, runScale', finalValues, finalFrame⟩ :=
      runScale_correct (fun t => regions (.grad t)) lengths (regions .coeff)
        (fun _ _ eq => Buffer.grad.inj (disjoint eq))
        (fun _ eq => by cases disjoint eq) extra order (List.nodup_finRange count) scalars
    have hret : result.readMem (regions .norm) 0 = globalNorm g := by
      have inter := readMem_congr (finalFrame (regions .norm) 0
        (fun _ _ => Or.inl fun eq => by cases disjoint eq))
      simpa [globalNorm, total'] using inter.trans normVal
    refine ⟨result, ?_, ?_, ?_⟩
    · simp [runClip, order, blocks, empty, runFirst', runPartials', runCoeff, runScale', hret]
    · intro t i
      rw [finalValues t (List.mem_finRange t) i, gradIn]
      simp [coeffVal, total', clipped, globalNorm]
    · intro r o hScratch hn hc apart
      exact (finalFrame r o (fun t _ => apart t)).trans ((coeffFrame r o (Or.inl hn) (Or.inl hc)).trans
        ((reductionFrame r o hScratch).trans (firstFrame r o (Or.inl (hScratch 0)))))

/-- Whole-grid span scaling over the shared `Kernel.GridLaunchedOrdinary` surface:
an ordinary launch exists, and every ordinary grid launch scales every live entry
`0..length-1` by `s.readMem coeff 0` and preserves every other cell. -/
theorem scale_span_launched_ordinary (grad coeff : RegionName)
    (length extra : Nat) (s : BlockState) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
      (scaleMath grad coeff length (extra + 1)) ⟨[tileCount length extra]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
      (scaleMath grad coeff length (extra + 1)) ⟨[tileCount length extra]⟩ s sFinal →
        (∀ i : Fin length, sFinal.mem grad i.val =
          MemCell.real (s.readMem coeff 0 * s.readMem grad i.val)) ∧
        (∀ i : Fin length, sFinal.readMem grad i.val =
          s.readMem coeff 0 * s.readMem grad i.val) ∧
        ∀ r o, (r ≠ grad ∨ length ≤ o) → sFinal.mem r o = s.mem r o := by
  let block := extra + 1
  obtain ⟨hex, hall⟩ :=
    scale_grid_launched_ordinary grad coeff length block (tileCount length extra) s
  refine ⟨hex, ?_⟩
  intro sFinal hLaunch
  obtain ⟨hMem, hRead, hFrame⟩ := hall sFinal hLaunch
  have hB : 0 < block := Nat.succ_pos extra
  refine ⟨?_, ?_, ?_⟩
  · intro i
    let lane : Fin block := ⟨i.val % block, Nat.mod_lt _ hB⟩
    have hp : i.val / block < tileCount length extra :=
      (Nat.div_lt_iff_lt_mul hB).mpr (i.isLt.trans_le (tileCount_covers length extra))
    have address : i.val / block * block + lane.val = i.val := by
      simpa only [lane, Nat.mul_comm _ block] using Nat.div_add_mod i.val block
    have hactive : i.val / block * block + lane.val < length := by
      rw [address]; exact i.isLt
    simpa only [address] using hMem ⟨i.val / block, hp⟩ lane hactive
  · intro i
    let lane : Fin block := ⟨i.val % block, Nat.mod_lt _ hB⟩
    have hp : i.val / block < tileCount length extra :=
      (Nat.div_lt_iff_lt_mul hB).mpr (i.isLt.trans_le (tileCount_covers length extra))
    have address : i.val / block * block + lane.val = i.val := by
      simpa only [lane, Nat.mul_comm _ block] using Nat.div_add_mod i.val block
    have hactive : i.val / block * block + lane.val < length := by
      rw [address]; exact i.isLt
    simpa only [address] using hRead ⟨i.val / block, hp⟩ lane hactive
  · intro r o outside
    exact hFrame r o (outside.imp_right fun h _ _ active => ne_of_gt (active.trans_le h))

/-- Checked `AlgorithmSource` views of the dtype-erased grad-clip kernels. -/
def reduceSource (x scratch : RegionName) (n block base : Nat) (square : Bool) : AlgorithmSource where
  kernel := (reduce_tile_kernel x scratch n block base square).eraseDType
  projection := reduce_projection x scratch n block base square

def coefficientSource (total norm coeff : RegionName) (m : ℝ) : AlgorithmSource where
  kernel := (coefficient_kernel total norm coeff m).eraseDType
  projection := coefficient_projection total norm coeff m

def scaleSource (grad coeff : RegionName) (n block : Nat) : AlgorithmSource where
  kernel := (scale_kernel grad coeff n block).eraseDType
  projection := scale_projection grad coeff n block

/-- Ordinary-grid stage sequence for the first-pass square reductions. -/
def firstStages {count : Nat} (grad : Fin count → RegionName) (lengths : Fin count → Nat)
    (scratch : RegionName) (extra : Nat) : Nat → List (Fin count) → List AlgorithmStage
  | _, [] => []
  | base, t :: tail =>
    let blocks := tileCount (lengths t) extra
    .ordinary (reduceSource (grad t) scratch (lengths t) (extra + 1) base Bool.true) ⟨[blocks]⟩ ::
      firstStages grad lengths scratch extra (base + blocks) tail

/-- Final scratch-pass index reached by the partial-reduction loop. -/
def partialPass (extra : Nat) (he : 0 < extra) (pass n : Nat) : Nat :=
  if hl : 1 < n then partialPass extra he (pass + 1) (tileCount n extra) else pass
termination_by n
decreasing_by exact tileCount_lt hl he

/-- Ordinary-grid stage sequence for the multi-pass partial reductions. -/
def partialStages (scratch : Nat → RegionName) (extra : Nat) (he : 0 < extra)
    (pass n : Nat) : List AlgorithmStage :=
  if hl : 1 < n then
    .ordinary (reduceSource (scratch pass) (scratch (pass + 1)) n (extra + 1) 0 Bool.false)
      ⟨[tileCount n extra]⟩ ::
      partialStages scratch extra he (pass + 1) (tileCount n extra)
  else
    []
termination_by n
decreasing_by exact tileCount_lt hl he

/-- Ordinary-grid stage sequence for the in-place gradient scaling launches. -/
def scaleStages {count : Nat} (grad : Fin count → RegionName) (lengths : Fin count → Nat)
    (coeff : RegionName) (extra : Nat) : List (Fin count) → List AlgorithmStage
  | [] => []
  | t :: tail =>
    .ordinary (scaleSource (grad t) coeff (lengths t) (extra + 1)) ⟨[tileCount (lengths t) extra]⟩ ::
      scaleStages grad lengths coeff extra tail

/-- Complete multi-launch `AlgorithmStage.ordinary` schedule corresponding to
`grad_clip.py` and `runClip`. Empty gradient lists dispatch zero launches. -/
def clipStages {count : Nat} (regions : Buffer count → RegionName) (lengths : Fin count → Nat)
    (extra : Nat) (he : 0 < extra) (maxNorm : ℝ) : List AlgorithmStage :=
  let order := List.finRange count
  let countPartials := firstTileCount lengths extra order
  if countPartials = 0 then
    []
  else
    let lastPass := partialPass extra he 0 countPartials
    firstStages (fun t => regions (.grad t)) lengths (regions (.scratch 0)) extra 0 order ++
    partialStages (fun k => regions (.scratch k)) extra he 0 countPartials ++
    [.ordinary (coefficientSource (regions (.scratch lastPass)) (regions .norm) (regions .coeff) maxNorm) ⟨[1]⟩] ++
    scaleStages (fun t => regions (.grad t)) lengths (regions .coeff) extra order

private theorem exec_append_inv {left right : List AlgorithmStage} {s final : BlockState}
    (trace : AlgorithmExecution (left ++ right) s final) :
    ∃ mid, Nonempty (AlgorithmExecution left s mid) ∧
      Nonempty (AlgorithmExecution right mid final) := by
  induction left generalizing s with
  | nil => exact ⟨s, ⟨.nil s⟩, ⟨trace⟩⟩
  | cons st rest ih =>
    cases trace with
    | cons hhead htail =>
      obtain ⟨mid, ⟨hl⟩, ⟨hr⟩⟩ := ih htail
      exact ⟨mid, ⟨.cons hhead hl⟩, ⟨hr⟩⟩

private theorem reduce_grid_mem_eq_of_mem_eq (x scratch : RegionName) (separate : x ≠ scratch)
    (n block base gridSize : Nat) (square : Bool) {s₁ s₂ t sFinal : BlockState}
    (hmem : s₁.mem = s₂.mem)
    (hRun : runGrid (reduceMath x scratch n block base square) (List.range gridSize) s₂ = some t)
    (hLaunch : Kernel.GridLaunchedOrdinary
      (reduceMath x scratch n block base square) ⟨[gridSize]⟩ s₁ sFinal) :
    sFinal.mem = t.mem := by
  obtain ⟨_, hall⟩ := reduce_grid_launched_ordinary x scratch n block base gridSize square s₁
  obtain ⟨hOrdMem, _, hOrdFrame⟩ := hall sFinal hLaunch
  obtain ⟨t', hRun', hMem, hFrame⟩ :=
    reduce_grid_run_mem x scratch separate n block base square (List.range gridSize) s₂
  rw [hRun', Option.some.injEq] at hRun
  subst hRun
  have hread : s₁.readMem x = s₂.readMem x := by
    funext o; exact readMem_congr (congrFun (congrFun hmem x) o)
  funext r o
  by_cases hit : r = scratch ∧ base ≤ o ∧ o < base + gridSize
  · rcases hit with ⟨rfl, hlo, hhi⟩
    let p : Fin gridSize := ⟨o - base, by omega⟩
    have ho : base + p.val = o := by simp [p]; omega
    rw [← ho, hOrdMem p, hread, hMem p.val (List.mem_range.mpr p.isLt)]
  · have hout : r ≠ scratch ∨ o < base ∨ base + gridSize ≤ o := by
      by_contra h; push Not at h; exact hit h
    rw [hOrdFrame r o hout,
      hFrame r o (hout.imp_right fun h p hp => by have hlt := List.mem_range.mp hp; omega)]
    exact congrFun (congrFun hmem r) o

private theorem scale_grid_mem_eq_of_mem_eq (grad coeff : RegionName) (separate : grad ≠ coeff)
    (n block gridSize : Nat) {s₁ s₂ t sFinal : BlockState}
    (hmem : s₁.mem = s₂.mem)
    (hRun : runGrid (scaleMath grad coeff n block) (List.range gridSize) s₂ = some t)
    (hLaunch : Kernel.GridLaunchedOrdinary
      (scaleMath grad coeff n block) ⟨[gridSize]⟩ s₁ sFinal) :
    sFinal.mem = t.mem := by
  obtain ⟨_, hall⟩ := scale_grid_launched_ordinary grad coeff n block gridSize s₁
  obtain ⟨hOrdMem, _, hOrdFrame⟩ := hall sFinal hLaunch
  obtain ⟨t', hRun', hMem, hFrame⟩ :=
    scale_grid_run_mem grad coeff separate n block (List.range gridSize) List.nodup_range s₂
  rw [hRun', Option.some.injEq] at hRun
  subst hRun
  have hcoeff : s₁.readMem coeff 0 = s₂.readMem coeff 0 :=
    readMem_congr (congrFun (congrFun hmem coeff) 0)
  have hgrad : ∀ o, s₁.readMem grad o = s₂.readMem grad o := fun o =>
    readMem_congr (congrFun (congrFun hmem grad) o)
  funext r o
  by_cases hit : r = grad ∧ ∃ p : Fin gridSize, ∃ i : Fin block,
      p.val * block + i.val < n ∧ o = p.val * block + i.val
  · rcases hit with ⟨rfl, p, i, hi, rfl⟩
    rw [hOrdMem p i hi, hcoeff, hgrad, hMem p.val (List.mem_range.mpr p.isLt) i hi]
  · have hout : r ≠ grad ∨ ∀ p : Fin gridSize, ∀ i : Fin block,
        p.val * block + i.val < n → o ≠ p.val * block + i.val := by
      by_contra h; push Not at h; exact hit h
    rw [hOrdFrame r o hout,
      hFrame r o (hout.imp_right fun h p hp i hi => h ⟨p, List.mem_range.mp hp⟩ i hi)]
    exact congrFun (congrFun hmem r) o

private theorem coefficient_grid_mem_eq_of_mem_eq (total norm coeff : RegionName)
    (m : ℝ) (h : norm ≠ coeff) {s₁ s₂ t sFinal : BlockState}
    (hmem : s₁.mem = s₂.mem)
    (hRun : exec (coefficientMath total norm coeff m) s₂ = some t)
    (hLaunch : Kernel.GridLaunchedOrdinary
      (coefficientMath total norm coeff m) ⟨[1]⟩ s₁ sFinal) :
    sFinal.mem = t.mem := by
  obtain ⟨_, hall⟩ := coefficient_grid_launched_ordinary total norm coeff m s₁ h
  obtain ⟨hOrdNorm, hOrdCoeff, _, _, hOrdFrame⟩ := hall sFinal hLaunch
  obtain ⟨t', hRun', hNorm, hCoeff, hFrame⟩ := coefficient_mem total norm coeff m s₂ h
  rw [hRun', Option.some.injEq] at hRun
  subst hRun
  have htot : s₁.readMem total 0 = s₂.readMem total 0 :=
    readMem_congr (congrFun (congrFun hmem total) 0)
  funext r o
  by_cases hn : r = norm ∧ o = 0
  · rcases hn with ⟨rfl, rfl⟩
    rw [hOrdNorm, htot, hNorm]
  · by_cases hc : r = coeff ∧ o = 0
    · rcases hc with ⟨rfl, rfl⟩
      rw [hOrdCoeff, htot, hCoeff]
    · have hneNorm : r ≠ norm ∨ o ≠ 0 := by by_contra h1; push Not at h1; exact hn h1
      have hneCoeff : r ≠ coeff ∨ o ≠ 0 := by by_contra h2; push Not at h2; exact hc h2
      rw [hOrdFrame r o hneNorm hneCoeff, hFrame r o hneNorm hneCoeff]
      exact congrFun (congrFun hmem r) o

private theorem firstStages_agrees_runFirst {count : Nat} (grad : Fin count → RegionName)
    (lengths : Fin count → Nat) (scratch : RegionName) (extra : Nat)
    (separate : ∀ t, grad t ≠ scratch) (order : List (Fin count)) (base : Nat) :
    ∀ {s₁ s₂ : BlockState}, s₁.mem = s₂.mem →
      (∃ final, Nonempty (AlgorithmExecution (firstStages grad lengths scratch extra base order) s₁ final)) ∧
      ∀ final u,
        runFirst grad lengths scratch extra base order s₂ = some u →
        AlgorithmExecution (firstStages grad lengths scratch extra base order) s₁ final →
        final.mem = u.mem := by
  induction order generalizing base with
  | nil =>
    intro s₁ s₂ hmem
    refine ⟨⟨s₁, ⟨.nil s₁⟩⟩, ?_⟩
    intro final u hRun hTrace
    cases hTrace
    simp [runFirst] at hRun
    subst hRun
    exact hmem
  | cons t tail ih =>
    intro s₁ s₂ hmem
    let blocks := tileCount (lengths t) extra
    obtain ⟨⟨mid₁, ⟨hMid₁⟩⟩, _⟩ :=
      reduce_grid_launched_ordinary (grad t) scratch (lengths t) (extra + 1) base blocks Bool.true s₁
    obtain ⟨mid₂, hRunMid₂, _, _⟩ :=
      reduce_grid_run_mem (grad t) scratch (separate t) (lengths t) (extra + 1) base Bool.true
        (List.range blocks) s₂
    have hMidEq : mid₁.mem = mid₂.mem :=
      reduce_grid_mem_eq_of_mem_eq (grad t) scratch (separate t) (lengths t) (extra + 1) base
        blocks Bool.true hmem hRunMid₂ hMid₁
    obtain ⟨⟨end₁, ⟨hEnd₁⟩⟩, _⟩ := ih (base + blocks) hMidEq
    refine ⟨⟨end₁, ⟨.cons ⟨hMid₁⟩ hEnd₁⟩⟩, ?_⟩
    intro final u hRun hTrace
    cases hTrace with
    | cons hHead hTail =>
      rcases hHead with ⟨hOrdHead⟩
      simp only [runFirst, blocks, hRunMid₂] at hRun
      have hStepEq :=
        reduce_grid_mem_eq_of_mem_eq (grad t) scratch (separate t) (lengths t) (extra + 1) base
          blocks Bool.true hmem hRunMid₂ hOrdHead
      exact (ih (base + blocks) hStepEq).2 final u hRun hTail

private theorem partialStages_agrees_runPartials (scratch : Nat → RegionName)
    (fresh : Function.Injective scratch) (extra : Nat) (he : 0 < extra)
    (pass n : Nat) :
    ∀ {s₁ s₂ : BlockState}, s₁.mem = s₂.mem →
      (∃ final, Nonempty (AlgorithmExecution (partialStages scratch extra he pass n) s₁ final)) ∧
      ∀ final k u,
        runPartials scratch extra he pass n s₂ = some (k, u) →
        AlgorithmExecution (partialStages scratch extra he pass n) s₁ final →
        k = partialPass extra he pass n ∧ final.mem = u.mem := by
  intro s₁ s₂ hmem
  rw [partialStages, partialPass, runPartials]
  split
  · rename_i hl
    have separate : scratch pass ≠ scratch (pass + 1) := fun eq => by
      have := fresh eq; omega
    let blocks := tileCount n extra
    obtain ⟨⟨mid₁, ⟨hMid₁⟩⟩, _⟩ :=
      reduce_grid_launched_ordinary (scratch pass) (scratch (pass + 1)) n (extra + 1) 0 blocks
        Bool.false s₁
    obtain ⟨mid₂, hRunMid₂, _, _⟩ :=
      reduce_grid_run_mem (scratch pass) (scratch (pass + 1)) separate n (extra + 1) 0 Bool.false
        (List.range blocks) s₂
    have hMidEq : mid₁.mem = mid₂.mem :=
      reduce_grid_mem_eq_of_mem_eq (scratch pass) (scratch (pass + 1)) separate n (extra + 1) 0
        blocks Bool.false hmem hRunMid₂ hMid₁
    have ih := partialStages_agrees_runPartials scratch fresh extra he (pass + 1) blocks hMidEq
    obtain ⟨⟨end₁, ⟨hEnd₁⟩⟩, _⟩ := ih
    refine ⟨⟨end₁, ⟨.cons ⟨hMid₁⟩ hEnd₁⟩⟩, ?_⟩
    intro final k u hRun hTrace
    cases hTrace with
    | cons hHead hTail =>
      rcases hHead with ⟨hOrdHead⟩
      simp only [blocks, hRunMid₂] at hRun
      have hStepEq :=
        reduce_grid_mem_eq_of_mem_eq (scratch pass) (scratch (pass + 1)) separate n (extra + 1) 0
          blocks Bool.false hmem hRunMid₂ hOrdHead
      exact (partialStages_agrees_runPartials scratch fresh extra he (pass + 1) blocks hStepEq).2
        final k u hRun hTail
  · refine ⟨⟨s₁, ⟨.nil s₁⟩⟩, ?_⟩
    intro final k u hRun hTrace
    cases hTrace
    simp only [Option.some.injEq, Prod.mk.injEq] at hRun
    rcases hRun with ⟨rfl, rfl⟩
    exact ⟨rfl, hmem⟩
termination_by n
decreasing_by
  · exact tileCount_lt ‹1 < n› he
  · exact tileCount_lt ‹1 < n› he

private theorem scaleStages_agrees_runScale {count : Nat} (grad : Fin count → RegionName)
    (lengths : Fin count → Nat) (coeff : RegionName) (coeffApart : ∀ t, grad t ≠ coeff)
    (extra : Nat) (order : List (Fin count)) :
    ∀ {s₁ s₂ : BlockState}, s₁.mem = s₂.mem →
      (∃ final, Nonempty (AlgorithmExecution (scaleStages grad lengths coeff extra order) s₁ final)) ∧
      ∀ final u,
        runScale grad lengths coeff extra order s₂ = some u →
        AlgorithmExecution (scaleStages grad lengths coeff extra order) s₁ final →
        final.mem = u.mem := by
  induction order with
  | nil =>
    intro s₁ s₂ hmem
    refine ⟨⟨s₁, ⟨.nil s₁⟩⟩, ?_⟩
    intro final u hRun hTrace
    cases hTrace
    simp [runScale] at hRun
    subst hRun
    exact hmem
  | cons t tail ih =>
    intro s₁ s₂ hmem
    let blocks := tileCount (lengths t) extra
    obtain ⟨⟨mid₁, ⟨hMid₁⟩⟩, _⟩ :=
      scale_grid_launched_ordinary (grad t) coeff (lengths t) (extra + 1) blocks s₁
    obtain ⟨mid₂, hRunMid₂, _, _⟩ :=
      scale_grid_run_mem (grad t) coeff (coeffApart t) (lengths t) (extra + 1) (List.range blocks)
        List.nodup_range s₂
    have hMidEq : mid₁.mem = mid₂.mem :=
      scale_grid_mem_eq_of_mem_eq (grad t) coeff (coeffApart t) (lengths t) (extra + 1) blocks
        hmem hRunMid₂ hMid₁
    obtain ⟨⟨end₁, ⟨hEnd₁⟩⟩, _⟩ := ih hMidEq
    refine ⟨⟨end₁, ⟨.cons ⟨hMid₁⟩ hEnd₁⟩⟩, ?_⟩
    intro final u hRun hTrace
    cases hTrace with
    | cons hHead hTail =>
      rcases hHead with ⟨hOrdHead⟩
      simp only [runScale, blocks, hRunMid₂] at hRun
      have hStepEq :=
        scale_grid_mem_eq_of_mem_eq (grad t) coeff (coeffApart t) (lengths t) (extra + 1) blocks
          hmem hRunMid₂ hOrdHead
      exact (ih hStepEq).2 final u hRun hTail

/-- Every ordinary multi-stage execution of `clipStages` agrees cell-for-cell with `runClip`. -/
theorem clip_ordinary_agrees_runClip {count : Nat} (lengths : Fin count → Nat)
    (regions : Buffer count → RegionName) (disjoint : Function.Injective regions)
    (extra : Nat) (he : 0 < extra) (maxNorm : ℝ) (s : BlockState) :
    (∃ final, Nonempty (AlgorithmExecution (clipStages regions lengths extra he maxNorm) s final)) ∧
    ∀ final normVal result,
      runClip regions lengths extra he maxNorm s = some (normVal, result) →
      AlgorithmExecution (clipStages regions lengths extra he maxNorm) s final →
      final.mem = result.mem := by
  unfold clipStages runClip
  dsimp only
  by_cases hEmpty : firstTileCount lengths extra (List.finRange count) = 0
  · simp only [hEmpty, ↓reduceIte]
    refine ⟨⟨s, ⟨.nil s⟩⟩, ?_⟩
    intro final normVal result hRun hTrace
    cases hTrace
    simp only [pure, Option.some.injEq, Prod.mk.injEq] at hRun
    exact hRun.2 ▸ rfl
  · simp only [hEmpty, ↓reduceIte]
    let order := List.finRange count
    let countPartials := firstTileCount lengths extra order
    have hsepFirst : ∀ t, regions (.grad t) ≠ regions (.scratch 0) :=
      fun _ e => by cases disjoint e
    have hfresh : Function.Injective (fun k => regions (.scratch k)) :=
      fun _ _ eq => Buffer.scratch.inj (disjoint eq)
    have hnc : regions .norm ≠ regions .coeff := fun e => by cases disjoint e
    have hsepScale : ∀ t, regions (.grad t) ≠ regions .coeff :=
      fun _ e => by cases disjoint e
    obtain ⟨⟨s1, ⟨hE1⟩⟩, hA1⟩ :=
      firstStages_agrees_runFirst (fun t => regions (.grad t)) lengths (regions (.scratch 0))
        extra hsepFirst order 0 (s₁ := s) (s₂ := s) rfl
    obtain ⟨⟨s2, ⟨hE2⟩⟩, _⟩ :=
      partialStages_agrees_runPartials (fun k => regions (.scratch k)) hfresh extra he 0
        countPartials (s₁ := s1) (s₂ := s1) rfl
    obtain ⟨⟨s3, ⟨hE3⟩⟩, _⟩ :=
      coefficient_grid_launched_ordinary
        (regions (.scratch (partialPass extra he 0 countPartials)))
        (regions .norm) (regions .coeff) maxNorm s2 hnc
    obtain ⟨⟨s4, ⟨hE4⟩⟩, _⟩ :=
      scaleStages_agrees_runScale (fun t => regions (.grad t)) lengths (regions .coeff) hsepScale
        extra order (s₁ := s3) (s₂ := s3) rfl
    have hStep3 : AlgorithmExecution
        [.ordinary (coefficientSource (regions (.scratch (partialPass extra he 0 countPartials)))
          (regions .norm) (regions .coeff) maxNorm) ⟨[1]⟩] s2 s3 :=
      .cons ⟨hE3⟩ (.nil s3)
    have hExist : AlgorithmExecution
        (firstStages (fun t => regions (.grad t)) lengths (regions (.scratch 0)) extra 0 order ++
          partialStages (fun k => regions (.scratch k)) extra he 0 countPartials ++
          [.ordinary (coefficientSource (regions (.scratch (partialPass extra he 0 countPartials)))
            (regions .norm) (regions .coeff) maxNorm) ⟨[1]⟩] ++
          scaleStages (fun t => regions (.grad t)) lengths (regions .coeff) extra order) s s4 :=
      ((hE1.append hE2).append hStep3).append hE4
    refine ⟨⟨s4, ⟨hExist⟩⟩, ?_⟩
    intro final normVal result hRun hTrace
    simp only [bind, Option.bind_eq_some_iff, pure, Option.some.injEq, Prod.mk.injEq] at hRun
    rcases hRun with ⟨_, _, first, hFirst, ⟨pass, reduced⟩, hPartials, scalars, hCoeff,
      res, hScale, _, hResEq⟩
    subst hResEq
    obtain ⟨m3, ⟨hT123⟩, ⟨hT4⟩⟩ := exec_append_inv hTrace
    obtain ⟨m2, ⟨hT12⟩, ⟨hT3⟩⟩ := exec_append_inv hT123
    obtain ⟨m1, ⟨hT1⟩, ⟨hT2⟩⟩ := exec_append_inv hT12
    have hm1 : m1.mem = first.mem := hA1 m1 first hFirst hT1
    obtain ⟨hPassEq, hm2⟩ :=
      (partialStages_agrees_runPartials (fun k => regions (.scratch k)) hfresh extra he 0
        countPartials hm1).2 m2 pass reduced hPartials hT2
    subst hPassEq
    cases hT3 with
    | cons hHead3 hNil3 =>
      cases hNil3
      rcases hHead3 with ⟨hOrd3⟩
      have hm3 : m3.mem = scalars.mem :=
        coefficient_grid_mem_eq_of_mem_eq (regions (.scratch (partialPass extra he 0 countPartials)))
          (regions .norm) (regions .coeff) maxNorm hnc hm2 hCoeff hOrd3
      exact (scaleStages_agrees_runScale (fun t => regions (.grad t)) lengths (regions .coeff)
        hsepScale extra order hm3).2 final res hScale hT4

/-- Exact-real correctness of the multi-launch `clipStages` schedule over shared
`Kernel.GridLaunchedOrdinary` / `AlgorithmExecution`: an ordinary multi-stage
execution exists, and every such execution writes the clipped gradients, writes
`globalNorm g` to `(regions .norm, 0)` whenever at least one CTA launches, and
preserves the exterior memory frame. -/
theorem clip_ordinary_correct {count : Nat} {lengths : Fin count → Nat} (g : Gradients lengths)
    (regions : Buffer count → RegionName) (disjoint : Function.Injective regions)
    (extra : Nat) (he : 0 < extra) (maxNorm : ℝ) (s : BlockState)
    (input : ∀ t i, s.readMem (regions (.grad t)) (i : Fin (lengths t)).val = g t i) :
    (∃ final, Nonempty (AlgorithmExecution (clipStages regions lengths extra he maxNorm) s final)) ∧
    ∀ final, AlgorithmExecution (clipStages regions lengths extra he maxNorm) s final →
      (∀ t i, final.readMem (regions (.grad t)) (i : Fin (lengths t)).val = clipped g maxNorm t i) ∧
      (firstTileCount lengths extra (List.finRange count) ≠ 0 →
        final.readMem (regions .norm) 0 = globalNorm g) ∧
      ∀ r o, (∀ k, r ≠ regions (.scratch k)) → r ≠ regions .norm → r ≠ regions .coeff →
        (∀ t, r ≠ regions (.grad t) ∨ lengths t ≤ o) → final.mem r o = s.mem r o := by
  obtain ⟨hex, hAgree⟩ := clip_ordinary_agrees_runClip lengths regions disjoint extra he maxNorm s
  obtain ⟨result, hRun, hClipped, hFrame⟩ :=
    clip_correct g regions disjoint extra he maxNorm s input
  refine ⟨hex, ?_⟩
  intro final hTrace
  have hMemEq : final.mem = result.mem := hAgree final (globalNorm g) result hRun hTrace
  refine ⟨?_, ?_, ?_⟩
  · intro t i
    rw [readMem_congr (congrFun (congrFun hMemEq (regions (.grad t))) i.val)]
    exact hClipped t i
  · intro hNonEmpty
    rw [readMem_congr (congrFun (congrFun hMemEq (regions .norm)) 0)]
    unfold runClip at hRun
    simp only [hNonEmpty, ↓reduceIte, bind, Option.bind_eq_some_iff,
      pure, Option.some.injEq, Prod.mk.injEq] at hRun
    rcases hRun with ⟨_, _, _, _, _, _, _, _, res, _, hNormEq, hResEq⟩
    subst hResEq
    exact hNormEq
  · intro r o hScratch hn hc apart
    rw [congrFun (congrFun hMemEq r) o]
    exact hFrame r o hScratch hn hc apart

end

end VeriTile.Bench.NanoGPT.GradClip.TritonSource
