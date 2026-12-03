import bench.nanogpt.grad_clip.triton.Proofs.ProtocolCorrect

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

end

end VeriTile.Bench.NanoGPT.GradClip.TritonSource
