import bench.nanogpt.grad_clip.triton.Proofs.GridCorrect
import bench.nanogpt.grad_clip.triton.Proofs.Reduction

namespace VeriTile.Bench.NanoGPT.GradClip.TritonSource

open VeriTile.Triton
open scoped BigOperators

noncomputable section

/-- A logical read of the consecutive valid slots of an allocation. -/
def readSpan (s : BlockState) (region : RegionName) (base length : Nat) : Fin length → ℝ :=
  fun i => s.readMem region (base + i.val)

def spanSum (s : BlockState) (region : RegionName) (base length : Nat) : ℝ :=
  ∑ i, readSpan s region base length i

private theorem spanSum_add (s : BlockState) (region : RegionName) (base m n : Nat) :
    spanSum s region base (m + n) = spanSum s region base m + spanSum s region (base + m) n := by
  simp [spanSum, readSpan, Fin.sum_univ_add, Nat.add_assoc]

private theorem spanSum_congr {s t : BlockState} (region : RegionName) (base length : Nat)
    (h : ∀ i : Fin length, s.mem region (base + i.val) = t.mem region (base + i.val)) :
    spanSum s region base length = spanSum t region base length := by
  apply Finset.sum_congr rfl
  intro i _
  exact readMem_congr (h i)

/-- A whole reduction grid packs its per-CTA values into the assigned
consecutive output interval. Its sum is the required input sum or sum of squares. -/
theorem reduce_span_run (x scratch : RegionName) (separate : x ≠ scratch)
    (n extra base : Nat) (square : Bool) (s : BlockState) :
    ∃ t, runGrid (reduceMath x scratch n (extra + 1) base square)
        (List.range (tileCount n extra)) s = some t ∧
      spanSum t scratch base (tileCount n extra) =
        (∑ i : Fin n, if square then (s.readMem x i.val) ^ 2 else s.readMem x i.val) ∧
      ∀ r o, (r ≠ scratch ∨ o < base ∨ base + tileCount n extra ≤ o) →
        t.mem r o = s.mem r o := by
  obtain ⟨t, run, values, frame⟩ := reduce_grid_run x scratch separate n (extra + 1) base
    square (List.range (tileCount n extra)) s
  refine ⟨t, run, ?_, ?_⟩
  · rw [← sum_tileValues extra]
    apply Finset.sum_congr rfl
    intro p _
    rw [show readSpan t scratch base (tileCount n extra) p =
      tileSum (s.readMem x) n (extra + 1) p.val square from values p (List.mem_range.mpr p.isLt)]
    simp only [tileSum, tileValues, dite_eq_ite]
  · intro r o h
    apply frame r o
    refine h.imp_right fun h p hp => ?_
    have hlt := List.mem_range.mp hp
    omega

/-- Whole-grid span reduction over the shared `Kernel.GridLaunchedOrdinary` surface:
an ordinary launch exists, and every ordinary grid launch writes tile sums whose
`spanSum` equals the full input sum (or sum of squares) and preserves every other cell. -/
theorem reduce_span_launched_ordinary (x scratch : RegionName)
    (n extra base : Nat) (square : Bool) (s : BlockState) :
    (∃ final, Nonempty (Kernel.GridLaunchedOrdinary
      (reduceMath x scratch n (extra + 1) base square) ⟨[tileCount n extra]⟩ s final)) ∧
    ∀ sFinal, Kernel.GridLaunchedOrdinary
      (reduceMath x scratch n (extra + 1) base square) ⟨[tileCount n extra]⟩ s sFinal →
        spanSum sFinal scratch base (tileCount n extra) =
          (∑ i : Fin n, if square then (s.readMem x i.val) ^ 2 else s.readMem x i.val) ∧
        ∀ r o, (r ≠ scratch ∨ o < base ∨ base + tileCount n extra ≤ o) →
          sFinal.mem r o = s.mem r o := by
  obtain ⟨hex, hall⟩ :=
    reduce_grid_launched_ordinary x scratch n (extra + 1) base (tileCount n extra) square s
  refine ⟨hex, ?_⟩
  intro sFinal hLaunch
  obtain ⟨_, hRead, hFrame⟩ := hall sFinal hLaunch
  refine ⟨?_, hFrame⟩
  rw [← sum_tileValues extra]
  apply Finset.sum_congr rfl
  intro p _
  rw [show readSpan sFinal scratch base (tileCount n extra) p =
    tileSum (s.readMem x) n (extra + 1) p.val square from hRead p]
  simp only [tileSum, tileValues, dite_eq_ite]

/-- Dispatch one square-reduction grid per tensor. Base offsets are prefix
sums of tile counts in the scratch allocation, as in the Python launcher. -/
def firstTileCount {count : Nat} (lengths : Fin count → Nat) (extra : Nat)
    (order : List (Fin count)) : Nat :=
  (order.map fun t => tileCount (lengths t) extra).sum

def runFirst {count : Nat} (grad : Fin count → RegionName) (lengths : Fin count → Nat)
    (scratch : RegionName) (extra : Nat) : Nat → List (Fin count) → BlockState → Option BlockState
  | _, [], s => some s
  | base, t :: tail, s => do
    let blocks := tileCount (lengths t) extra
    let u ← runGrid (reduceMath (grad t) scratch (lengths t) (extra + 1) base Bool.true)
      (List.range blocks) s
    runFirst grad lengths scratch extra (base + blocks) tail u

theorem runFirst_correct {count : Nat} (grad : Fin count → RegionName)
    (lengths : Fin count → Nat) (scratch : RegionName) (extra : Nat)
    (separate : ∀ t, grad t ≠ scratch) (g : Gradients lengths)
    (order : List (Fin count)) (base : Nat) (s : BlockState)
    (loaded : ∀ t i, s.readMem (grad t) (i : Fin (lengths t)).val = g t i) :
    ∃ u, runFirst grad lengths scratch extra base order s = some u ∧
      spanSum u scratch base (firstTileCount lengths extra order) =
        (order.map fun t => tensorSumSquares (g t)).sum ∧
      ∀ r o, (r ≠ scratch ∨ o < base ∨ base + firstTileCount lengths extra order ≤ o) →
        u.mem r o = s.mem r o := by
  induction order generalizing base s with
  | nil =>
    exact ⟨s, rfl, by simp [spanSum, firstTileCount], by simp⟩
  | cons t tail ih =>
    let blocks := tileCount (lengths t) extra
    obtain ⟨middle, hgrid, hsum, hframe⟩ :=
      reduce_span_run (grad t) scratch (separate t) (lengths t) extra base Bool.true s
    have hinputs : ∀ a i, middle.readMem (grad a) (i : Fin (lengths a)).val = g a i := by
      intro a i
      exact (readMem_congr (hframe (grad a) i.val (Or.inl (separate a)))).trans (loaded a i)
    obtain ⟨last, htail, total, frame⟩ := ih (base + blocks) middle hinputs
    refine ⟨last, by simp only [runFirst, hgrid]; exact htail, ?_, ?_⟩
    · change spanSum last scratch base (blocks + firstTileCount lengths extra tail) =
        tensorSumSquares (g t) + (tail.map fun t => tensorSumSquares (g t)).sum
      rw [spanSum_add]
      have savedPrefix : spanSum last scratch base blocks = spanSum middle scratch base blocks :=
        spanSum_congr scratch base blocks (fun i => frame scratch (base + i.val)
          (Or.inr (Or.inl (Nat.add_lt_add_left i.isLt base))))
      rw [savedPrefix, hsum, total]
      simp [tensorSumSquares, loaded]
    · intro r o outside
      have reset : firstTileCount lengths extra (t :: tail) =
          blocks + firstTileCount lengths extra tail := rfl
      rw [reset] at outside
      have beforeFirst : r ≠ scratch ∨ o < base ∨ base + blocks ≤ o := by
        rcases outside with h | h | h
        · exact Or.inl h
        · exact Or.inr (Or.inl h)
        · exact Or.inr (Or.inr (by omega))
      have beforeTail : r ≠ scratch ∨ o < base + blocks ∨
          base + blocks + firstTileCount lengths extra tail ≤ o := by
        rcases outside with h | h | h
        · exact Or.inl h
        · exact Or.inr (Or.inl (by omega))
        · exact Or.inr (Or.inr (by omega))
      exact (frame r o beforeTail).trans (hframe r o beforeFirst)

/-- Reduce consecutive scratch allocations until one scalar remains. The
fresh allocation supplied for each step models the launcher's output tensor. -/
def runPartials (scratch : Nat → RegionName) (extra : Nat) (he : 0 < extra)
    (pass n : Nat) (s : BlockState) : Option (Nat × BlockState) :=
  if hl : 1 < n then do
    let next ← runGrid (reduceMath (scratch pass) (scratch (pass + 1)) n (extra + 1) 0 Bool.false)
      (List.range (tileCount n extra)) s
    runPartials scratch extra he (pass + 1) (tileCount n extra) next
  else
    some (pass, s)
termination_by n
decreasing_by exact tileCount_lt hl he

private theorem tileCount_pos {n : Nat} (hn : 0 < n) (extra : Nat) :
    0 < tileCount n extra := by
  have h := (Nat.le_div_iff_mul_le (Nat.succ_pos extra)).mpr
    (show 1 * (extra + 1) ≤ n + extra by omega)
  exact h

theorem runPartials_correct (scratch : Nat → RegionName) (fresh : Function.Injective scratch)
    (extra : Nat) (he : 0 < extra) (pass n : Nat) (hn : 0 < n) (s : BlockState) :
    ∃ k t, runPartials scratch extra he pass n s = some (k, t) ∧
      t.readMem (scratch k) 0 = spanSum s (scratch pass) 0 n ∧
      ∀ r o, (∀ p, r ≠ scratch p) → t.mem r o = s.mem r o := by
  rw [runPartials]
  split
  · rename_i hn₂
    have separate : scratch pass ≠ scratch (pass + 1) := fun eq => by
      have := fresh eq
      omega
    obtain ⟨middle, hgrid, hsum, hframe⟩ := reduce_span_run (scratch pass) (scratch (pass + 1))
      separate n extra 0 Bool.false s
    obtain ⟨k, last, htail, val, frame⟩ := runPartials_correct scratch fresh extra he (pass + 1)
      (tileCount n extra) (tileCount_pos hn extra) middle
    refine ⟨k, last, by simpa only [hgrid, Option.bind_some] using htail, val.trans ?_, ?_⟩
    · simpa [spanSum, readSpan] using hsum
    · intro r o outside
      exact (frame r o outside).trans (hframe r o (Or.inl (outside (pass + 1))))
  · have h : n = 1 := by omega
    subst n
    exact ⟨pass, s, rfl, by simp [spanSum, readSpan], by simp⟩
termination_by n
decreasing_by exact tileCount_lt ‹1 < n› he

end

end VeriTile.Bench.NanoGPT.GradClip.TritonSource
