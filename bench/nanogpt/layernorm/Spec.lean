import VeriTile.Meta.StatementAudit
import bench.examples.FusedLayerNorm.RealCorrect
import bench.nanogpt.layernorm.triton.Reductions

/-! nanoGPT model.py (3adf61e), LayerNorm.forward. Weight is present, bias
may be absent, and variance is the population variance on the last axis.
The imported benchmark uses a physical beta input; a missing bias binds
that input to zero. The masked source in triton/ skips this load entirely. -/

namespace VeriTile.Bench.NanoGPT.LayerNorm

open VeriTile Triton
open VeriTile.Bench.Examples.FusedLayerNormCorrect
open scoped VeriTile.Triton.KernelIO₃

/-- The published FusedLayerNorm kernel contract specialized to nanoGPT epsilon. -/
theorem fusedForward_correct (n stride : Nat) (hWord : n < 2^64) :
    Spec.Real (fusedIO n stride epsilon ⊨ fun x w b i => affine x w (some b) i) := by
  simpa [affine, normalized, center, mean, invStd, variance, div_eq_mul_inv] using
    fused_layernorm_correct n stride hWord epsilon

/-- Real execution and output frame of the imported kernel for either bias choice. -/
theorem optionalForward_run (n stride : Nat) (hWord : n < 2^64) (s : BlockState)
    (x w : Row n) (bias : Option (Row n)) (hx : Examples.InputRowLoadedAt s "x" stride n x)
    (hw : ∀ i : Fin n, s.readMem "gamma" i = w i)
    (hb : ∀ i : Fin n, s.readMem "beta" i = bias.getD (fun _ => 0) i) :
    ∃ t, exec (fusedMathKernel "x" "gamma" "beta" "y" n stride epsilon).toAlgKernel s = some t ∧
      (∀ i : Fin n, t.readMem "y" (s.pid * stride + i) = affine x w bias i) ∧
      ∀ (r : RegionName) o, (r ≠ "y" ∨ ∀ i : Fin n, o ≠ s.pid * stride + i) → t.mem r o = s.mem r o := by
  obtain ⟨t, run, values, frame⟩ :=
    fused_region_run n stride hWord epsilon s x w (bias.getD (fun _ => 0)) hx hw hb
  refine ⟨t, run, ?_, frame⟩
  simpa [affine, normalized, center, mean, invStd, variance, TiledReduction.WelfordRec.twoPassMean,
    TiledReduction.WelfordRec.twoPassS, div_eq_mul_inv] using values

private def rowEntry {m} (r : Fin m) (s : BlockState) : BlockState :=
  {s with pids := fun ax => if ax = 0 then r.val else 0,
          numPids := fun ax => if ax = 0 then m else 1,
          regs := fun _ _ _ => none}

/-- A sequence of actual regional executions on the same memory, one per row. -/
noncomputable def runRows {m} (n : Nat) : List (Fin m) → BlockState → Option BlockState
  | [], s => some s
  | r :: tail, s => do
    let u ← exec (fusedMathKernel "x" "gamma" "beta" "y" n n epsilon).toAlgKernel (rowEntry r s)
    runRows n tail u

private theorem row_distinct {m n} {a b : Fin m} (ne : a ≠ b) (i j : Fin n) :
    a.val * n + i.val ≠ b.val * n + j.val := by
  have positive : 0 < n := Nat.zero_lt_of_lt i.isLt
  intro eq
  apply ne
  apply Fin.ext
  have h := congrArg (· / n) eq
  simpa [Nat.mul_comm _ n, Nat.mul_add_div positive, Nat.div_eq_of_lt i.isLt,
    Nat.div_eq_of_lt j.isLt] using h

private theorem rows_run {m n} (hWord : n < 2^64) (x : Fin m → Row n) (w : Row n)
    (bias : Option (Row n)) (order : List (Fin m)) (s : BlockState)
    (hx : ∀ (r : Fin m) (i : Fin n), s.readMem "x" (r * n + i) = x r i)
    (hw : ∀ i : Fin n, s.readMem "gamma" i = w i)
    (hb : ∀ i : Fin n, s.readMem "beta" i = bias.getD (fun _ => 0) i) :
    ∃ t, runRows n order s = some t ∧
      (∀ r ∈ order, ∀ i : Fin n, t.readMem "y" (r.val * n + i) = affine (x r) w bias i) ∧
      ∀ (reg : RegionName) o, (∀ r ∈ order, reg ≠ "y" ∨ ∀ i : Fin n, o ≠ r.val * n + i) →
        t.mem reg o = s.mem reg o := by
  induction order generalizing s with
  | nil => exact ⟨s, rfl, by simp, by simp⟩
  | cons r tail ih =>
    obtain ⟨u, run, vals, frame⟩ := optionalForward_run n n hWord (rowEntry r s)
      (x r) w bias (hx r) hw hb
    have prev (reg : RegionName) (hne : reg ≠ "y") (o : Nat) :
        u.readMem reg o = s.readMem reg o := by
      unfold BlockState.readMem
      rw [frame reg o (Or.inl hne)]
      rfl
    obtain ⟨t, more, out, saved⟩ := ih u
      (fun a i => (prev "x" (by decide) _).trans (hx a i))
      (fun i => (prev "gamma" (by decide) _).trans (hw i))
      (fun i => (prev "beta" (by decide) _).trans (hb i))
    refine ⟨t, by rw [runRows, run]; exact more, ?_, ?_⟩
    · intro a ha i
      by_cases later : a ∈ tail
      · exact out a later i
      · have eq := (List.mem_cons.mp ha).resolve_right later
        subst a
        have f := saved "y" (r.val * n + i) (fun b hb' => Or.inr
          (fun j => row_distinct (fun (e : r = b) => later (e.symm ▸ hb')) i j))
        calc
          _ = u.readMem "y" (r.val * n + i) := by simp only [BlockState.readMem, f]
          _ = _ := vals i
    · intro reg o apart
      exact (saved reg o (fun b h => apart b (List.mem_cons_of_mem _ h))).trans
        (frame reg o (apart r (List.mem_cons_self ..)))

/-- Every order covering the rows computes the same full output, with the shared
gamma/beta inputs and all other regions preserved. -/
theorem forwardGrid_correct {m n} (hWord : n < 2^64) (x : Fin m → Row n) (w : Row n)
    (bias : Option (Row n)) (order : List (Fin m)) (covers : ∀ r, r ∈ order) (s : BlockState)
    (hx : ∀ (r : Fin m) (i : Fin n), s.readMem "x" (r * n + i) = x r i)
    (hw : ∀ i : Fin n, s.readMem "gamma" i = w i)
    (hb : ∀ i : Fin n, s.readMem "beta" i = bias.getD (fun _ => 0) i) :
    ∃ t, runRows n order s = some t ∧
      (∀ (r : Fin m) (i : Fin n), t.readMem "y" (r * n + i) = affine (x r) w bias i) ∧
      ∀ (reg : RegionName) o, reg ≠ "y" → t.mem reg o = s.mem reg o := by
  obtain ⟨t, run, values, frame⟩ := rows_run hWord x w bias order s hx hw hb
  exact ⟨t, run, fun r => values r (covers r), fun reg o ne => frame reg o (fun _ _ => Or.inl ne)⟩

/-- The actual feature-block extent can exceed the logical width. -/
theorem maskedInputDerivative {n block} (hn : 0 < n) (covers : n ≤ block) (x w dy h : Row n)
    (bias : Option (Row n)) :
    HasDerivAt (fun t => ∑ i, dy i * maskedForward block (fun j => x j + t * h j) w bias i)
      (∑ i, maskedDX block x w dy i * h i) 0 := by
  simpa only [maskedForward_correct covers, maskedDX_correct covers] using
    inputGrad_correct hn x w dy h bias

end VeriTile.Bench.NanoGPT.LayerNorm
