import VeriTile.TileLang
import VeriTile.TileLang.Parallel
import VeriTile.TileLang.ParallelGrouped
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! A5.7 (#101) `T.Parallel` non-interference. An element-wise loop discharges
the obligation with `cellwise_obligation` and `decide`; a loop writing one
shared cell from every iteration fails it, and two of its orders end in
different states. -/
namespace TileLangParallelTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Parallel

private def fixture : Program := tilelang {
  @tilelang.jit def loops(n): {
    @T.prim_func def main(A: T.Tensor([4], T.int32), B: T.Tensor([4], T.int32),
        C: T.Tensor([1], T.int32)): {
      with T.Kernel(1, threads=128) as bx: {
        for i in T.Parallel(4): { B[i] = A[i] };
        for i in T.Parallel(4): { C[0] = A[i] }
      }
    }; return main
  }
}

private def hooks : List (Option ParallelObligation) :=
  match fixture.loops with | .ok ls => ls.map (·.parallelObligation?) | .error _ => []

private def int (n : Nat) : Value := .integer n
private def range4 : List LoopRange := [⟨`i, int 0, int 4, int 1⟩]
private def elementwise : ParallelObligation :=
  ⟨range4, [.assign (.index `B [.atIndex (.ident `i)]) (.index `A [.atIndex (.ident `i)])]⟩
private def shared : ParallelObligation :=
  ⟨range4, [.assign (.index `C [.atIndex (int 0)]) (.index `A [.atIndex (.ident `i)])]⟩

#guard fixture.accepted
-- The two quoted loops carry exactly these hooks.
#guard hooks == [some elementwise, some shared]
#guard elementwise.iterations == some [[0], [1], [2], [3]]
#guard (ParallelObligation.mk [⟨`i, int 0, int 2, int 1⟩, ⟨`j, int 0, int 3, int 1⟩] []).iterations ==
  some [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]
-- A symbolic extent has no literal iteration space.
#guard (ParallelObligation.mk [⟨`i, int 0, .ident `n, int 1⟩] []).iterations == none

/-! Meanings: tensor `X` is global region `X` of rank 0; element `i` is its cell `i`. -/

private def cell (x : String) (i : Nat) : Addr := ⟨.global 0, ⟨x⟩, i⟩
private def cta : Cta := ⟨0, [0]⟩
/-- `T` threads, iteration `i` on thread `i % T`. -/
private def thread (T : Nat) (is : List Nat) : Agent := .thread cta 0 (is.headD 0 % T)
private def copy (a : Agent) (is : List Nat) : Segment := cellMap a (cell "A" (is.headD 0)) (cell "B" (is.headD 0)) id
private def gather (a : Agent) (is : List Nat) : Segment := cellMap a (cell "A" (is.headD 0)) (cell "C" 0) id

private theorem elementwise_iterations : elementwise.iterations = some [[0], [1], [2], [3]] := by decide

/-- The element-wise loop meets the obligation for every thread count and
starting state; the side conditions are closed by `decide`. -/
theorem elementwise_holds (T : Nat) (σ : DistState) :
    elementwise.Holds (fun is => copy (thread T is) is) σ :=
  ⟨_, elementwise_iterations, cellwise_obligation _ _ _ _ σ (by decide)
    (fun _ _ => ⟨cta, rfl⟩) (fun _ _ => ViewName.visible_global _ _ _ _) (by decide)⟩

/-- Witness: two threads running the iterations in reverse order reach the
sequential meaning of the CTA running them in source order. -/
theorem elementwise_reversed (σ : DistState) :
    runAll ([[3], [2], [1], [0]].map fun is => copy (thread 2 is) is) σ =
      runAll ([[0], [1], [2], [3]].map (copy (.cta cta))) σ := by
  obtain ⟨idx, hidx, h⟩ := ParallelObligation.parallel_eq_sequential elementwise copy (thread 2)
    (.cta cta) (elementwise_holds 2 σ)
  rw [elementwise_iterations, Option.some.injEq] at hidx
  subst hidx
  exact h (fun _ _ => rfl) _ (by decide)

/-- And that result is the element-wise copy: `B[i]` holds the old `A[i]`. -/
theorem elementwise_copies (σ : DistState) (i : Fin 4) :
    (runAll ([[3], [2], [1], [0]].map fun is => copy (thread 2 is) is) σ).map
        (·.cell (cell "B" i)) = some (σ.cell (cell "A" i)) := by
  fin_cases i <;> simp [runAll, copy, cellMap, cell, DistState.putCell, Function.update]

#axiomsClean elementwise_holds
#axiomsClean elementwise_reversed
#axiomsClean elementwise_copies
#axiomsClean VeriTile.TileLang.Parallel.runAll_perm
#axiomsClean VeriTile.TileLang.Parallel.runAll_threads
#axiomsClean VeriTile.TileLang.Parallel.cellwise_obligation
#axiomsClean VeriTile.TileLang.ParallelObligation.parallel_eq_sequential
#print_trust_assumptions VeriTile.TileLang.ParallelObligation.parallel_eq_sequential
#print_trust_assumptions elementwise_reversed

/-! Negative example: every iteration writes `C[0]`. -/

/-- The shared-cell loop fails the obligation in every state, for every
thread count. -/
theorem shared_fails (T : Nat) (σ : DistState) :
    ¬ shared.Holds (fun is => gather (thread T is) is) σ := by
  rintro ⟨idx, hidx, h⟩
  have e : shared.iterations = some [[0], [1], [2], [3]] := by decide
  rw [e, Option.some.injEq] at hidx
  subst hidx
  have hd := h.apart [0] (by decide) [1] (by decide) (by decide)
  simp [gather, cellMap, cell] at hd

private def v (n : Int) : VeriTile.Triton.MemCell := ⟨.int, n⟩
private def σ₀ : DistState := ((DistState.single default).putCell (cell "A" 0) (v 0)).putCell (cell "A" 1) (v 1)

/-- Without the obligation the theorem's conclusion fails: on the shared-cell
loop the two orders of iterations 0 and 1 end with different values in `C[0]`. -/
theorem shared_order_matters :
    runAll ([[0], [1]].map fun is => gather (thread 2 is) is) σ₀ ≠
      runAll ([[1], [0]].map fun is => gather (thread 2 is) is) σ₀ := by
  intro h
  have hc := congrArg (fun o => o.map (·.cell (cell "C" 0))) h
  simp [runAll, gather, cellMap, cell, σ₀, v, DistState.putCell, Function.update] at hc

#axiomsClean shared_fails
#axiomsClean shared_order_matters

/-! Grouped thread segments (#1553): each of the two threads runs its assigned
iterations of the quoted `elementwise` loop sequentially as one `groupSegment`. -/

private def t0Agent : Agent := .thread cta 0 0
private def t1Agent : Agent := .thread cta 0 1
private def t0Group : Agent × List (List Nat) := (t0Agent, [[0], [2]])
private def t1Group : Agent × List (List Nat) := (t1Agent, [[1], [3]])
private def t0Seg : Segment := groupSegment t0Agent copy [[0], [2]]
private def t1Seg : Segment := groupSegment t1Agent copy [[1], [3]]

/-- Unsigned (#1553). Thread 0 running iterations `[[0], [2]]` as one grouped
segment has sound footprints. -/
theorem elementwise_t0Seg_footprintSound : t0Seg.FootprintSound :=
  groupSegment_footprintSound (fun _ _ => rfl) fun σ =>
    cellwise_obligation (idx := [[0], [2]]) (fun _ => t0Agent)
      (fun is : List Nat => cell "A" (is.headD 0)) (fun is : List Nat => cell "B" (is.headD 0))
      (fun _ => id) σ (by decide)
      (fun _ _ => ⟨cta, rfl⟩) (fun _ _ => ViewName.visible_global _ _ _ _) (by decide)

/-- Unsigned (#1553). Thread 1 running iterations `[[1], [3]]` as one grouped
segment has sound footprints. -/
theorem elementwise_t1Seg_footprintSound : t1Seg.FootprintSound :=
  groupSegment_footprintSound (fun _ _ => rfl) fun σ =>
    cellwise_obligation (idx := [[1], [3]]) (fun _ => t1Agent)
      (fun is : List Nat => cell "A" (is.headD 0)) (fun is : List Nat => cell "B" (is.headD 0))
      (fun _ => id) σ (by decide)
      (fun _ _ => ⟨cta, rfl⟩) (fun _ _ => ViewName.visible_global _ _ _ _) (by decide)

/-- Unsigned (#1553). The two grouped thread segments themselves satisfy
`Parallel.Obligation`. -/
theorem elementwise_grouped_obligation (σ : DistState) :
    Obligation (fun g => groupSegment g.1 copy g.2) [t0Group, t1Group] σ :=
  grouped_obligation (idx := [[0], [1], [2], [3]]) copy (thread 2) σ (by decide)
    (fun _ _ _ _ => rfl) (by decide) (by decide)
    (fun τ => cellwise_obligation (idx := [[0], [1], [2], [3]]) (thread 2)
      (fun is : List Nat => cell "A" (is.headD 0)) (fun is : List Nat => cell "B" (is.headD 0))
      (fun _ => id) τ (by decide)
      (fun _ _ => ⟨cta, rfl⟩) (fun _ _ => ViewName.visible_global _ _ _ _) (by decide))
    (fun _ _ _ _ _ => Or.inr ⟨fun _ _ => cellMap_keepsLocal _ _ _ _,
      fun _ _ => cellMap_keepsLocal _ _ _ _⟩)

/-- Unsigned (#1553). Running thread 0's grouped segment then thread 1's grouped
segment equals the sequential CTA meaning of the quoted `elementwise` loop. -/
theorem elementwise_grouped_t0_t1 (σ : DistState) :
    runAll [t0Seg, t1Seg] σ = runAll ([[0], [1], [2], [3]].map (copy (.cta cta))) σ := by
  obtain ⟨idx, hidx, h⟩ := ParallelObligation.grouped_parallel_eq_sequential elementwise copy
    (thread 2) (.cta cta) (elementwise_holds 2 σ)
  rw [elementwise_iterations, Option.some.injEq] at hidx
  subst hidx
  exact h (fun _ _ => rfl) [t0Group, t1Group] (by decide) (by decide) [t0Group, t1Group] (by decide)

/-- Unsigned (#1553). Running thread 1's grouped segment then thread 0's grouped
segment equals the sequential CTA meaning of the quoted `elementwise` loop. -/
theorem elementwise_grouped_t1_t0 (σ : DistState) :
    runAll [t1Seg, t0Seg] σ = runAll ([[0], [1], [2], [3]].map (copy (.cta cta))) σ := by
  obtain ⟨idx, hidx, h⟩ := ParallelObligation.grouped_parallel_eq_sequential elementwise copy
    (thread 2) (.cta cta) (elementwise_holds 2 σ)
  rw [elementwise_iterations, Option.some.injEq] at hidx
  subst hidx
  exact h (fun _ _ => rfl) [t0Group, t1Group] (by decide) (by decide) [t1Group, t0Group] (by decide)

/-- Unsigned (#1553). Running `[t0Seg, t1Seg]` reaches the element-wise copy:
`B[i]` holds the old `A[i]` for every `i : Fin 4`. -/
theorem elementwise_grouped_t0_t1_copies (σ : DistState) (i : Fin 4) :
    (runAll [t0Seg, t1Seg] σ).map (·.cell (cell "B" i)) = some (σ.cell (cell "A" i)) := by
  rw [elementwise_grouped_t0_t1, ← elementwise_reversed]
  exact elementwise_copies σ i

/-- Unsigned (#1553). Running `[t1Seg, t0Seg]` reaches the element-wise copy:
`B[i]` holds the old `A[i]` for every `i : Fin 4`. -/
theorem elementwise_grouped_t1_t0_copies (σ : DistState) (i : Fin 4) :
    (runAll [t1Seg, t0Seg] σ).map (·.cell (cell "B" i)) = some (σ.cell (cell "A" i)) := by
  rw [elementwise_grouped_t1_t0, ← elementwise_reversed]
  exact elementwise_copies σ i

#axiomsClean elementwise_t0Seg_footprintSound
#axiomsClean elementwise_t1Seg_footprintSound
#axiomsClean elementwise_grouped_obligation
#axiomsClean elementwise_grouped_t0_t1
#axiomsClean elementwise_grouped_t1_t0
#axiomsClean elementwise_grouped_t0_t1_copies
#axiomsClean elementwise_grouped_t1_t0_copies
#axiomsClean VeriTile.TileLang.Parallel.groupSegment_run
#axiomsClean VeriTile.TileLang.Parallel.runAll_append
#axiomsClean VeriTile.TileLang.Parallel.runAll_groupSegments
#axiomsClean VeriTile.TileLang.Parallel.groupSegment_keepsLocal
#axiomsClean VeriTile.TileLang.Parallel.groupSegment_footprintSound
#axiomsClean VeriTile.TileLang.Parallel.grouped_obligation
#axiomsClean VeriTile.TileLang.Parallel.runAll_grouped_threads
#axiomsClean VeriTile.TileLang.ParallelObligation.grouped_parallel_eq_sequential
#print_trust_assumptions VeriTile.TileLang.Parallel.groupSegment_footprintSound
#print_trust_assumptions VeriTile.TileLang.Parallel.runAll_grouped_threads
#print_trust_assumptions VeriTile.TileLang.ParallelObligation.grouped_parallel_eq_sequential
#print_trust_assumptions elementwise_grouped_t0_t1
#print_trust_assumptions elementwise_grouped_t1_t0

end TileLangParallelTests
