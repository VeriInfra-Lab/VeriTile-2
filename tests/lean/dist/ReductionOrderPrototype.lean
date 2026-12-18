import VeriTile.Dist.Spec.AllReduce
import VeriTile.Dist.Event.Counter

/-! Unsigned prototypes for #17. These are explicit event traces, without a
reachability claim. A load names one operand in the all-reduce fixture. The
counter example compares the abstract counter fold, without a memory model
or a floating-point claim. -/

namespace VeriTile.Tests.ReductionOrderPrototype

open VeriTile.Dist

/-- A list needs both an initial value and a bracketing convention. The
left spine preserves that convention without associativity or commutativity. -/
theorem eval_left_spine {ι α : Type} [Zero α] [Add α] (f : ι → α)
    (seed : ReduceOrder ι) (xs : List ι) :
    (xs.foldl (fun t i => t.add (.input i)) seed).eval f =
      xs.foldl (fun acc i => acc + f i) (seed.eval f) := by
  induction xs generalizing seed with
  | nil => rfl
  | cons i xs ih => exact ih (.add seed (.input i))

section AllReduce

private def load (dst chunk src : Fin 2) : Agent × Event :=
  (.rank dst.val, .access .load ⟨.global src.val, "x", chunk.val⟩ .plain)

/-- Two one-cell chunks. Each destination reads its peer first on one
chunk and itself first on the other. -/
private def reads : Trace :=
  [load 0 0 1, load 1 0 0, load 0 1 0, load 1 1 1,
   load 0 1 1, load 1 1 0, load 1 0 1, load 0 0 0]

private def operands (tr : Trace) (dst chunk : Fin 2) : List (Fin 2) :=
  tr.filterMap fun (a, e) =>
    match e with
    | .access .load ⟨.global q, region, offset⟩ _ =>
      if a.rankOf = dst.val ∧ region = "x" ∧ offset = chunk.val then
        if h : q < 2 then some ⟨q, h⟩ else none
      else none
    | _ => none

private def chunkTree (dst chunk : Fin 2) : ReduceOrder (Fin 2) :=
  if dst = chunk then .add (.input 1) (.input 0)
  else .add (.input 0) (.input 1)

private theorem matches_reads : ∀ dst chunk,
    (chunkTree dst chunk).leaves = operands reads dst chunk := by decide

private theorem covers : ∀ dst chunk, (chunkTree dst chunk).Covers := by decide

/-- Coverage alone forgets which permutation was observed. -/
example (dst chunk) : (operands reads dst chunk).Perm (List.finRange 2) := by
  rw [← matches_reads]
  exact (ReduceOrder.covers_iff_perm_finRange _).mp (covers dst chunk)

example : operands reads 0 0 ≠ operands reads 0 1 := by decide
example : operands reads 0 0 ≠ operands reads 1 0 := by decide
example : ¬ (ReduceOrder.ofList (operands (load 0 0 1 :: reads) 0 0)).Covers := by decide
example : ¬ (ReduceOrder.ofList (operands reads.tail 0 0)).Covers := by decide

/-- The list fold and the two-input tree agree at every destination and
chunk for arbitrary real tensors. -/
theorem allReduce_comparison (x : RankTensor 2 (Fin 2)) (dst chunk : Fin 2) :
    (operands reads dst chunk).foldl (fun acc q => acc + x q chunk) 0 =
      allReduce chunkTree x dst chunk ∧
    allReduce chunkTree x dst chunk = ∑ q, x q chunk := by
  refine ⟨?_, allReduce_eq_sum_of_covers _ _ _ _ (covers dst chunk)⟩
  let fromReads := fun r c => ReduceOrder.ofList (operands reads r c)
  have same : allReduce fromReads x = allReduce chunkTree x := by
    apply allReduce_eq_of_leaves_perm
    intro r c
    unfold fromReads
    simpa only [ReduceOrder.leaves_ofList, matches_reads] using
      (List.Perm.refl (operands reads r c))
  rw [← same]
  exact (eval_left_spine (fun q => x q chunk) .zero (operands reads dst chunk)).symm

end AllReduce

section Atomic

private def counter : Counter := .word ⟨.global 0, "count", 0⟩

private def write (actor : Rank) (c : Counter) (op : SignalOp) (n : Nat) : Agent × Event :=
  (.rank actor, .bump ⟨c, op, n, .atomic .sys .relaxed⟩)

private def updates : Trace :=
  [write 1 counter .add 4, write 0 (.word ⟨.global 0, "other", 0⟩) .set 99,
   write 0 counter .add 5]

/-- Each rank contributes once here. A SET on this counter invalidates
the additive interpretation of the trace. -/
private def adds : Trace → Option (List (Agent × Nat))
  | [] => some []
  | (actor, e) :: tr =>
    match e.bump? with
    | some b =>
      if b.counter = counter then
        match b.op with
        | .add => (adds tr).map ((actor, b.amount) :: ·)
        | .set => none
      else adds tr
    | none => adds tr

private def order : List (Agent × Nat) := [(.rank 1, 4), (.rank 0, 5)]

example : order.Perm [(.rank 0, 5), (.rank 1, 4)] := List.Perm.swap _ _ []
example : adds (write 1 counter .set 4 :: updates) = none := by decide

/-- The old memory value occupies its own leaf, distinct from either ADD. -/
private def atomicTree : ReduceOrder (Option (Agent × Nat)) :=
  .add (.add (.input none) (.input (some (.rank 1, 4)))) (.input (some (.rank 0, 5)))

private def value (old : Nat) (leaf : Option (Agent × Nat)) : Nat :=
  match leaf with
  | none => old
  | some (_, n) => n

example : atomicTree = (order.map some).foldl
    (fun t i => t.add (.input i)) (.input none) := rfl

theorem counter_comparison (old : Nat) :
    adds updates = some order ∧
    order.foldl (fun acc x => acc + x.2) old = atomicTree.eval (value old) ∧
    atomicTree.eval (value old) = Counter.value (fun _ => old) updates counter :=
  ⟨rfl, rfl, rfl⟩

example : Counter.value (fun _ => 7) updates counter = 16 := by decide
example : order.foldl (fun acc x => acc + x.2) 0 ≠
    Counter.value (fun _ => 7) updates counter := by decide

/-- Same ordered leaves and same exact result, wrong atomic bracketing. -/
private def regrouped : ReduceOrder (Option (Agent × Nat)) :=
  .add (.input none) (.add (.input (some (.rank 1, 4))) (.input (some (.rank 0, 5))))

example (old : Nat) : atomicTree.leaves = regrouped.leaves ∧
    atomicTree.eval (value old) = regrouped.eval (value old) ∧ atomicTree ≠ regrouped := by
  refine ⟨rfl, Nat.add_assoc old 4 5, ?_⟩
  intro h
  cases h

end Atomic

end VeriTile.Tests.ReductionOrderPrototype
