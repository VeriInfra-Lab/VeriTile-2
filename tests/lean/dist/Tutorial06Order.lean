-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/06-inter-node-reduce-scatter.py:349-354,405-406; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/reduce_scatter.py:639-662,666-706
-- Licence: MIT
-- Changes: transcribed to Lean; express the local-then-inter-node cyclic reductions over real values
import tests.lean.dist.Tutorial05K10

namespace VeriTile.Tests.T06Order
open VeriTile.Dist VeriTile.Tests.T05Pilot
open scoped BigOperators

/-- Replace each node input of the outer tree with that node's local tree.
The original seed and every subsequent left addition are preserved. -/
private def substitute {α β : Type} (leaf : α → ReduceOrder β) : ReduceOrder α → ReduceOrder β
  | .zero => .zero
  | .input i => leaf i
  | .add a b => .add (substitute leaf a) (substitute leaf b)

private theorem eval_substitute {α β γ : Type} [Zero γ] [Add γ] (get : β → γ)
    (leaf : α → ReduceOrder β) (tree : ReduceOrder α) :
    (substitute leaf tree).eval get = tree.eval (fun i => (leaf i).eval get) := by
  induction tree <;> simp [substitute,ReduceOrder.eval, *]

/-- At T06:349 the inner begin index is the destination's local rank. At
T06:406 the outer begin index is its node. Both pinned implementations load
the successor first, then add successive cyclic operands to the left. -/
def order {nodes locals : Nat} (r : Fin (nodes * locals)) : ReduceOrder (Fin (nodes * locals)) :=
  let (node,loc) := (@finProdFinEquiv nodes locals).symm r
  substitute (fun senderNode =>
      substitute (fun senderLocal => .input (finProdFinEquiv (senderNode,senderLocal)))
        (shapeOrder (senders loc)))
    (shapeOrder (senders node))

/-- The syntax tree in the signed S7 interface computes the nested source
fold even when addition is not commutative or associative. -/
theorem sourceFold {nodes locals : Nat} {α : Type} [Zero α] [Add α]
    (r : Fin (nodes * locals)) (get : Fin (nodes * locals) → α) :
    (order r).eval get =
      foldValues (fun (node : Fin nodes) => foldValues (fun (loc : Fin locals) => get (finProdFinEquiv (node,loc)))
        (senders ((@finProdFinEquiv nodes locals).symm r).2)) (senders ((@finProdFinEquiv nodes locals).symm r).1) := by
  simp only [order,eval_substitute,order_eval,ReduceOrder.eval]
  rfl

/-- For real values each cyclic fold covers its rank domain exactly once.
Compose them using the physical numbering node * local_world_size + local_rank. -/
theorem allSources {nodes locals : Nat} (r : Fin (nodes * locals)) (get : Fin (nodes * locals) → ℝ) :
    (order r).eval get = ∑ q, get q := by
  simp only [order,eval_substitute,ReduceOrder.eval]
  rw [ReduceOrder.eval_eq_sum_of_covers _ (source_covers _)]
  simp_rw [ReduceOrder.eval_eq_sum_of_covers _ (source_covers _)]
  rw [← Fintype.sum_prod_type (fun q : Fin nodes × Fin locals => get (finProdFinEquiv q))]
  exact finProdFinEquiv.sum_comp get

/-- The signed reduce-scatter output on its own destination chunk, for every
rank, row and column. Physical readiness of these input values and BF16
correspondence are separate launch and numerical obligations. -/
theorem reduceScatterCell {nodes locals rows : Nat} {ι : Type}
    (r : Fin (nodes * locals)) (i : Fin rows) (j : ι)
    (x : RankTensor (nodes * locals) (Fin ((nodes * locals) * rows) × ι)) :
    reduceScatter (fun q _ => order q) x r (i,j) =
      ∑ q, x q (finProdFinEquiv (r,i),j) :=
  allSources r _

/-- Four real source lanes, destination global rank 1 (node 0, local 1).
Both independent rotations and the two addition levels are visible. -/
theorem fourRankTree :
    order (nodes := 2) (locals := 2) 1 =
      .add (.add (.input 2) (.input 3)) (.add (.input 0) (.input 1)) := rfl

#print axioms sourceFold
#print axioms allSources
#print axioms reduceScatterCell
#print axioms fourRankTree
end VeriTile.Tests.T06Order
