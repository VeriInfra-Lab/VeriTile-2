import bench.dist.tutorials.T06.FinalRead
import bench.dist.tutorials.T05.Proofs.SourceWords
import tests.lean.dist.Tutorial06Order

namespace VeriTile.Bench.T06.FinalOutput
open VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Bench.T05.BF16 VeriTile.Tests.T06Order

/-- Each node seeds its accumulator with the successor of the destination's
local rank. The final reader then starts at the successor of its node. -/
def nodeFold {nodes locals : Nat} {α : Type} [Zero α] [Add α]
    (get : Fin (nodes * locals) → α) (dst : Fin (nodes * locals)) (node : Fin nodes) : α :=
  foldValues (fun l => get (finProdFinEquiv (node,l))) (senders (finProdFinEquiv.symm dst).2)

def nodeWord {nodes locals : Nat} (word : Fin (nodes * locals) → Word)
    (dst : Fin (nodes * locals)) (node : Fin nodes) : Word :=
  addWords ((senders (finProdFinEquiv.symm dst).2).map (fun l => word (finProdFinEquiv (node,l))))

/-- The ordered BF16 computation equals the source's signed S7 tree at a
single destination coordinate. Both the local and inter-node rounds have an
explicit exact-prefix premise. This arithmetic fact assumes no placement. -/
theorem hierarchical_exact {nodes locals : Nat} (dst : Fin (nodes * locals))
    (word : Fin (nodes * locals) → Word) (value : Fin (nodes * locals) → Rat)
    (finite : ∀ r, (word r).toRat? = some (value r))
    (localExact : ∀ (node : Fin nodes), ExactOrder
      ((senders (finProdFinEquiv.symm dst).2).map (fun l => value (finProdFinEquiv (node,l)))))
    (nodeExact : ExactOrder ((senders (finProdFinEquiv.symm dst).1).map (nodeFold value dst))) :
    (addWords ((senders (finProdFinEquiv.symm dst).1).map (nodeWord word dst))).toRat? =
      some ((order dst).eval value) := by
  rw [sourceFold]
  exact words_exact _ (nodeFold value dst) _ (fun node =>
    words_exact _ _ _ (fun l => finite (finProdFinEquiv (node,l))) (localExact node)) nodeExact

#axiomsClean hierarchical_exact

private theorem cast_tree {α : Type} (tree : ReduceOrder α) (value : α → Rat) :
    ((tree.eval value : Rat) : ℝ) = tree.eval (fun r => (value r : ℝ)) := by
  induction tree with
  | zero => simp [ReduceOrder.eval]
  | input => rfl
  | add a b ha hb => simp [ReduceOrder.eval,ha,hb]

/-- Exact BF16 readback for the signed reduce-scatter cell of any physical
destination rank, keeping the order of both host-selected reductions. -/
theorem hierarchical_s7 {nodes locals rows : Nat} {ι : Type} (dst : Fin (nodes*locals))
    (i : Fin rows) (j : ι) (x : RankTensor (nodes*locals) (Fin ((nodes*locals)*rows) × ι))
    (word : Fin (nodes*locals) → Word) (value : Fin (nodes*locals) → Rat)
    (finite : ∀ r, (word r).toRat? = some (value r))
    (inputs : ∀ r, (value r : ℝ) = x r (finProdFinEquiv (dst,i),j))
    (localExact : ∀ (node : Fin nodes), ExactOrder
      ((senders (finProdFinEquiv.symm dst).2).map (fun l => value (finProdFinEquiv (node,l)))))
    (nodeExact : ExactOrder ((senders (finProdFinEquiv.symm dst).1).map (nodeFold value dst))) :
    ((addWords ((senders (finProdFinEquiv.symm dst).1).map (nodeWord word dst))).toRat?).map
      (fun v : Rat => (v : ℝ)) = some (reduceScatter (fun r _ => order r) x dst (i,j)) := by
  rw [hierarchical_exact dst word value finite localExact nodeExact]
  simp only [Option.map_some, reduceScatter, cast_tree, inputs]

#axiomsClean hierarchical_s7

reflect_kernel FinalRead.kernel_ring_reduce_non_tma

/-- The actual free-scalar K14 quotation and the bound-descriptor K13
quotation have the same interpreter/structural relation for arbitrary words,
state, geometry and PID. The caller sets K14's two runtime scalar registers. -/
theorem quoted_execution (tma : Bool) (rows cols node nodes blockRows blockCols flatWidth : Nat)
    (s : State (Option Word)) :
    let body := if tma then T05.ringAt.mirror "p2p" "output" rows cols node nodes blockRows blockCols
      else FinalRead.kernel_ring_reduce_non_tma.mirror "p2p" "output" nodes flatWidth
    let kernel := if tma then T05.ringAt "p2p" "output" rows cols node nodes blockRows blockCols
      else FinalRead.kernel_ring_reduce_non_tma "p2p" "output" nodes flatWidth
    (interp (FPValue.partialAlgebra .bf16) body s).map State.lift =
      FP.Structural.exec (FPValue.partialAlgebra .bf16).lift kernel s.lift := by
  cases tma
  · change (interp _ (FinalRead.kernel_ring_reduce_non_tma.mirror "p2p" "output" nodes flatWidth) s).map State.lift =
      FP.Structural.exec _ (FinalRead.kernel_ring_reduce_non_tma "p2p" "output" nodes flatWidth) s.lift
    rw [interp_eq_structural_exec,FinalRead.kernel_ring_reduce_non_tma.toReal_mirror]
  · exact sourceExecution _ _ _ _ _ _ _ _ s

#axiomsClean quoted_execution

/-- The one-word T06 handoff to PE 3 binds both scalar arguments of K14.
K13 uses the corresponding bound descriptor and its default 256×64 tile.
The input and output addresses agree with the rank-local K12 layout. -/
def finalWords (tma : Bool) (remote own : Word) : Option (Option Rat × Option Rat) := do
  let init : State (Option Word) := {
    init := fun reg i => .mk .bf16 (some (if reg == "p2p" then
      if i == 0 then remote else if i == 1 then own else FP.Value.zero .bf16
      else FP.round .bf16 .ieeeValue 19))
    pids := fun _ => 0, numPids := fun _ => if tma then 1 else 16
    undef := fun d _ _ => FP.Structural.defaultValue d }
  let s := (init.setReg "elems_per_rank" .int [] (fun _ => 1)).setReg "begin_idx" .int [] (fun _ => 1)
  let body := if tma then T05.ringAt.mirror "p2p" "output" 1 1 1 2 256 64 else FinalRead.kernel_ring_reduce_non_tma.mirror "p2p" "output" 2 32768
  let final ← interp (FPValue.partialAlgebra .bf16) body s
  return (((final.read "output" 0).read .bf16).bind FP.Value.toRat?,
    ((final.read "output" 1).read .bf16).bind FP.Value.toRat?)

private def input (rank : Fin 4) : Rat := (rank.val + 1 : Nat)
private def inputWord (rank : Fin 4) := FP.round .bf16 .ieeeValue (input rank)
private abbrev dst : Fin (2*2) := 3

/-- Four nonzero ranks contribute 1, 2, 3 and 4. PE 3 reads node words 3
and 7, in that order. All three intermediate sums are BF16-exact. -/
theorem four_rank_exact :
    (nodeWord inputWord dst 0).toRat? = some 3 ∧
    (nodeWord inputWord dst 1).toRat? = some 7 ∧
    (addWords ((senders (finProdFinEquiv.symm dst).1).map (nodeWord inputWord dst))).toRat? =
      some ((order dst).eval input) ∧ (order dst).eval input = 10 := by
  refine ⟨by decide +kernel,by decide +kernel,?_,by decide +kernel⟩
  apply hierarchical_exact
  · intro r; fin_cases r <;> decide +kernel
  · intro r; fin_cases r <;> constructor
    all_goals first | trivial | (intro z; cases z <;> decide +kernel)
  · constructor
    · intro z; cases z <;> decide +kernel
    · trivial

#axiomsClean four_rank_exact

#guard finalWords Bool.true (nodeWord inputWord dst 0) (nodeWord inputWord dst 1) == some (some 10,some 19)
#guard finalWords Bool.false (nodeWord inputWord dst 0) (nodeWord inputWord dst 1) == some (some 10,some 19)
#guard finalWords Bool.true (FP.Value.zero .bf16) (nodeWord inputWord dst 1) == some (some 7,some 19)
#guard finalWords Bool.false (FP.Value.zero .bf16) (nodeWord inputWord dst 1) == some (some 7,some 19)
/-- Omitting inner exactness can change the hierarchical result. BF16 rounds
the first node's 256 + 1 to 256; the signed tree over rationals returns 2. -/
private def cancellation (r : Fin 4) : Rat := if r = 0 then 256 else if r = 2 then -256 else 1

theorem inexact_node :
    ¬ ExactOrder ((senders (1 : Fin 2)).map (fun l => cancellation (finProdFinEquiv ((0 : Fin 2),l)))) ∧
    (addWords ((senders (1 : Fin 2)).map (nodeWord (fun r => FP.round .bf16 .ieeeValue (cancellation r)) dst))).toRat? =
      some 1 ∧ (order dst).eval cancellation = 2 := by
  refine ⟨?_,by decide +kernel,by decide +kernel⟩
  exact fun h => by have a := h.1 Bool.false; revert a; decide +kernel

#axiomsClean inexact_node
end VeriTile.Bench.T06.FinalOutput
