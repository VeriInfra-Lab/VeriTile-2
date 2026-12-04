import bench.dist.tutorials.T06.Correct

/-! Physical K12 input and final-reader placement at all four destinations of
the two-node, one-word-per-rank T06 launch. -/
namespace VeriTile.Bench.T06.Placement
open VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Bench.T05.BF16 VeriTile.Tests.T06Order
open WorldBarrier FinalOutput

abbrev InputWords := Fin 4 → Fin 4 → Word

def node (r : Fin 4) : Fin 2 := (@finProdFinEquiv 2 2).symm r |>.1

def slot (dst : Fin 4) (fromNode : Fin 2) : Addr := ⟨.global dst,"p2p",fromNode⟩

def partialWord (input : InputWords) (dst : Fin 4) (fromNode : Fin 2) : Word :=
  nodeWord (locals := 2) (fun src => input src dst) dst fromNode

/-- The two physical postconditions supplied by the local reductions. The
remote-directed slice of the sender's rs buffer belongs to its peer's output
coordinate. The local copy retains the sender's own output coordinate.
The pinned host issues this rank’s K12 at T06:366 before its local copy at
T06:358–363 in the last iteration. Placing the copy first relies on disjoint
footprints; the source-order commutation proof remains open under #160.
Other memory and the initial remote slots are arbitrary. -/
structure LocalReady (input : InputWords) (mem : DistState) : Prop where
  remote (src : Fin 4) :
    readBF16 (mem.cell (srcOf src)) = some (partialWord input (peer src) (node src))
  localCopy (dst : Fin 4) :
    readBF16 (mem.cell (slot dst (node dst))) = some (partialWord input dst (node dst))

/-- On every complete execution of the four-rank K12/barrier phase the two
physical slots on every PE contain the correct node sums for that PE. -/
theorem completed_slots {w : CellWrites} {input : InputWords} {mem : DistState}
    (ready : LocalReady input mem) {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial mem) cs f) (done_ : Complete f)
    (dst : Fin 4) (fromNode : Fin 2) :
    readBF16 (f.mem.cell (slot dst fromNode)) = some (partialWord input dst fromNode) := by
  obtain ⟨copied,framed⟩ := all_completed_values run done_
  by_cases same : fromNode = node dst
  · subst fromNode
    rw [framed _ (by intro src; fin_cases dst <;> fin_cases src <;> decide)]
    exact ready.localCopy dst
  · have other : node (peer dst) = fromNode := by
      fin_cases dst <;> fin_cases fromNode <;> first | rfl | exact (same rfl).elim
    have twice : peer (peer dst) = dst := by fin_cases dst <;> rfl
    have address : slot dst fromNode = dstOf (peer dst) := by
      rw [←other]; fin_cases dst <;> rfl
    rw [address,copied,←other,← twice]
    simpa only [twice] using ready.remote (peer dst)

private theorem read_list (mem : DistState) (input : InputWords) (dst : Fin 4)
    (reads : ∀ n, readBF16 (mem.cell (slot dst n)) = some (partialWord input dst n))
    (ns : List (Fin 2)) :
    ns.mapM (fun n => readBF16 (mem.cell (slot dst n))) = some (ns.map (partialWord input dst)) := by
  induction ns with
  | nil => rfl
  | cons n ns ih => rw [List.mapM_cons,reads n,ih]; rfl

/-- Read the two node slots of an actual phase end-state in the order used
by the final T06 reduction. The computation uses BF16 addition. -/
def foldedSlots (mem : DistState) (dst : Fin 4) : Option Word := do
  let words ← (senders (node dst)).mapM (fun n => readBF16 (mem.cell (slot dst n)))
  return addWords words

/-- At each destination the physical read-and-fold uses that destination’s
own column of the source matrix. No finiteness or exactness is needed for
this equality of BF16 words. -/
theorem completed_fold {w : CellWrites} {input : InputWords} {mem : DistState}
    (ready : LocalReady input mem) {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial mem) cs f) (done_ : Complete f)
    (dst : Fin 4) :
    foldedSlots f.mem dst = some (addWords ((senders (node dst)).map (partialWord input dst))) := by
  unfold foldedSlots
  rw [read_list f.mem input dst (completed_slots ready run done_ dst)]
  rfl

/-- The physically available BF16 fold at every destination agrees with its
signed S7 output coordinate. The caller provides both levels of exact-prefix
evidence and the local reduction postconditions. This is the numerical
boundary for the final quoted kernel, before its output store. -/
theorem completed_slots_s7 {w : CellWrites} {input : InputWords} {mem : DistState}
    (ready : LocalReady input mem) {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial mem) cs f) (done_ : Complete f)
    (dst : Fin 4) (v : Fin 4 → Rat) (x : RankTensor 4 (Fin (4*1) × Unit))
    (finite : ∀ src, (input src dst).toRat? = some (v src))
    (inputs : ∀ src, (v src : ℝ) = x src (finProdFinEquiv (dst,(0 : Fin 1)),()))
    (localExact : ∀ n : Fin 2, ExactOrder
      ((senders ((@finProdFinEquiv 2 2).symm dst).2).map (fun l => v (finProdFinEquiv (n,l)))))
    (nodeExact : ExactOrder ((senders (node dst)).map (nodeFold (locals := 2) v dst))) :
    (((foldedSlots f.mem dst).bind FP.Value.toRat?).map (fun q : Rat => (q : ℝ))) =
      some (reduceScatter (fun r _ => @order 2 2 r) x dst ((0 : Fin 1),())) := by
  rw [completed_fold ready run done_ dst]
  exact hierarchical_s7 (nodes := 2) (locals := 2) dst 0 () x (fun src => input src dst) v finite inputs localExact nodeExact

#axiomsClean completed_slots
#axiomsClean completed_fold
#axiomsClean completed_slots_s7
#print_trust_assumptions completed_slots_s7
end VeriTile.Bench.T06.Placement
