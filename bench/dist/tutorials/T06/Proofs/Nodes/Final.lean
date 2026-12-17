import bench.dist.tutorials.T06.Proofs.Nodes.Geometry
import bench.dist.tutorials.T06.Proofs.ShardReaders
import bench.dist.tutorials.T06.Proofs.FinalOutput
import bench.dist.tutorials.T05.Correct

/-! Compose K10's local word postconditions with the K13/K14 source-order
fold over all N node slices at a destination. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Interp VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.T05Pilot (Coordinate outputSlot finiteCell senders)
open VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06.ShardReaders (index)
open VeriTile.Tests.T06Order (order)
open private cast_tree from bench.dist.tutorials.T06.Proofs.FinalOutput

noncomputable section
variable {N L rows cols : Nat}

/-- Global inputs indexed by source rank, destination rank and shard coordinate. -/
abbrev GlobalWords (N L rows cols : Nat) :=
  Fin (N*L) → Fin (N*L) → Coordinate rows cols → Word

abbrev GlobalValues (N L rows cols : Nat) :=
  Fin (N*L) → Fin (N*L) → Coordinate rows cols → Rat

/-- The local call at source node n reduces the L destination shards of node t. -/
def intraNodeSlice (x : GlobalWords N L rows cols) (n t : Fin N) :
    Fin L → Fin (L * rows) × Fin cols → Word :=
  fun k ij =>
    let (dst, row) := (@finProdFinEquiv L rows).symm ij.1
    x (rankAt n k) (rankAt t dst) (row, ij.2)

def tensor (value : GlobalValues N L rows cols) :
    RankTensor (N*L) (Fin ((N*L) * rows) × Fin cols) :=
  fun sender ij =>
    let (dst, row) := (@finProdFinEquiv (N*L) rows).symm ij.1
    (value sender dst (row, ij.2) : ℝ)

/-- S7 with the destination-dependent cyclic orders at both levels. -/
def reference (value : GlobalValues N L rows cols)
    (r : Fin (N*L)) (u : Coordinate rows cols) : ℝ :=
  reduceScatter (fun q _ => order (nodes := N) (locals := L) q) (tensor value) r u

def LocalExact (value : GlobalValues N L rows cols) : Prop :=
  ∀ (r : Fin (N*L)) (u : Coordinate rows cols) (n : Fin N),
    ExactOrder ((senders (localRank r)).map fun k => value (rankAt n k) r u)

def NodeExact (value : GlobalValues N L rows cols) : Prop :=
  ∀ (r : Fin (N*L)) (u : Coordinate rows cols),
    ExactOrder ((senders (node r)).map
      (FinalOutput.nodeFold (nodes := N) (locals := L) (fun q => value q r u) r))

/-- Each slice at rank r stages the cell computed on node n for r's local
rank. This covers the local copy as well as the remote sources. It assumes
the K10 postconditions and makes no claim about execution of those calls. -/
structure ComposedIntraNode (rows cols : Nat) (x : GlobalWords N L rows cols)
    (words : Fin (N*L) → Fin N → Fin (rows*cols) → Word) where
  intraMem : Fin N → Fin N → DistState
  intraPost : ∀ n t : Fin N, WordOutput (intraNodeSlice x n t) (intraMem n t)
  fromIntra : ∀ (r : Fin (N*L)) (n : Fin N) (u : Coordinate rows cols),
    (words r n (index u)).toRat?.map (fun (v : Rat) => finiteCell (v : ℝ)) =
      some ((intraMem n (node r)).cell (outputSlot (localRank r) u.1 u.2))

variable {words : Fin (N*L) → Fin N → Fin (rows*cols) → Word}

private theorem staged_toRat
    {x : GlobalWords N L rows cols} {value : GlobalValues N L rows cols}
    (finite : ∀ s d u, (x s d u).toRat? = some (value s d u))
    (localExact : LocalExact value)
    (composed : ComposedIntraNode rows cols x words)
    (r : Fin (N*L)) (u : Coordinate rows cols) (n : Fin N) :
    (words r n (index u)).toRat? =
      some (FinalOutput.nodeFold (nodes := N) (locals := L) (fun q => value q r u) r n) := by
  have post := composed.intraPost n (node r) (localRank r) u
  have cell := composed.fromIntra r n u
  have slice (k : Fin L) :
      intraNodeSlice x n (node r) k (finProdFinEquiv (localRank r, u.1), u.2) =
        x (rankAt n k) r u := by
    have inv : (@finProdFinEquiv L rows).symm (finProdFinEquiv (localRank r, u.1)) =
        (localRank r, u.1) := Equiv.symm_apply_apply _ _
    change x (rankAt n k)
      (rankAt (node r) ((@finProdFinEquiv L rows).symm (finProdFinEquiv (localRank r, u.1))).1)
      (((@finProdFinEquiv L rows).symm (finProdFinEquiv (localRank r, u.1))).2, u.2) = _
    rw [inv, rankAt_node_localRank]
  simp only [slice] at post
  have h := words_exact (fun k => x (rankAt n k) r u) (fun k => value (rankAt n k) r u)
    (senders (localRank r)) (fun k => finite _ _ _) (localExact r u n)
  rw [h, Option.map_some] at post
  rw [← post] at cell
  cases hw : (words r n (index u)).toRat? with
  | none => simp [hw] at cell
  | some q =>
    rw [hw, Option.map_some, Option.some.injEq] at cell
    have hreal := congrArg (fun c => c.readAs .real) cell
    let v := FinalOutput.nodeFold (nodes := N) (locals := L) (fun q => value q r u) r n
    change some ((q : ℝ) : WithBot ℝ) = some ((v : ℝ) : WithBot ℝ) at hreal
    exact congrArg some (Rat.cast_injective (WithBot.coe_injective (Option.some.inj hreal)))

/-- With finite input words and exact prefix sums at both levels, the
reader's BF16 fold decodes to the S7 value at each destination coordinate. -/
theorem s7_at
    (x : GlobalWords N L rows cols) (value : GlobalValues N L rows cols)
    (finite : ∀ s d u, (x s d u).toRat? = some (value s d u))
    (localExact : LocalExact value) (nodeExact : NodeExact value)
    (composed : ComposedIntraNode rows cols x words)
    (r : Fin (N*L)) (u : Coordinate rows cols) :
    (addWords ((senders (node r)).map fun n => words r n (index u))).toRat?.map
      (fun q : Rat => (q : ℝ)) = some (reference value r u) := by
  have houter : (addWords ((senders (node r)).map fun n => words r n (index u))).toRat? =
      some ((order (nodes := N) (locals := L) r).eval (fun q => value q r u)) := by
    rw [VeriTile.Tests.T06Order.sourceFold (nodes := N) (locals := L) r (fun q => value q r u)]
    exact words_exact (fun n => words r n (index u))
      (FinalOutput.nodeFold (nodes := N) (locals := L) (fun q => value q r u) r)
      (senders (node r)) (staged_toRat finite localExact composed r u) (nodeExact r u)
  rw [houter, Option.map_some]
  congr 1
  unfold reference reduceScatter
  rw [cast_tree]
  congr 1
  funext s
  simp [tensor, Equiv.symm_apply_apply]

end

#axiomsClean staged_toRat
/--
info: Trust assumptions used by staged_toRat:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_toRat

#axiomsClean s7_at
/--
info: Trust assumptions used by s7_at:
  none
-/
#guard_msgs in
#print_trust_assumptions s7_at

end VeriTile.Bench.T06.Nodes.Grid
