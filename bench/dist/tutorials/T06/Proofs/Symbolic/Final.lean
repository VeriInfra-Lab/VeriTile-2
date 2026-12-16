import bench.dist.tutorials.T06.Proofs.Symbolic.Grid

/-! S7 composition for two nodes and L local ranks. The K12–K14 schedule
starts at the staging handoff and uses the K10 word postcondition. -/
namespace VeriTile.Bench.T06.Symbolic.Grid
open VeriTile VeriTile.Interp VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.T05Pilot (Coordinate outputSlot finiteCell senders)
open VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06.ShardReaders (offset index)
open VeriTile.Bench.T06.Symbolic.Readers (output)
open VeriTile.Tests.T06Order (order)

noncomputable section
variable {L : Nat}

/-- Global input words over an arbitrary `rows × cols` shard:
`x sender dst u` is `sender`'s input BF16 word destined for `dst` at shard coordinate `u`. -/
abbrev GlobalWords (L rows cols : Nat) := Fin (2*L) → Fin (2*L) → Coordinate rows cols → Word

/-- Global rational input values over an arbitrary `rows × cols` shard. -/
abbrev GlobalValues (L rows cols : Nat) := Fin (2*L) → Fin (2*L) → Coordinate rows cols → Rat

/-- Inputs to the local reduction on node n targeting node t. -/
def intraNodeSlice {rows cols : Nat} (x : GlobalWords L rows cols) (n t : Fin 2) :
    Fin L → Fin (L * rows) × Fin cols → Word :=
  fun srcLocal ij =>
    let (dstLocal, row) := (@finProdFinEquiv L rows).symm ij.1
    x (finProdFinEquiv (n, srcLocal)) (finProdFinEquiv (t, dstLocal)) (row, ij.2)

/-- S7 rank tensor over an arbitrary `rows × cols` shard. -/
def tensor {rows cols : Nat} (value : GlobalValues L rows cols) :
    RankTensor (2*L) (Fin ((2*L) * rows) × Fin cols) :=
  fun sender ij =>
    let (dst, row) := (@finProdFinEquiv (2*L) rows).symm ij.1
    (value sender dst (row, ij.2) : ℝ)

/-- Physical BF16 observation decoded to `ℝ` at rank `r`, coordinate `u`. -/
def observation {rows cols : Nat} (f : Config Nat) (r : Fin (2*L)) (u : Coordinate rows cols) : Option ℝ :=
  ((readBF16 (f.mem.cell (output r (offset u)))).bind FP.Value.toRat?).map (fun q : Rat => (q : ℝ))

/-- S7 hierarchical reduce-scatter reference value at rank `r`, coordinate `u`. -/
def reference {rows cols : Nat} (value : GlobalValues L rows cols)
    (r : Fin (2*L)) (u : Coordinate rows cols) : ℝ :=
  reduceScatter (fun q _ => order (nodes := 2) (locals := L) q) (tensor value) r u

/-- Per-node exact BF16 prefix premise (same shape as `FullHost.full_s7`, lifted to `(d, u, n)`). -/
def LocalExact {rows cols : Nat} (value : GlobalValues L rows cols) : Prop :=
  ∀ (d : Fin (2*L)) (u : Coordinate rows cols) (n : Fin 2),
    ExactOrder ((senders ((@finProdFinEquiv 2 L).symm d).2).map fun l =>
      value (finProdFinEquiv (n, l)) d u)

/-- Inter-node exact BF16 prefix premise (same shape as `FullHost.full_s7`, lifted to `(d, u)`). -/
def NodeExact {rows cols : Nat} (value : GlobalValues L rows cols) : Prop :=
  ∀ (d : Fin (2*L)) (u : Coordinate rows cols),
    ExactOrder ((senders ((@finProdFinEquiv 2 L).symm d).1).map
      (FinalOutput.nodeFold (nodes := 2) (locals := L) (fun q => value q d u) d))

/-- The local calls supply K10's word postcondition. The two staging
equalities connect those cells to the send and local slices of K12–K14.
The schedule does not execute the intra-node launch or its barriers. -/
structure ComposedIntraNode (rows cols : Nat) (x : GlobalWords L rows cols) (init : DistState)
    (srcWords ownWords : Fin (2*L) → Fin (rows * cols) → Word) where
  valid : ValidInit rows cols init srcWords ownWords
  intraMem : Fin 2 → Fin 2 → DistState
  intraPost : ∀ n t : Fin 2, WordOutput (intraNodeSlice x n t) (intraMem n t)
  srcFromIntra : ∀ (r : Fin (2*L)) (u : Coordinate rows cols),
    (srcWords r (index u)).toRat?.map (fun (v : Rat) => finiteCell (v : ℝ)) =
      some ((intraMem (node r) (other (node r))).cell (outputSlot (localRank r) u.1 u.2))
  ownFromIntra : ∀ (r : Fin (2*L)) (u : Coordinate rows cols),
    (ownWords r (index u)).toRat?.map (fun (v : Rat) => finiteCell (v : ℝ)) =
      some ((intraMem (node r) (node r)).cell (outputSlot (localRank r) u.1 u.2))

private theorem finiteCell_inj {x y : ℝ} (h : finiteCell x = finiteCell y) : x = y := by
  have h1 : (finiteCell x).readAs .real = (finiteCell y).readAs .real := congrArg (fun c => c.readAs .real) h
  change some (x : WithBot ℝ) = some (y : WithBot ℝ) at h1
  exact WithBot.coe_injective (Option.some.inj h1)

private theorem cast_reduceOrder {α : Type} (tree : ReduceOrder α) (v : α → Rat) :
    ((tree.eval v : Rat) : ℝ) = tree.eval (fun r => (v r : ℝ)) := by
  induction tree with
  | zero => simp [ReduceOrder.eval]
  | input => rfl
  | add a b ha hb => simp [ReduceOrder.eval, ha, hb]

private theorem intraNode_word_toRat {rows cols : Nat}
    {x : GlobalWords L rows cols} {value : GlobalValues L rows cols}
    (finite : ∀ s d u, (x s d u).toRat? = some (value s d u))
    (localExact : LocalExact value)
    {w : Word} {mem : DistState} {n t : Fin 2} {d : Fin (2*L)} {u : Coordinate rows cols}
    (ht : node d = t)
    (hpost : WordOutput (intraNodeSlice x n t) mem)
    (hcell : w.toRat?.map (fun (v : Rat) => finiteCell (v : ℝ)) =
      some (mem.cell (outputSlot (localRank d) u.1 u.2))) :
    w.toRat? = some (FinalOutput.nodeFold (nodes := 2) (locals := L) (fun q => value q d u) d n) := by
  have hwo := hpost (localRank d) u
  have hslice : (senders (localRank d)).map (fun srcLocal =>
      intraNodeSlice x n t srcLocal (finProdFinEquiv (localRank d, u.1), u.2)) =
      (senders (localRank d)).map (fun srcLocal => x (finProdFinEquiv (n, srcLocal)) d u) := by
    apply List.map_congr_left
    intro srcLocal _
    have hinv : (@finProdFinEquiv L rows).symm (finProdFinEquiv (localRank d, u.1)) = (localRank d, u.1) :=
      Equiv.symm_apply_apply _ _
    change x (finProdFinEquiv (n, srcLocal))
      (finProdFinEquiv (t, ((@finProdFinEquiv L rows).symm (finProdFinEquiv (localRank d, u.1))).1))
      (((@finProdFinEquiv L rows).symm (finProdFinEquiv (localRank d, u.1))).2, u.2) = _
    rw [hinv]
    subst ht
    rw [show finProdFinEquiv (node d, localRank d) = d from rankAt_node_localRank d]
  rw [hslice] at hwo
  have hexact := words_exact
      (fun l => x (finProdFinEquiv (n, l)) d u)
      (fun l => value (finProdFinEquiv (n, l)) d u)
      (senders (localRank d))
      (fun l => finite (finProdFinEquiv (n, l)) d u)
      (localExact d u n)
  rw [hexact, Option.map_some] at hwo
  rw [← hwo] at hcell
  cases hq : w.toRat? with
  | none => rw [hq] at hcell; simp at hcell
  | some q =>
    rw [hq, Option.map_some, Option.some.injEq] at hcell
    have hreal := finiteCell_inj hcell
    exact congrArg some (Rat.cast_injective hreal)

/-- At a completed reader output, the finite staged words yield the S7
reference provided both local and inter-node prefix sums are exact. -/
theorem s7_at {rows cols init srcWords ownWords}
    (x : GlobalWords L rows cols) (value : GlobalValues L rows cols)
    (finite : ∀ s d u, (x s d u).toRat? = some (value s d u))
    (localExact : LocalExact value)
    (nodeExact : NodeExact value)
    (composed : ComposedIntraNode rows cols x init srcWords ownWords)
    (f : Config Nat) (r : Fin (2*L)) (u : Coordinate rows cols)
    (hval : readBF16 (f.mem.cell (output r (offset u))) =
      some (addWords [srcWords (peer r) (index u), ownWords r (index u)])) :
    observation f r u = some (reference value r u) := by
  have hremote : (srcWords (peer r) (index u)).toRat? =
      some (FinalOutput.nodeFold (nodes := 2) (locals := L) (fun q => value q r u) r (other (node r))) := by
    have hcell := composed.srcFromIntra (peer r) u
    rw [peer_node, other_other, peer_localRank] at hcell
    exact intraNode_word_toRat finite localExact rfl (composed.intraPost (other (node r)) (node r)) hcell
  have hlocal : (ownWords r (index u)).toRat? =
      some (FinalOutput.nodeFold (nodes := 2) (locals := L) (fun q => value q r u) r (node r)) :=
    intraNode_word_toRat finite localExact rfl (composed.intraPost (node r) (node r)) (composed.ownFromIntra r u)
  let nodeWordAt (n : Fin 2) : Word := if n = node r then ownWords r (index u) else srcWords (peer r) (index u)
  have hdiff : other (node r) ≠ node r := other_ne _
  have hsend : (senders (node r)).map nodeWordAt = [srcWords (peer r) (index u), ownWords r (index u)] := by
    have two (n : Fin 2) : senders n = [other n, n] := by fin_cases n <;> rfl
    simp [two, nodeWordAt, hdiff]
  have hnode_finite : ∀ n : Fin 2, (nodeWordAt n).toRat? =
      some (FinalOutput.nodeFold (nodes := 2) (locals := L) (fun q => value q r u) r n) := by
    intro n
    by_cases hn : n = node r
    · subst hn; simpa [nodeWordAt] using hlocal
    · have ho : n = other (node r) := by
        generalize node r = m at hn ⊢; fin_cases n <;> fin_cases m <;> simp_all [other]
      subst ho; simpa [nodeWordAt, hdiff] using hremote
  have houter : (addWords [srcWords (peer r) (index u), ownWords r (index u)]).toRat? =
      some ((order (nodes := 2) (locals := L) r).eval (fun q => value q r u)) := by
    rw [← hsend, VeriTile.Tests.T06Order.sourceFold (nodes := 2) (locals := L) r (fun q => value q r u)]
    have hne := nodeExact r u
    exact words_exact nodeWordAt
      (FinalOutput.nodeFold (nodes := 2) (locals := L) (fun q => value q r u) r)
      (senders (node r)) hnode_finite hne
  unfold observation
  rw [hval, Option.bind_some, houter, Option.map_some]
  congr 1
  unfold reference reduceScatter
  rw [cast_reduceOrder]
  congr 1
  funext s
  simp [tensor, Equiv.symm_apply_apply]

end
#axiomsClean finiteCell_inj
/--
info: Trust assumptions used by finiteCell_inj:
  none
-/
#guard_msgs in
#print_trust_assumptions finiteCell_inj
#axiomsClean cast_reduceOrder
/--
info: Trust assumptions used by cast_reduceOrder:
  none
-/
#guard_msgs in
#print_trust_assumptions cast_reduceOrder
#axiomsClean intraNode_word_toRat
/--
info: Trust assumptions used by intraNode_word_toRat:
  none
-/
#guard_msgs in
#print_trust_assumptions intraNode_word_toRat
#axiomsClean s7_at
/--
info: Trust assumptions used by s7_at:
  none
-/
#guard_msgs in
#print_trust_assumptions s7_at

end VeriTile.Bench.T06.Symbolic.Grid
