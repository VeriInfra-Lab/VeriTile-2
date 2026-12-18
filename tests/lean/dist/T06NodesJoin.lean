import tests.lean.dist.T06Nodes

/-! T06 host-barrier admission for three nodes. The stream joins are determined
by the host trace, independently of the proxy PID. Only the source ordering
of those joins is assumed. -/

namespace VeriTile.Tests.T06Nodes

open VeriTile VeriTile.Dist
open VeriTile.Bench.T06.Nodes.Grid
open VeriTile.Bench.T06.WorldBarrier (round)
open VeriTile.Tests.FetchAddObservation (putCellWrites)

private def checkJoin (u : VeriTile.Dist.StreamJoinOrder.Use) : Bool :=
  decide (u.source.rank = u.rank ∧ u.waiting.rank = u.rank ∧ u.source ≠ u.waiting ∧
    u.history[u.callAt]?.bind (·.join) = some ⟨u.rank, u.waiting, u.source, u.site⟩ ∧
    (u.covered ++ u.firstLater.toList).Nodup ∧
    ∀ a ∈ u.covered ++ u.firstLater.toList, a.issuer.rankOf = u.rank)

set_option maxRecDepth 10000 in
set_option maxHeartbeats 2400000 in
/-- Check the actual cuts as well as admission, so an empty join list cannot pass. -/
private theorem rank_joins_checked (r : Fin 6) :
    let uses := (call 3 Bool.true 257 65 r.val).joins
    uses.map (fun u => (u.site, u.callAt)) =
      [("T06:376", 19), ("T06:424", 1), ("T06:346", 6), ("T06:346", 11), ("T06:346", 16)] ∧
      uses.all checkJoin = Bool.true := by
  fin_cases r <;> decide

/-- Every join of every call in the three- and six-rank worlds satisfies
all seven fields of `Use.Admitted`, for either final reader geometry. -/
theorem world_joins_admitted (tma : Bool) (rows cols : Nat) :
    (∀ k ∈ world 3 1 tma rows cols, ∀ u ∈ k.joins, u.Admitted) ∧
    (∀ k ∈ world 3 2 tma rows cols, ∀ u ∈ k.joins, u.Admitted) := by
  have checked (L : Nat) (bound : L ≤ 2) :
      ∀ k ∈ world 3 L tma rows cols, ∀ u ∈ k.joins, u.Admitted := by
    intro k hk u hu
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hk
    have lt : q < 3 * L := List.mem_range.mp hq
    have ok : (call 3 tma rows cols q).joins.all checkJoin = Bool.true :=
      (rank_joins_checked ⟨q, lt_of_lt_of_le lt (Nat.mul_le_mul_left 3 bound)⟩).2
    have hit := List.all_eq_true.mp ok u hu
    unfold checkJoin at hit
    obtain ⟨hs, hw, hd, hc, hn, localActions⟩ := of_decide_eq_true hit
    refine ⟨hs, hw, hd, hc, hn, ?_, ?_⟩
    · exact fun a ha => localActions a (List.mem_append_left _ ha)
    · intro a ha
      exact localActions a (List.mem_append_right _ (by simp [ha]))
  exact ⟨checked 1 (by decide), checked 2 (by decide)⟩

/-- The host-barrier call on each rank is admitted on a completed launch. -/
def CompletedAdmission (L : Nat) (tma : Bool) (rows cols : Nat) : Prop :=
  let l := launch 3 L tma rows cols putCellWrites
  ∃ cs f, Run l (l.initial (initial L)) cs f ∧ Complete f ∧
    ∀ r : Fin (3 * L), (call 3 tma rows cols r.val).RunAdmitted
      (world 3 L tma rows cols) (issued 3) round l f.history

private theorem admission_of_witness {L : Nat} {tma : Bool} {rows cols : Nat}
    (w : Witness L tma rows cols)
    (admitted : ∀ k ∈ world 3 L tma rows cols, ∀ u ∈ k.joins, u.Admitted)
    (order : ∀ k ∈ world 3 L tma rows cols, ∀ u ∈ k.joins, VeriTile.Dist.StreamJoinOrder.ordered u) :
    CompletedAdmission L tma rows cols := by
  obtain ⟨cs, f, run, done, _⟩ := w
  exact ⟨cs, f, run, done, fun r => whole_grid_reachable_admission (by decide) r run
    (fun k hk u hu => ⟨admitted k hk u hu, order k hk u hu⟩)⟩

/-- K13 with one and two local ranks per node. Only the opaque source
ordering of the stream joins remains a premise. -/
theorem three_six_ranks_admission
    (order3 : ∀ k ∈ world 3 1 Bool.true 257 65, ∀ u ∈ k.joins, VeriTile.Dist.StreamJoinOrder.ordered u)
    (order6 : ∀ k ∈ world 3 2 Bool.true 257 65, ∀ u ∈ k.joins, VeriTile.Dist.StreamJoinOrder.ordered u) :
    CompletedAdmission 1 Bool.true 257 65 ∧ CompletedAdmission 2 Bool.true 257 65 := by
  obtain ⟨admit3, admit6⟩ := world_joins_admitted Bool.true 257 65
  exact ⟨admission_of_witness three_ranks_k13 admit3 order3,
    admission_of_witness six_ranks_k13 admit6 order6⟩

/-- K14 with one and two local ranks per node. Only the opaque source
ordering of the stream joins remains a premise. -/
theorem three_six_ranks_flat_admission
    (order3 : ∀ k ∈ world 3 1 Bool.false 2 3, ∀ u ∈ k.joins, VeriTile.Dist.StreamJoinOrder.ordered u)
    (order6 : ∀ k ∈ world 3 2 Bool.false 2 3, ∀ u ∈ k.joins, VeriTile.Dist.StreamJoinOrder.ordered u) :
    CompletedAdmission 1 Bool.false 2 3 ∧ CompletedAdmission 2 Bool.false 2 3 := by
  obtain ⟨admit3, admit6⟩ := world_joins_admitted Bool.false 2 3
  exact ⟨admission_of_witness three_ranks_k14 admit3 order3,
    admission_of_witness six_ranks_k14 admit6 order6⟩

#axiomsClean rank_joins_checked
/--
info: Trust assumptions used by rank_joins_checked:
  none
-/
#guard_msgs in
#print_trust_assumptions rank_joins_checked

#axiomsClean world_joins_admitted
/--
info: Trust assumptions used by world_joins_admitted:
  none
-/
#guard_msgs in
#print_trust_assumptions world_joins_admitted

#axiomsClean admission_of_witness
/--
info: Trust assumptions used by admission_of_witness:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions admission_of_witness

#axiomsClean three_six_ranks_admission
/--
info: Trust assumptions used by three_six_ranks_admission:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions three_six_ranks_admission

#axiomsClean three_six_ranks_flat_admission
/--
info: Trust assumptions used by three_six_ranks_flat_admission:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions three_six_ranks_flat_admission

end VeriTile.Tests.T06Nodes
