import tests.lean.dist.T06SymbolicGrid

/-! T06 host-barrier admission for two nodes. The stream joins are determined
by the host trace, independently of the proxy PID. Only the source ordering
of those joins is assumed. -/

namespace VeriTile.Tests.SymbolicT06

open VeriTile VeriTile.Dist
open VeriTile.Bench.T06.Symbolic.Grid
open VeriTile.Bench.T06.WorldBarrier (issued round)
open VeriTile.Tests.FetchAddObservation (putCellWrites)

private def checkJoin (u : VeriTile.Dist.StreamJoinOrder.Use) : Bool :=
  decide (u.source.rank = u.rank ∧ u.waiting.rank = u.rank ∧ u.source ≠ u.waiting ∧
    u.history[u.callAt]?.bind (·.join) = some ⟨u.rank, u.waiting, u.source, u.site⟩ ∧
    (u.covered ++ u.firstLater.toList).Nodup ∧
    ∀ a ∈ u.covered ++ u.firstLater.toList, a.issuer.rankOf = u.rank)

set_option maxRecDepth 10000 in
set_option maxHeartbeats 1000000 in
/-- Check the actual cuts as well as admission, so an empty join list cannot pass. -/
private theorem rank_joins_checked (r : Fin 6) :
    let uses := (VeriTile.Bench.T06.WorldBarrier.call Bool.true r.val).joins
    uses.map (fun u => (u.site, u.callAt)) =
      [("T06:376", 14), ("T06:424", 1), ("T06:346", 6), ("T06:346", 11)] ∧
      uses.all checkJoin = Bool.true := by
  fin_cases r <;> decide

/-- Every join of every call in the four- and six-rank worlds satisfies
all seven fields of `Use.Admitted`, for either final reader geometry. -/
theorem world_joins_admitted (tma : Bool) (rows cols : Nat) :
    (∀ k ∈ world 2 tma rows cols, ∀ u ∈ k.joins, u.Admitted) ∧
    (∀ k ∈ world 3 tma rows cols, ∀ u ∈ k.joins, u.Admitted) := by
  have checked (L : Nat) (bound : L ≤ 3) :
      ∀ k ∈ world L tma rows cols, ∀ u ∈ k.joins, u.Admitted := by
    intro k hk u hu
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hk
    have lt : q < 2 * L := List.mem_range.mp hq
    have ok : (call tma rows cols q).joins.all checkJoin = Bool.true :=
      (rank_joins_checked ⟨q, Nat.lt_of_lt_of_le lt (Nat.mul_le_mul_left 2 bound)⟩).2
    have hit := List.all_eq_true.mp ok u hu
    unfold checkJoin at hit
    obtain ⟨hs, hw, hd, hc, hn, localActions⟩ := of_decide_eq_true hit
    refine ⟨hs, hw, hd, hc, hn, ?_, ?_⟩
    · exact fun a ha => localActions a (List.mem_append_left _ ha)
    · intro a ha
      exact localActions a (List.mem_append_right _ (by simp [ha]))
  exact ⟨checked 2 (by decide), checked 3 (by decide)⟩

/-- The host-barrier call on each rank is admitted on a completed launch. -/
def CompletedAdmission (L : Nat) (tma : Bool) (rows cols : Nat) : Prop :=
  let l := launch L tma rows cols putCellWrites
  ∃ cs f, Run l (l.initial (initial L)) cs f ∧ Complete f ∧
    ∀ r : Fin (2 * L), (call tma rows cols r.val).RunAdmitted
      (world L tma rows cols) issued round l f.history

/-- Use the K13 runs on the four- and six-rank grids. The only open
obligation for each join is its opaque B3(b) source ordering. -/
theorem four_six_ranks_admission
    (order4 : ∀ k ∈ world 2 Bool.true 257 65, ∀ u ∈ k.joins, VeriTile.Dist.StreamJoinOrder.ordered u)
    (order6 : ∀ k ∈ world 3 Bool.true 257 65, ∀ u ∈ k.joins, VeriTile.Dist.StreamJoinOrder.ordered u) :
    CompletedAdmission 2 Bool.true 257 65 ∧ CompletedAdmission 3 Bool.true 257 65 := by
  obtain ⟨admit4, admit6⟩ := world_joins_admitted Bool.true 257 65
  constructor
  · obtain ⟨cs, f, run, done, _⟩ := four_ranks_k13
    exact ⟨cs, f, run, done, fun r => whole_grid_reachable_admission r run
      (fun k hk u hu => ⟨admit4 k hk u hu, order4 k hk u hu⟩)⟩
  · obtain ⟨cs, f, run, done, _⟩ := six_ranks_k13
    exact ⟨cs, f, run, done, fun r => whole_grid_reachable_admission r run
      (fun k hk u hu => ⟨admit6 k hk u hu, order6 k hk u hu⟩)⟩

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

#axiomsClean four_six_ranks_admission
/--
info: Trust assumptions used by four_six_ranks_admission:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions four_six_ranks_admission

end VeriTile.Tests.SymbolicT06
