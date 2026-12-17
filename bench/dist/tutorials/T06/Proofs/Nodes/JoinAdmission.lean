import bench.dist.tutorials.T06.Proofs.Nodes.Admission

/-! Admission of the actual T06 host joins. Each submission has a distinct
site and iteration pair on its own rank. This proves the history checks even
for a join that has no later action. Ordering of the streams remains opaque. -/

namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist
open VeriTile.Dist.HostBarrier
open VeriTile.Dist.CurrentStreamOrder (Action StreamId)
open VeriTile.Dist.StreamJoinOrder
open VeriTile.Bench.T06.WorldBarrier (round)
open private act stream submit join from tests.lean.dist.HostBarrier
open private k12 iteration remoteSteps beforeBarrier from bench.dist.tutorials.T06.Proofs.Nodes.World

noncomputable section
set_option maxHeartbeats 1200000
set_option maxRecDepth 4000

private def actions (xs : List HostStep) := xs.flatMap fun x => x.submitted.map Prod.snd

private theorem selected (xs : List HostStep) (s : StreamId) :
    (submissions s xs).Sublist (actions xs) := by
  induction xs with
  | nil => exact .slnil
  | cons x xs ih =>
    rw [show submissions s (x :: xs) = submissions s [x] ++ submissions s xs by simp [submissions],
        show actions (x :: xs) = x.submitted.map Prod.snd ++ actions xs by simp [actions]]
    refine List.Sublist.append ?_ ih
    simp only [submissions, List.flatMap_cons, List.flatMap_nil, List.append_nil]
    generalize x.submitted = ps
    induction ps with
    | nil => exact .slnil
    | cons p ps h =>
      obtain ⟨t,a⟩ := p
      by_cases eq : s = t
      · subst t
        simp only [List.filterMap_cons, if_pos, List.map_cons]
        exact .cons₂ a h
      · simp only [List.filterMap_cons, if_neg eq, List.map_cons]
        exact .cons a h

private theorem unique_cut (u : Use) (h : (actions u.history).Nodup) :
    (u.covered ++ u.firstLater.toList).Nodup := by
  have tail : u.firstLater.toList.Sublist (actions (u.history.drop u.callAt)) := by
    have sub := selected (u.history.drop (u.callAt+1)) u.waiting
    have one (l : List Action) : l.head?.toList.Sublist l := by
      cases l with
      | nil => exact .slnil
      | cons a l => exact .cons₂ a (List.nil_sublist _)
    refine ((one _).trans sub).trans ?_
    rw [← List.drop_drop]
    generalize u.history.drop u.callAt = xs
    cases xs with
    | nil => exact .slnil
    | cons x xs => simp [actions]
  have all := (selected (u.history.take u.callAt) u.source).append tail
  have split : actions (u.history.take u.callAt) ++ actions (u.history.drop u.callAt) =
      actions u.history := by rw [actions, actions, ← List.flatMap_append, List.take_append_drop]; rfl
  rw [split] at all
  exact h.sublist all

private def Local (xs : List HostStep) : Prop :=
  ∀ step ∈ xs, (∀ p ∈ step.submitted, p.2.issuer.rankOf = p.1.rank) ∧
    ∀ j, step.join = some j → j.source.rank = j.issuer ∧ j.waiting.rank = j.issuer ∧ j.source ≠ j.waiting

private theorem local_append {xs ys : List HostStep} (hx : Local xs) (hy : Local ys) : Local (xs ++ ys) := by
  intro x h
  exact (List.mem_append.mp h).elim (hx x) (hy x)

private theorem admitted_at {xs : List HostStep} (localSteps : Local xs)
    (unique : (actions xs).Nodup) (s : StreamId) (n : Nat) :
    ∀ u ∈ joinsAt xs s n, u.Admitted := by
  induction n generalizing s with
  | zero => simp [joinsAt]
  | succ n ih =>
    intro u h
    rw [joinsAt] at h
    rcases List.mem_append.mp h with h | h
    · exact ih s u h
    cases hit : xs[n]?.bind (·.join) with
    | none => simp [hit] at h
    | some j =>
      rw [hit] at h
      by_cases w : j.waiting = s
      · simp only [if_pos w, List.mem_cons] at h
        rcases h with rfl | h
        · obtain ⟨step, get, eq⟩ := Option.bind_eq_some_iff.mp hit
          obtain ⟨hs,hw,ne⟩ := (localSteps step (List.mem_of_getElem? get)).2 j eq
          exact Use.admit _ hs hw ne hit (unique_cut _ unique) (fun x hx s a => (localSteps x hx).1 (s, a))
        · exact ih j.source u h
      · simp [w] at h

private def earlier (n : Nat) (a : Action) : Prop :=
  a.site ∈ ["caller", "T06:424/record", "T06:424/wait", "T06:426", "T06:390/record", "T06:390/wait"] ∨
    a.occurrence < n ∧
    a.site ∈ ["T06:294", "T06:344", "T06:346/record", "T06:346/wait", "T06:349", "T06:366"]

private theorem remote_ok (r : Rank) (i : Nat) :
    Local (remoteSteps r i) ∧ (actions (remoteSteps r i)).Nodup ∧
    ∀ a ∈ actions (remoteSteps r i), earlier i a := by
  induction i with
  | zero =>
    simp +decide [remoteSteps, Local, actions, earlier, submit, join, act, stream, Agent.rankOf]
    constructor <;> rintro _ _ (⟨rfl,rfl⟩ | ⟨rfl,rfl⟩) <;> rfl
  | succ i ih =>
    obtain ⟨loc,nd,old⟩ := ih
    rw [remoteSteps]
    refine ⟨local_append loc ?_, ?_⟩
    · simp +decide [Local, iteration, k12, submit, join, act, stream, Agent.rankOf]
      rintro _ _ (⟨rfl,rfl⟩ | ⟨rfl,rfl⟩) <;> rfl
    rw [show ∀ xs ys, actions (xs ++ ys) = actions xs ++ actions ys from
      fun xs ys => by simp [actions]]
    refine ⟨List.nodup_append.mpr ⟨nd,?_,?_⟩,?_⟩
    · simp +decide [actions, iteration, k12, submit, join, act]
    · intro a ha b hb e
      have bad := old a ha
      subst a
      simp [actions, iteration, k12, submit, join] at hb
      rcases hb with rfl | rfl | rfl | rfl | rfl | rfl <;> simp +decide [earlier,act] at bad
    · intro a ha
      rcases List.mem_append.mp ha with ha | ha
      · exact (old a ha).imp_right fun h => ⟨Nat.lt_succ_of_lt h.1, h.2⟩
      · simp +decide [actions, iteration, k12, submit, join] at ha
        rcases ha with rfl | rfl | rfl | rfl | rfl | rfl <;> simp +decide [earlier,act]

private theorem history_ok (N : Nat) (tma : Bool) (rows cols : Nat) (r : Rank) :
    Local (call N tma rows cols r).history ∧ (actions (call N tma rows cols r).history).Nodup := by
  obtain ⟨loc, nd, old⟩ := remote_ok r (N-1)
  simp only [call, beforeBarrier, List.append_assoc]
  refine ⟨local_append loc ?_, ?_⟩
  · simp +decide [Local, iteration, submit, join, act, stream, Agent.rankOf]
    constructor <;> rintro _ _ (⟨rfl,rfl⟩ | ⟨rfl,rfl⟩) <;> rfl
  rw [show ∀ xs ys, actions (xs ++ ys) = actions xs ++ actions ys from
    fun xs ys => by simp [actions]]
  refine List.nodup_append.mpr ⟨nd,?_,?_⟩
  · simp +decide [actions, iteration, submit, join, act]
  · intro a ha b hb e
    have bad := old a ha
    subst a
    simp [actions, iteration, submit, join] at hb
    rcases hb with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp +decide [earlier,act] at bad

/-- The host submission trace admits every join, independently of grid geometry. -/
theorem world_join_admission (N L : Nat) (tma : Bool) (rows cols : Nat) :
    ∀ k ∈ world N L tma rows cols, ∀ u ∈ k.joins, u.Admitted := by
  intro k hk
  obtain ⟨q, _, rfl⟩ := List.mem_map.mp hk
  obtain ⟨loc,nd⟩ := history_ok N tma rows cols q
  exact admitted_at loc nd _ _

/-- Every reachable prefix satisfies §5.9 when the admitted host joins
are ordered. This leaves only the stream-order assertion to the caller. -/
theorem whole_grid_ordered_admission {N L : Nat} (hn : 2 ≤ N) {tma rows cols w init cs f}
    (r : Fin (N*L)) (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (order : ∀ k ∈ world N L tma rows cols, ∀ u ∈ k.joins, StreamJoinOrder.ordered u) :
    (call N tma rows cols r.val).RunAdmitted (world N L tma rows cols) (issued N) round
      (launch N L tma rows cols w) f.history :=
  whole_grid_reachable_admission hn r run fun k hk u hu =>
    ⟨world_join_admission N L tma rows cols k hk u hu, order k hk u hu⟩

end

#axiomsClean world_join_admission
/--
info: Trust assumptions used by world_join_admission:
  none
-/
#guard_msgs in
#print_trust_assumptions world_join_admission

#axiomsClean whole_grid_ordered_admission
/--
info: Trust assumptions used by whole_grid_ordered_admission:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions whole_grid_ordered_admission

end VeriTile.Bench.T06.Nodes.Grid

#stmtSurfaceSubset VeriTile.Bench.T06.Nodes.Grid.world_join_admission ⊆
  [VeriTile.Bench.T06.Nodes.Grid.world, VeriTile.Dist.HostBarrier.Call,
   VeriTile.Dist.HostBarrier.Call.joins, VeriTile.Dist.StreamJoinOrder.Use,
   VeriTile.Dist.StreamJoinOrder.Use.Admitted]

#stmtSurfaceSubset VeriTile.Bench.T06.Nodes.Grid.whole_grid_ordered_admission ⊆
  [VeriTile.Bench.T06.Nodes.Grid.call, VeriTile.Bench.T06.Nodes.Grid.issued,
   VeriTile.Bench.T06.Nodes.Grid.launch, VeriTile.Bench.T06.Nodes.Grid.world,
   VeriTile.Bench.T06.WorldBarrier.round, VeriTile.Dist.StreamJoinOrder.ordered,
   VeriTile.Dist.CellWrites, VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState, VeriTile.Dist.HostBarrier.Call, VeriTile.Dist.HostBarrier.Call.RunAdmitted,
   VeriTile.Dist.HostBarrier.Call.joins, VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.history,
   VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Dist.StreamJoinOrder.Use]
