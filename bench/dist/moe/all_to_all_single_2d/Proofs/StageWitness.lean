import bench.dist.moe.all_to_all_single_2d.Proofs.StageFanout

/-! D1 (#1472). Positions in the exact staged history from a list of
ranks. The history alone gives occurrence order and marker additivity.
Using the source handoff also requires a run and a fresh marker. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Staging (book)

variable {p : Params}

/-- Locate the stage segment and release of a rank, followed by the
actual wait of any of its active senders in that same rank block. -/
theorem stage_witness {sms : Nat} {rs : List (Fin p.W)}
    (r i : Fin p.W) (hr : r ∈ rs) (hi : i.val < sms) :
    ∃ stage rel acq : Nat,
      (rs.flatMap (rankHistory p sms))[stage]? =
        some (.segment (copyAgentOf r) (p.stageSendReads r "input_tensor") (p.stageSendWrites r)) ∧
      (rs.flatMap (rankHistory p sms))[rel]? =
        some (.issued (copyAgentOf r) ⟨copyAgentOf r, (book r).release, .noValue⟩) ∧
      (rs.flatMap (rankHistory p sms))[acq]? =
        some (.issued (sendAgentOf r i) ⟨sendAgentOf r i, (book r).acquire, .noValue⟩) ∧
      stage < rel ∧ rel < acq := by
  obtain ⟨pre, post, rfl⟩ := List.append_of_mem hr
  let n := (pre.flatMap (rankHistory p sms)).length
  have hit : Occurrence.issued (sendAgentOf r i) ⟨sendAgentOf r i, (book r).acquire, .noValue⟩ ∈
      acquireHistory r (activePids p.W sms) ++ post.flatMap (rankHistory p sms) := by
    apply List.mem_append_left
    exact List.mem_flatMap.mpr ⟨i, mem_activePids.mpr hi, by simp⟩
  obtain ⟨j, hj⟩ := List.mem_iff_getElem?.mp hit
  refine ⟨n, n + 1, n + (j + 2), ?_, ?_, ?_, by omega, by omega⟩
  · rw [List.flatMap_append, List.getElem?_append_right le_rfl, Nat.sub_self]
    simp [rankHistory]
  · rw [List.flatMap_append, List.getElem?_append_right (Nat.le_add_right n 1),
      Nat.add_sub_cancel_left]
    simp [rankHistory]
  · rw [List.flatMap_append, List.getElem?_append_right (Nat.le_add_right n (j + 2)),
      Nat.add_sub_cancel_left]
    simpa only [List.flatMap_cons, rankHistory, List.cons_append, List.getElem?_cons_succ] using hj

/-- The payload copy cannot touch the private marker. Among the remaining
occurrences, the only writes are atomic release adds. -/
theorem stage_additive (sms : Nat) (rs : List (Fin p.W)) (r : Fin p.W) :
    ∀ x ∈ rs.flatMap (rankHistory p sms), x.onlyAddsTo (.word (book r).word) := by
  intro x hx
  obtain ⟨s, _, hs⟩ := List.mem_flatMap.mp hx
  simp only [rankHistory, List.mem_cons] at hs
  rcases hs with rfl | rfl | acq
  · simp [Occurrence.onlyAddsTo, Params.stageSendWrites, sendAddr, book]
  · simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, CurrentStreamOrder.Bookkeeping.release]
  · obtain ⟨i, _, hi⟩ := List.mem_flatMap.mp acq
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hi
    rcases hi with rfl | rfl <;>
      simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, CurrentStreamOrder.Bookkeeping.acquire]

#axiomsClean stage_witness
/--
info: Trust assumptions used by stage_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions stage_witness

#axiomsClean stage_additive
/--
info: Trust assumptions used by stage_additive:
  none
-/
#guard_msgs in
#print_trust_assumptions stage_additive

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
