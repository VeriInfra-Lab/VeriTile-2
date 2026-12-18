import bench.dist.moe.all_to_all_single_2d.Proofs.StageReplay
import bench.dist.moe.all_to_all_single_2d.Proofs.GridCompleted

/-! D1 #1472. Preserve the full delivery coverage of an observed wait
when replaying the grid after the staging prefix. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist Layout
open Grid (deliveries)
open HostBarrier (sendAgent)

/-- The marker prefix has no deliveries. Translating the grid moves
both each delivery occurrence and its initiation ticket by the prefix
length, leaving the per-sender transfer list and the fired wait intact. -/
theorem covered_shift {p : Params} {sms : Nat} {s pid : Fin p.W} {h hist : History} {b : Agent}
    (pre : Markers h) (ok : Grid.Covered p sms s pid hist b) :
    Grid.Covered p sms s pid (h ++ hist.map (shiftEvent h.length)) b := by
  have empty : deliveries (sendAgent s pid) h = [] := by
    apply List.filterMap_eq_nil_iff.mpr
    intro x hx
    have marker := pre x hx
    cases x with
    | delivered =>
      simp [Occurrence.event?, CurrentStreamOrder.Bookkeeping.release,
        CurrentStreamOrder.Bookkeeping.acquire] at marker
    | _ => rfl
  have same (xs : History) :
      deliveries (sendAgent s pid) (xs.map (shiftEvent h.length)) =
        deliveries (sendAgent s pid) xs := by
    unfold deliveries
    rw [List.filterMap_map]
    congr 1
    funext x
    cases x <;> rfl
  obtain ⟨j, wait, plan, last, before⟩ := ok
  refine ⟨h.length + j, ?_, ?_, ?_, ?_⟩
  · rw [List.getElem?_append_right (Nat.le_add_right _ _), Nat.add_sub_cancel_left,
      List.getElem?_map, wait]
    rfl
  · rw [List.take_length_add_append, ← List.map_take]
    unfold deliveries at empty ⊢
    rw [List.filterMap_append, empty, List.nil_append]
    rw [← same (hist.take j)] at plan
    exact plan
  · rw [List.drop_length_add_append, ← List.map_drop, same, last]
  · intro d hd
    obtain ⟨i, start, lt, hit⟩ := before d hd
    refine ⟨h.length + i, h.length + start, Nat.add_lt_add_left lt _, ?_⟩
    rw [List.getElem?_append_right (Nat.le_add_right _ _), Nat.add_sub_cancel_left,
      List.getElem?_map, hit]
    rfl

#axiomsClean covered_shift
/--
info: Trust assumptions used by covered_shift:
  none
-/
#guard_msgs in
#print_trust_assumptions covered_shift

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
