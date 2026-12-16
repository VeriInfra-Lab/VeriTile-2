import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedWide
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedTrace

/-! In D2 every original access, including transfer delivery, is outside
the partial-sum scratch. Only receive rows can be in flight. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist VeriTile.Triton LaunchModel FixedPart PerThreadModel PerThreadBehaves

variable {P : Params} {T : Nat} {hT : 2 ≤ T} {reach : ShmemReach} {w : CellWrites}
  {init : DistState} {sc : Schedule} {f : Config Nat}

theorem base_free
    (run : Run (base T hT P reach w) ((base T hT P reach w).initial init) sc f) :
    ScratchFree f.history := by
  intro o ho p k m acc
  obtain ⟨i,hi⟩ := List.mem_iff_getElem?.mp ho
  rcases occ_classify (perThread_structural T hT P) run hi acc with hc | ⟨r,pid,_,_,fixed⟩
  · rcases pt_compOcc_acc run hi hc acc with
      (⟨r,_,he,_⟩ | ⟨_,_,_,hr,_⟩ | ⟨_,_,_,_,hr⟩) |
      (⟨_,_,_,_,_,_,hr⟩ | ⟨_,_,_,_,_,_,hr⟩ | ⟨_,_,_,_,_,_,hr⟩)
    · rcases he with rfl | rfl <;> exact of_decide_eq_true rfl
    · rw [hr]; exact of_decide_eq_true rfl
    · rcases hr with h | h <;> rw [h] <;> exact of_decide_eq_true rfl
    · rcases hr with h | h <;> rw [h] <;> exact of_decide_eq_true rfl
    · rw [hr]; exact of_decide_eq_true rfl
    · rw [hr]; exact of_decide_eq_true rfl
  · rcases fixed with ⟨_,_,_,t,_,addr,_⟩ | ⟨t,_,_,_,transfer⟩
    · rcases addr with rfl | rfl | rfl <;> exact of_decide_eq_true rfl
    · rcases transfer with ⟨_,dst⟩ | ⟨_,src⟩
      · obtain ⟨_,_,rfl⟩ := List.mem_map.mp dst
        exact of_decide_eq_true rfl
      · obtain ⟨_,_,rfl⟩ := List.mem_map.mp src
        exact of_decide_eq_true rfl

theorem base_flight : FlightFree (base T hT P reach w) := by
  intro init sc f run p hp
  exact not_inFlight (perThread_structural T hT P) run (by rw [hp]; exact of_decide_eq_true rfl)

#axiomsClean base_free
#axiomsClean base_flight

end VeriTile.Bench.AllToAllVdev2DOffset.Composed
