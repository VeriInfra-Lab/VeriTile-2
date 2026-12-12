import bench.dist.tutorials.T04.Proofs.GuardedMatched
import bench.dist.tutorials.T04.Proofs.GuardedSound
import bench.dist.tutorials.T04.Proofs.WholeCorrect

/-! # K6 guarded safety and progress (#1452) -/
namespace VeriTile.Bench.T04.WholeLaunch
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath WholeView WholeSim WholeStage

noncomputable section

open WholeCorrect WholeInit

variable {c : Bool} {bank roundCount : Nat} {sizes : Nat → Nat → Nat}
  {w : CellWrites} {σ : DistState}

/-- UNSIGNED. Safety for both guarded launches at the inputs and B3(b)
ordering hypothesis of the raw whole-launch result. -/
theorem guarded_safe (adm : Admissible c bank roundCount sizes σ w) (reach : ShmemReach)
    (hinit : (proj c bank roundCount sizes).InitializedSignals σ)
    (hfresh : HostReturnGrid.FreshSignals (proj c bank roundCount sizes) σ)
    (hjoin0 : HostReturnGrid.InitializedJoinWords 2 σ)
    (stream : Fin 2 → CurrentStreamOrder.StreamId) (launchAt readAt : Fin 2 → Nat)
    (orders : ∀ d : Fin 2,
      Assumption.same_rank_current_stream_order (HostReturnGrid.joinUse c d (stream d) (launchAt d) (readAt d))) :
    Safe (guardedLaunch c bank roundCount sizes reach w) σ := by
  refine ⟨guardedLaunch_soundLaunch .., ?_, ?_⟩
  · intro cs f run
    exact whole_drf adm reach hfresh hjoin0 stream launchAt readAt orders cs f
      ((guarded_matched reach adm).mp run)
  · intro cs f run fault
    have raw := (guarded_matched reach adm).mp run
    exact whole_no_fault adm reach hinit hfresh hjoin0 cs f raw (guarded_fault adm raw fault)

/-- UNSIGNED. Prefix completion uses the join initialization and no
stream-order assumption. -/
theorem guarded_can_complete (adm : Admissible c bank roundCount sizes σ w) (reach : ShmemReach)
    (hjoin0 : HostReturnGrid.InitializedJoinWords 2 σ) :
    CanCompleteFromEveryPrefix (guardedLaunch c bank roundCount sizes reach w) σ := by
  intro cs f run
  have raw := (guarded_matched reach adm).mp run
  obtain ⟨tail, g, more, done⟩ := whole_can_complete adm reach hjoin0 cs f raw
  exact ⟨tail, g, (suffix_matched adm raw).mpr more, done⟩

theorem guarded_completes (adm : Admissible c bank roundCount sizes σ w) (reach : ShmemReach)
    (hjoin0 : HostReturnGrid.InitializedJoinWords 2 σ)
    (safe : Safe (guardedLaunch c bank roundCount sizes reach w) σ) :
    Completes (guardedLaunch c bank roundCount sizes reach w) σ := by
  obtain ⟨cs, f, run, done⟩ := guarded_can_complete adm reach hjoin0 [] _ (.nil _)
  exact ⟨cs, f, run, done, safe.2.1 cs f run⟩

open private runPosition programEvents mem_history_of_mem_programEvents
  from bench.dist.tutorials.T04.Proofs.HostReturnGrid in
/-- Every projected event, including each wait, occurs in a completed
guarded trace. This compares events only, as the quiet's actor changes. -/
theorem guarded_plan_fires (adm : Admissible c bank roundCount sizes σ w) (reach : ShmemReach)
    {cs : Schedule} {f : Config PC}
    (run : Run (guardedLaunch c bank roundCount sizes reach w)
      ((guardedLaunch c bank roundCount sizes reach w).initial σ) cs f)
    (done : Complete f) (a : Agent) (x : Emission)
    (hx : x ∈ HostReturnGrid.plan (proj c bank roundCount sizes) a) :
    x.event ∈ f.trace.map Prod.snd := by
  obtain ⟨sp, runP, sim, hc, _⟩ := whole_matched adm reach ((guarded_matched reach adm).mp run)
  have pos := runPosition runP a
  rw [(hc.mp done).1 a] at pos
  have h : x ∈ programEvents sp.history a := by
    change programEvents sp.history a = HostReturnGrid.plan (proj c bank roundCount sizes) a at pos
    rwa [pos]
  obtain ⟨_, _, issued⟩ := mem_history_of_mem_programEvents h
  rw [sim.mach.trace]
  exact List.mem_map.mpr ⟨(x.actor, x.event), List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? issued, rfl⟩, rfl⟩

#axiomsClean guarded_plan_fires
#print_trust_assumptions guarded_plan_fires
#axiomsClean guarded_safe
#axiomsClean guarded_can_complete
#axiomsClean guarded_completes
#print_trust_assumptions guarded_safe
#print_trust_assumptions guarded_can_complete

end
end VeriTile.Bench.T04.WholeLaunch
