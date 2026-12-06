import tests.lean.dist.CountingRuns
import tests.lean.dist.IndexQueueSound
import tests.lean.dist.Tutorial05K10

namespace VeriTile.Tests.Counting
open VeriTile.Dist
open VeriTile.Triton (MemCell)
open VeriTile.Tests.FetchAddObservation (putCellWrites emptySound)
open private paint paint_confined from tests.lean.dist.Tutorial05K10

private theorem storeSound (c : Cta) (p : Addr) (visible : ViewName.Visible (.cta c) p) :
    (⟨.cta c, fun s => some (s.putCell p dataValue), fun _ => ∅, fun _ => {p}⟩ : Segment).FootprintSound := by
  constructor
  · intro s t run q outside
    cases run
    exact s.cell_putCell_ne (fun h => outside h) dataValue
  · intro s t run
    cases run
    have painted : s.putCell p dataValue = paint s {p} (fun _ => dataValue) := by
      unfold DistState.putCell paint
      congr 1
      funext q
      by_cases same : q = p <;> simp [Function.update, same]
    refine ⟨?_, fun a _ _ => ?_⟩
    · rw [painted]; exact paint_confined _ _ _ _ (fun q h => (Set.mem_singleton_iff.mp h) ▸ visible)
    · cases a <;> rfl
  · intro s t _ loc
    refine ⟨rfl,rfl,?_⟩
    intro final run
    cases run
    refine ⟨_,rfl,?_,?_⟩
    · intro q member
      obtain rfl := Set.mem_singleton_iff.mp member
      simp
    · exact congrArg (fun b : VeriTile.Triton.BlockState =>
        {b with mem := ((t.putCell p dataValue).view (.cta c)).mem}) loc

private theorem readSound (a : Agent) :
    (⟨a, executeSegment putCellWrites .reader true, fun _ => reads .reader true,
      fun _ => writes .reader true⟩ : Segment).FootprintSound := by
  have ran (s t) (h : executeSegment putCellWrites .reader true s = some t) :
      (s.cell (payload .left)).readAs .nat = some 1 ∧
      (s.cell (payload .right)).readAs .nat = some 1 ∧ s = t := by
    unfold executeSegment at h
    split_ifs at h <;> simp_all
  constructor
  · intro s t run _ _; rw [← (ran _ _ run).2.2]
  · intro s t run
    rw [← (ran _ _ run).2.2]
    exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
  · intro s t cells loc
    refine ⟨rfl,rfl,?_⟩
    intro out run
    obtain ⟨left,right,rfl⟩ := ran _ _ run
    rw [cells (payload .left) (by simp [reads])] at left
    rw [cells (payload .right) (by simp [reads])] at right
    exact ⟨t,by simp [executeSegment,left,right],fun _ h => False.elim h,loc⟩

private theorem counter_sound : SoundLaunch (counterLaunch putCellWrites) := by
  apply G1QueueRefinement.SingletonProgram.sound
  · intro a fin s h t k emitted
    cases code : roleOf a with
    | none => simp [counterLaunch,code] at emitted
    | some r =>
      obtain rfl := of_role code
      cases fin <;> simp [counterLaunch] at emitted
      obtain ⟨rfl,rfl,_⟩ := emitted
      cases r <;> exact ⟨rfl,rfl⟩
  · intro _ _ _ _ _ _; rfl
  · intro a fin
    cases code : roleOf a with
    | none => cases fin
              · simpa [counterLaunch,code,executeSegment,reads,writes,FetchAddObservation.emptySegment]
                  using emptySound a
              · simpa [counterLaunch,code] using readSound a
    | some r =>
      obtain rfl := of_role code
      cases r <;> cases fin
      all_goals first
        | exact storeSound _ _ (by decide)
        | exact emptySound _
        | exact readSound _
  · intro a c started ca
    obtain ⟨r,hr⟩ : ∃ r, roleOf a = some r := by
      cases hr : roleOf a <;> simp_all [counterLaunch]
    obtain rfl := of_role hr
    cases r <;> cases ca <;> rfl
  · -- #818 B: the word counter is not a barrier, and there is no roster.
    refine Launch.BarrierFree.rosters fun x ⟨a, pc, _, h, t, k, e, hx⟩ => ?_
    simp only [counterLaunch] at e
    split at e
    · cases e
    · simp only [Next.emitGroup.injEq] at e
      obtain ⟨rfl, rfl, -⟩ := e
      obtain rfl := List.mem_singleton.mp hx
      refine ⟨fun b hb => ?_, fun _ _ _ _ _ _ => rfl, fun _ _ ht => ?_⟩
      · unfold emission at hb
        split at hb <;> simp [Event.bump?] at hb
        subst hb; simp [Counter.IsBarrier]
      · unfold emission at ht
        split at ht <;> simp at ht

/-- The three active CTAs have sound singleton steps. From an actual zero word,
every scheduler prefix is race-free and each stopped agent is legitimately blocked. -/
theorem counterSafe (s : DistState) (zero : (s.cell flag).readAs .nat = some 0) :
    Safe (counterLaunch putCellWrites) s :=
  ⟨counter_sound, (counterDetRaceFree _ _ zero).1, fun _ _ run => counter_no_fault _ _ zero run⟩

#axiomsClean counterSafe
end VeriTile.Tests.Counting
