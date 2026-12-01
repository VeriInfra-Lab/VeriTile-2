/- Regressions for #55: how today's happens-before treats a non-blocking put whose
completion sets a signal word. A load of the destination before the acquire
wait on that signal races with the delivery; after the wait it is ordered. -/
import VeriTile.Dist

namespace VeriTile.Tests.HBAsyncRegression
open VeriTile.Dist

/-- A put of the cells `[src]` to `[dst]` whose completion sets the signal word `sig`. -/
def put (src dst sig : Addr) : Transfer :=
  ⟨[src], [dst], Bool.true, some ⟨.word sig, .set, 1, .atomic .sys .release⟩⟩

def waitSig (b : Agent) (sig : Addr) : Occurrence :=
  .issued b ⟨b, .wait (.word sig) .ge 1 (.atomic .sys .acquire), .noValue⟩

/-- Negative: the reader loads the destination after the delivery is in the
history but before it waits on the completion signal. -/
theorem early_read_races (l : Launch P) (a b : Agent) (src dst sig : Addr) :
    let t := put src dst sig
    DataRace l [.issued a ⟨a, .initiate t, .noValue⟩, .delivered a t 0,
      .segment b {dst} ∅, waitSig b sig] := by
  intro t
  refine ⟨1, 2, _, _, dst, .store, .load, .plain, .plain, by decide, rfl, rfl, ?_, rfl,
    Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  · simp [Occurrence.access, Event.accesses, t, put]
  · intro hb
    cases hb with
    | single e =>
      obtain ⟨x, y, hx, hy, _, po | round | del | sync | count⟩ := e
      all_goals simp at hx hy; subst x; subst y
      · simp [Occurrence.program?] at po
      · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := round
        simp [Occurrence.event?] at dst
      · obtain ⟨_,_,bad,_⟩ := del
        simp [Occurrence.event?] at bad
      · obtain ⟨_,_,_,_,_,bad,_⟩ := sync
        simp [Occurrence.event?] at bad
      · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := count
        simp [Occurrence.event?] at dst
    | tail first last =>
      have := HB.lt first; have := HB.lt (Relation.TransGen.single last)
      omega

/-- Positive: waiting on the completion signal orders the delivery before the
later load, through `SyncEdge.hb_of_readsFrom` and then program order. -/
theorem waited_read_ordered (l : Launch P) (a b : Agent) (src dst sig : Addr) :
    let t := put src dst sig
    HB l [.issued a ⟨a, .initiate t, .noValue⟩, .delivered a t 0,
      waitSig b sig, .segment b {dst} ∅] dst 1 3 := by
  intro t
  have sync : HB l [.issued a ⟨a, .initiate t, .noValue⟩, .delivered a t 0,
      waitSig b sig, .segment b {dst} ∅] dst 1 2 := by
    refine SyncEdge.hb_of_readsFrom (rel := (a, .complete t))
      (acq := (b, .wait (.word sig) .ge 1 (.atomic .sys .acquire))) (c := .word sig)
      (m := .atomic .sys .release) ?_ rfl rfl ?_ ?_
    · exact ⟨.word sig, .atomic .sys .release, .atomic .sys .acquire,
        by simp [Event.releaseOf?, t, put], rfl,
        by simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires]⟩
    · simp [Event.releaseOf?, t, put]
    · exact ⟨by decide, fun k x lo hi => by omega⟩
  exact sync.trans (.single ⟨_, _, rfl, rfl, by decide, Or.inl ⟨b, rfl, rfl⟩⟩)

#print axioms early_read_races
#print axioms waited_read_ordered

end VeriTile.Tests.HBAsyncRegression
