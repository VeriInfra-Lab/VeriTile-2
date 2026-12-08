/- Regressions for #55: how today's happens-before treats a non-blocking put whose
completion sets a signal word. A load of the destination before the acquire
wait on that signal races with the delivery; after the wait it is ordered.
The same pair for the M6 edge (#1228): a member that loads a put's destination
before its PE-barrier return races with the delivery; after the return it is
ordered, through `BarrierCompletionEdge` and program order.

The histories have the shape of runs from `Launch.initial`: every agent starts
with its leading segment, and the delivery records the position of its
initiation. They are written by hand, not derived from a particular launch. -/
import VeriTile.Dist
import tests.lean.dist.HBRound

namespace VeriTile.Tests.HBAsyncRegression
open VeriTile.Dist
open VeriTile.Tests.HBRound (withRoster)

/-- A put of the cells `[src]` to `[dst]` whose completion sets the signal word `sig`. -/
def put (src dst sig : Addr) : Transfer :=
  ⟨[src], [dst], Bool.true, some ⟨.word sig, .set, 1, .atomic .sys .release⟩⟩

def waitSig (b : Agent) (sig : Addr) : Occurrence :=
  .issued b ⟨b, .wait (.word sig) .ge 1 (.atomic .sys .acquire), .noValue⟩

/-- `a` initiates the put (position 1) and the engine delivers it (position 2);
the reader's leading segment loads the destination (position 3) before it waits
on the completion signal (position 4). -/
def early (a b : Agent) (src dst sig : Addr) : History :=
  [.segment a ∅ ∅, .issued a ⟨a, .initiate (put src dst sig), .noValue⟩,
    .delivered a (put src dst sig) 1, .segment b {dst} ∅, waitSig b sig]

/-- As `early`, but the reader waits (position 4) before it loads (position 5). -/
def waited (a b : Agent) (src dst sig : Addr) : History :=
  [.segment a ∅ ∅, .issued a ⟨a, .initiate (put src dst sig), .noValue⟩,
    .delivered a (put src dst sig) 1, .segment b ∅ ∅, waitSig b sig, .segment b {dst} ∅]

/-- Negative: the delivery is not HB-before the early load, so the two race. -/
theorem early_read_races (l : Launch P) (a b : Agent) (src dst sig : Addr) :
    ¬ HB l (early a b src dst sig) dst 2 3 ∧ DataRace l (early a b src dst sig) := by
  have unordered : ¬ HB l (early a b src dst sig) dst 2 3 := by
    intro hb
    cases hb with
    | single e =>
      obtain ⟨x, y, hx, hy, _, po | round | del | sync | count | m6 | quiet⟩ := e
      all_goals simp [early] at hx hy; subst x; subst y
      · simp [Occurrence.program?] at po
      · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := round
        simp [early, Occurrence.event?] at dst
      · obtain ⟨_,_,bad,_⟩ := del
        simp [Occurrence.event?] at bad
      · obtain ⟨_,_,_,_,_,bad,_⟩ := sync
        simp [Occurrence.event?] at bad
      · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := count
        simp [early, Occurrence.event?] at dst
      · obtain ⟨_, edge⟩ := m6.round
        obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := edge
        simp [early, Occurrence.event?] at dst
      · obtain ⟨_, _, _, _, dst, -, -⟩ := quiet.target
        simp [early, Occurrence.event?] at dst
    | tail first last =>
      have := HB.lt first; have := HB.lt (Relation.TransGen.single last)
      omega
  refine ⟨unordered, 2, 3, _, _, dst, .store, .load, .plain, .plain, by decide, rfl, rfl, ?_, rfl,
    Or.inl rfl, by simp [Mode.AtomicFor], unordered⟩
  simp [Occurrence.access, Event.accesses, put]

/-- Positive: waiting on the completion signal orders the delivery before the
later load, through `SyncEdge.hb_of_readsFrom` and then program order. -/
theorem waited_read_ordered (l : Launch P) (a b : Agent) (src dst sig : Addr) :
    HB l (waited a b src dst sig) dst 2 5 := by
  have sync : HB l (waited a b src dst sig) dst 2 4 := by
    refine SyncEdge.hb_of_readsFrom (rel := (a, .complete (put src dst sig)))
      (acq := (b, .wait (.word sig) .ge 1 (.atomic .sys .acquire))) (c := .word sig)
      (m := .atomic .sys .release) ?_ rfl rfl ?_ ?_
    · exact ⟨.word sig, .atomic .sys .release, .atomic .sys .acquire,
        by simp [Event.releaseOf?, put], rfl,
        by simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires]⟩
    · simp [Event.releaseOf?, put]
    · refine ⟨by decide, fun k x lo hi hk => ?_, by simp [Counter.IsBarrier]⟩
      obtain rfl : k = 3 := by omega
      simp [waited] at hk; subst hk
      intro kind m access
      cases kind <;> cases m <;> simp [Occurrence.access] at access
  exact sync.trans (.single ⟨_, _, rfl, rfl, by decide, Or.inl ⟨b, rfl, rfl⟩⟩)

#print axioms early_read_races
#print axioms waited_read_ordered

/-! ### The M6 edge (#1228): the PE barrier completes the caller's put -/

def pa : Agent := .cta ⟨0, [0]⟩
def pb : Agent := .cta ⟨1, [0]⟩
def bsrc : Addr := ⟨.global 0, "s", 0⟩
/-- On `pb`'s rank, so `Mode.Pairs` holds under either reach. -/
def bdst : Addr := ⟨.global 1, "d", 0⟩

/-- `putmem_nbi_block`: completion on the issuer's delivery count (M1). -/
def bput : Transfer := ⟨[bsrc], [bdst], Bool.true, some ⟨.delivered pa, .add, 1, .shmem .release⟩⟩

def arrive (x : Agent) : Occurrence := .issued x ⟨x, .bump ⟨.rendezvous 1, .add, 1, .shmem .release⟩, .noValue⟩
def leave (x : Agent) : Occurrence := .issued x ⟨x, .wait (.rendezvous 1) .ge 2 (.shmem .acquire), .noValue⟩

/-- `pa` puts and the put is delivered (position 2); `pb`'s leading segment loads the
destination (position 3) before both members pass the PE barrier (`pb` returns at 6). -/
def barrierEarly : History :=
  [.segment pa ∅ ∅, .issued pa ⟨pa, .initiate bput, .noValue⟩, .delivered pa bput 1,
    .segment pb {bdst} ∅, arrive pa, arrive pb, leave pb]

/-- As `barrierEarly`, but `pb` loads (position 7) after its return. -/
def barrierWaited : History :=
  [.segment pa ∅ ∅, .issued pa ⟨pa, .initiate bput, .noValue⟩, .delivered pa bput 1,
    .segment pb ∅ ∅, arrive pa, arrive pb, leave pb, .segment pb {bdst} ∅]

/-- Negative: the M6 edge ends at the return, so the load before it races with the
delivery, under every launch. -/
theorem barrier_early_read_races (l : Launch P) :
    ¬ HB l barrierEarly bdst 2 3 ∧ DataRace l barrierEarly := by
  have unordered : ¬ HB l barrierEarly bdst 2 3 := by
    intro hb
    cases hb with
    | single e =>
      obtain ⟨x, y, hx, hy, _, po | round | del | sync | count | m6 | quiet⟩ := e
      all_goals simp [barrierEarly] at hx hy; subst x; subst y
      · simp [Occurrence.program?] at po
      · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := round
        simp [barrierEarly, Occurrence.event?] at dst
      · obtain ⟨_,_,bad,_⟩ := del
        simp [Occurrence.event?] at bad
      · obtain ⟨_,_,_,_,_,bad,_⟩ := sync
        simp [Occurrence.event?] at bad
      · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := count
        simp [barrierEarly, Occurrence.event?] at dst
      · -- destructured in place (not through `.round`), so the target clause is what is used
        obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := m6
        simp [barrierEarly, Occurrence.event?] at dst
      · obtain ⟨_, _, _, _, dst, -, -⟩ := quiet.target
        simp [barrierEarly, Occurrence.event?] at dst
    | tail first last =>
      have := HB.lt first; have := HB.lt (Relation.TransGen.single last)
      omega
  refine ⟨unordered, 2, 3, _, _, bdst, .store, .load, .plain, .plain, by decide, rfl, rfl, ?_, rfl,
    Or.inl rfl, by simp [Mode.AtomicFor], unordered⟩
  simp [Occurrence.access, Event.accesses, bput]

/-- Positive control: with the roster `[pa, pb]` on the barrier counter, the delivery
reaches `pb`'s return by the M6 edge, and the later load by program order. -/
theorem barrier_waited_read_ordered (base : Launch P) :
    HB (withRoster base (.rendezvous 1) [pa, pb]) barrierWaited bdst 2 7 := by
  have edge : BarrierCompletionEdge (withRoster base (.rendezvous 1) [pa, pb]) barrierWaited bdst 2 6 := by
    refine ⟨pa, bput, 1, 4, 1, .release, rfl, by decide, rfl, ?_⟩
    refine ⟨.rendezvous 1, pa, pb, .shmem .release, .shmem .acquire, [pa, pb], 1,
      trivial, by simp [withRoster], by decide, by simp, by simp,
      by simp [withRoster, Launch.initialCount], by decide, by decide, rfl, rfl, ?_, ?_, ?_⟩
    · intro x hx ae hae bump hb hc
      simp [barrierWaited, arrive, leave] at hx
      rcases hx with rfl | rfl | rfl | rfl | rfl | rfl <;>
        simp [Occurrence.event?] at hae <;> subst hae <;> simp [Event.bump?, bput] at hb <;>
        subst hb <;> simp at hc ⊢
    · simp [barrierWaited, arrive, leave, Occurrence.event?, Event.bump?, bput, pa, pb]
    · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, bdst, pb, Agent.rankOf]
  exact (Relation.TransGen.single ⟨_, _, rfl, rfl, by decide,
      .inr (.inr (.inr (.inr (.inr (.inl edge)))))⟩).trans
    (.single ⟨_, _, rfl, rfl, by decide, Or.inl ⟨pb, rfl, rfl⟩⟩)

#axiomsClean barrier_early_read_races
#axiomsClean barrier_waited_read_ordered

end VeriTile.Tests.HBAsyncRegression
