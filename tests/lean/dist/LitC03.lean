/- #55 F2 (user decision of 2026-12-01): LIT-c03 of `documents/dist/LitmusTable.md`
(put, `fence`, put-with-signal; the reader waits for the signal and loads the
first put's destination) is outside DRF's accepted scope. The history below is
reachable from every initial state and is a `DataRace`. -/
import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.LitC03
open VeriTile.Dist
open VeriTile.Triton (MemCell)
open private deliverMemory bumpMem from VeriTile.Dist.Exec

def W : Agent := .cta ⟨0, [0]⟩
def R : Agent := .cta ⟨1, [0]⟩
def aSrc : Addr := ⟨.global 0, "a", 0⟩
def aDst : Addr := ⟨.global 1, "a", 0⟩
def bSrc : Addr := ⟨.global 0, "b", 0⟩
def bDst : Addr := ⟨.global 1, "b", 0⟩
def sig : Addr := ⟨.global 1, "sig", 0⟩

/-- `putmem_block(a, a, 1)`: blocking, completion bound to the delivery counter (lowerCopy `.put`). -/
def t1 : Transfer := ⟨[aSrc], [aDst], Bool.false, some ⟨.delivered W, .add, 1, .shmem .release⟩⟩
/-- `putmem_signal_block(b, b, sig, 1, SET)`: blocking, completion sets the signal word. -/
def t2 : Transfer := ⟨[bSrc], [bDst], Bool.false, some ⟨.word sig, .set, 1, .shmem .release⟩⟩

def e1 : Emission := ⟨W, .initiate t1, .noValue⟩
def ef : Emission := ⟨W, .fence (.shmem .release), .noValue⟩
def e2 : Emission := ⟨W, .initiate t2, .noValue⟩
def ew : Emission := ⟨R, .wait (.word sig) .eq 1 (.shmem .acquire), .noValue⟩

def empty (a : Agent) : Segment := ⟨a, some, fun _ => ∅, fun _ => ∅⟩
def readA : Segment := ⟨R, some, fun _ => {aDst}, fun _ => ∅⟩

def writer : AgentProgram Nat :=
  ⟨fun _ => empty W, fun pc _ => match pc with
    | 0 => .emitGroup e1 [] (fun _ => 1)
    | 1 => .emitGroup ef [] (fun _ => 2)
    | 2 => .emitGroup e2 [] (fun _ => 3)
    | _ => .finish⟩

def reader : AgentProgram Nat :=
  ⟨fun pc => if pc = 0 then empty R else readA,
   fun pc _ => if pc = 0 then .emitGroup ew [] (fun _ => 1) else .finish⟩

def launch (w : CellWrites) : Launch Nat where
  program a := if a = W then writer else reader
  start a := if a = W ∨ a = R then some 0 else none
  symm := fun _ => Bool.true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

/-- The history of the schedule: the writer runs to its end, the engine delivers
`t1` (forced first by the fence) and then `t2`, and the reader waits and loads. -/
def H : History :=
  [.segment W ∅ ∅, .issued W e1, .segment W ∅ ∅, .issued W ef, .segment W ∅ ∅, .issued W e2,
   .segment W ∅ ∅, .delivered W t1 1, .delivered W t2 5,
   .segment R ∅ ∅, .issued R ew, .segment R {aDst} ∅]

private theorem accBy {symm : VeriTile.Triton.RegionName → Bool} {a : Agent} {e : Event}
    (h : ∀ x ∈ e.accesses, AccessibleAt symm a x.2.1) : e.AccessibleBy symm a :=
  fun _ _ _ mem => h _ mem

private theorem avail {tr : Trace} {e : Event} (h : ∀ x ∈ e.accesses, ¬ InFlight tr x.2.1) :
    ∀ k p m, (k,p,m) ∈ e.accesses → ¬ InFlight tr p :=
  fun _ _ _ mem => h _ mem

private theorem noFlight {tr : Trace} {p : Addr} (h : ∀ x ∈ tr, ∀ t, x.2 = .initiate t → p ∉ t.dst) :
    ¬ InFlight tr p := by
  rintro ⟨t, pos, mem⟩
  have : tr.countP (fun x => x.2 = .initiate t) = 0 :=
    List.countP_eq_zero.2 (fun x hx eq => h x hx t (by simpa using eq) mem)
  simp [Transfer.pending, this] at pos

private theorem settled {tr : Trace} {p : Addr}
    (h : ∀ t, p ∈ t.dst → tr.countP (fun x => x.2 = .initiate t) ≤ tr.countP (fun x => x.2 = .complete t)) :
    ¬ InFlight tr p := by
  rintro ⟨t, pos, mem⟩
  have := h t mem
  simp only [Transfer.pending] at pos
  omega

private theorem freeOf {e : Event} {os : List Outstanding}
    (h : ∀ x ∈ e.accesses, ∀ other ∈ os, x.2.1 ∉ other.transfer.dst) :
    ∀ k p m, (k,p,m) ∈ e.accesses → ∀ other ∈ os, p ∉ other.transfer.dst :=
  fun _ _ _ mem => h _ mem

theorem reachable (w : CellWrites) (σ : DistState) :
    ∃ sched final, Run (launch w) ((launch w).initial σ) sched final ∧ final.history = H := by
  refine ⟨[.agent W, .agent W, .agent W, .agent W, .agent W, .agent W, .agent W, .delivery 1, .delivery 5,
    .agent R, .agent R, .agent R], ?final, ?run, ?hist⟩
  case run =>
    -- writer: segment, initiate t1
    apply Run.cons
    · exact step.segment (a := W) (pc := 0) (by simp [Launch.initial, launch]) rfl rfl
        (by simp [launch, writer, empty]) rfl
    apply Run.cons
    · exact step.fire (a := W) (h := e1) (t := []) (k := fun _ => 1)
        (by simp [Function.update, launch, writer, Next.cursor]) (by simp [e1, W, Agent.within, Agent.cta?])
        (.cons (accBy (by simp [Event.accesses, AccessibleAt, Accessible, Agent.rankOf, Launch.initial, launch, Function.update, Machine.trace, Occurrence.event?, e1, ef, e2, ew, t1, t2, W, R, aSrc, aDst, bSrc, bDst, sig]))
          (avail (by simp [Event.accesses, Launch.initial, launch, Function.update, Machine.trace, Occurrence.event?, e1, ef, e2, ew, t1, t2, W, R, aSrc, aDst, bSrc, bDst, sig]; exact noFlight (by simp [Event.accesses, Launch.initial, launch, Function.update, Machine.trace, Occurrence.event?, e1, ef, e2, ew, t1, t2, W, R, aSrc, aDst, bSrc, bDst, sig])))
          (by simp [PendingFence, e1]) (.initiate _ _ rfl) (.nil _))
    apply Run.cons
    · exact step.segment (a := W) (pc := 1) (by simp [Function.update]) rfl rfl
        (by simp [launch, writer, empty]) rfl
    apply Run.cons
    · exact step.fire (a := W) (h := ef) (t := []) (k := fun _ => 2)
        (by simp [Function.update, launch, writer, Next.cursor]) (by simp [ef, W, Agent.within, Agent.cta?])
        (.cons (by simp [Event.AccessibleBy, ef, Event.accesses])
          (by simp [ef, Event.accesses]) (by simp [PendingFence, ef]) (.fence _ _) (.nil _))
    apply Run.cons
    · exact step.segment (a := W) (pc := 2) (by simp [Function.update]) rfl rfl
        (by simp [launch, writer, empty]) rfl
    apply Run.cons
    · exact step.fire (a := W) (h := e2) (t := []) (k := fun _ => 3)
        (by simp [Function.update, launch, writer, Next.cursor]) (by simp [e2, W, Agent.within, Agent.cta?])
        (.cons (accBy (by simp [Event.accesses, AccessibleAt, Accessible, Agent.rankOf, Launch.initial, launch, Function.update, Machine.trace, Occurrence.event?, e1, ef, e2, ew, t1, t2, W, R, aSrc, aDst, bSrc, bDst, sig]))
          (avail (by simp [Event.accesses, Launch.initial, launch, Function.update, Machine.trace, Occurrence.event?, e1, ef, e2, ew, t1, t2, W, R, aSrc, aDst, bSrc, bDst, sig]; exact noFlight (by simp [Event.accesses, Launch.initial, launch, Function.update, Machine.trace, Occurrence.event?, e1, ef, e2, ew, t1, t2, W, R, aSrc, aDst, bSrc, bDst, sig])))
          (by simp [PendingFence, e2]) (.initiate _ _ rfl) (.nil _))
    apply Run.cons
    · exact step.segment (a := W) (pc := 3) (by simp [Function.update]) rfl rfl
        (by simp [launch, writer, empty]) rfl
    -- engine: t1 (start 1), then t2 (start 5)
    apply Run.cons
    · exact step.deliver (pre := [⟨W, t2, 5, some [σ.cell bSrc]⟩]) (o := ⟨W, t1, 1, some [σ.cell aSrc]⟩) (post := []) (b := ⟨.delivered W, .add, 1, .shmem .release⟩)
        (old := 0) (by simp [Launch.initial, t1, t2]) rfl (by simp [Machine.count?, Counter.value, Event.bump?, Launch.initialCount, Launch.initial, launch, Function.update, Machine.trace, Occurrence.event?, e1, ef, e2, ew, t1, t2, W, R, aSrc, aDst, bSrc, bDst, sig]) (by simp [FencedBefore])
        (by simp) (accBy (by simp [Event.accesses, Bump.accesses, AccessibleAt, Accessible, Agent.rankOf, Launch.initial, launch, Function.update, Machine.trace, Occurrence.event?, e1, ef, e2, ew, t1, t2, W, R, aSrc, aDst, bSrc, bDst, sig]))
        (freeOf (by simp [Event.accesses, Bump.accesses, t1, t2, aSrc, aDst, bDst]))
    apply Run.cons
    · exact step.deliver (pre := []) (o := ⟨W, t2, 5, some [σ.cell bSrc]⟩) (post := []) (b := ⟨.word sig, .set, 1, .shmem .release⟩)
        (old := 0) (by simp) rfl (by simp) (by simp)
        (by simp [t2, sig, bDst])
        (accBy (by simp [Event.accesses, Bump.accesses, SignalOp.kind, AccessibleAt, Accessible, Agent.rankOf, Launch.initial, launch, Function.update, Machine.trace, Occurrence.event?, e1, ef, e2, ew, t1, t2, W, R, aSrc, aDst, bSrc, bDst, sig]))
        (by simp)
    -- reader: segment, wait, load
    apply Run.cons
    · exact step.segment (a := R) (pc := 0) (by simp [Function.update, Launch.initial, launch, W, R]) rfl rfl
        (by simp [launch, reader, empty, W, R]) rfl
    apply Run.cons
    · exact step.fire (a := R) (h := ew) (t := []) (k := fun _ => 1)
        (by simp [Function.update, launch, reader, Next.cursor, W, R]) (by simp [ew, R, Agent.within, Agent.cta?])
        (.cons (accBy (by simp [Event.accesses, AccessibleAt, Accessible, Agent.rankOf, Launch.initial, launch, Function.update, Machine.trace, Occurrence.event?, e1, ef, e2, ew, t1, t2, W, R, aSrc, aDst, bSrc, bDst, sig]))
          (avail (by simp [Event.accesses, Launch.initial, launch, Function.update, Machine.trace, Occurrence.event?, e1, ef, e2, ew, t1, t2, W, R, aSrc, aDst, bSrc, bDst, sig]; exact noFlight (by simp [Event.accesses, Launch.initial, launch, Function.update, Machine.trace, Occurrence.event?, e1, ef, e2, ew, t1, t2, W, R, aSrc, aDst, bSrc, bDst, sig])))
          (by simp [PendingFence, ew]) (.wait _ _ _ _ _ 1 (by simp [Machine.count?, deliverMemory, bumpMem, CellWrites.read_same, SignalOp.apply, Launch.initial, launch, Function.update, Machine.trace, Occurrence.event?, e1, ef, e2, ew, t1, t2, W, R, aSrc, aDst, bSrc, bDst, sig]) rfl) (.nil _))
    apply Run.cons
    · refine step.segment (a := R) (pc := 1) (by simp [Function.update]) rfl rfl ?_ rfl
      intro p hp
      simp [launch, reader, readA, W, R] at hp
      subst hp
      refine ⟨by simp [AccessibleAt, Accessible, Agent.rankOf, launch, R, aDst], settled ?_⟩
      intro t mem
      by_cases h1 : t1 = t
      · subst h1; simp [Event.accesses, Launch.initial, launch, Function.update, Machine.trace, Occurrence.event?, e1, ef, e2, ew, t1, t2, W, R, aSrc, aDst, bSrc, bDst, sig]
      · by_cases h2 : t2 = t
        · subst h2; simp [t2, aDst, bDst] at mem
        · simp [Event.accesses, h1, h2, Launch.initial, launch, Function.update, Machine.trace, Occurrence.event?, e1, ef, e2, ew]
    exact .nil _
  case hist => rfl

/-- No occurrence of `H` acquires the delivery counter of `W`: nothing waits for `t1`. -/
theorem noAcquireDelivered : ∀ y ∈ H, ∀ e, y.event? = some e → ∀ m, e.2.acquireOf? ≠ some (.delivered W, m) := by
  intro y hy e he m
  simp only [H, List.mem_cons, List.not_mem_nil, or_false] at hy
  rcases hy with h|h|h|h|h|h|h|h|h|h|h|h <;> subst h <;>
    simp [Occurrence.event?, e1, ef, e2, ew] at he <;> subst he <;>
    simp [Event.acquireOf?, AccessKind.reads]

/-- No occurrence of `H` is a `ge` wait on a rendezvous counter: `H` has no PE barrier, so
no M6 edge (#1091) ends in it. -/
theorem noBarrierWait : ∀ y ∈ H, ∀ e, y.event? = some e → ∀ n c m, e.2 ≠ .wait (.rendezvous n) .ge c m := by
  intro y hy e he n c m hw
  simp only [H, List.mem_cons, List.not_mem_nil, or_false] at hy
  rcases hy with h|h|h|h|h|h|h|h|h|h|h|h <;> subst h <;>
    simp [Occurrence.event?, e1, ef, e2, ew] at he <;> subst he <;>
    simp_all

/-- The delivery of `t1` (position 7) starts no happens-before edge. -/
theorem noEdgeFromFirstDelivery (l : Launch P) (p : Addr) (k : Nat) : ¬ DirectHB l H p 7 k := by
  rintro ⟨x, y, hx, hy, _, po | round | del | sync | count | m6 | quiet⟩
  all_goals simp [H] at hx; subst hx
  · simp [Occurrence.program?] at po
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,src,_⟩ := round
    simp [H, Occurrence.event?] at src
  · obtain ⟨_,_,bad,_⟩ := del
    simp [Occurrence.event?] at bad
  · obtain ⟨a, b, c, m, ha, hb, rel, _, edge⟩ := sync
    simp [Occurrence.event?] at ha; subst ha
    simp [Event.releaseOf?, t1] at rel; obtain ⟨rfl, rfl⟩ := rel
    obtain ⟨c', mr, ma, r', acq, _⟩ := edge
    simp [Event.releaseOf?, t1] at r'; obtain ⟨rfl, rfl⟩ := r'
    exact noAcquireDelivered y (List.mem_of_getElem? hy) b hb ma acq
  · obtain ⟨a, event, b, c, amount, m, cmp, n, m', _, src, bump, dst, _⟩ := count
    simp [H, Occurrence.event?] at src; obtain ⟨rfl, rfl⟩ := src
    simp [Event.bump?, t1] at bump; obtain ⟨rfl, -⟩ := bump
    obtain ⟨z, hz, ez⟩ := Option.bind_eq_some_iff.mp dst
    exact noAcquireDelivered z (List.mem_of_getElem? hz) _ ez m' (by simp [Event.acquireOf?])
  · obtain ⟨b, n, c, m, dst⟩ := m6.rendezvous
    obtain ⟨z, hz, ez⟩ := Option.bind_eq_some_iff.mp dst
    exact noBarrierWait z (List.mem_of_getElem? hz) _ ez n c m rfl
  · obtain ⟨_, _, _, q, b, _, _, m, del, _, _, _, _, wait⟩ := quiet.counted
    simp [H] at del; obtain ⟨rfl, rfl, -⟩ := del
    obtain ⟨z, hz, ez⟩ := Option.bind_eq_some_iff.mp wait
    exact noAcquireDelivered z (List.mem_of_getElem? hz) _ ez m (by simp [Event.acquireOf?])

/-- LIT-c03: the reader's load of `a` races with the delivery of
the first put, although the fence forces that delivery before the signal. -/
theorem c03_races (l : Launch P) : DataRace l H := by
  refine ⟨7, 11, _, _, aDst, .store, .load, .plain, .plain, by decide, rfl, rfl, ?_, ?_,
    Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  · simp [Occurrence.access, Event.accesses, t1]
  · simp [Occurrence.access]
  · intro hb
    obtain ⟨k, edge, _⟩ := Relation.TransGen.head'_iff.mp hb
    exact noEdgeFromFirstDelivery l aDst k edge

/-- Combined: the history is reachable from every initial state, and it races. -/
theorem c03_reachable_race (w : CellWrites) (σ : DistState) :
    ∃ sched final, Run (launch w) ((launch w).initial σ) sched final ∧ DataRace (launch w) final.history := by
  obtain ⟨sched, final, run, hist⟩ := reachable w σ
  exact ⟨sched, final, run, hist ▸ c03_races _⟩


/-- The general fact behind F2. A delivery whose completion only adds to its
issuer's private delivery count (M1) starts no direct `HB` edge when no
occurrence after it acquires that count (no later `quiet`, which the quiet-completion edge
of #819 Decision A needs) and no occurrence after it is a PE-barrier (rendezvous) wait (no
later PE-barrier return, which M6 (#1091) orders after the issuer's own deliveries; CTA
phase counters give no such edge). In every such
history the idiom "blocking or non-blocking put, `fence`, signal, read" leaves
every later access to the put's destination unordered after the delivery: the
fence orders deliveries (D1, D7) but gives no edge. -/
theorem delivery_no_edge (l : Launch P) (h : History) (p : Addr) {i k : Nat} {a : Agent}
    {t : Transfer} {s : Nat} (hi : h[i]? = some (.delivered a t s))
    (private_count : ∀ b ∈ t.completion, b.counter = .delivered a)
    (no_quiet : ∀ k y, i < k → h[k]? = some y → ∀ e, y.event? = some e → ∀ m, e.2.acquireOf? ≠ some (.delivered a, m))
    (no_barrier : ∀ k y, i < k → h[k]? = some y → ∀ e, y.event? = some e → ∀ n c m,
      e.2 ≠ .wait (.rendezvous n) .ge c m) :
    ¬ DirectHB l h p i k := by
  rintro ⟨x, y, hx, hy, lt, po | round | del | sync | count | m6 | quiet⟩
  all_goals rw [hi] at hx; cases hx
  · simp [Occurrence.program?] at po
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,src,_⟩ := round
    simp [hi, Occurrence.event?] at src
  · obtain ⟨_,_,bad,_⟩ := del
    simp [Occurrence.event?] at bad
  · obtain ⟨e, f, c, m, he, hf, rel, _, edge⟩ := sync
    simp [Occurrence.event?] at he; subst he
    obtain ⟨c', mr, ma, r', acq, _⟩ := edge
    simp [Event.releaseOf?] at r'
    obtain ⟨b, hb, rfl, rfl⟩ := r'
    rw [private_count b hb] at acq
    exact no_quiet k y lt hy f hf ma acq
  · obtain ⟨_, ev, _, c, _, _, _, _, m', _, src, bump, dst, _⟩ := count
    simp [hi, Occurrence.event?] at src; obtain ⟨rfl, rfl⟩ := src
    simp [Event.bump?] at bump
    have hc := private_count _ bump; simp at hc; subst hc
    obtain ⟨z, hz, ez⟩ := Option.bind_eq_some_iff.mp dst
    rw [hy] at hz; cases hz
    exact no_quiet k y lt hy _ ez m' (by simp [Event.acquireOf?])
  · obtain ⟨b, n, c, m, dst⟩ := m6.rendezvous
    obtain ⟨z, hz, ez⟩ := Option.bind_eq_some_iff.mp dst
    rw [hy] at hz; cases hz
    exact no_barrier k y lt hy _ ez n c m rfl
  · obtain ⟨_, _, _, q, b', _, _, m, del, _, _, iq, _, wait⟩ := quiet.counted
    rw [hi] at del; cases del
    obtain ⟨z, hz, ez⟩ := Option.bind_eq_some_iff.mp wait
    exact no_quiet q z iq hz _ ez m (by simp [Event.acquireOf?])

/-- Hence no `HB` path leaves such a delivery at all. -/
theorem delivery_unordered (l : Launch P) (h : History) (p : Addr) {i j : Nat} {a : Agent}
    {t : Transfer} {s : Nat} (hi : h[i]? = some (.delivered a t s))
    (private_count : ∀ b ∈ t.completion, b.counter = .delivered a)
    (no_quiet : ∀ k y, i < k → h[k]? = some y → ∀ e, y.event? = some e → ∀ m, e.2.acquireOf? ≠ some (.delivered a, m))
    (no_barrier : ∀ k y, i < k → h[k]? = some y → ∀ e, y.event? = some e → ∀ n c m,
      e.2 ≠ .wait (.rendezvous n) .ge c m) :
    ¬ HB l h p i j := fun hb =>
  let ⟨_, edge, _⟩ := Relation.TransGen.head'_iff.mp hb
  delivery_no_edge l h p hi private_count no_quiet no_barrier edge

#axiomsClean noBarrierWait
#axiomsClean delivery_no_edge
#axiomsClean delivery_unordered
#axiomsClean reachable
#axiomsClean c03_races
#axiomsClean c03_reachable_race

end VeriTile.Tests.LitC03
