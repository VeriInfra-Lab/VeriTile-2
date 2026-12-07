/- Happens-before and race freedom for distributed execution (#49). The original
Tutorial 01 GPU wait does not order the producer's queue store before the peer's
load: see `Tutorial01.crossFree` and `Tutorial01.queue_unordered` in
`tests/lean/dist/Tutorial01.lean`. #55 (user decisions of 2026-12-01): release
sequences (D5), the widened counting edge (D4) and barrier counters ordered by
`RoundEdge` alone (R1); see `tests/lean/dist/HBRound.lean`. -/
import VeriTile.Dist.Exec

namespace VeriTile.Dist

abbrev History := List Occurrence

/-- D8/A5/A9. The kth arrival of a participant is paired with a wait for
k times the roster size. Faster participants cannot substitute for a missing
participant merely by incrementing the shared counter again. -/
def RoundEdge (l : Launch P) (h : History) (p : Addr) (i j : Nat) : Prop :=
  ∃ c a b m m' members k,
    (match c with | .phase .. | .rendezvous .. => True | _ => False) ∧
    l.roster c = some members ∧ members.Nodup ∧ a ∈ members ∧ b ∈ members ∧
    l.initialCount c = 0 ∧ 0 < k ∧ i < j ∧
    (h[i]? >>= Occurrence.event?) = some (a,.bump ⟨c,.add,1,m⟩) ∧
    (h[j]? >>= Occurrence.event?) = some (b,.wait c .ge (k * members.length) m') ∧
    (∀ x ∈ h.take j, ∀ ae ∈ x.event?, ∀ bump ∈ ae.2.bump?, bump.counter = c →
      ae.1 ∈ members ∧ ae.2 = .bump ⟨c,.add,1,m⟩) ∧
    (let arrivals := fun (n : Nat) (who : Agent) => ((h.take n).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c,.add,1,m⟩))
     arrivals (i+1) a = k ∧ ∀ who ∈ members, k ≤ arrivals j who) ∧
    Mode.Pairs l.reach p a b m m'

/-- #55 R1 (user, 2026-12-01). A phase or rendezvous counter is a barrier object
(M2); only `RoundEdge` orders its arrivals before its waits. `ReadsFrom` and
`CountingEdge` exclude it by kind, so a phase or rendezvous counter without a
roster has no edge at all. -/
def Counter.IsBarrier : Counter → Prop
  | .phase .. | .rendezvous .. => True
  | _ => False

/-- #55 D5. An occurrence that writes `c` only by a CUDA atomic read-modify-write
continues a release sequence on `c` (C++20 after P0982R1, the CUDA C++ model by
E-CU4): a word cell is updated with a CUDA atomic mode, another counter is added
to with a CUDA atomic bump. Plain stores, sets, plain bumps and every shmem-mode
write end the sequence (user decision Q1 (b), 2026-12-01: the NVSHMEM
documentation gives no basis for NVSHMEM release sequences, and the #47
counting edge is a counting argument, not a release-sequence argument). -/
def Occurrence.extendsRelease (c : Counter) (x : Occurrence) : Prop :=
  match c with
  | .word q => ∀ k m, x.access q k m → k.writes = true → k = .update ∧ ∃ s o, m = .atomic s o
  | _ => ∀ e, x.event? = some e → ∀ b ∈ e.2.bump?, b.counter = c →
      b.op = .add ∧ ∃ s o, b.mode = .atomic s o

/-- #55 D5. The acquire at `j` reads from the release sequence headed at `i`:
every write of `c` strictly between them is an atomic read-modify-write, so the
value read was written by the head or by a member of its sequence. With the
`SyncEdge` of `DirectHB` the head synchronizes with the acquire at the scope of
each side. Barrier counters are excluded (R1). -/
def ReadsFrom (h : History) (i j : Nat) (c : Counter) : Prop :=
  i < j ∧ (∀ k x, i < k → k < j → h[k]? = some x → x.extendsRelease c) ∧ ¬ c.IsBarrier

/-- Ordinary stores and updates (including transfer payload stores) break an
add-only prefix even when the same occurrence also adds to its signal. -/
def Event.onlyAddsTo (c : Counter) : Event → Prop
  | .access k q _ => c = .word q → k.writes = false
  | .bump b => b.counter = c → b.op = .add ∧ b.mode ≠ .plain
  | .complete t => (∀ b ∈ t.completion, b.counter = c → b.op = .add ∧ b.mode ≠ .plain) ∧
      ∀ q ∈ t.dst, c ≠ .word q
  | _ => True

def Occurrence.onlyAddsTo (c : Counter) : Occurrence → Prop
  | .segment _ _ writes => ∀ q, c = .word q → q ∉ writes
  | .issued _ e => e.event.onlyAddsTo c
  | .delivered _ t _ => (Event.complete t).onlyAddsTo c

/-- S4.1 counting edge (#47), widened by #55 D4. A satisfied `ge`, `eq` or `gt`
wait observes every release add to its counter after the counter's last
non-add write, when it pairs at the observed cell. Fire.wait records the wait
only after its comparison holds. Event.bump? also covers delivered completion
signals. Every occurrence between the release and the observation must be
add-only; writes before the release may be sets (D4 i). Barrier counters are
excluded (R1). On counters written only by CUDA atomics, every counting edge
is also a reads-from edge with `SyncEdge` at the same positions
(`counting_sub_readsFrom` in `tests/lean/dist/HBRound.lean`): there the
disjunct adds no `HB` fact, and the narrowing of D4 to `ge`, `eq` and `gt` is
withdrawn at the `HB` level (user decision Q2 (a), 2026-12-01): any acquire
wait synchronizes. On a counter with shmem-mode adds (NVSHMEM signals and
delivery counts) the release sequence ends at the first shmem add (Q1 (b)), so
there the counting edge is the only multi-producer edge and its `ge`/`eq`/`gt`
restriction applies (`shmem_outside_readsFrom`). -/
def CountingEdge (l : Launch P) (h : History) (p : Addr) (i j : Nat) : Prop :=
  ∃ a event b c amount m cmp n m', i < j ∧
    (h[i]? >>= Occurrence.event?) = some (a,event) ∧
    event.bump? = some ⟨c,.add,amount,m⟩ ∧
    (h[j]? >>= Occurrence.event?) = some (b,.wait c cmp n m') ∧
    (cmp = .ge ∨ cmp = .eq ∨ cmp = .gt) ∧ ¬ c.IsBarrier ∧
    (∀ k x, i < k → k < j → h[k]? = some x → x.onlyAddsTo c) ∧ Mode.Pairs l.reach p a b m m'

/-- M6 (#1091; the edge and its `reach` form agreed on 2026-12-01, list ag D2). The PE
barrier returns only after the calling agent's earlier transfers have their matching
completions (E-NV13, `TritonDistSubset.md` M6). The delivery at `i` of a transfer that `a`
initiated at `s` happens before the round-`k` barrier wait (the return) of every member
`b` at `j`, when `a`'s round-`k` arrival at `r` comes after `s`. `RoundEdge` pairs that
arrival with the wait; with the shmem modes of the PE barrier its `Mode.Pairs` is the
agreed bound `l.reach = .global ∨ p.space = .global b.rankOf`, with the returning member
as observer. Only the caller's own transfers (D7): the transfer's owner is the arrival's
issuer. `PendingArrival` makes the step relation enforce `i < j`. -/
def BarrierCompletionEdge (l : Launch P) (h : History) (p : Addr) (i j : Nat) : Prop :=
  ∃ a t s r n o, h[i]? = some (.delivered a t s) ∧ s < r ∧
    (h[r]? >>= Occurrence.event?) = some (a, .bump ⟨.rendezvous n, .add, 1, .shmem o⟩) ∧
    RoundEdge l h p r j

/-- #819 Decision A (owner, 2026-12-05, decision list cl item 2; signed by the owner in
the M6 round of #1091 on 2026-12-07, decision list m6). A `quiet` completes the issuer's earlier transfers: "At the
completion of nvshmem_quiet, the data has been copied into the dest array on the destination PE"
(LIT-c06, E-NV2). The delivery at `i` of a transfer that `a` issued with its completion on
`a`'s delivery count is counted by a wait at `q` on that count (`CountingEdge` without its
`reach` bound, since the quiet itself completes the transfer wherever its destination
lies). The waiting agent `b` is on the issuer's PE (`b.rankOf = a.rankOf`: Decision A's
"matching issuer"; a wait on `.delivered a` by an agent of another PE gives no edge). It
releases later in its program order, at `r`, and `r`
synchronizes with the acquire at `j` by `o` (a reads-from or a counting edge, as in
`DirectHB`). The edge from the delivery to `j` holds only for the transfer's destination
cells, and D2 applies at the observer: under `.ownRank`, `o` must be on the cell's rank
(E-NV2, E-NV15), so LIT-c08's third-rank reader still races. Under `.global` the counting,
program-order and synchronization edges already give this order. Scope limit (owner,
2026-12-07, decision list m6, S3 (i)): the edge is narrower than Decision A's wording for two
publication forms, a signalling put after the quiet and a barrier after the quiet before
the publication; they get no edge here. This can only report a race that Decision A
excludes, never hide one; an edge is added when a target row needs it. -/
def QuietCompletionEdge (l : Launch P) (h : History) (p : Addr) (i j : Nat) : Prop :=
  ∃ a t s q r b o e, h[i]? = some (.delivered a t s) ∧ p ∈ t.dst ∧
    (∃ c ∈ t.completion, c.counter = .delivered a) ∧
    CountingEdge { l with reach := .global } h p i q ∧ q < r ∧
    (h[q]? >>= Occurrence.program?) = some b ∧ (h[r]? >>= Occurrence.program?) = some b ∧
    b.rankOf = a.rankOf ∧ (h[j]? >>= Occurrence.event?) = some (o, e) ∧ (l.reach = .global ∨ p.space = .global o.rankOf) ∧
    (CountingEdge l h p r j ∨ ∃ rel c m, (h[r]? >>= Occurrence.event?) = some rel ∧
      rel.2.releaseOf? = some (c, m) ∧ ReadsFrom h r j c ∧ SyncEdge l.reach p rel (o, e))

def DirectHB (l : Launch P) (h : History) (p : Addr) (i j : Nat) : Prop :=
  ∃ x y, h[i]? = some x ∧ h[j]? = some y ∧ i < j ∧
    ((∃ a, x.program? = some a ∧ y.program? = some a) ∨
      RoundEdge l h p i j ∨
      (∃ a t, x.event? = some (a,.initiate t) ∧ y = .delivered a t i) ∨
      (∃ a b c m, x.event? = some a ∧ y.event? = some b ∧ a.2.releaseOf? = some (c,m) ∧
        ReadsFrom h i j c ∧ SyncEdge l.reach p a b) ∨ CountingEdge l h p i j ∨
      BarrierCompletionEdge l h p i j ∨ QuietCompletionEdge l h p i j)

/-- S4.3/#49. Scope visibility is indexed by the cell throughout the chain. -/
def HB (l : Launch P) (h : History) (p : Addr) := Relation.TransGen (DirectHB l h p)

/-- Signed (#47). S5.1/S1: the scope checker supplies a synchronization pair for the
observed cell `p`. At its two history positions, the acquire must read from
this release on the same synchronization counter. -/
theorem SyncEdge.hb_of_readsFrom {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    {rel acq : Agent × Event} {c : Counter} {m : Mode}
    (edge : SyncEdge l.reach p rel acq)
    (atRel : (h[i]? >>= Occurrence.event?) = some rel)
    (atAcq : (h[j]? >>= Occurrence.event?) = some acq)
    (released : rel.2.releaseOf? = some (c,m)) (source : ReadsFrom h i j c) :
    HB l h p i j := by
  obtain ⟨x, hx, ex⟩ := Option.bind_eq_some_iff.mp atRel
  obtain ⟨y, hy, ey⟩ := Option.bind_eq_some_iff.mp atAcq
  exact .single ⟨x, y, hx, hy, source.1,
    Or.inr (Or.inr (Or.inr (Or.inl ⟨rel, acq, c, m, ex, ey, released, source, edge⟩)))⟩

/-- Signed (#47). S4.1. The add-only counting edge is a direct HB edge. #55 widened
its scope (D4: sets before the release; `eq` and `gt` waits) and removed barrier
counters (R1). -/
theorem CountingEdge.hb {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (edge : CountingEdge l h p i j) : HB l h p i j := by
  obtain ⟨_, _, _, _, _, _, _, _, _, lt, src, _, dst, _⟩ := id edge
  obtain ⟨x, hx, _⟩ := Option.bind_eq_some_iff.mp src
  obtain ⟨y, hy, _⟩ := Option.bind_eq_some_iff.mp dst
  exact .single ⟨x,y,hx,hy,lt, Or.inr (Or.inr (Or.inr (Or.inr (Or.inl edge))))⟩

/-- The source of an M6 edge is a delivery. -/
theorem BarrierCompletionEdge.delivered {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (edge : BarrierCompletionEdge l h p i j) : ∃ a t s, h[i]? = some (.delivered a t s) := by
  obtain ⟨a, t, s, _, _, _, at_, _⟩ := edge
  exact ⟨a, t, s, at_⟩

/-- The target of an M6 edge is the target of a `RoundEdge` from a PE-barrier arrival. -/
theorem BarrierCompletionEdge.round {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (edge : BarrierCompletionEdge l h p i j) : ∃ r, RoundEdge l h p r j := by
  obtain ⟨_, _, _, r, _, _, _, _, _, round⟩ := edge
  exact ⟨r, round⟩

/-- The target of an M6 edge is a `ge` wait on a barrier counter. -/
theorem BarrierCompletionEdge.target {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (edge : BarrierCompletionEdge l h p i j) :
    ∃ b c n m, (h[j]? >>= Occurrence.event?) = some (b, .wait c .ge n m) ∧ c.IsBarrier := by
  obtain ⟨_, _, _, _, _, _, _, _, _, c, _, b, _, m, _, k, kind, _, _, _, _, _, _, _, _, dst, _⟩ := edge
  refine ⟨b, c, _, m, dst, ?_⟩
  cases c <;> simp_all [Counter.IsBarrier]

/-- The target of an M6 edge is a return from a PE barrier: a `ge` wait on a rendezvous
counter (not a CTA phase counter). -/
theorem BarrierCompletionEdge.rendezvous {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (edge : BarrierCompletionEdge l h p i j) :
    ∃ b n k m, (h[j]? >>= Occurrence.event?) = some (b, .wait (.rendezvous n) .ge k m) := by
  obtain ⟨_, _, _, _, n, _, _, _, arr, c, _, b, _, m', _, k, _, _, _, _, _, _, _, _, src, dst, _⟩ := edge
  rw [arr] at src
  simp only [Option.some.injEq, Prod.mk.injEq, Event.bump.injEq, Bump.mk.injEq] at src
  obtain ⟨-, rfl, -⟩ := src
  exact ⟨b, n, _, m', dst⟩

/-- The source of a quiet-completion edge is a delivery. -/
theorem QuietCompletionEdge.delivered {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (edge : QuietCompletionEdge l h p i j) : ∃ a t s, h[i]? = some (.delivered a t s) := by
  obtain ⟨a, t, s, _, _, _, _, _, at_, _⟩ := edge
  exact ⟨a, t, s, at_⟩

/-- The target of a quiet-completion edge is an acquire, by an observer that D2 allows. -/
theorem QuietCompletionEdge.target {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (edge : QuietCompletionEdge l h p i j) :
    ∃ o e c m, (h[j]? >>= Occurrence.event?) = some (o, e) ∧ e.acquireOf? = some (c, m) ∧
      (l.reach = .global ∨ p.space = .global o.rankOf) := by
  obtain ⟨_, _, _, _, r, _, o, e, _, _, _, _, _, _, _, _, at_, obs, pub⟩ := edge
  rcases pub with ⟨_, _, _, _, _, _, _, _, _, _, _, _, dst, _⟩ | ⟨_, _, _, _, _, _, ⟨c, _, m, _, acq, _⟩⟩
  · rw [at_] at dst; cases dst
    exact ⟨_, _, _, _, at_, rfl, obs⟩
  · exact ⟨o, e, c, m, at_, acq, obs⟩

/-- A quiet-completion edge needs a later acquire of the issuer's delivery count (the
quiet) that counts the delivery. -/
theorem QuietCompletionEdge.counted {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (edge : QuietCompletionEdge l h p i j) :
    ∃ a t s q b cmp n m, h[i]? = some (.delivered a t s) ∧ p ∈ t.dst ∧
      (∃ c ∈ t.completion, c.counter = .delivered a) ∧ i < q ∧ q < j ∧
      (h[q]? >>= Occurrence.event?) = some (b, .wait (.delivered a) cmp n m) := by
  obtain ⟨a, t, s, q, r, _, _, _, at_, dst, ⟨c, hc, hcount⟩, count, qr, _, _, _, _, _, pub⟩ := edge
  have rj : r < j := by
    rcases pub with ⟨_, _, _, _, _, _, _, _, _, lt, _⟩ | ⟨_, _, _, _, _, ⟨lt, _⟩, _⟩ <;> exact lt
  obtain ⟨_, ev, b, c', _, _, cmp, n, m, lt, src, bump, wait, _⟩ := count
  rw [at_] at src
  simp [Occurrence.event?] at src
  obtain ⟨rfl, rfl⟩ := src
  simp only [Event.bump?] at bump
  have hc' := hc
  rw [hc] at bump
  cases bump
  simp only at hcount
  rw [hcount] at wait
  exact ⟨a, t, s, q, b, cmp, n, m, at_, dst, ⟨_, hc', hcount⟩, lt, by omega, wait⟩

def DataRace (l : Launch P) (h : History) : Prop :=
  ∃ i j x y p k k' m m', i < j ∧ h[i]? = some x ∧ h[j]? = some y ∧
    x.access p k m ∧ y.access p k' m' ∧ (k.writes = true ∨ k'.writes = true) ∧
    ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB l h p i j

/-- S4.3/#49. Race safety includes unfinished paths. -/
def DRF (l : Launch P) (s : DistState) : Prop :=
  ∀ sched final, Run l (l.initial s) sched final → ¬ DataRace l final.history

namespace HB

variable {l : Launch P} {h : History} {p : Addr} {i j k : Nat}

/-- All direct edges advance to a later position, hence so does their transitive closure. -/
theorem lt (edge : HB l h p i j) : i < j := by
  induction edge with
  | single e => exact e.choose_spec.choose_spec.2.2.1
  | tail _ e ih => exact lt_trans ih e.choose_spec.choose_spec.2.2.1

theorem irrefl : ¬ HB l h p i i := fun edge => (Nat.lt_irrefl i) edge.lt

theorem trans (first : HB l h p i j) (second : HB l h p j k) : HB l h p i k :=
  Relation.TransGen.trans first second

/-- The target, and therefore also its earlier source, occurs in the history. -/
theorem lt_length (edge : HB l h p i j) : j < h.length := by
  cases edge with
  | single e | tail _ e => exact (List.getElem?_eq_some_iff.mp e.choose_spec.choose_spec.2.1).1

instance (l : Launch P) (h : History) (p : Addr) : IsStrictOrder Nat (HB l h p) where
  irrefl _ := HB.irrefl
  trans _ _ _ := HB.trans

end HB

end VeriTile.Dist
