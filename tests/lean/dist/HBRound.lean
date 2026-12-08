/- #55 HB round (user decisions of 2026-12-01): one regression and one negative
per change. Every history here is hand-built, not a reachable run: it lists
only the events that matter and omits each agent's leading segments.

- R1: a phase or rendezvous counter is ordered by `RoundEdge` alone. A waiter
  whose threshold is round 1 gets no edge from a round-3 arrival, but still from
  the round-1 arrival of the same participant.
- D4: `CountingEdge` counts the release adds after the last non-add write (i),
  and `eq` and `gt` waits (ii).
- D5: an atomic read-modify-write continues a release sequence; an atomic store
  or a plain read-modify-write ends it. Each side keeps its `SyncEdge` scope. -/
import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.HBRound
open VeriTile.Dist

theorem adjacent {l : Launch P} {h : History} {p : Addr} {i : Nat}
    (none : ¬ DirectHB l h p i (i+1)) : ¬ HB l h p i (i+1) := by
  intro hb
  cases hb with
  | single e => exact none e
  | tail prev last => have := HB.lt prev; have := HB.lt (Relation.TransGen.single last); omega

/-! ## R1: barrier counters -/

def arrive (x : Agent) (c : Counter) (m : Mode) : Occurrence := .issued x ⟨x, .bump ⟨c, .add, 1, m⟩, .noValue⟩
def waitFor (x : Agent) (c : Counter) (n : Nat) (m : Mode) : Occurrence := .issued x ⟨x, .wait c .ge n m, .noValue⟩

/-- Arrivals of rounds 1, 1, 2, 2, 3 by `a`/`b`, then `b` waits with the round-1
threshold of a two-member barrier. -/
def stale (a b : Agent) (c : Counter) (rel acq : Mode) : History :=
  [arrive a c rel, arrive b c rel, arrive a c rel, arrive b c rel, arrive a c rel, waitFor b c 2 acq]

/-- The round-3 arrival of `a` gives the stale waiter no edge, by any clause. -/
theorem stale_no_edge (l : Launch P) (a b : Agent) (apart : a ≠ b) (c : Counter)
    (barrier : c.IsBarrier) (rel acq : Mode) (p : Addr) :
    ¬ HB l (stale a b c rel acq) p 4 5 := by
  apply adjacent
  rintro ⟨x, y, hx, hy, _, po | round | del | sync | count | m6 | quiet⟩
  all_goals simp [stale] at hx hy; subst x; subst y
  · obtain ⟨_, h1, h2⟩ := po
    simp [arrive, waitFor, Occurrence.program?] at h1 h2
    exact apart (h1.trans h2.symm)
  · obtain ⟨c', a', b', m, m', members, k, _, _, _, _, _, _, _, _, src, dst, _, count, _⟩ := round
    simp [stale, arrive, Occurrence.event?] at src
    obtain ⟨rfl, rfl, rfl⟩ := src
    simp [stale, waitFor, Occurrence.event?] at dst
    obtain ⟨-, threshold, -⟩ := dst
    have three := count.1
    simp [stale, arrive, Occurrence.event?, Event.bump?, Ne.symm apart] at three
    subst three
    omega
  · obtain ⟨_, _, bad, _⟩ := del
    simp [arrive, Occurrence.event?] at bad
  · obtain ⟨_, _, c', _, ha, _, rel', rf, _⟩ := sync
    simp [arrive, Occurrence.event?] at ha; subst ha
    simp [Event.releaseOf?] at rel'; obtain ⟨rfl, -⟩ := rel'
    exact rf.2.2 barrier
  · obtain ⟨_, _, _, c', _, _, _, _, _, _, src, bump, _, _, ordinary, _⟩ := count
    simp [stale, arrive, Occurrence.event?] at src; obtain ⟨-, rfl⟩ := src
    simp [Event.bump?] at bump; obtain ⟨rfl, -⟩ := bump
    exact ordinary barrier
  · obtain ⟨_, _, _, del⟩ := m6.delivered
    simp [stale, arrive, Occurrence.event?] at del
  · obtain ⟨_, _, _, del⟩ := quiet.delivered
    simp [stale, arrive, Occurrence.event?] at del

/-- The NVSHMEM PE barrier (`Shmem.Barrier.events`): rendezvous counter, shmem modes. -/
theorem stale_rendezvous (l : Launch P) (id : Nat) (p : Addr) :
    ¬ HB l (stale (.cta ⟨0, [0]⟩) (.cta ⟨1, [0]⟩) (.rendezvous id) (.shmem .release) (.shmem .acquire)) p 4 5 :=
  stale_no_edge l _ _ (by decide) (.rendezvous id) trivial _ _ p

/-- `__syncthreads` (`LanguageExtra.Barrier.events`): phase counter, CTA-scope atomics. -/
theorem stale_phase (l : Launch P) (cta : Cta) (p : Addr) :
    ¬ HB l (stale (.thread cta 0 0) (.thread cta 0 1) (.phase cta 0)
      (.atomic .cta .release) (.atomic .cta .acquire)) p 4 5 :=
  stale_no_edge l _ _ (by simp) (.phase cta 0) trivial _ _ p

/-- One round behind (reachable under the lowered barrier, by reading): `a` has
passed its round-1 wait and arrived for round 2 before `b` runs its round-1
wait. Hand-built: `a`'s round-1 wait is omitted. `b` gets no edge from `a`'s
round-2 arrival, by any clause. -/
def behind (a b : Agent) (c : Counter) (rel acq : Mode) : History :=
  [arrive a c rel, arrive b c rel, arrive a c rel, waitFor b c 2 acq]

theorem behind_no_edge (l : Launch P) (a b : Agent) (apart : a ≠ b) (c : Counter)
    (barrier : c.IsBarrier) (rel acq : Mode) (p : Addr) :
    ¬ HB l (behind a b c rel acq) p 2 3 := by
  apply adjacent
  rintro ⟨x, y, hx, hy, _, po | round | del | sync | count | m6 | quiet⟩
  all_goals simp [behind] at hx hy; subst x; subst y
  · obtain ⟨_, h1, h2⟩ := po
    simp [arrive, waitFor, Occurrence.program?] at h1 h2
    exact apart (h1.trans h2.symm)
  · obtain ⟨c', a', b', m, m', members, k, _, _, nodup, ina, inb, _, _, _, src, dst, _, count, _⟩ := round
    simp [behind, arrive, Occurrence.event?] at src
    obtain ⟨rfl, rfl, rfl⟩ := src
    simp [behind, waitFor, Occurrence.event?] at dst
    obtain ⟨rfl, threshold, -⟩ := dst
    have two := count.1
    simp [behind, arrive, Occurrence.event?, Event.bump?, Ne.symm apart] at two
    subst two
    have pair : ({a, b} : Finset Agent) ⊆ members.toFinset := by
      intro z hz
      rcases Finset.mem_insert.mp hz with rfl | hz
      · exact List.mem_toFinset.mpr ina
      · rw [Finset.mem_singleton.mp hz]; exact List.mem_toFinset.mpr inb
    have := Finset.card_le_card pair
    rw [Finset.card_pair apart, List.toFinset_card_of_nodup nodup] at this
    omega
  · obtain ⟨_, _, bad, _⟩ := del
    simp [arrive, Occurrence.event?] at bad
  · obtain ⟨_, _, c', _, ha, _, rel', rf, _⟩ := sync
    simp [arrive, Occurrence.event?] at ha; subst ha
    simp [Event.releaseOf?] at rel'; obtain ⟨rfl, -⟩ := rel'
    exact rf.2.2 barrier
  · obtain ⟨_, _, _, c', _, _, _, _, _, _, src, bump, _, _, ordinary, _⟩ := count
    simp [behind, arrive, Occurrence.event?] at src; obtain ⟨-, rfl⟩ := src
    simp [Event.bump?] at bump; obtain ⟨rfl, -⟩ := bump
    exact ordinary barrier
  · obtain ⟨_, _, _, del⟩ := m6.delivered
    simp [behind, arrive, Occurrence.event?] at del
  · obtain ⟨_, _, _, del⟩ := quiet.delivered
    simp [behind, arrive, Occurrence.event?] at del

/-- A launch whose only roster is `[a, b]` on `c`, every counter starting at zero. -/
def withRoster (base : Launch P) (c : Counter) (members : List Agent) : Launch P :=
  { base with roster := fun c' => if c' = c then some members else none, abstractInitial := fun _ => 0 }

/-- The same stale waiter is still ordered after the round-1 arrival of `a`
(position 0), by `RoundEdge`, the barrier rule R1 keeps. -/
theorem stale_round_one (base : Launch P) (cta : Cta) (p : Addr) :
    let a : Agent := .thread cta 0 0
    let b : Agent := .thread cta 0 1
    HB (withRoster base (.phase cta 0) [a, b])
      (stale a b (.phase cta 0) (.atomic .cta .release) (.atomic .cta .acquire)) p 0 5 := by
  intro a b
  refine .single ⟨_, _, rfl, rfl, by decide, Or.inr (Or.inl ?_)⟩
  refine ⟨.phase cta 0, a, b, .atomic .cta .release, .atomic .cta .acquire, [a, b], 1,
    trivial, by simp [withRoster], by simp [a, b], by simp, by simp,
    by simp [withRoster, Launch.initialCount], by decide, by decide, rfl, rfl, ?_, ?_, ?_⟩
  · intro x hx ae hae bump hb hc
    simp [stale, arrive, waitFor] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl <;>
      simp [Occurrence.event?] at hae <;> subst hae <;> simp [Event.bump?] at hb <;> subst hb <;> simp
  · simp [stale, arrive, waitFor, Occurrence.event?, Event.bump?, a, b]
  · simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires, a, b, Agent.cta?]

/-! ## D4: the widened counting edge -/

def signal (x : Agent) (q : Addr) (op : SignalOp) : Occurrence :=
  .issued x ⟨x, .bump ⟨.word q, op, 1, .atomic .sys .release⟩, .noValue⟩
def observe (x : Agent) (q : Addr) (cmp : Cmp) (n : Nat) : Occurrence :=
  .issued x ⟨x, .wait (.word q) cmp n (.atomic .sys .acquire), .noValue⟩

/-- D4 (i): the counter is cleared by a set, then two producers add; the wait
counts both adds after the last set. -/
theorem counting_after_set (l : Launch P) (a b reader : Agent) (q p : Addr) :
    let h := [signal a q .set, signal a q .add, signal b q .add, observe reader q .ge 2]
    CountingEdge l h p 1 3 ∧ CountingEdge l h p 2 3 := by
  intro h
  constructor
  · refine ⟨a, _, reader, .word q, 1, _, .ge, 2, _, by decide, rfl, rfl, rfl, Or.inl rfl,
      by simp [Counter.IsBarrier], ?_, by simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires]⟩
    intro k x lo hi hx
    obtain rfl : k = 2 := by omega
    simp [h] at hx; subst hx
    simp [signal, Occurrence.onlyAddsTo, Event.onlyAddsTo]
  · exact ⟨b, _, reader, .word q, 1, _, .ge, 2, _, by decide, rfl, rfl, rfl, Or.inl rfl,
      by simp [Counter.IsBarrier], fun k _ lo hi _ => by omega,
      by simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires]⟩

/-- D4 (ii): an `eq` or `gt` wait on an add-only counter counts every earlier add. -/
theorem counting_eq_gt (l : Launch P) (a b reader : Agent) (q p : Addr) (cmp : Cmp)
    (counted : cmp = .eq ∨ cmp = .gt) :
    CountingEdge l [signal a q .add, signal b q .add, observe reader q cmp 2] p 0 2 := by
  refine ⟨a, _, reader, .word q, 1, _, cmp, 2, _, by decide, rfl, rfl, rfl, .inr counted,
    by simp [Counter.IsBarrier], ?_, by simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires]⟩
  intro k x lo hi hx
  obtain rfl : k = 1 := by omega
  simp at hx; subst hx
  simp [signal, Occurrence.onlyAddsTo, Event.onlyAddsTo]

/-! ## D5: release sequences -/

def update (x : Agent) (q : Addr) (m : Mode) : Occurrence :=
  .issued x ⟨x, .access .update q m, .update id⟩
def store (x : Agent) (q : Addr) (m : Mode) : Occurrence :=
  .issued x ⟨x, .access .store q m, .store (.of .nat 7)⟩

/-- A relaxed atomic read-modify-write by another agent continues the release
sequence headed by `a`'s release set; the acquire synchronizes with the head. -/
theorem rmw_continues (l : Launch P) (a b reader : Agent) (q p : Addr) :
    HB l [signal a q .set, update b q (.atomic .sys .relaxed), observe reader q .eq 1] p 0 2 :=
  SyncEdge.hb_of_readsFrom (rel := (a, .bump ⟨.word q, .set, 1, .atomic .sys .release⟩))
    (acq := (reader, .wait (.word q) .eq 1 (.atomic .sys .acquire))) (c := .word q)
    (m := .atomic .sys .release)
    ⟨.word q, .atomic .sys .release, .atomic .sys .acquire, by simp [Event.releaseOf?], rfl,
      by simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires]⟩
    rfl rfl (by simp [Event.releaseOf?])
    ⟨by decide, fun k x lo hi hx => by
      obtain rfl : k = 1 := by omega
      simp at hx; subst hx
      intro kind m access _
      simp [update, Occurrence.access, Event.accesses] at access
      obtain ⟨rfl, -, rfl⟩ := access
      exact ⟨rfl, _, _, rfl⟩, by simp [Counter.IsBarrier]⟩

/-- An atomic store (not a read-modify-write) ends the sequence: the acquire gets
no edge from the earlier head. -/
theorem store_ends (l : Launch P) (a b reader : Agent) (ab : a ≠ b) (ar : a ≠ reader) (q p : Addr) :
    ¬ HB l [signal a q .set, store b q (.atomic .sys .relaxed), observe reader q .eq 1] p 0 2 := by
  have no01 : ¬ HB l [signal a q .set, store b q (.atomic .sys .relaxed), observe reader q .eq 1] p 0 1 := by
    apply adjacent
    rintro ⟨x, y, hx, hy, _, po | round | del | sync | count | m6 | quiet⟩
    all_goals simp at hx hy; subst x; subst y
    · obtain ⟨_, h1, h2⟩ := po
      simp [signal, store, Occurrence.program?] at h1 h2
      exact ab (h1.trans h2.symm)
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, dst, _⟩ := round
      simp [store, Occurrence.event?] at dst
    · obtain ⟨_, _, bad, _⟩ := del
      simp [signal, Occurrence.event?] at bad
    · obtain ⟨_, _, _, _, _, hb, _, _, c, m, m', _, acq, _⟩ := sync
      simp [store, Occurrence.event?] at hb; subst hb
      simp [Event.acquireOf?, AccessKind.reads] at acq
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, dst, _⟩ := count
      simp [store, Occurrence.event?] at dst
    · obtain ⟨_, edge⟩ := m6.round
      obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := edge
      simp [store, Occurrence.event?] at dst
    · obtain ⟨_, _, _, del⟩ := quiet.delivered
      simp [signal] at del
  intro hb
  cases hb with
  | tail prev last =>
    rename_i k
    have := HB.lt prev; have := HB.lt (Relation.TransGen.single last)
    obtain rfl : k = 1 := by omega
    exact no01 prev
  | single e =>
    obtain ⟨x, y, hx, hy, _, po | round | del | sync | count | m6 | quiet⟩ := e
    all_goals simp at hx hy; subst x; subst y
    · obtain ⟨_, h1, h2⟩ := po
      simp [signal, observe, Occurrence.program?] at h1 h2
      exact ar (h1.trans h2.symm)
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, src, _⟩ := round
      simp [signal, Occurrence.event?] at src
    · obtain ⟨_, _, bad, _⟩ := del
      simp [signal, Occurrence.event?] at bad
    · obtain ⟨_, _, c, _, ha, _, rel, rf, _⟩ := sync
      simp [signal, Occurrence.event?] at ha; subst ha
      simp [Event.releaseOf?] at rel; obtain ⟨rfl, -⟩ := rel
      have bad := rf.2.1 1 (store b q (.atomic .sys .relaxed)) (by decide) (by decide) rfl
        .store (.atomic .sys .relaxed) (by simp [store, Occurrence.access, Event.accesses]) rfl
      cases bad.1
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, src, bump, _⟩ := count
      simp [signal, Occurrence.event?] at src; obtain ⟨-, rfl⟩ := src
      simp [Event.bump?] at bump
    · obtain ⟨_, _, _, del⟩ := m6.delivered
      simp [signal, Occurrence.event?] at del
    · obtain ⟨_, _, _, del⟩ := quiet.delivered
      simp [signal, Occurrence.event?] at del

/-- A plain read-modify-write is not atomic and ends the sequence too. -/
theorem plain_rmw_ends (a b reader : Agent) (q : Addr) :
    ¬ ReadsFrom [signal a q .set, update b q .plain, observe reader q .eq 1] 0 2 (.word q) := by
  intro rf
  have bad := rf.2.1 1 (update b q .plain) (by decide) (by decide) rfl
    .update .plain (by simp [update, Occurrence.access, Event.accesses]) rfl
  obtain ⟨_, _, eq⟩ := bad.2; cases eq

/-- Control, not a test of a change: D5 does not bypass `SyncEdge`. `DirectHB`
still needs a `SyncEdge` between the head and the acquire, and a GPU-scope
release has none with an acquire on another rank. -/
theorem scope_kept (reach : ShmemReach) (p q : Addr) (a reader : Agent) (far : a.rankOf ≠ reader.rankOf) :
    ¬ SyncEdge reach p (a, .bump ⟨.word q, .set, 1, .atomic .gpu .release⟩)
      (reader, .wait (.word q) .eq 1 (.atomic .gpu .acquire)) := by
  rintro ⟨c, m, m', rel, acq, pairs⟩
  simp [Event.releaseOf?] at rel; obtain ⟨rfl, rfl⟩ := rel
  simp [Event.acquireOf?] at acq; obtain rfl := acq
  exact far pairs.2.2.1

#axiomsClean stale_no_edge
#axiomsClean stale_rendezvous
#axiomsClean stale_phase
#axiomsClean behind_no_edge
#axiomsClean stale_round_one
#axiomsClean counting_after_set
#axiomsClean counting_eq_gt
#axiomsClean rmw_continues
#axiomsClean store_ends
#axiomsClean plain_rmw_ends
#axiomsClean scope_kept

/-! ## D4 under D5: on CUDA-atomic counters the counting edge is subsumed

Since Q1 (b) only CUDA atomics continue a release sequence. On a counter that
no occurrence writes in shmem mode, every counting edge is a reads-from edge;
on a counter with shmem-mode adds it is not (`shmem_outside_readsFrom`). -/

private theorem cudaOf {m : Mode} (np : m ≠ .plain) (ns : ∀ o, m ≠ .shmem o) :
    ∃ s o, m = .atomic s o := by
  cases m with
  | plain => exact absurd rfl np
  | atomic s o => exact ⟨s, o, rfl⟩
  | shmem o => exact absurd rfl (ns o)

private theorem bump_word {b : Bump} {q : Addr} {k : AccessKind} {m : Mode}
    (only : b.counter = .word q → b.op = .add ∧ b.mode ≠ .plain)
    (cuda : b.counter = .word q → ∀ o, b.mode ≠ .shmem o)
    (acc : (k, q, m) ∈ b.accesses) : k = .update ∧ ∃ s o, m = .atomic s o := by
  rcases b with ⟨c, op, n, md⟩
  cases c with
  | word p =>
    simp [Bump.accesses] at acc
    obtain ⟨rfl, rfl, rfl⟩ := acc
    obtain ⟨rfl, ne⟩ := only rfl
    exact ⟨rfl, cudaOf ne (cuda rfl)⟩
  | _ => simp [Bump.accesses] at acc

private theorem event_word {e : Event} {q : Addr} {k : AccessKind} {m : Mode}
    (only : e.onlyAddsTo (.word q)) (cuda : ∀ b ∈ e.bump?, b.counter = .word q → ∀ o, b.mode ≠ .shmem o)
    (acc : (k, q, m) ∈ e.accesses) (wr : k.writes = true) :
    k = .update ∧ ∃ s o, m = .atomic s o := by
  cases e with
  | access k' q' m' =>
    simp [Event.accesses] at acc; obtain ⟨rfl, rfl, rfl⟩ := acc
    simp [Event.onlyAddsTo, wr] at only
  | fence => simp [Event.accesses] at acc
  | bump b => exact bump_word only (cuda b (by simp [Event.bump?])) acc
  | wait c cmp n md =>
    cases c <;> simp [Event.accesses] at acc
    obtain ⟨rfl, -⟩ := acc; simp [AccessKind.writes] at wr
  | initiate t =>
    simp only [Event.accesses] at acc
    split at acc
    · simp at acc
    · simp at acc; cases k <;> simp_all [AccessKind.writes]
  | complete t =>
    simp only [Event.accesses, List.mem_append] at acc
    rcases acc with (dst | src) | sig
    · simp at dst; obtain ⟨hq, rfl, -⟩ := dst
      exact absurd rfl (only.2 q hq)
    · split at src
      · simp at src; obtain ⟨_, rfl, -⟩ := src; simp [AccessKind.writes] at wr
      · simp at src
    · cases hc : t.completion with
      | none => simp [hc] at sig
      | some b =>
        simp [hc] at sig
        exact bump_word (only.1 b (by simp [hc])) (cuda b (by simp [Event.bump?, hc])) sig

/-- An add-only occurrence whose writes of `c` are CUDA atomics continues every
release sequence on `c`. -/
theorem onlyAdds_extends {c : Counter} {x : Occurrence} (only : x.onlyAddsTo c)
    (cuda : ∀ e, x.event? = some e → ∀ b ∈ e.2.bump?, b.counter = c → ∀ o, b.mode ≠ .shmem o) :
    x.extendsRelease c := by
  cases c with
  | word q =>
    intro k m acc wr
    cases x with
    | segment a r w =>
      cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at acc wr
      exact absurd acc (only q rfl)
    | issued a e => exact event_word only (cuda _ rfl) acc wr
    | delivered a t s => exact event_word (e := .complete t) only (cuda _ rfl) acc wr
  | _ =>
    intro e he b hb hc
    have ns := cuda e he b hb hc
    cases x with
    | segment => simp [Occurrence.event?] at he
    | issued a em =>
      simp [Occurrence.event?] at he; subst he
      cases hev : em.event <;> simp [hev, Event.bump?] at hb <;>
        simp [Occurrence.onlyAddsTo, hev, Event.onlyAddsTo] at only
      · subst hb; exact ⟨(only hc).1, cudaOf (only hc).2 ns⟩
      · exact ⟨(only b hb hc).1, cudaOf (only b hb hc).2 ns⟩
    | delivered a t s =>
      simp [Occurrence.event?] at he; subst he
      simp [Event.bump?] at hb
      simp [Occurrence.onlyAddsTo, Event.onlyAddsTo] at only
      exact ⟨(only b hb hc).1, cudaOf (only b hb hc).2 ns⟩

/-- On a history that writes no counter in shmem mode, every counting edge is a
reads-from edge with `SyncEdge` at the same positions: the `CountingEdge`
disjunct of `DirectHB` adds nothing there, and the D4 widening and narrowing
change no `HB`, `DataRace` or `DRF` fact on CUDA-atomic counters (Q2 (a)). -/
theorem counting_sub_readsFrom {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (edge : CountingEdge l h p i j)
    (cuda : ∀ x ∈ h, ∀ e, x.event? = some e → ∀ b ∈ e.2.bump?, ∀ o, b.mode ≠ .shmem o) :
    ∃ a b c m, (h[i]? >>= Occurrence.event?) = some a ∧ (h[j]? >>= Occurrence.event?) = some b ∧
      a.2.releaseOf? = some (c, m) ∧ ReadsFrom h i j c ∧ SyncEdge l.reach p a b := by
  obtain ⟨a, ev, b, c, amount, m, cmp, n, m', lt, src, bump, dst, _, ordinary, only, pairs⟩ := edge
  have rel : ev.releaseOf? = some (c, m) := by
    cases ev <;> simp [Event.bump?] at bump
    · subst bump; rfl
    · simp [Event.releaseOf?, bump]
  exact ⟨(a, ev), (b, .wait c cmp n m'), c, m, src, dst, rel,
    ⟨lt, fun k x lo hi hx => onlyAdds_extends (only k x lo hi hx)
      (fun e he bm hbm _ => cuda x (List.mem_of_getElem? hx) e he bm hbm), ordinary⟩,
    ⟨c, m, m', rel, rfl, pairs⟩⟩

def shmemAdd (x : Agent) (q : Addr) : Occurrence :=
  .issued x ⟨x, .bump ⟨.word q, .add, 1, .shmem .release⟩, .noValue⟩
def shmemObserve (x : Agent) (q : Addr) (cmp : Cmp) : Occurrence :=
  .issued x ⟨x, .wait (.word q) cmp 2 (.shmem .acquire), .noValue⟩

/-- Q1 (b): on a counter with shmem-mode adds (two NVSHMEM signal adds, then a
wait) the counting edge holds but reads-from does not, so
`counting_sub_readsFrom` does not extend to shmem counters. -/
theorem shmem_outside_readsFrom (l : Launch P) (a b reader : Agent) (q p : Addr)
    (near : l.reach = .global) :
    let h := [shmemAdd a q, shmemAdd b q, shmemObserve reader q .ge]
    CountingEdge l h p 0 2 ∧ ¬ ReadsFrom h 0 2 (.word q) := by
  intro h
  refine ⟨⟨a, _, reader, .word q, 1, _, .ge, 2, _, by decide, rfl, rfl, rfl, Or.inl rfl,
    by simp [Counter.IsBarrier], ?_, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, near]⟩, ?_⟩
  · intro k x lo hi hx
    obtain rfl : k = 1 := by omega
    simp [h] at hx; subst hx
    simp [shmemAdd, Occurrence.onlyAddsTo, Event.onlyAddsTo]
  · intro rf
    have bad := rf.2.1 1 (shmemAdd b q) (by decide) (by decide) rfl .update (.shmem .release)
      (by simp [shmemAdd, Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind]) rfl
    obtain ⟨_, _, _, eq⟩ := bad
    cases eq

/-- Two NVSHMEM signal adds by different producers are unordered: a shmem add
releases but does not acquire. -/
theorem shmem_adds_unordered (l : Launch P) (a b reader : Agent) (ab : a ≠ b) (q p : Addr) (cmp : Cmp) :
    ¬ HB l [shmemAdd a q, shmemAdd b q, shmemObserve reader q cmp] p 0 1 := by
  apply adjacent
  rintro ⟨x, y, hx, hy, _, po | round | del | sync | count | m6 | quiet⟩
  all_goals simp at hx hy; subst x; subst y
  · obtain ⟨_, h1, h2⟩ := po
    simp [shmemAdd, Occurrence.program?] at h1 h2
    exact ab (h1.trans h2.symm)
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := round
    simp [shmemAdd, Occurrence.event?] at dst
  · obtain ⟨_, _, bad, _⟩ := del
    simp [shmemAdd, Occurrence.event?] at bad
  · obtain ⟨x, y, _, _, hx, hy, _, _, s⟩ := sync
    simp [shmemAdd, Occurrence.event?] at hx hy
    subst x; subst y
    simp [SyncEdge, Event.releaseOf?, Event.acquireOf?, Mode.Pairs, MemOrder.acquires] at s
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := count
    simp [shmemAdd, Occurrence.event?] at dst
  · obtain ⟨_, _, _, del⟩ := m6.delivered
    simp [shmemAdd, Occurrence.event?] at del
  · obtain ⟨_, _, _, del⟩ := quiet.delivered
    simp [shmemAdd, Occurrence.event?] at del

/-- So on a shmem counter the D4 narrowing still acts at the `HB` level: a `ne`,
`le` or `lt` wait after two NVSHMEM signal adds gets no edge from the earlier one. -/
theorem shmem_nonGe_no_hb (l : Launch P) (a b reader : Agent) (ab : a ≠ b) (ar : a ≠ reader)
    (q p : Addr) (cmp : Cmp) (notCounted : cmp ≠ .ge ∧ cmp ≠ .eq ∧ cmp ≠ .gt) :
    ¬ HB l [shmemAdd a q, shmemAdd b q, shmemObserve reader q cmp] p 0 2 := by
  have no01 := shmem_adds_unordered l a b reader ab q p cmp
  intro hb
  cases hb with
  | tail prev last =>
    rename_i k
    have := HB.lt prev; have := HB.lt (Relation.TransGen.single last)
    obtain rfl : k = 1 := by omega
    exact no01 prev
  | single e =>
    obtain ⟨x, y, hx, hy, _, po | round | del | sync | count | m6 | quiet⟩ := e
    all_goals simp at hx hy; subst x; subst y
    · obtain ⟨_, h1, h2⟩ := po
      simp [shmemAdd, shmemObserve, Occurrence.program?] at h1 h2
      exact ar (h1.trans h2.symm)
    · obtain ⟨c,_,_,_,_,_,_,kind,_,_,_,_,_,_,_,src,_⟩ := round
      cases c <;> simp_all [shmemAdd, Occurrence.event?]
    · obtain ⟨_, _, bad, _⟩ := del
      simp [shmemAdd, Occurrence.event?] at bad
    · obtain ⟨_, _, c, _, ha, _, rel, rf, _⟩ := sync
      simp [shmemAdd, Occurrence.event?] at ha; subst ha
      simp [Event.releaseOf?] at rel; obtain ⟨rfl, -⟩ := rel
      have bad := rf.2.1 1 (shmemAdd b q) (by decide) (by decide) rfl .update (.shmem .release)
        (by simp [shmemAdd, Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind]) rfl
      obtain ⟨_, _, _, eq⟩ := bad
      cases eq
    · obtain ⟨_,_,_,_,_,_,c,_,_,_,_,_,dst,counted,_⟩ := count
      simp [shmemObserve, Occurrence.event?] at dst
      obtain ⟨_, _, rfl, _⟩ := dst
      rcases counted with rfl | rfl | rfl
      exacts [notCounted.1 rfl, notCounted.2.1 rfl, notCounted.2.2 rfl]
    · obtain ⟨_, _, _, del⟩ := m6.delivered
      simp [shmemAdd, shmemObserve, Occurrence.event?] at del
    · obtain ⟨_, _, _, del⟩ := quiet.delivered
      simp [shmemAdd, shmemObserve, Occurrence.event?] at del

/-- #55 D4 at the `HB` level (list bc, owner's answer (b)). Hand-built: the
repository has no reachable instance. A search of the Triton-distributed
tutorials 01–08 and their transitive imports found no `SIGNAL_ADD` call site;
that is a search, not a theorem. Two different PEs signal-add to one NVSHMEM
word, and a third agent waits for the count with `eq`. The release sequence of
the first add ends at the second add (Q1 (b)), and the two adds are unordered.
The last conjunct rules out every other clause of `DirectHB` from the first add
to the wait (program order needs `a ≠ reader`), so with `¬ HB 0 1` the widened
counting edge (D4 (ii), `eq`) is the only route to `HB 0 2`. With a `ne`, `le`
or `lt` wait there is none (`shmem_nonGe_no_hb`). -/
theorem shmem_two_producers_hb (l : Launch P) (a b reader : Agent) (ab : a ≠ b) (ar : a ≠ reader)
    (q p : Addr) (near : l.reach = .global) :
    let h := [shmemAdd a q, shmemAdd b q, shmemObserve reader q .eq]
    HB l h p 0 2 ∧ CountingEdge l h p 0 2 ∧ ¬ ReadsFrom h 0 2 (.word q) ∧ ¬ HB l h p 0 1 ∧
      ∀ x y, h[0]? = some x → h[2]? = some y →
        ¬ ((∃ a', x.program? = some a' ∧ y.program? = some a') ∨ RoundEdge l h p 0 2 ∨
          (∃ a' t, x.event? = some (a', .initiate t) ∧ y = .delivered a' t 0) ∨
          (∃ a' b' c m, x.event? = some a' ∧ y.event? = some b' ∧ a'.2.releaseOf? = some (c, m) ∧
            ReadsFrom h 0 2 c ∧ SyncEdge l.reach p a' b')) := by
  intro h
  have edge : CountingEdge l h p 0 2 := by
    refine ⟨a, _, reader, .word q, 1, _, .eq, 2, _, by decide, rfl, rfl, rfl, Or.inr (Or.inl rfl),
      by simp [Counter.IsBarrier], ?_, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, near]⟩
    intro k x lo hi hx
    obtain rfl : k = 1 := by omega
    simp [h] at hx; subst hx
    simp [shmemAdd, Occurrence.onlyAddsTo, Event.onlyAddsTo]
  have notRF : ¬ ReadsFrom h 0 2 (.word q) := by
    intro rf
    have bad := rf.2.1 1 (shmemAdd b q) (by decide) (by decide) rfl .update (.shmem .release)
      (by simp [shmemAdd, Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind]) rfl
    obtain ⟨_, _, _, eq⟩ := bad
    cases eq
  refine ⟨edge.hb, edge, notRF, shmem_adds_unordered l a b reader ab q p .eq, ?_⟩
  intro x y hx hy
  simp [h] at hx hy; subst x; subst y
  rintro (po | round | del | sync)
  · obtain ⟨_, h1, h2⟩ := po
    simp [shmemAdd, shmemObserve, Occurrence.program?] at h1 h2
    exact ar (h1.trans h2.symm)
  · obtain ⟨c,_,_,_,_,_,_,kind,_,_,_,_,_,_,_,src,_⟩ := round
    cases c <;> simp_all [h, shmemAdd, Occurrence.event?]
  · obtain ⟨_, _, bad, _⟩ := del
    simp [shmemAdd, Occurrence.event?] at bad
  · obtain ⟨_, _, c, _, ha, _, rel, rf, _⟩ := sync
    simp [shmemAdd, Occurrence.event?] at ha; subst ha
    simp [Event.releaseOf?] at rel; obtain ⟨rfl, -⟩ := rel
    exact notRF rf

/-! ## D5 on a counter that is not a memory word -/

def deliveredSignal (x : Agent) (c : Counter) (op : SignalOp) (md : Mode) : Occurrence :=
  .issued x ⟨x, .bump ⟨c, op, 1, md⟩, .noValue⟩

/-- On a delivery counter, a `set` or a plain `add` between the head and the
acquire ends the release sequence. -/
theorem delivered_set_ends (a b : Agent) (op : SignalOp) (md : Mode)
    (breaks : op = .set ∨ md = .plain) :
    ¬ ReadsFrom [deliveredSignal a (.delivered a) .add (.atomic .sys .release),
      deliveredSignal b (.delivered a) op md,
      .issued a ⟨a, .wait (.delivered a) .ge 2 (.atomic .sys .acquire), .noValue⟩] 0 2 (.delivered a) := by
  intro rf
  have bad := rf.2.1 1 _ (by decide) (by decide) rfl _ rfl ⟨.delivered a, op, 1, md⟩ rfl rfl
  rcases breaks with rfl | rfl
  · cases bad.1
  · obtain ⟨_, _, _, eq⟩ := bad; cases eq

/-- The same history with an atomic `add` in between keeps the sequence. -/
theorem delivered_add_continues (a b : Agent) :
    ReadsFrom [deliveredSignal a (.delivered a) .add (.atomic .sys .release),
      deliveredSignal b (.delivered a) .add (.atomic .sys .relaxed),
      .issued a ⟨a, .wait (.delivered a) .ge 2 (.atomic .sys .acquire), .noValue⟩] 0 2 (.delivered a) := by
  refine ⟨by decide, fun k x lo hi hx => ?_, by simp [Counter.IsBarrier]⟩
  obtain rfl : k = 1 := by omega
  simp at hx; subst hx
  intro e he bm hb hc
  simp [deliveredSignal, Occurrence.event?] at he; subst he
  simp [Event.bump?] at hb; subst hb
  exact ⟨rfl, _, _, rfl⟩

#axiomsClean onlyAdds_extends
#axiomsClean counting_sub_readsFrom
#axiomsClean shmem_outside_readsFrom
#axiomsClean shmem_adds_unordered
#axiomsClean shmem_nonGe_no_hb
#axiomsClean shmem_two_producers_hb
#axiomsClean delivered_set_ends
#axiomsClean delivered_add_continues

end VeriTile.Tests.HBRound
