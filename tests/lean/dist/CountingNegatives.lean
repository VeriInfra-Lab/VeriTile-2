import VeriTile.Staging.Dist.JudgmentSpec
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.CountingNegatives
open VeriTile.Dist

private def signal (a : Agent) (p : Addr) (op : SignalOp) (order : MemOrder) : Occurrence :=
  .issued a ⟨a, .bump ⟨.word p, op, 1, .atomic .sys order⟩,
    if op = .add then .discardAddResult else .noValue⟩

private def observe (a : Agent) (p : Addr) : Occurrence :=
  .issued a ⟨a, .wait (.word p) .ge 2 (.atomic .sys .acquire), .noValue⟩

private theorem direct_lt {l : Launch P} {h p i j} (e : DirectHB l h p i j) : i < j :=
  e.choose_spec.choose_spec.2.2.1

private theorem hb_lt {l : Launch P} {h p i j} (e : HB l h p i j) : i < j := by
  induction e with
  | single edge => exact direct_lt edge
  | tail _ edge ih => exact lt_trans ih (direct_lt edge)

private theorem adjacent {l : Launch P} {h p} (noEdge : ¬ DirectHB l h p 0 1) :
    ¬ HB l h p 0 1 := by
  intro path
  cases path with
  | single edge => exact noEdge edge
  | tail prev last => have := hb_lt prev; have := direct_lt last; omega

/-- One release-only add cannot acquire from another producer's release. -/
private theorem noProducerEdgeAt {l : Launch P} {a b : Agent} (apart : a ≠ b)
    {h : History} {i j : Nat} (p q : Addr) (op : SignalOp)
    (first : h[i]? = some (signal a q .add .release))
    (second : h[j]? = some (signal b q op .release)) : ¬ DirectHB l h p i j := by
  rintro ⟨x,y,hx,hy,_,po | round | delivery | sync | count | m6 | quiet⟩
  all_goals rw [first] at hx; rw [second] at hy; cases hx; cases hy
  · simp [Occurrence.program?, signal, Ne.symm apart] at po
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := round
    simp [second, signal, Occurrence.event?] at dst
  · obtain ⟨_,_,_,bad⟩ := delivery
    cases bad
  · obtain ⟨x,y,_,_,hx,hy,_,_,s⟩ := sync
    simp [signal, Occurrence.event?] at hx hy
    subst x; subst y
    cases op <;> simp [SyncEdge, Event.releaseOf?, Event.acquireOf?, Mode.Pairs, MemOrder.acquires] at s
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := count
    simp [second, signal, Occurrence.event?] at dst
  · obtain ⟨_, edge⟩ := m6.round
    obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := edge
    simp [second, signal, Occurrence.event?] at dst
  · obtain ⟨_, _, _, del⟩ := quiet.delivered
    simp [first, signal] at del

/-- Independent producers stay unordered, even when a subsequent wait succeeds. -/
theorem arrivals_unordered (l : Launch P) (a b reader : Agent) (apart : a ≠ b) (flag p : Addr) :
    let h := [signal a flag .add .release, signal b flag .add .release, observe reader flag]
    ¬ HB l h p 0 1 ∧ ¬ HB l h p 1 0 :=
  ⟨adjacent (noProducerEdgeAt apart p flag .add rfl rfl), fun e => by have := hb_lt e; omega⟩

/-- A relaxed add on the observed word cannot synchronize with the threshold wait. -/
theorem relaxed_no_hb (l : Launch P) (a b : Agent) (apart : a ≠ b) (flag p : Addr) :
    ¬ HB l [signal a flag .add .relaxed, observe b flag] p 0 1 := by
  apply adjacent
  rintro ⟨x,y,hx,hy,_,po | round | delivery | sync | count | m6 | quiet⟩
  all_goals simp at hx hy; subst x; subst y
  · simp [signal, observe, Occurrence.program?, Ne.symm apart] at po
  · obtain ⟨c,_,_,_,_,_,_,kind,_,_,_,_,_,_,_,src,_⟩ := round
    cases c <;> simp_all [signal, Occurrence.event?]
  · obtain ⟨_,_,_,bad⟩ := delivery
    cases bad
  · obtain ⟨x,y,_,_,hx,hy,_,_,s⟩ := sync
    simp [signal, observe, Occurrence.event?] at hx hy
    subst x; subst y
    simp [SyncEdge, Event.releaseOf?, Event.acquireOf?, Mode.Pairs, MemOrder.releases] at s
  · obtain ⟨x,e,y,c,n,m,cmp,k,m',_,src,bump,dst,_,_,_,pairs⟩ := count
    simp [signal, observe, Occurrence.event?] at src dst
    obtain ⟨rfl,rfl⟩ := src
    simp [Event.bump?] at bump
    obtain ⟨rfl,rfl,rfl⟩ := bump
    obtain ⟨rfl,_,_,_,rfl⟩ := dst
    simp [Mode.Pairs, MemOrder.releases] at pairs
  · obtain ⟨_, _, _, del⟩ := m6.delivered
    simp [signal, observe, Occurrence.event?] at del
  · obtain ⟨_, _, _, del⟩ := quiet.delivered
    simp [signal, observe, Occurrence.event?] at del

/-- An intervening set makes the counter mixed before the second release add.
The earlier add is neither counted nor a last-writer source of the wait. -/
theorem intervening_set_no_hb (l : Launch P) (a b reader : Agent) (ab : a ≠ b)
    (ar : a ≠ reader) (flag p : Addr) :
    let h := [signal a flag .add .release, signal b flag .set .release,
      signal b flag .add .release, observe reader flag]
    ¬ HB l h p 0 3 := by
  let h := [signal a flag .add .release, signal b flag .set .release,
    signal b flag .add .release, observe reader flag]
  change ¬ HB l h p 0 3
  have no1 : ¬ HB l h p 0 1 := adjacent (noProducerEdgeAt ab p flag .set rfl rfl)
  have no2 : ¬ HB l h p 0 2 := by
    intro path
    cases path with
    | single edge => exact noProducerEdgeAt ab p flag .add rfl rfl edge
    | tail prev last =>
      have mid : _ = 1 := Nat.eq_of_le_of_lt_succ (hb_lt prev) (direct_lt last)
      subst_vars
      exact no1 prev
  intro path
  cases path with
  | tail prev last =>
    rename_i k
    have lo := hb_lt prev
    have hi := direct_lt last
    have mid : k = 1 ∨ k = 2 := by omega
    rcases mid with rfl | rfl
    · exact no1 prev
    · exact no2 prev
  | single edge =>
    obtain ⟨x,y,hx,hy,_,po | round | delivery | sync | count | m6 | quiet⟩ := edge
    all_goals simp [h] at hx hy; subst x; subst y
    · simp [signal, observe, Occurrence.program?, Ne.symm ar] at po
    · obtain ⟨c,_,_,_,_,_,_,kind,_,_,_,_,_,_,_,src,_⟩ := round
      cases c <;> simp_all [h, signal, Occurrence.event?]
    · obtain ⟨_,_,_,bad⟩ := delivery
      cases bad
    · obtain ⟨x,y,c,m,hx,hy,rel,rf,_⟩ := sync
      simp [signal, observe, Occurrence.event?] at hx hy
      subst x; subst y
      simp [Event.releaseOf?] at rel
      obtain ⟨rfl,rfl⟩ := rel
      have bad := rf.2.1 1 (signal b flag .set .release) (by decide) (by decide) rfl
        .store (.atomic .sys .release) (by simp [signal, Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind]) rfl
      cases bad.1
    · obtain ⟨_,e,_,_,_,_,_,_,_,_,src,bump,_,_,_,only,_⟩ := count
      simp [h, signal, Occurrence.event?] at src
      obtain ⟨rfl,rfl⟩ := src
      simp [Event.bump?] at bump
      obtain ⟨rfl,rfl,rfl⟩ := bump
      have bad := only 1 (signal b flag .set .release) (by decide) (by decide) rfl
      simp [signal, Occurrence.onlyAddsTo, Event.onlyAddsTo] at bad
    · obtain ⟨_, _, _, del⟩ := m6.delivered
      simp [h, signal, Occurrence.event?] at del
    · obtain ⟨_, _, _, del⟩ := quiet.delivered
      simp [h, signal, Occurrence.event?] at del

private def signalAdd (a : Agent) (p : Addr) (order : MemOrder) : Occurrence :=
  .issued a ⟨a, .bump ⟨.word p, .add, 1, .atomic .sys order⟩, .discardAddResult⟩

private def observeCmp (a : Agent) (p : Addr) (cmp : Cmp) : Occurrence :=
  .issued a ⟨a, .wait (.word p) cmp 2 (.atomic .sys .acquire), .noValue⟩

/-- #55 D4 (ii): only `ge`, `eq` and `gt` waits count. After two release adds, a
`ne`, `le` or `lt` wait has no counting edge from the earlier add. -/
theorem nonGe_no_counting (l : Launch P) (a b reader : Agent) (flag p : Addr) (cmp : Cmp)
    (notCounted : cmp ≠ .ge ∧ cmp ≠ .eq ∧ cmp ≠ .gt) :
    ¬ CountingEdge l [signalAdd a flag .release, signalAdd b flag .release, observeCmp reader flag cmp] p 0 2 := by
  rintro ⟨_,_,_,_,_,_,c,_,_,_,_,_,dst,counted,_⟩
  simp [observeCmp, Occurrence.event?] at dst
  obtain ⟨_,_,rfl,_⟩ := dst
  rcases counted with rfl | rfl | rfl
  exacts [notCounted.1 rfl, notCounted.2.1 rfl, notCounted.2.2 rfl]

/-- #55 D5: the HB form of the former `nonGe_no_hb` no longer holds for any
comparison. The second add is an atomic read-modify-write, so it continues the
release sequence headed by the first, and the acquire wait synchronizes with
that head whatever it compares (C++20 release sequence, E-CU4). -/
theorem releaseSequence_hb (l : Launch P) (a b reader : Agent) (flag p : Addr) (cmp : Cmp) :
    HB l [signalAdd a flag .release, signalAdd b flag .release, observeCmp reader flag cmp] p 0 2 :=
  SyncEdge.hb_of_readsFrom (rel := (a, .bump ⟨.word flag, .add, 1, .atomic .sys .release⟩))
    (acq := (reader, .wait (.word flag) cmp 2 (.atomic .sys .acquire))) (c := .word flag)
    (m := .atomic .sys .release)
    ⟨.word flag, .atomic .sys .release, .atomic .sys .acquire, by simp [Event.releaseOf?], rfl,
      by simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires]⟩
    rfl rfl (by simp [Event.releaseOf?])
    ⟨by decide, fun k x lo hi hk => by
      obtain rfl : k = 1 := by omega
      simp at hk; subst hk
      intro kind m access _
      simp [signalAdd, Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind] at access
      obtain ⟨rfl, -, rfl⟩ := access
      exact ⟨rfl, _, _, rfl⟩, by simp [Counter.IsBarrier]⟩

#axiomsClean nonGe_no_counting
#axiomsClean releaseSequence_hb

end VeriTile.Tests.CountingNegatives
