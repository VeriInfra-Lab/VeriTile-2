/- M6 (#1091) and #819 Decision A: the litmus rows that the two new `DirectHB` edges can
reach, checked against `documents/dist/LitmusTable.md` (owner's decision of 2026-12-06,
item (b)). Both edges start at a delivery (`BarrierCompletionEdge.delivered`,
`QuietCompletionEdge.delivered`), and under `.ownRank` both end only at an observer on the
cell's own rank (`barrier_observer`, `quiet_observer`), so D2 (E-NV15) is kept.

- LIT-c06 (put, `quiet`, signal; the destination reads): `HB` under both readings
  (`c06_hb`). Before #819 Decision A it was a `DataRace` under `.ownRank`.
- LIT-c08 (the same with a third-rank reader): `HB` under `.global` (`c08_global`), still a
  `DataRace` under `.ownRank` (`c08_ownRank_races`), as the table expects.
- LIT-c04 (no `quiet`) and LIT-c05 (`fence` only): a `DataRace` under every reach
  (`c04_races`, `c05_races`).
- Source, issuer and position matching: the quiet edge covers only the transfer's
  destination (`c06_source_no_edge`), the quiet's waiter must be on the issuer's PE
  (`foreign_quiet_no_edge`), and only a quiet after the delivery counts it
  (`quiet_before_delivery_no_edge`). `CountingEdge` has no threshold condition: it counts
  by position, so with two deliveries before a `quiet` waiting for `≥ 1` the second also
  gets the edge (`threshold_one_counts_both`). This holds of `CountingEdge` since #47; a
  `DRF` judgment quantifies over all runs, including one where the extra delivery comes
  after the quiet.
- LIT-b13 (a plain store before `barrier_all_block`): the history has no delivery, so
  neither new edge occurs in it and its `HB` is that of the old model (`b13_no_new_edge`).
  If the store were a put, the M6 edge would still not reach rank 2 under `.ownRank`
  (`barrier_observer`).
- The M6 edge's own clauses: a transfer initiated after its issuer's arrival gets no edge to
  a later return of that round (`late_transfer_no_m6_edge`), and a delivery whose issuer
  makes no arrival gets none, even when an agent of the same PE arrives
  (`no_arrival_no_m6_edge`). -/
import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit
import tests.lean.dist.LitC03

namespace VeriTile.Tests.IssuerCompletionLitmus
open VeriTile.Dist

variable {P : Type}

/-! ### D2 at the observer -/

/-- Under `.ownRank` the M6 edge reaches only a returning member on the cell's rank. -/
theorem barrier_observer {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (hr : l.reach = .ownRank) (edge : BarrierCompletionEdge l h p i j) :
    ∃ b e, (h[j]? >>= Occurrence.event?) = some (b, e) ∧ p.space = .global b.rankOf := by
  obtain ⟨_, _, _, _, _, o, _, _, arr, c, _, b, m, m', _, _, _, _, _, _, _, _, _, _, src, dst, _, _, pairs⟩ := edge
  rw [arr] at src
  simp only [Option.some.injEq, Prod.mk.injEq, Event.bump.injEq, Bump.mk.injEq] at src
  obtain ⟨-, -, -, -, rfl⟩ := src
  refine ⟨b, _, dst, ?_⟩
  cases m' <;> simp [Mode.Pairs, hr] at pairs
  exact pairs.2.2

/-- Under `.ownRank` the quiet edge reaches only an observer on the cell's rank. -/
theorem quiet_observer {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (hr : l.reach = .ownRank) (edge : QuietCompletionEdge l h p i j) :
    ∃ b e, (h[j]? >>= Occurrence.event?) = some (b, e) ∧ p.space = .global b.rankOf := by
  obtain ⟨o, e, _, _, at_, _, obs⟩ := edge.target
  exact ⟨o, e, at_, obs.resolve_left (by simp [hr])⟩

/-- Under `.ownRank`, a delivery whose completion is a shmem-mode release starts no direct
edge at a cell on whose rank no agent issues an event. -/
theorem ownRank_isolated {l : Launch P} {h : History} {p : Addr} {i k s : Nat} {W : Agent}
    {t : Transfer} (hr : l.reach = .ownRank) (hi : h[i]? = some (.delivered W t s))
    (shmem : ∀ b ∈ t.completion, ∃ o, b.mode = .shmem o)
    (noObserver : ∀ y ∈ h, ∀ e, y.event? = some e → p.space ≠ .global e.1.rankOf) :
    ¬ DirectHB l h p i k := by
  have pairs : ∀ b o m', (∃ y ∈ h, ∃ e', y.event? = some (b, e')) →
      ¬ Mode.Pairs l.reach p W b (.shmem o) m' := by
    rintro b o m' ⟨y, hy, e', he⟩ pr
    cases m' <;> simp [Mode.Pairs, hr] at pr
    exact noObserver y hy _ he pr.2.2
  have obs : ∀ (j : Nat) b e, (h[j]? >>= Occurrence.event?) = some (b, e) → p.space ≠ .global b.rankOf := by
    intro j b e at_
    obtain ⟨y, hy, ey⟩ := Option.bind_eq_some_iff.mp at_
    exact noObserver y (List.mem_of_getElem? hy) _ ey
  rintro ⟨x, y, hx, hy, _, po | round | init | sync | count | m6 | quiet⟩
  all_goals rw [hi] at hx; cases hx
  · obtain ⟨_, bad, _⟩ := po; simp [Occurrence.program?] at bad
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, src, _⟩ := round
    simp [hi, Occurrence.event?] at src
  · obtain ⟨_, _, bad, _⟩ := init; simp [Occurrence.event?] at bad
  · obtain ⟨a, b, c, m, ha, hb, rel, _, edge⟩ := sync
    simp [Occurrence.event?] at ha; subst ha
    obtain ⟨c', mr, ma, r', _, pr⟩ := edge
    simp [Event.releaseOf?] at r'
    obtain ⟨bump, hb', rfl, rfl⟩ := r'
    obtain ⟨o, ho⟩ := shmem bump hb'
    rw [ho] at pr
    exact pairs b.1 o ma ⟨y, List.mem_of_getElem? hy, b.2, by rw [hb]⟩ pr
  · obtain ⟨a, event, b, c, amount, m, _, _, m', _, src, bump, dst, _, _, _, pr⟩ := count
    simp [hi, Occurrence.event?] at src; obtain ⟨rfl, rfl⟩ := src
    simp [Event.bump?] at bump
    obtain ⟨o, ho⟩ := shmem _ bump
    simp at ho; subst ho
    obtain ⟨z, hz, ez⟩ := Option.bind_eq_some_iff.mp dst
    exact pairs b o m' ⟨z, List.mem_of_getElem? hz, _, ez⟩ pr
  · obtain ⟨b, e, at_, sp⟩ := barrier_observer hr m6
    exact obs _ b e at_ sp
  · obtain ⟨b, e, at_, sp⟩ := quiet_observer hr quiet
    exact obs _ b e at_ sp

/-! ### The litmus histories -/

def WC : Agent := .cta ⟨0, [0]⟩
def R1 : Agent := .thread ⟨1, [0]⟩ 0 0
def R2 : Agent := .thread ⟨2, [0]⟩ 0 0
def src : Addr := ⟨.global 0, "buf", 0⟩
def d : Addr := ⟨.global 1, "buf", 0⟩
def sig1 : Addr := ⟨.global 1, "sig", 0⟩
def sig2 : Addr := ⟨.global 2, "sig", 0⟩
def done : Bump := ⟨.delivered WC, .add, 1, .shmem .release⟩
/-- `putmem_nbi_block(buf, buf, 1, peer)`: completion on the issuer's delivery count (M1). -/
def tc : Transfer := ⟨[src], [d], Bool.true, some done⟩
def put : Occurrence := .issued WC ⟨WC, .initiate tc, .noValue⟩
def quiet : Occurrence := .issued WC ⟨WC, .wait (.delivered WC) .ge 1 (.shmem .acquire), .noValue⟩
def setSig (q : Addr) : Occurrence := .issued WC ⟨WC, .bump ⟨.word q, .set, 1, .shmem .release⟩, .noValue⟩
def waitSig (a : Agent) (q : Addr) : Occurrence := .issued a ⟨a, .wait (.word q) .eq 1 (.shmem .acquire), .noValue⟩

/-- LIT-c06: put, `quiet`, signal to rank 1, rank 1 waits and loads `d`. -/
def Hc06 : History := [put, .delivered WC tc 0, quiet, setSig sig1, waitSig R1 sig1, .segment R1 {d} ∅]
/-- LIT-c08: the signal goes to rank 2, whose thread loads `d` on rank 1. -/
def Hc08 : History := [put, .delivered WC tc 0, quiet, setSig sig2, waitSig R2 sig2, .segment R2 {d} ∅]
/-- LIT-c04: no `quiet`. -/
def Hc04 : History := [put, setSig sig1, .delivered WC tc 0, waitSig R1 sig1, .segment R1 {d} ∅]
/-- LIT-c05: `fence` between the put and the signal. -/
def Hc05 : History := [put, .issued WC ⟨WC, .fence (.shmem .release), .noValue⟩, setSig sig1,
  .delivered WC tc 0, waitSig R1 sig1, .segment R1 {d} ∅]

/-- The quiet edge from the delivery to the waiting reader, for a signal on rank `r` of the reader's rank. -/
theorem quiet_edge (l : Launch P) (h : History) (rd : Agent) (q : Addr)
    (hh : h = [put, .delivered WC tc 0, quiet, setSig q, waitSig rd q, .segment rd {d} ∅])
    (sees : l.reach = .global ∨ d.space = .global rd.rankOf) : QuietCompletionEdge l h d 1 4 := by
  subst hh
  refine ⟨WC, tc, 0, 2, 3, WC, rd, _, rfl, by simp [tc], ⟨done, rfl, rfl⟩, ?_, by decide, rfl, rfl,
    rfl, rfl, sees, .inr ⟨_, .word q, .shmem .release, rfl, rfl, ⟨by decide, fun k _ lo hi => by omega,
      by simp [Counter.IsBarrier]⟩, ⟨.word q, .shmem .release, .shmem .acquire, rfl, rfl, ?_⟩⟩⟩
  · refine ⟨WC, .complete tc, WC, .delivered WC, 1, .shmem .release, .ge, 1, .shmem .acquire,
      by decide, rfl, rfl, rfl, .inl rfl, by simp [Counter.IsBarrier], ?_, ?_⟩
    · intro k x lo hi _; omega
    · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires]
  · simpa [Mode.Pairs, MemOrder.releases, MemOrder.acquires] using sees

/-- LIT-c06 is ordered under both readings: delivery → (quiet edge) → reader's wait →
(program order) → load. -/
theorem c06_hb (l : Launch P) : HB l Hc06 d 1 5 := by
  have e14 : HB l Hc06 d 1 4 := .single ⟨_, _, rfl, rfl, by decide,
    .inr (.inr (.inr (.inr (.inr (.inr (quiet_edge l Hc06 R1 sig1 rfl (.inr rfl)))))))⟩
  exact e14.tail ⟨_, _, rfl, rfl, by decide, .inl ⟨R1, rfl, rfl⟩⟩

/-- LIT-c08 under `.global`: ordered. -/
theorem c08_global (l : Launch P) (hr : l.reach = .global) : HB l Hc08 d 1 5 := by
  have e14 : HB l Hc08 d 1 4 := .single ⟨_, _, rfl, rfl, by decide,
    .inr (.inr (.inr (.inr (.inr (.inr (quiet_edge l Hc08 R2 sig2 rfl (.inl hr)))))))⟩
  exact e14.tail ⟨_, _, rfl, rfl, by decide, .inl ⟨R2, rfl, rfl⟩⟩

/-- LIT-c08 under `.ownRank`: no agent of rank 1 issues an event, so nothing leaves the
delivery at `d`, and the third rank's load races with it. -/
theorem c08_ownRank_races (l : Launch P) (hr : l.reach = .ownRank) :
    ¬ HB l Hc08 d 1 5 ∧ DataRace l Hc08 := by
  have none_ : ∀ k, ¬ DirectHB l Hc08 d 1 k := fun k => ownRank_isolated hr rfl
    (by simp [tc, done]) (by
      intro y hy e he
      simp only [Hc08, List.mem_cons, List.not_mem_nil, or_false] at hy
      rcases hy with h|h|h|h|h|h <;> subst h <;>
        simp [Occurrence.event?, put, quiet, setSig, waitSig] at he <;> subst he <;>
        simp [d, WC, R2, Agent.rankOf])
  have nhb : ¬ HB l Hc08 d 1 5 := fun hb =>
    let ⟨_, edge, _⟩ := Relation.TransGen.head'_iff.mp hb
    none_ _ edge
  refine ⟨nhb, 1, 5, _, _, d, .store, .load, .plain, .plain, by decide, rfl, rfl, ?_, rfl,
    .inl rfl, by simp [Mode.AtomicFor], nhb⟩
  simp [Occurrence.access, Event.accesses, tc]

/-- No occurrence of a c04/c05 history acquires `WC`'s delivery count, and none waits on a
rendezvous counter. -/
theorem c04_c05_premises (h : History) (hh : h = Hc04 ∨ h = Hc05) :
    (∀ k y, 2 < k → h[k]? = some y → ∀ e, y.event? = some e → ∀ m, e.2.acquireOf? ≠ some (.delivered WC, m)) ∧
    (∀ k y, 2 < k → h[k]? = some y → ∀ e, y.event? = some e → ∀ n c m, e.2 ≠ .wait (.rendezvous n) .ge c m) := by
  constructor <;> intro k y _ hy e he <;> rcases hh with rfl | rfl <;>
    (have bound := (List.getElem?_eq_some_iff.mp hy).1; simp [Hc04, Hc05] at bound;
     interval_cases k <;> simp [Hc04, Hc05, put, setSig, waitSig] at hy <;> subst hy <;>
     simp [Occurrence.event?] at he <;> subst he <;> simp [Event.acquireOf?])

/-- LIT-c04 races under every reach. -/
theorem c04_races (l : Launch P) : ¬ HB l Hc04 d 2 4 := by
  obtain ⟨nq, nb⟩ := c04_c05_premises Hc04 (.inl rfl)
  exact VeriTile.Tests.LitC03.delivery_unordered l Hc04 d (i := 2) (a := WC) (t := tc) (s := 0) rfl
    (by simp [tc, done]) nq nb

/-- LIT-c05 races under every reach. -/
theorem c05_races (l : Launch P) : ¬ HB l Hc05 d 3 5 := by
  obtain ⟨nq, nb⟩ := c04_c05_premises Hc05 (.inr rfl)
  exact VeriTile.Tests.LitC03.delivery_unordered l Hc05 d (i := 3) (a := WC) (t := tc) (s := 0) rfl
    (by simp [tc, done]) (fun k y lt hy => nq k y (by omega) hy) (fun k y lt hy => nb k y (by omega) hy)

/-- Source matching: the quiet edge orders only the transfer's destination. -/
theorem c06_source_no_edge (l : Launch P) (j : Nat) : ¬ QuietCompletionEdge l Hc06 src 1 j := by
  intro edge
  obtain ⟨_, _, _, _, _, _, _, _, at_, dst, _⟩ := edge.counted
  simp [Hc06] at at_
  obtain ⟨rfl, rfl, rfl⟩ := at_
  simp [tc, src, d] at dst

/-- Position matching: a quiet that precedes the delivery does not count it. -/
def Hlate : History := [put, quiet, .delivered WC tc 0, setSig sig1, waitSig R1 sig1, .segment R1 {d} ∅]

theorem quiet_before_delivery_no_edge (l : Launch P) (j : Nat) : ¬ QuietCompletionEdge l Hlate d 2 j := by
  intro edge
  obtain ⟨_, _, _, q, _, _, _, _, _, _, _, lt, _, wait⟩ := edge.counted
  obtain ⟨y, hy, ey⟩ := Option.bind_eq_some_iff.mp wait
  have bound := (List.getElem?_eq_some_iff.mp hy).1
  simp [Hlate] at bound
  interval_cases q <;> simp [Hlate, setSig, waitSig] at hy <;> subst hy <;> simp [Occurrence.event?] at ey

def s2 : Addr := ⟨.global 0, "buf2", 0⟩
def d2 : Addr := ⟨.global 1, "buf2", 0⟩
def t2 : Transfer := ⟨[s2], [d2], Bool.true, some done⟩

/-- Issuer matching (#819 Decision A, "matching issuer"): a CTA of rank 1 waits on `WC`'s
delivery count in place of `WC`'s `quiet`; the rest is LIT-c06. The waiter is not on the
issuer's PE, so the delivery gets no quiet edge. -/
def Q1 : Agent := .cta ⟨1, [0]⟩
def Hforeign : History :=
  [put, .delivered WC tc 0, .issued Q1 ⟨Q1, .wait (.delivered WC) .ge 1 (.shmem .acquire), .noValue⟩,
   .issued Q1 ⟨Q1, .bump ⟨.word sig1, .set, 1, .shmem .release⟩, .noValue⟩, waitSig R1 sig1,
   .segment R1 {d} ∅]

theorem foreign_quiet_no_edge (l : Launch P) (p : Addr) (i j : Nat) :
    ¬ QuietCompletionEdge l Hforeign p i j := by
  rintro ⟨a, t, s, q, r, b, o, e, at_, -, -, count, -, prog, -, rank, -⟩
  have bi := (List.getElem?_eq_some_iff.mp at_).1
  simp [Hforeign] at bi
  interval_cases i <;> simp [Hforeign, put, waitSig] at at_
  obtain ⟨rfl, rfl, rfl⟩ := at_
  obtain ⟨_, _, _, _, _, _, _, _, _, lt, _⟩ := count
  obtain ⟨y, hy, ey⟩ := Option.bind_eq_some_iff.mp prog
  have bq := (List.getElem?_eq_some_iff.mp hy).1
  simp [Hforeign] at bq
  interval_cases q <;> simp [Hforeign, waitSig] at hy <;> subst hy <;>
    simp [Occurrence.program?] at ey <;> subst ey <;> simp [Q1, R1, WC, Agent.rankOf] at rank

/-- No threshold condition: a quiet waiting for `≥ 1` comes after two deliveries, and the
second (`t2`) also gets the edge, because `CountingEdge` counts by position. -/
def Htwo : History :=
  [put, .issued WC ⟨WC, .initiate t2, .noValue⟩, .delivered WC tc 0, .delivered WC t2 1, quiet,
   setSig sig1, waitSig R1 sig1, .segment R1 {d2} ∅]

theorem threshold_one_counts_both (l : Launch P) (hr : l.reach = .ownRank) :
    QuietCompletionEdge l Htwo d2 3 6 := by
  refine ⟨WC, t2, 1, 4, 5, WC, R1, _, rfl, by simp [t2], ⟨done, rfl, rfl⟩, ?_, by decide, rfl, rfl,
    rfl, rfl, .inr rfl, .inr ⟨_, .word sig1, .shmem .release, rfl, rfl, ⟨by decide, fun k _ lo hi => by omega,
      by simp [Counter.IsBarrier]⟩, ⟨.word sig1, .shmem .release, .shmem .acquire, rfl, rfl, ?_⟩⟩⟩
  · refine ⟨WC, .complete t2, WC, .delivered WC, 1, .shmem .release, .ge, 1, .shmem .acquire,
      by decide, rfl, rfl, rfl, .inl rfl, by simp [Counter.IsBarrier], ?_, ?_⟩
    · intro k x lo hi _; omega
    · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires]
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, hr, d2, R1, Agent.rankOf]

/-! ### LIT-b13 -/

def T0 : Agent := .thread ⟨0, [0]⟩ 0 0
def T1 : Agent := .thread ⟨1, [0]⟩ 0 0
def x1 : Addr := ⟨.global 1, "x", 0⟩
def arrive (a : Agent) : Occurrence := .issued a ⟨a, .bump ⟨.rendezvous 1, .add, 1, .shmem .release⟩, .noValue⟩
def leave (a : Agent) : Occurrence := .issued a ⟨a, .wait (.rendezvous 1) .ge 3 (.shmem .acquire), .noValue⟩

/-- LIT-b13: rank 0 stores to `x` of rank 1, all three ranks pass the PE barrier, ranks 1
and 2 load `x` of rank 1. -/
def Hb13 : History :=
  [.segment T0 ∅ {x1}, arrive T0, arrive T1, arrive R2, leave T0, leave T1, leave R2,
   .segment T1 {x1} ∅, .segment R2 {x1} ∅]

/-- No occurrence of LIT-b13 is a delivery, so neither new edge occurs: its `HB` is the
pre-M6 one (the plain store is ordered by `RoundEdge` alone, under D2). -/
theorem b13_no_new_edge (l : Launch P) (p : Addr) (i j : Nat) :
    ¬ BarrierCompletionEdge l Hb13 p i j ∧ ¬ QuietCompletionEdge l Hb13 p i j := by
  have nodel : ∀ (i : Nat) (a : Agent) (t : Transfer) (s : Nat), Hb13[i]? ≠ some (.delivered a t s) := by
    intro i a t s h
    have bound := (List.getElem?_eq_some_iff.mp h).1
    simp [Hb13] at bound
    interval_cases i <;> simp [Hb13, arrive, leave] at h
  refine ⟨fun e => ?_, fun e => ?_⟩
  · obtain ⟨a, t, s, h⟩ := BarrierCompletionEdge.delivered e; exact nodel i a t s h
  · obtain ⟨a, t, s, h⟩ := QuietCompletionEdge.delivered e; exact nodel i a t s h

/-! ### The M6 edge's position and owner clauses -/

def leave2 (a : Agent) : Occurrence := .issued a ⟨a, .wait (.rendezvous 1) .ge 2 (.shmem .acquire), .noValue⟩

/-- Position: `WC` and `R1` arrive, `WC` returns and then puts to `d`; the delivery comes
before `R1`'s return of the same round. The transfer started after `WC`'s arrival, so the
delivery gets no M6 edge. -/
def Hm6late : History :=
  [arrive WC, arrive R1, leave2 WC, put, .delivered WC tc 3, leave2 R1, .segment R1 {d} ∅]

theorem late_transfer_no_m6_edge (l : Launch P) (p : Addr) (i j : Nat) :
    ¬ BarrierCompletionEdge l Hm6late p i j := by
  rintro ⟨a, t, s, r, n, o, at_, lt, arr, -⟩
  have bi := (List.getElem?_eq_some_iff.mp at_).1
  simp [Hm6late] at bi
  interval_cases i <;> simp [Hm6late, arrive, leave2, put] at at_
  obtain ⟨rfl, rfl, rfl⟩ := at_
  obtain ⟨y, hy, ey⟩ := Option.bind_eq_some_iff.mp arr
  have br := (List.getElem?_eq_some_iff.mp hy).1
  simp [Hm6late] at br
  interval_cases r <;> simp [Hm6late, arrive, leave2, put] at hy <;> subst hy <;>
    simp [Occurrence.event?] at ey

/-- Owner (D7): `WC` puts to `d`, and `T0` (a thread on `WC`'s rank) and `R1` pass the PE
barrier. `WC` makes no arrival, so its delivery gets no M6 edge. -/
def Hnoarrive : History :=
  [put, .delivered WC tc 0, arrive T0, arrive R1, leave2 T0, leave2 R1, .segment R1 {d} ∅]

theorem no_arrival_no_m6_edge (l : Launch P) (p : Addr) (i j : Nat) :
    ¬ BarrierCompletionEdge l Hnoarrive p i j := by
  rintro ⟨a, t, s, r, n, o, at_, -, arr, -⟩
  have bi := (List.getElem?_eq_some_iff.mp at_).1
  simp [Hnoarrive] at bi
  interval_cases i <;> simp [Hnoarrive, arrive, leave2, put] at at_
  obtain ⟨rfl, rfl, rfl⟩ := at_
  obtain ⟨y, hy, ey⟩ := Option.bind_eq_some_iff.mp arr
  have br := (List.getElem?_eq_some_iff.mp hy).1
  simp [Hnoarrive] at br
  interval_cases r <;> simp [Hnoarrive, arrive, leave2, put] at hy <;> subst hy <;>
    simp [Occurrence.event?, WC, T0, R1] at ey

#axiomsClean barrier_observer
#axiomsClean quiet_observer
#axiomsClean ownRank_isolated
#axiomsClean c06_hb
#axiomsClean c08_global
#axiomsClean c08_ownRank_races
#axiomsClean c04_races
#axiomsClean c05_races
#axiomsClean c06_source_no_edge
#axiomsClean quiet_before_delivery_no_edge
#axiomsClean threshold_one_counts_both
#axiomsClean foreign_quiet_no_edge
#axiomsClean b13_no_new_edge
#axiomsClean late_transfer_no_m6_edge
#axiomsClean no_arrival_no_m6_edge

end VeriTile.Tests.IssuerCompletionLitmus
