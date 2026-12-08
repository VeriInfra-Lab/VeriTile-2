import VeriTile.Dist.HostBarrier
import VeriTile.Dist.HB
import VeriTile.Dist.CurrentStreamOrder.Source
import VeriTile.Meta.StatementAudit

/-! #1181, owner decision of 2026-12-06 (list cu: option (B), guard (B2)).

§1–§2. Regression for the Lean probe of decision list cq. The rendezvous edge
(`RoundEdge`, signed) orders every `HB` predecessor of an arrive. With a B3(b)
mark whose acquire runs on the barrier agent, a copy-engine write before the
mark's release reaches the peer's read through the rendezvous. That history is
not admitted under precondition (d), `Call.RunsPlanFirst`. The same history
without the mark's acquire is admitted and gives no such order.

§3. Under `.global` reach the rendezvous edge orders a cell of a third PE,
which precondition (c) does not allow; `Call.RunAdmitted` therefore requires
`.ownRank` reach (owner decision of 2026-12-07), and `global_rejected` pins it.

§5. Known gap, not guarded here: a copy-engine write reaches the peer through
a plan's `.delivered` wait on a `Call.RunAdmitted` run, without the rendezvous.

The histories are hand-built (precedent: `tests/lean/dist/HBRound.lean`); only
`reach`, `roster` and the initial counts enter `HB`. -/

namespace VeriTile.Tests.HostBarrierPrefix
open VeriTile.Dist VeriTile.Dist.HostBarrier
open VeriTile.Dist.CurrentStreamOrder (Action StreamId Use Bookkeeping)
open VeriTile.Dist.StreamJoinOrder (HostStep)
open VeriTile.Dist.Frontend.TritonDist.Shmem (TeamRound)

/-! ## 1. The probe: two PEs, k = 0 and d = 1, cell `c` on d

  0  ce  segment, writes c              -- RS:573 cudaMemcpyAsync
  1  ce  B3(b) release mark on k's private word
  2  bk  B3(b) acquire                  -- not a plan event: violates (d)
  3  bk  rendezvous arrive
  4  bd  rendezvous arrive
  5  bd  rendezvous wait ge 2
  6  bd  B3(b) release mark on d's private word (after the wait: allowed)
  7  rd  B3(b) acquire
  8  rd  segment, reads c               -- RS:612 ring_reduce -/

def ce : Agent := .cta ⟨0,[5]⟩
def bk : Agent := .cta ⟨0,[1]⟩
def bd : Agent := .cta ⟨1,[1]⟩
def rd : Agent := .cta ⟨1,[2]⟩

def c : Addr := ⟨.global 1, "scatter", 0⟩
def mk : Addr := ⟨.global 0, "b3b_k", 0⟩
def md : Addr := ⟨.global 1, "b3b_d", 0⟩

def copyAct : Action := ⟨ce, "RS:573.cudaMemcpyAsync", 0⟩
def barK : Action := ⟨bk, "RS:608.barrier", 0⟩
def barD : Action := ⟨bd, "RS:608.barrier", 0⟩
def reduceAct : Action := ⟨rd, "RS:612.ring_reduce", 0⟩
def useK : Use := ⟨⟨0,0⟩, copyAct, barK, 0, .queued ⟨0,0⟩ 1⟩
def useD : Use := ⟨⟨1,0⟩, barD, reduceAct, 0, .queued ⟨1,0⟩ 1⟩
def bookK : Bookkeeping := ⟨mk, {p | p.region ≠ "b3b_k"}, [ce]⟩
def bookD : Bookkeeping := ⟨md, {p | p.region ≠ "b3b_d"}, [bd]⟩

/-- Both marks have the shape of admitted B3(b) uses. -/
theorem eligible : useK.Admitted ∧ bookK.Valid useK ∧ useD.Admitted ∧ bookD.Valid useD := by
  refine ⟨⟨rfl,rfl,by decide,rfl,by decide⟩, ?_, ⟨rfl,rfl,by decide,rfl,by decide⟩, ?_⟩
  · exact ⟨rfl, by simp [bookK,mk], by simp [bookK], by simp [bookK], by simp [bookK,useK,ce,Agent.rankOf]⟩
  · exact ⟨rfl, by simp [bookD,md], by simp [bookD], by simp [bookD], by simp [bookD,useD,bd,Agent.rankOf]⟩

private def step_ (s : StreamId) (a : Action) : HostStep := ⟨[(s, a)], none⟩
def callK : Call := ⟨0, ⟨0,0⟩, "RS:608", [step_ ⟨0,0⟩ copyAct, step_ ⟨0,0⟩ barK], 1, bk⟩
def callD : Call := ⟨1, ⟨1,0⟩, "RS:608", [step_ ⟨1,0⟩ barD], 0, bd⟩
def team := [callK, callD]
def none_ : Issued := fun _ => []
def round : TeamRound := ⟨0, 1⟩

def arrive : Event := .bump ⟨.rendezvous 1, .add, 1, .shmem .release⟩
def rdv : Event := .wait (.rendezvous 1) .ge 2 (.shmem .acquire)

/-- The copy is covered, but it issues no NVSHMEM transfer: the plan is the bare rendezvous. -/
theorem plan_is_rendezvous :
    copyAct ∈ callK.covered ∧ callK.plan team none_ round = [arrive, rdv] ∧
      callD.plan team none_ round = [arrive, rdv] := by decide

def iss (a : Agent) (e : Event) : Occurrence := .issued a ⟨a, e, .noValue⟩

def hist : History :=
  [.segment ce ∅ {c}, iss ce bookK.release, iss bk bookK.acquire,
   iss bk arrive, iss bd arrive, iss bd rdv,
   iss bd bookD.release, iss rd bookD.acquire, .segment rd {c} ∅]

def launch (reach : ShmemReach) (w : CellWrites) : Launch Nat where
  program _ := ⟨fun _ => ⟨bk,fun _ => none,fun _ => ∅,fun _ => ∅⟩, fun _ _ => .finish⟩
  start _ := none
  symm := fun _ => Bool.false
  reach := reach
  gridRank _ := 1
  abstractInitial _ := 0
  roster x := if x = .rendezvous 1 then some [bk, bd] else none
  cells := w

theorem po {l : Launch Nat} {h : History} {p : Addr} {i j : Nat} {x y : Occurrence} (a : Agent)
    (hx : h[i]? = some x) (hy : h[j]? = some y) (lt : i < j) (px : x.program? = some a)
    (py : y.program? = some a) : HB l h p i j := .single ⟨x, y, hx, hy, lt, Or.inl ⟨a, px, py⟩⟩

/-- A B3(b) mark: the signed counting edge on a private word. -/
theorem mark {l : Launch Nat} {h : History} (book : Bookkeeping) (rel acq : Agent) (i : Nat)
    (one : book.participants.length = 1) (same : rel.rankOf = acq.rankOf)
    (hx : h[i]? = some (iss rel book.release)) (hy : h[i+1]? = some (iss acq book.acquire)) :
    HB l h c i (i+1) :=
  CountingEdge.hb ⟨rel, book.release, acq, .word book.word, 1, .atomic .gpu .release, .ge, 1,
    .atomic .gpu .acquire, Nat.lt_succ_self i, by simp [hx, iss, Occurrence.event?], rfl,
    by simp [hy, iss, Occurrence.event?, Bookkeeping.acquire, one], Or.inl rfl,
    by simp [Counter.IsBarrier], fun k _ a b _ => by omega,
    by simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires, same]⟩

theorem roundAt (w : CellWrites) : HB (launch .ownRank w) hist c 3 5 := by
  refine .single ⟨iss bk arrive, iss bd rdv, rfl, rfl, by decide, Or.inr (Or.inl ?_)⟩
  refine ⟨.rendezvous 1, bk, bd, .shmem .release, .shmem .acquire, [bk, bd], 1,
    trivial, by simp [launch], by decide, by simp, by simp, rfl, by decide, by decide,
    rfl, rfl, ?_, ?_, ?_⟩
  · intro x hx ae hae b hb hc
    simp [hist, List.take] at hx
    rcases hx with rfl|rfl|rfl|rfl|rfl <;>
      (simp only [iss, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
       first | exact absurd hae (by simp) | (subst hae; simp_all [Event.bump?, Bookkeeping.release, Bookkeeping.acquire, arrive, bookK] <;> (subst hb; simp at hc)))
  · decide
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, c, bd, Agent.rankOf]

/-- Unchanged by #1181 (the signed `HB` is not touched): in this history the
copy-engine write reaches d's read through the rendezvous. -/
theorem copy_write_hb_read (w : CellWrites) : HB (launch .ownRank w) hist c 0 8 :=
  (po ce rfl rfl (by decide) rfl rfl)
  |>.trans (mark bookK ce bk 1 rfl rfl rfl rfl)
  |>.trans (po bk rfl rfl (by decide) rfl rfl)
  |>.trans (roundAt w)
  |>.trans (po bd rfl rfl (by decide) rfl rfl)
  |>.trans (mark bookD bd rd 6 rfl rfl rfl rfl)
  |>.trans (po rd rfl rfl (by decide) rfl rfl)

/-- #1181 item 2. The history is not admitted: before its arrive, k's barrier
agent issues the B3(b) acquire, which is not an event of its plan. -/
theorem probe_rejected : ¬ Call.TeamRunsPlanFirst team none_ round hist := by
  intro admitted
  have k := (admitted callK (by simp [team])).2 2 _ rfl rfl (by rw [plan_is_rendezvous.2.1]; decide)
  rw [plan_is_rendezvous.2.1] at k
  exact absurd k.2 (by decide)

/-! ### Control: the copy segment after ce's release mark. No `HB`, as before. -/

def histLate : History :=
  [iss ce bookK.release, iss bk bookK.acquire, .segment ce ∅ {c},
   iss bk arrive, iss bd arrive, iss bd rdv,
   iss bd bookD.release, iss rd bookD.acquire, .segment rd {c} ∅]

/-- A segment with no later occurrence of its own agent has no outgoing `DirectHB`. -/
theorem no_out {l : Launch P} {h : History} {p : Addr} {i : Nat} {a : Agent} {r w : Set Addr}
    (at_ : h[i]? = some (.segment a r w))
    (last : ∀ j y, i < j → h[j]? = some y → y.program? ≠ some a) :
    ∀ j, ¬ DirectHB l h p i j := by
  rintro j ⟨x, y, hx, hy, lt, po | round | del | sync | count | m6 | quiet⟩
  all_goals rw [at_] at hx; cases hx
  · obtain ⟨b, h1, h2⟩ := po
    simp [Occurrence.program?] at h1; subst h1
    exact last j y lt hy h2
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, src, _⟩ := round
    simp [at_, Occurrence.event?] at src
  · obtain ⟨_, _, bad, _⟩ := del; simp [Occurrence.event?] at bad
  · obtain ⟨_, _, _, _, bad, _⟩ := sync; simp [Occurrence.event?] at bad
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, src, _⟩ := count
    simp [at_, Occurrence.event?] at src
  · obtain ⟨_, _, _, del⟩ := m6.delivered; rw [at_] at del; cases del
  · obtain ⟨_, _, _, del⟩ := quiet.delivered; rw [at_] at del; cases del

theorem control_no_hb (w : CellWrites) : ¬ HB (launch .ownRank w) histLate c 2 8 := by
  intro hb
  obtain ⟨j, first, _⟩ := Relation.TransGen.head'_iff.mp hb
  refine no_out (h := histLate) (i := 2) rfl ?_ j first
  intro j y lt hy
  match j, lt with
  | 3, _ | 4, _ | 5, _ | 6, _ | 7, _ | 8, _ =>
    simp [histLate, iss] at hy; subst hy; simp [Occurrence.program?, ce, bk, bd, rd]
  | n+9, _ => simp [histLate] at hy

#axiomsClean eligible
#axiomsClean plan_is_rendezvous
#axiomsClean copy_write_hb_read
#axiomsClean probe_rejected
#axiomsClean control_no_hb

/-! ## 2. The admitted history: the same run without the acquire on `bk`

d's release mark after the rendezvous wait stays admitted. Nothing on `bk`
observes ce's mark, so the copy-engine write reaches no later occurrence. -/

def histAdmitted : History :=
  [.segment ce ∅ {c}, iss ce bookK.release,
   iss bk arrive, iss bd arrive, iss bd rdv,
   iss bd bookD.release, iss rd bookD.acquire, .segment rd {c} ∅]

theorem admitted_runs_plan_first : Call.TeamRunsPlanFirst team none_ round histAdmitted := by
  intro k hk
  simp only [team, List.mem_cons, List.not_mem_nil, or_false] at hk
  refine ⟨fun i a e hx act => ?_, fun i x hx own => ?_⟩
  · have bound : i < 8 := (List.getElem?_eq_some_iff.mp hx).1
    rcases hk with rfl | rfl <;> interval_cases i <;> simp [histAdmitted, iss] at hx <;>
      obtain ⟨rfl, rfl⟩ := hx <;> simp_all [callK, callD, ce, bk, bd, rd]
  have bound : i < 8 := (List.getElem?_eq_some_iff.mp hx).1
  rcases hk with rfl | rfl <;> simp only [plan_is_rendezvous.2.1, plan_is_rendezvous.2.2] <;>
    interval_cases i <;> simp [histAdmitted] at hx <;> subst hx <;>
    simp [Occurrence.program?, iss, callK, callD, ce, bk, bd, rd] at own <;>
    simp +decide [iss, bk, bd]

/-- Out of ce's release mark only program order leaves, and ce has no later
occurrence: no acquire of the private word or of any counter it bumps follows. -/
private theorem mark_dead (w : CellWrites) : ∀ j, ¬ DirectHB (launch .ownRank w) histAdmitted c 1 j := by
  rintro j ⟨x, y, hx, hy, lt, po | round | init | sync | count | m6 | quiet⟩
  all_goals simp [histAdmitted, iss] at hx; subst hx
  all_goals have bound : j < 8 := (List.getElem?_eq_some_iff.mp hy).1
  · obtain ⟨a, pa, pb⟩ := po
    simp [Occurrence.program?] at pa; subst pa
    interval_cases j <;> simp [histAdmitted, iss] at hy <;> subst hy <;>
      simp [Occurrence.program?, ce, bk, bd, rd] at pb
  · obtain ⟨c', _, _, _, _, _, _, kind, _, _, _, _, _, _, _, src, _⟩ := round
    simp [histAdmitted, iss, Occurrence.event?, Bookkeeping.release] at src
    obtain ⟨-, rfl, -⟩ := src
    exact kind
  · obtain ⟨_, _, ev, _⟩ := init; simp [Occurrence.event?, Bookkeeping.release] at ev
  · obtain ⟨e1, e2, _, _, ev1, ev2, _, _, c', m1, m2, rel, acq, _⟩ := sync
    simp [Occurrence.event?] at ev1; subst ev1
    simp [Event.releaseOf?, Bookkeeping.release] at rel
    obtain ⟨rfl, -⟩ := rel
    interval_cases j <;> simp [histAdmitted, iss] at hy <;> subst hy <;>
      simp [Occurrence.event?] at ev2 <;> subst ev2 <;>
      simp [Event.acquireOf?, arrive, rdv, Bookkeeping.acquire, Bookkeeping.release, bookK, bookD, mk, md] at acq
  · obtain ⟨_, event, _, cnt, _, _, _, n, m', _, ev1, bump, ev2, _⟩ := count
    simp [histAdmitted, iss, Occurrence.event?] at ev1; obtain ⟨rfl, rfl⟩ := ev1
    simp [Event.bump?, Bookkeeping.release] at bump; obtain ⟨rfl, -, -⟩ := bump
    interval_cases j <;>
      simp [histAdmitted, iss, Occurrence.event?, arrive, rdv, Bookkeeping.acquire, Bookkeeping.release, bookK, bookD, mk, md] at ev2
  · obtain ⟨_, _, _, del⟩ := m6.delivered; simp [histAdmitted, iss] at del
  · obtain ⟨_, _, _, del⟩ := quiet.delivered; simp [histAdmitted, iss] at del

/-- On the admitted history the copy-engine write is `HB` before nothing beyond ce's own mark. -/
theorem admitted_copy_unordered (w : CellWrites) : ¬ HB (launch .ownRank w) histAdmitted c 0 7 := by
  have zero : ∀ j, DirectHB (launch .ownRank w) histAdmitted c 0 j → j = 1 := by
    rintro j ⟨x, y, hx, hy, lt, po | round | init | sync | count | m6 | quiet⟩
    all_goals simp [histAdmitted] at hx; subst hx
    · obtain ⟨a, pa, pb⟩ := po
      simp [Occurrence.program?] at pa; subst pa
      have bound : j < 8 := (List.getElem?_eq_some_iff.mp hy).1
      interval_cases j <;> simp [histAdmitted, iss] at hy <;> subst hy <;>
        first | rfl | simp [Occurrence.program?, ce, bk, bd, rd] at pb
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, src, _⟩ := round
      simp [histAdmitted, Occurrence.event?] at src
    · obtain ⟨_, _, ev, _⟩ := init; simp [Occurrence.event?] at ev
    · obtain ⟨_, _, _, _, ev, _⟩ := sync; simp [Occurrence.event?] at ev
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, src, _⟩ := count
      simp [histAdmitted, Occurrence.event?] at src
    · obtain ⟨_, _, _, del⟩ := m6.delivered; simp [histAdmitted] at del
    · obtain ⟨_, _, _, del⟩ := quiet.delivered; simp [histAdmitted] at del
  intro hb
  obtain ⟨j, first, rest⟩ := Relation.TransGen.head'_iff.mp hb
  cases zero j first
  rcases Relation.ReflTransGen.cases_head rest with eq | ⟨k, next, _⟩
  · omega
  · exact mark_dead w k next

#axiomsClean admitted_runs_plan_first
#axiomsClean admitted_copy_unordered

/-! ### Review of #1190: two bypasses that (d) now rejects

Actor bypass: a program other than `bk` emits the arrive with actor `bk`
(`Step.fire` allows it because `bk` lies within `.rank 0`). The arrivals of
`RoundEdge` are counted by actor, so the write of program `x0` before it
reaches d's read. (d) requires that only `bk`'s own program acts as `bk`. -/

def x0 : Agent := .rank 0

def histX : History :=
  [.segment x0 ∅ {c}, .issued x0 ⟨bk, arrive, .noValue⟩, iss bd arrive, iss bd rdv, .segment bd {c} ∅]

private theorem roundX (w : CellWrites) : HB (launch .ownRank w) histX c 1 3 := by
  refine .single ⟨.issued x0 ⟨bk, arrive, .noValue⟩, iss bd rdv, rfl, rfl, by decide, Or.inr (Or.inl ?_)⟩
  refine ⟨.rendezvous 1, bk, bd, .shmem .release, .shmem .acquire, [bk, bd], 1,
    trivial, by simp [launch], by decide, by simp, by simp, rfl, by decide, by decide,
    rfl, rfl, ?_, ?_, ?_⟩
  · intro x hx ae hae b hb hc
    simp [histX, List.take] at hx
    rcases hx with rfl|rfl|rfl <;>
      (simp only [iss, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
       first | exact absurd hae (by simp) | (subst hae; simp_all [Event.bump?, arrive]))
  · decide
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, c, bd, Agent.rankOf]

theorem actor_bypass_orders (w : CellWrites) : HB (launch .ownRank w) histX c 0 4 :=
  (po x0 rfl rfl (by decide) rfl rfl) |>.trans (roundX w) |>.trans (po bd rfl rfl (by decide) rfl rfl)

theorem actor_bypass_rejected : ¬ Call.TeamRunsPlanFirst team none_ round histX :=
  fun admitted => absurd ((admitted callK (by simp [team])).1 1 x0 ⟨bk, arrive, .noValue⟩ rfl rfl)
    (by decide)

/-- A write segment on the barrier agent before its arrive (the T03 `HostInit`
pattern) is rejected. -/
def histW : History := [.segment bk ∅ {c}, iss bk arrive, iss bd arrive, iss bd rdv]

theorem segment_before_arrive_rejected : ¬ Call.TeamRunsPlanFirst team none_ round histW := by
  intro admitted
  have k := (admitted callK (by simp [team])).2 0 _ rfl rfl (by rw [plan_is_rendezvous.2.1]; decide)
  exact Set.singleton_ne_empty c k.2

#axiomsClean actor_bypass_orders
#axiomsClean actor_bypass_rejected
#axiomsClean segment_before_arrive_rejected

/-- An event of the plan issued by the agent's program but with another actor
is rejected by the issued clause's actor check. -/
theorem foreign_actor_rejected :
    ¬ Call.TeamRunsPlanFirst team none_ round [.issued bk ⟨ce, arrive, .noValue⟩] := by
  intro admitted
  have k := (admitted callK (by simp [team])).2 0 _ rfl rfl (by rw [plan_is_rendezvous.2.1]; decide)
  exact absurd k.1 (by decide)

#axiomsClean foreign_actor_rejected

/-! ## 4. `Call.RunAdmitted` (re-review of #1190)

(d) alone constrains only the first arrive of each team agent and says nothing
about who else is on the host counter's roster. `RunAdmitted` adds that the
roster is exactly the team's agents and that each arrives at most once. -/

theorem teamAdm : callD.TeamAdmitted team none_ := by
  refine ⟨by simp [team], by decide, ?_⟩
  intro k hk
  simp only [team, List.mem_cons, List.not_mem_nil, or_false] at hk
  rcases hk with rfl | rfl
  · exact ⟨rfl, ⟨[1], rfl⟩, ⟨barK, by decide⟩, by rw [show callK.joins = [] from rfl]; simp,
      by simp [none_], by simp [none_]⟩
  · exact ⟨rfl, ⟨[1], rfl⟩, ⟨barD, by decide⟩, by rw [show callD.joins = [] from rfl]; simp,
      by simp [none_], by simp [none_]⟩

/-- Positive witness: the admitted probe history is a `RunAdmitted` run. -/
theorem runAdmitted_pos (w : CellWrites) :
    callD.RunAdmitted team none_ round (launch .ownRank w) histAdmitted := by
  refine ⟨teamAdm, admitted_runs_plan_first, rfl, by simp [launch, counter, round, team, callK, callD], ?_⟩
  intro k hk
  simp only [team, List.mem_cons, List.not_mem_nil, or_false] at hk
  rcases hk with rfl | rfl <;> decide

/-- Precondition (c) on the admitted team (#834): `bk`'s arrive pairs with d's
rendezvous wait under `.ownRank` at d's cell `c`, and `pairs_only_own_rank`
places `c` on d's rank. -/
theorem own_rank_pair_at_d :
    Mode.Pairs .ownRank c bk callD.proxy (.shmem .release) (.shmem .acquire) ∧
      c.space = .global callD.rank :=
  have pairs : Mode.Pairs .ownRank c bk callD.proxy (.shmem .release) (.shmem .acquire) := by
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, c, callD, bd, Agent.rankOf]
  ⟨pairs, (teamAdm.admitted callD (by simp [team])).pairs_only_own_rank pairs⟩

#axiomsClean own_rank_pair_at_d

/-! ### A second arrive on the same agent, after a write by `bk`

The plan prefix `[arrive]` is met by the first arrive, so (d) holds, but the
second round's edge orders `bk`'s write before d's read. -/

def round2 : TeamRound := ⟨0, 2⟩
def rdv2 : Event := .wait (.rendezvous 1) .ge 4 (.shmem .acquire)

theorem plan2 : callK.plan team none_ round2 = [arrive, rdv2] ∧
    callD.plan team none_ round2 = [arrive, rdv2] := by decide

def hist2 : History :=
  [iss bk arrive, iss bd arrive, iss bd rdv,
   .segment bk ∅ {c}, iss bk arrive, iss bd arrive, iss bd rdv2, .segment bd {c} ∅]

theorem hist2_runs_plan_first : Call.TeamRunsPlanFirst team none_ round2 hist2 := by
  intro k hk
  simp only [team, List.mem_cons, List.not_mem_nil, or_false] at hk
  refine ⟨fun i a e hx act => ?_, fun i x hx own => ?_⟩
  · have bound : i < 8 := (List.getElem?_eq_some_iff.mp hx).1
    rcases hk with rfl | rfl <;> interval_cases i <;> simp [hist2, iss] at hx <;>
      obtain ⟨rfl, rfl⟩ := hx <;> simp_all [callK, callD, bk, bd]
  have bound : i < 8 := (List.getElem?_eq_some_iff.mp hx).1
  rcases hk with rfl | rfl <;> simp only [plan2.1, plan2.2] <;>
    interval_cases i <;> simp [hist2] at hx <;> subst hx <;>
    simp [Occurrence.program?, iss, callK, callD, bk, bd] at own <;>
    simp +decide [iss, bk, bd]

private theorem round2Edge (w : CellWrites) : HB (launch .ownRank w) hist2 c 4 6 := by
  refine .single ⟨iss bk arrive, iss bd rdv2, rfl, rfl, by decide, Or.inr (Or.inl ?_)⟩
  refine ⟨.rendezvous 1, bk, bd, .shmem .release, .shmem .acquire, [bk, bd], 2,
    trivial, by simp [launch], by decide, by simp, by simp, rfl, by decide, by decide,
    rfl, rfl, ?_, ?_, ?_⟩
  · intro x hx ae hae b hb hc
    simp [hist2, List.take] at hx
    rcases hx with rfl|rfl|rfl|rfl|rfl|rfl <;>
      (simp only [iss, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
       first | exact absurd hae (by simp) | (subst hae; simp_all [Event.bump?, arrive, rdv]))
  · decide
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, c, bd, Agent.rankOf]

theorem second_call_orders (w : CellWrites) : HB (launch .ownRank w) hist2 c 3 7 :=
  (po bk rfl rfl (by decide) rfl rfl) |>.trans (round2Edge w) |>.trans (po bd rfl rfl (by decide) rfl rfl)

theorem second_call_rejected (w : CellWrites) :
    ¬ callD.RunAdmitted team none_ round2 (launch .ownRank w) hist2 :=
  fun h => absurd (h.2.2.2.2 callK (by simp [team])) (by decide)

/-! ### A roster with agents outside the team

`x1` writes and arrives on the host counter; (d) says nothing about `x1`. -/

def x1 : Agent := .cta ⟨0,[7]⟩
def y1 : Agent := .cta ⟨1,[7]⟩
def launch4 (w : CellWrites) : Launch Nat :=
  { launch .ownRank w with roster := fun x => if x = .rendezvous 1 then some [bk, bd, x1, y1] else none }

def hist4 : History :=
  [.segment x1 ∅ {c}, iss x1 arrive, iss y1 arrive, iss bk arrive, iss bd arrive, iss bd rdv2,
   .segment bd {c} ∅]

theorem hist4_runs_plan_first : Call.TeamRunsPlanFirst team none_ round2 hist4 := by
  intro k hk
  simp only [team, List.mem_cons, List.not_mem_nil, or_false] at hk
  refine ⟨fun i a e hx act => ?_, fun i x hx own => ?_⟩
  · have bound : i < 7 := (List.getElem?_eq_some_iff.mp hx).1
    rcases hk with rfl | rfl <;> interval_cases i <;> simp [hist4, iss] at hx <;>
      obtain ⟨rfl, rfl⟩ := hx <;> simp_all [callK, callD, bk, bd, x1, y1]
  have bound : i < 7 := (List.getElem?_eq_some_iff.mp hx).1
  rcases hk with rfl | rfl <;> simp only [plan2.1, plan2.2] <;>
    interval_cases i <;> simp [hist4] at hx <;> subst hx <;>
    simp [Occurrence.program?, iss, callK, callD, bk, bd, x1, y1] at own <;>
    simp +decide [iss, bk, bd]

private theorem round4Edge (w : CellWrites) : HB (launch4 w) hist4 c 1 5 := by
  refine .single ⟨iss x1 arrive, iss bd rdv2, rfl, rfl, by decide, Or.inr (Or.inl ?_)⟩
  refine ⟨.rendezvous 1, x1, bd, .shmem .release, .shmem .acquire, [bk, bd, x1, y1], 1,
    trivial, by simp [launch4, launch], by decide, by simp, by simp, rfl, by decide, by decide,
    rfl, rfl, ?_, ?_, ?_⟩
  · intro x hx ae hae b hb hc
    simp [hist4, List.take] at hx
    rcases hx with rfl|rfl|rfl|rfl|rfl <;>
      (simp only [iss, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
       first | exact absurd hae (by simp) | (subst hae; simp_all [Event.bump?, arrive]))
  · decide
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, c, bd, Agent.rankOf]

theorem roster_orders (w : CellWrites) : HB (launch4 w) hist4 c 0 6 :=
  (po x1 rfl rfl (by decide) rfl rfl) |>.trans (round4Edge w) |>.trans (po bd rfl rfl (by decide) rfl rfl)

theorem roster_rejected (w : CellWrites) : ¬ callD.RunAdmitted team none_ round2 (launch4 w) hist4 :=
  fun h => absurd h.2.2.2.1 (by simp [launch4, launch, counter, round2, team, callK, callD])

#axiomsClean teamAdm
#axiomsClean runAdmitted_pos
#axiomsClean hist2_runs_plan_first
#axiomsClean second_call_orders
#axiomsClean second_call_rejected
#axiomsClean hist4_runs_plan_first
#axiomsClean roster_orders
#axiomsClean roster_rejected

/-! ### A second rendezvous counter with the same roster (third review of #1190)

`bk` runs its plan on the host counter, writes, and then arrives on
`.rendezvous 3`, whose roster is also `[bk, bd]`. (d), the host counter's
roster and its arrival count all hold; the edge on the other counter orders
the write. `RunAdmitted` bounds each agent's arrivals over every barrier counter. -/

def launch2 (w : CellWrites) : Launch Nat :=
  { launch .ownRank w with
    roster := fun x => if x = .rendezvous 1 ∨ x = .rendezvous 3 then some [bk, bd] else none }
def arr3 : Event := .bump ⟨.rendezvous 3, .add, 1, .shmem .release⟩
def rdv3 : Event := .wait (.rendezvous 3) .ge 2 (.shmem .acquire)

def histO : History :=
  [iss bk arrive, iss bd arrive, iss bd rdv, .segment bk ∅ {c}, iss bk arr3, iss bd arr3, iss bd rdv3,
   .segment bd {c} ∅]

theorem histO_runs_plan_first : Call.TeamRunsPlanFirst team none_ round histO := by
  intro k hk
  simp only [team, List.mem_cons, List.not_mem_nil, or_false] at hk
  refine ⟨fun i a e hx act => ?_, fun i x hx own => ?_⟩
  · have bound : i < 8 := (List.getElem?_eq_some_iff.mp hx).1
    rcases hk with rfl | rfl <;> interval_cases i <;> simp [histO, iss] at hx <;>
      obtain ⟨rfl, rfl⟩ := hx <;> simp_all [callK, callD, bk, bd]
  have bound : i < 8 := (List.getElem?_eq_some_iff.mp hx).1
  rcases hk with rfl | rfl <;> simp only [plan_is_rendezvous.2.1, plan_is_rendezvous.2.2] <;>
    interval_cases i <;> simp [histO] at hx <;> subst hx <;>
    simp [Occurrence.program?, iss, callK, callD, bk, bd] at own <;>
    simp +decide [iss, bk, bd]

private theorem round3Edge (w : CellWrites) : HB (launch2 w) histO c 4 6 := by
  refine .single ⟨iss bk arr3, iss bd rdv3, rfl, rfl, by decide, Or.inr (Or.inl ?_)⟩
  refine ⟨.rendezvous 3, bk, bd, .shmem .release, .shmem .acquire, [bk, bd], 1,
    trivial, by simp [launch2, launch], by decide, by simp, by simp, rfl, by decide, by decide,
    rfl, rfl, ?_, ?_, ?_⟩
  · intro x hx ae hae b hb hc
    simp [histO, List.take] at hx
    rcases hx with rfl|rfl|rfl|rfl|rfl|rfl <;>
      (simp only [iss, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
       first | exact absurd hae (by simp) | (subst hae; simp_all [Event.bump?, arrive, arr3, rdv] <;> (subst hb; simp at hc)))
  · decide
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, c, bd, Agent.rankOf]

theorem other_counter_orders (w : CellWrites) : HB (launch2 w) histO c 3 7 :=
  (po bk rfl rfl (by decide) rfl rfl) |>.trans (round3Edge w) |>.trans (po bd rfl rfl (by decide) rfl rfl)

/-- The host counter's own conditions hold; the bound over every barrier counter fails. -/
theorem other_counter_rejected (w : CellWrites) :
    (launch2 w).roster (counter round) = some (team.map (·.proxy)) ∧
      ¬ callD.RunAdmitted team none_ round (launch2 w) histO :=
  ⟨by simp [launch2, launch, counter, round, team, callK, callD],
   fun h => absurd (h.2.2.2.2 callK (by simp [team])) (by decide)⟩

#axiomsClean histO_runs_plan_first
#axiomsClean other_counter_orders
#axiomsClean other_counter_rejected

/-- The same bypass on a phase counter with the same roster: the bound counts
phase counters as well. -/
def phaseC : Counter := .phase ⟨0,[1]⟩ 0
def launchP (w : CellWrites) : Launch Nat :=
  { launch .ownRank w with
    roster := fun x => if x = .rendezvous 1 ∨ x = phaseC then some [bk, bd] else none }
def arrP : Event := .bump ⟨phaseC, .add, 1, .shmem .release⟩
def rdvP : Event := .wait phaseC .ge 2 (.shmem .acquire)

def histP : History :=
  [iss bk arrive, iss bd arrive, iss bd rdv, .segment bk ∅ {c}, iss bk arrP, iss bd arrP, iss bd rdvP,
   .segment bd {c} ∅]

private theorem phaseEdge (w : CellWrites) : HB (launchP w) histP c 4 6 := by
  refine .single ⟨iss bk arrP, iss bd rdvP, rfl, rfl, by decide, Or.inr (Or.inl ?_)⟩
  refine ⟨phaseC, bk, bd, .shmem .release, .shmem .acquire, [bk, bd], 1,
    trivial, by simp [launchP, launch], by decide, by simp, by simp, rfl, by decide, by decide,
    rfl, rfl, ?_, ?_, ?_⟩
  · intro x hx ae hae b hb hc
    simp [histP, List.take] at hx
    rcases hx with rfl|rfl|rfl|rfl|rfl|rfl <;>
      (simp only [iss, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
       first | exact absurd hae (by simp) | (subst hae; simp_all [Event.bump?, arrive, arrP, rdv, phaseC] <;> (subst hb; simp at hc)))
  · decide
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, c, bd, Agent.rankOf]

theorem phase_counter_orders (w : CellWrites) : HB (launchP w) histP c 3 7 :=
  (po bk rfl rfl (by decide) rfl rfl) |>.trans (phaseEdge w) |>.trans (po bd rfl rfl (by decide) rfl rfl)

theorem phase_counter_rejected (w : CellWrites) :
    (launchP w).roster (counter round) = some (team.map (·.proxy)) ∧
      ¬ callD.RunAdmitted team none_ round (launchP w) histP :=
  ⟨by simp [launchP, launch, counter, round, team, callK, callD, phaseC],
   fun h => absurd (h.2.2.2.2 callK (by simp [team])) (by decide)⟩

#axiomsClean phase_counter_orders
#axiomsClean phase_counter_rejected

/-! ## 3. `.global` reach orders a third PE's cell (#1181 item 3)

Barrier agents `bk` (PE 0) and `bd` (PE 1) run only their plans, so (d)
holds. Under `.global` reach the rendezvous edge from `bk`'s arrive to `bd`'s
wait still orders the cell `c2` of PE 2, which is neither party: PE 1's read
of `c2` is `HB` after PE 0's arrive. Precondition (c) makes no claim for any
PE but the target, and `Call.Admitted.pairs_only_own_rank` holds only under
`.ownRank`. `Call.RunAdmitted` requires `.ownRank` reach (owner decision of
2026-12-07), so this run is not admitted (`global_rejected`). -/

def c2 : Addr := ⟨.global 2, "scatter", 0⟩

def histG : History := [iss bk arrive, iss bd arrive, iss bd rdv, .segment bd {c2} ∅]

theorem global_admitted : Call.TeamRunsPlanFirst team none_ round histG := by
  intro k hk
  simp only [team, List.mem_cons, List.not_mem_nil, or_false] at hk
  refine ⟨fun i a e hx act => ?_, fun i x hx own => ?_⟩
  · have bound : i < 4 := (List.getElem?_eq_some_iff.mp hx).1
    rcases hk with rfl | rfl <;> interval_cases i <;> simp [histG, iss] at hx <;>
      obtain ⟨rfl, rfl⟩ := hx <;> simp_all [callK, callD, bk, bd]
  have bound : i < 4 := (List.getElem?_eq_some_iff.mp hx).1
  rcases hk with rfl | rfl <;> simp only [plan_is_rendezvous.2.1, plan_is_rendezvous.2.2] <;>
    interval_cases i <;> simp [histG] at hx <;> subst hx <;>
    simp [Occurrence.program?, iss, callK, callD, bk, bd] at own <;>
    simp +decide [iss, bk, bd]

theorem roundG (w : CellWrites) : HB (launch .global w) histG c2 0 2 := by
  refine .single ⟨iss bk arrive, iss bd rdv, rfl, rfl, by decide, Or.inr (Or.inl ?_)⟩
  refine ⟨.rendezvous 1, bk, bd, .shmem .release, .shmem .acquire, [bk, bd], 1,
    trivial, by simp [launch], by decide, by simp, by simp, rfl, by decide, by decide,
    rfl, rfl, ?_, ?_, ?_⟩
  · intro x hx ae hae b hb hc
    simp [histG, List.take] at hx
    rcases hx with rfl|rfl <;>
      (simp only [iss, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
       subst hae; simp_all [Event.bump?, arrive])
  · decide
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, launch]

/-- #1181 item 3. Under `.global` reach, with (d) satisfied, PE 1's read of
PE 2's cell `c2` is `HB` after PE 0's arrive; PE 2 is neither party. -/
theorem global_orders_third_pe (w : CellWrites) :
    c2.space ≠ .global bk.rankOf ∧ c2.space ≠ .global bd.rankOf ∧
      HB (launch .global w) histG c2 0 3 :=
  ⟨by decide, by decide, (roundG w).trans (po bd rfl rfl (by decide) rfl rfl)⟩

/-- Under `.ownRank` the same arrive and wait do not pair at `c2`. -/
theorem own_rank_excludes_third_pe :
    ¬ Mode.Pairs .ownRank c2 bk bd (.shmem .release) (.shmem .acquire) := by
  simp [Mode.Pairs, c2, bd, Agent.rankOf]

/-- The same history on the `.global` launch is not `RunAdmitted`: the reach conjunct fails. -/
theorem global_rejected (w : CellWrites) : ¬ callD.RunAdmitted team none_ round (launch .global w) histG :=
  fun h => absurd h.2.2.1 (by simp [launch])

#axiomsClean global_admitted
#axiomsClean global_orders_third_pe
#axiomsClean global_rejected
#axiomsClean own_rank_excludes_third_pe

/-! ## 5. Known gap: the delivery-wait route (list cu addendum, 2026-12-06)

The delivery wait orders only the payload of the counted transfer; other `HB`
predecessors that reach the peer through it need a named assumption
(§5.9 Non-claims). The model's `HB` still has the route: a copy-engine write,
a B3(b) mark acquired by the K12 agent `wk`, its unsignalled put, the delivery,
and the signed counting edge into d's plan wait order the write before d's
read. The run is `Call.RunAdmitted`, and the chain uses no rendezvous edge: it
holds on every `.ownRank` launch, including one with no roster at all.

  0  ce  segment, writes c
  1  ce  B3(b) release mark on k's private word
  2  wk  B3(b) acquire                  -- copy → K12 on one stream
  3  wk  initiates the unsignalled put
  4      delivery of the put (completion adds 1 to `.delivered wk`)
  5  bk  plan: wait `.delivered wk` ge 1
  6  bk  plan: rendezvous arrive
  7  bd  plan: wait `.delivered wk` ge 1
  8  bd  plan: rendezvous arrive
  9  bd  plan: rendezvous wait ge 2
 10  bd  B3(b) release mark on d's private word
 11  rd  B3(b) acquire
 12  rd  segment, reads c -/

def wk : Agent := .cta ⟨0,[0]⟩
def k12Act : Action := ⟨wk, "K12.putmem_nbi", 0⟩
def useQ : Use := ⟨⟨0,0⟩, copyAct, k12Act, 0, .queued ⟨0,0⟩ 1⟩

theorem eligibleQ : useQ.Admitted ∧ bookK.Valid useQ :=
  ⟨⟨rfl,rfl,by decide,rfl,by decide⟩,
   ⟨rfl, by simp [bookK,mk], by simp [bookK], by simp [bookK], by simp [bookK,useQ,ce,Agent.rankOf]⟩⟩

def tQ : Transfer :=
  ⟨[⟨.global 0, "src", 0⟩], [⟨.global 1, "dst", 0⟩], Bool.false, some ⟨.delivered wk, .add, 1, .shmem .release⟩⟩
def issuedQ : Issued := fun x => if x = k12Act then [(wk, 1)] else []
def callQ : Call := ⟨0, ⟨0,0⟩, "RS:608", [step_ ⟨0,0⟩ copyAct, step_ ⟨0,0⟩ k12Act, step_ ⟨0,0⟩ barK], 2, bk⟩
def teamQ := [callQ, callD]
def waitQ : Event := .wait (.delivered wk) .ge 1 (.shmem .acquire)

theorem planQ : callQ.plan teamQ issuedQ round = [waitQ, arrive, rdv] ∧
    callD.plan teamQ issuedQ round = [waitQ, arrive, rdv] := by decide

def histQ : History :=
  [.segment ce ∅ {c}, iss ce bookK.release, iss wk bookK.acquire, iss wk (.initiate tQ),
   .delivered wk tQ 3, iss bk waitQ, iss bk arrive, iss bd waitQ, iss bd arrive, iss bd rdv,
   iss bd bookD.release, iss rd bookD.acquire, .segment rd {c} ∅]

theorem histQ_runs_plan_first : Call.TeamRunsPlanFirst teamQ issuedQ round histQ := by
  intro k hk
  simp only [teamQ, List.mem_cons, List.not_mem_nil, or_false] at hk
  refine ⟨fun i a e hx act => ?_, fun i x hx own => ?_⟩
  · have bound : i < 13 := (List.getElem?_eq_some_iff.mp hx).1
    rcases hk with rfl | rfl <;> interval_cases i <;> simp [histQ, iss] at hx <;>
      obtain ⟨rfl, rfl⟩ := hx <;> simp_all [callQ, callD, ce, wk, bk, bd, rd]
  have bound : i < 13 := (List.getElem?_eq_some_iff.mp hx).1
  rcases hk with rfl | rfl <;> simp only [planQ.1, planQ.2] <;>
    interval_cases i <;> simp [histQ] at hx <;> subst hx <;>
    simp [Occurrence.program?, iss, callQ, callD, ce, wk, bk, bd, rd] at own <;>
    simp +decide [iss, bk, bd]

theorem runAdmittedQ (w : CellWrites) :
    callD.RunAdmitted teamQ issuedQ round (launch .ownRank w) histQ := by
  refine ⟨⟨by simp [teamQ], by decide, ?_⟩, histQ_runs_plan_first, rfl,
    by simp [launch, counter, round, teamQ, callQ, callD], ?_⟩
  · intro k hk
    simp only [teamQ, List.mem_cons, List.not_mem_nil, or_false] at hk
    rcases hk with rfl | rfl
    · exact ⟨rfl, ⟨[1], rfl⟩, ⟨barK, by decide⟩, by rw [show callQ.joins = [] from rfl]; simp,
        by decide, by decide⟩
    · exact ⟨rfl, ⟨[1], rfl⟩, ⟨barD, by decide⟩, by rw [show callD.joins = [] from rfl]; simp,
        by decide, by decide⟩
  · intro k hk
    simp only [teamQ, List.mem_cons, List.not_mem_nil, or_false] at hk
    rcases hk with rfl | rfl <;> decide

/-- The 8-step chain: program order, the mark, program order, initiate →
delivered, the counting edge on `.delivered wk` into d's plan wait, program
order, the mark, program order. It holds on any launch with `.ownRank` reach,
so it does not depend on the rendezvous roster. -/
theorem delivery_wait_chain {l : Launch Nat} (reach : l.reach = .ownRank) : HB l histQ c 0 12 := by
  have delivered : HB l histQ c 3 4 :=
    .single ⟨_, _, rfl, rfl, by decide, Or.inr (Or.inr (Or.inl ⟨wk, tQ, rfl, rfl⟩))⟩
  have count : HB l histQ c 4 7 := by
    refine CountingEdge.hb ⟨wk, .complete tQ, bd, .delivered wk, 1, .shmem .release, .ge, 1,
      .shmem .acquire, by decide, rfl, rfl, rfl, Or.inl rfl, by simp [Counter.IsBarrier], ?_, ?_⟩
    · intro k x lo hi hx
      match k, lo, hi with
      | 5, _, _ | 6, _, _ =>
        simp [histQ, iss] at hx; subst hx
        simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, waitQ, arrive]
    · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, reach, c, bd, Agent.rankOf]
  exact (po ce rfl rfl (by decide) rfl rfl)
    |>.trans (mark bookK ce wk 1 rfl rfl rfl rfl)
    |>.trans (po wk rfl rfl (by decide) rfl rfl)
    |>.trans delivered |>.trans count
    |>.trans (po bd rfl rfl (by decide) rfl rfl)
    |>.trans (mark bookD bd rd 10 rfl rfl rfl rfl)
    |>.trans (po rd rfl rfl (by decide) rfl rfl)

/-- Known gap, pinned: on a `Call.RunAdmitted` run the copy-engine write is
`HB` before d's read, and the same order holds with no rendezvous roster. -/
theorem delivery_wait_orders_copy (w : CellWrites) :
    callD.RunAdmitted teamQ issuedQ round (launch .ownRank w) histQ ∧
      HB (launch .ownRank w) histQ c 0 12 ∧
      HB { launch .ownRank w with roster := fun _ => none } histQ c 0 12 :=
  ⟨runAdmittedQ w, delivery_wait_chain rfl, delivery_wait_chain rfl⟩

#axiomsClean eligibleQ
#axiomsClean planQ
#axiomsClean histQ_runs_plan_first
#axiomsClean delivery_wait_orders_copy

end VeriTile.Tests.HostBarrierPrefix
