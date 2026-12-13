import tests.lean.dist.D1Narrow

/-! #1472, list 19 (b). Necessary condition on any proposed two-call
derivation at the signed host barrier's reach. -/
namespace VeriTile.Tests.D1ReuseCut
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open VeriTile.Bench.MoeAllToAllSingle2D.Layout

variable {P : Type} {l : Launch P} {h : History} {p : Addr} {i j d : Nat}

private def Coherent (h : History) : Prop :=
  ∀ x ∈ h, ∀ b, x.program? = some b → x.owner.rankOf = b.rankOf

private theorem snoc {x : Occurrence} (prev : Coherent h)
    (next : ∀ b, x.program? = some b → x.owner.rankOf = b.rankOf) :
    Coherent (h ++ [x]) := by
  intro y hy
  rcases List.mem_append.mp hy with prior | last
  · exact prev y prior
  · obtain rfl := List.mem_singleton.mp last
    exact next

private theorem same_rank {x a : Agent} (h : x.within a) : x.rankOf = a.rankOf := by
  cases x <;> cases a <;> simp_all [Agent.within, Agent.rankOf, Agent.cta?]

private theorem coherent_group {a : Agent} {s t : Machine} {es vs}
    (g : FireGroup l a s es t vs) (prior : Coherent s.history)
    (owned : ∀ x ∈ es, x.actor.within a) : Coherent t.history := by
  induction g with
  | nil => exact prior
  | @cons s x mem pending v xs final vs _ _ _ _ _ ih =>
    refine ih (snoc prior ?_) (fun e he => owned _ (List.mem_cons_of_mem _ he))
    rintro b hb
    change some a = some b at hb
    cases hb
    exact same_rank (owned x List.mem_cons_self)

private theorem coherent_run {s t : Config P} {cs}
    (run : Run l s cs t) (prior : Coherent s.history) : Coherent t.history := by
  induction run with
  | nil => exact prior
  | cons first _ ih =>
    apply ih
    cases first with
    | segment => exact snoc prior (by simp [Occurrence.program?, Occurrence.owner])
    | deliver => exact snoc prior (by simp [Occurrence.program?])
    | fire _ owned g => exact coherent_group g prior owned

/-- An acquisition on a CUDA system-scope atomic. -/
def sys (x : Occurrence) : Bool :=
  match x.event?.bind (fun e => e.2.acquireOf?) with
  | some (_, .atomic .sys o) => o.acquires
  | _ => false

private theorem owner_of_event {x : Occurrence} {a : Agent} {e : Event}
    (ev : x.event? = some (a,e)) : x.owner = a := by
  cases x <;> simp [Occurrence.event?] at ev <;> exact ev.1

private theorem pair {y : Occurrence} {a b : Agent} {ey : Event} {c : Counter}
    {u v : Mode} (reach : l.reach = .ownRank) (cell : p.space = .global d)
    (hy : y.event? = some (b,ey))
    (own : a.rankOf = d) (pair : Mode.Pairs l.reach p a b u v)
    (acq : ey.acquireOf? = some (c,v)) (no : sys y = false) :
    y.owner.rankOf = d := by
  rw [owner_of_event hy]
  cases u <;> cases v <;> try contradiction
  · rename_i _ _ sc _
    by_contra ne
    have eq : sc = .sys := Scope.covers_ne_rank_eq_sys pair.2.2.2 (by rw [own]; exact Ne.symm ne)
    simp [sys, hy, acq, eq, pair.2.1] at no
  · rcases pair.2.2 with h | h
    · rw [reach] at h; contradiction
    · exact (Space.global.inj (cell.symm.trans h)).symm

private theorem round_local {y : Occurrence} (reach : l.reach = .ownRank)
    (cell : p.space = .global d) (source : ∀ a e, (h[i]? >>= Occurrence.event?) = some (a,e) →
      a.rankOf = d) (hy : h[j]? = some y) (no : sys y = false)
    (e : RoundEdge l h p i j) : y.owner.rankOf = d := by
  obtain ⟨c,a,b,u,v,ms,k,_,_,_,_,_,_,_,_,src,dst,_,_,pairs⟩ := e
  rw [hy] at dst
  exact pair (c := c) reach cell dst (source _ _ src) pairs rfl no

private theorem preserve (reach : l.reach = .ownRank) (cell : p.space = .global d)
    (coh : Coherent h) (no : h.any sys = false)
    (edge : DirectHB l h p i j)
    {x y : Occurrence} (hx : h[i]? = some x) (hy : h[j]? = some y)
    (own : x.owner.rankOf = d) : y.owner.rankOf = d := by
  have mx := List.mem_of_getElem? hx
  have my := List.mem_of_getElem? hy
  have noY : sys y = false := by simpa using List.any_eq_false.mp no y my
  obtain ⟨x',y',he,hf,_,cases⟩ := edge
  rw [hx] at he
  rw [hy] at hf
  cases he
  cases hf
  rcases cases with po | rnd | delivery | sync | count | barrier | quiet
  · obtain ⟨a,hx',hy'⟩ := po
    exact (coh y my a hy').trans ((coh x mx a hx').symm.trans own)
  · exact round_local reach cell (fun a e ha => by
      rw [hx] at ha
      exact (congrArg Agent.rankOf (owner_of_event ha)).symm.trans own) hy noY rnd
  · obtain ⟨a,t,he,rfl⟩ := delivery
    exact (congrArg Agent.rankOf (owner_of_event he)).symm.trans own
  · obtain ⟨⟨a,ex⟩,⟨b,ey⟩,_,_,he,hf,_,_,c,m,m',_,acq,pairs⟩ := sync
    exact pair reach cell hf ((congrArg Agent.rankOf (owner_of_event he)).symm.trans own) pairs acq noY
  · obtain ⟨a,ex,b,c,amt,u,cmp,n,v,_,he,_,hf,_,_,_,pairs⟩ := count
    rw [hx] at he
    rw [hy] at hf
    exact pair (c := c) reach cell hf ((congrArg Agent.rankOf (owner_of_event he)).symm.trans own) pairs rfl noY
  · obtain ⟨a,t,s,r,n,o,del,_,arr,rd⟩ := barrier
    rw [hx] at del
    cases del
    exact round_local reach cell (fun b e hb => by rw [arr] at hb; cases hb; exact own) hy noY rd
  · obtain ⟨a,t,s,q,r,b,o,e,_,_,_,_,_,_,_,_,he,scope,_⟩ := quiet
    rw [hy] at he
    rw [owner_of_event he]
    rcases scope with eq | eq
    · rw [reach] at eq; contradiction
    · exact (Space.global.inj (cell.symm.trans eq)).symm

private theorem local_hb (reach : l.reach = .ownRank) (cell : p.space = .global d)
    (coh : Coherent h) (no : h.any sys = false)
    (edge : HB l h p i j)
    {x y : Occurrence} (hx : h[i]? = some x) (hy : h[j]? = some y)
    (own : x.owner.rankOf = d) : y.owner.rankOf = d := by
  induction edge generalizing y with
  | single e => exact preserve reach cell coh no e hx hy own
  | tail _ e ih =>
    obtain ⟨z, hz⟩ := (show ∃ z, _ = some z from ⟨e.choose, e.choose_spec.choose_spec.1⟩)
    exact preserve reach cell coh no e hz hy (ih hz)

/-- Necessary condition for *any* rank exit on this address, not just
for a proposed chain through a particular rendezvous. -/
theorem exit_needs_system {m : DistState} {cs : Schedule} {f : Config P}
    (reach : l.reach = .ownRank) (run : Run l (l.initial m) cs f)
    {x y : Occurrence} (hx : f.history[i]? = some x) (hy : f.history[j]? = some y)
    (cell : p.space = .global x.owner.rankOf) (peer : y.owner.rankOf ≠ x.owner.rankOf)
    (edge : HB l f.history p i j) : f.history.any sys = true := by
  by_contra n
  have coh := coherent_run run (by simp [Coherent, Launch.initial])
  exact peer (local_hb reach cell coh (by simpa using n) edge hx hy rfl)

/-- The copy read and a later peer delivery to its slot force a race,
unless some CUDA system-scope acquire was issued. No new order premise. -/
theorem race_or_system {m : DistState} {cs : Schedule} {f : Config P}
    (reach : l.reach = .ownRank) (run : Run l (l.initial m) cs f)
    {a b : Agent} {rs ws : Set Addr} {t : Transfer} {ticket : Nat}
    (lt : i < j) (hx : f.history[i]? = some (.segment a rs ws))
    (hy : f.history[j]? = some (.delivered b t ticket))
    (cell : p.space = .global a.rankOf) (peer : b.rankOf ≠ a.rankOf)
    (read : p ∈ rs) (write : p ∈ t.dst) : DataRace l f.history ∨ f.history.any sys = true := by
  by_cases yes : f.history.any sys = true
  · exact Or.inr yes
  left
  exact ⟨i,j,_,_,p,.load,.store,.plain,.plain,lt,hx,hy,read,
    by simp [Occurrence.access, Event.accesses, write],
    Or.inr rfl, by simp [Mode.AtomicFor],
    fun edge => yes (exit_needs_system reach run hx hy cell peer edge)⟩

#axiomsClean exit_needs_system
#print_trust_assumptions exit_needs_system
#axiomsClean race_or_system
#print_trust_assumptions race_or_system


open VeriTile.Dist.Explore
open VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open Sender (two)
open HostBarrier (midProxy trailProxy copyAgent sendAgent)
open scoped VeriTile.Bench.MoeAllToAllSingle2D.CopyGrid
open private actors footprint slots slots_iff replay replay_sound times from tests.lean.dist.D1Narrow

set_option maxHeartbeats 1600000
set_option maxRecDepth 12000

private abbrev zero : Fin two.W := ⟨0, by decide⟩
private abbrev one : Fin two.W := ⟨1, by decide⟩
private noncomputable abbrev base := SingleCall.launch two putCellWrites

private noncomputable def original : Explorable base where
  agents := actors
  starts := by
    intro a h
    rcases roleOf_cases (W := two.W) a with ⟨s,d,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
    · exact List.mem_flatMap.mpr ⟨s, List.mem_finRange s, List.mem_append_right _
        (List.mem_map.mpr ⟨d,List.mem_finRange d,rfl⟩)⟩
    · exact List.mem_flatMap.mpr ⟨r, List.mem_finRange r, by simp⟩
    · exact List.mem_flatMap.mpr ⟨r, List.mem_finRange r, by simp⟩
    · exact List.mem_flatMap.mpr ⟨r, List.mem_finRange r, by simp⟩
    · rw [launch_start_none_of_role two putCellWrites hn] at h
      cases h
  footprint := footprint
  footprint_iff := by
    intro a pc σ p
    unfold base footprint
    rcases roleOf_cases (W := two.W) a with ⟨s,d,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
    · cases pc <;> simp [roleOf_send, launch_program_send, sendProgram, idleSeg]
    · cases pc <;> simp [roleOf_mid, launch_program_mid, proxyProgram, idleSeg]
    · cases pc <;> simp [roleOf_copy, launch_program_copy, copyProgram, idleSeg,
        Params.copyAllSeg, slots_iff, Params.copyAllReads, Params.copyAllWrites]
    · cases pc <;> simp [roleOf_trail, launch_program_trail, proxyProgram, idleSeg]
    · cases pc <;> simp [hn, launch_program_dummy_of_role two putCellWrites hn,
        dummyProgram, idleSeg]

/-- Distinct private local words for the two handoffs on rank one. -/
def returned : CurrentStreamOrder.Bookkeeping :=
  ⟨⟨.global 1, "D1.trail.returned", 0⟩, {q | q.region ≠ "D1.trail.returned"}, [trailProxy 1]⟩
def staged : CurrentStreamOrder.Bookkeeping :=
  ⟨⟨.global 1, "D1.second.staged", 0⟩, {q | q.region ≠ "D1.second.staged"}, [copyAgent 1]⟩

private def handoff (a : Agent) (e : Event) (next : PC) : Next PC :=
  .emitGroup ⟨a,e,.noValue⟩ [] (fun _ => next)

/-- Keep the signed first-call programs up to and including each last
segment. Continue rank 1 through the local stage and its put to rank 0.
A DRF violation already needs only this prefix. -/
noncomputable def reuse : Launch PC :=
  { base with program := fun a =>
    { segment := fun pc =>
        if a = copyAgent 1 ∧ pc = .done then two.stageSendSeg one "input2"
        else (base.program a).segment pc
      next := fun pc σ =>
        if a = trailProxy 1 ∧ pc = .proxy 6 then handoff a returned.release .done
        else if a = copyAgent 1 ∧ pc = .copyAll then handoff a returned.acquire .done
        else if a = copyAgent 1 ∧ pc = .done then handoff a staged.release (.proxy 0)
        else if a = sendAgent 1 0 ∧ pc = .done then handoff a staged.acquire (.proxy 0)
        else if a = sendAgent 1 0 ∧ pc = .proxy 0 then
          handoff a (.initiate (sendTransfer two one zero)) (.proxy 1)
        else (base.program a).next pc σ } }

private noncomputable def probe : Explorable reuse where
  agents := original.agents
  starts := original.starts
  footprint a pc σ :=
    if a = copyAgent 1 ∧ pc = .done then
      let offsets := List.range (two.totalSend one * two.H)
      offsets.map (regAddr one "input2") ++ offsets.map (sendAddr one)
    else original.footprint a pc σ
  footprint_iff := by
    intro a pc σ p
    simp only [reuse]
    split
    · simp [Params.stageSendSeg, Params.stageSendReads, Params.stageSendWrites, eq_comm]
    · exact original.footprint_iff a pc σ p

private def put (s d n : Nat) : Schedule :=
  times (sendAgent s d) 2 ++ [.delivery n, .agent (sendAgent s d)]

def first : Schedule :=
  put 0 0 1 ++ put 0 1 5 ++ put 1 0 9 ++ put 1 1 13 ++
  times (midProxy 0) 10 ++ times (midProxy 1) 10 ++
  times (midProxy 0) 5 ++ times (midProxy 1) 5 ++
  times (copyAgent 0) 3 ++ times (copyAgent 1) 3 ++
  times (trailProxy 0) 10 ++ times (trailProxy 1) 10 ++
  times (trailProxy 0) 3 ++ times (trailProxy 1) 3

def throughDelivery : Schedule :=
  first ++ [.agent (trailProxy 1)] ++ times (copyAgent 1) 3 ++
    times (sendAgent 1 0) 3 ++ [.delivery 84]

noncomputable def start : DistState :=
  D1Narrow.initial ((D1Narrow.tagged.putCell returned.word (.of .nat 0)).putCell staged.word (.of .nat 0))

private theorem base_ok : (replay original first (base.initial start)).isSome = true := by
  copy_kernel_rfl

private theorem probe_ok : (replay probe throughDelivery (reuse.initial start)).isSome = true := by
  copy_kernel_rfl

private noncomputable def before := (replay original first (base.initial start)).get base_ok
private noncomputable def result := (replay probe throughDelivery (reuse.initial start)).get probe_ok

private theorem first_run : Run base (base.initial start) first before ∧ Complete before := by
  obtain ⟨r,w⟩ := replay_sound original (original.within_initial _) (cs := first) (Option.some_get base_ok).symm
  exact ⟨r,(original.done_iff w).mp (by copy_kernel_rfl)⟩

private theorem extended_run : Run reuse (reuse.initial start) throughDelivery result :=
  (replay_sound probe (probe.within_initial _) (cs := throughDelivery) (Option.some_get probe_ok).symm).1

private def tail : History :=
  [.issued (trailProxy 1) ⟨trailProxy 1, returned.release, .noValue⟩,
   .issued (copyAgent 1) ⟨copyAgent 1, returned.acquire, .noValue⟩,
   .segment (copyAgent 1) (two.stageSendReads one "input2") (two.stageSendWrites one),
   .issued (copyAgent 1) ⟨copyAgent 1, staged.release, .noValue⟩,
   .issued (sendAgent 1 0) ⟨sendAgent 1 0, staged.acquire, .noValue⟩,
   .segment (sendAgent 1 0) ∅ ∅,
   .issued (sendAgent 1 0) ⟨sendAgent 1 0, .initiate (sendTransfer two one zero), .noValue⟩,
   .delivered (sendAgent 1 0) (sendTransfer two one zero) 84]

private theorem appended : result.history = before.history ++ tail := by
  copy_kernel_rfl

open VeriTile.Dist.HostBarrier (Call agentEvents barrierArrivals)
open HostBarrier (midCall midTeam midRound trailCall trailTeam trailRound d1Issued)

private theorem still_first (b : Call) (plan : List Event)
    (prior : b.RunsPlanFirst plan before.history)
    (length : plan.length ≤ (agentEvents b.proxy before.history).length) :
    b.RunsPlanFirst plan result.history := by
  rw [appended]
  constructor
  · intro i a e at_i who
    by_cases lt : i < before.history.length
    · rw [List.getElem?_append_left lt] at at_i
      exact prior.1 i a e at_i who
    · rw [List.getElem?_append_right (le_of_not_gt lt)] at at_i
      have hit := List.mem_of_getElem? at_i
      simp only [tail, List.mem_cons, List.not_mem_nil] at hit
      rcases hit with h|h|h|h|h|h|h|h|h <;> cases h <;> exact who
  · intro i x at_i program early
    by_cases lt : i < before.history.length
    · rw [List.getElem?_append_left lt] at at_i
      rw [List.take_append_of_le_length lt.le] at early ⊢
      exact prior.2 i x at_i program early
    · have hp : before.history <+: (before.history ++ tail).take i :=
        List.prefix_take_iff.mpr ⟨List.prefix_append _ _, le_of_not_gt lt⟩
      have le : (agentEvents b.proxy before.history).length ≤
          (agentEvents b.proxy ((before.history ++ tail).take i)).length :=
        (hp.filterMap _).length_le
      exact (Nat.not_lt_of_ge ((length.trans le).trans (Nat.le_succ _)) early).elim

private theorem cap : two.FitsCapacity := by
  intro s d
  fin_cases s <;> fin_cases d <;> decide

def admitted (l : Launch PC) (h : History) : Prop :=
  ∀ r : Fin two.W,
    (midCall r 0).RunAdmitted (midTeam two.W 0) (d1Issued two.W) midRound l h ∧
    (trailCall r 0).RunAdmitted (trailTeam two.W 0) (d1Issued two.W) trailRound l h

private theorem both : admitted reuse result.history := by
  intro r
  have mid := mid_run_admitted two cap (by decide) putCellWrites start first_run.1 r
  have trail := trail_run_admitted two cap (by decide) putCellWrites start first_run.1 r
  refine ⟨⟨mid.1, ?_, rfl, mid.2.2.2.1, ?_⟩, ⟨trail.1, ?_, rfl, trail.2.2.2.1, ?_⟩⟩
  · intro k hk
    refine still_first _ _ (mid.2.1 k hk) ?_
    have cases : k = midCall 0 0 ∨ k = midCall 1 0 := by simpa [midTeam, two, List.range_succ] using hk
    rcases cases with rfl|rfl <;> apply le_trans (Nat.le_succ _) <;> apply le_of_eq <;> copy_kernel_rfl
  · intro k hk
    have cases : k = midCall 0 0 ∨ k = midCall 1 0 := by simpa [midTeam, two, List.range_succ] using hk
    rcases cases with rfl|rfl <;> apply le_of_eq <;> copy_kernel_rfl
  · intro k hk
    refine still_first _ _ (trail.2.1 k hk) ?_
    have cases : k = trailCall 0 0 ∨ k = trailCall 1 0 := by simpa [trailTeam, two, List.range_succ] using hk
    rcases cases with rfl|rfl <;> apply le_of_eq <;> copy_kernel_rfl
  · intro k hk
    have cases : k = trailCall 0 0 ∨ k = trailCall 1 0 := by simpa [trailTeam, two, List.range_succ] using hk
    rcases cases with rfl|rfl <;> apply le_of_eq <;> copy_kernel_rfl

/-- Both first-call host barriers are RunAdmitted, the streams are
chronologically serial here, and a later peer put overwrites the very cell
the completed first copy read. At ownRank the signed HB relation still reports
a WAR race. This is an obstruction to deriving the order, not a hardware
claim about the repaired source. -/
theorem reuse_gap :
    ∃ b f, Run base (base.initial start) first b ∧ Complete b ∧
      Run reuse (reuse.initial start) throughDelivery f ∧
      b.history <+: f.history ∧ admitted reuse f.history ∧
      f.history[48]? = some (.segment (copyAgent 0) (two.copyAllReads zero) (two.copyAllWrites zero "output")) ∧
      f.history[85]? = some (.delivered (sendAgent 1 0) (sendTransfer two one zero) 84) ∧
      b.mem.cell (recvAddr zero 4) = .of .bf16 (some ((11 : Nat) : ℝ)) ∧
      f.mem.cell (recvAddr zero 4) = .of .bf16 (some 77) ∧
      f.history.any sys = false ∧ ¬ HB reuse f.history (recvAddr zero 4) 48 85 ∧
      DataRace reuse f.history := by
  have hx : result.history[48]? =
      some (.segment (copyAgent 0) (two.copyAllReads zero) (two.copyAllWrites zero "output")) := by
    copy_kernel_rfl
  have hy : result.history[85]? =
      some (.delivered (sendAgent 1 0) (sendTransfer two one zero) 84) := by copy_kernel_rfl
  have no : result.history.any sys = false := by copy_kernel_rfl
  have ne : (sendAgent 1 0).rankOf ≠ (copyAgent 0).rankOf := by decide
  have localCell : (recvAddr zero 4).space = .global (copyAgent 0).rankOf := rfl
  have read : recvAddr zero 4 ∈ two.copyAllReads zero := ⟨one,0,by decide,0,by decide,rfl⟩
  have write : recvAddr zero 4 ∈ (sendTransfer two one zero).dst := by decide
  have notSys : ¬ result.history.any sys = true := by rw [no]; decide
  exact ⟨before, result, first_run.1, first_run.2, extended_run, ⟨tail, appended.symm⟩,
    both, hx, hy, by copy_kernel_rfl, by copy_kernel_rfl, no,
    fun e => notSys (exit_needs_system rfl extended_run hx hy localCell ne e),
    (race_or_system rfl extended_run (by decide) hx hy localCell ne read write).resolve_right notSys⟩

#axiomsClean reuse_gap
#print_trust_assumptions reuse_gap

end VeriTile.Tests.D1ReuseCut

namespace VeriTile.Tests.D1ReuseCut
open VeriTile.Dist
open VeriTile.Dist.HostBarrier (Call Issued)
open VeriTile.Dist.Frontend.TritonDist.Shmem (TeamRound Barrier)

/-- None of the D1 ingredients supplies the system-scope acquisition
needed in exit_needs_system, for any team, launch sizes or thresholds. -/
theorem primitive_modes (a : Agent) (t : Transfer) (ticket : Nat)
    (rs ws : Set Addr) (k : Call) (team : List Call) (issued : Issued) (round : TeamRound)
    (localBook : CurrentStreamOrder.Bookkeeping) (joinBook : StreamJoinOrder.Bookkeeping)
    (u : StreamJoinOrder.Use) :
    let seen := fun e => sys (.issued a ⟨a,e,.noValue⟩)
    sys (.segment a rs ws) = false ∧
    seen (.initiate t) = false ∧
    sys (.delivered a t ticket) = false ∧
    seen localBook.release = false ∧ seen localBook.acquire = false ∧
    seen joinBook.release = false ∧ seen (joinBook.acquire u) = false ∧
    ∀ e ∈ k.plan team issued round, seen e = false := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_⟩
  intro e he
  rcases List.mem_append.mp he with wait | rendezvous
  · obtain ⟨peer,_,member⟩ := List.mem_flatMap.mp wait
    obtain ⟨b,_,evt⟩ := List.mem_filterMap.mp member
    split at evt
    · cases evt; rfl
    · contradiction
  · simp only [Barrier.events, List.mem_cons, List.not_mem_nil] at rendezvous
    rcases rendezvous with rfl | rfl | no
    · rfl
    · rfl
    · contradiction

#axiomsClean primitive_modes
#print_trust_assumptions primitive_modes

end VeriTile.Tests.D1ReuseCut
