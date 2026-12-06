import VeriTile.Dist.HostBarrier
import VeriTile.Dist.Exec
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! The two-rank, single-node non-mesh host route. The action list projects
submissions on the RS stream; the reduction-stream join at RS:803 points
away from this stream. Host CUDA waits, copies and SETs issue no SHMEM put.
The executable Python client checks these facts against the pinned calls. -/

namespace VeriTile.Bench.T08.RingReuse
open VeriTile.Dist VeriTile.Dist.HostBarrier
open VeriTile.Dist.CurrentStreamOrder (Action StreamId)
open VeriTile.Dist.StreamJoinOrder (HostStep)

def proxy (r : Nat) : Agent := .cta ⟨r, [1]⟩

private def action (r : Nat) (site : String) (epoch : Nat) : Action :=
  ⟨.cta ⟨r, [0]⟩, site, epoch⟩

private def call (r : Nat) (second : Bool) (resetStream : Nat := 0) : Call :=
  let stream : StreamId := ⟨r, 0⟩
  let submit := fun (s : Nat) (site : String) (epoch : Nat) =>
    (⟨[(⟨r, s⟩, action r site epoch)], none⟩ : HostStep)
  let before := if second then
    [submit 0 "RS:828" 1, submit 0 "RS:268" 1, submit 0 "RS:277" 1,
     submit 0 "RS:280" 1, submit 0 "RS:268.stage1" 1, submit 0 "RS:270" 1,
     submit 0 "RS:273" 1, submit resetStream "RS:106" 1] else []
  ⟨r, stream, "RS:828", before ++ [submit 0 "RS:828" (if second then 2 else 1)],
    before.length, proxy r⟩

private def team (second : Bool) := [call 0 second, call 1 second]

def arrival : Event := .bump ⟨.rendezvous 1, .add, 1, .shmem .release⟩
def depart (n : Nat) : Event := .wait (.rendezvous 1) .ge n (.shmem .acquire)

def plan (r : Nat) (second : Bool) : List Event :=
  (call r second).plan (team second) (fun _ => []) ⟨0, if second then 2 else 1⟩

/-- Single-node, two-PE instance. Each PE's next entry covers its own earlier
reset and host SET/copy submissions. The translation supplies an empty
`Issued` map for these pinned host actions, so the plan emits no device
delivery waits independently of the action list. Moving the reset
to an unjoined stream drops it from the same public coverage calculation. -/
theorem reuse_plan (r : Nat) :
    action r "RS:106" 1 ∈ (call r Bool.true).covered ∧
    action r "RS:280" 1 ∈ (call r Bool.true).covered ∧
    action r "RS:277" 1 ∈ (call r Bool.true).covered ∧
    action r "RS:106" 1 ∉ (call r Bool.true 1).covered ∧
    (team Bool.true).flatMap (·.waits (fun _ => [])) = [] ∧
    plan r Bool.false = [arrival, depart 2] ∧ plan r Bool.true = [arrival, depart 4] := by
  simp_all +decide [call, action, Call.covered, coveredAt, StreamJoinOrder.submissions, plan, team,
    Call.plan, Call.waits, Call.issuers, Frontend.TritonDist.Shmem.Barrier.events,
    Frontend.TritonDist.Shmem.Barrier.counter, arrival, depart]

/-- The launch runs exactly the two barrier plans per proxy. Its word memory
is arbitrary; peer copies, CUDA word operations, and K21 are outside it. -/
def launch (w : CellWrites) : Launch Nat where
  program a := ⟨fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩,
    fun pc _ => match (plan a.rankOf Bool.false ++ plan a.rankOf Bool.true)[pc]? with
      | some e => .emitGroup ⟨a, e, .noValue⟩ [] (fun _ => pc+1)
      | none => .finish⟩
  start a := if a = proxy 0 ∨ a = proxy 1 then some 0 else none
  symm := fun _ => Bool.false
  reach := .ownRank
  gridRank := fun _ => 2
  abstractInitial := fun _ => 0
  roster := fun c => if c = .rendezvous 1 then some [proxy 0, proxy 1] else none
  cells := w

private def record (s : Config Nat) (r pc : Nat) (e : Event) : Config Nat :=
  let a := proxy r
  { s with history := s.history ++ [.segment a ∅ ∅, .issued a ⟨a,e,.noValue⟩],
           pc := Function.update s.pc a (some (.ready (pc+1))) }

private def parked (s : Config Nat) (r pc : Nat) (e : Event) : Config Nat :=
  let a := proxy r
  { s with history := s.history ++ [.segment a ∅ ∅],
           pc := Function.update s.pc a (some (.waiting ⟨a,e,.noValue⟩ [] (fun _ => pc+1))) }

private theorem advance (w : CellWrites) (s : Config Nat) (r pc : Nat) (e : Event)
    (ready : s.pc (proxy r) = some (.ready pc))
    (code : ([arrival, depart 2, arrival, depart 4] : List Event)[pc]? = some e)
    (shape : e = arrival ∨ ∃ n, e = depart n)
    (fire : Fire (launch w) (parked s r pc e).toMachine ⟨proxy r,e,.noValue⟩ s.mem s.pending none)
    (empty_ : s.pending = []) :
    step (launch w) s (.agent (proxy r)) (parked s r pc e) ∧
    step (launch w) (parked s r pc e) (.agent (proxy r)) (record s r pc e) := by
  have hp := (reuse_plan (proxy r).rankOf).2.2.2.2.2
  constructor
  · convert step.segment (l := launch w) ready rfl rfl (by simp [launch]) rfl using 1
    simp [parked, launch, hp.1, hp.2, code, Next.cursor]
  · have eaccess : e.accesses = [] := by rcases shape with rfl | ⟨n,rfl⟩ <;> rfl
    convert step.fire (l := launch w) (s := parked s r pc e) (a := proxy r)
      (h := ⟨proxy r,e,.noValue⟩) (t := []) (k := fun _ => pc+1)
      (by simp [parked]) (by simp [proxy, Agent.within, Agent.cta?])
      (.cons (by simp [Event.AccessibleBy,eaccess]) (by simp [eaccess])
        (by simp [PendingFence, parked, empty_]) fire (.nil _)) using 1
    simp [parked, record, Function.update_idem, List.append_assoc]


private def moves : List (Nat × Nat × Event) :=
  [(0,0,arrival), (1,0,arrival), (0,1,depart 2), (1,1,depart 2),
   (1,2,arrival), (0,2,arrival), (1,3,depart 4), (0,3,depart 4)]

def schedule : Schedule := moves.flatMap fun (r, _, _) => [.agent (proxy r), .agent (proxy r)]

def expected : Trace := moves.map fun (r, _, e) => (proxy r, e)

/-- Single-node, two-PE instance. The public S4 scheduler issues all four arrivals and all four waits on
the same object. PE1's second arrival puts its count at three. Its next GE4
cannot fire until PE0 arrives. This is an execution of the rank proxies,
without any assumed ordering of a CUDA copy's destination. -/
theorem rounds (w : CellWrites) (σ : DistState) :
    ∃ mid final, Run (launch w) ((launch w).initial σ) (schedule.take 10) mid ∧
      mid.count? (launch w).initialCount (.rendezvous 1) = some 3 ∧
      (¬ ∃ m q v, Fire (launch w) mid.toMachine ⟨proxy 1, depart 4, .noValue⟩ m q v) ∧
      Run (launch w) mid (schedule.drop 10) final ∧ final.trace = expected ∧ final.mem = σ := by
  let s0 := (launch w).initial σ
  let s1 := record s0 0 0 (arrival)
  let s2 := record s1 1 0 (arrival)
  let s3 := record s2 0 1 (depart 2)
  let s4 := record s3 1 1 (depart 2)
  let s5 := record s4 1 2 (arrival)
  let s6 := record s5 0 2 (arrival)
  let s7 := record s6 1 3 (depart 4)
  let s8 := record s7 0 3 (depart 4)
  have arrive (s : Config Nat) (r pc n : Nat)
      (val : (parked s r pc arrival).count? (launch w).initialCount (.rendezvous 1) = some n) :
      Fire (launch w) (parked s r pc arrival).toMachine ⟨proxy r, arrival, .noValue⟩ s.mem s.pending none :=
    .bump _ _ n (fun _ => val)
  have leave_ (s : Config Nat) (r pc n : Nat)
      (val : (parked s r pc (depart n)).count? (launch w).initialCount (.rendezvous 1) = some n) :
      Fire (launch w) (parked s r pc (depart n)).toMachine ⟨proxy r, depart n, .noValue⟩ s.mem s.pending none :=
    .wait _ _ _ _ _ n val (Nat.le_refl _)
  have h0 := advance w s0 0 0 (arrival) rfl rfl (Or.inl rfl) (arrive _ _ _ 0 rfl) rfl
  have h1 := advance w s1 1 0 (arrival) rfl rfl (Or.inl rfl) (arrive _ _ _ 1 rfl) rfl
  have h2 := advance w s2 0 1 (depart 2) rfl rfl (Or.inr ⟨2,rfl⟩) (leave_ _ _ _ 2 rfl) rfl
  have h3 := advance w s3 1 1 (depart 2) rfl rfl (Or.inr ⟨2,rfl⟩) (leave_ _ _ _ 2 rfl) rfl
  have h4 := advance w s4 1 2 (arrival) rfl rfl (Or.inl rfl) (arrive _ _ _ 2 rfl) rfl
  have h5 := advance w s5 0 2 (arrival) rfl rfl (Or.inl rfl) (arrive _ _ _ 3 rfl) rfl
  have h6 := advance w s6 1 3 (depart 4) rfl rfl (Or.inr ⟨4,rfl⟩) (leave_ _ _ _ 4 rfl) rfl
  have h7 := advance w s7 0 3 (depart 4) rfl rfl (Or.inr ⟨4,rfl⟩) (leave_ _ _ _ 4 rfl) rfl
  have observed : s5.count? (launch w).initialCount (.rendezvous 1) = some 3 := rfl
  refine ⟨s5, s8, ?_, observed, ?_, ?_, rfl, rfl⟩
  · exact (.cons h0.1 (.cons h0.2
      (.cons h1.1 (.cons h1.2
      (.cons h2.1 (.cons h2.2
      (.cons h3.1 (.cons h3.2
      (.cons h4.1 (.cons h4.2
      (.nil _)))))))))))
  · rintro ⟨_, _, _, h⟩
    cases h with
    | wait _ _ _ _ _ old read enabled =>
      rw [observed] at read
      cases read
      exact (by decide : ¬ (4 ≤ 3)) enabled
  · exact (.cons h5.1 (.cons h5.2
      (.cons h6.1 (.cons h6.2
      (.cons h7.1 (.cons h7.2
      (.nil _)))))))

#axiomsClean reuse_plan
#axiomsClean rounds
#print_trust_assumptions rounds
end VeriTile.Bench.T08.RingReuse
