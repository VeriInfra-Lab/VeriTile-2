import bench.dist.tutorials.T04.Proofs.Selected
import bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery
import tests.lean.dist.FetchAddObservation
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.IntervalCases

namespace VeriTile.Tests.Tutorial04CellInterval
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T04 HostLayout Delivered
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private deliverMemory from VeriTile.Dist.Exec
open private append from bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery

private def count (r c : Nat) := if r=0 ∧ c<2 then 1 else 0
private def L := slotted 2 1 2 count
private def q : Route 2 := (0,1)
private def back : Route 2 := (1,0)
private def sender (d : Bool) := owner (if d then q else back)
private def stage : Agent := .cta ⟨0,[0]⟩
private def src (r i : Nat) : Addr := ⟨.global r,"src",i⟩
private def dst (r i : Nat) : Addr := ⟨.global r,"dst",i⟩
private def sourceInput : Addr := ⟨.global 0,"input",0⟩
private def data (d : Bool) := if d then transfer payload L 2 0 0 q else transfer payload L.transpose 2 0 0 back
private def header := transfer headers (headerLayout 2 1) 1 0 0 q
private def bump (d : Bool) : Bump := ⟨.delivered (sender d),.add,1,.shmem .release⟩
private def msg (d : Bool) (t : Transfer) : Emission := ⟨sender d,.initiate t,.noValue⟩
private def code (d : Bool) := [data d] ++ (if d then [header] else [])
private def rankHeader (r pos : Nat) : Int :=
  if pos%2=0 then count r (pos/2) else before (count r) (pos/2)
private noncomputable def input : DistState :=
  {(DistState.single default) with numRanks:=2, cell := fun p =>
    match p.space,p.region with
    | .global r,"splits_src" => .of .int (rankHeader r p.offset)
    | .global _,"splits_dst" => .of .int 99
    | .global 0,"src" => if p.offset=2 then .of .bf16 (some 9) else if p.offset=3 then .of .bf16 (some 11) else .of .bf16 (some 7)
    | .global 1,"src" => if p.offset=0 then .of .bf16 (some 19) else .of .bf16 (some 23)
    | .global 0,"input" => .of .bf16 (some 41)
    | _,_ => .of .bf16 (some 7)}

private noncomputable def stageMem (s : DistState) := putCellWrites.put s (src 0 0) (s.cell sourceInput)

/-- A scheduling residual for the source-derived K6 transfers. The sibling CTA
copies a different PE0 element into its source slot while these puts drain. -/
private noncomputable def launch (d : Bool) : Launch Nat where
  program a := ⟨fun _ => if a=stage then
      ⟨a,fun s => some (stageMem s),fun _ => {sourceInput},fun _ => {src 0 0}⟩
    else ⟨a,some,fun _ => ∅,fun _ => ∅⟩, fun pc _ =>
      if a=sender d then match (code d)[pc]? with
        | some t => .emitGroup (msg d t) [] (fun _ => pc+1)
        | none => .finish
      else .finish⟩
  start a := if a=sender d ∨ a=stage then some 0 else none
  symm := fun _ => Bool.true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := putCellWrites

private def opening (s : Config Nat) (d : Bool) (t : Transfer) (pc : Nat) : Config Nat :=
  {s with history:=s.history++[.segment (sender d) ∅ ∅],
          pc:=Function.update s.pc (sender d) (some (.waiting (msg d t) [] (fun _=>pc+1)))}

private def posted (s : Config Nat) (d : Bool) (t : Transfer) (pc : Nat) : Config Nat :=
  let m := opening s d t pc
  {m with history:=m.history++[.issued (sender d) (msg d t)],
          pending:=⟨sender d,t,m.history.length,none⟩::s.pending,
          pc:=Function.update m.pc (sender d) (some (.ready (pc+1)))}

private theorem post {d s t pc} (ready : s.pc (sender d)=some (.ready pc))
    (inst : (code d)[pc]?=some t) (nbi : t.nbi=Bool.true) (sizes : t.src.length=t.dst.length) :
    Run (launch d) s [.agent (sender d),.agent (sender d)] (posted s d t pc) := by
  have apart : sender d ≠ stage := by cases d <;> decide
  refine .cons (t:=opening s d t pc) ?_ (.cons ?_ (.nil _))
  · have st := step.segment (l:=launch d) (s:=s) (a:=sender d) (pc:=pc) (mem:=s.mem) ready rfl
      (by simp [launch,apart]) (by simp [launch,apart]) (by simp [launch,apart])
    simpa [launch,apart,inst,opening,Next.cursor] using st
  · apply step.fire (h:=msg d t) (t:=[]) (k:=fun _=>pc+1) (values:=[none])
    · simp [opening]
    · simp [msg]; cases d <;> rfl
    · apply FireGroup.cons _ _ _ _ (.nil _)
      · simp [msg,Event.AccessibleBy,Event.accesses,nbi]
      · simp [msg,Event.accesses,nbi]
      · simp [msg,PendingFence]
      · simpa [nbi,msg,opening] using Fire.initiate (l:=launch d)
          (s:=(opening s d t pc).toMachine) (sender d) t sizes

private noncomputable def first (d : Bool) := posted ((launch d).initial input) d (data d) 0
private noncomputable def both := posted (first Bool.true) Bool.true header 1

private theorem issued_data (d : Bool) :
    Run (launch d) ((launch d).initial input) [.agent (sender d),.agent (sender d)] (first d) := by
  apply post
  · simp [Launch.initial,launch]
  all_goals cases d <;> rfl

private theorem issued_header : Run (launch Bool.true) (first Bool.true)
    [.agent (sender Bool.true),.agent (sender Bool.true)] both :=
  post (by simp [first,posted]) rfl rfl rfl



private noncomputable def delivered (s : Config Nat) (d : Bool) (t : Transfer) (id old : Nat)
    (rest : List Outstanding) : Config Nat :=
  let owner := sender d
  let entry : Outstanding := ⟨owner,t,id,none⟩
  {s with mem:=deliverMemory putCellWrites s.toMachine entry (bump d) old,
          pending:=rest,history:=s.history++[.delivered owner t id]}

private noncomputable def payloadDone := delivered both Bool.true (data Bool.true) 1 0
  [⟨sender Bool.true,header,3,none⟩]
private noncomputable def headerDone (s : Config Nat) := delivered s Bool.true header 3 1 []
private noncomputable def restored := delivered (first Bool.false) Bool.false (data Bool.false) 1 0 []

private theorem select {s d t id old pre post}
    (entry : s.pending=pre++⟨sender d,t,id,none⟩::post) (bind : t.completion=some (bump d))
    (nbi : t.nbi=Bool.true) (counter : s.count? (launch d).initialCount (.delivered (sender d))=some old)
    (accessible : ∀ x ∈ (Event.complete t).accesses, AccessibleAt (launch d).symm (sender d) x.2.1)
    (separate : ∀ x ∈ (Event.complete t).accesses, ∀ o ∈ pre++post, x.2.1 ∉ o.transfer.dst) :
    step (launch d) s (.delivery id) (delivered s d t id old (pre++post)) := by
  apply step.deliver (pre:=pre) (post:=post) (o:=⟨sender d,t,id,none⟩) (b:=bump d) (old:=old) entry bind
  · exact fun _ => counter
  · simp [FencedBefore,nbi]
  · simp [bump]
  · intro k p m h; exact accessible (k,p,m) h
  · intro k p m h; exact separate (k,p,m) h

private theorem data_step : step (launch Bool.true) both (.delivery 1) payloadDone := by
  apply select (pre:=[⟨sender Bool.true,header,3,none⟩]) (post:=[]) rfl rfl rfl rfl
  · decide
  · decide

private theorem return_step : step (launch Bool.false) (first Bool.false) (.delivery 1) restored := by
  apply select (pre:=[]) (post:=[]) rfl rfl rfl rfl
  · decide
  · simp

private noncomputable def staging (s : Config Nat) : Config Nat :=
  {s with
    mem := stageMem s.mem
    history := s.history ++ [.segment stage {sourceInput} {src 0 0}]
    pc := Function.update s.pc stage none}

private theorem clean_stage (p : Addr)
    (clean : ∀ z ∈ payloadDone.trace, ∀ t, z.2 = .initiate t → p ∉ t.dst) :
    ¬ InFlight payloadDone.trace p := by
  rintro ⟨t,alive,mem⟩
  have no : payloadDone.trace.countP (fun z => z.2 = .initiate t) = 0 :=
    List.countP_eq_zero.mpr fun z hz h => clean z hz t (by simpa using h) mem
  simp [Transfer.pending,no] at alive

private theorem stage_step : step (launch Bool.true) payloadDone (.agent stage) (staging payloadDone) := by
  let a := stage
  have ready : payloadDone.pc a=some (.ready 0) := by rfl
  have st := step.segment (l:=launch Bool.true) (s:=payloadDone) (a:=a) (pc:=0)
    (mem:=stageMem payloadDone.mem) ready rfl (by simp [launch,a]) (by
      intro p hp
      simp [launch,a] at hp
      rcases hp with rfl|rfl
      all_goals
        refine ⟨by decide,clean_stage _ ?_⟩
        intro z hz t eqn
        change z ∈ [(_, .initiate (data Bool.true)),(_, .initiate header),(_, .complete (data Bool.true))] at hz
        simp only [List.mem_cons,List.not_mem_nil,or_false] at hz
        rcases hz with rfl|rfl|rfl
        all_goals first | cases eqn; decide | cases eqn) (by simp [launch,a])
  simpa [launch,a,staging,Next.cursor,show stage ≠ sender Bool.true by decide] using st

private theorem header_step {s : Config Nat}
    (waiting : s.pending=[⟨sender Bool.true,header,3,none⟩])
    (counter : s.count? (launch Bool.true).initialCount (.delivered (sender Bool.true))=some 1) :
    step (launch Bool.true) s (.delivery 3) (headerDone s) := by
  apply select (pre:=[]) (post:=[]) waiting rfl rfl counter
  · decide
  · simp



private def routes : List (Route 2 ⊕ Route 2) := [.inl q,.inr q]
private def watched := Observes L 2 0 0 1 0 routes
private theorem outside : ¬ watched (src 0 0) := by
  rintro ⟨event,mem,h⟩
  change event ∈ [.inl q,.inr q] at mem
  simp only [List.mem_cons,List.not_mem_nil,or_false] at mem
  rcases mem with rfl|rfl <;> revert h <;> decide

private theorem staged_header : HeaderInput 2 1 count input := by
  rintro ⟨s,d⟩ j hj
  fin_cases s <;> fin_cases d <;> interval_cases j <;> rfl
private theorem capacity_ok (s d : Fin 2) : rows 1 count s d ≤ 2 := by
  fin_cases s <;> fin_cases d <;> decide

private theorem dataTicket : Ticket payload L 2 0 0 both.pending 1 q := by
  intro o mem id
  change o ∈ [⟨sender Bool.true,header,3,none⟩,⟨sender Bool.true,data Bool.true,1,none⟩] at mem
  simp only [List.mem_cons,List.not_mem_nil,or_false] at mem
  rcases mem with rfl|rfl
  · contradiction
  · exact ⟨rfl,rfl,rfl⟩

private theorem headerTicket : Ticket headers (headerLayout 2 1) 1 0 0 payloadDone.pending 3 q := by
  rintro o mem _
  change o∈[_] at mem
  obtain rfl := List.mem_singleton.mp mem
  exact ⟨rfl,rfl,rfl⟩

private theorem returnTicket : Ticket payload L.transpose 2 0 0 (first Bool.false).pending 1 back := by
  rintro o mem _
  change o∈[_] at mem
  obtain rfl := List.mem_singleton.mp mem
  exact ⟨rfl,rfl,rfl⟩

private noncomputable def finalStaged := headerDone (staging payloadDone)
private noncomputable def finalCompact := headerDone payloadDone

private theorem selective :
    CellInterval (launch Bool.true) L 2 0 0 1 0 watched both routes finalStaged := by
  refine .data data_step dataTicket (.frame stage_step ?_ (.header (header_step rfl rfl) headerTicket (.nil _)))
  intro p hp
  exact putCellWrites.read_other _ _ _ _ (fun eq => outside (eq ▸ hp))

private theorem dispatched :
    DeliveryInterval (launch Bool.true) L 2 0 0 1 0 both routes finalCompact :=
  .data data_step dataTicket (.header (header_step rfl rfl) headerTicket (.nil _))

private theorem combined :
    DeliveryInterval (launch Bool.false) L.transpose 2 0 0 1 0 (first Bool.false) [.inl back] restored :=
  .data return_step returnTicket (.nil _)

private theorem headerReady : HeaderPrefix (routes.filterMap Sum.getRight?) q := by
  intro s le
  fin_cases s <;> first | decide | norm_num [q] at le

/-- Both data and header were posted by the launch. After the data is delivered,
a sibling CTA stores 41 to its own disjoint source slot before the header is
delivered. The full-port frame would reject the step (7 changes to 41). -/
theorem interleaved_staging :
    Run (launch Bool.true) ((launch Bool.true).initial input)
      [.agent (sender Bool.true),.agent (sender Bool.true),.agent (sender Bool.true),.agent (sender Bool.true)] both ∧
    CellInterval (launch Bool.true) L 2 0 0 1 0 watched both routes finalStaged ∧
    payloadDone.mem.cell (src 0 0) = .of .bf16 (some 7) ∧
    (staging payloadDone).mem.cell (src 0 0) = .of .bf16 (some 41) ∧
    ¬ SamePorts payload (staging payloadDone).mem payloadDone.mem ∧
    finalStaged.mem.cell (dst 1 0) = .of .bf16 (some 9) ∧
    headerRead finalStaged.mem 1 (headerWord 2 1 0 0 1) = 1 := by
  have prefix_ := append (issued_data Bool.true) issued_header
  have old : payloadDone.mem.cell (src 0 0) = .of .bf16 (some 7) := by rfl
  have new_ : (staging payloadDone).mem.cell (src 0 0) = .of .bf16 (some 41) := by rfl
  refine ⟨prefix_,selective,old,new_,?_,?_,?_⟩
  · intro ports
    have eq := ports (src 0 0) (Or.inl rfl)
    rw [old,new_] at eq
    have := congrArg (fun c : MemCell => (c.readAs .bf16).join.getD 0) eq
    change (41 : ℝ) = 7 at this
    norm_num at this
  · exact payload_cell selective (capacity _ _ _ _ capacity_ok) (by decide) q List.mem_cons_self 0 (by decide)
  · exact congrArg (fun c : MemCell => ((c.readAs .int).getD 0).toNat)
      (header_cell selective q (List.mem_cons_of_mem _ List.mem_cons_self) 1 (le_refl _))

/-- Two ranks, variable rows, one expert per rank, two words per row. The
dispatch returns the PE0 source 9 at PE1. The combine uses the received
trailer (offset one) and returns the independently staged PE1 word 19 to PE0.
The destination was 7 on both launches. -/
theorem scheduled_round_trip :
    (both.mem.cell (dst 1 0)).readAs .bf16 = some (some 7) ∧
    hostPacked (n:=2) 1 2 0 (headerRead finalCompact.mem) (tensor finalCompact.mem "dst") 1 (0,(0 : Fin 2)) = 9 ∧
    Run (launch Bool.false) ((launch Bool.false).initial input)
      [.agent (sender Bool.false),.agent (sender Bool.false)] (first Bool.false) ∧
    ((first Bool.false).mem.cell (dst 0 2)).readAs .bf16 = some (some 7) ∧
    tensor (n:=2) restored.mem "dst" 0 (1,(0 : Fin 2)) = 19 := by
  have forward := scheduled_dispatch (P:=Nat) (n:=2) (e:=1) (M:=2) (H:=2) (bank:=0)
    (by decide) count capacity_ok dispatched staged_header q (by decide) headerReady 0 (by decide) 0
  have backward := scheduled_combine (n:=2) (e:=1) (M:=2) (H:=2) (bank:=0)
    (by decide) (by decide) count capacity_ok dispatched combined staged_header back (by decide) headerReady
  exact ⟨rfl,forward,issued_data Bool.false,rfl,backward.2 0 (by decide) 0⟩

/-- The compact physical readback and the return offset use the same final
header after the intervening source write, which changes a different route. -/
theorem selective_host_readback :
    hostPacked (n:=2) 1 2 0 (headerRead finalStaged.mem) (tensor finalStaged.mem "dst") 1 (0,(0 : Fin 2)) = 9 ∧
    tensor (n:=2) restored.mem "dst" 0 (1,(0 : Fin 2)) = 19 := by
  have forward := scheduled_dispatch_on (n:=2) (e:=1) (M:=2) (H:=2) (bank:=0)
    (by decide) count capacity_ok selective staged_header q List.mem_cons_self headerReady 0 (by decide) 0
  have returns : CellInterval (launch Bool.false) L.transpose 2 0 0 1 0
      (Observes L.transpose 2 0 0 1 0 [.inl back]) (first Bool.false) [.inl back] restored :=
    .data return_step returnTicket (.nil _)
  have backward := scheduled_combine_on (n:=2) (e:=1) (M:=2) (H:=2) (bank:=0)
    (by decide) (by decide) count capacity_ok selective returns staged_header back List.mem_cons_self headerReady
  exact ⟨forward,backward.2 0 (by decide) 0⟩

/-- On this concrete image the selected compact coordinate is PE1 dst[0]. -/
theorem selective_physical_address :
    hostPacked (n:=2) 1 2 0 (headerRead finalStaged.mem) (tensor finalStaged.mem "dst") 1 (0,(0 : Fin 2)) =
      ((finalStaged.mem.cell (dst 1 0)).readAs .bf16).join.getD 0 := by rfl

#axiomsClean selective_physical_address
#axiomsClean selective_host_readback

/-- The exact operations submitted by both residual launches agree with the
three puts obtained from the actual repaired quotations. The combining route
reads its prefix and trailer from this dispatch's final header memory. -/
theorem quoted_issues :
    let forward := before (count 0)
    let received := headerRead finalCompact.mem
    let returns := before (flatCounts 2 1 0 received 1)
    let offsets := fun p => received 1 (headerWord 2 1 0 p 1)
    RoutedLaunch.issuedPut Bool.false Bool.false 2 1 2 2 1 2 0 q.1 q.2 forward (fun _ => 0) =
      some (data Bool.true) ∧
    RoutedLaunch.issuedPut Bool.false Bool.true 2 1 2 2 1 2 0 q.1 q.2 forward (fun _ => 0) =
      some header ∧
    RoutedLaunch.issuedPut Bool.true Bool.false 2 1 2 2 1 2 0 back.1 back.2 returns offsets =
      some (data Bool.false) := by
  dsimp only
  constructor
  · rw [RoutedLaunch.source_data _ _ _ _ _ _ _ _ _ _ _ _ (by decide)]
    rfl
  constructor
  · rw [RoutedLaunch.source_header]
    rfl
  · rw [RoutedLaunch.source_data _ _ _ _ _ _ _ _ _ _ _ _ (by decide)]
    rfl

#axiomsClean quoted_issues
#axiomsClean interleaved_staging
#axiomsClean scheduled_round_trip
#print_trust_assumptions interleaved_staging
#print_trust_assumptions scheduled_round_trip
end VeriTile.Tests.Tutorial04CellInterval
