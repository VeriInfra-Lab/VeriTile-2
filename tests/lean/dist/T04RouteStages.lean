import bench.dist.tutorials.T04.Proofs.Selected
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.T04RouteStages
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T04 Delivered HostLayout
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private deliverMemory from VeriTile.Dist.Exec
noncomputable section

-- Two distinct send CTAs on PE0 dispatch one BF16 word to PE1 and PE0.
private def route (peer : Fin 2) : Route 2 := (0,peer)
private def L := slotted 2 1 1 (fun _ _ => 1)
private def slot (d : Fin 2) := source payload L 1 0 (route d) 0
private def remote (d : Fin 2) := dest payload L 1 0 (route d) 0
private def raw (d : Fin 2) : Addr := ⟨.global 0,"input",d.val⟩
private def cta (d : Fin 2) := owner (route d)
private def t (d : Fin 2) := transfer payload L 1 0 0 (route d)
private def msg (d : Fin 2) : Emission := ⟨cta d,.initiate (t d),.noValue⟩
private def bump (d : Fin 2) : Bump := ⟨.delivered (cta d),.add,1,.shmem .release⟩
private def initial : DistState :=
  {(DistState.single default) with
    numRanks:=2
    cell := fun p => .of .bf16 (some (if p=raw 1 then 9 else if p=raw 0 then 41 else 7))}
private def copyInput (s : DistState) (d : Fin 2) := putCellWrites.put s (slot d) (s.cell (raw d))
private def program (a : Agent) (d : Fin 2) : AgentProgram Nat :=
  ⟨fun pc => if pc=0 then
      ⟨a,fun s => some (copyInput s d),fun _ => {raw d},fun _ => {slot d}⟩
    else ⟨a,some,fun _ => ∅,fun _ => ∅⟩,
   fun pc _ => if pc=0 then .emitGroup (msg d) [] (fun _ => 1) else .finish⟩
private def which (a : Agent) : Fin 2 := if a=cta 1 then 1 else 0
private def launch : Launch Nat where
  program a := program a (which a)
  start a := if a=cta 1 ∨ a=cta 0 then some 0 else none
  symm := fun _ => Bool.true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := putCellWrites
private theorem which_cta (d : Fin 2) : which (cta d) = d := by fin_cases d <;> rfl
private def staged (s : Config Nat) (d : Fin 2) : Config Nat :=
  {s with
    mem:=copyInput s.mem d
    history:=s.history++[.segment (cta d) {raw d} {slot d}]
    pc:=Function.update s.pc (cta d) (some (.waiting (msg d) [] (fun _=>1)))}
private def issued (s : Config Nat) (d : Fin 2) : Config Nat :=
  {s with
    history:=s.history++[.issued (cta d) (msg d)]
    pending:=⟨cta d,t d,s.history.length,none⟩::s.pending
    pc:=Function.update s.pc (cta d) (some (.ready 1))}
private def finished (s : Config Nat) (d : Fin 2) (id : Nat) : Config Nat :=
  let o : Outstanding := ⟨cta d,t d,id,none⟩
  {s with
    mem:=deliverMemory putCellWrites s.toMachine o (bump d) 0
    pending:=[]
    history:=s.history++[.delivered (cta d) (t d) id]}
private theorem stageStep {s d} (pc : s.pc (cta d)=some (.ready 0))
    (clean : ∀ p, p=raw d ∨ p=slot d → ¬ InFlight s.trace p) :
    step launch s (.agent (cta d)) (staged s d) := by
  have st := step.segment (l:=launch) (s:=s) (a:=cta d) (pc:=0) (mem:=copyInput s.mem d) pc rfl
    (by simp [launch,program,which_cta]) (by
      intro p hp
      simp [launch,program,which_cta] at hp
      refine ⟨?_,clean p hp.symm⟩
      rcases hp with rfl|rfl <;> fin_cases d <;> decide)
    (by simp [launch,program,which_cta])
  simpa [launch,program,which_cta,staged,Next.cursor] using st
private theorem issueStep (s : Config Nat) (d : Fin 2) :
    step launch (staged s d) (.agent (cta d)) (issued (staged s d) d) := by
  apply step.fire (h:=msg d) (t:=[]) (k:=fun _=>1) (values:=[none])
  · simp [staged]
  · simp [msg]; fin_cases d <;> rfl
  · apply FireGroup.cons _ _ _ _ (.nil _)
    · simp [msg,t,transfer,Event.AccessibleBy,Event.accesses]
    · simp [msg,t,transfer,Event.accesses]
    · simp [msg,PendingFence]
    · exact Fire.initiate (l:=launch) (s:=(staged s d).toMachine) (cta d) (t d)
        (by fin_cases d <;> rfl)
private theorem delivery {s d id}
    (pending : s.pending=[⟨cta d,t d,id,none⟩])
    (zero : s.count? launch.initialCount (.delivered (cta d))=some 0) :
    step launch s (.delivery id) (finished s d id) := by
  apply step.deliver (pre:=[]) (post:=[]) (o:=⟨cta d,t d,id,none⟩) (b:=bump d) (old:=0) pending rfl
  · exact fun _ => zero
  · simp [FencedBefore,t,transfer]
  · simp [bump]
  · intro kind addr mode member
    have ok : ∀ x ∈ (Event.complete (t d)).accesses, AccessibleAt launch.symm (cta d) x.2.1 := by fin_cases d <;> decide
    exact ok (kind,addr,mode) member
  · simp

private def start := launch.initial initial
private def postedA := issued (staged start 1) 1
private def doneA := finished postedA 1 1
private def postedB := issued (staged doneA 0) 0
private def doneB := finished postedB 0 4

private theorem clean_at {s : Config Nat} {p : Addr}
    (safe : ∀ z ∈ s.trace, ∀ tr, z.2 = .initiate tr → p ∉ tr.dst) : ¬ InFlight s.trace p := by
  rintro ⟨tr,alive,hp⟩
  have never : s.trace.countP (fun z => z.2 = .initiate tr) = 0 :=
    List.countP_eq_zero.mpr fun z mem eq => safe z mem tr (by simpa using eq) hp
  simp [Transfer.pending,never] at alive

private theorem stageA : step launch start (.agent (cta 1)) (staged start 1) := by
  apply stageStep rfl
  intro p _; apply clean_at; simp [start,Launch.initial,Machine.trace]
private theorem stageB : step launch doneA (.agent (cta 0)) (staged doneA 0) := by
  apply stageStep (by rfl)
  intro p where_; apply clean_at
  intro z zin tr eq
  change z ∈ [(_,.initiate (t 1)),(_,.complete (t 1))] at zin
  simp only [List.mem_cons,List.not_mem_nil,or_false] at zin
  rcases zin with rfl|rfl
  · cases eq; rcases where_ with rfl|rfl <;> decide
  · contradiction
private theorem deliversA : step launch postedA (.delivery 1) doneA := delivery rfl rfl
private theorem deliversB : step launch postedB (.delivery 4) doneB := delivery rfl rfl

/-- The repaired dispatch quotation issues exactly the two one-word transfers
used below. Each rank has one expert, each destination receives one row. -/
theorem quoted_routes (d : Fin 2) :
    VeriTile.Bench.T04.RoutedLaunch.issuedPut Bool.false Bool.false 2 1 1 1 1 1 0
      0 d (fun i => i) (fun _ => 0) = some (t d) := by
  rw [VeriTile.Bench.T04.RoutedLaunch.source_data _ _ _ _ _ _ _ _ _ _ _ _ (by omega)]
  fin_cases d <;> rfl

#axiomsClean quoted_routes

private def obs (d : Fin 2) := Observes L 1 0 0 1 0 [.inl (route d)]
private theorem routeA : CellInterval launch L 1 0 0 1 0 (obs 1) postedA [.inl (route 1)] doneA := by
  refine .data deliversA ?_ (.nil _)
  rintro o mem _
  obtain rfl := List.mem_singleton.mp mem
  exact ⟨rfl,rfl,rfl⟩
private theorem routeB : CellInterval launch L 1 0 0 1 0 (obs 0) postedB [.inl (route 0)] doneB := by
  refine .data deliversB ?_ (.nil _)
  rintro o mem _
  obtain rfl := List.mem_singleton.mp mem
  exact ⟨rfl,rfl,rfl⟩

private theorem afterA :
    CellInterval launch L 1 0 0 1 0 (fun p => p=remote 1) doneA [] doneB := by
  refine .frame stageB ?_ (.frame (issueStep doneA 0) ?_ (.frame deliversB ?_ (.nil _)))
  all_goals rintro p rfl; rfl

/-- Two CTAs in one signed scheduler run stage their own BF16 payloads.
PE0/CTA0 stages 41 only after PE0/CTA1 has already delivered 9 to PE1. -/
theorem staggered :
    Run launch start [.agent (cta 1),.agent (cta 1),.delivery 1,
      .agent (cta 0),.agent (cta 0),.delivery 4] doneB ∧
    start.mem.cell (slot 1) = .of .bf16 (some 7) ∧
    postedA.mem.cell (slot 1) = .of .bf16 (some 9) ∧
    doneA.mem.cell (remote 1) = .of .bf16 (some 9) ∧
    doneA.mem.cell (slot 0) = .of .bf16 (some 7) ∧
    postedB.mem.cell (slot 0) = .of .bf16 (some 41) ∧
    doneB.mem.cell (remote 0) = .of .bf16 (some 41) ∧
    doneB.mem.cell (remote 1) = .of .bf16 (some 9) := by
  refine ⟨.cons stageA (.cons (issueStep start 1) (.cons deliversA
    (.cons stageB (.cons (issueStep doneA 0) (.cons deliversB (.nil _)))))),rfl,rfl,?_,rfl,rfl,?_,?_⟩
  · exact payload_cell routeA (capacity _ _ _ _ (by decide)) (by decide) _ List.mem_cons_self 0 (by decide)
  · exact payload_cell routeB (capacity _ _ _ _ (by decide)) (by decide) _ List.mem_cons_self 0 (by decide)
  · exact sampled_payload routeA (capacity _ _ _ _ (by decide)) (by decide) _ List.mem_cons_self 0 (by decide) afterA
#axiomsClean staggered
#print_trust_assumptions staggered
end
end VeriTile.Tests.T04RouteStages
