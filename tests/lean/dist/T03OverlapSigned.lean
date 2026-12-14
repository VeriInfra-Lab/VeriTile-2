import tests.lean.dist.T03Overlap
import tests.lean.dist.T03WaitingCta

/-! Replay the two-PE overlap of T03Overlap in signed S4. The four actors are
the two whole-CTA put cutpoints and the two non-self lane wait cutpoints.
The chosen schedule respects local call order. The line programs do not
enforce that order between distinct actors. This example leaves SIMT joins,
composition of whole launches and an all-schedules refinement open. -/
namespace VeriTile.Tests.T03Overlap.S4
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Bench.T03
open VeriTile.Tests.E2ReadsFromDetermined
open VeriTile.Tests.T03WaitingCta (Drained retireActors group)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private drained_free drained_append from tests.lean.dist.T03WaitingCta
open private deliverMemory from VeriTile.Dist.Exec
open HostRounds (bankName)
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 1800000

abbrev F := Bool.false
abbrev T := Bool.true

/-- d=false goes from A to B, d=true goes from B to A. -/
def fromPE (d : Bool) : Nat := if d then 1 else 0
def toPE (d : Bool) : Nat := if d then 0 else 1
def sender (d : Bool) := Agent.cta ⟨fromPE d,[toPE d]⟩
def reader (d : Bool) := Agent.thread ⟨toPE d,[toPE d]⟩ 0 (fromPE d)
def word (single d : Bool) (q : Fin 2) : Addr :=
  ⟨.global (toPE d),bankName T (if single then 12 else RoundOrder.count q), fromPE d⟩
def addr (d : Bool) (q : Fin 2) (pe i : Nat) : Addr :=
  ⟨.global pe, bankName F (11+q.val), fromPE d * 4 + i⟩
def payload (d : Bool) (q : Fin 2) (pe : Nat) := (List.range 4).map (addr d q pe)
def signal (single d : Bool) (q : Fin 2) : Bump :=
  ⟨.word (word single d q), .set, RoundOrder.count q, .shmem .release⟩
def packet (k4 single d : Bool) (q : Fin 2) : Transfer :=
  ⟨payload d q (fromPE d),payload d q (toPE d),k4,some (signal single d q)⟩
def emit (k4 single d : Bool) (q : Fin 2) :=
  group (sender d) (.initiate (packet k4 single d q))
def check (single d : Bool) (q : Fin 2) :=
  group (reader d) (.wait (.word (word single d q)) .eq (RoundOrder.count q) (.shmem .acquire))

def script (k4 single : Bool) (a : Agent) : Option (List Group) :=
  if a = sender F then some [emit k4 single F 0,emit k4 single F 1]
  else if a = sender T then some [emit k4 single T 0,emit k4 single T 1]
  else if a = reader F then some [check single F 0,check single F 1]
  else if a = reader T then some [check single T 0,check single T 1]
  else none

def model (k4 single : Bool) := lineLaunch (script k4 single) putCellWrites

/-- Distinct payloads per bank and PE. Every peer signal starts at zero. -/
def fixture : DistState :=
  {DistState.single default with
    numRanks := 2
    cell := fun a =>
      if a.region = "flag0" ∨ a.region = "flag1" then .of .nat 0
      else if a.space = .global (a.offset / 4) then
        .of .int ((8 * (a.offset / 4) + (if a.region = "buf1" then 4 else 0) + a.offset % 4 : Nat) : Int)
      else .of .int (-1)}

/-- The fixture supplies the same bytes as the projected calls and no
prefilled peer result. The signal and all four remote bytes must change. -/
theorem fixture_inputs (d : Bool) (q : Fin 2) :
    fixture.cell (word F d q) = .of .nat 0 ∧
    ∀ i : Fin 4, fixture.cell (addr d q (toPE d) i) = .of .int (-1) ∧
      fixture.cell (addr d q (fromPE d) i) =
        byteCell (RoundOrder.input bytes q (if d then 1 else 0) i) := by
  cases d <;> fin_cases q <;> exact ⟨by rfl',by intro i; fin_cases i <;> exact ⟨by rfl',by rfl'⟩⟩

def empty (k4 single : Bool) := (model k4 single).initial fixture

def ticket (s : Config Nat) (d k4 single : Bool) (q : Fin 2) : Outstanding :=
  ⟨sender d, packet k4 single d q, s.history.length + 1,
    if k4 then none else some ((payload d q (fromPE d)).map s.mem.cell)⟩

def issued (s : Config Nat) (d k4 single : Bool) (q : Fin 2) : Config Nat :=
  {s with
    pending := [ticket s d k4 single q]
    history := s.history ++ [segOf (sender d),.issued (sender d) (emit k4 single d q).1]
    pc := Function.update s.pc (sender d) (some (.ready (q.val+1)))}

def sent (s : Config Nat) (d k4 single : Bool) (q : Fin 2) : Config Nat :=
  let t := issued s d k4 single q
  {t with
    pending := []
    history := t.history ++ [.delivered (sender d) (packet k4 single d q) (s.history.length+1)]
    mem := deliverMemory putCellWrites t.toMachine (ticket s d k4 single q) (signal single d q) 0}

def acquired (s : Config Nat) (d single : Bool) (q : Fin 2) : Config Nat :=
  {s with
    history := s.history ++ [segOf (reader d),.issued (reader d) (check single d q).1]
    pc := Function.update s.pc (reader d) (some (.ready (q.val+1)))}

structure Prefix (k4 single : Bool) (s : Config Nat) (origin : Config Nat := empty k4 single) : Prop where
  path : ∃ cs, Run (model k4 single) origin cs s
  drained : Drained s.history
  clear : s.pending = []

variable {k4 single : Bool} {s origin : Config Nat}

theorem start : Prefix k4 single (empty k4 single) :=
  ⟨⟨[],.nil _⟩,by simp [empty,Launch.initial,Drained],rfl⟩

private theorem sendRun (h : Prefix k4 single s origin) (d : Bool) (q : Fin 2)
    (ready : s.pc (sender d) = some (.ready q.val)) :
    Prefix k4 single (sent s d k4 single q) origin := by
  let a := sender d
  let x := (emit k4 single d q).1
  let o : Config Nat := {s with
    history := s.history ++ [segOf a]
    pc := Function.update s.pc a (some (.waiting x [] (fun _ => q.val+1)))}
  have code : lineNext ((script k4 single a).getD []) q.val = .emitGroup x [] (fun _ => q.val+1) := by
    cases d <;> fin_cases q <;> rfl
  have opened : step (model k4 single) s (.agent a) o := by
    simpa only [o,code,Next.cursor] using
      (line_seg_step (script := script k4 single) (w := putCellWrites) (show s.pc a = some (.ready q.val) from ready))
  have fires : FireGroup (model k4 single) a o.toMachine [x]
      ⟨s.mem,o.history ++ [.issued a x],[ticket s d k4 single q]⟩ [none] := by
    apply FireGroup.cons
    · apply acc_global
      intro k p m hp
      simp [x,emit,group,packet,Event.accesses,payload] at hp
      obtain ⟨_,_,_,_,rfl,_⟩ := hp
      exact ⟨_,rfl⟩
    · exact fun _ p _ _ => drained_free
        (drained_append (ys := [segOf a]) h.drained (by simp [Quiet,segOf,Occurrence.event?])) p
    · simp [PendingFence,o,h.clear]
    · simpa [ticket,x,o,h.clear,emit,group,packet,a] using
        (Fire.initiate (l := model k4 single) (s := o.toMachine) a (packet k4 single d q) (by simp [packet,payload]))
    · exact .nil _
  have fired := line_fire_step (n := q.val) (s := o) (by simp [o]) (by
    intro y hy; simp [x,emit,group] at hy; subst y; rfl) fires
  have both : Run (model k4 single) s [.agent a,.agent a] (issued s d k4 single q) := by
    convert Run.cons opened (.cons fired (.nil _)) using 1
    simp [issued,o,x,a,Function.update_idem]
  have done : step (model k4 single) (issued s d k4 single q) (.delivery (s.history.length+1))
      (sent s d k4 single q) := by
    apply step.deliver (pre := []) (post := []) (o := ticket s d k4 single q) (old := 0)
    · rfl
    · rfl
    · intro he; cases he
    · simp
    · cases single <;> fin_cases q <;> simp [ticket,packet,payload,signal,word,addr,bankName,RoundOrder.count]
    · apply acc_global
      intro k p m hp
      simp [ticket,packet,Event.accesses,signal,Bump.accesses,payload] at hp
      rcases hp with ⟨_,_,_,rfl,_⟩|⟨_,_,_,_,rfl,_⟩|⟨_,rfl,_⟩ <;> exact ⟨_,rfl⟩
    · simp
  obtain ⟨cs,r⟩ := h.path
  refine ⟨⟨_,appendRuns' (appendRuns' r both) (.cons done (.nil _))⟩,?_,rfl⟩
  intro t
  by_cases eq : packet k4 single d q = t <;>
    simpa [sent,issued,segOf,Occurrence.event?,emit,group,List.countP_append,eq] using h.drained t

def opening (s : Config Nat) (d single : Bool) (q : Fin 2) : Config Nat :=
  {s with
    history := s.history ++ [segOf (reader d)]
    pc := Function.update s.pc (reader d)
      (some (.waiting (check single d q).1 [] (fun _ => q.val+1)))}

private theorem openWait (k4 single d : Bool) (q : Fin 2)
    (ready : s.pc (reader d) = some (.ready q.val)) :
    step (model k4 single) s (.agent (reader d)) (opening s d single q) := by
  have code : lineNext ((script k4 single (reader d)).getD []) q.val =
      .emitGroup (check single d q).1 [] (fun _ => q.val+1) := by
    cases d <;> fin_cases q <;> rfl
  simpa only [opening,code,Next.cursor] using
    (line_seg_step (script := script k4 single) (w := putCellWrites) ready)

private theorem receiveRun (h : Prefix k4 single s origin) (d : Bool) (q : Fin 2)
    (ready : s.pc (reader d) = some (.ready q.val))
    (read : s.mem.cell (word single d q) = .of .nat (RoundOrder.count q)) :
    Prefix k4 single (acquired s d single q) origin := by
  let a := reader d
  let x := (check single d q).1
  let o := opening s d single q
  let value := RoundOrder.count q
  have fires : FireGroup (model k4 single) a o.toMachine [x]
      ⟨s.mem,o.history ++ [.issued a x],s.pending⟩ [some (.of .nat value)] := by
    apply FireGroup.cons
    · apply acc_global
      intro k p m hp
      change (k,p,m) ∈ [(_,word single d q,_)] at hp
      simp only [List.mem_singleton,Prod.mk.injEq] at hp
      rw [hp.2.1]
      exact ⟨_,rfl⟩
    · exact fun _ p _ _ => drained_free
        (drained_append (ys := [segOf a]) h.drained (by simp [Quiet,segOf,Occurrence.event?])) p
    · simp [PendingFence,o,opening,h.clear]
    · apply Fire.wait a (.word (word single d q)) .eq value (.shmem .acquire) value _ rfl
      change (s.mem.cell (word single d q)).readAs .nat = _
      rw [read]
      rfl
    · exact .nil _
  have fired := line_fire_step (n := q.val) (s := o) (by simp [o,opening,a,x]) (by
    intro y hy; simp [x,check,group] at hy; subst y; rfl) fires
  have both : Run (model k4 single) s [.agent a,.agent a] (acquired s d single q) := by
    convert Run.cons (openWait k4 single d q ready) (.cons fired (.nil _)) using 1
    simp [acquired,o,opening,x,a,Function.update_idem]
  obtain ⟨cs,r⟩ := h.path
  refine ⟨⟨_,appendRuns' r both⟩,?_,h.clear⟩
  apply drained_append h.drained
  simp [Quiet,segOf,Occurrence.event?,check,group]

def cut (k4 single : Bool) :=
  let one := sent (empty k4 single) F k4 single 0
  let two := sent one T k4 single 0
  let back := acquired two T single 0
  sent back F k4 single 1

theorem overlap_run (k4 single : Bool) : Prefix k4 single (cut k4 single) := by
  apply sendRun _ F 1 rfl
  apply receiveRun _ T 0 rfl (by exact putCellWrites.read_same _ _ _)
  exact sendRun (sendRun start F 0 rfl) T 0 rfl

/-- The delayed PE sees both correct payloads and both EQ targets at the
cut. These values come from the three actual S4 deliveries. -/
theorem overlap_slots (k4 : Bool) (q : Fin 2) :
    let c := cut k4 F
    c.mem.cell (flag q) = .of .nat (((overlap k4).slot (RoundOrder.flagBank q) ab).1) ∧
    ∀ i : Fin 4, c.mem.cell (addr F q 1 i) =
      byteCell (((overlap k4).slot (RoundOrder.flagBank q) ab).2 i) := by
  cases k4 <;> fin_cases q <;> exact ⟨by rfl', by intro i; fin_cases i <;> rfl'⟩

def after (k4 : Bool) :=
  let old := acquired (cut k4 F) F F 0
  let back := sent old T k4 F 1
  let next := acquired back T F 1
  acquired next F F 1

private theorem afterRun (k4 : Bool) : Prefix k4 F (after k4) (cut k4 F) := by
  apply receiveRun _ F 1 rfl (by cases k4 <;> rfl')
  apply receiveRun _ T 1 rfl (by exact putCellWrites.read_same _ _ _)
  apply sendRun _ T 1 rfl
  have h := overlap_run k4 F
  apply receiveRun ⟨⟨[],.nil _⟩,h.drained,h.clear⟩ F 0 rfl
  exact (overlap_slots k4 0).1

/-- Both physical banks at the end of this schedule. Every rank observes
its own source slice and the transferred slice at the S7 offsets. -/
def bankResult (s : DistState) :=
  ∀ (q d p : Fin 2) (i : Fin 4),
    let loc : Addr := ⟨.global d.val,bankName F (11+q.val),p.val*4+i.val⟩
    ((s.cell loc).readAs .int).map (fun z => (z : ℝ)) =
      some (allGather (tensor (RoundOrder.input bytes q)) d (finProdFinEquiv (p,i),()))

private theorem final_bytes (k4 : Bool) (q d p : Fin 2) (i : Fin 4) :
    (after k4).mem.cell ⟨.global d.val,bankName F (11+q.val),p.val*4+i.val⟩ =
      byteCell (RoundOrder.input bytes q p i) := by
  cases k4 <;> fin_cases q <;> fin_cases d <;> fin_cases p <;> fin_cases i <;> rfl'

theorem final_result (k4 : Bool) : bankResult (after k4).mem := by
  intro q d p i
  dsimp only
  rw [final_bytes,allGather_apply]
  rfl

def active := [sender F,sender T,reader F,reader T]

/-- All four communication programs retire after eight issues and four
deliveries. PE1's delayed EQ12 appears immediately after A's second
delivery (SET13), prior to PE1 advancing to the next call. -/
theorem replay (k4 : Bool) :
    ∃ cs tail f, Run (model k4 F) (empty k4 F) cs (cut k4 F) ∧
      Run (model k4 F) (cut k4 F) tail f ∧ Complete f ∧ bankResult f.mem ∧
      f.trace = (cut k4 F).trace ++
        [(reader F,(eqWait 0).event),
         (sender T,.initiate (packet k4 F T 1)), (sender T,.complete (packet k4 F T 1)),
         (reader T,(check F T 1).1.event),(reader F,(eqWait 1).event)] ∧
      ∀ q : Fin 2, f.mem.cell (flag q) = .of .nat (RoundOrder.count q) := by
  have h := afterRun k4
  have ready : ∀ a ∈ active, ∃ gs, script k4 F a = some gs ∧ (after k4).pc a = some (.ready gs.length) := by
    intro a ha
    simp only [active,List.mem_cons,List.not_mem_nil,or_false] at ha
    rcases ha with rfl|rfl|rfl|rfl <;> exact ⟨_,rfl,rfl⟩
  obtain ⟨f,finish,clear,tr,mem,pc⟩ := retireActors putCellWrites active (after k4) (by decide) ready
  obtain ⟨_,run⟩ := h.path
  obtain ⟨_,atCut⟩ := (overlap_run k4 F).path
  refine ⟨_,_,f,atCut,appendRuns' run finish,⟨?_,by simp [clear,h.clear]⟩,?_,?_,?_⟩
  · intro a
    rw [pc]
    by_cases member : a ∈ active
    · exact if_pos member
    rw [if_neg member]
    simp [active] at member
    obtain ⟨a1,a2,a3,a4⟩ := member
    simp [after,acquired,sent,issued,cut,empty,Launch.initial,model,lineLaunch,script,
      Function.update_of_ne,a1,a2,a3,a4]
  · rw [mem]
    exact final_result k4
  · rw [tr]
    rfl
  · intro q
    rw [mem]
    cases k4 <;> fin_cases q <;> rfl'

theorem cut_trace (k4 single : Bool) :
    (cut k4 single).trace =
      [(sender F,.initiate (packet k4 single F 0)), (sender F,.complete (packet k4 single F 0)),
       (sender T,.initiate (packet k4 single T 0)), (sender T,.complete (packet k4 single T 0)),
       (reader T,(check single T 0).1.event),
       (sender F,.initiate (packet k4 single F 1)), (sender F,.complete (packet k4 single F 1))] := rfl

/-- Mutate only the choice of signal bank. Both packets for PE1 have
arrived but the delayed wait has no enabled fire transition. -/
theorem single_replay (k4 : Bool) :
    let o := opening (cut k4 T) F T 0
    (∃ cs, Run (model k4 T) (empty k4 T) cs o) ∧
    o.mem.cell (flag 0) = .of .nat 13 ∧
    (∀ f, ¬ step (model k4 T) o (.agent (reader F)) f) := by
  let o := opening (cut k4 T) F T 0
  obtain ⟨cs,r⟩ := (overlap_run k4 T).path
  have overwritten : o.mem.cell (flag 0) = .of .nat 13 := by cases k4 <;> rfl'
  have pc : o.pc (reader F) = some (.waiting (eqWait 0) [] (fun _ => 1)) := by rfl'
  refine ⟨⟨_,appendRuns' r (.cons (openWait k4 T F 0 rfl) (.nil _))⟩,overwritten,?_⟩
  intro f go
  cases go with
  | segment atPC _ _ _ _ => rw [pc] at atPC; cases atPC
  | fire atPC _ events =>
    rw [pc] at atPC
    cases atPC
    cases events with
    | cons _ _ _ issued_ _ =>
      cases issued_ with
      | wait _ _ _ _ _ old read enabled =>
        change (o.mem.cell (flag 0)).readAs .nat = some old at read
        change old = 12 at enabled
        rw [overwritten,enabled] at read
        contradiction

open VeriTile.Dist.Frontend.TritonDist
open private collectEvents from bench.dist.tutorials.T03.Kernels
open private traceAll from bench.dist.tutorials.T03.Proofs.Waiting
open private args receive st kernel from tests.lean.dist.T03Overlap

/-- Both directions of both calls, extracted from the signature-wrapped
bodies. The mutation in single_replay is not part of this correspondence. -/
theorem cuts (k4 d : Bool) (q : Fin 2) :
    let sendArgs := { (args k4 q (fromPE d)) with agent := sender d }
    let recvArgs := { (receive k4 q) with agent := reader d }
    let boot := fun r => { st q r with pids := DistState.programIds [toPE d] }
    collectEvents sendArgs (kernel k4 q).start (boot (fromPE d)) 4 =
      some [(emit k4 F d q).1.event] ∧
    (traceAll recvArgs (kernel k4 q).start (boot (toPE d)) 8).bind (·[1]?) =
      some (.mk (check F d q).1.event none) := by
  cases d
  · exact source k4 q
  · cases k4 <;> fin_cases q <;> exact ⟨by rfl',by rfl'⟩

#axiomsClean fixture_inputs
#axiomsClean cut_trace
#axiomsClean replay
#axiomsClean overlap_slots
#axiomsClean single_replay
#axiomsClean cuts
#print_trust_assumptions replay
#print_trust_assumptions single_replay
end
end VeriTile.Tests.T03Overlap.S4
