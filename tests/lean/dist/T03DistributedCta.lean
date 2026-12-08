import tests.lean.dist.T03WaitingCta

/-! A completed K3 schedule for the three sending CTAs targeting PE0 and
PE0's entire waiting CTA, with two payload bytes per source rank. -/
namespace VeriTile.Tests.T03WaitingCta
open VeriTile VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.E2ReadsFromDetermined VeriTile.Bench.T03.WaitingCta
open Frontend.RegionHandoff
open private controls finalPC inverse_some drained_free drained_append from tests.lean.dist.T03WaitingCta
noncomputable section
set_option maxRecDepth 30000

namespace PeerPublication
open private typedArgs typedState collectEvents from bench.dist.tutorials.T03.Kernels
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open VeriTile.Bench.T03

def src (r : Fin 3) : Agent := .cta ⟨r.val+1,[0]⟩
def byte (pe index : Nat) : Addr := ⟨.global pe,"buf",index⟩
def put (r : Fin 3) : Transfer :=
  let k := r.val+1
  ⟨[byte k (k*2),byte k (k*2+1)],[byte 0 (k*2),byte 0 (k*2+1)],Bool.false,
   some ⟨.word (flag k),.set,11,.shmem .release⟩⟩

/-- Each sender is the off-diagonal PID0 CTA of its own PE, using the pinned
signature and the same 128-thread block size as the receiving CTA. -/
theorem source_puts (r : Fin 3) :
    let args := { (typedArgs (r.val+1) 0) with threadCount := 128 }
    let st := (typedState 0).setReg "rank" .int [] (Tile.scalar ((r.val+1 : Nat) : Int))
    args.agent = src r ∧ collectEvents args
      (SourceCases.all_gather_push_1d_kernel "buf" "flag" 4).start st 4 = some [.initiate (put r)] := by
  fin_cases r <;> exact ⟨rfl,by rfl'⟩

def script (a : Agent) : Option (List E2ReadsFromDetermined.Group) :=
  match a with
  | .cta ⟨r+1,[0]⟩ => if h : r < 3 then some [group a (.initiate (put ⟨r,h⟩))] else none
  | _ => program a

private theorem srcScript (r : Fin 3) : script (src r) = some [group (src r) (.initiate (put r))] := by
  fin_cases r <;> rfl
private theorem agrees (i : Nat) (_ : i ≤ 128) : script (actor i) = program (actor i) := by
  by_cases h : i=128 <;> simp [actor,h,script,parent,lane,Bench.T03.Waiting.laneActor,cta,Bench.T03.Waiting.cta]

private def ticket (r : Fin 3) (s : Config Nat) : Outstanding :=
  ⟨src r,put r,s.history.length+1,some ((put r).src.map s.mem.cell)⟩

private def sent (r : Fin 3) (s : Config Nat) : Config Nat :=
  {s with
    pending := [ticket r s]
    history := s.history ++ [segOf (src r),.issued (src r) (group (src r) (.initiate (put r))).1]
    pc := Function.update s.pc (src r) (some (.ready 1))}

private theorem send (w : CellWrites) (r : Fin 3) (s : Config Nat)
    (ready : s.pc (src r) = some (.ready 0)) (clear : s.pending = []) (drained : Drained s.history) :
    Run (lineLaunch script w) s [.agent (src r),.agent (src r)] (sent r s) := by
  let a := src r
  let x := (group a (.initiate (put r))).1
  let o : Config Nat := {s with
    history := s.history ++ [segOf a]
    pc := Function.update s.pc a (some (.waiting x [] (fun _ => 1)))}
  have opened : step (lineLaunch script w) s (.agent a) o := by
    simpa [o,a,lineNext,srcScript,Next.cursor,x,group] using line_seg_step (script := script) (w := w) ready
  have fires : FireGroup (lineLaunch script w) a o.toMachine [x]
      ⟨s.mem,o.history ++ [.issued a x],[ticket r s]⟩ [none] := by
    apply FireGroup.cons
    · apply acc_global
      intro k p m hp
      simp [x,group,put,Event.accesses,byte] at hp
      rcases hp with ⟨_,rfl,_⟩ | ⟨_,rfl,_⟩ <;> exact ⟨_,rfl⟩
    · intro _ p _ _
      exact drained_free (drained_append (ys := [segOf a]) drained (by simp [Quiet,segOf,Occurrence.event?])) p
    · simp [PendingFence,o,clear]
    · simpa [ticket,x,o,clear,group] using
        (Fire.initiate (l := lineLaunch script w) (s := o.toMachine) a (put r) rfl)
    · exact .nil _
  have fired := line_fire_step (n := 0) (s := o) (by simp [o]) (by
    intro y hy; simp [x,group] at hy; subst y; rfl) fires
  convert Run.cons opened (.cons fired (.nil _)) using 1
  simp [sent,o,x,a,Function.update_idem]

private def delivered (w : CellWrites) (r : Fin 3) (s : Config Nat) : Config Nat :=
  let issued := sent r s
  {issued with
   pending := []
   history := issued.history ++ [.delivered (src r) (put r) (s.history.length+1)]
   mem := deliverMemory w issued.toMachine (ticket r s) ⟨.word (WaitingCta.flag (r.val+1)),.set,11,.shmem .release⟩ 0}

private theorem deliver (w : CellWrites) (r : Fin 3) (s : Config Nat) :
    step (lineLaunch script w) (sent r s) (.delivery (s.history.length+1)) (delivered w r s) := by
  apply step.deliver (pre := []) (post := []) (o := ticket r s) (old := 0)
  · rfl
  · rfl
  · intro h; cases h
  · simp
  · simp [ticket,put,Bench.T03.WaitingCta.flag,byte]
  · apply acc_global
    intro k p m hp
    simp [ticket,put,Event.accesses,Bump.accesses] at hp
    rcases hp with ⟨_,rfl,_⟩ | ⟨_,rfl,_⟩ | ⟨_,rfl,_⟩ <;> exact ⟨_,rfl⟩
  · simp


private theorem deliveredDrained (w : CellWrites) (r : Fin 3) (s : Config Nat)
    (h : Drained s.history) : Drained (delivered w r s).history := by
  intro t
  have before := h t
  by_cases eq : put r = t <;>
    simpa [delivered,sent,Drained,segOf,Occurrence.event?,group,List.countP_append,eq] using before

private theorem roundRun (w : CellWrites) (r : Fin 3) (s : Config Nat)
    (ready : s.pc (src r) = some (.ready 0)) (clear : s.pending = []) (drained : Drained s.history) :
    Run (lineLaunch script w) s [.agent (src r),.agent (src r),.delivery (s.history.length+1)]
      (delivered w r s) :=
  appendRuns' (send w r s ready clear drained) (.cons (deliver w r s) (.nil _))

/-- All PE0 flags and both private rendezvous counters start at zero. Each
sender holds two distinct source bytes at its own offset. -/
def startMem : DistState where
  numRanks := 4
  context := fixture.context
  cell p := if p.region = "buf" then
    match p.space with
    | .global k => .of .int (if k > 0 then (p.offset+1 : Int) else 0)
    | _ => .of .int 0
    else .of .nat 0

private def start (w : CellWrites) := (lineLaunch script w).initial startMem
private def three (w : CellWrites) := delivered w 2 (delivered w 1 (delivered w 0 (start w)))

private theorem readySender (w : CellWrites) (r : Fin 3) :
    (start w).pc (src r) = some (.ready 0) := by simp [start,Launch.initial,lineLaunch,srcScript]

private theorem sentAll (w : CellWrites) :
    ∃ cs, Run (lineLaunch script w) (start w) cs (three w) := by
  let a := delivered w 0 (start w)
  let b := delivered w 1 a
  have d0 : Drained (start w).history := by simp [start,Drained,Launch.initial]
  have r0 := roundRun w 0 _ (readySender w 0) rfl d0
  have r1 := roundRun w 1 a (by simpa [a,delivered,sent,Function.update_of_ne (by decide : src 1 ≠ src 0)] using readySender w 1)
    rfl (deliveredDrained _ _ _ d0)
  have r2 := roundRun w 2 b (by
    simpa [a,b,delivered,sent,Function.update_of_ne (by decide : src 2 ≠ src 1),
      Function.update_of_ne (by decide : src 2 ≠ src 0)] using readySender w 2)
    rfl (deliveredDrained _ _ _ (deliveredDrained _ _ _ d0))
  exact ⟨_,appendRuns' r0 (appendRuns' r1 r2)⟩

private theorem delivered_cell (w : CellWrites) (r : Fin 3) (s : Config Nat) (p : Addr) :
    (delivered w r s).mem.cell p =
    if p = WaitingCta.flag (r.val+1) then .of .nat 11
    else if p = byte 0 ((r.val+1)*2+1) then s.mem.cell (byte (r.val+1) ((r.val+1)*2+1))
    else if p = byte 0 ((r.val+1)*2) then s.mem.cell (byte (r.val+1) ((r.val+1)*2))
    else s.mem.cell p := by
  split_ifs with sig hi lo
  · subst p; simp [delivered,deliverMemory,ticket,bumpMem,SignalOp.apply,w.read_same]
  · subst p; simp [delivered,deliverMemory,ticket,bumpMem,put,w.read_other,sig,w.read_same]
  · subst p; simp [delivered,deliverMemory,ticket,bumpMem,put,w.read_other,sig,hi,w.read_same]
  · simp [delivered,sent,deliverMemory,ticket,bumpMem,put,w.read_other,sig,hi,lo]

private theorem aligned (w : CellWrites) : Align Clock.begin (three w) := by
  refine ⟨?_,?_,?_,?_,?_,rfl⟩
  · intro i hi
    have apart (r : Fin 3) : actor i ≠ src r := by
      by_cases eq : i=128 <;> simp [actor,eq,parent,src,lane,cta,Bench.T03.Waiting.laneActor,Bench.T03.Waiting.cta]
    simp [three,delivered,sent,Function.update_of_ne,apart,start,Launch.initial,lineLaunch,agrees i hi,program,inverse hi,Clock.begin]
  · simp only [three,delivered_cell]; rfl
  · simp only [three,delivered_cell]; rfl
  · intro i; fin_cases i <;> simp only [three,delivered_cell] <;> rfl
  · exact deliveredDrained _ _ _ (deliveredDrained _ _ _ (deliveredDrained _ _ _ (by simp [start,Drained,Launch.initial])))

def putTrace (r : Fin 3) : Trace := [(src r,.initiate (put r)),(src r,.complete (put r))]

private def receivers := (List.finRange 129).map fun i => actor i
def participants := [src 0,src 1,src 2] ++ receivers

private theorem waitingMem {a : Agent} : a ∈ receivers ↔ ∃ i : Fin 129, a = actor i := by
  simp [receivers,eq_comm]
private theorem outside {a : Agent} (non : a ∉ receivers) : ∀ i ≤ 128, a ≠ actor i := by
  rintro i hi rfl
  exact non (waitingMem.mpr ⟨⟨i,by omega⟩,rfl⟩)
private theorem allPrograms (a : Agent) (non : a ∉ participants) : script a = none := by
  have noRecv : a ∉ receivers := fun h => non (List.mem_append_right _ h)
  have inactive : identity a = none := by
    cases h : identity a with
    | none => rfl
    | some i =>
      obtain ⟨le,eq⟩ := inverse_some h
      exact (noRecv (waitingMem.mpr ⟨⟨i,by omega⟩,eq⟩)).elim
  have ordinary : program a = none := by simp [program,inactive]
  unfold script
  split
  · rename_i r; split
    · rename_i lt
      have used (i : Fin 3) : src i ∈ participants := by fin_cases i <;> simp [participants]
      exact (non (used ⟨r,lt⟩)).elim
    · rfl
  · exact ordinary

/-- From zero peer flags, three distinct source-derived puts publish into PE0.
The same signed history executes its waiting CTA, including all three EQ11s,
128 lane exits and the parent GE128. The two bytes per sender are read back
at the cut between sender deliveries and the waiting CTA and at return. -/
theorem publications_join (w : CellWrites) :
    ∃ cs m tail f, Run (lineLaunch script w) ((lineLaunch script w).initial startMem) cs m ∧
      (∀ r : Fin 3, (startMem.cell (WaitingCta.flag (r.val+1))).readAs .nat = some 0 ∧
        (m.mem.cell (WaitingCta.flag (r.val+1))).readAs .nat = some 11 ∧
        ∀ i : Fin 2, (m.mem.cell (byte 0 ((r.val+1)*2+i.val))).readAs .int =
          some (((r.val+1)*2+i.val+1 : Nat) : Int)) ∧
      Run (lineLaunch script w) m tail f ∧ Complete f ∧
      (∀ r : Fin 3, ∀ i : Fin 2, f.mem.cell (byte 0 ((r.val+1)*2+i.val)) =
        m.mem.cell (byte 0 ((r.val+1)*2+i.val))) ∧
      (f.mem.cell (perCta.exit cta)).readAs .nat = some 128 ∧
      f.trace = putTrace 0 ++ putTrace 1 ++ putTrace 2 ++ actualEvents (beforeLast ++ endTurns) := by
  obtain ⟨cs,published⟩ := sentAll w
  obtain ⟨m,r,a,fr,tr⟩ := replayWith w agrees beforeLast _ _ (aligned w) controls.1
  obtain ⟨f,rr,b,fr2,tr'⟩ := replayWith w agrees endTurns _ _ a controls.2.2.1
  have still {x : Agent} (absent : x ∉ receivers) : f.pc x = (three w).pc x :=
    (fr2.others x (outside absent)).trans (fr.others x (outside absent))
  have retire : ∀ x ∈ participants, ∃ gs, script x = some gs ∧ f.pc x = some (.ready gs.length) := by
    intro x member
    obtain sender | waiting := List.mem_append.mp member
    · have finished (i : Fin 3) : f.pc (src i) = some (.ready 1) := by
        rw [still (by fin_cases i <;> decide)]
        fin_cases i <;> rfl
      simp at sender
      rcases sender with rfl|rfl|rfl <;> exact ⟨_,srcScript _,finished _⟩
    · obtain ⟨i,rfl⟩ := waitingMem.mp waiting
      refine ⟨(events i).map (group (actor i)),(agrees _ (by omega)).trans ?_,?_⟩
      · simp [program,inverse (i := i.val) (by omega)]
      · simp [b.1 i (by omega),finalPC i]
  obtain ⟨g,finish,pend,trace_,mem_,pc⟩ := retireActors w participants f (by decide) retire
  refine ⟨cs,three w,_,g,published,?_,appendRuns' (appendRuns' r rr) finish,⟨?_,?_⟩,?_,?_,?_⟩
  · intro r
    refine ⟨rfl,(aligned w).2.2.2.1 r,?_⟩
    intro i
    fin_cases r <;> fin_cases i <;> simp only [three,delivered_cell] <;> rfl
  · intro x; classical
    by_cases active : x ∈ participants
    · simpa [active] using pc x
    · rw [pc,if_neg active,still (fun h => active (List.mem_append_right _ h))]
      have ne (i : Fin 3) : x ≠ src i := by
        rintro rfl; apply active; fin_cases i <;> simp [participants]
      simp [three,delivered,sent,Function.update_of_ne,ne,start,Launch.initial,lineLaunch,allPrograms _ active]
  · rw [pend,b.2.2.2.2.2]; simp
  · intro r i; rw [mem_]
    exact (fr2.cells _ (by intro h; cases h) (by intro h; cases h)).trans
      (fr.cells _ (by intro h; cases h) (by intro h; cases h))
  · rw [mem_,b.2.2.1,controls.2.2.2]
  · rw [trace_,tr',tr]
    simp [three,delivered,sent,Machine.trace,group,segOf,Occurrence.event?,start,Launch.initial,putTrace,actualEvents]

#axiomsClean source_puts
#print_trust_assumptions source_puts
#axiomsClean publications_join
#print_trust_assumptions publications_join
end PeerPublication
end
end VeriTile.Tests.T03WaitingCta
