import bench.dist.tutorials.T03.Proofs.HostSignals

/-! Repeated calls to the repaired T03 K3 host wrapper. The old counter
selects data, and the incremented counter selects the signal bank. -/
namespace VeriTile.Bench.T03.HostRounds
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open private typedArgs typedState collectEvents from bench.dist.tutorials.T03.Kernels
open private traceAll from bench.dist.tutorials.T03.Proofs.Waiting
open private opening fired append from bench.dist.tutorials.T03.Proofs.Publication
open private deliverMemory bumpMem from VeriTile.Dist.Exec
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 1200000

/-- The one checked call followed by the fifteen timing calls at the pinned host.
The first three names retain the existing public clients. -/
inductive Call | first | second | third | timing (index : Fin 13) deriving DecidableEq

def Call.old : Call → Nat
  | .first => 10
  | .second => 11
  | .third => 12
  | .timing i => 13 + i.val
def Call.count (q : Call) := q.old+1
def bankName (signal : Bool) (counter : Nat) : RegionName :=
  if signal then (if counter%2=0 then "flag0" else "flag1")
  else (if counter%2=0 then "buf0" else "buf1")
def byte (q : Call) (pe i : Nat) : Addr := ⟨.global pe,bankName Bool.false q.old,i⟩
def flag (q : Call) : Addr := ⟨.global 1,bankName Bool.true q.count,0⟩
private def argument (q : Call) (rank pid : Nat) : LaunchArgs :=
  { (typedArgs rank pid) with
    threadCount := 128
    signalRegion := fun p => if p.region = bankName Bool.true q.count ∧ p.offset < 4 then some (.nvshmem Bool.true) else none }
private def recvArg (q : Call) := { (argument q 1 1) with
    agent := Waiting.laneActor 1 0
    wholeCta := Bool.false
    handoffWords := some ⟨Frontend.RegionHandoff.perCta,Frontend.RegionHandoff.perCta_separated⟩}
private def state (q : Call) (rank : Nat) := ((typedState 1).setReg "rank" .int [] (Tile.scalar (rank:Int))).setReg
    "signal_value" .int [] (Tile.scalar (q.count:Int))
private def body (q : Call) := SourceCases.all_gather_push_1d_kernel (bankName Bool.false q.old) (bankName Bool.true q.count) 4

def sender : Agent := .cta ⟨0,[1]⟩
def receiver := Waiting.laneActor 1 0
private def setFlag (q : Call) : Bump := ⟨.word (flag q),.set,q.count,.shmem .release⟩
def transfer (q : Call) : Transfer := ⟨[byte q 0 0,byte q 0 1],[byte q 1 0,byte q 1 1],Bool.false,some (setFlag q)⟩
def issue (q : Call) : Emission := ⟨sender,.initiate (transfer q),.noValue⟩
def poll (q : Call) : Emission := ⟨receiver,.wait (.word (flag q)) .eq q.count (.shmem .acquire),.noValue⟩
/-- Both the sender and the non-self receiver event are extracted from the
complete signature-wrapped K3 body at the actor used by the schedule. -/
theorem source_events (q : Call) :
    (argument q 0 1).agent = sender ∧ (recvArg q).agent = receiver ∧
    collectEvents (argument q 0 1) (body q).start (state q 0) 4 = some [(issue q).event] ∧
    (traceAll (recvArg q) (body q).start (state q 1) 8).bind (·[1]?) = some (.mk (poll q).event none) := by
  cases q <;> (try (rename_i later; fin_cases later)) <;> exact ⟨rfl,rfl,by rfl',by rfl'⟩
private def action (q : Call) (a : Agent) : Emission := if a=sender then issue q else poll q
/-- Two source communication cutpoints on the selected physical bank. The
surrounding CTA entry/exit markers are covered separately by Waiting. -/
def launch (q : Call) (w : CellWrites) : Launch Nat where
  program a := ⟨fun _ => ⟨a,some,fun _ => ∅,fun _ => ∅⟩,fun pc _ =>
    if pc=0 then .emitGroup (action q a) [] (fun _ => 1) else .finish⟩
  start a := if a=sender ∨ a=receiver then some 0 else none
  symm := fun _ => Bool.true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w
private theorem turn {q w} {s : Config Nat} {a x m p ret}
    (ready : s.pc a = some (.ready 0)) (atCode : action q a = x)
    (owns : x.actor.within a) (access : x.event.AccessibleBy (launch q w).symm x.actor)
    (free : ∀ k b mode, (k,b,mode) ∈ x.event.accesses → ¬ InFlight (opening s a x 0).trace b)
    (ordered : ¬ PendingFence (opening s a x 0).toMachine x)
    (make : Fire (launch q w) (opening s a x 0).toMachine x m p ret) :
    Run (launch q w) s [.agent a,.agent a] (fired s a x 0 m p) := by
  refine .cons (t := opening s a x 0) ?_ (.cons ?_ (.nil _))
  · have st := step.segment (l := launch q w) (s := s) (a := a) (pc := 0) ready rfl rfl (by simp [launch]) rfl
    simpa [launch,atCode,opening,Next.cursor] using st
  · exact .fire (h := x) (t := []) (k := fun _ => 1) (values := [ret])
      (by simp [opening]) (by simpa using owns) (.cons access free ordered make (.nil _))
private def ticket (q : Call) (s : DistState) : Outstanding :=
  ⟨sender,transfer q,1,some [s.cell (byte q 0 0),s.cell (byte q 0 1)]⟩
/-- State immediately after the source sender has initiated its blocking put. -/
def issuedState (q : Call) (w : CellWrites) (s : DistState) :=
  fired ((launch q w).initial s) sender (issue q) 0 s [ticket q s]
private theorem begin_call (q : Call) (w : CellWrites) (s : DistState) :
    Run (launch q w) ((launch q w).initial s) [.agent sender,.agent sender] (issuedState q w s) := by
  apply turn
  · simp [launch,Launch.initial]
  · simp [action]
  · rfl
  · rintro k p m h; simp [issue,transfer,Event.accesses] at h
    rcases h with h|h <;> rcases h with ⟨rfl,rfl,rfl⟩ <;> exact ⟨trivial,Or.inl rfl⟩
  · simp [opening,Launch.initial,Machine.trace,Occurrence.event?,InFlight,Transfer.pending]
  · simp [PendingFence,opening,Launch.initial]
  · exact Fire.initiate _ _ rfl
private def delivered (q : Call) (w : CellWrites) (s : DistState) : Config Nat :=
  let b := issuedState q w s
  {b with
    mem := deliverMemory w b.toMachine (ticket q s) (setFlag q) 0
    pending := []
    history := b.history ++ [.delivered sender (transfer q) 1]}
private theorem copy_step (q : Call) (w : CellWrites) (s : DistState) :
    step (launch q w) (issuedState q w s) (.delivery 1) (delivered q w s) := by
  apply step.deliver (pre:=[]) (post:=[]) (o:=ticket q s) (old:=0)
  · rfl
  · rfl
  · intro h; cases h
  · simp
  · cases q <;> (try (rename_i later; fin_cases later)) <;> simp [ticket,transfer,setFlag,flag,byte,bankName,Call.count,Call.old]
  · intro k p m h; simp [ticket,transfer,setFlag,Event.accesses,Bump.accesses] at h
    rcases h with h|h|h <;> rcases h with ⟨rfl,rfl,rfl⟩ <;> exact ⟨trivial,Or.inr rfl⟩
  · simp
private theorem flag_clear (q : Call) (tr : Trace)
    (only : ∀ a t, (a,Event.initiate t) ∈ tr → flag q ∉ t.dst) : ¬ InFlight tr (flag q) := by
  rintro ⟨t,pos,addr⟩
  have noIssue : tr.countP (fun z => z.2 = .initiate t) = 0 :=
    List.countP_eq_zero.mpr fun ⟨a,e⟩ hz isT => by
      have same : e = .initiate t := by simpa using isT
      subst e; exact only _ _ hz addr
  simp [Transfer.pending,noIssue] at pos
private def finish (q : Call) (w : CellWrites) (s : DistState) : Config Nat :=
  let d := delivered q w s
  fired d receiver (poll q) 0 d.mem d.pending
private theorem flag_value (q : Call) (w : CellWrites) (s : DistState) :
    ((delivered q w s).mem.cell (flag q)) = .of .nat q.count := w.read_same _ _ _
private theorem acquire (q : Call) (w : CellWrites) (s : DistState) :
    Run (launch q w) (delivered q w s) [.agent receiver,.agent receiver] (finish q w s) := by
  apply turn
  · simp [delivered,issuedState,fired,opening,Launch.initial,launch,receiver,sender,Waiting.laneActor,Waiting.cta]
  · rfl
  · rfl
  · intro k p m h; change (k,p,m) ∈ [(_,flag q,_)] at h
    simp only [List.mem_singleton,Prod.mk.injEq] at h
    rw [h.2.1]; exact ⟨trivial,Or.inl rfl⟩
  · intro k p m h; change (k,p,m) ∈ [(_,flag q,_)] at h
    simp only [List.mem_singleton,Prod.mk.injEq] at h
    rw [h.2.1]; apply flag_clear; intro a t mem
    simp [delivered,issuedState,fired,opening,Launch.initial,Machine.trace,Occurrence.event?,issue] at mem
    obtain ⟨_,rfl⟩ := mem; cases q <;> (try (rename_i later; fin_cases later)) <;> decide
  · simp [PendingFence,poll]
  · apply Fire.wait receiver (.word (flag q)) .eq q.count (.shmem .acquire) q.count _ rfl
    change ((delivered q w s).mem.cell (flag q)).readAs .nat = _
    rw [flag_value]; rfl
/-- The selected peer acquire cannot pass on a stale physical count before
combined delivery. This also applies to the reused count 11 against EQ13. -/
theorem stale_blocks (q : Call) (w : CellWrites) (s : DistState)
    (stale : (s.cell (flag q)).readAs .nat ≠ some q.count) {m p v} :
    ¬ Fire (launch q w) (issuedState q w s).toMachine (poll q) m p v := by
  intro fired_
  cases fired_ with
  | wait _ _ _ _ _ old read enabled =>
    change (s.cell (flag q)).readAs .nat = some old at read
    change old = q.count at enabled
    exact stale (read.trans (congrArg some enabled))
private theorem physical_readback (q : Call) (w : CellWrites) (s : DistState) :
    (∀ i : Fin 2, (finish q w s).mem.cell (byte q 1 i) = s.cell (byte q 0 i)) ∧
    ∀ p, p ≠ flag q → p ≠ byte q 1 0 → p ≠ byte q 1 1 → (finish q w s).mem.cell p = s.cell p := by
  constructor
  · intro i; cases q <;> (try (rename_i later; fin_cases later)) <;> fin_cases i <;>
      simp [finish,fired,delivered,deliverMemory,ticket,transfer,setFlag,bumpMem,w.read_same,w.read_other,byte,flag,bankName,Call.count,Call.old,issuedState]
  · intro p noFlag no0 no1
    simp [finish,fired,delivered,deliverMemory,ticket,transfer,setFlag,bumpMem,w.read_other,noFlag,no0,no1,issuedState]
private def retire (s : Config Nat) (a : Agent) : Config Nat :=
  {s with pc := Function.update s.pc a none, history := s.history ++ [.segment a ∅ ∅]}
private theorem retire_step {s : Config Nat} {q w a} (atPC : s.pc a = some (.ready 1)) :
    step (launch q w) s (.agent a) (retire s a) := by
  have st := step.segment (l := launch q w) (s := s) (a := a) (pc := 1) atPC rfl rfl (by simp [launch]) rfl
  simpa [launch,retire,Next.cursor] using st
private def terminal (q : Call) (w : CellWrites) (s : DistState) :=
  retire (retire (finish q w s) sender) receiver
private theorem retires (q : Call) (w : CellWrites) (s : DistState) :
    Run (launch q w) (finish q w s) [.agent sender,.agent receiver] (terminal q w s) ∧ Complete (terminal q w s) := by
  constructor
  · refine .cons (retire_step ?_) (.cons (retire_step ?_) (.nil _))
    · simp [finish,fired,opening,delivered,issuedState,sender,receiver,Waiting.laneActor,Waiting.cta]
    · simp [finish,fired,opening,retire,sender,receiver,Waiting.laneActor,Waiting.cta]
  · refine ⟨?_,by simp [terminal,retire,finish,fired,delivered]⟩
    intro a
    by_cases hs : a = sender <;> by_cases hr : a = receiver <;>
      simp_all [terminal,retire,finish,fired,opening,delivered,issuedState,Launch.initial,launch]
/-- A completed two-role S4 invocation. The middle event is the actual EQ
acquire; both selected continuations then retire with no transfer left. -/
def Completed (q : Call) (w : CellWrites) (s : DistState) (f : Config Nat) : Prop :=
  Run (launch q w) ((launch q w).initial s)
    [.agent sender,.agent sender,.delivery 1,.agent receiver,.agent receiver,.agent sender,.agent receiver] f ∧
  Complete f ∧ f.pending=[] ∧ f.history[4]? = some (.issued receiver (poll q)) ∧
  f.mem.cell (flag q) = .of .nat q.count
/-- At return the selected two bytes come from the owner in the actual data
bank. Every physical cell other than those two bytes and the signal is framed. -/
theorem complete_call (q : Call) (w : CellWrites) (s : DistState) :
    ∃ f, Completed q w s f ∧ (∀ i : Fin 2, f.mem.cell (byte q 1 i) = s.cell (byte q 0 i)) ∧
      ∀ p, p ≠ flag q → p ≠ byte q 1 0 → p ≠ byte q 1 1 → f.mem.cell p = s.cell p := by
  obtain ⟨tail,done_⟩ := retires q w s
  have rr := append (begin_call q w s) (.cons (copy_step q w s) (append (acquire q w s) tail))
  exact ⟨terminal q w s,⟨rr,done_,rfl,rfl,flag_value q w s⟩,physical_readback q w s⟩
def InputsAt (q : Call) (x : Fin 4 → Fin 2 → Byte) (s : DistState) :=
  ∀ (r : Fin 4) (i : Fin 2), s.cell (byte q r (r.val*2+i.val)) = byteCell (x r i)

/-- The signed S7 cells are computed from this call's actual owner bank. The
pinned host stages its reference tensor into just the first data bank. -/
theorem selected_s7 (q : Call) (w : CellWrites) (s : DistState) (x : Fin 4 → Fin 2 → Byte)
    (inputs : InputsAt q x s) :
    ∃ f, Completed q w s f ∧ ∀ i : Fin 2,
      ((f.mem.cell (byte q 1 i)).readAs .int).map (fun z => (z:ℝ)) =
        some (allGather (tensor x) 1 (finProdFinEquiv ((0:Fin 4),i),())) := by
  obtain ⟨f,done_,copied,_⟩ := complete_call q w s
  refine ⟨f,done_,?_⟩
  intro i
  have src : s.cell (byte q 0 i) = byteCell (x 0 i) := by simpa using inputs (0 : Fin 4) i
  rw [copied i,src,allGather_apply]
  rfl
#axiomsClean source_events
#axiomsClean stale_blocks
#axiomsClean complete_call
#axiomsClean selected_s7
#print_trust_assumptions complete_call
end
end VeriTile.Bench.T03.HostRounds
