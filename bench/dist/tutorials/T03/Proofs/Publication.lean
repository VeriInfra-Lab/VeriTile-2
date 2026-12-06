import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.dist.tutorials.T03.Contract
import bench.dist.tutorials.T03.Proofs.Waiting

namespace VeriTile.Bench.T03.Publication
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open private collectEvents typedState typedArgs from bench.dist.tutorials.T03.Kernels
open private peerWait expected from bench.dist.tutorials.T03.Proofs.Waiting
open private deliverMemory bumpMem from VeriTile.Dist.Exec
noncomputable section

def sender : Agent := .cta ⟨0,[1]⟩
def receiver : Agent := Waiting.laneActor 1 0
def publish : Bump := ⟨.word (signalAt 1 0),.set,11,.shmem .release⟩
def engine : Bump := ⟨.delivered sender,.add,1,.shmem .release⟩
/-- Both variants snapshot the same two source bytes at the blocking put.
Only the original attaches the peer flag to delivery. -/
def transfer (combined : Bool) : Transfer :=
  ⟨[byteAt 0 0,byteAt 0 1],[byteAt 1 0,byteAt 1 1],Bool.false,
    some (if combined then publish else engine)⟩
def issue (combined : Bool) : Emission := ⟨sender,.initiate (transfer combined),.noValue⟩
def notify : Emission := ⟨sender,.bump publish,.noValue⟩
def poll : Emission := ⟨receiver,.wait (.word (signalAt 1 0)) .eq 11 (.shmem .acquire),.noValue⟩

set_option linter.unusedVariables false in
/-- The two communication calls substituted for the sender's single put-signal.
The same typed signature, ABI, PE and two-byte range as the original are used. -/
private def separated (symm_ptr symm_flag : RegionName) (WORLD_SIZE : Nat) : Body :=
  with_triton_signature SourceCases.push1dSignature in triton {
    libshmem_device.putmem_block(tl.cast(symm_ptr, tl.pointer_type(tl.int8)) + 0 * bytes_per_rank,
      tl.cast(symm_ptr, tl.pointer_type(tl.int8)) + 0 * bytes_per_rank, bytes_per_rank, 1)
    libshmem_device.signal_op(symm_flag, signal_value, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }

/-- The sender is a whole CTA on the four-warp K3 launch. -/
private def senderArgs := { (typedArgs 0 1) with threadCount := 128 }

set_option maxRecDepth 24000 in
theorem source_events :
    collectEvents senderArgs (SourceCases.all_gather_push_1d_kernel "buf" "flag" 4).start
      (typedState 1) 4 = some [(issue Bool.true).event] ∧
    collectEvents senderArgs (separated "buf" "flag" 4).start (typedState 1) 6 =
      some [(issue Bool.false).event,notify.event] ∧
    (Waiting.stream 1 0).bind (·[1]?) = some (.mk poll.event none) := by
  exact ⟨by rfl',by rfl',by rfl'⟩

private def code (combined : Bool) (a : Agent) : List Emission :=
  if a = sender then if combined then [issue Bool.true] else [issue Bool.false,notify]
  else if a = receiver then [poll] else []

/-- Signed S4 communication projection of the two prepared source cuts. The
full SIMT entry/exit rendezvous and global K3/K4 launch are separate. -/
def launch (combined : Bool) (w : CellWrites) : Launch Nat where
  program a := ⟨fun _ => ⟨a,some,fun _ => ∅,fun _ => ∅⟩, fun pc _ =>
    match (code combined a)[pc]? with
    | some x => .emitGroup x [] (fun _ => pc+1)
    | none => .finish⟩
  start a := if a = sender ∨ a = receiver then some 0 else none
  symm := fun _ => Bool.true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

private def opening (s : Config Nat) (a : Agent) (x : Emission) (pc : Nat) : Config Nat :=
  {s with history := s.history ++ [.segment a ∅ ∅], pc := Function.update s.pc a (some (.waiting x [] (fun _ => pc+1)))}
private def fired (s : Config Nat) (a : Agent) (x : Emission) (pc : Nat) (m : DistState) (p : List Outstanding) : Config Nat :=
  {s with mem := m, pending := p, history := (opening s a x pc).history ++ [.issued a x],
          pc := Function.update (opening s a x pc).pc a (some (.ready (pc+1)))}

private theorem turn {d w} {s : Config Nat} {a x pc m p ret}
    (ready : s.pc a = some (.ready pc)) (atPC : (code d a)[pc]? = some x)
    (owns : x.actor.within a) (access : x.event.AccessibleBy (launch d w).symm x.actor)
    (free : ∀ k b mode, (k,b,mode) ∈ x.event.accesses → ¬ InFlight (opening s a x pc).trace b)
    (ordered : ¬ PendingFence (opening s a x pc).toMachine x)
    (make : Fire (launch d w) (opening s a x pc).toMachine x m p ret) :
    Run (launch d w) s [.agent a,.agent a] (fired s a x pc m p) := by
  refine .cons (t := opening s a x pc) ?_ (.cons ?_ (.nil _))
  · have h := step.segment (l := launch d w) (s := s) (a := a) (pc := pc) ready rfl rfl
      (by simp [launch]) rfl
    simpa [launch,atPC,opening,Next.cursor] using h
  · exact .fire (h := x) (t := []) (k := fun _ => pc+1) (values := [ret])
      (by simp [opening]) (by simpa using owns) (.cons access free ordered make (.nil _))


private def ticket (c : Bool) (s : DistState) : Outstanding :=
  ⟨sender,transfer c,1,some [s.cell (byteAt 0 0),s.cell (byteAt 0 1)]⟩
private def issued (c : Bool) (w : CellWrites) (s : DistState) :=
  fired ((launch c w).initial s) sender (issue c) 0 s [ticket c s]
private def announced (w : CellWrites) (s : DistState) :=
  fired (issued Bool.false w s) sender notify 1 (w.put s (signalAt 1 0) (.of .nat 11)) [ticket Bool.false s]
private def returned (b : Config Nat) :=
  fired b receiver poll 0 b.mem b.pending

private theorem put_turn (c : Bool) (w : CellWrites) (s : DistState) :
    Run (launch c w) ((launch c w).initial s) [.agent sender,.agent sender] (issued c w s) := by
  apply turn
  · simp [Launch.initial,launch]
  · cases c <;> rfl
  · rfl
  · rintro k p m h
    simp [issue,transfer,Event.accesses] at h
    rcases h with h|h <;> rcases h with ⟨rfl,rfl,rfl⟩ <;> exact ⟨trivial,Or.inl rfl⟩
  · simp [opening,Launch.initial,Machine.trace,Occurrence.event?,InFlight,Transfer.pending]
  · simp [PendingFence,opening,Launch.initial]
  · exact Fire.initiate _ _ rfl

private theorem flagFree (tr : Trace)
    (only : ∀ a t, (a,Event.initiate t) ∈ tr → signalAt 1 0 ∉ t.dst) : ¬ InFlight tr (signalAt 1 0) := by
  rintro ⟨t,pos,mem⟩
  have none : tr.countP (fun z => z.2 = .initiate t) = 0 :=
    List.countP_eq_zero.mpr fun ⟨a,e⟩ hz isT => by
      have same : e = .initiate t := by simpa using isT
      subst e; exact only _ _ hz mem
  simp [Transfer.pending,none] at pos

private theorem announce_turn (w : CellWrites) (s : DistState) :
    Run (launch Bool.false w) (issued Bool.false w s) [.agent sender,.agent sender] (announced w s) := by
  apply turn
  · simp [issued,fired]
  · rfl
  · rfl
  · rintro k p m h
    change (k,p,m) ∈ [(_,signalAt 1 0,_)] at h
    simp only [List.mem_singleton,Prod.mk.injEq] at h
    rw [h.2.1]
    exact ⟨trivial,Or.inr rfl⟩
  · rintro k p m h; change (k,p,m) ∈ [(_,signalAt 1 0,_)] at h
    simp only [List.mem_singleton,Prod.mk.injEq] at h
    rw [h.2.1]
    apply flagFree; intro a t mem
    simp [opening,issued,fired,Launch.initial,Machine.trace,Occurrence.event?,issue] at mem
    obtain ⟨_,rfl⟩ := mem
    decide
  · rintro (⟨o,mem,i,mode,b,p,r,_,_,_,atFence,rest⟩ | ⟨⟨_, _, ev⟩, _⟩)
    have notFence : ∀ (j : Nat), ((opening (issued Bool.false w s) sender notify 1).history[j]? >>= Occurrence.event?) ≠
        some (notify.actor,Event.fence (.shmem mode)) := by
      intro j
      cases j with
      | zero => simp [opening,issued,fired,Launch.initial,Occurrence.event?]
      | succ j => cases j with
        | zero => simp [opening,issued,fired,Launch.initial,Occurrence.event?,issue]
        | succ j => cases j <;> simp [opening,issued,fired,Launch.initial,Occurrence.event?]
    exact notFence i atFence
    all_goals first | (cases ev; done) | (simp_all; done)
  · exact Fire.bump _ _ 0 (by intro h; cases h)

private theorem poll_turn (c : Bool) (w : CellWrites) (b : Config Nat)
    (ready : b.pc receiver = some (.ready 0))
    (read : (b.mem.cell (signalAt 1 0)).readAs .nat = some 11)
    (clear : ¬ InFlight b.trace (signalAt 1 0)) :
    Run (launch c w) b [.agent receiver,.agent receiver] (returned b) := by
  apply turn
  · exact ready
  · cases c <;> rfl
  · rfl
  · rintro k p m h; change (k,p,m) ∈ [(_,signalAt 1 0,_)] at h
    simp only [List.mem_singleton,Prod.mk.injEq] at h
    rw [h.2.1]
    exact ⟨trivial,Or.inl rfl⟩
  · rintro k p m h; change (k,p,m) ∈ [(_,signalAt 1 0,_)] at h
    simp only [List.mem_singleton,Prod.mk.injEq] at h
    rw [h.2.1]
    simpa [opening,Machine.trace,Occurrence.event?] using clear
  · simp [PendingFence,poll]
  · exact Fire.wait _ _ _ _ _ 11 read rfl

private def deliveredState (c : Bool) (w : CellWrites) (s : DistState) (b : Config Nat) : Config Nat :=
  {b with
   mem := deliverMemory w b.toMachine (ticket c s) (if c then publish else engine) 0
   pending := []
   history := b.history ++ [.delivered sender (transfer c) 1]}

private theorem delivery (c : Bool) (w : CellWrites) (s : DistState) (b : Config Nat)
    (pending : b.pending = [ticket c s])
    (count : c = Bool.false → b.count? (launch c w).initialCount (.delivered sender) = some 0) :
    step (launch c w) b (.delivery 1) (deliveredState c w s b) := by
  apply step.deliver (pre := []) (post := []) (o := ticket c s) (old := 0)
  · exact pending
  · rfl
  · cases c with
    | «false» => intro _; exact count rfl
    | «true» => intro h; cases h
  · simp
  · cases c <;> simp [ticket,transfer,publish,engine,signalAt,byteAt]
  · intro k p m h
    cases c <;> simp [ticket,transfer,publish,engine,Event.accesses,Bump.accesses] at h
    all_goals first
      | rcases h with h|h|h <;> rcases h with ⟨rfl,rfl,rfl⟩ <;> exact ⟨trivial,Or.inr rfl⟩
      | rcases h with h|h <;> rcases h with ⟨rfl,rfl,rfl⟩ <;> exact ⟨trivial,Or.inr rfl⟩
  · simp

private theorem append {l : Launch Nat} {s m t : Config Nat} {xs ys : Schedule}
    (first : Run l s xs m) (second : Run l m ys t) : Run l s (xs++ys) t := by
  induction first with
  | nil => exact second
  | cons one _ ih => exact .cons one (ih second)

private theorem wait_blocked_before_delivery (w : CellWrites) (s : DistState)
    (start : (s.cell (signalAt 1 0)).readAs .nat = some 0) :
    ¬ ∃ m p v, Fire (launch Bool.true w) (issued Bool.true w s).toMachine poll m p v := by
  rintro ⟨m,p,v,f⟩
  cases f with
  | wait _ _ _ _ _ old read enabled =>
    change (s.cell (signalAt 1 0)).readAs .nat = some old at read
    have h : (0 : Nat) = old := Option.some.inj (start.symm.trans read)
    change old = 11 at enabled
    omega

set_option maxHeartbeats 2000000 in
/-- A separate SET permits the actual EQ11 acquire while both remote bytes
are still old. A later legal engine step copies the sender's two saved bytes.
The stale cells are state observations, not permitted in-flight S4 loads. -/
theorem unordered_publication (w : CellWrites) (s : DistState) :
    ∃ mid after_, Run (launch Bool.false w) ((launch Bool.false w).initial s)
      [.agent sender,.agent sender,.agent sender,.agent sender,.agent receiver,.agent receiver] mid ∧
      mid.trace = [(sender,(issue Bool.false).event),(sender,notify.event),(receiver,poll.event)] ∧
      mid.mem.cell (signalAt 1 0) = .of .nat 11 ∧
      mid.mem.cell (byteAt 1 0) = s.cell (byteAt 1 0) ∧ mid.mem.cell (byteAt 1 1) = s.cell (byteAt 1 1) ∧
      InFlight mid.trace (byteAt 1 0) ∧ step (launch Bool.false w) mid (.delivery 1) after_ ∧
      after_.mem.cell (byteAt 1 0) = s.cell (byteAt 0 0) ∧ after_.mem.cell (byteAt 1 1) = s.cell (byteAt 0 1) := by
  let ready := announced w s
  let mid := returned ready
  have r := poll_turn Bool.false w ready
    (by simp [ready,announced,issued,fired,opening,Launch.initial,launch,receiver,sender,Waiting.laneActor,Waiting.cta])
    (by simp [ready,announced,fired,w.read_same])
    (by apply flagFree; intro a t mem
        simp [ready,announced,issued,fired,opening,Launch.initial,Machine.trace,Occurrence.event?,issue,notify] at mem
        obtain ⟨_,rfl⟩ := mem; decide)
  have d := delivery Bool.false w s mid rfl (by intro _; rfl')
  refine ⟨mid,_,append (append (put_turn Bool.false w s) (announce_turn w s)) r,rfl,w.read_same _ _ _,?_,?_,?_,d,?_,?_⟩
  · exact w.read_other _ _ _ _ (by decide)
  · exact w.read_other _ _ _ _ (by decide)
  · refine ⟨transfer Bool.false,?_,by decide⟩
    change 0 < (transfer Bool.false).pending [(sender,(issue Bool.false).event),(sender,notify.event),(receiver,poll.event)]
    decide
  · simp [deliveredState,deliverMemory,ticket,transfer,engine,bumpMem,w.read_same,w.read_other,byteAt]
  · simp [deliveredState,deliverMemory,ticket,transfer,engine,bumpMem,w.read_same,byteAt]

set_option maxHeartbeats 2000000 in
/-- In the original put-signal, the receiver cannot retire its acquire from an initial
zero after issue. Delivery publishes both bytes and the signal in one S4
step. The EQ11 acquire really returns in the very next receiver turn. -/
theorem ordered_publication (w : CellWrites) (s : DistState)
    (start : (s.cell (signalAt 1 0)).readAs .nat = some 0) :
    ∃ pre final, Run (launch Bool.true w) ((launch Bool.true w).initial s) [.agent sender,.agent sender] pre ∧
      (¬ ∃ m p v, Fire (launch Bool.true w) pre.toMachine poll m p v) ∧
      Run (launch Bool.true w) pre [.delivery 1,.agent receiver,.agent receiver] final ∧
      final.history.getLast? = some (.issued receiver poll) ∧
      final.mem.cell (signalAt 1 0) = .of .nat 11 ∧
      final.mem.cell (byteAt 1 0) = s.cell (byteAt 0 0) ∧ final.mem.cell (byteAt 1 1) = s.cell (byteAt 0 1) := by
  let pre := issued Bool.true w s
  let done_ := deliveredState Bool.true w s pre
  have d := delivery Bool.true w s pre rfl (by intro h; cases h)
  have flag : done_.mem.cell (signalAt 1 0) = .of .nat 11 := w.read_same _ _ _
  have r := poll_turn Bool.true w done_
    (by simp [done_,pre,deliveredState,issued,fired,opening,Launch.initial,launch,receiver,sender,Waiting.laneActor,Waiting.cta])
    (by rw [flag]; rfl)
    (by apply flagFree; intro a t mem
        simp [done_,pre,deliveredState,issued,fired,opening,Launch.initial,Machine.trace,Occurrence.event?,issue] at mem
        obtain ⟨_,rfl⟩ := mem; decide)
  refine ⟨pre,returned done_,put_turn Bool.true w s,wait_blocked_before_delivery w s start,.cons d r,rfl,flag,?_,?_⟩
  · simp [returned,fired,done_,deliveredState,deliverMemory,ticket,transfer,publish,bumpMem,w.read_same,w.read_other,byteAt,signalAt]
  · simp [returned,fired,done_,deliveredState,deliverMemory,ticket,transfer,publish,bumpMem,w.read_same,w.read_other,byteAt,signalAt]

#axiomsClean source_events
#axiomsClean ordered_publication
#axiomsClean unordered_publication
#print_trust_assumptions ordered_publication
#print_trust_assumptions unordered_publication
end
end VeriTile.Bench.T03.Publication
