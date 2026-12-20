import bench.dist.tutorials.T03.Contract
import bench.dist.tutorials.T03.Kernels
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Staging.Dist.TritonDistProgram
import bench.dist.tutorials.T02.Correct
/-! A two-hop execution from the verbatim K4 source. Both participating
CTAs use the source frontend's whole-CTA projection with 1,024 threads. -/
namespace VeriTile.Bench.T03.Relay
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open private typedArgs typedState from bench.dist.tutorials.T03.Kernels
noncomputable section
private def cta (r pid : Nat) : Cta := ⟨r,[pid]⟩
def incoming : Agent := .cta (cta 2 0)
def forwarding : Agent := .cta (cta 0 3)
def acquiring : Agent := .thread (cta 0 3) 0 0
def flag (r : Nat) := signalAt r 2
private def payloadSlice (r : Nat) := [byteAt r 4,byteAt r 5]
def put (src dest : Nat) (nbi : Bool) : Transfer :=
  ⟨payloadSlice src,payloadSlice dest,nbi,some ⟨.word (flag dest),.set,11,.shmem .release⟩⟩
def waitAt (r : Nat) : Event := .wait (.word (flag r)) .eq 11 (.shmem .acquire)
def pe0phase := Counter.phase (cta 0 3) 0
def arrival : Event := .bump ⟨pe0phase,.add,1,.atomic .cta .release⟩
def barrier : Event := .wait pe0phase .ge 1 (.atomic .cta .acquire)
private def argv (r p : Nat) := { (typedArgs r p) with threadCount := 1024 }
private def entryState (r p : Nat) := (typedState p).setReg "rank" .int [] (Tile.scalar (r : Int))
def emission (a : Agent) (event : Event) : Emission := ⟨a,event,.noValue⟩
set_option maxRecDepth 32000
set_option maxHeartbeats 2000000
abbrev PC := Frontend.TritonDist.Cursor
private def prog (a : Agent) := agentProgram {argv a.rankOf 0 with agent := a}
private def body := SourceCases.all_gather_push_2d_kernel "buf" "flag" 2 4
/-- Two participating CTAs use the unmodified typed K4 body and the native
frontend scheduler. The other CTAs are outside this finite experiment. -/
def native : Launch PC where
  program := prog
  start a := if a = incoming ∨ a = forwarding then some body.start else none
  symm := fun _ => Bool.true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun counter => if counter = pe0phase then some [forwarding] else none
  cells := VeriTile.Bench.T02.RouteB.Example.writer
/-- PE2 owns signed bytes -7 and 42. Flags start at zero; all other
byte addresses start at five. -/
def memory : DistState where
  numRanks := 4
  context a := ((DistState.single (entryState a.rankOf 0)).context a)
  cell p := if p = byteAt 2 4 then .of .int (-7) else if p = byteAt 2 5 then .of .int 42
    else if p.region = "flag" then .of .nat 0 else .of .int 5
private def startState := native.initial memory
private def sourceStart := body.start
private def scalarOp : Op d sh → Bool
  | .constBool _ | .constNat _ | .constInt _ | .ref .. | .programId _ | .ptrBase _ | .arange _ => Bool.true
  | .boolNot a | .full _ a | .castNatToInt a | .castIntToNat a => scalarOp a
  | .eq _ _ a b | .ne _ _ a b | .le _ _ a b | .ge _ _ a b | .gt _ _ a b | .boolAnd _ a b | .boolOr _ a b
  | .ptrAdd _ a b | .add _ _ a b | .sub _ _ a b | .mul _ _ a b
  | .natRequire a b | .intRequire a b
  | .floorDiv _ _ a b | .lt _ _ a b | .mod _ _ a b => scalarOp a && scalarOp b
  | .where cta a b => scalarOp cta && scalarOp a && scalarOp b
  | _ => Bool.false

private def scalarStmt : Stmt → Bool
  | .assign _ _ _ op => scalarOp op
  | _ => Bool.false
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram
private theorem opLocal (o : Op d sh) (chk : scalarOp o = Bool.true) (b : BlockState) :
  opReads o b = ∅ := by fun_induction scalarOp <;> simp_all [opReads]
private theorem stmtLocal (code : List Stmt) (chk : code.all scalarStmt = Bool.true) :
    ∀ b, stmtsFoot code b = (∅,∅) := by
  induction code with
  | nil => simp [stmtsFoot]
  | cons h t ih =>
    simp only [List.all_cons,Bool.and_eq_true] at chk
    have lead (s : BlockState) : stmtFoot h s = (∅,∅) := by
      cases h <;> simp_all [scalarStmt,stmtFoot,opLocal]
    intro b; rw [stmtsFoot,lead]
    cases stepStmt h b <;> simp [ih chk.2,Foot.seq]

private def actorArgs (ct : Cta) := { argv ct.rank 0 with agent := Agent.cta ct }
private def parked (s : Config PC) (ct : Cta) (cut : CutResult) (g : SiteGroup) (k : PC) : Config PC :=
  let a := Agent.cta ct
  { s with
    mem := s.mem.setView a cut.evaluated.state
    history := s.history ++ [.segment a ∅ ∅]
    pc := Function.update s.pc a (some (.waiting (g.head.emission a) [] (k.resume g))) }

private theorem park {s : Config PC} {ct : Cta} {pc : PC} {cut : CutResult} {g : SiteGroup} {k : PC}
    (geo : s.mem.numRanks = 4) (valid : pc.invalid = Bool.false) (noRet : pc.returned = none)
    (here : s.pc (.cta ct) = some (.ready pc))
    (prep : pc.prepare (actorArgs ct) (s.mem.view (.cta ct)) = some cut)
    (localOnly : cut.evaluated.code.all scalarStmt = Bool.true)
    (next : cut.next = some (g,k)) (single : g.tail = []) :
    step native s (.agent (.cta ct)) (parked s ct cut g k) ∧
    ∀ p, (parked s ct cut g k).mem.cell p = s.mem.cell p := by
  let args := actorArgs ct
  have pp : prepareIn args pc s.mem = some cut := by
    have ag : args.agent.cta?.isSome = Bool.true := rfl
    have rn : s.mem.numRanks = args.numRanks := geo
    simp only [prepareIn,ag,rn,guard,ite_true,bind,pure,Option.bind_some]
    exact prep
  have ent : enterDist args pc s.mem = some s.mem := by simp [enterDist,noRet]
  have hin : pc.enter (s.mem.view (.cta ct)) = some (s.mem.view (.cta ct)) := by simp [Cursor.enter,noRet,valid]
  have codeRun := Cursor.prepare_code_runs prep hin
  let source := Segment.ofStmts (.cta ct) cut.evaluated.code
  let seg := (native.program (.cta ct)).segment pc
  let m := s.mem.setView (.cta ct) cut.evaluated.state
  have run : source.run s.mem = some m := by rw [Segment.ofStmts_run_view,codeRun]; rfl
  have noPhys := stmtLocal _ localOnly
  have rd : source.reads s.mem = ∅ := by ext; simp [source,Segment.ofStmts,noPhys]
  have wr : source.writes s.mem = ∅ := by ext; simp [source,Segment.ofStmts,noPhys]
  have actual : seg.run s.mem = some m := by
    change ((agentProgram args).segment pc).run s.mem = _
    simpa only [agentProgram,pp,ent,Option.bind_some,bind,pure] using run
  have rd' : seg.reads s.mem = ∅ := by
    change ((agentProgram args).segment pc).reads s.mem = _; simpa only [agentProgram,pp,ent] using rd
  have wr' : seg.writes s.mem = ∅ := by
    change ((agentProgram args).segment pc).writes s.mem = _; simpa only [agentProgram,pp,ent] using wr
  have nx : (native.program (.cta ct)).next pc s.mem =
        .emitGroup (g.head.emission (.cta ct)) [] (k.resume g) := by
    change (agentProgram args).next pc s.mem = _
    have who : args.agent = .cta ct := rfl
    simp [agentProgram,pp,next,single,who]
  have step := step.segment (l := native) (s := s) (a := .cta ct) (pc := pc) (seg := seg) here rfl (by rfl)
     (by intro p hp; rw [rd',wr'] at hp; exact False.elim (hp.elim id id)) actual
  constructor
  · simpa only [rd',wr',nx,Next.cursor,parked,m] using step
  · intro p; apply (Segment.ofStmts_footprintSound ct cut.evaluated.code).frame _ _ run p
    change p ∉ source.writes s.mem; rw [wr]; exact id

open private deliverMemory from VeriTile.Dist.Exec

private def acted (s : Config PC) (a : Agent) (x : Emission) (continuation : List (Option MemCell) → PC)
    (v : Option MemCell) (m : DistState) (out : List Outstanding) : Config PC :=
  {s with
    mem := m
    pending := out
    history := s.history ++ [.issued a x]
    pc := Function.update s.pc a (some (.ready (continuation [v])))}

private theorem fire {s : Config PC} {a x k v m out}
    (here : s.pc a = some (.waiting x [] k)) (owns : x.actor.within a)
    (access : x.event.AccessibleBy native.symm x.actor)
    (free : ∀ k p mode, (k,p,mode) ∈ x.event.accesses → ¬ InFlight s.trace p)
    (unfenced : ¬ PendingFence s.toMachine x) (emits : Fire native s.toMachine x m out v) :
    step native s (.agent a) (acted s a x k v m out) := by
  exact .fire (h := x) (t := []) (k := k) (values := [v]) here (by simpa using owns)
    (.cons access free unfenced emits (.nil _))

private def arrived (s : Config PC) (o : Outstanding) (b : Bump) : Config PC :=
  {s with mem := deliverMemory native.cells s.toMachine o b 0
          pending := [], history := s.history ++ [.delivered o.owner o.transfer o.start]}

private def firstPut := put 2 0 Bool.true
private def relayPut := put 0 1 Bool.false
private def packet1 : Outstanding := ⟨incoming,firstPut,1,none⟩
private def packet2 (s : Config PC) : Outstanding :=
  ⟨forwarding,relayPut,10,some [s.mem.cell (byteAt 0 4),s.mem.cell (byteAt 0 5)]⟩
private def incomingSignal : Bump := ⟨.word (flag 0),.set,11,.shmem .release⟩
private def relaySignal : Bump := ⟨.word (flag 1),.set,11,.shmem .release⟩

private def incomingCta := cta 2 0
private def relayCta := cta 0 3

private structure Site where
  cut : CutResult
  group : SiteGroup
  rest : PC
private def select (ct : Cta) (pc : PC) (s : Config PC) : Option Site := do
  let cut ← pc.prepare (actorArgs ct) (s.mem.view (.cta ct))
  let (g,k) ← cut.next
  return ⟨cut,g,k⟩

private def incomingSite := (select incomingCta sourceStart startState).get (by rfl')
private def readyIncoming := parked startState incomingCta incomingSite.cut incomingSite.group incomingSite.rest
private def pendingIncoming := acted readyIncoming incoming (emission incoming (.initiate firstPut)) (incomingSite.rest.resume incomingSite.group) none readyIncoming.mem [packet1]
private def incomingDelivered := arrived pendingIncoming packet1 incomingSignal

private def acquireSite := (select relayCta sourceStart incomingDelivered).get (by rfl')
private def readyAcquire := parked incomingDelivered relayCta acquireSite.cut acquireSite.group acquireSite.rest
private def acquired := acted readyAcquire forwarding (emission acquiring (waitAt 0)) (acquireSite.rest.resume acquireSite.group) (some (.of .nat 11)) readyAcquire.mem []
private def afterAcquire := acquireSite.rest.resume acquireSite.group [some (.of .nat 11)]
private def arrivalSite := (select relayCta afterAcquire acquired).get (by rfl')
private def readyArrival := parked acquired relayCta arrivalSite.cut arrivalSite.group arrivalSite.rest
private def arrivedAtBarrier := acted readyArrival forwarding (emission forwarding arrival) (arrivalSite.rest.resume arrivalSite.group) none readyArrival.mem []
private def afterArrival := arrivalSite.rest.resume arrivalSite.group [none]
private def barrierSite := (select relayCta afterArrival arrivedAtBarrier).get (by rfl')
private def readyBarrier := parked arrivedAtBarrier relayCta barrierSite.cut barrierSite.group barrierSite.rest
private def barrierReturned := acted readyBarrier forwarding (emission forwarding barrier) (barrierSite.rest.resume barrierSite.group) none readyBarrier.mem []
private def afterBarrier := barrierSite.rest.resume barrierSite.group [none]
private def sendSite := (select relayCta afterBarrier barrierReturned).get (by rfl')
private def readySend := parked barrierReturned relayCta sendSite.cut sendSite.group sendSite.rest
private def pendingRelay := acted readySend forwarding (emission forwarding (.initiate relayPut)) (sendSite.rest.resume sendSite.group)
  none readySend.mem [packet2 readySend]
private def relayDelivered := arrived pendingRelay (packet2 readySend) relaySignal

private theorem prepareIncoming : step native startState (.agent incoming) readyIncoming ∧ ∀ p, readyIncoming.mem.cell p = startState.mem.cell p := by
  apply park (pc := sourceStart) <;> rfl'
private theorem prepareAcquire : step native incomingDelivered (.agent forwarding) readyAcquire ∧ ∀ p, readyAcquire.mem.cell p = incomingDelivered.mem.cell p := by
  apply park (pc := sourceStart) <;> rfl'
private theorem prepareArrival : step native acquired (.agent forwarding) readyArrival ∧ ∀ p, readyArrival.mem.cell p = acquired.mem.cell p := by
  apply park (pc := afterAcquire) <;> rfl'
private theorem prepareBarrier : step native arrivedAtBarrier (.agent forwarding) readyBarrier ∧ ∀ p, readyBarrier.mem.cell p = arrivedAtBarrier.mem.cell p := by
  apply park (pc := afterArrival) <;> rfl'
private theorem prepareSend : step native barrierReturned (.agent forwarding) readySend ∧ ∀ p, readySend.mem.cell p = barrierReturned.mem.cell p := by
  apply park (pc := afterBarrier) <;> rfl'
private theorem issueIncoming : step native readyIncoming (.agent incoming) pendingIncoming := by
  apply fire
  · change Function.update startState.pc incoming _ incoming = _; rw [Function.update_self]; rfl'
  · rfl
  · simp [emission,firstPut,put,Event.AccessibleBy,Event.accesses]
  · simp [emission,firstPut,put,Event.accesses]
  · simp [PendingFence,readyIncoming,parked,startState,Launch.initial]
  · exact Fire.initiate _ _ rfl

private theorem incoming_delivers : step native pendingIncoming (.delivery 1) incomingDelivered := by
  apply step.deliver (pre := []) (post := []) (o := packet1) (old := 0)
  · rfl
  · rfl
  · intro h; cases h
  · simp
  · intro p h; change Counter.word (flag 0) = .word p at h; cases h; decide
  · intro k p m h
    simp [packet1,firstPut,put,payloadSlice,Event.accesses,Bump.accesses] at h
    rcases h with h|h|h|h|h <;> rcases h with ⟨rfl,rfl,rfl⟩ <;>
      exact ⟨trivial,by first | exact Or.inl rfl | exact Or.inr rfl⟩
  · simp

private theorem firstFlag : incomingDelivered.mem.cell (flag 0) = .of .nat 11 := DistState.cell_putCell _ _ _
private theorem incoming_bytes :
    incomingDelivered.mem.cell (byteAt 0 4) = memory.cell (byteAt 2 4) ∧
    incomingDelivered.mem.cell (byteAt 0 5) = memory.cell (byteAt 2 5) := by
  have fr (p : Addr) : pendingIncoming.mem.cell p = memory.cell p := prepareIncoming.2 p
  constructor
  · change (((pendingIncoming.mem.putCell (byteAt 0 4) (pendingIncoming.mem.cell (byteAt 2 4))).putCell (byteAt 0 5)
        (pendingIncoming.mem.cell (byteAt 2 5))).putCell (flag 0) _).cell _ = _
    rw [DistState.cell_putCell_ne _ (by decide),DistState.cell_putCell_ne _ (by decide),DistState.cell_putCell,fr]
  · change (((pendingIncoming.mem.putCell (byteAt 0 4) (pendingIncoming.mem.cell (byteAt 2 4))).putCell (byteAt 0 5)
        (pendingIncoming.mem.cell (byteAt 2 5))).putCell (flag 0) _).cell _ = _
    rw [DistState.cell_putCell_ne _ (by decide),DistState.cell_putCell,fr]

private def beforePoll : Trace := [(incoming,.initiate firstPut),(incoming,.complete firstPut)]
private def beforeSend : Trace := beforePoll ++ [(acquiring,waitAt 0),(forwarding,arrival),(forwarding,barrier)]
private theorem noFlight {p : Addr} (tr : Trace) (shape : tr = beforePoll ∨ tr = beforeSend) : ¬ InFlight tr p := by
  rintro ⟨t,pos,mem⟩
  rcases shape with rfl|rfl <;> by_cases eq : firstPut = t <;>
    simp [beforeSend,beforePoll,arrival,barrier,waitAt,Transfer.pending,eq] at pos

private theorem wait1 : step native readyAcquire (.agent forwarding) acquired := by
  apply fire
  · change Function.update incomingDelivered.pc forwarding _ forwarding = _; rw [Function.update_self]; rfl'
  · rfl
  · rintro k p m h
    change (k,p,m) ∈ [(_,flag 0,_)] at h
    simp only [List.mem_singleton,Prod.mk.injEq] at h; rw [h.2.1]; exact ⟨trivial,Or.inl rfl⟩
  · intro _ p _ _; apply noFlight _ (Or.inl (by rfl'))
  · simp [PendingFence,readyAcquire,parked,incomingDelivered,arrived]
  · apply Fire.wait acquiring (.word (flag 0)) .eq 11 (.shmem .acquire) 11 _ rfl
    change (readyAcquire.mem.cell (flag 0)).readAs .nat = _
    rw [prepareAcquire.2,firstFlag]; rfl

private theorem local_arrive : step native readyArrival (.agent forwarding) arrivedAtBarrier := by
  apply fire
  · change Function.update acquired.pc forwarding _ forwarding = _; rw [Function.update_self]; rfl'
  · rfl
  · simp [emission,arrival,pe0phase,Event.AccessibleBy,Event.accesses,Bump.accesses]
  · simp [emission,arrival,pe0phase,Event.accesses,Bump.accesses]
  · simp [PendingFence,readyArrival,parked,acquired,acted]
  · exact Fire.bump _ _ 0 (by intro _; rfl')

private theorem local_barrier : step native readyBarrier (.agent forwarding) barrierReturned := by
  apply fire
  · change Function.update arrivedAtBarrier.pc forwarding _ forwarding = _; rw [Function.update_self]; rfl'
  · rfl
  · simp [emission,barrier,pe0phase,Event.AccessibleBy,Event.accesses]
  · simp [emission,barrier,pe0phase,Event.accesses]
  · simp [PendingFence,readyBarrier,parked,arrivedAtBarrier,acted]
  · exact Fire.wait _ _ _ _ _ 1 (by rfl') (Nat.le_refl _)

private theorem issueRelay : step native readySend (.agent forwarding) pendingRelay := by
  apply fire
  · change Function.update barrierReturned.pc forwarding _ forwarding = _; rw [Function.update_self]; rfl'
  · rfl
  · rintro k p m h
    simp [emission,relayPut,put,payloadSlice,Event.accesses] at h
    rcases h with h|h <;> rcases h with ⟨rfl,rfl,rfl⟩ <;> exact ⟨trivial,Or.inl rfl⟩
  · intro _ p _ _; apply noFlight _ (Or.inr (by rfl'))
  · simp [PendingFence,readySend,parked,barrierReturned,acted]
  · exact Fire.initiate _ _ rfl

private theorem relay_delivers : step native pendingRelay (.delivery 10) relayDelivered := by
  apply step.deliver (pre := []) (post := []) (o := packet2 readySend) (old := 0)
  · rfl
  · rfl
  · intro h; cases h
  · simp
  · intro p h; change Counter.word (flag 1) = .word p at h; cases h; decide
  · intro k p m h
    simp [packet2,relayPut,put,payloadSlice,Event.accesses,Bump.accesses] at h
    rcases h with h|h|h <;> rcases h with ⟨rfl,rfl,rfl⟩ <;> exact ⟨trivial,Or.inr rfl⟩
  · simp

private theorem outgoing_snapshot (p : Addr) : readySend.mem.cell p = incomingDelivered.mem.cell p := by
  calc
   _ = barrierReturned.mem.cell p := prepareSend.2 p
   _ = arrivedAtBarrier.mem.cell p := prepareBarrier.2 p
   _ = acquired.mem.cell p := prepareArrival.2 p
   _ = incomingDelivered.mem.cell p := prepareAcquire.2 p

private theorem finalWords :
    relayDelivered.mem.cell (byteAt 1 4) = .of .int (-7) ∧ relayDelivered.mem.cell (byteAt 1 5) = .of .int 42 := by
  constructor
  · change (((pendingRelay.mem.putCell (byteAt 1 4) (readySend.mem.cell (byteAt 0 4))).putCell (byteAt 1 5)
           (readySend.mem.cell (byteAt 0 5))).putCell (flag 1) _).cell _ = _
    rw [DistState.cell_putCell_ne _ (by decide),DistState.cell_putCell_ne _ (by decide),DistState.cell_putCell,
      outgoing_snapshot,incoming_bytes.1]
    rfl
  · change (((pendingRelay.mem.putCell (byteAt 1 4) (readySend.mem.cell (byteAt 0 4))).putCell (byteAt 1 5)
           (readySend.mem.cell (byteAt 0 5))).putCell (flag 1) _).cell _ = _
    rw [DistState.cell_putCell_ne _ (by decide),DistState.cell_putCell,outgoing_snapshot,incoming_bytes.2]
    rfl

def nativeSchedule : Schedule := [.agent incoming,.agent incoming,.delivery 1,
  .agent forwarding,.agent forwarding,.agent forwarding,.agent forwarding,.agent forwarding,.agent forwarding,
  .agent forwarding,.agent forwarding,.delivery 10]

/-- On the typed, verbatim K4 root, rank 2 sends its full two-byte slice to
rank 0 by NBI. Rank 0's real thread-zero EQ11 and its whole-CTA GE1 return;
its blocking send snapshots precisely that slice. The second engine step
delivers both signed values (-7,42) to a third PE. One invocation includes
these two whole-CTA roles under the aggregate CTA barrier. This selected
path leaves the rest of the grid, default SIMT roster and arbitrary schedules
outside the statement. -/
theorem native_relay :
  ∃ f, Run native (native.initial memory) nativeSchedule f ∧
    f.history[2]? = some (.delivered incoming (put 2 0 Bool.true) 1) ∧
    f.history[4]? = some (.issued forwarding (emission acquiring (waitAt 0))) ∧
    f.history[6]? = some (.issued forwarding (emission forwarding arrival)) ∧
    f.history[8]? = some (.issued forwarding (emission forwarding barrier)) ∧
    f.history[10]? = some (.issued forwarding (emission forwarding (.initiate (put 0 1 Bool.false)))) ∧
    f.history[11]? = some (.delivered forwarding (put 0 1 Bool.false) 10) ∧
    f.mem.cell (flag 1) = .of .nat 11 ∧
    f.mem.cell (byteAt 1 4) = .of .int (-7) ∧ f.mem.cell (byteAt 1 5) = .of .int 42 := by
  refine ⟨relayDelivered,?_,by rfl',by rfl',by rfl',by rfl',by rfl',by rfl',DistState.cell_putCell _ _ _,finalWords⟩
  exact .cons prepareIncoming.1 (.cons issueIncoming (.cons incoming_delivers (.cons prepareAcquire.1 (.cons wait1
    (.cons prepareArrival.1 (.cons local_arrive (.cons prepareBarrier.1 (.cons local_barrier (.cons prepareSend.1
    (.cons issueRelay (.cons relay_delivers (.nil _))))))))))))

private def earlySite := (select relayCta sourceStart pendingIncoming).get (by rfl')
private def early := parked pendingIncoming relayCta earlySite.cut earlySite.group earlySite.rest

/-- Removing the incoming engine choice leaves the real forwarding cursor at
thread zero's disabled EQ11. Its byte is still in flight, the middle PE still
holds its old byte, and no forwarding-CTA step is possible at this cut. -/
theorem before_incoming_delivery :
    ∃ s, Run native (native.initial memory) [.agent incoming,.agent incoming,.agent forwarding] s ∧
      InFlight s.trace (byteAt 0 4) ∧ s.mem.cell (byteAt 0 4) = .of .int 5 ∧
      (s.mem.cell (flag 0)).readAs .nat = some 0 ∧ ¬ ∃ u, step native s (.agent forwarding) u := by
  have first : step native pendingIncoming (.agent forwarding) early ∧
      ∀ p, early.mem.cell p = pendingIncoming.mem.cell p := by apply park (pc := sourceStart) <;> rfl'
  have noFlag (p : Addr) (hp : p = flag 0) : ¬ InFlight early.trace p := by
    rintro ⟨t,pos,inside⟩
    change 0 < t.pending [(incoming,.initiate firstPut)] at pos
    by_cases same : firstPut = t
    · subst t; subst p; exact (by decide : flag 0 ∉ firstPut.dst) inside
    · simp [Transfer.pending,same] at pos
  have stale (p : Addr) : early.mem.cell p = memory.cell p := (first.2 p).trans (prepareIncoming.2 p)
  have read : (early.mem.cell (flag 0)).readAs .nat = some 0 := by rw [stale]; rfl
  have atPC : early.pc forwarding = some (.waiting (emission acquiring (waitAt 0)) [] (earlySite.rest.resume earlySite.group)) := by
    change Function.update pendingIncoming.pc forwarding _ forwarding = _; rw [Function.update_self]; rfl'
  refine ⟨early,.cons prepareIncoming.1 (.cons issueIncoming (.cons first.1 (.nil _))),?_,by rw [stale]; rfl,read,?_⟩
  · refine ⟨firstPut,?_,by decide⟩
    change 0 < firstPut.pending [(incoming,.initiate firstPut)]; decide
  · apply step_not_enabled_of_blocked atPC
    refine ⟨[],_,[],early.toMachine,[],rfl,.nil _,?_,?_,Or.inr ⟨_,_,_,_,0,rfl,rfl,read,by change (0 : Nat) ≠ 11; decide⟩⟩
    · intro k p m h
      change (k,p,m) ∈ [(_,flag 0,_)] at h
      simp only [List.mem_singleton,Prod.mk.injEq] at h; rw [h.2.1]; exact ⟨trivial,Or.inl rfl⟩
    · intro k p m h
      change (k,p,m) ∈ [(_,flag 0,_)] at h
      simp only [List.mem_singleton,Prod.mk.injEq] at h; exact noFlag _ h.2.1
#axiomsClean before_incoming_delivery

#axiomsClean native_relay
#print_trust_assumptions native_relay

end
end VeriTile.Bench.T03.Relay
