import bench.dist.tutorials.T01.Proofs.HostSignals

/-! Execute the consumer half of T01’s first queue round on the admitted physical host. -/
namespace VeriTile.Bench.T01.Fixed.Retirement
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Execution ConsumerOutput FirstHandoff HandoffExecution ConsumerHandoff
open private barrierCut afterStore ready prepared post cursor from bench.dist.tutorials.T01.Proofs.ConsumerOutput
open private prologueStmt prologue_empty from bench.dist.tutorials.T01.Proofs.Execution
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private appendOne from bench.dist.tutorials.T01.Proofs.HandoffExecution
private abbrev PC := VeriTile.Dist.Frontend.TritonDist.Cursor
private noncomputable abbrev l := hostLaunch .eq physicalWriter
private abbrev args := launchArgs .eq 2 1 16
set_option maxRecDepth 75000
set_option maxHeartbeats 1600000

private def arrived : Emission := ⟨consumer0,.bump ⟨.phase ⟨1,[16]⟩ 0,.add,1,.atomic .cta .release⟩,.noValue⟩
private def phaseWait : Emission := ⟨consumer0,.wait (.phase ⟨1,[16]⟩ 0) .ge 1 (.atomic .cta .acquire),.noValue⟩
private def shmemFence : Emission := ⟨consumer0,.fence (.shmem .release),.noValue⟩
private def sysFence : Emission := ⟨consumer0,.fence .plain,.noValue⟩
private def retire : Emission := ⟨consumer0,.bump ⟨.word peerSignal,.set,2,.atomic .sys .release⟩,.noValue⟩

private noncomputable def first := barrierCut.next.get (by rfl')
private noncomputable def resume := first.2.resume first.1
private theorem firstNext : (l.program consumer0).next cursor consumerMemory = .emitGroup arrived [] resume := by
  change (agentProgram args).next cursor consumerMemory = _
  have n : barrierCut.next = some first := by rfl'
  simp only [agentProgram,ready,Option.bind_some,n]
  rfl'

private theorem output_view : outputMemory.view consumer0 = afterStore := by
  have enter : cursor.enter (consumerMemory.view consumer0) = some (consumerMemory.view consumer0) := by rfl'
  have runs := Cursor.prepare_code_runs (pc := cursor) (args := args) (cut := barrierCut) prepared enter
  rw [post] at runs
  exact DistState.view_setView_after_stepStmts (c := ⟨1,[16]⟩) rfl _ _ runs

private structure Site where
  emitted : Emission
  next : PC
  state : BlockState

private noncomputable def site (pc : PC) (b : BlockState) : Option Site := do
  guard pc.returned.isNone
  let c ← pc.prepare args b
  guard (c.evaluated.code.all prologueStmt)
  let (g,k) ← c.next
  guard (g.tail.isEmpty && g.readLane.isNone)
  return ⟨g.head.emission consumer0,k,c.evaluated.state⟩

private theorem park_prepared (s : Config PC) (pc : PC) (cut : CutResult) (g : SiteGroup) (k : PC)
    (atPC : s.pc consumer0 = some (.ready pc)) (geometry : s.mem.numRanks = 2)
    (valid : pc.invalid = Bool.false) (hret : pc.returned = none)
    (hp' : pc.prepare args (s.mem.view consumer0) = some cut)
    (pureCode : cut.evaluated.code.all prologueStmt = Bool.true)
    (hnext : cut.next = some (g,k)) (tail : g.tail = []) :
    ∃ f, step l s (.agent consumer0) f ∧
      f.pc consumer0 = some (.waiting (g.head.emission consumer0) [] (k.resume g)) ∧
      f.mem.view consumer0 = cut.evaluated.state ∧ (∀ p, f.mem.cell p = s.mem.cell p) ∧
      f.mem.numRanks = 2 ∧ f.trace = s.trace := by
  have hin : pc.enter (s.mem.view consumer0) = some (s.mem.view consumer0) := by simp [Cursor.enter,hret,valid]
  have codeRun := Cursor.prepare_code_runs hp' hin
  have pp : prepareIn args pc s.mem = some cut := by
    have ag : args.agent.cta?.isSome = Bool.true := by rfl
    have geo : s.mem.numRanks = args.numRanks := geometry
    simp only [prepareIn,ag,geo,guard,ite_true,bind,pure,Option.bind_some]
    exact hp'
  have ent : enterDist args pc s.mem = some s.mem := by simp [enterDist,hret]
  let source := Segment.ofStmts consumer0 cut.evaluated.code
  let seg := (l.program consumer0).segment pc
  let m := s.mem.setView consumer0 cut.evaluated.state
  have run : source.run s.mem = some m := by rw [Segment.ofStmts_run_view,codeRun]; rfl
  have noPhys := prologue_empty _ pureCode
  have rd : source.reads s.mem = ∅ := by ext; simp [source,Segment.ofStmts,noPhys]
  have wr : source.writes s.mem = ∅ := by ext; simp [source,Segment.ofStmts,noPhys]
  have actual : seg.run s.mem = some m := by
    change ((agentProgram args).segment pc).run s.mem = _
    simpa only [agentProgram,pp,ent,Option.bind_some,bind,pure] using run
  have rd' : seg.reads s.mem = ∅ := by
    change ((agentProgram args).segment pc).reads s.mem = _
    simpa only [agentProgram,pp,ent] using rd
  have wr' : seg.writes s.mem = ∅ := by
    change ((agentProgram args).segment pc).writes s.mem = _
    simpa only [agentProgram,pp,ent] using wr
  have nx : (l.program consumer0).next pc s.mem = .emitGroup (g.head.emission consumer0) [] (k.resume g) := by
    change (agentProgram args).next pc s.mem = _
    have who : args.agent = consumer0 := rfl
    simp [agentProgram,pp,hnext,tail,who]
  have step := step.segment (l := l) (s := s) (a := consumer0) (pc := pc) (seg := seg) atPC rfl (by rfl)
    (by intro p hp; rw [rd',wr'] at hp; exact False.elim (hp.elim id id)) actual
  refine ⟨_,step,?_,DistState.view_setView_after_stepStmts (c := ⟨1,[16]⟩) rfl _ _ codeRun,?_,geometry,?_⟩
  · change Function.update s.pc consumer0 (((l.program consumer0).next pc s.mem).cursor) consumer0 = _
    rw [Function.update_self,nx]; rfl
  · intro p; apply (Segment.ofStmts_footprintSound ⟨1,[16]⟩ cut.evaluated.code).frame _ _ run p
    change p ∉ source.writes s.mem; rw [wr]; exact id
  · simp [Machine.trace,Occurrence.event?]

/-- Replay the real next cut with scalar-only code. This writes the actor's
local registers and frames every physical cell, including the output tile. -/
private theorem park {pc : PC} {b : BlockState} {v : Site} (s : Config PC)
    (valid : pc.invalid = Bool.false) (atPC : s.pc consumer0 = some (.ready pc)) (geometry : s.mem.numRanks = 2)
    (view : s.mem.view consumer0 = b) (hit : site pc b = some v) :
    ∃ f, step l s (.agent consumer0) f ∧ f.pc consumer0 = some (.waiting v.emitted [] (fun _ => v.next)) ∧
      f.mem.view consumer0 = v.state ∧ (∀ p, f.mem.cell p = s.mem.cell p) ∧
      f.mem.numRanks = 2 ∧ f.trace = s.trace := by
  cases hret : pc.returned with
  | some x => simp [-List.all_eq_true,site,hret,guard] at hit
  | none =>
    cases hp : pc.prepare args b with
    | none => simp [-List.all_eq_true,site,hret,hp,guard] at hit
    | some cut =>
      have pureCode : cut.evaluated.code.all prologueStmt = Bool.true := by
        by_contra bad; simp [-List.all_eq_true,site,hret,hp,bad,guard] at hit
      cases hnext : cut.next with
      | none => simp [-List.all_eq_true,site,hret,hp,pureCode,hnext,guard] at hit
      | some pair =>
        obtain ⟨g,k⟩ := pair
        have tail : g.tail = [] := by by_contra bad; simp [-List.all_eq_true,site,hret,hp,pureCode,hnext,bad,guard] at hit
        have lane : g.readLane = none := by by_contra bad; simp [-List.all_eq_true,site,hret,hp,pureCode,hnext,tail,bad,guard] at hit
        simp [-List.all_eq_true,site,hret,hp,pureCode,hnext,tail,lane,guard] at hit
        subst v
        have prepared : pc.prepare args (s.mem.view consumer0) = some cut := by rw [view,hp]
        have discard : k.resume g = fun _ => k := by funext vs; simp [Cursor.resume,lane]
        simpa only [discard] using
          park_prepared s pc cut g k atPC geometry valid hret prepared pureCode hnext tail

private noncomputable def waitSite := (site (resume [none]) afterStore).get (by rfl')
private noncomputable def shmemSite := (site waitSite.next waitSite.state).get (by rfl')
private noncomputable def sysSite := (site shmemSite.next shmemSite.state).get (by rfl')
private noncomputable def notifySite := (site sysSite.next sysSite.state).get (by rfl')
private theorem emitted : waitSite.emitted = phaseWait ∧ shmemSite.emitted = shmemFence ∧
    sysSite.emitted = sysFence ∧ notifySite.emitted = retire := by exact ⟨by rfl',by rfl',by rfl',by rfl'⟩

private def schedule (n : Nat) : Schedule :=
  List.replicate 12 (.agent producer0) ++ List.replicate n (.agent consumer0)
private theorem advance {s f} {n : Nat} (run : Run l (l.initial hostState) (schedule n) s)
    (one : step l s (.agent consumer0) f) : Run l (l.initial hostState) (schedule (n+1)) f := by
  simpa [schedule,List.append_assoc,List.replicate_succ'] using appendOne run one

private noncomputable def baseTrace := (afterRelease physicalWriter).trace ++ [(consumer0,firstWait .eq 1 0 1)]
private structure Cut (s : Config PC) (n : Nat) (events : Trace) (b : BlockState) : Prop where
  run : Run l (l.initial hostState) (schedule n) s
  trace : s.trace = events
  view : s.mem.view consumer0 = b
  ranks : s.mem.numRanks = 2
  frame : ∀ p, s.mem.cell p = outputMemory.cell p

private def fired (s : Config PC) (e : Emission) (k : PC) (m : DistState) : Config PC :=
  {s with
    mem := m
    history := s.history ++ [.issued consumer0 e]
    pc := Function.update s.pc consumer0 (some (.ready k))}
private theorem fireOne {s : Config PC} {e : Emission} {k : List (Option MemCell) → PC} {m : DistState}
    (here : s.pc consumer0 = some (.waiting e [] k)) (owned : e.actor = consumer0)
    (accessible : e.event.AccessibleBy l.symm e.actor)
    (free : ∀ kind p md, (kind,p,md) ∈ e.event.accesses → ¬ InFlight s.trace p)
    (order : ¬ PendingFence s.toMachine e) (allowed : Fire l s.toMachine e m s.pending none) :
    step l s (.agent consumer0) (fired s e (k [none]) m) := by
  apply step.fire (k := k) (values := [none]) (final := (fired s e (k [none]) m).toMachine) here
  · intro x h; obtain rfl := List.mem_singleton.mp h; rw [owned]; rfl
  · exact .cons accessible free order allowed (.nil _)

private def safeFence (e : Emission) : Prop :=
  (∀ (b : Bump) (p : Addr) (o : MemOrder), e.event = .bump b → b.counter = .word p → b.mode ≠ .shmem o) ∧
  ∀ n o, e.event ≠ .bump ⟨.rendezvous n, .add, 1, .shmem o⟩
private theorem noFence {s : Machine} {e : Emission} (safe : safeFence e) : ¬ PendingFence s e := by
  rintro (⟨old,inPending,i,mode,b,p,r,blocking,covers,earlier,marker,eq,word,⟨o,md⟩,_⟩ | ⟨⟨n,o,ev⟩,_⟩)
  · exact safe.1 b p o eq word md
  · exact safe.2 n o ev

private theorem invisible {n tr b} {s : Config PC} {e : Emission} {k} (cut : Cut s n tr b)
    (here : s.pc consumer0 = some (.waiting e [] k)) (who : e.actor = consumer0)
    (noCells : e.event.accesses = []) (safe : safeFence e)
    (allowed : Fire l s.toMachine e s.mem s.pending none) :
    ∃ f, Cut f (n+1) (tr ++ [(consumer0,e.event)]) b ∧ f.pc consumer0 = some (.ready (k [none])) := by
  have st := fireOne here who (by intro _ _ _ h; rw [noCells] at h; cases h)
    (by intro _ _ _ h; rw [noCells] at h; cases h) (noFence safe) allowed
  refine ⟨_,⟨advance cut.run st,?_,cut.view,cut.ranks,cut.frame⟩,?_⟩
  · simp [fired,Machine.trace,Occurrence.event?,who,←cut.trace]
  · simp [fired]

private theorem visit {s : Config PC} {n tr pc b v} {e : Emission} (cut : Cut s n tr b)
    (here : s.pc consumer0 = some (.ready pc)) (valid : pc.invalid = Bool.false)
    (hit : site pc b = some v) (ev : v.emitted = e) (who : e.actor = consumer0)
    (noCells : e.event.accesses = []) (safe : safeFence e)
    (enabled : ∀ m : Machine, m.trace = tr → Fire l m e m.mem m.pending none) :
    ∃ f, Cut f (n+2) (tr ++ [(consumer0,e.event)]) v.state ∧ f.pc consumer0 = some (.ready v.next) := by
  obtain ⟨p,step,queued,view,frame,geo,trace⟩ := park s valid here cut.ranks cut.view hit
  have c : Cut p (n+1) tr v.state := ⟨advance cut.run step,trace.trans cut.trace,view,geo,
    fun a => (frame a).trans (cut.frame a)⟩
  rw [ev] at queued
  exact invisible c queued who noCells safe (enabled p.toMachine c.trace)

private theorem after_arrival :
    ∃ f, Cut f 4 (baseTrace ++ [(consumer0,arrived.event)]) afterStore ∧
      f.pc consumer0 = some (.ready (resume [none])) := by
  obtain ⟨s,run,mem,tr,pc⟩ := first_output_cut
  have c : Cut s 3 baseTrace afterStore := ⟨run,tr,mem ▸ output_view,mem ▸ (by rfl'),fun a => by rw [mem]⟩
  have here : s.pc consumer0 = some (.waiting arrived [] resume) := by
    rw [pc]; change ((l.program consumer0).next cursor consumerMemory).cursor = _; rw [firstNext]; rfl
  apply invisible c here rfl rfl ⟨(by intro _ _ _ eq; cases eq; simp), (by intro _ _ eq; cases eq)⟩
  apply Fire.bump _ _ 0
  intro _
  change some (Counter.value l.initialCount s.trace _) = some 0
  rw [c.trace]; rfl'

private theorem after_fences :
    ∃ f, Cut f 10 ((baseTrace ++ [(consumer0,arrived.event)]) ++
      [(consumer0,phaseWait.event),(consumer0,shmemFence.event),(consumer0,sysFence.event)]) sysSite.state ∧
      f.pc consumer0 = some (.ready sysSite.next) := by
  obtain ⟨s,c,pc⟩ := after_arrival
  obtain ⟨t,d,tc⟩ := visit c pc (by rfl') (v := waitSite) (by rfl') emitted.1 rfl rfl
    ⟨(by intro _ _ _ eq; cases eq), (by intro _ _ eq; cases eq)⟩ (by
      intro m tr; apply Fire.wait _ _ _ _ _ 1 _ (Nat.le_refl _)
      change some (Counter.value l.initialCount m.trace _) = some 1
      rw [tr]; rfl')
  obtain ⟨u,h,uc⟩ := visit d tc (by rfl') (v := shmemSite) (by rfl') emitted.2.1 rfl rfl
    ⟨(by intro _ _ _ eq; cases eq), (by intro _ _ eq; cases eq)⟩ (fun _ _ => Fire.fence _ _)
  obtain ⟨f,last,fc⟩ := visit h uc (by rfl') (v := sysSite) (by rfl') emitted.2.2.1 rfl rfl
    ⟨(by intro _ _ _ eq; cases eq), (by intro _ _ eq; cases eq)⟩ (fun _ _ => Fire.fence _ _)
  exact ⟨f,by simpa only [List.append_assoc,List.cons_append,List.nil_append] using last,fc⟩

/-- Twelve real producer choices followed by twelve real consumer choices. -/
def firstRoundSchedule : Schedule := schedule 12

/-- The complete synchronization trace of one publication and retirement at slot zero. -/
noncomputable def firstRoundTrace : Trace := baseTrace ++ [(consumer0,arrived.event),(consumer0,phaseWait.event),
  (consumer0,shmemFence.event),(consumer0,sysFence.event),(consumer0,retire.event)]

private def afterRetire (b : BlockState) : BlockState :=
  {b with mem := fun name i => if ViewName.address consumer0 name i = peerSignal
    then .of .nat 2 else b.mem name i}

private theorem view_after (s : DistState) :
    (physicalWriter.put s peerSignal (.of .nat 2)).view consumer0 = afterRetire (s.view consumer0) := by
  apply BlockState.ext <;> intros <;> first | rfl | skip
  rename_i n i
  change (Function.update s.cell peerSignal (.of .nat 2)) (ViewName.address consumer0 n i) =
    if ViewName.address consumer0 n i = peerSignal then .of .nat 2 else s.cell (ViewName.address consumer0 n i)
  by_cases h : ViewName.address consumer0 n i = peerSignal <;> simp [h,Function.update]

private theorem retired_cursor :
    ∃ f, Run l (l.initial hostState) firstRoundSchedule f ∧ f.trace = firstRoundTrace ∧
      f.pc consumer0 = some (.ready notifySite.next) ∧ f.mem.numRanks = 2 ∧
      f.mem.view consumer0 = afterRetire notifySite.state ∧
      f.mem.cell peerSignal = .of .nat 2 ∧
      (f.mem.cell ⟨.global 1,"signal",4⟩).readAs .nat = some 0 ∧
      (∀ p, p ≠ peerSignal → f.mem.cell p = outputMemory.cell p) ∧
      ∀ k : Fin 128, Output.fp32At? f.mem ⟨.global 1,"output",k.val⟩ =
        some (typedFixture.cell ⟨.global 0,"input",k.val⟩) := by
  obtain ⟨s,c,here⟩ := after_fences
  obtain ⟨p,step,queued,pv,frame,pr,pt⟩ := park s (by rfl') here c.ranks c.view
    (v := notifySite) (by rfl')
  rw [emitted.2.2.2] at queued
  let out := physicalWriter.put p.mem peerSignal (.of .nat 2)
  have permitted : retire.event.AccessibleBy l.symm retire.actor := by
    intro k a m h; change (k,a,m) ∈ [(_,peerSignal,_)] at h
    simp only [List.mem_singleton,Prod.mk.injEq] at h
    rw [h.2.1]; exact ⟨trivial,Or.inl rfl⟩
  have noneFlying (a : Addr) : ¬ InFlight p.trace a := by
    rw [pt,c.trace]
    have original : (afterRelease physicalWriter).trace =
        [(producer0,firstWait .eq 1 0 0),(producer0,.bump ⟨.phase ⟨0,[0]⟩ 0,.add,1,.atomic .cta .release⟩),
          (producer0,.wait (.phase ⟨0,[0]⟩ 0) .ge 1 (.atomic .cta .acquire)),
          (producer0,.fence (.shmem .release)),(producer0,.fence .plain),(producer0,producerRelease.event)] := by rfl'
    simp [InFlight,Transfer.pending,baseTrace,original,firstWait,arrived,phaseWait,shmemFence,sysFence,producerRelease]
  have fire := fireOne queued rfl permitted (fun _ a _ _ => noneFlying a)
    (noFence ⟨(by intro _ _ _ eq; cases eq; simp), (by intro _ _ eq; cases eq)⟩)
    (m := out) (Fire.bump _ _ 0 (by intro eq; cases eq))
  refine ⟨_,advance (advance c.run step) fire,?_,?_,pr,?_,?_,?_,?_,?_⟩
  · calc
      _ = p.trace ++ [(consumer0,retire.event)] := by simp [fired,Machine.trace,Occurrence.event?,retire]
      _ = _ := by rw [pt,c.trace]; simp [firstRoundTrace,List.append_assoc]
  · simp [fired]
  · change out.view consumer0 = _
    rw [view_after,pv]
  · exact physicalWriter.read_same _ _ _
  · change (out.cell _).readAs .nat = _
    rw [physicalWriter.read_other _ _ _ _ (by decide),frame,c.frame]
    rfl'
  · intro addr outside
    change out.cell addr = _
    rw [physicalWriter.read_other _ _ _ _ outside,frame,c.frame]
  · intro k
    change Output.fp32At? out _ = _
    unfold Output.fp32At?
    rw [physicalWriter.read_other _ _ _ _ (by decide +revert : (⟨.global 1,"output",k.val⟩ : Addr) ≠ peerSignal),
      frame,c.frame]
    exact fp32_output k

/-- In the fixed two-rank EQ launch admitted from 64 physical int64 zeros,
PE0 publishes its first item to PE1, whose CTA16 copies all 128 words and
returns slot zero with the source's SET2. Both CTA barrier waits fire, and
both source fences on each side precede the corresponding SET. This is a
single chosen schedule on the original 40-CTA grid, through item zero only. -/
theorem first_retirement :
    ∃ typed f, HostSignals.install HostSignals.hostWords HostSignals.rawHost = .ok typed ∧
      Run (hostLaunch .eq physicalWriter) ((hostLaunch .eq physicalWriter).initial (Output.algorithmState typed)) firstRoundSchedule f ∧
      f.trace = firstRoundTrace ∧
      f.mem.cell peerSignal = .of .nat 2 ∧
      ∀ k : Fin 128, Output.fp32At? f.mem ⟨.global 1,"output",k.val⟩ =
        some (typed.cell ⟨.global 0,"input",k.val⟩) := by
  obtain ⟨f,run,tr,_,_,_,word,_,_,out⟩ := retired_cursor
  exact ⟨typedFixture,f,HostSignals.installsPhysicalWords,run,tr,word,out⟩

#axiomsClean first_retirement
#print_trust_assumptions first_retirement

private noncomputable def secondCut :=
  (notifySite.next.prepare args (afterRetire notifySite.state)).get (by rfl')
private noncomputable def secondGroup := secondCut.next.get (by rfl')

/-- PE1/PID16 advances from item zero to the actual wait on item four. The
second consumer wait cannot fire in this reached state, where slot four is zero.
The first item's full output tile and its retired signal are still present. -/
theorem second_wait_framed :
    ∃ f k, Run l (l.initial hostState) (firstRoundSchedule ++ [.agent consumer0]) f ∧ f.trace = firstRoundTrace ∧
      f.pc consumer0 = some (.waiting ⟨consumer0,firstWait .eq 1 4 1,.noValue⟩ [] k) ∧
      f.mem.cell peerSignal = .of .nat 2 ∧
      (f.mem.cell ⟨.global 1,"signal",4⟩).readAs .nat = some 0 ∧
      (¬ ∃ t, step l f (.agent consumer0) t) ∧
      (∀ p, p ≠ peerSignal → f.mem.cell p = outputMemory.cell p) ∧
      ∀ j : Fin 128, Output.fp32At? f.mem ⟨.global 1,"output",j.val⟩ =
        some (typedFixture.cell ⟨.global 0,"input",j.val⟩) := by
  obtain ⟨s,run,tr,pc,geo,view,old,zero,unchanged,out⟩ := retired_cursor
  have hit : notifySite.next.prepare args (s.mem.view consumer0) = some secondCut := by rw [view]; rfl'
  obtain ⟨f,next,wait,_,frame,_,sameTrace⟩ := park_prepared s _ _ secondGroup.1 secondGroup.2 pc geo
    (by rfl') (by rfl') hit (by rfl') (by rfl') (by rfl')
  have emission : secondGroup.1.head.emission consumer0 = ⟨consumer0,firstWait .eq 1 4 1,.noValue⟩ := by rfl'
  rw [emission] at wait
  have no : ¬ ∃ t, step l f (.agent consumer0) t := by
    rintro ⟨t,st⟩
    cases st with
    | segment ready _ _ _ _ => rw [wait] at ready; cases ready
    | fire atWait _ events =>
      rw [wait] at atWait; cases atWait
      cases events with
      | cons _ _ _ one _ =>
        cases one with
        | wait _ _ _ _ _ value read enabled =>
          change (f.mem.cell ⟨.global 1,"signal",4⟩).readAs .nat = some value at read
          rw [frame,zero] at read
          cases read; cases enabled
  refine ⟨f,_,appendOne run next,sameTrace.trans tr,wait,(frame _).trans old,?_,no,?_,?_⟩
  · rw [frame,zero]
  · intro p away; exact (frame p).trans (unchanged p away)
  · intro j; simpa only [Output.fp32At?,frame] using out j

#axiomsClean second_wait_framed

theorem second_wait :
    ∃ f k, Run l (l.initial hostState) (firstRoundSchedule ++ [.agent consumer0]) f ∧ f.trace = firstRoundTrace ∧
      f.pc consumer0 = some (.waiting ⟨consumer0,firstWait .eq 1 4 1,.noValue⟩ [] k) ∧
      f.mem.cell peerSignal = .of .nat 2 ∧
      (f.mem.cell ⟨.global 1,"signal",4⟩).readAs .nat = some 0 ∧
      (¬ ∃ t, step l f (.agent consumer0) t) ∧
      ∀ j : Fin 128, Output.fp32At? f.mem ⟨.global 1,"output",j.val⟩ =
        some (typedFixture.cell ⟨.global 0,"input",j.val⟩) := by
  obtain ⟨s,k,run,tr,pc,old,zero,no,_,all⟩ := second_wait_framed
  exact ⟨s,k,run,tr,pc,old,zero,no,all⟩

#axiomsClean second_wait
#print_trust_assumptions second_wait
end VeriTile.Bench.T01.Fixed.Retirement
