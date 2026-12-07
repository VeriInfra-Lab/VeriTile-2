import bench.dist.tutorials.T01.Proofs.SecondCopy

/-! Follow the second PE1/PID16 copy through its source CTA barrier, fences
and physical SET that marks slot four empty. -/
namespace VeriTile.Bench.T01.Fixed.SecondRetire
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Execution HostSignals ConsumerOutput Retirement SecondTurn SecondPublish SecondCopy
open private Site Site.next Site.state Site.emitted site park_prepared fireOne fired noFence from bench.dist.tutorials.T01.Proofs.Retirement
open private arrival group barrierCut after_acquire copy_step from bench.dist.tutorials.T01.Proofs.SecondCopy
open private prologueStmt prologue_empty from bench.dist.tutorials.T01.Proofs.Execution
open private appendRun appendOne from bench.dist.tutorials.T01.Proofs.HandoffExecution
private noncomputable abbrev l := hostLaunch .eq physicalWriter
private abbrev args := launchArgs .eq 2 1 16
set_option maxRecDepth 75000
set_option maxHeartbeats 1800000

private theorem park {pc : Cursor} {b : BlockState} {v : Site} (s : Config Cursor)
    (valid : pc.invalid = Bool.false) (atCursor : s.pc consumer0 = some (.ready pc)) (geometry : s.mem.numRanks = 2)
    (view : BlockAgree ∅ b (s.mem.view consumer0)) (hit : site pc b = some v) :
    ∃ f, step l s (.agent consumer0) f ∧ f.pc consumer0 = some (.waiting (Site.emitted v) [] (fun _ => (Site.next v))) ∧
      BlockAgree ∅ (Site.state v) (f.mem.view consumer0) ∧ (∀ p, f.mem.cell p = s.mem.cell p) ∧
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
        have empty := prologue_empty _ pureCode
        have resolver : args.ByteRangeRespects ∅ := by intro _ _ _ _ _ _; rfl
        have entered : pc.enter b = some b := by simp [Cursor.enter,hret,valid]
        obtain ⟨c,cp,cn,cc,ca⟩ := Cursor.prepare_frame resolver hp entered view (by rw [empty])
        have r := park_prepared s pc c g k atCursor geometry valid hret cp (by rw [cc]; exact pureCode) (cn.trans hnext) tail
        obtain ⟨f,st,ready,vf,fr,geo,tr⟩ := r
        have kn : (k.resume g) = fun _ => k := by funext vs; simp [Cursor.resume,lane]
        rw [kn] at ready
        exact ⟨f,st,ready,by rw [vf]; exact ca,fr,geo,tr⟩


private noncomputable def waitSite := (site (group.2.resume group.1 [none]) barrierCut.evaluated.state).get (by rfl')
private noncomputable def shmemSite := (site (Site.next waitSite) (Site.state waitSite)).get (by rfl')
private noncomputable def sysSite := (site (Site.next shmemSite) (Site.state shmemSite)).get (by rfl')
private noncomputable def notifySite := (site (Site.next sysSite) (Site.state sysSite)).get (by rfl')
private def phase : Emission := ⟨consumer0,.wait (.phase ⟨1,[16]⟩ 0) .ge 2 (.atomic .cta .acquire),.noValue⟩
private def shmem : Emission := ⟨consumer0,.fence (.shmem .release),.noValue⟩
private def sys : Emission := ⟨consumer0,.fence .plain,.noValue⟩
private def notify : Emission := ⟨consumer0,.bump ⟨.word peerWord,.set,2,.atomic .sys .release⟩,.noValue⟩

private structure View (s : Config Cursor) (base : DistState) (tr : VeriTile.Dist.Trace) (b : BlockState) : Prop where
  observed : s.trace = tr
  localView : BlockAgree ∅ b (s.mem.view consumer0)
  geo : s.mem.numRanks = 2
  frame : ∀ p, s.mem.cell p = base.cell p

private theorem invisible {s : Config Cursor} {base tr b e k} (v : View s base tr b)
    (here : s.pc consumer0 = some (.waiting e [] k)) (who : e.actor = consumer0)
    (noCells : e.event.accesses = [])
    (safe : ∀ (b : Bump) (p : Addr) (o : MemOrder), e.event = .bump b → b.counter = .word p → b.mode ≠ .shmem o)
    (enabled : Fire l s.toMachine e s.mem s.pending none) :
    ∃ f, step l s (.agent consumer0) f ∧ View f base (tr ++ [(consumer0,e.event)]) b ∧
      f.pc consumer0 = some (.ready (k [none])) := by
  have st := fireOne here who (by intro _ _ _ h; rw [noCells] at h; cases h)
    (by intro _ _ _ h; rw [noCells] at h; cases h) (noFence safe) enabled
  refine ⟨_,st,⟨?_,v.localView,v.geo,v.frame⟩,?_⟩
  · simp [fired,Machine.trace,Occurrence.event?,who,←v.observed]
  · simp [fired]

private theorem visit {s : Config Cursor} {base tr b pc target e} (v : View s base tr b)
    (here : s.pc consumer0 = some (.ready pc)) (valid : pc.invalid = Bool.false)
    (hit : site pc b = some target) (ev : Site.emitted target = e) (who : e.actor = consumer0)
    (noCells : e.event.accesses = [])
    (safe : ∀ (b : Bump) (p : Addr) (o : MemOrder), e.event = .bump b → b.counter = .word p → b.mode ≠ .shmem o)
    (enabled : ∀ m : Machine, m.trace = tr → Fire l m e m.mem m.pending none) :
    ∃ f, Run l s [.agent consumer0,.agent consumer0] f ∧ View f base (tr ++ [(consumer0,e.event)]) (Site.state target) ∧
      f.pc consumer0 = some (.ready (Site.next target)) := by
  obtain ⟨p,st,parked,agree,fr,geo,tr'⟩ := park s valid here v.geo v.localView hit
  rw [ev] at parked
  have vv : View p base tr (Site.state target) := ⟨tr'.trans v.observed,agree,geo,fun a => (fr a).trans (v.frame a)⟩
  obtain ⟨f,one,vf,pc'⟩ := invisible vv parked who noCells safe (enabled _ vv.observed)
  exact ⟨f,.cons st (.cons one (.nil _)),vf,pc'⟩

/-- The exact four source operations that precede PE1/PID16's second SET,
followed by the retirement itself. -/
def retirementEvents : VeriTile.Dist.Trace :=
  [(consumer0,arrival.event),(consumer0,phase.event),(consumer0,shmem.event),
   (consumer0,sys.event),(consumer0,notify.event)]

private noncomputable abbrev acquired := afterPublishTrace ++ [(consumer0,firstWait .eq 1 4 1)]

private theorem retire {s : Config Cursor} (v : View s s.mem acquired barrierCut.evaluated.state)
    (here : s.pc consumer0 = some (.waiting arrival [] (group.2.resume group.1))) :
    ∃ f, Run l s (List.replicate 9 (.agent consumer0)) f ∧
      f.trace = s.trace ++ retirementEvents ∧ f.mem.cell peerWord = .of .nat 2 ∧
      ∀ p, p ≠ peerWord → f.mem.cell p = s.mem.cell p := by
  obtain ⟨a,arr,av,apc⟩ := invisible v here rfl rfl (by intro _ _ _ eq; cases eq; simp) (by
    apply Fire.bump _ _ 1
    intro _
    change some (Counter.value l.initialCount s.trace _) = some 1
    rw [v.observed]; rfl')
  obtain ⟨w,wr,wv,wpc⟩ := visit av apc (by rfl') (target := waitSite) (by rfl') (e:=phase) (by rfl') rfl rfl
    (by intro _ _ _ eq; cases eq) (by
      intro m tr; apply Fire.wait _ _ _ _ _ 2 _ (Nat.le_refl _)
      change some (Counter.value l.initialCount m.trace _) = some 2
      rw [tr]; rfl')
  obtain ⟨h,hr,hv,hpc⟩ := visit wv wpc (by rfl') (target:=shmemSite) (by rfl') (e:=shmem) (by rfl') rfl rfl
    (by intro _ _ _ eq; cases eq) (fun _ _ => Fire.fence _ _)
  obtain ⟨y,yr,yv,ypc⟩ := visit hv hpc (by rfl') (target:=sysSite) (by rfl') (e:=sys) (by rfl') rfl rfl
    (by intro _ _ _ eq; cases eq) (fun _ _ => Fire.fence _ _)
  obtain ⟨n,ns,npc,_,frame,_,ntr⟩ := park y (by rfl') ypc yv.geo yv.localView (v:=notifySite) (by rfl')
  have event : Site.emitted notifySite = notify := by rfl'
  rw [event] at npc
  let cell := physicalWriter.put n.mem peerWord (.of .nat 2)
  have permitted : Fire l n.toMachine notify cell n.pending none := Fire.bump _ _ 0 (by intro bad; contradiction)
  have free : ∀ p, ¬ InFlight n.trace p := by
    intro p; rw [ntr,yv.observed]; rintro ⟨t,nonzero,_⟩
    have eq : t.pending ((((acquired ++ [(consumer0,arrival.event)]) ++ [(consumer0,phase.event)]) ++ [(consumer0,shmem.event)]) ++ [(consumer0,sys.event)]) = 0 := by rfl'
    omega
  have set := fireOne (m:=cell) npc (by rfl) (by
    intro kind p mode mem; change (kind,p,mode) ∈ [(_,peerWord,_)] at mem
    simp only [List.mem_singleton,Prod.mk.injEq] at mem; rw [mem.2.1]; exact ⟨trivial,Or.inl rfl⟩)
    (fun _ p _ _ => free p) (by
      apply noFence; intro b p o eq; cases eq; simp) permitted
  refine ⟨_,.cons arr (appendRun wr (appendRun hr (appendRun yr (.cons ns (.cons set (.nil _)))))),?_,?_,?_⟩
  · calc
      _ = n.trace ++ [(consumer0,notify.event)] := by simp [fired,Machine.trace,Occurrence.event?,notify]
      _ = _ := by rw [ntr,yv.observed,v.observed]; rfl
  · exact physicalWriter.read_same _ _ _
  · intro p other
    change cell.cell p = _
    rw [physicalWriter.read_other _ _ _ _ other,frame,yv.frame]

/-- The physical EQ host reaches slot-four retirement after the consumer has
copied all 128 words. Across these nine further choices, its signal word moves
from one to two and every other physical cell retains its value. -/
theorem slot_four_retirement :
    ∃ (copy final : Config Cursor), install hostWords rawHost = .ok typedFixture ∧
      Run (hostLaunch .eq physicalWriter) ((hostLaunch .eq physicalWriter).initial hostState)
        (acquireSchedule ++ [.agent consumer0]) copy ∧
      Run (hostLaunch .eq physicalWriter) copy (List.replicate 9 (.agent consumer0)) final ∧
      Run (hostLaunch .eq physicalWriter) ((hostLaunch .eq physicalWriter).initial hostState)
        (acquireSchedule ++ List.replicate 10 (.agent consumer0)) final ∧
      copy.trace = afterPublishTrace ++ [(consumer0,firstWait .eq 1 4 1)] ∧
      final.trace = copy.trace ++ retirementEvents ∧
      (copy.mem.cell peerWord).readAs .nat = some 1 ∧ final.mem.cell peerWord = .of .nat 2 ∧
      (∀ p, p ≠ peerWord → final.mem.cell p = copy.mem.cell p) ∧
      ∀ j : Fin 128, Output.fp32At? final.mem ⟨.global 1,"output",512+j.val⟩ =
        some (typedFixture.cell ⟨.global 0,"input",512+j.val⟩) := by
  obtain ⟨s,entered,pc,geo,ctx,tr,word,queue⟩ := after_acquire
  obtain ⟨c,st,eq,_,out,frame,cg,where_,reg⟩ := copy_step s pc geo tr ctx queue
  have v : View c c.mem acquired barrierCut.evaluated.state := ⟨eq.trans tr,reg,cg,fun _ => rfl⟩
  obtain ⟨f,rr,trace,signal,preserve⟩ := retire v where_
  have reach := appendOne entered st
  refine ⟨c,f,installsPhysicalWords,reach,rr,?_,eq.trans tr,trace,?_,signal,preserve,?_⟩
  · simpa only [List.append_assoc] using appendRun reach rr
  · rw [frame]; exact word
    rintro ⟨j,h⟩; exact (by decide : ("signal" : RegionName) ≠ "output") (congrArg Addr.region h)
  · intro j
    unfold Output.fp32At?
    have away : (⟨.global 1,"output",512+j.val⟩ : Addr) ≠ peerWord := by
      intro h; exact (by decide : ("output" : RegionName) ≠ "signal") (congrArg Addr.region h)
    rw [preserve _ away,out j]; rfl

#axiomsClean slot_four_retirement
#print_trust_assumptions slot_four_retirement
end VeriTile.Bench.T01.Fixed.SecondRetire
