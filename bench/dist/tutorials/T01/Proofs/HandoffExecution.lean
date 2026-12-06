import bench.dist.tutorials.T01.Proofs.FirstHandoff
/-! One producer-to-peer publication of the fixed T01 kernel under equality waits.
The pinned host launches both ranks and twenty CTAs per rank. PE0 CTA0
executes twelve scheduler choices, including its remote wait, its actual
payload segment, both phases of its CTA barrier, both fences, and its remote
word SET. The intermediate footprint covers the whole 128-lane item.

The resulting PE1 consumer still has its source entry PC. The physical
update port supplies the signed one-cell write and local-state frame.
Preservation of rank count by that port is required by a subsequent
consumer configuration and follows for the concrete physical-cell writer.
All other items, interleavings and terminal schedules require a separate proof. -/
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
namespace VeriTile.Bench.T01.Fixed.HandoffExecution
open FirstHandoff
open Execution
open private args cursor afterNodes stored parts nodes afterStore readback_view atBarrier preread loaded
  loadOp src ireg off remote inputState from bench.dist.tutorials.T01.Proofs.FirstHandoff
open Output
open private copy ptr baseWord from bench.dist.tutorials.T01.Proofs.Output
open private stepPrefixCode from VeriTile.Dist.Frontend.TritonDist.Segments
open private prologueStmt prologueOp_empty from bench.dist.tutorials.T01.Proofs.Execution
set_option maxRecDepth 75000
set_option maxHeartbeats 1100000
private noncomputable def cut := (afterNodes stored parts.2 (nodes.drop 7)).get (by rfl')
private noncomputable def hdr := cut.evaluated.code.take (cut.evaluated.code.length - 2)
private theorem splitCode : cut.evaluated.code = hdr ++ send := by rfl'
private theorem pureHeader : hdr.all prologueStmt = Bool.true := by rfl'
private theorem headerRun : stepStmts hdr inputState = some preread := by rw [←stepPrefixCode_eq]; rfl'
private theorem skipHeader (pre rest : List Stmt) (s v : BlockState)
    (pis : pre.all prologueStmt = Bool.true) (hr : stepStmts pre s = some v) :
    stmtsFoot (pre ++ rest) s = stmtsFoot rest v := by
  induction pre generalizing s with
  | nil => simp at hr; cases hr; rfl
  | cons st xs ih =>
    simp only [List.all_cons,Bool.and_eq_true] at pis
    have empty : stmtFoot st s = (∅,∅) := by
      have h := pis.1
      cases st <;> simp_all [prologueStmt,stmtFoot,prologueOp_empty]
    cases e : stepStmt st s with
    | none => simp [stepStmts,e] at hr
    | some mid =>
      have run : stepStmts xs mid = some v := by simpa [stepStmts,e] using hr
      simp [stmtsFoot,empty,e,ih mid pis.2 run,Foot.seq]
private def lanesAt (r : RegionName) : Set BlockCell := {c| ∃ k : Fin 128, c=(r,k.val)}
private theorem loadFoot : stmtFoot (.assign .real [128] "data" loadOp) preread = (lanesAt "input",∅) := by
  simp [-Tile.scalar_eta,stmtFoot,loadOp,ptr,baseWord,opReads,accessCells,MaskOpt.Active,evalOp,src,ireg,off,
    Tile.ptrAdd,Tile.bop,Tile.scalar,NumericDType.mul,Broadcast.leftIndex,Broadcast.rightIndex,lanesAt]
private theorem storeFoot : stmtFoot (.store .real [128] (ptr "remote_queue_ptr" "queue_offset")
    (.ref .real [128] "data") .none) loaded = (∅,lanesAt remote) := by
  have dst : loaded.regs .ptr [] "remote_queue_ptr" = some (Tile.scalar (remote, (0:Nat))) := by rfl'
  have slotReg : loaded.regs .int [] "queue_offset" = some (Tile.scalar (0 : Int)) := by rfl'
  have offsets : loaded.regs .nat [128] "offs" = some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
  simp [-Tile.scalar_eta,stmtFoot,memReads,maskReads,ptr,baseWord,opReads,accessCells,MaskOpt.Active,evalOp,dst,slotReg,offsets,
    Tile.ptrAdd,Tile.bop,Tile.scalar,NumericDType.mul,Broadcast.leftIndex,Broadcast.rightIndex,lanesAt]

open private barrierCut wholePrepare from bench.dist.tutorials.T01.Proofs.FirstHandoff
open private enterDist prepareIn from VeriTile.Staging.Dist.TritonDistProgram
private theorem wholeFoot : stmtsFoot barrierCut.evaluated.code inputState = (lanesAt "input",lanesAt remote) := by
  change stmtsFoot cut.evaluated.code inputState = _
  rw [splitCode,skipHeader hdr send inputState preread pureHeader headerRun]
  have loadStep : stepStmt (.assign .real [128] "data" loadOp) preread = some loaded := by
    rw [stepStmt]; rfl'
  let store : Stmt := .store .real [128] (ptr "remote_queue_ptr" "queue_offset") (.ref .real [128] "data") .none
  change stmtsFoot (.assign .real [128] "data" loadOp :: store :: []) preread = _
  rw [stmtsFoot,loadFoot,loadStep]
  change Foot.seq (lanesAt "input",∅) (stmtsFoot [store] loaded) = _
  rw [stmtsFoot,show stmtFoot store loaded = (∅,lanesAt remote) from storeFoot]
  cases stepStmt store loaded <;> simp [stmtsFoot,Foot.seq]

/-- The actual public segment and its signed statement replay refer to exactly these physical addresses. -/
private noncomputable def programSeg (w : CellWrites) := ((hostLaunch .eq w).program producer0).segment cursor
private noncomputable def replaySeg := Segment.ofStmts producer0 barrierCut.evaluated.code
private theorem segAccess (w : CellWrites) :
    let m := producerWaitMemory .eq
    (programSeg w).reads m = replaySeg.reads m ∧ (programSeg w).writes m = replaySeg.writes m := by
  dsimp only
  have ready : prepareIn args cursor (producerWaitMemory .eq) = some barrierCut := by
    have hc : args.agent.cta?.isSome = Bool.true := by rfl'
    have valid : (producerWaitMemory .eq).numRanks = args.numRanks := by rfl'
    simp only [prepareIn,hc,valid,guard,ite_true,bind,pure,Option.bind_some]
    exact wholePrepare
  have start : enterDist args cursor (producerWaitMemory .eq) = some (producerWaitMemory .eq) := by
    have h : cursor.returned = none := by rfl'
    simp [enterDist,h]
  change ((agentProgram args).segment cursor).reads _ = _ ∧ ((agentProgram args).segment cursor).writes _ = _
  simp [agentProgram,ready,start,replaySeg]; exact ⟨rfl,rfl⟩

private theorem firstAccess (w : CellWrites) :
    ∀ p, p ∈ (programSeg w).reads (producerWaitMemory .eq) ∪ (programSeg w).writes (producerWaitMemory .eq) →
      AccessibleAt (hostLaunch .eq w).symm producer0 p ∧ ¬ InFlight (afterProducerWait .eq w).trace p := by
  intro p h
  rw [(segAccess w).1,(segAccess w).2] at h
  have hw : stmtsFoot barrierCut.evaluated.code ((producerWaitMemory .eq).view producer0) =
      (lanesAt "input",lanesAt remote) := by rw [readback_view]; exact wholeFoot
  constructor
  · rcases h with ⟨q,hq,eq⟩ | ⟨q,hq,eq⟩
    · change q ∈ (stmtsFoot barrierCut.evaluated.code ((producerWaitMemory .eq).view producer0)).1 at hq
      rw [hw] at hq
      obtain ⟨k,rfl⟩ := hq
      subst p
      have here : ViewName.address producer0 "input" k.val = ⟨.global 0,"input",k.val⟩ := by rfl'
      rw [here]; exact ⟨trivial,Or.inl rfl⟩
    · change q ∈ (stmtsFoot barrierCut.evaluated.code ((producerWaitMemory .eq).view producer0)).2 at hq
      rw [hw] at hq
      obtain ⟨k,rfl⟩ := hq
      subst p
      have peer : ViewName.address producer0 remote k.val = ⟨.global 1,"queue",k.val⟩ :=
         ViewName.address_name producer0 _ (ViewName.visible_global _ _ _ _)
      rw [peer]; exact ⟨trivial,Or.inr rfl⟩
  · rw [(producer_first_wait_exact .eq w).2.1]
    simp [InFlight,Transfer.pending,firstWait]

/-- Configuration after the actual post-wait copy, with its signed read/write footprint. -/
noncomputable def afterPayload (w : CellWrites) : Config VeriTile.Dist.Frontend.TritonDist.Cursor :=
  let l := hostLaunch .eq w
  let s := afterProducerWait .eq w
  let seg := programSeg w
  {s with
    mem := peerMemory
    history := s.history ++ [.segment producer0 (seg.reads s.mem) (seg.writes s.mem)]
    pc := Function.update s.pc producer0 (((l.program producer0).next cursor s.mem).cursor)}
theorem payload_step (w : CellWrites) :
  step (hostLaunch .eq w) (afterProducerWait .eq w) (.agent producer0) (afterPayload w) := by
  let l := hostLaunch .eq w
  let s := afterProducerWait .eq w
  have atPC : s.pc producer0 = some (.ready cursor) := by simp [s,afterProducerWait,cursor]
  exact step.segment (l := l) (s := s) (a := producer0) (pc := cursor) (seg := programSeg w)
     atPC rfl (by rfl) (firstAccess w) (producer_segment_run w)
private theorem appendOne {l : Launch P} (h : Run l a cs b) (st : step l b c d) : Run l a (cs ++ [c]) d := by
  induction h with
  | nil => exact .cons st (.nil _)
  | cons s _ ih => exact .cons s (ih st)
theorem payload_run (w : CellWrites) :
  Run (hostLaunch .eq w) ((hostLaunch .eq w).initial hostState)
    [.agent producer0,.agent producer0,.agent producer0] (afterPayload w) :=
  appendOne (producer_first_wait_exact .eq w).1 (payload_step w)
#axiomsClean payload_step
#axiomsClean payload_run

private def arrival : Emission := ⟨producer0,.bump ⟨.phase ⟨0,[0]⟩ 0,.add,1,.atomic .cta .release⟩,.noValue⟩
private noncomputable def bp := barrierCut.next.get (by rfl')
private noncomputable def bc := bp.2.resume bp.1
private theorem nextArrival (w : CellWrites) :
    ((hostLaunch .eq w).program producer0).next cursor (producerWaitMemory .eq) = .emitGroup arrival [] bc := by
  have ready : prepareIn args cursor (producerWaitMemory .eq) = some barrierCut := by
    have hc : args.agent.cta?.isSome = Bool.true := by rfl'
    have valid : (producerWaitMemory .eq).numRanks = args.numRanks := by rfl'
    simp only [prepareIn,hc,valid,guard,ite_true,bind,pure,Option.bind_some]
    exact wholePrepare
  have hn : barrierCut.next = some bp := by rfl'
  change (agentProgram args).next cursor (producerWaitMemory .eq) = _
  simp only [agentProgram,ready,Option.bind_some,hn]
  rfl'
private theorem payTrace (w : CellWrites) : (afterPayload w).trace = [(producer0,firstWait .eq 1 0 0)] := by rfl'
noncomputable def afterArrival (w : CellWrites) : Config VeriTile.Dist.Frontend.TritonDist.Cursor :=
  let s := afterPayload w
  { s with
    history := s.history ++ [.issued producer0 arrival]
    pc := Function.update s.pc producer0 (some (.ready (bc [none]))) }
theorem arrival_step (w : CellWrites) :
    step (hostLaunch .eq w) (afterPayload w) (.agent producer0) (afterArrival w) := by
  let l := hostLaunch .eq w
  let s := afterPayload w
  have atPC : s.pc producer0 = some (.waiting arrival [] bc) := by
    change Function.update (afterProducerWait .eq w).pc producer0 (((l.program producer0).next cursor (producerWaitMemory .eq)).cursor) producer0 = _
    rw [Function.update_self,nextArrival]; rfl
  have hit : Fire l s.toMachine arrival s.mem s.pending none := by
    apply Fire.bump _ _ 0
    intro _
    change some (Counter.value l.initialCount s.trace (.phase ⟨0,[0]⟩ 0)) = some 0
    rw [payTrace]; rfl
  have fg : FireGroup l producer0 s.toMachine [arrival]
      ⟨s.mem,s.history ++ [.issued producer0 arrival],s.pending⟩ [none] := by
    refine .cons ?_ ?_ ?_ hit (.nil _)
    · intro k p m h; change (k,p,m) ∈ [] at h; cases h
    · intro k p m h; change (k,p,m) ∈ [] at h; cases h
    · rintro (⟨o,h,rest⟩ | ⟨_, o, h, _⟩) <;> change o ∈ [] at h <;> cases h
  exact .fire atPC (by intro e h; obtain rfl : e = arrival := List.mem_singleton.mp h; rfl) fg
theorem arrival_run (w : CellWrites) :
  Run (hostLaunch .eq w) ((hostLaunch .eq w).initial hostState)
    [.agent producer0,.agent producer0,.agent producer0,.agent producer0] (afterArrival w) :=
  appendOne (payload_run w) (arrival_step w)
#axiomsClean arrival_run

open private barrierState from bench.dist.tutorials.T01.Proofs.FirstHandoff
private theorem queueView : peerMemory.view producer0 = afterStore := by
  have enter : cursor.enter ((producerWaitMemory .eq).view producer0) = some ((producerWaitMemory .eq).view producer0) := by rfl'
  have hr := Cursor.prepare_code_runs (pc := cursor) (args := args) (cut := barrierCut) wholePrepare enter
  rw [barrierState] at hr
  exact DistState.view_setView_after_stepStmts (c := ⟨0,[0]⟩) rfl _ _ hr

private noncomputable def emptyK (pc : VeriTile.Dist.Frontend.TritonDist.Cursor) (s : BlockState) :
    Option (Emission × VeriTile.Dist.Frontend.TritonDist.Cursor) := do
  let cut ← pc.prepare args s
  guard cut.evaluated.code.isEmpty
  let (g,k) ← cut.next
  guard (g.tail.isEmpty && g.readLane.isNone)
  return (g.head.emission producer0,k)

/-- A singleton unbound cut with empty sequential code has no memory footprint or writeback. -/
private theorem emptyReplay (w : CellWrites) (pc k : VeriTile.Dist.Frontend.TritonDist.Cursor) (e : Emission)
    (noReturn : pc.returned = none) (hit : emptyK pc afterStore = some (e,k)) :
    let program := (hostLaunch .eq w).program producer0
    (program.segment pc).run peerMemory = some peerMemory ∧
    (program.segment pc).reads peerMemory = ∅ ∧ (program.segment pc).writes peerMemory = ∅ ∧
    program.next pc peerMemory = .emitGroup e [] (fun _ => k) := by
  cases hcut : pc.prepare args afterStore with
  | none => simp [emptyK,hcut] at hit
  | some cut =>
    cases hn : cut.next with
    | none => simp [emptyK,hcut,hn] at hit
    | some pair =>
      obtain ⟨g,r⟩ := pair
      have code : cut.evaluated.code = [] := by
        by_contra bad; simp [emptyK,hcut,hn,bad,guard] at hit
      have tail : g.tail = [] := by
        by_contra bad; simp [emptyK,hcut,hn,code,bad,guard] at hit
      have lane : g.readLane = none := by
        by_contra bad; simp [emptyK,hcut,hn,code,tail,bad,guard] at hit
      obtain ⟨rfl,rfl⟩ := (show g.head.emission producer0 = e ∧ r = k by
        simpa [emptyK,hcut,hn,code,tail,lane,guard] using hit)
      have pp : prepareIn args pc peerMemory = some cut := by
        have hc : args.agent.cta?.isSome = Bool.true := by rfl'
        have valid : peerMemory.numRanks = args.numRanks := by rfl'
        simp only [prepareIn,hc,valid,guard,ite_true,bind,pure,Option.bind_some]
        change pc.prepare args (peerMemory.view producer0) = _
        rw [queueView,hcut]
      have start : enterDist args pc peerMemory = some peerMemory := by simp [enterDist,noReturn]
      change _ ∧ _ ∧ _ ∧ _
      change ((agentProgram args).segment pc).run peerMemory = _ ∧
        ((agentProgram args).segment pc).reads peerMemory = _ ∧
        ((agentProgram args).segment pc).writes peerMemory = _ ∧ (agentProgram args).next pc peerMemory = _
      have actor : args.agent = producer0 := by rfl'
      simp [agentProgram,pp,start,code,hn,tail,Segment.ofStmts,stmtsFoot,
        DistState.setView_view,actor]
      funext values; simp [Cursor.resume,lane]
private abbrev PC := VeriTile.Dist.Frontend.TritonDist.Cursor
private def middleMachine (s : Config PC) : Machine :=
  ⟨s.mem,s.history ++ [.segment producer0 ∅ ∅],s.pending⟩
private noncomputable def middle (s : Config PC) (event : Emission) (k : PC) : Config PC :=
  { (middleMachine s) with pc := Function.update s.pc producer0 (some (.waiting event [] (fun _ => k))) }
noncomputable def afterEmpty (s : Config PC) (event : Emission) (k : PC) : Config PC :=
  { s with
    history := (middleMachine s).history ++ [.issued producer0 event]
    pc := Function.update s.pc producer0 (some (.ready k)) }
private theorem emptyPair (w : CellWrites) (s : Config PC) (pc k : PC) (event : Emission)
    (here : s.pc producer0 = some (.ready pc)) (mem : s.mem = peerMemory) (clear : s.pending = [])
    (noReturn : pc.returned = none) (hit : emptyK pc afterStore = some (event,k))
    (owned : event.actor = producer0) (noCells : event.event.accesses = [])
    (enabled : Fire (hostLaunch .eq w) (middleMachine s) event s.mem s.pending none) :
    Run (hostLaunch .eq w) s [.agent producer0,.agent producer0] (afterEmpty s event k) := by
  let l := hostLaunch .eq w
  let seg := (l.program producer0).segment pc
  obtain ⟨run,reads,writes,next⟩ := emptyReplay w pc k event noReturn hit
  have hr : seg.run s.mem = some s.mem := by rw [mem]; exact run
  have rd : seg.reads s.mem = ∅ := by rw [mem]; exact reads
  have wr : seg.writes s.mem = ∅ := by rw [mem]; exact writes
  have n : (l.program producer0).next pc s.mem = .emitGroup event [] (fun _ => k) := by rw [mem]; exact next
  have stage := step.segment (l := l) (s := s) (a := producer0) (pc := pc) (seg := seg)
    here rfl (by rfl) (by intro p h; rw [rd,wr] at h; exact False.elim (h.elim id id)) hr
  have step1 : step l s (.agent producer0) (middle s event k) := by simpa [middle,middleMachine,rd,wr,n,Next.cursor] using stage
  let m := middle s event k
  have sent : FireGroup l producer0 m.toMachine [event] ⟨s.mem,m.history ++ [.issued producer0 event],s.pending⟩ [none] := by
    refine .cons ?_ ?_ ?_ enabled (.nil _)
    · intro x p md h; rw [noCells] at h; cases h
    · intro x p md h; rw [noCells] at h; cases h
    · rintro (⟨o,h,_⟩ | ⟨_, o, h, _⟩) <;> change o ∈ s.pending at h <;> rw [clear] at h <;> cases h
  have st := step.fire (l := l) (s := m) (a := producer0) (k := fun _ => k)
    (by simp [m,middle])
    (by intro e h; obtain rfl : e = event := List.mem_singleton.mp h; rw [owned]; rfl) sent
  have update (a b : Option (VeriTile.Dist.Cursor PC)) : Function.update (Function.update s.pc producer0 a) producer0 b = Function.update s.pc producer0 b := by
    funext x; by_cases hx : x = producer0 <;> simp [Function.update,hx]
  have step2 : step l m (.agent producer0) (afterEmpty s event k) := by simpa [afterEmpty,m,middle,middleMachine,update] using st
  exact .cons step1 (.cons step2 (.nil _))
private def ctaWait : Emission := ⟨producer0,.wait (.phase ⟨0,[0]⟩ 0) .ge 1 (.atomic .cta .acquire),.noValue⟩
private def shmemFence : Emission := ⟨producer0,.fence (.shmem .release),.noValue⟩
private def sysFence : Emission := ⟨producer0,.fence .plain,.noValue⟩
private noncomputable def waitK := ((emptyK (bc [none]) afterStore).get (by rfl')).2
private noncomputable def shmemK := ((emptyK waitK afterStore).get (by rfl')).2
private noncomputable def sysK := ((emptyK shmemK afterStore).get (by rfl')).2
noncomputable def afterCtaWait (w : CellWrites) := afterEmpty (afterArrival w) ctaWait waitK
noncomputable def afterShmem (w : CellWrites) := afterEmpty (afterCtaWait w) shmemFence shmemK
noncomputable def afterFences (w : CellWrites) := afterEmpty (afterShmem w) sysFence sysK
private theorem runCtaWait (w : CellWrites) :
  Run (hostLaunch .eq w) (afterArrival w) [.agent producer0,.agent producer0] (afterCtaWait w) := by
  apply emptyPair w (afterArrival w) (bc [none]) waitK ctaWait (by simp [afterArrival]) rfl rfl
    (by rfl') (by rfl') rfl rfl
  apply Fire.wait _ _ _ _ _ 1
  · rfl'
  · change 1 ≤ 1; exact le_rfl
private theorem runShmem (w : CellWrites) :
  Run (hostLaunch .eq w) (afterCtaWait w) [.agent producer0,.agent producer0] (afterShmem w) :=
  emptyPair w (afterCtaWait w) waitK shmemK shmemFence (by simp [afterCtaWait,afterEmpty]) rfl rfl
    (by rfl') (by rfl') rfl rfl (Fire.fence _ _)
private theorem runSys (w : CellWrites) :
  Run (hostLaunch .eq w) (afterShmem w) [.agent producer0,.agent producer0] (afterFences w) :=
  emptyPair w (afterShmem w) shmemK sysK sysFence (by simp [afterShmem,afterEmpty]) rfl rfl
    (by rfl') (by rfl') rfl rfl (Fire.fence _ _)
private theorem appendRun {l : Launch P} (a : Run l s xs t) (b : Run l t ys u) : Run l s (xs++ys) u := by
  induction a with
  | nil => exact b
  | cons h _ ih => exact .cons h (ih b)
/-- The CTA wait has fired at phase one and both fences have been issued after the payload write. -/
theorem fences_run (w : CellWrites) :
  Run (hostLaunch .eq w) ((hostLaunch .eq w).initial hostState)
    (List.replicate 10 (.agent producer0)) (afterFences w) :=
  appendRun (appendRun (appendRun (arrival_run w) (runCtaWait w)) (runShmem w)) (runSys w)
#axiomsClean fences_run
open private prologue_empty from bench.dist.tutorials.T01.Proofs.Execution
private noncomputable def notifiedCut := (sysK.prepare args afterStore).get (by rfl')
/-- Full producer view after evaluating the original notify operands, before writing the remote word. -/
noncomputable def prePublishMemory := peerMemory.setView producer0 notifiedCut.evaluated.state
private noncomputable def signalPair := notifiedCut.next.get (by rfl')
private noncomputable def signalContinue := signalPair.2.resume signalPair.1
private theorem notifyAt (w : CellWrites) :
  let p := (hostLaunch .eq w).program producer0
  (p.segment sysK).run peerMemory = some prePublishMemory ∧ (p.segment sysK).reads peerMemory = ∅ ∧
  (p.segment sysK).writes peerMemory = ∅ ∧ p.next sysK peerMemory = .emitGroup producerRelease [] signalContinue := by
  have prep : sysK.prepare args (peerMemory.view producer0) = some notifiedCut := by rw [queueView]; rfl'
  have run := Cursor.prepare_code_runs (pc := sysK) (args := args) (cut := notifiedCut) prep
    (show sysK.enter (peerMemory.view producer0) = some (peerMemory.view producer0) by rfl')
  have noAtomicAccess : ∀ b, stmtsFoot notifiedCut.evaluated.code b = (∅,∅) :=
    prologue_empty _ (by rfl')
  have pp : prepareIn args sysK peerMemory = some notifiedCut := by
    have hc : args.agent.cta?.isSome = Bool.true := by rfl'
    have valid : peerMemory.numRanks = args.numRanks := by rfl'
    simp only [prepareIn,hc,valid,guard,ite_true,bind,pure,Option.bind_some]
    exact prep
  have ent : enterDist args sysK peerMemory = some peerMemory := by
    have nr : sysK.returned = none := by rfl'
    simp [enterDist,nr]
  have hm : notifiedCut.next = some signalPair := by rfl'
  change ((agentProgram args).segment sysK).run peerMemory = _ ∧
    ((agentProgram args).segment sysK).reads peerMemory = _ ∧ ((agentProgram args).segment sysK).writes peerMemory = _ ∧
    (agentProgram args).next sysK peerMemory = _
  have actor : args.agent = producer0 := by rfl'
  simp only [agentProgram,pp,ent,Option.bind_some,hm,actor]
  refine ⟨?_,?_,?_,?_⟩
  · change (Segment.ofStmts producer0 notifiedCut.evaluated.code).run peerMemory = some prePublishMemory
    rw [Segment.ofStmts_run_view,run]; rfl
  · ext; simp [Segment.ofStmts,noAtomicAccess]
  · ext; simp [Segment.ofStmts,noAtomicAccess]
  · rfl'
noncomputable def beforeRelease (w : CellWrites) : Config PC :=
  let s := afterFences w
  {s with
    mem := prePublishMemory
    history := s.history ++ [.segment producer0 ∅ ∅]
    pc := Function.update s.pc producer0 (some (.waiting producerRelease [] signalContinue))}
private theorem notify_segment (w : CellWrites) :
    step (hostLaunch .eq w) (afterFences w) (.agent producer0) (beforeRelease w) := by
  let l := hostLaunch .eq w
  let s := afterFences w
  let seg := (l.program producer0).segment sysK
  obtain ⟨run,reads,writes,next⟩ := notifyAt w
  have atPC : s.pc producer0 = some (.ready sysK) := by simp [s,afterFences,afterEmpty]
  have stage := step.segment (l := l) (s := s) (a := producer0) (pc := sysK) (seg := seg)
    atPC rfl (by rfl) (by intro p h; change p ∈ seg.reads peerMemory ∪ seg.writes peerMemory at h; rw [reads,writes] at h; exact False.elim (h.elim id id)) run
  have r : seg.reads s.mem = ∅ := reads
  have v : seg.writes s.mem = ∅ := writes
  have n : (l.program producer0).next sysK s.mem = .emitGroup producerRelease [] signalContinue := next
  simpa [beforeRelease,s,r,v,n,Next.cursor] using stage
noncomputable def afterRelease (w : CellWrites) : Config PC :=
  let s := beforeRelease w
  {s with
    mem := w.put prePublishMemory peerSignal (.of .nat 1)
    history := s.history ++ [.issued producer0 producerRelease]
    pc := Function.update s.pc producer0 (some (.ready (signalContinue [none])))}
private theorem signal_step (w : CellWrites) :
    step (hostLaunch .eq w) (beforeRelease w) (.agent producer0) (afterRelease w) := by
  let l := hostLaunch .eq w
  let s := beforeRelease w
  let result := w.put prePublishMemory peerSignal (.of .nat 1)
  have actual : Fire l s.toMachine producerRelease result s.pending none := Fire.bump _ _ 0 (by intro h; contradiction)
  have enabled : FireGroup l producer0 s.toMachine [producerRelease]
      ⟨result,s.history ++ [.issued producer0 producerRelease],s.pending⟩ [none] := by
    refine .cons ?_ ?_ ?_ actual (.nil _)
    · intro kind p mode h
      change (kind,p,mode) ∈ [(_,peerSignal,_)] at h
      simp only [List.mem_singleton,Prod.mk.injEq] at h; rw [h.2.1]
      exact ⟨trivial,Or.inr rfl⟩
    · intro kind p mode h
      have tr : s.trace = [(producer0,firstWait .eq 1 0 0),(producer0,arrival.event),
        (producer0,ctaWait.event),(producer0,shmemFence.event),(producer0,sysFence.event)] := by rfl'
      rw [tr]; simp [InFlight,Transfer.pending,firstWait,arrival,ctaWait,shmemFence,sysFence]
    · rintro (⟨o,h,_⟩ | ⟨_, o, h, _⟩) <;> change o ∈ [] at h <;> cases h
  apply step.fire (s := s) (a := producer0) (k := signalContinue) _ _ enabled
  · simp [s,beforeRelease]
  · intro e h; obtain rfl : e = producerRelease := List.mem_singleton.mp h; rfl
/-- Reach the actual remote SET by twelve concrete S4 choices on the initialized forty-CTA launch. -/
theorem release_run (w : CellWrites) :
  Run (hostLaunch .eq w) ((hostLaunch .eq w).initial hostState)
      (List.replicate 12 (.agent producer0)) (afterRelease w) :=
  appendOne (appendOne (fences_run w) (notify_segment w)) (signal_step w)
#axiomsClean release_run

/-- The producer-only schedule leaves the PE1 consumer at its actual entry. -/
theorem release_consumer_pc (w : CellWrites) : (afterRelease w).pc consumer0 = some (.ready (body 2 1).start) := by rfl'
theorem release_word (w : CellWrites) : (afterRelease w).mem.cell peerSignal = .of .nat 1 :=
  w.read_same prePublishMemory peerSignal (.of .nat 1)
theorem prePublish_ranks : prePublishMemory.numRanks = 2 := by rfl'
theorem prePublish_local : DistState.SameLocal consumer0 hostState prePublishMemory := by
  apply BlockState.ext <;> intros <;> rfl'
theorem release_consumer_local (w : CellWrites) : DistState.SameLocal consumer0 hostState (afterRelease w).mem := by
  let a := consumer0
  let b := prePublishMemory
  let c := (afterRelease w).mem
  have one : DistState.SameLocal a hostState b := prePublish_local
  have two : DistState.SameLocal a b c := w.local_frame b peerSignal (.of .nat 1) a
  let replaceMem (v : BlockState) : BlockState := {v with mem := (c.view a).mem}
  have h : ({hostState.view a with mem := (b.view a).mem} : BlockState) = b.view a := one
  exact (congrArg replaceMem h).trans two

/-- A later source preparation reads numRanks. This is the property used
from the selected writer at its real SET; CellWrites alone does not give it. -/
theorem release_rank_if_preserved (w : CellWrites)
    (preserves : ∀ σ p v, (w.put σ p v).numRanks = σ.numRanks) :
    (afterRelease w).mem.numRanks = 2 :=
  (preserves prePublishMemory peerSignal (.of .nat 1)).trans prePublish_ranks

/-- The ordinary one-cell physical write meets the geometry requirement. -/
theorem release_rank_of_physical_put (w : CellWrites)
    (physical : w.put = DistState.putCell) : (afterRelease w).mem.numRanks = 2 := by
  apply release_rank_if_preserved
  intro σ p v; rw [physical]; rfl

private theorem notify_frame (p : Addr) : prePublishMemory.cell p = peerMemory.cell p := by
  have select : sysK.prepare args (peerMemory.view producer0) = some notifiedCut := by rw [queueView]; rfl'
  have rr := Cursor.prepare_code_runs (pc := sysK) (args := args) (cut := notifiedCut) select
    (show sysK.enter (peerMemory.view producer0) = some (peerMemory.view producer0) by rfl')
  let code := notifiedCut.evaluated.code
  have replay : (Segment.ofStmts producer0 code).run peerMemory = some prePublishMemory := by
    rw [Segment.ofStmts_run_view]; change (stepStmts notifiedCut.evaluated.code _).map _ = _; rw [rr]; rfl
  have noFoot : ∀ b, stmtsFoot code b = (∅,∅) := prologue_empty _ (by rfl')
  exact (Segment.ofStmts_footprintSound ⟨0,[0]⟩ code).frame peerMemory prePublishMemory replay p
    (by simp [Segment.ofStmts,noFoot])
/-- All 128 receiving queue cells still contain the producer's nonzero input
after the notifier writes only the physically distinct signal word. -/
theorem released_payload (w : CellWrites) (k : Fin 128) :
    hostState.cell ⟨.global 1,"queue",k.val⟩ = .real (-1) ∧
    (afterRelease w).mem.cell ⟨.global 1,"queue",k.val⟩ = .real 11 := by
  constructor
  · rfl'
  · change (w.put prePublishMemory peerSignal (.of .nat 1)).cell _ = _
    have different : (⟨.global 1,"queue",k.val⟩ : Addr) ≠ peerSignal := by simp [peerSignal]
    rw [w.read_other _ _ _ _ different,notify_frame]
    have earlier := (word_fires w [] k).2.2.2.2
    rwa [w.read_other _ _ _ _ different] at earlier
#axiomsClean released_payload
#axiomsClean release_consumer_local
#print_trust_assumptions release_run
end VeriTile.Bench.T01.Fixed.HandoffExecution
