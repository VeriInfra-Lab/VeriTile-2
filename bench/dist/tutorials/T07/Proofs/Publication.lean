import bench.dist.tutorials.T07.Proofs.PublicationSources
import bench.dist.tutorials.T04.Proofs.Delivered
import VeriTile.Dist.HB
/-! A complete K18 issuer and the complete repaired K17 first cut participate
in a two-CTA prefix of a four-rank model. The transfer snapshots FP16 inputs,
copies all 128 physical cells, then releases a single counted ready word.
The proof stops at the consumer's first successful acquire. -/
namespace VeriTile.Bench.T07.Publication
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
noncomputable section
set_option maxRecDepth 200000
set_option maxHeartbeats 2000000

private noncomputable def extra := Classical.choose ReaderCut.first_wait
private def rdNext := (ReaderCut.innerStop.g,{ReaderCut.innerStop.k with work:=ReaderCut.innerStop.k.work ++ extra})
private def rdCut : CutResult := ⟨ReaderCut.innerStop.p,some rdNext⟩
private def wrCut := (wrBody.start.prepare wrArgs (base.view W)).get (by rfl')
private def wrNext := wrCut.next.get (by rfl')
private theorem wrPure : wrCut.evaluated.code.all (Concurrent.Footprint.statement 32) = Bool.true := by rfl'
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open Concurrent (Footprint.Empty)

private def parked (s : Config VeriTile.Dist.Frontend.TritonDist.Cursor) (a : Agent)
    (cut : CutResult) (e : Emission) (g : SiteGroup) (rest : VeriTile.Dist.Frontend.TritonDist.Cursor) :
    Config VeriTile.Dist.Frontend.TritonDist.Cursor :=
  {s with
    mem := s.mem.setView a cut.evaluated.state
    history := s.history ++ [.segment a ∅ ∅]
    pc := Function.update s.pc a (some (.waiting e [] (rest.resume g)))}

private theorem park (l : Launch VeriTile.Dist.Frontend.TritonDist.Cursor) (s : Config _)
    (b : Body) (a : LaunchArgs) (c : Cta) (cut : CutResult) (g : SiteGroup) (rest) (e : Emission)
    (actor : a.agent.cta? = some c) (ranks : s.mem.numRanks = a.numRanks)
    (prog : l.program a.agent = agentProgram a) (readyPC : s.pc a.agent = some (.ready b.start))
    (source : b.start.prepare a (s.mem.view a.agent) = some cut) (nxt : cut.next = some (g,rest))
    (one : g.head.emission a.agent = e) (tail_ : g.tail = []) (empty : Concurrent.Footprint.Empty cut.evaluated.code) :
    step l s (.agent a.agent) (parked s a.agent cut e g rest) ∧
      ∀ p, (parked s a.agent cut e g rest).mem.cell p = s.mem.cell p := by
  unfold Concurrent.Footprint.Empty at empty
  let seg := (agentProgram a).segment b.start
  let replay := Segment.ofStmts a.agent cut.evaluated.code
  let mem := s.mem.setView a.agent cut.evaluated.state
  have ready : prepareIn a b.start s.mem = some cut := by simp [prepareIn,actor,ranks,source]
  have entered : enterDist a b.start s.mem = some s.mem := rfl
  have run : replay.run s.mem = some mem := by
    change (stepStmts _ _).map _ = _
    rw [Cursor.prepare_code_runs source (show b.start.enter (s.mem.view a.agent) = some _ by rfl)]
    rfl
  have rs : replay.reads s.mem = ∅ := by ext p; simp [replay,Segment.ofStmts,empty]
  have ws : replay.writes s.mem = ∅ := by ext p; simp [replay,Segment.ofStmts,empty]
  have sr : seg.run s.mem = some mem := by simpa [seg,agentProgram,ready,entered,replay] using run
  have rs' : seg.reads s.mem = ∅ := by simpa [seg,agentProgram,ready,entered,replay] using rs
  have ws' : seg.writes s.mem = ∅ := by simpa [seg,agentProgram,ready,entered,replay] using ws
  have next_ : ((l.program a.agent).next b.start s.mem).cursor = some (.waiting e [] (rest.resume g)) := by
    simp [prog,agentProgram,ready,nxt,tail_,one,Next.cursor]
  refine ⟨?_,fun p => ?_⟩
  · have step_ := step.segment (l:=l) (s:=s) (pc:=b.start) (seg:=seg) readyPC (by rw [prog]) rfl
      (by intro p hp; simp [rs',ws'] at hp) sr
    simpa only [parked,rs',ws',next_,mem] using step_
  · exact (Segment.ofStmts_footprintSound_of_cta actor cut.evaluated.code).frame _ _ run _ (by rw [ws]; exact id)
private def parkedRead (w : CellWrites) :=
  parked ((stage w).initial base) R rdCut wait_ rdNext.1 rdNext.2
private def bothParked (w : CellWrites) :=
  parked (parkedRead w) W wrCut send_ wrNext.1 wrNext.2

private theorem sameWriterView (w : CellWrites) (frame : ∀ p, (parkedRead w).mem.cell p = base.cell p) :
    (parkedRead w).mem.view W = base.view W := by
  have local_ := DistState.sameLocal_setView_ne base (w:=R) (r:=W) (by decide) rdCut.evaluated.state
  have sameMem : ((parkedRead w).mem.view W).mem = (base.view W).mem := by
    funext n k
    exact frame (ViewName.address W n k)
  change {base.view W with mem := ((parkedRead w).mem.view W).mem} = (parkedRead w).mem.view W at local_
  rw [sameMem] at local_
  exact local_.symm

private theorem prepare_both (w : CellWrites) :
    Run (stage w) ((stage w).initial base) [.agent R,.agent W] (bothParked w) ∧
    ∀ p, (bothParked w).mem.cell p = base.cell p := by
  obtain ⟨reader,frameR⟩ := park (stage w) ((stage w).initial base) rdBody rdArgs _ rdCut rdNext.1 rdNext.2 wait_
    rfl rfl (by rfl) (by rfl) (Classical.choose_spec ReaderCut.first_wait) rfl ReaderCut.one.1 ReaderCut.one.2 ReaderCut.first_code
  have prep : wrBody.start.prepare wrArgs ((parkedRead w).mem.view W) = some wrCut := by
    rw [sameWriterView w frameR]
    rfl'
  obtain ⟨writer,frameW⟩ := park (stage w) (parkedRead w) wrBody wrArgs _ wrCut wrNext.1 wrNext.2 send_
    rfl rfl (by rfl) (by rfl') prep (by rfl') (by rfl') (by rfl')
    (Concurrent.Footprint.all_pure (Concurrent.Footprint.statement_empty 32) _ wrPure)
  exact ⟨.cons reader (.cons writer (.nil _)),fun p => (frameW p).trans (frameR p)⟩

private def outstanding (w : CellWrites) : Outstanding :=
  ⟨W,transfer_,2,some (transfer_.src.map (bothParked w).mem.cell)⟩
private def submitted (w : CellWrites) : Config VeriTile.Dist.Frontend.TritonDist.Cursor :=
  let s := bothParked w
  {s with
    pending := [outstanding w]
    history := s.history ++ [.issued W send_]
    pc := Function.update s.pc W (some (.ready (wrNext.2.resume wrNext.1 [none])))}
private def released (w : CellWrites) : Config VeriTile.Dist.Frontend.TritonDist.Cursor :=
  let s := submitted w
  {s with
    pending := []
    history := s.history ++ [.delivered W transfer_ 2]
    mem := deliverMemory w s.toMachine (outstanding w) ⟨.word sig,.set,1,.shmem .release⟩ 0}

private theorem submit (w : CellWrites) :
    step (stage w) (bothParked w) (.agent W) (submitted w) := by
  apply step.fire (h:=send_) (t:=[]) (k:=wrNext.2.resume wrNext.1) (values:=[none])
  · rfl'
  · simpa using (show W.within W by rfl)
  · apply FireGroup.cons
    · intro k p m accessed
      simp [Event.accesses,transfer_,packet,cells,List.mem_map] at accessed
      obtain ⟨i,_,_,rfl,_⟩ := accessed
      exact ⟨trivial,Or.inr rfl⟩
    · rintro k p m _ ⟨t,flight,_⟩
      change 0 < t.pending [] at flight
      simp [Transfer.pending] at flight
    · rintro (⟨_,h,_⟩ | ⟨_,_,h,_⟩) <;> exact List.not_mem_nil h
    · exact Fire.initiate _ _ (by simp [packet,cells])
    · exact .nil _

private theorem deliver (w : CellWrites) :
    step (stage w) (submitted w) (.delivery 2) (released w) := by
  apply step.deliver (pre:=[]) (post:=[]) (o:=outstanding w) (old:=0)
    (b:=⟨.word sig,.set,1,.shmem .release⟩) rfl rfl
  · intro bad; cases bad
  · simp
  · rintro p eq; cases eq
    simp [outstanding,packet,cells,ready,buffer]
  · intro k p m accessed
    simp [outstanding,Event.accesses,packet,cells,Bump.accesses,List.mem_map] at accessed
    rcases accessed with ⟨i,_,_,rfl,_⟩ | ⟨_,rfl,_⟩
    · exact ⟨trivial,Or.inr rfl⟩
    · exact ⟨trivial,Or.inr rfl⟩
  · simp

open private zipKeys writes_frame writes_hit from bench.dist.tutorials.T04.Proofs.Delivered

private def copied (w : CellWrites) :=
  (List.range 128).foldl (fun (s : DistState) j => w.put s (buffer 0 (256+j))
    ((bothParked w).mem.cell (buffer 2 (256+j)))) (submitted w).mem

private theorem release_mem (w : CellWrites) :
    (released w).mem = w.put (copied w) sig (.of .nat 1) := by
  simp only [released,deliverMemory,outstanding,packet,cells,bumpMem,SignalOp.apply,copied,
    Option.getD_some,List.map_map,zipKeys,List.foldl_map,Function.comp_def]

private theorem release_values (w : CellWrites) :
    (released w).mem.cell sig = .of .nat 1 ∧
    (∀ j : Fin 128, (released w).mem.cell (buffer 0 (256+j.val)) = base.cell (buffer 2 (256+j.val))) ∧
    (released w).mem.cell (buffer 0 384) = base.cell (buffer 0 384) := by
  rw [release_mem]
  refine ⟨w.read_same ..,?_,?_⟩
  · intro j
    rw [w.read_other _ _ _ _ (fun eq => (by decide : ("A" : RegionName) ≠ "ready") (congrArg Addr.region eq))]
    apply writes_hit (p:=buffer 0 (256+j.val))
    · intro k _ eq
      have h := congrArg Addr.offset eq
      change 256+k=256+j.val at h
      have : k=j.val := by omega
      subst k
      exact (prepare_both w).2 _
    · exact Or.inl ⟨j.val,List.mem_range.mpr j.isLt,rfl⟩
  · rw [w.read_other _ _ _ _ (by decide : buffer 0 384 ≠ sig)]
    refine (writes_frame w _ _ _ _ _ ?_).trans ((prepare_both w).2 _)
    intro k hk eq
    have lt := List.mem_range.mp hk
    have off := congrArg Addr.offset eq
    change 384 = 256+k at off
    omega

def handoffHistory : History := [.segment R ∅ ∅,.segment W ∅ ∅,.issued W send_,.delivered W transfer_ 2,.issued R wait_]

private theorem consumes (w : CellWrites) : ∃ f, step (stage w) (released w) (.agent R) f ∧
    f.history=handoffHistory ∧ f.mem=(released w).mem ∧ f.pc R = some (.ready (ReaderCut.resumed extra 1)) := by
  let s := released w
  have word := (release_values w).1
  have fire : Fire (stage w) s.toMachine wait_ s.mem [] (some (.of .nat 1)) := by
    refine Fire.wait R (.word sig) .eq 1 (.shmem .acquire) 1 ?_ rfl
    change (s.mem.cell sig).readAs .nat=_
    rw [show s.mem.cell sig = .of .nat 1 from word]; rfl
  have group : FireGroup (stage w) R s.toMachine [wait_]
      ⟨s.mem,s.history ++ [.issued R wait_],[]⟩ [some (.of .nat 1)] := by
    refine .cons ?_ ?_ ?_ fire (.nil _)
    · intro k p m access
      obtain ⟨_,rfl,_⟩ := (by simpa [wait_,Event.accesses] using access : _ ∧ _ ∧ _)
      exact ⟨trivial,Or.inr rfl⟩
    · rintro k p m access ⟨t,pending,contains⟩
      change 0 < t.pending [(W,.initiate transfer_),(W,.complete transfer_)] at pending
      by_cases eq : transfer_=t
      · subst t; simp [Transfer.pending] at pending
      · simp [Transfer.pending,eq] at pending
    · simp [PendingFence]
  have readerPC : s.pc R = some (.waiting wait_ [] (rdNext.2.resume rdNext.1)) := by
    simp [s,released,submitted,bothParked,parkedRead,parked,Function.update,W,R,lane]
  refine ⟨_,.fire readerPC (by simpa using (show R.within R by rfl)) group,rfl,rfl,?_⟩
  exact Function.update_self R (some (VeriTile.Dist.Cursor.ready (ReaderCut.resumed extra 1))) (released w).pc

private theorem ordered (w : CellWrites) (j : Fin 128) : HB (stage w) handoffHistory (buffer 0 (256+j.val)) 3 4 := by
  refine SyncEdge.hb_of_readsFrom (rel:=(W,.complete transfer_)) (acq:=(R,wait_.event))
    (c:=.word sig) (m:=.shmem .release) ?_ rfl rfl rfl ?_
  · exact ⟨.word sig,.shmem .release,.shmem .acquire,rfl,rfl,rfl,rfl,Or.inl rfl⟩
  · exact ⟨by decide,fun k _ lo hi _ => by omega,by simp [Counter.IsBarrier]⟩

private theorem catRun {l : Launch P} (head : Run l s cs t) (tail_ : Run l t ds u) : Run l s (cs++ds) u := by
  induction head with
  | nil => exact tail_
  | cons h _ ih => exact .cons h (ih tail_)

/-- Issuing the actual blocking put does not publish the counted word. The
remote wait cannot fire at this reachable prefix, and its first input is 7. -/
theorem before_delivery (w : CellWrites) : ∃ s,
    Run (stage w) ((stage w).initial base) [.agent R,.agent W,.agent W] s ∧
    (s.mem.cell (buffer 0 256)).readAs .fp16 = some (some 7) ∧
    (s.mem.cell sig).readAs .nat = some 0 ∧
    ¬ ∃ m pending v, Fire (stage w) s.toMachine wait_ m pending v := by
  let s := submitted w
  have frame (p : Addr) : s.mem.cell p = base.cell p := (prepare_both w).2 p
  have zero : (s.mem.cell sig).readAs .nat = some 0 := by rw [frame]; rfl
  refine ⟨s,catRun (prepare_both w).1 (.cons (submit w) (.nil _)),by rw [frame]; rfl,zero,?_⟩
  rintro ⟨m,q,v,h⟩
  cases h with
  | wait _ _ _ _ _ old read enabled =>
    change (s.mem.cell sig).readAs .nat = some old at read
    rw [zero] at read
    cases Option.some.inj read
    exact (by decide : (0 : Nat) ≠ 1) enabled

/-- At this supported two-node geometry the actual K18 CTA releases all 128
FP16 words, then the matching source wait fires and returns the counted one.
All destination words are read back and the next word stays at its initial value. -/
theorem source_handoff (w : CellWrites) : ∃ f,
    Run (stage w) ((stage w).initial base) [.agent R,.agent W,.agent W,.delivery 2,.agent R] f ∧
    f.history = handoffHistory ∧ f.mem.cell sig = .of .nat 1 ∧
    (∀ j : Fin 128, f.mem.cell (buffer 0 (256+j.val)) = base.cell (buffer 2 (256+j.val)) ∧
      HB (stage w) f.history (buffer 0 (256+j.val)) 3 4) ∧
    f.mem.cell (buffer 0 384) = base.cell (buffer 0 384) ∧
    (∃ rest, f.pc R = some (.ready (ReaderCut.resumed rest 1)) ∧
      Concurrent.readiness (ReaderCut.resumed rest 1) ReaderCut.innerStop.p.state = some Bool.true) := by
  obtain ⟨f,step_,history,mem,continued⟩ := consumes w
  have suffix := Run.cons (submit w) (.cons (deliver w) (.cons step_ (.nil _)))
  obtain ⟨pre,_⟩ := prepare_both w
  have run := catRun pre suffix
  obtain ⟨ready_,data,frame⟩ := release_values w
  exact ⟨f,run,history,mem ▸ ready_,fun j => ⟨mem ▸ data j,history ▸ ordered w j⟩,mem ▸ frame,extra,continued,(ReaderCut.returned_ready _).1⟩

#axiomsClean source_handoff
#axiomsClean before_delivery
#print_trust_assumptions source_handoff

end
end VeriTile.Bench.T07.Publication
