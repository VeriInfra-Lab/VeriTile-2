import bench.dist.tutorials.T07.Proofs.PublicationSources
import bench.dist.tutorials.T04.Proofs.Delivered
import VeriTile.Dist.HB
/-! A complete K18 issuer and the complete repaired K17 first cut participate
in two-CTA prefixes of four- and six-rank models. The transfer snapshots FP16 inputs,
copies all 128 physical cells, then releases a single counted ready word.
The proof stops at the consumer's first successful acquire. -/
namespace VeriTile.Bench.T07.Publication
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
noncomputable section
set_option maxRecDepth 200000
set_option maxHeartbeats 2000000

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
private theorem catRun {l : Launch P} (head : Run l s cs t) (tail_ : Run l t ds u) : Run l s (cs++ds) u := by
  induction head with
  | nil => exact tail_
  | cons h _ ih => exact .cons h (ih tail_)

namespace DirectGrid
private noncomputable def extra (grid : DirectGrid) := Classical.choose (ReaderCut.first_wait grid)
private def rdNext (grid : DirectGrid) := ((ReaderCut.innerStop grid).g,{(ReaderCut.innerStop grid).k with work:=(ReaderCut.innerStop grid).k.work ++ (extra grid)})
private def rdCut (grid : DirectGrid) : CutResult := ⟨(ReaderCut.innerStop grid).p,some grid.rdNext⟩
private def wrCut (grid : DirectGrid) := (wrBody.start.prepare grid.wrArgs (grid.base.view grid.W)).get (by cases grid <;> rfl')
private def wrNext (grid : DirectGrid) := grid.wrCut.next.get (by cases grid <;> rfl')
private theorem wrPure (grid : DirectGrid) : grid.wrCut.evaluated.code.all (Concurrent.Footprint.statement 32) = Bool.true := by cases grid <;> rfl'
private def parkedRead (grid : DirectGrid) (w : CellWrites) :=
  parked ((stage grid w).initial grid.base) R grid.rdCut wait_ grid.rdNext.1 grid.rdNext.2
private def bothParked (grid : DirectGrid) (w : CellWrites) :=
  parked (parkedRead grid w) grid.W grid.wrCut grid.send_ grid.wrNext.1 grid.wrNext.2

private theorem sameWriterView (grid : DirectGrid) (w : CellWrites) (frame : ∀ p, (parkedRead grid w).mem.cell p = grid.base.cell p) :
    (parkedRead grid w).mem.view grid.W = grid.base.view grid.W := by
  have local_ := DistState.sameLocal_setView_ne grid.base (w:=R) (r:=grid.W) (by cases grid <;> decide) grid.rdCut.evaluated.state
  have sameMem : ((parkedRead grid w).mem.view grid.W).mem = (grid.base.view grid.W).mem := by
    funext n k
    exact frame (ViewName.address grid.W n k)
  change {grid.base.view grid.W with mem := ((parkedRead grid w).mem.view grid.W).mem} = (parkedRead grid w).mem.view grid.W at local_
  rw [sameMem] at local_
  exact local_.symm

private theorem prepare_both (grid : DirectGrid) (w : CellWrites) :
    Run (stage grid w) ((stage grid w).initial grid.base) [.agent R,.agent grid.W] (bothParked grid w) ∧
    ∀ p, (bothParked grid w).mem.cell p = grid.base.cell p := by
  obtain ⟨reader,frameR⟩ := park (stage grid w) ((stage grid w).initial grid.base) grid.rdBody grid.rdArgs _ grid.rdCut grid.rdNext.1 grid.rdNext.2 wait_
    rfl rfl (by rfl) (by rfl) (Classical.choose_spec (ReaderCut.first_wait grid)) rfl (ReaderCut.one grid).1 (ReaderCut.one grid).2 (ReaderCut.first_code grid)
  have prep : wrBody.start.prepare grid.wrArgs ((parkedRead grid w).mem.view grid.W) = some grid.wrCut := by
    rw [sameWriterView grid w frameR]
    cases grid <;> rfl'
  obtain ⟨writer,frameW⟩ := park (stage grid w) (parkedRead grid w) wrBody grid.wrArgs _ grid.wrCut grid.wrNext.1 grid.wrNext.2 grid.send_
    rfl rfl (by cases grid <;> rfl) (by cases grid <;> rfl') prep (by cases grid <;> rfl') (by cases grid <;> rfl') (by cases grid <;> rfl')
    (Concurrent.Footprint.all_pure (Concurrent.Footprint.statement_empty 32) _ (wrPure grid))
  exact ⟨.cons reader (.cons writer (.nil _)),fun p => (frameW p).trans (frameR p)⟩

private def outstanding (grid : DirectGrid) (w : CellWrites) : Outstanding :=
  ⟨grid.W,transfer_,2,some (transfer_.src.map (bothParked grid w).mem.cell)⟩
private def submitted (grid : DirectGrid) (w : CellWrites) : Config VeriTile.Dist.Frontend.TritonDist.Cursor :=
  let s := bothParked grid w
  {s with
    pending := [outstanding grid w]
    history := s.history ++ [.issued grid.W grid.send_]
    pc := Function.update s.pc grid.W (some (.ready (grid.wrNext.2.resume grid.wrNext.1 [none])))}
private def released (grid : DirectGrid) (w : CellWrites) : Config VeriTile.Dist.Frontend.TritonDist.Cursor :=
  let s := submitted grid w
  {s with
    pending := []
    history := s.history ++ [.delivered grid.W transfer_ 2]
    mem := deliverMemory w s.toMachine (outstanding grid w) ⟨.word sig,.set,1,.shmem .release⟩ 0}

private theorem submit (grid : DirectGrid) (w : CellWrites) :
    step (stage grid w) (bothParked grid w) (.agent grid.W) (submitted grid w) := by
  apply step.fire (h:=grid.send_) (t:=[]) (k:=grid.wrNext.2.resume grid.wrNext.1) (values:=[none])
  · cases grid <;> rfl'
  · simpa using (show grid.W.within grid.W by rfl)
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

private theorem deliver (grid : DirectGrid) (w : CellWrites) :
    step (stage grid w) (submitted grid w) (.delivery 2) (released grid w) := by
  apply step.deliver (pre:=[]) (post:=[]) (o:=outstanding grid w) (old:=0)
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

private def copied (grid : DirectGrid) (w : CellWrites) :=
  (List.range 128).foldl (fun (s : DistState) j => w.put s (buffer 0 (256+j))
    ((bothParked grid w).mem.cell (buffer 2 (256+j)))) (submitted grid w).mem

private theorem release_mem (grid : DirectGrid) (w : CellWrites) :
    (released grid w).mem = w.put (copied grid w) sig (.of .nat 1) := by
  simp only [released,deliverMemory,outstanding,packet,cells,bumpMem,SignalOp.apply,copied,
    Option.getD_some,List.map_map,zipKeys,List.foldl_map,Function.comp_def]

private theorem release_values (grid : DirectGrid) (w : CellWrites) :
    (released grid w).mem.cell sig = .of .nat 1 ∧
    (∀ j : Fin 128, (released grid w).mem.cell (buffer 0 (256+j.val)) = grid.base.cell (buffer 2 (256+j.val))) ∧
    (released grid w).mem.cell (buffer 0 384) = grid.base.cell (buffer 0 384) := by
  rw [(release_mem grid)]
  refine ⟨w.read_same ..,?_,?_⟩
  · intro j
    rw [w.read_other _ _ _ _ (fun eq => (by decide : ("A" : RegionName) ≠ "ready") (congrArg Addr.region eq))]
    apply writes_hit (p:=buffer 0 (256+j.val))
    · intro k _ eq
      have h := congrArg Addr.offset eq
      change 256+k=256+j.val at h
      have : k=j.val := by omega
      subst k
      exact (prepare_both grid w).2 _
    · exact Or.inl ⟨j.val,List.mem_range.mpr j.isLt,rfl⟩
  · rw [w.read_other _ _ _ _ (by decide : buffer 0 384 ≠ sig)]
    refine (writes_frame w _ _ _ _ _ ?_).trans ((prepare_both grid w).2 _)
    intro k hk eq
    have lt := List.mem_range.mp hk
    have off := congrArg Addr.offset eq
    change 384 = 256+k at off
    omega

def handoffHistory (grid : DirectGrid) : History := [.segment R ∅ ∅,.segment grid.W ∅ ∅,.issued grid.W grid.send_,.delivered grid.W transfer_ 2,.issued R wait_]

private theorem consumes (grid : DirectGrid) (w : CellWrites) : ∃ f, step (stage grid w) (released grid w) (.agent R) f ∧
    f.history=(handoffHistory grid) ∧ f.mem=(released grid w).mem ∧ f.pc R = some (.ready ((ReaderCut.resumed grid) (extra grid) 1)) := by
  let s := released grid w
  have word := (release_values grid w).1
  have fire : Fire (stage grid w) s.toMachine wait_ s.mem [] (some (.of .nat 1)) := by
    refine Fire.wait R (.word sig) .eq 1 (.shmem .acquire) 1 ?_ rfl
    change (s.mem.cell sig).readAs .nat=_
    rw [show s.mem.cell sig = .of .nat 1 from word]; rfl
  have group : FireGroup (stage grid w) R s.toMachine [wait_]
      ⟨s.mem,s.history ++ [.issued R wait_],[]⟩ [some (.of .nat 1)] := by
    refine .cons ?_ ?_ ?_ fire (.nil _)
    · intro k p m access
      obtain ⟨_,rfl,_⟩ := (by simpa [wait_,Event.accesses] using access : _ ∧ _ ∧ _)
      exact ⟨trivial,Or.inr rfl⟩
    · rintro k p m access ⟨t,pending,contains⟩
      change 0 < t.pending [(grid.W,.initiate transfer_),(grid.W,.complete transfer_)] at pending
      by_cases eq : transfer_=t
      · subst t; simp [Transfer.pending] at pending
      · simp [Transfer.pending,eq] at pending
    · simp [PendingFence]
  have readerPC : s.pc R = some (.waiting wait_ [] (grid.rdNext.2.resume grid.rdNext.1)) := by
    simp [s,released,submitted,bothParked,parkedRead,parked,Function.update,W,R,lane]
  refine ⟨_,.fire readerPC (by simpa using (show R.within R by rfl)) group,rfl,rfl,?_⟩
  exact Function.update_self R (some (VeriTile.Dist.Cursor.ready ((ReaderCut.resumed grid) (extra grid) 1))) (released grid w).pc

private theorem ordered (grid : DirectGrid) (w : CellWrites) (j : Fin 128) : HB (stage grid w) (handoffHistory grid) (buffer 0 (256+j.val)) 3 4 := by
  refine SyncEdge.hb_of_readsFrom (rel:=(grid.W,.complete transfer_)) (acq:=(R,wait_.event))
    (c:=.word sig) (m:=.shmem .release) ?_ rfl rfl rfl ?_
  · exact ⟨.word sig,.shmem .release,.shmem .acquire,rfl,rfl,rfl,rfl,Or.inl rfl⟩
  · exact ⟨by cases grid <;> decide,fun k _ lo hi _ => by omega,by simp [Counter.IsBarrier]⟩

/-- Issuing the actual blocking put does not publish the counted word. The
remote wait cannot fire at this reachable prefix, and its first input is 7. -/
theorem before_delivery (grid : DirectGrid) (w : CellWrites) : ∃ s,
    Run (stage grid w) ((stage grid w).initial grid.base) [.agent R,.agent grid.W,.agent grid.W] s ∧
    (s.mem.cell (buffer 0 256)).readAs .fp16 = some (some 7) ∧
    (s.mem.cell sig).readAs .nat = some 0 ∧
    ¬ ∃ m pending v, Fire (stage grid w) s.toMachine wait_ m pending v := by
  let s := submitted grid w
  have frame (p : Addr) : s.mem.cell p = grid.base.cell p := (prepare_both grid w).2 p
  have zero : (s.mem.cell sig).readAs .nat = some 0 := by rw [frame]; rfl
  refine ⟨s,catRun (prepare_both grid w).1 (.cons (submit grid w) (.nil _)),by rw [frame]; rfl,zero,?_⟩
  rintro ⟨m,q,v,h⟩
  cases h with
  | wait _ _ _ _ _ old read enabled =>
    change (s.mem.cell sig).readAs .nat = some old at read
    rw [zero] at read
    cases Option.some.inj read
    exact (by decide : (0 : Nat) ≠ 1) enabled

/-- At either supported direct geometry the actual K18 CTA releases all 128
FP16 words, then the matching source wait fires and returns the counted one.
All destination words are read back and the next word stays at its initial value. -/
theorem source_handoff (grid : DirectGrid) (w : CellWrites) : ∃ f,
    Run (stage grid w) ((stage grid w).initial grid.base) [.agent R,.agent grid.W,.agent grid.W,.delivery 2,.agent R] f ∧
    f.history = (handoffHistory grid) ∧ f.mem.cell sig = .of .nat 1 ∧
    (∀ j : Fin 128, f.mem.cell (buffer 0 (256+j.val)) = grid.base.cell (buffer 2 (256+j.val)) ∧
      HB (stage grid w) f.history (buffer 0 (256+j.val)) 3 4) ∧
    f.mem.cell (buffer 0 384) = grid.base.cell (buffer 0 384) ∧
    (∃ rest, f.pc R = some (.ready ((ReaderCut.resumed grid) rest 1)) ∧
      Concurrent.readiness ((ReaderCut.resumed grid) rest 1) (ReaderCut.innerStop grid).p.state = some Bool.true) := by
  obtain ⟨f,step_,history,mem,continued⟩ := consumes grid w
  have suffix := Run.cons (submit grid w) (.cons (deliver grid w) (.cons step_ (.nil _)))
  obtain ⟨pre,_⟩ := prepare_both grid w
  have run := catRun pre suffix
  obtain ⟨ready_,data,frame⟩ := release_values grid w
  exact ⟨f,run,history,mem ▸ ready_,fun j => ⟨mem ▸ data j,history ▸ ordered grid w j⟩,mem ▸ frame,(extra grid),continued,((ReaderCut.returned_ready grid) _).1⟩

end DirectGrid

abbrev handoffHistory := DirectGrid.handoffHistory .twoNodes

theorem before_delivery (w : CellWrites) : ∃ s,
    Run (stage w) ((stage w).initial base) [.agent R,.agent W,.agent W] s ∧
    (s.mem.cell (buffer 0 256)).readAs .fp16 = some (some 7) ∧
    (s.mem.cell sig).readAs .nat = some 0 ∧
    ¬ ∃ m pending v, Fire (stage w) s.toMachine wait_ m pending v := DirectGrid.before_delivery .twoNodes w

theorem source_handoff (w : CellWrites) : ∃ f,
    Run (stage w) ((stage w).initial base) [.agent R,.agent W,.agent W,.delivery 2,.agent R] f ∧
    f.history = handoffHistory ∧ f.mem.cell sig = .of .nat 1 ∧
    (∀ j : Fin 128, f.mem.cell (buffer 0 (256+j.val)) = base.cell (buffer 2 (256+j.val)) ∧
      HB (stage w) f.history (buffer 0 (256+j.val)) 3 4) ∧
    f.mem.cell (buffer 0 384) = base.cell (buffer 0 384) ∧
    (∃ rest, f.pc R = some (.ready (ReaderCut.resumed rest 1)) ∧
      Concurrent.readiness (ReaderCut.resumed rest 1) ReaderCut.innerStop.p.state = some Bool.true) := DirectGrid.source_handoff .twoNodes w

#axiomsClean source_handoff
#axiomsClean before_delivery
#print_trust_assumptions source_handoff

end
end VeriTile.Bench.T07.Publication
