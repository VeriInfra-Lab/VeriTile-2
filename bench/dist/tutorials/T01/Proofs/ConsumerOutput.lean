import bench.dist.tutorials.T01.Proofs.ConsumerHandoff
/-! Actual fixed T01 consumer payload after its first released word under EQ.
The host fixture launches two ranks and twenty CTAs on each rank. Twelve
producer choices publish the first tile and its word. In three consumer
choices PE1 CTA16 parks, fires its EQ1 wait, then copies all 128 released
lanes into the local output. The public readback checks each physical
address against PE0's original FP32 input. The witness uses the concrete
cell writer, algorithm-real payload projection and natural-valued signal
cells. Raw host int64 signal admission, later items, arbitrary schedules
and terminal output are separate obligations. -/
namespace VeriTile.Bench.T01.Fixed.ConsumerOutput
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist Execution HandoffExecution

open private emitted from bench.dist.tutorials.T01.Proofs.ConsumerPrefix
set_option maxRecDepth 75000
set_option maxHeartbeats 1500000

/-- The implemented physical single-cell writer preserves rank geometry. -/
def physicalWriter : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := s.cell_putCell_ne h v
  local_frame _ _ _ a := by cases a <;> rfl
  commute s _ _ u v h := s.putCell_commute h u v
private abbrev args := launchArgs .eq 2 1 16
private noncomputable def cursor := (emitted .eq).2.resume (emitted .eq).1 [some (.of .nat 1)]
private noncomputable def entryCut := (((body 2 1).start).prepare args ((afterRelease physicalWriter).mem.view consumer0)).get (by rfl')
private noncomputable def inputState := entryCut.evaluated.state
/-- Exact memory immediately after the consumer prologue and EQ1 acquisition. -/
noncomputable def consumerMemory := (afterRelease physicalWriter).mem.setView consumer0 inputState
private theorem readback_view : consumerMemory.view consumer0 = inputState := by
  apply DistState.view_setView_after_stepStmts (c := ⟨1,[16]⟩) rfl _ entryCut.evaluated.code
  exact Cursor.prepare_code_runs (pc := (body 2 1).start) (args := args) (cut := entryCut) (by rfl') rfl
private def firstNodes (w : Work) := match w with | .code nodes => nodes | _ => []
private def codeAt (node : Node) := match node with | .code stmts => stmts | _ => []
private noncomputable def initial := cursor.work.take 2
private noncomputable def nodes := (cursor.work[2]?).toList.flatMap firstNodes
private noncomputable def copyCode := (nodes[2]?).toList.flatMap codeAt
private noncomputable def prefixBeforeStore : List Work := initial ++
  [.code (nodes.take 2 ++ [.code (copyCode.take 2)])]
private noncomputable def loadedCandidate := {cursor with work := prefixBeforeStore}.prepare args inputState
private noncomputable def loaded := (loadedCandidate.get (by rfl')).evaluated.state
private noncomputable def actual := copyCode.drop 2
private theorem actual_store : actual = Output.receive.drop 1 := by rfl'
private noncomputable def prefixBeforeRead : List Work := initial ++
  [.code (nodes.take 2 ++ [.code (copyCode.take 1)])]
private noncomputable def preread := (({cursor with work := prefixBeforeRead}.prepare args inputState).get (by rfl')).evaluated.state
private theorem ireg : preread.regs .int [] "queue_offset" = some (Tile.scalar (0 : Int)) := by rfl'
private theorem src : preread.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue":RegionName), (0:Nat))) := by rfl'
private theorem off : preread.regs .nat [128] "offs" =
    some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
private theorem localQueue (s : DistState) (k : Nat) :
    (s.view consumer0).mem "queue" k = s.cell ⟨.global 1,"queue",k⟩ := by rfl'
private theorem beforeLoadMem : preread.mem = ((afterRelease physicalWriter).mem.view consumer0).mem := by rfl'
private theorem queueCell (k : Fin 128) : preread.mem "queue" k.val = .real 11 :=
  ((congrFun (congrFun beforeLoadMem "queue") k.val).trans
    (localQueue (afterRelease physicalWriter).mem k.val)).trans (released_payload physicalWriter k).2
open Output
open private ptr baseWord output from bench.dist.tutorials.T01.Proofs.Output
private def loadOp : Op .real [128] := .load .real (ptr "queue_ptr" "queue_offset") .none
private theorem value_source : loaded.regs .real [128] "data" = evalOp loadOp preread := by rfl'
private theorem load_eq : evalOp loadOp preread = some ⟨fun _ => some (11 : ℝ)⟩ := by
  simp [-Tile.scalar_eta,loadOp,ptr,baseWord,evalOp,src,ireg,off,Tile.ptrAdd,Tile.bop,Tile.scalar,
    NumericDType.mul,Broadcast.leftIndex,Broadcast.rightIndex,BlockState.readMemValue_real,BlockState.readMem,queueCell]
private theorem dataReg : loaded.regs .real [128] "data" = some ⟨fun _ => some (11 : ℝ)⟩ :=
  value_source.trans load_eq

private noncomputable def afterStore : BlockState :=
  (TileShape.allIndices [128]).foldl (fun (s : BlockState) (k : TileIndex [128]) =>
    s.writeMemTyped .real "output" k.1.val ((some (11 : ℝ)) : WithBot ℝ)) loaded
private theorem store_runs : stepStmts actual loaded = some afterStore := by
  have idx : loaded.regs .int [] "i" = some (Tile.scalar (0 : Int)) := by rfl'
  have offsets : loaded.regs .nat [128] "offs" = some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
  rw [actual_store]
  change stepStmts [.store .real [128] output (.ref .real [128] "data") .none] loaded = _
  simp [-Tile.scalar_eta,stepStmts,stepStmt,evalOp,afterStore,dataReg,idx,offsets,output,
    baseWord,Tile.bop,Tile.scalar,NumericDType.mul,NumericDType.add,Broadcast.leftIndex,
    Broadcast.rightIndex,Region.cast]
open private fold_cells readback from bench.dist.tutorials.T01.Proofs.Output
private theorem stored_lane (k : Fin 128) : afterStore.mem "output" k.val = .real 11 := by
  have e := fold_cells (TileShape.allIndices [128]) "output" 0 (fun _ => (11:ℝ)) (k,PUnit.unit) loaded
  rw [if_pos (TileShape.mem_allIndices [128] (k,PUnit.unit))] at e
  simpa [afterStore] using e
/-- Concrete physical output memory of the actual consumer slice. -/
noncomputable def outputMemory := consumerMemory.setView consumer0 afterStore
/-- Physical PE1 output written by this source block, in the algorithm view. -/
theorem output_lane (k : Fin 128) : outputMemory.cell ⟨.global 1,"output",k.val⟩ = .real 11 := by
  have loc : ViewName.address consumer0 "output" k.val = ⟨.global 1,"output",k.val⟩ := by rfl'
  rw [←loc]; change ((consumerMemory.setView (.cta ⟨1,[16]⟩) afterStore).cell
    (ViewName.address (.cta ⟨1,[16]⟩) "output" k.val)) = _
  rw [readback,stored_lane]
open private visitWork visitNodes visitNode Advance Advance.more Advance.cut Prefix.run from VeriTile.Dist.Frontend.TritonDist.Segments
private noncomputable def boundPrefix := (({cursor with work := initial}.prepare args inputState).get (by rfl')).evaluated
private noncomputable def boundPC : VeriTile.Dist.Frontend.TritonDist.Cursor :=
  {cursor with work := [], returned := none, waits := 9 :: cursor.waits }
private noncomputable def afterNodes (p : Prefix) (pc : VeriTile.Dist.Frontend.TritonDist.Cursor) (nodes' : List Node) : Option CutResult := do
  let a ← visitNodes args nodes' p pc
  match a with
  | Advance.more t c => visitWork args (cursor.work.drop 3) t c
  | Advance.cut t evt c => return ⟨t,some (evt,{c with work := c.work ++ cursor.work.drop 3})⟩

private noncomputable def binding := (cursor.work[1]?).toList.flatMap fun w => (firstNodes w).flatMap codeAt
private theorem rawWork : cursor.work = Work.finishWait 9 :: .code [.code binding] :: .code nodes :: cursor.work.drop 3 := by rfl'
private theorem boundRun : Prefix.run ⟨inputState,[]⟩ binding = some boundPrefix := by rfl'
private theorem factor1 : cursor.prepare args inputState = afterNodes boundPrefix boundPC nodes := by
  have valid : cursor.wholeSimt = Bool.false := by rfl'
  have entered : cursor.enter inputState = some inputState := by rfl'
  have launch : (args.agent.cta?.isSome && decide (args.agent.rankOf < args.numRanks)) = Bool.true := by rfl'
  unfold Cursor.prepare
  simp only [valid,Bool.not_false,Bool.true_or,Bool.and_true,entered,launch,guard,ite_true,bind,pure,Option.bind_some]
  conv => lhs; rw [rawWork]
  simp [visitWork,visitNodes,visitNode,boundRun,afterNodes,boundPC,valid]
  congr 1

private noncomputable def firstTwo := visitNodes args (nodes.take 2) boundPrefix boundPC
private noncomputable def parts : Prefix × VeriTile.Dist.Frontend.TritonDist.Cursor := match firstTwo with
  | some (Advance.more p k) => (p,k)
  | _ => (boundPrefix,boundPC)
private theorem two : firstTwo = some (Advance.more parts.1 parts.2) := by rfl'
open private append_more from bench.dist.tutorials.T01.Proofs.FirstHandoff
private theorem factor2 : cursor.prepare args inputState = afterNodes parts.1 parts.2 (nodes.drop 2) := by
  rw [factor1]
  unfold afterNodes
  conv => lhs; rw [← List.take_append_drop 2 nodes, append_more _ _ _ _ _ _ _ two]

open private stepPrefixCode from VeriTile.Dist.Frontend.TritonDist.Segments
private noncomputable def stored : Prefix := ⟨afterStore,parts.1.code ++ copyCode⟩
private theorem codeRun : Prefix.run parts.1 copyCode = some stored := by
  have access : noAtomicStmts copyCode = Bool.true := by rfl'
  have before : stepStmts (copyCode.take 2) parts.1.state = some loaded := by
    rw [←stepPrefixCode_eq]; rfl'
  have eqn : stepStmts copyCode parts.1.state = some afterStore := by
    calc stepStmts copyCode parts.1.state = stepStmts ((copyCode.take 2) ++ actual) parts.1.state :=
            congrArg (fun xs => stepStmts xs parts.1.state) (List.take_append_drop 2 copyCode).symm
         _ = _ := (stepStmts.append_some before).trans store_runs
  simp [Prefix.run,access,stepPrefixCode_eq,eqn,stored]
private theorem atBarrier : cursor.prepare args inputState = afterNodes stored parts.2 (nodes.drop 3) := by
  rw [factor2]
  have shape : nodes.drop 2 = Node.code copyCode :: nodes.drop 3 := by rfl'
  simp [afterNodes,shape,visitNodes,visitNode,codeRun]

private noncomputable def barrierCut := (afterNodes stored parts.2 (nodes.drop 3)).get (by rfl')
private theorem prepared : cursor.prepare args (consumerMemory.view consumer0) = some barrierCut := by
  rw [readback_view,atBarrier]; rfl'
private theorem post : barrierCut.evaluated.state = afterStore := by rfl'

open private skipHeader lanesAt from bench.dist.tutorials.T01.Proofs.HandoffExecution
open private prologueStmt from bench.dist.tutorials.T01.Proofs.Execution
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram
private noncomputable def hdr := barrierCut.evaluated.code.take (barrierCut.evaluated.code.length - 2)
private theorem splitCode : barrierCut.evaluated.code = hdr ++ receive := by rfl'
private theorem pureHeader : hdr.all prologueStmt = Bool.true := by rfl'
private theorem headerRun : stepStmts hdr inputState = some preread := by rw [←stepPrefixCode_eq]; rfl'
private theorem loadFoot : stmtFoot (.assign .real [128] "data" loadOp) preread = (lanesAt "queue",∅) := by
  simp [-Tile.scalar_eta,stmtFoot,loadOp,ptr,baseWord,opReads,accessCells,MaskOpt.Active,evalOp,src,ireg,off,
    Tile.bop,Tile.scalar,NumericDType.mul,Broadcast.leftIndex,Broadcast.rightIndex,lanesAt]
private theorem storeFoot : stmtFoot (.store .real [128] output (.ref .real [128] "data") .none)
    loaded = (∅,lanesAt "output") := by
  have idx : loaded.regs .int [] "i" = some (Tile.scalar (0 : Int)) := by rfl'
  have offsets : loaded.regs .nat [128] "offs" = some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
  simp [-Tile.scalar_eta,stmtFoot,memReads,maskReads,output,baseWord,opReads,accessCells,MaskOpt.Active,
    evalOp,idx,offsets,Tile.bop,Tile.scalar,NumericDType.mul,NumericDType.add,
    Broadcast.leftIndex,Broadcast.rightIndex,Region.cast,lanesAt]
private theorem wholeFoot : stmtsFoot barrierCut.evaluated.code inputState = (lanesAt "queue",lanesAt "output") := by
  rw [splitCode,skipHeader hdr receive inputState preread pureHeader headerRun]
  have loadStep : stepStmt (.assign .real [128] "data" loadOp) preread = some loaded := by
    rw [stepStmt]; rfl'
  let store : Stmt := .store .real [128] output (.ref .real [128] "data") .none
  change stmtsFoot (.assign .real [128] "data" loadOp :: store :: []) preread = _
  rw [stmtsFoot,loadFoot,loadStep]
  change Foot.seq (lanesAt "queue",∅) (stmtsFoot [store] loaded) = _
  rw [stmtsFoot,show stmtFoot store loaded = (∅,lanesAt "output") from storeFoot]
  cases stepStmt store loaded <;> simp [stmtsFoot,Foot.seq]

private theorem ready : prepareIn args cursor consumerMemory = some barrierCut := by
  have hc : args.agent.cta?.isSome = Bool.true := by rfl'
  have rn : consumerMemory.numRanks = args.numRanks := by rfl'
  simp only [prepareIn,hc,rn,guard,ite_true,bind,pure,Option.bind_some]
  exact prepared
private theorem start : enterDist args cursor consumerMemory = some consumerMemory := by
  have h : cursor.returned = none := by rfl'
  simp [enterDist,h]

/-- Execute the entire real source segment reached after the consumer EQ1
returns. Its memory is the concrete readback used by the statement below. -/
theorem segment_run :
    (((hostLaunch .eq physicalWriter).program consumer0).segment
      (ConsumerHandoff.consumerContinue [some (.of .nat 1)])).run consumerMemory = some outputMemory := by
  have entered : cursor.enter (consumerMemory.view consumer0) = some (consumerMemory.view consumer0) := by rfl'
  have run := Cursor.prepare_code_runs (pc := cursor) (args := args) (cut := barrierCut) prepared entered
  have bridge : ((agentProgram args).segment cursor).run consumerMemory =
      (Segment.ofStmts consumer0 barrierCut.evaluated.code).run consumerMemory := by
    simp [agentProgram,ready,start]
    rfl
  change ((agentProgram args).segment cursor).run consumerMemory = _
  rw [bridge,Segment.ofStmts_run_view,run,post]; rfl

/-- Every address read or written by the resumed block is accessible to the consumer CTA on PE1. -/
theorem segment_local :
    let seg := ((hostLaunch .eq physicalWriter).program consumer0).segment (ConsumerHandoff.consumerContinue [some (.of .nat 1)])
    ∀ p, p ∈ seg.reads consumerMemory ∪ seg.writes consumerMemory →
      AccessibleAt (hostLaunch .eq physicalWriter).symm consumer0 p := by
  dsimp only
  intro p h
  let replay := Segment.ofStmts consumer0 barrierCut.evaluated.code
  have pair : ((agentProgram args).segment cursor).reads consumerMemory = replay.reads consumerMemory ∧
      ((agentProgram args).segment cursor).writes consumerMemory = replay.writes consumerMemory := by
    simp [agentProgram,ready,start,replay]; exact ⟨rfl,rfl⟩
  change p ∈ ((agentProgram args).segment cursor).reads consumerMemory ∪
    ((agentProgram args).segment cursor).writes consumerMemory at h
  rw [pair.1,pair.2] at h
  have hw : stmtsFoot barrierCut.evaluated.code (consumerMemory.view consumer0) =
      (lanesAt "queue",lanesAt "output") := by rw [readback_view]; exact wholeFoot
  rcases h with ⟨q,hq,eq⟩ | ⟨q,hq,eq⟩
  · change q ∈ (stmtsFoot barrierCut.evaluated.code (consumerMemory.view consumer0)).1 at hq
    rw [hw] at hq
    obtain ⟨k,rfl⟩ := hq
    subst p
    have addr : ViewName.address consumer0 "queue" k.val = ⟨.global 1,"queue",k.val⟩ := by rfl'
    rw [addr]; exact ⟨trivial,Or.inl rfl⟩
  · change q ∈ (stmtsFoot barrierCut.evaluated.code (consumerMemory.view consumer0)).2 at hq
    rw [hw] at hq
    obtain ⟨k,rfl⟩ := hq
    subst p
    have addr : ViewName.address consumer0 "output" k.val = ⟨.global 1,"output",k.val⟩ := by rfl'
    rw [addr]; exact ⟨trivial,Or.inl rfl⟩

private theorem mem_of_prepared (c : CutResult)
    (hp : (body 2 1).start.prepare args ((afterRelease physicalWriter).mem.view consumer0) = some c) :
    (afterRelease physicalWriter).mem.setView consumer0 c.evaluated.state = consumerMemory := by
  have seen : (body 2 1).start.prepare args ((afterRelease physicalWriter).mem.view consumer0) = some entryCut := by rfl'
  rw [seen] at hp; cases hp; rfl

/-- Compare the checked consumer output to the source rank’s typed FP32 input. -/
theorem fp32_output (k : Fin 128) :
    fp32At? outputMemory ⟨.global 1,"output",k.val⟩ = some (typedFixture.cell ⟨.global 0,"input",k.val⟩) := by
  unfold fp32At?; rw [output_lane]; rfl

#axiomsClean output_lane
#axiomsClean segment_run
#axiomsClean segment_local
#axiomsClean fp32_output

open Execution FirstHandoff HandoffExecution ConsumerHandoff
open private appendOne arrival ctaWait shmemFence sysFence from bench.dist.tutorials.T01.Proofs.HandoffExecution
/-- The precise source continuation and physical memory after the first consumer
copy. This permits further steps in the same host schedule. -/
theorem first_output_cut :
    let l := hostLaunch .eq physicalWriter
    ∃ f, Run l (l.initial hostState)
      (List.replicate 12 (.agent producer0) ++ List.replicate 3 (.agent consumer0)) f ∧
      f.mem = outputMemory ∧
      f.trace = (afterRelease physicalWriter).trace ++ [(consumer0,firstWait .eq 1 0 1)] ∧
      f.pc consumer0 =
        ((l.program consumer0).next (consumerContinue [some (.of .nat 1)]) consumerMemory).cursor := by
  dsimp only
  let l := hostLaunch .eq physicalWriter
  let s := afterRelease physicalWriter
  obtain ⟨p,f,c,prepared,mem,_,_,_,_,run,resumed,hist,_,_⟩ := physical_acquire physicalWriter rfl
  have fm : f.mem = consumerMemory := mem.trans (mem_of_prepared c prepared)
  let pc := consumerContinue [some (.of .nat 1)]
  let seg := (l.program consumer0).segment pc
  let final : Config Cursor := { f with
    mem := outputMemory
    history := f.history ++ [.segment consumer0 (seg.reads f.mem) (seg.writes f.mem)]
    pc := Function.update f.pc consumer0 (((l.program consumer0).next pc f.mem).cursor) }
  have tr : s.trace = [(producer0,firstWait .eq 1 0 0),(producer0,arrival.event),
      (producer0,ctaWait.event),(producer0,shmemFence.event),(producer0,sysFence.event),
      (producer0,producerRelease.event)] := by rfl'
  have ft : f.trace = s.trace ++ [(consumer0, firstWait .eq 1 0 1)] := by
    simp [Machine.trace,s,hist,Occurrence.event?]
  have allowed : ∀ a, a ∈ seg.reads f.mem ∪ seg.writes f.mem →
      AccessibleAt l.symm consumer0 a ∧ ¬ InFlight f.trace a := by
    intro a h
    refine ⟨segment_local a (by simpa only [fm] using h),?_⟩
    rw [ft,tr]
    simp [InFlight,Transfer.pending,firstWait,arrival,ctaWait,shmemFence,sysFence,producerRelease]
  have st : step l f (.agent consumer0) final :=
    step.segment (l := l) (s := f) (a := consumer0) (pc := pc) (seg := seg)
      resumed rfl (by rfl) allowed (by rw [fm]; exact segment_run)
  refine ⟨final,appendOne run st,rfl,?_,?_⟩
  · simpa [final,Machine.trace,Occurrence.event?] using ft
  · simp [final,fm,pc,l]

#axiomsClean first_output_cut

/-- The real EQ launch reaches physical output for all 128 lanes of item zero.
It executes twelve producer choices, then the consumer's entry segment,
threshold-one wait and resumed load/store. The canonical cell writer is active.
The fixture starts with distinct typed inputs on both ranks and zero output. -/
theorem first_physical_output :
    let l := hostLaunch .eq physicalWriter
    ∃ (f : Config Cursor), Run l (l.initial hostState)
      (List.replicate 12 (.agent producer0) ++ List.replicate 3 (.agent consumer0)) f ∧
      ∀ k : Fin 128,
        Output.fp32At? hostState ⟨.global 1,"output",k.val⟩ = some (.of .fp32 (some (0 : ℝ))) ∧
        Output.fp32At? f.mem ⟨.global 1,"output",k.val⟩ = some (typedFixture.cell ⟨.global 0,"input",k.val⟩) ∧
        Output.fp32At? f.mem ⟨.global 1,"output",k.val⟩ = some (.of .fp32 (some (11 : ℝ))) ∧
        typedFixture.cell ⟨.global 1,"input",k.val⟩ = .of .fp32 (some (29 : ℝ)) := by
  obtain ⟨f,run,mem,_,_⟩ := first_output_cut
  refine ⟨f,run,fun k => ?_⟩
  rw [mem]
  exact ⟨rfl,fp32_output k,fp32_output k,rfl⟩

#axiomsClean first_physical_output
#print_trust_assumptions first_physical_output
end VeriTile.Bench.T01.Fixed.ConsumerOutput
