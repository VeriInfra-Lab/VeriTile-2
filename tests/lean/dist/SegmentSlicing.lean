import VeriTile.Meta.StatementAudit
import VeriTile.Staging.Dist.SegmentSpec
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.Frontend.TritonDist.LanguageExtra

/-! S3.3 clients of the signed flat-body slice. The ordinary frontend and the
distributed call frontend provide their respective inputs. Joining arbitrary
mixed source blocks and preserving atomic groups is the frontend task #82. -/
namespace VeriTile.Tests.SegmentSlicing
open VeriTile.Triton VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

private def plain : ComputeKernel := triton { x = tl.program_id(0) }
private def body : List Stmt := [.assign .nat [] "x" (.programId 0)]

theorem projectedBody : plain.toAlgorithm? = .ok ⟨[],[],body⟩ := rfl

private theorem pidBody (a : Agent) : BodySpelling.enclosingCTA.statements a body = body := by
  cases a <;> simp [BodySpelling.statements, body, ViewName.mapStmt, ViewName.mapOp]

private theorem emptyBody (a : Agent) : BodySpelling.enclosingCTA.statements a [] = [] := by
  cases a <;> rfl

theorem noSyncKernel (a : Agent) :
    plain.toAlgorithm?.map (fun k => slice a (k.body.map Sum.inl)) =
      .ok [.inl (Segment.ofStmts a body)] := by
  rw [projectedBody]
  simpa only [pidBody] using congrArg (Except.ok (ε := _)) (slice_noSync a body)

private def fenceSource : LanguageExtra.Source := triton { membar(scope="cta") membar(scope="sys") }

/-- Each of the two actual source sites lowers to a singleton fence with no payload. -/
private def cuts (ctx : LanguageExtra.Context Nat) : Option (List Emission) :=
  fenceSource.sites.mapM fun site => do
    let .step [event] ← site.call.lower ctx | none
    return ⟨ctx.agent,event,.noValue⟩

private def pairedBody (events : List Emission) : List (Stmt ⊕ Emission) :=
  body.map Sum.inl ++ events.map Sum.inr

theorem adjacentCuts (ctx : LanguageExtra.Context Nat) :
    (cuts ctx).map (fun es => slice ctx.agent (pairedBody es)) = some
      [.inl (Segment.ofStmts ctx.agent body), .inr (.fence .plain),
       .inl (Segment.ofStmts ctx.agent []), .inr (.fence .plain),
       .inl (Segment.ofStmts ctx.agent [])] := by
  let spelled := BodySpelling.enclosingCTA.statements ctx.agent
  change some ([.inl (Segment.ofStmts ctx.agent (spelled body)), .inr (.fence .plain),
    .inl (Segment.ofStmts ctx.agent (spelled [])), .inr (.fence .plain),
    .inl (Segment.ofStmts ctx.agent (spelled []))] : List (Segment ⊕ Event)) = _
  simp only [spelled, pidBody, emptyBody]

theorem cannotSkipCut (ctx : LanguageExtra.Context Nat) (es : List Emission) (atCuts : cuts ctx = some es) :
    ¬ (AgentProgram.ofBody ctx.agent).Steps (pairedBody es)
        [.inl (Segment.ofStmts ctx.agent body),.inr (.fence .plain),.inl (Segment.ofStmts ctx.agent [])] := by
  intro path
  have eq := (AgentProgram.ofBody_steps _ _ _).mp path
  have counts := congrArg (Option.map List.length) (adjacentCuts ctx)
  rw [atCuts] at counts
  simp only [Option.map_some] at counts
  rw [← eq] at counts
  exact (by decide : some 3 ≠ some 5) counts

#print axioms AgentProgram.Step.deterministic
#print axioms AgentProgram.ofBody_steps
#print axioms AgentProgram.ofBody_step_noSync
#print axioms noSyncKernel
#print axioms adjacentCuts
#print axioms cannotSkipCut
end VeriTile.Tests.SegmentSlicing

namespace VeriTile.Tests.ThreadPeerSlice
open VeriTile.Dist VeriTile.Triton
noncomputable section

private def c : Cta := ⟨0, [0]⟩
private def lane : Agent := .thread c 0 0
private def peer : Addr := ⟨.global 1, "@buffer", 7⟩
private def sameLocal : Addr := ⟨.local c 0, "@buffer", 7⟩
private def operand := ViewName.ofSpace (.cta c) peer.space peer.region
private def loadAt (r : RegionName) : Stmt :=
  .assign .nat [] "readback" (.load .nat (.region r (.constNat 7)) .none)
private def initial : DistState :=
  { DistState.single default with
    cell := fun p => .of .nat (if p = peer then 29 else if p = sameLocal then 11 else 0) }
private def readback (segment : Segment) : Option Nat :=
  (segment.run initial).bind fun s =>
    ((s.view lane).regs .nat [] "readback").map (·.data PUnit.unit)
private theorem observeRun (code : List Stmt) :
    readback (Segment.ofStmts lane code) =
      (stepStmts code (initial.view lane)).bind (fun b =>
        (b.regs .nat [] "readback").map (·.data PUnit.unit)) := by
  unfold readback
  rw [Segment.ofStmts_run_view]
  cases h : stepStmts code (initial.view lane) with
  | none => rfl
  | some b =>
    simp only [Option.map_some, Option.bind_some]
    rw [DistState.view_setView_after_stepStmts (c := c) (by rfl) initial code h]

private def sliced := (AgentProgram.ofBody lane).segment [.inl (loadAt operand)]

private theorem sliced_eq :
    sliced = Segment.ofStmts lane [loadAt (ViewName.ofSpace lane peer.space peer.region)] := by
  simp only [sliced, AgentProgram.ofBody, BodySpelling.statements, lane, List.takeWhile, List.filterMap,
    Sum.isLeft, Sum.getLeft?, List.map, loadAt, ViewName.mapStmt, ViewName.mapOp,
    ViewName.mapAccess, ViewName.mapMask]
  change Segment.ofStmts lane [loadAt (ViewName.respellRegion (.cta c) lane operand)] = _
  have h : ViewName.address (.cta c) operand 0 = ⟨peer.space, peer.region, 0⟩ :=
    ViewName.address_name (.cta c) ⟨peer.space,peer.region,0⟩ (ViewName.visible_global _ _ _ _)
  simp only [ViewName.respellRegion, h]
  rfl

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
theorem peerReadback : readback sliced = some 29 := by
  rw [sliced_eq]
  rw [observeRun]
  simp [loadAt, stepStmts, stepStmt, BlockState.setReg]
  have addr : ViewName.address lane (ViewName.ofSpace lane peer.space peer.region) 7 = peer :=
    ViewName.address_name lane peer (ViewName.visible_global _ _ _ _)
  have cell : (initial.view lane).mem (ViewName.ofSpace lane peer.space peer.region) 7 =
      MemCell.of .nat 29 := by
    change initial.cell (ViewName.address lane _ 7) = _
    rw [addr]
    simp [initial]
  simp [BlockState.readMemValue, BlockState.readMemTyped, cell]

-- Reuse the CTA spelling directly in the same thread. Only the local cell has value 11.
set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
theorem rawReadsLocal : readback (Segment.ofStmts lane [loadAt operand]) = some 11 := by
  rw [observeRun]
  simp [loadAt, stepStmts, stepStmt, BlockState.setReg]
  have addr : ViewName.address lane operand 7 = sameLocal :=
    ViewName.address_name lane sameLocal (by decide : ViewName.Visible lane sameLocal)
  have cell : (initial.view lane).mem operand 7 = MemCell.of .nat 11 := by
    change initial.cell (ViewName.address lane _ 7) = _
    rw [addr]
    simp [initial, sameLocal, peer]
  simp [BlockState.readMemValue, BlockState.readMemTyped, cell]

private def encoded := ViewName.ofSpace lane peer.space peer.region

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
theorem peerInReads : peer ∈ sliced.reads initial := by
  rw [sliced_eq]
  refine ⟨(encoded, 7), ?_, ?_⟩
  · simp [encoded, loadAt, stmtsFoot_singleton, stmtFoot, opReads, accessCells, MaskOpt.Active]
  · exact ViewName.address_name lane peer (ViewName.visible_global _ _ _ _)

/-- A projected cursor already names this thread's cells. Interpreting the
same literal as a native thread operand is therefore a genuine local read. -/
theorem nativeThreadRead :
    readback ((AgentProgram.ofBody lane .executingAgent).segment [.inl (loadAt operand)]) = some 11 :=
  rawReadsLocal

/-- The actual flat trajectory contains exactly the tested segment. -/
theorem publicSlice :
    slice lane [.inl (loadAt operand)] = [.inl sliced] := by rfl

theorem threadFootprintSound : sliced.FootprintSound :=
  AgentProgram.ofBody_segment_footprintSound (a := lane) (c := c) rfl _

/-- A finishing Step of the default thread program reads the peer's 29. -/
theorem step_reads_peer :
    ∃ done, (AgentProgram.ofBody lane).Step ([loadAt operand].map Sum.inl) initial done .finish ∧
      ((done.view lane).regs .nat [] "readback").map (·.data PUnit.unit) = some 29 := by
  have value := peerReadback
  cases run : sliced.run initial with
  | none => simp [readback, run] at value
  | some done =>
    refine ⟨done, (AgentProgram.ofBody_step_noSync _ _ _ _ _).mpr ⟨?_, rfl⟩,
      by simpa [readback, run] using value⟩
    change (Segment.ofStmts lane (BodySpelling.enclosingCTA.statements lane [loadAt operand])).run initial = _ at run
    simpa only [Segment.ofStmts_run_view] using run

private def aroundCut (e : Emission) : List (Stmt ⊕ Emission) :=
  [loadAt operand].map Sum.inl ++ Sum.inr e :: [Sum.inl (loadAt operand)]

private def peerSegment := Segment.ofStmts lane [loadAt encoded]

/-- Both segments bordering the emission contain the thread's encoding of the peer. -/
theorem sync_both_respelled (e : Emission) :
    slice lane (aroundCut e) = [.inl peerSegment, .inr e.event, .inl peerSegment] := by
  unfold aroundCut
  rw [slice_sync, show [Sum.inl (loadAt operand)] = [loadAt operand].map Sum.inl from rfl,
    slice_noSync]
  change [Sum.inl sliced, Sum.inr e.event, Sum.inl sliced] = _
  rw [sliced_eq]
  rfl

theorem steps_thread (e : Emission) :
    (AgentProgram.ofBody lane).Steps (aroundCut e)
      [.inl peerSegment, .inr e.event, .inl peerSegment] :=
  (AgentProgram.ofBody_steps _ _ _).mpr (sync_both_respelled e).symm

private def ctaKernel : Kernel := ⟨[], [], [loadAt operand]⟩

set_option maxRecDepth 8192 in
theorem cta_bridge_instance :
    ∃ done, (AgentProgram.ofBody (.cta c)).Step (ctaKernel.body.map Sum.inl) initial done .finish ∧
      ((done.block c.rank c.pid).regs .nat [] "readback").map (·.data PUnit.unit) = some 29 := by
  have cell : (initial.block c.rank c.pid).mem operand 7 = MemCell.of .nat 29 := by
    change initial.cell (ViewName.address (.cta c) operand 7) = _
    have addr : ViewName.address (.cta c) operand 7 = peer :=
      ViewName.address_name (.cta c) peer (ViewName.visible_global _ _ _ _)
    rw [addr]
    simp [initial]
  obtain ⟨b, run, value⟩ : ∃ b, exec ctaKernel (initial.block c.rank c.pid) = some b ∧
      (b.regs .nat [] "readback").map (·.data PUnit.unit) = some 29 := by
    simp [exec, ctaKernel, loadAt, stepStmts, stepStmt, BlockState.setReg, BlockState.readMemValue,
      BlockState.readMemTyped, cell]
  refine ⟨initial.setBlock c.rank c.pid b, ?_, ?_⟩
  · rw [exec_noSync_eq_exec c ctaKernel _ (by simp [ctaKernel]) (by simp [ctaKernel])]
    simp [run]
  · rw [DistState.block_setBlock]
    exact value

private def ptrLoad (r : RegionName) : Stmt :=
  .assign .nat [] "readback" (.load .nat (.ptr (.ptrAdd .nil (.ptrBase (d := .nat) r) (.constNat 7))) .none)

set_option maxRecDepth 8192 in
/-- Dereference the pointer base plus seven at the same physical peer address. -/
theorem ptr_reads_peer :
    ∃ done, (AgentProgram.ofBody lane).Step ([ptrLoad operand].map Sum.inl) initial done .finish ∧
      ((done.view lane).regs .nat [] "readback").map (·.data PUnit.unit) = some 29 := by
  have spelled : BodySpelling.enclosingCTA.statements lane [ptrLoad operand] = [ptrLoad encoded] := by
    simp only [BodySpelling.statements, lane, List.map, ptrLoad, ViewName.mapStmt, ViewName.mapOp,
      ViewName.mapAccess, ViewName.mapMask]
    change [ptrLoad (ViewName.respellRegion (.cta c) lane operand)] = _
    have addr : ViewName.address (.cta c) operand 0 = ⟨peer.space, peer.region, 0⟩ :=
      ViewName.address_name (.cta c) ⟨peer.space, peer.region, 0⟩ (ViewName.visible_global _ _ _ _)
    simp only [ViewName.respellRegion, addr]
    rfl
  have cell : (initial.view lane).mem encoded 7 = MemCell.of .nat 29 := by
    change initial.cell (ViewName.address lane encoded 7) = _
    have addr : ViewName.address lane encoded 7 = peer :=
      ViewName.address_name lane peer (ViewName.visible_global _ _ _ _)
    rw [addr]
    simp [initial]
  obtain ⟨b, run, value⟩ : ∃ b, stepStmts [ptrLoad encoded] (initial.view lane) = some b ∧
      (b.regs .nat [] "readback").map (·.data PUnit.unit) = some 29 := by
    simp [ptrLoad, stepStmts, stepStmt, BlockState.setReg, BlockState.readMemValue,
      BlockState.readMemTyped, evalOp, Region.cast, cell]
  refine ⟨initial.setView lane b, ?_, ?_⟩
  · rw [AgentProgram.ofBody_step_noSync, spelled, run]
    simp
  · rw [DistState.view_setView_after_stepStmts (c := c) rfl initial _ run]
    exact value

#axiomsClean step_reads_peer
#axiomsClean sync_both_respelled
#axiomsClean steps_thread
#axiomsClean cta_bridge_instance
#axiomsClean ptr_reads_peer

/-! ## #881: Respelling clients for every operand arm and added scope -/

private theorem respell_operand : ViewName.respellRegion (.cta c) lane operand = encoded := by
  have addr : ViewName.address (.cta c) operand 0 = ⟨peer.space, peer.region, 0⟩ :=
    ViewName.address_name (.cta c) ⟨peer.space, peer.region, 0⟩ (ViewName.visible_global _ _ _ _)
  simp only [ViewName.respellRegion, addr]
  rfl

private theorem initial_peer_cell : (initial.view lane).mem encoded 7 = MemCell.of .nat 29 := by
  change initial.cell (ViewName.address lane encoded 7) = _
  have addr : ViewName.address lane encoded 7 = peer :=
    ViewName.address_name lane peer (ViewName.visible_global _ _ _ _)
  rw [addr]
  simp [initial]

private def peerFlag : Addr := ⟨.global 1, "@flag", 0⟩
private def sameLocalFlag : Addr := ⟨.local c 0, "@flag", 0⟩
private def flagOperand := ViewName.ofSpace (.cta c) peerFlag.space peerFlag.region
private def flagEncoded := ViewName.ofSpace lane peerFlag.space peerFlag.region
private def targetAddr : Addr := ⟨.global 0, "dst", 0⟩
private def targetOperand := ViewName.ofSpace (.cta c) targetAddr.space targetAddr.region
private def targetEncoded := ViewName.ofSpace lane targetAddr.space targetAddr.region

private def initialWithFlag : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p = peer then .of .nat 29
      else if p = sameLocal then .of .nat 11
      else if p = peerFlag then .of .bool Bool.true
      else if p = sameLocalFlag then .of .bool Bool.false
      else .of .nat 0 }

private theorem respell_flag : ViewName.respellRegion (.cta c) lane flagOperand = flagEncoded := by
  have addr : ViewName.address (.cta c) flagOperand 0 = ⟨peerFlag.space, peerFlag.region, 0⟩ :=
    ViewName.address_name (.cta c) ⟨peerFlag.space, peerFlag.region, 0⟩
      (ViewName.visible_global _ _ _ _)
  simp only [ViewName.respellRegion, addr]
  rfl

private theorem respell_target :
    ViewName.respellRegion (.cta c) lane targetOperand = targetEncoded := by
  have addr : ViewName.address (.cta c) targetOperand 0 = ⟨targetAddr.space, targetAddr.region, 0⟩ :=
    ViewName.address_name (.cta c) ⟨targetAddr.space, targetAddr.region, 0⟩
      (ViewName.visible_global _ _ _ _)
  simp only [ViewName.respellRegion, addr]
  rfl

private theorem flag_peer_cell :
    (initialWithFlag.view lane).mem flagEncoded 0 = MemCell.of .bool Bool.true := by
  change initialWithFlag.cell (ViewName.address lane flagEncoded 0) = _
  have addr : ViewName.address lane flagEncoded 0 = peerFlag :=
    ViewName.address_name lane peerFlag (ViewName.visible_global _ _ _ _)
  rw [addr]
  simp [initialWithFlag, peerFlag, peer, sameLocal]

private theorem withFlag_peer_cell :
    (initialWithFlag.view lane).mem encoded 7 = MemCell.of .nat 29 := by
  change initialWithFlag.cell (ViewName.address lane encoded 7) = _
  have addr : ViewName.address lane encoded 7 = peer :=
    ViewName.address_name lane peer (ViewName.visible_global _ _ _ _)
  rw [addr]
  simp [initialWithFlag]

private theorem initial_local_cell : (initial.view lane).mem operand 7 = MemCell.of .nat 11 := by
  change initial.cell (ViewName.address lane operand 7) = _
  have addr : ViewName.address lane operand 7 = sameLocal :=
    ViewName.address_name lane sameLocal (by decide : ViewName.Visible lane sameLocal)
  rw [addr]
  simp [initial, sameLocal, peer]

private theorem encoded_ne_operand : encoded ≠ operand := by
  intro heq
  have h1 : ViewName.address lane encoded 7 = peer :=
    ViewName.address_name lane peer (ViewName.visible_global _ _ _ _)
  have h2 : ViewName.address lane operand 7 = sameLocal :=
    ViewName.address_name lane sameLocal (by decide : ViewName.Visible lane sameLocal)
  rw [heq] at h1
  cases h1.symm.trans h2

private def idx0 : TileIndex [1] := (⟨0, by decide⟩, PUnit.unit)

private def mkBlockPtrLoad (r : RegionName) : Stmt :=
  .assign .nat [1] "readback"
    (.load .nat (.blockPtr (.makeBlockPtr (d := .nat) r 7 [16] [1] [1] [0]) []) .none)

set_option maxRecDepth 8192 in
/-- Respelling `Op.makeBlockPtr` redirects the block-pointer load to `peer` (29). -/
theorem makeBlockPtr_reads_peer :
    ∃ done, (AgentProgram.ofBody lane).Step ([mkBlockPtrLoad operand].map Sum.inl) initial done .finish ∧
      ((done.view lane).regs .nat [1] "readback").map (·.data idx0) = some 29 := by
  have spelled : BodySpelling.enclosingCTA.statements lane [mkBlockPtrLoad operand] =
      [mkBlockPtrLoad encoded] := by
    simp only [BodySpelling.statements, lane, List.map, mkBlockPtrLoad, ViewName.mapStmt,
      ViewName.mapOp, ViewName.mapAccess, ViewName.mapMask]
    change [mkBlockPtrLoad (ViewName.respellRegion (.cta c) lane operand)] = _
    rw [respell_operand]; rfl
  obtain ⟨b, run, value⟩ : ∃ b, stepStmts [mkBlockPtrLoad encoded] (initial.view lane) = some b ∧
      (b.regs .nat [1] "readback").map (·.data idx0) = some 29 := by
    have hcell : (initial.view lane).mem { name := encoded.name } 7 = MemCell.of .nat 29 :=
      initial_peer_cell
    simp [mkBlockPtrLoad, stepStmts, stepStmt, BlockState.setReg, BlockState.readMemValue,
      BlockState.readMemTyped, evalOp, Region.cast, TileShape.indexToList, idx0, hcell]
  refine ⟨initial.setView lane b, ?_, ?_⟩
  · rw [AgentProgram.ofBody_step_noSync, spelled, run]; simp
  · rw [DistState.view_setView_after_stepStmts (c := c) rfl initial _ run]; exact value

private def mkBlockPtrDynLoad (r : RegionName) : Stmt :=
  .assign .nat [1] "readback"
    (.load .nat (.blockPtr (.makeBlockPtrDyn r (.constNat 7) [16] [1] [1] [0]) []) .none)

set_option maxRecDepth 8192 in
/-- Respelling `Op.makeBlockPtrDyn` redirects the dynamic block-pointer load to `peer` (29). -/
theorem makeBlockPtrDyn_reads_peer :
    ∃ done, (AgentProgram.ofBody lane).Step ([mkBlockPtrDynLoad operand].map Sum.inl) initial done .finish ∧
      ((done.view lane).regs .nat [1] "readback").map (·.data idx0) = some 29 := by
  have spelled : BodySpelling.enclosingCTA.statements lane [mkBlockPtrDynLoad operand] =
      [mkBlockPtrDynLoad encoded] := by
    simp only [BodySpelling.statements, lane, List.map, mkBlockPtrDynLoad, ViewName.mapStmt,
      ViewName.mapOp, ViewName.mapAccess, ViewName.mapMask]
    change [mkBlockPtrDynLoad (ViewName.respellRegion (.cta c) lane operand)] = _
    rw [respell_operand]; rfl
  obtain ⟨b, run, value⟩ : ∃ b, stepStmts [mkBlockPtrDynLoad encoded] (initial.view lane) = some b ∧
      (b.regs .nat [1] "readback").map (·.data idx0) = some 29 := by
    simp [mkBlockPtrDynLoad, stepStmts, stepStmt, BlockState.setReg, BlockState.readMemValue,
      BlockState.readMemTyped, evalOp, TileShape.indexToList, idx0, initial_peer_cell]
  refine ⟨initial.setView lane b, ?_, ?_⟩
  · rw [AgentProgram.ofBody_step_noSync, spelled, run]; simp
  · rw [DistState.view_setView_after_stepStmts (c := c) rfl initial _ run]; exact value

private def mkBlockPtrDynOffsetsLoad (r : RegionName) : Stmt :=
  .assign .nat [1] "readback"
    (.load .nat (.blockPtr (.makeBlockPtrDynOffsets r (.constNat 0) [16] [1] [1] [.constNat 7]) []) .none)

set_option maxRecDepth 8192 in
/-- Respelling `Op.makeBlockPtrDynOffsets` redirects the load to `peer` (29). -/
theorem makeBlockPtrDynOffsets_reads_peer :
    ∃ done, (AgentProgram.ofBody lane).Step ([mkBlockPtrDynOffsetsLoad operand].map Sum.inl) initial done .finish ∧
      ((done.view lane).regs .nat [1] "readback").map (·.data idx0) = some 29 := by
  have spelled : BodySpelling.enclosingCTA.statements lane [mkBlockPtrDynOffsetsLoad operand] =
      [mkBlockPtrDynOffsetsLoad encoded] := by
    simp only [BodySpelling.statements, lane, List.map, mkBlockPtrDynOffsetsLoad, ViewName.mapStmt,
      ViewName.mapOp, ViewName.mapAccess, ViewName.mapMask]
    change [mkBlockPtrDynOffsetsLoad (ViewName.respellRegion (.cta c) lane operand)] = _
    rw [respell_operand]; rfl
  obtain ⟨b, run, value⟩ : ∃ b,
      stepStmts [mkBlockPtrDynOffsetsLoad encoded] (initial.view lane) = some b ∧
      (b.regs .nat [1] "readback").map (·.data idx0) = some 29 := by
    simp [mkBlockPtrDynOffsetsLoad, stepStmts, stepStmt, BlockState.setReg, BlockState.readMemValue,
      BlockState.readMemTyped, evalOp, TileShape.indexToList, idx0, initial_peer_cell]
  refine ⟨initial.setView lane b, ?_, ?_⟩
  · rw [AgentProgram.ofBody_step_noSync, spelled, run]; simp
  · rw [DistState.view_setView_after_stepStmts (c := c) rfl initial _ run]; exact value

private def mkBlockPtrDynMetadataLoad (r : RegionName) : Stmt :=
  .assign .nat [1] "readback"
    (.load .nat (.blockPtr (.makeBlockPtrDynMetadata r (.constNat 0) [16] [1] [.constNat 1] [.constNat 7]) []) .none)

set_option maxRecDepth 8192 in
/-- Respelling `Op.makeBlockPtrDynMetadata` redirects the load to `peer` (29). -/
theorem makeBlockPtrDynMetadata_reads_peer :
    ∃ done, (AgentProgram.ofBody lane).Step ([mkBlockPtrDynMetadataLoad operand].map Sum.inl) initial done .finish ∧
      ((done.view lane).regs .nat [1] "readback").map (·.data idx0) = some 29 := by
  have spelled : BodySpelling.enclosingCTA.statements lane [mkBlockPtrDynMetadataLoad operand] =
      [mkBlockPtrDynMetadataLoad encoded] := by
    simp only [BodySpelling.statements, lane, List.map, mkBlockPtrDynMetadataLoad, ViewName.mapStmt,
      ViewName.mapOp, ViewName.mapAccess, ViewName.mapMask]
    change [mkBlockPtrDynMetadataLoad (ViewName.respellRegion (.cta c) lane operand)] = _
    rw [respell_operand]; rfl
  obtain ⟨b, run, value⟩ : ∃ b,
      stepStmts [mkBlockPtrDynMetadataLoad encoded] (initial.view lane) = some b ∧
      (b.regs .nat [1] "readback").map (·.data idx0) = some 29 := by
    simp [mkBlockPtrDynMetadataLoad, stepStmts, stepStmt, BlockState.setReg, BlockState.readMemValue,
      BlockState.readMemTyped, evalOp, TileShape.indexToList, idx0, initial_peer_cell]
  refine ⟨initial.setView lane b, ?_, ?_⟩
  · rw [AgentProgram.ofBody_step_noSync, spelled, run]; simp
  · rw [DistState.view_setView_after_stepStmts (c := c) rfl initial _ run]; exact value

private theorem setView_cell_of_mem {σ : DistState} {code : List Stmt} {b : BlockState}
    (run : stepStmts code (σ.view lane) = some b) {r : RegionName} {off : Nat} {a : Addr}
    {val : MemCell} (haddr : ViewName.address lane r off = a) (hmem : b.mem r off = val) :
    (σ.setView lane b).cell a = val := by
  have hv := DistState.view_setView_after_stepStmts (c := c) rfl σ code run
  have hm : ((σ.setView lane b).view lane).mem r off = val := by rw [hv, hmem]
  change (σ.setView lane b).cell (ViewName.address lane r off) = val at hm
  rwa [haddr] at hm

private def storeAt (r : RegionName) (v : Nat) : Stmt :=
  .store .nat [] (.region r (.constNat 7)) (.constNat v) .none

set_option maxRecDepth 8192 in
/-- Respelling `Stmt.store` writes `42` into `peer` and leaves `sameLocal` at `11`. -/
theorem store_writes_peer :
    ∃ done, (AgentProgram.ofBody lane).Step ([storeAt operand 42].map Sum.inl) initial done .finish ∧
      done.cell peer = MemCell.of .nat 42 ∧
      done.cell sameLocal = MemCell.of .nat 11 := by
  have spelled : BodySpelling.enclosingCTA.statements lane [storeAt operand 42] =
      [storeAt encoded 42] := by
    simp only [BodySpelling.statements, lane, List.map, storeAt, ViewName.mapStmt,
      ViewName.mapOp, ViewName.mapAccess, ViewName.mapMask]
    change [storeAt (ViewName.respellRegion (.cta c) lane operand) 42] = _
    rw [respell_operand]; rfl
  obtain ⟨b, run, hb⟩ : ∃ b, stepStmts [storeAt encoded 42] (initial.view lane) = some b ∧
      b.mem encoded 7 = MemCell.of .nat 42 ∧
      b.mem operand 7 = MemCell.of .nat 11 := by
    refine ⟨(initial.view lane).writeMemTyped .nat encoded 7 42, ?_, ?_, ?_⟩
    · simp [storeAt, stepStmts, stepStmt, TileShape.allIndices, Region.cast]
    · simp [BlockState.writeMemTyped]
    · simp [BlockState.writeMemTyped, encoded_ne_operand.symm, initial_local_cell]
  refine ⟨initial.setView lane b, ?_, ?_, ?_⟩
  · rw [AgentProgram.ofBody_step_noSync, spelled, run]; simp
  · exact setView_cell_of_mem run
      (ViewName.address_name lane peer (ViewName.visible_global _ _ _ _)) hb.1
  · exact setView_cell_of_mem run
      (ViewName.address_name lane sameLocal (by decide : ViewName.Visible lane sameLocal)) hb.2

private def atomicAddAt (r : RegionName) (delta : Nat) : Stmt :=
  .atomicAdd .nat [] (.region r (.constNat 7)) (.constNat delta) .none

set_option maxRecDepth 8192 in
/-- Respelling `Stmt.atomicAdd` adds `5` to `peer` (`29 + 5 = 34`) and leaves `sameLocal` at `11`. -/
theorem atomicAdd_updates_peer :
    ∃ done, (AgentProgram.ofBody lane).Step ([atomicAddAt operand 5].map Sum.inl) initial done .finish ∧
      done.cell peer = MemCell.of .nat 34 ∧
      done.cell sameLocal = MemCell.of .nat 11 := by
  have spelled : BodySpelling.enclosingCTA.statements lane [atomicAddAt operand 5] =
      [atomicAddAt encoded 5] := by
    simp only [BodySpelling.statements, lane, List.map, atomicAddAt, ViewName.mapStmt,
      ViewName.mapOp, ViewName.mapAccess, ViewName.mapMask]
    change [atomicAddAt (ViewName.respellRegion (.cta c) lane operand) 5] = _
    rw [respell_operand]; rfl
  obtain ⟨b, run, hb⟩ : ∃ b, stepStmts [atomicAddAt encoded 5] (initial.view lane) = some b ∧
      b.mem encoded 7 = MemCell.of .nat 34 ∧
      b.mem operand 7 = MemCell.of .nat 11 := by
    have hcell : (initial.view lane).mem { name := encoded.name } 7 = MemCell.of .nat 29 :=
      initial_peer_cell
    refine ⟨(initial.view lane).writeMemTyped .nat encoded 7 34, ?_, ?_, ?_⟩
    · simp [atomicAddAt, stepStmts, stepStmt, TileShape.allIndices, Region.cast,
        BlockState.readMemValue, BlockState.readMemTyped, hcell, NumericDType.add]
    · simp [BlockState.writeMemTyped]
    · simp [BlockState.writeMemTyped, encoded_ne_operand.symm, initial_local_cell]
  refine ⟨initial.setView lane b, ?_, ?_, ?_⟩
  · rw [AgentProgram.ofBody_step_noSync, spelled, run]; simp
  · exact setView_cell_of_mem run
      (ViewName.address_name lane peer (ViewName.visible_global _ _ _ _)) hb.1
  · exact setView_cell_of_mem run
      (ViewName.address_name lane sameLocal (by decide : ViewName.Visible lane sameLocal)) hb.2

private def atomicRmwAt (r : RegionName) (v : Nat) : Stmt :=
  .atomicRMW .xchg .nat [] (.region r (.constNat 7)) (.constNat v) none .none (some "readback")

set_option maxRecDepth 8192 in
/-- Respelling `Stmt.atomicRMW` exchanges `peer` with `88` and returns the old `29`. -/
theorem atomicRMW_updates_peer :
    ∃ done, (AgentProgram.ofBody lane).Step ([atomicRmwAt operand 88].map Sum.inl) initial done .finish ∧
      done.cell peer = MemCell.of .nat 88 ∧
      ((done.view lane).regs .nat [] "readback").map (·.data PUnit.unit) = some 29 := by
  have spelled : BodySpelling.enclosingCTA.statements lane [atomicRmwAt operand 88] =
      [atomicRmwAt encoded 88] := by
    simp only [BodySpelling.statements, lane, List.map, atomicRmwAt, ViewName.mapStmt,
      ViewName.mapOp, ViewName.mapAccess, ViewName.mapMask, Option.map]
    change [atomicRmwAt (ViewName.respellRegion (.cta c) lane operand) 88] = _
    rw [respell_operand]; rfl
  obtain ⟨b, run, hbmem, hbreg⟩ : ∃ b, stepStmts [atomicRmwAt encoded 88] (initial.view lane) = some b ∧
      b.mem encoded 7 = MemCell.of .nat 88 ∧
      (b.regs .nat [] "readback").map (·.data PUnit.unit) = some 29 := by
    have hcell : (initial.view lane).mem { name := encoded.name } 7 = MemCell.of .nat 29 :=
      initial_peer_cell
    simp [atomicRmwAt, stepStmts, stepStmt, stepAtomicRMW, stepAtomicRMWRaw, rmwExtras,
      rmwActive, rmwDispatch, rmwCommit, foldAtomicRMWIndices, Region.cast, TileShape.allIndices,
      BlockState.atomicRMWAt, BlockState.writeCell, BlockState.rmwReturnedValue,
      BlockState.setReg, hcell]
  refine ⟨initial.setView lane b, ?_, ?_, ?_⟩
  · rw [AgentProgram.ofBody_step_noSync, spelled, run]; simp
  · exact setView_cell_of_mem run
      (ViewName.address_name lane peer (ViewName.visible_global _ _ _ _)) hbmem
  · rw [DistState.view_setView_after_stepStmts (c := c) rfl initial _ run]; exact hbreg

private def maskedStoreStmt (dst flag : RegionName) : Stmt :=
  .store .nat [] (.region dst (.constNat 0)) (.constNat 77)
    (.mask (.load .bool (.region flag (.constNat 0)) .none))

set_option maxRecDepth 8192 in
/-- Respelling `MaskOpt.mask` reads `peerFlag = true` (instead of `sameLocalFlag = false`),
so the masked store actually writes `77` to `targetAddr`. -/
theorem mask_controls_peer_store :
    ∃ done, (AgentProgram.ofBody lane).Step ([maskedStoreStmt targetOperand flagOperand].map Sum.inl)
        initialWithFlag done .finish ∧
      done.cell targetAddr = MemCell.of .nat 77 := by
  have spelled : BodySpelling.enclosingCTA.statements lane [maskedStoreStmt targetOperand flagOperand] =
      [maskedStoreStmt targetEncoded flagEncoded] := by
    simp only [BodySpelling.statements, lane, List.map, maskedStoreStmt, ViewName.mapStmt,
      ViewName.mapOp, ViewName.mapAccess, ViewName.mapMask]
    change [maskedStoreStmt (ViewName.respellRegion (.cta c) lane targetOperand)
      (ViewName.respellRegion (.cta c) lane flagOperand)] = _
    rw [respell_target, respell_flag]; rfl
  obtain ⟨b, run, hb⟩ : ∃ b,
      stepStmts [maskedStoreStmt targetEncoded flagEncoded] (initialWithFlag.view lane) = some b ∧
      b.mem targetEncoded 0 = MemCell.of .nat 77 := by
    have hflag : (initialWithFlag.view lane).mem { name := flagEncoded.name } 0 =
        MemCell.of .bool Bool.true := flag_peer_cell
    refine ⟨(initialWithFlag.view lane).writeMemTyped .nat targetEncoded 0 77, ?_, ?_⟩
    · simp [maskedStoreStmt, stepStmts, stepStmt, Region.cast, TileShape.allIndices,
        BlockState.readMemValue, BlockState.readMemTyped, hflag]
    · simp [BlockState.writeMemTyped]
  refine ⟨initialWithFlag.setView lane b, ?_, ?_⟩
  · rw [AgentProgram.ofBody_step_noSync, spelled, run]; simp
  · exact setView_cell_of_mem run
      (ViewName.address_name lane targetAddr (ViewName.visible_global _ _ _ _)) hb

private def maskOtherLoadStmt (dst src : RegionName) : Stmt :=
  .assign .nat [] "readback"
    (.load .nat (.region dst (.constNat 0))
      (.maskOther (.constBool Bool.false) (.load .nat (.region src (.constNat 7)) .none)))

set_option maxRecDepth 8192 in
/-- Respelling `MaskOpt.maskOther` redirects the fallback `other` load to `peer` (29). -/
theorem maskOther_reads_peer_fallback :
    ∃ done, (AgentProgram.ofBody lane).Step ([maskOtherLoadStmt targetOperand operand].map Sum.inl)
        initialWithFlag done .finish ∧
      ((done.view lane).regs .nat [] "readback").map (·.data PUnit.unit) = some 29 := by
  have spelled : BodySpelling.enclosingCTA.statements lane [maskOtherLoadStmt targetOperand operand] =
      [maskOtherLoadStmt targetEncoded encoded] := by
    simp only [BodySpelling.statements, lane, List.map, maskOtherLoadStmt, ViewName.mapStmt,
      ViewName.mapOp, ViewName.mapAccess, ViewName.mapMask]
    change [maskOtherLoadStmt (ViewName.respellRegion (.cta c) lane targetOperand)
      (ViewName.respellRegion (.cta c) lane operand)] = _
    rw [respell_target, respell_operand]; rfl
  obtain ⟨b, run, value⟩ : ∃ b,
      stepStmts [maskOtherLoadStmt targetEncoded encoded] (initialWithFlag.view lane) = some b ∧
      (b.regs .nat [] "readback").map (·.data PUnit.unit) = some 29 := by
    have hpeer : (initialWithFlag.view lane).mem { name := encoded.name } 7 =
        MemCell.of .nat 29 := withFlag_peer_cell
    simp [maskOtherLoadStmt, stepStmts, stepStmt, evalOp, Region.cast, BlockState.setReg,
      BlockState.readMemValue, BlockState.readMemTyped, hpeer]
  refine ⟨initialWithFlag.setView lane b, ?_, ?_⟩
  · rw [AgentProgram.ofBody_step_noSync, spelled, run]; simp
  · rw [DistState.view_setView_after_stepStmts (c := c) rfl initialWithFlag _ run]; exact value

private def branchStoreStmt (flag dst : RegionName) : Stmt :=
  .ifThen (.load .bool (.region flag (.constNat 0)) .none)
    [.store .nat [] (.region dst (.constNat 0)) (.constNat 55) .none]

set_option maxRecDepth 8192 in
/-- Respelling `Stmt.ifThen` reads `peerFlag = true` and writes `55` to `targetAddr`. -/
theorem branch_reads_peer_cond :
    ∃ done, (AgentProgram.ofBody lane).Step ([branchStoreStmt flagOperand targetOperand].map Sum.inl)
        initialWithFlag done .finish ∧
      done.cell targetAddr = MemCell.of .nat 55 := by
  have spelled : BodySpelling.enclosingCTA.statements lane [branchStoreStmt flagOperand targetOperand] =
      [branchStoreStmt flagEncoded targetEncoded] := by
    simp only [BodySpelling.statements, lane, List.map, branchStoreStmt, ViewName.mapStmt,
      ViewName.mapOp, ViewName.mapAccess, ViewName.mapMask]
    change [branchStoreStmt (ViewName.respellRegion (.cta c) lane flagOperand)
      (ViewName.respellRegion (.cta c) lane targetOperand)] = _
    rw [respell_flag, respell_target]; rfl
  obtain ⟨b, run, hb⟩ : ∃ b,
      stepStmts [branchStoreStmt flagEncoded targetEncoded] (initialWithFlag.view lane) = some b ∧
      b.mem targetEncoded 0 = MemCell.of .nat 55 := by
    have hflag : (initialWithFlag.view lane).mem { name := flagEncoded.name } 0 =
        MemCell.of .bool Bool.true := flag_peer_cell
    refine ⟨(initialWithFlag.view lane).writeMemTyped .nat targetEncoded 0 55, ?_, ?_⟩
    · simp [branchStoreStmt, stepStmts, stepStmt, Region.cast, TileShape.allIndices,
        BlockState.readMemValue, BlockState.readMemTyped, hflag]
    · simp [BlockState.writeMemTyped]
  refine ⟨initialWithFlag.setView lane b, ?_, ?_⟩
  · rw [AgentProgram.ofBody_step_noSync, spelled, run]; simp
  · exact setView_cell_of_mem run
      (ViewName.address_name lane targetAddr (ViewName.visible_global _ _ _ _)) hb

private def loopLoadStmt (r : RegionName) : Stmt :=
  .forLoop "i" 1 [loadAt r]

set_option maxRecDepth 8192 in
/-- Respelling `Stmt.forLoop` translates the body's peer operand so the loop reads `29`. -/
theorem loop_reads_peer_body :
    ∃ done, (AgentProgram.ofBody lane).Step ([loopLoadStmt operand].map Sum.inl) initial done .finish ∧
      ((done.view lane).regs .nat [] "readback").map (·.data PUnit.unit) = some 29 := by
  have spelled : BodySpelling.enclosingCTA.statements lane [loopLoadStmt operand] =
      [loopLoadStmt encoded] := by
    simp only [BodySpelling.statements, lane, List.map, loopLoadStmt, loadAt, ViewName.mapStmt,
      ViewName.mapOp, ViewName.mapAccess, ViewName.mapMask]
    change [loopLoadStmt (ViewName.respellRegion (.cta c) lane operand)] = _
    rw [respell_operand]; rfl
  obtain ⟨b, run, value⟩ : ∃ b, stepStmts [loopLoadStmt encoded] (initial.view lane) = some b ∧
      (b.regs .nat [] "readback").map (·.data PUnit.unit) = some 29 := by
    simp [loopLoadStmt, loadAt, stepStmts, stepStmt, stepForLoopAux.forLoop_unfold,
      stepForLoopAux.step_lt, stepForLoopAux.step_ge, BlockState.setReg,
      BlockState.readMemValue, BlockState.readMemTyped, initial_peer_cell]
  refine ⟨initial.setView lane b, ?_, ?_⟩
  · rw [AgentProgram.ofBody_step_noSync, spelled, run]; simp
  · rw [DistState.view_setView_after_stepStmts (c := c) rfl initial _ run]; exact value

set_option maxRecDepth 8192 in
/-- Added scope (#881): a body already spelled per thread (`loadAt encoded`)
reads the peer's `29` only when `.executingAgent` is passed explicitly; omitting
`.executingAgent` re-respells the already-thread-spelled name as if it were a CTA
operand, shifting it to rank 2 (`0 ≠ 29`). -/
theorem threadSpelledBody_requires_executingAgent :
    (∃ done, (AgentProgram.ofBody lane .executingAgent).Step ([loadAt encoded].map Sum.inl)
        initial done .finish ∧
      ((done.view lane).regs .nat [] "readback").map (·.data PUnit.unit) = some 29) ∧
    (∃ done, (AgentProgram.ofBody lane).Step ([loadAt encoded].map Sum.inl)
        initial done .finish ∧
      ((done.view lane).regs .nat [] "readback").map (·.data PUnit.unit) = some 0) := by
  constructor
  · obtain ⟨b, run, value⟩ : ∃ b, stepStmts [loadAt encoded] (initial.view lane) = some b ∧
        (b.regs .nat [] "readback").map (·.data PUnit.unit) = some 29 := by
      simp [loadAt, stepStmts, stepStmt, BlockState.setReg, BlockState.readMemValue,
        BlockState.readMemTyped, initial_peer_cell]
    refine ⟨initial.setView lane b, ?_, ?_⟩
    · rw [AgentProgram.ofBody_step_noSync (spelling := .executingAgent)]
      simp [BodySpelling.statements, run]
    · rw [DistState.view_setView_after_stepStmts (c := c) rfl initial _ run]; exact value
  · let shifted := ViewName.respellRegion (.cta c) lane encoded
    have hshifted : ViewName.address lane shifted 7 = ⟨.global 2, "@buffer", 7⟩ := by
      have hcta : ViewName.address (.cta c) encoded 0 = ⟨.global 2, "@buffer", 0⟩ := by rfl'
      have hv : ViewName.Visible lane ⟨.global 2, "@buffer", 7⟩ :=
        ViewName.visible_global _ _ _ _
      simpa [shifted, ViewName.respellRegion, hcta] using
        ViewName.address_name lane ⟨.global 2, "@buffer", 7⟩ hv
    have hcell : (initial.view lane).mem shifted 7 = MemCell.of .nat 0 := by
      change initial.cell (ViewName.address lane shifted 7) = _
      rw [hshifted]
      simp [initial, peer, sameLocal]
    have spelled : BodySpelling.enclosingCTA.statements lane [loadAt encoded] = [loadAt shifted] := by
      simp only [BodySpelling.statements, lane, List.map, loadAt, ViewName.mapStmt,
        ViewName.mapOp, ViewName.mapAccess, ViewName.mapMask]
      rfl
    obtain ⟨b, run, value⟩ : ∃ b, stepStmts [loadAt shifted] (initial.view lane) = some b ∧
        (b.regs .nat [] "readback").map (·.data PUnit.unit) = some 0 := by
      simp [loadAt, stepStmts, stepStmt, BlockState.setReg, BlockState.readMemValue,
        BlockState.readMemTyped, hcell]
    refine ⟨initial.setView lane b, ?_, ?_⟩
    · rw [AgentProgram.ofBody_step_noSync, spelled, run]; simp
    · rw [DistState.view_setView_after_stepStmts (c := c) rfl initial _ run]; exact value

private def rankArgs : VeriTile.Dist.Frontend.TritonDist.LaunchArgs :=
  { agent := .rank 0, numRanks := 2, symmetric := fun _ => Bool.true
    waitReading := .eq, order := fun _ _ => Equiv.refl _, wholeCta := Bool.false }

/-- Added scope (#881): `agentProgram` returns `none` on a rank agent. -/
theorem rankAgent_agentProgram_run_none (pc : VeriTile.Dist.Frontend.TritonDist.Cursor)
    (σ : DistState) :
    ((VeriTile.Dist.Frontend.TritonDist.agentProgram rankArgs).segment pc).run σ = none :=
  VeriTile.Dist.Frontend.TritonDist.agentProgram_run_rank rankArgs 0 rfl pc σ

/-- Added scope (#881): `projectFlat` returns `none` on a rank agent. -/
theorem rankAgent_projectFlat_none (cuts : Nat) (pc : VeriTile.Dist.Frontend.TritonDist.Cursor)
    (state : BlockState) :
    VeriTile.Dist.Frontend.TritonDist.projectFlat rankArgs cuts pc state = none :=
  VeriTile.Dist.Frontend.TritonDist.projectFlat_rank rankArgs 0 rfl cuts pc state

#axiomsClean makeBlockPtr_reads_peer
#axiomsClean makeBlockPtrDyn_reads_peer
#axiomsClean makeBlockPtrDynOffsets_reads_peer
#axiomsClean makeBlockPtrDynMetadata_reads_peer
#axiomsClean store_writes_peer
#axiomsClean atomicAdd_updates_peer
#axiomsClean atomicRMW_updates_peer
#axiomsClean mask_controls_peer_store
#axiomsClean maskOther_reads_peer_fallback
#axiomsClean branch_reads_peer_cond
#axiomsClean loop_reads_peer_body
#axiomsClean threadSpelledBody_requires_executingAgent
#axiomsClean VeriTile.Dist.Frontend.TritonDist.agentProgram_run_rank
#axiomsClean VeriTile.Dist.Frontend.TritonDist.projectFlat_rank
#axiomsClean rankAgent_agentProgram_run_none
#axiomsClean rankAgent_projectFlat_none

#print axioms threadFootprintSound
#print axioms peerReadback
#print axioms rawReadsLocal
#print axioms peerInReads
#print axioms nativeThreadRead
#print axioms publicSlice
end
end VeriTile.Tests.ThreadPeerSlice
