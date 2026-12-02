import VeriTile.Meta.StatementAudit
import VeriTile.Staging.Dist.SegmentSpec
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

#print axioms threadFootprintSound
#print axioms peerReadback
#print axioms rawReadsLocal
#print axioms peerInReads
#print axioms nativeThreadRead
#print axioms publicSlice
end
end VeriTile.Tests.ThreadPeerSlice
