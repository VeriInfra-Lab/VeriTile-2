import bench.dist.tutorials.T01.Proofs.Execution
/-! First PE0→PE1 item of the pinned two-rank launch under equality waits.
Replay the complete producer cursor after its zero-threshold wait, using the
original lowering and signed store equations. The final event-pair check is
at Fire level. The S4 schedule from this wait through publication, all
subsequent items, and all-completed-schedule safety need separate proofs. -/

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
namespace VeriTile.Bench.T01.Fixed.FirstHandoff
open Execution
set_option maxRecDepth 75000
set_option maxHeartbeats 2000000
private abbrev args := launchArgs .eq 2 0 0
private noncomputable def cursor := producerWaitContinue .eq [some (.of .nat 0)]
private noncomputable def entryCut := (((body 2 0).start).prepare args (hostState.view producer0)).get (by rfl')
private noncomputable def inputState := entryCut.evaluated.state
private theorem readback_view : (producerWaitMemory .eq).view producer0 = inputState := by
  change (hostState.setView producer0 entryCut.evaluated.state).view producer0 = _
  apply DistState.view_setView_after_stepStmts (c := ⟨0,[0]⟩) rfl hostState entryCut.evaluated.code
  exact Cursor.prepare_code_runs (pc := (body 2 0).start) (args := args)
    (cut := entryCut) (by rfl') rfl
private def firstNodes (w : Work) := match w with | .code nodes => nodes | _ => []
private def codeAt (node : Node) := match node with | .code stmts => stmts | _ => []
private noncomputable def initial := cursor.work.take 2
private noncomputable def nodes := (cursor.work[2]?).toList.flatMap firstNodes
private noncomputable def copyCode := (nodes[6]?).toList.flatMap codeAt
private noncomputable def prefixBeforeStore : List Work := initial ++
  [.code (nodes.take 6 ++ [.code (copyCode.take 2)])]
private noncomputable def loadedCandidate := {cursor with work := prefixBeforeStore}.prepare args inputState
private noncomputable def loaded := (loadedCandidate.get (by rfl')).evaluated.state
private noncomputable def actual := copyCode.drop 2
private theorem actual_store : actual = Output.send.drop 1 := by rfl'
private noncomputable def prefixBeforeRead : List Work := initial ++
  [.code (nodes.take 6 ++ [.code (copyCode.take 1)])]
private noncomputable def preread := (({cursor with work := prefixBeforeRead}.prepare args inputState).get (by rfl')).evaluated.state
private theorem ireg : preread.regs .int [] "i" = some (Tile.scalar (0 : Int)) := by rfl'
private theorem src : preread.regs .ptr [] "input_ptr" = some (Tile.scalar (("input":RegionName), (0:Nat))) := by rfl'
private theorem off : preread.regs .nat [128] "offs" =
    some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
private theorem viewMem (off : Nat) : preread.mem "input" off = .real 11 := by rfl'
open Output
open private copy ptr baseWord from bench.dist.tutorials.T01.Proofs.Output
private def loadOp : Op .real [128] := .load .real (ptr "input_ptr" "i") .none
private theorem value_source : loaded.regs .real [128] "data" = evalOp loadOp preread := by rfl'
private theorem load_eq : evalOp loadOp preread = some ⟨fun _ => some (11 : ℝ)⟩ := by
  simp [-Tile.scalar_eta,loadOp,ptr,baseWord,evalOp,src,ireg,off,Tile.ptrAdd,Tile.bop,Tile.scalar,
    NumericDType.mul,Broadcast.leftIndex,Broadcast.rightIndex,BlockState.readMemValue_real,BlockState.readMem,viewMem]
private theorem dataReg : loaded.regs .real [128] "data" = some ⟨fun _ => some (11 : ℝ)⟩ :=
  value_source.trans load_eq

private abbrev remote := ViewName.ofSpace producer0 (.global 1) "queue"
private noncomputable def afterStore : BlockState :=
  (TileShape.allIndices [128]).foldl (fun (s : BlockState) (k : TileIndex [128]) =>
    s.writeMemTyped .real remote k.1.val ((some (11 : ℝ)) : WithBot ℝ)) loaded
private theorem store_runs : stepStmts actual loaded = some afterStore := by
  have dst : loaded.regs .ptr [] "remote_queue_ptr" = some (Tile.scalar (remote, (0:Nat))) := by rfl'
  have slotReg : loaded.regs .int [] "queue_offset" = some (Tile.scalar (0 : Int)) := by rfl'
  have offsets : loaded.regs .nat [128] "offs" = some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
  rw [actual_store]
  change stepStmts [.store .real [128] (ptr "remote_queue_ptr" "queue_offset") (.ref .real [128] "data") .none] loaded = _
  simp [-Tile.scalar_eta,stepStmts,stepStmt,evalOp,afterStore,dataReg,dst,slotReg,offsets,ptr,
    baseWord,Tile.ptrAdd,Tile.bop,Tile.scalar,NumericDType.mul,Broadcast.leftIndex,Broadcast.rightIndex]
open private fold_cells readback from bench.dist.tutorials.T01.Proofs.Output
private theorem stored_lane (k : Fin 128) : afterStore.mem remote k.val = .real 11 := by
  have e := fold_cells (TileShape.allIndices [128]) remote 0 (fun _ => (11:ℝ)) (k,PUnit.unit) loaded
  rw [if_pos (TileShape.mem_allIndices [128] (k,PUnit.unit))] at e
  simpa [afterStore] using e
/-- Execute the quoted store on its actual preceding load and read a
physical lane of the receiving PE after the producer writes back its view. -/
noncomputable def peerQueueReadback (k : Fin 128) : Option MemCell :=
  (stepStmts actual loaded).map (fun b => ((producerWaitMemory .eq).setView producer0 b).cell
      ⟨.global 1,"queue",k.val⟩)

/-- The host input on PE0 is 11, and the remote queue originally contains
the sentinel −1. All 128 physical queue lanes receive the input. -/
theorem source_peer_queue (k : Fin 128) : peerQueueReadback k = some (.real 11) := by
  unfold peerQueueReadback
  rw [store_runs]; simp only [Option.map_some]
  have physical : ViewName.address producer0 remote k.val = ⟨.global 1,"queue",k.val⟩ :=
    ViewName.address_name producer0 _ (ViewName.visible_global _ _ _ _)
  rw [← physical]
  change some (((producerWaitMemory .eq).setView (.cta ⟨0,[0]⟩) afterStore).cell (ViewName.address (.cta ⟨0,[0]⟩) remote k.val)) = _
  rw [readback,stored_lane]
#axiomsClean source_peer_queue
open private visitWork visitNodes visitNode Advance Advance.more Advance.cut Prefix.run from VeriTile.Dist.Frontend.TritonDist.Segments
private noncomputable def boundPrefix := (({cursor with work := initial}.prepare args inputState).get (by rfl')).evaluated
private noncomputable def boundPC : VeriTile.Dist.Frontend.TritonDist.Cursor :=
  {cursor with work := [], returned := none, waits := 0 :: cursor.waits }
private noncomputable def afterNodes (p : Prefix) (pc : VeriTile.Dist.Frontend.TritonDist.Cursor) (nodes' : List Node) : Option CutResult := do
  let a ← visitNodes args nodes' p pc
  match a with
  | Advance.more t c => visitWork args (cursor.work.drop 3) t c
  | Advance.cut t evt c => return ⟨t,some (evt,{c with work := c.work ++ cursor.work.drop 3})⟩

private noncomputable def binding := (cursor.work[1]?).toList.flatMap fun w => (firstNodes w).flatMap codeAt
private theorem rawWork : cursor.work = Work.finishWait 0 :: .code [.code binding] :: .code nodes :: cursor.work.drop 3 := by rfl'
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

private noncomputable def firstSix := visitNodes args (nodes.take 6) boundPrefix boundPC
private noncomputable def parts : Prefix × VeriTile.Dist.Frontend.TritonDist.Cursor := match firstSix with
  | some (Advance.more p k) => (p,k)
  | _ => (boundPrefix,boundPC)
private theorem six : firstSix = some (Advance.more parts.1 parts.2) := by rfl'
private theorem append_more (args : LaunchArgs) (xs ys : List Node) (p q : Prefix) (k j : VeriTile.Dist.Frontend.TritonDist.Cursor)
    (h : visitNodes args xs p k = some (Advance.more q j)) :
    visitNodes args (xs ++ ys) p k = visitNodes args ys q j := by
  induction xs generalizing p k with
  | nil =>
    simp [visitNodes] at h
    rcases h with ⟨rfl,rfl⟩
    rfl
  | cons first rest ih =>
    simp only [List.cons_append,visitNodes] at h ⊢
    cases eq : visitNode args first p k with
    | none => simp [eq] at h
    | some after =>
      cases after with
      | more p' k' => simpa [eq] using ih p' k' (by simpa [eq] using h)
      | cut p' ev k' => simp [eq] at h

private theorem factor2 : cursor.prepare args inputState = afterNodes parts.1 parts.2 (nodes.drop 6) := by
  rw [factor1]
  unfold afterNodes
  conv => lhs; rw [← List.take_append_drop 6 nodes, append_more _ _ _ _ _ _ _ six]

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
private theorem atBarrier : cursor.prepare args inputState = afterNodes stored parts.2 (nodes.drop 7) := by
  rw [factor2]
  have shape : nodes.drop 6 = Node.code copyCode :: nodes.drop 7 := by rfl'
  simp [afterNodes,shape,visitNodes,visitNode,codeRun]

private noncomputable def observations (n : Nat) (cut : Option CutResult) : Option (List Event) := do
  match n with
  | 0 => return []
  | n+1 =>
    let c ← cut
    let (g,k) ← c.next
    guard (g.tail.isEmpty && g.readLane.isNone)
    let e := g.head.event
    let rest ← observations n ((k.resume g [none]).prepare args c.evaluated.state)
    return e :: rest
/-- Ordered event groups immediately following the first real payload copy. -/
def publicationEvents : List Event := [
  .bump ⟨.phase ⟨0,[0]⟩ 0,.add,1,.atomic .cta .release⟩,
  .wait (.phase ⟨0,[0]⟩ 0) .ge 1 (.atomic .cta .acquire),
  .fence (.shmem .release),.fence .plain,
  .bump ⟨.word peerSignal,.set,1,.atomic .sys .release⟩]
private theorem source_tail : observations 5 (afterNodes stored parts.2 (nodes.drop 7)) = some publicationEvents := by rfl'
/-- Fetch the next five singleton event groups by repeatedly resuming
the actual producer cursor. Each group has no bound result register. -/
noncomputable def producerEvents : Option (List Event) :=
  observations 5 (cursor.prepare args ((producerWaitMemory .eq).view producer0))

/-- Both barrier phases, both fences and the physical SET 1 are reached by
the complete source cursor in that order. -/
theorem source_publication : producerEvents = some publicationEvents := by
  unfold producerEvents
  rw [readback_view,atBarrier]; exact source_tail
#axiomsClean source_publication

def producerRelease : Emission := ⟨producer0,
  .bump ⟨.word peerSignal,.set,1,.atomic .sys .release⟩,.noValue⟩
def consumerAcquire : Emission := ⟨consumer0,firstWait .eq 1 0 1,.noValue⟩
noncomputable def peerMemory := (producerWaitMemory .eq).setView producer0 afterStore

/-- The last checked producer event writes one to the word that the actual
consumer entry waits on. The two Fire applications use the concrete payload
writeback. This checks the event semantics, separately from assembling
intervening segment choices in the full S4 Run. -/
theorem word_fires (w : CellWrites) (history : List Occurrence) (k : Fin 128) :
  let l := hostLaunch .eq w
  let before : Machine := ⟨peerMemory,history,[]⟩
  let after := w.put peerMemory peerSignal (.of .nat 1)
  let atRead : Machine := ⟨after,history ++ [.issued producer0 producerRelease],[]⟩
  publicationEvents.getLast? = some producerRelease.event ∧ firstEvent .eq 2 1 16 = some consumerAcquire.event ∧
  Fire l before producerRelease after [] none ∧
  Fire l atRead consumerAcquire after [] (some (.of .nat 1)) ∧
  after.cell ⟨.global 1,"queue",k.val⟩ = .real 11 := by
  dsimp only
  refine ⟨rfl,(same_word_at_source .eq).2,?_,?_,?_⟩
  · exact Fire.bump _ _ 0 (by intro h; contradiction)
  · apply Fire.wait _ _ _ _ _ 1
    · change ((w.put peerMemory peerSignal (.of .nat 1)).cell peerSignal).readAs .nat = some 1
      rw [w.read_same]; rfl
    · simp [waitCmp,Cmp.holds]
  · rw [w.read_other _ _ _ _ (by simp [peerSignal])]
    have q := source_peer_queue k
    rw [peerQueueReadback,store_runs] at q
    exact Option.some.inj q
#axiomsClean word_fires
#print_trust_assumptions source_publication
#print_trust_assumptions word_fires
private noncomputable def barrierCut := (afterNodes stored parts.2 (nodes.drop 7)).get (by rfl')
private theorem wholePrepare : cursor.prepare args ((producerWaitMemory .eq).view producer0) = some barrierCut := by
  rw [readback_view,atBarrier]
  rfl'
private theorem barrierState : barrierCut.evaluated.state = afterStore := by rfl'
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram
/-- Replay of the full post-wait segment through the staging AgentProgram
returns exactly the memory used by the event pair. This also validates
earlier payload writeback at the scheduler's real segment entry. -/
theorem producer_segment_run (w : CellWrites) :
    (((hostLaunch .eq w).program producer0).segment (producerWaitContinue .eq [some (.of .nat 0)])).run
    (producerWaitMemory .eq) = some peerMemory := by
  have noReturn : cursor.returned = none := by rfl'
  have entered : cursor.enter ((producerWaitMemory .eq).view producer0) =
      some ((producerWaitMemory .eq).view producer0) := by rfl'
  have run := Cursor.prepare_code_runs (pc := cursor) (args := args) (cut := barrierCut) wholePrepare entered
  have launchOK : (producerWaitMemory .eq).numRanks = args.numRanks := by rfl'
  have bridge : ((agentProgram args).segment cursor).run (producerWaitMemory .eq) =
      (Segment.ofStmts producer0 barrierCut.evaluated.code).run (producerWaitMemory .eq) := by
    have hc : args.agent.cta?.isSome = Bool.true := by rfl'
    have pp : prepareIn args cursor (producerWaitMemory .eq) = some barrierCut := by
      simp only [prepareIn,hc,launchOK,guard,ite_true,bind,pure,Option.bind_some]
      exact wholePrepare
    have start : enterDist args cursor (producerWaitMemory .eq) = some (producerWaitMemory .eq) := by
      simp [enterDist,noReturn]
    simp [agentProgram,pp,start]
    rfl
  change ((agentProgram args).segment cursor).run (producerWaitMemory .eq) = _
  rw [bridge,Segment.ofStmts_run_view,run,barrierState]; rfl
#axiomsClean producer_segment_run
end VeriTile.Bench.T01.Fixed.FirstHandoff
