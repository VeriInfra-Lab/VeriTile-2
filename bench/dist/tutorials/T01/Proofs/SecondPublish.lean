import bench.dist.tutorials.T01.Proofs.SecondTurn

/-! The second T01 handoff on the fixed two-rank host. The real PID4 continuation
copies item four and publishes its slot before the previously parked consumer resumes.
The proof follows this one schedule and stops before the consumer copies item four. -/
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
namespace VeriTile.Bench.T01.Fixed.SecondPublish
open Execution SourceProgress Generations ConsumerOutput HostSignals Retirement SecondTurn
open private args entryCut from bench.dist.tutorials.T01.Proofs.SecondTurn
open private prologueStmt prologue_empty from bench.dist.tutorials.T01.Proofs.Execution
open private noFence from bench.dist.tutorials.T01.Proofs.Retirement
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram
set_option maxRecDepth 75000
set_option maxHeartbeats 1300000

private noncomputable def cursor := producerContinue [some (.of .nat 0)]
private noncomputable def inputState := entryCut.evaluated.state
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
private theorem ireg : preread.regs .int [] "i" = some (Tile.scalar (4 : Int)) := by rfl'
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

private abbrev remote := ViewName.ofSpace producer4 (.global 1) "queue"
private noncomputable def afterStore : BlockState :=
  (TileShape.allIndices [128]).foldl (fun (s : BlockState) (k : TileIndex [128]) =>
    s.writeMemTyped .real remote (512+k.1.val) ((some (11 : ℝ)) : WithBot ℝ)) loaded
private theorem store_runs : stepStmts actual loaded = some afterStore := by
  have dst : loaded.regs .ptr [] "remote_queue_ptr" = some (Tile.scalar (remote, (0:Nat))) := by rfl'
  have slotReg : loaded.regs .int [] "queue_offset" = some (Tile.scalar (4 : Int)) := by rfl'
  have offsets : loaded.regs .nat [128] "offs" = some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
  rw [actual_store]
  change stepStmts [.store .real [128] (ptr "remote_queue_ptr" "queue_offset") (.ref .real [128] "data") .none] loaded = _
  simp [-Tile.scalar_eta,stepStmts,stepStmt,evalOp,afterStore,dataReg,dst,slotReg,offsets,ptr,
    baseWord,Tile.ptrAdd,Tile.bop,Tile.scalar,NumericDType.mul,Broadcast.leftIndex,Broadcast.rightIndex]
open private fold_cells readback from bench.dist.tutorials.T01.Proofs.Output
private theorem stored_lane (k : Fin 128) : afterStore.mem remote (512+k.val) = .real 11 := by
  have e := fold_cells (TileShape.allIndices [128]) remote 512 (fun _ => (11:ℝ)) (k,PUnit.unit) loaded
  rw [if_pos (TileShape.mem_allIndices [128] (k,PUnit.unit))] at e
  simpa [afterStore] using e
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
open private append_more from bench.dist.tutorials.T01.Proofs.FirstHandoff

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

private noncomputable def cut := (afterNodes stored parts.2 (nodes.drop 7)).get (by rfl')
private noncomputable def hdr := cut.evaluated.code.take (cut.evaluated.code.length - 2)
private theorem splitCode : cut.evaluated.code = hdr ++ send := by rfl'
private theorem pureHeader : hdr.all prologueStmt = Bool.true := by rfl'
private theorem headerRun : stepStmts hdr inputState = some preread := by rw [←stepPrefixCode_eq]; rfl'
open private skipHeader from bench.dist.tutorials.T01.Proofs.HandoffExecution
private def lanesAt (r : RegionName) : Set BlockCell := {c| ∃ k : Fin 128, c=(r,512+k.val)}
private theorem loadFoot : stmtFoot (.assign .real [128] "data" loadOp) preread = (lanesAt "input",∅) := by
  simp [-Tile.scalar_eta,stmtFoot,loadOp,ptr,baseWord,opReads,accessCells,MaskOpt.Active,evalOp,src,ireg,off,
    Tile.ptrAdd,Tile.bop,Tile.scalar,NumericDType.mul,Broadcast.leftIndex,Broadcast.rightIndex,lanesAt]
private theorem storeFoot : stmtFoot (.store .real [128] (ptr "remote_queue_ptr" "queue_offset")
    (.ref .real [128] "data") .none) loaded = (∅,lanesAt remote) := by
  have dst : loaded.regs .ptr [] "remote_queue_ptr" = some (Tile.scalar (remote, (0:Nat))) := by rfl'
  have slotReg : loaded.regs .int [] "queue_offset" = some (Tile.scalar (4 : Int)) := by rfl'
  have offsets : loaded.regs .nat [128] "offs" = some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
  simp [-Tile.scalar_eta,stmtFoot,memReads,maskReads,ptr,baseWord,opReads,accessCells,MaskOpt.Active,evalOp,dst,slotReg,offsets,
    Tile.ptrAdd,Tile.bop,Tile.scalar,NumericDType.mul,Broadcast.leftIndex,Broadcast.rightIndex,lanesAt]
private theorem wholeFoot : stmtsFoot cut.evaluated.code inputState = (lanesAt "input",lanesAt remote) := by
  rw [splitCode,skipHeader hdr send inputState preread pureHeader headerRun]
  have loadStep : stepStmt (.assign .real [128] "data" loadOp) preread = some loaded := by
    rw [stepStmt]; rfl'
  let store : Stmt := .store .real [128] (ptr "remote_queue_ptr" "queue_offset") (.ref .real [128] "data") .none
  change stmtsFoot (.assign .real [128] "data" loadOp :: store :: []) preread = _
  rw [stmtsFoot,loadFoot,loadStep]
  change Foot.seq (lanesAt "input",∅) (stmtsFoot [store] loaded) = _
  rw [stmtsFoot,show stmtFoot store loaded = (∅,lanesAt remote) from storeFoot]
  cases stepStmt store loaded <;> simp [stmtsFoot,Foot.seq]
private theorem canonicalRun : cursor.prepare args inputState = some cut := by rw [atBarrier]; rfl'

private theorem canonicalState : cut.evaluated.state = afterStore := by rfl'
private theorem canonicalLane (j : Fin 128) : cut.evaluated.state.mem remote (512+j.val) = .real 11 := by rw [canonicalState]; exact stored_lane j
private theorem resume_cut (s : BlockState) (h : BlockAgree (lanesAt "input") inputState s) :
    ∃ t, cursor.prepare args s = some t ∧ t.next = cut.next ∧ t.evaluated.code = cut.evaluated.code ∧
    stmtsFoot t.evaluated.code s = (lanesAt "input", lanesAt remote) ∧
    BlockAgree ∅ cut.evaluated.state t.evaluated.state ∧
    ∀ j : Fin 128, t.evaluated.state.mem remote (512+j.val) = .real 11 := by
  have resolver : args.ByteRangeRespects (lanesAt "input") := by intro _ _ _ _ _ _; rfl
  have cov : (stmtsFoot cut.evaluated.code inputState).1 ⊆ lanesAt "input" := by rw [wholeFoot]
  have ec : cursor.enter inputState = some inputState := by rfl'
  obtain ⟨t,ht,hn,hc,ha⟩ := Cursor.prepare_frame resolver canonicalRun ec h cov
  obtain ⟨foot, sim⟩ := stmtsFoot_congr cut.evaluated.code (lanesAt "input") inputState s h cov
  have et : cursor.enter s = some s := by unfold Cursor.enter; rfl'
  have runC := Cursor.prepare_code_runs canonicalRun ec
  have runT := Cursor.prepare_code_runs ht et
  rw [hc] at runT
  rw [runC,runT,wholeFoot] at sim
  cases sim with
  | some rel =>
    refine ⟨t,ht,hn,hc,by rw [hc,foot,wholeFoot],BlockAgree.mono (Set.empty_subset _) ha,fun j => ?_⟩
    have mem := rel.1.mem (r := remote) (o := 512+j.val) (Or.inr ⟨j,rfl⟩)
    exact mem.symm.trans (canonicalLane j)


private noncomputable abbrev l := hostLaunch .eq physicalWriter
private noncomputable def group := cut.next.get (by rfl')
private def arrival : Emission := ⟨producer4,.bump ⟨.phase ⟨0,[4]⟩ 0,.add,1,.atomic .cta .release⟩,.noValue⟩
private noncomputable def upto := firstRoundTrace ++ [(producer4,firstWait .eq 1 4 0)]
private theorem noTransfer (p : Addr) : ¬ InFlight upto p := by
  rintro ⟨t,h,_⟩
  have eq : t.pending upto = 0 := by rfl'
  omega
private theorem item4_step (s : Config Cursor) (here : s.pc producer4 = some (.ready cursor))
    (geo : s.mem.numRanks = 2) (tr : s.trace = upto)
    (local_ : BlockAgree ∅ inputState (s.mem.view producer4))
    (inputs : ∀ j : Fin 128, s.mem.cell ⟨.global 0,"input",512+j.val⟩ = .real 11) :
    ∃ f, step l s (.agent producer4) f ∧ f.trace = s.trace ∧
      f.pc producer4 = some (.waiting arrival [] (group.2.resume group.1)) ∧
      f.pc consumer0 = s.pc consumer0 ∧
      BlockAgree ∅ cut.evaluated.state (f.mem.view producer4) ∧
      f.mem.numRanks = 2 ∧
      (∀ j : Fin 128, f.mem.cell ⟨.global 1,"queue",512+j.val⟩ = .real 11) ∧
      f.mem.cell peerWord = s.mem.cell peerWord := by
  have inp : BlockAgree (lanesAt "input") inputState (s.mem.view producer4) := by
    refine ⟨?_,local_.regs,local_.pids,local_.undef,local_.numPids⟩
    intro r o c
    obtain ⟨j,h⟩ := c
    cases h
    change _ = s.mem.cell ⟨.global 0,"input",512+j.val⟩
    rw [inputs j]
    rfl'
  obtain ⟨t,ht,hn,hc,hf,hl,vals⟩ := resume_cut (s.mem.view producer4) inp
  have hcut : prepareIn args cursor s.mem = some t := by simpa [prepareIn,geo,args,launchArgs] using ht
  have noR : cursor.returned = none := by rfl'
  have ent : enterDist args cursor s.mem = some s.mem := by simp [enterDist,noR]
  let seg := (l.program producer4).segment cursor
  let replay := Segment.ofStmts producer4 t.evaluated.code
  have prog : l.program producer4 = agentProgram args := rfl
  have footprint : seg.reads s.mem = replay.reads s.mem ∧ seg.writes s.mem = replay.writes s.mem := by
    change ((agentProgram args).segment cursor).reads _ = _ ∧ ((agentProgram args).segment cursor).writes _ = _
    simp [agentProgram,hcut,ent,replay]; exact ⟨rfl,rfl⟩
  have access : ∀ p, p ∈ seg.reads s.mem ∪ seg.writes s.mem → AccessibleAt l.symm producer4 p ∧ ¬InFlight s.trace p := by
    intro p hp
    rw [footprint.1,footprint.2] at hp
    refine ⟨?_,tr ▸ noTransfer p⟩
    rcases hp with ⟨q,hq,rfl⟩ | ⟨q,hq,rfl⟩
    · change q ∈ (stmtsFoot t.evaluated.code (s.mem.view producer4)).1 at hq
      rw [hf] at hq; obtain ⟨j,rfl⟩ := hq
      have here : ViewName.address producer4 "input" (512+j.val) = ⟨.global 0,"input",512+j.val⟩ := by rfl'
      change AccessibleAt _ _ (ViewName.address producer4 "input" (512+j.val))
      rw [here]; exact ⟨trivial,Or.inl rfl⟩
    · change q ∈ (stmtsFoot t.evaluated.code (s.mem.view producer4)).2 at hq
      rw [hf] at hq; obtain ⟨j,rfl⟩ := hq
      have peer : ViewName.address producer4 remote (512+j.val) = ⟨.global 1,"queue",512+j.val⟩ :=
        ViewName.address_name producer4 _ (ViewName.visible_global _ _ _ _)
      change AccessibleAt _ _ (ViewName.address producer4 remote (512+j.val))
      rw [peer]
      exact ⟨trivial,Or.inr rfl⟩
  have code := Cursor.prepare_code_runs ht (show cursor.enter (s.mem.view producer4) = some _ by rfl')
  let m := s.mem.setView producer4 t.evaluated.state
  have execute : seg.run s.mem = some m := by
    have bridge : seg.run s.mem = replay.run s.mem := by
      change ((agentProgram args).segment cursor).run _ = _
      simp [agentProgram,hcut,ent,replay]; rfl
    rw [bridge,Segment.ofStmts_run_view,code]; rfl
  have g : t.next = some group := by rw [hn]; rfl'
  have next : (l.program producer4).next cursor s.mem = .emitGroup arrival [] (group.2.resume group.1) := by
    rw [prog]; simp only [agentProgram,hcut,Option.bind_some,g]; rfl'
  let f : Config Cursor := {s with
    mem := m
    history := s.history ++ [.segment producer4 (seg.reads s.mem) (seg.writes s.mem)]
    pc := Function.update s.pc producer4 (((l.program producer4).next cursor s.mem).cursor)}
  refine ⟨f,step.segment here rfl (by rfl) access execute,?_,?_,?_,?_,?_,?_,?_⟩
  · simp [f,Machine.trace,Occurrence.event?]
  · change Function.update s.pc producer4 (((l.program producer4).next cursor s.mem).cursor) producer4 = _; rw [Function.update_self,next]; rfl
  · change Function.update s.pc producer4 (((l.program producer4).next cursor s.mem).cursor) consumer0 = _
    rw [Function.update_of_ne (by decide : consumer0 ≠ producer4)]
  · change BlockAgree ∅ _ ((s.mem.setView producer4 t.evaluated.state).view producer4)
    rw [DistState.view_setView_after_stepStmts (c := ⟨0,[4]⟩) rfl _ _ code]; exact hl
  · exact geo
  · intro j
    have addr : ViewName.address producer4 remote (512+j.val) = ⟨.global 1,"queue",512+j.val⟩ :=
      ViewName.address_name producer4 _ (ViewName.visible_global _ _ _ _)
    change (s.mem.setView (.cta ⟨0,[4]⟩) t.evaluated.state).cell _ = _
    rw [←addr]
    exact (readback _ _ _ _ _).trans (vals j)
  · have frame := (Segment.ofStmts_footprintSound ⟨0,[4]⟩ t.evaluated.code).frame s.mem m
      (show replay.run s.mem = some m by rw [Segment.ofStmts_run_view,code]; rfl) peerWord
    apply frame
    rintro ⟨q,hq,eq⟩
    change q ∈ (stmtsFoot t.evaluated.code (s.mem.view producer4)).2 at hq
    rw [hf] at hq; obtain ⟨j,rfl⟩ := hq
    have addr : ViewName.address producer4 remote (512+j.val) = ⟨.global 1,"queue",512+j.val⟩ :=
      ViewName.address_name producer4 _ (ViewName.visible_global _ _ _ _)
    change ViewName.address producer4 remote (512+j.val) = peerWord at eq
    rw [addr] at eq; exact (by decide : ("queue" : RegionName) ≠ "signal") (congrArg Addr.region eq)


private structure Site where
  emitted : Emission
  next : Cursor
  state : BlockState

private noncomputable def site (pc : Cursor) (b : BlockState) : Option Site := do
  guard pc.returned.isNone
  let c ← pc.prepare args b
  guard (c.evaluated.code.all prologueStmt)
  let (g,k) ← c.next
  guard (g.tail.isEmpty && g.readLane.isNone)
  return ⟨g.head.emission producer4,k,c.evaluated.state⟩

private theorem park_prepared (s : Config Cursor) (pc : Cursor) (cut : CutResult) (g : SiteGroup) (k : Cursor)
    (atCursor : s.pc producer4 = some (.ready pc)) (geometry : s.mem.numRanks = 2)
    (valid : pc.invalid = Bool.false) (hret : pc.returned = none)
    (hp' : pc.prepare args (s.mem.view producer4) = some cut)
    (pureCode : cut.evaluated.code.all prologueStmt = Bool.true)
    (hnext : cut.next = some (g,k)) (tail : g.tail = []) :
    ∃ f, step l s (.agent producer4) f ∧
      f.pc producer4 = some (.waiting (g.head.emission producer4) [] (k.resume g)) ∧
      f.mem.view producer4 = cut.evaluated.state ∧ (∀ p, f.mem.cell p = s.mem.cell p) ∧
      f.mem.numRanks = 2 ∧ f.trace = s.trace ∧ f.pc consumer0 = s.pc consumer0 := by
  have hin : pc.enter (s.mem.view producer4) = some (s.mem.view producer4) := by simp [Cursor.enter,hret,valid]
  have codeRun := Cursor.prepare_code_runs hp' hin
  have pp : prepareIn args pc s.mem = some cut := by
    have ag : args.agent.cta?.isSome = Bool.true := by rfl
    have geo : s.mem.numRanks = args.numRanks := geometry
    simp only [prepareIn,ag,geo,guard,ite_true,bind,pure,Option.bind_some]
    exact hp'
  have ent : enterDist args pc s.mem = some s.mem := by simp [enterDist,hret]
  let source := Segment.ofStmts producer4 cut.evaluated.code
  let seg := (l.program producer4).segment pc
  let m := s.mem.setView producer4 cut.evaluated.state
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
  have nx : (l.program producer4).next pc s.mem = .emitGroup (g.head.emission producer4) [] (k.resume g) := by
    change (agentProgram args).next pc s.mem = _
    have who : args.agent = producer4 := rfl
    simp [agentProgram,pp,hnext,tail,who]
  have step := step.segment (l := l) (s := s) (a := producer4) (pc := pc) (seg := seg) atCursor rfl (by rfl)
    (by intro p hp; rw [rd',wr'] at hp; exact False.elim (hp.elim id id)) actual
  refine ⟨_,step,?_,DistState.view_setView_after_stepStmts (c := ⟨0,[4]⟩) rfl _ _ codeRun,?_,geometry,?_,?_⟩
  · change Function.update s.pc producer4 (((l.program producer4).next pc s.mem).cursor) producer4 = _
    rw [Function.update_self,nx]; rfl
  · intro p; apply (Segment.ofStmts_footprintSound ⟨0,[4]⟩ cut.evaluated.code).frame _ _ run p
    change p ∉ source.writes s.mem; rw [wr]; exact id
  · simp [Machine.trace,Occurrence.event?]
  · change Function.update s.pc producer4 (((l.program producer4).next pc s.mem).cursor) consumer0 = _; rw [Function.update_of_ne (by decide : consumer0 ≠ producer4)]

/-- Replay the real next cut with scalar-only code. This writes the actor's
local registers and frames every physical cell, including the output tile. -/
private theorem park {pc : Cursor} {b : BlockState} {v : Site} (s : Config Cursor)
    (valid : pc.invalid = Bool.false) (atCursor : s.pc producer4 = some (.ready pc)) (geometry : s.mem.numRanks = 2)
    (view : BlockAgree ∅ b (s.mem.view producer4)) (hit : site pc b = some v) :
    ∃ f, step l s (.agent producer4) f ∧ f.pc producer4 = some (.waiting v.emitted [] (fun _ => v.next)) ∧
      BlockAgree ∅ v.state (f.mem.view producer4) ∧ (∀ p, f.mem.cell p = s.mem.cell p) ∧
      f.mem.numRanks = 2 ∧ f.trace = s.trace ∧ f.pc consumer0 = s.pc consumer0 := by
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
        obtain ⟨f,st,ready,vf,fr,geo,tr,co⟩ := r
        have kn : (k.resume g) = fun _ => k := by funext vs; simp [Cursor.resume,lane]
        rw [kn] at ready
        exact ⟨f,st,ready,by rw [vf]; exact ca,fr,geo,tr,co⟩

private def phase : Emission := ⟨producer4,.wait (.phase ⟨0,[4]⟩ 0) .ge 1 (.atomic .cta .acquire),.noValue⟩
private def shmem : Emission := ⟨producer4,.fence (.shmem .release),.noValue⟩
private def sys : Emission := ⟨producer4,.fence .plain,.noValue⟩
private def notify : Emission := ⟨producer4,.bump ⟨.word peerWord,.set,1,.atomic .sys .release⟩,.noValue⟩
private noncomputable def waitSite := (site (group.2.resume group.1 [none]) cut.evaluated.state).get (by rfl')
private noncomputable def shmemSite := (site waitSite.next waitSite.state).get (by rfl')
private noncomputable def sysSite := (site shmemSite.next shmemSite.state).get (by rfl')
private noncomputable def notifySite := (site sysSite.next sysSite.state).get (by rfl')

private def fired (s : Config Cursor) (e : Emission) (k : Cursor) (m : DistState) : Config Cursor :=
  {s with
    mem := m
    history := s.history ++ [.issued producer4 e]
    pc := Function.update s.pc producer4 (some (.ready k))}

private theorem fire {s : Config Cursor} {e : Emission} {k : List (Option MemCell) → Cursor} {m : DistState}
    (here : s.pc producer4 = some (.waiting e [] k)) (owned : e.actor = producer4)
    (accessible : e.event.AccessibleBy l.symm e.actor)
    (free : ∀ kind p md, (kind,p,md) ∈ e.event.accesses → ¬ InFlight s.trace p)
    (order : ¬ PendingFence s.toMachine e) (allowed : Fire l s.toMachine e m s.pending none) :
    step l s (.agent producer4) (fired s e (k [none]) m) := by
  apply step.fire (k := k) (values := [none]) (final := (fired s e (k [none]) m).toMachine) here
  · intro x h; obtain rfl := List.mem_singleton.mp h; rw [owned]; rfl
  · exact .cons accessible free order allowed (.nil _)

private structure View (s : Config Cursor) (tr : VeriTile.Dist.Trace) (b : BlockState) (trigger : List (Option MemCell) → Cursor) : Prop where
  observed : s.trace = tr
  agree : BlockAgree ∅ b (s.mem.view producer4)
  geo : s.mem.numRanks = 2
  consumer : s.pc consumer0 = some (.waiting (waitAt .eq 1 9) [] trigger)
  queue : ∀ j : Fin 128, s.mem.cell ⟨.global 1,"queue",512+j.val⟩ = .real 11
  zero : (s.mem.cell peerWord).readAs .nat = some 0

private theorem invisible {s : Config Cursor} {tr b trigger e k} (v : View s tr b trigger)
    (here : s.pc producer4 = some (.waiting e [] k)) (who : e.actor = producer4)
    (noCells : e.event.accesses = [])
    (safe : ∀ (b : Bump) (p : Addr) (o : MemOrder), e.event = .bump b → b.counter = .word p → b.mode ≠ .shmem o)
    (enabled : Fire l s.toMachine e s.mem s.pending none) :
    ∃ f, step l s (.agent producer4) f ∧ View f (tr ++ [(producer4,e.event)]) b trigger ∧
      f.pc producer4 = some (.ready (k [none])) := by
  have st := fire here who (by intro _ _ _ h; rw [noCells] at h; cases h)
    (by intro _ _ _ h; rw [noCells] at h; cases h) (noFence safe) enabled
  refine ⟨_,st,⟨?_,v.agree,v.geo,?_,v.queue,v.zero⟩,?_⟩
  · simp [fired,Machine.trace,Occurrence.event?,who,←v.observed]
  · change Function.update s.pc producer4 (some (.ready (k [none]))) consumer0 = _
    rw [Function.update_of_ne (by decide : consumer0 ≠ producer4)]; exact v.consumer
  · simp [fired]

private theorem visit {s : Config Cursor} {tr b trigger pc target e} (v : View s tr b trigger)
    (here : s.pc producer4 = some (.ready pc)) (valid : pc.invalid = Bool.false)
    (hit : site pc b = some target) (ev : target.emitted = e) (who : e.actor = producer4)
    (noCells : e.event.accesses = [])
    (safe : ∀ (b : Bump) (p : Addr) (o : MemOrder), e.event = .bump b → b.counter = .word p → b.mode ≠ .shmem o)
    (enabled : ∀ m : Machine, m.trace = tr → Fire l m e m.mem m.pending none) :
    ∃ f, Run l s [.agent producer4,.agent producer4] f ∧ View f (tr ++ [(producer4,e.event)]) target.state trigger ∧
      f.pc producer4 = some (.ready target.next) := by
  obtain ⟨p,st,parked,agree,fr,geo,tr',consumer⟩ := park s valid here v.geo v.agree hit
  rw [ev] at parked
  have vv : View p tr target.state trigger := ⟨tr'.trans v.observed,agree,geo,consumer.trans v.consumer,
    fun j => (fr _).trans (v.queue j),by rw [fr]; exact v.zero⟩
  obtain ⟨f,one,vf,pc'⟩ := invisible vv parked who noCells safe (enabled _ vv.observed)
  exact ⟨f,.cons st (.cons one (.nil _)),vf,pc'⟩

/-- Physical events through the second producer publication, including its CTA barrier. -/
noncomputable def afterPublishTrace :=
  upto ++ [(producer4,arrival.event),(producer4,phase.event),(producer4,shmem.event),(producer4,sys.event),(producer4,notify.event)]

open private appendRun from bench.dist.tutorials.T01.Proofs.HandoffExecution
private theorem publish_and_acquire {s : Config Cursor} {trigger} (v : View s upto cut.evaluated.state trigger)
    (here : s.pc producer4 = some (.waiting arrival [] (group.2.resume group.1))) :
    ∃ f, Run l s (List.replicate 9 (.agent producer4) ++ [.agent consumer0]) f ∧
      f.pc consumer0 = some (.ready (trigger [some (.of .nat 1)])) ∧
      f.trace = afterPublishTrace ++ [(consumer0,firstWait .eq 1 4 1)] ∧
      (f.mem.cell peerWord).readAs .nat = some 1 ∧
      ∀ j : Fin 128, f.mem.cell ⟨.global 1,"queue",512+j.val⟩ = .real 11 := by
  obtain ⟨a,aStep,av,apc⟩ := invisible v here rfl rfl (by intro _ _ _ eq; cases eq; simp) (by
    apply Fire.bump _ _ 0
    intro _
    change some (Counter.value l.initialCount s.trace _) = some 0
    rw [v.observed]; rfl')
  obtain ⟨w,wr,wv,wpc⟩ := visit av apc (by rfl') (target := waitSite) (by rfl') (e:=phase) (by rfl') rfl rfl
    (by intro _ _ _ eq; cases eq) (by
      intro m tr; apply Fire.wait _ _ _ _ _ 1 _ (Nat.le_refl _)
      change some (Counter.value l.initialCount m.trace _) = some 1
      rw [tr]; rfl')
  obtain ⟨h,hr,hv,hpc⟩ := visit wv wpc (by rfl') (target:=shmemSite) (by rfl') (e:=shmem) (by rfl') rfl rfl
    (by intro _ _ _ eq; cases eq) (fun _ _ => Fire.fence _ _)
  obtain ⟨y,yr,yv,ypc⟩ := visit hv hpc (by rfl') (target:=sysSite) (by rfl') (e:=sys) (by rfl') rfl rfl
    (by intro _ _ _ eq; cases eq) (fun _ _ => Fire.fence _ _)
  obtain ⟨n,ns,npc,_,frame,_,ntr,consumer⟩ := park y (by rfl') ypc yv.geo yv.agree (v:=notifySite) (by rfl')
  have event : notifySite.emitted = notify := by rfl'
  rw [event] at npc
  let cell := physicalWriter.put n.mem peerWord (.of .nat 1)
  have set : Fire l n.toMachine notify cell n.pending none := Fire.bump _ _ 0 (by intro bad; contradiction)
  have free : ∀ p, ¬ InFlight n.trace p := by
    intro p; rw [ntr,yv.observed]; rintro ⟨t,nonzero,_⟩
    have eq : t.pending ((((upto ++ [(producer4,arrival.event)]) ++ [(producer4,phase.event)]) ++ [(producer4,shmem.event)]) ++ [(producer4,sys.event)]) = 0 := by rfl'
    omega
  have one := fire (m:=cell) npc (by rfl) (by
    intro kind p mode mem; change (kind,p,mode) ∈ [(_,peerWord,_)] at mem
    simp only [List.mem_singleton,Prod.mk.injEq] at mem; rw [mem.2.1]; exact ⟨trivial,Or.inr rfl⟩)
    (fun _ p _ _ => free p) (by
      apply noFence; intro b p o eq; cases eq; simp) set
  let issued := fired n notify notifySite.next cell
  have count : (issued.mem.cell (signal 1 (position 9))).readAs .nat = some (threshold 9) := by
    change ((physicalWriter.put _ peerWord _).cell peerWord).readAs .nat = some 1
    rw [CellWrites.read_same]; rfl
  have preserved : issued.pc consumer0 = some (.waiting (waitAt .eq 1 9) [] trigger) := by
    change Function.update n.pc producer4 (some (.ready notifySite.next)) consumer0 = _
    rw [Function.update_of_ne (by decide : consumer0 ≠ producer4),consumer]; exact yv.consumer
  have pub : issued.trace = afterPublishTrace := by
    change (n.history ++ [_]).filterMap _ = _
    rw [List.filterMap_append]
    change n.trace ++ [_] = _
    rw [ntr,yv.observed]; rfl'
  have no : ¬ InFlight issued.trace (signal 1 (position 9)) := by
    rw [pub]; rintro ⟨t,positive,_⟩
    have eq : t.pending afterPublishTrace = 0 := by rfl'
    omega
  let f := resumed issued consumer0 (waitAt .eq 1 9) trigger 1
  have last : step l issued (.agent consumer0) f := fire_word .eq physicalWriter issued 1 9 count no _ preserved
  refine ⟨f,?_,?_,?_,count,?_⟩
  · have end_ : Run l y [.agent producer4,.agent producer4,.agent consumer0] f := .cons ns (.cons one (.cons last (.nil _)))
    have mid := appendRun wr (appendRun hr (appendRun yr end_))
    exact Run.cons aStep mid
  · exact Function.update_self consumer0 (some (.ready (trigger [some (.of .nat 1)]))) issued.pc
  · change (issued.history ++ [_]).filterMap _ = _
    rw [List.filterMap_append]; change issued.trace ++ [_] = _; rw [pub]; rfl'
  · intro j
    change (physicalWriter.put _ peerWord _).cell _ = _
    rw [CellWrites.read_other _ _ _ _ _ (by intro eq; exact (by decide : ("queue":RegionName) ≠ "signal") (congrArg Addr.region eq)),frame]; exact yv.queue j



/-- In one execution admitted by the real fixed host, PE1/PID16 blocks at slot four.
PE0/PID4 then fires EQ0, copies all 128 input lanes, completes its own CTA
barrier, issues both fences and SET1, and releases that original consumer EQ1. -/
theorem slot_four_publish_and_acquire :
    ∃ (typed : DistState) (before afterZero done_ : Config Cursor) (ck : List (Option MemCell) → Cursor),
      install hostWords rawHost = .ok typed ∧
      Run (hostLaunch .eq physicalWriter) ((hostLaunch .eq physicalWriter).initial (Output.algorithmState typed)) (firstRoundSchedule ++ [.agent consumer0]) before ∧
      (¬ ∃ t, step (hostLaunch .eq physicalWriter) before (.agent consumer0) t) ∧
      before.pc consumer0 = some (.waiting (waitAt .eq 1 9) [] ck) ∧
      Run l before [.agent producer4,.agent producer4] afterZero ∧
      Run (hostLaunch .eq physicalWriter) ((hostLaunch .eq physicalWriter).initial (Output.algorithmState typed)) SecondTurn.schedule afterZero ∧
      (afterZero.mem.cell peerWord).readAs .nat = some 0 ∧
      afterZero.pc consumer0 = some (.waiting (waitAt .eq 1 9) [] ck) ∧
      Run (hostLaunch .eq physicalWriter) afterZero (List.replicate 10 (.agent producer4) ++ [.agent consumer0]) done_ ∧
      Run (hostLaunch .eq physicalWriter) ((hostLaunch .eq physicalWriter).initial (Output.algorithmState typed))
        (SecondTurn.schedule ++ List.replicate 10 (.agent producer4) ++ [.agent consumer0]) done_ ∧
      done_.pc consumer0 = some (.ready (ck [some (.of .nat 1)])) ∧
      (done_.mem.cell peerWord).readAs .nat = some 1 ∧
      done_.trace = afterPublishTrace ++ [(consumer0,firstWait .eq 1 4 1)] ∧
      ∀ j : Fin 128, done_.mem.cell ⟨.global 1,"queue",512+j.val⟩ = afterZero.mem.cell ⟨.global 0,"input",512+j.val⟩ := by
  obtain ⟨typed,before,s,ck,install,first,no,run,here,consumer,tr,_,zero,_,geo,agree,inputs,_,reachZero,beforePC⟩ := admitted_firing
  obtain ⟨p,st,ptr,pready,pc,pa,pg,queue,pw⟩ := item4_step s here geo tr agree inputs
  have v : View p upto cut.evaluated.state ck := View.mk (ptr.trans tr) pa pg (pc.trans consumer) queue (by rw [pw]; exact zero)
  obtain ⟨f,follow,fpc,tr',count,tile⟩ := publish_and_acquire v pready
  have fromZero : Run l s (List.replicate 10 (.agent producer4) ++ [.agent consumer0]) f := .cons st follow
  refine ⟨typed,before,s,f,ck,install,first,no,beforePC,reachZero,run,zero,consumer,fromZero,?_,fpc,count,tr',fun j => (tile j).trans (inputs j).symm⟩
  simpa only [List.append_assoc] using appendRun run fromZero
#axiomsClean slot_four_publish_and_acquire
#print_trust_assumptions slot_four_publish_and_acquire
end VeriTile.Bench.T01.Fixed.SecondPublish
