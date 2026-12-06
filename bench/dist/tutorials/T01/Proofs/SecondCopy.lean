import bench.dist.tutorials.T01.Proofs.SecondPublish
/-! The actual fixed consumer cursor after its second returned EQ1. Its full cut
copies offsets 512–639 to the physical output before arriving at the next CTA
barrier. The reference state below supplies only the local registers and the
values of the 128 source lanes; `resume_cut` transports to the reached view. -/
namespace VeriTile.Bench.T01.Fixed.SecondCopy
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Execution SourceProgress Generations ConsumerOutput HostSignals Retirement SecondTurn SecondPublish
open private secondCut secondGroup from bench.dist.tutorials.T01.Proofs.Retirement
open private prologueStmt from bench.dist.tutorials.T01.Proofs.Execution
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram
set_option maxRecDepth 75000
set_option maxHeartbeats 1500000
private abbrev args := launchArgs .eq 2 1 16
private noncomputable def cursor := secondGroup.2.resume secondGroup.1 [some (.of .nat 1)]
private noncomputable def inputState : BlockState :=
  {secondCut.evaluated.state with mem := fun _ _ => .real 11}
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
private theorem ireg : preread.regs .int [] "queue_offset" = some (Tile.scalar (4 : Int)) := by rfl'
private theorem src : preread.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue":RegionName), (0:Nat))) := by rfl'
private theorem off : preread.regs .nat [128] "offs" =
    some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
private theorem queueCell (k : Fin 128) : preread.mem "queue" (512+k.val) = .real 11 := by rfl'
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
    s.writeMemTyped .real "output" (512+k.1.val) ((some (11 : ℝ)) : WithBot ℝ)) loaded
private theorem index_nat (k : Nat) : ((512 : Int) + k).toNat = 512+k := by omega
private theorem store_runs : stepStmts actual loaded = some afterStore := by
  have idx : loaded.regs .int [] "i" = some (Tile.scalar (4 : Int)) := by rfl'
  have offsets : loaded.regs .nat [128] "offs" = some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
  rw [actual_store]
  change stepStmts [.store .real [128] output (.ref .real [128] "data") .none] loaded = _
  simp [-Tile.scalar_eta,stepStmts,stepStmt,evalOp,afterStore,dataReg,idx,offsets,output,
    baseWord,Tile.bop,Tile.scalar,NumericDType.mul,NumericDType.add,Broadcast.leftIndex,
    Broadcast.rightIndex,Region.cast,index_nat]
open private fold_cells readback from bench.dist.tutorials.T01.Proofs.Output
private theorem stored_lane (k : Fin 128) : afterStore.mem "output" (512+k.val) = .real 11 := by
  have e := fold_cells (TileShape.allIndices [128]) "output" 512 (fun _ => (11:ℝ)) (k,PUnit.unit) loaded
  rw [if_pos (TileShape.mem_allIndices [128] (k,PUnit.unit))] at e
  simpa [afterStore] using e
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
private theorem prepared : cursor.prepare args inputState = some barrierCut := by rw [atBarrier]; rfl'
private theorem post : barrierCut.evaluated.state = afterStore := by rfl'

open private skipHeader from bench.dist.tutorials.T01.Proofs.HandoffExecution
private noncomputable def hdr := barrierCut.evaluated.code.take (barrierCut.evaluated.code.length - 2)
private theorem splitCode : barrierCut.evaluated.code = hdr ++ receive := by rfl'
private theorem pureHeader : hdr.all prologueStmt = Bool.true := by rfl'
private theorem headerRun : stepStmts hdr inputState = some preread := by rw [←stepPrefixCode_eq]; rfl'
private def lanesAt (r : RegionName) : Set BlockCell := {c | ∃ k : Fin 128, c = (r,512+k.val)}
private theorem loadFoot : stmtFoot (.assign .real [128] "data" loadOp) preread = (lanesAt "queue",∅) := by
  simp [-Tile.scalar_eta,stmtFoot,loadOp,ptr,baseWord,opReads,accessCells,MaskOpt.Active,evalOp,src,ireg,off,
    Tile.bop,Tile.scalar,NumericDType.mul,Broadcast.leftIndex,Broadcast.rightIndex,lanesAt]
private theorem storeFoot : stmtFoot (.store .real [128] output (.ref .real [128] "data") .none)
    loaded = (∅,lanesAt "output") := by
  have idx : loaded.regs .int [] "i" = some (Tile.scalar (4 : Int)) := by rfl'
  have offsets : loaded.regs .nat [128] "offs" = some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
  simp [-Tile.scalar_eta,stmtFoot,memReads,maskReads,output,baseWord,opReads,accessCells,MaskOpt.Active,
    evalOp,idx,offsets,Tile.bop,Tile.scalar,NumericDType.mul,NumericDType.add,
    Broadcast.leftIndex,Broadcast.rightIndex,Region.cast,lanesAt,index_nat]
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

private theorem canonicalLane (j : Fin 128) : barrierCut.evaluated.state.mem "output" (512+j.val) = .real 11 := by rw [post]; exact stored_lane j
private theorem resume_cut (s : BlockState) (h : BlockAgree (lanesAt "queue") inputState s) :
    ∃ t, cursor.prepare args s = some t ∧ t.next = barrierCut.next ∧ t.evaluated.code = barrierCut.evaluated.code ∧
    stmtsFoot t.evaluated.code s = (lanesAt "queue", lanesAt "output") ∧
    BlockAgree ∅ barrierCut.evaluated.state t.evaluated.state ∧
    ∀ j : Fin 128, t.evaluated.state.mem "output" (512+j.val) = .real 11 := by
  have resolver : args.ByteRangeRespects (lanesAt "queue") := by intro _ _ _ _ _ _; rfl
  have cov : (stmtsFoot barrierCut.evaluated.code inputState).1 ⊆ lanesAt "queue" := by rw [wholeFoot]
  have ec : cursor.enter inputState = some inputState := by rfl'
  obtain ⟨t,ht,hn,hc,ha⟩ := Cursor.prepare_frame resolver prepared ec h cov
  obtain ⟨foot, sim⟩ := stmtsFoot_congr barrierCut.evaluated.code (lanesAt "queue") inputState s h cov
  have et : cursor.enter s = some s := by unfold Cursor.enter; rfl'
  have runC := Cursor.prepare_code_runs prepared ec
  have runT := Cursor.prepare_code_runs ht et
  rw [hc] at runT
  rw [runC,runT,wholeFoot] at sim
  cases sim with
  | some rel =>
    refine ⟨t,ht,hn,hc,by rw [hc,foot,wholeFoot],BlockAgree.mono (Set.empty_subset _) ha,fun j => ?_⟩
    have mem := rel.1.mem (r := "output") (o := 512+j.val) (Or.inr ⟨j,rfl⟩)
    exact mem.symm.trans (canonicalLane j)

private noncomputable abbrev l := hostLaunch .eq physicalWriter
/-- The runs that identify the cursor use only actor selections. A selected
segment or a successful event group has a unique result. -/
private theorem actor_unique {P} {l : Launch P} {s t u : Config P} {a}
    (lhs : step l s (.agent a) t) (rhs : step l s (.agent a) u) : t = u := by
  cases lhs with
  | segment hp hc ho ha hs =>
    cases rhs with
    | segment qp qc qo qa qs =>
      rw [hp] at qp; cases qp
      subst_vars
      rw [←hc] at qs ⊢; rw [hs] at qs; cases qs; rfl
    | fire qp _ _ => rw [hp] at qp; cases qp
  | fire hp ho hg =>
    cases rhs with
    | segment qp _ _ _ _ => rw [hp] at qp; cases qp
    | fire qp _ qg =>
      rw [hp] at qp; cases qp
      obtain ⟨rfl,rfl⟩ := hg.deterministic qg
      rfl

private theorem actors_unique {P} {l : Launch P} {s t u : Config P} {actors : List Agent}
    (left : Run l s (actors.map Choice.agent) t)
    (right : Run l s (actors.map Choice.agent) u) : t = u := by
  induction actors generalizing s with
  | nil => cases left; cases right; rfl
  | cons a xs ih =>
    cases left with
    | cons st rest =>
      cases right with
      | cons su more =>
        cases actor_unique st su
        exact ih rest more

open private retired_cursor Site.next notifySite park_prepared from bench.dist.tutorials.T01.Proofs.Retirement
open private appendOne from bench.dist.tutorials.T01.Proofs.HandoffExecution
open private blockAgree_empty_of_sameLocal from VeriTile.Staging.Dist.TritonDistProgram
private theorem parked :
    ∃ s, Run l (l.initial hostState) (firstRoundSchedule ++ [.agent consumer0]) s ∧
      s.pc consumer0 = some (.waiting (waitAt .eq 1 9) [] (secondGroup.2.resume secondGroup.1)) ∧
      s.mem.view consumer0 = secondCut.evaluated.state ∧ s.mem.numRanks = 2 := by
  obtain ⟨s,run,_,pc,geo,view,_,_,_,_⟩ := retired_cursor
  have hit : (Site.next notifySite).prepare args (s.mem.view consumer0) = some secondCut := by rw [view]; rfl'
  obtain ⟨f,next,wait,v,_,g,_⟩ := park_prepared s _ secondCut secondGroup.1 secondGroup.2 pc geo
    (by rfl') (by rfl') hit (by rfl') (by rfl') (by rfl')
  have emission : secondGroup.1.head.emission consumer0 = waitAt .eq 1 9 := by rfl'
  rw [emission] at wait
  exact ⟨f,appendOne run next,wait,v,g⟩

private theorem last_choice {P} {la : Launch P} {s f : Config P} {cs : Schedule} {c : Choice}
    (run : Run la s (cs ++ [c]) f) : ∃ mid, Run la s cs mid ∧ step la mid c f := by
  induction cs generalizing s with
  | nil =>
    cases run with
    | cons x rest => cases rest; exact ⟨_,.nil _,x⟩
  | cons a xs ih =>
    cases run with
    | cons x rest =>
      obtain ⟨mid,rr,st⟩ := ih rest
      exact ⟨mid,.cons x rr,st⟩

private theorem wait_memory {s f : Config Cursor} {k}
    (pc : s.pc consumer0 = some (.waiting (waitAt .eq 1 9) [] k))
    (st : step l s (.agent consumer0) f) : s.mem = f.mem := by
  cases st with
  | segment at_ _ _ _ _ => rw [pc] at at_; cases at_
  | fire at_ _ events =>
    rw [pc] at at_; cases at_
    cases events with
    | cons _ _ _ x rest => cases x; cases rest; rfl

private theorem after_acquire : ∃ f, Run l (l.initial hostState)
    (SecondTurn.schedule ++ List.replicate 10 (.agent producer4) ++ [.agent consumer0]) f ∧
    f.pc consumer0 = some (.ready cursor) ∧ f.mem.numRanks = 2 ∧
    BlockAgree ∅ inputState (f.mem.view consumer0) ∧
    f.trace = afterPublishTrace ++ [(consumer0,firstWait .eq 1 4 1)] ∧
    (f.mem.cell peerWord).readAs .nat = some 1 ∧
    ∀ j : Fin 128, f.mem.cell ⟨.global 1,"queue",512+j.val⟩ = .real 11 := by
  obtain ⟨t,b,z,f,k,ins,first,_,bpc,early,zrun,_,_,last,run,fpc,word,tr,payload⟩ := slot_four_publish_and_acquire
  rw [installsPhysicalWords] at ins
  cases ins
  obtain ⟨p,prun,ppc,pv,pg⟩ := parked
  let firstActors := List.replicate 12 producer0 ++ List.replicate 13 consumer0
  have eqp : b=p := actors_unique (actors:=firstActors) (by exact first) (by exact prun)
  subst b
  rw [ppc] at bpc
  cases bpc
  obtain ⟨t',_,z',_,i',_,_,run',_,_,_,_,_,_,_,_,inputs,_,_,_⟩ := admitted_firing
  rw [installsPhysicalWords] at i'
  cases i'
  have eqz : z=z' := actors_unique (actors:=firstActors ++ [producer4,producer4]) (by exact zrun) (by exact run')
  subst z'
  obtain ⟨m,mrun,st⟩ := last_choice last
  have keep := unscheduled (w:=physicalWriter) (r:=.eq) rfl consumer0 early (by simp [producer4,consumer0,SourceProgress.ctaAgent])
  have keep' := unscheduled (w:=physicalWriter) (r:=.eq) rfl consumer0 mrun (by simp [producer4,consumer0,SourceProgress.ctaAgent])
  have wpc := keep'.1.symm.trans (keep.1.symm.trans ppc)
  have wm := wait_memory wpc st
  have ctx : p.mem.context consumer0=f.mem.context consumer0 :=
    keep.2.2.trans (keep'.2.2.trans (congrArg (fun m => m.context consumer0) wm))
  have local_ : DistState.SameLocal consumer0 p.mem f.mem := by
    change {p.mem.block 1 [16] with mem := (f.mem.block 1 [16]).mem} = f.mem.block 1 [16]
    apply BlockState.ext <;> intros <;> first
      | rfl
      | exact congrFun (congrFun (congrFun (congrArg AgentContext.regs ctx) _) _) _
      | exact congrFun (congrFun (congrArg AgentContext.undef ctx) _) _
      | exact congrFun (congrArg AgentContext.numPids ctx) _
  have same : BlockAgree ∅ secondCut.evaluated.state (f.mem.view consumer0) := by
    rw [←pv]; exact blockAgree_empty_of_sameLocal local_
  refine ⟨f,run,fpc,?_,⟨by intro _ _ h; exact False.elim h,same.regs,same.pids,same.undef,same.numPids⟩,tr,word,?_⟩
  · rw [←wm,←keep'.2.1,←keep.2.1,pg]
  · intro j; exact (payload j).trans (inputs j)

/-- The 38 actor choices through the second successful consumer EQ1. -/
noncomputable def acquireSchedule : Schedule :=
  SecondTurn.schedule ++ List.replicate 10 (.agent producer4) ++ [.agent consumer0]

/-- PE1's 128 physical cells for item four, in the specified region. -/
def tile (r : RegionName) : Set Addr := {p | ∃ j : Fin 128, p = ⟨.global 1,r,512+j.val⟩}

private theorem physical (r : RegionName)
    (localAddr : ∀ k, ViewName.address consumer0 r k = ⟨.global 1,r,k⟩) :
    (fun q : BlockCell => ViewName.address consumer0 q.1 q.2) '' lanesAt r = tile r := by
  ext p
  constructor
  · rintro ⟨q,⟨j,rfl⟩,rfl⟩
    exact ⟨j,localAddr _⟩
  · rintro ⟨j,rfl⟩
    exact ⟨(r,512+j.val),⟨j,rfl⟩,localAddr _⟩

private noncomputable def group := barrierCut.next.get (by rfl')
private def arrival : Emission := ⟨consumer0,.bump ⟨.phase ⟨1,[16]⟩ 0,.add,1,.atomic .cta .release⟩,.noValue⟩

/-- The 39th choice selects the same destination CTA whose slot-four EQ1 just
fired. Expose both physical address sets from the signed segment history. -/
private theorem copy_step (s : Config Cursor) (here : s.pc consumer0 = some (.ready cursor))
    (geo : s.mem.numRanks = 2) (tr : s.trace = afterPublishTrace ++ [(consumer0,firstWait .eq 1 4 1)])
    (local_ : BlockAgree ∅ inputState (s.mem.view consumer0))
    (queue : ∀ j : Fin 128, s.mem.cell ⟨.global 1,"queue",512+j.val⟩ = .real 11) :
    ∃ f, step l s (.agent consumer0) f ∧ f.trace = s.trace ∧
      f.history = s.history ++ [.segment consumer0 (tile "queue") (tile "output")] ∧
      (∀ j : Fin 128, f.mem.cell ⟨.global 1,"output",512+j.val⟩ = .real 11) ∧
      (∀ p, p ∉ tile "output" → f.mem.cell p = s.mem.cell p) ∧ f.mem.numRanks = 2 ∧
      f.pc consumer0 = some (.waiting arrival [] (group.2.resume group.1)) ∧
      BlockAgree ∅ barrierCut.evaluated.state (f.mem.view consumer0) := by
  have inp : BlockAgree (lanesAt "queue") inputState (s.mem.view consumer0) := by
    refine ⟨?_,local_.regs,local_.pids,local_.undef,local_.numPids⟩
    intro r o c
    obtain ⟨j,h⟩ := c
    cases h
    change .real 11 = s.mem.cell ⟨.global 1,"queue",512+j.val⟩
    exact (queue j).symm
  obtain ⟨t,ht,hn,_,hf,hl,vals⟩ := resume_cut (s.mem.view consumer0) inp
  have hcut : prepareIn args cursor s.mem = some t := by simpa [prepareIn,geo,args,launchArgs] using ht
  have noR : cursor.returned = none := by rfl'
  have ent : enterDist args cursor s.mem = some s.mem := by simp [enterDist,noR]
  let seg := (l.program consumer0).segment cursor
  let replay := Segment.ofStmts consumer0 t.evaluated.code
  have footprint : seg.reads s.mem = replay.reads s.mem ∧ seg.writes s.mem = replay.writes s.mem := by
    change ((agentProgram args).segment cursor).reads _ = _ ∧ ((agentProgram args).segment cursor).writes _ = _
    simp [agentProgram,hcut,ent,replay]; exact ⟨rfl,rfl⟩
  have rd : replay.reads s.mem = tile "queue" := by
    change (fun q : BlockCell => ViewName.address consumer0 q.1 q.2) '' (stmtsFoot t.evaluated.code (s.mem.view consumer0)).1 = _
    rw [hf]; exact physical _ (fun _ => by rfl')
  have wr : replay.writes s.mem = tile "output" := by
    change (fun q : BlockCell => ViewName.address consumer0 q.1 q.2) '' (stmtsFoot t.evaluated.code (s.mem.view consumer0)).2 = _
    rw [hf]; exact physical _ (fun _ => by rfl')
  have access : ∀ p, p ∈ seg.reads s.mem ∪ seg.writes s.mem → AccessibleAt l.symm consumer0 p ∧ ¬InFlight s.trace p := by
    intro p hp
    rw [footprint.1,footprint.2,rd,wr] at hp
    constructor
    · rcases hp with ⟨j,rfl⟩ | ⟨j,rfl⟩ <;> exact ⟨trivial,Or.inl rfl⟩
    · rw [tr]; rintro ⟨transfer,h,_⟩
      have none : transfer.pending (afterPublishTrace ++ [(consumer0,firstWait .eq 1 4 1)]) = 0 := by rfl'
      omega
  have code := Cursor.prepare_code_runs ht (show cursor.enter (s.mem.view consumer0) = some _ by rfl')
  let m := s.mem.setView consumer0 t.evaluated.state
  have run : replay.run s.mem = some m := by rw [Segment.ofStmts_run_view,code]; rfl
  have execute : seg.run s.mem = some m := by
    change ((agentProgram args).segment cursor).run _ = _
    simpa only [agentProgram,hcut,ent,Option.bind_some,bind,pure] using run
  let f : Config Cursor := {s with
    mem := m
    history := s.history ++ [.segment consumer0 (seg.reads s.mem) (seg.writes s.mem)]
    pc := Function.update s.pc consumer0 (((l.program consumer0).next cursor s.mem).cursor)}
  refine ⟨f,step.segment here rfl (by rfl) access execute,?_,?_,?_,?_,geo,?_,?_⟩
  · simp [f,Machine.trace,Occurrence.event?]
  · simp [f,footprint.1,footprint.2,rd,wr]
  · intro j
    have addr : ViewName.address consumer0 "output" (512+j.val) = ⟨.global 1,"output",512+j.val⟩ := by rfl'
    change (s.mem.setView (.cta ⟨1,[16]⟩) t.evaluated.state).cell _ = _
    rw [←addr]
    exact (readback _ _ _ _ _).trans (vals j)
  · intro p hp
    exact (Segment.ofStmts_footprintSound ⟨1,[16]⟩ t.evaluated.code).frame s.mem m run p (wr ▸ hp)
  · have g : t.next = some group := by rw [hn]; rfl'
    have next : (l.program consumer0).next cursor s.mem = .emitGroup arrival [] (group.2.resume group.1) := by
      change (agentProgram args).next cursor s.mem = _
      simp only [agentProgram,hcut,Option.bind_some,g]; rfl'
    change Function.update s.pc consumer0 (((l.program consumer0).next cursor s.mem).cursor) consumer0 = _
    rw [Function.update_self,next]; rfl
  · change BlockAgree ∅ _ ((s.mem.setView consumer0 t.evaluated.state).view consumer0)
    rw [DistState.view_setView_after_stepStmts (c := ⟨1,[16]⟩) rfl _ _ code]; exact hl

/-- A reached 39-choice run of the EQ fixed kernel, including the slot-four
publication, the enabled second consumer wait and the source copy itself.
Readback compares each of its 128 destination lanes to the installed peer FP32
input. Both the physical segment history and its frame are exposed. -/
theorem slot_four_output :
    ∃ (before result : Config Cursor), install hostWords rawHost = .ok typedFixture ∧
      Run (hostLaunch .eq physicalWriter) ((hostLaunch .eq physicalWriter).initial hostState) acquireSchedule before ∧
      before.trace = afterPublishTrace ++ [(consumer0,firstWait .eq 1 4 1)] ∧
      step (hostLaunch .eq physicalWriter) before (.agent consumer0) result ∧
      Run (hostLaunch .eq physicalWriter) ((hostLaunch .eq physicalWriter).initial hostState)
        (acquireSchedule ++ [.agent consumer0]) result ∧
      result.history = before.history ++ [.segment consumer0 (tile "queue") (tile "output")] ∧
      result.trace = before.trace ∧
      (∀ j : Fin 128, result.mem.cell ⟨.global 1,"output",512+j.val⟩ = before.mem.cell ⟨.global 1,"queue",512+j.val⟩ ∧
        Output.fp32At? result.mem ⟨.global 1,"output",512+j.val⟩ = some (typedFixture.cell ⟨.global 0,"input",512+j.val⟩)) ∧
      ∀ p, p ∉ tile "output" → result.mem.cell p = before.mem.cell p := by
  obtain ⟨s,run,pc,geo,agree,tr,_,queue⟩ := after_acquire
  obtain ⟨f,next,trace,history,output,frame,_,_,_⟩ := copy_step s pc geo tr agree queue
  refine ⟨s,f,installsPhysicalWords,run,tr,next,appendOne run next,history,trace,fun j => ⟨(output j).trans (queue j).symm,?_⟩,frame⟩
  unfold Output.fp32At?
  rw [output j]
  rfl

#axiomsClean slot_four_output
#print_trust_assumptions slot_four_output

end VeriTile.Bench.T01.Fixed.SecondCopy
