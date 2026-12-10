import bench.dist.tutorials.T01.Proofs.ConsumerOutput
/-! The original (unrepaired) T01 body on the pinned two-rank host launch, under
equality waits (#1375). `originalBody` and `originalHostLaunch` are copies of
`Fixed.body` and `Fixed.Execution.hostLaunch` with the quoted
`producer_consumer_kernel` in place of the Appendix A body. Neither `hostLaunch`
nor any other fixed definition is changed.

From `hostState`, ten choices of PE0 CTA0 run its entry segment, fire its
gpu-scoped remote wait, run its payload segment (load of the PE0 input tile,
store into the PE1 queue tile), fire both phases of its CTA barrier and its
shmem fence, and fire its system-scope SET 1 on the PE1 signal word. Two choices
of PE1 CTA16 then run its entry segment and fire its gpu-scoped EQ1 wait on that
word, and a third runs its copy segment, which loads the PE1 queue tile. -/
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
namespace VeriTile.Bench.T01.Original
open VeriTile.Bench.T01 VeriTile.Bench.T01.Fixed
open Execution ConsumerOutput

/-- The quoted original kernel (T01:64-148) at the fixed tutorial's constants. -/
def originalBody (ranks rank : Nat) : Body :=
  producer_consumer_kernel rank ranks slots tileWidth producers consumers "input" "output" "queue" "signal"

/-- `Execution.hostLaunch` with the original body: same grid, fixture geometry,
argument bindings, rosters and cell writer. -/
noncomputable def originalHostLaunch (reading : DL.WaitReading) (w : CellWrites) :
    Launch VeriTile.Dist.Frontend.TritonDist.Cursor where
  program a := agentProgram { (launchArgs reading 2 a.rankOf 0) with agent := a }
  start a := match a with
    | .cta ⟨r, [pid]⟩ => if r < 2 ∧ pid < producers + consumers then some (originalBody 2 r).start else none
    | _ => none
  symm := (launchArgs reading 2 0 0).symmetric
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun c => match c with | .phase c _ => some [.cta c] | _ => none
  cells := w

/-- The original source issues gpu-scoped acquire waits on the physical signal word. -/
def gpuWait (rank offset value : Nat) : Event :=
  .wait (.word ⟨.global rank, "signal", offset⟩) .eq value (.atomic .gpu .acquire)

abbrev PC := VeriTile.Dist.Frontend.TritonDist.Cursor
noncomputable abbrev launch := originalHostLaunch .eq physicalWriter

open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram

/-- One prepared cut of a CTA program: its segment replays the cut's code on the
agent's view, with the cut's footprint, and its next group is the cut's group. -/
theorem cutFacts (args : LaunchArgs) (pc : PC) (σ : DistState) (cut : CutResult)
    (hc : args.agent.cta?.isSome = Bool.true) (ranks : σ.numRanks = args.numRanks)
    (valid : pc.invalid = Bool.false) (ret : pc.returned = none)
    (prep : pc.prepare args (σ.view args.agent) = some cut) :
    ((agentProgram args).segment pc).run σ = some (σ.setView args.agent cut.evaluated.state) ∧
    ((agentProgram args).segment pc).reads σ = (Segment.ofStmts args.agent cut.evaluated.code).reads σ ∧
    ((agentProgram args).segment pc).writes σ = (Segment.ofStmts args.agent cut.evaluated.code).writes σ ∧
    (agentProgram args).next pc σ = (match cut.next with
      | none => .finish
      | some (g, k) => .emitGroup (g.head.emission args.agent) (g.tail.map (·.emission args.agent))
          (k.resume g)) := by
  have pp : prepareIn args pc σ = some cut := by
    simp only [prepareIn, hc, ranks, guard, ite_true, bind, pure, Option.bind_some]
    simpa using prep
  have en : enterDist args pc σ = some σ := by simp [enterDist, ret]
  have entered : pc.enter (σ.view args.agent) = some (σ.view args.agent) := by
    simp [Cursor.enter, valid, ret, guard]
  have runs := Cursor.prepare_code_runs prep entered
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [agentProgram, pp, en, Option.bind_some, bind]
    rw [Segment.ofStmts_run_view, runs]; rfl
  · simp only [agentProgram, pp, en]
  · simp only [agentProgram, pp, en]
  · simp only [agentProgram, pp, Option.bind_some]
    cases cut.next <;> rfl

/-! ## Scheduler steps of singleton groups -/

/-- The scheduler cursor that a prepared cut leaves. -/
def cutCursor (a : Agent) (cut : CutResult) : Option (VeriTile.Dist.Cursor PC) :=
  match cut.next with
  | none => none
  | some (g, k) => some (.waiting (g.head.emission a) (g.tail.map (·.emission a)) (k.resume g))

/-- After the segment of `cut`, run by `a` from `s`. -/
noncomputable def afterSeg (s : Config PC) (a : Agent) (cut : CutResult) : Config PC :=
  { s with
    mem := s.mem.setView a cut.evaluated.state
    history := s.history ++ [.segment a ((Segment.ofStmts a cut.evaluated.code).reads s.mem)
      ((Segment.ofStmts a cut.evaluated.code).writes s.mem)]
    pc := Function.update s.pc a (cutCursor a cut) }

/-- After `a` fires the singleton group `e`, with memory `mem`, resuming at `k`. -/
noncomputable def afterFire (s : Config PC) (a : Agent) (e : Emission) (mem : DistState) (k : PC) :
    Config PC :=
  { s with
    mem := mem
    history := s.history ++ [.issued a e]
    pc := Function.update s.pc a (some (.ready k)) }

theorem segStep {s : Config PC} {a : Agent} {args : LaunchArgs} {pc : PC} {cut : CutResult}
    (prog : launch.program a = agentProgram args) (actor : args.agent = a)
    (hc : args.agent.cta?.isSome = Bool.true) (ranks : s.mem.numRanks = args.numRanks)
    (valid : pc.invalid = Bool.false) (ret : pc.returned = none)
    (atPC : s.pc a = some (.ready pc)) (prep : pc.prepare args (s.mem.view a) = some cut)
    (access : ∀ p, p ∈ (Segment.ofStmts a cut.evaluated.code).reads s.mem ∪
      (Segment.ofStmts a cut.evaluated.code).writes s.mem →
      AccessibleAt launch.symm a p ∧ ¬ InFlight s.trace p) :
    step launch s (.agent a) (afterSeg s a cut) := by
  subst actor
  obtain ⟨run, rd, wr, nx⟩ := cutFacts args pc s.mem cut hc ranks valid ret prep
  have st := step.segment (l := launch) (s := s) (a := args.agent) (pc := pc)
    (seg := (launch.program args.agent).segment pc) atPC rfl (by rw [prog]; rfl)
    (by rw [prog, rd, wr]; exact access) (by rw [prog]; exact run)
  have cur : ((launch.program args.agent).next pc s.mem).cursor = cutCursor args.agent cut := by
    rw [prog, nx]; unfold cutCursor; cases cut.next <;> rfl
  rw [cur, prog, rd, wr] at st
  exact st

theorem fireStep {s : Config PC} {a : Agent} {e : Emission} {k : List (Option MemCell) → PC}
    {mem : DistState} {v : Option MemCell}
    (atPC : s.pc a = some (.waiting e [] k)) (owned : e.actor.within a)
    (acc : e.event.AccessibleBy launch.symm e.actor)
    (avail : ∀ kind p m, (kind, p, m) ∈ e.event.accesses → ¬ InFlight s.trace p)
    (clear : s.pending = []) (fire : Fire launch s.toMachine e mem s.pending v) :
    step launch s (.agent a) (afterFire s a e mem (k [v])) := by
  have group : FireGroup launch a s.toMachine [e] ⟨mem, s.history ++ [.issued a e], s.pending⟩ [v] := by
    refine .cons acc avail ?_ fire (.nil _)
    rintro (⟨o, h, _⟩ | ⟨_, o, h, _⟩) <;> change o ∈ s.pending at h <;> rw [clear] at h <;> cases h
  exact step.fire atPC (by intro x hx; obtain rfl : x = e := List.mem_singleton.mp hx; exact owned) group

theorem trace_afterSeg (s : Config PC) (a : Agent) (cut : CutResult) :
    (afterSeg s a cut).trace = s.trace := by
  simp [afterSeg, Machine.trace, Occurrence.event?]

theorem trace_afterFire (s : Config PC) (a : Agent) (e : Emission) (mem : DistState) (k : PC) :
    (afterFire s a e mem k).trace = s.trace ++ [(e.actor, e.event)] := by
  simp [afterFire, Machine.trace, Occurrence.event?]

/-- No transfer is in flight in a trace without initiations. -/
theorem noFlight {tr : Trace} (h : ∀ x ∈ tr, ∀ t, x.2 ≠ .initiate t) (p : Addr) : ¬ InFlight tr p := by
  rintro ⟨t, pos, -⟩
  have zero : tr.countP (fun x => x.2 = .initiate t) = 0 :=
    List.countP_eq_zero.mpr (fun x hx => by simpa using h x hx t)
  simp [Transfer.pending, zero] at pos

open private prologueStmt prologue_empty from bench.dist.tutorials.T01.Proofs.Execution

/-- A segment whose code has an empty footprint accesses nothing. -/
theorem quietAccess {a : Agent} {code : List Stmt} {σ : DistState}
    (empty : ∀ b, stmtsFoot code b = (∅, ∅)) {P : Addr → Prop} :
    ∀ p, p ∈ (Segment.ofStmts a code).reads σ ∪ (Segment.ofStmts a code).writes σ → P p := by
  intro p h
  simp [Segment.ofStmts, empty] at h

/-- A CTA segment with an empty footprint keeps every physical cell. -/
theorem quietFrame {a : Agent} {c : Cta} {code : List Stmt} {σ : DistState} {b : BlockState}
    (ha : a = .cta c) (empty : ∀ b, stmtsFoot code b = (∅, ∅)) (run : stepStmts code (σ.view a) = some b)
    (p : Addr) : (σ.setView a b).cell p = σ.cell p := by
  subst ha
  apply (Segment.ofStmts_footprintSound c code).frame σ _ (by rw [Segment.ofStmts_run_view, run]; rfl) p
  simp [Segment.ofStmts, empty]

/-! ## The producer: PE0 CTA0 up to its SET -/

private abbrev pArgs := launchArgs .eq 2 0 0
private abbrev cArgs := launchArgs .eq 2 1 16

theorem pProg : launch.program producer0 = agentProgram pArgs := rfl
theorem cProg : launch.program consumer0 = agentProgram cArgs := rfl

set_option maxRecDepth 100000
set_option maxHeartbeats 4000000

/-- Producer events in source order: the gpu wait for an empty slot (T01:92-99),
both phases of `__syncthreads()` (T01:106), the shmem fence (T01:107) and the
SET of the PE1 full word (T01:109-116). -/
def waitEmpty : Emission := ⟨producer0, gpuWait 1 0 0, .noValue⟩
def arrive : Emission := ⟨producer0, .bump ⟨.phase ⟨0,[0]⟩ 0, .add, 1, .atomic .cta .release⟩, .noValue⟩
def awaitPhase : Emission := ⟨producer0, .wait (.phase ⟨0,[0]⟩ 0) .ge 1 (.atomic .cta .acquire), .noValue⟩
def shmemFence : Emission := ⟨producer0, .fence (.shmem .release), .noValue⟩
def setFull : Emission := ⟨producer0, .bump ⟨.word peerSignal, .set, 1, .atomic .sys .release⟩, .noValue⟩
/-- The consumer's gpu wait for the full slot (T01:126-133). -/
def waitFull : Emission := ⟨consumer0, gpuWait 1 0 1, .noValue⟩

noncomputable def pcut0 := ((originalBody 2 0).start.prepare pArgs (hostState.view producer0)).get (by rfl')
noncomputable def pk0 := (pcut0.next.get (by rfl')).2.resume (pcut0.next.get (by rfl')).1

/-! ### The payload cut (T01:100-104)

The store writes algorithm reals, which kernel reduction does not evaluate, so
the cut is factored as in `FirstHandoff`: the prefix through `dl.symm_at` is
reduced, the store is evaluated by `simp` with the loaded tile kept abstract. -/

open private ptr baseWord from bench.dist.tutorials.T01.Proofs.Output
open private skipHeader lanesAt from bench.dist.tutorials.T01.Proofs.HandoffExecution
open private visitWork visitNodes visitNode Advance Advance.more Advance.cut Prefix.run
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private stepPrefixCode from VeriTile.Dist.Frontend.TritonDist.Segments
open private append_more from bench.dist.tutorials.T01.Proofs.FirstHandoff

private def isData : Stmt → Bool | .assign _ _ "data" _ => Bool.true | _ => Bool.false
private def loadOp : Op .real [128] := .load .real (ptr "input_ptr" "i") .none
private def loadData : Stmt := .assign .real [128] "data" loadOp
private def storeRemote : Stmt :=
  .store .real [128] (ptr "__triton_dist_site3_result" "queue_offset") (.ref .real [128] "data") .none
/-- The producer's view name of the PE1 queue, as `dl.symm_at(queue_ptr, peer_rank)` returns it. -/
abbrev remoteQueue := ViewName.ofSpace producer0 (.global 1) "queue"

private def firstNodes (w : Work) := match w with | .code nodes => nodes | _ => []
private def codeAt (node : Node) := match node with | .code stmts => stmts | _ => []

namespace Payload
private noncomputable def cursor := pk0 [some (.of .nat 0)]
private noncomputable def inputState := pcut0.evaluated.state
private noncomputable def initial := cursor.work.take 2
private noncomputable def nodes := (cursor.work[2]?).toList.flatMap firstNodes
private noncomputable def binding := (cursor.work[1]?).toList.flatMap fun w => (firstNodes w).flatMap codeAt
private noncomputable def boundPrefix := (({cursor with work := initial}.prepare pArgs inputState).get (by rfl')).evaluated
private noncomputable def boundPC : PC := {cursor with work := [], returned := none, waits := 0 :: cursor.waits }
private noncomputable def afterNodes (p : Prefix) (pc : PC) (nodes' : List Node) : Option CutResult := do
  let a ← visitNodes pArgs nodes' p pc
  match a with
  | Advance.more t c => visitWork pArgs (cursor.work.drop 3) t c
  | Advance.cut t evt c => return ⟨t,some (evt,{c with work := c.work ++ cursor.work.drop 3})⟩
private theorem rawWork : cursor.work = Work.finishWait 0 :: .code [.code binding] :: .code nodes :: cursor.work.drop 3 := by rfl'
private theorem boundRun : Prefix.run ⟨inputState,[]⟩ binding = some boundPrefix := by rfl'
private theorem factor1 : cursor.prepare pArgs inputState = afterNodes boundPrefix boundPC nodes := by
  have valid : cursor.wholeSimt = Bool.false := by rfl'
  have entered : cursor.enter inputState = some inputState := by rfl'
  have launch : (pArgs.agent.cta?.isSome && decide (pArgs.agent.rankOf < pArgs.numRanks)) = Bool.true := by rfl'
  unfold Cursor.prepare
  simp only [valid,Bool.not_false,Bool.true_or,Bool.and_true,entered,launch,guard,ite_true,bind,pure,Option.bind_some]
  conv => lhs; rw [rawWork]
  simp [visitWork,visitNodes,visitNode,boundRun,afterNodes,boundPC,valid]
  congr 1
private noncomputable def firstFour := visitNodes pArgs (nodes.take 4) boundPrefix boundPC
private noncomputable def parts : Prefix × PC := match firstFour with
  | some (Advance.more p k) => (p,k)
  | _ => (boundPrefix,boundPC)
private theorem four : firstFour = some (Advance.more parts.1 parts.2) := by rfl'
private theorem factor2 : cursor.prepare pArgs inputState = afterNodes parts.1 parts.2 (nodes.drop 4) := by
  rw [factor1]
  unfold afterNodes
  conv => lhs; rw [← List.take_append_drop 4 nodes, append_more _ _ _ _ _ _ _ four]
private noncomputable def storeCode := (nodes[4]?).toList.flatMap codeAt
private theorem storeShape : storeCode = [storeRemote] := by rfl'
private noncomputable def loaded := parts.1.state
private noncomputable def data : Tile .real [128] := (loaded.regs .real [128] "data").get (by rfl')
/-- The producer's block state after its store into the PE1 queue tile. -/
noncomputable def afterStore : BlockState :=
  (TileShape.allIndices [128]).foldl (fun (s : BlockState) (k : TileIndex [128]) =>
    s.writeMemTyped .real remoteQueue k.1.val (data.data k)) loaded
private theorem store_runs : stepStmts [storeRemote] loaded = some afterStore := by
  have dst : loaded.regs .ptr [] "__triton_dist_site3_result" = some (Tile.scalar (remoteQueue, (0:Nat))) := by rfl'
  have slotReg : loaded.regs .int [] "queue_offset" = some (Tile.scalar (0 : Int)) := by rfl'
  have offsets : loaded.regs .nat [128] "offs" = some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
  have dataReg : loaded.regs .real [128] "data" = some data := by rfl'
  simp [-Tile.scalar_eta,storeRemote,stepStmts,stepStmt,evalOp,afterStore,dataReg,dst,slotReg,offsets,ptr,
    baseWord,Tile.ptrAdd,Tile.bop,Tile.scalar,NumericDType.mul,Broadcast.leftIndex,Broadcast.rightIndex]
private noncomputable def stored : Prefix := ⟨afterStore, parts.1.code ++ storeCode⟩
private theorem codeRun : Prefix.run parts.1 storeCode = some stored := by
  have access : noAtomicStmts storeCode = Bool.true := by rfl'
  have eqn : stepStmts storeCode parts.1.state = some afterStore := by rw [storeShape]; exact store_runs
  simp [Prefix.run,access,stepPrefixCode_eq,eqn,stored]
private theorem atBarrier : cursor.prepare pArgs inputState = afterNodes stored parts.2 (nodes.drop 5) := by
  rw [factor2]
  have shape : nodes.drop 4 = Node.code storeCode :: nodes.drop 5 := by rfl'
  simp [afterNodes,shape,visitNodes,visitNode,codeRun]
/-- The payload cut, ending at the CTA barrier arrival. -/
noncomputable def barrierCut := (afterNodes stored parts.2 (nodes.drop 5)).get (by rfl')
theorem prepared : (pk0 [some (.of .nat 0)]).prepare pArgs pcut0.evaluated.state = some barrierCut := by
  change cursor.prepare pArgs inputState = _
  rw [atBarrier]; rfl'
theorem barrierState : barrierCut.evaluated.state = afterStore := by rfl'
end Payload

noncomputable def pcut1 := Payload.barrierCut
noncomputable def pk1 := (pcut1.next.get (by rfl')).2.resume (pcut1.next.get (by rfl')).1
noncomputable def pcut2 := ((pk1 [none]).prepare pArgs Payload.afterStore).get (by rfl')
noncomputable def pk2 := (pcut2.next.get (by rfl')).2.resume (pcut2.next.get (by rfl')).1
noncomputable def pcut3 := ((pk2 [none]).prepare pArgs pcut2.evaluated.state).get (by rfl')
noncomputable def pk3 := (pcut3.next.get (by rfl')).2.resume (pcut3.next.get (by rfl')).1
noncomputable def pcut4 := ((pk3 [none]).prepare pArgs pcut3.evaluated.state).get (by rfl')
noncomputable def pk4 := (pcut4.next.get (by rfl')).2.resume (pcut4.next.get (by rfl')).1

theorem pcur0 : cutCursor producer0 pcut0 = some (.waiting waitEmpty [] pk0) := by rfl'
theorem pcur1 : cutCursor producer0 pcut1 = some (.waiting arrive [] pk1) := by rfl'
theorem pcur2 : cutCursor producer0 pcut2 = some (.waiting awaitPhase [] pk2) := by rfl'
theorem pcur3 : cutCursor producer0 pcut3 = some (.waiting shmemFence [] pk3) := by rfl'
theorem pcur4 : cutCursor producer0 pcut4 = some (.waiting setFull [] pk4) := by rfl'

theorem pquiet0 : ∀ b, stmtsFoot pcut0.evaluated.code b = (∅, ∅) := prologue_empty _ (by rfl')
theorem pquiet2 : ∀ b, stmtsFoot pcut2.evaluated.code b = (∅, ∅) := prologue_empty _ (by rfl')
theorem pquiet3 : ∀ b, stmtsFoot pcut3.evaluated.code b = (∅, ∅) := prologue_empty _ (by rfl')
theorem pquiet4 : ∀ b, stmtsFoot pcut4.evaluated.code b = (∅, ∅) := prologue_empty _ (by rfl')

theorem ranks_setView (σ : DistState) (c : Cta) (b : BlockState) :
    (σ.setView (.cta c) b).numRanks = σ.numRanks := rfl

theorem runsOf {σ : DistState} {a : Agent} {args : LaunchArgs} {pc : PC} {cut : CutResult}
    (valid : pc.invalid = Bool.false) (ret : pc.returned = none)
    (prep : pc.prepare args (σ.view a) = some cut) :
    stepStmts cut.evaluated.code (σ.view a) = some cut.evaluated.state :=
  Cursor.prepare_code_runs prep (by simp [Cursor.enter, valid, ret, guard])

theorem viewAfter {σ : DistState} {a : Agent} {c : Cta} {args : LaunchArgs} {pc : PC} {cut : CutResult}
    (ha : a.cta? = some c) (valid : pc.invalid = Bool.false) (ret : pc.returned = none)
    (prep : pc.prepare args (σ.view a) = some cut) :
    (σ.setView a cut.evaluated.state).view a = cut.evaluated.state :=
  DistState.view_setView_after_stepStmts ha σ _ (runsOf valid ret prep)

noncomputable def c0 : Config PC := launch.initial hostState
noncomputable def c1 := afterSeg c0 producer0 pcut0
noncomputable def c2 := afterFire c1 producer0 waitEmpty c1.mem (pk0 [some (.of .nat 0)])
noncomputable def c3 := afterSeg c2 producer0 pcut1
noncomputable def c4 := afterFire c3 producer0 arrive c3.mem (pk1 [none])
noncomputable def c5 := afterSeg c4 producer0 pcut2
noncomputable def c6 := afterFire c5 producer0 awaitPhase c5.mem (pk2 [none])
noncomputable def c7 := afterSeg c6 producer0 pcut3
noncomputable def c8 := afterFire c7 producer0 shmemFence c7.mem (pk3 [none])
noncomputable def c9 := afterSeg c8 producer0 pcut4
noncomputable def c10 := afterFire c9 producer0 setFull (physicalWriter.put c9.mem peerSignal (.of .nat 1)) (pk4 [none])

theorem pv0 : (originalBody 2 0).start.invalid = Bool.false ∧ (originalBody 2 0).start.returned = none := ⟨rfl, rfl⟩
theorem pv1 : (pk0 [some (.of .nat 0)]).invalid = Bool.false ∧ (pk0 [some (.of .nat 0)]).returned = none := by
  constructor <;> rfl'
theorem pv2 : (pk1 [none]).invalid = Bool.false ∧ (pk1 [none]).returned = none := by constructor <;> rfl'
theorem pv3 : (pk2 [none]).invalid = Bool.false ∧ (pk2 [none]).returned = none := by constructor <;> rfl'
theorem pv4 : (pk3 [none]).invalid = Bool.false ∧ (pk3 [none]).returned = none := by constructor <;> rfl'

theorem pp0 : (originalBody 2 0).start.prepare pArgs (c0.mem.view producer0) = some pcut0 :=
  by rfl'
theorem pp1 : (pk0 [some (.of .nat 0)]).prepare pArgs (c2.mem.view producer0) = some pcut1 := by
  rw [show c2.mem = c0.mem.setView producer0 pcut0.evaluated.state from rfl, viewAfter rfl pv0.1 pv0.2 pp0]
  exact Payload.prepared
theorem pp2 : (pk1 [none]).prepare pArgs (c4.mem.view producer0) = some pcut2 := by
  rw [show c4.mem = c2.mem.setView producer0 pcut1.evaluated.state from rfl, viewAfter rfl pv1.1 pv1.2 pp1,
    show pcut1.evaluated.state = Payload.afterStore from Payload.barrierState]
  rfl'
theorem pp3 : (pk2 [none]).prepare pArgs (c6.mem.view producer0) = some pcut3 := by
  rw [show c6.mem = c4.mem.setView producer0 pcut2.evaluated.state from rfl, viewAfter rfl pv2.1 pv2.2 pp2]
  rfl'
theorem pp4 : (pk3 [none]).prepare pArgs (c8.mem.view producer0) = some pcut4 := by
  rw [show c8.mem = c6.mem.setView producer0 pcut3.evaluated.state from rfl, viewAfter rfl pv3.1 pv3.2 pp3]
  rfl'

/-- No transfer has been initiated. -/
def NoInit (s : Config PC) : Prop := ∀ x ∈ s.trace, ∀ t, x.2 ≠ .initiate t

theorem noInit0 : NoInit c0 := by simp [NoInit, c0, Launch.initial, Machine.trace]
theorem noInit_seg {s : Config PC} {a : Agent} {cut : CutResult} (h : NoInit s) :
    NoInit (afterSeg s a cut) := by
  unfold NoInit; rw [trace_afterSeg]; exact h
theorem noInit_fire {s : Config PC} {a : Agent} {e : Emission} {m : DistState} {k : PC}
    (h : NoInit s) (he : ∀ t, e.event ≠ .initiate t) : NoInit (afterFire s a e m k) := by
  unfold NoInit; rw [trace_afterFire]
  simp only [List.mem_append, List.mem_singleton]
  rintro x (hx | rfl) t
  · exact h x hx t
  · exact he t

theorem ni1 : NoInit c1 := noInit_seg noInit0
theorem ni2 : NoInit c2 := noInit_fire ni1 (by simp [waitEmpty, gpuWait])
theorem ni3 : NoInit c3 := noInit_seg ni2
theorem ni4 : NoInit c4 := noInit_fire ni3 (by simp [arrive])
theorem ni5 : NoInit c5 := noInit_seg ni4
theorem ni6 : NoInit c6 := noInit_fire ni5 (by simp [awaitPhase])
theorem ni7 : NoInit c7 := noInit_seg ni6
theorem ni8 : NoInit c8 := noInit_fire ni7 (by simp [shmemFence])
theorem ni9 : NoInit c9 := noInit_seg ni8
theorem ni10 : NoInit c10 := noInit_fire ni9 (by simp [setFull])

theorem pending10 : c10.pending = [] := rfl

theorem signalWord (p : Addr) (h : p = peerSignal) (s : Agent) :
    AccessibleAt launch.symm s p := by
  subst h; exact ⟨trivial, Or.inr rfl⟩

/-! ### Footprint of the payload segment (T01:100-104) -/


private noncomputable def payHdr := pcut1.evaluated.code.takeWhile (fun s => !isData s)
private noncomputable def payMid := ((pcut1.evaluated.code.dropWhile (fun s => !isData s)).drop 1).dropLast
private theorem paySplit : pcut1.evaluated.code = payHdr ++ loadData :: (payMid ++ [storeRemote]) := by rfl'
private theorem payHdrPure : payHdr.all prologueStmt = Bool.true := by rfl'
private theorem payMidPure : payMid.all prologueStmt = Bool.true := by rfl'
private noncomputable def preread := (stepPrefixCode payHdr pcut0.evaluated.state).get (by rfl')
private noncomputable def fLoaded := (stepPrefixCode [loadData] preread).get (by rfl')
private noncomputable def prestore := (stepPrefixCode payMid fLoaded).get (by rfl')

private theorem loadFoot : stmtFoot loadData preread = (lanesAt "input", ∅) := by
  have src : preread.regs .ptr [] "input_ptr" = some (Tile.scalar (("input":RegionName), (0:Nat))) := by rfl'
  have ireg : preread.regs .int [] "i" = some (Tile.scalar (0 : Int)) := by rfl'
  have off : preread.regs .nat [128] "offs" = some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
  simp [-Tile.scalar_eta,loadData,stmtFoot,loadOp,ptr,baseWord,opReads,accessCells,MaskOpt.Active,evalOp,src,ireg,off,
    Tile.ptrAdd,Tile.bop,Tile.scalar,NumericDType.mul,Broadcast.leftIndex,Broadcast.rightIndex,lanesAt]

private theorem storeFoot : stmtFoot storeRemote prestore = (∅, lanesAt remoteQueue) := by
  have dst : prestore.regs .ptr [] "__triton_dist_site3_result" = some (Tile.scalar (remoteQueue, (0:Nat))) := by rfl'
  have slotReg : prestore.regs .int [] "queue_offset" = some (Tile.scalar (0 : Int)) := by rfl'
  have offsets : prestore.regs .nat [128] "offs" = some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
  simp [-Tile.scalar_eta,storeRemote,stmtFoot,memReads,maskReads,ptr,baseWord,opReads,accessCells,MaskOpt.Active,evalOp,
    dst,slotReg,offsets,Tile.ptrAdd,Tile.bop,Tile.scalar,NumericDType.mul,Broadcast.leftIndex,Broadcast.rightIndex,lanesAt]

private theorem payFoot : stmtsFoot pcut1.evaluated.code pcut0.evaluated.state =
    (lanesAt "input", lanesAt remoteQueue) := by
  have hr : stepStmts payHdr pcut0.evaluated.state = some preread := by rw [←stepPrefixCode_eq]; rfl'
  have ls : stepStmt loadData preread = some fLoaded := by
    have h : stepStmts [loadData] preread = some fLoaded := by rw [←stepPrefixCode_eq]; rfl'
    cases e : stepStmt loadData preread with
    | none => simp [stepStmts, e] at h
    | some v => simp [stepStmts, e] at h; rw [h]
  have mr : stepStmts payMid fLoaded = some prestore := by rw [←stepPrefixCode_eq]; rfl'
  rw [paySplit, skipHeader payHdr _ _ preread payHdrPure hr, stmtsFoot, loadFoot, ls]
  dsimp only
  rw [skipHeader payMid _ _ prestore payMidPure mr, stmtsFoot, storeFoot]
  cases stepStmt storeRemote prestore <;> simp [stmtsFoot, Foot.seq]

theorem c2view : c2.mem.view producer0 = pcut0.evaluated.state := viewAfter rfl pv0.1 pv0.2 pp0

/-- The payload segment loads the 128 PE0 input lanes and stores the 128 PE1 queue lanes. -/
theorem payload_cells (p : Addr) :
    (p ∈ (Segment.ofStmts producer0 pcut1.evaluated.code).reads c2.mem ↔
      ∃ k : Fin 128, p = ⟨.global 0, "input", k.val⟩) ∧
    (p ∈ (Segment.ofStmts producer0 pcut1.evaluated.code).writes c2.mem ↔
      ∃ k : Fin 128, p = ⟨.global 1, "queue", k.val⟩) := by
  have foot : stmtsFoot pcut1.evaluated.code (c2.mem.view producer0) =
      (lanesAt "input", lanesAt remoteQueue) := by rw [c2view]; exact payFoot
  have here (k : Nat) : ViewName.address producer0 "input" k = ⟨.global 0, "input", k⟩ := by rfl'
  have peer (k : Nat) : ViewName.address producer0 remoteQueue k = ⟨.global 1, "queue", k⟩ :=
    ViewName.address_name producer0 _ (ViewName.visible_global _ _ _ _)
  constructor
  · change (∃ q ∈ (stmtsFoot _ (c2.mem.view producer0)).1, _ = p) ↔ _
    rw [foot]
    constructor
    · rintro ⟨q, ⟨k, rfl⟩, rfl⟩; exact ⟨k, here k⟩
    · rintro ⟨k, rfl⟩; exact ⟨_, ⟨k, rfl⟩, here k⟩
  · change (∃ q ∈ (stmtsFoot _ (c2.mem.view producer0)).2, _ = p) ↔ _
    rw [foot]
    constructor
    · rintro ⟨q, ⟨k, rfl⟩, rfl⟩; exact ⟨k, peer k⟩
    · rintro ⟨k, rfl⟩; exact ⟨_, ⟨k, rfl⟩, peer k⟩

theorem payloadAccess : ∀ p, p ∈ (Segment.ofStmts producer0 pcut1.evaluated.code).reads c2.mem ∪
    (Segment.ofStmts producer0 pcut1.evaluated.code).writes c2.mem →
    AccessibleAt launch.symm producer0 p ∧ ¬ InFlight c2.trace p := by
  intro p h
  refine ⟨?_, noFlight ni2 p⟩
  rcases h with h | h
  · obtain ⟨k, rfl⟩ := (payload_cells p).1.mp h; exact ⟨trivial, Or.inl rfl⟩
  · obtain ⟨k, rfl⟩ := (payload_cells p).2.mp h; exact ⟨trivial, Or.inr rfl⟩

theorem st1 : step launch c0 (.agent producer0) c1 :=
  segStep pProg rfl rfl (by rfl') pv0.1 pv0.2 (by rfl') pp0 (quietAccess pquiet0)

theorem st2 : step launch c1 (.agent producer0) c2 := by
  apply fireStep (k := pk0) (by simp [c1, afterSeg, pcur0]) (by rfl)
  · intro k p m h; simp [waitEmpty, gpuWait, Event.accesses] at h
    exact signalWord p h.2.1 _
  · intro _ p _ _; exact noFlight ni1 p
  · rfl
  · apply Fire.wait _ _ _ _ _ 0 _ (by simp [Cmp.holds])
    change ((c0.mem.setView producer0 pcut0.evaluated.state).cell peerSignal).readAs .nat = some 0
    rw [quietFrame (a := producer0) rfl pquiet0 (runsOf pv0.1 pv0.2 pp0)]; rfl'

theorem st3 : step launch c2 (.agent producer0) c3 :=
  segStep pProg rfl rfl (by rfl') pv1.1 pv1.2 (by simp [c2, afterFire]) pp1 payloadAccess

theorem st4 : step launch c3 (.agent producer0) c4 := by
  apply fireStep (k := pk1) (by simp [c3, afterSeg, pcur1]) (by rfl)
  · intro k p m h; simp [arrive, Event.accesses, Bump.accesses] at h
  · intro _ p _ _; exact noFlight ni3 p
  · rfl
  · apply Fire.bump _ _ 0
    intro _; rfl'

theorem st5 : step launch c4 (.agent producer0) c5 :=
  segStep pProg rfl rfl (by rfl') pv2.1 pv2.2 (by simp [c4, afterFire]) pp2 (quietAccess pquiet2)

theorem st6 : step launch c5 (.agent producer0) c6 := by
  apply fireStep (k := pk2) (by simp [c5, afterSeg, pcur2]) (by rfl)
  · intro k p m h; simp [awaitPhase, Event.accesses] at h
  · intro _ p _ _; exact noFlight ni5 p
  · rfl
  · exact Fire.wait _ _ _ _ _ 1 (by rfl') (by simp [Cmp.holds])

theorem st7 : step launch c6 (.agent producer0) c7 :=
  segStep pProg rfl rfl (by rfl') pv3.1 pv3.2 (by simp [c6, afterFire]) pp3 (quietAccess pquiet3)

theorem st8 : step launch c7 (.agent producer0) c8 := by
  apply fireStep (k := pk3) (by simp [c7, afterSeg, pcur3]) (by rfl)
  · intro k p m h; simp [shmemFence, Event.accesses] at h
  · intro _ p _ _; exact noFlight ni7 p
  · rfl
  · exact Fire.fence _ _

theorem st9 : step launch c8 (.agent producer0) c9 :=
  segStep pProg rfl rfl (by rfl') pv4.1 pv4.2 (by simp [c8, afterFire]) pp4 (quietAccess pquiet4)

theorem st10 : step launch c9 (.agent producer0) c10 := by
  apply fireStep (k := pk4) (by simp [c9, afterSeg, pcur4]) (by rfl)
  · intro k p m h; simp [setFull, Event.accesses, Bump.accesses] at h
    exact signalWord p h.2.1 _
  · intro _ p _ _; exact noFlight ni9 p
  · rfl
  · exact Fire.bump _ _ 0 (by intro h; contradiction)

/-! ## The consumer: PE1 CTA16 parks and fires its gpu wait -/

noncomputable def ccut0 := ((originalBody 2 1).start.prepare cArgs (c10.mem.view consumer0)).get (by rfl')
noncomputable def ck0 := (ccut0.next.get (by rfl')).2.resume (ccut0.next.get (by rfl')).1
theorem ccur0 : cutCursor consumer0 ccut0 = some (.waiting waitFull [] ck0) := by rfl'
theorem cquiet0 : ∀ b, stmtsFoot ccut0.evaluated.code b = (∅, ∅) := prologue_empty _ (by rfl')
theorem cp0 : (originalBody 2 1).start.prepare cArgs (c10.mem.view consumer0) = some ccut0 :=
  by rfl'

noncomputable def c11 := afterSeg c10 consumer0 ccut0
noncomputable def c12 := afterFire c11 consumer0 waitFull c11.mem (ck0 [some (.of .nat 1)])

theorem ni11 : NoInit c11 := noInit_seg ni10
theorem ni12 : NoInit c12 := noInit_fire ni11 (by simp [waitFull, gpuWait])

theorem consumerEntry : c10.pc consumer0 = some (.ready (originalBody 2 1).start) := by
  simp [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, c0, afterSeg, afterFire, Function.update,
    producer0, consumer0, Launch.initial, launch, originalHostLaunch, producers, consumers]

theorem st11 : step launch c10 (.agent consumer0) c11 :=
  segStep cProg rfl rfl (by rfl') rfl rfl consumerEntry cp0 (quietAccess cquiet0)

theorem st12 : step launch c11 (.agent consumer0) c12 := by
  apply fireStep (k := ck0) (by simp [c11, afterSeg, ccur0]) (by rfl)
  · intro k p m h; simp [waitFull, gpuWait, Event.accesses] at h
    exact signalWord p h.2.1 _
  · intro _ p _ _; exact noFlight ni11 p
  · rfl
  · apply Fire.wait _ _ _ _ _ 1 _ (by simp [Cmp.holds])
    change ((c10.mem.setView consumer0 ccut0.evaluated.state).cell peerSignal).readAs .nat = some 1
    rw [quietFrame (a := consumer0) rfl cquiet0 (runsOf rfl rfl cp0)]
    change ((physicalWriter.put c9.mem peerSignal (.of .nat 1)).cell peerSignal).readAs .nat = some 1
    rw [physicalWriter.read_same]; rfl

/-- Ten producer choices and two consumer choices from the initialized launch. -/
theorem runB : Run launch (launch.initial hostState)
    (List.replicate 10 (.agent producer0) ++ [.agent consumer0, .agent consumer0]) c12 :=
  .cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5 (.cons st6 (.cons st7 (.cons st8
    (.cons st9 (.cons st10 (.cons st11 (.cons st12 (.nil _))))))))))))


/-! ## The consumer's copy segment (T01:134-136) -/

namespace Copy
private noncomputable def cursor := ck0 [some (.of .nat 1)]
private noncomputable def inputState := ccut0.evaluated.state
private noncomputable def initial := cursor.work.take 2
private noncomputable def nodes := (cursor.work[2]?).toList.flatMap firstNodes
private noncomputable def copyCode := (nodes[2]?).toList.flatMap codeAt
private noncomputable def binding := (cursor.work[1]?).toList.flatMap fun w => (firstNodes w).flatMap codeAt
private noncomputable def boundPrefix := (({cursor with work := initial}.prepare cArgs inputState).get (by rfl')).evaluated
private noncomputable def boundPC : PC := {cursor with work := [], returned := none, waits := 7 :: cursor.waits }
private noncomputable def afterNodes (p : Prefix) (pc : PC) (nodes' : List Node) : Option CutResult := do
  let a ← visitNodes cArgs nodes' p pc
  match a with
  | Advance.more t c => visitWork cArgs (cursor.work.drop 3) t c
  | Advance.cut t evt c => return ⟨t,some (evt,{c with work := c.work ++ cursor.work.drop 3})⟩
private theorem rawWork : cursor.work = Work.finishWait 7 :: .code [.code binding] :: .code nodes :: cursor.work.drop 3 := by rfl'
private theorem boundRun : Prefix.run ⟨inputState,[]⟩ binding = some boundPrefix := by rfl'
private theorem factor1 : cursor.prepare cArgs inputState = afterNodes boundPrefix boundPC nodes := by
  have valid : cursor.wholeSimt = Bool.false := by rfl'
  have entered : cursor.enter inputState = some inputState := by rfl'
  have launch : (cArgs.agent.cta?.isSome && decide (cArgs.agent.rankOf < cArgs.numRanks)) = Bool.true := by rfl'
  unfold Cursor.prepare
  simp only [valid,Bool.not_false,Bool.true_or,Bool.and_true,entered,launch,guard,ite_true,bind,pure,Option.bind_some]
  conv => lhs; rw [rawWork]
  simp [visitWork,visitNodes,visitNode,boundRun,afterNodes,boundPC,valid]
  congr 1
private noncomputable def firstTwo := visitNodes cArgs (nodes.take 2) boundPrefix boundPC
private noncomputable def parts : Prefix × PC := match firstTwo with
  | some (Advance.more p k) => (p,k)
  | _ => (boundPrefix,boundPC)
private theorem two : firstTwo = some (Advance.more parts.1 parts.2) := by rfl'
private theorem factor2 : cursor.prepare cArgs inputState = afterNodes parts.1 parts.2 (nodes.drop 2) := by
  rw [factor1]
  unfold afterNodes
  conv => lhs; rw [← List.take_append_drop 2 nodes, append_more _ _ _ _ _ _ _ two]
private noncomputable def loaded := (stepPrefixCode (copyCode.take 2) parts.1.state).get (by rfl')
private noncomputable def data : Tile .real [128] := (loaded.regs .real [128] "data").get (by rfl')
private noncomputable def afterStore : BlockState :=
  (TileShape.allIndices [128]).foldl (fun (s : BlockState) (k : TileIndex [128]) =>
    s.writeMemTyped .real "output" k.1.val (data.data k)) loaded
open private output from bench.dist.tutorials.T01.Proofs.Output
private theorem actual_store : copyCode.drop 2 = Output.receive.drop 1 := by rfl'
private theorem store_runs : stepStmts (copyCode.drop 2) loaded = some afterStore := by
  have idx : loaded.regs .int [] "i" = some (Tile.scalar (0 : Int)) := by rfl'
  have offsets : loaded.regs .nat [128] "offs" = some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
  have dataReg : loaded.regs .real [128] "data" = some data := by rfl'
  rw [actual_store]
  change stepStmts [.store .real [128] output (.ref .real [128] "data") .none] loaded = _
  simp [-Tile.scalar_eta,stepStmts,stepStmt,evalOp,afterStore,dataReg,idx,offsets,output,
    baseWord,Tile.bop,Tile.scalar,NumericDType.mul,NumericDType.add,Broadcast.leftIndex,
    Broadcast.rightIndex,Region.cast]
private noncomputable def stored : Prefix := ⟨afterStore, parts.1.code ++ copyCode⟩
private theorem codeRun : Prefix.run parts.1 copyCode = some stored := by
  have access : noAtomicStmts copyCode = Bool.true := by rfl'
  have before : stepStmts (copyCode.take 2) parts.1.state = some loaded := by rw [←stepPrefixCode_eq]; rfl'
  have eqn : stepStmts copyCode parts.1.state = some afterStore := by
    calc stepStmts copyCode parts.1.state = stepStmts ((copyCode.take 2) ++ copyCode.drop 2) parts.1.state :=
            congrArg (fun xs => stepStmts xs parts.1.state) (List.take_append_drop 2 copyCode).symm
         _ = _ := (stepStmts.append_some before).trans store_runs
  simp [Prefix.run,access,stepPrefixCode_eq,eqn,stored]
private theorem atBarrier : cursor.prepare cArgs inputState = afterNodes stored parts.2 (nodes.drop 3) := by
  rw [factor2]
  have shape : nodes.drop 2 = Node.code copyCode :: nodes.drop 3 := by rfl'
  simp [afterNodes,shape,visitNodes,visitNode,codeRun]
/-- The copy cut, ending at the consumer's CTA barrier arrival. -/
noncomputable def barrierCut := (afterNodes stored parts.2 (nodes.drop 3)).get (by rfl')
theorem prepared : (ck0 [some (.of .nat 1)]).prepare cArgs ccut0.evaluated.state = some barrierCut := by
  change cursor.prepare cArgs inputState = _
  rw [atBarrier]; rfl'
end Copy

noncomputable def ccut1 := Copy.barrierCut
theorem cv1 : (ck0 [some (.of .nat 1)]).invalid = Bool.false ∧ (ck0 [some (.of .nat 1)]).returned = none := by
  constructor <;> rfl'
theorem c12view : c12.mem.view consumer0 = ccut0.evaluated.state := viewAfter rfl rfl rfl cp0
theorem cp1 : (ck0 [some (.of .nat 1)]).prepare cArgs (c12.mem.view consumer0) = some ccut1 := by
  rw [c12view]; exact Copy.prepared

open private output from bench.dist.tutorials.T01.Proofs.Output
private def localQueue : Op .real [128] := .load .real (ptr "queue_ptr" "queue_offset") .none
private def storeOut : Stmt := .store .real [128] output (.ref .real [128] "data") .none
private noncomputable def cpHdr := ccut1.evaluated.code.take (ccut1.evaluated.code.length - 2)
private theorem cpSplit : ccut1.evaluated.code = cpHdr ++ Output.receive := by rfl'
private theorem cpHdrPure : cpHdr.all prologueStmt = Bool.true := by rfl'
private noncomputable def cpre := (stepPrefixCode cpHdr ccut0.evaluated.state).get (by rfl')
private noncomputable def cloaded := (stepPrefixCode [.assign .real [128] "data" localQueue] cpre).get (by rfl')

private theorem queueFoot : stmtFoot (.assign .real [128] "data" localQueue) cpre = (lanesAt "queue", ∅) := by
  have src : cpre.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue":RegionName), (0:Nat))) := by rfl'
  have ireg : cpre.regs .int [] "queue_offset" = some (Tile.scalar (0 : Int)) := by rfl'
  have off : cpre.regs .nat [128] "offs" = some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
  simp [-Tile.scalar_eta,stmtFoot,localQueue,ptr,baseWord,opReads,accessCells,MaskOpt.Active,evalOp,src,ireg,off,
    Tile.ptrAdd,Tile.bop,Tile.scalar,NumericDType.mul,Broadcast.leftIndex,Broadcast.rightIndex,lanesAt]

private theorem outFoot : stmtFoot storeOut cloaded = (∅, lanesAt "output") := by
  have idx : cloaded.regs .int [] "i" = some (Tile.scalar (0 : Int)) := by rfl'
  have offsets : cloaded.regs .nat [128] "offs" = some ⟨fun (i : TileIndex [128]) => i.1.val⟩ := by rfl'
  simp [-Tile.scalar_eta,storeOut,stmtFoot,memReads,maskReads,output,baseWord,opReads,accessCells,MaskOpt.Active,
    evalOp,idx,offsets,Tile.bop,Tile.scalar,NumericDType.mul,NumericDType.add,
    Broadcast.leftIndex,Broadcast.rightIndex,Region.cast,lanesAt]

private theorem copyFoot : stmtsFoot ccut1.evaluated.code (c12.mem.view consumer0) =
    (lanesAt "queue", lanesAt "output") := by
  have hr : stepStmts cpHdr ccut0.evaluated.state = some cpre := by rw [←stepPrefixCode_eq]; rfl'
  have ls : stepStmt (.assign .real [128] "data" localQueue) cpre = some cloaded := by
    have h : stepStmts [.assign .real [128] "data" localQueue] cpre = some cloaded := by
      rw [←stepPrefixCode_eq]; rfl'
    cases e : stepStmt (.assign .real [128] "data" localQueue) cpre with
    | none => simp [stepStmts, e] at h
    | some v => simp [stepStmts, e] at h; rw [h]
  rw [c12view, cpSplit, skipHeader cpHdr _ _ cpre cpHdrPure hr]
  change stmtsFoot (.assign .real [128] "data" localQueue :: storeOut :: []) cpre = _
  rw [stmtsFoot, queueFoot, ls]
  change Foot.seq (lanesAt "queue", ∅) (stmtsFoot [storeOut] cloaded) = _
  rw [stmtsFoot, outFoot]
  cases stepStmt storeOut cloaded <;> simp [stmtsFoot, Foot.seq]

/-- The copy segment of PE1 CTA16 loads its local queue tile and stores its local output tile. -/
theorem copy_cells (p : Addr) :
    (p ∈ (Segment.ofStmts consumer0 ccut1.evaluated.code).reads c12.mem ↔
      ∃ k : Fin 128, p = ⟨.global 1, "queue", k.val⟩) ∧
    (p ∈ (Segment.ofStmts consumer0 ccut1.evaluated.code).writes c12.mem ↔
      ∃ k : Fin 128, p = ⟨.global 1, "output", k.val⟩) := by
  have q (k : Nat) : ViewName.address consumer0 "queue" k = ⟨.global 1, "queue", k⟩ := by rfl'
  have o (k : Nat) : ViewName.address consumer0 "output" k = ⟨.global 1, "output", k⟩ := by rfl'
  constructor
  · change (∃ x ∈ (stmtsFoot _ (c12.mem.view consumer0)).1, _ = p) ↔ _
    rw [copyFoot]
    constructor
    · rintro ⟨x, ⟨k, rfl⟩, rfl⟩; exact ⟨k, q k⟩
    · rintro ⟨k, rfl⟩; exact ⟨_, ⟨k, rfl⟩, q k⟩
  · change (∃ x ∈ (stmtsFoot _ (c12.mem.view consumer0)).2, _ = p) ↔ _
    rw [copyFoot]
    constructor
    · rintro ⟨x, ⟨k, rfl⟩, rfl⟩; exact ⟨k, o k⟩
    · rintro ⟨k, rfl⟩; exact ⟨_, ⟨k, rfl⟩, o k⟩

noncomputable def c13 := afterSeg c12 consumer0 ccut1

theorem st13 : step launch c12 (.agent consumer0) c13 := by
  apply segStep cProg rfl rfl (by rfl') cv1.1 cv1.2 (by simp [c12, afterFire]) cp1
  intro p h
  refine ⟨?_, noFlight ni12 p⟩
  rcases h with h | h
  · obtain ⟨k, rfl⟩ := (copy_cells p).1.mp h; exact ⟨trivial, Or.inl rfl⟩
  · obtain ⟨k, rfl⟩ := (copy_cells p).2.mp h; exact ⟨trivial, Or.inl rfl⟩

/-- One more consumer choice: the copy segment. -/
theorem runA : Run launch (launch.initial hostState)
    (List.replicate 10 (.agent producer0) ++ [.agent consumer0, .agent consumer0, .agent consumer0]) c13 :=
  .cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5 (.cons st6 (.cons st7 (.cons st8
    (.cons st9 (.cons st10 (.cons st11 (.cons st12 (.cons st13 (.nil _)))))))))))))

end VeriTile.Bench.T01.Original
