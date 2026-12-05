import bench.dist.tutorials.T07.Kernels
import VeriTile.Dist.Frontend.TritonExt.PointerCasts
import VeriTile.Meta.StatementAudit
import VeriTile.Staging.Dist.TritonDistProgram
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T07 VeriTile.Dist.Frontend.TritonExt.PointerCasts
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram
namespace VeriTile.Tests.Dist.T07ConsumerWait
noncomputable section

-- Rank zero checks the ready slot for source rank one in a two-rank launch.
private def actor : Agent := .cta ⟨0, [0]⟩
private def ready : Addr := ⟨.global 0, "ready", 1⟩
private def args (repair : Bool) : LaunchArgs :=
  { agent := actor, numRanks := 2, symmetric := fun _ => Bool.true, waitReading := .eq
    order := fun _ _ => Equiv.refl _, wholeCta := Bool.true
    signalRegion := fun p => if p = ready then some (if repair then .nvshmem Bool.true else .int64) else none
    byteRange := fun _ p off n =>
      if off.isNone && n == 8 && p.region == "ready" then some [p] else none }
private def backing (value : Int) : DistState :=
  let regs := (default : BlockState)
    |>.setReg "rank_beg" .int [] (Tile.scalar (1 : Int))
    |>.setReg "rank_end" .int [] (Tile.scalar (1 : Int))
    |>.setReg "source_pe" .int [] (Tile.scalar (1 : Int))
  { DistState.single (regs.writeCell "ready" 1 (.of .int value)) with numRanks := 2 }
private def signal : SignalWait := ⟨ready, Bool.true, .eq, 1⟩
private def install (repair : Bool) (raw : DistState) : Except String DistState :=
  if repair then signal.install raw else VeriTile.Dist.Frontend.SignalRegion.Reading.int64.install "ready" raw ready
private def before (n : Nat) := (backing n).putCell ready (.of .nat n)

/-- The CUDA signed and SHMEM uint64 counting views import the same physical
int64 zero or one at launch. SHMEM reinterprets the signed high bit as uint64. -/
theorem installed (repair bit : Bool) : install repair (backing bit.toNat) = .ok (before bit.toNat) := by
  cases repair <;> cases bit <;> rfl'

private def observe (w : SignalWait) (value : Int) : Except String (Option (BitVec 64)) := do
  let projected ← w.install (backing value)
  w.observe projected.cell

example : observe signal 0 = .ok none ∧
    observe signal 1 = .ok (some 1) ∧
    observe ⟨ready, Bool.true, .ge, 1⟩ (-1) =
      .ok (some (BitVec.ofNat 64 (2^64-1))) := by decide +kernel

private def mode (repair : Bool) : Mode :=
  if repair then .shmem .acquire else .atomic .gpu .acquire
private def event (repair : Bool) : Event := .wait (.word ready) .eq 1 (mode repair)
private def body (repair : Bool) :=
  if repair then repairedReady "ready" 1 else originalReady "ready" 1
private def launch (repair : Bool) (w : CellWrites) : Launch VeriTile.Dist.Frontend.TritonDist.Cursor where
  program := fun _ => agentProgram (args repair)
  start a := if a = actor then some (body repair).start else none
  symm := fun _ => Bool.true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

/-- Operand evaluation for the address/count/value (CUDA) or address/value (SHMEM). -/
private def argsCode (repair : Bool) : List Stmt := if repair then [
  .assign .bool [] "tile_ready" (.constBool Bool.true),
  .assign .ptr [] "__triton_dist_site0_arg0" (.ptrAdd .nil (.ptrBase (d := .real) ⟨"ready"⟩) (.castIntToNat (.ref .int [] "source_pe"))),
  .assign .nat [] "__triton_dist_site0_arg1" (.constNat 1)] else [
  .assign .ptr [] "__triton_dist_site0_arg0" (.ptrAdd .nil (.ptrBase (d := .real) ⟨"ready"⟩) (.castIntToNat (.ref .int [] "rank_beg"))),
  .assign .int [] "__triton_dist_site0_arg1" (.add .int .nil
    (.sub .int .nil (.ref .int [] "rank_end") (.ref .int [] "rank_beg")) (.constInt 1)),
  .assign .nat [] "__triton_dist_site0_arg2" (.constNat 1)]
set_option maxRecDepth 32000 in
/-- Project the actual single event and its memory mode from each quoted wait. -/
theorem projectedWait (repair : Bool) : (match (agentProgram (args repair)).next (body repair).start (before 1) with
  | .emitGroup h t _ => some (h.event,t.length)
  | .finish => none) = some (event repair,0) := by cases repair <;> rfl'

set_option maxRecDepth 32000 in
/-- Starting at each source wait, the scheduler evaluates its operands, then fires it
against the physical ready word at slot one. The SHMEM resolver maps the original
eight-byte signal to that word. Both begin from the installed int64 allocation. -/
theorem runs (repair : Bool) (w : CellWrites) : ∃ pre s,
    install repair (backing 1) = .ok pre ∧
    Run (launch repair w) ((launch repair w).initial pre) [.agent actor,.agent actor] s ∧
    s.trace = [(actor,event repair)] := by
  let l := launch repair w
  let state := l.initial (before 1)
  let seg := (agentProgram (args repair)).segment (body repair).start
  let pre := before 1
  let bs := pre.view actor
  let post := (stepStmts (argsCode repair) bs).getD bs
  let mem := pre.setView actor post
  have code : (((body repair).start.prepare (args repair) bs).map (·.evaluated.code)) = some (argsCode repair) := by cases repair <;> rfl'
  have sr : stepStmts (argsCode repair) bs = some post := by
    obtain ⟨cut, prepared, eq⟩ := Option.map_eq_some_iff.mp code
    have run := Cursor.prepare_code_runs prepared (show (body repair).start.enter bs = some bs by rfl)
    rw [eq] at run
    simp [post,run]
  have summary : (seg.run pre = some mem) ∧ seg.reads pre = ∅ ∧ seg.writes pre = ∅ := by
    cases prep : (body repair).start.prepare (args repair) bs with
    | none => simp [prep] at code
    | some cut =>
      have equal : cut.evaluated.code = argsCode repair := by simpa only [prep,Option.map_some,Option.some.injEq] using code
      have readyCut : prepareIn (args repair) (body repair).start pre = some cut := by
        simpa [prepareIn,pre,args,actor] using prep
      have entered : enterDist (args repair) (body repair).start pre = some pre := rfl
      constructor
      · change (((body repair).start.prepare (args repair) bs).bind fun cut => (stepStmts cut.evaluated.code bs).map (pre.setView actor)) = _
        simp [prep,equal,sr,mem]
      have clean : stmtsFoot (argsCode repair) bs = (∅,∅) := by
        cases repair <;> simp [argsCode,stmtsFoot,stmtFoot,opReads,Foot.seq,stepStmt]
        all_goals try (split <;> simp_all)
        all_goals try (split <;> simp_all)
      constructor
      · simp only [seg,agentProgram,readyCut,entered,equal]
        change {p | ∃ q ∈ (stmtsFoot (argsCode repair) bs).1, ViewName.address actor q.1 q.2 = p} = ∅
        simp [clean]
      · simp only [seg,agentProgram,readyCut,entered,equal]
        change {p | ∃ q ∈ (stmtsFoot (argsCode repair) bs).2, ViewName.address actor q.1 q.2 = p} = ∅
        simp [clean]
  let log : List Occurrence := [Occurrence.segment actor (seg.reads state.mem) (seg.writes state.mem)]
  let after : Config VeriTile.Dist.Frontend.TritonDist.Cursor :=
    { state with
      mem := mem
      history := log
      pc := Function.update state.pc actor (((agentProgram (args repair)).next (body repair).start state.mem).cursor) }
  have first : step l state (.agent actor) after := by
    apply step.segment (pc := (body repair).start) (seg := seg)
    · simp [state,l,launch,Launch.initial]
    · rfl
    · rfl
    · intro p hp
      change p ∈ seg.reads pre ∪ seg.writes pre at hp
      simp [summary.2.1,summary.2.2] at hp
    · exact summary.1
  let x : Emission := ⟨actor,event repair,.noValue⟩
  obtain ⟨cont,nx⟩ : ∃ cont, (agentProgram (args repair)).next (body repair).start state.mem = .emitGroup x [] cont :=
    by cases repair <;> exact ⟨_,by rfl'⟩
  let finished : Machine := ⟨mem,log ++ [Occurrence.issued actor x],[]⟩
  have observe : FireGroup l actor after.toMachine [x] finished [some (.of .nat 1)] := by
    apply FireGroup.cons (pending := []) (mem := mem)
    · intro kind p accessMode h
      change (kind,p,accessMode) ∈ [(AccessKind.load, ready, mode repair)] at h
      simp at h
      rcases h with ⟨rfl,rfl,rfl⟩
      change AccessibleAt (fun _ => Bool.true) actor ready
      decide
    · intro k p m h
      simp [InFlight,Machine.trace,after,log,Occurrence.event?,Transfer.pending]
    · simp [PendingFence,after,state,Launch.initial]
    · apply Fire.wait _ _ _ _ _ 1
      · change ((pre.setView actor post).cell ready).readAs .nat = some 1
        cases repair <;> simp [post,argsCode,stepStmts,stepStmt] <;> rfl'
      · rfl
    · exact .nil _
  have now : after.pc actor = some (.waiting x [] cont) := by
    simp [after,nx,Next.cursor]
  have owner : ∀ e ∈ [x], e.actor.within actor := by
    intro e h
    simp at h
    subst e
    change actor.within actor
    decide
  exact ⟨before 1, _, installed repair Bool.true, .cons first (.cons (.fire now owner observe) (.nil _)), by rfl'⟩

/-- With the same source word at zero, neither equality wait can fire. -/
theorem zeroBlocks (repair : Bool) (w : CellWrites) : ∃ pre, install repair (backing 0) = .ok pre ∧
    ¬ ∃ m pending v, Fire (launch repair w) ((launch repair w).initial pre).toMachine
      ⟨actor,event repair,.noValue⟩ m pending v := by
  refine ⟨before 0, installed repair Bool.false, ?_⟩
  rintro ⟨_,_,_,fired⟩
  cases fired with
  | wait _ _ _ _ _ old read enabled =>
    have value : some 0 = some old := read
    cases Option.some.inj value
    exact (by decide : (0 : Nat) ≠ 1) enabled

#axiomsClean installed
#axiomsClean projectedWait
#axiomsClean runs
#axiomsClean zeroBlocks

end
end VeriTile.Tests.Dist.T07ConsumerWait
