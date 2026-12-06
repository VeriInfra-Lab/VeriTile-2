import VeriTile.Dist.SegmentBridge
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.Frontend.TritonDist.LanguageExtra
import bench.examples.VectorAdd.Kernels

/-! S3.4 (#46) clients of the signed bridge `exec_noSync_eq_exec`. The positive
client is the upstream VectorAdd kernel; the negative one shows that the
no-synchronization hypothesis is needed, on a body holding one `wait` lowered by
the language-extra front end. -/
namespace VeriTile.Tests.SegmentBridge
open VeriTile.Triton VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.Examples.VectorAdd.Kernels (originalKernel)

/-- The upstream VectorAdd kernel (Triton tutorial 01), lowered. -/
private def vectorAdd : Kernel := ((originalKernel 4).toAlgorithm?.toOption).getD default

theorem vectorAdd_lowers : (originalKernel 4).toAlgorithm? = .ok vectorAdd := rfl

/-- Its six statements: program id, offsets, two loads, the sum, the store. -/
theorem vectorAdd_length : vectorAdd.body.length = 6 := rfl

/-- VectorAdd, run as the one segment of a CTA, is upstream `exec`. -/
theorem vectorAdd_bridge (c : Cta) (σ σ' : DistState) (n : Next (List (Stmt ⊕ Emission))) :
    (AgentProgram.ofBody (.cta c)).Step (vectorAdd.body.map Sum.inl) σ σ' n ↔
      (exec vectorAdd (σ.block c.rank c.pid)).map (σ.setBlock c.rank c.pid) = some σ' ∧
        n = .finish :=
  exec_noSync_eq_exec c vectorAdd _ (by simp) (by simp) σ σ' n

/-- The conclusion of the bridge for the empty kernel and the body `[e]`.
That body satisfies `hbody` (it has no statement) but not `hsync`. -/
private def BridgeAt (c : Cta) (e : Emission) : Prop :=
  ∀ σ σ' (n : Next (List (Stmt ⊕ Emission))),
    (AgentProgram.ofBody (.cta c)).Step [.inr e] σ σ' n ↔
      (exec ⟨[], [], []⟩ (σ.block c.rank c.pid)).map (σ.setBlock c.rank c.pid) = some σ' ∧
        n = .finish

private theorem hbody_holds (e : Emission) :
    ([.inr e] : List (Stmt ⊕ Emission)).filterMap Sum.getLeft? = (⟨[], [], []⟩ : Kernel).body := rfl

/-- It fails for every event: the agent runs the empty segment and then emits
`e` instead of finishing. -/
private theorem refuted (c : Cta) (e : Emission) : ¬ BridgeAt c e := by
  intro bridge
  let σ := DistState.single default
  have step : (AgentProgram.ofBody (.cta c)).Step [.inr e] σ
      (σ.setBlock c.rank c.pid (σ.block c.rank c.pid)) (.emitGroup e [] fun _ => []) :=
    ⟨by simp [AgentProgram.ofBody, Segment.ofStmts_run], rfl⟩
  cases ((bridge σ _ _).mp step).2

/-- A polling loop; the front end lowers it to one `wait`. -/
private def spinSource : LanguageExtra.Source := triton { while ld(p) < 1 { } }

private def cta : Cta := ⟨0, [0]⟩

private def flag : Addr := ⟨.global 0, ⟨"flag"⟩, 0⟩

private def spinContext : LanguageExtra.Context Nat where
  signalRegion := fun p => if p = flag then some .int32 else none
  agent := .cta cta
  symmetric := fun _ => Bool.true
  evalValue := fun _ _ => some 0
  evalMask := fun _ => some [Bool.true]
  evalWordValue := fun _ => some 1
  laneCount := fun _ => some 1
  evalAddr := fun _ _ => some flag
  threadCoord := fun _ => none

/-- The emissions of the source, one per site that lowers to a single event. -/
private def waits : Option (List Emission) :=
  spinSource.sites.mapM fun site => do
    let .step [event] ← site.call.lower spinContext | none
    return ⟨.cta cta, event, .noValue⟩

theorem oneWait :
    waits.map (·.map (·.event)) = some [.wait (.word flag) .ge 1 (.atomic .gpu .relaxed)] := rfl

/-- The negative example of the acceptance: the front end's one `wait` refutes
the bridge without the no-synchronization hypothesis. -/
theorem needs_noSync :
    ∃ e, waits = some [e] ∧ ¬ BridgeAt cta e :=
  ⟨_, rfl, refuted cta _⟩

/-! ### Q3 (a) condition 1, the atomic-free case

The front end's cursor program for VectorAdd, which has no atomic, takes one
step from the start of `Body.ofKernel` and that step is upstream `exec`. A
kernel with one base atomic is cut, so the atomic-free lemma cannot apply. -/

private def launch : LaunchArgs :=
  { agent := .cta cta, numRanks := 1, symmetric := fun _ => Bool.true
    waitReading := .eq, order := fun _ _ => Equiv.refl _, wholeCta := Bool.true }

theorem vectorAdd_noAtomic : noAtomicStmts vectorAdd.body = Bool.true := rfl

theorem vectorAdd_cursor (σ σ' : DistState) (hranks : σ.numRanks = 1) (n : Next Cursor) :
    (agentProgram launch).Step (Body.ofKernel vectorAdd).start σ σ' n ↔
      (exec vectorAdd (σ.block cta.rank cta.pid)).map (σ.setBlock cta.rank cta.pid) = some σ' ∧
        n = .finish :=
  agentProgram_ofKernel_noAtomic rfl (by decide) vectorAdd vectorAdd_noAtomic hranks n

/-- The cursor and flat programs agree on VectorAdd: both are `exec`. -/
theorem vectorAdd_cursor_flat (σ σ' : DistState) (hranks : σ.numRanks = 1) :
    (agentProgram launch).Step (Body.ofKernel vectorAdd).start σ σ' .finish ↔
      (AgentProgram.ofBody (.cta cta)).Step (vectorAdd.body.map Sum.inl) σ σ' .finish := by
  simp [vectorAdd_cursor σ σ' hranks, vectorAdd_bridge]

/-- One unmasked scalar base atomic. -/
private def atomicKernel : Kernel :=
  ⟨[], [], [.atomicAdd .nat [] (.region ⟨"c"⟩ (.constNat 0)) (.constNat 1) .none]⟩

/-- The atomic-free hypothesis is needed: this kernel is cut into code and an
atomic node, not kept as one code node. -/
theorem atomic_is_cut :
    noAtomicStmts atomicKernel.body = Bool.false ∧
      (Body.ofKernel atomicKernel).nodes.length = 2 := ⟨rfl, rfl⟩

/-! ### Q3 (a) condition 1, one whole base atomic

A two-lane base atomic under the test launch, whose order is the identity:
its two updates exist, fire in index order, and give upstream `stepStmt`. -/

private def lane (i : Nat) : SiteEvent :=
  .atomic (ViewName.address launch.agent ⟨"c"⟩ i) baseAtomicMode (.add .nat 1)

/-- `c[0:2] += 1`, as one tile atomic. -/
private def twoLaneAtomic : Stmt :=
  .atomicAdd .nat [2] (.region ⟨"c"⟩ (.arange 2)) (.full [2] (.constNat 1)) .none

theorem twoLanes (st : BlockState) :
    atomicLanes launch 0 .nat [2] (.region ⟨"c"⟩ (.arange 2)) (.full [2] (.constNat 1)) .none st =
      some [lane 0, lane 1] := by
  rw [atomicLanes_identity (fun _ => rfl)]
  have h : ∀ i, AccessibleAt launch.symmetric launch.agent (ViewName.address launch.agent ⟨"c"⟩ i) :=
    fun _ => (by decide : AccessibleAt launch.symmetric launch.agent (ViewName.address launch.agent ⟨"c"⟩ 0))
  simp [atomicActive, atomicCell, TileShape.allIndices, List.finRange_succ, Region.cast, h, lane]

/-- From every machine the two updates fire, and the block state they leave
is the one upstream `stepStmt` computes. -/
theorem twoLanes_agree {P : Type} (l : Launch P) (s : Machine) :
    ∃ t, FireEach l launch.agent s [lane 0, lane 1] t ∧
      stepStmt twoLaneAtomic (s.mem.block cta.rank cta.pid) = some (t.mem.block cta.rank cta.pid) := by
  obtain ⟨t, ht⟩ := FireEach.exists_of_atomic l launch.agent (lanes := [lane 0, lane 1])
    (by simp [lane]) s
  exact ⟨t, ht, atomicLanes_fire_agrees rfl (fun _ => rfl) (twoLanes _) ht⟩

/-- `c[0:2] += 1` with both lanes on the cell `c[0]`: the two updates fire in
order and give upstream `stepStmt`. -/
theorem sameCell_agree {P : Type} (l : Launch P) (s : Machine) :
    ∃ t, FireEach l launch.agent s [lane 0, lane 0] t ∧
      stepStmt (.atomicAdd .nat [2] (.region ⟨"c"⟩ (.full [2] (.constNat 0))) (.full [2] (.constNat 1)) .none)
        (s.mem.block cta.rank cta.pid) = some (t.mem.block cta.rank cta.pid) := by
  obtain ⟨t, ht⟩ := FireEach.exists_of_atomic l launch.agent (lanes := [lane 0, lane 0])
    (by simp [lane]) s
  refine ⟨t, ht, atomicLanes_fire_agrees (site := 0) rfl (fun _ => rfl) ?_ ht⟩
  rw [atomicLanes_identity (fun _ => rfl)]
  have h : AccessibleAt launch.symmetric launch.agent (ViewName.address launch.agent ⟨"c"⟩ 0) := by decide
  simp [atomicActive, atomicCell, TileShape.allIndices, List.finRange_succ, Region.cast, h, lane]

/-! ### Q3 (a) condition 1, an atomic inside a loop (#46, F2)

The cursor program of a kernel whose atomic sits in a loop: its sequential run
from the start is upstream `stepStmts` of the cut body read back. -/

/-- `for i in range(2): c[0] += 1`. -/
private def loopAtomicKernel : Kernel :=
  ⟨[], [], [.forLoop "i" 2 [.atomicAdd .nat [] (.region ⟨"c"⟩ (.constNat 0)) (.constNat 1) .none]]⟩

/-- The read-back of the cut body: the lifted stop register, a `forRangeDyn`
loop on it, and in its body the operand registers and the atomic on them. -/
private def loopAtomicReadBack : List Stmt :=
  [.assign .nat [] "__triton_dist_lift_stop" (.constNat 2),
    .forRangeDyn "i" (.constNat 0) (.ref .nat [] "__triton_dist_lift_stop") (.constNat 1)
      [.assign .nat [] "__triton_dist_lift_value" (.constNat 1),
        .assign .nat [] "__triton_dist_lift_offset" (.constNat 0),
        .atomicAdd .nat [] (.region ⟨"c"⟩ (.ref .nat [] "__triton_dist_lift_offset"))
          (.ref .nat [] "__triton_dist_lift_value") .none]]

theorem loopAtomic_readBack :
    Nodes.readBack (Body.ofKernel loopAtomicKernel).nodes = some loopAtomicReadBack := by rfl'

/-- Every sequential run of the cursor program from the start of the kernel, as
the test CTA, leaves the block state that upstream `stepStmts` of the read-back
leaves. -/
theorem loopAtomic_run {P : Type} (l : Launch P) {s t : Machine}
    (run : SeqRun l launch (Body.ofKernel loopAtomicKernel).start s t) :
    stepStmts loopAtomicReadBack (s.mem.block cta.rank cta.pid) = some (t.mem.block cta.rank cta.pid) :=
  seqRun_readBack rfl (fun _ _ => rfl) loopAtomic_readBack rfl rfl run

/-! ### Q3 (a) condition 1, the register frame (#46, F3)

The read-back of the cut loop kernel computes upstream `exec`, apart from the
registers that cutting lifts, all named under `liftPrefix`. -/

/-- No register of the loop kernel starts with the first root, so its lifted
registers are `__triton_dist_lift_*`. -/
theorem loopAtomic_liftPrefix : liftPrefix loopAtomicKernel = "__triton_dist_lift_" := by rfl'

/-- The loop kernel after an assignment to `__triton_dist_lift_stop`: that name
blocks the first root, so its lifted registers move to the next one. -/
private def clashKernel : Kernel :=
  ⟨[], [], .assign .nat [] "__triton_dist_lift_stop" (.constNat 0) :: loopAtomicKernel.body⟩

theorem clash_liftPrefix : liftPrefix clashKernel = "__triton_dist__lift_" := by rfl'

/-- Every run of the read-back is matched by upstream `exec` of the kernel. -/
theorem loopAtomic_exec {b b' : BlockState} (run : stepStmts loopAtomicReadBack b = some b') :
    ∃ e, exec loopAtomicKernel b = some e ∧ AgreeOff "__triton_dist_lift_" e b' := by
  rw [← loopAtomic_liftPrefix]
  exact exec_of_readBack loopAtomic_readBack run

/-- With the cursor simulation (F2): every sequential run of the cursor program
from the start of the kernel, as the test CTA, is matched by upstream `exec` on
the block state of the CTA, apart from the lifted registers. -/
theorem loopAtomic_run_exec {P : Type} (l : Launch P) {s t : Machine}
    (run : SeqRun l launch (Body.ofKernel loopAtomicKernel).start s t) :
    ∃ e, exec loopAtomicKernel (s.mem.block cta.rank cta.pid) = some e ∧
      AgreeOff "__triton_dist_lift_" e (t.mem.block cta.rank cta.pid) :=
  loopAtomic_exec (loopAtomic_run l run)

/-- The agreement leaves a lifted register free... -/
theorem agreeOff_lifted :
    AgreeOff "__triton_dist_lift_" default
      ((default : BlockState).setReg "__triton_dist_lift_stop" .nat [] (Tile.scalar 2)) := by
  refine ⟨rfl, fun d sh n hn => ?_⟩
  have hne : n ≠ "__triton_dist_lift_stop" := by
    rintro rfl
    have hs : "__triton_dist_lift_stop".startsWith "__triton_dist_lift_" = Bool.true := by rfl'
    rw [hs] at hn
    exact Bool.noConfusion hn
  exact BlockState.setReg_ne_name _ _ _ _ _ _ _ _ hne

/-- ...but not the kernel's own loop index. -/
theorem not_agreeOff_index :
    ¬ AgreeOff "__triton_dist_lift_" default
      ((default : BlockState).setReg "i" .nat [] (Tile.scalar 2)) := by
  intro h
  have := h.2 .nat [] "i" (by rfl')
  simp [BlockState.setReg, default] at this

/-! ### Q3 (a) condition 1, the composition and a run (#46, F4)

The general theorem `seqRun_ofKernel_exec`, applied to an actual sequential
run of the loop kernel: three cursor steps, the first two each issuing the
atomic's one update, fired by `Fire.update`, the last one finishing. -/

/-- The loop kernel, by the general F4 theorem. -/
theorem loopAtomic_ofKernel_exec {P : Type} (l : Launch P) {s t : Machine}
    (run : SeqRun l launch (Body.ofKernel loopAtomicKernel).start s t) :
    ∃ e, exec loopAtomicKernel (s.mem.block cta.rank cta.pid) = some e ∧
      AgreeOff (liftPrefix loopAtomicKernel) e (t.mem.block cta.rank cta.pid) :=
  seqRun_ofKernel_exec rfl (fun _ _ => rfl) loopAtomicKernel run

/-- The kernel's loop index is not lifted, so the agreement fixes it, without
computing the prefix. -/
theorem loopAtomic_index_fresh : "i".startsWith (liftPrefix loopAtomicKernel) = Bool.false :=
  liftPrefix_fresh loopAtomicKernel (by decide)

private def lifted (role : String) : RegName := "__triton_dist_lift_" ++ role

/-- The loop body of the cut kernel: the operand code, then the atomic node. -/
private def loopBody : List Node :=
  [.code [.assign .nat [] (lifted "value") (.constNat 1), .assign .nat [] (lifted "offset") (.constNat 0)],
    .atomic 0 (dtype := .nat) .nat [] (.region ⟨"c"⟩ (lifted "offset")) (lifted "value") none]

/-- The cursor after `n` iterations have issued their update. -/
private def resumed (n : Nat) : Cursor :=
  { work := [.code [], .iterations (((List.range 2).drop n).map fun i => .assign .nat [] "i" (.constNat i))
      loopBody, .code []] }

/-- The group of the atomic's one update, `c[0] += 1`. -/
private def bump : SiteGroup := { head := lane 0 }

/-! The three cuts, from every block state: the code before the update reads
only registers it assigns itself. -/

set_option maxRecDepth 8192 in
theorem loopAtomic_cut_first (b : BlockState) :
    ((Body.ofKernel loopAtomicKernel).start.prepare launch b).map CutResult.next =
      some (some (bump, resumed 1)) := by rfl'

set_option maxRecDepth 8192 in
theorem loopAtomic_cut_second (b : BlockState) :
    ((resumed 1).prepare launch b).map CutResult.next = some (some (bump, resumed 2)) := by rfl'

set_option maxRecDepth 8192 in
theorem loopAtomic_cut_last (b : BlockState) :
    ((resumed 2).prepare launch b).map CutResult.next = some none := by rfl'

private theorem prepared {pc : Cursor} {b : BlockState} {next : Option (SiteGroup × Cursor)}
    (h : (pc.prepare launch b).map CutResult.next = some next) :
    ∃ cut, pc.prepare launch b = some cut ∧ cut.next = next := by
  simpa [Option.map_eq_some_iff] using h

private def counter : Addr := ViewName.address launch.agent ⟨"c"⟩ 0

/-- The memory after a cut state `b` is written back and the update fires. -/
private noncomputable def fired (put : DistState → Addr → MemCell → DistState) (σ : DistState)
    (b : BlockState) : DistState :=
  put (σ.setView launch.agent b) counter ((AtomicOp.add .nat 1).apply ((σ.setView launch.agent b).cell counter))

/-- The run witness: from every machine with one rank, under every writer that
keeps the rank count, the loop kernel has a sequential run from its start that
issues the update twice. -/
theorem loopAtomic_seqRun {P : Type} (l : Launch P)
    (hput : ∀ σ p v, (l.cells.put σ p v).numRanks = σ.numRanks) (s : Machine) (hs : s.mem.numRanks = 1) :
    ∃ t, SeqRun l launch (Body.ofKernel loopAtomicKernel).start s t ∧
      t.history = s.history ++ [.issued launch.agent ((lane 0).emission launch.agent),
        .issued launch.agent ((lane 0).emission launch.agent)] := by
  obtain ⟨cut1, h1, n1⟩ := prepared (loopAtomic_cut_first (s.mem.view launch.agent))
  let σ1 := fired l.cells.put s.mem cut1.evaluated.state
  have hσ1 : σ1.numRanks = 1 := (hput _ _ _).trans hs
  obtain ⟨cut2, h2, n2⟩ := prepared (loopAtomic_cut_second (σ1.view launch.agent))
  let σ2 := fired l.cells.put σ1 cut2.evaluated.state
  have hσ2 : σ2.numRanks = 1 := (hput _ _ _).trans hσ1
  obtain ⟨cut3, h3, n3⟩ := prepared (loopAtomic_cut_last (σ2.view launch.agent))
  refine ⟨_, SeqRun.atomic_of_prepare rfl rfl hs h1 n1 rfl rfl rfl
    (SeqRun.atomic_of_prepare (s := ⟨σ1, _, _⟩) rfl rfl hσ1 h2 n2 rfl rfl rfl
      (SeqRun.finish_of_prepare (s := ⟨σ2, _, _⟩) rfl rfl hσ2 h3 n3)), ?_⟩
  simp [bump]

/-- The physical cell store. -/
private def cells : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s _ _ v h => s.cell_putCell_ne h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s _ _ u v h => s.putCell_commute h u v

/-- The launch of the loop kernel's cursor program as the test CTA. -/
private noncomputable def loopLaunch : Launch Cursor where
  program _ := agentProgram launch
  start a := if a = launch.agent then some (Body.ofKernel loopAtomicKernel).start else none
  symm _ := Bool.true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := cells

/-- A block whose cells all hold the natural number 0. -/
private def natCells : BlockState := { (default : BlockState) with mem := fun _ _ => .of .nat 0 }

/-- Upstream `exec` of the loop kernel succeeds on it and leaves `c[0] = 2`. -/
theorem loopAtomic_exec_natCells :
    (exec loopAtomicKernel natCells).map (·.mem ⟨"c"⟩ 0) = some (.of .nat 2) := by
  simp only [exec, loopAtomicKernel]
  rw [stepStmts, stepStmt.eq_def]
  simp only [stepForLoopAux.step_lt (by decide : 0 < 2), stepForLoopAux.step_lt (by decide : 1 < 2),
    stepForLoopAux.step_eq_self]
  simp only [stepStmts, stepStmt.eq_def]
  rfl'

/-- The machine that holds `natCells` on rank 0. -/
private def natMachine : Machine := ⟨DistState.single natCells, [], []⟩

/-- End to end: the loop kernel runs on the concrete machine under the physical
writer, issuing two updates, and by `seqRun_ofKernel_exec` the CTA's cell
`c[0]` after the run is the 2 that upstream `exec` computes. -/
theorem loopAtomic_concrete_run :
    ∃ t, SeqRun loopLaunch launch (Body.ofKernel loopAtomicKernel).start natMachine t ∧
      t.history.length = 2 ∧ (t.mem.block cta.rank cta.pid).mem ⟨"c"⟩ 0 = .of .nat 2 := by
  obtain ⟨t, run, hist⟩ := loopAtomic_seqRun loopLaunch (fun _ _ _ => rfl) natMachine rfl
  refine ⟨t, run, by simp [hist, natMachine], ?_⟩
  obtain ⟨e, he, ⟨hmem, -⟩⟩ := loopAtomic_ofKernel_exec loopLaunch run
  have hblock : natMachine.mem.block cta.rank cta.pid = natCells :=
    DistState.block_single _ _ (funext fun j => by cases j <;> rfl)
  have hc := loopAtomic_exec_natCells
  rw [← hblock, he] at hc
  rw [hmem]
  exact Option.some.inj hc

#print axioms exec_noSync_eq_exec
#print axioms vectorAdd_lowers
#print axioms vectorAdd_length
#print axioms vectorAdd_bridge
#print axioms oneWait
#print axioms needs_noSync
#print axioms vectorAdd_noAtomic
#print axioms vectorAdd_cursor
#print axioms vectorAdd_cursor_flat
#print axioms atomic_is_cut
#print axioms twoLanes
#print axioms twoLanes_agree
#print axioms sameCell_agree
#print axioms loopAtomic_readBack
#print axioms loopAtomic_run
#print axioms loopAtomic_liftPrefix
#print axioms clash_liftPrefix
#print axioms loopAtomic_exec
#print axioms loopAtomic_run_exec
#print axioms agreeOff_lifted
#print axioms not_agreeOff_index
#print axioms loopAtomic_ofKernel_exec
#print axioms loopAtomic_index_fresh
#print axioms loopAtomic_cut_first
#print axioms loopAtomic_cut_second
#print axioms loopAtomic_cut_last
#print axioms loopAtomic_seqRun
#print axioms loopAtomic_exec_natCells
#print axioms loopAtomic_concrete_run
end VeriTile.Tests.SegmentBridge
