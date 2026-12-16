import bench.dist.tutorials.T05.Proofs.SourceSegment
import bench.dist.tutorials.T05.Proofs.PhysicalCompletion
import bench.dist.tutorials.T05.Proofs.PhysicalHB
import tests.lean.dist.Tutorial05NoStreamWait

namespace VeriTile.Bench.T05.BF16
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Tests.T05Pilot.Whole

/-- Real physical cells in the signed scheduler represent the finite values of
BF16 words. Each destination's host placement and source iteration order are
shared with the S7 reduction. -/
def WordOutput {n rows cols : Nat} (word : Fin n → Fin (n*rows) × Fin cols → Word) (s : DistState) : Prop :=
  ∀ (r : Fin n) (u : Coordinate rows cols),
    (((addWords ((senders r).map (fun src => word src (finProdFinEquiv (r,u.1),u.2)))).toRat?).map
      (fun (v : Rat) => finiteCell (v : ℝ))) = some (s.cell (outputSlot r u.1 u.2))

/-- The hand-transcribed scheduler computes real outputs. On every complete
run, each output equals the decoded source-order BF16 fold when its inputs
decode and every prefix sum is representable. At least one run completes.
Each rank needs an active lane. `OrdinaryInvocation` selects the scheduler
under four named assumptions. Refining each full descriptor execution to
the scheduler's single tile step remains open. -/
theorem ordered_launch {n lanes rows cols : Nat} {program : Launch Nat} {s : DistState} {w : CellWrites}
    (word : Fin n → Fin (n*rows) × Fin cols → Word) (value : Fin n → Fin (n*rows) × Fin cols → Rat)
    (invocation : OrdinaryInvocation n lanes rows cols w program)
    (initial : Initial (fun src coord => (value src coord : ℝ)) s) (fits : n ≤ lanes)
    (finite : ∀ src coord, (word src coord).toRat? = some (value src coord))
    (exactSums : ∀ (r : Fin n) (u : Coordinate rows cols),
      ExactOrder ((senders r).map (fun src => value src (finProdFinEquiv (r,u.1),u.2)))) :
    ImplementsAll program s (fun final => WordOutput word final.mem) ∧ Completes program s := by
  obtain ⟨all,complete⟩ := t05 invocation initial fits
  refine ⟨⟨all.1,?_⟩,complete⟩
  intro cs f run done r u
  have result := all.2 cs f run done r u
  have same := reduceScatter_exact word value r u.1 u.2 (fun src => finite src _) (exactSums r u)
  rw [result]
  simpa only [Option.map_map, Function.comp_def, Option.map_some] using congrArg (Option.map finiteCell) same

open VeriTile.Tests.FetchAddObservation (putCellWrites)
/-- The two-rank, 128-lane completed schedule runs from stale scatter words. Both
senders contribute nonzero BF16 values to each coordinate and all intermediate
sums are exactly representable. The two physical scheduler outputs are 3/4 and
5/8. The compiled source readbacks use the same inputs in `SourceWords`. -/
theorem twoRank128Witness :
    (∀ (r : Fin 2) (u : Coordinate 1 1),
      sourceValue 0 (finProdFinEquiv (r,u.1),u.2) ≠ 0 ∧ sourceValue 1 (finProdFinEquiv (r,u.1),u.2) ≠ 0) ∧
    (∀ (r : Fin 2) (u : Coordinate 1 1),
      ExactOrder ((senders r).map (fun src => sourceValue src (finProdFinEquiv (r,u.1),u.2)))) ∧
    ∃ cs f, Run (launch Bool.true 2 128 1 1 putCellWrites)
      ((launch Bool.true 2 128 1 1 putCellWrites).initial TwoRank128.initial) cs f ∧ Complete f ∧
      ¬ DataRace (launch Bool.true 2 128 1 1 putCellWrites) f.history ∧ WordOutput sourceWord f.mem ∧
      f.mem.cell (outputSlot (0 : Fin 2) (0 : Fin 1) (0 : Fin 1)) = finiteCell (3/4) ∧
      f.mem.cell (outputSlot (1 : Fin 2) (0 : Fin 1) (0 : Fin 1)) = finiteCell (5/8) := by
  obtain ⟨cs,f,run,done,safe,first,second⟩ := TwoRank128.witnessed
  refine ⟨fun r u => twoNonzero r u.1 u.2, sourceExact, cs, f, run, done, safe, ?_, first, second⟩
  have sources : (fun src coord => (sourceValue src coord : ℝ)) = TwoRank128.sources := by
    funext src coord
    by_cases rs : src.val = 0 <;> by_cases ix : coord.1.val = 0 <;>
      norm_num [sourceValue, TwoRank128.sources,rs,ix]
  obtain ⟨all,_⟩ := model_t05 TwoRank128.initial_data (by decide : 2 ≤ 128) putCellWrites
  intro r u
  have numeric := reduceScatter_exact sourceWord sourceValue r u.1 u.2 (fun src => sourceFinite src _) (sourceExact r u)
  rw [sources] at numeric
  rw [all.2 cs f run done r u]
  simpa only [Option.map_map, Function.comp_def, Option.map_some] using congrArg (Option.map finiteCell) numeric

#axiomsClean twoRank128Witness

open VeriTile.Tests.E2ReadsFromDetermined

/-- Removing only K10's stream wait lets the rank-zero CTA finish its physical
output store from stale zero slots before any peer copy. That output is zero;
the same launch with its stream handoff intact returns three quarters at this cell. -/
theorem accumulatorReadEarly :
    let altered := NoStreamWait.withoutTileWait 2 128 1 1 putCellWrites
    let init := altered.initial TwoRank128.initial
    let p := outputSlot (0 : Fin 2) (0 : Fin 1) (0 : Fin 1)
    ∃ mid, Run altered init [.agent (Stream.tile 0 0)] mid ∧
      mid.mem.cell p = finiteCell 0 ∧ mid.mem.cell p ≠ finiteCell (3/4) := by
  let l := NoStreamWait.withoutTileWait 2 128 1 1 putCellWrites
  let s := l.initial TwoRank128.initial
  let a := Stream.tile 0 0
  let tile := encodedTileSeg 1 1 (0 : Fin 2) 0
  have stale (u : Coordinate 1 1) (src : Fin 2) (_ : tileIndex u = 0) :
      (s.mem.cell (scatterSlot (0 : Fin 2) src u.1 u.2)).readAs .real = some ((0:ℝ) : WithBot ℝ) := rfl
  obtain ⟨out,exec,stored,_⟩ := encodedTile_run (fun (_ : Fin 2) (_ : Fin (2*1) × Fin 1) => (0:ℝ))
    (0 : Fin 2) 0 s.mem stale
  let mid : Config Nat :=
    { s with
      mem := out
      history := [.segment a (tile.reads s.mem) (tile.writes s.mem)]
      pc := Function.update s.pc a (((l.program a).next 1 s.mem).cursor) }
  have st : step l s (.agent a) mid := by
    apply step.segment (l := l) (a := a) (pc := 1) (seg := tile) rfl rfl rfl _ exec
    intro p mem
    refine ⟨?_,quiet_free (h := s.history) (by simp [s,Launch.initial,Quiet]) p⟩
    rcases mem with ⟨u,src,_,rfl⟩|⟨u,_,rfl⟩ <;> exact ⟨trivial,.inl rfl⟩
  have zero := stored ((0,0) : Coordinate 1 1) rfl
  change out.cell _ = finiteCell ((0 : ℝ) + 0) at zero
  rw [zero_add] at zero
  refine ⟨mid,.cons st (.nil _),zero,?_⟩
  change out.cell _ ≠ finiteCell (3/4)
  rw [zero]
  intro eq
  have h := congrArg (fun c => c.readAs .real) eq
  change some ((0 : ℝ) : WithBot ℝ) = some (((3/4 : ℝ)) : WithBot ℝ) at h
  norm_num at h

#axiomsClean ordered_launch
#axiomsClean accumulatorReadEarly
open VeriTile.Tests.E2ReadsFromDetermined (filterA fullLog AgentLog)
/-- The same completed run witnesses the copy publication, every K11 lane's
groups, and the K10 tile's stream wait on each rank. -/
theorem witnessedAllRoles : ∃ cs f,
    Run (launch Bool.true 2 128 1 1 putCellWrites)
      ((launch Bool.true 2 128 1 1 putCellWrites).initial TwoRank128.initial) cs f ∧
    Complete f ∧ WordOutput sourceWord f.mem ∧
    ∀ role : Role 2 128 1 1,
      filterA role.owner (f.history.map erase) = fullLog role.owner (role.groups Bool.true) := by
  obtain ⟨_,_,cs,f,run,done,_,out,_,_⟩ := twoRank128Witness
  exact ⟨cs,f,run,done,out,completedRoleLog run done⟩

/-- All 256 K11 lanes in the concrete nonzero witness fire their full groups
in the same completed run that yields the word-level result. `K11.laneEvents`
independently identifies each lane's internal source cursor groups. -/
theorem witnessedWaits : ∃ cs f,
    Run (launch Bool.true 2 128 1 1 putCellWrites)
      ((launch Bool.true 2 128 1 1 putCellWrites).initial TwoRank128.initial) cs f ∧
    Complete f ∧ WordOutput sourceWord f.mem ∧
    ∀ r : Fin 2, ∀ t : Fin 128, let lane : Role 2 128 1 1 := .lane r t
      filterA lane.owner (f.history.map erase) = fullLog lane.owner (lane.groups Bool.true) := by
  obtain ⟨cs,f,run,done,out,allRoles⟩ := witnessedAllRoles
  exact ⟨cs,f,run,done,out,fun r t => allRoles (.lane r t)⟩

#axiomsClean completedRoleLog
#axiomsClean witnessedAllRoles
#axiomsClean witnessedWaits

open VeriTile.Interp

/-- At every reachable prefix that can start this K10 tile, the same-stream
barrier has already carried every sender's copy, even from stale scatter
memory. Each physical pilot cell contains the decoded original BF16 input. -/
theorem ready_scatter_decode {n lanes rows cols : Nat} {w : CellWrites} {program : Launch Nat}
    {initial : DistState} {sched : Schedule} {f : Config Nat}
    (word : Fin n → Fin (n*rows) × Fin cols → Word)
    (value : Fin n → Fin (n*rows) × Fin cols → Rat)
    (invocation : OrdinaryInvocation n lanes rows cols w program)
    (init : Initial (fun src coord => (value src coord : ℝ)) initial)
    (fits : n ≤ lanes) (finite : ∀ src coord, (word src coord).toRat? = some (value src coord))
    (run : Run program (program.initial initial) sched f)
    (r : Fin n) (b : Fin (tiles rows cols)) (ready : f.pc (Stream.tile r b) = some (.ready 1))
    (src : Fin n) (u : Coordinate rows cols) :
    CopyDone f src ∧
      ((word src (finProdFinEquiv (r,u.1),u.2)).toRat?).map
        (fun q : Rat => ((q : ℝ) : WithBot ℝ)) =
      (f.mem.cell (scatterSlot r src u.1 u.2)).readAs .real := by
  cases invocation
  have copied := copyBeforeTile init fits run r b ready src
  have data := values_of_classified_run init.inputs
    (fun prior st => classifyValueStep (reachableShape prior) st (copyBeforeTile init fits prior)) run
  exact ⟨copied, by rw [data.scatter src copied r u,finite]; rfl⟩

/-- On any complete scheduler run, start the real default kernel for the CTA
owning this coordinate with a sender-major BF16 snapshot constructed from
the input and ambient memory. The source returns a physical BF16 output that decodes to the S7 value and agrees with the scheduler.
The pilot's event history and the separate source CTA agree on the output value.
Extra source reads on partial rows are outside that event history. -/
theorem valid_output_on_completion {n lanes rows cols} {program : Launch Nat}
    {initialState : DistState} {w : CellWrites}
    (word : Fin n → Fin (n*rows) × Fin cols → Word) (value : Fin n → Fin (n*rows) × Fin cols → Rat)
    (invocation : OrdinaryInvocation n lanes rows cols w program)
    (initial : Initial (fun q xy => (value q xy : ℝ)) initialState) (fits : n ≤ lanes)
    (finite : ∀ q xy, (word q xy).toRat? = some (value q xy))
    (exactSums : ∀ (r : Fin n) (u : Coordinate rows cols),
      ExactOrder ((senders r).map (fun q => value q (finProdFinEquiv (r,u.1),u.2))))
    (r : Fin n) (u : Coordinate rows cols)
    (ambient : RegionName → Nat → FP.Structural.Cell (Option Word)) :
    let src := placedWordState word r (tileIndex u) (tiles rows cols) ambient
    Completes program initialState ∧
      (∀ cs prev, Run program (program.initial initialState) cs prev →
        prev.pc (Stream.tile r (tileIndex u)) = some (.ready 1) →
        ∀ q : Fin n, CopyDone prev q ∧
          (((src.read "scatter" ((q.val*rows+u.1.val)*cols+u.2.val)).read .bf16).bind FP.Value.toRat?).map
            (fun v : Rat => ((v : ℝ) : WithBot ℝ)) =
          (prev.mem.cell (scatterSlot r q u.1 u.2)).readAs .real) ∧
      ∃ f, interp (FPValue.partialAlgebra .bf16) (quotedK10 n rows cols r.val) src = some f ∧
        FP.Structural.exec (FPValue.partialAlgebra .bf16).lift
          (ringAt "scatter" "output" rows cols r.val n 256 64) src.lift = some f.lift ∧
        (sourceOutputValue f u).map (fun (v : Rat) => (v : ℝ)) =
          some (reduceScatter (fun dst _ => shapeOrder (senders dst)) (fun q xy => (value q xy : ℝ)) r u) ∧
        ∀ cs last, Run program (program.initial initialState) cs last → Complete last →
          (sourceOutputValue f u).map (fun (v : Rat) => finiteCell (v : ℝ)) =
            some (last.mem.cell (outputSlot r u.1 u.2)) := by
  let src := placedWordState word r (tileIndex u) (tiles rows cols) ambient
  have placed : ScatterWords word r src := fun q xy => placedWordState_read word r q xy _ _ ambient
  obtain ⟨f,ran,struct,raw,numeric⟩ := valid_physical_tile_result r u src rfl rfl word value
    placed (fun q => finite q _) (exactSums r u)
  obtain ⟨verified,completes⟩ := ordered_launch word value invocation initial fits finite exactSums
  refine ⟨completes,?_,f,ran,struct,numeric,?_⟩
  · intro cs prev run ready q
    rw [placed q u, Option.bind_some]
    exact ready_scatter_decode word value invocation initial fits finite run r
      ⟨tileIndex u,tileIndex_lt_grid u⟩ ready q u
  · intro cs last run done_
    simpa only [sourceOutputValue,raw,Option.bind_some] using verified.2 cs last run done_ r u

set_option linter.unusedVariables false in
/-- Compatibility with the aligned-shard call shape. -/
theorem source_output_on_completion {n lanes rows cols} {program : Launch Nat}
    {initialState : DistState} {w : CellWrites}
    (word : Fin n → Fin (n*rows) × Fin cols → Word) (value : Fin n → Fin (n*rows) × Fin cols → Rat)
    (invocation : OrdinaryInvocation n lanes rows cols w program)
    (initial : Initial (fun q xy => (value q xy : ℝ)) initialState) (fits : n ≤ lanes)
    (finite : ∀ q xy, (word q xy).toRat? = some (value q xy))
    (exactSums : ∀ (r : Fin n) (u : Coordinate rows cols),
      ExactOrder ((senders r).map (fun q => value q (finProdFinEquiv (r,u.1),u.2))))
    (aligned : 256 ∣ rows) (r : Fin n) (u : Coordinate rows cols)
    (ambient : RegionName → Nat → FP.Structural.Cell (Option Word)) :
    let src := placedWordState word r (tileIndex u) (tiles rows cols) ambient
    Completes program initialState ∧
      (∀ cs prev, Run program (program.initial initialState) cs prev →
        prev.pc (Stream.tile r (tileIndex u)) = some (.ready 1) →
        ∀ q : Fin n, CopyDone prev q ∧
          (((src.read "scatter" ((q.val*rows+u.1.val)*cols+u.2.val)).read .bf16).bind FP.Value.toRat?).map
            (fun v : Rat => ((v : ℝ) : WithBot ℝ)) =
          (prev.mem.cell (scatterSlot r q u.1 u.2)).readAs .real) ∧
      ∃ f, interp (FPValue.partialAlgebra .bf16) (quotedK10 n rows cols r.val) src = some f ∧
        FP.Structural.exec (FPValue.partialAlgebra .bf16).lift
          (ringAt "scatter" "output" rows cols r.val n 256 64) src.lift = some f.lift ∧
        (sourceOutputValue f u).map (fun (v : Rat) => (v : ℝ)) =
          some (reduceScatter (fun dst _ => shapeOrder (senders dst)) (fun q xy => (value q xy : ℝ)) r u) ∧
        ∀ cs last, Run program (program.initial initialState) cs last → Complete last →
          (sourceOutputValue f u).map (fun (v : Rat) => finiteCell (v : ℝ)) =
            some (last.mem.cell (outputSlot r u.1 u.2)) :=
  valid_output_on_completion word value invocation initial fits finite exactSums r u ambient


#axiomsClean ready_scatter_decode
#print_trust_assumptions ready_scatter_decode
#axiomsClean valid_output_on_completion
#print_trust_assumptions valid_output_on_completion
#axiomsClean source_output_on_completion
#print_trust_assumptions source_output_on_completion

/-- Signed S4 safety, completion and S7 output for the tutorial-local launch
from its own initial configuration. Its payload segment records the full K10
descriptor read set and computes the pilot's real-valued reduction. -/
theorem physical_model {n lanes rows cols : Nat} {w : CellWrites} {s : DistState}
    {x : RankTensor n (Fin (n*rows) × Fin cols)} (initial : Initial x s) (fits : n ≤ lanes) :
    let l := Aligned.physicalLaunch n lanes rows cols w
    ImplementsAll l s (fun f => Output x f.mem) ∧ Completes l s := by
  have drf := Aligned.Physical.race_free (w := w) initial fits
  refine ⟨⟨⟨Aligned.Physical.sound ..,drf,fun _ _ run => Aligned.Physical.no_fault initial fits run⟩,?_⟩,?_⟩
  · intro cs phys run done
    obtain ⟨old,pilot,paired⟩ := Aligned.Physical.run_to_pilot run
    rw [← paired.mem]
    exact (model_t05 initial fits w).1.2 cs old pilot (paired.complete_iff.mpr done)
  · obtain ⟨cs,f,run,done⟩ := Aligned.Physical.complete_run (w := w) fits initial
    exact ⟨cs,f,run,done,drf cs f run⟩

#axiomsClean physical_model
#print_trust_assumptions physical_model

/-- Every completed run of the T05-local source-footprint launch returns both
the real S7 result and its finite BF16 interpretation in source order. Safety
covers unfinished prefixes; completion provides a race-free schedule. The
payload action is ideal-real. The pilot’s `OrdinaryInvocation` parameter carries only the four named
assumptions for stream order, stopping waits, peer atomics and the host scatter copy. The conclusion
uses the physical launch. Partial sums must be exactly representable. -/
theorem physical_ordered_launch {n lanes rows cols : Nat} {s : DistState} {w : CellWrites}
    (word : Fin n → Fin (n*rows) × Fin cols → Word) (value : Fin n → Fin (n*rows) × Fin cols → Rat)
    (invocation : OrdinaryInvocation n lanes rows cols w (launch Bool.true n lanes rows cols w))
    (initial : Initial (fun src coord => (value src coord : ℝ)) s) (fits : n ≤ lanes)
    (finite : ∀ src coord, (word src coord).toRat? = some (value src coord))
    (exactSums : ∀ (r : Fin n) (u : Coordinate rows cols),
      ExactOrder ((senders r).map (fun src => value src (finProdFinEquiv (r,u.1),u.2)))) :
    let l := Aligned.physicalLaunch n lanes rows cols w
    ImplementsAll l s (fun f => Output (fun src c => (value src c : ℝ)) f.mem ∧ WordOutput word f.mem) ∧
      Completes l s := by
  obtain ⟨model,completes⟩ := physical_model (w := w) initial fits
  refine ⟨⟨model.1,?_⟩,completes⟩
  intro cs phys run done
  obtain ⟨old,pilot,paired⟩ := Aligned.Physical.run_to_pilot run
  refine ⟨model.2 cs phys run done,?_⟩
  rw [← paired.mem]
  exact (ordered_launch word value invocation initial fits finite exactSums).1.2 cs old pilot
    (paired.complete_iff.mpr done)

#axiomsClean physical_ordered_launch
#print_trust_assumptions physical_ordered_launch

open VeriTile.Bench.T05.Aligned (physicalLaunch)
open VeriTile.Bench.T05.Aligned.Physical (run_to_pilot complete_run)

/-- On each complete candidate schedule, the valid physical output cell agrees
with the result returned by both interpreters for the quoted K10 CTA. The
candidate's prefix at tile entry already contains the decoded host copy for
every sender. The snapshot is built from those original words; the external
ambient function only supplies other locations. The candidate segment action
uses the pilot's ideal arithmetic, and its read log includes the padded loads.
The pilot-typed invocation supplies only the four named host-stream, host-copy
and K11 synchronization assumptions for the word-level result. -/
theorem valid_output_on_physical_completion {n lanes rows cols : Nat} {initialState : DistState} {w : CellWrites}
    (word : Fin n → Fin (n*rows) × Fin cols → Word)
    (value : Fin n → Fin (n*rows) × Fin cols → Rat)
    (invocation : OrdinaryInvocation n lanes rows cols w (launch Bool.true n lanes rows cols w))
    (initial : Initial (fun q xy => (value q xy : ℝ)) initialState) (fits : n ≤ lanes)
    (finite : ∀ q xy, (word q xy).toRat? = some (value q xy))
    (exactSums : ∀ (r : Fin n) (u : Coordinate rows cols),
      ExactOrder ((senders r).map (fun q => value q (finProdFinEquiv (r,u.1),u.2))))
    (r : Fin n) (u : Coordinate rows cols)
    (ambient : RegionName → Nat → FP.Structural.Cell (Option Word)) :
    let l := physicalLaunch n lanes rows cols w
    let src := placedWordState word r (tileIndex u) (tiles rows cols) ambient
    (∃ cs f, Run l (l.initial initialState) cs f ∧ Complete f) ∧
      (∀ cs prev, Run l (l.initial initialState) cs prev →
        prev.pc (Stream.tile r (tileIndex u)) = some (.ready 1) →
        ∀ q : Fin n, CopyDone prev q ∧
          (((src.read "scatter" ((q.val*rows+u.1.val)*cols+u.2.val)).read .bf16).bind FP.Value.toRat?).map
            (fun v : Rat => ((v : ℝ) : WithBot ℝ)) =
          (prev.mem.cell (scatterSlot r q u.1 u.2)).readAs .real) ∧
      ∃ f, interp (FPValue.partialAlgebra .bf16) (quotedK10 n rows cols r.val) src = some f ∧
        FP.Structural.exec (FPValue.partialAlgebra .bf16).lift
          (ringAt "scatter" "output" rows cols r.val n 256 64) src.lift = some f.lift ∧
        (sourceOutputValue f u).map (fun (v : Rat) => (v : ℝ)) =
          some (reduceScatter (fun dst _ => shapeOrder (senders dst)) (fun q xy => (value q xy : ℝ)) r u) ∧
        ∀ cs last, Run l (l.initial initialState) cs last → Complete last →
          (sourceOutputValue f u).map (fun (v : Rat) => finiteCell (v : ℝ)) =
            some (last.mem.cell (outputSlot r u.1 u.2)) := by
  obtain ⟨_,atReady,f,ran,structural,numeric,agree⟩ :=
    valid_output_on_completion word value invocation initial fits finite exactSums r u ambient
  refine ⟨complete_run fits initial,?_,f,ran,structural,numeric,?_⟩
  · intro cs prev candidate ready q
    obtain ⟨pilot,run,rel⟩ := run_to_pilot candidate
    obtain ⟨copied,cell⟩ := atReady cs pilot run (by simpa only [rel.pc] using ready) q
    exact ⟨by simpa only [CopyDone,rel.pc] using copied,rel.mem ▸ cell⟩
  · intro cs last candidate done
    obtain ⟨pilot,run,rel⟩ := run_to_pilot candidate
    simpa only [rel.mem] using agree cs pilot run (rel.complete_iff.mpr done)

#axiomsClean valid_output_on_physical_completion
#print_trust_assumptions valid_output_on_physical_completion


/-- All complete schedules of the quoted default-grid K10 launch produce the
real S7 reduction in launch memory. The S4 judgment also proves safety of every
reachable prefix and the existence of a race-free completing schedule. -/
theorem source_model {n lanes rows cols : Nat} {w : CellWrites} {s : DistState}
    {x : RankTensor n (Fin (n*rows) × Fin cols)} (initial : Initial x s) (fits : n ≤ lanes) :
    let l := SourceSegment.sourceLaunch n lanes rows cols w
    ImplementsAll l s (fun f => Output x f.mem) ∧ Completes l s := by
  rw [SourceSegment.sourceLaunch_eq]
  exact physical_model initial fits

#axiomsClean source_model
#print_trust_assumptions source_model

/-- At each valid destination the quoted real-algebra K10 segment yields the
decoded BF16 fold in source order, provided every input is finite and every
prefix sum is exactly representable. The four named invocation assumptions
cover the host stream order, the host scatter copy and K11 synchronization. -/
theorem source_ordered_launch {n lanes rows cols : Nat} {s : DistState} {w : CellWrites}
    (word : Fin n → Fin (n*rows) × Fin cols → Word) (value : Fin n → Fin (n*rows) × Fin cols → Rat)
    (spin : Assumption.spin_wait_one_blocking_event) (peer : Assumption.p2p_native_atomic_supported)
    (stream : Assumption.t05_current_stream_order) (copy : Assumption.t05_host_scatter_copy)
    (initial : Initial (fun src coord => (value src coord : ℝ)) s) (fits : n ≤ lanes)
    (finite : ∀ src coord, (word src coord).toRat? = some (value src coord))
    (exactSums : ∀ (r : Fin n) (u : Coordinate rows cols),
      ExactOrder ((senders r).map (fun src => value src (finProdFinEquiv (r,u.1),u.2)))) :
    let l := SourceSegment.sourceLaunch n lanes rows cols w
    ImplementsAll l s (fun f => Output (fun src c => (value src c : ℝ)) f.mem ∧ WordOutput word f.mem) ∧
      Completes l s := by
  rw [SourceSegment.sourceLaunch_eq]
  exact physical_ordered_launch word value (.pinned spin peer stream copy) initial fits finite exactSums

#axiomsClean source_ordered_launch
/--
info: Trust assumptions used by source_ordered_launch:
  p2p_native_atomic_supported (semantic source)
  spin_wait_one_blocking_event (semantic source)
  t05_current_stream_order (semantic source)
  t05_host_scatter_copy (semantic source)
-/
#guard_msgs in
#print_trust_assumptions source_ordered_launch

end VeriTile.Bench.T05.BF16

#stmtSurfaceSubset VeriTile.Bench.T05.BF16.source_model ⊆
  [VeriTile.Bench.T05.SourceSegment.sourceLaunch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState, VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch,
   VeriTile.Dist.Machine.mem, VeriTile.Dist.RankTensor, VeriTile.Tests.T05Pilot.Output,
   VeriTile.Tests.T05Pilot.Whole.Initial]

#stmtSurfaceSubset VeriTile.Bench.T05.BF16.source_ordered_launch ⊆
  [Rat.cast, VeriTile.Bench.T05.BF16.ExactOrder, VeriTile.Bench.T05.BF16.Word,
   VeriTile.Bench.T05.BF16.WordOutput, VeriTile.Bench.T05.SourceSegment.sourceLaunch,
   VeriTile.Dist.Assumption.p2p_native_atomic_supported,
   VeriTile.Dist.Assumption.spin_wait_one_blocking_event,
   VeriTile.Dist.Assumption.t05_current_stream_order,
   VeriTile.Dist.Assumption.t05_host_scatter_copy, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState, VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch,
   VeriTile.Dist.Machine.mem, VeriTile.Tests.T05Pilot.Coordinate, VeriTile.Tests.T05Pilot.Output,
   VeriTile.Tests.T05Pilot.Whole.Initial, VeriTile.Tests.T05Pilot.senders,
   VeriTile.Triton.FP.Format.bf16, VeriTile.Triton.FP.Value.toRat?]
