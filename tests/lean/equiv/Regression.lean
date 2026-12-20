import VeriTile.Equiv
import VeriTile.Equiv.Reorder
import VeriTile.Equiv.Fusion
import VeriTile.Equiv.Chunked
import VeriTile.Equiv.Pipeline
import tests.lean.equiv.JudgmentClients
import tests.lean.equiv.JudgmentBlindNat
import tests.lean.equiv.SegmentCongruence
import tests.lean.equiv.GridTiles

/-! Regression target of the equivalence library (#245, V1.9).

Part 1 runs `#axiomsClean` on every negative example of V1.2–V1.8 and on the lemmas they
guard: a rename, a deletion, a lost proof or a non-standard axiom fails the build. The lemma
table in `documents/equiv/EquivalenceLibrary.md` lists exactly these names
(`scripts/check_equiv_library_table.py`).

Part 2 pins the statement of every negative example: each is restated verbatim and proved
by the named theorem, so weakening a negative (for example to `True`, or dropping a
conjunct) also fails the build. Private definitions of the source modules are reached with
`open private`; names are qualified by namespace where several examples reuse the same
private names. The negatives are not signed as roots
(#240 F-S2 (a), #241, #244 V18-S2 (a)), so these pins are their only guard. -/

set_option autoImplicit false

namespace VeriTile.Tests.Equiv.Regression

/-! ## Part 1: names and axioms -/

/-! ### V1.2 (#238): judgments, laws, congruence, one-program reduction -/

#axiomsClean VeriTile.Equiv.GridEquiv.refl
#axiomsClean VeriTile.Equiv.GridEquiv.symm
#axiomsClean VeriTile.Equiv.GridEquiv.trans
#axiomsClean VeriTile.Equiv.DistEquiv.refl
#axiomsClean VeriTile.Equiv.DistEquiv.symm
#axiomsClean VeriTile.Equiv.DistEquiv.trans
#axiomsClean VeriTile.Equiv.distinct_store_not_grid_equiv
#axiomsClean VeriTile.Equiv.distinct_store_not_dist_equiv

#axiomsClean VeriTile.Equiv.GridEquiv.segment_congr
#axiomsClean VeriTile.Equiv.DistEquiv.segment_congr
#axiomsClean VeriTile.Tests.SegmentCongruence.missing_grid_store
#axiomsClean VeriTile.Tests.SegmentCongruence.missing_dist_store
#axiomsClean VeriTile.Tests.SegmentCongruence.grid_success_only
#axiomsClean VeriTile.Tests.SegmentCongruence.dist_success_only

#axiomsClean VeriTile.Equiv.grid_single_io
#axiomsClean VeriTile.Equiv.dist_single_io
#axiomsClean VeriTile.Tests.JudgmentBlindNat.grid_real_not
#axiomsClean VeriTile.Tests.JudgmentBlindNat.dist_real_not

#check @VeriTile.Equiv.BlocksIndependent
#axiomsClean VeriTile.Tests.ReadWriteAlias.cannot_drop_read
#axiomsClean VeriTile.Tests.ReadWriteAlias.write_only_check_misses_conflict
#axiomsClean VeriTile.Tests.JudgmentClients.roundedGuardNotIndependent

/-! ### V1.3 (#239): whole-grid equivalence -/

#axiomsClean VeriTile.Equiv.GridEquiv.of_tiles
#axiomsClean VeriTile.Tests.GridTiles.overlap_not_equiv

/-! ### V1.4 (#240): fusion and splitting -/

#axiomsClean VeriTile.Equiv.Optimization.fusion
#axiomsClean VeriTile.Equiv.Optimization.AliasFusion.aliasBreaksFusion
#axiomsClean VeriTile.Equiv.Optimization.AliasFusion.aliasNotIndependent
#axiomsClean VeriTile.Equiv.Optimization.ReadWriteAlias.aliasChangesOutput
#axiomsClean VeriTile.Equiv.Optimization.ReadWriteAlias.cannot_drop_read
#axiomsClean VeriTile.Equiv.Optimization.ReadWriteAlias.write_only_check_misses_conflict

/-! ### V1.5 (#241): tiling and launch parameters -/

#axiomsClean VeriTile.Equiv.Optimization.tiling
#axiomsClean VeriTile.Equiv.Optimization.Tiling.allOrders
#axiomsClean VeriTile.Equiv.Optimization.Tiling.output
#axiomsClean VeriTile.Equiv.Optimization.FiveCellTiling.floor_not_tiling
#axiomsClean VeriTile.Equiv.Optimization.FiveCellTiling.floor_not_equiv

/-! ### V1.6 (#242): reduction reordering -/

#axiomsClean VeriTile.Equiv.Optimization.Reduction.reorder
#axiomsClean VeriTile.Equiv.Optimization.Reduction.reassociate
#axiomsClean VeriTile.Equiv.Optimization.Reduction.chunked_equiv
#axiomsClean VeriTile.Equiv.Optimization.Reduction.pairwise_equiv
#axiomsClean VeriTile.Equiv.Optimization.Reduction.emptyMoves
#axiomsClean VeriTile.Equiv.Optimization.Reduction.SixLanes.splitK_needs_rules
#axiomsClean VeriTile.Equiv.Optimization.Reduction.SixLanes.streamK_needs_rules
#axiomsClean VeriTile.Equiv.Optimization.Reduction.SixLanes.tree_needs_rules
#axiomsClean VeriTile.Equiv.Optimization.Reduction.SixLanes.round_splitK_differs

/-! ### V1.7 (#243): pipelining and warp specialization -/

#axiomsClean VeriTile.Equiv.Optimization.pipeline
#axiomsClean VeriTile.Dist.Protocol.RingQueue.ParityRace.stageModulus_races
#axiomsClean VeriTile.Equiv.Optimization.stageModulus_not_equiv

/-! ### V1.8 (#244): compute–communication overlap -/

#axiomsClean VeriTile.Equiv.Optimization.Chunked.overlap
#axiomsClean VeriTile.Equiv.Optimization.Chunked.OverlapRegression.first_wait_unsafe

end VeriTile.Tests.Equiv.Regression

/-! ## Part 2: statement pins of the negative examples -/

section V12Judgment
open VeriTile VeriTile.Equiv VeriTile.Triton VeriTile.Dist
open private writeOutput outputCell from VeriTile.Equiv.Judgment

example (s : BlockState) :
    ¬ GridEquiv .triv (writeOutput 0) (writeOutput 1) .single .single s outputCell :=
  VeriTile.Equiv.distinct_store_not_grid_equiv s

example (w : CellWrites) (s : BlockState) :
    ¬ DistEquiv (singleLaunch w .triv (writeOutput 0) s)
      (singleLaunch w .triv (writeOutput 1) s) (singleInitial s)
      (fun m => outputCell (rankZeroMemory m)) :=
  VeriTile.Equiv.distinct_store_not_dist_equiv w s
end V12Judgment

section V12SegmentCongruence
open VeriTile VeriTile.Equiv VeriTile.Triton VeriTile.Dist
open private put kernel state readOut left right observe from tests.lean.equiv.SegmentCongruence

example : ¬ GridEquiv .triv (kernel []) (kernel [put "out" 7]) .single .single (state 0) readOut :=
  VeriTile.Tests.SegmentCongruence.missing_grid_store

example : ¬ DistEquiv (left 0) (right 0) (singleInitial (state 0)) observe :=
  VeriTile.Tests.SegmentCongruence.missing_dist_store

example (s : BlockState) :
    (stepStmtsR .triv [] s).isSome = (stepStmtsR .triv [put "out" 7] s).isSome :=
  VeriTile.Tests.SegmentCongruence.grid_success_only s

example (s : DistState) (a : Agent) :
    let x := ((left 0).program a).segment ()
    let y := ((right 0).program a).segment ()
    x.agent = y.agent ∧ x.reads s = y.reads s ∧ x.writes s = y.writes s ∧
      (x.run s).isSome = (y.run s).isSome :=
  VeriTile.Tests.SegmentCongruence.dist_success_only s a
end V12SegmentCongruence

section V12SingleIO
open VeriTile VeriTile.Equiv VeriTile.Triton VeriTile.Dist VeriTile.Tests.JudgmentBlindNat

example (R : RoundingModel) : ¬ AtSingleIO (mk [saveR 7]) (mk [saveR 8]) R (GridSingle _ _ R) :=
  VeriTile.Tests.JudgmentBlindNat.grid_real_not R

example (R : RoundingModel) (w : CellWrites) :
    ¬ AtSingleIO (mk [saveR 7]) (mk [saveR 8]) R (DistSingle _ _ R w) :=
  VeriTile.Tests.JudgmentBlindNat.dist_real_not R w
end V12SingleIO

section V12Independence
open VeriTile VeriTile.Equiv VeriTile.Triton VeriTile.Dist
open private ReadWriteAlias.g ReadWriteAlias.idx ReadWriteAlias.k ReadWriteAlias.state
  JudgmentClients.storePid JudgmentClients.roundedGuard JudgmentClients.zeroFloat
  from tests.lean.equiv.JudgmentClients

example : ¬ BlocksIndependent .triv ReadWriteAlias.k ReadWriteAlias.state (.grid ReadWriteAlias.g) :=
  VeriTile.Tests.ReadWriteAlias.cannot_drop_read

example :
    Disjoint (RoundedFootprint.stmtsFoot .triv ReadWriteAlias.k.body
        (ReadWriteAlias.state.withGridIndex (ReadWriteAlias.idx 0))).2
      (RoundedFootprint.stmtsFoot .triv ReadWriteAlias.k.body
        (ReadWriteAlias.state.withGridIndex (ReadWriteAlias.idx 1))).2 :=
  VeriTile.Tests.ReadWriteAlias.write_only_check_misses_conflict

example (s : BlockState) (grid : Grid) :
    let yes := [JudgmentClients.storePid]
    let one : AlgKernel := ⟨[], ["out"], [.ifThen JudgmentClients.roundedGuard yes]⟩
    let two : AlgKernel := ⟨[], ["out"], [.ifThenElse JudgmentClients.roundedGuard yes []]⟩
    ¬ BlocksIndependent JudgmentClients.zeroFloat one s (.grid grid) ∧
    ¬ BlocksIndependent JudgmentClients.zeroFloat two s (.grid grid) :=
  VeriTile.Tests.JudgmentClients.roundedGuardNotIndependent s grid
end V12Independence

section V13
open VeriTile VeriTile.Equiv VeriTile.Triton VeriTile.Dist
open private bump bumpFrame zeros two one readZero out from tests.lean.equiv.GridTiles

example :
    AllOrdersSucceed .triv bump (.grid two) zeros ∧ AllOrdersSucceed .triv bump (.grid one) zeros ∧
    (bumpFrame one zeros).Independent ∧
    (∀ r n, (r, n) ∈ ({(out, 0)} : Set (RegionName × Nat)) → ∃ i j,
      (r, n) ∈ (bumpFrame two zeros).writes i ∧ (r, n) ∈ (bumpFrame one zeros).writes j ∧
      ∀ fa fb, execR .triv bump (zeros.withGridIndex i) = some fa →
        execR .triv bump (zeros.withGridIndex j) = some fb → fa.mem r n = fb.mem r n) ∧
    ¬ BlocksIndependent .triv bump zeros (.grid two) ∧
    ¬ GridEquiv .triv bump bump (.grid two) (.grid one) zeros readZero :=
  VeriTile.Tests.GridTiles.overlap_not_equiv
end V13

namespace VeriTile.Equiv.Optimization
open Triton Dist

section V14
open private ReadWriteAlias.g ReadWriteAlias.idx ReadWriteAlias.out ReadWriteAlias.k
  ReadWriteAlias.state ReadWriteAlias.overwrite ReadWriteAlias.increment ReadWriteAlias.runVisits
  AliasFusion.grid AliasFusion.overwrite AliasFusion.increment AliasFusion.fused AliasFusion.cell0
  AliasFusion.obs from VeriTile.Equiv.Fusion

example (s : BlockState) :
    (∀ i, LocalEffect (visit .triv AliasFusion.overwrite s i) ∅ (AliasFusion.cell0 i)) ∧
    (∀ i, LocalEffect (visit .triv AliasFusion.increment s i) (AliasFusion.cell0 i)
      (AliasFusion.cell0 i)) ∧
    (∀ (i : GridIndex AliasFusion.grid) m, visit .triv AliasFusion.fused s i m =
      (visit .triv AliasFusion.overwrite s i m).bind (visit .triv AliasFusion.increment s i)) ∧
    TwoPassOutput .triv AliasFusion.overwrite AliasFusion.increment AliasFusion.grid s
      AliasFusion.obs (some 9) ∧
    ¬ GridOutput .triv AliasFusion.fused (.grid AliasFusion.grid) s AliasFusion.obs (some 9) :=
  VeriTile.Equiv.Optimization.AliasFusion.aliasBreaksFusion s

example :
    ¬ BlockIndependent (fun i : GridIndex AliasFusion.grid => (∅ : CellSet) ∪ AliasFusion.cell0 i)
      (fun i => AliasFusion.cell0 i ∪ AliasFusion.cell0 i) :=
  VeriTile.Equiv.Optimization.AliasFusion.aliasNotIndependent

example :
    ((ReadWriteAlias.runVisits [(ReadWriteAlias.overwrite, ReadWriteAlias.idx 0),
        (ReadWriteAlias.overwrite, ReadWriteAlias.idx 1), (ReadWriteAlias.increment, ReadWriteAlias.idx 0),
        (ReadWriteAlias.increment, ReadWriteAlias.idx 1)]).map
      fun m => (m ReadWriteAlias.out 0).readAs .nat) = some (some 9) ∧
    ((ReadWriteAlias.runVisits [(ReadWriteAlias.overwrite, ReadWriteAlias.idx 0),
        (ReadWriteAlias.increment, ReadWriteAlias.idx 0), (ReadWriteAlias.overwrite, ReadWriteAlias.idx 1),
        (ReadWriteAlias.increment, ReadWriteAlias.idx 1)]).map
      fun m => (m ReadWriteAlias.out 0).readAs .nat) = some (some 8) :=
  VeriTile.Equiv.Optimization.ReadWriteAlias.aliasChangesOutput

example (r w : GridIndex ReadWriteAlias.g → CellSet)
    (covered : ∀ i, AccessCover ReadWriteAlias.k ReadWriteAlias.state i (r i) (w i)) :
    ¬ BlockIndependent r w :=
  VeriTile.Equiv.Optimization.ReadWriteAlias.cannot_drop_read r w covered

example :
    Disjoint (stmtsFoot ReadWriteAlias.k.body
        (ReadWriteAlias.state.withGridIndex (ReadWriteAlias.idx 0))).2
      (stmtsFoot ReadWriteAlias.k.body (ReadWriteAlias.state.withGridIndex (ReadWriteAlias.idx 1))).2 :=
  VeriTile.Equiv.Optimization.ReadWriteAlias.write_only_check_misses_conflict
end V14

section V15
open private FiveCellTiling.kernel FiveCellTiling.grid FiveCellTiling.floorGrid FiveCellTiling.zeros
  FiveCellTiling.out FiveCellTiling.ref FiveCellTiling.window from VeriTile.Equiv.Fusion

example :
    ¬ Nonempty (Tiling .triv FiveCellTiling.kernel FiveCellTiling.floorGrid FiveCellTiling.zeros
      FiveCellTiling.out 5 FiveCellTiling.ref) :=
  VeriTile.Equiv.Optimization.FiveCellTiling.floor_not_tiling

example (c d : Config) (nd : ¬ d.blockSize ∣ 5) :
    ¬ GridEquiv .triv (FiveCellTiling.kernel c) (FiveCellTiling.kernel d)
      (.grid (FiveCellTiling.grid c)) (.grid (FiveCellTiling.floorGrid d)) FiveCellTiling.zeros
      FiveCellTiling.window :=
  VeriTile.Equiv.Optimization.FiveCellTiling.floor_not_equiv c d nd
end V15

section V16
open FP.Equational Reduction Reduction.SixLanes

example {n : Nat} {a b : ReductionTree n} (path : Moves [] a b) : a = b :=
  VeriTile.Equiv.Optimization.Reduction.emptyMoves path

/-- Restated from `Reorder.lean`, where it is unnamed: with the empty rule table no move
exchanges two leaves. -/
example : ¬ Moves [] (.add (.input (0 : Fin 2)) (.input 1)) (.add (.input 1) (.input 0)) :=
  fun h => by cases VeriTile.Equiv.Optimization.Reduction.emptyMoves h

example : ¬ Spec.Equiv (treeIO loop) (treeIO splitK) [] :=
  VeriTile.Equiv.Optimization.Reduction.SixLanes.splitK_needs_rules

example : ¬ Spec.Equiv (treeIO loop) (treeIO streamK) [] :=
  VeriTile.Equiv.Optimization.Reduction.SixLanes.streamK_needs_rules

example : ¬ Spec.Equiv (treeIO loop) (treeIO tree) [] :=
  VeriTile.Equiv.Optimization.Reduction.SixLanes.tree_needs_rules

example : ¬ KernelIO₁.Equiv (roundIO loop) (roundIO splitK) floorModel :=
  VeriTile.Equiv.Optimization.Reduction.SixLanes.round_splitK_differs
end V16

section V18
open Dist.Protocol Chunked
open private Chunked.OverlapRegression.w Chunked.OverlapRegression.s Chunked.OverlapRegression.l
  from VeriTile.Equiv.Chunked

example :
    Example.layout.Valid (Examples.exampleEnv Chunked.OverlapRegression.w) Chunked.OverlapRegression.s ∧
      ¬ Safe Chunked.OverlapRegression.l Chunked.OverlapRegression.s :=
  VeriTile.Equiv.Optimization.Chunked.OverlapRegression.first_wait_unsafe
end V18

end VeriTile.Equiv.Optimization

section V17
open VeriTile.Dist VeriTile.Dist.Protocol VeriTile.Dist.Protocol.Examples VeriTile.Dist.Protocol.RingQueue
open VeriTile.Equiv VeriTile.Equiv.Optimization

example :
    let l := launch (exampleEnv writes) stageModulus.body
    ∃ sched final, Run l (l.initial threeStageInitial) sched final ∧ DataRace l final.history :=
  VeriTile.Dist.Protocol.RingQueue.ParityRace.stageModulus_races

example (stages : Nat) (hpos : 0 < stages) (hne : stages ≠ 2) :
    let q := stageModulusOf stages hpos
    let l := launch (exampleEnv writes) q.body
    let sequential := launch l (sequentialLoop q)
    ¬ q.UsesEpochBit ∧ ¬ DistEquiv l sequential threeStageInitial (ringOutputs q) :=
  VeriTile.Equiv.Optimization.stageModulus_not_equiv stages hpos hne
end V17
