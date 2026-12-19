-- Source: tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/allreduce/example_multimem_allreduce.py:48-126
-- Licence: MIT
-- Changes: closed zero-binder concrete positive and negative witnesses for TileScale DDP gradient allreduce
import bench.nanogpt.allreduce.tilescale.Negatives

/-! Closed zero-binder concrete witnesses for TileScale DDP gradient allreduce (K-N.24, `#221`):
1. `oneShot_concrete_witness`: `W = 2, numCtas = 2, blockN = 2, nElems = 4`, inputs
   rank 0 = `1`, rank 1 = `3` → every completing run writes `4` (DDP mean `2`) to every
   `result` cell on both ranks and preserves `mcast_buf`, plus `Completes` and `ImplementsAll`.
2. `twoShot_concrete_witness`: `W = 2, numCtas = 2, blockN = 1, nElems = 4` (2 CTAs per rank,
   `N_per_rank = 2`, 4 total elements), inputs rank 0 = `1`, rank 1 = `3` → every completing
   run writes `4` (DDP mean `2`) to every `mcast_buf` replica on both ranks across all 4 elements,
   plus `Completes` and `ImplementsAll`.
3. `twoShot_dropped_tail_witness`: closed zero-binder witness (`W = 2, N = 5, blockN = 2,
   numCtas = 1`) showing `mcastAddr 0 4` remains `1 ≠ 4` and `¬ ImplementsAll`.
4. `twoShot_overlap_race_witness`: closed zero-binder witness (`W = 2, N = 6, blockN = 2,
   numCtas = 2`) showing cross-rank W1 `DataRace` (`¬ DRF`) on `mcastAddr 0 3` and OOB
   `twoShotOffset overlapGeom 1 1 1 = 6 ≥ 6`.
5. `multimem_barrier_negatives_witness`: closed zero-binder witness combining missing
   post-launch barrier (`DataRace` + stale `0 ≠ 4`), GPU-scope sync (`DataRace` across ranks),
   and missing pre-launch barrier (`DataRace`).

All theorems pass `#axiomsClean` and `#print_trust_assumptions: none`. -/

namespace VeriTile.Bench.NanoGPT.AllReduceTileScale.Check
open VeriTile.Dist VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell RegionName)
open VeriTile.Bench.NanoGPT.AllReduceTileScale
open VeriTile.Bench.NanoGPT.AllReduceTritonDist
open scoped BigOperators

/-- Standard `CellWrites` backed by `DistState.putCell`. -/
def plainCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s _ _ a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Concrete geometry for `one_shot`: `W = 2, numCtas = 2, blockN = 2, nElems = 4`. -/
def oneShotWitnessGeom : Geom where
  W := 2
  numCtas := 2
  blockN := 2
  nElems := 4
  hW := by omega
  hCtas := by omega
  hBlock := by omega
  hN := by omega

/-- Concrete geometry for `two_shot`: `W = 2, numCtas = 2, blockN = 1, nElems = 4`
(`N_per_rank = 2`, 2 CTAs per rank, each CTA owns 1 element across both ranks' shards). -/
def twoShotWitnessGeom : Geom where
  W := 2
  numCtas := 2
  blockN := 1
  nElems := 4
  hW := by omega
  hCtas := by omega
  hBlock := by omega
  hN := by omega

/-- Closed zero-binder positive witness for `multimem_allreduce_one_shot_kernel`
(`W = 2, numCtas = 2, blockN = 2, nElems = 4`; inputs `(1, 3)` → sum `4`, DDP mean `2`). -/
theorem oneShot_concrete_witness :
    let G := oneShotWitnessGeom
    let init := twoRankInit 2
    OneShotValid G ∧
    ImplementsAll (oneShotLaunch G plainCellWrites) init (OneShotPost G init) ∧
    Completes (oneShotLaunch G plainCellWrites) init ∧
    (∀ sched final,
      Run (oneShotLaunch G plainCellWrites) ((oneShotLaunch G plainCellWrites).initial init) sched final →
      Complete final → ∀ (r : Fin G.W) (e : Fin G.nElems),
        final.mem.cell (resultAddr r.val e.val) = MemCell.real 4 ∧
        resultTensor G.W G.nElems final.mem r e / 2 = 2 ∧
        final.mem.cell (mcastAddr r.val e.val) = init.cell (mcastAddr r.val e.val)) := by
  intro G init
  have hV : OneShotValid G := ⟨by decide, by decide⟩
  have ⟨_, _, _, _, _, hcomp, himp⟩ := oneShot_correct G hV plainCellWrites init
  refine ⟨hV, himp, hcomp, fun sched final run done r e => ?_⟩
  have ⟨hres, hframe⟩ := himp.2 sched final run done
  have h4 : (∑ q : Fin G.W, mcastTensor G.W G.nElems init q e) = 4 := by
    change (∑ q : Fin 2, mcastTensor 2 4 init q e) = 4
    rw [Fin.sum_univ_two]
    simp [mcastTensor, init, twoRankInit, mcastAddr, mcastReg, cellReal]
    norm_num
  have hcell : final.mem.cell (resultAddr r.val e.val) = MemCell.real 4 :=
    (hres r e).1.trans (congrArg MemCell.real h4)
  have hmean : resultTensor G.W G.nElems final.mem r e / 2 = 2 := by
    simp [resultTensor, hcell]; norm_num
  have hmcast : final.mem.cell (mcastAddr r.val e.val) = init.cell (mcastAddr r.val e.val) :=
    hframe (mcastAddr r.val e.val) (fun r' e' => mcastAddr_ne_resultAddr r.val e.val r'.val e'.val)
  exact ⟨hcell, hmean, hmcast⟩

/-- Closed zero-binder positive witness for `multimem_allreduce_two_shot_kernel`
(`W = 2, numCtas = 2, blockN = 1, nElems = 4`; inputs `(1, 3)` → sum `4`, DDP mean `2`). -/
theorem twoShot_concrete_witness :
    let G := twoShotWitnessGeom
    let init := twoRankInit 2
    TwoShotValid G ∧
    ImplementsAll (twoShotLaunch G plainCellWrites) init (TwoShotPost G init) ∧
    Completes (twoShotLaunch G plainCellWrites) init ∧
    (∀ sched final,
      Run (twoShotLaunch G plainCellWrites) ((twoShotLaunch G plainCellWrites).initial init) sched final →
      Complete final → ∀ (q : Fin G.W) (e : Fin G.nElems),
        final.mem.cell (mcastAddr q.val e.val) = MemCell.real 4 ∧
        mcastTensor G.W G.nElems final.mem q e / 2 = 2) := by
  intro G init
  have hV : TwoShotValid G := ⟨by decide, by decide, by decide⟩
  have ⟨_, _, _, _, _, hcomp, himp⟩ := twoShot_correct G hV plainCellWrites init
  refine ⟨hV, himp, hcomp, fun sched final run done q e => ?_⟩
  have ⟨hmcast, _⟩ := himp.2 sched final run done
  have h4 : (∑ p : Fin G.W, mcastTensor G.W G.nElems init p e) = 4 := by
    change (∑ p : Fin 2, mcastTensor 2 4 init p e) = 4
    rw [Fin.sum_univ_two]
    simp [mcastTensor, init, twoRankInit, mcastAddr, mcastReg, cellReal]
    norm_num
  have hcell : final.mem.cell (mcastAddr q.val e.val) = MemCell.real 4 :=
    (hmcast q e).1.trans (congrArg MemCell.real h4)
  have hmean : mcastTensor G.W G.nElems final.mem q e / 2 = 2 := by
    simp [mcastTensor, hcell]; norm_num
  exact ⟨hcell, hmean⟩

/-- Closed zero-binder negative witness: `two_shot` dropped tail (`W = 2, N = 5, blockN = 2`). -/
theorem twoShot_dropped_tail_witness :
    let G := droppedTailGeom
    let init := twoRankInit 2
    G.numCtas = cdiv (G.nElems / G.W) G.blockN ∧
    Completes (twoShotLaunch G plainCellWrites) init ∧
    ¬ ImplementsAll (twoShotLaunch G plainCellWrites) init (TwoShotPost G init) := by
  have ⟨hc, hcomp, _, hnot⟩ := twoShot_nondiv_rank_dropped_tail_run plainCellWrites
  exact ⟨hc, hcomp, hnot⟩

/-- Closed zero-binder negative witness: `two_shot` cross-rank overlap race & OOB
(`W = 2, N = 6, blockN = 2, numCtas = 2`). -/
theorem twoShot_overlap_race_witness :
    let G := overlapGeom
    let init := twoRankInit 2
    G.numCtas = cdiv (G.nElems / G.W) G.blockN ∧
    twoShotOffset G 0 1 1 = 3 ∧
    twoShotOffset G 1 0 0 = 3 ∧
    G.nElems ≤ twoShotOffset G 1 1 1 ∧
    ¬ DRF (twoShotLaunch G plainCellWrites) init := by
  have ⟨hc, h0, h1, hoob, _, hnotdrf⟩ := twoShot_nondiv_block_dataRace plainCellWrites (twoRankInit 2)
  exact ⟨hc, h0, h1, hoob, hnotdrf⟩

/-- Closed zero-binder negative witness: missing post-launch barrier, GPU-scope sync,
and missing pre-launch barrier all break `DRF`. -/
theorem multimem_barrier_negatives_witness :
    ¬ DRF (postReadLaunch .noBarrier plainCellWrites) zeroTwoRankInit ∧
    ¬ DRF (postReadLaunch .gpuScope plainCellWrites) zeroNatTwoRankInit ∧
    ¬ DRF (preBarrierLaunch plainCellWrites) (twoRankInit 2) :=
  ⟨(multimemSt_noBarrier_dataRace_and_stale plainCellWrites).2,
   (multimemSt_gpuScope_dataRace plainCellWrites).2,
   (multimemLdReduce_noPreBarrier_dataRace plainCellWrites (twoRankInit 2)).2⟩

#axiomsClean oneShot_concrete_witness
#axiomsClean twoShot_concrete_witness
#axiomsClean twoShot_dropped_tail_witness
#axiomsClean twoShot_overlap_race_witness
#axiomsClean multimem_barrier_negatives_witness

#print_trust_assumptions oneShot_concrete_witness
#print_trust_assumptions twoShot_concrete_witness
#print_trust_assumptions twoShot_dropped_tail_witness
#print_trust_assumptions twoShot_overlap_race_witness
#print_trust_assumptions multimem_barrier_negatives_witness

end VeriTile.Bench.NanoGPT.AllReduceTileScale.Check
