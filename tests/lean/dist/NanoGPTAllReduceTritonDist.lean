import bench.nanogpt.allreduce.triton_dist.Correct

/-!
Public client verification for K-N.23 (#220): DDP gradient allreduce (Triton-distributed).

Instantiates every headline theorem (`OneShot`, `OneShot_TMA`, concrete 2-H800 witnesses),
negative examples (dropped `signal_wait_until`, dropped `barrier_all_block`, `shortRing_wrong`),
and Candidate Findings 1–4 witnesses, verifying zero `open private`, clean axioms, and
zero trust assumptions.
-/

namespace VeriTile.Tests.Dist.NanoGPTAllReduceTritonDist

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.NanoGPT.AllReduceTritonDist
open VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs

/-- Client instantiation: repaired `OneShot` (1D, `nbi = false`) satisfies `ImplementsAll`,
`CanCompleteFromEveryPrefix`, and `Completes` for arbitrary rank/CTA/block/element geometry. -/
theorem client_oneShot_repaired (W numCtas blockN nElems : Nat)
    (hW : 0 < W) (hCtas : 0 < numCtas) (hBlock : 0 < blockN) (hElems : 0 < nElems)
    (w : CellWrites) (init : DistState) :
    let G := Geom.oneShot1D W numCtas blockN nElems hW hCtas hBlock hElems
    ImplementsAll (launch G false w) init (OutputSumSpec G init) ∧
    CanCompleteFromEveryPrefix (launch G false w) init ∧
    Completes (launch G false w) init :=
  oneShot_repaired_implementsAll W numCtas blockN nElems hW hCtas hBlock hElems w init

/-- Client instantiation: repaired `OneShot_TMA` (2D, `nbi = true`) satisfies `ImplementsAll`,
`CanCompleteFromEveryPrefix`, and `Completes` for arbitrary rank/CTA/2D-tile geometry. -/
theorem client_oneShotTMA_repaired (W numCtas blockM blockN M N : Nat)
    (hW : 0 < W) (hCtas : 0 < numCtas) (hBM : 0 < blockM) (hBN : 0 < blockN)
    (hM : 0 < M) (hN : 0 < N) (w : CellWrites) (init : DistState) :
    let G := Geom.oneShotTMA2D W numCtas blockM blockN M N hW hCtas hBM hBN hM hN
    ImplementsAll (launch G true w) init (OutputSumSpec G init) ∧
    CanCompleteFromEveryPrefix (launch G true w) init ∧
    Completes (launch G true w) init :=
  oneShotTMA_repaired_implementsAll W numCtas blockM blockN M N hW hCtas hBM hBN hM hN w init

/-- Client instantiation: concrete two-H800 (`W = 2`) witnesses for both Q2(b) methods. -/
example := oneShot_twoH800_witness
example := oneShotTMA_twoH800_witness

/-- Client instantiation: operational and value negative examples. -/
example : ¬ DRF noWaitLaunch negInit := noWait_not_drf
example : ¬ ImplementsAll noWaitLaunch negInit (OutputSumSpec negGeom negInit) := noWait_not_implementsAll
example : ¬ DRF noBarAllLaunch negInit := noBarAll_not_drf
example := Example.shortRing_wrong

/-- Client instantiation: Candidate Findings 1–4 witnesses. -/
example (reach : ShmemReach) : ¬ DRF (oneShotMMLaunch reach) mmInit :=
  oneShotMultimem_missing_preBarrier_not_drf reach
example : ¬ DRF (twoShotOverlapLaunch .global) mmInit :=
  twoShot_overlap_not_drf .global
example := twoShot_w2_n3_witness
example := twoShotMultimemSt_w2_t3_witness
example : ¬ DRF doubleTreeOwnRankLaunch dtInit := doubleTree_ownRank_not_drf

#axiomsClean client_oneShot_repaired
/--
info: Trust assumptions used by client_oneShot_repaired:
  none
-/
#guard_msgs in
#print_trust_assumptions client_oneShot_repaired

#axiomsClean client_oneShotTMA_repaired
/--
info: Trust assumptions used by client_oneShotTMA_repaired:
  none
-/
#guard_msgs in
#print_trust_assumptions client_oneShotTMA_repaired

end VeriTile.Tests.Dist.NanoGPTAllReduceTritonDist
