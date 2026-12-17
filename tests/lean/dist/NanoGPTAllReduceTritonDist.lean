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

/-- Client instantiation: repaired `OneShot` (1D, `nbi = false`,
`Geom.oneShot1D W numCtas nElems blockSize`) satisfies `ImplementsAll`,
`CanCompleteFromEveryPrefix`, and `Completes` for arbitrary rank/CTA/element/block geometry. -/
theorem client_oneShot_repaired (W numCtas nElems blockSize : Nat)
    (hW : 0 < W) (hCtas : 0 < numCtas) (hElems : 0 < nElems) (hBlock : 0 < blockSize)
    (w : CellWrites) (init : DistState) :
    let G := Geom.oneShot1D W numCtas nElems blockSize hW hCtas hElems hBlock
    ImplementsAll (launch G false w) init (OutputSumSpec G init) ∧
    CanCompleteFromEveryPrefix (launch G false w) init ∧
    Completes (launch G false w) init :=
  oneShot_repaired_implementsAll W numCtas nElems blockSize hW hCtas hElems hBlock w init

/-- Client instantiation: repaired `OneShot_TMA` (2D, `nbi = true`,
`Geom.oneShotTMA2D W numCtas M N blockM blockN`) satisfies `ImplementsAll`,
`CanCompleteFromEveryPrefix`, and `Completes` for arbitrary rank/CTA/2D-tile geometry. -/
theorem client_oneShotTMA_repaired (W numCtas M N blockM blockN : Nat)
    (hW : 0 < W) (hCtas : 0 < numCtas) (hM : 0 < M) (hN : 0 < N)
    (hBM : 0 < blockM) (hBN : 0 < blockN) (w : CellWrites) (init : DistState) :
    let G := Geom.oneShotTMA2D W numCtas M N blockM blockN hW hCtas hM hN hBM hBN
    ImplementsAll (launch G true w) init (OutputSumSpec G init) ∧
    CanCompleteFromEveryPrefix (launch G true w) init ∧
    Completes (launch G true w) init :=
  oneShotTMA_repaired_implementsAll W numCtas M N blockM blockN hW hCtas hM hN hBM hBN w init

/-- Client instantiation: concrete multi-CTA two-H800 (`W = 2, numCtas = 2, nElems = 4`,
owners `[0, 0, 1, 1]`) witness for `OneShot` (`Geom.oneShot1D 2 2 4 2`). -/
theorem client_oneShot_twoH800_multiCta :
    let G := Geom.oneShot1D 2 2 4 2 (by omega) (by omega) (by omega) (by omega)
    let init := twoH800Init G rfl
    G.nElems = 4 ∧
    (List.finRange G.nElems).map (fun e => (G.ownerCta e).val) = [0, 0, 1, 1] ∧
    G.ownerCta ⟨0, by simp [G, Geom.oneShot1D]⟩ = ⟨0, by simp [G, Geom.oneShot1D]⟩ ∧
    G.ownerCta ⟨1, by simp [G, Geom.oneShot1D]⟩ = ⟨0, by simp [G, Geom.oneShot1D]⟩ ∧
    G.ownerCta ⟨2, by simp [G, Geom.oneShot1D]⟩ = ⟨1, by simp [G, Geom.oneShot1D]⟩ ∧
    G.ownerCta ⟨3, by simp [G, Geom.oneShot1D]⟩ = ⟨1, by simp [G, Geom.oneShot1D]⟩ ∧
    ImplementsAll (launch G false plainCellWrites) init (OutputSumSpec G init) ∧
    Completes (launch G false plainCellWrites) init ∧
    (∀ sched final, Run (launch G false plainCellWrites) ((launch G false plainCellWrites).initial init) sched final →
      Complete final → ∀ r e,
        final.mem.cell (outputAddr G r e) = MemCell.real 4 ∧
        cellReal (final.mem.cell (outputAddr G r e)) / 2 = 2) :=
  oneShot_twoH800_witness

/-- Client instantiation: concrete multi-CTA two-H800 (`W = 2, numCtas = 2, M = 2, N = 2,
blockM = 1, blockN = 2`, `nElems = 4`, owners `[0, 0, 1, 1]`) witness for `OneShot_TMA`
(`Geom.oneShotTMA2D 2 2 2 2 1 2`). -/
theorem client_oneShotTMA_twoH800_multiCta :
    let G := Geom.oneShotTMA2D 2 2 2 2 1 2 (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
    let init := twoH800Init G rfl
    G.nElems = 4 ∧
    (List.finRange G.nElems).map (fun e => (G.ownerCta e).val) = [0, 0, 1, 1] ∧
    G.ownerCta ⟨0, by simp [G, Geom.oneShotTMA2D]⟩ = ⟨0, by simp [G, Geom.oneShotTMA2D]⟩ ∧
    G.ownerCta ⟨1, by simp [G, Geom.oneShotTMA2D]⟩ = ⟨0, by simp [G, Geom.oneShotTMA2D]⟩ ∧
    G.ownerCta ⟨2, by simp [G, Geom.oneShotTMA2D]⟩ = ⟨1, by simp [G, Geom.oneShotTMA2D]⟩ ∧
    G.ownerCta ⟨3, by simp [G, Geom.oneShotTMA2D]⟩ = ⟨1, by simp [G, Geom.oneShotTMA2D]⟩ ∧
    ImplementsAll (launch G true plainCellWrites) init (OutputSumSpec G init) ∧
    Completes (launch G true plainCellWrites) init ∧
    (∀ sched final, Run (launch G true plainCellWrites) ((launch G true plainCellWrites).initial init) sched final →
      Complete final → ∀ r e,
        final.mem.cell (outputAddr G r e) = MemCell.real 4 ∧
        cellReal (final.mem.cell (outputAddr G r e)) / 2 = 2) :=
  oneShotTMA_twoH800_witness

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

#axiomsClean client_oneShot_twoH800_multiCta
/--
info: Trust assumptions used by client_oneShot_twoH800_multiCta:
  none
-/
#guard_msgs in
#print_trust_assumptions client_oneShot_twoH800_multiCta

#axiomsClean client_oneShotTMA_twoH800_multiCta
/--
info: Trust assumptions used by client_oneShotTMA_twoH800_multiCta:
  none
-/
#guard_msgs in
#print_trust_assumptions client_oneShotTMA_twoH800_multiCta

end VeriTile.Tests.Dist.NanoGPTAllReduceTritonDist
