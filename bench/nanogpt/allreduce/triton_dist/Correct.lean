-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/allreduce.py:333-448 (Q1(a) repaired in allreduce_repaired.py)
-- Licence: MIT
-- Changes: top-level Route B theorem exports and trust/axiom checks for K-N.23 (#220)
import bench.nanogpt.allreduce.triton_dist.Proofs.Correct
import bench.nanogpt.allreduce.triton_dist.Proofs.Negatives
import bench.nanogpt.allreduce.triton_dist.Proofs.Findings
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-N.23 (#220): DDP Gradient AllReduce (Triton-distributed) — Top-Level Theorem Exports

Owner decisions applied:
- **Q1(a):** Proves the repaired variant (`allreduce_repaired.py`) that inserts
  `__syncthreads()` before the guarded `signal_wait_until` loop after the block-level
  `putmem_signal(_nbi)_block`. The unmodified pinned `allreduce.py` is recorded as a
  refused source (no defect found `(I)`).
- **Q2(b):** Covers the two methods selected by `get_auto_allreduce_method(nbytes)`
  (`AR:1105-1131`) on two H800 PCIe GPUs (Hopper `sm_90`, NVLink pairs, no third-gen
  NVSwitch → `is_nvshmem_multimem_supported() == False`, `has_tma() == True`):
  1. `OneShot` (`nbi = false`, 1D block tiling, `nbytes ≥ 16 KiB`);
  2. `OneShot_TMA` (`nbi = true`, 2D block tiling, `nbytes < 16 KiB`).
  The remaining five methods (`OneShot_Multimem`, `TwoShot_Multimem`,
  `TwoShot_Multimem_ST`, `TwoShot`, `DoubleTree`) are excluded with explicit reasons
  in `REPORT.md`, and Candidate Findings 1–4 are witnessed in `Proofs/Findings.lean`.
-/

namespace VeriTile.Bench.NanoGPT.AllReduceTritonDist

open VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs

/-! ## Axiom and Trust-Assumption Pins for All Headline Theorems -/

#axiomsClean Proofs.soundLaunch
/--
info: Trust assumptions used by Proofs.soundLaunch:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.soundLaunch

#axiomsClean Proofs.noFault
/--
info: Trust assumptions used by Proofs.noFault:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.noFault

#axiomsClean Proofs.canComplete
/--
info: Trust assumptions used by Proofs.canComplete:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.canComplete

#axiomsClean Proofs.drf
/--
info: Trust assumptions used by Proofs.drf:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.drf

#axiomsClean Proofs.safe
/--
info: Trust assumptions used by Proofs.safe:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.safe

#axiomsClean Proofs.completes
/--
info: Trust assumptions used by Proofs.completes:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.completes

#axiomsClean Proofs.implementsAll
/--
info: Trust assumptions used by Proofs.implementsAll:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.implementsAll

#axiomsClean Proofs.oneShot_repaired_implementsAll
/--
info: Trust assumptions used by Proofs.oneShot_repaired_implementsAll:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.oneShot_repaired_implementsAll

#axiomsClean Proofs.oneShotTMA_repaired_implementsAll
/--
info: Trust assumptions used by Proofs.oneShotTMA_repaired_implementsAll:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.oneShotTMA_repaired_implementsAll

#axiomsClean Proofs.oneShot_twoH800_witness
/--
info: Trust assumptions used by Proofs.oneShot_twoH800_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.oneShot_twoH800_witness

#axiomsClean Proofs.oneShotTMA_twoH800_witness
/--
info: Trust assumptions used by Proofs.oneShotTMA_twoH800_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.oneShotTMA_twoH800_witness

/-! ## Negative Examples -/

#axiomsClean Proofs.noWait_race_and_wrong_output
/--
info: Trust assumptions used by Proofs.noWait_race_and_wrong_output:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.noWait_race_and_wrong_output

#axiomsClean Proofs.noWait_not_drf
/--
info: Trust assumptions used by Proofs.noWait_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.noWait_not_drf

#axiomsClean Proofs.noWait_not_implementsAll
/--
info: Trust assumptions used by Proofs.noWait_not_implementsAll:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.noWait_not_implementsAll

#axiomsClean Proofs.noBarAll_dataRace
/--
info: Trust assumptions used by Proofs.noBarAll_dataRace:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.noBarAll_dataRace

#axiomsClean Proofs.noBarAll_not_drf
/--
info: Trust assumptions used by Proofs.noBarAll_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.noBarAll_not_drf

/-! ## Candidate Findings 1–4 Witnesses -/

#axiomsClean Proofs.oneShotMultimem_missing_preBarrier_dataRace
/--
info: Trust assumptions used by Proofs.oneShotMultimem_missing_preBarrier_dataRace:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.oneShotMultimem_missing_preBarrier_dataRace

#axiomsClean Proofs.oneShotMultimem_missing_preBarrier_not_drf
/--
info: Trust assumptions used by Proofs.oneShotMultimem_missing_preBarrier_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.oneShotMultimem_missing_preBarrier_not_drf

#axiomsClean Proofs.twoShot_cdiv_oob_and_overlap
/--
info: Trust assumptions used by Proofs.twoShot_cdiv_oob_and_overlap:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.twoShot_cdiv_oob_and_overlap

#axiomsClean Proofs.twoShot_w2_n3_witness
/--
info: Trust assumptions used by Proofs.twoShot_w2_n3_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.twoShot_w2_n3_witness

#axiomsClean Proofs.twoShot_overlap_dataRace
/--
info: Trust assumptions used by Proofs.twoShot_overlap_dataRace:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.twoShot_overlap_dataRace

#axiomsClean Proofs.twoShot_overlap_not_drf
/--
info: Trust assumptions used by Proofs.twoShot_overlap_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.twoShot_overlap_not_drf

#axiomsClean Proofs.twoShotMultimemSt_dropped_tiles
/--
info: Trust assumptions used by Proofs.twoShotMultimemSt_dropped_tiles:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.twoShotMultimemSt_dropped_tiles

#axiomsClean Proofs.twoShotMultimemSt_w2_t3_witness
/--
info: Trust assumptions used by Proofs.twoShotMultimemSt_w2_t3_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.twoShotMultimemSt_w2_t3_witness

#axiomsClean Proofs.doubleTree_ownRank_no_syncEdge
/--
info: Trust assumptions used by Proofs.doubleTree_ownRank_no_syncEdge:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.doubleTree_ownRank_no_syncEdge

#axiomsClean Proofs.doubleTree_ownRank_dataRace
/--
info: Trust assumptions used by Proofs.doubleTree_ownRank_dataRace:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.doubleTree_ownRank_dataRace

#axiomsClean Proofs.doubleTree_ownRank_not_drf
/--
info: Trust assumptions used by Proofs.doubleTree_ownRank_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions Proofs.doubleTree_ownRank_not_drf

end VeriTile.Bench.NanoGPT.AllReduceTritonDist
