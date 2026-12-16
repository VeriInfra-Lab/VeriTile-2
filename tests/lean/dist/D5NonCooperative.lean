import bench.dist.moe.moe_reduce_ar.Proofs.NonCooperativeW4
import bench.dist.moe.moe_reduce_ar.Proofs.NonCooperativeModel
import bench.dist.moe.moe_reduce_ar.Proofs.NonCooperativeNegatives
import tests.lean.dist.FetchAddObservation
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D5 `moe_reduce_ar` Non-Cooperative Fallback (`use_cooperative=False`, `#1517` Part 8)

Zero `open private`. Exercises only public exports of:
- `bench.dist.moe.moe_reduce_ar.Proofs.NonCooperativeW4` (W1+W4 model race (`¬ DRF`, not a `#1709`
  finding): on a 1b hand transcription of the repo-local repaired slice at `use_cooperative=False`,
  a configuration the pinned host does not launch (`D5:690` passes `True`), the W1 reading of
  `ld_acquire` as a plain load makes the master's poll race with another CTA's atomic arrival on
  `grid_barrier_ptr[0]` — following from the reading, not from D5; no hardware claim — together
  with positive solo-CTA / 2-CTA W4 projection),
- `bench.dist.moe.moe_reduce_ar.Proofs.NonCooperativeModel` (separate hand-written abstract model
  `nonCoopAtomicLaunch` sitting beside the 11 unchanged signed D5 rows; it reads `ld_acquire` as a
  GPU-scope acquire atomic load (`.atomic .gpu .acquire`), which is stronger than the registered W1
  reading (W1 reads `ld_acquire` as a plain load), so its `DRF`/`ImplementsAll`/`Completes`/
  `CanCompleteFromEveryPrefix` results are conditional on that extra unregistered premise and are
  not a proof of the fallback under the registry),
- `bench.dist.moe.moe_reduce_ar.Proofs.NonCooperativeNegatives` (4 load-bearing must-fail
  negative controls). -/

namespace VeriTile.Tests.D5NonCooperative

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist (w4HighBit w4Polling)
open VeriTile.Bench.MoeReduceAR.NonCooperative
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-- Concrete `CellWrites` instance updating `cell` directly. -/
abbrev directWrites : CellWrites := putCellWrites

/-- Exterior unrelated address used to verify untouched-cell memory framing. -/
def otherAddr : Addr := ⟨.global 0, "unrelated_sentinel_buf", 0⟩

theorem otherAddr_not_written (P : Nat) : ¬ WrittenByNonCoop P otherAddr := by
  intro h
  generalize hq : otherAddr = q at h
  cases h <;> simp [otherAddr, reduceCell, topkDoneCell, gridWord, outCell] at hq

/-! ### 1. W1+W4 model race (not a `#1709` finding; `use_cooperative=False`) & solo-CTA projection -/

/-- W1+W4 model race (not a `#1709` finding; `¬ DRF`) instantiated at `P = 2`, `P = 4`, and
`P = 32` (`NUM_COMM_SM`), together with solo-CTA W4 projection and the Barrier-2 bit-31 flip. -/
theorem d5_nonCoop_compiled_w4_counterexamples :
    ¬ DRF (nonCoopSourceLaunch 2) (w4InitState 2) ∧
    ¬ DRF (nonCoopSourceLaunch 4) (w4InitState 4) ∧
    ¬ DRF (nonCoopSourceLaunch 32) (w4InitState 32) ∧
    ((2 ^ 31 ^^^ 2 ^ 32) &&& 2 ^ 31 ≠ 0) ∧
    drivePrefix (nonCoopArgs (ctaOf 0 0)) 6 arSyncNonCoop.start (w4BlockState 1 0)
      [.of .nat 0, .of .nat (2 ^ 31)] =
      some (w4BarrierEmissions ⟨0, [0]⟩ (2 ^ 31) 1) :=
  ⟨compiled_w4_not_drf_p2,
   compiled_w4_not_drf (by omega) (by decide),
   compiled_w4_not_drf (by omega) (by decide),
   bit31_flip_2pow31_to_2pow32.1,
   w4_solo_projection⟩

/-! ### 2. Positive atomic-acquire non-cooperative model: concrete `P = 2` fixture -/

/-- Asymmetric BF16-exact integer inputs for `P = 2` (entries in `[3, 12]`, outputs `20` and `40`). -/
def sampleRats2 : Fin 2 → Fin 2 → Fin 2 → Rat :=
  fun r k p => ((r.val + 1) + 3 * k.val + 5 * p.val + 2 : Nat)

noncomputable def sampleInputs2 : NonCoopInputs 2 :=
  fun r k p => (sampleRats2 r k p : ℝ)

/-- Concrete `ValidNonCoopInit` state with nonzero sentinels `99` / `77` on data buffers
and untouched exterior sentinel `73` on `otherAddr`. -/
noncomputable def sampleInit : DistState :=
  { (DistState.single default) with
    numRanks := 2
    cell := fun q =>
      if q = gemmDoneCell 0 ∨ q = gemmDoneCell 1 then .of .nat 1
      else if q = topkDoneCell 0 ∨ q = topkDoneCell 1 then .of .nat 0
      else if q = gridWord 0 ∨ q = gridWord 1 then .of .nat 0
      else if q = reduceCell 1 0 then MemCell.real 99
      else if q = outCell 0 1 then MemCell.real 77
      else if q = otherAddr then MemCell.real 73
      else .of .nat 0 }

theorem sampleInit_valid : ValidNonCoopInit sampleInit := by
  refine ⟨fun r => ?_, fun r => ?_, fun r => ?_⟩
  · fin_cases r <;> simp [sampleInit]
  · fin_cases r <;> simp [sampleInit, gemmDoneCell, topkDoneCell]
  · fin_cases r <;> simp [sampleInit, gemmDoneCell, topkDoneCell, gridWord]

/-- Full positive judgment (`ImplementsAll ∧ Completes ∧ CanCompleteFromEveryPrefix`) for `P = 2`. -/
theorem d5_nonCoop_p2_full :
    ImplementsAll (nonCoopAtomicLaunch 2 sampleInputs2 directWrites) sampleInit
      (nonCoopPost 2 sampleInputs2 sampleInit) ∧
    Completes (nonCoopAtomicLaunch 2 sampleInputs2 directWrites) sampleInit ∧
    CanCompleteFromEveryPrefix (nonCoopAtomicLaunch 2 sampleInputs2 directWrites) sampleInit :=
  nonCoopAtomic_full_judgment (by omega) (by decide) sampleInputs2 directWrites sampleInit_valid

/-- Concrete nonzero numeric readback for `P = 2` on both ranks, both columns (`20` and `40`),
`topk_done_ptr = 1`, `grid_barrier_ptr = 2^32`, and exterior sentinel `otherAddr = 73`. -/
theorem d5_nonCoop_p2_readback
    {sched : Schedule} {final : Config NonCoopPC}
    (hrun : Run (nonCoopAtomicLaunch 2 sampleInputs2 directWrites)
      ((nonCoopAtomicLaunch 2 sampleInputs2 directWrites).initial sampleInit) sched final)
    (hcomp : Complete final) :
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = MemCell.real 20 ∧
      final.mem.cell (outCell dst.val 1) = MemCell.real 40) ∧
    (∀ r : Fin 2,
      final.mem.cell (topkDoneCell r.val) = .of .nat 1 ∧
      final.mem.cell (gridWord r.val) = .of .nat (2 * w4HighBit)) ∧
    final.mem.cell otherAddr = MemCell.real 73 := by
  have hpost := nonCoopAtomic_post (by omega) (by decide) sampleInputs2 directWrites sampleInit_valid hrun hcomp
  refine ⟨fun dst => ⟨?_, ?_⟩, fun r => ⟨hpost.2.2.1 r, hpost.2.2.2.1 r⟩, ?_⟩
  · rw [hpost.1 dst ⟨0, by omega⟩, expectedNonCoopOutput_eq]
    congr 1; simp [sampleInputs2, sampleRats2]; norm_num
  · rw [hpost.1 dst ⟨1, by omega⟩, expectedNonCoopOutput_eq]
    congr 1; simp [sampleInputs2, sampleRats2]; norm_num
  · rw [hpost.2.2.2.2 otherAddr (otherAddr_not_written 2)]
    simp [sampleInit, otherAddr, gemmDoneCell, topkDoneCell, gridWord, reduceCell, outCell]

/-- Concrete software nearest-even BF16 exactness for `P = 2`. -/
theorem d5_nonCoop_p2_bf16_exact
    {sched : Schedule} {final : Config NonCoopPC}
    (hrun : Run (nonCoopAtomicLaunch 2 sampleInputs2 directWrites)
      ((nonCoopAtomicLaunch 2 sampleInputs2 directWrites).initial sampleInit) sched final)
    (hcomp : Complete final) (dst p : Fin 2) :
    let words : Fin 2 → Fin 2 → VeriTile.Bench.T05.BF16.Word :=
      fun q j => FP.round .bf16 .ieeeValue (sampleRats2 q j p) Bool.false
    ∃ z : Rat,
      (FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1))
        (FP.add .ieeeValue (words 1 0) (words 1 1))).toRat? = some z ∧
      final.mem.cell (outCell dst.val p.val) = MemCell.real (z : ℝ) := by
  refine nonCoopAtomic_bf16_exact (by omega) (by decide) sampleRats2 directWrites sampleInit_valid
    hrun hcomp dst p (fun q j => FP.round .bf16 .ieeeValue (sampleRats2 q j p) Bool.false) ?_ ?_ ?_
  · intro q j; fin_cases q <;> fin_cases j <;> fin_cases p <;> decide +kernel
  · intro q b; fin_cases q <;> fin_cases p <;> cases b <;> decide +kernel
  · intro b; fin_cases p <;> cases b <;> decide +kernel

/-! ### 3. Positive atomic-acquire non-cooperative model: concrete `P = 4` fixture -/

/-- Asymmetric BF16-exact integer inputs for `P = 4` (outputs `14, 34, 54, 74`). -/
def sampleRats4 : Fin 2 → Fin 2 → Fin 4 → Rat :=
  fun r k p => ((r.val + 1) + 2 * k.val + 5 * p.val + 1 : Nat)

noncomputable def sampleInputs4 : NonCoopInputs 4 :=
  fun r k p => (sampleRats4 r k p : ℝ)

/-- Full positive judgment (`ImplementsAll ∧ Completes ∧ CanCompleteFromEveryPrefix`) for `P = 4`. -/
theorem d5_nonCoop_p4_full :
    ImplementsAll (nonCoopAtomicLaunch 4 sampleInputs4 directWrites) sampleInit
      (nonCoopPost 4 sampleInputs4 sampleInit) ∧
    Completes (nonCoopAtomicLaunch 4 sampleInputs4 directWrites) sampleInit ∧
    CanCompleteFromEveryPrefix (nonCoopAtomicLaunch 4 sampleInputs4 directWrites) sampleInit :=
  nonCoopAtomic_full_judgment (by omega) (by decide) sampleInputs4 directWrites sampleInit_valid

/-- Concrete nonzero numeric readback for `P = 4` across all 4 columns (`14, 34, 54, 74`) on both
ranks, `topk_done_ptr = 1`, `grid_barrier_ptr = 2^32`, and exterior sentinel `otherAddr = 73`. -/
theorem d5_nonCoop_p4_readback
    {sched : Schedule} {final : Config NonCoopPC}
    (hrun : Run (nonCoopAtomicLaunch 4 sampleInputs4 directWrites)
      ((nonCoopAtomicLaunch 4 sampleInputs4 directWrites).initial sampleInit) sched final)
    (hcomp : Complete final) :
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = MemCell.real 14 ∧
      final.mem.cell (outCell dst.val 1) = MemCell.real 34 ∧
      final.mem.cell (outCell dst.val 2) = MemCell.real 54 ∧
      final.mem.cell (outCell dst.val 3) = MemCell.real 74) ∧
    (∀ r : Fin 2,
      final.mem.cell (topkDoneCell r.val) = .of .nat 1 ∧
      final.mem.cell (gridWord r.val) = .of .nat (2 * w4HighBit)) ∧
    final.mem.cell otherAddr = MemCell.real 73 := by
  have hpost := nonCoopAtomic_post (by omega) (by decide) sampleInputs4 directWrites sampleInit_valid hrun hcomp
  refine ⟨fun dst => ⟨?_, ?_, ?_, ?_⟩, fun r => ⟨hpost.2.2.1 r, hpost.2.2.2.1 r⟩, ?_⟩
  · rw [hpost.1 dst ⟨0, by omega⟩, expectedNonCoopOutput_eq]
    congr 1; simp [sampleInputs4, sampleRats4]; norm_num
  · rw [hpost.1 dst ⟨1, by omega⟩, expectedNonCoopOutput_eq]
    congr 1; simp [sampleInputs4, sampleRats4]; norm_num
  · rw [hpost.1 dst ⟨2, by omega⟩, expectedNonCoopOutput_eq]
    congr 1; simp [sampleInputs4, sampleRats4]; norm_num
  · rw [hpost.1 dst ⟨3, by omega⟩, expectedNonCoopOutput_eq]
    congr 1; simp [sampleInputs4, sampleRats4]; norm_num
  · rw [hpost.2.2.2.2 otherAddr (otherAddr_not_written 4)]
    simp [sampleInit, otherAddr, gemmDoneCell, topkDoneCell, gridWord, reduceCell, outCell]

/-- Concrete software nearest-even BF16 exactness for `P = 4`. -/
theorem d5_nonCoop_p4_bf16_exact
    {sched : Schedule} {final : Config NonCoopPC}
    (hrun : Run (nonCoopAtomicLaunch 4 sampleInputs4 directWrites)
      ((nonCoopAtomicLaunch 4 sampleInputs4 directWrites).initial sampleInit) sched final)
    (hcomp : Complete final) (dst : Fin 2) (p : Fin 4) :
    let words : Fin 2 → Fin 2 → VeriTile.Bench.T05.BF16.Word :=
      fun q j => FP.round .bf16 .ieeeValue (sampleRats4 q j p) Bool.false
    ∃ z : Rat,
      (FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1))
        (FP.add .ieeeValue (words 1 0) (words 1 1))).toRat? = some z ∧
      final.mem.cell (outCell dst.val p.val) = MemCell.real (z : ℝ) := by
  refine nonCoopAtomic_bf16_exact (by omega) (by decide) sampleRats4 directWrites sampleInit_valid
    hrun hcomp dst p (fun q j => FP.round .bf16 .ieeeValue (sampleRats4 q j p) Bool.false) ?_ ?_ ?_
  · intro q j; fin_cases q <;> fin_cases j <;> fin_cases p <;> decide +kernel
  · intro q b; fin_cases q <;> fin_cases p <;> cases b <;> decide +kernel
  · intro b; fin_cases p <;> cases b <;> decide +kernel

/-! ### 4. Concrete instantiations of all 4 load-bearing must-fail negative controls -/

/-- Corrupted initial state identical to `sampleInit` except `grid_barrier_ptr[0] = 2^31 - 1`. -/
noncomputable def corruptedInit : DistState :=
  { sampleInit with
    cell := fun q => if q = gridWord 0 then .of .nat (w4HighBit - 1) else sampleInit.cell q }

theorem corruptedInit_ok : CorruptedGridBarInit corruptedInit := by
  refine ⟨fun r => ?_, fun r => ?_, ?_, ?_⟩
  · fin_cases r <;> simp [corruptedInit, sampleInit, gemmDoneCell, gridWord]
  · fin_cases r <;> simp [corruptedInit, sampleInit, gemmDoneCell, topkDoneCell, gridWord]
  · simp [corruptedInit]
  · simp [corruptedInit, sampleInit, gemmDoneCell, topkDoneCell, gridWord]

/-- All 4 load-bearing must-fail negative controls instantiated at `P = 2` on `sampleInit` /
`corruptedInit`. -/
theorem d5_nonCoop_p2_negatives :
    ¬ DRF (nonCoopLaunch 2 { pollMode := .plain, withPreBarrier := Bool.true } sampleInputs2 directWrites) sampleInit ∧
    ¬ DRF (nonCoopLaunch 2 { pollMode := .atomic .gpu .acquire, withPreBarrier := Bool.false } sampleInputs2 directWrites) sampleInit ∧
    ¬ DRF (nonCoopLaunch 2 { pollMode := .atomic .gpu .relaxed, withPreBarrier := Bool.true } sampleInputs2 directWrites) sampleInit ∧
    ¬ DRF (nonCoopAtomicLaunch 2 sampleInputs2 directWrites) corruptedInit :=
  ⟨plain_poll_not_drf (by omega) (by decide) sampleInputs2 directWrites sampleInit_valid,
   no_pre_barrier_not_drf (by omega) (by decide) sampleInputs2 directWrites sampleInit_valid,
   relaxed_poll_not_drf (by omega) (by decide) sampleInputs2 directWrites sampleInit_valid,
   corrupted_barrier_init_not_drf (by omega) (by decide) sampleInputs2 directWrites corruptedInit_ok⟩

/-- All 4 load-bearing must-fail negative controls instantiated at `P = 4` on `sampleInit` /
`corruptedInit`. -/
theorem d5_nonCoop_p4_negatives :
    ¬ DRF (nonCoopLaunch 4 { pollMode := .plain, withPreBarrier := Bool.true } sampleInputs4 directWrites) sampleInit ∧
    ¬ DRF (nonCoopLaunch 4 { pollMode := .atomic .gpu .acquire, withPreBarrier := Bool.false } sampleInputs4 directWrites) sampleInit ∧
    ¬ DRF (nonCoopLaunch 4 { pollMode := .atomic .gpu .relaxed, withPreBarrier := Bool.true } sampleInputs4 directWrites) sampleInit ∧
    ¬ DRF (nonCoopAtomicLaunch 4 sampleInputs4 directWrites) corruptedInit :=
  ⟨plain_poll_not_drf (by omega) (by decide) sampleInputs4 directWrites sampleInit_valid,
   no_pre_barrier_not_drf (by omega) (by decide) sampleInputs4 directWrites sampleInit_valid,
   relaxed_poll_not_drf (by omega) (by decide) sampleInputs4 directWrites sampleInit_valid,
   corrupted_barrier_init_not_drf (by omega) (by decide) sampleInputs4 directWrites corruptedInit_ok⟩

/-! ### Axiom and trust-assumption pins (100% of client theorems) -/

#axiomsClean d5_nonCoop_compiled_w4_counterexamples
#axiomsClean d5_nonCoop_p2_full
#axiomsClean d5_nonCoop_p2_readback
#axiomsClean d5_nonCoop_p2_bf16_exact
#axiomsClean d5_nonCoop_p4_full
#axiomsClean d5_nonCoop_p4_readback
#axiomsClean d5_nonCoop_p4_bf16_exact
#axiomsClean d5_nonCoop_p2_negatives
#axiomsClean d5_nonCoop_p4_negatives

/--
info: Trust assumptions used by d5_nonCoop_compiled_w4_counterexamples:
  none
-/
#guard_msgs in #print_trust_assumptions d5_nonCoop_compiled_w4_counterexamples
/--
info: Trust assumptions used by d5_nonCoop_p2_full:
  none
-/
#guard_msgs in #print_trust_assumptions d5_nonCoop_p2_full
/--
info: Trust assumptions used by d5_nonCoop_p2_readback:
  none
-/
#guard_msgs in #print_trust_assumptions d5_nonCoop_p2_readback
/--
info: Trust assumptions used by d5_nonCoop_p2_bf16_exact:
  none
-/
#guard_msgs in #print_trust_assumptions d5_nonCoop_p2_bf16_exact
/--
info: Trust assumptions used by d5_nonCoop_p4_full:
  none
-/
#guard_msgs in #print_trust_assumptions d5_nonCoop_p4_full
/--
info: Trust assumptions used by d5_nonCoop_p4_readback:
  none
-/
#guard_msgs in #print_trust_assumptions d5_nonCoop_p4_readback
/--
info: Trust assumptions used by d5_nonCoop_p4_bf16_exact:
  none
-/
#guard_msgs in #print_trust_assumptions d5_nonCoop_p4_bf16_exact
/--
info: Trust assumptions used by d5_nonCoop_p2_negatives:
  none
-/
#guard_msgs in #print_trust_assumptions d5_nonCoop_p2_negatives
/--
info: Trust assumptions used by d5_nonCoop_p4_negatives:
  none
-/
#guard_msgs in #print_trust_assumptions d5_nonCoop_p4_negatives

end VeriTile.Tests.D5NonCooperative
