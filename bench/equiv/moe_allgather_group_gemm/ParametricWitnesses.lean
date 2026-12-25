import bench.equiv.moe_allgather_group_gemm.ParametricEquiv

/-!
# Named witnesses for the TileScale D6 bridge and negative controls (#2601)

UNSIGNED. This file adds witness theorems only; it changes no existing statement or definition.
Each theorem below is the named instance `scripts/check_frozen_witnesses.py` needs for one
candidate row of the TileScale D6 sign package:

- `parametric_fixture2_matches_kernels_launch` (W = 2 bridge to `Kernels.launch`);
- `neg_droppedWait_not_drf`, `neg_relaxedSignal_not_drf`, `neg_nonSymmetric_fault`
  (symbolic negatives, instantiated on `fixture2Params` (W = 2) and `fixture3Params` (W = 3));
- `neg_droppedWait_stale_output`, `neg_wrongExpert_mismatch` (closed W = 2 negatives);
- `parametric_droppedWait_not_equiv` (equivalence-layer negative, under A20 as the row itself).

Every negative witness pairs the broken configuration with the repaired one on the same input,
so the refutation is not explained by a degenerate input.
-/

namespace VeriTile.Bench.TileScale.GroupGemm.ParametricWitnesses

open VeriTile VeriTile.Equiv VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeAGGroupGemm
open VeriTile.Bench.TileScale.GroupGemm.Parametric
open VeriTile.Bench.TileScale.GroupGemm.ParametricEquiv

/-- UNSIGNED. Witness for `parametric_fixture2_matches_kernels_launch`: one complete run of each
two-rank launch exists, and on those runs both compute `Y = [7, 10, 12, 19]` (exact reals in
`.fp16` cells on the parametric side, `.nat` cells on `Kernels.launch`), and both `Ready` flags are
1 on the parametric side and equal to the `Kernels.launch` flags. -/
theorem witness_fixture2_matches_kernels_launch :
    let lp := parametricLaunch fixture2Params repairedCfg stdCells
    let lk := VeriTile.Bench.TileScale.GroupGemm.launch Bool.true Bool.false
    ∃ csp fp csk fk,
      Run lp (lp.initial fixture2Init) csp fp ∧ Complete fp ∧
      Run lk (lk.initial VeriTile.Bench.TileScale.GroupGemm.common) csk fk ∧ Complete fk ∧
      fp.mem.cell (yAddr 0 0) = MemCell.of .fp16 (some 7) ∧
      fk.mem.cell (yAddr 0 0) = MemCell.of .nat 7 ∧
      fp.mem.cell (yAddr 0 1) = MemCell.of .fp16 (some 10) ∧
      fk.mem.cell (yAddr 0 1) = MemCell.of .nat 10 ∧
      fp.mem.cell (yAddr 1 0) = MemCell.of .fp16 (some 12) ∧
      fk.mem.cell (yAddr 1 0) = MemCell.of .nat 12 ∧
      fp.mem.cell (yAddr 1 1) = MemCell.of .fp16 (some 19) ∧
      fk.mem.cell (yAddr 1 1) = MemCell.of .nat 19 ∧
      fp.mem.cell (readyAddr 0 1) = MemCell.of .nat 1 ∧
      fp.mem.cell (readyAddr 0 1) = fk.mem.cell (readyAddr 0 1) ∧
      fp.mem.cell (readyAddr 1 0) = MemCell.of .nat 1 ∧
      fp.mem.cell (readyAddr 1 0) = fk.mem.cell (readyAddr 1 0) := by
  intro lp lk
  obtain ⟨⟨csp, fp, hrp, hcp⟩, ⟨csk, fk, hrk, hck⟩, hall⟩ := parametric_fixture2_matches_kernels_launch
  obtain ⟨⟨h00p, h00k⟩, ⟨h01p, h01k⟩, ⟨h10p, h10k⟩, ⟨h11p, h11k⟩, ⟨hr01, hr01k⟩, ⟨hr10, hr10k⟩⟩ :=
    hall csp fp csk fk hrp hcp hrk hck
  exact ⟨csp, fp, csk, fk, hrp, hcp, hrk, hck, h00p, h00k, h01p, h01k, h10p, h10k, h11p, h11k,
    hr01, hr01k, hr10, hr10k⟩

/-- UNSIGNED. Witness for `neg_droppedWait_not_drf` at W = 2 and W = 3: on the fixture inputs the
repaired launch is DRF and the launch with peer waits dropped is not. -/
theorem witness_droppedWait_not_drf :
    DRF (parametricLaunch fixture2Params repairedCfg stdCells) fixture2Init ∧
    ¬ DRF (parametricLaunch fixture2Params { repairedCfg with dropWait := Bool.true } stdCells) fixture2Init ∧
    DRF (parametricLaunch fixture3Params repairedCfg stdCells) fixture3Init ∧
    ¬ DRF (parametricLaunch fixture3Params { repairedCfg with dropWait := Bool.true } stdCells) fixture3Init :=
  ⟨parametricLaunch_drf _ _ _ fixture2Init_fresh,
   neg_droppedWait_not_drf fixture2Params (by decide) stdCells fixture2Init,
   parametricLaunch_drf _ _ _ fixture3Init_fresh,
   neg_droppedWait_not_drf fixture3Params (by decide) stdCells fixture3Init⟩

/-- UNSIGNED. Witness for `neg_relaxedSignal_not_drf` at W = 2 and W = 3: on the fixture inputs the
repaired launch (release signal) is DRF and the relaxed-signal launch is not. -/
theorem witness_relaxedSignal_not_drf :
    DRF (parametricLaunch fixture2Params repairedCfg stdCells) fixture2Init ∧
    ¬ DRF (parametricLaunch fixture2Params { repairedCfg with signalOrder := .relaxed } stdCells)
      fixture2Init ∧
    DRF (parametricLaunch fixture3Params repairedCfg stdCells) fixture3Init ∧
    ¬ DRF (parametricLaunch fixture3Params { repairedCfg with signalOrder := .relaxed } stdCells)
      fixture3Init :=
  ⟨parametricLaunch_drf _ _ _ fixture2Init_fresh,
   neg_relaxedSignal_not_drf fixture2Params (by decide) stdCells fixture2Init,
   parametricLaunch_drf _ _ _ fixture3Init_fresh,
   neg_relaxedSignal_not_drf fixture3Params (by decide) stdCells fixture3Init⟩

/-- UNSIGNED. Witness for `neg_nonSymmetric_fault` at W = 2 and W = 3: on the fixture inputs the
repaired launch is `Safe`; with a non-symmetric heap some run reaches a fault and the launch is
not `Safe`. -/
theorem witness_nonSymmetric_fault :
    Safe (parametricLaunch fixture2Params repairedCfg stdCells) fixture2Init ∧
    (∃ cs c, Run (parametricLaunch fixture2Params { repairedCfg with symmHeap := Bool.false } stdCells)
        ((parametricLaunch fixture2Params { repairedCfg with symmHeap := Bool.false } stdCells).initial
          fixture2Init) cs c ∧
      Fault (parametricLaunch fixture2Params { repairedCfg with symmHeap := Bool.false } stdCells) c) ∧
    ¬ Safe (parametricLaunch fixture2Params { repairedCfg with symmHeap := Bool.false } stdCells)
      fixture2Init ∧
    Safe (parametricLaunch fixture3Params repairedCfg stdCells) fixture3Init ∧
    (∃ cs c, Run (parametricLaunch fixture3Params { repairedCfg with symmHeap := Bool.false } stdCells)
        ((parametricLaunch fixture3Params { repairedCfg with symmHeap := Bool.false } stdCells).initial
          fixture3Init) cs c ∧
      Fault (parametricLaunch fixture3Params { repairedCfg with symmHeap := Bool.false } stdCells) c) ∧
    ¬ Safe (parametricLaunch fixture3Params { repairedCfg with symmHeap := Bool.false } stdCells)
      fixture3Init :=
  have h2 := neg_nonSymmetric_fault fixture2Params (by decide) stdCells fixture2Init
  have h3 := neg_nonSymmetric_fault fixture3Params (by decide) stdCells fixture3Init
  ⟨parametricLaunch_safe _ _ _ fixture2Init_fresh, h2.1, h2.2,
   parametricLaunch_safe _ _ _ fixture3Init_fresh, h3.1, h3.2⟩

/-- UNSIGNED. Witness for `neg_droppedWait_stale_output`: on the W = 2 fixture every complete
repaired run writes `Y[0, 1] = 10`, while some complete dropped-wait run leaves the stale
`Y[0, 1] = 0`, which is not 10. -/
theorem witness_droppedWait_stale_output :
    let good := parametricLaunch fixture2Params repairedCfg stdCells
    let bad := parametricLaunch fixture2Params { repairedCfg with dropWait := Bool.true } stdCells
    (∀ cs f, Run good (good.initial fixture2Init) cs f → Complete f →
      f.mem.cell (yAddr 0 1) = MemCell.of .fp16 (some 10)) ∧
    (∃ cs f, Run bad (bad.initial fixture2Init) cs f ∧ Complete f ∧
      f.mem.cell (yAddr 0 1) = MemCell.of .fp16 (some 0) ∧
      f.mem.cell (yAddr 0 1) ≠ MemCell.of .fp16 (some 10)) := by
  intro good bad
  exact ⟨fun cs f hrun hdone => (witness_2rank_fixture.2.2.2 cs f hrun hdone).2.1,
    neg_droppedWait_stale_output⟩

/-- UNSIGNED. Witness for `neg_wrongExpert_mismatch`: on the W = 2 fixture both the correct and the
swapped routing launches complete, and some complete run of each writes `Y[0, 0] = 7` (correct)
and `Y[0, 0] = 4` (swapped), which differ. -/
theorem witness_wrongExpert_mismatch :
    let good := parametricLaunch fixture2Params repairedCfg stdCells
    let swapped := parametricLaunch fixture2SwappedParams repairedCfg stdCells
    Completes good fixture2Init ∧ Completes swapped fixture2Init ∧
    (∃ cs₁ f₁ cs₂ f₂, Run good (good.initial fixture2Init) cs₁ f₁ ∧ Complete f₁ ∧
      Run swapped (swapped.initial fixture2Init) cs₂ f₂ ∧ Complete f₂ ∧
      f₁.mem.cell (yAddr 0 0) = MemCell.of .fp16 (some 7) ∧
      f₂.mem.cell (yAddr 0 0) = MemCell.of .fp16 (some 4) ∧
      f₁.mem.cell (yAddr 0 0) ≠ f₂.mem.cell (yAddr 0 0)) := by
  intro good swapped
  exact ⟨parametricLaunch_completes _ _ _ fixture2Init_fresh,
    parametricLaunch_completes _ _ _ fixture2Init_fresh, neg_wrongExpert_mismatch⟩

/-- UNSIGNED. Witness for `parametric_droppedWait_not_equiv`, under the same registered A20
premise the row carries: on rank 0 of the shared W = 2 state the repaired TileScale launch is
`DistEquiv` and `DistCrossFrontendEquiv` to the signed D6 consumer, and the dropped-wait launch
is neither. -/
theorem witness_droppedWait_not_equiv (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let badCfg : LaunchCfg := { repairedCfg with dropWait := Bool.true }
    let r0 : Fin fixture2Params.W := ⟨0, by decide⟩
    DistEquiv (spec2 0).toLaunch (parametricLaunch fixture2Params repairedCfg stdCells)
        sharedInit2 (observeRankOutput fixture2Params r0) ∧
    DistCrossFrontendEquiv tritonDistD6Projection tileScaleD6Projection
        (spec2 0) ⟨fixture2Params, r0, repairedCfg, stdCells⟩ sharedInit2 ∧
    ¬ DistEquiv (spec2 0).toLaunch (parametricLaunch fixture2Params badCfg stdCells)
        sharedInit2 (observeRankOutput fixture2Params r0) ∧
    ¬ DistCrossFrontendEquiv tritonDistD6Projection tileScaleD6Projection
        (spec2 0) ⟨fixture2Params, r0, badCfg, stdCells⟩ sharedInit2 := by
  intro badCfg r0
  obtain ⟨_, _, _, _, hDE, hCF⟩ := equiv_witness_2rank 0 gsrc
  obtain ⟨hNDE, hNCF⟩ := parametric_droppedWait_not_equiv gsrc
  exact ⟨hDE, hCF, hNDE, hNCF⟩

#axiomsClean witness_fixture2_matches_kernels_launch
#axiomsClean witness_droppedWait_not_drf
#axiomsClean witness_relaxedSignal_not_drf
#axiomsClean witness_nonSymmetric_fault
#axiomsClean witness_droppedWait_stale_output
#axiomsClean witness_wrongExpert_mismatch
#axiomsClean witness_droppedWait_not_equiv

/--
info: Trust assumptions used by witness_fixture2_matches_kernels_launch:
  none
-/
#guard_msgs in #print_trust_assumptions witness_fixture2_matches_kernels_launch

/--
info: Trust assumptions used by witness_droppedWait_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions witness_droppedWait_not_drf

/--
info: Trust assumptions used by witness_relaxedSignal_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions witness_relaxedSignal_not_drf

/--
info: Trust assumptions used by witness_nonSymmetric_fault:
  none
-/
#guard_msgs in #print_trust_assumptions witness_nonSymmetric_fault

/--
info: Trust assumptions used by witness_droppedWait_not_equiv:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in #print_trust_assumptions witness_droppedWait_not_equiv

end VeriTile.Bench.TileScale.GroupGemm.ParametricWitnesses
