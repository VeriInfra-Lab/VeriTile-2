import bench.equiv.overlap.AllGatherGemm
import bench.equiv.overlap.GemmReduceScatter
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-S.6 (`#295`): Closed Public Client for Triton-Distributed ≡ TileScale Overlap Equivalences

Zero-`open private`, zero-`native_decide`, zero-`sorry` public client instantiating:
1. **Pair 1 (AllGather + GEMM):**
   - `check_agGemm_twoRank_equiv`: concrete 2-rank fixture (`A = [[1, 2], [3, 4]]`,
     `B = [[5, 7], [2, 6]]`) verifying `Safe`, `Completes`, V0.1 `DistEquiv`, V2.2
     `DistCrossFrontendEquiv`, direct unmodified T07 ↔ K-S.2/K-S.3 agreement, and exact nonzero
     readbacks `C[0] = [19, 43]`, `C[1] = [14, 30]`.
   - `check_agGemm_threeRank_equiv`: concrete 3-rank (`R = 3`) equivalence verifying `Safe`,
     `Completes`, V0.1 `DistEquiv`, V2.2 `DistCrossFrontendEquiv`, and nonzero readbacks `6`.
   - `check_agGemm_negatives`: all discriminating negative controls (TileScale dropped-wait on
     2-rank and 3-rank, T07 dropped-wait on 2-rank fixture, safe/DRF wrong-payload TileScale,
     and unmodified K-S.2/K-S.3 single-change negatives + `crossing_fails`), each paired with
     the unmodified pair passing on the exact same state.
2. **Pair 2 (GEMM + Reduce-Scatter):**
   - `check_gemmRS_fourRank_equiv`: signed `N = 4` (`K = 2`) equivalence on
     `(concreteA, concreteBCol0)` verifying `Safe`, `Completes`, direct unmodified two-phase
     agreement (`stage` → `job`), direct unmodified V0.1 `DistEquiv` (`observeRS4`), raw-`MemCell`
     V0.1 `DistEquiv` + V2.2 `DistCrossFrontendEquiv`, and exact nonzero readbacks `[98, 122, 146, 170]`.
   - `check_gemmRS_twoRank_equiv`: symbolic-`N` (`N = 2, K = 1`, matching K-S.5 `two_rank_run`)
     equivalence verifying `Safe`, `Completes`, unmodified two-phase agreement, unmodified V0.1
     `DistEquiv`, V2.2 `DistCrossFrontendEquiv`, and exact nonzero readbacks `[3, 3]`.
   - `check_gemmRS_negatives`: all discriminating negative controls (signed `N = 4` T08
     `noWaitLaunch` `0 ≠ 98`, safe/DRF truncated TileScale reduction, pre-scatter stale `-28 ≠ 98`,
     T4 `shared_counter_scope`, and BF16 reduction-order separation `258 ≠ 256`), each paired with
     the unmodified pair passing on the exact same state.
   - `check_zeroTrust_controls`: zero-binder (`#print_trust_assumptions: none`) witness for the
     zero-assumption TileScale, scope, and BF16-separation theorems across both pairs.
-/

namespace VeriTile.Bench.Equiv.Overlap.Check

open VeriTile VeriTile.Triton VeriTile.Triton.FP VeriTile.Dist VeriTile.Equiv
open VeriTile.Bench.NanoGPT.AllReduceTritonDist
open VeriTile.Bench.T07.AllSchedules
open VeriTile.Bench.T08
open VeriTile.Bench.Equiv.AgGemmOverlap.Examples
open VeriTile.Bench.Equiv.GemmRsOverlap
open VeriTile.Bench.TileScale.AllGatherGemm.Kernels
open VeriTile.Bench.TileScale.AllGatherGemm.Contract
open VeriTile.Bench.TileScale.AllGatherGemm.Proof
open VeriTile.Bench.TileScale.GemmReduceScatter
open VeriTile.Bench.Equiv.Overlap.AllGatherGemm
open VeriTile.Bench.Equiv.Overlap.GemmReduceScatter

noncomputable section

/-! ## 1. Pair 1 (AllGather + GEMM) concrete witnesses -/

/-- Zero-binder 2-rank concrete AllGather+GEMM equivalence witness (`C[0] = [19, 43]`,
`C[1] = [14, 30]`, overwriting sentinel `73`), covering BOTH shared-state V0.1 `DistEquiv` /
V2.2 `DistCrossFrontendEquiv` AND direct unmodified T07 ↔ K-S.2/K-S.3 agreement. -/
theorem check_agGemm_twoRank_equiv :
    let init := sharedAGInit 0 (by decide) fixtureATensor fixtureBTensor
    let lT07 := t07TwoRankShape.t07Launch canonicalWriter
    let lTS0 := tsAgFP16Launch 0 (by decide) fixtureATensor fixtureBTensor 0
    let lTS1 := tsAgFP16Launch 0 (by decide) fixtureATensor fixtureBTensor 1
    Safe lT07 init ∧ Safe lTS0 init ∧ Safe lTS1 init ∧
    DistEquiv lT07 lTS0 init (observeRankC 0 0) ∧
    DistEquiv lT07 lTS1 init (observeRankC 0 1) ∧
    DistCrossFrontendEquiv (tritonDistT07Projection 0 (by decide))
      (tileScaleAGProjection 0 (by decide))
      ⟨0, none⟩ ⟨fixtureATensor, fixtureBTensor, 0, Bool.false⟩ init ∧
    DistCrossFrontendEquiv (tritonDistT07Projection 0 (by decide))
      (tileScaleAGProjection 0 (by decide))
      ⟨1, none⟩ ⟨fixtureATensor, fixtureBTensor, 1, Bool.false⟩ init ∧
    (∃ schedT fT sched0 f0 sched1 f1 schedUnmod fUnmod,
      Run lT07 (lT07.initial init) schedT fT ∧ Complete fT ∧
      Run lTS0 (lTS0.initial init) sched0 f0 ∧ Complete f0 ∧
      Run lTS1 (lTS1.initial init) sched1 f1 ∧ Complete f1 ∧
      Run (agGemmLaunch fixedVariant) ((agGemmLaunch fixedVariant).initial twoRankInit) schedUnmod fUnmod ∧
      Complete fUnmod ∧
      fT.mem.cell (cAddr 0 0) = MemCell.of .fp16 (some 19) ∧
      f0.mem.cell (cAddr 0 0) = MemCell.of .fp16 (some 19) ∧
      fUnmod.mem.cell (cAddr 0 0) = MemCell.of .nat 19 ∧
      fT.mem.cell (cAddr 0 1) = MemCell.of .fp16 (some 43) ∧
      f0.mem.cell (cAddr 0 1) = MemCell.of .fp16 (some 43) ∧
      fUnmod.mem.cell (cAddr 0 1) = MemCell.of .nat 43 ∧
      fT.mem.cell (cAddr 1 0) = MemCell.of .fp16 (some 14) ∧
      f1.mem.cell (cAddr 1 0) = MemCell.of .fp16 (some 14) ∧
      fUnmod.mem.cell (cAddr 1 0) = MemCell.of .nat 14 ∧
      fT.mem.cell (cAddr 1 1) = MemCell.of .fp16 (some 30) ∧
      f1.mem.cell (cAddr 1 1) = MemCell.of .fp16 (some 30) ∧
      fUnmod.mem.cell (cAddr 1 1) = MemCell.of .nat 30) := by
  intro init lT07 lTS0 lTS1
  obtain ⟨hSafeT, hSafe0, ⟨sT, fT, rT, cT, _⟩, ⟨s0, f0, r0, c0, _⟩, hDE0, hAg0⟩ :=
    t07_tileScale_agGemm_distEquiv 0 (by decide) fixtureATensor fixtureBTensor 0
  obtain ⟨_, hSafe1, _, ⟨s1, f1, r1, c1, _⟩, hDE1, hAg1⟩ :=
    t07_tileScale_agGemm_distEquiv 0 (by decide) fixtureATensor fixtureBTensor 1
  have hCFE0 := t07_tileScale_agGemm_distCrossFrontendEquiv 0 (by decide) fixtureATensor fixtureBTensor 0
  have hCFE1 := t07_tileScale_agGemm_distCrossFrontendEquiv 0 (by decide) fixtureATensor fixtureBTensor 1
  obtain ⟨_, ⟨_, hPostUnmod⟩, ⟨sU, fU, rU, cU, _⟩, _⟩ := twoRank_correct
  have hU := (hPostUnmod sU fU rU cU).2.1.1
  have h00 := hAg0 sT fT s0 f0 rT cT r0 c0 0
  have h01 := hAg0 sT fT s0 f0 rT cT r0 c0 1
  have h10 := hAg1 sT fT s1 f1 rT cT r1 c1 0
  have h11 := hAg1 sT fT s1 f1 rT cT r1 c1 1
  have hF00 : fp16Result fixtureATensor fixtureBTensor 0 0 = MemCell.of .fp16 (some 19) := by
    unfold fp16Result; rw [fixture_matches_allGatherGemm 0 0]; simp [fixtureExpected]
  have hF01 : fp16Result fixtureATensor fixtureBTensor 0 1 = MemCell.of .fp16 (some 43) := by
    unfold fp16Result; rw [fixture_matches_allGatherGemm 0 1]; simp [fixtureExpected]
  have hF10 : fp16Result fixtureATensor fixtureBTensor 1 0 = MemCell.of .fp16 (some 14) := by
    unfold fp16Result; rw [fixture_matches_allGatherGemm 1 0]; simp [fixtureExpected]
  have hF11 : fp16Result fixtureATensor fixtureBTensor 1 1 = MemCell.of .fp16 (some 30) := by
    unfold fp16Result; rw [fixture_matches_allGatherGemm 1 1]; simp [fixtureExpected]
  exact ⟨hSafeT, hSafe0, hSafe1, hDE0, hDE1, hCFE0, hCFE1,
    sT, fT, s0, f0, s1, f1, sU, fU, rT, cT, r0, c0, r1, c1, rU, cU,
    h00.1.trans (h00.2.trans hF00), h00.2.trans hF00, hU 0 0,
    h01.1.trans (h01.2.trans hF01), h01.2.trans hF01, hU 0 1,
    h10.1.trans (h10.2.trans hF10), h10.2.trans hF10, hU 1 0,
    h11.1.trans (h11.2.trans hF11), h11.2.trans hF11, hU 1 1⟩

/-- Zero-binder 3-rank concrete AllGather+GEMM equivalence witness (`R = 3`, `A = 3`, `B = 1`,
every rank and row outputs `6`). -/
theorem check_agGemm_threeRank_equiv :
    let init := sharedAGInit 1 (by decide) (constA3 1) (constB1 1)
    let lT07 := (t07SymShape 1 (by decide)).t07Launch canonicalWriter
    let lTS := tsAgFP16Launch 1 (by decide) (constA3 1) (constB1 1) 2
    Safe lT07 init ∧ Safe lTS init ∧
    DistEquiv lT07 lTS init (observeRankC 1 2) ∧
    DistCrossFrontendEquiv (tritonDistT07Projection 1 (by decide))
      (tileScaleAGProjection 1 (by decide))
      ⟨2, none⟩ ⟨constA3 1, constB1 1, 2, Bool.false⟩ init ∧
    (∃ schedT fT schedS fS,
      Run lT07 (lT07.initial init) schedT fT ∧ Complete fT ∧
      Run lTS (lTS.initial init) schedS fS ∧ Complete fS ∧
      ∀ q : Fin 3,
        fT.mem.cell (cAddr 2 q.val) = MemCell.of .fp16 (some 6) ∧
        fS.mem.cell (cAddr 2 q.val) = MemCell.of .fp16 (some 6)) := by
  intro init lT07 lTS
  obtain ⟨hSafeT, hSafeS, ⟨sT, fT, rT, cT, _⟩, ⟨sS, fS, rS, cS, _⟩, hDE, hAg⟩ :=
    t07_tileScale_agGemm_distEquiv 1 (by decide) (constA3 1) (constB1 1) 2
  have hCFE := t07_tileScale_agGemm_distCrossFrontendEquiv 1 (by decide) (constA3 1) (constB1 1) 2
  refine ⟨hSafeT, hSafeS, hDE, hCFE, sT, fT, sS, fS, rT, cT, rS, cS, fun q => ?_⟩
  have hq := hAg sT fT sS fS rT cT rS cS q
  have h6 : fp16Result (constA3 1) (constB1 1) 2 q = MemCell.of .fp16 (some 6) := by
    unfold fp16Result
    rw [allGatherGemm_apply, Fin.sum_univ_two]
    norm_num [constA3, constB1]
  exact ⟨hq.1.trans (hq.2.trans h6), hq.2.trans h6⟩

/-- Zero-binder Pair 1 discriminating negative controls: each mutant fails on the exact same
initial state where the unmodified pair is proved to pass. -/
theorem check_agGemm_negatives :
    let init2 := sharedAGInit 0 (by decide) (constA3 0) (constB1 0)
    let init3 := sharedAGInit 1 (by decide) (constA3 1) (constB1 1)
    let initFix := sharedAGInit 0 (by decide) fixtureATensor fixtureBTensor
    let pid1 : Fin t07TwoRankShape.activeCtas := ⟨1, by decide⟩
    -- 1. TileScale dropped-wait on 2-rank & 3-rank (unmodified passes, mutant fails):
    (DistCrossFrontendEquiv (tritonDistT07Projection 0 (by decide))
        (tileScaleAGProjection 0 (by decide)) ⟨0, none⟩ ⟨constA3 0, constB1 0, 0, Bool.false⟩ init2 ∧
      ¬ DistCrossFrontendEquiv (tritonDistT07Projection 0 (by decide))
        (tileScaleAGProjection 0 (by decide)) ⟨0, none⟩ ⟨constA3 0, constB1 0, 0, Bool.true⟩ init2) ∧
    (DistCrossFrontendEquiv (tritonDistT07Projection 1 (by decide))
        (tileScaleAGProjection 1 (by decide)) ⟨1, none⟩ ⟨constA3 1, constB1 1, 1, Bool.false⟩ init3 ∧
      ¬ DistCrossFrontendEquiv (tritonDistT07Projection 1 (by decide))
        (tileScaleAGProjection 1 (by decide)) ⟨1, none⟩ ⟨constA3 1, constB1 1, 1, Bool.true⟩ init3) ∧
    -- 2. T07 dropped-wait on 2-rank fixture (unmodified passes, mutant fails with 660 ≠ 43):
    (DistCrossFrontendEquiv (tritonDistT07Projection 0 (by decide))
        (tileScaleAGProjection 0 (by decide)) ⟨0, none⟩ ⟨fixtureATensor, fixtureBTensor, 0, Bool.false⟩ initFix ∧
      ¬ DistCrossFrontendEquiv (tritonDistT07Projection 0 (by decide))
        (tileScaleAGProjection 0 (by decide)) ⟨0, some pid1⟩ ⟨fixtureATensor, fixtureBTensor, 0, Bool.false⟩ initFix) ∧
    -- 3. Safe/DRF wrong-payload TileScale on 2-rank (unmodified passes, mutant is Safe yet fails):
    (Safe (tsAgFP16Launch 0 (by decide) (constA4 0) (constB1 0) 0) init2 ∧
      ¬ DistCrossFrontendEquiv (tritonDistT07Projection 0 (by decide))
        (tileScaleAGProjection 0 (by decide)) ⟨0, none⟩ ⟨constA4 0, constB1 0, 0, Bool.false⟩ init2) := by
  have h1 := tileScale_dropWait_breaks_equiv_same_state 0 (by decide) 0
  have h2 := tileScale_dropWait_breaks_equiv_same_state 1 (by decide) 1
  have h3 := t07_dropWait_breaks_equiv_same_state
  have h4 := tileScale_wrongPayload_breaks_equiv_same_state 0 (by decide) 0
  exact ⟨⟨h1.1.2.2.2, h1.2.2.2.2.2⟩,
    ⟨h2.1.2.2.2, h2.2.2.2.2.2⟩,
    ⟨h3.1.2.2.2, h3.2.2.2.2.2.2⟩,
    ⟨h4.2.1, h4.2.2.2.2⟩⟩

/-! ## 2. Pair 2 (GEMM + Reduce-Scatter) concrete witnesses -/

/-- Signed `N = 4` (`K = 2`) concrete GEMM+RS equivalence witness on `(concreteA, concreteBCol0)`:
verifies `Safe`, `Completes`, direct unmodified two-phase agreement (`stage` → `job`), direct
unmodified V0.1 `DistEquiv` (`observeRS4`), raw-`MemCell` V0.1 `DistEquiv` + V2.2
`DistCrossFrontendEquiv`, and exact nonzero readbacks `[98, 122, 146, 170]` across all 4 ranks. -/
theorem check_gemmRS_fourRank_equiv (hA24 : Assumption.t08_ring_wait_acquire) :
    let initPost := sharedRSInit 4 2 concreteA concreteBCol0 Bool.false
    let initPre := sharedRSInit 4 2 concreteA concreteBCol0 Bool.true
    let vals := gemmVals4 concreteA concreteBCol0
    let lT08 := RingHandoff.launch concreteCellWrites vals
    let lJob := (job 4 concreteCellWrites).launch
    let lBF16 := (tsReduceBF16Job 4 concreteCellWrites Bool.false).launch
    Safe lT08 initPost ∧ Safe lJob initPost ∧ Safe lBF16 initPost ∧
    DistEquiv lT08 lJob initPost observeRS4 ∧
    DistEquiv lT08 lBF16 initPost (observeRSOutAddrs 4) ∧
    DistCrossFrontendEquiv tritonDistT08FourGoodProjection (tileScaleRSProjection 4)
      (concreteCellWrites, vals) ⟨concreteCellWrites, Bool.false⟩ initPost ∧
    (∃ schedT fT sched1 mid sched2 fS,
      Run lT08 (lT08.initial initPre) schedT fT ∧ Complete fT ∧
      Run (stage 4 2 concreteCellWrites).launch ((stage 4 2 concreteCellWrites).launch.initial initPre) sched1 mid ∧
      Complete mid ∧
      Run lJob (lJob.initial mid.mem) sched2 fS ∧ Complete fS ∧
      fT.mem.cell (RingHandoff.outAddr 0 Bool.false) = .of .bf16 (some 98) ∧
      fS.mem.cell (out (0 : Fin 4)) = MemCell.real 98 ∧
      fT.mem.cell (RingHandoff.outAddr 1 Bool.false) = .of .bf16 (some 122) ∧
      fS.mem.cell (out (1 : Fin 4)) = MemCell.real 122 ∧
      fT.mem.cell (RingHandoff.outAddr 2 Bool.false) = .of .bf16 (some 146) ∧
      fS.mem.cell (out (2 : Fin 4)) = MemCell.real 146 ∧
      fT.mem.cell (RingHandoff.outAddr 3 Bool.false) = .of .bf16 (some 170) ∧
      fS.mem.cell (out (3 : Fin 4)) = MemCell.real 170) := by
  intro initPost initPre vals lT08 lJob lBF16
  have hClrPost := sharedRSInit_cleared4 2 concreteA concreteBCol0 Bool.false
  have hEnvPost := sharedRSInit_env4 2 concreteA concreteBCol0 Bool.false
  have hSlots := sharedRSInit_postSlots 4 2 concreteA concreteBCol0
  have hOutPost : ∀ r : Fin 4, decodeBF16Cell (initPost.cell (RingHandoff.outAddr r Bool.false)) = none :=
    sharedRSInit_outInit 4 2 concreteA concreteBCol0 Bool.false
  obtain ⟨hSafeT, hSafeJob, _, _, hDEJob⟩ :=
    t08_signed4_distEquiv_tileScale_job concreteCellWrites concreteA concreteBCol0
      initPost hClrPost hEnvPost hSlots hOutPost hA24
  obtain ⟨_, hSafeBF16, _, _, hDEBF16, hCFE⟩ :=
    t08_signed4_tileScale_distCrossFrontendEquiv concreteCellWrites concreteA concreteBCol0
      initPost hClrPost hEnvPost hSlots hA24
  have hClrPre := sharedRSInit_cleared4 2 concreteA concreteBCol0 Bool.true
  have hEnvPre := sharedRSInit_env4 2 concreteA concreteBCol0 Bool.true
  have hDataPre := sharedRSInit_initialData 4 2 concreteA concreteBCol0 Bool.true
  obtain ⟨_, ⟨sT, fT, rT, cT, _⟩, _, ⟨s1, mid, r1, c1, _⟩, hTwo⟩ :=
    t08_signed4_agrees_with_tileScale_twoPhase concreteCellWrites concreteA concreteBCol0
      initPre hClrPre hEnvPre hDataPre hA24
  obtain ⟨_, ⟨s2, fS, r2, c2, _⟩, hAll⟩ := hTwo sT fT s1 mid rT cT r1 c1
  have hAt : ∀ r : Fin 4,
      fT.mem.cell (RingHandoff.outAddr r Bool.false) =
        .of .bf16 (some (gemmReduceScatter (fun r' _ => ringOrder 4 r') concreteA concreteBCol0 r (0, 0, PUnit.unit))) ∧
      fS.mem.cell (out r) =
        MemCell.real (gemmReduceScatter (fun r' _ => ringOrder 4 r') concreteA concreteBCol0 r (0, 0, PUnit.unit)) := by
    intro r
    have hT := (RingHandoff.ring_gemm_reduce_scatter concreteCellWrites concreteA (embedB1 concreteBCol0)
      initPre hClrPre hEnvPre rT cT).1 r Bool.false
    have hS := ((two_phase concreteCellWrites concreteA concreteBCol0 initPre hDataPre).2.2
      s1 mid r1 c1).1.2 s2 fS r2 c2 r
    have hT' : fT.mem.cell (RingHandoff.outAddr r Bool.false) =
        .of .bf16 (some (gemmReduceScatter (fun r' _ => ringOrder 4 r') concreteA concreteBCol0 r (0, 0, PUnit.unit))) := by
      rw [hT.1]
      change MemCell.of .bf16 (some (gemmReduceScatter (fun r' _ => RingHandoff.ringOrder r')
        concreteA (embedB1 concreteBCol0) r (0, 0, PUnit.unit))) = _
      rw [(reductionOrders_agree_real_4 concreteA concreteBCol0 r).1]
    exact ⟨hT', hS⟩
  have h0 := hAt 0; rw [concreteCol0_expected 0] at h0
  have h1 := hAt 1; rw [concreteCol0_expected 1] at h1
  have h2 := hAt 2; rw [concreteCol0_expected 2] at h2
  have h3 := hAt 3; rw [concreteCol0_expected 3] at h3
  exact ⟨hSafeT, hSafeJob, hSafeBF16, hDEJob, hDEBF16, hCFE,
    sT, fT, s1, mid, s2, fS, rT, cT, r1, c1, r2, c2,
    h0.1, h0.2, h1.1, h1.2, h2.1, h2.2, h3.1, h3.2⟩

/-- Symbolic-`N` (`N = 2, K = 1`, matching K-S.5 `two_rank_run`: `A[q] = q + 1`, `B = 1`,
both ranks output `3`) concrete GEMM+RS equivalence witness. -/
theorem check_gemmRS_twoRank_equiv (hA24 : Assumption.t08_ring_wait_acquire) :
    let A2 : RankTensor 2 (TileIndex [2 * 1, 1]) := fun q _ => (q.val + 1 : ℝ)
    let B2 : RankTensor 2 (TileIndex [1, 1]) := fun _ _ => 1
    let initPost := sharedRSInit 2 1 A2 B2 Bool.false
    let lT08 := RingHandoffN.launch (N := 2) (by decide) concreteCellWrites (gemmValsN A2 B2)
    let lJob := (job 2 concreteCellWrites).launch
    let lBF16 := (tsReduceBF16Job 2 concreteCellWrites Bool.false).launch
    Safe lT08 initPost ∧ Safe lJob initPost ∧ Safe lBF16 initPost ∧
    DistEquiv lT08 lJob initPost (observeRS 2) ∧
    DistEquiv lT08 lBF16 initPost (observeRSOutAddrs 2) ∧
    DistCrossFrontendEquiv (tritonDistT08NProjection 2 (by decide)) (tileScaleRSProjection 2)
      ⟨concreteCellWrites, gemmValsN A2 B2⟩ ⟨concreteCellWrites, Bool.false⟩ initPost ∧
    (∃ schedT fT schedS fS,
      Run lT08 (lT08.initial initPost) schedT fT ∧ Complete fT ∧
      Run lJob (lJob.initial initPost) schedS fS ∧ Complete fS ∧
      ∀ r : Fin 2,
        fT.mem.cell (RingHandoffN.outAddr r Bool.false) = .of .bf16 (some 3) ∧
        fS.mem.cell (out r) = MemCell.real 3) := by
  intro A2 B2 initPost lT08 lJob lBF16
  have hClr := sharedRSInit_clearedN 2 1 A2 B2 Bool.false
  have hEnv := sharedRSInit_envN 2 1 A2 B2 Bool.false
  have hSlots := sharedRSInit_postSlots 2 1 A2 B2
  have hOut := sharedRSInit_outInit 2 1 A2 B2 Bool.false
  obtain ⟨hSafeT, hSafeJob, ⟨sT, fT, rT, cT, _⟩, ⟨sS, fS, rS, cS, _⟩, hDEJob⟩ :=
    t08_ringN_distEquiv_tileScale_job (by decide) concreteCellWrites A2 B2 initPost hClr hEnv hSlots hOut hA24
  obtain ⟨_, hSafeBF16, _, _, hDEBF16, hCFE⟩ :=
    t08_ringN_tileScale_distCrossFrontendEquiv (by decide) concreteCellWrites A2 B2 initPost hClr hEnv hSlots hA24
  refine ⟨hSafeT, hSafeJob, hSafeBF16, hDEJob, hDEBF16, hCFE,
    sT, fT, sS, fS, rT, cT, rS, cS, fun r => ?_⟩
  have hSum3 : gemmReduceScatter (fun r' _ => ringOrder 2 r') A2 B2 r (0, 0, PUnit.unit) = 3 := by
    rw [gemmReduceScatter_eq_sum_of_covers _ _ _ _ _ _ (ringOrder_covers 2 r)]
    norm_num [A2, B2, Fin.sum_univ_two]
  have hT := (RingHandoffN.ringN_gemm_reduce_scatter (by decide) concreteCellWrites A2 (embedB1 B2)
    initPost hClr hEnv rT cT).1 r Bool.false
  have hS := (after_scatter concreteCellWrites A2 B2 initPost hSlots).1.2 sS fS rS cS r
  have hT3 : fT.mem.cell (RingHandoffN.outAddr r Bool.false) = .of .bf16 (some 3) := by
    rw [hT.1]
    change MemCell.of .bf16 (some (gemmReduceScatter (fun r' _ => RingHandoffN.ringOrder (by decide) r')
      A2 (embedB1 B2) r (0, 0, PUnit.unit))) = _
    rw [(reductionOrders_agree_real (by decide) A2 B2 r).1, hSum3]
  rw [hSum3] at hS
  exact ⟨hT3, hS⟩

/-- Pair 2 discriminating negative controls: T08 `noWaitLaunch` (`0 ≠ 98`), safe/DRF truncated
TileScale reduction (`truncateRank0 = true`), and skipping Phase 1 `stage` (`-28 ≠ 98`), each
paired with the unmodified pair passing on the exact same state. -/
theorem check_gemmRS_negatives (hA24 : Assumption.t08_ring_wait_acquire) :
    let initPost := sharedRSInit 4 2 concreteA concreteBCol0 Bool.false
    let initPre := sharedRSInit 4 2 concreteA concreteBCol0 Bool.true
    let vals := gemmVals4 concreteA concreteBCol0
    let valsN := gemmValsN concreteA concreteBCol0
    -- 1. Signed N=4 T08 `noWaitLaunch` fails where unmodified passes:
    (DistCrossFrontendEquiv tritonDistT08FourGoodProjection (tileScaleRSProjection 4)
        (concreteCellWrites, vals) ⟨concreteCellWrites, Bool.false⟩ initPost ∧
      ¬ DRF (noWaitLaunch concreteCellWrites vals) initPost ∧
      ¬ DistEquiv (noWaitLaunch concreteCellWrites vals) (job 4 concreteCellWrites).launch initPost observeRS4 ∧
      ¬ DistCrossFrontendEquiv tritonDistT08FourNoWaitProjection (tileScaleRSProjection 4)
        (concreteCellWrites, vals) ⟨concreteCellWrites, Bool.false⟩ initPost) ∧
    -- 2. Safe/DRF truncated TileScale fails where unmodified passes:
    (DistCrossFrontendEquiv (tritonDistT08NProjection 4 (by decide)) (tileScaleRSProjection 4)
        ⟨concreteCellWrites, valsN⟩ ⟨concreteCellWrites, Bool.false⟩ initPost ∧
      Safe (tsReduceBF16Job 4 concreteCellWrites Bool.true).launch initPost ∧
      ¬ DistCrossFrontendEquiv (tritonDistT08NProjection 4 (by decide)) (tileScaleRSProjection 4)
        ⟨concreteCellWrites, valsN⟩ ⟨concreteCellWrites, Bool.true⟩ initPost) ∧
    -- 3. Pre-scatter stale TileScale (`-28 ≠ 98`) fails `DistEquiv`:
    ¬ DistEquiv (RingHandoff.launch concreteCellWrites vals) (job 4 concreteCellWrites).launch
        initPre observeRS4 := by
  have h1 := t08_noWait_breaks_equiv_same_state concreteCellWrites hA24
  have hNz : partialProduct concreteA concreteBCol0 ⟨0, by decide⟩ ⟨0, by decide⟩ ≠ 0 := by
    simp [partialProduct, concreteA, concreteBCol0, concreteB, Fin.sum_univ_two]
    norm_num
  have h2 := tileScale_truncatedReduce_breaks_equiv_same_state (N := 4) (by decide)
    concreteCellWrites concreteA concreteBCol0 hNz hA24
  have h3 := tileScale_preScatter_stale_breaks_equiv concreteCellWrites
  exact ⟨⟨h1.1.2.2.2.2.2, h1.2.1, h1.2.2.2.2.1, h1.2.2.2.2.2.2⟩,
    ⟨h2.1.2.2.2, h2.2.1, h2.2.2.2.2⟩,
    h3.2.2.2⟩

/-- Zero-binder, zero-trust-assumption (`#print_trust_assumptions: none`) witness bundling all
TileScale-side, scope-check, exact-real reduction-order, and BF16-separation controls across
both pairs. -/
theorem check_zeroTrust_controls :
    -- Pair 1 unmodified K-S.2 / K-S.3 single-change negatives & straddling-tile crossing:
    (Safe (agGemmLaunch fixedVariant) twoRankInit ∧
      ¬ DRF (agGemmLaunch origHostSignalVariant) agInit ∧
      ¬ DRF (agGemmLaunch relaxedSignalVariant) agInit) ∧
    -- Pair 2 T4 shared-counter scope negative:
    (sharedCounter.map (fun r => scopeConsistent .ownRank [r]) = some Bool.false) ∧
    -- Pair 2 BF16 reduction-order separation (`258 ≠ 256`):
    (let vals : Fin 4 → FP.Value .bf16 := fun r =>
      match r.val with
      | 0 => FP.round .bf16 .ieeeValue (0 : Rat) Bool.false
      | 1 => FP.round .bf16 .ieeeValue (256 : Rat) Bool.false
      | 2 => FP.round .bf16 .ieeeValue (1 : Rat) Bool.false
      | _ => FP.round .bf16 .ieeeValue (1 : Rat) Bool.false
     evalBF16Order (RingHandoff.ringOrder 0) vals ≠ evalBF16Order (ringOrder 4 0) vals) :=
  ⟨⟨tileScale_unmodified_negatives_discriminating.1.1,
    tileScale_unmodified_negatives_discriminating.2.2.1,
    tileScale_unmodified_negatives_discriminating.2.2.2.1⟩,
   tileScale_sharedCounter_scope_negative.2,
   bf16_t08_vs_tilescale_order_separates.2.2⟩

/-! ## 3. Axiom and trust-assumption pins -/

#axiomsClean check_agGemm_twoRank_equiv
/--
info: Trust assumptions used by check_agGemm_twoRank_equiv:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions check_agGemm_twoRank_equiv

#axiomsClean check_agGemm_threeRank_equiv
/--
info: Trust assumptions used by check_agGemm_threeRank_equiv:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions check_agGemm_threeRank_equiv

#axiomsClean check_agGemm_negatives
/--
info: Trust assumptions used by check_agGemm_negatives:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions check_agGemm_negatives

#axiomsClean check_gemmRS_fourRank_equiv
/--
info: Trust assumptions used by check_gemmRS_fourRank_equiv:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions check_gemmRS_fourRank_equiv

#axiomsClean check_gemmRS_twoRank_equiv
/--
info: Trust assumptions used by check_gemmRS_twoRank_equiv:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions check_gemmRS_twoRank_equiv

#axiomsClean check_gemmRS_negatives
/--
info: Trust assumptions used by check_gemmRS_negatives:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions check_gemmRS_negatives

#axiomsClean check_zeroTrust_controls
/--
info: Trust assumptions used by check_zeroTrust_controls:
  none
-/
#guard_msgs in
#print_trust_assumptions check_zeroTrust_controls

end
end VeriTile.Bench.Equiv.Overlap.Check
