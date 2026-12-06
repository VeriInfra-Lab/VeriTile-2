import VeriTile.Examples.FlashAttention1.ScoreVariants.Math
import bench.nanogpt.attention.triton.Backward.Events
import VeriTile.Meta.StatementAudit

/-! Generic event-level `dQ` composition theorems for FA-1 score variants
(#790 Q1(b), F4: dQ part of manifest rows 122–126; dK/dV halves remain on demand).

No `GridLaunchedAtomic`, `hNoOrdinaryWrite`, or `hAtomicContrib` appears.
Note: no concrete score-variant backward kernel exists in the repository yet
(so softcap/combined rows 125–126 have no concrete nonzero kernel instance yet);
these remain generic event-level `dQ` theorems over any `ProgramRun` family whose
computed traces match the score-variant block contribution. -/

namespace VeriTile.Bench.NanoGPT.Attention.ScoreVariantEvents

open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward VeriTile.Examples.FA1Score
open VeriTile.Bench.NanoGPT.Embedding
open VeriTile.Bench.NanoGPT.Attention.CausalEvents (Tensors rowOff)
open scoped BigOperators

/-- Generic event-level `dQ` composition for any score variant (dQ part of row 122). -/
theorem scoreVariant_dq_all_schedules
    {M D B N : Nat} {k : Kernel} {dQReg : RegionName} {s : BlockState}
    (visible : Fin M → Fin (B * N) → Bool)
    (score scoreGrad : Fin M → Fin (B * N) → ℝ)
    (x : Tensors M D B N)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        dQBlockContributionScoreVariant visible score scoreGrad
          x.k x.v x.dO x.lse x.scale (tokenOf i) a)
    (sched : Trace) (order : sched.Perm (allEvents runs)) (a : TileIndex [M, D]) :
    sched.atomicAddRealSum (dQReg, rowOff a) =
      (attentionBackwardRealScoreVariant visible score scoreGrad
        x.q x.k x.v x.dO x.lse x.scale).dQ a := by
  rw [SumLemmas.atomicAddRealSum_perm order, allEvents_sum,
    ← dQBlockContributionScoreVariant_sum_eq_attentionBackwardRealScoreVariant
      (Bk := B) (numKVBlocks := N) visible score scoreGrad x.q x.k x.v x.dO x.lse x.scale a]
  apply Fintype.sum_equiv (gridEquiv N)
  intro i
  exact hBlock i a

/-- Generic event-level `dQ` composition for ALiBi score variant (dQ part of row 123). -/
theorem alibi_dq_all_schedules
    {M D B N : Nat} {k : Kernel} {dQReg : RegionName} {s : BlockState}
    (qStart : Nat) (slope : ℝ) (x : Tensors M D B N)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        dQBlockContributionScoreVariant allVisible
          (alibiScore qStart slope x.q x.k x.scale) unitScoreGrad
          x.k x.v x.dO x.lse x.scale (tokenOf i) a)
    (sched : Trace) (order : sched.Perm (allEvents runs)) (a : TileIndex [M, D]) :
    sched.atomicAddRealSum (dQReg, rowOff a) =
      (attentionBackwardRealAlibi qStart slope x.q x.k x.v x.dO x.lse x.scale).dQ a := by
  rw [SumLemmas.atomicAddRealSum_perm order, allEvents_sum,
    ← dQBlockContributionAlibi_sum_eq_attentionBackwardRealAlibi
      (Bk := B) (numKVBlocks := N) qStart slope x.q x.k x.v x.dO x.lse x.scale a]
  apply Fintype.sum_equiv (gridEquiv N)
  intro i
  exact hBlock i a

/-- Generic event-level `dQ` composition for sliding-window score variant (dQ part of row 124). -/
theorem slidingWindow_dq_all_schedules
    {M D B N : Nat} {k : Kernel} {dQReg : RegionName} {s : BlockState}
    (qStart window : Nat) (x : Tensors M D B N)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        dQBlockContributionScoreVariant (slidingVisible window qStart)
          (dotScore x.q x.k x.scale) unitScoreGrad
          x.k x.v x.dO x.lse x.scale (tokenOf i) a)
    (sched : Trace) (order : sched.Perm (allEvents runs)) (a : TileIndex [M, D]) :
    sched.atomicAddRealSum (dQReg, rowOff a) =
      (attentionBackwardRealSlidingWindow qStart window x.q x.k x.v x.dO x.lse x.scale).dQ a := by
  rw [SumLemmas.atomicAddRealSum_perm order, allEvents_sum,
    ← dQBlockContributionSlidingWindow_sum_eq_attentionBackwardRealSlidingWindow
      (Bk := B) (numKVBlocks := N) qStart window x.q x.k x.v x.dO x.lse x.scale a]
  apply Fintype.sum_equiv (gridEquiv N)
  intro i
  exact hBlock i a

/-- Generic event-level `dQ` composition for softcap score variant (dQ part of row 125). -/
theorem softcap_dq_all_schedules
    {M D B N : Nat} {k : Kernel} {dQReg : RegionName} {s : BlockState}
    (softcap : ℝ) (x : Tensors M D B N)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        dQBlockContributionScoreVariant allVisible
          (softcapDotScore softcap x.q x.k x.scale)
          (softcapScoreGrad softcap x.q x.k x.scale)
          x.k x.v x.dO x.lse x.scale (tokenOf i) a)
    (sched : Trace) (order : sched.Perm (allEvents runs)) (a : TileIndex [M, D]) :
    sched.atomicAddRealSum (dQReg, rowOff a) =
      (attentionBackwardRealSoftcap softcap x.q x.k x.v x.dO x.lse x.scale).dQ a := by
  rw [SumLemmas.atomicAddRealSum_perm order, allEvents_sum,
    ← dQBlockContributionSoftcap_sum_eq_attentionBackwardRealSoftcap
      (Bk := B) (numKVBlocks := N) softcap x.q x.k x.v x.dO x.lse x.scale a]
  apply Fintype.sum_equiv (gridEquiv N)
  intro i
  exact hBlock i a

/-- Generic event-level `dQ` composition for combined ALiBi + sliding-window +
softcap score variant (dQ part of row 126). -/
theorem alibiSlidingSoftcap_dq_all_schedules
    {M D B N : Nat} {k : Kernel} {dQReg : RegionName} {s : BlockState}
    (qStart window : Nat) (slope softcap : ℝ) (x : Tensors M D B N)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        let baseScore := alibiScore qStart slope x.q x.k x.scale
        dQBlockContributionScoreVariant (slidingVisible window qStart)
          (fun p q => softcapScore softcap (baseScore p q))
          (softcapScoreGradOf softcap baseScore)
          x.k x.v x.dO x.lse x.scale (tokenOf i) a)
    (sched : Trace) (order : sched.Perm (allEvents runs)) (a : TileIndex [M, D]) :
    sched.atomicAddRealSum (dQReg, rowOff a) =
      (attentionBackwardRealAlibiSlidingSoftcap qStart window slope softcap
        x.q x.k x.v x.dO x.lse x.scale).dQ a := by
  let baseScore := alibiScore qStart slope x.q x.k x.scale
  simpa [attentionBackwardRealAlibiSlidingSoftcap, baseScore] using
    scoreVariant_dq_all_schedules (slidingVisible window qStart)
      (fun p q => softcapScore softcap (baseScore p q))
      (softcapScoreGradOf softcap baseScore)
      x runs hBlock sched order a

#axiomsClean scoreVariant_dq_all_schedules
#axiomsClean alibi_dq_all_schedules
#axiomsClean slidingWindow_dq_all_schedules
#axiomsClean softcap_dq_all_schedules
#axiomsClean alibiSlidingSoftcap_dq_all_schedules

end VeriTile.Bench.NanoGPT.Attention.ScoreVariantEvents
