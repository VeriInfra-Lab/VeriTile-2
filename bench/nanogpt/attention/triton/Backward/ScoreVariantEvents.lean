import VeriTile.Examples.FlashAttention1.ScoreVariants.Math
import bench.nanogpt.attention.triton.Backward.Events
import VeriTile.Meta.StatementAudit

/-! Generic event-level backward composition theorems for FA-1 score variants
(#790 Q1(b), F4: manifest rows 122–126, both `dQ` and `dK`/`dV` halves).

No `GridLaunchedAtomic`, `hNoOrdinaryWrite`, or `hAtomicContrib` appears.
Note: no concrete score-variant backward kernel exists in the repository yet
(so softcap/combined rows 125–126 have no concrete nonzero kernel instance yet);
these remain generic event-level backward theorems over any `ProgramRun` family
whose computed traces and owner `dK`/`dV` states match the score-variant block
contributions. -/

namespace VeriTile.Bench.NanoGPT.Attention.ScoreVariantEvents

open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward VeriTile.Examples.FA1Score
open VeriTile.Equiv.AtomicEvents
open VeriTile.Bench.NanoGPT.Attention.CausalEvents (Tensors rowOff blockOff)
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

/-- Generic event-level backward composition for any score variant (row 122).
For a generic kernel `k`, only the `dQ` composition has event-level content;
the `dK`/`dV` conjuncts are per-program hypotheses passed through. -/
theorem scoreVariant_backward_all_schedules
    {M D B N : Nat} {k : Kernel} {dQReg dKReg dVReg : RegionName} {s : BlockState}
    (visible : Fin M → Fin (B * N) → Bool)
    (score scoreGrad : Fin M → Fin (B * N) → ℝ)
    (x : Tensors M D B N)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (zero : ∀ a : TileIndex [M, D], s.readMem dQReg (rowOff a) = 0)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        dQBlockContributionScoreVariant visible score scoreGrad
          x.k x.v x.dO x.lse x.scale (tokenOf i) a)
    (hDKBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      (runs i).final.readMem dKReg (blockOff B D b.val a) =
        (attentionBackwardRealScoreVariant visible score scoreGrad x.q x.k x.v x.dO x.lse x.scale).dK
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hDVBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      (runs i).final.readMem dVReg (blockOff B D b.val a) =
        (attentionBackwardRealScoreVariant visible score scoreGrad x.q x.k x.v x.dO x.lse x.scale).dV
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hPreserve : ∀ (i j : GridIndex (tokenGrid N)) (a : TileIndex [B, D]), j ≠ i →
      let b := tokenOf i
      let addr := blockOff B D b.val a
      (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
      (runs j).final.mem dVReg addr = s.mem dVReg addr) :
    let bw := attentionBackwardRealScoreVariant visible score scoreGrad x.q x.k x.v x.dO x.lse x.scale
    (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
      s.readMem dQReg (rowOff a) + sched.atomicAddRealSum (dQReg, rowOff a) = bw.dQ a) ∧
    (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      let addr := blockOff B D b.val a
      let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
      (runs i).final.readMem dKReg addr = bw.dK (row, a.2.1, PUnit.unit) ∧
      (runs i).final.readMem dVReg addr = bw.dV (row, a.2.1, PUnit.unit) ∧
      ∀ j : GridIndex (tokenGrid N), j ≠ i →
        (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
        (runs j).final.mem dVReg addr = s.mem dVReg addr) := by
  refine ⟨fun sched order a => ?_, fun i a => ⟨hDKBlock i a, hDVBlock i a, fun j hne => hPreserve i j a hne⟩⟩
  rw [zero a, zero_add]
  exact scoreVariant_dq_all_schedules visible score scoreGrad x runs hBlock sched order a

/-- Generic event-level backward composition for ALiBi (row 123; only `dQ` has
event-level content, `dK`/`dV` are per-program hypotheses passed through). -/
theorem alibi_backward_all_schedules
    {M D B N : Nat} {k : Kernel} {dQReg dKReg dVReg : RegionName} {s : BlockState}
    (qStart : Nat) (slope : ℝ) (x : Tensors M D B N)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (zero : ∀ a : TileIndex [M, D], s.readMem dQReg (rowOff a) = 0)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        dQBlockContributionScoreVariant allVisible
          (alibiScore qStart slope x.q x.k x.scale) unitScoreGrad
          x.k x.v x.dO x.lse x.scale (tokenOf i) a)
    (hDKBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      (runs i).final.readMem dKReg (blockOff B D b.val a) =
        (attentionBackwardRealAlibi qStart slope x.q x.k x.v x.dO x.lse x.scale).dK
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hDVBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      (runs i).final.readMem dVReg (blockOff B D b.val a) =
        (attentionBackwardRealAlibi qStart slope x.q x.k x.v x.dO x.lse x.scale).dV
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hPreserve : ∀ (i j : GridIndex (tokenGrid N)) (a : TileIndex [B, D]), j ≠ i →
      let b := tokenOf i
      let addr := blockOff B D b.val a
      (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
      (runs j).final.mem dVReg addr = s.mem dVReg addr) :
    let bw := attentionBackwardRealAlibi qStart slope x.q x.k x.v x.dO x.lse x.scale
    (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
      s.readMem dQReg (rowOff a) + sched.atomicAddRealSum (dQReg, rowOff a) = bw.dQ a) ∧
    (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      let addr := blockOff B D b.val a
      let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
      (runs i).final.readMem dKReg addr = bw.dK (row, a.2.1, PUnit.unit) ∧
      (runs i).final.readMem dVReg addr = bw.dV (row, a.2.1, PUnit.unit) ∧
      ∀ j : GridIndex (tokenGrid N), j ≠ i →
        (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
        (runs j).final.mem dVReg addr = s.mem dVReg addr) := by
  simpa [attentionBackwardRealAlibi] using
    scoreVariant_backward_all_schedules allVisible
      (alibiScore qStart slope x.q x.k x.scale) unitScoreGrad
      x runs zero hBlock hDKBlock hDVBlock hPreserve

/-- Generic event-level backward composition for sliding-window (row 124; only
`dQ` has event-level content, `dK`/`dV` are per-program hypotheses passed through). -/
theorem slidingWindow_backward_all_schedules
    {M D B N : Nat} {k : Kernel} {dQReg dKReg dVReg : RegionName} {s : BlockState}
    (qStart window : Nat) (x : Tensors M D B N)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (zero : ∀ a : TileIndex [M, D], s.readMem dQReg (rowOff a) = 0)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        dQBlockContributionScoreVariant (slidingVisible window qStart)
          (dotScore x.q x.k x.scale) unitScoreGrad
          x.k x.v x.dO x.lse x.scale (tokenOf i) a)
    (hDKBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      (runs i).final.readMem dKReg (blockOff B D b.val a) =
        (attentionBackwardRealSlidingWindow qStart window x.q x.k x.v x.dO x.lse x.scale).dK
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hDVBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      (runs i).final.readMem dVReg (blockOff B D b.val a) =
        (attentionBackwardRealSlidingWindow qStart window x.q x.k x.v x.dO x.lse x.scale).dV
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hPreserve : ∀ (i j : GridIndex (tokenGrid N)) (a : TileIndex [B, D]), j ≠ i →
      let b := tokenOf i
      let addr := blockOff B D b.val a
      (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
      (runs j).final.mem dVReg addr = s.mem dVReg addr) :
    let bw := attentionBackwardRealSlidingWindow qStart window x.q x.k x.v x.dO x.lse x.scale
    (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
      s.readMem dQReg (rowOff a) + sched.atomicAddRealSum (dQReg, rowOff a) = bw.dQ a) ∧
    (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      let addr := blockOff B D b.val a
      let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
      (runs i).final.readMem dKReg addr = bw.dK (row, a.2.1, PUnit.unit) ∧
      (runs i).final.readMem dVReg addr = bw.dV (row, a.2.1, PUnit.unit) ∧
      ∀ j : GridIndex (tokenGrid N), j ≠ i →
        (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
        (runs j).final.mem dVReg addr = s.mem dVReg addr) := by
  simpa [attentionBackwardRealSlidingWindow] using
    scoreVariant_backward_all_schedules (slidingVisible window qStart)
      (dotScore x.q x.k x.scale) unitScoreGrad
      x runs zero hBlock hDKBlock hDVBlock hPreserve

/-- Generic event-level backward composition for softcap (row 125; only `dQ` has
event-level content, `dK`/`dV` are per-program hypotheses passed through). -/
theorem softcap_backward_all_schedules
    {M D B N : Nat} {k : Kernel} {dQReg dKReg dVReg : RegionName} {s : BlockState}
    (softcap : ℝ) (x : Tensors M D B N)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (zero : ∀ a : TileIndex [M, D], s.readMem dQReg (rowOff a) = 0)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        dQBlockContributionScoreVariant allVisible
          (softcapDotScore softcap x.q x.k x.scale)
          (softcapScoreGrad softcap x.q x.k x.scale)
          x.k x.v x.dO x.lse x.scale (tokenOf i) a)
    (hDKBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      (runs i).final.readMem dKReg (blockOff B D b.val a) =
        (attentionBackwardRealSoftcap softcap x.q x.k x.v x.dO x.lse x.scale).dK
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hDVBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      (runs i).final.readMem dVReg (blockOff B D b.val a) =
        (attentionBackwardRealSoftcap softcap x.q x.k x.v x.dO x.lse x.scale).dV
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hPreserve : ∀ (i j : GridIndex (tokenGrid N)) (a : TileIndex [B, D]), j ≠ i →
      let b := tokenOf i
      let addr := blockOff B D b.val a
      (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
      (runs j).final.mem dVReg addr = s.mem dVReg addr) :
    let bw := attentionBackwardRealSoftcap softcap x.q x.k x.v x.dO x.lse x.scale
    (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
      s.readMem dQReg (rowOff a) + sched.atomicAddRealSum (dQReg, rowOff a) = bw.dQ a) ∧
    (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      let addr := blockOff B D b.val a
      let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
      (runs i).final.readMem dKReg addr = bw.dK (row, a.2.1, PUnit.unit) ∧
      (runs i).final.readMem dVReg addr = bw.dV (row, a.2.1, PUnit.unit) ∧
      ∀ j : GridIndex (tokenGrid N), j ≠ i →
        (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
        (runs j).final.mem dVReg addr = s.mem dVReg addr) := by
  simpa [attentionBackwardRealSoftcap] using
    scoreVariant_backward_all_schedules allVisible
      (softcapDotScore softcap x.q x.k x.scale)
      (softcapScoreGrad softcap x.q x.k x.scale)
      x runs zero hBlock hDKBlock hDVBlock hPreserve

/-- Generic event-level backward composition for combined
ALiBi + sliding-window + softcap (row 126; only `dQ` has event-level content,
`dK`/`dV` are per-program hypotheses passed through). -/
theorem alibiSlidingSoftcap_backward_all_schedules
    {M D B N : Nat} {k : Kernel} {dQReg dKReg dVReg : RegionName} {s : BlockState}
    (qStart window : Nat) (slope softcap : ℝ) (x : Tensors M D B N)
    (runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun k (tokenGrid N) s i)
    (zero : ∀ a : TileIndex [M, D], s.readMem dQReg (rowOff a) = 0)
    (hBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [M, D]),
      (runs i).trace.atomicAddRealSum (dQReg, rowOff a) =
        let baseScore := alibiScore qStart slope x.q x.k x.scale
        dQBlockContributionScoreVariant (slidingVisible window qStart)
          (fun p q => softcapScore softcap (baseScore p q))
          (softcapScoreGradOf softcap baseScore)
          x.k x.v x.dO x.lse x.scale (tokenOf i) a)
    (hDKBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      (runs i).final.readMem dKReg (blockOff B D b.val a) =
        (attentionBackwardRealAlibiSlidingSoftcap qStart window slope softcap
          x.q x.k x.v x.dO x.lse x.scale).dK
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hDVBlock : ∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      (runs i).final.readMem dVReg (blockOff B D b.val a) =
        (attentionBackwardRealAlibiSlidingSoftcap qStart window slope softcap
          x.q x.k x.v x.dO x.lse x.scale).dV
          (StreamingAccumulator.blockIndex B N b.val b.isLt a.1, a.2.1, PUnit.unit))
    (hPreserve : ∀ (i j : GridIndex (tokenGrid N)) (a : TileIndex [B, D]), j ≠ i →
      let b := tokenOf i
      let addr := blockOff B D b.val a
      (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
      (runs j).final.mem dVReg addr = s.mem dVReg addr) :
    let bw := attentionBackwardRealAlibiSlidingSoftcap qStart window slope softcap
      x.q x.k x.v x.dO x.lse x.scale
    (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
      s.readMem dQReg (rowOff a) + sched.atomicAddRealSum (dQReg, rowOff a) = bw.dQ a) ∧
    (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
      let b := tokenOf i
      let addr := blockOff B D b.val a
      let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
      (runs i).final.readMem dKReg addr = bw.dK (row, a.2.1, PUnit.unit) ∧
      (runs i).final.readMem dVReg addr = bw.dV (row, a.2.1, PUnit.unit) ∧
      ∀ j : GridIndex (tokenGrid N), j ≠ i →
        (runs j).final.mem dKReg addr = s.mem dKReg addr ∧
        (runs j).final.mem dVReg addr = s.mem dVReg addr) := by
  let baseScore := alibiScore qStart slope x.q x.k x.scale
  simpa [attentionBackwardRealAlibiSlidingSoftcap, baseScore] using
    scoreVariant_backward_all_schedules (slidingVisible window qStart)
      (fun p q => softcapScore softcap (baseScore p q))
      (softcapScoreGradOf softcap baseScore)
      x runs zero hBlock hDKBlock hDVBlock hPreserve

#axiomsClean scoreVariant_dq_all_schedules
#axiomsClean alibi_dq_all_schedules
#axiomsClean slidingWindow_dq_all_schedules
#axiomsClean softcap_dq_all_schedules
#axiomsClean alibiSlidingSoftcap_dq_all_schedules
#axiomsClean scoreVariant_backward_all_schedules
#axiomsClean alibi_backward_all_schedules
#axiomsClean slidingWindow_backward_all_schedules
#axiomsClean softcap_backward_all_schedules
#axiomsClean alibiSlidingSoftcap_backward_all_schedules

end VeriTile.Bench.NanoGPT.Attention.ScoreVariantEvents
