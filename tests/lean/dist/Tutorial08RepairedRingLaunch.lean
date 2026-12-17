import bench.dist.tutorials.T08.Proofs.K21RepairedRingNegative
import tests.lean.dist.Tutorial08RingHandoff
import tests.lean.dist.FetchAddObservation

/-!
# Tutorial 08: Launch-Level Public Client for Our Own Newly Written Single-CTA Fused Ring, Not the Upstream Form (#1859)

Zero-`open private` public client instantiating the single launch-level theorem
`VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRing_launch_correct` and all three
load-bearing must-fail negative controls on the exact same 36-actor launch
(`repairedRingLaunch putCellWrites concreteVals`, `reach := .ownRank`) and exact same
concrete admissible initial state (`cleanRepairedInit`).

The verified ring consumer executes the verbatim compiled
`K21RepairedRing.compiledRingBody` (`ring_reduce_scatter_fused_kernel` from
`bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py`), which is **our own newly
written single-CTA fused ring, not the upstream form** from pinned
`Triton-distributed@7908e4ea`. All theorems sit **beside** the unchanged signed T08
model rows (`179–185`, `RingHandoff.lean`).

- `concrete_repaired_ring_launch_judgments`: instantiates `repairedRing_launch_correct`
  on `(putCellWrites, concreteA, concreteB, cleanRepairedInit)`, giving `SoundLaunch`,
  `DRF`, `¬ Fault`, `Safe`, `ImplementsAll` (exact S7 `gemmReduceScatter` on all 4 ranks ×
  2 columns plus untouched exterior sentinel `neighborAddr = 42`), `Completes`, and
  `CanCompleteFromEveryPrefix`.
- `concrete_repaired_ring_completed_readback`: exhibits a concrete race-free completed run
  reading back all 8 nonzero BF16-exact sums (`98, 126, 122, 158, 146, 190, 170, 222`,
  under dtype-erased S3 real `bf16` semantics; no hardware floating-point rounding claim)
  and preserving `neighborAddr = 42`.
- `concrete_repaired_ring_negatives`: pairs positive `DRF` and `Completes` of
  `repairedRingLaunch putCellWrites concreteVals` on `cleanRepairedInit` with all three
  must-fail negative controls on the exact same `cleanRepairedInit`:
  - `¬ DRF (dropWaitInLaunch putCellWrites concreteVals) cleanRepairedInit`
  - `¬ DRF (dropWaitRedLaunch putCellWrites concreteVals) cleanRepairedInit`
  - `¬ Completes (dropProdSetLaunch putCellWrites concreteVals) cleanRepairedInit`
- Every theorem in this client carries `#axiomsClean` and
  `#guard_msgs in #print_trust_assumptions` (`t08_ring_wait_acquire (semantic source)`
  on `concrete_repaired_ring_launch_judgments`, `concrete_repaired_ring_completed_readback`,
  and `concrete_repaired_ring_negatives` per owner list 43 item 10 option (a); `none` on
  the precondition/frame helpers).
-/

namespace VeriTile.Tests.T08RepairedRingLaunch

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoff VeriTile.Bench.T08.K21RepairedRing
open VeriTile.Bench.T08.K21RepairedRingLaunch VeriTile.Bench.T08.K21RepairedRingNegative
open VeriTile.Tests.T08RingHandoff
open VeriTile.Tests.FetchAddObservation (putCellWrites)

noncomputable section

/-- Untouched exterior sentinel `neighborAddr` lies outside `WrittenByRepairedRing`. -/
theorem neighbor_not_written_repaired : ¬ WrittenByRepairedRing neighborAddr := by
  rintro (⟨r, s, q, h⟩ | ⟨r, s, q, h⟩ | ⟨r, q, h⟩ | ⟨r, s, h⟩ | ⟨r, s, h⟩ | ⟨r, s, h⟩)
  · have hr := congrArg Addr.region h; simp [neighborAddr, flatInAddr] at hr
  · have hr := congrArg Addr.region h; simp [neighborAddr, flatRedAddr] at hr
  · have hr := congrArg Addr.region h; simp [neighborAddr, outAddr, outReg] at hr
  · have hr := congrArg Addr.region h; simp [neighborAddr, cntAddr] at hr
  · have hr := congrArg Addr.region h; simp [neighborAddr, inFlagAddr] at hr
  · have hr := congrArg Addr.region h; simp [neighborAddr, redFlagAddr] at hr

/-- Initial CTA context for rank `r`'s compiled single-CTA fused ring consumer
(`grid = (1,)`, `rank = r`, `num_ranks = 4`, `N = 2`). -/
def repairedRingCtx (r : Fin 4) : AgentContext where
  regs := (ringBlockState r (fun _ _ => .of .nat 0)).regs
  undef := fun _ _ => 0
  numPids := fun _ => 1

/-- Clean admissible initial state for `repairedRingLaunch`: all counters and both flag
halves cleared to `0`, all 4 single-CTA fused ring consumer contexts initialized with
`repairedRingCtx r`, and exterior sentinel `neighborAddr = 42`. -/
def cleanRepairedInit : DistState where
  numRanks := 4
  cell := fun p =>
    if p = neighborAddr then .of .nat 42
    else .of .nat 0
  context := fun a =>
    match ringLookup a with
    | some r => repairedRingCtx r
    | none => ringCtx

/-- `cleanRepairedInit` satisfies `ClearedRingFlags`. -/
theorem cleanRepairedInit_cleared : ClearedRingFlags cleanRepairedInit := by
  refine ⟨fun r s => ?_, fun r s => ?_, fun r s => ?_⟩
  · have hne : cntAddr r s ≠ neighborAddr :=
      fun h => neighbor_not_written_repaired (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, s, h.symm⟩))))
    simp [cleanRepairedInit, hne]
  · have hne : inFlagAddr r s ≠ neighborAddr :=
      fun h => neighbor_not_written_repaired (by simp [WrittenByRepairedRing, h.symm])
    simp [cleanRepairedInit, hne]
  · have hne : redFlagAddr r s ≠ neighborAddr :=
      fun h => neighbor_not_written_repaired (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r, s, h.symm⟩)))))
    simp [cleanRepairedInit, hne]

/-- `cleanRepairedInit` satisfies `RepairedRingEnv` on all 4 ranks. -/
theorem cleanRepairedInit_env : RepairedRingEnv cleanRepairedInit := by
  intro r
  refine ⟨?_, rfl, ?_⟩
  · change (match ringLookup (ring r) with | some r' => repairedRingCtx r' | none => ringCtx).regs = _
    rw [ringLookup_ring]; rfl
  · change (match ringLookup (ring r) with | some r' => repairedRingCtx r' | none => ringCtx).numPids = _
    rw [ringLookup_ring]; rfl

private theorem concrete_sum_eq' (r : Fin 4) (q : Bool) :
    (∑ p : Fin 4, ∑ k : Fin 2,
      concreteA p (finProdFinEquiv (r, ⟨0, by decide⟩), k, PUnit.unit) *
        concreteB p (k, colFin q, PUnit.unit)) = expectedOut r q := by
  fin_cases r <;> cases q <;>
    simp [Fin.sum_univ_four, Fin.sum_univ_two, concreteA, concreteB, colFin, expectedOut] <;>
    norm_num

/-- Concrete launch-level distributed judgment (`SoundLaunch`, `DRF`, `¬ Fault`, `Safe`,
`ImplementsAll`, `Completes`, `CanCompleteFromEveryPrefix`) for the 36-actor launch whose
4 ring consumer CTAs execute the verbatim compiled `K21RepairedRing.compiledRingBody`. -/
theorem concrete_repaired_ring_launch_judgments (hA24 : Assumption.t08_ring_wait_acquire) :
    SoundLaunch (repairedRingLaunch putCellWrites concreteVals) ∧
    DRF (repairedRingLaunch putCellWrites concreteVals) cleanRepairedInit ∧
    (∀ sched final,
      Run (repairedRingLaunch putCellWrites concreteVals)
        ((repairedRingLaunch putCellWrites concreteVals).initial cleanRepairedInit) sched final →
      ¬ Fault (repairedRingLaunch putCellWrites concreteVals) final) ∧
    ImplementsAll (repairedRingLaunch putCellWrites concreteVals) cleanRepairedInit
      (fun f =>
        (∀ (r : Fin 4) (q : Bool),
          f.mem.cell (outAddr r q) = .of .bf16 (some (expectedOut r q))) ∧
        f.mem.cell neighborAddr = .of .nat 42) ∧
    Completes (repairedRingLaunch putCellWrites concreteVals) cleanRepairedInit ∧
    CanCompleteFromEveryPrefix (repairedRingLaunch putCellWrites concreteVals) cleanRepairedInit := by
  obtain ⟨hImp, hComp, hCan⟩ :=
    repairedRing_launch_correct putCellWrites concreteA concreteB cleanRepairedInit
      cleanRepairedInit_cleared cleanRepairedInit_env hA24
  refine ⟨hImp.1.1, hImp.1.2.1, hImp.1.2.2, ⟨hImp.1, fun sched final hrun hdone => ?_⟩, hComp, hCan⟩
  obtain ⟨hOut, hFrame⟩ := hImp.2 sched final hrun hdone
  refine ⟨fun r q => ?_, ?_⟩
  · rw [(hOut r q).2, concrete_sum_eq' r q]
  · rw [hFrame neighborAddr neighbor_not_written_repaired]; simp [cleanRepairedInit]

/-- Concrete nonzero completed-run witness for `repairedRingLaunch putCellWrites concreteVals`
from `cleanRepairedInit`: reads back all 8 BF16-exact S7 `gemmReduceScatter` output cells
(`98, 126, 122, 158, 146, 190, 170, 222`, under dtype-erased S3 real semantics; no hardware
floating-point rounding claim) and preserves the untouched exterior sentinel
`neighborAddr = 42`. -/
theorem concrete_repaired_ring_completed_readback (hA24 : Assumption.t08_ring_wait_acquire) :
    ∃ sched final,
      Run (repairedRingLaunch putCellWrites concreteVals)
        ((repairedRingLaunch putCellWrites concreteVals).initial cleanRepairedInit) sched final ∧
      Complete final ∧
      ¬ DataRace (repairedRingLaunch putCellWrites concreteVals) final.history ∧
      final.mem.cell (outAddr ⟨0, by decide⟩ Bool.false) = .of .bf16 (some 98) ∧
      final.mem.cell (outAddr ⟨0, by decide⟩ Bool.true)  = .of .bf16 (some 126) ∧
      final.mem.cell (outAddr ⟨1, by decide⟩ Bool.false) = .of .bf16 (some 122) ∧
      final.mem.cell (outAddr ⟨1, by decide⟩ Bool.true)  = .of .bf16 (some 158) ∧
      final.mem.cell (outAddr ⟨2, by decide⟩ Bool.false) = .of .bf16 (some 146) ∧
      final.mem.cell (outAddr ⟨2, by decide⟩ Bool.true)  = .of .bf16 (some 190) ∧
      final.mem.cell (outAddr ⟨3, by decide⟩ Bool.false) = .of .bf16 (some 170) ∧
      final.mem.cell (outAddr ⟨3, by decide⟩ Bool.true)  = .of .bf16 (some 222) ∧
      final.mem.cell neighborAddr = .of .nat 42 := by
  obtain ⟨_, _, _, hImp, ⟨sched, final, hrun, hdone, hnr⟩, _⟩ :=
    concrete_repaired_ring_launch_judgments hA24
  obtain ⟨hOut, hFrame⟩ := hImp.2 sched final hrun hdone
  exact ⟨sched, final, hrun, hdone, hnr,
    by simpa [expectedOut] using hOut ⟨0, by decide⟩ Bool.false,
    by simpa [expectedOut] using hOut ⟨0, by decide⟩ Bool.true,
    by simpa [expectedOut] using hOut ⟨1, by decide⟩ Bool.false,
    by simpa [expectedOut] using hOut ⟨1, by decide⟩ Bool.true,
    by simpa [expectedOut] using hOut ⟨2, by decide⟩ Bool.false,
    by simpa [expectedOut] using hOut ⟨2, by decide⟩ Bool.true,
    by simpa [expectedOut] using hOut ⟨3, by decide⟩ Bool.false,
    by simpa [expectedOut] using hOut ⟨3, by decide⟩ Bool.true,
    hFrame⟩

/-- All three load-bearing must-fail negative controls instantiated on the exact same
`cleanRepairedInit` for which `repairedRingLaunch putCellWrites concreteVals` satisfies
`DRF` and `Completes`. -/
theorem concrete_repaired_ring_negatives (hA24 : Assumption.t08_ring_wait_acquire) :
    DRF (repairedRingLaunch putCellWrites concreteVals) cleanRepairedInit ∧
    Completes (repairedRingLaunch putCellWrites concreteVals) cleanRepairedInit ∧
    ¬ DRF (dropWaitInLaunch putCellWrites concreteVals) cleanRepairedInit ∧
    ¬ DRF (dropWaitRedLaunch putCellWrites concreteVals) cleanRepairedInit ∧
    ¬ Completes (dropProdSetLaunch putCellWrites concreteVals) cleanRepairedInit := by
  obtain ⟨_, hDrf, _, _, hComp, _⟩ := concrete_repaired_ring_launch_judgments hA24
  exact ⟨hDrf, hComp,
    dropWaitIn_not_drf cleanRepairedInit_cleared cleanRepairedInit_env,
    dropWaitRed_not_drf cleanRepairedInit_cleared cleanRepairedInit_env,
    dropProdSet_not_completes cleanRepairedInit_cleared cleanRepairedInit_env⟩

/-! ## Axiom and trust-assumption verification (100% pinned) -/

#axiomsClean neighbor_not_written_repaired
#axiomsClean cleanRepairedInit_cleared
#axiomsClean cleanRepairedInit_env
#axiomsClean concrete_repaired_ring_launch_judgments
#axiomsClean concrete_repaired_ring_completed_readback
#axiomsClean concrete_repaired_ring_negatives

/-- info: Trust assumptions used by neighbor_not_written_repaired:
  none -/
#guard_msgs in #print_trust_assumptions neighbor_not_written_repaired

/-- info: Trust assumptions used by cleanRepairedInit_cleared:
  none -/
#guard_msgs in #print_trust_assumptions cleanRepairedInit_cleared

/-- info: Trust assumptions used by cleanRepairedInit_env:
  none -/
#guard_msgs in #print_trust_assumptions cleanRepairedInit_env

/-- info: Trust assumptions used by concrete_repaired_ring_launch_judgments:
  t08_ring_wait_acquire (semantic source) -/
#guard_msgs in #print_trust_assumptions concrete_repaired_ring_launch_judgments

/-- info: Trust assumptions used by concrete_repaired_ring_completed_readback:
  t08_ring_wait_acquire (semantic source) -/
#guard_msgs in #print_trust_assumptions concrete_repaired_ring_completed_readback

/-- info: Trust assumptions used by concrete_repaired_ring_negatives:
  t08_ring_wait_acquire (semantic source) -/
#guard_msgs in #print_trust_assumptions concrete_repaired_ring_negatives

end

end VeriTile.Tests.T08RepairedRingLaunch
