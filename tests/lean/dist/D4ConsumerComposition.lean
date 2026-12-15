import bench.dist.moe.moe_reduce_rs.Proofs.ConsumerComposition
import bench.dist.moe.moe_reduce_rs.Proofs.Reference
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Host-Call Consumer Composition Public Client (`#1590`, Part 6)

Public client (**zero `open private`**) instantiating the unified D4 host-call composition
theorems in [ConsumerComposition.lean](../../../bench/dist/moe/moe_reduce_rs/Proofs/ConsumerComposition.lean)
on a concrete non-zero fixture whose GEMM inputs (`[2, 3, 5, 7]` on rank 0, `[11, 13, 17, 19]`
on rank 1), local top-k sums (`5, 12, 24, 36`), and reduced scatter outputs (`29` on rank 0,
`48` on rank 1) are all exact small integers representable without rounding in FP16, BF16, and FP32.

This client matches `moe_reduce_rs_fixed.py:734–796, 876–965`:
- One shared first-call host state `nonzeroHostCall` (`HostFirstCall nonzeroHostCall`) dispatches
  through `reduce_topk_reduce_scatter_intra_node(has_fullmesh_nvlink)`:
  - `fullmesh = true`: A2A consumer (`A2AConsumerSound.launch`, `reach := .global`) + host `torch.sum`
    (`hostOutputMem true`, zero A21/A22 trust assumptions).
  - `fullmesh = false`: Ring consumer (`RingConsumerSound.launch`, `reach := .ownRank`), direct
    in-kernel `output[0]` write (`hostOutputMem false`, carrying signed A21 + A22).
- End-to-end agreement: both consumers produce identical reduced scatter outputs (`29` on rank 0,
  `48` on rank 1, both as reals and as physical `fp16Cell` entries of `hostOutputMem`).
- Model-only sequential two-phase witness: Phase 1 A2A completes from `nonzeroHostCall` preserving
  `gemm_out`, `reinitForRing` applies an assumed host reset (re-zeroing `counter`, `ready`,
  `symm_barrier`, `symm_signal`, `rs_counter`, and the four A14 handoff words; only `gemm_done_flag`,
  `symm_barrier`, and `rs_counter` have per-call clears in `moe_reduce_rs_fixed.py:924–929`, and
  `has_fullmesh_nvlink` is fixed per node), and Phase 2 Ring completes producing `29` and `48`.
- Five must-fail negative controls: stale ready flag breaking `hostInstall`, stale ready flag
  causing a concrete compiled-A2A `DataRace` (`¬ DRF`), ring dropped round-1 wait (`¬ DRF`),
  unrepaired release-only ring `rs_counter` (`¬ DRF`), and perturbed `gemm_out[0, 0]` (`2 → 3`)
  breaking A2A ↔ Ring output agreement (`29 ≠ 30`).
- Pinned `#guard_msgs` trust-assumption checks on all headline theorems.
-/

section

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.ConsumerComposition

private noncomputable def putCellWrites : CellWrites where
  put s p v := s.putCell p v
  read_same s p v := by simp [DistState.putCell]
  read_other s p q v hne := by simp [DistState.putCell, Function.update_of_ne hne]
  local_frame s p v a := by unfold DistState.SameLocal; cases a <;> rfl
  commute s p q u v hne := by
    cases s
    simp only [DistState.putCell]
    congr 1
    funext x
    by_cases hxp : x = p
    · subst hxp; simp [Function.update_of_ne hne]
    · by_cases hxq : x = q
      · subst hxq; simp [Function.update_of_ne (Ne.symm hne)]
      · simp [Function.update_of_ne hxp, Function.update_of_ne hxq]

/-! ### Concrete non-zero first-call host state (exact in FP16 / BF16 / FP32) -/

/-- Shared D4 first-call host state with distinct non-zero FP16 GEMM outputs:
- Rank 0 `gemm_out = [2, 3, 5, 7]` (local top-k sums: `5` for rank 0, `12` for rank 1)
- Rank 1 `gemm_out = [11, 13, 17, 19]` (local top-k sums: `24` for rank 0, `36` for rank 1)
- Reduced scatter outputs: rank 0 = `5 + 24 = 29`, rank 1 = `12 + 36 = 48`.
All host-cleared signal/counter regions hold `.of .int 0`, and the four A14 handoff words
hold `.of .nat 0`. -/
noncomputable def nonzeroHostCall : DistState where
  numRanks := 2
  cell q :=
    if q = RingConsumerFoot.gemmAddr 0 0 then RingConsumerImplements.fp16Cell 2
    else if q = RingConsumerFoot.gemmAddr 0 1 then RingConsumerImplements.fp16Cell 3
    else if q = RingConsumerFoot.gemmAddr 0 2 then RingConsumerImplements.fp16Cell 5
    else if q = RingConsumerFoot.gemmAddr 0 3 then RingConsumerImplements.fp16Cell 7
    else if q = RingConsumerFoot.gemmAddr 1 0 then RingConsumerImplements.fp16Cell 11
    else if q = RingConsumerFoot.gemmAddr 1 1 then RingConsumerImplements.fp16Cell 13
    else if q = RingConsumerFoot.gemmAddr 1 2 then RingConsumerImplements.fp16Cell 17
    else if q = RingConsumerFoot.gemmAddr 1 3 then RingConsumerImplements.fp16Cell 19
    else if q = A2AConsumerWords.entryW 0 ∨ q = A2AConsumerWords.entryW 1 ∨
            q = A2AConsumerWords.exitW 0 ∨ q = A2AConsumerWords.exitW 1 then
      .of .nat 0
    else
      .of .int 0
  context := RingConsumerComplete.firstCall.context

/-- Every fixture input (`2, 3, 5, 7, 11, 13, 17, 19`), every local top-k subtotal
(`5, 12, 24, 36`), and both reduced scatter outputs (`29, 48`) are exact under software
nearest-even BF16 (8-bit significand, strictly narrower than FP16's 11-bit significand)
and FP32 arithmetic. -/
theorem d4_comp_fixture_fp16_bf16_exact :
    let rBF := fun q : Rat => FP.round .bf16 .ieeeValue q Bool.false
    let rF32 := fun q : Rat => FP.round .fp32 .ieeeValue q Bool.false
    (∀ q ∈ ([2, 3, 5, 7, 11, 13, 17, 19, 5, 12, 24, 36, 29, 48] : List Rat),
      (rBF q).toRat? = some q ∧ (rF32 q).toRat? = some q) ∧
    (FP.add .ieeeValue (FP.add .ieeeValue (rBF 2) (rBF 3))
      (FP.add .ieeeValue (rBF 11) (rBF 13))).toRat? = some (29 : Rat) ∧
    (FP.add .ieeeValue (FP.add .ieeeValue (rBF 5) (rBF 7))
      (FP.add .ieeeValue (rBF 17) (rBF 19))).toRat? = some (48 : Rat) ∧
    (FP.add .ieeeValue (FP.add .ieeeValue (rF32 2) (rF32 3))
      (FP.add .ieeeValue (rF32 11) (rF32 13))).toRat? = some (29 : Rat) ∧
    (FP.add .ieeeValue (FP.add .ieeeValue (rF32 5) (rF32 7))
      (FP.add .ieeeValue (rF32 17) (rF32 19))).toRat? = some (48 : Rat) := by
  decide +kernel

private theorem nonzeroHostCall_firstCall : HostFirstCall nonzeroHostCall where
  ranks := rfl
  counter r := by
    fin_cases r <;>
      simp [nonzeroHostCall, RingConsumerSound.counterAddr, RingConsumerFoot.gemmAddr,
        A2AConsumerWords.entryW, A2AConsumerWords.exitW, Frontend.RegionHandoff.perCta]
  ready r := by
    fin_cases r <;>
      simp [nonzeroHostCall, RingConsumerSound.readyAddr, RingConsumerFoot.gemmAddr,
        A2AConsumerWords.entryW, A2AConsumerWords.exitW, Frontend.RegionHandoff.perCta]
  symmBarrier q i := by
    fin_cases q <;> fin_cases i <;>
      simp [nonzeroHostCall, A2AConsumerRun.symmBarrier, RingConsumerFoot.gemmAddr,
        A2AConsumerWords.entryW, A2AConsumerWords.exitW, Frontend.RegionHandoff.perCta]
  symmSignal r seg := by
    fin_cases r <;> fin_cases seg <;>
      simp [nonzeroHostCall, RingConsumerSound.symmSignalAddr, RingConsumerFoot.gemmAddr,
        A2AConsumerWords.entryW, A2AConsumerWords.exitW, Frontend.RegionHandoff.perCta]
  rsCounter r seg := by
    fin_cases r <;> fin_cases seg <;>
      simp [nonzeroHostCall, RingConsumerSound.rsCounterAddr, RingConsumerFoot.gemmAddr,
        A2AConsumerWords.entryW, A2AConsumerWords.exitW, Frontend.RegionHandoff.perCta]
  handoff r := by
    fin_cases r <;> constructor <;>
      simp [nonzeroHostCall, RingConsumerFoot.gemmAddr,
        A2AConsumerWords.entryW, A2AConsumerWords.exitW, Frontend.RegionHandoff.perCta]

private theorem nonzeroHostCall_ref0 :
    Reference.output RingConsumerImplements.canonOrder
      (RingConsumerImplements.rowsOf nonzeroHostCall) 0 (0, 0) = 29 := by
  rw [RingConsumerImplements.ref_canonOrder_eq]
  simp only [RingConsumerImplements.gv, nonzeroHostCall, RingConsumerFoot.gemmAddr,
    Fin.val_zero, Nat.mul_zero, Nat.zero_add, RingConsumerHist.peerFin]
  norm_num [RingConsumerImplements.fp16Val_cell]

private theorem nonzeroHostCall_ref1 :
    Reference.output RingConsumerImplements.canonOrder
      (RingConsumerImplements.rowsOf nonzeroHostCall) 1 (0, 0) = 48 := by
  rw [RingConsumerImplements.ref_canonOrder_eq]
  simp only [RingConsumerImplements.gv, nonzeroHostCall, RingConsumerFoot.gemmAddr,
    Fin.val_one, Nat.mul_one, RingConsumerHist.peerFin]
  norm_num [RingConsumerImplements.fp16Val_cell]

/-! ### Positive concrete instantiations -/

/-- 1. Unconditional `SoundLaunch` for the unified D4 host-dispatched launch. -/
theorem d4_comp_sound (fullmesh keep : Bool) :
    SoundLaunch (hostLaunch fullmesh keep putCellWrites) :=
  d4_host_sound fullmesh keep putCellWrites

/-- 2. `CanCompleteFromEveryPrefix` on `nonzeroHostCall` across both topologies and both
producer variants (zero A21/A22 trust assumptions). -/
theorem d4_comp_can_complete (fullmesh keep : Bool) :
    CanCompleteFromEveryPrefix (hostLaunch fullmesh keep putCellWrites)
      (hostInstalled fullmesh nonzeroHostCall) :=
  d4_host_can_complete fullmesh keep putCellWrites nonzeroHostCall_firstCall

/-- 3. Concrete non-zero A2A branch (`fullmesh = true`) with readback `29` (rank 0) and `48`
(rank 1) on `hostOutputMem true f.mem` (zero A21/A22 trust assumptions). -/
theorem d4_comp_a2a_nonzero (keep : Bool) :
    hostInstall Bool.true nonzeroHostCall = .ok (hostInstalled Bool.true nonzeroHostCall) ∧
    ImplementsAll (hostLaunch Bool.true keep putCellWrites) (hostInstalled Bool.true nonzeroHostCall)
      (fun f =>
        (hostOutputMem Bool.true f.mem).cell (RingConsumerFoot.outAddr 0 0) =
          RingConsumerImplements.fp16Cell 29 ∧
        (hostOutputMem Bool.true f.mem).cell (RingConsumerFoot.outAddr 1 0) =
          RingConsumerImplements.fp16Cell 48 ∧
        A2AConsumerPayload.hostSum f.mem 0 = 29 ∧
        A2AConsumerPayload.hostSum f.mem 1 = 48 ∧
        HostPost Bool.true nonzeroHostCall f) ∧
    Completes (hostLaunch Bool.true keep putCellWrites) (hostInstalled Bool.true nonzeroHostCall) := by
  obtain ⟨hinst, ⟨hsafe, hpost⟩, hcomp, _⟩ := d4_host_call_a2a keep putCellWrites nonzeroHostCall_firstCall
  refine ⟨hinst, ⟨hsafe, fun sched f run done => ?_⟩, hcomp⟩
  have hp := hpost sched f run done
  have hc0 := hp.1 0; simp only [Fin.val_zero] at hc0; rw [nonzeroHostCall_ref0] at hc0
  have hc1 := hp.1 1; simp only [Fin.val_one] at hc1; rw [nonzeroHostCall_ref1] at hc1
  have hv0 := hp.2.1 0; simp only [Fin.val_zero] at hv0; rw [nonzeroHostCall_ref0] at hv0
  have hv1 := hp.2.1 1; simp only [Fin.val_one] at hv1; rw [nonzeroHostCall_ref1] at hv1
  have hs0 : A2AConsumerPayload.hostSum f.mem 0 = 29 := by
    have := congrArg RingConsumerImplements.fp16Val hc0
    simpa [hostOutputMem, DistState.cell_putCell_ne, RingConsumerFoot.outAddr,
      RingConsumerImplements.fp16Val_cell] using this
  have hs1 : A2AConsumerPayload.hostSum f.mem 1 = 48 := by
    have := congrArg RingConsumerImplements.fp16Val hc1
    simpa [hostOutputMem, DistState.cell_putCell, RingConsumerImplements.fp16Val_cell] using this
  exact ⟨hc0, hc1, hs0, hs1, hp⟩

/-- 4. Concrete non-zero Ring branch (`fullmesh = false`) with direct in-kernel `output[0]`
readback `29` (rank 0) and `48` (rank 1), carrying signed A21 + A22. -/
theorem d4_comp_ring_nonzero (keep : Bool)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    hostInstall Bool.false nonzeroHostCall = .ok (hostInstalled Bool.false nonzeroHostCall) ∧
    ImplementsAll (hostLaunch Bool.false keep putCellWrites) (hostInstalled Bool.false nonzeroHostCall)
      (fun f =>
        f.mem.cell (RingConsumerFoot.outAddr 0 0) = RingConsumerImplements.fp16Cell 29 ∧
        f.mem.cell (RingConsumerFoot.outAddr 1 0) = RingConsumerImplements.fp16Cell 48 ∧
        RingConsumerImplements.fp16Val (f.mem.cell (RingConsumerFoot.outAddr 0 0)) = 29 ∧
        RingConsumerImplements.fp16Val (f.mem.cell (RingConsumerFoot.outAddr 1 0)) = 48 ∧
        HostPost Bool.false nonzeroHostCall f) ∧
    Completes (hostLaunch Bool.false keep putCellWrites) (hostInstalled Bool.false nonzeroHostCall) := by
  obtain ⟨hinst, ⟨hsafe, hpost⟩, hcomp, _⟩ := d4_host_call_ring keep putCellWrites nonzeroHostCall_firstCall fsrc wsrc
  refine ⟨hinst, ⟨hsafe, fun sched f run done => ?_⟩, hcomp⟩
  have hp := hpost sched f run done
  have hc0 := hp.1 0; simp only [Fin.val_zero, hostOutputMem, Bool.false_eq_true, ↓reduceIte] at hc0
  rw [nonzeroHostCall_ref0] at hc0
  have hc1 := hp.1 1; simp only [Fin.val_one, hostOutputMem, Bool.false_eq_true, ↓reduceIte] at hc1
  rw [nonzeroHostCall_ref1] at hc1
  have hv0 := hp.2.1 0; simp only [Fin.val_zero, hostOutputMem, Bool.false_eq_true, ↓reduceIte] at hv0
  rw [nonzeroHostCall_ref0] at hv0
  have hv1 := hp.2.1 1; simp only [Fin.val_one, hostOutputMem, Bool.false_eq_true, ↓reduceIte] at hv1
  rw [nonzeroHostCall_ref1] at hv1
  exact ⟨hc0, hc1, hv0, hv1, hp⟩

/-- 5. Unified host-dispatch concrete theorem (`d4_host_call_composed`): for arbitrary
`fullmesh keep : Bool`, the unified D4 host call installs, is `SoundLaunch`, `DRF`, fault-free,
`Completes`, `CanCompleteFromEveryPrefix`, and on EVERY completed run returns `29` on rank 0
and `48` on rank 1 in `hostOutputMem fullmesh f.mem`. -/
theorem d4_comp_host_dispatch_nonzero (fullmesh keep : Bool)
    (fsrc : fullmesh = Bool.false → Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : fullmesh = Bool.false → Assumption.d4_ring_signal_wait_acquire) :
    hostInstall fullmesh nonzeroHostCall = .ok (hostInstalled fullmesh nonzeroHostCall) ∧
    SoundLaunch (hostLaunch fullmesh keep putCellWrites) ∧
    DRF (hostLaunch fullmesh keep putCellWrites) (hostInstalled fullmesh nonzeroHostCall) ∧
    ImplementsAll (hostLaunch fullmesh keep putCellWrites) (hostInstalled fullmesh nonzeroHostCall)
      (fun f =>
        (hostOutputMem fullmesh f.mem).cell (RingConsumerFoot.outAddr 0 0) =
          RingConsumerImplements.fp16Cell 29 ∧
        (hostOutputMem fullmesh f.mem).cell (RingConsumerFoot.outAddr 1 0) =
          RingConsumerImplements.fp16Cell 48) ∧
    Completes (hostLaunch fullmesh keep putCellWrites) (hostInstalled fullmesh nonzeroHostCall) ∧
    CanCompleteFromEveryPrefix (hostLaunch fullmesh keep putCellWrites)
      (hostInstalled fullmesh nonzeroHostCall) := by
  obtain ⟨hinst, hsnd, hdrf, _, ⟨hsafe, hpost⟩, hcomp, hcc⟩ :=
    d4_host_call_composed fullmesh keep putCellWrites nonzeroHostCall_firstCall fsrc wsrc
  refine ⟨hinst, hsnd, hdrf, ⟨hsafe, fun sched f run done => ?_⟩, hcomp, hcc⟩
  have hp := hpost sched f run done
  have hc0 := hp.1 0; simp only [Fin.val_zero] at hc0; rw [nonzeroHostCall_ref0] at hc0
  have hc1 := hp.1 1; simp only [Fin.val_one] at hc1; rw [nonzeroHostCall_ref1] at hc1
  exact ⟨hc0, hc1⟩

/-- 6. End-to-end concrete A2A ↔ Ring agreement on `nonzeroHostCall`: both branches have
completed race-free runs, and ANY completed A2A run and ANY completed Ring run agree on both
ranks' outputs (`29` on rank 0, `48` on rank 1, cell-for-cell and as real values). -/
theorem d4_comp_a2a_ring_agreement_nonzero (keepA keepR : Bool)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ∃ schedA fA schedR fR,
      Run (hostLaunch Bool.true keepA putCellWrites)
        ((hostLaunch Bool.true keepA putCellWrites).initial (hostInstalled Bool.true nonzeroHostCall)) schedA fA ∧
      Complete fA ∧
      Run (hostLaunch Bool.false keepR putCellWrites)
        ((hostLaunch Bool.false keepR putCellWrites).initial (hostInstalled Bool.false nonzeroHostCall)) schedR fR ∧
      Complete fR ∧
      (hostOutputMem Bool.true fA.mem).cell (RingConsumerFoot.outAddr 0 0) =
        (hostOutputMem Bool.false fR.mem).cell (RingConsumerFoot.outAddr 0 0) ∧
      (hostOutputMem Bool.true fA.mem).cell (RingConsumerFoot.outAddr 0 0) =
        RingConsumerImplements.fp16Cell 29 ∧
      (hostOutputMem Bool.true fA.mem).cell (RingConsumerFoot.outAddr 1 0) =
        (hostOutputMem Bool.false fR.mem).cell (RingConsumerFoot.outAddr 1 0) ∧
      (hostOutputMem Bool.true fA.mem).cell (RingConsumerFoot.outAddr 1 0) =
        RingConsumerImplements.fp16Cell 48 := by
  obtain ⟨himpA, ⟨schedA, fA, runA, doneA, _⟩, _, _, ⟨schedR, fR, runR, doneR, _⟩, _, hagree⟩ :=
    d4_a2a_ring_agreement keepA keepR putCellWrites putCellWrites nonzeroHostCall_firstCall fsrc wsrc
  have ⟨_, hcell⟩ := hagree schedA fA schedR fR runA doneA runR doneR
  have hpA := himpA.2 schedA fA runA doneA
  have hc0 := hpA.1 0; simp only [Fin.val_zero] at hc0; rw [nonzeroHostCall_ref0] at hc0
  have hc1 := hpA.1 1; simp only [Fin.val_one] at hc1; rw [nonzeroHostCall_ref1] at hc1
  exact ⟨schedA, fA, schedR, fR, runA, doneA, runR, doneR, hcell 0, hc0, hcell 1, hc1⟩

/-- 7. Model-only sequential two-phase witness (`d4_sequential_a2a_then_ring_reinit`):
Phase 1 A2A runs to completion from `nonzeroHostCall` preserving `gemm_out`, `reinitForRing`
applies an assumed host reset at an external quiescent boundary (model-only: `has_fullmesh_nvlink`
is fixed per node and `symm_signal`, `counter`, and the four A14 handoff words have no source
per-call clear in `moe_reduce_rs_fixed.py:924–929`), and Phase 2 Ring runs to completion from
that state producing the exact same `fp16Cell 29` and `fp16Cell 48`. -/
theorem d4_comp_sequential_a2a_then_ring_nonzero (keepA keepR : Bool)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ∃ schedA fA schedR fR,
      Run (hostLaunch Bool.true keepA putCellWrites)
        ((hostLaunch Bool.true keepA putCellWrites).initial (hostInstalled Bool.true nonzeroHostCall)) schedA fA ∧
      Complete fA ∧
      (∀ r i : Nat, fA.mem.cell (RingConsumerFoot.gemmAddr r i) =
        nonzeroHostCall.cell (RingConsumerFoot.gemmAddr r i)) ∧
      Run (hostLaunch Bool.false keepR putCellWrites)
        ((hostLaunch Bool.false keepR putCellWrites).initial (hostInstalled Bool.false (reinitForRing fA.mem)))
        schedR fR ∧
      Complete fR ∧
      fR.mem.cell (RingConsumerFoot.outAddr 0 0) = RingConsumerImplements.fp16Cell 29 ∧
      fR.mem.cell (RingConsumerFoot.outAddr 1 0) = RingConsumerImplements.fp16Cell 48 ∧
      fR.mem.cell (RingConsumerFoot.outAddr 0 0) =
        (hostOutputMem Bool.true fA.mem).cell (RingConsumerFoot.outAddr 0 0) ∧
      fR.mem.cell (RingConsumerFoot.outAddr 1 0) =
        (hostOutputMem Bool.true fA.mem).cell (RingConsumerFoot.outAddr 1 0) := by
  obtain ⟨_, _, ⟨schedA, fA, runA, doneA, _⟩⟩ := d4_comp_a2a_nonzero keepA
  obtain ⟨hgemm, _, himpR, ⟨schedR, fR, runR, doneR, _⟩, _, heq⟩ :=
    d4_sequential_a2a_then_ring_reinit keepA keepR putCellWrites putCellWrites
      nonzeroHostCall_firstCall runA doneA fsrc wsrc
  have hpR := himpR.2 schedR fR runR doneR
  have hc0 := hpR.1 0; simp only [Fin.val_zero, hostOutputMem, Bool.false_eq_true, ↓reduceIte] at hc0
  rw [nonzeroHostCall_ref0] at hc0
  have hc1 := hpR.1 1; simp only [Fin.val_one, hostOutputMem, Bool.false_eq_true, ↓reduceIte] at hc1
  rw [nonzeroHostCall_ref1] at hc1
  exact ⟨schedA, fA, schedR, fR, runA, doneA, hgemm, runR, doneR, hc0, hc1, heq schedR fR runR doneR 0,
    heq schedR fR runR doneR 1⟩

/-! ### Five must-fail negative controls (zero A21/A22 trust assumptions) -/

/-- Negative 1a: stale `ready[0] = .of .int 1` (unrepaired `:920`-before-`:945`) breaks
`hostInstall` on both topology branches. -/
theorem d4_comp_neg_stale_ready_install (fullmesh : Bool) :
    let staleMem := nonzeroHostCall.putCell (RingConsumerSound.readyAddr 0) (.of .int 1)
    hostInstall fullmesh staleMem ≠ .ok (hostInstalled fullmesh staleMem) :=
  stale_ready_breaks_host_install fullmesh nonzeroHostCall_firstCall

/-- Negative 1b: stale installed `ready[0] = .of .nat 1` breaks `DRF` on the compiled A2A
host launch (`hostLaunch true keep putCellWrites`) via a 4-step race on `inAddr 0 0`. -/
theorem d4_comp_neg_stale_ready_a2a_not_drf (keep : Bool) :
    let staleInit := (hostInstalled Bool.true nonzeroHostCall).putCell (A2AConsumer.readyAddr 0) (.of .nat 1)
    ¬ DRF (hostLaunch Bool.true keep putCellWrites) staleInit :=
  stale_ready_a2a_not_drf keep putCellWrites
    (by simp [nonzeroHostCall, A2AConsumerPayload.inAddr, RingConsumerFoot.gemmAddr,
      A2AConsumerWords.entryW, A2AConsumerWords.exitW, Frontend.RegionHandoff.perCta])
    (by simp [nonzeroHostCall, A2AConsumerPayload.symAddr, RingConsumerFoot.gemmAddr,
      A2AConsumerWords.entryW, A2AConsumerWords.exitW, Frontend.RegionHandoff.perCta])

/-- Negative 2a: dropping the ring consumer's round-1 `signal_wait_until` breaks `DRF` on
the unified `HostPC` launch (`SoundLaunch` still holds). -/
theorem d4_comp_neg_ring_dropped_wait (keep : Bool) :
    let badLaunch := mapLaunch HostPC.ring HostPC.ring? (RingConsumerNegative.negNoWaitLaunch keep putCellWrites)
    SoundLaunch badLaunch ∧
    ¬ DRF badLaunch (RingConsumerComplete.ringInstalled RingConsumerComplete.firstCall) :=
  dropped_ring_wait_breaks_host_drf keep putCellWrites

/-- Negative 2b: reverting the ring `rs_counter` RMW to release-only (`moe_reduce_rs.py:723`)
breaks `DRF` on the unified `HostPC` launch (`SoundLaunch` still holds). -/
theorem d4_comp_neg_ring_unrepaired_counter (keep : Bool) :
    let badLaunch := mapLaunch HostPC.ring HostPC.ring? (RingConsumerNegative.negRelLaunch keep putCellWrites)
    SoundLaunch badLaunch ∧
    ¬ DRF badLaunch (RingConsumerComplete.ringInstalled RingConsumerComplete.firstCall) :=
  unrepaired_ring_counter_breaks_host_drf keep putCellWrites

/-- Negative 3: perturbing `gemm_out[0, 0]` from `2` to `3` on the Ring branch causes ANY
completed A2A run on `nonzeroHostCall` (`29`) and ANY completed Ring run on the perturbed state
(`30`) to disagree strictly on rank 0's output. -/
theorem d4_comp_neg_mismatched_gemm (keepA keepR : Bool)
    {schedA schedR : Schedule} {fA fR : Config HostPC}
    (runA : Run (hostLaunch Bool.true keepA putCellWrites)
      ((hostLaunch Bool.true keepA putCellWrites).initial (hostInstalled Bool.true nonzeroHostCall)) schedA fA)
    (doneA : Complete fA)
    (badMem : DistState)
    (hbad : badMem = nonzeroHostCall.putCell (RingConsumerFoot.gemmAddr 0 0) (RingConsumerImplements.fp16Cell 3))
    (runR : Run (hostLaunch Bool.false keepR putCellWrites)
      ((hostLaunch Bool.false keepR putCellWrites).initial (hostInstalled Bool.false badMem)) schedR fR)
    (doneR : Complete fR) :
    A2AConsumerPayload.hostSum fA.mem 0 ≠
      RingConsumerImplements.fp16Val (fR.mem.cell (RingConsumerFoot.outAddr 0 0)) ∧
    (hostOutputMem Bool.true fA.mem).cell (RingConsumerFoot.outAddr 0 0) ≠
      (hostOutputMem Bool.false fR.mem).cell (RingConsumerFoot.outAddr 0 0) := by
  subst hbad
  apply mismatched_gemm_breaks_agreement nonzeroHostCall_firstCall runA doneA _ _ _ runR doneR
  · simp [RingConsumerImplements.gv, DistState.cell_putCell, nonzeroHostCall,
      RingConsumerImplements.fp16Val_cell]
    norm_num
  · intro r i hne
    have haddr : RingConsumerFoot.gemmAddr r i ≠ RingConsumerFoot.gemmAddr 0 0 := by
      intro he
      simp [RingConsumerFoot.gemmAddr] at he
      rcases hne with hr | hi
      · exact hr he.1
      · exact hi he.2
    simp [RingConsumerImplements.gv, DistState.cell_putCell_ne _ haddr]

/-! ### Axiom checks (`#axiomsClean`) -/

#axiomsClean d4_comp_fixture_fp16_bf16_exact
#axiomsClean d4_comp_sound
#axiomsClean d4_comp_can_complete
#axiomsClean d4_comp_a2a_nonzero
#axiomsClean d4_comp_ring_nonzero
#axiomsClean d4_comp_host_dispatch_nonzero
#axiomsClean d4_comp_a2a_ring_agreement_nonzero
#axiomsClean d4_comp_sequential_a2a_then_ring_nonzero
#axiomsClean d4_comp_neg_stale_ready_install
#axiomsClean d4_comp_neg_stale_ready_a2a_not_drf
#axiomsClean d4_comp_neg_ring_dropped_wait
#axiomsClean d4_comp_neg_ring_unrepaired_counter
#axiomsClean d4_comp_neg_mismatched_gemm

end

/-! ### Pinned `#print_trust_assumptions` checks (`#guard_msgs`) -/

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.ConsumerComposition.d4_host_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.ConsumerComposition.d4_host_sound

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.ConsumerComposition.d4_host_can_complete:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.ConsumerComposition.d4_host_can_complete

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.ConsumerComposition.d4_host_call_a2a:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.ConsumerComposition.d4_host_call_a2a

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.ConsumerComposition.d4_host_call_ring:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.ConsumerComposition.d4_host_call_ring

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.ConsumerComposition.d4_host_call_composed:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.ConsumerComposition.d4_host_call_composed

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.ConsumerComposition.d4_a2a_ring_completed_runs_agree:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.ConsumerComposition.d4_a2a_ring_completed_runs_agree

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.ConsumerComposition.d4_a2a_ring_agreement:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.ConsumerComposition.d4_a2a_ring_agreement

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.ConsumerComposition.d4_sequential_a2a_then_ring_reinit:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.ConsumerComposition.d4_sequential_a2a_then_ring_reinit

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.ConsumerComposition.stale_ready_a2a_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.ConsumerComposition.stale_ready_a2a_not_drf
