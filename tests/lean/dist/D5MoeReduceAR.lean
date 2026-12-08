import bench.dist.moe.moe_reduce_ar.Proofs.RepairedDistributed
import bench.dist.moe.moe_reduce_ar.Proofs.Negatives
import tests.lean.dist.FetchAddObservation
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D5 `moe_reduce_ar` Repaired Proof and Negative Controls (`#188`)

Exercises only public exports (zero `open private`) of `Contract`, `RepairedSound`,
`RepairedDistributed`, and `Negatives`:

1. **Concrete asymmetric 2-rank × 2-slot × 2-column fixture** (`sampleInputs`, distinct
   nonzero per-rank/slot/column inputs, nonzero initial sentinels on `symm_reduce_buffer`,
   `symm_output_buffer`, and a non-D5 frame cell `otherAddr`):
   - `d5_repaired_ownRank`: instantiates `d5_moe_reduce_ar` (`ImplementsAll ∧ Completes ∧
     CanCompleteFromEveryPrefix`) under `reach = .ownRank`, plus explicit numeric values
     `outCell dst 0 = 9`, `outCell dst 1 = 19` (`dst ∈ {0, 1}`), reset `cntCell r = 0`,
     and preserved sentinel `otherAddr = 73`.
   - `d5_repaired_global`: instantiates `d5_moe_reduce_ar` under `reach = .global`.
   - `d5_repaired_sound`: instantiates unconditional `repLaunch_sound` (from any initial
     `DistState`, without `ClearedD5Flags`).
   - `d5_repaired_bf16_exact`: instantiates `d5_bf16_exact_coordinate` at every `(dst, p)`
     showing exact software nearest-even BF16 agreement (`9` at col 0, `19` at col 1).
   - `d5_repaired_two_call_reuse`: instantiates model-level `d5_two_call_reuse` with a
     distinct second-call input `sampleInputs2` (`outCell dst 0 = 14`, `outCell dst 1 = 9`,
     frame cell `73` still preserved).

2. **Concrete negative controls** on the exact same `sampleInputs` and `sampleInit`
   (where `reduceCell 0 1` starts at sentinel `99 ≠ 2 + 5 = 7`):
   - `d5_neg_unrepaired_counter_not_drf`: refutes `DRF` (and `ImplementsAll`) when
     `repairCounter = false` (original `D5:398` release-only `atomic_add`).
   - `d5_neg_no_pre_barrier_not_drf`: refutes `DRF` when `withPreBarrier = false`
     (original `D5:616-629` missing pre-publish grid barrier).
   - `d5_neg_no_pre_barrier_wrong_output`: exhibits an explicit completed run when
     `withPreBarrier = false` whose `outCell 1 1` equals `99 + 12 = 111 ≠ 19`. -/

namespace VeriTile.Tests.Dist.D5MoeReduceAR

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceAR.Contract
open VeriTile.Bench.MoeReduceAR.Repaired
open VeriTile.Bench.MoeReduceAR.Negatives
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-! ### Concrete asymmetric fixtures and initial state -/

/-- First-call rational inputs:
- rank 0, slot 0: `(1, 2)`, slot 1: `(3, 5)` -> local sums `(4, 7)`
- rank 1, slot 0: `(7, 11)`, slot 1: `(-2, 1)` -> local sums `(5, 12)`
- cross-rank allreduce expected output on both ranks: `(9, 19)`. -/
def sampleRats1 : Fin 2 → Fin 2 → Fin 2 → Rat :=
  ![ ![ ![1, 2], ![3, 5] ],
     ![ ![7, 11], ![-2, 1] ] ]

/-- Second-call rational inputs (for model-level two-call reuse):
- rank 0, slot 0: `(2, -1)`, slot 1: `(5, 4)` -> local sums `(7, 3)`
- rank 1, slot 0: `(3, 8)`, slot 1: `(4, -2)` -> local sums `(7, 6)`
- cross-rank allreduce expected output on both ranks: `(14, 9)`. -/
def sampleRats2 : Fin 2 → Fin 2 → Fin 2 → Rat :=
  ![ ![ ![2, -1], ![5, 4] ],
     ![ ![3, 8], ![4, -2] ] ]

noncomputable def sampleInputs1 : Inputs := fun r k p => (sampleRats1 r k p : ℝ)
noncomputable def sampleInputs2 : Inputs := fun r k p => (sampleRats2 r k p : ℝ)

/-- Unrelated non-D5 address used to verify memory framing. -/
def otherAddr : Addr := ⟨.global 0, "unrelated_buf", 0⟩

theorem otherAddr_not_written : ¬ WrittenByD5 otherAddr := by
  intro h
  rcases h with ⟨_, _, _, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, h⟩ | ⟨_, _, h⟩ <;>
    (have hr := congrArg Addr.region h; simp [otherAddr, gemmCell, cntCell, gemmDoneCell,
      reduceCell, topkDoneCell, outCell] at hr)

/-- Concrete initial `DistState` with cleared D5 flags (`gemm_counter = 0`,
`gemm_done_flag = 0`, `topk_done_ptr = 0`), distinct nonzero sentinels `99` on
`reduceCell 0 1`, `77` on `outCell 1 1`, and `73` on `otherAddr`. -/
noncomputable def sampleInit : DistState :=
  { (DistState.single default) with
    numRanks := 2
    cell := fun q =>
      if q = reduceCell 0 1 then MemCell.real 99
      else if q = outCell 1 1 then MemCell.real 77
      else if q = otherAddr then MemCell.real 73
      else .of .nat 0 }

theorem sampleInit_cleared : ClearedD5Flags sampleInit := by
  intro r
  refine ⟨?_, ?_, ?_⟩
  · simp [sampleInit, cntCell, reduceCell, outCell, otherAddr]
  · simp [sampleInit, gemmDoneCell, reduceCell, outCell, otherAddr]
  · simp [sampleInit, topkDoneCell, reduceCell, outCell, otherAddr]

/-- Concrete `CellWrites` instance updating `cell` directly. -/
abbrev directWrites : CellWrites := putCellWrites

/-! ### Positive instantiations -/

theorem d5_repaired_sound (reach : ShmemReach) :
    SoundLaunch (repLaunch sampleInputs1 reach directWrites) :=
  repLaunch_sound sampleInputs1 reach directWrites

theorem d5_repaired_ownRank :
    ImplementsAll (repLaunch sampleInputs1 .ownRank directWrites) sampleInit
      (d5Post sampleInputs1 sampleInit) ∧
    Completes (repLaunch sampleInputs1 .ownRank directWrites) sampleInit ∧
    CanCompleteFromEveryPrefix (repLaunch sampleInputs1 .ownRank directWrites) sampleInit :=
  d5_moe_reduce_ar sampleInputs1 .ownRank directWrites sampleInit_cleared

theorem d5_repaired_global :
    ImplementsAll (repLaunch sampleInputs1 .global directWrites) sampleInit
      (d5Post sampleInputs1 sampleInit) ∧
    Completes (repLaunch sampleInputs1 .global directWrites) sampleInit ∧
    CanCompleteFromEveryPrefix (repLaunch sampleInputs1 .global directWrites) sampleInit :=
  d5_moe_reduce_ar sampleInputs1 .global directWrites sampleInit_cleared

/-- Concrete numeric readback on every completed run of `repLaunch`:
`outCell dst 0 = 9`, `outCell dst 1 = 19`, `cntCell r = 0`, `otherAddr = 73`. -/
theorem d5_repaired_numeric_values (reach : ShmemReach)
    {sched : Schedule} {final : Config PC}
    (hrun : Run (repLaunch sampleInputs1 reach directWrites)
      ((repLaunch sampleInputs1 reach directWrites).initial sampleInit) sched final)
    (hcomp : Complete final) :
    (∀ dst : Fin 2, final.mem.cell (outCell dst.val 0) = MemCell.real 9) ∧
    (∀ dst : Fin 2, final.mem.cell (outCell dst.val 1) = MemCell.real 19) ∧
    (∀ r : Fin 2, final.mem.cell (cntCell r.val) = .of .nat 0) ∧
    final.mem.cell otherAddr = MemCell.real 73 := by
  have hpost := d5_post sampleInputs1 reach directWrites sampleInit_cleared hrun hcomp
  refine ⟨fun dst => ?_, fun dst => ?_, hpost.2.1, ?_⟩
  · have h0 := hpost.1 dst 0
    simp only [Fin.val_zero] at h0
    rw [h0, expectedOutput_eq]
    congr 1; norm_num [sampleInputs1, sampleRats1]
  · have h1 := hpost.1 dst 1
    simp only [Fin.val_one] at h1
    rw [h1, expectedOutput_eq]
    congr 1; norm_num [sampleInputs1, sampleRats1]
  · rw [hpost.2.2 otherAddr otherAddr_not_written]
    simp [sampleInit, otherAddr, reduceCell, outCell]

/-- Software BF16 exactness at every `(dst, p)` for `sampleRats1`. -/
theorem d5_repaired_bf16_exact (reach : ShmemReach)
    {sched : Schedule} {final : Config PC}
    (hrun : Run (repLaunch sampleInputs1 reach directWrites)
      ((repLaunch sampleInputs1 reach directWrites).initial sampleInit) sched final)
    (hcomp : Complete final) (dst p : Fin 2) :
    let words := fun q j => FP.round .bf16 .ieeeValue (sampleRats1 q j p) false
    ∃ z : Rat,
      (FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1))
        (FP.add .ieeeValue (words 1 0) (words 1 1))).toRat? = some z ∧
      final.mem.cell (outCell dst.val p.val) = MemCell.real (z : ℝ) := by
  refine d5_bf16_exact_coordinate sampleRats1 reach directWrites sampleInit_cleared
    hrun hcomp dst p (fun q j => FP.round .bf16 .ieeeValue (sampleRats1 q j p) false)
    ?_ ?_ ?_
  · intro q j
    fin_cases q <;> fin_cases j <;> fin_cases p <;> decide +kernel
  · intro q b
    fin_cases q <;> fin_cases p <;> cases b <;> decide +kernel
  · intro b
    fin_cases p <;> cases b <;> decide +kernel

/-- Model-level two-call reuse instantiation (`sampleInputs1` → `resetHostFlags` →
`sampleInputs2`, keeping `otherAddr = 73` preserved across both calls). -/
theorem d5_repaired_two_call_reuse (reach : ShmemReach)
    {sched₁ : Schedule} {final₁ : Config PC}
    (hrun₁ : Run (repLaunch sampleInputs1 reach directWrites)
      ((repLaunch sampleInputs1 reach directWrites).initial sampleInit) sched₁ final₁)
    (hcomp₁ : Complete final₁) :
    let init₂ := resetHostFlags final₁.mem
    ClearedD5Flags init₂ ∧
    ImplementsAll (repLaunch sampleInputs2 reach directWrites) init₂ (d5Post sampleInputs2 init₂) ∧
    Completes (repLaunch sampleInputs2 reach directWrites) init₂ ∧
    CanCompleteFromEveryPrefix (repLaunch sampleInputs2 reach directWrites) init₂ ∧
    init₂.cell otherAddr = MemCell.real 73 := by
  have h2 := d5_two_call_reuse sampleInputs1 sampleInputs2 reach directWrites
    sampleInit_cleared hrun₁ hcomp₁
  refine ⟨h2.1, h2.2.1, h2.2.2.1, h2.2.2.2.1, ?_⟩
  rw [h2.2.2.2.2 otherAddr otherAddr_not_written]
  simp [sampleInit, otherAddr, reduceCell, outCell]

/-! ### Negative-control instantiations -/

theorem d5_neg_unrepaired_counter_not_drf (reach : ShmemReach) :
    ¬ DRF (d5Launch false true sampleInputs1 reach directWrites) sampleInit :=
  unrepaired_counter_not_drf sampleInputs1 reach directWrites sampleInit_cleared

theorem d5_neg_no_pre_barrier_not_drf (reach : ShmemReach) :
    ¬ DRF (d5Launch true false sampleInputs1 reach directWrites) sampleInit :=
  no_pre_barrier_not_drf sampleInputs1 reach directWrites sampleInit_cleared

theorem d5_neg_no_pre_barrier_wrong_output (reach : ShmemReach) :
    ∃ sched final,
      Run (d5Launch true false sampleInputs1 reach directWrites)
        ((d5Launch true false sampleInputs1 reach directWrites).initial sampleInit) sched final ∧
      Complete final ∧
      final.mem.cell (outCell 1 1) ≠ MemCell.real (expectedOutput sampleInputs1 1 1) := by
  refine no_pre_barrier_wrong_output sampleInputs1 reach directWrites sampleInit_cleared ?_
  simp only [sampleInit, sampleInputs1, sampleRats1]
  norm_num

#axiomsClean d5_repaired_sound
#axiomsClean d5_repaired_ownRank
#axiomsClean d5_repaired_global
#axiomsClean d5_repaired_numeric_values
#axiomsClean d5_repaired_bf16_exact
#axiomsClean d5_repaired_two_call_reuse
#axiomsClean d5_neg_unrepaired_counter_not_drf
#axiomsClean d5_neg_no_pre_barrier_not_drf
#axiomsClean d5_neg_no_pre_barrier_wrong_output

#print_trust_assumptions d5_repaired_ownRank
#print_trust_assumptions d5_repaired_bf16_exact
#print_trust_assumptions d5_repaired_two_call_reuse
#print_trust_assumptions d5_neg_unrepaired_counter_not_drf
#print_trust_assumptions d5_neg_no_pre_barrier_wrong_output

end VeriTile.Tests.Dist.D5MoeReduceAR
