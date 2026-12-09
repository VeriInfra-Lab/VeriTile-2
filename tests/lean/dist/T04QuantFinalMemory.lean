import bench.dist.tutorials.T04.Proofs.QuantFinalMemory
import bench.dist.tutorials.T04.Proofs.QuantSafety

/-!
Public client for VeriTile-2 issue #1374: every-schedule distributed final-memory
theorems for T04 K8 repaired (`_quant_kernel_fixed`, `T04:336` + row bound on
scale mask) and K9 as written (`_dequant_kernel`, `T04:375`), plus negative
controls for the original unrepaired K8 (`_quant_kernel`).

No floating-point claim (owner decision c2 (a)): all numeric equalities are
evaluated in VeriTile's exact S3 dtype-erased real carrier (`WithBot ℝ`),
certifying exact output placement, input-element dependency, and exterior frame
preservation across every complete schedule, with no IEEE/FP8/BF16/FP32 rounding
claim.
-/

namespace VeriTile.Tests.T04QuantFinalMemory

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T04
open VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile.Bench.T04.Proofs.QuantSafety

private def concreteCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s _ _ v hne => DistState.cell_putCell_ne s hne v
  local_frame := fun s p v a => DistState.sameLocal_putCell s p v a
  commute := fun s _ _ u v hne => DistState.putCell_commute s hne u v

private def mkRegs (m : Nat) : RegFile
  | .int, [], "m" => some (Tile.scalar (m : Int))
  | _, _, _ => none

private def mkState (numRanks m : Nat) (mem : Addr → MemCell) : DistState where
  numRanks := numRanks
  cell := mem
  context := fun _ =>
    { regs := mkRegs m
      undef := fun _ _ => 0
      numPids := fun _ => 0 }

private theorem mkState_quantInit (numRanks rank gridSize m : Nat) (mem : Addr → MemCell) :
    QuantInit rank gridSize m (mkState numRanks m mem) := by
  intro _ _
  rfl

private theorem mkState_dequantInit (numRanks rank gridSize m : Nat) (mem : Addr → MemCell) :
    DequantInit rank gridSize m (mkState numRanks m mem) := by
  intro _ _
  rfl

private def noSymm : RegionName → Bool := fun _ => Bool.false

/-! ## 1. Repaired K8 (`_quant_kernel_fixed`) concrete multi-CTA fixture -/

private def k8Out : RegionName := ⟨"out"⟩
private def k8OutScale : RegionName := ⟨"out_scale"⟩
private def k8T : RegionName := ⟨"t"⟩

private theorem plain_k8Out : PlainRegion k8Out := by simp [PlainRegion, k8Out]
private theorem plain_k8OutScale : PlainRegion k8OutScale := by simp [PlainRegion, k8OutScale]
private theorem plain_k8T : PlainRegion k8T := by simp [PlainRegion, k8T]

/-- Nonzero BF16 input table for `m = 3`, `N = 4`, `G = 2`, `BM = 2` (2 CTAs:
CTA 0 owns rows 0–1; CTA 1 owns row 2 and masks tail row 3). Values are chosen
as multiples of 448 so exact S3 real scales and quantized elements simplify
cleanly:
- Row 0, Group 0 (`cols 0..1`): `[224, -448]` -> max abs `448`, scale `1`, quant `[224, -448]`
- Row 0, Group 1 (`cols 2..3`): `[896, 448]`  -> max abs `896`, scale `2`, quant `[448, 224]`
- Row 1, Group 0 (`cols 0..1`): `[-224, 112]` -> max abs `224`, scale `1/2`, quant `[-448, 224]`
- Row 1, Group 1 (`cols 2..3`): `[0, 0]`      -> max abs `0`,   scale `0`, quant `[0, 0]`
- Row 2, Group 0 (`cols 0..1`): `[1344, -672]` -> max abs `1344`, scale `3`, quant `[448, -224]`
- Row 2, Group 1 (`cols 2..3`): `[-896, 448]`  -> max abs `896`,  scale `2`, quant `[-448, 224]`
-/
private noncomputable def k8InputVal : Nat → ℝ
  | 0 => 224
  | 1 => -448
  | 2 => 896
  | 3 => 448
  | 4 => -224
  | 5 => 112
  | 6 => 0
  | 7 => 0
  | 8 => 1344
  | 9 => -672
  | 10 => -896
  | 11 => 448
  | _ => 0

private noncomputable def k8Mem (a : Addr) : MemCell :=
  if a = ⟨.global 0, k8OutScale, 6⟩ then MemCell.of .real (some 999)
  else if a = ⟨.global 0, k8Out, 12⟩ then MemCell.of .f8e4 (some 777)
  else if a = ⟨.global 1, k8Out, 0⟩ then MemCell.of .bf16 (some 555)
  else if a = ⟨.global 0, k8Out, 0⟩ then MemCell.of .f8e4 (some 17)
  else if a = ⟨.global 0, k8OutScale, 0⟩ then MemCell.of .real (some 13)
  else if a.space = .global 0 ∧ a.region = k8T then
    MemCell.of .bf16 (some (k8InputVal a.offset))
  else
    MemCell.of .real (some 0)

private noncomputable def k8InitState : DistState :=
  mkState 2 3 k8Mem

private noncomputable def k8FixedConcreteLaunch (reach : ShmemReach) : Launch Unit :=
  quantFixedLaunch k8Out k8OutScale k8T 4 2 2 0 2 noSymm reach concreteCellWrites

/-- Repaired K8 on the 2-CTA, 3-row (`m = 3, N = 4, G = 2, BM = 2`) fixture:
unconditional `SoundLaunch`, every-schedule `ImplementsAll`, `Completes`, and
`CanCompleteFromEveryPrefix` for arbitrary `reach` (both `.ownRank` and `.global`). -/
theorem k8_fixed_concrete_judgment (reach : ShmemReach) :
    SoundLaunch (k8FixedConcreteLaunch reach) ∧
    ImplementsAll (k8FixedConcreteLaunch reach) k8InitState
      (QuantPost k8Out k8OutScale k8T 4 2 3 (by decide) 0 k8InitState) ∧
    Completes (k8FixedConcreteLaunch reach) k8InitState ∧
    CanCompleteFromEveryPrefix (k8FixedConcreteLaunch reach) k8InitState := by
  have hs := quant_fixed_launch_sound k8Out k8OutScale k8T 4 2 2 0 2 noSymm reach concreteCellWrites
  have hfm := quant_fixed_launch_final_memory k8Out k8OutScale k8T 4 2 2 0 2 3
    noSymm reach concreteCellWrites k8InitState
    (by decide) (by decide) ⟨2, rfl⟩ (by decide)
    plain_k8Out plain_k8OutScale plain_k8T (by decide) (by decide) (by decide)
    (mkState_quantInit 2 0 2 3 k8Mem)
  exact ⟨hs, hfm.1, hfm.2.1, hfm.2.2⟩

private theorem sup'_fin2 (f : Fin 2 → ℝ) :
    (Finset.univ : Finset (Fin 2)).sup' ⟨⟨0, by decide⟩, Finset.mem_univ _⟩ f =
      max (f ⟨0, by decide⟩) (f ⟨1, by decide⟩) := by
  have huniv : (Finset.univ : Finset (Fin 2)) = {⟨0, by decide⟩, ⟨1, by decide⟩} := by
    ext x
    fin_cases x <;> simp
  simp [huniv]

private theorem k8_cell_t (off : Nat) :
    k8InitState.cell ⟨.global 0, k8T, off⟩ = MemCell.of .bf16 (some (k8InputVal off)) := by
  simp [k8InitState, mkState, k8Mem, k8Out, k8OutScale, k8T]

private theorem readCellReal_bf16_of (x : ℝ) :
    readCellReal .bf16 (MemCell.of .bf16 (some x)) = x := rfl

private theorem readCellReal_f8e4_of (x : ℝ) :
    readCellReal .f8e4 (MemCell.of .f8e4 (some x)) = x := rfl

private theorem readCellReal_real_of (x : ℝ) :
    readCellReal .real (MemCell.of .real (some x)) = x := rfl

/-- Concrete readback & non-vacuity for repaired K8:
1. A complete race-free run exists (`Completes`).
2. On EVERY complete run `final`, both CTA 0 (rows 0–1) and CTA 1 (row 2) write
   exact quantized elements and scales to their exact output cells, inputs on `t`
   are preserved, exterior sentinels (`out_scale[6] = 999`, `out[12] = 777`,
   remote rank `⟨.global 1, "out", 0⟩ = 555`) are preserved, and the outputs
   differ from the initial memory (non-vacuity). -/
theorem k8_fixed_concrete_readback (reach : ShmemReach) :
    (∃ sched f, Run (k8FixedConcreteLaunch reach) ((k8FixedConcreteLaunch reach).initial k8InitState) sched f ∧
      Complete f) ∧
    (∀ sched f, Run (k8FixedConcreteLaunch reach) ((k8FixedConcreteLaunch reach).initial k8InitState) sched f →
      Complete f →
      -- CTA 0 (rows 0 and 1): exact quantized outputs
      f.mem.cell ⟨.global 0, k8Out, 0⟩ = MemCell.of .f8e4 (some 224) ∧
      f.mem.cell ⟨.global 0, k8Out, 1⟩ = MemCell.of .f8e4 (some (-448)) ∧
      f.mem.cell ⟨.global 0, k8Out, 2⟩ = MemCell.of .f8e4 (some 448) ∧
      f.mem.cell ⟨.global 0, k8Out, 3⟩ = MemCell.of .f8e4 (some 224) ∧
      f.mem.cell ⟨.global 0, k8Out, 4⟩ = MemCell.of .f8e4 (some (-448)) ∧
      f.mem.cell ⟨.global 0, k8Out, 5⟩ = MemCell.of .f8e4 (some 224) ∧
      f.mem.cell ⟨.global 0, k8Out, 6⟩ = MemCell.of .f8e4 (some 0) ∧
      -- CTA 1 (row 2): exact quantized outputs
      f.mem.cell ⟨.global 0, k8Out, 8⟩ = MemCell.of .f8e4 (some 448) ∧
      f.mem.cell ⟨.global 0, k8Out, 9⟩ = MemCell.of .f8e4 (some (-224)) ∧
      f.mem.cell ⟨.global 0, k8Out, 10⟩ = MemCell.of .f8e4 (some (-448)) ∧
      f.mem.cell ⟨.global 0, k8Out, 11⟩ = MemCell.of .f8e4 (some 224) ∧
      -- CTA 0 and CTA 1: exact scales
      f.mem.cell ⟨.global 0, k8OutScale, 0⟩ = MemCell.of .real (some 1) ∧
      f.mem.cell ⟨.global 0, k8OutScale, 1⟩ = MemCell.of .real (some 2) ∧
      f.mem.cell ⟨.global 0, k8OutScale, 2⟩ = MemCell.of .real (some (1 / 2)) ∧
      f.mem.cell ⟨.global 0, k8OutScale, 3⟩ = MemCell.of .real (some 0) ∧
      f.mem.cell ⟨.global 0, k8OutScale, 4⟩ = MemCell.of .real (some 3) ∧
      f.mem.cell ⟨.global 0, k8OutScale, 5⟩ = MemCell.of .real (some 2) ∧
      -- Input preserved
      f.mem.cell ⟨.global 0, k8T, 0⟩ = MemCell.of .bf16 (some 224) ∧
      f.mem.cell ⟨.global 0, k8T, 8⟩ = MemCell.of .bf16 (some 1344) ∧
      -- Exterior sentinels preserved (including `out_scale[6]`, which original K8 clobbers!)
      f.mem.cell ⟨.global 0, k8OutScale, 6⟩ = MemCell.of .real (some 999) ∧
      f.mem.cell ⟨.global 0, k8Out, 12⟩ = MemCell.of .f8e4 (some 777) ∧
      f.mem.cell ⟨.global 1, k8Out, 0⟩ = MemCell.of .bf16 (some 555) ∧
      -- Non-vacuity: outputs genuinely changed from initial memory
      f.mem.cell ⟨.global 0, k8Out, 0⟩ ≠ k8InitState.cell ⟨.global 0, k8Out, 0⟩ ∧
      f.mem.cell ⟨.global 0, k8OutScale, 0⟩ ≠ k8InitState.cell ⟨.global 0, k8OutScale, 0⟩) := by
  obtain ⟨_, hImpl, hComp, _⟩ := k8_fixed_concrete_judgment reach
  refine ⟨?_, ?_⟩
  · obtain ⟨sched, f, hrun, hc, _⟩ := hComp
    exact ⟨sched, f, hrun, hc⟩
  · intro sched f hrun hc
    obtain ⟨hOut, hSc, hFrame⟩ := hImpl.2 sched f hrun hc
    have hO := fun r (hr : r < 3) col (hcol : col < 4) => hOut r hr col hcol
    have hS := fun r (hr : r < 3) g (hg : g < 2) => hSc r hr g hg
    have hOutEval : ∀ r (hr : r < 3) col (hcol : col < 4),
        f.mem.cell ⟨.global 0, k8Out, r * 4 + col⟩ =
          MemCell.of .f8e4 (some (k8InputVal (r * 4 + (col / 2) * 2 + col % 2) /
            (max |k8InputVal (r * 4 + (col / 2) * 2 + 0)| |k8InputVal (r * 4 + (col / 2) * 2 + 1)| * (1 / 448)))) := by
      intro r hr col hcol
      rw [hO r hr col hcol]
      simp only [quantElemCell, quantElemVal, quantGroupScale, k8_cell_t, readCellReal_bf16_of,
        sup'_fin2]
    have hScEval : ∀ r (hr : r < 3) g (hg : g < 2),
        f.mem.cell ⟨.global 0, k8OutScale, r * 2 + g⟩ =
          MemCell.of .real (some
            (max |k8InputVal (r * 4 + g * 2 + 0)| |k8InputVal (r * 4 + g * 2 + 1)| * (1 / 448))) := by
      intro r hr g hg
      rw [hS r hr g hg]
      simp only [quantScaleCell, quantGroupScale, k8_cell_t, readCellReal_bf16_of, sup'_fin2]
    have hOut0 : f.mem.cell ⟨.global 0, k8Out, 0⟩ = MemCell.of .f8e4 (some 224) := by
      simpa [k8InputVal] using (hOutEval 0 (by decide) 0 (by decide)).trans (by norm_num [k8InputVal])
    have hSc0 : f.mem.cell ⟨.global 0, k8OutScale, 0⟩ = MemCell.of .real (some 1) := by
      simpa [k8InputVal] using (hScEval 0 (by decide) 0 (by decide)).trans (by norm_num [k8InputVal])
    have hInitOut0 : k8InitState.cell ⟨.global 0, k8Out, 0⟩ = MemCell.of .f8e4 (some 17) := by
      simp [k8InitState, mkState, k8Mem, k8Out, k8OutScale]
    have hInitSc0 : k8InitState.cell ⟨.global 0, k8OutScale, 0⟩ = MemCell.of .real (some 13) := by
      simp [k8InitState, mkState, k8Mem, k8Out, k8OutScale]
    refine ⟨hOut0,
      by simpa [k8InputVal] using (hOutEval 0 (by decide) 1 (by decide)).trans (by norm_num [k8InputVal]),
      by simpa [k8InputVal] using (hOutEval 0 (by decide) 2 (by decide)).trans (by norm_num [k8InputVal]),
      by simpa [k8InputVal] using (hOutEval 0 (by decide) 3 (by decide)).trans (by norm_num [k8InputVal]),
      by simpa [k8InputVal] using (hOutEval 1 (by decide) 0 (by decide)).trans (by norm_num [k8InputVal]),
      by simpa [k8InputVal] using (hOutEval 1 (by decide) 1 (by decide)).trans (by norm_num [k8InputVal]),
      by simpa [k8InputVal] using (hOutEval 1 (by decide) 2 (by decide)).trans (by norm_num [k8InputVal]),
      by simpa [k8InputVal] using (hOutEval 2 (by decide) 0 (by decide)).trans (by norm_num [k8InputVal]),
      by simpa [k8InputVal] using (hOutEval 2 (by decide) 1 (by decide)).trans (by norm_num [k8InputVal]),
      by simpa [k8InputVal] using (hOutEval 2 (by decide) 2 (by decide)).trans (by norm_num [k8InputVal]),
      by simpa [k8InputVal] using (hOutEval 2 (by decide) 3 (by decide)).trans (by norm_num [k8InputVal]),
      hSc0,
      by simpa [k8InputVal] using (hScEval 0 (by decide) 1 (by decide)).trans (by norm_num [k8InputVal]),
      by simpa [k8InputVal] using (hScEval 1 (by decide) 0 (by decide)).trans (by norm_num [k8InputVal]),
      by simpa [k8InputVal] using (hScEval 1 (by decide) 1 (by decide)).trans (by norm_num [k8InputVal]),
      by simpa [k8InputVal] using (hScEval 2 (by decide) 0 (by decide)).trans (by norm_num [k8InputVal]),
      by simpa [k8InputVal] using (hScEval 2 (by decide) 1 (by decide)).trans (by norm_num [k8InputVal]),
      ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [hFrame ⟨.global 0, k8T, 0⟩
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))]
      simp [k8_cell_t, k8InputVal]
    · rw [hFrame ⟨.global 0, k8T, 8⟩
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))]
      simp [k8_cell_t, k8InputVal]
    · rw [hFrame ⟨.global 0, k8OutScale, 6⟩
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))
        (fun r hr g hg heq => by injection heq with _ _ hoff; omega)]
      simp [k8InitState, mkState, k8Mem]
    · rw [hFrame ⟨.global 0, k8Out, 12⟩
        (fun r hr c hc heq => by injection heq with _ _ hoff; omega)
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))]
      simp [k8InitState, mkState, k8Mem, k8Out, k8OutScale]
    · rw [hFrame ⟨.global 1, k8Out, 0⟩
        (fun _ _ _ _ heq => by injection heq with hspace _ _; exact absurd hspace (by decide))
        (fun _ _ _ _ heq => by injection heq with hspace _ _; exact absurd hspace (by decide))]
      simp [k8InitState, mkState, k8Mem, k8Out, k8OutScale]
    · rw [hOut0, hInitOut0]
      intro heq
      have h1 := congrArg (fun c => readCellReal .f8e4 c) heq
      simp only [readCellReal_f8e4_of] at h1
      norm_num at h1
    · rw [hSc0, hInitSc0]
      intro heq
      have h1 := congrArg (fun c => readCellReal .real c) heq
      simp only [readCellReal_real_of] at h1
      norm_num at h1

/-! ## 2. Original unrepaired K8 (`_quant_kernel`) negative controls -/

private noncomputable def k8PinnedConcreteLaunch (reach : ShmemReach) : Launch Unit :=
  quantPinnedLaunch k8Out k8OutScale k8T 4 2 2 0 2 noSymm reach concreteCellWrites

/-- On the exact same `m = 3, N = 4, G = 2, BM = 2` fixture `k8InitState` (where
repaired K8 preserves `out_scale[6] = 999`), the pinned unrepaired K8 launch
admits a complete run that overwrites `out_scale[6]` to `0` and fails
`ImplementsAll` against `QuantPost`. -/
theorem k8_pinned_concrete_not_implementsAll (reach : ShmemReach) :
    (∃ sched f,
      Run (k8PinnedConcreteLaunch reach) ((k8PinnedConcreteLaunch reach).initial k8InitState) sched f ∧
      Complete f ∧
      f.mem.cell ⟨.global 0, k8OutScale, 6⟩ = MemCell.of .real (some 0)) ∧
    ¬ ImplementsAll (k8PinnedConcreteLaunch reach) k8InitState
        (QuantPost k8Out k8OutScale k8T 4 2 3 (by decide) 0 k8InitState) := by
  have hSentinel : k8InitState.cell ⟨.global 0, k8OutScale, 6⟩ ≠ MemCell.of .real (some 0) := by
    simp only [k8InitState, mkState, k8Mem, ↓reduceIte]
    intro heq
    have h1 := congrArg (fun c => readCellReal .real c) heq
    simp only [readCellReal_real_of] at h1
    norm_num at h1
  refine ⟨?_, ?_⟩
  · simpa [k8PinnedConcreteLaunch] using
      quant_pinned_launch_clobbers_oob k8Out k8OutScale k8T 4 2 2 0 2 3
        noSymm reach concreteCellWrites k8InitState
        (by decide) (by decide) (by decide) (by decide) (by decide)
        plain_k8Out plain_k8OutScale plain_k8T (by decide) (by decide) (by decide)
        (mkState_quantInit 2 0 2 3 k8Mem)
  · exact quant_pinned_launch_not_implementsAll k8Out k8OutScale k8T 4 2 2 0 2 3
      noSymm reach concreteCellWrites k8InitState
      (by decide) (by decide) (by decide) (by decide) (by decide)
      plain_k8Out plain_k8OutScale plain_k8T (by decide) (by decide) (by decide)
      (mkState_quantInit 2 0 2 3 k8Mem) hSentinel

/-! ## 3. Host-constants K8 comparison (`BM = 16, FP8_GSIZE = 128, m = 17, N = 256`) -/

private noncomputable def k8HostM17Mem (a : Addr) : MemCell :=
  if a = ⟨.global 0, k8OutScale, 34⟩ then MemCell.of .real (some 999)
  else if a.space = .global 0 ∧ a.region = k8T then MemCell.of .bf16 (some 448)
  else MemCell.of .real (some 0)

private noncomputable def k8HostM17State : DistState :=
  mkState 1 17 k8HostM17Mem

/-- Host-constants (`T04:410–420`: `BM = 16, FP8_GSIZE = 128`) instantiation for
`m = 17, N = 256` (`grid = (2,)`): repaired K8 satisfies `ImplementsAll`,
`Completes`, and `CanCompleteFromEveryPrefix`, preserving the exterior cell
`out_scale[34] = 999` on every complete schedule, whereas pinned unrepaired K8
clobbers `out_scale[34]` to `0`, refuting `ImplementsAll` (matching
`QuantSafety.quant_not_memory_safe` on CTA 1). -/
theorem k8_host_m17_fixed_vs_pinned (reach : ShmemReach) :
    let lFixed := quantFixedLaunch k8Out k8OutScale k8T 256 128 16 0 ((17 + 16 - 1) / 16)
      noSymm reach concreteCellWrites
    let lPinned := quantPinnedLaunch k8Out k8OutScale k8T 256 128 16 0 ((17 + 16 - 1) / 16)
      noSymm reach concreteCellWrites
    let post := QuantPost k8Out k8OutScale k8T 256 128 17 (by decide) 0 k8HostM17State
    (ImplementsAll lFixed k8HostM17State post ∧
      Completes lFixed k8HostM17State ∧
      CanCompleteFromEveryPrefix lFixed k8HostM17State ∧
      (∀ sched f, Run lFixed (lFixed.initial k8HostM17State) sched f → Complete f →
        f.mem.cell ⟨.global 0, k8OutScale, 34⟩ = MemCell.of .real (some 999))) ∧
    ¬ ImplementsAll lPinned k8HostM17State post ∧
    ¬ AccessesWithin (k8Ok k8Out k8OutScale k8T 256 128 17)
        (_quant_kernel k8Out k8OutScale k8T 256 128 16).toAlgKernel.body
        (k8HostM17State.view (gridAgent 0 1)) := by
  have hFixed := quant_fixed_host_launch_final_memory k8Out k8OutScale k8T 256 0 17
    noSymm reach concreteCellWrites k8HostM17State
    ⟨2, rfl⟩ plain_k8Out plain_k8OutScale plain_k8T (by decide) (by decide) (by decide)
    (mkState_quantInit 1 0 ((17 + 16 - 1) / 16) 17 k8HostM17Mem)
  have hSentinel : k8HostM17State.cell ⟨.global 0, k8OutScale, 17 * (256 / 128)⟩ ≠
      MemCell.of .real (some 0) := by
    simp only [k8HostM17State, mkState, k8HostM17Mem, show 17 * (256 / 128) = 34 from rfl, ↓reduceIte]
    intro heq
    have h1 := congrArg (fun c => readCellReal .real c) heq
    simp only [readCellReal_real_of] at h1
    norm_num at h1
  have hPinnedNot := quant_pinned_launch_not_implementsAll k8Out k8OutScale k8T 256 128 16 0
    ((17 + 16 - 1) / 16) 17 noSymm reach concreteCellWrites k8HostM17State
    (by decide) (by decide) (by decide) (by decide) (by decide)
    plain_k8Out plain_k8OutScale plain_k8T (by decide) (by decide) (by decide)
    (mkState_quantInit 1 0 ((17 + 16 - 1) / 16) 17 k8HostM17Mem) hSentinel
  have hNotSafe := quant_not_memory_safe k8Out k8OutScale k8T 256 128 16 17
    (k8HostM17State.view (gridAgent 0 1)) rfl rfl
    (by decide) (by decide) (by decide) (by decide) (by decide)
  refine ⟨⟨hFixed.1, hFixed.2.1, hFixed.2.2, ?_⟩, hPinnedNot, hNotSafe⟩
  intro sched f hrun hc
  have hFrame := (hFixed.1.2 sched f hrun hc).2.2 ⟨.global 0, k8OutScale, 34⟩
    (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))
    (fun r hr g hg heq => by injection heq with _ _ hoff; omega)
  rw [hFrame]
  simp [k8HostM17State, mkState, k8HostM17Mem]

/-! ## 4. K9 (`_dequant_kernel` as written) concrete multi-CTA fixture -/

private def k9Out : RegionName := ⟨"out"⟩
private def k9Input : RegionName := ⟨"input"⟩
private def k9Scales : RegionName := ⟨"scales"⟩

private theorem plain_k9Out : PlainRegion k9Out := by simp [PlainRegion, k9Out]
private theorem plain_k9Input : PlainRegion k9Input := by simp [PlainRegion, k9Input]
private theorem plain_k9Scales : PlainRegion k9Scales := by simp [PlainRegion, k9Scales]

/-- Nonzero FP8 inputs and distinct FP32 group scales for `m = 3, N = 4, G = 2, BM = 2`
(2 CTAs: CTA 0 owns rows 0–1; CTA 1 owns row 2 and masks tail row 3):
- Row 0: `input = [6, -10 | 4, 7]`,  `scales = [3, 5]`  -> `out = [18, -30, 20, 35]`
- Row 1: `input = [-2, 9  | 3, -5]`, `scales = [11, 2]` -> `out = [-22, 99, 6, -10]`
- Row 2: `input = [8, -4  | 12, 1]`, `scales = [7, 4]`  -> `out = [56, -28, 48, 4]`
-/
private noncomputable def k9InputVal : Nat → ℝ
  | 0 => 6
  | 1 => -10
  | 2 => 4
  | 3 => 7
  | 4 => -2
  | 5 => 9
  | 6 => 3
  | 7 => -5
  | 8 => 8
  | 9 => -4
  | 10 => 12
  | 11 => 1
  | _ => 0

private noncomputable def k9ScaleVal : Nat → ℝ
  | 0 => 3
  | 1 => 5
  | 2 => 11
  | 3 => 2
  | 4 => 7
  | 5 => 4
  | _ => 0

private noncomputable def k9Mem (a : Addr) : MemCell :=
  if a = ⟨.global 0, k9Out, 12⟩ then MemCell.of .bf16 (some 777)
  else if a = ⟨.global 0, k9Scales, 6⟩ then MemCell.of .real (some 999)
  else if a = ⟨.global 1, k9Out, 0⟩ then MemCell.of .bf16 (some 555)
  else if a = ⟨.global 0, k9Out, 0⟩ then MemCell.of .bf16 (some 17)
  else if a.space = .global 0 ∧ a.region = k9Input then
    MemCell.of .f8e4 (some (k9InputVal a.offset))
  else if a.space = .global 0 ∧ a.region = k9Scales then
    MemCell.of .real (some (k9ScaleVal a.offset))
  else
    MemCell.of .real (some 0)

private noncomputable def k9InitState : DistState :=
  mkState 2 3 k9Mem

private noncomputable def k9ConcreteLaunch (reach : ShmemReach) : Launch Unit :=
  dequantLaunch k9Out k9Input k9Scales 4 2 2 0 2 noSymm reach concreteCellWrites

/-- K9 (`_dequant_kernel` as written) on the 2-CTA, 3-row (`m = 3, N = 4, G = 2, BM = 2`)
fixture: unconditional `SoundLaunch`, every-schedule `ImplementsAll`, `Completes`, and
`CanCompleteFromEveryPrefix` for arbitrary `reach`. -/
theorem k9_concrete_judgment (reach : ShmemReach) :
    SoundLaunch (k9ConcreteLaunch reach) ∧
    ImplementsAll (k9ConcreteLaunch reach) k9InitState
      (DequantPost k9Out k9Input k9Scales 4 2 3 0 k9InitState) ∧
    Completes (k9ConcreteLaunch reach) k9InitState ∧
    CanCompleteFromEveryPrefix (k9ConcreteLaunch reach) k9InitState := by
  have hs := dequant_launch_sound k9Out k9Input k9Scales 4 2 2 0 2 noSymm reach concreteCellWrites
  have hfm := dequant_launch_final_memory k9Out k9Input k9Scales 4 2 2 0 2 3
    noSymm reach concreteCellWrites k9InitState
    (by decide) (by decide) ⟨2, rfl⟩ (by decide)
    plain_k9Out plain_k9Input plain_k9Scales (by decide) (by decide)
    (mkState_dequantInit 2 0 2 3 k9Mem)
  exact ⟨hs, hfm.1, hfm.2.1, hfm.2.2⟩

private theorem k9_cell_input (off : Nat) :
    k9InitState.cell ⟨.global 0, k9Input, off⟩ = MemCell.of .f8e4 (some (k9InputVal off)) := by
  simp [k9InitState, mkState, k9Mem, k9Out, k9Input, k9Scales]

private theorem k9_cell_scales (off : Nat) (hne : off ≠ 6) :
    k9InitState.cell ⟨.global 0, k9Scales, off⟩ = MemCell.of .real (some (k9ScaleVal off)) := by
  simp [k9InitState, mkState, k9Mem, k9Out, k9Input, k9Scales, hne]

/-- Concrete readback & non-vacuity for K9 (`_dequant_kernel` as written):
1. A complete race-free run exists (`Completes`).
2. On EVERY complete run `final`, both CTA 0 (rows 0–1) and CTA 1 (row 2) write
   exact dequantized BF16 cells `input[r*N+c] * scales[r*(N/G)+c/G]`, inputs and
   scales are preserved, exterior sentinels (`out[12] = 777`, `scales[6] = 999`,
   remote rank `⟨.global 1, "out", 0⟩ = 555`) are preserved, and `out[0]` changes
   from `17` to `18` (non-vacuity). -/
theorem k9_concrete_readback (reach : ShmemReach) :
    (∃ sched f, Run (k9ConcreteLaunch reach) ((k9ConcreteLaunch reach).initial k9InitState) sched f ∧
      Complete f) ∧
    (∀ sched f, Run (k9ConcreteLaunch reach) ((k9ConcreteLaunch reach).initial k9InitState) sched f →
      Complete f →
      -- CTA 0 (rows 0 and 1): exact dequantized outputs
      f.mem.cell ⟨.global 0, k9Out, 0⟩ = MemCell.of .bf16 (some 18) ∧
      f.mem.cell ⟨.global 0, k9Out, 1⟩ = MemCell.of .bf16 (some (-30)) ∧
      f.mem.cell ⟨.global 0, k9Out, 2⟩ = MemCell.of .bf16 (some 20) ∧
      f.mem.cell ⟨.global 0, k9Out, 3⟩ = MemCell.of .bf16 (some 35) ∧
      f.mem.cell ⟨.global 0, k9Out, 4⟩ = MemCell.of .bf16 (some (-22)) ∧
      f.mem.cell ⟨.global 0, k9Out, 5⟩ = MemCell.of .bf16 (some 99) ∧
      f.mem.cell ⟨.global 0, k9Out, 6⟩ = MemCell.of .bf16 (some 6) ∧
      f.mem.cell ⟨.global 0, k9Out, 7⟩ = MemCell.of .bf16 (some (-10)) ∧
      -- CTA 1 (row 2): exact dequantized outputs
      f.mem.cell ⟨.global 0, k9Out, 8⟩ = MemCell.of .bf16 (some 56) ∧
      f.mem.cell ⟨.global 0, k9Out, 9⟩ = MemCell.of .bf16 (some (-28)) ∧
      f.mem.cell ⟨.global 0, k9Out, 10⟩ = MemCell.of .bf16 (some 48) ∧
      f.mem.cell ⟨.global 0, k9Out, 11⟩ = MemCell.of .bf16 (some 4) ∧
      -- Inputs & scales preserved
      f.mem.cell ⟨.global 0, k9Input, 0⟩ = MemCell.of .f8e4 (some 6) ∧
      f.mem.cell ⟨.global 0, k9Scales, 4⟩ = MemCell.of .real (some 7) ∧
      -- Exterior sentinels preserved
      f.mem.cell ⟨.global 0, k9Out, 12⟩ = MemCell.of .bf16 (some 777) ∧
      f.mem.cell ⟨.global 0, k9Scales, 6⟩ = MemCell.of .real (some 999) ∧
      f.mem.cell ⟨.global 1, k9Out, 0⟩ = MemCell.of .bf16 (some 555) ∧
      -- Non-vacuity: `out[0]` changed from 17 to 18
      f.mem.cell ⟨.global 0, k9Out, 0⟩ ≠ k9InitState.cell ⟨.global 0, k9Out, 0⟩) := by
  obtain ⟨_, hImpl, hComp, _⟩ := k9_concrete_judgment reach
  refine ⟨?_, ?_⟩
  · obtain ⟨sched, f, hrun, hc, _⟩ := hComp
    exact ⟨sched, f, hrun, hc⟩
  · intro sched f hrun hc
    obtain ⟨hOut, hFrame⟩ := hImpl.2 sched f hrun hc
    have hOutEval : ∀ r (hr : r < 3) col (hcol : col < 4),
        f.mem.cell ⟨.global 0, k9Out, r * 4 + col⟩ =
          MemCell.of .bf16 (some (k9InputVal (r * 4 + col) * k9ScaleVal (r * 2 + col / 2))) := by
      intro r hr col hcol
      rw [hOut r hr col hcol]
      have hne : r * 2 + col / 2 ≠ 6 := by omega
      simp only [dequantElemCell, dequantElemVal, k9_cell_input, k9_cell_scales _ hne,
        readCellReal_f8e4_of, readCellReal_real_of]
    have hOut0 : f.mem.cell ⟨.global 0, k9Out, 0⟩ = MemCell.of .bf16 (some 18) := by
      simpa [k9InputVal, k9ScaleVal] using
        (hOutEval 0 (by decide) 0 (by decide)).trans (by norm_num [k9InputVal, k9ScaleVal])
    have hInitOut0 : k9InitState.cell ⟨.global 0, k9Out, 0⟩ = MemCell.of .bf16 (some 17) := by
      simp [k9InitState, mkState, k9Mem, k9Out, k9Scales]
    refine ⟨hOut0,
      by simpa [k9InputVal, k9ScaleVal] using (hOutEval 0 (by decide) 1 (by decide)).trans (by norm_num [k9InputVal, k9ScaleVal]),
      by simpa [k9InputVal, k9ScaleVal] using (hOutEval 0 (by decide) 2 (by decide)).trans (by norm_num [k9InputVal, k9ScaleVal]),
      by simpa [k9InputVal, k9ScaleVal] using (hOutEval 0 (by decide) 3 (by decide)).trans (by norm_num [k9InputVal, k9ScaleVal]),
      by simpa [k9InputVal, k9ScaleVal] using (hOutEval 1 (by decide) 0 (by decide)).trans (by norm_num [k9InputVal, k9ScaleVal]),
      by simpa [k9InputVal, k9ScaleVal] using (hOutEval 1 (by decide) 1 (by decide)).trans (by norm_num [k9InputVal, k9ScaleVal]),
      by simpa [k9InputVal, k9ScaleVal] using (hOutEval 1 (by decide) 2 (by decide)).trans (by norm_num [k9InputVal, k9ScaleVal]),
      by simpa [k9InputVal, k9ScaleVal] using (hOutEval 1 (by decide) 3 (by decide)).trans (by norm_num [k9InputVal, k9ScaleVal]),
      by simpa [k9InputVal, k9ScaleVal] using (hOutEval 2 (by decide) 0 (by decide)).trans (by norm_num [k9InputVal, k9ScaleVal]),
      by simpa [k9InputVal, k9ScaleVal] using (hOutEval 2 (by decide) 1 (by decide)).trans (by norm_num [k9InputVal, k9ScaleVal]),
      by simpa [k9InputVal, k9ScaleVal] using (hOutEval 2 (by decide) 2 (by decide)).trans (by norm_num [k9InputVal, k9ScaleVal]),
      by simpa [k9InputVal, k9ScaleVal] using (hOutEval 2 (by decide) 3 (by decide)).trans (by norm_num [k9InputVal, k9ScaleVal]),
      ?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [hFrame ⟨.global 0, k9Input, 0⟩
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))]
      simp [k9_cell_input, k9InputVal]
    · rw [hFrame ⟨.global 0, k9Scales, 4⟩
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))]
      simp [k9_cell_scales 4 (by decide), k9ScaleVal]
    · rw [hFrame ⟨.global 0, k9Out, 12⟩
        (fun r hr c hc heq => by injection heq with _ _ hoff; omega)]
      simp [k9InitState, mkState, k9Mem]
    · rw [hFrame ⟨.global 0, k9Scales, 6⟩
        (fun _ _ _ _ heq => by injection heq with _ hreg _; exact absurd hreg (by decide))]
      simp [k9InitState, mkState, k9Mem, k9Out, k9Scales]
    · rw [hFrame ⟨.global 1, k9Out, 0⟩
        (fun _ _ _ _ heq => by injection heq with hspace _ _; exact absurd hspace (by decide))]
      simp [k9InitState, mkState, k9Mem, k9Out, k9Scales]
    · rw [hOut0, hInitOut0]
      intro heq
      have h1 := congrArg (fun c => readCellReal .bf16 c) heq
      simp only [readCellReal_bf16_of] at h1
      norm_num at h1

/-! ## 5. Host-constants K9 instantiation (`BM = 16, FP8_GSIZE = 128, m = 17, N = 256`) -/

private noncomputable def k9HostM17Mem (a : Addr) : MemCell :=
  if a = ⟨.global 0, k9Out, 4352⟩ then MemCell.of .bf16 (some 777)
  else if a = ⟨.global 0, k9Input, 4224⟩ then MemCell.of .f8e4 (some 7)
  else if a = ⟨.global 0, k9Scales, 33⟩ then MemCell.of .real (some 5)
  else MemCell.of .real (some 0)

private noncomputable def k9HostM17State : DistState :=
  mkState 1 17 k9HostM17Mem

/-- Host-constants (`T04:423–428`: `BM = 16, FP8_GSIZE = 128`) instantiation for
K9 at `m = 17, N = 256` (`grid = (2,)`): proves `ImplementsAll`, `Completes`,
and `CanCompleteFromEveryPrefix`, reads back exact CTA 1 output cell
`(row 16, col 128) = offset 4224` (`7 * 5 = 35`), and preserves the exterior
sentinel `out[4352] = 777` (one past `17 * 256`). -/
theorem k9_host_m17_readback (reach : ShmemReach) :
    let l := dequantLaunch k9Out k9Input k9Scales 256 128 16 0 ((17 + 16 - 1) / 16)
      noSymm reach concreteCellWrites
    ImplementsAll l k9HostM17State (DequantPost k9Out k9Input k9Scales 256 128 17 0 k9HostM17State) ∧
    Completes l k9HostM17State ∧
    CanCompleteFromEveryPrefix l k9HostM17State ∧
    (∀ sched f, Run l (l.initial k9HostM17State) sched f → Complete f →
      f.mem.cell ⟨.global 0, k9Out, 4224⟩ = MemCell.of .bf16 (some 35) ∧
      f.mem.cell ⟨.global 0, k9Out, 4352⟩ = MemCell.of .bf16 (some 777)) := by
  have hfm := dequant_host_launch_final_memory k9Out k9Input k9Scales 256 0 17
    noSymm reach concreteCellWrites k9HostM17State
    ⟨2, rfl⟩ plain_k9Out plain_k9Input plain_k9Scales (by decide) (by decide)
    (mkState_dequantInit 1 0 ((17 + 16 - 1) / 16) 17 k9HostM17Mem)
  refine ⟨hfm.1, hfm.2.1, hfm.2.2, ?_⟩
  intro sched f hrun hc
  obtain ⟨hOut, hFrame⟩ := hfm.1.2 sched f hrun hc
  constructor
  · have h := hOut 16 (by decide) 128 (by decide)
    rw [show 16 * 256 + 128 = 4224 from rfl, show 16 * (256 / 128) + 128 / 128 = 33 from rfl] at h
    rw [h]
    simp only [dequantElemCell, dequantElemVal, k9HostM17State, mkState, k9HostM17Mem,
      k9Out, k9Input, k9Scales]
    norm_num [readCellReal_f8e4_of, readCellReal_real_of]
  · rw [hFrame ⟨.global 0, k9Out, 4352⟩
      (fun r hr c hc heq => by injection heq with _ _ hoff; omega)]
    simp [k9HostM17State, mkState, k9HostM17Mem]

/-! ## Axiom & Trust Audits on All Client Theorems -/

#axiomsClean k8_fixed_concrete_judgment
#axiomsClean k8_fixed_concrete_readback
#axiomsClean k8_pinned_concrete_not_implementsAll
#axiomsClean k8_host_m17_fixed_vs_pinned
#axiomsClean k9_concrete_judgment
#axiomsClean k9_concrete_readback
#axiomsClean k9_host_m17_readback

#print_trust_assumptions k8_fixed_concrete_judgment
#print_trust_assumptions k8_fixed_concrete_readback
#print_trust_assumptions k8_pinned_concrete_not_implementsAll
#print_trust_assumptions k8_host_m17_fixed_vs_pinned
#print_trust_assumptions k9_concrete_judgment
#print_trust_assumptions k9_concrete_readback
#print_trust_assumptions k9_host_m17_readback

end VeriTile.Tests.T04QuantFinalMemory
