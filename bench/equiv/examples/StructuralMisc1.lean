import bench.tritonbench_g.fifth_order_sph_harmonics.Kernels
import bench.tritonbench_g.fused_recurrent_hgrn.Kernels
import bench.tritonbench_g.fused_recurrent_retention.Kernels
import bench.tritonbench_g.index_select_bwd.Kernels
import bench.tritonbench_g.isfinite_kernel.Kernels
import bench.tritonbench_g.kv_cache_filling.Kernels
import bench.tritonbench_g.masked_add_cuda.Kernels
import bench.tritonbench_g.pow_scalar_tensor.Kernels
import bench.tritonbench_g.triton_conv2d_fwd.Kernels
import bench.tritonbench_g.uniform_sampling.Kernels
import VeriTile.Triton.Launch.Composition
import VeriTile.Triton.Memory.Locality
import VeriTile.Triton.Float.Structural
import VeriTile.Triton.Float.OrdinaryProgramIO
import VeriTile.Triton.Float.SignedCast
import VeriTile.Triton.Float.UnsignedCast
import VeriTile.Triton.Float.FixedInteger
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Issue #2694 Batch 7: Opaque-FP Structural Proofs for Final 10 Triton Kernels

Proves purely structural properties — **zero floating-point value, rounding, NaN, or tie claims** —
directly on the quoted original Triton kernels on `main` under `bench/tritonbench_g/<row>/Kernels.lean`
for the final 10 supplemental Triton rows of #2694:

1. `fifth_order_sph_harmonics` (`FifthOrderSphHarmonics.forwardPastedKernel`,
   `backwardPastedKernel`)
2. `fused_recurrent_hgrn` (`FusedRecurrentHgrn.forwardKernel`, `backwardKernel`, all
   `USE_INITIAL_STATE` / `STORE_FINAL_STATE` / `USE_FINAL_GRAD` flags)
3. `fused_recurrent_retention` (`FusedRecurrentRetention.Surface.forwardKernel`,
   `backwardKernel`, all `USE_INITIAL_STATE` / `STORE_FINAL_STATE` / `USE_FINAL_GRAD` flags)
4. `index_select_bwd` (`IndexSelectBwd.sourceKernel` and `adaptiveKernel` on the wrapper's
   single-program slice grid `(1,)`)
5. `isfinite_kernel` (`IsfiniteKernel.sourceKernel` for both `.single` / `source32` and
   `.double` / `source64`; records the `toAlgorithm?` non-erasure for `libdevice finite
   classification` and proves full opaque-FP `GridStructuralFP` on `FP.Structural.OrdinaryRun`)
6. `kv_cache_filling` (`KvCacheFilling.original0Kernel` via `GridStructuralIndirect` on
   `Kernel.GridLaunchedOrdinary`, plus `original8Kernel` and `original4Kernel` via
   `GridStructuralIndirectFP` on `FP.Structural.OrdinaryRun` under wrapper-verified injective
   `DST` metadata; `toAlgorithm?` holds for all three policies while policy 8 / policy 4
   quantization uses `Op.floatToNat` which executes in `FP.Structural`)
7. `masked_add_cuda` (`MaskedAddCuda.sourceKernel` across both `.int32` and `.int64`
   `MaskStorage` profiles)
8. `pow_scalar_tensor` (`PowScalarTensor.Checked.originalKernel` across both
   `one_tile_per_cta = Bool.true` (`oneTileKernel`) and `one_tile_per_cta = Bool.false`
   (`gridStrideKernel`))
9. `triton_conv2d_fwd` (`Conv2d.Pasted.originalKernel` across all `dtype : FloatDType`,
   `fp16 : Bool`, and `tf32 : Bool`, covering `KernelHalf.source`, `KernelDefault.source`,
   and `KernelSource.kernel`)
10. `uniform_sampling` (`UniformSampling.runtimeKernel` / `kernel`; records the `toAlgorithm?`
    non-erasure for `ComputeOp.bitcast .uint32 .fp32` and proves full opaque-FP
    `GridStructuralFP` on `FP.Structural.OrdinaryRun` with empty read domain)

Every proved kernel establishes:
- Exact `toAlgorithm? = Except.ok k.toAlgKernel` (or explicit `toAlgorithm?` non-erasure plus
  direct `FP.Structural.OrdinaryRun` semantics for compute-level bitcast / `libdevice` /
  `floatToNat` ops),
- Whole-grid ordinary launch existence (`Kernel.GridLaunchedOrdinary` or
  `FP.Structural.OrdinaryRun`),
- Arithmetically derived pairwise cross-program write-disjointness (zero disjointness
  self-premises),
- Public per-kernel in-bounds write containment (`*_foot_inBounds` and the `in_bounds` field
  of `GridStructural` / `GridStructuralIndirect` / `GridStructuralFP` /
  `GridStructuralIndirectFP`),
- Whole-grid exterior write frame preservation,
- Tight per-program read-domain locality (`prog_read_locality` and `merged_read_locality`),
- Concrete zero-binder non-vacuity witnesses discharging all premises.
-/

namespace VeriTile.Bench.Equiv.Examples.StructuralMisc1

open VeriTile.Triton

noncomputable section
set_option maxRecDepth 32768
set_option maxHeartbeats 800000
set_option linter.unusedSimpArgs false

/-! ## Section 0: Shared Opaque-FP Structural Engine -/

attribute [local simp] ComputeKernel.toAlgKernel ComputeKernel.toAlgorithm?
  ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm?
  ComputeOp.toAlgorithm? ComputeDType.eraseDType Except.bind bind
  ComputeKernel.withScalarArguments ScalarArgument.statement
  ScalarArgument.fp32 ScalarArgument.integer ComputeKernel.inputs ComputeKernel.outputs
  ComputeKernel.surfaceBody

/-- Whole-grid structural contract for a projected Triton kernel `k` over grid `g` with
per-program owned output footprint `own`, tight per-program read domain `readDom`, and
wrapper allocation extent map `alloc`. Makes zero floating-point value claims. -/
structure GridStructural (k : Kernel) (g : Grid)
    (own readDom : GridIndex g → WriteFootprint) (alloc : RegionName → Nat)
    (s : BlockState) : Prop where
  /-- An ordinary disjoint-write whole-grid launch exists. -/
  launch_exists : ∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)
  /-- Distinct grid programs own pairwise disjoint output footprints. -/
  disjoint : ∀ idx₁ idx₂ : GridIndex g, idx₁ ≠ idx₂ →
    WriteFootprint.disjoint (own idx₁) (own idx₂)
  /-- Every cell in every program's output footprint lies strictly below `alloc`. -/
  in_bounds : ∀ idx a, own idx a → a.2 < alloc a.1
  /-- Every ordinary launch preserves every cell outside `⋃ idx, own idx`. -/
  frame : ∀ F, Kernel.GridLaunchedOrdinary k g s F →
    ∀ r o, (∀ idx, ¬ own idx (r, o)) → F.mem r o = s.mem r o
  /-- Per-program tight read locality. -/
  prog_read_locality : ∀ m idx F₁ F₂,
    exec k (s.withGridIndex idx) = some F₁ →
    exec k ({ s with mem := m }.withGridIndex idx) = some F₂ →
    (∀ r o, readDom idx (r, o) → m r o = s.mem r o) →
    ∀ r o, own idx (r, o) → F₂.mem r o = F₁.mem r o
  /-- Whole-grid merged read locality. -/
  merged_read_locality : ∀ m F₁ F₂,
    Kernel.GridLaunchedOrdinary k g s F₁ →
    Kernel.GridLaunchedOrdinary k g { s with mem := m } F₂ →
    ∀ idx, (∀ r o, readDom idx (r, o) → m r o = s.mem r o) →
      ∀ r o, own idx (r, o) → F₂.mem r o = F₁.mem r o

/-- Whole-grid structural contract for indirect-write projected kernels whose per-program
write footprint `ownMem m idx` depends on read-only metadata in memory `m`. -/
structure GridStructuralIndirect (k : Kernel) (g : Grid)
    (ownMem : (RegionName → Nat → MemCell) → GridIndex g → WriteFootprint)
    (readDom : GridIndex g → WriteFootprint) (alloc : RegionName → Nat)
    (s : BlockState) : Prop where
  /-- An ordinary disjoint-write whole-grid launch exists. -/
  launch_exists : ∃ F, Nonempty (Kernel.GridLaunchedOrdinary k g s F)
  /-- Distinct grid programs own pairwise disjoint output footprints in `s.mem`. -/
  disjoint : ∀ idx₁ idx₂ : GridIndex g, idx₁ ≠ idx₂ →
    WriteFootprint.disjoint (ownMem s.mem idx₁) (ownMem s.mem idx₂)
  /-- Every cell in every program's output footprint lies strictly below `alloc`. -/
  in_bounds : ∀ idx a, ownMem s.mem idx a → a.2 < alloc a.1
  /-- Every ordinary launch preserves every cell outside `⋃ idx, ownMem s.mem idx`. -/
  frame : ∀ F, Kernel.GridLaunchedOrdinary k g s F →
    ∀ r o, (∀ idx, ¬ ownMem s.mem idx (r, o)) → F.mem r o = s.mem r o
  /-- Per-program tight read locality. -/
  prog_read_locality : ∀ m idx F₁ F₂,
    exec k (s.withGridIndex idx) = some F₁ →
    exec k ({ s with mem := m }.withGridIndex idx) = some F₂ →
    (∀ r o, readDom idx (r, o) → m r o = s.mem r o) →
    ∀ r o, ownMem s.mem idx (r, o) → F₂.mem r o = F₁.mem r o
  /-- Whole-grid merged read locality when other programs' indirect footprints in `m` do not
  collide with `ownMem s.mem idx`. -/
  merged_read_locality : ∀ m F₁ F₂,
    Kernel.GridLaunchedOrdinary k g s F₁ →
    Kernel.GridLaunchedOrdinary k g { s with mem := m } F₂ →
    ∀ idx, (∀ r o, readDom idx (r, o) → m r o = s.mem r o) →
      (∀ j, j ≠ idx → WriteFootprint.disjoint (ownMem m j) (ownMem s.mem idx)) →
      ∀ r o, ownMem s.mem idx (r, o) → F₂.mem r o = F₁.mem r o

/-- Single-program structural contract on `Kernel` (`exec`). -/
def ProgramStructural (k : Kernel) (own readDom : WriteFootprint) (s : BlockState) : Prop :=
  ∃ F, exec k s = some F ∧
    BlockState.WriteWithin own s F ∧
    ∀ m, (∀ r o, readDom (r, o) → m r o = s.mem r o) →
      ∃ F', exec k { s with mem := m } = some F' ∧
        ∀ r o, own (r, o) → F'.mem r o = F.mem r o

private theorem ordinary_observe_of_writeWithin {k : Kernel} {g : Grid}
    {st F : BlockState} (hL : Kernel.GridLaunchedOrdinary k g st F)
    {idx : GridIndex g} {r : RegionName} {o : Nat}
    (hOther : ∀ j, j ≠ idx → (hL.frames j).final.mem r o = st.mem r o) :
    F.mem r o = (hL.frames idx).final.mem r o := by
  by_cases hw : (hL.frames idx).writes (r, o)
  · exact hL.observeOrdinaryCell idx r o hw
  · have hInit : st.mem r o = (hL.frames idx).final.mem r o :=
      (Kernel.execFrame_mem_eq_initial_of_not_writes idx (hL.frames idx) r o hw).symm
    by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
    · obtain ⟨j, hj⟩ := hfp
      have hji : j ≠ idx := fun heq => hw (heq ▸ hj)
      rw [hL.observeOrdinaryCell j r o hj, hOther j hji, hInit]
    · rw [hL.observeUnwrittenCell r o hfp, hInit]

/-- Master grid-lifting theorem for `GridStructural`. -/
theorem GridStructural.ofProgram {k : Kernel} {g : Grid}
    {own readDom : GridIndex g → WriteFootprint} {alloc : RegionName → Nat} {s : BlockState}
    (hProg : ∀ idx : GridIndex g,
      ProgramStructural k (own idx) (readDom idx) (s.withGridIndex idx))
    (hWriteAny : ∀ (st : BlockState) (idx : GridIndex g) (F : BlockState),
      st.regs = s.regs → st.undef = s.undef →
      exec k (st.withGridIndex idx) = some F →
      BlockState.WriteWithin (own idx) (st.withGridIndex idx) F)
    (hDisj : ∀ idx₁ idx₂ : GridIndex g, idx₁ ≠ idx₂ →
      WriteFootprint.disjoint (own idx₁) (own idx₂))
    (hInBounds : ∀ idx a, own idx a → a.2 < alloc a.1) :
    GridStructural k g own readDom alloc s := by
  let frames : Kernel.GridFrames k g s := fun idx =>
    { final := (hProg idx).choose
      writes := own idx
      h_exec := (hProg idx).choose_spec.1
      h_writeWithin := fun r o hnot => (hProg idx).choose_spec.2.1 r o hnot }
  have hProgLoc : ∀ m idx F₁ F₂,
      exec k (s.withGridIndex idx) = some F₁ →
      exec k ({ s with mem := m }.withGridIndex idx) = some F₂ →
      (∀ r o, readDom idx (r, o) → m r o = s.mem r o) →
      ∀ r o, own idx (r, o) → F₂.mem r o = F₁.mem r o := by
    intro m idx F₁ F₂ hE1 hE2 hAgree r o hown
    have hEq1 : F₁ = (hProg idx).choose :=
      Option.some.inj (hE1.symm.trans (hProg idx).choose_spec.1)
    obtain ⟨F', hE', hMem'⟩ := (hProg idx).choose_spec.2.2 m (by simpa using hAgree)
    have hSameSt : ({ s with mem := m } : BlockState).withGridIndex idx =
        { s.withGridIndex idx with mem := m } := rfl
    rw [hSameSt] at hE2
    have hEq2 : F₂ = F' := Option.some.inj (hE2.symm.trans hE')
    rw [hEq1, hEq2]
    exact hMem' r o hown
  refine ⟨⟨Kernel.mergeFrames g s frames, ⟨⟨frames, hDisj, rfl⟩⟩⟩, hDisj, hInBounds, ?_, hProgLoc, ?_⟩
  · intro F hL r o hall
    by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
    · obtain ⟨j, hj⟩ := hfp
      have hW := hWriteAny s j (hL.frames j).final rfl rfl (hL.frames j).h_exec
      rw [hL.observeOrdinaryCell j r o hj, ← hW r o (hall j), BlockState.withGridIndex_mem]
    · exact hL.observeUnwrittenCell r o hfp
  · intro m F₁ F₂ hL₁ hL₂ idx hAgree r o hown
    have h1 := ordinary_observe_of_writeWithin hL₁ (idx := idx) (r := r) (o := o) (fun j hji => by
      have hNotJ : ¬ own j (r, o) := fun hownJ => hDisj j idx hji (r, o) hownJ hown
      have hW := hWriteAny s j (hL₁.frames j).final rfl rfl (hL₁.frames j).h_exec
      rw [← hW r o hNotJ, BlockState.withGridIndex_mem])
    have h2 := ordinary_observe_of_writeWithin hL₂ (idx := idx) (r := r) (o := o) (fun j hji => by
      have hNotJ : ¬ own j (r, o) := fun hownJ => hDisj j idx hji (r, o) hownJ hown
      have hW := hWriteAny { s with mem := m } j (hL₂.frames j).final rfl rfl (hL₂.frames j).h_exec
      rw [← hW r o hNotJ, BlockState.withGridIndex_mem])
    rw [h1, h2]
    exact hProgLoc m idx (hL₁.frames idx).final (hL₂.frames idx).final
      (hL₁.frames idx).h_exec (hL₂.frames idx).h_exec hAgree r o hown

/-- Master grid-lifting theorem for `GridStructuralIndirect`. -/
theorem GridStructuralIndirect.ofProgram {k : Kernel} {g : Grid}
    {ownMem : (RegionName → Nat → MemCell) → GridIndex g → WriteFootprint}
    {readDom : GridIndex g → WriteFootprint} {alloc : RegionName → Nat} {s : BlockState}
    (hProg : ∀ idx : GridIndex g,
      ProgramStructural k (ownMem s.mem idx) (readDom idx) (s.withGridIndex idx))
    (hWriteAny : ∀ (st : BlockState) (idx : GridIndex g) (F : BlockState),
      st.regs = s.regs → st.undef = s.undef →
      exec k (st.withGridIndex idx) = some F →
      BlockState.WriteWithin (ownMem st.mem idx) (st.withGridIndex idx) F)
    (hDisj : ∀ idx₁ idx₂ : GridIndex g, idx₁ ≠ idx₂ →
      WriteFootprint.disjoint (ownMem s.mem idx₁) (ownMem s.mem idx₂))
    (hInBounds : ∀ idx a, ownMem s.mem idx a → a.2 < alloc a.1) :
    GridStructuralIndirect k g ownMem readDom alloc s := by
  let frames : Kernel.GridFrames k g s := fun idx =>
    { final := (hProg idx).choose
      writes := ownMem s.mem idx
      h_exec := (hProg idx).choose_spec.1
      h_writeWithin := fun r o hnot => (hProg idx).choose_spec.2.1 r o hnot }
  have hProgLoc : ∀ m idx F₁ F₂,
      exec k (s.withGridIndex idx) = some F₁ →
      exec k ({ s with mem := m }.withGridIndex idx) = some F₂ →
      (∀ r o, readDom idx (r, o) → m r o = s.mem r o) →
      ∀ r o, ownMem s.mem idx (r, o) → F₂.mem r o = F₁.mem r o := by
    intro m idx F₁ F₂ hE1 hE2 hAgree r o hown
    have hEq1 : F₁ = (hProg idx).choose :=
      Option.some.inj (hE1.symm.trans (hProg idx).choose_spec.1)
    obtain ⟨F', hE', hMem'⟩ := (hProg idx).choose_spec.2.2 m (by simpa using hAgree)
    have hSameSt : ({ s with mem := m } : BlockState).withGridIndex idx =
        { s.withGridIndex idx with mem := m } := rfl
    rw [hSameSt] at hE2
    have hEq2 : F₂ = F' := Option.some.inj (hE2.symm.trans hE')
    rw [hEq1, hEq2]
    exact hMem' r o hown
  refine ⟨⟨Kernel.mergeFrames g s frames, ⟨⟨frames, hDisj, rfl⟩⟩⟩, hDisj, hInBounds, ?_, hProgLoc, ?_⟩
  · intro F hL r o hall
    by_cases hfp : Kernel.GridWriteFootprint hL.frames (r, o)
    · obtain ⟨j, hj⟩ := hfp
      have hW := hWriteAny s j (hL.frames j).final rfl rfl (hL.frames j).h_exec
      rw [hL.observeOrdinaryCell j r o hj, ← hW r o (hall j), BlockState.withGridIndex_mem]
    · exact hL.observeUnwrittenCell r o hfp
  · intro m F₁ F₂ hL₁ hL₂ idx hAgree hOtherDisj r o hown
    have h1 := ordinary_observe_of_writeWithin hL₁ (idx := idx) (r := r) (o := o) (fun j hji => by
      have hNotJ : ¬ ownMem s.mem j (r, o) := fun hownJ => hDisj j idx hji (r, o) hownJ hown
      have hW := hWriteAny s j (hL₁.frames j).final rfl rfl (hL₁.frames j).h_exec
      rw [← hW r o hNotJ, BlockState.withGridIndex_mem])
    have h2 := ordinary_observe_of_writeWithin hL₂ (idx := idx) (r := r) (o := o) (fun j hji => by
      have hNotJ : ¬ ownMem m j (r, o) := fun hownJ => hOtherDisj j hji (r, o) hownJ hown
      have hW := hWriteAny { s with mem := m } j (hL₂.frames j).final rfl rfl (hL₂.frames j).h_exec
      rw [← hW r o hNotJ, BlockState.withGridIndex_mem])
    rw [h1, h2]
    exact hProgLoc m idx (hL₁.frames idx).final (hL₂.frames idx).final
      (hL₁.frames idx).h_exec (hL₂.frames idx).h_exec hAgree r o hown

/-! ### Compute-level opaque-FP whole-grid structural contracts (`FP.Structural.OrdinaryRun`) -/

/-- 1D grid of `G` `FP.Structural.Invocation`s for `ck` under opaque FP backend `M`. -/
def grid1DInvocations {α : Type} (M : FP.Structural.Algebra α) (ck : ComputeKernel) (G : Nat) :
    List (FP.Structural.Invocation α) :=
  (List.finRange G).map fun p =>
    { kernel := ck
      backend := M
      pids := fun ax => if ax = 0 then p.val else 0
      numPids := some (fun ax => if ax = 0 then G else 1) }

theorem grid1DInvocations_length {α : Type} (M : FP.Structural.Algebra α)
    (ck : ComputeKernel) (G : Nat) :
    (grid1DInvocations M ck G).length = G := by
  simp [grid1DInvocations]

/-- Compute-level opaque-FP whole-grid structural contract directly on `FP.Structural.OrdinaryRun`.
Used for kernels whose surface AST contains compute-level ops (`libdevice` finite classification,
`ComputeOp.bitcast .uint32 .fp32`, `tl.fma`, or `Op.floatToNat`) that intentionally do not erase
into the real-valued algorithm layer. Zero FP arithmetic laws are assumed on `M`. -/
structure GridStructuralFP {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (ck : ComputeKernel) (G : Nat) (own readDom : Fin G → WriteFootprint)
    (alloc : RegionName → Nat) (s : FP.Structural.State α) : Prop where
  /-- An ordinary disjoint-write whole-grid launch exists in `FP.Structural`. -/
  launch_exists : ∃ F, Nonempty (FP.Structural.OrdinaryRun (grid1DInvocations M ck G)
    (fun i r o => own (Fin.cast (grid1DInvocations_length M ck G) i) (r, o)) s F)
  /-- Distinct grid programs own pairwise disjoint output footprints. -/
  disjoint : ∀ p₁ p₂ : Fin G, p₁ ≠ p₂ → WriteFootprint.disjoint (own p₁) (own p₂)
  /-- Every cell in every program's output footprint lies strictly below `alloc`. -/
  in_bounds : ∀ p a, own p a → a.2 < alloc a.1
  /-- Every ordinary launch preserves every cell outside `⋃ p, own p`. -/
  frame : ∀ F, FP.Structural.OrdinaryRun (grid1DInvocations M ck G)
      (fun i r o => own (Fin.cast (grid1DInvocations_length M ck G) i) (r, o)) s F →
    ∀ r o, (∀ p, ¬ own p (r, o)) → F.mem r o = s.mem r o
  /-- Per-program tight read locality. -/
  prog_read_locality : ∀ m (p : Fin G) F₁ F₂,
    ((grid1DInvocations M ck G)[p.val]'(by rw [grid1DInvocations_length]; exact p.isLt)).run s = some F₁ →
    ((grid1DInvocations M ck G)[p.val]'(by rw [grid1DInvocations_length]; exact p.isLt)).run { s with mem := m } = some F₂ →
    (∀ r o, readDom p (r, o) → m r o = s.mem r o) →
    ∀ r o, own p (r, o) → F₂.mem r o = F₁.mem r o
  /-- Whole-grid merged read locality. -/
  merged_read_locality : ∀ m F₁ F₂,
    FP.Structural.OrdinaryRun (grid1DInvocations M ck G)
      (fun i r o => own (Fin.cast (grid1DInvocations_length M ck G) i) (r, o)) s F₁ →
    FP.Structural.OrdinaryRun (grid1DInvocations M ck G)
      (fun i r o => own (Fin.cast (grid1DInvocations_length M ck G) i) (r, o)) { s with mem := m } F₂ →
    ∀ p : Fin G, (∀ r o, readDom p (r, o) → m r o = s.mem r o) →
      ∀ r o, own p (r, o) → F₂.mem r o = F₁.mem r o

/-- Compute-level opaque-FP whole-grid structural contract for indirect-write kernels whose
per-program footprint `ownMem m p` depends on read-only index metadata in memory `m`. -/
structure GridStructuralIndirectFP {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (ck : ComputeKernel) (G : Nat)
    (ownMem : (RegionName → Nat → FP.Structural.Cell α) → Fin G → WriteFootprint)
    (readDom : Fin G → WriteFootprint) (alloc : RegionName → Nat)
    (s : FP.Structural.State α) : Prop where
  /-- An ordinary disjoint-write whole-grid launch exists in `FP.Structural`. -/
  launch_exists : ∃ F, Nonempty (FP.Structural.OrdinaryRun (grid1DInvocations M ck G)
    (fun i r o => ownMem s.mem (Fin.cast (grid1DInvocations_length M ck G) i) (r, o)) s F)
  /-- Distinct grid programs own pairwise disjoint output footprints in `s.mem`. -/
  disjoint : ∀ p₁ p₂ : Fin G, p₁ ≠ p₂ → WriteFootprint.disjoint (ownMem s.mem p₁) (ownMem s.mem p₂)
  /-- Every cell in every program's output footprint lies strictly below `alloc`. -/
  in_bounds : ∀ p a, ownMem s.mem p a → a.2 < alloc a.1
  /-- Every ordinary launch preserves every cell outside `⋃ p, ownMem s.mem p`. -/
  frame : ∀ F, FP.Structural.OrdinaryRun (grid1DInvocations M ck G)
      (fun i r o => ownMem s.mem (Fin.cast (grid1DInvocations_length M ck G) i) (r, o)) s F →
    ∀ r o, (∀ p, ¬ ownMem s.mem p (r, o)) → F.mem r o = s.mem r o
  /-- Per-program tight read locality. -/
  prog_read_locality : ∀ m (p : Fin G) F₁ F₂,
    ((grid1DInvocations M ck G)[p.val]'(by rw [grid1DInvocations_length]; exact p.isLt)).run s = some F₁ →
    ((grid1DInvocations M ck G)[p.val]'(by rw [grid1DInvocations_length]; exact p.isLt)).run { s with mem := m } = some F₂ →
    (∀ r o, readDom p (r, o) → m r o = s.mem r o) →
    ∀ r o, ownMem s.mem p (r, o) → F₂.mem r o = F₁.mem r o
  /-- Whole-grid merged read locality. -/
  merged_read_locality : ∀ m F₁ F₂,
    FP.Structural.OrdinaryRun (grid1DInvocations M ck G)
      (fun i r o => ownMem s.mem (Fin.cast (grid1DInvocations_length M ck G) i) (r, o)) s F₁ →
    FP.Structural.OrdinaryRun (grid1DInvocations M ck G)
      (fun i r o => ownMem m (Fin.cast (grid1DInvocations_length M ck G) i) (r, o)) { s with mem := m } F₂ →
    ∀ p : Fin G, (∀ r o, readDom p (r, o) → m r o = s.mem r o) →
      (∀ q : Fin G, q ≠ p → WriteFootprint.disjoint (ownMem m q) (ownMem s.mem p)) →
      (ownMem m p = ownMem s.mem p) →
      ∀ r o, ownMem s.mem p (r, o) → F₂.mem r o = F₁.mem r o

theorem GridStructuralFP.ofProgram {α : Type} [Inhabited α] {M : FP.Structural.Algebra α}
    {ck : ComputeKernel} {G : Nat} {own readDom : Fin G → WriteFootprint}
    {alloc : RegionName → Nat} {s : FP.Structural.State α}
    (hExec : ∀ p : Fin G, ∃ F,
      ((grid1DInvocations M ck G)[p.val]'(by rw [grid1DInvocations_length]; exact p.isLt)).run s = some F ∧
      (∀ r o, ¬ own p (r, o) → F.mem r o = s.mem r o) ∧
      (∀ m, (∀ r o, readDom p (r, o) → m r o = s.mem r o) →
        ∃ F', ((grid1DInvocations M ck G)[p.val]'(by rw [grid1DInvocations_length]; exact p.isLt)).run { s with mem := m } = some F' ∧
          ∀ r o, own p (r, o) → F'.mem r o = F.mem r o))
    (hDisj : ∀ p₁ p₂ : Fin G, p₁ ≠ p₂ → WriteFootprint.disjoint (own p₁) (own p₂))
    (hInBounds : ∀ p a, own p a → a.2 < alloc a.1) :
    GridStructuralFP M ck G own readDom alloc s := by
  let w : Fin (grid1DInvocations M ck G).length → RegionName → Nat → Prop :=
    fun i r o => own (Fin.cast (grid1DInvocations_length M ck G) i) (r, o)
  let rows : Fin (grid1DInvocations M ck G).length → FP.Structural.State α :=
    fun i => (hExec (Fin.cast (grid1DInvocations_length M ck G) i)).choose
  have hRun : FP.Structural.OrdinaryRun (grid1DInvocations M ck G) w s
      (FP.Structural.OrdinaryRun.merge w s rows) :=
    FP.Structural.OrdinaryRun.of_rows (grid1DInvocations M ck G) w s rows
      (fun i => (hExec (Fin.cast (grid1DInvocations_length M ck G) i)).choose_spec.1)
      (fun i r o hnot => (hExec (Fin.cast (grid1DInvocations_length M ck G) i)).choose_spec.2.1 r o hnot)
      (fun i j r o hi hj => by
        by_contra hne
        have hne' : Fin.cast (grid1DInvocations_length M ck G) i ≠
            Fin.cast (grid1DInvocations_length M ck G) j := fun heq => hne (Fin.ext (by simpa using congrArg Fin.val heq))
        exact hDisj _ _ hne' (r, o) hi hj)
  have hProgLoc : ∀ m (p : Fin G) F₁ F₂,
      ((grid1DInvocations M ck G)[p.val]'(by rw [grid1DInvocations_length]; exact p.isLt)).run s = some F₁ →
      ((grid1DInvocations M ck G)[p.val]'(by rw [grid1DInvocations_length]; exact p.isLt)).run { s with mem := m } = some F₂ →
      (∀ r o, readDom p (r, o) → m r o = s.mem r o) →
      ∀ r o, own p (r, o) → F₂.mem r o = F₁.mem r o := by
    intro m p F₁ F₂ hE1 hE2 hAg r o hown
    have hEq1 : F₁ = (hExec p).choose := Option.some.inj (hE1.symm.trans (hExec p).choose_spec.1)
    obtain ⟨F', hE', hMem'⟩ := (hExec p).choose_spec.2.2 m hAg
    have hEq2 : F₂ = F' := Option.some.inj (hE2.symm.trans hE')
    rw [hEq1, hEq2]
    exact hMem' r o hown
  refine ⟨⟨_, ⟨hRun⟩⟩, hDisj, hInBounds, ?_, hProgLoc, ?_⟩
  · intro F hL r o hall
    exact hL.frame r o (fun i => hall (Fin.cast (grid1DInvocations_length M ck G) i))
  · intro m F₁ F₂ hL₁ hL₂ p hAg r o hown
    let idx : Fin (grid1DInvocations M ck G).length :=
      Fin.cast (grid1DInvocations_length M ck G).symm p
    have hw : w idx r o := by simpa [w, idx] using hown
    rw [hL₂.readback idx r o hw, hL₁.readback idx r o hw]
    exact hProgLoc m p (hL₁.rows idx) (hL₂.rows idx) (hL₁.executed idx) (hL₂.executed idx) hAg r o hown

theorem GridStructuralIndirectFP.ofProgram {α : Type} [Inhabited α] {M : FP.Structural.Algebra α}
    {ck : ComputeKernel} {G : Nat}
    {ownMem : (RegionName → Nat → FP.Structural.Cell α) → Fin G → WriteFootprint}
    {readDom : Fin G → WriteFootprint} {alloc : RegionName → Nat} {s : FP.Structural.State α}
    (hExec : ∀ p : Fin G, ∃ F,
      ((grid1DInvocations M ck G)[p.val]'(by rw [grid1DInvocations_length]; exact p.isLt)).run s = some F ∧
      (∀ r o, ¬ ownMem s.mem p (r, o) → F.mem r o = s.mem r o) ∧
      (∀ m, (∀ r o, readDom p (r, o) → m r o = s.mem r o) →
        ∃ F', ((grid1DInvocations M ck G)[p.val]'(by rw [grid1DInvocations_length]; exact p.isLt)).run { s with mem := m } = some F' ∧
          ∀ r o, ownMem s.mem p (r, o) → F'.mem r o = F.mem r o))
    (hDisj : ∀ p₁ p₂ : Fin G, p₁ ≠ p₂ → WriteFootprint.disjoint (ownMem s.mem p₁) (ownMem s.mem p₂))
    (hInBounds : ∀ p a, ownMem s.mem p a → a.2 < alloc a.1) :
    GridStructuralIndirectFP M ck G ownMem readDom alloc s := by
  let w : Fin (grid1DInvocations M ck G).length → RegionName → Nat → Prop :=
    fun i r o => ownMem s.mem (Fin.cast (grid1DInvocations_length M ck G) i) (r, o)
  let rows : Fin (grid1DInvocations M ck G).length → FP.Structural.State α :=
    fun i => (hExec (Fin.cast (grid1DInvocations_length M ck G) i)).choose
  have hRun : FP.Structural.OrdinaryRun (grid1DInvocations M ck G) w s
      (FP.Structural.OrdinaryRun.merge w s rows) :=
    FP.Structural.OrdinaryRun.of_rows (grid1DInvocations M ck G) w s rows
      (fun i => (hExec (Fin.cast (grid1DInvocations_length M ck G) i)).choose_spec.1)
      (fun i r o hnot => (hExec (Fin.cast (grid1DInvocations_length M ck G) i)).choose_spec.2.1 r o hnot)
      (fun i j r o hi hj => by
        by_contra hne
        have hne' : Fin.cast (grid1DInvocations_length M ck G) i ≠
            Fin.cast (grid1DInvocations_length M ck G) j := fun heq => hne (Fin.ext (by simpa using congrArg Fin.val heq))
        exact hDisj _ _ hne' (r, o) hi hj)
  have hProgLoc : ∀ m (p : Fin G) F₁ F₂,
      ((grid1DInvocations M ck G)[p.val]'(by rw [grid1DInvocations_length]; exact p.isLt)).run s = some F₁ →
      ((grid1DInvocations M ck G)[p.val]'(by rw [grid1DInvocations_length]; exact p.isLt)).run { s with mem := m } = some F₂ →
      (∀ r o, readDom p (r, o) → m r o = s.mem r o) →
      ∀ r o, ownMem s.mem p (r, o) → F₂.mem r o = F₁.mem r o := by
    intro m p F₁ F₂ hE1 hE2 hAg r o hown
    have hEq1 : F₁ = (hExec p).choose := Option.some.inj (hE1.symm.trans (hExec p).choose_spec.1)
    obtain ⟨F', hE', hMem'⟩ := (hExec p).choose_spec.2.2 m hAg
    have hEq2 : F₂ = F' := Option.some.inj (hE2.symm.trans hE')
    rw [hEq1, hEq2]
    exact hMem' r o hown
  refine ⟨⟨_, ⟨hRun⟩⟩, hDisj, hInBounds, ?_, hProgLoc, ?_⟩
  · intro F hL r o hall
    exact hL.frame r o (fun i => hall (Fin.cast (grid1DInvocations_length M ck G) i))
  · intro m F₁ F₂ hL₁ hL₂ p hAg _ hOwnEq r o hown
    let idx : Fin (grid1DInvocations M ck G).length :=
      Fin.cast (grid1DInvocations_length M ck G).symm p
    have hw1 : ownMem s.mem (Fin.cast (grid1DInvocations_length M ck G) idx) (r, o) := by
      simpa [idx] using hown
    have hw2 : ownMem m (Fin.cast (grid1DInvocations_length M ck G) idx) (r, o) := by
      have : Fin.cast (grid1DInvocations_length M ck G) idx = p := by simp [idx]
      rw [this, hOwnEq]
      exact hown
    rw [hL₂.readback idx r o hw2, hL₁.readback idx r o hw1]
    exact hProgLoc m p (hL₁.rows idx) (hL₂.rows idx) (hL₁.executed idx) (hL₂.executed idx) hAg r o hown

/-! ### Grid, stride, and scatter-fold helpers -/

private theorem grid1_ext {n : Nat} {i₁ i₂ : GridIndex ⟨[n]⟩}
    (h : i₁.toPids 0 = i₂.toPids 0) : i₁ = i₂ := by
  funext ax
  have hlt : ax.val < 1 := ax.isLt
  have hax : ax = ⟨0, Nat.lt_succ_self 0⟩ := by apply Fin.ext; change ax.val = 0; omega
  subst hax
  exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h)

private theorem grid2_ext {n₀ n₁ : Nat} {i₁ i₂ : GridIndex ⟨[n₀, n₁]⟩}
    (h₀ : i₁.toPids 0 = i₂.toPids 0) (h₁ : i₁.toPids 1 = i₂.toPids 1) : i₁ = i₂ := by
  funext ax
  match ax with
  | ⟨0, _⟩ => exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h₀)
  | ⟨1, _⟩ => exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h₁)

private theorem grid3_ext {n₀ n₁ n₂ : Nat} {i₁ i₂ : GridIndex ⟨[n₀, n₁, n₂]⟩}
    (h₀ : i₁.toPids 0 = i₂.toPids 0) (h₁ : i₁.toPids 1 = i₂.toPids 1)
    (h₂ : i₁.toPids 2 = i₂.toPids 2) : i₁ = i₂ := by
  funext ax
  match ax with
  | ⟨0, _⟩ => exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h₀)
  | ⟨1, _⟩ => exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h₁)
  | ⟨2, _⟩ => exact Fin.ext (by simpa [GridIndex.toPids, Grid.rank] using h₂)

private theorem grid1_pid0_lt {n : Nat} (i : GridIndex ⟨[n]⟩) : i.toPids 0 < n := by
  simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (i ⟨0, Nat.lt_succ_self 0⟩).isLt

private theorem grid2_pid0_lt {n₀ n₁ : Nat} (i : GridIndex ⟨[n₀, n₁]⟩) : i.toPids 0 < n₀ := by
  simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (i ⟨0, Nat.zero_lt_succ 1⟩).isLt

private theorem grid2_pid1_lt {n₀ n₁ : Nat} (i : GridIndex ⟨[n₀, n₁]⟩) : i.toPids 1 < n₁ := by
  simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (i ⟨1, Nat.lt_succ_self 1⟩).isLt

private theorem grid3_pid0_lt {n₀ n₁ n₂ : Nat} (i : GridIndex ⟨[n₀, n₁, n₂]⟩) : i.toPids 0 < n₀ := by
  simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (i ⟨0, Nat.zero_lt_succ 2⟩).isLt

private theorem grid3_pid1_lt {n₀ n₁ n₂ : Nat} (i : GridIndex ⟨[n₀, n₁, n₂]⟩) : i.toPids 1 < n₁ := by
  simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (i ⟨1, Nat.succ_lt_succ (Nat.zero_lt_succ 1)⟩).isLt

private theorem grid3_pid2_lt {n₀ n₁ n₂ : Nat} (i : GridIndex ⟨[n₀, n₁, n₂]⟩) : i.toPids 2 < n₂ := by
  simpa [GridIndex.toPids, Grid.rank, Grid.dim] using (i ⟨2, Nat.lt_succ_self 2⟩).isLt

private theorem stride2_inj {a₁ a₂ b₁ b₂ stride : Nat}
    (hb₁ : b₁ < stride) (hb₂ : b₂ < stride)
    (heq : a₁ * stride + b₁ = a₂ * stride + b₂) : a₁ = a₂ ∧ b₁ = b₂ := by
  have ha : a₁ = a₂ := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (a₁ + 1) * stride ≤ a₂ * stride := Nat.mul_le_mul_right stride hlt
      nlinarith
    · have : (a₂ + 1) * stride ≤ a₁ * stride := Nat.mul_le_mul_right stride hgt
      nlinarith
  exact ⟨ha, by subst ha; omega⟩

private theorem linear2_lt {a bound b stride outer : Nat}
    (ha : a < bound) (hb : b < stride) (houter : bound * stride ≤ outer) :
    a * stride + b < outer := by
  calc a * stride + b
      < a * stride + stride := Nat.add_lt_add_left hb _
    _ = (a + 1) * stride := by ring
    _ ≤ bound * stride := Nat.mul_le_mul_right stride ha
    _ ≤ outer := houter

private theorem tile_ext {dt : TileDType} {sh : TileShape} {a b : Tile dt sh}
    (h : ∀ i, a.data i = b.data i) : a = b := by
  cases a; cases b; congr 1; funext i; exact h i

private theorem agreeOn_mono {P Q : RegionName → Nat → Prop} {s₁ s₂ : BlockState}
    (h : s₁.AgreeOn P s₂) (himp : ∀ r o, Q r o → P r o) : s₁.AgreeOn Q s₂ :=
  ⟨fun r o hQ => h.mem (himp r o hQ), h.regs, h.pids, h.undef, h.numPids⟩

private theorem foldl_writeMemTyped_hit_congr {α : Type} (dtype : TileDType)
    (regionFn : α → RegionName) (offsetFn : α → Nat)
    (valueFn : α → TileCarrier dtype) (active : α → Bool) :
    ∀ (l : List α) (s₁ s₂ : BlockState) (r : RegionName) (o : Nat),
      (∃ i ∈ l, active i = Bool.true ∧ regionFn i = r ∧ offsetFn i = o) →
      (l.foldl (fun acc i =>
          if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i)
          else acc) s₁).mem r o =
      (l.foldl (fun acc i =>
          if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i)
          else acc) s₂).mem r o
  | [], _, _, _, _, ⟨_, hmem, _⟩ => by cases hmem
  | hd :: tl, s₁, s₂, r, o, hhit => by
      rw [List.foldl_cons, List.foldl_cons]
      by_cases htl : ∃ i ∈ tl, active i = Bool.true ∧ regionFn i = r ∧ offsetFn i = o
      · exact foldl_writeMemTyped_hit_congr dtype regionFn offsetFn valueFn active tl _ _ r o htl
      · rcases hhit with ⟨i, hi, hact, hreg, hoff⟩
        have hihd : i = hd := (List.mem_cons.mp hi).resolve_right
          (fun hmem => htl ⟨i, hmem, hact, hreg, hoff⟩)
        subst hihd; subst hreg; subst hoff
        rw [if_pos hact, if_pos hact]
        have hPres : ∀ (s : BlockState),
            (tl.foldl (fun acc k =>
                if active k then acc.writeMemTyped dtype (regionFn k) (offsetFn k) (valueFn k)
                else acc) s).mem (regionFn i) (offsetFn i) = s.mem (regionFn i) (offsetFn i) := by
          intro s
          have hw := BlockState.foldl_writeMemTypedAt_masked_writeWithin
            (P := fun a => a ≠ (regionFn i, offsetFn i))
            dtype regionFn offsetFn valueFn active tl s
            (fun k hk hka heq => htl ⟨k, hk, hka, congrArg Prod.fst heq, congrArg Prod.snd heq⟩)
          exact (hw (regionFn i) (offsetFn i) (fun h => h rfl)).symm
        rw [hPres, hPres]
        cases dtype <;> simp [BlockState.writeMemTyped, BlockState.writeMemAs]

private theorem foldl_writeMemTyped_regs {α : Type} (dtype : TileDType)
    (regionFn : α → RegionName) (offsetFn : α → Nat)
    (valueFn : α → TileCarrier dtype) (active : α → Bool) :
    ∀ (l : List α) (s : BlockState),
      (l.foldl (fun acc i =>
          if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i)
          else acc) s).regs = s.regs
  | [], _ => rfl
  | hd :: tl, s => by
      rw [List.foldl_cons, foldl_writeMemTyped_regs]
      split
      · funext dt sh nm; exact BlockState.writeMemTyped_regs _ _ _ _ _ _ _ _
      · rfl

private theorem foldl_writeMemTyped_agreeOn_union {α : Type} (dtype : TileDType)
    (regionFn : α → RegionName) (offsetFn : α → Nat)
    (valueFn : α → TileCarrier dtype) (active : α → Bool)
    (P : RegionName → Nat → Prop) (l : List α) (s₁ s₂ : BlockState)
    (h : s₁.AgreeOn P s₂) :
    (l.foldl (fun acc i =>
        if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i)
        else acc) s₁).AgreeOn
      (fun r o => P r o ∨ ∃ i ∈ l, active i = Bool.true ∧ regionFn i = r ∧ offsetFn i = o)
      (l.foldl (fun acc i =>
        if active i then acc.writeMemTyped dtype (regionFn i) (offsetFn i) (valueFn i)
        else acc) s₂) := by
  have hBase := foldl_writeMemTyped_agreeOn dtype regionFn offsetFn valueFn active P l s₁ s₂ h
  refine ⟨fun r o hP => ?_, hBase.regs, hBase.pids, hBase.undef, hBase.numPids⟩
  rcases hP with hP | hHit
  · exact hBase.mem hP
  · exact foldl_writeMemTyped_hit_congr dtype regionFn offsetFn valueFn active l s₁ s₂ r o hHit

/-- Lockstep execution of a list of statements preserving `AgreeOn`, `WriteWithin`, and totality. -/
private theorem ProgramStructural.ofLockstep {k : Kernel} {own readDom : WriteFootprint} {s : BlockState}
    (hLock : ∀ s₁ s₂ : BlockState,
      s₁.AgreeOn (fun r o => readDom (r, o)) s₂ →
      s₁.pids = s.pids → s₁.numPids = s.numPids →
      s₁.regs = s.regs → s₁.undef = s.undef →
      ∃ F₁ F₂, exec k s₁ = some F₁ ∧ exec k s₂ = some F₂ ∧
        BlockState.WriteWithin own s₁ F₁ ∧
        BlockState.WriteWithin own s₂ F₂ ∧
        ∀ r o, own (r, o) → F₁.mem r o = F₂.mem r o) :
    ProgramStructural k own readDom s := by
  obtain ⟨F, _, hE, _, hW, _, _⟩ := hLock s s (BlockState.AgreeOn.refl _ s) rfl rfl rfl rfl
  refine ⟨F, hE, hW, fun m hAg => ?_⟩
  have hAgree : s.AgreeOn (fun r o => readDom (r, o)) { s with mem := m } :=
    ⟨fun r o hr => (hAg r o hr).symm, rfl, rfl, rfl, rfl⟩
  obtain ⟨F₁, F₂, hE₁, hE₂, _, _, hEq⟩ := hLock s { s with mem := m } hAgree rfl rfl rfl rfl
  have hF : F₁ = F := Option.some.inj (hE₁.symm.trans hE)
  subst hF
  exact ⟨F₂, hE₂, fun r o ho => (hEq r o ho).symm⟩

private theorem writeWithin_ofLockstep {k : Kernel} {own readDom : WriteFootprint} {s : BlockState}
    (hLock : ∀ s₁ s₂ : BlockState,
      s₁.AgreeOn (fun r o => readDom (r, o)) s₂ →
      s₁.pids = s.pids → s₁.numPids = s.numPids →
      s₁.regs = s.regs → s₁.undef = s.undef →
      ∃ F₁ F₂, exec k s₁ = some F₁ ∧ exec k s₂ = some F₂ ∧
        BlockState.WriteWithin own s₁ F₁ ∧
        BlockState.WriteWithin own s₂ F₂ ∧
        ∀ r o, own (r, o) → F₁.mem r o = F₂.mem r o)
    {F : BlockState} (hE : exec k s = some F) :
    BlockState.WriteWithin own s F := by
  obtain ⟨F₁, _, hE₁, _, hW, _, _⟩ := hLock s s (BlockState.AgreeOn.refl _ s) rfl rfl rfl rfl
  have hF : F = F₁ := Option.some.inj (hE.symm.trans hE₁)
  exact hF ▸ hW

/-! ### Reusable lockstep load / store / control helpers -/

private theorem evalOp_load_region_mask_agree {dt : TileDType} {sh : TileShape}
    {r : Region dt} {off : Op .nat sh} {m : Op .bool sh} {pad : PaddingOption}
    {s₁ s₂ : BlockState} {ov : Tile .nat sh} {mv : Tile .bool sh}
    (ho1 : evalOp off s₁ = some ov) (ho2 : evalOp off s₂ = some ov)
    (hm1 : evalOp m s₁ = some mv) (hm2 : evalOp m s₂ = some mv)
    (hundef : s₁.undef = s₂.undef)
    (hmem : ∀ i, mv.data i = Bool.true → s₁.mem (Region.cast r) (ov.data i) = s₂.mem (Region.cast r) (ov.data i)) :
    ∃ v, evalOp (.load dt (.region r off) (.mask m) pad) s₁ = some v ∧
         evalOp (.load dt (.region r off) (.mask m) pad) s₂ = some v := by
  have hEq : evalOp (.load dt (.region r off) (.mask m) pad) s₁ =
      evalOp (.load dt (.region r off) (.mask m) pad) s₂ := by
    simp only [evalOp, ho1, ho2, hm1, hm2, Bind.bind, Option.bind, Option.some.injEq]
    apply tile_ext; intro i; dsimp only
    by_cases ha : mv.data i = Bool.true
    · simp only [ha, ↓reduceIte, BlockState.readMemValue_congr dt (hmem i ha)]
    · simp only [ha, Bool.false_eq_true, ↓reduceIte, hundef]
  have hSome : (evalOp (.load dt (.region r off) (.mask m) pad) s₁).isSome := by
    simp only [evalOp, ho1, hm1, Bind.bind, Option.bind, Option.isSome_some]
  cases h1 : evalOp (.load dt (.region r off) (.mask m) pad) s₁ with
  | none => simp [h1] at hSome
  | some v => exact ⟨v, rfl, hEq.symm.trans h1⟩

private theorem evalOp_load_region_none_agree {dt : TileDType} {sh : TileShape}
    {r : Region dt} {off : Op .nat sh} {pad : PaddingOption}
    {s₁ s₂ : BlockState} {ov : Tile .nat sh}
    (ho1 : evalOp off s₁ = some ov) (ho2 : evalOp off s₂ = some ov)
    (hmem : ∀ i, s₁.mem (Region.cast r) (ov.data i) = s₂.mem (Region.cast r) (ov.data i)) :
    ∃ v, evalOp (.load dt (.region r off) .none pad) s₁ = some v ∧
         evalOp (.load dt (.region r off) .none pad) s₂ = some v := by
  have h1 : evalOp (.load dt (.region r off) .none pad) s₁ =
      some ⟨fun i => s₁.readMemValue dt (Region.cast r) (ov.data i)⟩ := by
    simp only [evalOp, ho1, Bind.bind, Option.bind]; rfl
  refine ⟨_, h1, ?_⟩
  simp only [evalOp, ho2, Bind.bind, Option.bind, Option.some.injEq]
  apply tile_ext; intro i; dsimp only
  exact BlockState.readMemValue_congr dt (hmem i).symm

private theorem evalOp_load_region_maskOther_agree {dt : TileDType} {sh : TileShape}
    {r : Region dt} {off : Op .nat sh} {m : Op .bool sh} {oth : Op dt sh} {pad : PaddingOption}
    {s₁ s₂ : BlockState} {ov : Tile .nat sh} {mv : Tile .bool sh} {othv : Tile dt sh}
    (ho1 : evalOp off s₁ = some ov) (ho2 : evalOp off s₂ = some ov)
    (hm1 : evalOp m s₁ = some mv) (hm2 : evalOp m s₂ = some mv)
    (hoth1 : evalOp oth s₁ = some othv) (hoth2 : evalOp oth s₂ = some othv)
    (hmem : ∀ i, mv.data i = Bool.true → s₁.mem (Region.cast r) (ov.data i) = s₂.mem (Region.cast r) (ov.data i)) :
    ∃ v, evalOp (.load dt (.region r off) (.maskOther m oth) pad) s₁ = some v ∧
         evalOp (.load dt (.region r off) (.maskOther m oth) pad) s₂ = some v := by
  have h1 : evalOp (.load dt (.region r off) (.maskOther m oth) pad) s₁ =
      some ⟨fun i => if mv.data i then s₁.readMemValue dt (Region.cast r) (ov.data i) else othv.data i⟩ := by
    simp only [evalOp, ho1, hm1, hoth1, Bind.bind, Option.bind]; rfl
  refine ⟨_, h1, ?_⟩
  simp only [evalOp, ho2, hm2, hoth2, Bind.bind, Option.bind, Option.some.injEq]
  apply tile_ext; intro i; dsimp only
  by_cases ha : mv.data i = Bool.true
  · simp only [ha, ↓reduceIte, BlockState.readMemValue_congr dt (hmem i ha)]
  · simp only [ha, Bool.false_eq_true, ↓reduceIte]

private theorem evalOp_load_ptr_mask_agree {dt : TileDType} {sh : TileShape}
    {ptr : Op .ptr sh} {m : Op .bool sh} {pad : PaddingOption}
    {s₁ s₂ : BlockState} {pv : Tile .ptr sh} {mv : Tile .bool sh}
    (hp1 : evalOp ptr s₁ = some pv) (hp2 : evalOp ptr s₂ = some pv)
    (hm1 : evalOp m s₁ = some mv) (hm2 : evalOp m s₂ = some mv)
    (hundef : s₁.undef = s₂.undef)
    (hmem : ∀ i, mv.data i = Bool.true → s₁.mem (pv.data i).1 (pv.data i).2 = s₂.mem (pv.data i).1 (pv.data i).2) :
    ∃ v, evalOp (.load dt (.ptr ptr) (.mask m) pad) s₁ = some v ∧
         evalOp (.load dt (.ptr ptr) (.mask m) pad) s₂ = some v := by
  have hEq : evalOp (.load dt (.ptr ptr) (.mask m) pad) s₁ =
      evalOp (.load dt (.ptr ptr) (.mask m) pad) s₂ := by
    simp only [evalOp, hp1, hp2, hm1, hm2, Bind.bind, Option.bind, Option.some.injEq]
    apply tile_ext; intro i; dsimp only
    by_cases ha : mv.data i = Bool.true
    · simp only [ha, ↓reduceIte, BlockState.readMemValue_congr dt (hmem i ha)]
    · simp only [ha, Bool.false_eq_true, ↓reduceIte, hundef]
  have hSome : (evalOp (.load dt (.ptr ptr) (.mask m) pad) s₁).isSome := by
    simp only [evalOp, hp1, hm1, Bind.bind, Option.bind, Option.isSome_some]
  cases h1 : evalOp (.load dt (.ptr ptr) (.mask m) pad) s₁ with
  | none => simp [h1] at hSome
  | some v => exact ⟨v, rfl, hEq.symm.trans h1⟩

private theorem evalOp_load_ptr_maskOther_agree {dt : TileDType} {sh : TileShape}
    {ptr : Op .ptr sh} {m : Op .bool sh} {oth : Op dt sh} {pad : PaddingOption}
    {s₁ s₂ : BlockState} {pv : Tile .ptr sh} {mv : Tile .bool sh} {ov : Tile dt sh}
    (hp1 : evalOp ptr s₁ = some pv) (hp2 : evalOp ptr s₂ = some pv)
    (hm1 : evalOp m s₁ = some mv) (hm2 : evalOp m s₂ = some mv)
    (ho1 : evalOp oth s₁ = some ov) (ho2 : evalOp oth s₂ = some ov)
    (hmem : ∀ i, mv.data i = Bool.true → s₁.mem (pv.data i).1 (pv.data i).2 = s₂.mem (pv.data i).1 (pv.data i).2) :
    ∃ v, evalOp (.load dt (.ptr ptr) (.maskOther m oth) pad) s₁ = some v ∧
         evalOp (.load dt (.ptr ptr) (.maskOther m oth) pad) s₂ = some v := by
  have h1 : evalOp (.load dt (.ptr ptr) (.maskOther m oth) pad) s₁ =
      some ⟨fun i => if mv.data i then s₁.readMemValue dt (pv.data i).1 (pv.data i).2 else ov.data i⟩ := by
    simp only [evalOp, hp1, hm1, ho1, Bind.bind, Option.bind]; rfl
  refine ⟨_, h1, ?_⟩
  simp only [evalOp, hp2, hm2, ho2, Bind.bind, Option.bind, Option.some.injEq]
  apply tile_ext; intro i; dsimp only
  by_cases ha : mv.data i = Bool.true
  · simp only [ha, ↓reduceIte, BlockState.readMemValue_congr dt (hmem i ha)]
  · simp only [ha, Bool.false_eq_true, ↓reduceIte]

private theorem stepStmt_store_region_mask_agree {dt : TileDType} {sh : TileShape}
    {reg : Region dt} {off : Op .nat sh} {val : Op dt sh} {m : Op .bool sh}
    {P : RegionName → Nat → Prop} {own : WriteFootprint}
    {s₁ s₂ : BlockState} {ov : Tile .nat sh} {vv : Tile dt sh} {mv : Tile .bool sh}
    (hAg : s₁.AgreeOn P s₂)
    (hv1 : evalOp val s₁ = some vv) (hv2 : evalOp val s₂ = some vv)
    (hm1 : evalOp m s₁ = some mv) (hm2 : evalOp m s₂ = some mv)
    (ho1 : evalOp off s₁ = some ov) (ho2 : evalOp off s₂ = some ov)
    (hOwn : ∀ i, mv.data i = Bool.true → own (Region.cast reg, ov.data i)) :
    ∃ s₁' s₂',
      stepStmt (.store dt sh (.region reg off) val (.mask m)) s₁ = some s₁' ∧
      stepStmt (.store dt sh (.region reg off) val (.mask m)) s₂ = some s₂' ∧
      BlockState.WriteWithin own s₁ s₁' ∧
      BlockState.WriteWithin own s₂ s₂' ∧
      s₁'.regs = s₁.regs ∧
      s₁'.AgreeOn (fun r o => P r o ∨ ∃ i : TileIndex sh, mv.data i = Bool.true ∧ Region.cast reg = r ∧ ov.data i = o) s₂' := by
  have h1 : stepStmt (.store dt sh (.region reg off) val (.mask m)) s₁ =
      some ((TileShape.allIndices sh).foldl
        (fun acc i => if mv.data i then acc.writeMemTyped dt (Region.cast reg) (ov.data i) (vv.data i) else acc) s₁) := by
    simp only [stepStmt, hv1, hm1, ho1]; rfl
  have h2 : stepStmt (.store dt sh (.region reg off) val (.mask m)) s₂ =
      some ((TileShape.allIndices sh).foldl
        (fun acc i => if mv.data i then acc.writeMemTyped dt (Region.cast reg) (ov.data i) (vv.data i) else acc) s₂) := by
    simp only [stepStmt, hv2, hm2, ho2]; rfl
  refine ⟨_, _, h1, h2, ?_, ?_, foldl_writeMemTyped_regs dt _ _ _ _ _ s₁, ?_⟩
  · exact BlockState.foldl_writeMemTypedAt_masked_writeWithin (P := own) dt
      (fun _ => Region.cast reg) (fun i => ov.data i) (fun i => vv.data i) (fun i => mv.data i)
      (TileShape.allIndices sh) s₁ (fun i _ ha => hOwn i ha)
  · exact BlockState.foldl_writeMemTypedAt_masked_writeWithin (P := own) dt
      (fun _ => Region.cast reg) (fun i => ov.data i) (fun i => vv.data i) (fun i => mv.data i)
      (TileShape.allIndices sh) s₂ (fun i _ ha => hOwn i ha)
  · have hU := foldl_writeMemTyped_agreeOn_union dt
      (fun _ => Region.cast reg) (fun i => ov.data i) (fun i => vv.data i) (fun i => mv.data i)
      P (TileShape.allIndices sh) s₁ s₂ hAg
    refine agreeOn_mono hU fun r o h => ?_
    rcases h with hP | ⟨i, ha, hreg, hoff⟩
    · exact Or.inl hP
    · exact Or.inr ⟨i, TileShape.mem_allIndices sh i, ha, hreg, hoff⟩

private theorem stepStmt_store_ptr_mask_agree {dt : TileDType} {sh : TileShape}
    {ptr : Op .ptr sh} {val : Op dt sh} {m : Op .bool sh}
    {P : RegionName → Nat → Prop} {own : WriteFootprint}
    {s₁ s₂ : BlockState} {pv : Tile .ptr sh} {vv : Tile dt sh} {mv : Tile .bool sh}
    (hAg : s₁.AgreeOn P s₂)
    (hv1 : evalOp val s₁ = some vv) (hv2 : evalOp val s₂ = some vv)
    (hm1 : evalOp m s₁ = some mv) (hm2 : evalOp m s₂ = some mv)
    (hp1 : evalOp ptr s₁ = some pv) (hp2 : evalOp ptr s₂ = some pv)
    (hOwn : ∀ i, mv.data i = Bool.true → own (pv.data i)) :
    ∃ s₁' s₂',
      stepStmt (.store dt sh (.ptr ptr) val (.mask m)) s₁ = some s₁' ∧
      stepStmt (.store dt sh (.ptr ptr) val (.mask m)) s₂ = some s₂' ∧
      BlockState.WriteWithin own s₁ s₁' ∧
      BlockState.WriteWithin own s₂ s₂' ∧
      s₁'.regs = s₁.regs ∧
      s₁'.AgreeOn (fun r o => P r o ∨ ∃ i : TileIndex sh, mv.data i = Bool.true ∧ pv.data i = (r, o)) s₂' := by
  have h1 : stepStmt (.store dt sh (.ptr ptr) val (.mask m)) s₁ =
      some ((TileShape.allIndices sh).foldl
        (fun acc i => if mv.data i then acc.writeMemTyped dt (pv.data i).1 (pv.data i).2 (vv.data i) else acc) s₁) := by
    simp only [stepStmt, hv1, hm1, hp1]; rfl
  have h2 : stepStmt (.store dt sh (.ptr ptr) val (.mask m)) s₂ =
      some ((TileShape.allIndices sh).foldl
        (fun acc i => if mv.data i then acc.writeMemTyped dt (pv.data i).1 (pv.data i).2 (vv.data i) else acc) s₂) := by
    simp only [stepStmt, hv2, hm2, hp2]; rfl
  refine ⟨_, _, h1, h2, ?_, ?_, foldl_writeMemTyped_regs dt _ _ _ _ _ s₁, ?_⟩
  · exact BlockState.foldl_writeMemTypedAt_masked_writeWithin (P := own) dt
      (fun i => (pv.data i).1) (fun i => (pv.data i).2) (fun i => vv.data i) (fun i => mv.data i)
      (TileShape.allIndices sh) s₁ (fun i _ ha => hOwn i ha)
  · exact BlockState.foldl_writeMemTypedAt_masked_writeWithin (P := own) dt
      (fun i => (pv.data i).1) (fun i => (pv.data i).2) (fun i => vv.data i) (fun i => mv.data i)
      (TileShape.allIndices sh) s₂ (fun i _ ha => hOwn i ha)
  · have hU := foldl_writeMemTyped_agreeOn_union dt
      (fun i => (pv.data i).1) (fun i => (pv.data i).2) (fun i => vv.data i) (fun i => mv.data i)
      P (TileShape.allIndices sh) s₁ s₂ hAg
    refine agreeOn_mono hU fun r o h => ?_
    rcases h with hP | ⟨i, ha, hpi⟩
    · exact Or.inl hP
    · exact Or.inr ⟨i, TileShape.mem_allIndices sh i, ha, congrArg Prod.fst hpi, congrArg Prod.snd hpi⟩

private theorem stepStmts_cons_some {st : Stmt} {rest : List Stmt} {s t : BlockState}
    (h : stepStmt st s = some t) :
    stepStmts (st :: rest) s = stepStmts rest t := by
  simp [stepStmts, h]

private theorem stepStmts_cons_of {st : Stmt} {rest : List Stmt} {s t f : BlockState}
    (h1 : stepStmt st s = some t) (h2 : stepStmts rest t = some f) :
    stepStmts (st :: rest) s = some f := by
  rw [stepStmts_cons_some h1]; exact h2

private theorem stepStmts_nil_some (s : BlockState) :
    stepStmts [] s = some s := by
  simp [stepStmts]

private theorem stepStmts_append_some :
    ∀ {l₁ l₂ : List Stmt} {s m f : BlockState},
      stepStmts l₁ s = some m → stepStmts l₂ m = some f →
      stepStmts (l₁ ++ l₂) s = some f
  | [], _, _, _, _, h1, h2 => by simp [stepStmts] at h1; subst h1; exact h2
  | a :: r, l₂, s, m, f, h1, h2 => by
      simp only [List.cons_append]
      rw [stepStmts] at h1 ⊢
      cases ha : stepStmt a s with
      | none => simp [ha] at h1
      | some s' => simp only [ha] at h1 ⊢; exact stepStmts_append_some h1 h2

private theorem stepStmt_assign_some {d : TileDType} {sh : TileShape} {n : RegName} {e : Op d sh}
    {s : BlockState} {v : Tile d sh} (h : evalOp e s = some v) :
    stepStmt (.assign d sh n e) s = some (s.setReg n d sh v) := by
  simp [stepStmt, h]

private theorem evalOp_ref_of {d : TileDType} {sh : TileShape} {n : RegName}
    {s : BlockState} {v : Tile d sh} (h : s.regs d sh n = some v) :
    evalOp (.ref d sh n) s = some v := by
  simpa only [evalOp] using h

private theorem evalOp_castFloat_of {f1 f2 : FloatDType} {sh : TileShape}
    {e : Op f1.toTileDType sh} {s : BlockState} {v : Tile f1.toTileDType sh}
    (h : evalOp e s = some v) :
    evalOp (.castFloat f1 f2 e) s = some ⟨fun i => FloatDType.cast f1 f2 (v.data i)⟩ := by
  simp only [evalOp, h, Bind.bind, Option.bind, pure, Pure.pure]

private theorem evalOp_add_of {dt : TileDType} {d : NumericDType dt} {sh1 sh2 sh3 : TileShape}
    {br : Broadcast sh1 sh2 sh3} {a : Op dt sh1} {b : Op dt sh2} {s : BlockState}
    {va : Tile dt sh1} {vb : Tile dt sh2}
    (ha : evalOp a s = some va) (hb : evalOp b s = some vb) :
    evalOp (.add d br a b) s = some (Tile.bop d.add br va vb) := by
  simp only [evalOp, ha, hb, Bind.bind, Option.bind, pure, Pure.pure]

private theorem evalOp_mul_of {dt : TileDType} {d : NumericDType dt} {sh1 sh2 sh3 : TileShape}
    {br : Broadcast sh1 sh2 sh3} {a : Op dt sh1} {b : Op dt sh2} {s : BlockState}
    {va : Tile dt sh1} {vb : Tile dt sh2}
    (ha : evalOp a s = some va) (hb : evalOp b s = some vb) :
    evalOp (.mul d br a b) s = some (Tile.bop d.mul br va vb) := by
  simp only [evalOp, ha, hb, Bind.bind, Option.bind, pure, Pure.pure]

private theorem evalOp_expandDim_zero {dt : TileDType} {n : Nat} (e : Op dt [n]) (s : BlockState) :
    evalOp (shape := [1, n]) (.expandDim ⟨0, by simp⟩ e) s =
      (evalOp e s).bind (fun v => some (Tile.expandDim ⟨0, by simp⟩ v)) := by
  simpa only [Bind.bind, pure, Pure.pure] using evalOp_expandDim (shape := [n]) ⟨0, by simp⟩ e s

private theorem evalOp_expandDim_one {dt : TileDType} {n : Nat} (e : Op dt [n]) (s : BlockState) :
    evalOp (shape := [n, 1]) (.expandDim ⟨1, by simp⟩ e) s =
      (evalOp e s).bind (fun v => some (Tile.expandDim ⟨1, by simp⟩ v)) := by
  simpa only [Bind.bind, pure, Pure.pure] using evalOp_expandDim (shape := [n]) ⟨1, by simp⟩ e s

private theorem evalOp_expandDim_ofNat0 {dt : TileDType} {n : Nat} (e : Op dt [n]) (s : BlockState) :
    evalOp (shape := [1, n]) (.expandDim 0 e) s =
      (evalOp e s).bind (fun v => some (Tile.expandDim 0 v)) := by
  simpa only [Bind.bind, pure, Pure.pure] using evalOp_expandDim (shape := [n]) 0 e s

private theorem evalOp_expandDim_ofNat1 {dt : TileDType} {n : Nat} (e : Op dt [n]) (s : BlockState) :
    evalOp (shape := [n, 1]) (.expandDim 1 e) s =
      (evalOp e s).bind (fun v => some (Tile.expandDim 1 v)) := by
  simpa only [Bind.bind, pure, Pure.pure] using evalOp_expandDim (shape := [n]) 1 e s

private theorem evalOp_expandDim_arange {n : Nat} (ax : Fin ([n].length + 1)) (s : BlockState) :
    evalOp (.expandDim ax (.arange n)) s = some (Tile.expandDim ax (Tile.vec fun i => i.val)) := by
  simp [evalOp_expandDim, evalOp]

private theorem evalOp_expandDim_arange_ofNat0 {n : Nat} (s : BlockState) :
    evalOp (shape := [1, n]) (.expandDim 0 (.arange n)) s =
      some (Tile.expandDim 0 (Tile.vec fun i => i.val)) :=
  evalOp_expandDim_arange (n := n) 0 s

private theorem evalOp_expandDim_arange_ofNat1 {n : Nat} (s : BlockState) :
    evalOp (shape := [n, 1]) (.expandDim 1 (.arange n)) s =
      some (Tile.expandDim 1 (Tile.vec fun i => i.val)) :=
  evalOp_expandDim_arange (n := n) 1 s

private theorem evalOp_expandDim_arange_mk0 {n : Nat} (s : BlockState) :
    evalOp (shape := [1, n]) (.expandDim ⟨0, by simp⟩ (.arange n)) s =
      some (Tile.expandDim ⟨0, by simp⟩ (Tile.vec fun i => i.val)) :=
  evalOp_expandDim_arange (n := n) ⟨0, by simp⟩ s

private theorem evalOp_expandDim_arange_mk1 {n : Nat} (s : BlockState) :
    evalOp (shape := [n, 1]) (.expandDim ⟨1, by simp⟩ (.arange n)) s =
      some (Tile.expandDim ⟨1, by simp⟩ (Tile.vec fun i => i.val)) :=
  evalOp_expandDim_arange (n := n) ⟨1, by simp⟩ s

private theorem dropInsertedIndex_ofNat0 {n : Nat} (i : TileIndex [1, n]) :
    TileShape.dropInsertedIndex [n] 0 1 i = i.2 := rfl

private theorem dropInsertedIndex_ofNat1 {n : Nat} (i : TileIndex [n, 1]) :
    TileShape.dropInsertedIndex [n] 1 1 i = (i.1, PUnit.unit) := rfl

private theorem dropInsertedIndex_mk0 {n : Nat} (i : TileIndex [1, n]) :
    TileShape.dropInsertedIndex [n] ⟨0, by simp⟩ 1 i = i.2 := rfl

private theorem dropInsertedIndex_mk1 {n : Nat} (i : TileIndex [n, 1]) :
    TileShape.dropInsertedIndex [n] ⟨1, by simp⟩ 1 i = (i.1, PUnit.unit) := rfl

private theorem evalOp_withPrecision_of {f : FloatDType} {p : IndexComputePrecision} {sh : TileShape}
    {e : Op f.toTileDType sh} {s : BlockState} {v : Tile f.toTileDType sh}
    (h : evalOp e s = some v) :
    evalOp (.withPrecision f p e) s = some v := by
  simpa only [evalOp] using h

private theorem evalOp_dotTyped_of {l r o : FloatDType} {m k n : Nat}
    {a : Op l.toTileDType [m, k]} {b : Op r.toTileDType [k, n]} {opts : DotOptions}
    {s : BlockState} {va : Tile l.toTileDType [m, k]} {vb : Tile r.toTileDType [k, n]}
    (ha : evalOp a s = some va) (hb : evalOp b s = some vb) :
    evalOp (.dotTyped (batch := []) l r o a b opts) s =
      some ⟨fun i => FloatDType.cast .real o
        ((Tile.dot [] (M := m) (K := k) (N := n)
          ⟨fun j => FloatDType.cast l .real (va.data j)⟩
          ⟨fun j => FloatDType.cast r .real (vb.data j)⟩).data i)⟩ := by
  simp only [evalOp, Bind.bind, Option.bind, pure, Pure.pure]
  rw [show evalOp (shape := [] ++ [m, k]) a s = some va from ha,
      show evalOp (shape := [] ++ [k, n]) b s = some vb from hb]

private theorem evalOp_ne_of {dt : TileDType} {d : ComparableDType dt} {sh1 sh2 sh3 : TileShape}
    {br : Broadcast sh1 sh2 sh3} {a : Op dt sh1} {b : Op dt sh2} {s : BlockState}
    {va : Tile dt sh1} {vb : Tile dt sh2}
    (ha : evalOp a s = some va) (hb : evalOp b s = some vb) :
    evalOp (.ne d br a b) s = some (Tile.cop d.ne br va vb) := by
  simp only [evalOp, ha, hb, Bind.bind, Option.bind, pure, Pure.pure]

private theorem stepStmt_ifThen_true {cond : Op .bool []} {body : List Stmt} {s : BlockState}
    (h : evalOp cond s = some (Tile.scalar Bool.true)) :
    stepStmt (.ifThen cond body) s = stepStmts body s := by
  simp only [stepStmt, h, Bind.bind, Option.bind, Tile.scalar, ↓reduceIte]

private theorem stepStmt_ifThen_false {cond : Op .bool []} {body : List Stmt} {s : BlockState}
    (h : evalOp cond s = some (Tile.scalar Bool.false)) :
    stepStmt (.ifThen cond body) s = some s := by
  simp only [stepStmt, h, Bind.bind, Option.bind, Tile.scalar, Bool.false_eq_true, ↓reduceIte]

private theorem stepStmt_ifThenElse_true {cond : Op .bool []} {t e : List Stmt} {s : BlockState}
    (h : evalOp cond s = some (Tile.scalar Bool.true)) :
    stepStmt (.ifThenElse cond t e) s = stepStmts t s := by
  simp only [stepStmt, h, Bind.bind, Option.bind, Tile.scalar, ↓reduceIte]

private theorem stepStmt_ifThenElse_false {cond : Op .bool []} {t e : List Stmt} {s : BlockState}
    (h : evalOp cond s = some (Tile.scalar Bool.false)) :
    stepStmt (.ifThenElse cond t e) s = stepStmts e s := by
  simp only [stepStmt, h, Bind.bind, Option.bind, Tile.scalar, Bool.false_eq_true, ↓reduceIte]

private theorem stepForRangeAux_lt {idx : RegName} {cur stop step : Nat}
    {body : List Stmt} {s : BlockState} (hne : step ≠ 0) (hlt : cur < stop) :
    stepForRangeAux idx cur stop step body s =
      match stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) with
      | some s' => stepForRangeAux idx (cur + step) stop step body s'
      | none => none := by
  conv_lhs => rw [stepForRangeAux]
  rw [if_neg hne, if_pos hlt]; rfl

private theorem stepForRangeAux_ge {idx : RegName} {cur stop step : Nat}
    {body : List Stmt} {s : BlockState} (hne : step ≠ 0) (hge : stop ≤ cur) :
    stepForRangeAux idx cur stop step body s = some s := by
  conv_lhs => rw [stepForRangeAux]
  rw [if_neg hne, if_neg (Nat.not_lt.mpr hge)]

private theorem stepForLoopAux_lt {idx : RegName} {cur n : Nat}
    {body : List Stmt} {s : BlockState} (hlt : cur < n) :
    stepForLoopAux idx cur n body s =
      match stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) with
      | some s' => stepForLoopAux idx (cur + 1) n body s'
      | none => none := by
  conv_lhs => rw [stepForLoopAux]
  rw [if_pos hlt]; rfl

private theorem stepForLoopAux_ge {idx : RegName} {cur n : Nat}
    {body : List Stmt} {s : BlockState} (hge : n ≤ cur) :
    stepForLoopAux idx cur n body s = some s := by
  conv_lhs => rw [stepForLoopAux]
  rw [if_neg (Nat.not_lt.mpr hge)]

/-! ### Total memory-free expression and assignment-block checker

Discharges large blocks of pure floating-point arithmetic assignments (such as the 100+
polynomial statements in `fifth_order_sph_harmonics`) in one `rfl` step while preserving
`AgreeOn`, memory, and every register in a protected keep-list. -/

/-- Fast shadowing lookup in a pure-assignment register environment (checks concrete name first). -/
private def envLookup (d : TileDType) (sh : TileShape) (n : RegName) :
    List (TileDType × TileShape × RegName) → Bool
  | [] => Bool.false
  | (d', sh', n') :: rest =>
      if n' == n then (d' == d) && (sh' == sh) else envLookup d sh n rest

/-- Check that `e` uses only pure total arithmetic/cast/broadcast/dot/ref ops with every
referenced register present in `env`. -/
private def opPureSafe (env : List (TileDType × TileShape × RegName)) :
    {d : TileDType} → {sh : TileShape} → Op d sh → Bool
  | _, _, .const _ => Bool.true
  | _, _, .constFloat _ _ => Bool.true
  | _, _, .constNat _ => Bool.true
  | _, _, .constInt _ => Bool.true
  | _, _, .constBool _ => Bool.true
  | _, _, .programId _ => Bool.true
  | _, _, .numPrograms _ => Bool.true
  | d, sh, .ref _ _ n => envLookup d sh n env
  | _, _, .arange _ => Bool.true
  | _, _, .broadcast a _ => opPureSafe env a
  | _, _, .full _ a => opPureSafe env a
  | _, _, .withPrecision _ _ a => opPureSafe env a
  | _, _, .castFloat _ _ a => opPureSafe env a
  | _, _, .negFloat _ a => opPureSafe env a
  | _, _, .castNatToInt a => opPureSafe env a
  | _, _, .castIntToNat a => opPureSafe env a
  | _, _, .expandDim _ a => opPureSafe env a
  | _, _, .reduceSum _ _ a => opPureSafe env a
  | _, _, .add _ _ a b => opPureSafe env a && opPureSafe env b
  | _, _, .sub _ _ a b => opPureSafe env a && opPureSafe env b
  | _, _, .mul _ _ a b => opPureSafe env a && opPureSafe env b
  | _, _, .div _ _ a b => opPureSafe env a && opPureSafe env b
  | _, _, .floorDiv _ _ a b => opPureSafe env a && opPureSafe env b
  | _, _, .mod _ _ a b => opPureSafe env a && opPureSafe env b
  | _, _, .exp2 a => opPureSafe env a
  | _, _, .pow _ a b => opPureSafe env a && opPureSafe env b
  | _, _, .natToReal a => opPureSafe env a
  | _, _, .intToReal a => opPureSafe env a
  | _, _, .dot a b _ => opPureSafe env a && opPureSafe env b
  | _, _, .dotTyped _ _ _ a b _ => opPureSafe env a && opPureSafe env b
  | _, _, .dotAcc _ _ _ a b c _ => opPureSafe env a && opPureSafe env b && opPureSafe env c
  | _, _, .where c a b => opPureSafe env c && opPureSafe env a && opPureSafe env b
  | _, _, _ => Bool.false

/-- Every register accepted by `envLookup` in `env` is present (`isSome`) in `s`. -/
private def RegsPresent (env : List (TileDType × TileShape × RegName)) (s : BlockState) : Prop :=
  ∀ d sh n, envLookup d sh n env = Bool.true → (s.regs d sh n).isSome = Bool.true

private theorem evalOp_opPureSafe_aux {env : List (TileDType × TileShape × RegName)}
    {s₁ s₂ : BlockState} (hpres : RegsPresent env s₁)
    (hregs : s₁.regs = s₂.regs) (hpids : s₁.pids = s₂.pids)
    (hnum : s₁.numPids = s₂.numPids) :
    ∀ {d : TileDType} {sh : TileShape} (e : Op d sh),
      opPureSafe env e = Bool.true →
      (evalOp e s₁).isSome = Bool.true ∧ evalOp e s₁ = evalOp e s₂
  | _, _, .const _, _ => ⟨by simp [evalOp], by simp [evalOp]⟩
  | _, _, .constFloat _ _, _ => ⟨by simp [evalOp], by simp [evalOp]⟩
  | _, _, .constNat _, _ => ⟨by simp [evalOp], by simp [evalOp]⟩
  | _, _, .constInt _, _ => ⟨by simp [evalOp], by simp [evalOp]⟩
  | _, _, .constBool _, _ => ⟨by simp [evalOp], by simp [evalOp]⟩
  | _, _, .programId _, _ => ⟨by simp [evalOp], by simp only [evalOp, hpids]⟩
  | _, _, .numPrograms _, _ => ⟨by simp [evalOp], by simp only [evalOp, hnum]⟩
  | _, _, .arange _, _ => ⟨by simp [evalOp], by simp [evalOp]⟩
  | d, sh, .ref _ _ n, hsafe =>
      ⟨by simpa only [evalOp] using hpres d sh n hsafe, by simp only [evalOp, hregs]⟩
  | _, _, .broadcast a _, hsafe => by
      have ⟨h1, h2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe
      cases hv : evalOp a s₁ with
      | none => simp [hv] at h1
      | some va => simp [evalOp, ← h2, hv]
  | _, _, .full _ a, hsafe => by
      have ⟨h1, h2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe
      cases hv : evalOp a s₁ with
      | none => simp [hv] at h1
      | some va => simp [evalOp, ← h2, hv]
  | _, _, .withPrecision _ _ a, hsafe => by
      simpa only [evalOp] using evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe
  | _, _, .castFloat _ _ a, hsafe => by
      have ⟨h1, h2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe
      cases hv : evalOp a s₁ with
      | none => simp [hv] at h1
      | some va => simp [evalOp, ← h2, hv]
  | _, _, .negFloat _ a, hsafe => by
      have ⟨h1, h2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe
      cases hv : evalOp a s₁ with
      | none => simp [hv] at h1
      | some va => simp [evalOp, ← h2, hv]
  | _, _, .castNatToInt a, hsafe => by
      have ⟨h1, h2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe
      cases hv : evalOp a s₁ with
      | none => simp [hv] at h1
      | some va => simp [evalOp, ← h2, hv]
  | _, _, .castIntToNat a, hsafe => by
      have ⟨h1, h2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe
      cases hv : evalOp a s₁ with
      | none => simp [hv] at h1
      | some va => simp [evalOp, ← h2, hv]
  | _, _, .expandDim _ a, hsafe => by
      have ⟨h1, h2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe
      cases hv : evalOp a s₁ with
      | none => simp [hv] at h1
      | some va => simp [evalOp, ← h2, hv]
  | _, _, .reduceSum _ _ a, hsafe => by
      have ⟨h1, h2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe
      cases hv : evalOp a s₁ with
      | none => simp [hv] at h1
      | some va => simp [evalOp, ← h2, hv]
  | _, _, .add _ _ a b, hsafe => by
      simp only [opPureSafe, Bool.and_eq_true] at hsafe
      have ⟨ha1, ha2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe.1
      have ⟨hb1, hb2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum b hsafe.2
      cases hva : evalOp a s₁ with
      | none => simp [hva] at ha1
      | some va =>
        cases hvb : evalOp b s₁ with
        | none => simp [hvb] at hb1
        | some vb => simp [evalOp, ← ha2, ← hb2, hva, hvb]
  | _, _, .sub _ _ a b, hsafe => by
      simp only [opPureSafe, Bool.and_eq_true] at hsafe
      have ⟨ha1, ha2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe.1
      have ⟨hb1, hb2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum b hsafe.2
      cases hva : evalOp a s₁ with
      | none => simp [hva] at ha1
      | some va =>
        cases hvb : evalOp b s₁ with
        | none => simp [hvb] at hb1
        | some vb => simp [evalOp, ← ha2, ← hb2, hva, hvb]
  | _, _, .mul _ _ a b, hsafe => by
      simp only [opPureSafe, Bool.and_eq_true] at hsafe
      have ⟨ha1, ha2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe.1
      have ⟨hb1, hb2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum b hsafe.2
      cases hva : evalOp a s₁ with
      | none => simp [hva] at ha1
      | some va =>
        cases hvb : evalOp b s₁ with
        | none => simp [hvb] at hb1
        | some vb => simp [evalOp, ← ha2, ← hb2, hva, hvb]
  | _, _, .div _ _ a b, hsafe => by
      simp only [opPureSafe, Bool.and_eq_true] at hsafe
      have ⟨ha1, ha2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe.1
      have ⟨hb1, hb2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum b hsafe.2
      cases hva : evalOp a s₁ with
      | none => simp [hva] at ha1
      | some va =>
        cases hvb : evalOp b s₁ with
        | none => simp [hvb] at hb1
        | some vb => simp [evalOp, ← ha2, ← hb2, hva, hvb]
  | _, _, .floorDiv _ _ a b, hsafe => by
      simp only [opPureSafe, Bool.and_eq_true] at hsafe
      have ⟨ha1, ha2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe.1
      have ⟨hb1, hb2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum b hsafe.2
      cases hva : evalOp a s₁ with
      | none => simp [hva] at ha1
      | some va =>
        cases hvb : evalOp b s₁ with
        | none => simp [hvb] at hb1
        | some vb => simp [evalOp, ← ha2, ← hb2, hva, hvb]
  | _, _, .mod _ _ a b, hsafe => by
      simp only [opPureSafe, Bool.and_eq_true] at hsafe
      have ⟨ha1, ha2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe.1
      have ⟨hb1, hb2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum b hsafe.2
      cases hva : evalOp a s₁ with
      | none => simp [hva] at ha1
      | some va =>
        cases hvb : evalOp b s₁ with
        | none => simp [hvb] at hb1
        | some vb => simp [evalOp, ← ha2, ← hb2, hva, hvb]
  | _, _, .exp2 a, hsafe => by
      have ⟨h1, h2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe
      cases hv : evalOp a s₁ with
      | none => simp [hv] at h1
      | some va => simp [evalOp, ← h2, hv]
  | _, _, .pow _ a b, hsafe => by
      simp only [opPureSafe, Bool.and_eq_true] at hsafe
      have ⟨ha1, ha2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe.1
      have ⟨hb1, hb2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum b hsafe.2
      cases hva : evalOp a s₁ with
      | none => simp [hva] at ha1
      | some va =>
        cases hvb : evalOp b s₁ with
        | none => simp [hvb] at hb1
        | some vb => simp [evalOp, ← ha2, ← hb2, hva, hvb]
  | _, _, .natToReal a, hsafe => by
      have ⟨h1, h2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe
      cases hv : evalOp a s₁ with
      | none => simp [hv] at h1
      | some va => simp [evalOp, ← h2, hv]
  | _, _, .intToReal a, hsafe => by
      have ⟨h1, h2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe
      cases hv : evalOp a s₁ with
      | none => simp [hv] at h1
      | some va => simp [evalOp, ← h2, hv]
  | _, _, .dot a b _, hsafe => by
      simp only [opPureSafe, Bool.and_eq_true] at hsafe
      have ⟨ha1, ha2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe.1
      have ⟨hb1, hb2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum b hsafe.2
      cases hva : evalOp a s₁ with
      | none => simp [hva] at ha1
      | some va =>
        cases hvb : evalOp b s₁ with
        | none => simp [hvb] at hb1
        | some vb => simp [evalOp, ← ha2, ← hb2, hva, hvb]
  | _, _, .dotTyped _ _ _ a b _, hsafe => by
      simp only [opPureSafe, Bool.and_eq_true] at hsafe
      have ⟨ha1, ha2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe.1
      have ⟨hb1, hb2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum b hsafe.2
      cases hva : evalOp a s₁ with
      | none => simp [hva] at ha1
      | some va =>
        cases hvb : evalOp b s₁ with
        | none => simp [hvb] at hb1
        | some vb => simp [evalOp, ← ha2, ← hb2, hva, hvb]
  | _, _, .dotAcc _ _ _ a b c _, hsafe => by
      simp only [opPureSafe, Bool.and_eq_true] at hsafe
      have ⟨ha1, ha2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe.1.1
      have ⟨hb1, hb2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum b hsafe.1.2
      have ⟨hc1, hc2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum c hsafe.2
      cases hva : evalOp a s₁ with
      | none => simp [hva] at ha1
      | some va =>
        cases hvb : evalOp b s₁ with
        | none => simp [hvb] at hb1
        | some vb =>
          cases hvc : evalOp c s₁ with
          | none => simp [hvc] at hc1
          | some vc => simp [evalOp, ← ha2, ← hb2, ← hc2, hva, hvb, hvc]
  | _, _, .where c a b, hsafe => by
      simp only [opPureSafe, Bool.and_eq_true] at hsafe
      have ⟨hc1, hc2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum c hsafe.1.1
      have ⟨ha1, ha2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum a hsafe.1.2
      have ⟨hb1, hb2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum b hsafe.2
      cases hvc : evalOp c s₁ with
      | none => simp [hvc] at hc1
      | some vc =>
        cases hva : evalOp a s₁ with
        | none => simp [hva] at ha1
        | some va =>
          cases hvb : evalOp b s₁ with
          | none => simp [hvb] at hb1
          | some vb => simp [evalOp, ← hc2, ← ha2, ← hb2, hvc, hva, hvb]
  | _, _, .negInf, hsafe | _, _, .rand _ _ _, hsafe | _, _, .randTensor _ _ _, hsafe
  | _, _, .philox4x32 _ _ _ _ _ _ _ _, hsafe | _, _, .uniform32 _, hsafe | _, _, .absFloat _ _, hsafe
  | _, _, .floatToInt _ _ _ _, hsafe | _, _, .floatToNat _ _ _ _, hsafe | _, _, .castRealToInt8 _, hsafe
  | _, _, .decodeFloat8E5 _ _, hsafe | _, _, .divRN _ _ _, hsafe
  | _, _, .bitAnd _ _ _, hsafe | _, _, .bitOr _ _ _, hsafe
  | _, _, .bitXor _ _ _, hsafe | _, _, .shiftLeft _ _ _, hsafe | _, _, .shiftRight _ _ _, hsafe
  | _, _, .exp _, hsafe | _, _, .libdeviceExp _, hsafe | _, _, .libdeviceLog _, hsafe
  | _, _, .libdeviceExpm1 _, hsafe | _, _, .libdeviceTanh _, hsafe | _, _, .libdeviceLog1p _, hsafe
  | _, _, .log _, hsafe | _, _, .log2 _, hsafe | _, _, .sigmoid _, hsafe
  | _, _, .sqrt _, hsafe | _, _, .sqrtRN _, hsafe | _, _, .rsqrt _, hsafe
  | _, _, .libdeviceRsqrt _, hsafe | _, _, .tanh _, hsafe | _, _, .sin _, hsafe
  | _, _, .cos _, hsafe | _, _, .tan _, hsafe | _, _, .atan _, hsafe | _, _, .cosh _, hsafe
  | _, _, .sinh _, hsafe | _, _, .erf _, hsafe | _, _, .minPosInf _, hsafe
  | _, _, .lt _ _ _ _, hsafe | _, _, .le _ _ _ _, hsafe | _, _, .eq _ _ _ _, hsafe | _, _, .gt _ _ _ _, hsafe
  | _, _, .ge _ _ _ _, hsafe | _, _, .ne _ _ _ _, hsafe | _, _, .boolAnd _ _ _, hsafe | _, _, .boolOr _ _ _, hsafe
  | _, _, .boolNot _, hsafe | _, _, .max2 _ _ _, hsafe | _, _, .maximumFloat _ _ _ _, hsafe
  | _, _, .minimumFloat _ _ _ _, hsafe | _, _, .libdevicePowi _ _ _, hsafe
  | _, _, .ite _ _ _, hsafe | _, _, .natRequire _ _, hsafe | _, _, .intRequire _ _, hsafe
  | _, _, .reduceMin _ _ _, hsafe | _, _, .reduceMax _ _ _, hsafe | _, _, .reduceMaxNat _ _ _, hsafe
  | _, _, .reduceMaxInt _ _ _, hsafe | _, _, .reduceSumInt _ _ _, hsafe | _, _, .reduceSumBool _ _ _, hsafe
  | _, _, .reduceSumTyped _ _ _ _, hsafe | _, _, .reduceMaxTyped _ _ _ _, hsafe | _, _, .scan _ _ _ _, hsafe
  | _, _, .argMax _ _, hsafe | _, _, .argMaxInt _ _, hsafe | _, _, .indexedMaxValue _ _ _, hsafe
  | _, _, .argMaxTyped _ _ _ _, hsafe | _, _, .argMin _ _, hsafe | _, _, .sort _ _, hsafe
  | _, _, .dotInt _ _ _, hsafe | _, _, .transpose _, hsafe | _, _, .reshape _ _, hsafe
  | _, _, .remap _ _ _, hsafe | _, _, .join _ _, hsafe | _, _, .split _ _, hsafe
  | _, _, .ptrBase _, hsafe | _, _, .ptrAdd _ _ _, hsafe | _, _, .ptrSub _ _ _, hsafe
  | _, _, .makeBlockPtr _ _ _ _ _ _, hsafe | _, _, .makeBlockPtrDyn _ _ _ _ _ _, hsafe
  | _, _, .makeBlockPtrDynOffsets _ _ _ _ _ _, hsafe | _, _, .makeBlockPtrDynMetadata _ _ _ _ _ _, hsafe
  | _, _, .advanceBlockPtr _ _, hsafe | _, _, .advanceBlockPtrDyn _ _, hsafe
  | _, _, .load _ _ _ _, hsafe => by
      simp [opPureSafe] at hsafe

private theorem evalOp_opPureSafe {env : List (TileDType × TileShape × RegName)}
    {s₁ s₂ : BlockState} (hpres : RegsPresent env s₁)
    (hregs : s₁.regs = s₂.regs) (hpids : s₁.pids = s₂.pids)
    (hnum : s₁.numPids = s₂.numPids)
    {d : TileDType} {sh : TileShape} (e : Op d sh) (hsafe : opPureSafe env e = Bool.true) :
    ∃ v, evalOp e s₁ = some v ∧ evalOp e s₂ = some v := by
  have ⟨h1, h2⟩ := evalOp_opPureSafe_aux hpres hregs hpids hnum e hsafe
  cases hv : evalOp e s₁ with
  | none => simp [hv] at h1
  | some v => exact ⟨v, rfl, h2.symm.trans hv⟩

/-- Check a block of pure assignments: returns the updated register environment `some env'`
if every statement is a pure total assignment that does not overwrite any register in `keep`. -/
private def checkPureBlock (keep : List RegName)
    (env : List (TileDType × TileShape × RegName)) :
    List Stmt → Option (List (TileDType × TileShape × RegName))
  | [] => some env
  | .assign d sh n e :: rest =>
      if !keep.contains n && opPureSafe env e then
        checkPureBlock keep ((d, sh, n) :: env) rest
      else none
  | _ :: _ => none

private theorem stepStmts_checkPureBlock {keep : List RegName} {P : RegionName → Nat → Prop} :
    ∀ (stmts : List Stmt) (env env' : List (TileDType × TileShape × RegName))
      (s₁ s₂ : BlockState),
      checkPureBlock keep env stmts = some env' →
      RegsPresent env s₁ →
      s₁.AgreeOn P s₂ →
      ∃ t₁ t₂,
        stepStmts stmts s₁ = some t₁ ∧
        stepStmts stmts s₂ = some t₂ ∧
        t₁.mem = s₁.mem ∧ t₂.mem = s₂.mem ∧
        t₁.AgreeOn P t₂ ∧
        RegsPresent env' t₁ ∧
        (∀ n ∈ keep, ∀ d sh, t₁.regs d sh n = s₁.regs d sh n)
  | [], env, env', s₁, s₂, hchk, hpres, hAg => by
      simp only [checkPureBlock, Option.some.injEq] at hchk
      subst hchk
      exact ⟨s₁, s₂, by simp [stepStmts], by simp [stepStmts], rfl, rfl, hAg, hpres, fun _ _ _ _ => rfl⟩
  | .assign d sh n e :: rest, env, env', s₁, s₂, hchk, hpres, hAg => by
      simp only [checkPureBlock] at hchk
      split at hchk
      · rename_i hcond
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at hcond
        obtain ⟨hnkeep, hsafe⟩ := hcond
        obtain ⟨v, hv1, hv2⟩ := evalOp_opPureSafe hpres hAg.regs hAg.pids hAg.numPids e hsafe
        have hstep1 : stepStmt (.assign d sh n e) s₁ = some (s₁.setReg n d sh v) := by
          simp [stepStmt, hv1]
        have hstep2 : stepStmt (.assign d sh n e) s₂ = some (s₂.setReg n d sh v) := by
          simp [stepStmt, hv2]
        have hpres' : RegsPresent ((d, sh, n) :: env) (s₁.setReg n d sh v) := by
          intro d' sh' n' hlk
          simp only [envLookup] at hlk
          by_cases hne : n = n'
          · subst hne
            simp only [beq_self_eq_true, ↓reduceIte, Bool.and_eq_true, beq_iff_eq] at hlk
            obtain ⟨rfl, rfl⟩ := hlk
            simp
          · have hbeq : (n == n') = Bool.false := beq_false_of_ne hne
            simp only [hbeq, Bool.false_eq_true, ↓reduceIte] at hlk
            rw [BlockState.setReg_ne_name s₁ n n' d d' sh sh' v (Ne.symm hne)]
            exact hpres d' sh' n' hlk
        obtain ⟨t₁, t₂, hr1, hr2, hm1, hm2, hAg', hpres'', hkeep⟩ :=
          stepStmts_checkPureBlock rest ((d, sh, n) :: env) env'
            (s₁.setReg n d sh v) (s₂.setReg n d sh v) hchk hpres' (hAg.setReg n d sh v)
        refine ⟨t₁, t₂, ?_, ?_, hm1, hm2, hAg', hpres'', fun m hm d' sh' => ?_⟩
        · simp [stepStmts, hstep1, hr1]
        · simp [stepStmts, hstep2, hr2]
        · rw [hkeep m hm d' sh']
          have hne : m ≠ n := by rintro rfl; simp [hm] at hnkeep
          exact BlockState.setReg_ne_name s₁ n m d d' sh sh' v hne
      · cases hchk
  | .store .. :: _, _, _, _, _, hchk, _, _ => by simp [checkPureBlock] at hchk
  | .atomicAdd .. :: _, _, _, _, _, hchk, _, _ => by simp [checkPureBlock] at hchk
  | .atomicRMW .. :: _, _, _, _, _, hchk, _, _ => by simp [checkPureBlock] at hchk
  | .forLoop .. :: _, _, _, _, _, hchk, _, _ => by simp [checkPureBlock] at hchk
  | .forRange .. :: _, _, _, _, _, hchk, _, _ => by simp [checkPureBlock] at hchk
  | .forRangeDyn .. :: _, _, _, _, _, hchk, _, _ => by simp [checkPureBlock] at hchk
  | .forRangeInt .. :: _, _, _, _, _, hchk, _, _ => by simp [checkPureBlock] at hchk
  | .ifThen .. :: _, _, _, _, _, hchk, _, _ => by simp [checkPureBlock] at hchk
  | .ifThenElse .. :: _, _, _, _, _, hchk, _, _ => by simp [checkPureBlock] at hchk

private def checkPureBlockHas (keep : List RegName)
    (want : List (TileDType × TileShape × RegName))
    (env : List (TileDType × TileShape × RegName)) (stmts : List Stmt) : Bool :=
  match checkPureBlock keep env stmts with
  | none => Bool.false
  | some env' => want.all fun e => envLookup e.1 e.2.1 e.2.2 env'

private theorem stepStmts_checkPureBlockHas {keep : List RegName}
    {want env : List (TileDType × TileShape × RegName)} {P : RegionName → Nat → Prop}
    {stmts : List Stmt} {s₁ s₂ : BlockState}
    (hchk : checkPureBlockHas keep want env stmts = Bool.true)
    (hpres : RegsPresent env s₁) (hAg : s₁.AgreeOn P s₂) :
    ∃ t₁ t₂,
      stepStmts stmts s₁ = some t₁ ∧
      stepStmts stmts s₂ = some t₂ ∧
      t₁.mem = s₁.mem ∧ t₂.mem = s₂.mem ∧
      t₁.AgreeOn P t₂ ∧
      (∀ d sh n, (d, sh, n) ∈ want → (t₁.regs d sh n).isSome = Bool.true) ∧
      (∀ n ∈ keep, ∀ d sh, t₁.regs d sh n = s₁.regs d sh n) := by
  unfold checkPureBlockHas at hchk
  cases h : checkPureBlock keep env stmts with
  | none => simp [h] at hchk
  | some env' =>
    simp only [h, List.all_eq_true] at hchk
    obtain ⟨t₁, t₂, r1, r2, m1, m2, hAg', hpres', hkeep⟩ :=
      stepStmts_checkPureBlock stmts env env' s₁ s₂ h hpres hAg
    exact ⟨t₁, t₂, r1, r2, m1, m2, hAg',
      fun d sh n hmem => hpres' d sh n (hchk (d, sh, n) hmem), hkeep⟩

private theorem regsPresent_cons {d : TileDType} {sh : TileShape} {n : RegName}
    {env : List (TileDType × TileShape × RegName)} {s : BlockState}
    (h1 : (s.regs d sh n).isSome = Bool.true) (h2 : RegsPresent env s) :
    RegsPresent ((d, sh, n) :: env) s := by
  intro d' sh' n' hlk
  simp only [envLookup] at hlk
  by_cases hne : n = n'
  · subst hne
    simp only [beq_self_eq_true, ↓reduceIte, Bool.and_eq_true, beq_iff_eq] at hlk
    obtain ⟨rfl, rfl⟩ := hlk; exact h1
  · have hbeq : (n == n') = Bool.false := beq_false_of_ne hne
    simp only [hbeq, Bool.false_eq_true, ↓reduceIte] at hlk
    exact h2 d' sh' n' hlk

private theorem regsPresent_nil (s : BlockState) : RegsPresent [] s := by
  intro _ _ _ h; cases h

private theorem regsPresent_of_all {env : List (TileDType × TileShape × RegName)} {s : BlockState}
    (h : ∀ d sh n, (d, sh, n) ∈ env → (s.regs d sh n).isSome = Bool.true) :
    RegsPresent env s := by
  induction env with
  | nil => exact regsPresent_nil s
  | cons hd tl ih =>
      exact regsPresent_cons (h hd.1 hd.2.1 hd.2.2 List.mem_cons_self)
        (ih fun d sh n hm => h d sh n (List.mem_cons_of_mem _ hm))

private theorem list_split3 {α : Type} (l : List α) (a b : Nat) (hab : a ≤ b) :
    l = l.take a ++ (l.drop a).take (b - a) ++ l.drop b := by
  have h1 : l = l.take a ++ l.drop a := (List.take_append_drop a l).symm
  have h2 : l.drop a = (l.drop a).take (b - a) ++ (l.drop a).drop (b - a) :=
    (List.take_append_drop (b - a) (l.drop a)).symm
  rw [List.drop_drop, Nat.add_sub_cancel' hab] at h2
  rw [List.append_assoc, ← h2, ← h1]

private theorem list_split4 {α : Type} (l : List α) (a b c : Nat) (hab : a ≤ b) (hbc : b ≤ c) :
    l = l.take a ++ (l.drop a).take (b - a) ++ (l.drop b).take (c - b) ++ l.drop c := by
  have h1 := list_split3 l a b hab
  have h2 : l.drop b = (l.drop b).take (c - b) ++ l.drop c := by
    have := (List.take_append_drop (c - b) (l.drop b)).symm
    rwa [List.drop_drop, Nat.add_sub_cancel' hbc] at this
  rw [List.append_assoc _ _ (l.drop c), ← h2, ← h1]

private theorem list_split5 {α : Type} (l : List α) (a b c d : Nat)
    (hab : a ≤ b) (hbc : b ≤ c) (hcd : c ≤ d) :
    l = l.take a ++ (l.drop a).take (b - a) ++ (l.drop b).take (c - b) ++
      (l.drop c).take (d - c) ++ l.drop d := by
  have h1 := list_split4 l a b c hab hbc
  have h2 : l.drop c = (l.drop c).take (d - c) ++ l.drop d := by
    have := (List.take_append_drop (d - c) (l.drop c)).symm
    rwa [List.drop_drop, Nat.add_sub_cancel' hcd] at this
  rw [List.append_assoc _ _ (l.drop d), ← h2, ← h1]

private theorem list_split6 {α : Type} (l : List α) (a b c d e : Nat)
    (hab : a ≤ b) (hbc : b ≤ c) (hcd : c ≤ d) (hde : d ≤ e) :
    l = l.take a ++ (l.drop a).take (b - a) ++ (l.drop b).take (c - b) ++
      (l.drop c).take (d - c) ++ (l.drop d).take (e - d) ++ l.drop e := by
  have h1 := list_split5 l a b c d hab hbc hcd
  have h2 : l.drop d = (l.drop d).take (e - d) ++ l.drop e := by
    have := (List.take_append_drop (e - d) (l.drop d)).symm
    rwa [List.drop_drop, Nat.add_sub_cancel' hde] at this
  rw [List.append_assoc _ _ (l.drop e), ← h2, ← h1]

/-! ## Section 1 (Row 4): `index_select_bwd`

Covers `IndexSelectBwd.sourceKernel` (and `adaptiveKernel` corollary) on the wrapper's
single-program slice grid `⟨[1]⟩`. Python launches `index_select_cat_bwd_repaired_kernel[(1,)]`
sequentially over index positions and `<=512`-column slices, so cross-program disjointness
holds vacuously without self-premises or atomics. -/

section IndexSelectBwdRow

open VeriTile.Bench.Repairs.IndexSelectBwd

/-- Exact `toAlgorithm?` projection for `index_select_bwd` (`sourceKernel`). -/
theorem index_select_bwd_toAlgorithm_ok (p : Launch) :
    (sourceKernel p).toAlgorithm? = Except.ok (sourceKernel p).toAlgKernel := by
  dsimp [sourceKernel]

/-- Active write footprint of `index_select_bwd`: region `p.destination` at offsets
`j * p.stride` for `j < min p.block p.count`. -/
def indexSelectBwdFoot (p : Launch) : WriteFootprint :=
  fun a => a.1 = p.destination ∧ ∃ j : Fin p.block, j.val < p.count ∧ a.2 = j.val * p.stride

/-- Tight read domain of `index_select_bwd`: the active `p.destination` cells plus
`p.incoming` at offsets `j < min p.block p.count`. -/
def indexSelectBwdReadDom (p : Launch) : WriteFootprint :=
  fun a =>
    indexSelectBwdFoot p a ∨
    (a.1 = p.incoming ∧ ∃ j : Fin p.block, j.val < p.count ∧ a.2 = j.val)

/-- Wrapper allocation bound for `index_select_bwd`: `p.destination` has extent
`p.count * p.stride` (when `0 < p.stride`, every active offset `j * p.stride < p.count * p.stride`). -/
def indexSelectBwdAlloc (p : Launch) : RegionName → Nat :=
  fun r => if r = p.destination then p.count * p.stride else 0

/-- Row 4 (`index_select_bwd`): every written cell lies in `p.destination` strictly below
`p.count * p.stride` whenever `0 < p.stride`. -/
theorem index_select_bwd_foot_inBounds (p : Launch) (hstride : 0 < p.stride)
    (a : MemCellAddr) (ha : indexSelectBwdFoot p a) :
    a.2 < indexSelectBwdAlloc p a.1 := by
  rcases ha with ⟨hr, j, hj, ho⟩
  simp only [indexSelectBwdAlloc, hr, ↓reduceIte, ho]
  exact Nat.mul_lt_mul_of_pos_right hj hstride

private theorem indexSelectBwd_lockstep (p : Launch) (s₁ s₂ : BlockState)
    (hAg : s₁.AgreeOn (fun r o => indexSelectBwdReadDom p (r, o)) s₂) :
    ∃ F₁ F₂, exec (sourceKernel p).toAlgKernel s₁ = some F₁ ∧
      exec (sourceKernel p).toAlgKernel s₂ = some F₂ ∧
      BlockState.WriteWithin (indexSelectBwdFoot p) s₁ F₁ ∧
      BlockState.WriteWithin (indexSelectBwdFoot p) s₂ F₂ ∧
      ∀ r o, indexSelectBwdFoot p (r, o) → F₁.mem r o = F₂.mem r o := by
  dsimp only [exec, sourceKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]
  let laneV : Tile .int [p.block] := ⟨fun i => Int.ofNat i.1.val⟩
  let actV : Tile .bool [p.block] := ⟨fun i => decide ((Int.ofNat i.1.val : Int) < (p.count : Int))⟩
  let safeV : Tile .int [p.block] := ⟨fun i => if actV.data i then Int.ofNat i.1.val else 0⟩
  have h1 : ∀ s : BlockState,
      stepStmt (.assign .int [p.block] "lane" (Op.castNatToInt (Op.arange p.block))) s =
      some (s.setReg "lane" .int [p.block] laneV) := fun _ => by simp [stepStmt, evalOp]; rfl
  let s1a := s₁.setReg "lane" .int [p.block] laneV
  let s2a := s₂.setReg "lane" .int [p.block] laneV
  have hAgA : s1a.AgreeOn (fun r o => indexSelectBwdReadDom p (r, o)) s2a := hAg.setReg _ _ _ _
  let s1b := s1a.setReg "active" .bool [p.block] actV
  let s2b := s2a.setReg "active" .bool [p.block] actV
  have hAgB : s1b.AgreeOn (fun r o => indexSelectBwdReadDom p (r, o)) s2b := hAgA.setReg _ _ _ _
  let s1c := s1b.setReg "safe" .int [p.block] safeV
  let s2c := s2b.setReg "safe" .int [p.block] safeV
  have hAgC : s1c.AgreeOn (fun r o => indexSelectBwdReadDom p (r, o)) s2c := hAgB.setReg _ _ _ _
  have hActReg : ∀ s : BlockState,
      (s.setReg "lane" .int [p.block] laneV |>.setReg "active" .bool [p.block] actV
        |>.setReg "safe" .int [p.block] safeV).regs .bool [p.block] "active" = some actV := by
    intro s; simp []
  have hSafeReg : ∀ s : BlockState,
      (s.setReg "lane" .int [p.block] laneV |>.setReg "active" .bool [p.block] actV
        |>.setReg "safe" .int [p.block] safeV).regs .int [p.block] "safe" = some safeV := by
    intro s; simp []
  have hOffDst : ∀ s : BlockState,
      evalOp (Op.castIntToNat (Op.mul .int .scalarR (Op.ref .int [p.block] "safe") (Op.constInt p.stride)))
        (s.setReg "lane" .int [p.block] laneV |>.setReg "active" .bool [p.block] actV
          |>.setReg "safe" .int [p.block] safeV) =
      some ⟨fun i => (safeV.data i * (p.stride : Int)).toNat⟩ := by
    intro s; simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex]
  have hOffIn : ∀ s : BlockState,
      evalOp (Op.castIntToNat (Op.ref .int [p.block] "safe"))
        (s.setReg "lane" .int [p.block] laneV |>.setReg "active" .bool [p.block] actV
          |>.setReg "safe" .int [p.block] safeV) =
      some ⟨fun i => (safeV.data i).toNat⟩ := by
    intro s; simp [evalOp]
  have hLoad0 := evalOp_load_region_maskOther_agree (dt := .real) (sh := [p.block])
    (r := p.destination)
    (off := Op.castIntToNat (Op.mul .int .scalarR (Op.ref .int [p.block] "safe") (Op.constInt p.stride)))
    (m := Op.ref .bool [p.block] "active") (oth := Op.broadcast (Op.const 0) [p.block]) (pad := .zero)
    (ov := ⟨fun i => (safeV.data i * (p.stride : Int)).toNat⟩) (mv := actV) (othv := ⟨fun _ => some 0⟩)
    (hOffDst s₁) (hOffDst s₂)
    (by simp [s1c, s1b, evalOp]) (by simp [s2c, s2b, evalOp])
    (by simp [evalOp]) (by simp [evalOp])
    (fun i hi => by
      have hj : i.1.val < p.count := by simpa [actV, decide_eq_true_eq] using hi
      have hsafeEq : (safeV.data i * (p.stride : Int)).toNat = i.1.val * p.stride := by
        simp only [safeV, hi, ↓reduceIte]
        change (Int.ofNat (i.1.val * p.stride)).toNat = i.1.val * p.stride; rfl
      dsimp only
      rw [hsafeEq]
      exact hAgC.mem (Or.inl ⟨rfl, i.1, hj, rfl⟩))
  obtain ⟨vLoad0, hL01, hL02⟩ := hLoad0
  let s1d := (s1c.setReg "__veritile_load_0" .real [p.block] vLoad0).setReg "current" .real [p.block]
    ⟨fun i => FloatDType.cast .real .real (vLoad0.data i)⟩
  let s2d := (s2c.setReg "__veritile_load_0" .real [p.block] vLoad0).setReg "current" .real [p.block]
    ⟨fun i => FloatDType.cast .real .real (vLoad0.data i)⟩
  have hAgD : s1d.AgreeOn (fun r o => indexSelectBwdReadDom p (r, o)) s2d :=
    (hAgC.setReg _ _ _ _).setReg _ _ _ _
  have hLoad1 := evalOp_load_region_maskOther_agree (dt := .real) (sh := [p.block])
    (r := p.incoming)
    (off := Op.castIntToNat (Op.ref .int [p.block] "safe"))
    (m := Op.ref .bool [p.block] "active") (oth := Op.broadcast (Op.const 0) [p.block]) (pad := .zero)
    (s₁ := s1d) (s₂ := s2d)
    (ov := ⟨fun i => (safeV.data i).toNat⟩) (mv := actV) (othv := ⟨fun _ => some 0⟩)
    (by simp [s1d, s1c, evalOp])
    (by simp [s2d, s2c, evalOp])
    (by simp [s1d, s1c, s1b, evalOp])
    (by simp [s2d, s2c, s2b, evalOp])
    (by simp [evalOp]) (by simp [evalOp])
    (fun i hi => by
      have hj : i.1.val < p.count := by simpa [actV, decide_eq_true_eq] using hi
      have hsafeEq : (safeV.data i).toNat = i.1.val := by
        simp only [safeV, hi, ↓reduceIte]; rfl
      dsimp only
      rw [hsafeEq]
      exact hAgD.mem (Or.inr ⟨rfl, i.1, hj, rfl⟩))
  obtain ⟨vLoad1, hL11, hL12⟩ := hLoad1
  let curV : Tile .real [p.block] := ⟨fun i => FloatDType.cast .real .real (vLoad0.data i)⟩
  let incV : Tile .real [p.block] := ⟨fun i => FloatDType.cast .real .real (vLoad1.data i)⟩
  let resV : Tile .real [p.block] := Tile.bop NumericDType.real.add Broadcast.nil.consSame curV incV
  let s1e := ((s1d.setReg "__veritile_load_1" .real [p.block] vLoad1).setReg "incoming" .real [p.block] incV).setReg "result" .real [p.block] resV
  let s2e := ((s2d.setReg "__veritile_load_1" .real [p.block] vLoad1).setReg "incoming" .real [p.block] incV).setReg "result" .real [p.block] resV
  have hAgE : s1e.AgreeOn (fun r o => indexSelectBwdReadDom p (r, o)) s2e :=
    ((hAgD.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
  have hStore := stepStmt_store_region_mask_agree (dt := .real) (sh := [p.block])
    (reg := p.destination)
    (off := Op.castIntToNat (Op.mul .int .scalarR (Op.ref .int [p.block] "safe") (Op.constInt p.stride)))
    (val := Op.ref .real [p.block] "result")
    (m := Op.ref .bool [p.block] "active")
    (ov := ⟨fun i => (safeV.data i * (p.stride : Int)).toNat⟩) (vv := resV) (mv := actV)
    (own := indexSelectBwdFoot p) hAgE
    (by simp [s1e, evalOp]) (by simp [s2e, evalOp])
    (by simp [s1e, s1d, s1c, s1b, evalOp]) (by simp [s2e, s2d, s2c, s2b, evalOp])
    (by simp [s1e, s1d, s1c, s1b, s1a, evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex])
    (by simp [s2e, s2d, s2c, s2b, s2a, evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex])
    (fun i hi => by
      have hj : i.1.val < p.count := by simpa [actV, decide_eq_true_eq] using hi
      have hsafeEq : (safeV.data i * (p.stride : Int)).toNat = i.1.val * p.stride := by
        simp only [safeV, hi, ↓reduceIte]
        change (Int.ofNat (i.1.val * p.stride)).toNat = i.1.val * p.stride; rfl
      exact ⟨rfl, i.1, hj, hsafeEq⟩)
  obtain ⟨F₁, F₂, hSt1, hSt2, hW1, hW2, _, hAgF⟩ := hStore
  have hStepAll : ∀ (st : BlockState)
      (hL0 : evalOp (Op.load .real (.region p.destination (Op.castIntToNat (Op.mul .int .scalarR (Op.ref .int [p.block] "safe") (Op.constInt p.stride)))) (.maskOther (Op.ref .bool [p.block] "active") (Op.broadcast (Op.const 0) [p.block])))
        (((st.setReg "lane" .int [p.block] laneV).setReg "active" .bool [p.block] actV).setReg "safe" .int [p.block] safeV) = some vLoad0)
      (hL1 : evalOp (Op.load .real (.region p.incoming (Op.castIntToNat (Op.ref .int [p.block] "safe"))) (.maskOther (Op.ref .bool [p.block] "active") (Op.broadcast (Op.const 0) [p.block])))
        (((((st.setReg "lane" .int [p.block] laneV).setReg "active" .bool [p.block] actV).setReg "safe" .int [p.block] safeV).setReg "__veritile_load_0" .real [p.block] vLoad0).setReg "current" .real [p.block] curV) = some vLoad1)
      (F : BlockState)
      (hSt : stepStmt (.store .real [p.block] (.region p.destination (Op.castIntToNat (Op.mul .int .scalarR (Op.ref .int [p.block] "safe") (Op.constInt p.stride)))) (Op.ref .real [p.block] "result") (.mask (Op.ref .bool [p.block] "active")))
        ((((((((st.setReg "lane" .int [p.block] laneV).setReg "active" .bool [p.block] actV).setReg "safe" .int [p.block] safeV).setReg "__veritile_load_0" .real [p.block] vLoad0).setReg "current" .real [p.block] curV).setReg "__veritile_load_1" .real [p.block] vLoad1).setReg "incoming" .real [p.block] incV).setReg "result" .real [p.block] resV) = some F),
      stepStmts
        [.assign .int [p.block] "lane" (Op.castNatToInt (Op.arange p.block)),
         .assign .bool [p.block] "active" (Op.lt .int .scalarR (Op.ref .int [p.block] "lane") (Op.constInt p.count)),
         .assign .int [p.block] "safe" ((Op.ref .bool [p.block] "active").where (Op.ref .int [p.block] "lane") (Op.broadcast (Op.constInt 0) [p.block])),
         .assign .real [p.block] "__veritile_load_0" (Op.load .real (.region p.destination (Op.castIntToNat (Op.mul .int .scalarR (Op.ref .int [p.block] "safe") (Op.constInt p.stride)))) (.maskOther (Op.ref .bool [p.block] "active") (Op.broadcast (Op.const 0) [p.block]))),
         .assign .real [p.block] "current" (Op.castFloat .real .real (Op.ref .real [p.block] "__veritile_load_0")),
         .assign .real [p.block] "__veritile_load_1" (Op.load .real (.region p.incoming (Op.castIntToNat (Op.ref .int [p.block] "safe"))) (.maskOther (Op.ref .bool [p.block] "active") (Op.broadcast (Op.const 0) [p.block]))),
         .assign .real [p.block] "incoming" (Op.castFloat .real .real (Op.ref .real [p.block] "__veritile_load_1")),
         .assign .real [p.block] "result" (Op.add .real Broadcast.nil.consSame (Op.ref .real [p.block] "current") (Op.ref .real [p.block] "incoming")),
         .store .real [p.block] (.region p.destination (Op.castIntToNat (Op.mul .int .scalarR (Op.ref .int [p.block] "safe") (Op.constInt p.stride)))) (Op.ref .real [p.block] "result") (.mask (Op.ref .bool [p.block] "active"))]
        st = some F := by
    intro st hL0 hL1 F hSt
    rw [stepStmts_cons_some (h1 st)]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := actV) (by simp [evalOp, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := safeV) (by simp [evalOp, Tile.select]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some hL0)]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := curV) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
    rw [stepStmts_cons_some (stepStmt_assign_some hL1)]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := incV) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := resV) (by simp [evalOp]; rfl))]
    rw [stepStmts_cons_some hSt, stepStmts_nil_some]
  exact ⟨F₁, F₂, hStepAll s₁ hL01 hL11 F₁ hSt1, hStepAll s₂ hL02 hL12 F₂ hSt2,
    hW1, hW2, fun r o ho => hAgF.mem (Or.inl (Or.inl ho))⟩

/-- Row 4 (`index_select_bwd`): whole-grid structural contract on `sourceKernel` over the
wrapper's single-program slice grid `⟨[1]⟩`. -/
theorem index_select_bwd_structural (p : Launch) (hstride : 0 < p.stride) (s : BlockState) :
    GridStructural (sourceKernel p).toAlgKernel ⟨[1]⟩
      (fun _ => indexSelectBwdFoot p)
      (fun _ => indexSelectBwdReadDom p)
      (indexSelectBwdAlloc p) s := by
  refine GridStructural.ofProgram
    (fun idx => ProgramStructural.ofLockstep fun s₁ s₂ hAg _ _ _ _ =>
      indexSelectBwd_lockstep p s₁ s₂ hAg)
    (fun st idx F _ _ hE => writeWithin_ofLockstep
      (fun s₁ s₂ hAg _ _ _ _ => indexSelectBwd_lockstep p s₁ s₂ hAg) hE)
    (fun i₁ i₂ hne => absurd (grid1_ext (by
      have h1 := grid1_pid0_lt i₁; have h2 := grid1_pid0_lt i₂; omega)) hne)
    (fun _ a ha => index_select_bwd_foot_inBounds p hstride a ha)

/-- Row 4 (`index_select_bwd`): matching structural contract on `adaptiveKernel`. -/
theorem index_select_bwd_adaptive_structural (p : Launch) (hstride : 0 < p.stride) (s : BlockState) :
    GridStructural (adaptiveKernel p).toAlgKernel ⟨[1]⟩
      (fun _ => indexSelectBwdFoot { p with block := tailBlock p.count })
      (fun _ => indexSelectBwdReadDom { p with block := tailBlock p.count })
      (indexSelectBwdAlloc { p with block := tailBlock p.count }) s :=
  index_select_bwd_structural { p with block := tailBlock p.count } hstride s

end IndexSelectBwdRow

/-! ## Section 2 (Row 7): `masked_add_cuda`

Covers `MaskedAddCuda.sourceKernel` across both `.int32` and `.int64` `MaskStorage` profiles. -/

section MaskedAddCudaRow

open VeriTile.Bench.Repairs.MaskedAddCuda

/-- Exact `toAlgorithm?` projection for `masked_add_cuda` (`sourceKernel`, both mask storages). -/
theorem masked_add_cuda_toAlgorithm_ok (storage : MaskStorage) (grad data mask : RegionName)
    (n : Nat) (alpha : ℝ) (block : Nat) :
    (sourceKernel storage grad data mask n alpha block).toAlgorithm? =
    Except.ok (sourceKernel storage grad data mask n alpha block).toAlgKernel := by
  cases storage <;> dsimp [sourceKernel]

/-- Active write footprint of program `pid` in `masked_add_cuda`: region `grad` at offsets
`pid * block + j < n`. -/
def maskedAddFoot (grad : RegionName) (n block pid : Nat) : WriteFootprint :=
  fun a => a.1 = grad ∧ ∃ j : Fin block, pid * block + j.val < n ∧ a.2 = pid * block + j.val

/-- Tight read domain of program `pid` in `masked_add_cuda`: `mask`, `data`, and `grad` at
the program's own offsets `pid * block + j < n`. -/
def maskedAddReadDom (grad data mask : RegionName) (n block pid : Nat) : WriteFootprint :=
  fun a => (a.1 = mask ∨ a.1 = data ∨ a.1 = grad) ∧
    ∃ j : Fin block, pid * block + j.val < n ∧ a.2 = pid * block + j.val

/-- Wrapper allocation bound for `masked_add_cuda`: `grad` has extent `n`. -/
def maskedAddAlloc (grad : RegionName) (n : Nat) : RegionName → Nat :=
  fun r => if r = grad then n else 0

/-- Row 7 (`masked_add_cuda`): every written cell lies in `grad` strictly below `n`. -/
theorem masked_add_cuda_foot_inBounds (grad : RegionName) (n block G : Nat)
    (idx : GridIndex ⟨[G]⟩) (a : MemCellAddr)
    (ha : maskedAddFoot grad n block (idx.toPids 0) a) :
    a.2 < maskedAddAlloc grad n a.1 := by
  rcases ha with ⟨hr, _, hlt, ho⟩
  simp only [maskedAddAlloc, hr, ↓reduceIte, ho]
  exact hlt

private theorem maskedAdd_lockstep (storage : MaskStorage) (grad data mask : RegionName)
    (n : Nat) (alpha : ℝ) (block : Nat) (pid : Nat)
    (s₁ s₂ : BlockState)
    (hAg : s₁.AgreeOn (fun r o => maskedAddReadDom grad data mask n block pid (r, o)) s₂)
    (hp1 : s₁.pids 0 = pid) :
    ∃ F₁ F₂, exec (sourceKernel storage grad data mask n alpha block).toAlgKernel s₁ = some F₁ ∧
      exec (sourceKernel storage grad data mask n alpha block).toAlgKernel s₂ = some F₂ ∧
      BlockState.WriteWithin (maskedAddFoot grad n block pid) s₁ F₁ ∧
      BlockState.WriteWithin (maskedAddFoot grad n block pid) s₂ F₂ ∧
      ∀ r o, maskedAddFoot grad n block pid (r, o) → F₁.mem r o = F₂.mem r o := by
  have hp2 : s₂.pids 0 = pid := by rw [← hAg.pids, hp1]
  cases storage <;> (
    dsimp only [exec, sourceKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]
    let offV : Tile .nat [block] := ⟨fun i => pid * block + i.1.val⟩
    let m0V : Tile .bool [block] := ⟨fun i => decide (pid * block + i.1.val < n)⟩
    let s1a := (((s₁.setReg "pid" .nat [] (Tile.scalar pid)).setReg "block_start" .nat []
      (Tile.scalar (pid * block))).setReg "offsets" .nat [block] offV).setReg "mask" .bool [block] m0V
    let s2a := (((s₂.setReg "pid" .nat [] (Tile.scalar pid)).setReg "block_start" .nat []
      (Tile.scalar (pid * block))).setReg "offsets" .nat [block] offV).setReg "mask" .bool [block] m0V
    have hAgA : s1a.AgreeOn (fun r o => maskedAddReadDom grad data mask n block pid (r, o)) s2a :=
      (((hAg.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
    have hLmask := evalOp_load_region_mask_agree (dt := .int) (sh := [block])
      (r := Region.cast mask) (off := Op.ref .nat [block] "offsets")
      (m := Op.ref .bool [block] "mask") (pad := .zero) (ov := offV) (mv := m0V)
      (by simp [s1a, evalOp]) (by simp [s2a, evalOp])
      (by simp [s1a, evalOp]) (by simp [s2a, evalOp])
      hAgA.undef
      (fun i hi => by
        have hlt : pid * block + i.1.val < n := by simpa [m0V, decide_eq_true_eq] using hi
        exact hAgA.mem ⟨Or.inl rfl, i.1, hlt, rfl⟩)
    obtain ⟨vMaskRaw, hLm1, hLm2⟩ := hLmask
    let pMaskV : Tile .bool [block] := Tile.cop ComparableDType.int.ne Broadcast.nil.consSame vMaskRaw ⟨fun _ => 0⟩
    let m1V : Tile .bool [block] := Tile.bop (fun x y : Bool => x && y) Broadcast.nil.consSame m0V
      (Tile.uop (fun x : Bool => !x) pMaskV)
    let s1b := (s1a.setReg "p_mask" .bool [block] pMaskV).setReg "mask" .bool [block] m1V
    let s2b := (s2a.setReg "p_mask" .bool [block] pMaskV).setReg "mask" .bool [block] m1V
    have hAgB : s1b.AgreeOn (fun r o => maskedAddReadDom grad data mask n block pid (r, o)) s2b :=
      (hAgA.setReg _ _ _ _).setReg _ _ _ _
    have hm1Imp : ∀ i, m1V.data i = Bool.true → pid * block + i.1.val < n := by
      intro i hi
      have h0 : m0V.data i = Bool.true := by
        simp only [m1V, Tile.bop, Bool.and_eq_true, Broadcast.leftIndex] at hi
        exact hi.1
      simpa [m0V, decide_eq_true_eq] using h0
    have hLp := evalOp_load_region_mask_agree (dt := .real) (sh := [block])
      (r := data) (off := Op.ref .nat [block] "offsets")
      (m := Op.ref .bool [block] "mask") (pad := .zero) (ov := offV) (mv := m1V)
      (by simp [s1b, s1a, evalOp]) (by simp [s2b, s2a, evalOp])
      (by simp [s1b, evalOp]) (by simp [s2b, evalOp])
      hAgB.undef
      (fun i hi => hAgB.mem ⟨Or.inr (Or.inl rfl), i.1, hm1Imp i hi, rfl⟩)
    obtain ⟨vP, hLp1, hLp2⟩ := hLp
    let s1c := s1b.setReg "p" .real [block] vP
    let s2c := s2b.setReg "p" .real [block] vP
    have hAgC : s1c.AgreeOn (fun r o => maskedAddReadDom grad data mask n block pid (r, o)) s2c :=
      hAgB.setReg _ _ _ _
    have hLg := evalOp_load_region_mask_agree (dt := .real) (sh := [block])
      (r := grad) (off := Op.ref .nat [block] "offsets")
      (m := Op.ref .bool [block] "mask") (pad := .zero) (ov := offV) (mv := m1V)
      (by simp [s1c, s1b, s1a, evalOp]) (by simp [s2c, s2b, s2a, evalOp])
      (by simp [s1c, s1b, evalOp]) (by simp [s2c, s2b, evalOp])
      hAgC.undef
      (fun i hi => hAgC.mem ⟨Or.inr (Or.inr rfl), i.1, hm1Imp i hi, rfl⟩)
    obtain ⟨vG, hLg1, hLg2⟩ := hLg
    let gNewV : Tile .real [block] := Tile.bop NumericDType.real.add Broadcast.nil.consSame vG
      (Tile.bop NumericDType.real.mul .scalarR vP (Tile.scalar (some alpha)))
    let s1d := (s1c.setReg "grad" .real [block] vG).setReg "grad" .real [block] gNewV
    let s2d := (s2c.setReg "grad" .real [block] vG).setReg "grad" .real [block] gNewV
    have hAgD : s1d.AgreeOn (fun r o => maskedAddReadDom grad data mask n block pid (r, o)) s2d :=
      (hAgC.setReg _ _ _ _).setReg _ _ _ _
    have hStore := stepStmt_store_region_mask_agree (dt := .real) (sh := [block])
      (reg := grad) (off := Op.ref .nat [block] "offsets")
      (val := Op.ref .real [block] "grad") (m := Op.ref .bool [block] "mask")
      (ov := offV) (vv := gNewV) (mv := m1V)
      (own := maskedAddFoot grad n block pid) hAgD
      (by simp [s1d, evalOp]) (by simp [s2d, evalOp])
      (by simp [s1d, s1c, s1b, evalOp]) (by simp [s2d, s2c, s2b, evalOp])
      (by simp [s1d, s1c, s1b, s1a, evalOp]) (by simp [s2d, s2c, s2b, s2a, evalOp])
      (fun i hi => ⟨rfl, i.1, hm1Imp i hi, rfl⟩)
    obtain ⟨F₁, F₂, hSt1, hSt2, hW1, hW2, _, hAgF⟩ := hStore
    let mkA (st : BlockState) :=
      (((st.setReg "pid" .nat [] (Tile.scalar pid)).setReg "block_start" .nat []
        (Tile.scalar (pid * block))).setReg "offsets" .nat [block] offV).setReg "mask" .bool [block] m0V
    let mkB (st : BlockState) :=
      ((mkA st).setReg "p_mask" .bool [block] pMaskV).setReg "mask" .bool [block] m1V
    let mkC (st : BlockState) := (mkB st).setReg "p" .real [block] vP
    let mkD (st : BlockState) := ((mkC st).setReg "grad" .real [block] vG).setReg "grad" .real [block] gNewV
    have hRun : ∀ (st : BlockState) (hp : st.pids 0 = pid)
        (hLm : evalOp (Op.load .int (.region (Region.cast mask) (Op.ref .nat [block] "offsets")) (.mask (Op.ref .bool [block] "mask"))) (mkA st) = some vMaskRaw)
        (hLp' : evalOp (Op.load .real (.region data (Op.ref .nat [block] "offsets")) (.mask (Op.ref .bool [block] "mask"))) (mkB st) = some vP)
        (hLg' : evalOp (Op.load .real (.region grad (Op.ref .nat [block] "offsets")) (.mask (Op.ref .bool [block] "mask"))) (mkC st) = some vG)
        (F : BlockState)
        (hSt : stepStmt (.store .real [block] (.region grad (Op.ref .nat [block] "offsets")) (Op.ref .real [block] "grad") (.mask (Op.ref .bool [block] "mask"))) (mkD st) = some F),
        stepStmts
          [.assign .nat [] "pid" (Op.programId 0),
           .assign .nat [] "block_start" (Op.mul .nat .nil (Op.ref .nat [] "pid") (Op.constNat block)),
           .assign .nat [block] "offsets" (Op.add .nat .scalarL (Op.ref .nat [] "block_start") (Op.arange block)),
           .assign .bool [block] "mask" (Op.lt .nat .scalarR (Op.ref .nat [block] "offsets") (Op.constNat n)),
           .assign .bool [block] "p_mask" (Op.ne .int Broadcast.nil.consSame (Op.load .int (.region (Region.cast mask) (Op.ref .nat [block] "offsets")) (.mask (Op.ref .bool [block] "mask"))) ((Op.constInt 0).broadcast [block])),
           .assign .bool [block] "mask" (Op.boolAnd Broadcast.nil.consSame (Op.ref .bool [block] "mask") (Op.boolNot (Op.ref .bool [block] "p_mask"))),
           .assign .real [block] "p" (Op.load .real (.region data (Op.ref .nat [block] "offsets")) (.mask (Op.ref .bool [block] "mask"))),
           .assign .real [block] "grad" (Op.load .real (.region grad (Op.ref .nat [block] "offsets")) (.mask (Op.ref .bool [block] "mask"))),
           .assign .real [block] "grad" (Op.add .real Broadcast.nil.consSame (Op.ref .real [block] "grad") (Op.mul .real .scalarR (Op.ref .real [block] "p") (Op.const alpha))),
           .store .real [block] (.region grad (Op.ref .nat [block] "offsets")) (Op.ref .real [block] "grad") (.mask (Op.ref .bool [block] "mask"))]
          st = some F := by
      intro st hp hLm hLp' hLg' F hSt
      rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar pid) (by simp [evalOp, hp]))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar (pid * block)) (by simp [evalOp, Tile.bop, NumericDType.mul]))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := offV) (by simp [evalOp, Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := m0V) (by simp [evalOp, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := pMaskV)
        (evalOp_ne_of hLm (by simp [evalOp])))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := m1V) (by simp [evalOp, mkA, m1V]))]
      rw [stepStmts_cons_some (stepStmt_assign_some hLp')]
      rw [stepStmts_cons_some (stepStmt_assign_some hLg')]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := gNewV) (by simp [evalOp, mkC, mkB, mkA, gNewV]))]
      rw [stepStmts_cons_some hSt, stepStmts_nil_some]
    exact ⟨F₁, F₂, hRun s₁ hp1 hLm1 hLp1 hLg1 F₁ hSt1, hRun s₂ hp2 hLm2 hLp2 hLg2 F₂ hSt2,
      hW1, hW2, fun r o ho => hAgF.mem (Or.inl ⟨Or.inr (Or.inr ho.1), ho.2⟩)⟩)

/-- Row 7 (`masked_add_cuda`): whole-grid structural contract on `sourceKernel` across both
`.int32` and `.int64` `MaskStorage` profiles. -/
theorem masked_add_cuda_structural (storage : MaskStorage) (grad data mask : RegionName)
    (n : Nat) (alpha : ℝ) (block G : Nat) (s : BlockState) :
    GridStructural (sourceKernel storage grad data mask n alpha block).toAlgKernel ⟨[G]⟩
      (fun idx => maskedAddFoot grad n block (idx.toPids 0))
      (fun idx => maskedAddReadDom grad data mask n block (idx.toPids 0))
      (maskedAddAlloc grad n) s := by
  refine GridStructural.ofProgram
    (fun idx => ProgramStructural.ofLockstep fun s₁ s₂ hAg hp _ _ _ =>
      maskedAdd_lockstep storage grad data mask n alpha block (idx.toPids 0) s₁ s₂ hAg
        (by simpa [BlockState.withGridIndex] using congrFun hp 0))
    (fun st idx F _ _ hE => writeWithin_ofLockstep
      (fun s₁ s₂ hAg hp _ _ _ =>
        maskedAdd_lockstep storage grad data mask n alpha block (idx.toPids 0) s₁ s₂ hAg
          (by simpa [BlockState.withGridIndex] using congrFun hp 0)) hE)
    (fun i₁ i₂ hne ⟨r, o⟩ ⟨_, j₁, _, h₁⟩ ⟨_, j₂, _, h₂⟩ => by
      have ⟨hp, _⟩ := stride2_inj j₁.isLt j₂.isLt (h₁.symm.trans h₂)
      exact hne (grid1_ext hp))
    (fun idx a ha => masked_add_cuda_foot_inBounds grad n block G idx a ha)

end MaskedAddCudaRow

/-! ## Section 3 (Row 2): `fused_recurrent_hgrn`

Covers both `FusedRecurrentHgrn.forwardKernel` and `FusedRecurrentHgrn.backwardKernel`
across all `USE_INITIAL_STATE`, `STORE_FINAL_STATE`, and `USE_FINAL_GRAD` flag settings. -/

section FusedRecurrentHgrnRow

open VeriTile.Bench.Repairs.FusedRecurrentHgrn

/-- Exact `toAlgorithm?` projection for `fused_recurrent_hgrn` forward kernel. -/
theorem fused_recurrent_hgrn_fwd_toAlgorithm_ok (T D BD : Nat)
    (USE_INITIAL_STATE STORE_FINAL_STATE : Bool) :
    (forwardKernel T D BD USE_INITIAL_STATE STORE_FINAL_STATE).toAlgorithm? =
    Except.ok (forwardKernel T D BD USE_INITIAL_STATE STORE_FINAL_STATE).toAlgKernel := by
  dsimp [forwardKernel]

/-- Exact `toAlgorithm?` projection for `fused_recurrent_hgrn` backward kernel. -/
theorem fused_recurrent_hgrn_bwd_toAlgorithm_ok (T D BD : Nat)
    (USE_INITIAL_STATE USE_FINAL_GRAD : Bool) :
    (backwardKernel T D BD USE_INITIAL_STATE USE_FINAL_GRAD).toAlgorithm? =
    Except.ok (backwardKernel T D BD USE_INITIAL_STATE USE_FINAL_GRAD).toAlgKernel := by
  dsimp [backwardKernel]

/-- Active write footprint of program `(i_d, i_bh)` in `fused_recurrent_hgrn` forward:
region `"o"` at `(i_bh * T + t) * D + (i_d * BD + j)` for `t < T` and `i_d * BD + j < D`,
plus `"ht"` at `i_bh * D + (i_d * BD + j)` when `STORE_FINAL_STATE = Bool.true`. -/
def hgrnFwdFoot (T D BD : Nat) (STORE_FINAL_STATE : Bool) (i_d i_bh : Nat) : WriteFootprint :=
  fun a =>
    (a.1 = "o" ∧ ∃ t : Fin T, ∃ j : Fin BD, i_d * BD + j.val < D ∧
      a.2 = i_bh * T * D + t.val * D + (i_d * BD + j.val)) ∨
    (STORE_FINAL_STATE = Bool.true ∧ a.1 = "ht" ∧ ∃ j : Fin BD, i_d * BD + j.val < D ∧
      a.2 = i_bh * D + (i_d * BD + j.val))

/-- Tight read domain of program `(i_d, i_bh)` in `fused_recurrent_hgrn` forward. -/
def hgrnFwdReadDom (T D BD : Nat) (USE_INITIAL_STATE : Bool) (i_d i_bh : Nat) : WriteFootprint :=
  fun a =>
    ((a.1 = "x" ∨ a.1 = "g") ∧ ∃ t : Fin T, ∃ j : Fin BD, i_d * BD + j.val < D ∧
      a.2 = i_bh * T * D + t.val * D + (i_d * BD + j.val)) ∨
    (USE_INITIAL_STATE = Bool.true ∧ a.1 = "h0" ∧ ∃ j : Fin BD, i_d * BD + j.val < D ∧
      a.2 = i_bh * D + (i_d * BD + j.val))

/-- Wrapper allocation bounds for `fused_recurrent_hgrn` forward (`o : [B*H, T, D]`, `ht : [B*H, D]`). -/
def hgrnFwdAlloc (BH T D : Nat) : RegionName → Nat :=
  fun r => if r = "o" then BH * T * D else if r = "ht" then BH * D else 0

/-- Row 2 (`fused_recurrent_hgrn` forward): every written cell lies strictly below
`BH * T * D` (in `"o"`) or `BH * D` (in `"ht"`). -/
theorem fused_recurrent_hgrn_fwd_foot_inBounds (T D BD GD GBH BH : Nat)
    (STORE_FINAL_STATE : Bool) (hBH : GBH ≤ BH)
    (idx : GridIndex ⟨[GD, GBH]⟩) (a : MemCellAddr)
    (ha : hgrnFwdFoot T D BD STORE_FINAL_STATE (idx.toPids 0) (idx.toPids 1) a) :
    a.2 < hgrnFwdAlloc BH T D a.1 := by
  have hibh : idx.toPids 1 < BH := Nat.lt_of_lt_of_le (grid2_pid1_lt idx) hBH
  rcases ha with ⟨hr, t, j, hlt, ho⟩ | ⟨_, hr, j, hlt, ho⟩
  · simp only [hgrnFwdAlloc, hr, ↓reduceIte, ho]
    have hstep : idx.toPids 1 * T + t.val < BH * T :=
      linear2_lt hibh t.isLt (Nat.le_refl _)
    have hlin := linear2_lt hstep hlt (Nat.le_refl _)
    nlinarith
  · simp only [hgrnFwdAlloc, hr, ↓reduceIte, ho]
    exact linear2_lt hibh hlt (Nat.le_refl _)

private theorem hgrnFwd_lockstep (T D BD : Nat) (USE_INITIAL_STATE STORE_FINAL_STATE : Bool)
    (i_d i_bh : Nat) (s₁ s₂ : BlockState)
    (hAg : s₁.AgreeOn (fun r o => hgrnFwdReadDom T D BD USE_INITIAL_STATE i_d i_bh (r, o)) s₂)
    (hp0 : s₁.pids 0 = i_d) (hp1 : s₁.pids 1 = i_bh) :
    ∃ F₁ F₂, exec (forwardKernel T D BD USE_INITIAL_STATE STORE_FINAL_STATE).toAlgKernel s₁ = some F₁ ∧
      exec (forwardKernel T D BD USE_INITIAL_STATE STORE_FINAL_STATE).toAlgKernel s₂ = some F₂ ∧
      BlockState.WriteWithin (hgrnFwdFoot T D BD STORE_FINAL_STATE i_d i_bh) s₁ F₁ ∧
      BlockState.WriteWithin (hgrnFwdFoot T D BD STORE_FINAL_STATE i_d i_bh) s₂ F₂ ∧
      ∀ r o, hgrnFwdFoot T D BD STORE_FINAL_STATE i_d i_bh (r, o) → F₁.mem r o = F₂.mem r o := by
  have hp0₂ : s₂.pids 0 = i_d := by rw [← hAg.pids, hp0]
  have hp1₂ : s₂.pids 1 = i_bh := by rw [← hAg.pids, hp1]
  let P : RegionName → Nat → Prop := fun r o => hgrnFwdReadDom T D BD USE_INITIAL_STATE i_d i_bh (r, o)
  let own : WriteFootprint := hgrnFwdFoot T D BD STORE_FINAL_STATE i_d i_bh
  let odV : Tile .nat [BD] := ⟨fun i => i_d * BD + i.1.val⟩
  let maskV : Tile .bool [BD] := ⟨fun i => decide (i_d * BD + i.1.val < D)⟩
  let ptrAt (reg : RegionName) (t : Nat) : Tile .ptr [BD] :=
    ⟨fun i => (reg, i_bh * T * D + t * D + (i_d * BD + i.1.val))⟩
  let zV : Tile .real [BD] := ⟨fun _ => some 0⟩
  dsimp only [exec, forwardKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]
  -- Prefix statements up to `b_h = tl.zeros([BD], dtype=tl.float32)`
  let prep (s : BlockState) : BlockState :=
    s |>.setReg "i_d" .nat [] (Tile.scalar i_d)
      |>.setReg "i_bh" .nat [] (Tile.scalar i_bh)
      |>.setReg "o_d" .nat [BD] odV
      |>.setReg "mask" .bool [BD] maskV
      |>.setReg "p_x" .ptr [BD] (ptrAt "x" 0)
      |>.setReg "p_g" .ptr [BD] (ptrAt "g" 0)
      |>.setReg "p_o" .ptr [BD] (ptrAt "o" 0)
      |>.setReg "b_h" .real [BD] zV
  have hAgP : (prep s₁).AgreeOn P (prep s₂) :=
    hAg |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
        |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
  -- Optional initial state load
  have hInitStep : ∃ bh0 t₁ t₂,
      stepStmt (.ifThen (.constBool USE_INITIAL_STATE)
        [.assign .ptr [BD] "p_h0" (.ptrAdd .scalarL (.ptrBase (⟨"h0"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))),
         .assign .real [BD] "b_h" (.add .real Broadcast.nil.consSame (.ref .real [BD] "b_h") (.castFloat .real .real (.load .real (.ptr (.ref .ptr [BD] "p_h0")) (.maskOther (.ref .bool [BD] "mask") (.broadcast (.const 0) [BD])))))])
        (prep s₁) = some t₁ ∧
      stepStmt (.ifThen (.constBool USE_INITIAL_STATE)
        [.assign .ptr [BD] "p_h0" (.ptrAdd .scalarL (.ptrBase (⟨"h0"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))),
         .assign .real [BD] "b_h" (.add .real Broadcast.nil.consSame (.ref .real [BD] "b_h") (.castFloat .real .real (.load .real (.ptr (.ref .ptr [BD] "p_h0")) (.maskOther (.ref .bool [BD] "mask") (.broadcast (.const 0) [BD])))))])
        (prep s₂) = some t₂ ∧
      t₁.mem = s₁.mem ∧ t₂.mem = s₂.mem ∧ t₁.AgreeOn P t₂ ∧
      t₁.regs .nat [] "i_bh" = some (Tile.scalar i_bh) ∧
      t₁.regs .nat [BD] "o_d" = some odV ∧
      t₁.regs .bool [BD] "mask" = some maskV ∧
      t₁.regs .ptr [BD] "p_x" = some (ptrAt "x" 0) ∧
      t₁.regs .ptr [BD] "p_g" = some (ptrAt "g" 0) ∧
      t₁.regs .ptr [BD] "p_o" = some (ptrAt "o" 0) ∧
      t₁.regs .real [BD] "b_h" = some bh0 := by
    cases hU : USE_INITIAL_STATE
    · refine ⟨zV, prep s₁, prep s₂, by simp [stepStmt, evalOp], by simp [stepStmt, evalOp], rfl, rfl, hAgP, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
        simp [prep]
    · let ph0V : Tile .ptr [BD] := ⟨fun i => ("h0", i_bh * D + (i_d * BD + i.1.val))⟩
      have hL := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BD])
        (ptr := .ref .ptr [BD] "p_h0") (m := .ref .bool [BD] "mask")
        (oth := .broadcast (.const 0) [BD]) (pad := .zero) (pv := ph0V) (mv := maskV) (ov := zV)
        (s₁ := (prep s₁).setReg "p_h0" .ptr [BD] ph0V)
        (s₂ := (prep s₂).setReg "p_h0" .ptr [BD] ph0V)
        (by simp [evalOp]) (by simp [evalOp])
        (by simp [prep, evalOp]) (by simp [prep, evalOp])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have hlt : i_d * BD + i.1.val < D := by simpa [maskV, decide_eq_true_eq] using hi
          exact hAgP.mem (Or.inr ⟨hU, rfl, i.1, hlt, rfl⟩))
      obtain ⟨vh0, hL1, hL2⟩ := hL
      let bh0 : Tile .real [BD] := Tile.bop NumericDType.real.add Broadcast.nil.consSame zV
        ⟨fun i => FloatDType.cast .real .real (vh0.data i)⟩
      let t₁ := ((prep s₁).setReg "p_h0" .ptr [BD] ph0V).setReg "b_h" .real [BD] bh0
      let t₂ := ((prep s₂).setReg "p_h0" .ptr [BD] ph0V).setReg "b_h" .real [BD] bh0
      have hph : ∀ s : BlockState,
          evalOp (.ptrAdd .scalarL (.ptrBase (⟨"h0"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))) (prep s) =
          some ph0V := by
        intro s
        simp [prep, evalOp, Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]
        apply tile_ext; intro i; simp [ph0V, odV]
      refine ⟨bh0, t₁, t₂, ?_, ?_, rfl, rfl, (hAgP.setReg _ _ _ _).setReg _ _ _ _,
        ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [stepStmt_ifThen_true (by simp [evalOp])]
        rw [stepStmts_cons_some (stepStmt_assign_some (hph s₁))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := bh0)
          (evalOp_add_of (evalOp_ref_of (by simp [prep])) (evalOp_castFloat_of hL1)))]
        exact stepStmts_nil_some t₁
      · rw [stepStmt_ifThen_true (by simp [evalOp])]
        rw [stepStmts_cons_some (stepStmt_assign_some (hph s₂))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := bh0)
          (evalOp_add_of (evalOp_ref_of (by simp [prep])) (evalOp_castFloat_of hL2)))]
        exact stepStmts_nil_some t₂
      all_goals simp [t₁, prep]
  obtain ⟨bh0, t₁, t₂, hI1, hI2, htm1, htm2, hAgT, hTibh, hTod, hTmask, hTpx, hTpg, hTpo, hTbh⟩ := hInitStep
  -- Loop invariant over `k : Nat` (`k ≤ T`)
  let loopBody : List Stmt :=
    [.assign .real [BD] "__veritile_load_0" (.load .real (.ptr (.ref .ptr [BD] "p_x")) (.maskOther (.ref .bool [BD] "mask") (.broadcast (.const 0) [BD]))),
     .assign .real [BD] "b_x" (.castFloat .real .real (.ref .real [BD] "__veritile_load_0")),
     .assign .real [BD] "__veritile_load_1" (.load .real (.ptr (.ref .ptr [BD] "p_g")) (.maskOther (.ref .bool [BD] "mask") (.broadcast (.const 0) [BD]))),
     .assign .real [BD] "b_g" (.castFloat .real .real (.ref .real [BD] "__veritile_load_1")),
     .assign .real [BD] "b_h" (.add .real Broadcast.nil.consSame (.mul .real Broadcast.nil.consSame (.ref .real [BD] "b_g") (.ref .real [BD] "b_h")) (.ref .real [BD] "b_x")),
     .store .real [BD] (.ptr (.ref .ptr [BD] "p_o")) (.castFloat .real .real (.ref .real [BD] "b_h")) (.mask (.ref .bool [BD] "mask")),
     .assign .ptr [BD] "p_x" (.ptrAdd .scalarR (.ref .ptr [BD] "p_x") (.constNat D)),
     .assign .ptr [BD] "p_g" (.ptrAdd .scalarR (.ref .ptr [BD] "p_g") (.constNat D)),
     .assign .ptr [BD] "p_o" (.ptrAdd .scalarR (.ref .ptr [BD] "p_o") (.constNat D))]
  have hLoop : ∀ (rem : Nat) (cur : Nat), cur + rem = T →
      ∀ (u₁ u₂ : BlockState) (bh : Tile .real [BD]) (Q : RegionName → Nat → Prop),
        (∀ r o, P r o → Q r o) →
        u₁.AgreeOn Q u₂ →
        u₁.regs .nat [] "i_bh" = some (Tile.scalar i_bh) →
        u₁.regs .nat [BD] "o_d" = some odV →
        u₁.regs .bool [BD] "mask" = some maskV →
        u₁.regs .ptr [BD] "p_x" = some (ptrAt "x" cur) →
        u₁.regs .ptr [BD] "p_g" = some (ptrAt "g" cur) →
        u₁.regs .ptr [BD] "p_o" = some (ptrAt "o" cur) →
        u₁.regs .real [BD] "b_h" = some bh →
        ∃ bh' v₁ v₂,
          stepForRangeAux "_" cur T 1 loopBody u₁ = some v₁ ∧
          stepForRangeAux "_" cur T 1 loopBody u₂ = some v₂ ∧
          BlockState.WriteWithin own u₁ v₁ ∧
          BlockState.WriteWithin own u₂ v₂ ∧
          v₁.AgreeOn (fun r o => Q r o ∨
            (r = "o" ∧ ∃ t : Fin T, cur ≤ t.val ∧ ∃ j : Fin BD, i_d * BD + j.val < D ∧
              o = i_bh * T * D + t.val * D + (i_d * BD + j.val))) v₂ ∧
          v₁.regs .nat [] "i_bh" = some (Tile.scalar i_bh) ∧
          v₁.regs .nat [BD] "o_d" = some odV ∧
          v₁.regs .bool [BD] "mask" = some maskV ∧
          v₁.regs .real [BD] "b_h" = some bh' := by
    intro rem
    induction rem with
    | zero =>
      intro cur hcur u₁ u₂ bh Q _ hAgU hibh hod hmk _ _ _ hbh
      have hge : T ≤ cur := by omega
      refine ⟨bh, u₁, u₂, stepForRangeAux_ge (by omega) hge, stepForRangeAux_ge (by omega) hge,
        fun _ _ _ => rfl, fun _ _ _ => rfl,
        agreeOn_mono hAgU (fun r o h => by
          rcases h with hQ | ⟨_, t, hle, _⟩
          · exact hQ
          · exfalso; omega), hibh, hod, hmk, hbh⟩
    | succ rem ih =>
      intro cur hcur u₁ u₂ bh Q hPQ hAgU hibh hod hmk hpx hpg hpo hbh
      have hlt : cur < T := by omega
      let a₁ := u₁.setReg "_" .nat [] (Tile.scalar cur)
      let a₂ := u₂.setReg "_" .nat [] (Tile.scalar cur)
      have hAgA : a₁.AgreeOn Q a₂ := hAgU.setReg _ _ _ _
      have hpx1 : a₁.regs .ptr [BD] "p_x" = some (ptrAt "x" cur) := by
        simpa [a₁] using hpx
      have hpg1 : a₁.regs .ptr [BD] "p_g" = some (ptrAt "g" cur) := by
        simpa [a₁] using hpg
      have hpo1 : a₁.regs .ptr [BD] "p_o" = some (ptrAt "o" cur) := by
        simpa [a₁] using hpo
      have hmk1 : a₁.regs .bool [BD] "mask" = some maskV := by
        simpa [a₁] using hmk
      have hbh1 : a₁.regs .real [BD] "b_h" = some bh := by
        simpa [a₁] using hbh
      have hLx := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BD])
        (ptr := .ref .ptr [BD] "p_x") (m := .ref .bool [BD] "mask")
        (oth := .broadcast (.const 0) [BD]) (pad := .zero)
        (s₁ := a₁) (s₂ := a₂)
        (pv := ptrAt "x" cur) (mv := maskV) (ov := zV)
        (by simp [evalOp, hpx1]) (by simp [evalOp, ← hAgA.regs, hpx1])
        (by simp [evalOp, hmk1]) (by simp [evalOp, ← hAgA.regs, hmk1])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have hj : i_d * BD + i.1.val < D := by simpa [maskV, decide_eq_true_eq] using hi
          exact hAgA.mem (hPQ _ _ (Or.inl ⟨Or.inl rfl, ⟨cur, hlt⟩, i.1, hj, rfl⟩)))
      obtain ⟨vxRaw, hLx1, hLx2⟩ := hLx
      let vx : Tile .real [BD] := ⟨fun i => FloatDType.cast .real .real (vxRaw.data i)⟩
      let b₁ := (a₁.setReg "__veritile_load_0" .real [BD] vxRaw).setReg "b_x" .real [BD] vx
      let b₂ := (a₂.setReg "__veritile_load_0" .real [BD] vxRaw).setReg "b_x" .real [BD] vx
      have hAgB : b₁.AgreeOn Q b₂ := (hAgA.setReg _ _ _ _).setReg _ _ _ _
      have hLg := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BD])
        (ptr := .ref .ptr [BD] "p_g") (m := .ref .bool [BD] "mask")
        (oth := .broadcast (.const 0) [BD]) (pad := .zero)
        (s₁ := b₁) (s₂ := b₂)
        (pv := ptrAt "g" cur) (mv := maskV) (ov := zV)
        (by simp [b₁, evalOp, hpg1])
        (by simp [b₂, evalOp, ← hAgA.regs, hpg1])
        (by simp [b₁, evalOp, hmk1])
        (by simp [b₂, evalOp, ← hAgA.regs, hmk1])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have hj : i_d * BD + i.1.val < D := by simpa [maskV, decide_eq_true_eq] using hi
          exact hAgB.mem (hPQ _ _ (Or.inl ⟨Or.inr rfl, ⟨cur, hlt⟩, i.1, hj, rfl⟩)))
      obtain ⟨vgRaw, hLg1, hLg2⟩ := hLg
      let vg : Tile .real [BD] := ⟨fun i => FloatDType.cast .real .real (vgRaw.data i)⟩
      let bhNext : Tile .real [BD] := Tile.bop NumericDType.real.add Broadcast.nil.consSame
        (Tile.bop NumericDType.real.mul Broadcast.nil.consSame vg bh) vx
      let c₁ := ((b₁.setReg "__veritile_load_1" .real [BD] vgRaw).setReg "b_g" .real [BD] vg).setReg "b_h" .real [BD] bhNext
      let c₂ := ((b₂.setReg "__veritile_load_1" .real [BD] vgRaw).setReg "b_g" .real [BD] vg).setReg "b_h" .real [BD] bhNext
      have hAgC : c₁.AgreeOn Q c₂ := ((hAgB.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      have hStore := stepStmt_store_ptr_mask_agree (dt := .real) (sh := [BD])
        (ptr := .ref .ptr [BD] "p_o")
        (val := .castFloat .real .real (.ref .real [BD] "b_h"))
        (m := .ref .bool [BD] "mask")
        (pv := ptrAt "o" cur) (vv := ⟨fun i => FloatDType.cast .real .real (bhNext.data i)⟩) (mv := maskV)
        (own := own) hAgC
        (evalOp_castFloat_of (evalOp_ref_of (by simp [c₁])))
        (evalOp_castFloat_of (evalOp_ref_of (by simp [c₂])))
        (by simp [c₁, b₁, evalOp, hmk1])
        (by simp [c₂, b₂, evalOp, ← hAgA.regs, hmk1])
        (by simp [c₁, b₁, evalOp, hpo1])
        (by simp [c₂, b₂, evalOp, ← hAgA.regs, hpo1])
        (fun i hi => by
          have hj : i_d * BD + i.1.val < D := by simpa [maskV, decide_eq_true_eq] using hi
          exact Or.inl ⟨rfl, ⟨cur, hlt⟩, i.1, hj, rfl⟩)
      obtain ⟨d₁, d₂, hSt1, hSt2, hW1, hW2, hRegsD, hAgD⟩ := hStore
      have hPtrSucc : ∀ reg, Tile.ptrAdd .scalarR (ptrAt reg cur) (Tile.scalar D) = ptrAt reg (cur + 1) := by
        intro reg; apply tile_ext; intro i
        simp only [Tile.ptrAdd, ptrAt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar]
        congr 1; ring
      let e₁ := ((d₁.setReg "p_x" .ptr [BD] (ptrAt "x" (cur + 1))).setReg "p_g" .ptr [BD] (ptrAt "g" (cur + 1))).setReg "p_o" .ptr [BD] (ptrAt "o" (cur + 1))
      let e₂ := ((d₂.setReg "p_x" .ptr [BD] (ptrAt "x" (cur + 1))).setReg "p_g" .ptr [BD] (ptrAt "g" (cur + 1))).setReg "p_o" .ptr [BD] (ptrAt "o" (cur + 1))
      have hBody1 : stepStmts loopBody a₁ = some e₁ := by
        dsimp only [loopBody]
        rw [stepStmts_cons_some (stepStmt_assign_some hLx1)]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := vx) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
        rw [stepStmts_cons_some (stepStmt_assign_some hLg1)]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := vg) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := bhNext) (by simp [evalOp, b₁, hbh1]; rfl))]
        rw [stepStmts_cons_some hSt1]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := ptrAt "x" (cur + 1)) (by simp [evalOp, hRegsD, c₁, b₁, hpx1, hPtrSucc]))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := ptrAt "g" (cur + 1)) (by simp [evalOp, hRegsD, c₁, b₁, hpg1, hPtrSucc]))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := ptrAt "o" (cur + 1)) (by simp [evalOp, hRegsD, c₁, b₁, hpo1, hPtrSucc]))]
        exact stepStmts_nil_some e₁
      have hBody2 : stepStmts loopBody a₂ = some e₂ := by
        dsimp only [loopBody]
        have hRegsD2 : d₂.regs = c₂.regs := by rw [← hAgD.regs, hRegsD, hAgC.regs]
        rw [stepStmts_cons_some (stepStmt_assign_some hLx2)]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := vx) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
        rw [stepStmts_cons_some (stepStmt_assign_some hLg2)]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := vg) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := bhNext) (by simp [evalOp, b₂, ← hAgA.regs, hbh1]; rfl))]
        rw [stepStmts_cons_some hSt2]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := ptrAt "x" (cur + 1)) (by simp [evalOp, hRegsD2, c₂, b₂, ← hAgA.regs, hpx1, hPtrSucc]))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := ptrAt "g" (cur + 1)) (by simp [evalOp, hRegsD2, c₂, b₂, ← hAgA.regs, hpg1, hPtrSucc]))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := ptrAt "o" (cur + 1)) (by simp [evalOp, hRegsD2, c₂, b₂, ← hAgA.regs, hpo1, hPtrSucc]))]
        exact stepStmts_nil_some e₂
      let Q' : RegionName → Nat → Prop := fun r o =>
        Q r o ∨ ∃ i : TileIndex [BD], maskV.data i = Bool.true ∧ (ptrAt "o" cur).data i = (r, o)
      have hAgE : e₁.AgreeOn Q' e₂ := ((hAgD.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      obtain ⟨bh', v₁, v₂, hv1, hv2, hWv1, hWv2, hAgV, hvibh, hvod, hvmk, hvbh⟩ :=
        ih (cur + 1) (by omega) e₁ e₂ bhNext Q' (fun r o hr => Or.inl (hPQ r o hr)) hAgE
          (by simp [e₁, hRegsD, c₁, b₁, a₁, hibh])
          (by simp [e₁, hRegsD, c₁, b₁, a₁, hod])
          (by simp [e₁, hRegsD, c₁, b₁, hmk1])
          (by simp [e₁])
          (by simp [e₁])
          (by simp [e₁])
          (by simp [e₁, hRegsD, c₁])
      refine ⟨bh', v₁, v₂, ?_, ?_, ?_, ?_, ?_, hvibh, hvod, hvmk, hvbh⟩
      · rw [stepForRangeAux_lt (by omega) hlt, hBody1]; exact hv1
      · rw [stepForRangeAux_lt (by omega) hlt, hBody2]; exact hv2
      · intro r o hnot
        have h1 : u₁.mem r o = e₁.mem r o := hW1 r o hnot
        have h2 : e₁.mem r o = v₁.mem r o := hWv1 r o hnot
        exact h1.trans h2
      · intro r o hnot
        have h1 : u₂.mem r o = e₂.mem r o := hW2 r o hnot
        have h2 : e₂.mem r o = v₂.mem r o := hWv2 r o hnot
        exact h1.trans h2
      · refine agreeOn_mono hAgV fun r o h => ?_
        rcases h with hQ | ⟨hr, t, hle, j, hj, ho⟩
        · exact Or.inl (Or.inl hQ)
        · by_cases heq : t.val = cur
          · refine Or.inl (Or.inr ⟨(j, PUnit.unit), ?_, ?_⟩)
            · simpa [maskV, decide_eq_true_eq] using hj
            · exact Prod.ext hr.symm (by rw [← heq]; exact ho.symm)
          · exact Or.inr ⟨hr, t, by omega, j, hj, ho⟩
  obtain ⟨bh', v₁, v₂, hv1, hv2, hWv1, hWv2, hAgV, hvibh, hvod, hvmk, hvbh⟩ :=
    hLoop T 0 (Nat.zero_add T) t₁ t₂ bh0 P (fun _ _ h => h) hAgT hTibh hTod hTmask hTpx hTpg hTpo hTbh
  -- Optional final state store
  have hFinalStep : ∃ F₁ F₂,
      stepStmt (.ifThen (.constBool STORE_FINAL_STATE)
        [.assign .ptr [BD] "p_ht" (.ptrAdd .scalarL (.ptrBase (⟨"ht"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))),
         .store .real [BD] (.ptr (.ref .ptr [BD] "p_ht")) (.castFloat .real .real (.ref .real [BD] "b_h")) (.mask (.ref .bool [BD] "mask"))])
        v₁ = some F₁ ∧
      stepStmt (.ifThen (.constBool STORE_FINAL_STATE)
        [.assign .ptr [BD] "p_ht" (.ptrAdd .scalarL (.ptrBase (⟨"ht"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))),
         .store .real [BD] (.ptr (.ref .ptr [BD] "p_ht")) (.castFloat .real .real (.ref .real [BD] "b_h")) (.mask (.ref .bool [BD] "mask"))])
        v₂ = some F₂ ∧
      BlockState.WriteWithin own v₁ F₁ ∧
      BlockState.WriteWithin own v₂ F₂ ∧
      ∀ r o, own (r, o) → F₁.mem r o = F₂.mem r o := by
    cases hS : STORE_FINAL_STATE
    · refine ⟨v₁, v₂, by simp [stepStmt, evalOp], by simp [stepStmt, evalOp], fun _ _ _ => rfl, fun _ _ _ => rfl, fun r o ho => ?_⟩
      rcases ho with ⟨hr, t, j, hj, ho⟩ | ⟨hF, _⟩
      · exact hAgV.mem (Or.inr ⟨hr, t, Nat.zero_le _, j, hj, ho⟩)
      · cases hS.symm.trans hF
    · let phtV : Tile .ptr [BD] := ⟨fun i => ("ht", i_bh * D + (i_d * BD + i.1.val))⟩
      let w₁ := v₁.setReg "p_ht" .ptr [BD] phtV
      let w₂ := v₂.setReg "p_ht" .ptr [BD] phtV
      have hAgW := hAgV.setReg "p_ht" .ptr [BD] phtV
      have hSt := stepStmt_store_ptr_mask_agree (dt := .real) (sh := [BD])
        (ptr := .ref .ptr [BD] "p_ht")
        (val := .castFloat .real .real (.ref .real [BD] "b_h"))
        (m := .ref .bool [BD] "mask")
        (s₁ := w₁) (s₂ := w₂)
        (pv := phtV) (vv := ⟨fun i => FloatDType.cast .real .real (bh'.data i)⟩) (mv := maskV)
        (own := own) hAgW
        (evalOp_castFloat_of (evalOp_ref_of (by simp [w₁, hvbh])))
        (evalOp_castFloat_of (evalOp_ref_of (by simp [w₂, ← hAgV.regs, hvbh])))
        (by simp [w₁, evalOp, hvmk])
        (by simp [w₂, evalOp, ← hAgV.regs, hvmk])
        (by simp [w₁, evalOp])
        (by simp [w₂, evalOp])
        (fun i hi => by
          have hj : i_d * BD + i.1.val < D := by simpa [maskV, decide_eq_true_eq] using hi
          exact Or.inr ⟨hS, rfl, i.1, hj, rfl⟩)
      obtain ⟨F₁, F₂, hSt1, hSt2, hWF1, hWF2, _, hAgF⟩ := hSt
      have hpht1 : evalOp (.ptrAdd .scalarL (.ptrBase (⟨"ht"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))) v₁ = some phtV := by
        simp [evalOp, hvibh, hvod, Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]
        apply tile_ext; intro i; simp [phtV, odV]
      have hpht2 : evalOp (.ptrAdd .scalarL (.ptrBase (⟨"ht"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))) v₂ = some phtV := by
        simp [evalOp, ← hAgV.regs, hvibh, hvod, Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]
        apply tile_ext; intro i; simp [phtV, odV]
      refine ⟨F₁, F₂, ?_, ?_, hWF1, hWF2, fun r o ho => ?_⟩
      · rw [stepStmt_ifThen_true (by simp [evalOp])]
        rw [stepStmts_cons_some (stepStmt_assign_some hpht1), stepStmts_cons_some hSt1, stepStmts_nil_some]
      · rw [stepStmt_ifThen_true (by simp [evalOp])]
        rw [stepStmts_cons_some (stepStmt_assign_some hpht2), stepStmts_cons_some hSt2, stepStmts_nil_some]
      · rcases ho with ⟨hr, t, j, hj, ho⟩ | ⟨_, hr, j, hj, ho⟩
        · exact hAgF.mem (Or.inl (Or.inr ⟨hr, t, Nat.zero_le _, j, hj, ho⟩))
        · refine hAgF.mem (Or.inr ⟨(j, PUnit.unit), ?_, ?_⟩)
          · simpa [maskV, decide_eq_true_eq] using hj
          · exact Prod.ext hr.symm ho.symm
  obtain ⟨F₁, F₂, hF1, hF2, hWF1, hWF2, hEqF⟩ := hFinalStep
  have hPrepExec : ∀ (s : BlockState), s.pids 0 = i_d → s.pids 1 = i_bh →
      stepStmts
        [.ifThen (.constBool Bool.true)
          [.assign .nat [] "i_d" (.programId 0),
           .assign .nat [] "i_bh" (.programId 1)],
         .assign .nat [BD] "o_d" (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_d") (.constNat BD)) (.arange BD)),
         .assign .bool [BD] "mask" (.lt .nat .scalarR (.ref .nat [BD] "o_d") (.constNat D)),
         .assign .ptr [BD] "p_x" (.ptrAdd .scalarL (.ptrBase (⟨"x"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat T)) (.constNat D)) (.ref .nat [BD] "o_d"))),
         .assign .ptr [BD] "p_g" (.ptrAdd .scalarL (.ptrBase (⟨"g"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat T)) (.constNat D)) (.ref .nat [BD] "o_d"))),
         .assign .ptr [BD] "p_o" (.ptrAdd .scalarL (.ptrBase (⟨"o"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat T)) (.constNat D)) (.ref .nat [BD] "o_d"))),
         .assign .real [BD] "b_h" (.full [BD] (.const 0))] s = some (prep s) := by
    intro s h0 h1
    rw [stepStmts_cons_some (by
      rw [stepStmt_ifThen_true (by simp [evalOp])]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar i_d) (by simp [evalOp, h0]))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar i_bh) (by simp [evalOp, h1]))]
      exact stepStmts_nil_some _)]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := odV) (by simp [evalOp, Tile.bop, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := maskV) (by simp [evalOp, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := ptrAt "x" 0) (by simp [evalOp, Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [ptrAt, odV]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := ptrAt "g" 0) (by simp [evalOp, Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [ptrAt, odV]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := ptrAt "o" 0) (by simp [evalOp, Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [ptrAt, odV]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := zV) (by simp [evalOp]; rfl))]
    exact stepStmts_nil_some (prep s)
  have hTail1 : stepStmts
      [.ifThen (.constBool USE_INITIAL_STATE)
        [.assign .ptr [BD] "p_h0" (.ptrAdd .scalarL (.ptrBase (⟨"h0"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))),
         .assign .real [BD] "b_h" (.add .real Broadcast.nil.consSame (.ref .real [BD] "b_h") (.castFloat .real .real (.load .real (.ptr (.ref .ptr [BD] "p_h0")) (.maskOther (.ref .bool [BD] "mask") (.broadcast (.const 0) [BD])))))],
       .forRange "_" 0 T 1 loopBody,
       .ifThen (.constBool STORE_FINAL_STATE)
        [.assign .ptr [BD] "p_ht" (.ptrAdd .scalarL (.ptrBase (⟨"ht"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))),
         .store .real [BD] (.ptr (.ref .ptr [BD] "p_ht")) (.castFloat .real .real (.ref .real [BD] "b_h")) (.mask (.ref .bool [BD] "mask"))]]
      (prep s₁) = some F₁ := by
    rw [stepStmts_cons_some hI1, stepStmts_cons_some (by simp only [stepStmt]; exact hv1), stepStmts_cons_some hF1, stepStmts_nil_some]
  have hTail2 : stepStmts
      [.ifThen (.constBool USE_INITIAL_STATE)
        [.assign .ptr [BD] "p_h0" (.ptrAdd .scalarL (.ptrBase (⟨"h0"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))),
         .assign .real [BD] "b_h" (.add .real Broadcast.nil.consSame (.ref .real [BD] "b_h") (.castFloat .real .real (.load .real (.ptr (.ref .ptr [BD] "p_h0")) (.maskOther (.ref .bool [BD] "mask") (.broadcast (.const 0) [BD])))))],
       .forRange "_" 0 T 1 loopBody,
       .ifThen (.constBool STORE_FINAL_STATE)
        [.assign .ptr [BD] "p_ht" (.ptrAdd .scalarL (.ptrBase (⟨"ht"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))),
         .store .real [BD] (.ptr (.ref .ptr [BD] "p_ht")) (.castFloat .real .real (.ref .real [BD] "b_h")) (.mask (.ref .bool [BD] "mask"))]]
      (prep s₂) = some F₂ := by
    rw [stepStmts_cons_some hI2, stepStmts_cons_some (by simp only [stepStmt]; exact hv2), stepStmts_cons_some hF2, stepStmts_nil_some]
  refine ⟨F₁, F₂,
    stepStmts_append_some (hPrepExec s₁ hp0 hp1) hTail1,
    stepStmts_append_some (hPrepExec s₂ hp0₂ hp1₂) hTail2,
    ?_, ?_, hEqF⟩
  · intro r o hnot; rw [← htm1, hWv1 r o hnot, hWF1 r o hnot]
  · intro r o hnot; rw [← htm2, hWv2 r o hnot, hWF2 r o hnot]

/-- Row 2 (`fused_recurrent_hgrn` forward): whole-grid structural contract on `forwardKernel`. -/
theorem fused_recurrent_hgrn_fwd_structural (T D BD GD GBH BH : Nat)
    (USE_INITIAL_STATE STORE_FINAL_STATE : Bool) (hBH : GBH ≤ BH) (s : BlockState) :
    GridStructural (forwardKernel T D BD USE_INITIAL_STATE STORE_FINAL_STATE).toAlgKernel
      ⟨[GD, GBH]⟩
      (fun idx => hgrnFwdFoot T D BD STORE_FINAL_STATE (idx.toPids 0) (idx.toPids 1))
      (fun idx => hgrnFwdReadDom T D BD USE_INITIAL_STATE (idx.toPids 0) (idx.toPids 1))
      (hgrnFwdAlloc BH T D) s := by
  refine GridStructural.ofProgram
    (fun idx => ProgramStructural.ofLockstep fun s₁ s₂ hAg hp _ _ _ =>
      hgrnFwd_lockstep T D BD USE_INITIAL_STATE STORE_FINAL_STATE (idx.toPids 0) (idx.toPids 1)
        s₁ s₂ hAg (by simpa [BlockState.withGridIndex] using congrFun hp 0)
        (by simpa [BlockState.withGridIndex] using congrFun hp 1))
    (fun st idx F _ _ hE => writeWithin_ofLockstep
      (fun s₁ s₂ hAg hp _ _ _ =>
        hgrnFwd_lockstep T D BD USE_INITIAL_STATE STORE_FINAL_STATE (idx.toPids 0) (idx.toPids 1)
          s₁ s₂ hAg (by simpa [BlockState.withGridIndex] using congrFun hp 0)
          (by simpa [BlockState.withGridIndex] using congrFun hp 1)) hE)
    (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => by
      rcases h₁ with ⟨hr₁, t₁, j₁, hlt₁, ho₁⟩ | ⟨_, hr₁, j₁, hlt₁, ho₁⟩
      · rcases h₂ with ⟨hr₂, t₂, j₂, hlt₂, ho₂⟩ | ⟨_, hr₂, _⟩
        · have heq : (i₁.toPids 1 * T + t₁.val) * D + (i₁.toPids 0 * BD + j₁.val) =
              (i₂.toPids 1 * T + t₂.val) * D + (i₂.toPids 0 * BD + j₂.val) := by
            have := ho₁.symm.trans ho₂; nlinarith
          have ⟨hbt, hd⟩ := stride2_inj hlt₁ hlt₂ heq
          have ⟨hbh, _⟩ := stride2_inj t₁.isLt t₂.isLt hbt
          have ⟨hid, _⟩ := stride2_inj j₁.isLt j₂.isLt hd
          exact hne (grid2_ext hid hbh)
        · exact absurd (hr₁.symm.trans hr₂) (by decide)
      · rcases h₂ with ⟨hr₂, _⟩ | ⟨_, hr₂, j₂, hlt₂, ho₂⟩
        · exact absurd (hr₁.symm.trans hr₂) (by decide)
        · have ⟨hbh, hd⟩ := stride2_inj hlt₁ hlt₂ (ho₁.symm.trans ho₂)
          have ⟨hid, _⟩ := stride2_inj j₁.isLt j₂.isLt hd
          exact hne (grid2_ext hid hbh))
    (fun idx a ha => fused_recurrent_hgrn_fwd_foot_inBounds T D BD GD GBH BH STORE_FINAL_STATE hBH idx a ha)

/-- Active write footprint of program `(i_d, i_bh)` in `fused_recurrent_hgrn` backward:
regions `"dx"` and `"dg"` at `(i_bh * T + i) * D + (i_d * BD + j)` for `i < T` and
`i_d * BD + j < D`. -/
def hgrnBwdFoot (T D BD i_d i_bh : Nat) : WriteFootprint :=
  fun a =>
    (a.1 = "dx" ∨ a.1 = "dg") ∧
    ∃ t : Fin T, ∃ j : Fin BD, i_d * BD + j.val < D ∧
      a.2 = (i_bh * T + t.val) * D + (i_d * BD + j.val)

/-- Tight read domain of program `(i_d, i_bh)` in `fused_recurrent_hgrn` backward (balanced
binary `Or` tree over `"g"`, `"do"`, `"o"`, `"h0"`, `"dht"`). -/
def hgrnBwdReadDom (T D BD : Nat) (USE_INITIAL_STATE USE_FINAL_GRAD : Bool)
    (i_d i_bh : Nat) : WriteFootprint :=
  fun a =>
    (((a.1 = "g" ∨ a.1 = "do") ∨ a.1 = "o") ∧
      ∃ t : Fin T, ∃ j : Fin BD, i_d * BD + j.val < D ∧
        a.2 = (i_bh * T + t.val) * D + (i_d * BD + j.val)) ∨
    (((USE_INITIAL_STATE = Bool.true ∧ a.1 = "h0") ∨ (USE_FINAL_GRAD = Bool.true ∧ a.1 = "dht")) ∧
      ∃ j : Fin BD, i_d * BD + j.val < D ∧ a.2 = i_bh * D + (i_d * BD + j.val))

/-- Wrapper allocation bounds for `fused_recurrent_hgrn` backward (`dx, dg : [B*H, T, D]`). -/
def hgrnBwdAlloc (BH T D : Nat) : RegionName → Nat :=
  fun r => if r = "dx" ∨ r = "dg" then BH * T * D else 0

/-- Row 2 (`fused_recurrent_hgrn` backward): every written cell lies in `"dx"` or `"dg"`
strictly below `BH * T * D`. -/
theorem fused_recurrent_hgrn_bwd_foot_inBounds (T D BD GD GBH BH : Nat) (hBH : GBH ≤ BH)
    (idx : GridIndex ⟨[GD, GBH]⟩) (a : MemCellAddr)
    (ha : hgrnBwdFoot T D BD (idx.toPids 0) (idx.toPids 1) a) :
    a.2 < hgrnBwdAlloc BH T D a.1 := by
  have hibh : idx.toPids 1 < BH := Nat.lt_of_lt_of_le (grid2_pid1_lt idx) hBH
  rcases ha with ⟨hr, t, j, hlt, ho⟩
  simp only [hgrnBwdAlloc, if_pos hr, ho]
  have hstep : idx.toPids 1 * T + t.val < BH * T := linear2_lt hibh t.isLt (Nat.le_refl _)
  exact linear2_lt hstep hlt (Nat.le_refl _)

private theorem hgrnBwd_lockstep (T D BD : Nat) (USE_INITIAL_STATE USE_FINAL_GRAD : Bool)
    (i_d i_bh : Nat) (s₁ s₂ : BlockState)
    (hAg : s₁.AgreeOn (fun r o => hgrnBwdReadDom T D BD USE_INITIAL_STATE USE_FINAL_GRAD i_d i_bh (r, o)) s₂)
    (hp0 : s₁.pids 0 = i_d) (hp1 : s₁.pids 1 = i_bh) :
    ∃ F₁ F₂, exec (backwardKernel T D BD USE_INITIAL_STATE USE_FINAL_GRAD).toAlgKernel s₁ = some F₁ ∧
      exec (backwardKernel T D BD USE_INITIAL_STATE USE_FINAL_GRAD).toAlgKernel s₂ = some F₂ ∧
      BlockState.WriteWithin (hgrnBwdFoot T D BD i_d i_bh) s₁ F₁ ∧
      BlockState.WriteWithin (hgrnBwdFoot T D BD i_d i_bh) s₂ F₂ ∧
      ∀ r o, hgrnBwdFoot T D BD i_d i_bh (r, o) → F₁.mem r o = F₂.mem r o := by
  have hp0₂ : s₂.pids 0 = i_d := by rw [← hAg.pids, hp0]
  have hp1₂ : s₂.pids 1 = i_bh := by rw [← hAg.pids, hp1]
  let P : RegionName → Nat → Prop :=
    fun r o => hgrnBwdReadDom T D BD USE_INITIAL_STATE USE_FINAL_GRAD i_d i_bh (r, o)
  let own : WriteFootprint := hgrnBwdFoot T D BD i_d i_bh
  let odV : Tile .nat [BD] := ⟨fun i => i_d * BD + i.1.val⟩
  let maskV : Tile .bool [BD] := ⟨fun i => decide (i_d * BD + i.1.val < D)⟩
  let zV : Tile .real [BD] := ⟨fun _ => some 0⟩
  dsimp only [exec, backwardKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]
  let prep (s : BlockState) : BlockState :=
    s |>.setReg "i_d" .nat [] (Tile.scalar i_d)
      |>.setReg "i_bh" .nat [] (Tile.scalar i_bh)
      |>.setReg "o_d" .nat [BD] odV
      |>.setReg "mask" .bool [BD] maskV
      |>.setReg "b_dh" .real [BD] zV
  have hAgP : (prep s₁).AgreeOn P (prep s₂) :=
    hAg |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
  -- Optional final-grad load
  have hInitStep : ∃ bdh0 t₁ t₂,
      stepStmt (.ifThen (.constBool USE_FINAL_GRAD)
        [.assign .real [BD] "__veritile_load_0" (.load .real (.region "dht" (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))) (.maskOther (.ref .bool [BD] "mask") (.broadcast (.const 0) [BD]))),
         .assign .real [BD] "b_dh" (.castFloat .real .real (.ref .real [BD] "__veritile_load_0"))])
        (prep s₁) = some t₁ ∧
      stepStmt (.ifThen (.constBool USE_FINAL_GRAD)
        [.assign .real [BD] "__veritile_load_0" (.load .real (.region "dht" (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))) (.maskOther (.ref .bool [BD] "mask") (.broadcast (.const 0) [BD]))),
         .assign .real [BD] "b_dh" (.castFloat .real .real (.ref .real [BD] "__veritile_load_0"))])
        (prep s₂) = some t₂ ∧
      t₁.mem = s₁.mem ∧ t₂.mem = s₂.mem ∧ t₁.AgreeOn P t₂ ∧
      t₁.regs .nat [] "i_bh" = some (Tile.scalar i_bh) ∧
      t₁.regs .nat [BD] "o_d" = some odV ∧
      t₁.regs .bool [BD] "mask" = some maskV ∧
      t₁.regs .real [BD] "b_dh" = some bdh0 := by
    cases hF : USE_FINAL_GRAD
    · refine ⟨zV, prep s₁, prep s₂, by simp [stepStmt, evalOp], by simp [stepStmt, evalOp], rfl, rfl, hAgP, ?_, ?_, ?_, ?_⟩ <;>
        simp [prep]
    · have hoff : ∀ s : BlockState,
          evalOp (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d")) (prep s) =
          some ⟨fun i => i_bh * D + (i_d * BD + i.1.val)⟩ := by
        intro s
        simp [prep, evalOp, Tile.bop, NumericDType.mul, NumericDType.add,
          Broadcast.leftIndex, Broadcast.rightIndex, odV]
      have hL := evalOp_load_region_maskOther_agree (dt := .real) (sh := [BD])
        (r := "dht")
        (off := .add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))
        (m := .ref .bool [BD] "mask") (oth := .broadcast (.const 0) [BD]) (pad := .zero)
        (s₁ := prep s₁) (s₂ := prep s₂)
        (ov := ⟨fun i => i_bh * D + (i_d * BD + i.1.val)⟩) (mv := maskV) (othv := zV)
        (hoff s₁) (hoff s₂)
        (by simp [prep, evalOp]) (by simp [prep, evalOp])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have hj : i_d * BD + i.1.val < D := by simpa [maskV, decide_eq_true_eq] using hi
          exact hAgP.mem (Or.inr ⟨Or.inr ⟨hF, rfl⟩, i.1, hj, rfl⟩))
      obtain ⟨vdht, hL1, hL2⟩ := hL
      let bdh0 : Tile .real [BD] := ⟨fun i => FloatDType.cast .real .real (vdht.data i)⟩
      let t₁ := ((prep s₁).setReg "__veritile_load_0" .real [BD] vdht).setReg "b_dh" .real [BD] bdh0
      let t₂ := ((prep s₂).setReg "__veritile_load_0" .real [BD] vdht).setReg "b_dh" .real [BD] bdh0
      refine ⟨bdh0, t₁, t₂, ?_, ?_, rfl, rfl, (hAgP.setReg _ _ _ _).setReg _ _ _ _, ?_, ?_, ?_, ?_⟩
      · rw [stepStmt_ifThen_true (by simp [evalOp])]
        rw [stepStmts_cons_some (stepStmt_assign_some hL1)]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := bdh0) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
        exact stepStmts_nil_some t₁
      · rw [stepStmt_ifThen_true (by simp [evalOp])]
        rw [stepStmts_cons_some (stepStmt_assign_some hL2)]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := bdh0) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
        exact stepStmts_nil_some t₂
      all_goals simp [t₁, prep]
  obtain ⟨bdh0, t₁, t₂, hI1, hI2, htm1, htm2, hAgT, hTibh, hTod, hTmask, hTbdh⟩ := hInitStep
  -- Loop over `step in range(0, T)` with `i = T - 1 - step`
  let tm1Op : Op .nat [] :=
    (Op.ge .nat .nil (.constNat T) (.constNat 1)).natRequire (.sub .nat .nil (.constNat T) (.constNat 1))
  let iOp : Op .nat [] :=
    (Op.ge .nat .nil tm1Op (.ref .nat [] "step")).natRequire (.sub .nat .nil tm1Op (.ref .nat [] "step"))
  let oIdxOp : Op .nat [] :=
    (Op.ge .nat .nil (.add .nat .nil (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat T)) (.ref .nat [] "i")) (.constNat 1)).natRequire
      (.sub .nat .nil (.add .nat .nil (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat T)) (.ref .nat [] "i")) (.constNat 1))
  let boStmt : Stmt :=
    .ifThenElse (.gt .nat .nil (.ref .nat [] "i") (.constNat 0))
      [.assign .real [BD] "__veritile_load_3" (.load .real (.region "o" (.add .nat .scalarL (.mul .nat .nil oIdxOp (.constNat D)) (.ref .nat [BD] "o_d"))) (.maskOther (.ref .bool [BD] "mask") (.broadcast (.const 0) [BD]))),
       .assign .real [BD] "b_o" (.castFloat .real .real (.ref .real [BD] "__veritile_load_3"))]
      [.ifThenElse (.constBool USE_INITIAL_STATE)
        [.assign .real [BD] "__veritile_load_4" (.load .real (.region "h0" (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))) (.maskOther (.ref .bool [BD] "mask") (.broadcast (.const 0) [BD]))),
         .assign .real [BD] "b_o" (.castFloat .real .real (.ref .real [BD] "__veritile_load_4"))]
        [.assign .real [BD] "b_o" (.full [BD] (.const 0))]]
  let loopBody : List Stmt :=
    [.assign .nat [] "i" iOp,
     .assign .ptr [BD] "p_g" (.ptrAdd .scalarL (.ptrBase (⟨"g"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.add .nat .nil (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat T)) (.ref .nat [] "i")) (.constNat D)) (.ref .nat [BD] "o_d"))),
     .assign .ptr [BD] "p_dx" (.ptrAdd .scalarL (.ptrBase (⟨"dx"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.add .nat .nil (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat T)) (.ref .nat [] "i")) (.constNat D)) (.ref .nat [BD] "o_d"))),
     .assign .ptr [BD] "p_dg" (.ptrAdd .scalarL (.ptrBase (⟨"dg"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.add .nat .nil (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat T)) (.ref .nat [] "i")) (.constNat D)) (.ref .nat [BD] "o_d"))),
     .assign .ptr [BD] "p_do" (.ptrAdd .scalarL (.ptrBase (⟨"do"⟩ : Region .real)) (.add .nat .scalarL (.mul .nat .nil (.add .nat .nil (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat T)) (.ref .nat [] "i")) (.constNat D)) (.ref .nat [BD] "o_d"))),
     .assign .real [BD] "__veritile_load_1" (.load .real (.ptr (.ref .ptr [BD] "p_g")) (.maskOther (.ref .bool [BD] "mask") (.broadcast (.const 0) [BD]))),
     .assign .real [BD] "b_g" (.castFloat .real .real (.ref .real [BD] "__veritile_load_1")),
     .assign .real [BD] "__veritile_load_2" (.load .real (.ptr (.ref .ptr [BD] "p_do")) (.maskOther (.ref .bool [BD] "mask") (.broadcast (.const 0) [BD]))),
     .assign .real [BD] "b_do" (.castFloat .real .real (.ref .real [BD] "__veritile_load_2")),
     boStmt,
     .assign .real [BD] "b_dh" (.add .real Broadcast.nil.consSame (.ref .real [BD] "b_dh") (.ref .real [BD] "b_do")),
     .assign .real [BD] "b_dx" (.ref .real [BD] "b_dh"),
     .assign .real [BD] "b_dg" (.mul .real Broadcast.nil.consSame (.ref .real [BD] "b_dh") (.ref .real [BD] "b_o")),
     .assign .real [BD] "b_dh" (.mul .real Broadcast.nil.consSame (.ref .real [BD] "b_dh") (.ref .real [BD] "b_g")),
     .store .real [BD] (.ptr (.ref .ptr [BD] "p_dx")) (.castFloat .real .real (.ref .real [BD] "b_dx")) (.mask (.ref .bool [BD] "mask")),
     .store .real [BD] (.ptr (.ref .ptr [BD] "p_dg")) (.castFloat .real .real (.ref .real [BD] "b_dg")) (.mask (.ref .bool [BD] "mask"))]
  have hLoop : ∀ (rem cur : Nat), cur + rem = T →
      ∀ (u₁ u₂ : BlockState) (bdh : Tile .real [BD]) (Q : RegionName → Nat → Prop),
        (∀ r o, P r o → Q r o) →
        u₁.AgreeOn Q u₂ →
        u₁.regs .nat [] "i_bh" = some (Tile.scalar i_bh) →
        u₁.regs .nat [BD] "o_d" = some odV →
        u₁.regs .bool [BD] "mask" = some maskV →
        u₁.regs .real [BD] "b_dh" = some bdh →
        ∃ v₁ v₂,
          stepForRangeAux "step" cur T 1 loopBody u₁ = some v₁ ∧
          stepForRangeAux "step" cur T 1 loopBody u₂ = some v₂ ∧
          BlockState.WriteWithin own u₁ v₁ ∧
          BlockState.WriteWithin own u₂ v₂ ∧
          v₁.AgreeOn (fun r o => Q r o ∨
            ((r = "dx" ∨ r = "dg") ∧ ∃ t : Fin T, t.val < rem ∧ ∃ j : Fin BD, i_d * BD + j.val < D ∧
              o = (i_bh * T + t.val) * D + (i_d * BD + j.val))) v₂ := by
    intro rem
    induction rem with
    | zero =>
      intro cur hcur u₁ u₂ _ Q _ hAgU _ _ _ _
      have hge : T ≤ cur := by omega
      refine ⟨u₁, u₂, stepForRangeAux_ge (by omega) hge, stepForRangeAux_ge (by omega) hge,
        fun _ _ _ => rfl, fun _ _ _ => rfl,
        agreeOn_mono hAgU (fun r o h => by rcases h with hQ | ⟨_, _, hlt, _⟩; exact hQ; omega)⟩
    | succ rem ih =>
      intro cur hcur u₁ u₂ bdh Q hPQ hAgU hibh hod hmk hbdh
      have hlt : cur < T := by omega
      have hiVal : T - 1 - cur = rem := by omega
      let a₁ := u₁.setReg "step" .nat [] (Tile.scalar cur)
      let a₂ := u₂.setReg "step" .nat [] (Tile.scalar cur)
      have hAgA : a₁.AgreeOn Q a₂ := hAgU.setReg _ _ _ _
      let ptrT (reg : RegionName) : Tile .ptr [BD] :=
        ⟨fun i => (reg, (i_bh * T + rem) * D + (i_d * BD + i.1.val))⟩
      let b₁ := a₁ |>.setReg "i" .nat [] (Tile.scalar rem) |>.setReg "p_g" .ptr [BD] (ptrT "g")
        |>.setReg "p_dx" .ptr [BD] (ptrT "dx") |>.setReg "p_dg" .ptr [BD] (ptrT "dg")
        |>.setReg "p_do" .ptr [BD] (ptrT "do")
      let b₂ := a₂ |>.setReg "i" .nat [] (Tile.scalar rem) |>.setReg "p_g" .ptr [BD] (ptrT "g")
        |>.setReg "p_dx" .ptr [BD] (ptrT "dx") |>.setReg "p_dg" .ptr [BD] (ptrT "dg")
        |>.setReg "p_do" .ptr [BD] (ptrT "do")
      have hAgB : b₁.AgreeOn Q b₂ :=
        hAgA |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
      have hmkB : b₁.regs .bool [BD] "mask" = some maskV := by simp [b₁, a₁, hmk]
      have hLg := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BD])
        (ptr := .ref .ptr [BD] "p_g") (m := .ref .bool [BD] "mask")
        (oth := .broadcast (.const 0) [BD]) (pad := .zero)
        (s₁ := b₁) (s₂ := b₂)
        (pv := ptrT "g") (mv := maskV) (ov := zV)
        (by simp [b₁, evalOp]) (by simp [b₂, evalOp])
        (by simp [evalOp, hmkB]) (by simp [evalOp, ← hAgB.regs, hmkB])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have hj : i_d * BD + i.1.val < D := by simpa [maskV, decide_eq_true_eq] using hi
          exact hAgB.mem (hPQ _ _ (Or.inl ⟨Or.inl (Or.inl rfl), ⟨rem, by omega⟩, i.1, hj, rfl⟩)))
      obtain ⟨vgRaw, hLg1, hLg2⟩ := hLg
      let vg : Tile .real [BD] := ⟨fun i => FloatDType.cast .real .real (vgRaw.data i)⟩
      let c₁ := (b₁.setReg "__veritile_load_1" .real [BD] vgRaw).setReg "b_g" .real [BD] vg
      let c₂ := (b₂.setReg "__veritile_load_1" .real [BD] vgRaw).setReg "b_g" .real [BD] vg
      have hAgC : c₁.AgreeOn Q c₂ := (hAgB.setReg _ _ _ _).setReg _ _ _ _
      have hLdo := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BD])
        (ptr := .ref .ptr [BD] "p_do") (m := .ref .bool [BD] "mask")
        (oth := .broadcast (.const 0) [BD]) (pad := .zero)
        (s₁ := c₁) (s₂ := c₂)
        (pv := ptrT "do") (mv := maskV) (ov := zV)
        (by simp [c₁, b₁, evalOp]) (by simp [c₂, b₂, evalOp])
        (by simp [c₁, evalOp, hmkB])
        (by simp [c₂, evalOp, ← hAgB.regs, hmkB])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have hj : i_d * BD + i.1.val < D := by simpa [maskV, decide_eq_true_eq] using hi
          exact hAgC.mem (hPQ _ _ (Or.inl ⟨Or.inl (Or.inr rfl), ⟨rem, by omega⟩, i.1, hj, rfl⟩)))
      obtain ⟨vdoRaw, hLdo1, hLdo2⟩ := hLdo
      let vdo : Tile .real [BD] := ⟨fun i => FloatDType.cast .real .real (vdoRaw.data i)⟩
      let d₁ := (c₁.setReg "__veritile_load_2" .real [BD] vdoRaw).setReg "b_do" .real [BD] vdo
      let d₂ := (c₂.setReg "__veritile_load_2" .real [BD] vdoRaw).setReg "b_do" .real [BD] vdo
      have hAgD : d₁.AgreeOn Q d₂ := (hAgC.setReg _ _ _ _).setReg _ _ _ _
      -- Branch for `b_o`
      have hBoBranch : ∃ vo e₁ e₂,
          stepStmt boStmt d₁ = some e₁ ∧
          stepStmt boStmt d₂ = some e₂ ∧
          e₁.mem = d₁.mem ∧ e₂.mem = d₂.mem ∧ e₁.AgreeOn Q e₂ ∧
          e₁.regs .nat [] "i_bh" = some (Tile.scalar i_bh) ∧
          e₁.regs .nat [BD] "o_d" = some odV ∧
          e₁.regs .bool [BD] "mask" = some maskV ∧
          e₁.regs .ptr [BD] "p_dx" = some (ptrT "dx") ∧
          e₁.regs .ptr [BD] "p_dg" = some (ptrT "dg") ∧
          e₁.regs .real [BD] "b_dh" = some bdh ∧
          e₁.regs .real [BD] "b_do" = some vdo ∧
          e₁.regs .real [BD] "b_g" = some vg ∧
          e₁.regs .real [BD] "b_o" = some vo := by
        by_cases hrem : 0 < rem
        · have hcond : ∀ s : BlockState, s.regs .nat [] "i" = some (Tile.scalar rem) →
              evalOp (.gt .nat .nil (.ref .nat [] "i") (.constNat 0)) s = some (Tile.scalar Bool.true) := by
            intro s hi
            simp [evalOp, hi, Tile.cop, ComparableDType.gt, hrem]
          have hoff : ∀ s : BlockState,
              s.regs .nat [] "i_bh" = some (Tile.scalar i_bh) →
              s.regs .nat [] "i" = some (Tile.scalar rem) →
              s.regs .nat [BD] "o_d" = some odV →
              evalOp (.add .nat .scalarL (.mul .nat .nil oIdxOp (.constNat D)) (.ref .nat [BD] "o_d")) s =
              some ⟨fun i => (i_bh * T + (rem - 1)) * D + (i_d * BD + i.1.val)⟩ := by
            intro s h1 h2 h3
            have hge1 : 1 ≤ i_bh * T + rem := by omega
            have hoIdx : evalOp oIdxOp s = some (Tile.scalar (i_bh * T + (rem - 1))) := by
              simp only [oIdxOp, evalOp, h1, h2, Bind.bind, Option.bind, Tile.bop, Tile.cop,
                NumericDType.mul, NumericDType.add, NumericDType.sub, ComparableDType.ge,
                Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, TileShape.allIndices,
                List.all_cons, List.all_nil, Bool.and_true, decide_eq_true_eq, hge1, ↓reduceIte]
              congr 1; apply tile_ext; intro _; dsimp only; exact Nat.add_sub_assoc hrem (i_bh * T)
            simp only [evalOp, hoIdx, h3, Bind.bind, Option.bind, Tile.bop, NumericDType.mul,
              NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar]
            rfl
          have hdibh : d₁.regs .nat [] "i_bh" = some (Tile.scalar i_bh) := by simp [d₁, c₁, b₁, a₁, hibh]
          have hdi : d₁.regs .nat [] "i" = some (Tile.scalar rem) := by simp [d₁, c₁, b₁]
          have hdod : d₁.regs .nat [BD] "o_d" = some odV := by simp [d₁, c₁, b₁, a₁, hod]
          have hdmk : d₁.regs .bool [BD] "mask" = some maskV := by simp [d₁, c₁, hmkB]
          have hLo := evalOp_load_region_maskOther_agree (dt := .real) (sh := [BD])
            (r := "o")
            (off := .add .nat .scalarL (.mul .nat .nil oIdxOp (.constNat D)) (.ref .nat [BD] "o_d"))
            (m := .ref .bool [BD] "mask") (oth := .broadcast (.const 0) [BD]) (pad := .zero)
            (s₁ := d₁) (s₂ := d₂)
            (ov := ⟨fun i => (i_bh * T + (rem - 1)) * D + (i_d * BD + i.1.val)⟩) (mv := maskV) (othv := zV)
            (hoff d₁ hdibh hdi hdod)
            (hoff d₂ (by rw [← hAgD.regs]; exact hdibh) (by rw [← hAgD.regs]; exact hdi) (by rw [← hAgD.regs]; exact hdod))
            (by simp [evalOp, hdmk]) (by simp [evalOp, ← hAgD.regs, hdmk])
            (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
            (fun i hi => by
              have hj : i_d * BD + i.1.val < D := by simpa [maskV, decide_eq_true_eq] using hi
              exact hAgD.mem (hPQ _ _ (Or.inl ⟨Or.inr rfl, ⟨rem - 1, by omega⟩, i.1, hj, rfl⟩)))
          obtain ⟨voRaw, hLo1, hLo2⟩ := hLo
          let vo : Tile .real [BD] := ⟨fun i => FloatDType.cast .real .real (voRaw.data i)⟩
          let e₁ := (d₁.setReg "__veritile_load_3" .real [BD] voRaw).setReg "b_o" .real [BD] vo
          let e₂ := (d₂.setReg "__veritile_load_3" .real [BD] voRaw).setReg "b_o" .real [BD] vo
          refine ⟨vo, e₁, e₂, ?_, ?_, rfl, rfl, (hAgD.setReg _ _ _ _).setReg _ _ _ _,
            ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · dsimp only [boStmt]
            rw [stepStmt_ifThenElse_true (hcond d₁ hdi)]
            rw [stepStmts_cons_some (stepStmt_assign_some hLo1)]
            rw [stepStmts_cons_some (stepStmt_assign_some (v := vo) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
            exact stepStmts_nil_some e₁
          · dsimp only [boStmt]
            rw [stepStmt_ifThenElse_true (hcond d₂ (by rw [← hAgD.regs]; exact hdi))]
            rw [stepStmts_cons_some (stepStmt_assign_some hLo2)]
            rw [stepStmts_cons_some (stepStmt_assign_some (v := vo) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
            exact stepStmts_nil_some e₂
          all_goals simp [e₁, d₁, c₁, b₁, a₁, hibh, hod, hmk, hbdh]
        · have hrem0 : rem = 0 := by omega
          have hcond : ∀ s : BlockState, s.regs .nat [] "i" = some (Tile.scalar rem) →
              evalOp (.gt .nat .nil (.ref .nat [] "i") (.constNat 0)) s = some (Tile.scalar Bool.false) := by
            intro s hi
            simp [evalOp, hi, Tile.cop, ComparableDType.gt, hrem0]
          have hdi : d₁.regs .nat [] "i" = some (Tile.scalar rem) := by simp [d₁, c₁, b₁]
          cases hU : USE_INITIAL_STATE
          · let e₁ := d₁.setReg "b_o" .real [BD] zV
            let e₂ := d₂.setReg "b_o" .real [BD] zV
            refine ⟨zV, e₁, e₂, ?_, ?_, rfl, rfl, hAgD.setReg _ _ _ _,
              ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · dsimp only [boStmt]
              rw [stepStmt_ifThenElse_false (hcond d₁ hdi)]
              rw [stepStmts_cons_some (by
                rw [stepStmt_ifThenElse_false (by simp [evalOp, hU])]
                rw [stepStmts_cons_some (stepStmt_assign_some (v := zV) (by simp [evalOp]; rfl)), stepStmts_nil_some]),
                stepStmts_nil_some]
            · dsimp only [boStmt]
              rw [stepStmt_ifThenElse_false (hcond d₂ (by rw [← hAgD.regs]; exact hdi))]
              rw [stepStmts_cons_some (by
                rw [stepStmt_ifThenElse_false (by simp [evalOp, hU])]
                rw [stepStmts_cons_some (stepStmt_assign_some (v := zV) (by simp [evalOp]; rfl)), stepStmts_nil_some]),
                stepStmts_nil_some]
            all_goals simp [e₁, d₁, c₁, b₁, a₁, hibh, hod, hmk, hbdh]
          · have hdibh : d₁.regs .nat [] "i_bh" = some (Tile.scalar i_bh) := by simp [d₁, c₁, b₁, a₁, hibh]
            have hdod : d₁.regs .nat [BD] "o_d" = some odV := by simp [d₁, c₁, b₁, a₁, hod]
            have hdmk : d₁.regs .bool [BD] "mask" = some maskV := by simp [d₁, c₁, hmkB]
            have hoff : ∀ s : BlockState,
                s.regs .nat [] "i_bh" = some (Tile.scalar i_bh) →
                s.regs .nat [BD] "o_d" = some odV →
                evalOp (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d")) s =
                some ⟨fun i => i_bh * D + (i_d * BD + i.1.val)⟩ := by
              intro s h1 h2
              simp [evalOp, h1, h2, Tile.bop, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, odV]
            have hLh0 := evalOp_load_region_maskOther_agree (dt := .real) (sh := [BD])
              (r := "h0")
              (off := .add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))
              (m := .ref .bool [BD] "mask") (oth := .broadcast (.const 0) [BD]) (pad := .zero)
              (s₁ := d₁) (s₂ := d₂)
              (ov := ⟨fun i => i_bh * D + (i_d * BD + i.1.val)⟩) (mv := maskV) (othv := zV)
              (hoff d₁ hdibh hdod)
              (hoff d₂ (by rw [← hAgD.regs]; exact hdibh) (by rw [← hAgD.regs]; exact hdod))
              (by simp [evalOp, hdmk]) (by simp [evalOp, ← hAgD.regs, hdmk])
              (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
              (fun i hi => by
                have hj : i_d * BD + i.1.val < D := by simpa [maskV, decide_eq_true_eq] using hi
                exact hAgD.mem (hPQ _ _ (Or.inr ⟨Or.inl ⟨hU, rfl⟩, i.1, hj, rfl⟩)))
            obtain ⟨voRaw, hLo1, hLo2⟩ := hLh0
            let vo : Tile .real [BD] := ⟨fun i => FloatDType.cast .real .real (voRaw.data i)⟩
            let e₁ := (d₁.setReg "__veritile_load_4" .real [BD] voRaw).setReg "b_o" .real [BD] vo
            let e₂ := (d₂.setReg "__veritile_load_4" .real [BD] voRaw).setReg "b_o" .real [BD] vo
            refine ⟨vo, e₁, e₂, ?_, ?_, rfl, rfl, (hAgD.setReg _ _ _ _).setReg _ _ _ _,
              ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · dsimp only [boStmt]
              rw [stepStmt_ifThenElse_false (hcond d₁ hdi)]
              rw [stepStmts_cons_some (by
                rw [stepStmt_ifThenElse_true (by simp [evalOp, hU])]
                rw [stepStmts_cons_some (stepStmt_assign_some hLo1),
                    stepStmts_cons_some (stepStmt_assign_some (v := vo) (evalOp_castFloat_of (evalOp_ref_of (by simp)))),
                    stepStmts_nil_some]),
                stepStmts_nil_some]
            · dsimp only [boStmt]
              rw [stepStmt_ifThenElse_false (hcond d₂ (by rw [← hAgD.regs]; exact hdi))]
              rw [stepStmts_cons_some (by
                rw [stepStmt_ifThenElse_true (by simp [evalOp, hU])]
                rw [stepStmts_cons_some (stepStmt_assign_some hLo2),
                    stepStmts_cons_some (stepStmt_assign_some (v := vo) (evalOp_castFloat_of (evalOp_ref_of (by simp)))),
                    stepStmts_nil_some]),
                stepStmts_nil_some]
            all_goals simp [e₁, d₁, c₁, b₁, a₁, hibh, hod, hmk, hbdh]
      obtain ⟨vo, e₁, e₂, hBo1, hBo2, hem1, hem2, hAgE, heibh, heod, hemk, hepdx, hepdg, hebdh, hebdo, hebg, hebo⟩ := hBoBranch
      let bdh1 : Tile .real [BD] := Tile.bop NumericDType.real.add Broadcast.nil.consSame bdh vdo
      let bdg : Tile .real [BD] := Tile.bop NumericDType.real.mul Broadcast.nil.consSame bdh1 vo
      let bdhNext : Tile .real [BD] := Tile.bop NumericDType.real.mul Broadcast.nil.consSame bdh1 vg
      let f₁ := (((e₁.setReg "b_dh" .real [BD] bdh1).setReg "b_dx" .real [BD] bdh1).setReg "b_dg" .real [BD] bdg).setReg "b_dh" .real [BD] bdhNext
      let f₂ := (((e₂.setReg "b_dh" .real [BD] bdh1).setReg "b_dx" .real [BD] bdh1).setReg "b_dg" .real [BD] bdg).setReg "b_dh" .real [BD] bdhNext
      have hAgF : f₁.AgreeOn Q f₂ := (((hAgE.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      have hStDx := stepStmt_store_ptr_mask_agree (dt := .real) (sh := [BD])
        (ptr := .ref .ptr [BD] "p_dx") (val := .castFloat .real .real (.ref .real [BD] "b_dx"))
        (m := .ref .bool [BD] "mask") (s₁ := f₁) (s₂ := f₂)
        (pv := ptrT "dx") (vv := ⟨fun i => FloatDType.cast .real .real (bdh1.data i)⟩) (mv := maskV)
        (own := own) hAgF
        (evalOp_castFloat_of (evalOp_ref_of (by simp [f₁])))
        (evalOp_castFloat_of (evalOp_ref_of (by simp [f₂])))
        (by simp [f₁, evalOp, hemk]) (by simp [f₂, evalOp, ← hAgE.regs, hemk])
        (by simp [f₁, evalOp, hepdx]) (by simp [f₂, evalOp, ← hAgE.regs, hepdx])
        (fun i hi => by
          have hj : i_d * BD + i.1.val < D := by simpa [maskV, decide_eq_true_eq] using hi
          exact ⟨Or.inl rfl, ⟨rem, by omega⟩, i.1, hj, rfl⟩)
      obtain ⟨g₁, g₂, hDx1, hDx2, hWDx1, hWDx2, hRegsG, hAgG⟩ := hStDx
      have hStDg := stepStmt_store_ptr_mask_agree (dt := .real) (sh := [BD])
        (ptr := .ref .ptr [BD] "p_dg") (val := .castFloat .real .real (.ref .real [BD] "b_dg"))
        (m := .ref .bool [BD] "mask") (s₁ := g₁) (s₂ := g₂)
        (pv := ptrT "dg") (vv := ⟨fun i => FloatDType.cast .real .real (bdg.data i)⟩) (mv := maskV)
        (own := own) hAgG
        (evalOp_castFloat_of (evalOp_ref_of (by simp [hRegsG, f₁])))
        (evalOp_castFloat_of (evalOp_ref_of (by simp [← hAgG.regs, hRegsG, f₁])))
        (by simp [evalOp, hRegsG, f₁, hemk])
        (by simp [evalOp, ← hAgG.regs, hRegsG, f₁, hemk])
        (by simp [evalOp, hRegsG, f₁, hepdg])
        (by simp [evalOp, ← hAgG.regs, hRegsG, f₁, hepdg])
        (fun i hi => by
          have hj : i_d * BD + i.1.val < D := by simpa [maskV, decide_eq_true_eq] using hi
          exact ⟨Or.inr rfl, ⟨rem, by omega⟩, i.1, hj, rfl⟩)
      obtain ⟨h₁, h₂, hDg1, hDg2, hWDg1, hWDg2, hRegsH, hAgH⟩ := hStDg
      have hPre5 : ∀ (st : BlockState),
          st.regs .nat [] "step" = some (Tile.scalar cur) →
          st.regs .nat [] "i_bh" = some (Tile.scalar i_bh) →
          st.regs .nat [BD] "o_d" = some odV →
          stepStmts (loopBody.take 5) st =
            some (st |>.setReg "i" .nat [] (Tile.scalar rem) |>.setReg "p_g" .ptr [BD] (ptrT "g")
              |>.setReg "p_dx" .ptr [BD] (ptrT "dx") |>.setReg "p_dg" .ptr [BD] (ptrT "dg")
              |>.setReg "p_do" .ptr [BD] (ptrT "do")) := by
        intro st hst hib hod'
        have hT1 : 1 ≤ T := by omega
        have hTm1 : cur ≤ T - 1 := by omega
        have hiEval : evalOp iOp st = some (Tile.scalar rem) := by
          simp only [iOp, tm1Op, evalOp, hst, Bind.bind, Option.bind, Tile.bop, Tile.cop,
            NumericDType.sub, ComparableDType.ge, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, TileShape.allIndices, List.all_cons, List.all_nil, Bool.and_true,
            decide_eq_true_eq, hT1, hTm1, ↓reduceIte, hiVal]
        dsimp only [loopBody, List.take]
        rw [stepStmts_cons_some (stepStmt_assign_some hiEval)]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := ptrT "g") (by simp [evalOp, hib, hod', Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [ptrT, odV]))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := ptrT "dx") (by simp [evalOp, hib, hod', Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [ptrT, odV]))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := ptrT "dg") (by simp [evalOp, hib, hod', Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [ptrT, odV]))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := ptrT "do") (by simp [evalOp, hib, hod', Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [ptrT, odV]))]
        exact stepStmts_nil_some _
      have hBody1 : stepStmts loopBody a₁ = some h₁ := by
        have htake := hPre5 a₁ (by simp [a₁])
          (by simp [a₁, hibh]) (by simp [a₁, hod])
        rw [(List.take_append_drop 5 loopBody).symm]
        refine stepStmts_append_some htake ?_
        dsimp only [loopBody, List.drop]
        rw [stepStmts_cons_some (stepStmt_assign_some hLg1)]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := vg) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
        rw [stepStmts_cons_some (stepStmt_assign_some hLdo1)]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := vdo) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
        rw [stepStmts_cons_some hBo1]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := bdh1) (by simp [evalOp, hebdh, hebdo]; rfl))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := bdh1) (by simp [evalOp]))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := bdg) (by simp [evalOp, hebo]; rfl))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := bdhNext) (by simp [evalOp, hebg]; rfl))]
        rw [stepStmts_cons_some hDx1, stepStmts_cons_some hDg1, stepStmts_nil_some]
      have hBody2 : stepStmts loopBody a₂ = some h₂ := by
        have htake := hPre5 a₂ (by simp [a₂])
          (by simp [a₂, ← hAgU.regs, hibh])
          (by simp [a₂, ← hAgU.regs, hod])
        rw [(List.take_append_drop 5 loopBody).symm]
        refine stepStmts_append_some htake ?_
        dsimp only [loopBody, List.drop]
        rw [stepStmts_cons_some (stepStmt_assign_some hLg2)]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := vg) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
        rw [stepStmts_cons_some (stepStmt_assign_some hLdo2)]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := vdo) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
        rw [stepStmts_cons_some hBo2]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := bdh1) (by simp [evalOp, ← hAgE.regs, hebdh, hebdo]; rfl))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := bdh1) (by simp [evalOp]))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := bdg) (by simp [evalOp, ← hAgE.regs, hebo]; rfl))]
        rw [stepStmts_cons_some (stepStmt_assign_some (v := bdhNext) (by simp [evalOp, ← hAgE.regs, hebg]; rfl))]
        rw [stepStmts_cons_some hDx2, stepStmts_cons_some hDg2, stepStmts_nil_some]
      let Q' : RegionName → Nat → Prop := fun r o =>
        (Q r o ∨ ∃ i : TileIndex [BD], maskV.data i = Bool.true ∧ (ptrT "dx").data i = (r, o)) ∨
        ∃ i : TileIndex [BD], maskV.data i = Bool.true ∧ (ptrT "dg").data i = (r, o)
      obtain ⟨v₁, v₂, hv1, hv2, hWv1, hWv2, hAgV⟩ :=
        ih (cur + 1) (by omega) h₁ h₂ bdhNext Q' (fun r o hr => Or.inl (Or.inl (hPQ r o hr))) hAgH
          (by rw [hRegsH, hRegsG]; simp [f₁, heibh])
          (by rw [hRegsH, hRegsG]; simp [f₁, heod])
          (by rw [hRegsH, hRegsG]; simp [f₁, hemk])
          (by rw [hRegsH, hRegsG]; simp [f₁])
      refine ⟨v₁, v₂, ?_, ?_, ?_, ?_, ?_⟩
      · rw [stepForRangeAux_lt (by omega) hlt, hBody1]; exact hv1
      · rw [stepForRangeAux_lt (by omega) hlt, hBody2]; exact hv2
      · intro r o hnot
        have h1 : u₁.mem r o = e₁.mem r o := congrFun (congrFun hem1.symm r) o
        have h2 : e₁.mem r o = g₁.mem r o := hWDx1 r o hnot
        have h3 : g₁.mem r o = h₁.mem r o := hWDg1 r o hnot
        have h4 : h₁.mem r o = v₁.mem r o := hWv1 r o hnot
        exact h1.trans (h2.trans (h3.trans h4))
      · intro r o hnot
        have h1 : u₂.mem r o = e₂.mem r o := congrFun (congrFun hem2.symm r) o
        have h2 : e₂.mem r o = g₂.mem r o := hWDx2 r o hnot
        have h3 : g₂.mem r o = h₂.mem r o := hWDg2 r o hnot
        have h4 : h₂.mem r o = v₂.mem r o := hWv2 r o hnot
        exact h1.trans (h2.trans (h3.trans h4))
      · refine agreeOn_mono hAgV fun r o h => ?_
        rcases h with hQ | ⟨hr, t, hlt', j, hj, ho⟩
        · exact Or.inl (Or.inl (Or.inl hQ))
        · by_cases heq : t.val = rem
          · subst heq
            rcases hr with rfl | rfl
            · exact Or.inl (Or.inl (Or.inr ⟨(j, PUnit.unit), by simpa [maskV, decide_eq_true_eq] using hj,
                Prod.ext rfl ho.symm⟩))
            · exact Or.inl (Or.inr ⟨(j, PUnit.unit), by simpa [maskV, decide_eq_true_eq] using hj,
                Prod.ext rfl ho.symm⟩)
          · exact Or.inr ⟨hr, t, by omega, j, hj, ho⟩
  obtain ⟨F₁, F₂, hF1, hF2, hWF1, hWF2, hAgF⟩ :=
    hLoop T 0 (Nat.zero_add T) t₁ t₂ bdh0 P (fun _ _ h => h) hAgT hTibh hTod hTmask hTbdh
  have hPrepExec : ∀ (s : BlockState), s.pids 0 = i_d → s.pids 1 = i_bh →
      stepStmts
        [.ifThen (.constBool Bool.true)
          [.assign .nat [] "i_d" (.programId 0),
           .assign .nat [] "i_bh" (.programId 1)],
         .assign .nat [BD] "o_d" (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_d") (.constNat BD)) (.arange BD)),
         .assign .bool [BD] "mask" (.lt .nat .scalarR (.ref .nat [BD] "o_d") (.constNat D)),
         .assign .real [BD] "b_dh" (.full [BD] (.const 0))] s = some (prep s) := by
    intro s h0 h1
    rw [stepStmts_cons_some (by
      rw [stepStmt_ifThen_true (by simp [evalOp])]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar i_d) (by simp [evalOp, h0]))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar i_bh) (by simp [evalOp, h1]))]
      exact stepStmts_nil_some _)]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := odV) (by simp [evalOp, Tile.bop, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := maskV) (by simp [evalOp, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := zV) (by simp [evalOp]; rfl))]
    exact stepStmts_nil_some (prep s)
  have hTail1 : stepStmts
      [.ifThen (.constBool USE_FINAL_GRAD)
        [.assign .real [BD] "__veritile_load_0" (.load .real (.region "dht" (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))) (.maskOther (.ref .bool [BD] "mask") (.broadcast (.const 0) [BD]))),
         .assign .real [BD] "b_dh" (.castFloat .real .real (.ref .real [BD] "__veritile_load_0"))],
       .forRange "step" 0 T 1 loopBody]
      (prep s₁) = some F₁ := by
    rw [stepStmts_cons_some hI1, stepStmts_cons_some (by simp only [stepStmt]; exact hF1), stepStmts_nil_some]
  have hTail2 : stepStmts
      [.ifThen (.constBool USE_FINAL_GRAD)
        [.assign .real [BD] "__veritile_load_0" (.load .real (.region "dht" (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat D)) (.ref .nat [BD] "o_d"))) (.maskOther (.ref .bool [BD] "mask") (.broadcast (.const 0) [BD]))),
         .assign .real [BD] "b_dh" (.castFloat .real .real (.ref .real [BD] "__veritile_load_0"))],
       .forRange "step" 0 T 1 loopBody]
      (prep s₂) = some F₂ := by
    rw [stepStmts_cons_some hI2, stepStmts_cons_some (by simp only [stepStmt]; exact hF2), stepStmts_nil_some]
  refine ⟨F₁, F₂,
    stepStmts_append_some (hPrepExec s₁ hp0 hp1) hTail1,
    stepStmts_append_some (hPrepExec s₂ hp0₂ hp1₂) hTail2,
    fun r o hnot => by rw [← htm1, hWF1 r o hnot],
    fun r o hnot => by rw [← htm2, hWF2 r o hnot],
    fun r o ⟨hr, t, j, hj, ho⟩ => hAgF.mem (Or.inr ⟨hr, t, t.isLt, j, hj, ho⟩)⟩

/-- Row 2 (`fused_recurrent_hgrn` backward): whole-grid structural contract on `backwardKernel`. -/
theorem fused_recurrent_hgrn_bwd_structural (T D BD GD GBH BH : Nat)
    (USE_INITIAL_STATE USE_FINAL_GRAD : Bool) (hBH : GBH ≤ BH) (s : BlockState) :
    GridStructural (backwardKernel T D BD USE_INITIAL_STATE USE_FINAL_GRAD).toAlgKernel
      ⟨[GD, GBH]⟩
      (fun idx => hgrnBwdFoot T D BD (idx.toPids 0) (idx.toPids 1))
      (fun idx => hgrnBwdReadDom T D BD USE_INITIAL_STATE USE_FINAL_GRAD (idx.toPids 0) (idx.toPids 1))
      (hgrnBwdAlloc BH T D) s := by
  refine GridStructural.ofProgram
    (fun idx => ProgramStructural.ofLockstep fun s₁ s₂ hAg hp _ _ _ =>
      hgrnBwd_lockstep T D BD USE_INITIAL_STATE USE_FINAL_GRAD (idx.toPids 0) (idx.toPids 1)
        s₁ s₂ hAg (by simpa [BlockState.withGridIndex] using congrFun hp 0)
        (by simpa [BlockState.withGridIndex] using congrFun hp 1))
    (fun st idx F _ _ hE => writeWithin_ofLockstep
      (fun s₁ s₂ hAg hp _ _ _ =>
        hgrnBwd_lockstep T D BD USE_INITIAL_STATE USE_FINAL_GRAD (idx.toPids 0) (idx.toPids 1)
          s₁ s₂ hAg (by simpa [BlockState.withGridIndex] using congrFun hp 0)
          (by simpa [BlockState.withGridIndex] using congrFun hp 1)) hE)
    (fun i₁ i₂ hne ⟨r, o⟩ ⟨_, t₁, j₁, hlt₁, ho₁⟩ ⟨_, t₂, j₂, hlt₂, ho₂⟩ => by
      have ⟨hbt, hd⟩ := stride2_inj hlt₁ hlt₂ (ho₁.symm.trans ho₂)
      have ⟨hbh, _⟩ := stride2_inj t₁.isLt t₂.isLt hbt
      have ⟨hid, _⟩ := stride2_inj j₁.isLt j₂.isLt hd
      exact hne (grid2_ext hid hbh))
    (fun idx a ha => fused_recurrent_hgrn_bwd_foot_inBounds T D BD GD GBH BH hBH idx a ha)

end FusedRecurrentHgrnRow

/-! ## Section 4 (Row 8): `pow_scalar_tensor`

Covers `PowScalarTensor.Checked.originalKernel` across both `one_tile_per_cta = Bool.true`
(`oneTileKernel`) and `one_tile_per_cta = Bool.false` (`gridStrideKernel`), supporting both
positive and negative non-zero output strides. -/

section PowScalarTensorRow

open VeriTile.Bench.Repairs.PowScalarTensor.Checked

/-- Exact `toAlgorithm?` projection for `pow_scalar_tensor` (`originalKernel`, both
monolithic and grid-stride regimes). -/
theorem pow_scalar_tensor_toAlgorithm_ok (val0 : ℝ) (in0_ptr out0_ptr : RegionName)
    (input_base output_base in0_stride0 out0_stride0 : Int)
    (s0 num_tasks tiles_per_cta tile_size0 : Nat) (one_tile_per_cta : Bool) :
    (originalKernel val0 in0_ptr out0_ptr input_base output_base in0_stride0 out0_stride0
      s0 num_tasks tiles_per_cta tile_size0 one_tile_per_cta).toAlgorithm? =
    Except.ok (originalKernel val0 in0_ptr out0_ptr input_base output_base in0_stride0 out0_stride0
      s0 num_tasks tiles_per_cta tile_size0 one_tile_per_cta).toAlgKernel := by
  cases one_tile_per_cta <;> dsimp [originalKernel]

/-- Signed strided cell offset `(base + idx * stride).toNat`. -/
def powStridedAddr (base stride : Int) (idx : Nat) : Nat :=
  (base + (idx : Int) * stride).toNat

/-- Index predicate for logical elements owned by program `pid` in `pow_scalar_tensor`. -/
def powOwnsIdx (s0 tiles_per_cta tile_size0 G : Nat) (one_tile_per_cta : Bool)
    (pid idx : Nat) : Prop :=
  idx < s0 ∧
    if one_tile_per_cta = Bool.true then
      ∃ lane : Fin tile_size0, idx = pid * tile_size0 + lane.val
    else
      ∃ j : Fin tiles_per_cta, ∃ lane : Fin tile_size0,
        idx = (pid + j.val * G) * tile_size0 + lane.val

/-- Active write footprint of program `pid` in `pow_scalar_tensor`. -/
def powScalarFoot (out0_ptr : RegionName) (output_base out0_stride0 : Int)
    (s0 tiles_per_cta tile_size0 G : Nat) (one_tile_per_cta : Bool) (pid : Nat) : WriteFootprint :=
  fun a => a.1 = out0_ptr ∧ ∃ idx, powOwnsIdx s0 tiles_per_cta tile_size0 G one_tile_per_cta pid idx ∧
    a.2 = powStridedAddr output_base out0_stride0 idx

/-- Tight read domain of program `pid` in `pow_scalar_tensor`. -/
def powScalarReadDom (in0_ptr : RegionName) (input_base in0_stride0 : Int)
    (s0 tiles_per_cta tile_size0 G : Nat) (one_tile_per_cta : Bool) (pid : Nat) : WriteFootprint :=
  fun a => a.1 = in0_ptr ∧ ∃ idx, powOwnsIdx s0 tiles_per_cta tile_size0 G one_tile_per_cta pid idx ∧
    a.2 = powStridedAddr input_base in0_stride0 idx

/-- Wrapper allocation bound for `pow_scalar_tensor`: `out0_ptr` has extent `outExtent`. -/
def powScalarAlloc (out0_ptr : RegionName) (outExtent : Nat) : RegionName → Nat :=
  fun r => if r = out0_ptr then outExtent else 0

/-- Row 8 (`pow_scalar_tensor`): every written cell lies in `out0_ptr` strictly below `outExtent`. -/
theorem pow_scalar_tensor_foot_inBounds (out0_ptr : RegionName) (output_base out0_stride0 : Int)
    (s0 tiles_per_cta tile_size0 G outExtent : Nat) (one_tile_per_cta : Bool)
    (hBound : ∀ idx < s0, powStridedAddr output_base out0_stride0 idx < outExtent)
    (idx : GridIndex ⟨[G]⟩) (a : MemCellAddr)
    (ha : powScalarFoot out0_ptr output_base out0_stride0 s0 tiles_per_cta tile_size0 G one_tile_per_cta (idx.toPids 0) a) :
    a.2 < powScalarAlloc out0_ptr outExtent a.1 := by
  rcases ha with ⟨hr, k, ⟨hk, _⟩, ho⟩
  simp only [powScalarAlloc, hr, ↓reduceIte, ho]
  exact hBound k hk

private theorem powScalar_tile_step (val0 : ℝ) (in0_ptr out0_ptr : RegionName)
    (input_base output_base in0_stride0 out0_stride0 : Int) (s0 ts0 : Nat)
    (b0 b1 b2 b3 l0 p0 p1 p2 : RegName)
    (hB0NeOff : b0 ≠ "offset0") (hB1NeB0 : b1 ≠ b0) (hInNeB1 : "in0_bptr" ≠ b1)
    (hB2NeOut : b2 ≠ "out0") (hB3NeB2 : b3 ≠ b2) (hB3NeOut : b3 ≠ "out0")
    (hOutNeOut : "out0_bptr" ≠ "out0") (hOutNeB3 : "out0_bptr" ≠ b3)
    (hPureChk : checkPureBlock ["offset0", "pid", "num_ctas"] [(.fp32, [ts0], l0)]
      [.assign .fp32 [ts0] "in0" (.castFloat .fp32 .fp32 (.withPrecision .fp32 .fp32 (.ref .fp32 [ts0] l0))),
       .assign .real [] p0 (.castFloat .real .real (.const val0)),
       .assign .fp32 [ts0] p1 (.ref .fp32 [ts0] "in0"),
       .assign .real [ts0] p2 (.pow .scalarL (.ref .real [] p0) (.castFloat .fp32 .real (.ref .fp32 [ts0] p1))),
       .assign .real [ts0] "out0" (.ref .real [ts0] p2)] =
      some [(.real, [ts0], "out0"), (.real, [ts0], p2), (.fp32, [ts0], p1), (.real, [], p0), (.fp32, [ts0], "in0"), (.fp32, [ts0], l0)])
    (hL0NeOff : l0 ≠ "offset0")
    (hPreKeep : ∀ n ∈ (["pid", "num_ctas"] : List RegName),
      ∀ m ∈ (["tile_id0", "offset0", b0, b1, "in0_bptr", l0, b2, b3, "out0_bptr"] : List RegName), n ≠ m)
    (hB1NeOff : b1 ≠ "offset0")
    (P : RegionName → Nat → Prop) (own : WriteFootprint)
    (tile_id : Nat) (s₁ s₂ : BlockState)
    (hAg : s₁.AgreeOn P s₂)
    (htid : s₁.regs .nat [] "tile_id" = some (Tile.scalar tile_id))
    (hRead : ∀ lane : Fin ts0, tile_id * ts0 + lane.val < s0 →
      P in0_ptr (powStridedAddr input_base in0_stride0 (tile_id * ts0 + lane.val)))
    (hOwn : ∀ lane : Fin ts0, tile_id * ts0 + lane.val < s0 →
      own (out0_ptr, powStridedAddr output_base out0_stride0 (tile_id * ts0 + lane.val))) :
    ∃ F₁ F₂,
      stepStmts
        [.assign .nat [] "tile_id0" (.ref .nat [] "tile_id"),
         .assign .nat [] "offset0" (.mul .nat .nil (.ref .nat [] "tile_id0") (.constNat ts0)),
         .assign .int [ts0] b0 (.add .int .scalarL (.castNatToInt (.ref .nat [] "offset0")) (.castNatToInt (.arange ts0))),
         .assign .bool [ts0] b1 (.boolAnd Broadcast.nil.consSame
           (.ge .int .scalarR (.ref .int [ts0] b0) (.constInt 0))
           (.lt .int .scalarR (.ref .int [ts0] b0) (.castNatToInt (.constNat s0)))),
         .assign .ptr [ts0] "in0_bptr" (.ptrAdd .scalarL (.ptrBase in0_ptr)
           (.castIntToNat (.add .int .scalarL (.constInt input_base)
             (.mul .int .scalarR (.ref .int [ts0] b0) (.constInt in0_stride0))))),
         .assign .fp32 [ts0] l0 (.load .fp32 (.ptr (.ref .ptr [ts0] "in0_bptr")) (.mask (.ref .bool [ts0] b1))),
         .assign .fp32 [ts0] "in0" (.castFloat .fp32 .fp32 (.withPrecision .fp32 .fp32 (.ref .fp32 [ts0] l0))),
         .assign .real [] p0 (.castFloat .real .real (.const val0)),
         .assign .fp32 [ts0] p1 (.ref .fp32 [ts0] "in0"),
         .assign .real [ts0] p2 (.pow .scalarL (.ref .real [] p0) (.castFloat .fp32 .real (.ref .fp32 [ts0] p1))),
         .assign .real [ts0] "out0" (.ref .real [ts0] p2),
         .assign .int [ts0] b2 (.add .int .scalarL (.castNatToInt (.ref .nat [] "offset0")) (.castNatToInt (.arange ts0))),
         .assign .bool [ts0] b3 (.boolAnd Broadcast.nil.consSame
           (.ge .int .scalarR (.ref .int [ts0] b2) (.constInt 0))
           (.lt .int .scalarR (.ref .int [ts0] b2) (.castNatToInt (.constNat s0)))),
         .assign .ptr [ts0] "out0_bptr" (.ptrAdd .scalarL (.ptrBase out0_ptr)
           (.castIntToNat (.add .int .scalarL (.constInt output_base)
             (.mul .int .scalarR (.ref .int [ts0] b2) (.constInt out0_stride0))))),
         .store .fp32 [ts0] (.ptr (.ref .ptr [ts0] "out0_bptr"))
           (.castFloat .real .fp32 (.withPrecision .real .fp32 (.ref .real [ts0] "out0")))
           (.mask (.ref .bool [ts0] b3))] s₁ = some F₁ ∧
      stepStmts
        [.assign .nat [] "tile_id0" (.ref .nat [] "tile_id"),
         .assign .nat [] "offset0" (.mul .nat .nil (.ref .nat [] "tile_id0") (.constNat ts0)),
         .assign .int [ts0] b0 (.add .int .scalarL (.castNatToInt (.ref .nat [] "offset0")) (.castNatToInt (.arange ts0))),
         .assign .bool [ts0] b1 (.boolAnd Broadcast.nil.consSame
           (.ge .int .scalarR (.ref .int [ts0] b0) (.constInt 0))
           (.lt .int .scalarR (.ref .int [ts0] b0) (.castNatToInt (.constNat s0)))),
         .assign .ptr [ts0] "in0_bptr" (.ptrAdd .scalarL (.ptrBase in0_ptr)
           (.castIntToNat (.add .int .scalarL (.constInt input_base)
             (.mul .int .scalarR (.ref .int [ts0] b0) (.constInt in0_stride0))))),
         .assign .fp32 [ts0] l0 (.load .fp32 (.ptr (.ref .ptr [ts0] "in0_bptr")) (.mask (.ref .bool [ts0] b1))),
         .assign .fp32 [ts0] "in0" (.castFloat .fp32 .fp32 (.withPrecision .fp32 .fp32 (.ref .fp32 [ts0] l0))),
         .assign .real [] p0 (.castFloat .real .real (.const val0)),
         .assign .fp32 [ts0] p1 (.ref .fp32 [ts0] "in0"),
         .assign .real [ts0] p2 (.pow .scalarL (.ref .real [] p0) (.castFloat .fp32 .real (.ref .fp32 [ts0] p1))),
         .assign .real [ts0] "out0" (.ref .real [ts0] p2),
         .assign .int [ts0] b2 (.add .int .scalarL (.castNatToInt (.ref .nat [] "offset0")) (.castNatToInt (.arange ts0))),
         .assign .bool [ts0] b3 (.boolAnd Broadcast.nil.consSame
           (.ge .int .scalarR (.ref .int [ts0] b2) (.constInt 0))
           (.lt .int .scalarR (.ref .int [ts0] b2) (.castNatToInt (.constNat s0)))),
         .assign .ptr [ts0] "out0_bptr" (.ptrAdd .scalarL (.ptrBase out0_ptr)
           (.castIntToNat (.add .int .scalarL (.constInt output_base)
             (.mul .int .scalarR (.ref .int [ts0] b2) (.constInt out0_stride0))))),
         .store .fp32 [ts0] (.ptr (.ref .ptr [ts0] "out0_bptr"))
           (.castFloat .real .fp32 (.withPrecision .real .fp32 (.ref .real [ts0] "out0")))
           (.mask (.ref .bool [ts0] b3))] s₂ = some F₂ ∧
      BlockState.WriteWithin own s₁ F₁ ∧
      BlockState.WriteWithin own s₂ F₂ ∧
      F₁.AgreeOn (fun r o => P r o ∨
        (r = out0_ptr ∧ ∃ lane : Fin ts0, tile_id * ts0 + lane.val < s0 ∧
          o = powStridedAddr output_base out0_stride0 (tile_id * ts0 + lane.val))) F₂ ∧
      F₁.regs .nat [] "pid" = s₁.regs .nat [] "pid" ∧
      F₁.regs .nat [] "num_ctas" = s₁.regs .nat [] "num_ctas" := by
  let off : Nat := tile_id * ts0
  let idxV : Tile .int [ts0] := ⟨fun i => Int.ofNat off + Int.ofNat i.1.val⟩
  let maskV : Tile .bool [ts0] := ⟨fun i => decide ((0 : Int) ≤ idxV.data i) && decide (idxV.data i < Int.ofNat s0)⟩
  let inPtrV : Tile .ptr [ts0] := ⟨fun i => (in0_ptr, (input_base + idxV.data i * in0_stride0).toNat)⟩
  let outPtrV : Tile .ptr [ts0] := ⟨fun i => (out0_ptr, (output_base + idxV.data i * out0_stride0).toNat)⟩
  have hIdxEq : ∀ i : TileIndex [ts0], idxV.data i = ((off + i.1.val : Nat) : Int) := fun i => by
    simp only [idxV, Int.ofNat_eq_natCast, Nat.cast_add]
  have hMaskIff : ∀ i : TileIndex [ts0], maskV.data i = Bool.true ↔ off + i.1.val < s0 := fun i => by
    simp only [maskV, hIdxEq i, Bool.and_eq_true, decide_eq_true_eq, Int.ofNat_eq_natCast,
      Int.natCast_nonneg, true_and, Nat.cast_lt]
  let preStmts : List Stmt :=
    [.assign .nat [] "tile_id0" (.ref .nat [] "tile_id"),
     .assign .nat [] "offset0" (.mul .nat .nil (.ref .nat [] "tile_id0") (.constNat ts0)),
     .assign .int [ts0] b0 (.add .int .scalarL (.castNatToInt (.ref .nat [] "offset0")) (.castNatToInt (.arange ts0))),
     .assign .bool [ts0] b1 (.boolAnd Broadcast.nil.consSame
       (.ge .int .scalarR (.ref .int [ts0] b0) (.constInt 0))
       (.lt .int .scalarR (.ref .int [ts0] b0) (.castNatToInt (.constNat s0)))),
     .assign .ptr [ts0] "in0_bptr" (.ptrAdd .scalarL (.ptrBase in0_ptr)
       (.castIntToNat (.add .int .scalarL (.constInt input_base)
         (.mul .int .scalarR (.ref .int [ts0] b0) (.constInt in0_stride0)))))]
  let mkPre (s : BlockState) : BlockState :=
    s |>.setReg "tile_id0" .nat [] (Tile.scalar tile_id)
      |>.setReg "offset0" .nat [] (Tile.scalar off)
      |>.setReg b0 .int [ts0] idxV
      |>.setReg b1 .bool [ts0] maskV
      |>.setReg "in0_bptr" .ptr [ts0] inPtrV
  have hPre : ∀ s : BlockState, s.regs .nat [] "tile_id" = some (Tile.scalar tile_id) →
      stepStmts preStmts s = some (mkPre s) := by
    intro s ht
    dsimp only [preStmts]
    rw [stepStmts_cons_some (stepStmt_assign_some (evalOp_ref_of ht))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar off) (by simp [evalOp, Tile.bop, NumericDType.mul, off]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := idxV) (by simp [evalOp, Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := maskV) (by simp [evalOp, Tile.bop, Tile.cop, ComparableDType.ge, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, maskV]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := inPtrV) (by
      simp [evalOp, hB1NeB0.symm, Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [inPtrV, Region.cast]))]
    exact stepStmts_nil_some (mkPre s)
  have hAgA : (mkPre s₁).AgreeOn P (mkPre s₂) :=
    hAg |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
  have hLoad := evalOp_load_ptr_mask_agree (dt := .fp32) (sh := [ts0])
    (ptr := .ref .ptr [ts0] "in0_bptr") (m := .ref .bool [ts0] b1) (pad := .zero)
    (s₁ := mkPre s₁) (s₂ := mkPre s₂) (pv := inPtrV) (mv := maskV)
    (by simp [mkPre, evalOp]) (by simp [mkPre, evalOp])
    (by simp [mkPre, evalOp, hInNeB1.symm]) (by simp [mkPre, evalOp, hInNeB1.symm])
    hAgA.undef
    (fun i hi => by
      have hlt : off + i.1.val < s0 := (hMaskIff i).mp hi
      have heq : (inPtrV.data i).2 = powStridedAddr input_base in0_stride0 (off + i.1.val) := by
        simp only [inPtrV, powStridedAddr, hIdxEq i]
      rw [heq]; exact hAgA.mem (hRead i.1 hlt))
  obtain ⟨vLoad, hL1, hL2⟩ := hLoad
  let b₁ := (mkPre s₁).setReg l0 .fp32 [ts0] vLoad
  let b₂ := (mkPre s₂).setReg l0 .fp32 [ts0] vLoad
  have hPresB : RegsPresent [(.fp32, [ts0], l0)] b₁ :=
    regsPresent_cons (by simp [b₁]) (regsPresent_nil b₁)
  let pureStmts : List Stmt :=
    [.assign .fp32 [ts0] "in0" (.castFloat .fp32 .fp32 (.withPrecision .fp32 .fp32 (.ref .fp32 [ts0] l0))),
     .assign .real [] p0 (.castFloat .real .real (.const val0)),
     .assign .fp32 [ts0] p1 (.ref .fp32 [ts0] "in0"),
     .assign .real [ts0] p2 (.pow .scalarL (.ref .real [] p0) (.castFloat .fp32 .real (.ref .fp32 [ts0] p1))),
     .assign .real [ts0] "out0" (.ref .real [ts0] p2)]
  obtain ⟨c₁, c₂, hPure1, hPure2, hcm1, hcm2, hAgC, hPresC, hKeepC⟩ :=
    stepStmts_checkPureBlock pureStmts [(.fp32, [ts0], l0)] _ b₁ b₂ hPureChk hPresB (hAgA.setReg _ _ _ _)
  have hOutSome : (c₁.regs .real [ts0] "out0").isSome = Bool.true :=
    hPresC .real [ts0] "out0" (by simp [envLookup])
  cases hout : c₁.regs .real [ts0] "out0" with
  | none => simp [hout] at hOutSome
  | some outV =>
    have hCoff : c₁.regs .nat [] "offset0" = some (Tile.scalar off) := by
      rw [hKeepC "offset0" (by simp) .nat []]
      simp [b₁, mkPre, hL0NeOff.symm, hB1NeOff.symm, hB0NeOff.symm]
    let d₁ := c₁ |>.setReg b2 .int [ts0] idxV |>.setReg b3 .bool [ts0] maskV |>.setReg "out0_bptr" .ptr [ts0] outPtrV
    let d₂ := c₂ |>.setReg b2 .int [ts0] idxV |>.setReg b3 .bool [ts0] maskV |>.setReg "out0_bptr" .ptr [ts0] outPtrV
    have hAgD : d₁.AgreeOn P d₂ := hAgC |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
    have hPost3 : ∀ s : BlockState, s.regs .nat [] "offset0" = some (Tile.scalar off) →
        stepStmts
          [.assign .int [ts0] b2 (.add .int .scalarL (.castNatToInt (.ref .nat [] "offset0")) (.castNatToInt (.arange ts0))),
           .assign .bool [ts0] b3 (.boolAnd Broadcast.nil.consSame
             (.ge .int .scalarR (.ref .int [ts0] b2) (.constInt 0))
             (.lt .int .scalarR (.ref .int [ts0] b2) (.castNatToInt (.constNat s0)))),
           .assign .ptr [ts0] "out0_bptr" (.ptrAdd .scalarL (.ptrBase out0_ptr)
             (.castIntToNat (.add .int .scalarL (.constInt output_base)
               (.mul .int .scalarR (.ref .int [ts0] b2) (.constInt out0_stride0)))))] s =
        some (s |>.setReg b2 .int [ts0] idxV |>.setReg b3 .bool [ts0] maskV |>.setReg "out0_bptr" .ptr [ts0] outPtrV) := by
      intro s ho
      rw [stepStmts_cons_some (stepStmt_assign_some (v := idxV) (by simp [evalOp, ho, Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := maskV) (by simp [evalOp, Tile.bop, Tile.cop, ComparableDType.ge, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, maskV]))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := outPtrV) (by
        simp [evalOp, hB3NeB2.symm, Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add,
          Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [outPtrV, Region.cast]))]
      exact stepStmts_nil_some _
    have hDout1 : d₁.regs .real [ts0] "out0" = some outV := by
      simp [d₁, hOutNeOut.symm, hB3NeOut.symm, hB2NeOut.symm, hout]
    have hStore := stepStmt_store_ptr_mask_agree (dt := .fp32) (sh := [ts0])
      (ptr := .ref .ptr [ts0] "out0_bptr")
      (val := .castFloat .real .fp32 (.withPrecision .real .fp32 (.ref .real [ts0] "out0")))
      (m := .ref .bool [ts0] b3)
      (s₁ := d₁) (s₂ := d₂)
      (pv := outPtrV) (vv := ⟨fun i => FloatDType.cast .real .fp32 (outV.data i)⟩) (mv := maskV)
      (own := own) hAgD
      (evalOp_castFloat_of (by simp only [evalOp]; exact evalOp_ref_of hDout1))
      (evalOp_castFloat_of (by simp only [evalOp]; exact evalOp_ref_of (by rw [← hAgD.regs]; exact hDout1)))
      (by simp [d₁, evalOp, hOutNeB3.symm]) (by simp [d₂, evalOp, hOutNeB3.symm])
      (by simp [d₁, evalOp]) (by simp [d₂, evalOp])
      (fun i hi => by
        have hlt : off + i.1.val < s0 := (hMaskIff i).mp hi
        have heq : outPtrV.data i = (out0_ptr, powStridedAddr output_base out0_stride0 (off + i.1.val)) := by
          simp only [outPtrV, powStridedAddr, hIdxEq i]
        rw [heq]; exact hOwn i.1 hlt)
    obtain ⟨F₁, F₂, hSt1, hSt2, hW1, hW2, hRegsF, hAgF⟩ := hStore
    have hStep1 := stepStmts_append_some (hPre s₁ htid)
      (by rw [stepStmts_cons_some (stepStmt_assign_some hL1)]
          exact stepStmts_append_some hPure1 (stepStmts_append_some (hPost3 c₁ hCoff)
            (by rw [stepStmts_cons_some hSt1, stepStmts_nil_some])))
    have hStep2 := stepStmts_append_some (hPre s₂ (by rw [← hAg.regs]; exact htid))
      (by rw [stepStmts_cons_some (stepStmt_assign_some hL2)]
          exact stepStmts_append_some hPure2 (stepStmts_append_some (hPost3 c₂ (by rw [← hAgC.regs]; exact hCoff))
            (by rw [stepStmts_cons_some hSt2, stepStmts_nil_some])))
    have hKeepReg : ∀ n, n ∈ (["pid", "num_ctas"] : List RegName) →
        F₁.regs .nat [] n = s₁.regs .nat [] n := by
      intro n hn
      have hne := fun m (hm : m ∈ (["tile_id0", "offset0", b0, b1, "in0_bptr", l0, b2, b3, "out0_bptr"] : List RegName)) =>
        hPreKeep n hn m hm
      rw [hRegsF]
      have h1 : d₁.regs .nat [] n = c₁.regs .nat [] n := by
        simp [d₁, hne "out0_bptr" (by simp), hne b3 (by simp), hne b2 (by simp)]
      rw [h1, hKeepC n (by simp [hn]) .nat []]
      simp [b₁, mkPre, hne l0 (by simp), hne "in0_bptr" (by simp), hne b1 (by simp),
        hne b0 (by simp), hne "offset0" (by simp), hne "tile_id0" (by simp)]
    refine ⟨F₁, F₂, hStep1, hStep2,
      fun r o hnot => (congrFun (congrFun hcm1 r) o).symm.trans (hW1 r o hnot),
      fun r o hnot => (congrFun (congrFun hcm2 r) o).symm.trans (hW2 r o hnot),
      agreeOn_mono hAgF (fun r o h => ?_),
      hKeepReg "pid" (by simp), hKeepReg "num_ctas" (by simp)⟩
    rcases h with hP | ⟨hr, lane, hlt, ho⟩
    · exact Or.inl hP
    · refine Or.inr ⟨(lane, PUnit.unit), (hMaskIff (lane, PUnit.unit)).mpr hlt, ?_⟩
      exact Prod.ext hr.symm (by simp only [outPtrV, powStridedAddr, hIdxEq]; exact ho.symm)

private theorem powScalar_lockstep (val0 : ℝ) (in0_ptr out0_ptr : RegionName)
    (input_base output_base in0_stride0 out0_stride0 : Int)
    (s0 num_tasks tiles_per_cta tile_size0 G : Nat) (one_tile_per_cta : Bool) (pid : Nat)
    (s₁ s₂ : BlockState)
    (hAg : s₁.AgreeOn (fun r o => powScalarReadDom in0_ptr input_base in0_stride0 s0 tiles_per_cta tile_size0 G one_tile_per_cta pid (r, o)) s₂)
    (hp1 : s₁.pids 0 = pid) (hn1 : s₁.numPids 0 = G) :
    ∃ F₁ F₂,
      exec (originalKernel val0 in0_ptr out0_ptr input_base output_base in0_stride0 out0_stride0
        s0 num_tasks tiles_per_cta tile_size0 one_tile_per_cta).toAlgKernel s₁ = some F₁ ∧
      exec (originalKernel val0 in0_ptr out0_ptr input_base output_base in0_stride0 out0_stride0
        s0 num_tasks tiles_per_cta tile_size0 one_tile_per_cta).toAlgKernel s₂ = some F₂ ∧
      BlockState.WriteWithin (powScalarFoot out0_ptr output_base out0_stride0 s0 tiles_per_cta tile_size0 G one_tile_per_cta pid) s₁ F₁ ∧
      BlockState.WriteWithin (powScalarFoot out0_ptr output_base out0_stride0 s0 tiles_per_cta tile_size0 G one_tile_per_cta pid) s₂ F₂ ∧
      ∀ r o, powScalarFoot out0_ptr output_base out0_stride0 s0 tiles_per_cta tile_size0 G one_tile_per_cta pid (r, o) →
        F₁.mem r o = F₂.mem r o := by
  have hp2 : s₂.pids 0 = pid := by rw [← hAg.pids, hp1]
  have hn2 : s₂.numPids 0 = G := by rw [← hAg.numPids, hn1]
  let P : RegionName → Nat → Prop :=
    fun r o => powScalarReadDom in0_ptr input_base in0_stride0 s0 tiles_per_cta tile_size0 G one_tile_per_cta pid (r, o)
  let own : WriteFootprint :=
    powScalarFoot out0_ptr output_base out0_stride0 s0 tiles_per_cta tile_size0 G one_tile_per_cta pid
  let ntV : Tile .nat [] := Tile.scalar ((s0 + tile_size0 - 1) / tile_size0)
  let prep (s : BlockState) : BlockState :=
    (s.setReg "pid" .nat [] (Tile.scalar pid)).setReg "num_tiles0" .nat [] ntV
  have hPrep : ∀ s : BlockState, s.pids 0 = pid →
      stepStmts
        [.assign .nat [] "pid" (.programId 0),
         .assign .nat [] "num_tiles0" (.div .nat .nil (.sub .nat .nil (.add .nat .nil (.constNat s0) (.constNat tile_size0)) (.constNat 1)) (.constNat tile_size0))]
        s = some (prep s) := by
    intro s hp
    rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar pid) (by simp [evalOp, hp]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := ntV) (by simp [evalOp, Tile.bop, NumericDType.div, NumericDType.sub, NumericDType.add, ntV]))]
    exact stepStmts_nil_some (prep s)
  have hAgP : (prep s₁).AgreeOn P (prep s₂) := (hAg.setReg _ _ _ _).setReg _ _ _ _
  cases hOne : one_tile_per_cta
  · dsimp only [exec, originalKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]
    let u10 := (prep s₁).setReg "num_ctas" .nat [] (Tile.scalar G)
    let u20 := (prep s₂).setReg "num_ctas" .nat [] (Tile.scalar G)
    have hAgU0 : u10.AgreeOn P u20 := hAgP.setReg _ _ _ _
    let loopBody : List Stmt :=
      [.assign .nat [] "tile_id" (.add .nat .nil (.ref .nat [] "pid") (.mul .nat .nil (.ref .nat [] "j") (.ref .nat [] "num_ctas"))),
       .assign .nat [] "tile_id0" (.ref .nat [] "tile_id"),
       .assign .nat [] "offset0" (.mul .nat .nil (.ref .nat [] "tile_id0") (.constNat tile_size0)),
       .assign .int [tile_size0] "__veritile_block_4" (.add .int .scalarL (.castNatToInt (.ref .nat [] "offset0")) (.castNatToInt (.arange tile_size0))),
       .assign .bool [tile_size0] "__veritile_block_5" (.boolAnd Broadcast.nil.consSame
         (.ge .int .scalarR (.ref .int [tile_size0] "__veritile_block_4") (.constInt 0))
         (.lt .int .scalarR (.ref .int [tile_size0] "__veritile_block_4") (.castNatToInt (.constNat s0)))),
       .assign .ptr [tile_size0] "in0_bptr" (.ptrAdd .scalarL (.ptrBase in0_ptr)
         (.castIntToNat (.add .int .scalarL (.constInt input_base)
           (.mul .int .scalarR (.ref .int [tile_size0] "__veritile_block_4") (.constInt in0_stride0))))),
       .assign .fp32 [tile_size0] "__veritile_load_1" (.load .fp32 (.ptr (.ref .ptr [tile_size0] "in0_bptr")) (.mask (.ref .bool [tile_size0] "__veritile_block_5"))),
       .assign .fp32 [tile_size0] "in0" (.castFloat .fp32 .fp32 (.withPrecision .fp32 .fp32 (.ref .fp32 [tile_size0] "__veritile_load_1"))),
       .assign .real [] "__veritile_binary_power_3" (.castFloat .real .real (.const val0)),
       .assign .fp32 [tile_size0] "__veritile_binary_power_4" (.ref .fp32 [tile_size0] "in0"),
       .assign .real [tile_size0] "__veritile_binary_power_5" (.pow .scalarL (.ref .real [] "__veritile_binary_power_3") (.castFloat .fp32 .real (.ref .fp32 [tile_size0] "__veritile_binary_power_4"))),
       .assign .real [tile_size0] "out0" (.ref .real [tile_size0] "__veritile_binary_power_5"),
       .assign .int [tile_size0] "__veritile_block_6" (.add .int .scalarL (.castNatToInt (.ref .nat [] "offset0")) (.castNatToInt (.arange tile_size0))),
       .assign .bool [tile_size0] "__veritile_block_7" (.boolAnd Broadcast.nil.consSame
         (.ge .int .scalarR (.ref .int [tile_size0] "__veritile_block_6") (.constInt 0))
         (.lt .int .scalarR (.ref .int [tile_size0] "__veritile_block_6") (.castNatToInt (.constNat s0)))),
       .assign .ptr [tile_size0] "out0_bptr" (.ptrAdd .scalarL (.ptrBase out0_ptr)
         (.castIntToNat (.add .int .scalarL (.constInt output_base)
           (.mul .int .scalarR (.ref .int [tile_size0] "__veritile_block_6") (.constInt out0_stride0))))),
       .store .fp32 [tile_size0] (.ptr (.ref .ptr [tile_size0] "out0_bptr"))
         (.castFloat .real .fp32 (.withPrecision .real .fp32 (.ref .real [tile_size0] "out0")))
         (.mask (.ref .bool [tile_size0] "__veritile_block_7"))]
    have hLoop : ∀ (rem cur : Nat), cur + rem = tiles_per_cta →
        ∀ (u₁ u₂ : BlockState) (Q : RegionName → Nat → Prop),
          (∀ r o, P r o → Q r o) →
          u₁.AgreeOn Q u₂ →
          u₁.regs .nat [] "pid" = some (Tile.scalar pid) →
          u₁.regs .nat [] "num_ctas" = some (Tile.scalar G) →
          ∃ v₁ v₂,
            stepForRangeAux "j" cur tiles_per_cta 1 loopBody u₁ = some v₁ ∧
            stepForRangeAux "j" cur tiles_per_cta 1 loopBody u₂ = some v₂ ∧
            BlockState.WriteWithin own u₁ v₁ ∧
            BlockState.WriteWithin own u₂ v₂ ∧
            v₁.AgreeOn (fun r o => Q r o ∨
              (r = out0_ptr ∧ ∃ j : Fin tiles_per_cta, cur ≤ j.val ∧ ∃ lane : Fin tile_size0,
                (pid + j.val * G) * tile_size0 + lane.val < s0 ∧
                o = powStridedAddr output_base out0_stride0 ((pid + j.val * G) * tile_size0 + lane.val))) v₂ := by
      intro rem
      induction rem with
      | zero =>
        intro cur hcur u₁ u₂ Q _ hAgU _ _
        refine ⟨u₁, u₂, stepForRangeAux_ge (by omega) (by omega), stepForRangeAux_ge (by omega) (by omega),
          fun _ _ _ => rfl, fun _ _ _ => rfl,
          agreeOn_mono hAgU (fun r o h => by rcases h with hQ | ⟨_, j, hle, _⟩; exact hQ; omega)⟩
      | succ rem ih =>
        intro cur hcur u₁ u₂ Q hPQ hAgU hupid hunum
        have hlt : cur < tiles_per_cta := by omega
        let tid : Nat := pid + cur * G
        let a₁ := (u₁.setReg "j" .nat [] (Tile.scalar cur)).setReg "tile_id" .nat [] (Tile.scalar tid)
        let a₂ := (u₂.setReg "j" .nat [] (Tile.scalar cur)).setReg "tile_id" .nat [] (Tile.scalar tid)
        have hAgA : a₁.AgreeOn Q a₂ := (hAgU.setReg _ _ _ _).setReg _ _ _ _
        obtain ⟨b₁, b₂, hb1, hb2, hWb1, hWb2, hAgB, hbpid, hbnum⟩ :=
          powScalar_tile_step val0 in0_ptr out0_ptr input_base output_base in0_stride0 out0_stride0
            s0 tile_size0 "__veritile_block_4" "__veritile_block_5" "__veritile_block_6" "__veritile_block_7"
            "__veritile_load_1" "__veritile_binary_power_3" "__veritile_binary_power_4" "__veritile_binary_power_5"
            (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
            (by simp [checkPureBlock, opPureSafe, envLookup]) (by decide)
            (by intro n hn m hm; simp only [List.mem_cons, List.not_mem_nil, or_false] at hn hm; rcases hn with rfl | rfl <;> rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide)
            (by decide) Q own tid a₁ a₂ hAgA (by simp [a₁])
            (fun lane hls => hPQ _ _ ⟨rfl, tid * tile_size0 + lane.val, ⟨hls, by simp [hOne]; exact ⟨⟨cur, hlt⟩, lane, rfl⟩⟩, rfl⟩)
            (fun lane hls => ⟨rfl, tid * tile_size0 + lane.val, ⟨hls, by simp [hOne]; exact ⟨⟨cur, hlt⟩, lane, rfl⟩⟩, rfl⟩)
        have hBody1 : stepStmts loopBody (u₁.setReg "j" .nat [] (Tile.scalar cur)) = some b₁ := by
          dsimp only [loopBody]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar tid)
            (by simp [evalOp, hupid, hunum, Tile.bop, NumericDType.add, NumericDType.mul, tid]))]
          exact hb1
        have hBody2 : stepStmts loopBody (u₂.setReg "j" .nat [] (Tile.scalar cur)) = some b₂ := by
          dsimp only [loopBody]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar tid)
            (by simp [evalOp, ← hAgU.regs, hupid, hunum, Tile.bop, NumericDType.add, NumericDType.mul, tid]))]
          exact hb2
        let Q' : RegionName → Nat → Prop := fun r o => Q r o ∨
          (r = out0_ptr ∧ ∃ lane : Fin tile_size0, tid * tile_size0 + lane.val < s0 ∧
            o = powStridedAddr output_base out0_stride0 (tid * tile_size0 + lane.val))
        obtain ⟨v₁, v₂, hv1, hv2, hWv1, hWv2, hAgV⟩ :=
          ih (cur + 1) (by omega) b₁ b₂ Q' (fun r o hr => Or.inl (hPQ r o hr)) hAgB
            (by rw [hbpid]; simp [a₁, hupid]) (by rw [hbnum]; simp [a₁, hunum])
        refine ⟨v₁, v₂, ?_, ?_,
          fun r o hnot => (hWb1 r o hnot).trans (hWv1 r o hnot),
          fun r o hnot => (hWb2 r o hnot).trans (hWv2 r o hnot),
          agreeOn_mono hAgV (fun r o h => ?_)⟩
        · rw [stepForRangeAux_lt (by omega) hlt, hBody1]; exact hv1
        · rw [stepForRangeAux_lt (by omega) hlt, hBody2]; exact hv2
        · rcases h with hQ | ⟨hr, j, hle, lane, hls, ho⟩
          · exact Or.inl (Or.inl hQ)
          · by_cases heq : j.val = cur
            · exact Or.inl (Or.inr ⟨hr, lane, by simpa [tid, heq] using hls, by simpa [tid, heq] using ho⟩)
            · exact Or.inr ⟨hr, j, by omega, lane, hls, ho⟩
    obtain ⟨F₁, F₂, hF1, hF2, hWF1, hWF2, hAgF⟩ :=
      hLoop tiles_per_cta 0 (Nat.zero_add _) u10 u20 P (fun _ _ h => h) hAgU0 (by simp [u10, prep]) (by simp [u10])
    refine ⟨F₁, F₂,
      stepStmts_append_some (hPrep s₁ hp1) (by
        rw [stepStmts_cons_some (by
          rw [stepStmt_ifThenElse_false (by simp [evalOp])]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar G) (by simp [evalOp, prep, hn1]))]
          rw [stepStmts_cons_some (by simp only [stepStmt]; exact hF1), stepStmts_nil_some]), stepStmts_nil_some]),
      stepStmts_append_some (hPrep s₂ hp2) (by
        rw [stepStmts_cons_some (by
          rw [stepStmt_ifThenElse_false (by simp [evalOp])]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar G) (by simp [evalOp, prep, hn2]))]
          rw [stepStmts_cons_some (by simp only [stepStmt]; exact hF2), stepStmts_nil_some]), stepStmts_nil_some]),
      by simpa [own, hOne] using hWF1, by simpa [own, hOne] using hWF2, fun r o ⟨hr, idx, ⟨hlt, hex⟩, ho⟩ => by
        simp only [hOne, Bool.false_eq_true, ↓reduceIte] at hex
        obtain ⟨j, lane, rfl⟩ := hex
        exact hAgF.mem (Or.inr ⟨hr, j, Nat.zero_le _, lane, hlt, ho⟩)⟩
  · dsimp only [exec, originalKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind]
    let a₁ := (prep s₁).setReg "tile_id" .nat [] (Tile.scalar pid)
    let a₂ := (prep s₂).setReg "tile_id" .nat [] (Tile.scalar pid)
    obtain ⟨F₁, F₂, hF1, hF2, hWF1, hWF2, hAgF, _, _⟩ :=
      powScalar_tile_step val0 in0_ptr out0_ptr input_base output_base in0_stride0 out0_stride0
        s0 tile_size0 "__veritile_block_0" "__veritile_block_1" "__veritile_block_2" "__veritile_block_3"
        "__veritile_load_0" "__veritile_binary_power_0" "__veritile_binary_power_1" "__veritile_binary_power_2"
        (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
        (by simp [checkPureBlock, opPureSafe, envLookup]) (by decide)
        (by intro n hn m hm; simp only [List.mem_cons, List.not_mem_nil, or_false] at hn hm; rcases hn with rfl | rfl <;> rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide)
        (by decide) P own pid a₁ a₂ (hAgP.setReg _ _ _ _) (by simp [a₁])
        (fun lane hls => ⟨rfl, pid * tile_size0 + lane.val, ⟨hls, by simp [hOne]⟩, rfl⟩)
        (fun lane hls => ⟨rfl, pid * tile_size0 + lane.val, ⟨hls, by simp [hOne]⟩, rfl⟩)
    refine ⟨F₁, F₂,
      stepStmts_append_some (hPrep s₁ hp1) (by
        rw [stepStmts_cons_some (by
          rw [stepStmt_ifThenElse_true (by simp [evalOp])]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar pid) (by simp [evalOp, prep]))]
          exact hF1), stepStmts_nil_some]),
      stepStmts_append_some (hPrep s₂ hp2) (by
        rw [stepStmts_cons_some (by
          rw [stepStmt_ifThenElse_true (by simp [evalOp])]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar pid) (by simp [evalOp, prep]))]
          exact hF2), stepStmts_nil_some]),
      by simpa [own, hOne] using hWF1, by simpa [own, hOne] using hWF2, fun r o ⟨hr, idx, ⟨hlt, hex⟩, ho⟩ => by
        simp only [hOne, ↓reduceIte] at hex
        obtain ⟨lane, rfl⟩ := hex
        exact hAgF.mem (Or.inr ⟨hr, lane, hlt, ho⟩)⟩

/-- Row 8 (`pow_scalar_tensor`): whole-grid structural contract on `originalKernel` for both
`one_tile_per_cta = Bool.true` and `Bool.false`, supporting arbitrary non-zero signed output strides. -/
theorem pow_scalar_tensor_structural (val0 : ℝ) (in0_ptr out0_ptr : RegionName)
    (input_base output_base in0_stride0 out0_stride0 : Int)
    (s0 num_tasks tiles_per_cta tile_size0 G outExtent : Nat) (one_tile_per_cta : Bool)
    (hStride : out0_stride0 ≠ 0)
    (hNonneg : ∀ idx < s0, (0 : Int) ≤ output_base + (idx : Int) * out0_stride0)
    (hBound : ∀ idx < s0, powStridedAddr output_base out0_stride0 idx < outExtent)
    (s : BlockState) :
    GridStructural
      (originalKernel val0 in0_ptr out0_ptr input_base output_base in0_stride0 out0_stride0
        s0 num_tasks tiles_per_cta tile_size0 one_tile_per_cta).toAlgKernel
      ⟨[G]⟩
      (fun idx => powScalarFoot out0_ptr output_base out0_stride0 s0 tiles_per_cta tile_size0 G one_tile_per_cta (idx.toPids 0))
      (fun idx => powScalarReadDom in0_ptr input_base in0_stride0 s0 tiles_per_cta tile_size0 G one_tile_per_cta (idx.toPids 0))
      (powScalarAlloc out0_ptr outExtent) s := by
  refine GridStructural.ofProgram
    (fun idx => ProgramStructural.ofLockstep fun s₁ s₂ hAg hp hn _ _ =>
      powScalar_lockstep val0 in0_ptr out0_ptr input_base output_base in0_stride0 out0_stride0
        s0 num_tasks tiles_per_cta tile_size0 G one_tile_per_cta (idx.toPids 0) s₁ s₂ hAg
        (by simpa [BlockState.withGridIndex] using congrFun hp 0)
        (by simpa [BlockState.withGridIndex] using congrFun hn 0))
    (fun st idx F _ _ hE => writeWithin_ofLockstep
      (fun s₁ s₂ hAg hp hn _ _ =>
        powScalar_lockstep val0 in0_ptr out0_ptr input_base output_base in0_stride0 out0_stride0
          s0 num_tasks tiles_per_cta tile_size0 G one_tile_per_cta (idx.toPids 0) s₁ s₂ hAg
          (by simpa [BlockState.withGridIndex] using congrFun hp 0)
          (by simpa [BlockState.withGridIndex] using congrFun hn 0)) hE)
    (fun i₁ i₂ hne ⟨r, o⟩ ⟨_, idx₁, ⟨hlt₁, hex₁⟩, ho₁⟩ ⟨_, idx₂, ⟨hlt₂, hex₂⟩, ho₂⟩ => by
      have htoNat : (output_base + (idx₁ : Int) * out0_stride0).toNat =
          (output_base + (idx₂ : Int) * out0_stride0).toNat := ho₁.symm.trans ho₂
      have hInt : output_base + (idx₁ : Int) * out0_stride0 =
          output_base + (idx₂ : Int) * out0_stride0 := by
        have h1 := Int.toNat_of_nonneg (hNonneg idx₁ hlt₁)
        have h2 := Int.toNat_of_nonneg (hNonneg idx₂ hlt₂)
        omega
      have hMul : (idx₁ : Int) * out0_stride0 = (idx₂ : Int) * out0_stride0 := by omega
      have hIdx : idx₁ = idx₂ := by
        have := mul_right_cancel₀ hStride hMul
        exact Int.ofNat.inj this
      subst hIdx
      cases hOne : one_tile_per_cta
      · simp only [hOne, Bool.false_eq_true, ↓reduceIte] at hex₁ hex₂
        obtain ⟨j₁, l₁, h1⟩ := hex₁
        obtain ⟨j₂, l₂, h2⟩ := hex₂
        have ⟨htid, _⟩ := stride2_inj l₁.isLt l₂.isLt (h1.symm.trans h2)
        have hcomm : j₁.val * G + i₁.toPids 0 = j₂.val * G + i₂.toPids 0 := by omega
        have ⟨_, hp⟩ := stride2_inj (grid1_pid0_lt i₁) (grid1_pid0_lt i₂) hcomm
        exact hne (grid1_ext hp)
      · simp only [hOne, ↓reduceIte] at hex₁ hex₂
        obtain ⟨l₁, h1⟩ := hex₁
        obtain ⟨l₂, h2⟩ := hex₂
        have ⟨hp, _⟩ := stride2_inj l₁.isLt l₂.isLt (h1.symm.trans h2)
        exact hne (grid1_ext hp))
    (fun idx a ha => pow_scalar_tensor_foot_inBounds out0_ptr output_base out0_stride0
      s0 tiles_per_cta tile_size0 G outExtent one_tile_per_cta hBound idx a ha)

/-- Row 8 (`pow_scalar_tensor`): wrapper corollary for `Checked.oneTileKernel`. -/
theorem pow_scalar_tensor_oneTile_structural (c : Parameters) (G outExtent : Nat)
    (hStride : c.output.stride ≠ 0)
    (hNonneg : ∀ idx < c.n, (0 : Int) ≤ c.output.base + (idx : Int) * c.output.stride)
    (hBound : ∀ idx < c.n, powStridedAddr c.output.base c.output.stride idx < outExtent)
    (s : BlockState) :
    GridStructural (oneTileKernel c).toAlgKernel ⟨[G]⟩
      (fun idx => powScalarFoot c.output.region c.output.base c.output.stride c.n c.tiles c.B G Bool.true (idx.toPids 0))
      (fun idx => powScalarReadDom c.input.region c.input.base c.input.stride c.n c.tiles c.B G Bool.true (idx.toPids 0))
      (powScalarAlloc c.output.region outExtent) s :=
  pow_scalar_tensor_structural c.base c.input.region c.output.region c.input.base c.output.base
    c.input.stride c.output.stride c.n c.n c.tiles c.B G outExtent Bool.true hStride hNonneg hBound s

/-- Row 8 (`pow_scalar_tensor`): wrapper corollary for `Checked.gridStrideKernel`. -/
theorem pow_scalar_tensor_gridStride_structural (c : Parameters) (G outExtent : Nat)
    (hStride : c.output.stride ≠ 0)
    (hNonneg : ∀ idx < c.n, (0 : Int) ≤ c.output.base + (idx : Int) * c.output.stride)
    (hBound : ∀ idx < c.n, powStridedAddr c.output.base c.output.stride idx < outExtent)
    (s : BlockState) :
    GridStructural (gridStrideKernel c).toAlgKernel ⟨[G]⟩
      (fun idx => powScalarFoot c.output.region c.output.base c.output.stride c.n c.tiles c.B G Bool.false (idx.toPids 0))
      (fun idx => powScalarReadDom c.input.region c.input.base c.input.stride c.n c.tiles c.B G Bool.false (idx.toPids 0))
      (powScalarAlloc c.output.region outExtent) s :=
  pow_scalar_tensor_structural c.base c.input.region c.output.region c.input.base c.output.base
    c.input.stride c.output.stride c.n c.n c.tiles c.B G outExtent Bool.false hStride hNonneg hBound s

end PowScalarTensorRow

/-! ## Section 5 (Row 1): `fifth_order_sph_harmonics`

Covers both `FifthOrderSphHarmonics.forwardPastedKernel` and
`FifthOrderSphHarmonics.backwardPastedKernel`. Large straight-line polynomial blocks are
discharged structurally via `stepStmts_checkPureBlockHas` with zero floating-point value claims. -/

section FifthOrderSphHarmonicsRow

open VeriTile.Bench.Repairs.FifthOrderSphHarmonics

set_option maxHeartbeats 8000000 in
/-- Exact `toAlgorithm?` projection for `fifth_order_sph_harmonics` forward kernel. -/
theorem fifth_order_sph_harmonics_fwd_toAlgorithm_ok (coord_ptr output_ptr : RegionName)
    (block_size coord_numel output_numel col_offset output_stride : Nat) :
    (forwardPastedKernel coord_ptr output_ptr block_size coord_numel output_numel col_offset output_stride).toAlgorithm? =
    Except.ok (forwardPastedKernel coord_ptr output_ptr block_size coord_numel output_numel col_offset output_stride).toAlgKernel := by
  dsimp [forwardPastedKernel]

set_option maxHeartbeats 8000000 in
/-- Exact `toAlgorithm?` projection for `fifth_order_sph_harmonics` backward kernel. -/
theorem fifth_order_sph_harmonics_bwd_toAlgorithm_ok (coord_ptr coord_grad_ptr sph_grad_ptr : RegionName)
    (block_size coord_numel output_numel col_offset output_stride upstream_row_stride upstream_col_stride : Nat) :
    (backwardPastedKernel coord_ptr coord_grad_ptr sph_grad_ptr block_size coord_numel output_numel
      col_offset output_stride upstream_row_stride upstream_col_stride).toAlgorithm? =
    Except.ok (backwardPastedKernel coord_ptr coord_grad_ptr sph_grad_ptr block_size coord_numel output_numel
      col_offset output_stride upstream_row_stride upstream_col_stride).toAlgKernel := by
  dsimp [backwardPastedKernel]

/-- Active write footprint of program `pid` in `fifth_order_sph_harmonics` forward. -/
def sphHarmFwdFoot (output_ptr : RegionName)
    (block_size output_numel col_offset output_stride pid : Nat) : WriteFootprint :=
  fun a => a.1 = output_ptr ∧ ∃ j : Fin block_size, ∃ c : Fin 11,
    (pid * block_size + j.val) * output_stride + col_offset + c.val < output_numel ∧
    a.2 = (pid * block_size + j.val) * output_stride + col_offset + c.val

/-- Tight read domain of program `pid` in `fifth_order_sph_harmonics` forward. -/
def sphHarmFwdReadDom (coord_ptr : RegionName)
    (block_size coord_numel pid : Nat) : WriteFootprint :=
  fun a => a.1 = coord_ptr ∧ ∃ j : Fin block_size, ∃ c : Fin 3,
    (pid * block_size + j.val) * 3 + c.val < coord_numel ∧
    a.2 = (pid * block_size + j.val) * 3 + c.val

/-- Wrapper allocation bound for `fifth_order_sph_harmonics` forward (`output_ptr` extent `output_numel`). -/
def sphHarmFwdAlloc (output_ptr : RegionName) (output_numel : Nat) : RegionName → Nat :=
  fun r => if r = output_ptr then output_numel else 0

/-- Row 1 (`fifth_order_sph_harmonics` forward): every written cell lies in `output_ptr`
strictly below `output_numel`. -/
theorem fifth_order_sph_harmonics_fwd_foot_inBounds (output_ptr : RegionName)
    (block_size output_numel col_offset output_stride G : Nat)
    (idx : GridIndex ⟨[G]⟩) (a : MemCellAddr)
    (ha : sphHarmFwdFoot output_ptr block_size output_numel col_offset output_stride (idx.toPids 0) a) :
    a.2 < sphHarmFwdAlloc output_ptr output_numel a.1 := by
  rcases ha with ⟨hr, _, _, hlt, ho⟩
  simp only [sphHarmFwdAlloc, hr, ↓reduceIte, ho]
  exact hlt

/-- Reusable masked region-load helper for offset `baseReg + c` masked by `baseReg + c < numel`. -/
private theorem sphHarm_load_offK {bs numel k : Nat} {reg : RegionName} {baseReg dst : RegName}
    {base : Fin bs → Nat} {P : RegionName → Nat → Prop} {s₁ s₂ : BlockState}
    (hAg : s₁.AgreeOn P s₂)
    (hBase : s₁.regs .int [bs] baseReg = some ⟨fun i => (base i.1 : Int)⟩)
    (hRead : ∀ j : Fin bs, base j + k < numel → P reg (base j + k)) :
    ∃ v,
      stepStmt (.assign .real [bs] dst
        (.load .real (.region reg (.castIntToNat (.add .int .scalarR (.ref .int [bs] baseReg) (.castNatToInt (.constNat k)))))
          (.mask (.lt .int .scalarR (.add .int .scalarR (.ref .int [bs] baseReg) (.constInt (Int.ofNat k)))
            (.castNatToInt (.constNat numel)))))) s₁ = some (s₁.setReg dst .real [bs] v) ∧
      stepStmt (.assign .real [bs] dst
        (.load .real (.region reg (.castIntToNat (.add .int .scalarR (.ref .int [bs] baseReg) (.castNatToInt (.constNat k)))))
          (.mask (.lt .int .scalarR (.add .int .scalarR (.ref .int [bs] baseReg) (.constInt (Int.ofNat k)))
            (.castNatToInt (.constNat numel)))))) s₂ = some (s₂.setReg dst .real [bs] v) := by
  let ov : Tile .nat [bs] := ⟨fun i => base i.1 + k⟩
  let mv : Tile .bool [bs] := ⟨fun i => decide (base i.1 + k < numel)⟩
  have hoff : ∀ s : BlockState, s.regs .int [bs] baseReg = some ⟨fun i => (base i.1 : Int)⟩ →
      evalOp (.castIntToNat (.add .int .scalarR (.ref .int [bs] baseReg) (.castNatToInt (.constNat k)))) s = some ov := by
    intro s hb
    simp only [evalOp, hb, Bind.bind, Option.bind, pure, Pure.pure, Tile.bop, NumericDType.add,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Option.some.injEq]
    apply tile_ext; intro i; dsimp only [ov]
    change (Int.ofNat (base i.1 + k)).toNat = base i.1 + k; rfl
  have hmask : ∀ s : BlockState, s.regs .int [bs] baseReg = some ⟨fun i => (base i.1 : Int)⟩ →
      evalOp (.lt .int .scalarR (.add .int .scalarR (.ref .int [bs] baseReg) (.constInt (Int.ofNat k)))
        (.castNatToInt (.constNat numel))) s = some mv := by
    intro s hb
    simp only [evalOp, hb, Bind.bind, Option.bind, pure, Pure.pure, Tile.bop, Tile.cop, NumericDType.add,
      ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Option.some.injEq]
    apply tile_ext; intro i; dsimp only [mv]
    simp only [Int.ofNat_eq_natCast, ← Nat.cast_add, Nat.cast_lt]
  obtain ⟨v, h1, h2⟩ := evalOp_load_region_mask_agree (dt := .real) (sh := [bs]) (r := reg)
    (ov := ov) (mv := mv) (pad := .zero)
    (hoff s₁ hBase) (hoff s₂ (by rw [← hAg.regs]; exact hBase))
    (hmask s₁ hBase) (hmask s₂ (by rw [← hAg.regs]; exact hBase))
    hAg.undef (fun i hi => by
      have hlt : base i.1 + k < numel := by simpa [mv, decide_eq_true_eq] using hi
      exact hAg.mem (hRead i.1 hlt))
  exact ⟨v, stepStmt_assign_some h1, stepStmt_assign_some h2⟩

/-- Reusable masked region-load helper for offset `baseReg` (no `+ k`) masked by `baseReg < numel`. -/
private theorem sphHarm_load_off0 {bs numel : Nat} {reg : RegionName} {baseReg dst : RegName}
    {base : Fin bs → Nat} {P : RegionName → Nat → Prop} {s₁ s₂ : BlockState}
    (hAg : s₁.AgreeOn P s₂)
    (hBase : s₁.regs .int [bs] baseReg = some ⟨fun i => (base i.1 : Int)⟩)
    (hRead : ∀ j : Fin bs, base j < numel → P reg (base j)) :
    ∃ v,
      stepStmt (.assign .real [bs] dst
        (.load .real (.region reg (.castIntToNat (.ref .int [bs] baseReg)))
          (.mask (.lt .int .scalarR (.ref .int [bs] baseReg) (.castNatToInt (.constNat numel)))))) s₁ =
        some (s₁.setReg dst .real [bs] v) ∧
      stepStmt (.assign .real [bs] dst
        (.load .real (.region reg (.castIntToNat (.ref .int [bs] baseReg)))
          (.mask (.lt .int .scalarR (.ref .int [bs] baseReg) (.castNatToInt (.constNat numel)))))) s₂ =
        some (s₂.setReg dst .real [bs] v) := by
  let ov : Tile .nat [bs] := ⟨fun i => base i.1⟩
  let mv : Tile .bool [bs] := ⟨fun i => decide (base i.1 < numel)⟩
  have hoff : ∀ s : BlockState, s.regs .int [bs] baseReg = some ⟨fun i => (base i.1 : Int)⟩ →
      evalOp (.castIntToNat (.ref .int [bs] baseReg)) s = some ov := by
    intro s hb; simp only [evalOp, hb, Bind.bind, Option.bind, Option.some.injEq]
    apply tile_ext; intro i; rfl
  have hmask : ∀ s : BlockState, s.regs .int [bs] baseReg = some ⟨fun i => (base i.1 : Int)⟩ →
      evalOp (.lt .int .scalarR (.ref .int [bs] baseReg) (.castNatToInt (.constNat numel))) s = some mv := by
    intro s hb
    simp only [evalOp, hb, Bind.bind, Option.bind, pure, Pure.pure, Tile.cop, ComparableDType.lt,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Option.some.injEq]
    apply tile_ext; intro i; dsimp only [mv]
    simp only [Int.ofNat_eq_natCast, Nat.cast_lt]
  obtain ⟨v, h1, h2⟩ := evalOp_load_region_mask_agree (dt := .real) (sh := [bs]) (r := reg)
    (ov := ov) (mv := mv) (pad := .zero)
    (hoff s₁ hBase) (hoff s₂ (by rw [← hAg.regs]; exact hBase))
    (hmask s₁ hBase) (hmask s₂ (by rw [← hAg.regs]; exact hBase))
    hAg.undef (fun i hi => by
      have hlt : base i.1 < numel := by simpa [mv, decide_eq_true_eq] using hi
      exact hAg.mem (hRead i.1 hlt))
  exact ⟨v, stepStmt_assign_some h1, stepStmt_assign_some h2⟩

/-- Reusable masked region-store helper for `reg + baseReg` (offset `+ 0`). -/
private theorem sphHarm_store_off0 {bs numel : Nat} {reg : RegionName} {baseReg valReg : RegName}
    {base : Fin bs → Nat} {P : RegionName → Nat → Prop} {own : WriteFootprint}
    {s₁ s₂ : BlockState} (hAg : s₁.AgreeOn P s₂)
    (hBase : s₁.regs .int [bs] baseReg = some ⟨fun i => (base i.1 : Int)⟩)
    (hVal : (s₁.regs .real [bs] valReg).isSome = Bool.true)
    (hOwn : ∀ j : Fin bs, base j < numel → own (reg, base j)) :
    ∃ t₁ t₂,
      stepStmt (.store .real [bs] (.region reg (.castIntToNat (.ref .int [bs] baseReg)))
        (.ref .real [bs] valReg)
        (.mask (.lt .int .scalarR (.ref .int [bs] baseReg) (.castNatToInt (.constNat numel))))) s₁ = some t₁ ∧
      stepStmt (.store .real [bs] (.region reg (.castIntToNat (.ref .int [bs] baseReg)))
        (.ref .real [bs] valReg)
        (.mask (.lt .int .scalarR (.ref .int [bs] baseReg) (.castNatToInt (.constNat numel))))) s₂ = some t₂ ∧
      BlockState.WriteWithin own s₁ t₁ ∧ BlockState.WriteWithin own s₂ t₂ ∧
      t₁.regs = s₁.regs ∧
      t₁.AgreeOn (fun r o => P r o ∨ (r = reg ∧ ∃ j : Fin bs, base j < numel ∧ o = base j)) t₂ := by
  cases hv : s₁.regs .real [bs] valReg with
  | none => simp [hv] at hVal
  | some vv =>
    let ov : Tile .nat [bs] := ⟨fun i => base i.1⟩
    let mv : Tile .bool [bs] := ⟨fun i => decide (base i.1 < numel)⟩
    have hoff : ∀ s : BlockState, s.regs .int [bs] baseReg = some ⟨fun i => (base i.1 : Int)⟩ →
        evalOp (.castIntToNat (.ref .int [bs] baseReg)) s = some ov := by
      intro s hb; simp only [evalOp, hb, Bind.bind, Option.bind, Option.some.injEq]
      apply tile_ext; intro i; rfl
    have hmask : ∀ s : BlockState, s.regs .int [bs] baseReg = some ⟨fun i => (base i.1 : Int)⟩ →
        evalOp (.lt .int .scalarR (.ref .int [bs] baseReg) (.castNatToInt (.constNat numel))) s = some mv := by
      intro s hb
      simp only [evalOp, hb, Bind.bind, Option.bind, pure, Pure.pure, Tile.cop, ComparableDType.lt,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Option.some.injEq]
      apply tile_ext; intro i; dsimp only [mv]; simp only [Int.ofNat_eq_natCast, Nat.cast_lt]
    obtain ⟨t₁, t₂, hs1, hs2, hw1, hw2, hregs, hAg'⟩ :=
      stepStmt_store_region_mask_agree (dt := .real) (sh := [bs]) (reg := reg)
        (ov := ov) (vv := vv) (mv := mv) (own := own) hAg
        (evalOp_ref_of hv) (evalOp_ref_of (by rw [← hAg.regs]; exact hv))
        (hmask s₁ hBase) (hmask s₂ (by rw [← hAg.regs]; exact hBase))
        (hoff s₁ hBase) (hoff s₂ (by rw [← hAg.regs]; exact hBase))
        (fun i hi => hOwn i.1 (by simpa [mv, decide_eq_true_eq] using hi))
    refine ⟨t₁, t₂, hs1, hs2, hw1, hw2, hregs, agreeOn_mono hAg' fun r o h => ?_⟩
    rcases h with hP | ⟨hr, j, hlt, ho⟩
    · exact Or.inl hP
    · exact Or.inr ⟨(j, PUnit.unit), by simpa [mv, decide_eq_true_eq] using hlt, hr.symm, ho.symm⟩

/-- Reusable masked region-store helper for `reg + baseReg + k` (offset `+ k`). -/
private theorem sphHarm_store_offK {bs numel k : Nat} {reg : RegionName} {baseReg valReg : RegName}
    {base : Fin bs → Nat} {P : RegionName → Nat → Prop} {own : WriteFootprint}
    {s₁ s₂ : BlockState} (hAg : s₁.AgreeOn P s₂)
    (hBase : s₁.regs .int [bs] baseReg = some ⟨fun i => (base i.1 : Int)⟩)
    (hVal : (s₁.regs .real [bs] valReg).isSome = Bool.true)
    (hOwn : ∀ j : Fin bs, base j + k < numel → own (reg, base j + k)) :
    ∃ t₁ t₂,
      stepStmt (.store .real [bs]
        (.region reg (.castIntToNat (.add .int .scalarR (.ref .int [bs] baseReg) (.castNatToInt (.constNat k)))))
        (.ref .real [bs] valReg)
        (.mask (.lt .int .scalarR (.add .int .scalarR (.ref .int [bs] baseReg) (.constInt (Int.ofNat k)))
          (.castNatToInt (.constNat numel))))) s₁ = some t₁ ∧
      stepStmt (.store .real [bs]
        (.region reg (.castIntToNat (.add .int .scalarR (.ref .int [bs] baseReg) (.castNatToInt (.constNat k)))))
        (.ref .real [bs] valReg)
        (.mask (.lt .int .scalarR (.add .int .scalarR (.ref .int [bs] baseReg) (.constInt (Int.ofNat k)))
          (.castNatToInt (.constNat numel))))) s₂ = some t₂ ∧
      BlockState.WriteWithin own s₁ t₁ ∧ BlockState.WriteWithin own s₂ t₂ ∧
      t₁.regs = s₁.regs ∧
      t₁.AgreeOn (fun r o => P r o ∨ (r = reg ∧ ∃ j : Fin bs, base j + k < numel ∧ o = base j + k)) t₂ := by
  cases hv : s₁.regs .real [bs] valReg with
  | none => simp [hv] at hVal
  | some vv =>
    let ov : Tile .nat [bs] := ⟨fun i => base i.1 + k⟩
    let mv : Tile .bool [bs] := ⟨fun i => decide (base i.1 + k < numel)⟩
    have hoff : ∀ s : BlockState, s.regs .int [bs] baseReg = some ⟨fun i => (base i.1 : Int)⟩ →
        evalOp (.castIntToNat (.add .int .scalarR (.ref .int [bs] baseReg) (.castNatToInt (.constNat k)))) s = some ov := by
      intro s hb
      simp only [evalOp, hb, Bind.bind, Option.bind, pure, Pure.pure, Tile.bop, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Option.some.injEq]
      apply tile_ext; intro i; dsimp only [ov]
      change (Int.ofNat (base i.1 + k)).toNat = base i.1 + k; rfl
    have hmask : ∀ s : BlockState, s.regs .int [bs] baseReg = some ⟨fun i => (base i.1 : Int)⟩ →
        evalOp (.lt .int .scalarR (.add .int .scalarR (.ref .int [bs] baseReg) (.constInt (Int.ofNat k)))
          (.castNatToInt (.constNat numel))) s = some mv := by
      intro s hb
      simp only [evalOp, hb, Bind.bind, Option.bind, pure, Pure.pure, Tile.bop, Tile.cop, NumericDType.add,
        ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Option.some.injEq]
      apply tile_ext; intro i; dsimp only [mv]
      simp only [Int.ofNat_eq_natCast, ← Nat.cast_add, Nat.cast_lt]
    obtain ⟨t₁, t₂, hs1, hs2, hw1, hw2, hregs, hAg'⟩ :=
      stepStmt_store_region_mask_agree (dt := .real) (sh := [bs]) (reg := reg)
        (ov := ov) (vv := vv) (mv := mv) (own := own) hAg
        (evalOp_ref_of hv) (evalOp_ref_of (by rw [← hAg.regs]; exact hv))
        (hmask s₁ hBase) (hmask s₂ (by rw [← hAg.regs]; exact hBase))
        (hoff s₁ hBase) (hoff s₂ (by rw [← hAg.regs]; exact hBase))
        (fun i hi => hOwn i.1 (by simpa [mv, decide_eq_true_eq] using hi))
    refine ⟨t₁, t₂, hs1, hs2, hw1, hw2, hregs, agreeOn_mono hAg' fun r o h => ?_⟩
    rcases h with hP | ⟨hr, j, hlt, ho⟩
    · exact Or.inl hP
    · exact Or.inr ⟨(j, PUnit.unit), by simpa [mv, decide_eq_true_eq] using hlt, hr.symm, ho.symm⟩

set_option maxHeartbeats 8000000 in
private theorem sphHarmFwd_mid_pure (coord_ptr output_ptr : RegionName)
    (bs cn on co os : Nat) :
    checkPureBlockHas ["block_id"]
      [(.real, [bs], "Y00"), (.real, [bs], "Y01"), (.real, [bs], "Y02"),
       (.real, [bs], "Y03"), (.real, [bs], "Y04"), (.real, [bs], "Y05"),
       (.real, [bs], "Y06"), (.real, [bs], "Y07"), (.real, [bs], "Y08"),
       (.real, [bs], "Y09"), (.real, [bs], "Y10")]
      [(.real, [bs], "z"), (.real, [bs], "y"), (.real, [bs], "x")]
      (((forwardPastedKernel coord_ptr output_ptr bs cn on co os).toAlgKernel.body.drop 7).take 53) =
    Bool.true := by
  simp [forwardPastedKernel, checkPureBlockHas, checkPureBlock, opPureSafe, envLookup]

set_option maxHeartbeats 8000000 in
private theorem sphHarmFwd_lockstep (coord_ptr output_ptr : RegionName)
    (bs cn on co os pid : Nat) (s₁ s₂ : BlockState)
    (hAg : s₁.AgreeOn (fun r o => sphHarmFwdReadDom coord_ptr bs cn pid (r, o)) s₂)
    (hp1 : s₁.pids 0 = pid) :
    ∃ F₁ F₂,
      exec (forwardPastedKernel coord_ptr output_ptr bs cn on co os).toAlgKernel s₁ = some F₁ ∧
      exec (forwardPastedKernel coord_ptr output_ptr bs cn on co os).toAlgKernel s₂ = some F₂ ∧
      BlockState.WriteWithin (sphHarmFwdFoot output_ptr bs on co os pid) s₁ F₁ ∧
      BlockState.WriteWithin (sphHarmFwdFoot output_ptr bs on co os pid) s₂ F₂ ∧
      ∀ r o, sphHarmFwdFoot output_ptr bs on co os pid (r, o) → F₁.mem r o = F₂.mem r o := by
  have hp2 : s₂.pids 0 = pid := by rw [← hAg.pids, hp1]
  let P : RegionName → Nat → Prop := fun r o => sphHarmFwdReadDom coord_ptr bs cn pid (r, o)
  let own : WriteFootprint := sphHarmFwdFoot output_ptr bs on co os pid
  let kBody := (forwardPastedKernel coord_ptr output_ptr bs cn on co os).toAlgKernel.body
  have hSplit : kBody = kBody.take 7 ++ (kBody.drop 7).take 53 ++ kBody.drop 60 :=
    list_split3 kBody 7 60 (by decide)
  let cBase : Fin bs → Nat := fun j => (pid * bs + j.val) * 3
  let oBase : Fin bs → Nat := fun j => (pid * bs + j.val) * os + co
  let cStrV : Tile .nat [bs] := ⟨fun i => i.1.val * 3⟩
  let cRowV : Tile .int [bs] := ⟨fun i => (cBase i.1 : Int)⟩
  let mkA (s : BlockState) : BlockState :=
    s |>.setReg "coord_stride" .nat [] (Tile.scalar 3)
      |>.setReg "block_id" .int [] (Tile.scalar (Int.ofNat pid))
      |>.setReg "coord_striding" .nat [bs] cStrV
      |>.setReg "coord_row_offset" .int [bs] cRowV
  have hPre4 : ∀ s : BlockState, s.pids 0 = pid →
      stepStmts (kBody.take 4) s = some (mkA s) := by
    intro s hp
    change stepStmts
      [.assign .nat [] "coord_stride" (.constNat 3),
       .assign .int [] "block_id" (.castNatToInt (.programId 0)),
       .assign .nat [bs] "coord_striding" (.mul .nat .scalarR (.arange bs) (.ref .nat [] "coord_stride")),
       .assign .int [bs] "coord_row_offset"
         (.add .int .scalarR (.castNatToInt (.ref .nat [bs] "coord_striding"))
           (.mul .int .nil (.mul .int .nil (.constInt (Int.ofNat bs)) (.castNatToInt (.ref .nat [] "coord_stride")))
             (.ref .int [] "block_id")))] s = some (mkA s)
    rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar 3) (by simp [evalOp]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar (Int.ofNat pid)) (by simp [evalOp, hp]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := cStrV) (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := cRowV) (by
      simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex]
      apply tile_ext; intro i; dsimp only [cRowV, cStrV, cBase]
      push_cast; ring))]
    exact stepStmts_nil_some (mkA s)
  have hAgA : (mkA s₁).AgreeOn P (mkA s₂) :=
    hAg |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
  obtain ⟨vx, hLx1, hLx2⟩ := sphHarm_load_off0 (reg := coord_ptr) (baseReg := "coord_row_offset")
    (dst := "x") (base := cBase) (numel := cn) hAgA (by simp [mkA, cRowV])
    (fun j hlt => ⟨rfl, j, ⟨0, by decide⟩, hlt, by simp [cBase]⟩)
  let a1x := (mkA s₁).setReg "x" .real [bs] vx
  let a2x := (mkA s₂).setReg "x" .real [bs] vx
  have hAgX : a1x.AgreeOn P a2x := hAgA.setReg _ _ _ _
  obtain ⟨vy, hLy1, hLy2⟩ := sphHarm_load_offK (reg := coord_ptr) (baseReg := "coord_row_offset")
    (dst := "y") (k := 1) (base := cBase) (numel := cn) hAgX (by simp [a1x, mkA, cRowV])
    (fun j hlt => ⟨rfl, j, ⟨1, by decide⟩, hlt, by simp [cBase]⟩)
  let a1y := a1x.setReg "y" .real [bs] vy
  let a2y := a2x.setReg "y" .real [bs] vy
  have hAgY : a1y.AgreeOn P a2y := hAgX.setReg _ _ _ _
  obtain ⟨vz, hLz1, hLz2⟩ := sphHarm_load_offK (reg := coord_ptr) (baseReg := "coord_row_offset")
    (dst := "z") (k := 2) (base := cBase) (numel := cn) hAgY
    (by simp [a1y, a1x, mkA, cRowV]) (fun j hlt => ⟨rfl, j, ⟨2, by decide⟩, hlt, by simp [cBase]⟩)
  let b₁ := a1y.setReg "z" .real [bs] vz
  let b₂ := a2y.setReg "z" .real [bs] vz
  have hPre7_1 : stepStmts (kBody.take 7) s₁ = some b₁ := by
    have h47 : kBody.take 7 = kBody.take 4 ++ (kBody.drop 4).take 3 := by
      have := list_split3 (kBody.take 7) 4 7 (by decide)
      simpa [List.take_take, List.drop_take] using this
    rw [h47]
    refine stepStmts_append_some (hPre4 s₁ hp1) ?_
    change stepStmts [_, _, _] (mkA s₁) = some b₁
    exact stepStmts_cons_of hLx1 (stepStmts_cons_of hLy1 (stepStmts_cons_of hLz1 (stepStmts_nil_some _)))
  have hPre7_2 : stepStmts (kBody.take 7) s₂ = some b₂ := by
    have h47 : kBody.take 7 = kBody.take 4 ++ (kBody.drop 4).take 3 := by
      have := list_split3 (kBody.take 7) 4 7 (by decide)
      simpa [List.take_take, List.drop_take] using this
    rw [h47]
    refine stepStmts_append_some (hPre4 s₂ hp2) ?_
    change stepStmts [_, _, _] (mkA s₂) = some b₂
    exact stepStmts_cons_of hLx2 (stepStmts_cons_of hLy2 (stepStmts_cons_of hLz2 (stepStmts_nil_some _)))
  have hPresB : RegsPresent [(.real, [bs], "z"), (.real, [bs], "y"), (.real, [bs], "x")] b₁ :=
    regsPresent_cons (by simp [b₁]) (regsPresent_cons (by simp [b₁, a1y])
      (regsPresent_cons (by simp [b₁, a1y, a1x]) (regsPresent_nil b₁)))
  obtain ⟨c₁, c₂, hMid1, hMid2, hcm1, hcm2, hAgC, hWantC, hKeepC⟩ :=
    stepStmts_checkPureBlockHas (sphHarmFwd_mid_pure coord_ptr output_ptr bs cn on co os)
      hPresB (hAgY.setReg _ _ _ _)
  have hBidC : c₁.regs .int [] "block_id" = some (Tile.scalar (Int.ofNat pid)) := by
    rw [hKeepC "block_id" (by simp) .int []]; simp [b₁, a1y, a1x, mkA]
  let oStrV : Tile .nat [bs] := ⟨fun i => i.1.val * os⟩
  let oRowV : Tile .int [bs] := ⟨fun i => (oBase i.1 : Int)⟩
  let d₁ := (c₁.setReg "output_striding" .nat [bs] oStrV).setReg "output_row_offset" .int [bs] oRowV
  let d₂ := (c₂.setReg "output_striding" .nat [bs] oStrV).setReg "output_row_offset" .int [bs] oRowV
  have hAgD : d₁.AgreeOn P d₂ := (hAgC.setReg _ _ _ _).setReg _ _ _ _
  have hOff2 : ∀ s : BlockState, s.regs .int [] "block_id" = some (Tile.scalar (Int.ofNat pid)) →
      stepStmts
        [.assign .nat [bs] "output_striding" (.mul .nat .scalarR (.arange bs) (.constNat os)),
         .assign .int [bs] "output_row_offset"
           (.add .int .scalarR
             (.add .int .scalarR (.castNatToInt (.ref .nat [bs] "output_striding"))
               (.mul .int .nil (.mul .int .nil (.constInt (Int.ofNat bs)) (.constInt (Int.ofNat os)))
                 (.ref .int [] "block_id")))
             (.constInt (Int.ofNat co)))] s =
      some ((s.setReg "output_striding" .nat [bs] oStrV).setReg "output_row_offset" .int [bs] oRowV) := by
    intro s hbid
    rw [stepStmts_cons_some (stepStmt_assign_some (v := oStrV) (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := oRowV) (by
      simp [evalOp, hbid, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex]
      apply tile_ext; intro i; dsimp only [oRowV, oStrV, oBase]
      push_cast; ring))]
    exact stepStmts_nil_some _
  have hY : ∀ nm ∈ (["Y00", "Y01", "Y02", "Y03", "Y04", "Y05", "Y06", "Y07", "Y08", "Y09", "Y10"] : List RegName),
      (d₁.regs .real [bs] nm).isSome = Bool.true := by
    intro nm hnm
    have hne1 : nm ≠ "output_row_offset" := by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hnm
      rcases hnm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
    have hne2 : nm ≠ "output_striding" := by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hnm
      rcases hnm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
    simp [d₁, hne1, hne2]
    apply hWantC .real [bs] nm
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hnm ⊢
    rcases hnm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp
  -- Step the 11 stores (`k = 0..10`) cleanly via `sphHarm_store_off0` and `sphHarm_store_offK`
  have hSt0 := sphHarm_store_off0 (reg := output_ptr) (baseReg := "output_row_offset") (valReg := "Y00")
    (base := oBase) (numel := on) (own := own) hAgD (by simp [d₁, oRowV]) (hY "Y00" (by simp))
    (fun j hlt => ⟨rfl, j, ⟨0, by decide⟩, hlt, by simp [oBase]⟩)
  obtain ⟨u0₁, u0₂, hs0₁, hs0₂, hw0₁, hw0₂, hr0, hAg0⟩ := hSt0
  have hSt1 := sphHarm_store_offK (k := 1) (reg := output_ptr) (baseReg := "output_row_offset") (valReg := "Y01")
    (base := oBase) (numel := on) (own := own) hAg0 (by rw [hr0]; simp [d₁, oRowV]) (by rw [hr0]; exact hY "Y01" (by simp))
    (fun j hlt => ⟨rfl, j, ⟨1, by decide⟩, hlt, rfl⟩)
  obtain ⟨u1₁, u1₂, hs1₁, hs1₂, hw1₁, hw1₂, hr1, hAg1⟩ := hSt1
  have hSt2 := sphHarm_store_offK (k := 2) (reg := output_ptr) (baseReg := "output_row_offset") (valReg := "Y02")
    (base := oBase) (numel := on) (own := own) hAg1 (by rw [hr1, hr0]; simp [d₁, oRowV]) (by rw [hr1, hr0]; exact hY "Y02" (by simp))
    (fun j hlt => ⟨rfl, j, ⟨2, by decide⟩, hlt, rfl⟩)
  obtain ⟨u2₁, u2₂, hs2₁, hs2₂, hw2₁, hw2₂, hr2, hAg2⟩ := hSt2
  have hSt3 := sphHarm_store_offK (k := 3) (reg := output_ptr) (baseReg := "output_row_offset") (valReg := "Y03")
    (base := oBase) (numel := on) (own := own) hAg2 (by rw [hr2, hr1, hr0]; simp [d₁, oRowV]) (by rw [hr2, hr1, hr0]; exact hY "Y03" (by simp))
    (fun j hlt => ⟨rfl, j, ⟨3, by decide⟩, hlt, rfl⟩)
  obtain ⟨u3₁, u3₂, hs3₁, hs3₂, hw3₁, hw3₂, hr3, hAg3⟩ := hSt3
  have hSt4 := sphHarm_store_offK (k := 4) (reg := output_ptr) (baseReg := "output_row_offset") (valReg := "Y04")
    (base := oBase) (numel := on) (own := own) hAg3 (by rw [hr3, hr2, hr1, hr0]; simp [d₁, oRowV]) (by rw [hr3, hr2, hr1, hr0]; exact hY "Y04" (by simp))
    (fun j hlt => ⟨rfl, j, ⟨4, by decide⟩, hlt, rfl⟩)
  obtain ⟨u4₁, u4₂, hs4₁, hs4₂, hw4₁, hw4₂, hr4, hAg4⟩ := hSt4
  have hSt5 := sphHarm_store_offK (k := 5) (reg := output_ptr) (baseReg := "output_row_offset") (valReg := "Y05")
    (base := oBase) (numel := on) (own := own) hAg4 (by rw [hr4, hr3, hr2, hr1, hr0]; simp [d₁, oRowV]) (by rw [hr4, hr3, hr2, hr1, hr0]; exact hY "Y05" (by simp))
    (fun j hlt => ⟨rfl, j, ⟨5, by decide⟩, hlt, rfl⟩)
  obtain ⟨u5₁, u5₂, hs5₁, hs5₂, hw5₁, hw5₂, hr5, hAg5⟩ := hSt5
  have hSt6 := sphHarm_store_offK (k := 6) (reg := output_ptr) (baseReg := "output_row_offset") (valReg := "Y06")
    (base := oBase) (numel := on) (own := own) hAg5 (by rw [hr5, hr4, hr3, hr2, hr1, hr0]; simp [d₁, oRowV]) (by rw [hr5, hr4, hr3, hr2, hr1, hr0]; exact hY "Y06" (by simp))
    (fun j hlt => ⟨rfl, j, ⟨6, by decide⟩, hlt, rfl⟩)
  obtain ⟨u6₁, u6₂, hs6₁, hs6₂, hw6₁, hw6₂, hr6, hAg6⟩ := hSt6
  have hSt7 := sphHarm_store_offK (k := 7) (reg := output_ptr) (baseReg := "output_row_offset") (valReg := "Y07")
    (base := oBase) (numel := on) (own := own) hAg6 (by rw [hr6, hr5, hr4, hr3, hr2, hr1, hr0]; simp [d₁, oRowV]) (by rw [hr6, hr5, hr4, hr3, hr2, hr1, hr0]; exact hY "Y07" (by simp))
    (fun j hlt => ⟨rfl, j, ⟨7, by decide⟩, hlt, rfl⟩)
  obtain ⟨u7₁, u7₂, hs7₁, hs7₂, hw7₁, hw7₂, hr7, hAg7⟩ := hSt7
  have hSt8 := sphHarm_store_offK (k := 8) (reg := output_ptr) (baseReg := "output_row_offset") (valReg := "Y08")
    (base := oBase) (numel := on) (own := own) hAg7 (by rw [hr7, hr6, hr5, hr4, hr3, hr2, hr1, hr0]; simp [d₁, oRowV]) (by rw [hr7, hr6, hr5, hr4, hr3, hr2, hr1, hr0]; exact hY "Y08" (by simp))
    (fun j hlt => ⟨rfl, j, ⟨8, by decide⟩, hlt, rfl⟩)
  obtain ⟨u8₁, u8₂, hs8₁, hs8₂, hw8₁, hw8₂, hr8, hAg8⟩ := hSt8
  have hSt9 := sphHarm_store_offK (k := 9) (reg := output_ptr) (baseReg := "output_row_offset") (valReg := "Y09")
    (base := oBase) (numel := on) (own := own) hAg8 (by rw [hr8, hr7, hr6, hr5, hr4, hr3, hr2, hr1, hr0]; simp [d₁, oRowV]) (by rw [hr8, hr7, hr6, hr5, hr4, hr3, hr2, hr1, hr0]; exact hY "Y09" (by simp))
    (fun j hlt => ⟨rfl, j, ⟨9, by decide⟩, hlt, rfl⟩)
  obtain ⟨u9₁, u9₂, hs9₁, hs9₂, hw9₁, hw9₂, hr9, hAg9⟩ := hSt9
  have hSt10 := sphHarm_store_offK (k := 10) (reg := output_ptr) (baseReg := "output_row_offset") (valReg := "Y10")
    (base := oBase) (numel := on) (own := own) hAg9 (by rw [hr9, hr8, hr7, hr6, hr5, hr4, hr3, hr2, hr1, hr0]; simp [d₁, oRowV]) (by rw [hr9, hr8, hr7, hr6, hr5, hr4, hr3, hr2, hr1, hr0]; exact hY "Y10" (by simp))
    (fun j hlt => ⟨rfl, j, ⟨10, by decide⟩, hlt, rfl⟩)
  obtain ⟨F₁, F₂, hs10₁, hs10₂, hw10₁, hw10₂, _, hAgF⟩ := hSt10
  have hTail1 : stepStmts (kBody.drop 60) c₁ = some F₁ := by
    have hEq := hOff2 c₁ hBidC
    change stepStmts ([_, _] ++ [_, _, _, _, _, _, _, _, _, _, _]) c₁ = some F₁
    refine stepStmts_append_some hEq ?_
    exact stepStmts_cons_of hs0₁ (stepStmts_cons_of hs1₁ (stepStmts_cons_of hs2₁
      (stepStmts_cons_of hs3₁ (stepStmts_cons_of hs4₁ (stepStmts_cons_of hs5₁
      (stepStmts_cons_of hs6₁ (stepStmts_cons_of hs7₁ (stepStmts_cons_of hs8₁
      (stepStmts_cons_of hs9₁ (stepStmts_cons_of hs10₁ (stepStmts_nil_some _)))))))))))
  have hTail2 : stepStmts (kBody.drop 60) c₂ = some F₂ := by
    have hEq := hOff2 c₂ (by rw [← hAgC.regs]; exact hBidC)
    change stepStmts ([_, _] ++ [_, _, _, _, _, _, _, _, _, _, _]) c₂ = some F₂
    refine stepStmts_append_some hEq ?_
    exact stepStmts_cons_of hs0₂ (stepStmts_cons_of hs1₂ (stepStmts_cons_of hs2₂
      (stepStmts_cons_of hs3₂ (stepStmts_cons_of hs4₂ (stepStmts_cons_of hs5₂
      (stepStmts_cons_of hs6₂ (stepStmts_cons_of hs7₂ (stepStmts_cons_of hs8₂
      (stepStmts_cons_of hs9₂ (stepStmts_cons_of hs10₂ (stepStmts_nil_some _)))))))))))
  have hExec1 : exec (forwardPastedKernel coord_ptr output_ptr bs cn on co os).toAlgKernel s₁ = some F₁ := by
    change stepStmts kBody s₁ = some F₁
    rw [hSplit]
    exact stepStmts_append_some (stepStmts_append_some hPre7_1 hMid1) hTail1
  have hExec2 : exec (forwardPastedKernel coord_ptr output_ptr bs cn on co os).toAlgKernel s₂ = some F₂ := by
    change stepStmts kBody s₂ = some F₂
    rw [hSplit]
    exact stepStmts_append_some (stepStmts_append_some hPre7_2 hMid2) hTail2
  refine ⟨F₁, F₂, hExec1, hExec2, ?_, ?_, ?_⟩
  · intro r o hnot
    calc s₁.mem r o = c₁.mem r o := (congrFun (congrFun hcm1 r) o).symm
      _ = u0₁.mem r o := hw0₁ r o hnot
      _ = u1₁.mem r o := hw1₁ r o hnot
      _ = u2₁.mem r o := hw2₁ r o hnot
      _ = u3₁.mem r o := hw3₁ r o hnot
      _ = u4₁.mem r o := hw4₁ r o hnot
      _ = u5₁.mem r o := hw5₁ r o hnot
      _ = u6₁.mem r o := hw6₁ r o hnot
      _ = u7₁.mem r o := hw7₁ r o hnot
      _ = u8₁.mem r o := hw8₁ r o hnot
      _ = u9₁.mem r o := hw9₁ r o hnot
      _ = F₁.mem r o := hw10₁ r o hnot
  · intro r o hnot
    calc s₂.mem r o = c₂.mem r o := (congrFun (congrFun hcm2 r) o).symm
      _ = u0₂.mem r o := hw0₂ r o hnot
      _ = u1₂.mem r o := hw1₂ r o hnot
      _ = u2₂.mem r o := hw2₂ r o hnot
      _ = u3₂.mem r o := hw3₂ r o hnot
      _ = u4₂.mem r o := hw4₂ r o hnot
      _ = u5₂.mem r o := hw5₂ r o hnot
      _ = u6₂.mem r o := hw6₂ r o hnot
      _ = u7₂.mem r o := hw7₂ r o hnot
      _ = u8₂.mem r o := hw8₂ r o hnot
      _ = u9₂.mem r o := hw9₂ r o hnot
      _ = F₂.mem r o := hw10₂ r o hnot
  · intro r o ⟨hr, j, c, hlt, ho⟩
    fin_cases c
    · exact hAgF.mem (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inr ⟨hr, j, hlt, ho⟩)))))))))))
    · exact hAgF.mem (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inr ⟨hr, j, hlt, ho⟩))))))))))
    · exact hAgF.mem (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inr ⟨hr, j, hlt, ho⟩)))))))))
    · exact hAgF.mem (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inr ⟨hr, j, hlt, ho⟩))))))))
    · exact hAgF.mem (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inr ⟨hr, j, hlt, ho⟩)))))))
    · exact hAgF.mem (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inr ⟨hr, j, hlt, ho⟩))))))
    · exact hAgF.mem (Or.inl (Or.inl (Or.inl (Or.inl (Or.inr ⟨hr, j, hlt, ho⟩)))))
    · exact hAgF.mem (Or.inl (Or.inl (Or.inl (Or.inr ⟨hr, j, hlt, ho⟩))))
    · exact hAgF.mem (Or.inl (Or.inl (Or.inr ⟨hr, j, hlt, ho⟩)))
    · exact hAgF.mem (Or.inl (Or.inr ⟨hr, j, hlt, ho⟩))
    · exact hAgF.mem (Or.inr ⟨hr, j, hlt, ho⟩)

/-- Row 1 (`fifth_order_sph_harmonics` forward): whole-grid structural contract on
`forwardPastedKernel` under `11 ≤ output_stride` (zero self-premises). -/
theorem fifth_order_sph_harmonics_fwd_structural (coord_ptr output_ptr : RegionName)
    (block_size coord_numel output_numel col_offset output_stride G : Nat)
    (hStride : 11 ≤ output_stride) (s : BlockState) :
    GridStructural
      (forwardPastedKernel coord_ptr output_ptr block_size coord_numel output_numel col_offset output_stride).toAlgKernel
      ⟨[G]⟩
      (fun idx => sphHarmFwdFoot output_ptr block_size output_numel col_offset output_stride (idx.toPids 0))
      (fun idx => sphHarmFwdReadDom coord_ptr block_size coord_numel (idx.toPids 0))
      (sphHarmFwdAlloc output_ptr output_numel) s := by
  refine GridStructural.ofProgram
    (fun idx => ProgramStructural.ofLockstep fun s₁ s₂ hAg hp _ _ _ =>
      sphHarmFwd_lockstep coord_ptr output_ptr block_size coord_numel output_numel col_offset output_stride
        (idx.toPids 0) s₁ s₂ hAg (by simpa [BlockState.withGridIndex] using congrFun hp 0))
    (fun st idx F _ _ hE => writeWithin_ofLockstep
      (fun s₁ s₂ hAg hp _ _ _ =>
        sphHarmFwd_lockstep coord_ptr output_ptr block_size coord_numel output_numel col_offset output_stride
          (idx.toPids 0) s₁ s₂ hAg (by simpa [BlockState.withGridIndex] using congrFun hp 0)) hE)
    (fun i₁ i₂ hne ⟨r, o⟩ ⟨_, j₁, c₁, _, ho₁⟩ ⟨_, j₂, c₂, _, ho₂⟩ => by
      have heq : (i₁.toPids 0 * block_size + j₁.val) * output_stride + c₁.val =
          (i₂.toPids 0 * block_size + j₂.val) * output_stride + c₂.val := by
        have := ho₁.symm.trans ho₂; omega
      have ⟨hrow, _⟩ := stride2_inj (Nat.lt_of_lt_of_le c₁.isLt hStride)
        (Nat.lt_of_lt_of_le c₂.isLt hStride) heq
      have ⟨hp, _⟩ := stride2_inj j₁.isLt j₂.isLt hrow
      exact hne (grid1_ext hp))
    (fun idx a ha => fifth_order_sph_harmonics_fwd_foot_inBounds output_ptr block_size
      output_numel col_offset output_stride G idx a ha)

/-- Active write footprint of program `pid` in `fifth_order_sph_harmonics` backward. -/
def sphHarmBwdFoot (coord_grad_ptr : RegionName)
    (block_size coord_numel pid : Nat) : WriteFootprint :=
  fun a => a.1 = coord_grad_ptr ∧ ∃ j : Fin block_size, ∃ c : Fin 3,
    (pid * block_size + j.val) * 3 + c.val < coord_numel ∧
    a.2 = (pid * block_size + j.val) * 3 + c.val

/-- Tight read domain of program `pid` in `fifth_order_sph_harmonics` backward. -/
def sphHarmBwdReadDom (coord_ptr coord_grad_ptr sph_grad_ptr : RegionName)
    (block_size coord_numel output_numel col_offset output_stride
      upstream_row_stride upstream_col_stride pid : Nat) : WriteFootprint :=
  fun a =>
    ((a.1 = coord_ptr ∨ a.1 = coord_grad_ptr) ∧ ∃ j : Fin block_size, ∃ c : Fin 3,
      (pid * block_size + j.val) * 3 + c.val < coord_numel ∧
      a.2 = (pid * block_size + j.val) * 3 + c.val) ∨
    (a.1 = sph_grad_ptr ∧ ∃ j : Fin block_size, ∃ c : Fin 11,
      (pid * block_size + j.val) * output_stride + col_offset + c.val < output_numel ∧
      a.2 = (pid * block_size + j.val) * upstream_row_stride +
        col_offset * upstream_col_stride + c.val * upstream_col_stride)

/-- Wrapper allocation bound for `fifth_order_sph_harmonics` backward (`coord_grad_ptr` extent `coord_numel`). -/
def sphHarmBwdAlloc (coord_grad_ptr : RegionName) (coord_numel : Nat) : RegionName → Nat :=
  fun r => if r = coord_grad_ptr then coord_numel else 0

/-- Row 1 (`fifth_order_sph_harmonics` backward): every written cell lies in `coord_grad_ptr`
strictly below `coord_numel`. -/
theorem fifth_order_sph_harmonics_bwd_foot_inBounds (coord_grad_ptr : RegionName)
    (block_size coord_numel G : Nat) (idx : GridIndex ⟨[G]⟩) (a : MemCellAddr)
    (ha : sphHarmBwdFoot coord_grad_ptr block_size coord_numel (idx.toPids 0) a) :
    a.2 < sphHarmBwdAlloc coord_grad_ptr coord_numel a.1 := by
  rcases ha with ⟨hr, _, _, hlt, ho⟩
  simp only [sphHarmBwdAlloc, hr, ↓reduceIte, ho]
  exact hlt

/-- Reusable load helper for `g_k` (`k = 1..10`) in `fifth_order_sph_harmonics` backward. -/
private theorem sphHarm_bwd_load_gK {bs on ucs k : Nat} {sg : RegionName} {dst : RegName}
    {oBase uBase : Fin bs → Nat} {P : RegionName → Nat → Prop} {s₁ s₂ : BlockState}
    (hAg : s₁.AgreeOn P s₂)
    (hO : s₁.regs .int [bs] "output_row_offset" = some ⟨fun i => (oBase i.1 : Int)⟩)
    (hU : s₁.regs .int [bs] "upstream_row_offset" = some ⟨fun i => (uBase i.1 : Int)⟩)
    (hRead : ∀ j : Fin bs, oBase j + k < on → P sg (uBase j + k * ucs)) :
    ∃ v,
      stepStmt (.assign .real [bs] dst
        (.load .real (.region sg (.castIntToNat (.add .int .scalarR (.ref .int [bs] "upstream_row_offset")
          (.mul .int .nil (.constInt (Int.ofNat k)) (.castNatToInt (.constNat ucs))))))
          (.mask (.lt .int .scalarR (.add .int .scalarR (.ref .int [bs] "output_row_offset") (.constInt (Int.ofNat k)))
            (.castNatToInt (.constNat on)))))) s₁ = some (s₁.setReg dst .real [bs] v) ∧
      stepStmt (.assign .real [bs] dst
        (.load .real (.region sg (.castIntToNat (.add .int .scalarR (.ref .int [bs] "upstream_row_offset")
          (.mul .int .nil (.constInt (Int.ofNat k)) (.castNatToInt (.constNat ucs))))))
          (.mask (.lt .int .scalarR (.add .int .scalarR (.ref .int [bs] "output_row_offset") (.constInt (Int.ofNat k)))
            (.castNatToInt (.constNat on)))))) s₂ = some (s₂.setReg dst .real [bs] v) := by
  let ov : Tile .nat [bs] := ⟨fun i => uBase i.1 + k * ucs⟩
  let mv : Tile .bool [bs] := ⟨fun i => decide (oBase i.1 + k < on)⟩
  have hoff : ∀ s : BlockState, s.regs .int [bs] "upstream_row_offset" = some ⟨fun i => (uBase i.1 : Int)⟩ →
      evalOp (.castIntToNat (.add .int .scalarR (.ref .int [bs] "upstream_row_offset")
        (.mul .int .nil (.constInt (Int.ofNat k)) (.castNatToInt (.constNat ucs))))) s = some ov := by
    intro s hu
    simp only [evalOp, hu, Bind.bind, Option.bind, pure, Pure.pure, Tile.bop, NumericDType.add, NumericDType.mul,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Option.some.injEq]
    apply tile_ext; intro i; dsimp only [ov]
    change (Int.ofNat (uBase i.1 + k * ucs)).toNat = uBase i.1 + k * ucs; rfl
  have hmask : ∀ s : BlockState, s.regs .int [bs] "output_row_offset" = some ⟨fun i => (oBase i.1 : Int)⟩ →
      evalOp (.lt .int .scalarR (.add .int .scalarR (.ref .int [bs] "output_row_offset") (.constInt (Int.ofNat k)))
        (.castNatToInt (.constNat on))) s = some mv := by
    intro s ho
    simp only [evalOp, ho, Bind.bind, Option.bind, pure, Pure.pure, Tile.bop, Tile.cop, NumericDType.add,
      ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, Option.some.injEq]
    apply tile_ext; intro i; dsimp only [mv]
    simp only [Int.ofNat_eq_natCast, ← Nat.cast_add, Nat.cast_lt]
  obtain ⟨v, h1, h2⟩ := evalOp_load_region_mask_agree (dt := .real) (sh := [bs]) (r := sg)
    (ov := ov) (mv := mv) (pad := .zero)
    (hoff s₁ hU) (hoff s₂ (by rw [← hAg.regs]; exact hU))
    (hmask s₁ hO) (hmask s₂ (by rw [← hAg.regs]; exact hO))
    hAg.undef (fun i hi => by
      have hlt : oBase i.1 + k < on := by simpa [mv, decide_eq_true_eq] using hi
      exact hAg.mem (hRead i.1 hlt))
  exact ⟨v, stepStmt_assign_some h1, stepStmt_assign_some h2⟩

set_option maxHeartbeats 8000000 in
private theorem sphHarmBwd_mid1_pure (c cg sg : RegionName) (bs cn on co os urs ucs : Nat) :
    checkPureBlockHas ["coord_row_offset"]
      [(.real, [bs], "VAR06"), (.real, [bs], "VAR07"), (.real, [bs], "VAR08"),
       (.real, [bs], "VAR15"), (.real, [bs], "VAR16"), (.real, [bs], "VAR17"),
       (.real, [bs], "VAR24"), (.real, [bs], "VAR25"), (.real, [bs], "VAR26"),
       (.real, [bs], "x"), (.real, [bs], "y"), (.real, [bs], "z"),
       (.real, [bs], "g_0"), (.real, [bs], "g_1"), (.real, [bs], "g_2"),
       (.real, [bs], "g_3"), (.real, [bs], "g_4"), (.real, [bs], "g_5"),
       (.real, [bs], "g_6"), (.real, [bs], "g_7"), (.real, [bs], "g_8"),
       (.real, [bs], "g_9"), (.real, [bs], "g_10")]
      [(.real, [bs], "g_10"), (.real, [bs], "g_9"), (.real, [bs], "g_8"),
       (.real, [bs], "g_7"), (.real, [bs], "g_6"), (.real, [bs], "g_5"),
       (.real, [bs], "g_4"), (.real, [bs], "g_3"), (.real, [bs], "g_2"),
       (.real, [bs], "g_1"), (.real, [bs], "g_0"),
       (.real, [bs], "z"), (.real, [bs], "y"), (.real, [bs], "x")]
      (((backwardPastedKernel c cg sg bs cn on co os urs ucs).toAlgKernel.body.drop 21).take 92) =
    Bool.true := by
  simp [backwardPastedKernel, checkPureBlockHas, checkPureBlock, opPureSafe, envLookup]

set_option maxHeartbeats 8000000 in
private theorem sphHarmBwd_mid2_pure (c cg sg : RegionName) (bs cn on co os urs ucs : Nat) :
    checkPureBlockHas ["coord_row_offset"]
      [(.real, [bs], "g_x"), (.real, [bs], "g_y"), (.real, [bs], "g_z")]
      [(.real, [bs], "g_z"), (.real, [bs], "g_y"), (.real, [bs], "g_x"),
       (.real, [bs], "VAR06"), (.real, [bs], "VAR07"), (.real, [bs], "VAR08"),
       (.real, [bs], "VAR15"), (.real, [bs], "VAR16"), (.real, [bs], "VAR17"),
       (.real, [bs], "VAR24"), (.real, [bs], "VAR25"), (.real, [bs], "VAR26"),
       (.real, [bs], "x"), (.real, [bs], "y"), (.real, [bs], "z"),
       (.real, [bs], "g_0"), (.real, [bs], "g_1"), (.real, [bs], "g_2"),
       (.real, [bs], "g_3"), (.real, [bs], "g_4"), (.real, [bs], "g_5"),
       (.real, [bs], "g_6"), (.real, [bs], "g_7"), (.real, [bs], "g_8"),
       (.real, [bs], "g_9"), (.real, [bs], "g_10")]
      (((backwardPastedKernel c cg sg bs cn on co os urs ucs).toAlgKernel.body.drop 116).take 3) =
    Bool.true := by
  simp [backwardPastedKernel, checkPureBlockHas, checkPureBlock, opPureSafe, envLookup]

set_option maxHeartbeats 8000000 in
private theorem sphHarmBwd_lockstep (c cg sg : RegionName)
    (bs cn on co os urs ucs pid : Nat) (s₁ s₂ : BlockState)
    (hAg : s₁.AgreeOn (fun r o => sphHarmBwdReadDom c cg sg bs cn on co os urs ucs pid (r, o)) s₂)
    (hp1 : s₁.pids 0 = pid) :
    ∃ F₁ F₂,
      exec (backwardPastedKernel c cg sg bs cn on co os urs ucs).toAlgKernel s₁ = some F₁ ∧
      exec (backwardPastedKernel c cg sg bs cn on co os urs ucs).toAlgKernel s₂ = some F₂ ∧
      BlockState.WriteWithin (sphHarmBwdFoot cg bs cn pid) s₁ F₁ ∧
      BlockState.WriteWithin (sphHarmBwdFoot cg bs cn pid) s₂ F₂ ∧
      ∀ r o, sphHarmBwdFoot cg bs cn pid (r, o) → F₁.mem r o = F₂.mem r o := by
  have hp2 : s₂.pids 0 = pid := by rw [← hAg.pids, hp1]
  let P : RegionName → Nat → Prop := fun r o => sphHarmBwdReadDom c cg sg bs cn on co os urs ucs pid (r, o)
  let own : WriteFootprint := sphHarmBwdFoot cg bs cn pid
  let kBody := (backwardPastedKernel c cg sg bs cn on co os urs ucs).toAlgKernel.body
  let cBase : Fin bs → Nat := fun j => (pid * bs + j.val) * 3
  let oBase : Fin bs → Nat := fun j => (pid * bs + j.val) * os + co
  let uBase : Fin bs → Nat := fun j => (pid * bs + j.val) * urs + co * ucs
  let cStrV : Tile .nat [bs] := ⟨fun i => i.1.val * 3⟩
  let cRowV : Tile .int [bs] := ⟨fun i => (cBase i.1 : Int)⟩
  let oStrV : Tile .int [bs] := ⟨fun i => Int.ofNat (i.1.val * os)⟩
  let oRowV : Tile .int [bs] := ⟨fun i => (oBase i.1 : Int)⟩
  let uRowV : Tile .int [bs] := ⟨fun i => (uBase i.1 : Int)⟩
  let mkA (s : BlockState) : BlockState :=
    s |>.setReg "block_id" .int [] (Tile.scalar (Int.ofNat pid))
      |>.setReg "coord_stride" .nat [] (Tile.scalar 3)
      |>.setReg "coord_striding" .nat [bs] cStrV
      |>.setReg "coord_row_offset" .int [bs] cRowV
  have hPre4 : ∀ s : BlockState, s.pids 0 = pid →
      stepStmts (kBody.take 4) s = some (mkA s) := by
    intro s hp
    change stepStmts
      [.assign .int [] "block_id" (.castNatToInt (.programId 0)),
       .assign .nat [] "coord_stride" (.constNat 3),
       .assign .nat [bs] "coord_striding" (.mul .nat .scalarR (.arange bs) (.ref .nat [] "coord_stride")),
       .assign .int [bs] "coord_row_offset"
         (.add .int .scalarR (.castNatToInt (.ref .nat [bs] "coord_striding"))
           (.mul .int .nil (.mul .int .nil (.constInt (Int.ofNat bs)) (.castNatToInt (.ref .nat [] "coord_stride")))
             (.ref .int [] "block_id")))] s = some (mkA s)
    rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar (Int.ofNat pid)) (by simp [evalOp, hp]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar 3) (by simp [evalOp]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := cStrV) (by simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := cRowV) (by
      simp [evalOp, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex]
      apply tile_ext; intro i; dsimp only [cRowV, cStrV, cBase]
      push_cast; ring))]
    exact stepStmts_nil_some (mkA s)
  have hAgA : (mkA s₁).AgreeOn P (mkA s₂) :=
    hAg |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
  obtain ⟨vx, hLx1, hLx2⟩ := sphHarm_load_off0 (reg := c) (baseReg := "coord_row_offset")
    (dst := "x") (base := cBase) (numel := cn) hAgA (by simp [mkA, cRowV])
    (fun j hlt => Or.inl ⟨Or.inl rfl, j, ⟨0, by decide⟩, hlt, by simp [cBase]⟩)
  let a1x := (mkA s₁).setReg "x" .real [bs] vx
  let a2x := (mkA s₂).setReg "x" .real [bs] vx
  have hAgX : a1x.AgreeOn P a2x := hAgA.setReg _ _ _ _
  obtain ⟨vy, hLy1, hLy2⟩ := sphHarm_load_offK (reg := c) (baseReg := "coord_row_offset")
    (dst := "y") (k := 1) (base := cBase) (numel := cn) hAgX (by simp [a1x, mkA, cRowV])
    (fun j hlt => Or.inl ⟨Or.inl rfl, j, ⟨1, by decide⟩, hlt, by simp [cBase]⟩)
  let a1y := a1x.setReg "y" .real [bs] vy
  let a2y := a2x.setReg "y" .real [bs] vy
  have hAgY : a1y.AgreeOn P a2y := hAgX.setReg _ _ _ _
  obtain ⟨vz, hLz1, hLz2⟩ := sphHarm_load_offK (reg := c) (baseReg := "coord_row_offset")
    (dst := "z") (k := 2) (base := cBase) (numel := cn) hAgY
    (by simp [a1y, a1x, mkA, cRowV]) (fun j hlt => Or.inl ⟨Or.inl rfl, j, ⟨2, by decide⟩, hlt, by simp [cBase]⟩)
  let a1z := a1y.setReg "z" .real [bs] vz
  let a2z := a2y.setReg "z" .real [bs] vz
  have hAgZ : a1z.AgreeOn P a2z := hAgY.setReg _ _ _ _
  let b10 := a1z |>.setReg "output_striding" .int [bs] oStrV
    |>.setReg "output_row_offset" .int [bs] oRowV
    |>.setReg "upstream_row_offset" .int [bs] uRowV
  let b20 := a2z |>.setReg "output_striding" .int [bs] oStrV
    |>.setReg "output_row_offset" .int [bs] oRowV
    |>.setReg "upstream_row_offset" .int [bs] uRowV
  have hOff3 : ∀ s : BlockState, s.regs .int [] "block_id" = some (Tile.scalar (Int.ofNat pid)) →
      stepStmts ((kBody.drop 7).take 3) s =
        some (s |>.setReg "output_striding" .int [bs] oStrV
          |>.setReg "output_row_offset" .int [bs] oRowV
          |>.setReg "upstream_row_offset" .int [bs] uRowV) := by
    intro s hbid
    change stepStmts
      [.assign .int [bs] "output_striding" (.mul .int .scalarR (.castNatToInt (.arange bs)) (.castNatToInt (.constNat os))),
       .assign .int [bs] "output_row_offset"
         (.add .int .scalarR
           (.add .int .scalarR (.ref .int [bs] "output_striding")
             (.mul .int .nil (.mul .int .nil (.constInt (Int.ofNat bs)) (.constInt (Int.ofNat os)))
               (.ref .int [] "block_id")))
           (.constInt (Int.ofNat co))),
       .assign .int [bs] "upstream_row_offset"
         (.add .int .scalarR
           (.mul .int .scalarR
             (.add .int .scalarR (.castNatToInt (.arange bs))
               (.mul .int .nil (.constInt (Int.ofNat bs)) (.ref .int [] "block_id")))
             (.castNatToInt (.constNat urs)))
           (.mul .int .nil (.constInt (Int.ofNat co)) (.castNatToInt (.constNat ucs))))] s = _
    rw [stepStmts_cons_some (stepStmt_assign_some (v := oStrV) (by
      simp [evalOp, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, Tile.vec]
      apply tile_ext; intro i; dsimp only [oStrV]; simp only [Int.ofNat_eq_natCast, Nat.cast_mul]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := oRowV) (by
      simp [evalOp, hbid, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex]
      apply tile_ext; intro i; dsimp only [oRowV, oStrV, oBase]
      simp only [Int.ofNat_eq_natCast]; push_cast; ring))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := uRowV) (by
      simp [evalOp, hbid, Tile.bop, NumericDType.add, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex, Tile.vec]
      apply tile_ext; intro i; dsimp only [uRowV, uBase]
      push_cast; ring))]
    exact stepStmts_nil_some _
  have hAgB0 : b10.AgreeOn P b20 := hAgZ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
  -- Load `g_0`
  have hLg0 : ∃ vg0,
      stepStmt (.assign .real [bs] "g_0"
        (.load .real (.region sg (.castIntToNat (.ref .int [bs] "upstream_row_offset")))
          (.mask (.lt .int .scalarR (.ref .int [bs] "output_row_offset") (.castNatToInt (.constNat on)))))) b10 =
        some (b10.setReg "g_0" .real [bs] vg0) ∧
      stepStmt (.assign .real [bs] "g_0"
        (.load .real (.region sg (.castIntToNat (.ref .int [bs] "upstream_row_offset")))
          (.mask (.lt .int .scalarR (.ref .int [bs] "output_row_offset") (.castNatToInt (.constNat on)))))) b20 =
        some (b20.setReg "g_0" .real [bs] vg0) := by
    let ov : Tile .nat [bs] := ⟨fun i => uBase i.1⟩
    let mv : Tile .bool [bs] := ⟨fun i => decide (oBase i.1 < on)⟩
    obtain ⟨v, h1, h2⟩ := evalOp_load_region_mask_agree (dt := .real) (sh := [bs]) (r := sg)
      (off := .castIntToNat (.ref .int [bs] "upstream_row_offset"))
      (m := .lt .int .scalarR (.ref .int [bs] "output_row_offset") (.castNatToInt (.constNat on)))
      (ov := ov) (mv := mv) (pad := .zero) (s₁ := b10) (s₂ := b20)
      (by simp [b10, evalOp]; apply tile_ext; intro i; dsimp only [ov, uRowV]; rfl)
      (by simp [b20, evalOp]; apply tile_ext; intro i; dsimp only [ov, uRowV]; rfl)
      (by simp [b10, evalOp, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, oRowV, mv])
      (by simp [b20, evalOp, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, oRowV, mv])
      hAgB0.undef (fun i hi => by
        have hlt : oBase i.1 < on := by simpa [mv, decide_eq_true_eq] using hi
        exact hAgB0.mem (Or.inr ⟨rfl, i.1, ⟨0, by decide⟩, hlt, by simp [ov, uBase]⟩))
    exact ⟨v, stepStmt_assign_some h1, stepStmt_assign_some h2⟩
  obtain ⟨vg0, hg0₁, hg0₂⟩ := hLg0
  let p0₁ := b10.setReg "g_0" .real [bs] vg0; let p0₂ := b20.setReg "g_0" .real [bs] vg0
  have hAgP0 : p0₁.AgreeOn P p0₂ := hAgB0.setReg _ _ _ _
  obtain ⟨vg1, hg1₁, hg1₂⟩ := sphHarm_bwd_load_gK (k := 1) (sg := sg) (dst := "g_1") (oBase := oBase) (uBase := uBase) (on := on) (ucs := ucs)
    hAgP0 (by simp [p0₁, b10, oRowV]) (by simp [p0₁, b10, uRowV]) (fun j hlt => Or.inr ⟨rfl, j, ⟨1, by decide⟩, hlt, rfl⟩)
  let p1₁ := p0₁.setReg "g_1" .real [bs] vg1; let p1₂ := p0₂.setReg "g_1" .real [bs] vg1
  have hAgP1 : p1₁.AgreeOn P p1₂ := hAgP0.setReg _ _ _ _
  obtain ⟨vg2, hg2₁, hg2₂⟩ := sphHarm_bwd_load_gK (k := 2) (sg := sg) (dst := "g_2") (oBase := oBase) (uBase := uBase) (on := on) (ucs := ucs)
    hAgP1 (by simp [p1₁, p0₁, b10, oRowV]) (by simp [p1₁, p0₁, b10, uRowV]) (fun j hlt => Or.inr ⟨rfl, j, ⟨2, by decide⟩, hlt, rfl⟩)
  let p2₁ := p1₁.setReg "g_2" .real [bs] vg2; let p2₂ := p1₂.setReg "g_2" .real [bs] vg2
  have hAgP2 : p2₁.AgreeOn P p2₂ := hAgP1.setReg _ _ _ _
  obtain ⟨vg3, hg3₁, hg3₂⟩ := sphHarm_bwd_load_gK (k := 3) (sg := sg) (dst := "g_3") (oBase := oBase) (uBase := uBase) (on := on) (ucs := ucs)
    hAgP2 (by simp [p2₁, p1₁, p0₁, b10, oRowV]) (by simp [p2₁, p1₁, p0₁, b10, uRowV]) (fun j hlt => Or.inr ⟨rfl, j, ⟨3, by decide⟩, hlt, rfl⟩)
  let p3₁ := p2₁.setReg "g_3" .real [bs] vg3; let p3₂ := p2₂.setReg "g_3" .real [bs] vg3
  have hAgP3 : p3₁.AgreeOn P p3₂ := hAgP2.setReg _ _ _ _
  obtain ⟨vg4, hg4₁, hg4₂⟩ := sphHarm_bwd_load_gK (k := 4) (sg := sg) (dst := "g_4") (oBase := oBase) (uBase := uBase) (on := on) (ucs := ucs)
    hAgP3 (by simp [p3₁, p2₁, p1₁, p0₁, b10, oRowV]) (by simp [p3₁, p2₁, p1₁, p0₁, b10, uRowV]) (fun j hlt => Or.inr ⟨rfl, j, ⟨4, by decide⟩, hlt, rfl⟩)
  let p4₁ := p3₁.setReg "g_4" .real [bs] vg4; let p4₂ := p3₂.setReg "g_4" .real [bs] vg4
  have hAgP4 : p4₁.AgreeOn P p4₂ := hAgP3.setReg _ _ _ _
  obtain ⟨vg5, hg5₁, hg5₂⟩ := sphHarm_bwd_load_gK (k := 5) (sg := sg) (dst := "g_5") (oBase := oBase) (uBase := uBase) (on := on) (ucs := ucs)
    hAgP4 (by simp [p4₁, p3₁, p2₁, p1₁, p0₁, b10, oRowV]) (by simp [p4₁, p3₁, p2₁, p1₁, p0₁, b10, uRowV]) (fun j hlt => Or.inr ⟨rfl, j, ⟨5, by decide⟩, hlt, rfl⟩)
  let p5₁ := p4₁.setReg "g_5" .real [bs] vg5; let p5₂ := p4₂.setReg "g_5" .real [bs] vg5
  have hAgP5 : p5₁.AgreeOn P p5₂ := hAgP4.setReg _ _ _ _
  obtain ⟨vg6, hg6₁, hg6₂⟩ := sphHarm_bwd_load_gK (k := 6) (sg := sg) (dst := "g_6") (oBase := oBase) (uBase := uBase) (on := on) (ucs := ucs)
    hAgP5 (by simp [p5₁, p4₁, p3₁, p2₁, p1₁, p0₁, b10, oRowV]) (by simp [p5₁, p4₁, p3₁, p2₁, p1₁, p0₁, b10, uRowV]) (fun j hlt => Or.inr ⟨rfl, j, ⟨6, by decide⟩, hlt, rfl⟩)
  let p6₁ := p5₁.setReg "g_6" .real [bs] vg6; let p6₂ := p5₂.setReg "g_6" .real [bs] vg6
  have hAgP6 : p6₁.AgreeOn P p6₂ := hAgP5.setReg _ _ _ _
  obtain ⟨vg7, hg7₁, hg7₂⟩ := sphHarm_bwd_load_gK (k := 7) (sg := sg) (dst := "g_7") (oBase := oBase) (uBase := uBase) (on := on) (ucs := ucs)
    hAgP6 (by simp [p6₁, p5₁, p4₁, p3₁, p2₁, p1₁, p0₁, b10, oRowV]) (by simp [p6₁, p5₁, p4₁, p3₁, p2₁, p1₁, p0₁, b10, uRowV]) (fun j hlt => Or.inr ⟨rfl, j, ⟨7, by decide⟩, hlt, rfl⟩)
  let p7₁ := p6₁.setReg "g_7" .real [bs] vg7; let p7₂ := p6₂.setReg "g_7" .real [bs] vg7
  have hAgP7 : p7₁.AgreeOn P p7₂ := hAgP6.setReg _ _ _ _
  obtain ⟨vg8, hg8₁, hg8₂⟩ := sphHarm_bwd_load_gK (k := 8) (sg := sg) (dst := "g_8") (oBase := oBase) (uBase := uBase) (on := on) (ucs := ucs)
    hAgP7 (by simp [p7₁, p6₁, p5₁, p4₁, p3₁, p2₁, p1₁, p0₁, b10, oRowV]) (by simp [p7₁, p6₁, p5₁, p4₁, p3₁, p2₁, p1₁, p0₁, b10, uRowV]) (fun j hlt => Or.inr ⟨rfl, j, ⟨8, by decide⟩, hlt, rfl⟩)
  let p8₁ := p7₁.setReg "g_8" .real [bs] vg8; let p8₂ := p7₂.setReg "g_8" .real [bs] vg8
  have hAgP8 : p8₁.AgreeOn P p8₂ := hAgP7.setReg _ _ _ _
  obtain ⟨vg9, hg9₁, hg9₂⟩ := sphHarm_bwd_load_gK (k := 9) (sg := sg) (dst := "g_9") (oBase := oBase) (uBase := uBase) (on := on) (ucs := ucs)
    hAgP8 (by simp [p8₁, p7₁, p6₁, p5₁, p4₁, p3₁, p2₁, p1₁, p0₁, b10, oRowV]) (by simp [p8₁, p7₁, p6₁, p5₁, p4₁, p3₁, p2₁, p1₁, p0₁, b10, uRowV]) (fun j hlt => Or.inr ⟨rfl, j, ⟨9, by decide⟩, hlt, rfl⟩)
  let p9₁ := p8₁.setReg "g_9" .real [bs] vg9; let p9₂ := p8₂.setReg "g_9" .real [bs] vg9
  have hAgP9 : p9₁.AgreeOn P p9₂ := hAgP8.setReg _ _ _ _
  obtain ⟨vg10, hg10₁, hg10₂⟩ := sphHarm_bwd_load_gK (k := 10) (sg := sg) (dst := "g_10") (oBase := oBase) (uBase := uBase) (on := on) (ucs := ucs)
    hAgP9 (by simp [p9₁, p8₁, p7₁, p6₁, p5₁, p4₁, p3₁, p2₁, p1₁, p0₁, b10, oRowV])
    (by simp [p9₁, p8₁, p7₁, p6₁, p5₁, p4₁, p3₁, p2₁, p1₁, p0₁, b10, uRowV]) (fun j hlt => Or.inr ⟨rfl, j, ⟨10, by decide⟩, hlt, rfl⟩)
  let p10₁ := p9₁.setReg "g_10" .real [bs] vg10; let p10₂ := p9₂.setReg "g_10" .real [bs] vg10
  have hAgP10 : p10₁.AgreeOn P p10₂ := hAgP9.setReg _ _ _ _
  have hPresP10 : RegsPresent
      [(.real, [bs], "g_10"), (.real, [bs], "g_9"), (.real, [bs], "g_8"),
       (.real, [bs], "g_7"), (.real, [bs], "g_6"), (.real, [bs], "g_5"),
       (.real, [bs], "g_4"), (.real, [bs], "g_3"), (.real, [bs], "g_2"),
       (.real, [bs], "g_1"), (.real, [bs], "g_0"),
       (.real, [bs], "z"), (.real, [bs], "y"), (.real, [bs], "x")] p10₁ := by
    refine regsPresent_cons (by simp [p10₁]) (regsPresent_cons (by simp [p10₁, p9₁])
      (regsPresent_cons (by simp [p10₁, p9₁, p8₁]) (regsPresent_cons (by simp [p10₁, p9₁, p8₁, p7₁])
      (regsPresent_cons (by simp [p10₁, p9₁, p8₁, p7₁, p6₁]) (regsPresent_cons (by simp [p10₁, p9₁, p8₁, p7₁, p6₁, p5₁])
      (regsPresent_cons (by simp [p10₁, p9₁, p8₁, p7₁, p6₁, p5₁, p4₁]) (regsPresent_cons (by simp [p10₁, p9₁, p8₁, p7₁, p6₁, p5₁, p4₁, p3₁])
      (regsPresent_cons (by simp [p10₁, p9₁, p8₁, p7₁, p6₁, p5₁, p4₁, p3₁, p2₁]) (regsPresent_cons (by simp [p10₁, p9₁, p8₁, p7₁, p6₁, p5₁, p4₁, p3₁, p2₁, p1₁])
      (regsPresent_cons (by simp [p10₁, p9₁, p8₁, p7₁, p6₁, p5₁, p4₁, p3₁, p2₁, p1₁, p0₁])
      (regsPresent_cons (by simp [p10₁, p9₁, p8₁, p7₁, p6₁, p5₁, p4₁, p3₁, p2₁, p1₁, p0₁, b10, a1z])
      (regsPresent_cons (by simp [p10₁, p9₁, p8₁, p7₁, p6₁, p5₁, p4₁, p3₁, p2₁, p1₁, p0₁, b10, a1z, a1y])
      (regsPresent_cons (by simp [p10₁, p9₁, p8₁, p7₁, p6₁, p5₁, p4₁, p3₁, p2₁, p1₁, p0₁, b10, a1z, a1y, a1x])
        (regsPresent_nil p10₁))))))))))))))
  -- Pure block 1 (92 stmts: CONST000..VAR26)
  obtain ⟨c₁, c₂, hMid1_1, hMid1_2, hcm1, hcm2, hAgC, hWantC, hKeepC⟩ :=
    stepStmts_checkPureBlockHas (sphHarmBwd_mid1_pure c cg sg bs cn on co os urs ucs) hPresP10 hAgP10
  have hCRowC : c₁.regs .int [bs] "coord_row_offset" = some cRowV := by
    rw [hKeepC "coord_row_offset" (by simp) .int [bs]]
    simp [p10₁, p9₁, p8₁, p7₁, p6₁, p5₁, p4₁, p3₁, p2₁, p1₁, p0₁, b10, a1z, a1y, a1x, mkA]
  -- Load `g_x`, `g_y`, `g_z`
  obtain ⟨vgx, hLgx1, hLgx2⟩ := sphHarm_load_off0 (reg := cg) (baseReg := "coord_row_offset")
    (dst := "g_x") (base := cBase) (numel := cn) hAgC hCRowC
    (fun j hlt => Or.inl ⟨Or.inr rfl, j, ⟨0, by decide⟩, hlt, by simp [cBase]⟩)
  let cx₁ := c₁.setReg "g_x" .real [bs] vgx; let cx₂ := c₂.setReg "g_x" .real [bs] vgx
  have hAgCx : cx₁.AgreeOn P cx₂ := hAgC.setReg _ _ _ _
  obtain ⟨vgy, hLgy1, hLgy2⟩ := sphHarm_load_offK (reg := cg) (baseReg := "coord_row_offset")
    (dst := "g_y") (k := 1) (base := cBase) (numel := cn) hAgCx (by simp [cx₁, hCRowC, cRowV])
    (fun j hlt => Or.inl ⟨Or.inr rfl, j, ⟨1, by decide⟩, hlt, by simp [cBase]⟩)
  let cy₁ := cx₁.setReg "g_y" .real [bs] vgy; let cy₂ := cx₂.setReg "g_y" .real [bs] vgy
  have hAgCy : cy₁.AgreeOn P cy₂ := hAgCx.setReg _ _ _ _
  obtain ⟨vgz, hLgz1, hLgz2⟩ := sphHarm_load_offK (reg := cg) (baseReg := "coord_row_offset")
    (dst := "g_z") (k := 2) (base := cBase) (numel := cn) hAgCy
    (by simp [cy₁, cx₁, hCRowC, cRowV]) (fun j hlt => Or.inl ⟨Or.inr rfl, j, ⟨2, by decide⟩, hlt, by simp [cBase]⟩)
  let d₁ := cy₁.setReg "g_z" .real [bs] vgz; let d₂ := cy₂.setReg "g_z" .real [bs] vgz
  have hAgD : d₁.AgreeOn P d₂ := hAgCy.setReg _ _ _ _
  let wantCList : List (TileDType × TileShape × RegName) :=
      [(.real, [bs], "VAR06"), (.real, [bs], "VAR07"), (.real, [bs], "VAR08"),
       (.real, [bs], "VAR15"), (.real, [bs], "VAR16"), (.real, [bs], "VAR17"),
       (.real, [bs], "VAR24"), (.real, [bs], "VAR25"), (.real, [bs], "VAR26"),
       (.real, [bs], "x"), (.real, [bs], "y"), (.real, [bs], "z"),
       (.real, [bs], "g_0"), (.real, [bs], "g_1"), (.real, [bs], "g_2"),
       (.real, [bs], "g_3"), (.real, [bs], "g_4"), (.real, [bs], "g_5"),
       (.real, [bs], "g_6"), (.real, [bs], "g_7"), (.real, [bs], "g_8"),
       (.real, [bs], "g_9"), (.real, [bs], "g_10")]
  have hPresD : RegsPresent
      ((.real, [bs], "g_z") :: (.real, [bs], "g_y") :: (.real, [bs], "g_x") :: wantCList) d₁ := by
    refine regsPresent_cons (by simp [d₁]) (regsPresent_cons (by simp [d₁, cy₁]) (regsPresent_cons (by simp [d₁, cy₁, cx₁])
      (regsPresent_of_all fun d' sh' n' hm => ?_)))
    have hne : n' ≠ "g_x" ∧ n' ≠ "g_y" ∧ n' ≠ "g_z" := by
      simp only [wantCList, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hm
      rcases hm with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ <;> decide
    simp [d₁, cy₁, cx₁, hne.1, hne.2.1, hne.2.2]
    exact hWantC d' sh' n' hm
  -- Pure block 2 (3 stmts: `g_x += ...`, `g_y += ...`, `g_z += ...`)
  obtain ⟨e₁, e₂, hMid2_1, hMid2_2, hem1, hem2, hAgE, hWantE, hKeepE⟩ :=
    stepStmts_checkPureBlockHas (sphHarmBwd_mid2_pure c cg sg bs cn on co os urs ucs) hPresD hAgD
  have hCRowE : e₁.regs .int [bs] "coord_row_offset" = some cRowV := by
    rw [hKeepE "coord_row_offset" (by simp) .int [bs]]; simp [d₁, cy₁, cx₁, hCRowC]
  -- 3 stores (`g_x`, `g_y`, `g_z`)
  obtain ⟨u0₁, u0₂, hs0₁, hs0₂, hw0₁, hw0₂, hr0, hAg0⟩ :=
    sphHarm_store_off0 (reg := cg) (baseReg := "coord_row_offset") (valReg := "g_x")
      (base := cBase) (numel := cn) (own := own) hAgE hCRowE (hWantE .real [bs] "g_x" (by simp))
      (fun j hlt => ⟨rfl, j, ⟨0, by decide⟩, hlt, by simp [cBase]⟩)
  obtain ⟨u1₁, u1₂, hs1₁, hs1₂, hw1₁, hw1₂, hr1, hAg1⟩ :=
    sphHarm_store_offK (k := 1) (reg := cg) (baseReg := "coord_row_offset") (valReg := "g_y")
      (base := cBase) (numel := cn) (own := own) hAg0 (by rw [hr0]; exact hCRowE)
      (by rw [hr0]; exact hWantE .real [bs] "g_y" (by simp))
      (fun j hlt => ⟨rfl, j, ⟨1, by decide⟩, hlt, rfl⟩)
  obtain ⟨F₁, F₂, hs2₁, hs2₂, hw2₁, hw2₂, _, hAgF⟩ :=
    sphHarm_store_offK (k := 2) (reg := cg) (baseReg := "coord_row_offset") (valReg := "g_z")
      (base := cBase) (numel := cn) (own := own) hAg1 (by rw [hr1, hr0]; exact hCRowE)
      (by rw [hr1, hr0]; exact hWantE .real [bs] "g_z" (by simp))
      (fun j hlt => ⟨rfl, j, ⟨2, by decide⟩, hlt, rfl⟩)
  -- Stitch all segments together
  have hSplitPre : kBody.take 21 =
      kBody.take 4 ++ (kBody.drop 4).take 3 ++ (kBody.drop 7).take 3 ++ (kBody.drop 10).take 11 := by
    have h1 := list_split3 (kBody.take 21) 10 21 (by decide)
    have h2 := list_split3 (kBody.take 10) 4 7 (by decide)
    simp only [List.take_take, List.drop_take] at h1 h2
    have h10 : min 10 21 = 10 := by decide
    have h4 : min 4 10 = 4 := by decide
    have h21 : kBody.take 21 = kBody.take 10 ++ (kBody.drop 10).take 11 := by
      simpa [h10] using h1
    have h10' : kBody.take 10 = kBody.take 4 ++ (kBody.drop 4).take 3 ++ (kBody.drop 7).take 3 := by
      simpa [h4, List.take_take, List.drop_take] using h2
    rw [h21, h10']
  have hSplitFull : kBody =
      kBody.take 21 ++ (kBody.drop 21).take 92 ++ (kBody.drop 113).take 3 ++
      (kBody.drop 116).take 3 ++ kBody.drop 119 :=
    list_split5 kBody 21 113 116 119 (by decide) (by decide) (by decide)
  have hPre21_1 : stepStmts (kBody.take 21) s₁ = some p10₁ := by
    rw [hSplitPre]
    refine stepStmts_append_some (stepStmts_append_some (stepStmts_append_some (hPre4 s₁ hp1) ?_) (hOff3 a1z (by simp [a1z, a1y, a1x, mkA]))) ?_
    · change stepStmts [_, _, _] (mkA s₁) = some a1z
      exact stepStmts_cons_of hLx1 (stepStmts_cons_of hLy1 (stepStmts_cons_of hLz1 (stepStmts_nil_some _)))
    · change stepStmts [_, _, _, _, _, _, _, _, _, _, _] b10 = some p10₁
      exact stepStmts_cons_of hg0₁ (stepStmts_cons_of hg1₁ (stepStmts_cons_of hg2₁
        (stepStmts_cons_of hg3₁ (stepStmts_cons_of hg4₁ (stepStmts_cons_of hg5₁
        (stepStmts_cons_of hg6₁ (stepStmts_cons_of hg7₁ (stepStmts_cons_of hg8₁
        (stepStmts_cons_of hg9₁ (stepStmts_cons_of hg10₁ (stepStmts_nil_some _)))))))))))
  have hPre21_2 : stepStmts (kBody.take 21) s₂ = some p10₂ := by
    rw [hSplitPre]
    refine stepStmts_append_some (stepStmts_append_some (stepStmts_append_some (hPre4 s₂ hp2) ?_) (hOff3 a2z (by simp [a2z, a2y, a2x, mkA]))) ?_
    · change stepStmts [_, _, _] (mkA s₂) = some a2z
      exact stepStmts_cons_of hLx2 (stepStmts_cons_of hLy2 (stepStmts_cons_of hLz2 (stepStmts_nil_some _)))
    · change stepStmts [_, _, _, _, _, _, _, _, _, _, _] b20 = some p10₂
      exact stepStmts_cons_of hg0₂ (stepStmts_cons_of hg1₂ (stepStmts_cons_of hg2₂
        (stepStmts_cons_of hg3₂ (stepStmts_cons_of hg4₂ (stepStmts_cons_of hg5₂
        (stepStmts_cons_of hg6₂ (stepStmts_cons_of hg7₂ (stepStmts_cons_of hg8₂
        (stepStmts_cons_of hg9₂ (stepStmts_cons_of hg10₂ (stepStmts_nil_some _)))))))))))
  have hLoadG1 : stepStmts ((kBody.drop 113).take 3) c₁ = some d₁ := by
    change stepStmts [_, _, _] c₁ = some d₁
    exact stepStmts_cons_of hLgx1 (stepStmts_cons_of hLgy1 (stepStmts_cons_of hLgz1 (stepStmts_nil_some _)))
  have hLoadG2 : stepStmts ((kBody.drop 113).take 3) c₂ = some d₂ := by
    change stepStmts [_, _, _] c₂ = some d₂
    exact stepStmts_cons_of hLgx2 (stepStmts_cons_of hLgy2 (stepStmts_cons_of hLgz2 (stepStmts_nil_some _)))
  have hStores1 : stepStmts (kBody.drop 119) e₁ = some F₁ := by
    change stepStmts [_, _, _] e₁ = some F₁
    exact stepStmts_cons_of hs0₁ (stepStmts_cons_of hs1₁ (stepStmts_cons_of hs2₁ (stepStmts_nil_some _)))
  have hStores2 : stepStmts (kBody.drop 119) e₂ = some F₂ := by
    change stepStmts [_, _, _] e₂ = some F₂
    exact stepStmts_cons_of hs0₂ (stepStmts_cons_of hs1₂ (stepStmts_cons_of hs2₂ (stepStmts_nil_some _)))
  have hExec1 : exec (backwardPastedKernel c cg sg bs cn on co os urs ucs).toAlgKernel s₁ = some F₁ := by
    change stepStmts kBody s₁ = some F₁
    rw [hSplitFull]
    exact stepStmts_append_some (stepStmts_append_some (stepStmts_append_some (stepStmts_append_some hPre21_1 hMid1_1) hLoadG1) hMid2_1) hStores1
  have hExec2 : exec (backwardPastedKernel c cg sg bs cn on co os urs ucs).toAlgKernel s₂ = some F₂ := by
    change stepStmts kBody s₂ = some F₂
    rw [hSplitFull]
    exact stepStmts_append_some (stepStmts_append_some (stepStmts_append_some (stepStmts_append_some hPre21_2 hMid1_2) hLoadG2) hMid2_2) hStores2
  refine ⟨F₁, F₂, hExec1, hExec2, ?_, ?_, ?_⟩
  · intro r o hnot
    calc s₁.mem r o = c₁.mem r o := (congrFun (congrFun hcm1 r) o).symm
      _ = e₁.mem r o := (congrFun (congrFun hem1 r) o).symm
      _ = u0₁.mem r o := hw0₁ r o hnot
      _ = u1₁.mem r o := hw1₁ r o hnot
      _ = F₁.mem r o := hw2₁ r o hnot
  · intro r o hnot
    calc s₂.mem r o = c₂.mem r o := (congrFun (congrFun hcm2 r) o).symm
      _ = e₂.mem r o := (congrFun (congrFun hem2 r) o).symm
      _ = u0₂.mem r o := hw0₂ r o hnot
      _ = u1₂.mem r o := hw1₂ r o hnot
      _ = F₂.mem r o := hw2₂ r o hnot
  · intro r o ⟨hr, j, ch, hlt, ho⟩
    fin_cases ch
    · exact hAgF.mem (Or.inl (Or.inl (Or.inr ⟨hr, j, hlt, ho⟩)))
    · exact hAgF.mem (Or.inl (Or.inr ⟨hr, j, hlt, ho⟩))
    · exact hAgF.mem (Or.inr ⟨hr, j, hlt, ho⟩)

/-- Row 1 (`fifth_order_sph_harmonics` backward): whole-grid structural contract on
`backwardPastedKernel` (unconditionally disjoint because `coord_stride = 3`). -/
theorem fifth_order_sph_harmonics_bwd_structural (coord_ptr coord_grad_ptr sph_grad_ptr : RegionName)
    (block_size coord_numel output_numel col_offset output_stride
      upstream_row_stride upstream_col_stride G : Nat) (s : BlockState) :
    GridStructural
      (backwardPastedKernel coord_ptr coord_grad_ptr sph_grad_ptr block_size coord_numel output_numel
        col_offset output_stride upstream_row_stride upstream_col_stride).toAlgKernel
      ⟨[G]⟩
      (fun idx => sphHarmBwdFoot coord_grad_ptr block_size coord_numel (idx.toPids 0))
      (fun idx => sphHarmBwdReadDom coord_ptr coord_grad_ptr sph_grad_ptr block_size coord_numel
        output_numel col_offset output_stride upstream_row_stride upstream_col_stride (idx.toPids 0))
      (sphHarmBwdAlloc coord_grad_ptr coord_numel) s := by
  refine GridStructural.ofProgram
    (fun idx => ProgramStructural.ofLockstep fun s₁ s₂ hAg hp _ _ _ =>
      sphHarmBwd_lockstep coord_ptr coord_grad_ptr sph_grad_ptr block_size coord_numel output_numel
        col_offset output_stride upstream_row_stride upstream_col_stride (idx.toPids 0) s₁ s₂ hAg
        (by simpa [BlockState.withGridIndex] using congrFun hp 0))
    (fun st idx F _ _ hE => writeWithin_ofLockstep
      (fun s₁ s₂ hAg hp _ _ _ =>
        sphHarmBwd_lockstep coord_ptr coord_grad_ptr sph_grad_ptr block_size coord_numel output_numel
          col_offset output_stride upstream_row_stride upstream_col_stride (idx.toPids 0) s₁ s₂ hAg
          (by simpa [BlockState.withGridIndex] using congrFun hp 0)) hE)
    (fun i₁ i₂ hne ⟨r, o⟩ ⟨_, j₁, c₁, _, ho₁⟩ ⟨_, j₂, c₂, _, ho₂⟩ => by
      have ⟨hrow, _⟩ := stride2_inj c₁.isLt c₂.isLt (ho₁.symm.trans ho₂)
      have ⟨hp, _⟩ := stride2_inj j₁.isLt j₂.isLt hrow
      exact hne (grid1_ext hp))
    (fun idx a ha => fifth_order_sph_harmonics_bwd_foot_inBounds coord_grad_ptr block_size coord_numel G idx a ha)

end FifthOrderSphHarmonicsRow

/-! ## Section 6 — Row 3: `fused_recurrent_retention`

Covers both `FusedRecurrentRetention.Surface.forwardKernel` (plus `Surface.forward`) and
`FusedRecurrentRetention.Surface.backwardKernel` (plus `Surface.backward`) across all
`USE_INITIAL_STATE`, `STORE_FINAL_STATE`, and `USE_FINAL_GRAD` flags. Both kernels read the
runtime real scalar register `"scale"` from the launch state. -/

section FusedRecurrentRetentionRow
open VeriTile.Bench.Repairs.FusedRecurrentRetention.Surface

/-- Exact `toAlgorithm?` projection for `fused_recurrent_retention` forward kernel. -/
theorem fused_recurrent_retention_fwd_toAlgorithm_ok
    (q k v o initial_state final_state : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV : Nat)
    (USE_INITIAL_STATE STORE_FINAL_STATE : Bool) :
    (forwardKernel q k v o initial_state final_state
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV
      USE_INITIAL_STATE STORE_FINAL_STATE).toAlgorithm? =
    Except.ok (forwardKernel q k v o initial_state final_state
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV
      USE_INITIAL_STATE STORE_FINAL_STATE).toAlgKernel := by
  dsimp [forwardKernel]

/-- Exact `toAlgorithm?` projection for `fused_recurrent_retention` backward kernel. -/
theorem fused_recurrent_retention_bwd_toAlgorithm_ok
    (q k v do_ dq dk dv initial_state d_final_state : RegionName)
    (s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV : Nat)
    (USE_INITIAL_STATE USE_FINAL_GRAD : Bool) :
    (backwardKernel q k v do_ dq dk dv initial_state d_final_state
      s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV
      USE_INITIAL_STATE USE_FINAL_GRAD).toAlgorithm? =
    Except.ok (backwardKernel q k v do_ dq dk dv initial_state d_final_state
      s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV
      USE_INITIAL_STATE USE_FINAL_GRAD).toAlgKernel := by
  dsimp [backwardKernel]

/-- Active write footprint of program `(i_v, i_k, i_bh)` in `fused_recurrent_retention` forward. -/
def retentionFwdFoot (o final_state : RegionName)
    (s_vo_h B H T BK BV DK DV : Nat) (STORE_FINAL_STATE : Bool)
    (i_v i_k i_bh : Nat) : WriteFootprint :=
  fun a =>
    (a.1 = o ∧ ∃ t : Fin T, ∃ j : Fin BV, i_v * BV + j.val < DV ∧
      a.2 = (i_bh + i_k * B * H) * s_vo_h + i_v * BV + j.val + t.val * DV) ∨
    (STORE_FINAL_STATE = Bool.true ∧ a.1 = final_state ∧
      ∃ jv : Fin BV, ∃ jk : Fin BK, i_k * BK + jk.val < DK ∧ i_v * BV + jv.val < DV ∧
      a.2 = i_bh * DK * DV + (i_k * BK + jk.val) * DV + (i_v * BV + jv.val))

/-- Tight per-program read domain of `fused_recurrent_retention` forward. -/
def retentionFwdReadDom (q k v initial_state : RegionName)
    (s_qk_h s_vo_h T BK BV DK DV : Nat) (USE_INITIAL_STATE : Bool)
    (i_v i_k i_bh : Nat) : WriteFootprint :=
  fun a =>
    (((a.1 = q ∨ a.1 = k) ∧ ∃ t : Fin T, ∃ j : Fin BK, i_k * BK + j.val < DK ∧
        a.2 = i_bh * s_qk_h + i_k * BK + j.val + t.val * DK) ∨
     (a.1 = v ∧ ∃ t : Fin T, ∃ j : Fin BV, i_v * BV + j.val < DV ∧
        a.2 = i_bh * s_vo_h + i_v * BV + j.val + t.val * DV)) ∨
    (USE_INITIAL_STATE = Bool.true ∧ a.1 = initial_state ∧
      ∃ jv : Fin BV, ∃ jk : Fin BK, i_k * BK + jk.val < DK ∧ i_v * BV + jv.val < DV ∧
      a.2 = i_bh * DK * DV + (i_k * BK + jk.val) * DV + (i_v * BV + jv.val))

/-- Wrapper allocation extents for `fused_recurrent_retention` forward:
`o` has extent `NK * (B * H) * s_vo_h` and `final_state` has extent `B * H * DK * DV`. -/
def retentionFwdAlloc (o final_state : RegionName)
    (NK B H s_vo_h DK DV : Nat) : RegionName → Nat :=
  fun r => if r = o then NK * (B * H) * s_vo_h else if r = final_state then B * H * DK * DV else 0

/-- Row 3 (`fused_recurrent_retention` forward): every written cell lies strictly below the
wrapper-allocated extent of `o` or `final_state`. -/
theorem fused_recurrent_retention_fwd_foot_inBounds (o final_state : RegionName)
    (s_vo_h B H T BK BV DK DV NV NK GBH : Nat) (STORE_FINAL_STATE : Bool)
    (hBH : GBH ≤ B * H) (hSvo : T * DV ≤ s_vo_h)
    (hOut : STORE_FINAL_STATE = Bool.true → o ≠ final_state)
    (idx : GridIndex ⟨[NV, NK, GBH]⟩) (a : MemCellAddr)
    (ha : retentionFwdFoot o final_state s_vo_h B H T BK BV DK DV STORE_FINAL_STATE
      (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    a.2 < retentionFwdAlloc o final_state NK B H s_vo_h DK DV a.1 := by
  have hik : idx.toPids 1 < NK := grid3_pid1_lt idx
  have hibh : idx.toPids 2 < B * H := Nat.lt_of_lt_of_le (grid3_pid2_lt idx) hBH
  rcases ha with ⟨hr, t, j, hlt, ho⟩ | ⟨hS, hr, jv, jk, hjk, hjv, ho⟩
  · simp only [retentionFwdAlloc, hr, ↓reduceIte, ho]
    have hHead : idx.toPids 1 * (B * H) + idx.toPids 2 < NK * (B * H) :=
      linear2_lt hik hibh (Nat.le_refl _)
    have hInner : t.val * DV + (idx.toPids 0 * BV + j.val) < s_vo_h :=
      linear2_lt t.isLt hlt hSvo
    have hTot := linear2_lt hHead hInner (Nat.le_refl _)
    have hmul : (idx.toPids 1 * (B * H) + idx.toPids 2) * s_vo_h =
        (idx.toPids 2 + idx.toPids 1 * B * H) * s_vo_h := by ring
    omega
  · have hne : final_state ≠ o := (hOut hS).symm
    simp only [retentionFwdAlloc, hr, hne, ↓reduceIte, ho]
    have hStep : idx.toPids 2 * DK + (idx.toPids 1 * BK + jk.val) < B * H * DK :=
      linear2_lt hibh hjk (Nat.le_refl _)
    have hTot := linear2_lt hStep hjv (Nat.le_refl _)
    nlinarith

private theorem retentionFwd_mid_pure (BK BV : Nat) :
    checkPureBlockHas ["i_bh", "i_k", "i_v", "b_b", "p_q", "p_k", "p_v", "p_o",
        "mask_bk", "mask_bv", "mask_kv", "scale"]
      [(.real, [BV, BK], "h"), (.real, [BV], "_o")]
      [(.real, [BK], "_q"), (.real, [BV], "_v"), (.real, [BK], "_k"),
       (.real, [BV, BK], "h"), (.real, [], "b_b")]
      [.assign .real [BV, BK] "h"
        (.add .real Broadcast.nil.consSame.consSame
          (.mul .real .scalarL (.ref .real [] "b_b") (.ref .real [BV, BK] "h"))
          (.mul .real Broadcast.nil.consR.consL (.expandDim 0 (.ref .real [BK] "_k"))
            (.expandDim 1 (.ref .real [BV] "_v")))),
       .assign .real [BV, BK] "_o"
        (.mul .real Broadcast.nil.consSame.consR (.ref .real [BV, BK] "h")
          (.expandDim 0 (.ref .real [BK] "_q"))),
       .assign .real [BV] "_o" (.reduceSum 1 Bool.false (.ref .real [BV, BK] "_o"))] =
    Bool.true := by
  simp [checkPureBlockHas, checkPureBlock, opPureSafe, envLookup]

set_option maxHeartbeats 6000000 in
private theorem retentionFwd_lockstep (q k v o initial_state final_state : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV : Nat)
    (USE_INITIAL_STATE STORE_FINAL_STATE : Bool) (hH : 0 < H)
    (i_v i_k i_bh : Nat) (s₁ s₂ : BlockState)
    (hScale : (s₁.regs .real [] "scale").isSome = Bool.true)
    (hAg : s₁.AgreeOn (fun r off => retentionFwdReadDom q k v initial_state s_qk_h s_vo_h T BK BV DK DV
      USE_INITIAL_STATE i_v i_k i_bh (r, off)) s₂)
    (hp0 : s₁.pids 0 = i_v) (hp1 : s₁.pids 1 = i_k) (hp2 : s₁.pids 2 = i_bh) :
    ∃ F₁ F₂,
      exec (forwardKernel q k v o initial_state final_state
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV
        USE_INITIAL_STATE STORE_FINAL_STATE).toAlgKernel s₁ = some F₁ ∧
      exec (forwardKernel q k v o initial_state final_state
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV
        USE_INITIAL_STATE STORE_FINAL_STATE).toAlgKernel s₂ = some F₂ ∧
      BlockState.WriteWithin (retentionFwdFoot o final_state s_vo_h B H T BK BV DK DV STORE_FINAL_STATE i_v i_k i_bh) s₁ F₁ ∧
      BlockState.WriteWithin (retentionFwdFoot o final_state s_vo_h B H T BK BV DK DV STORE_FINAL_STATE i_v i_k i_bh) s₂ F₂ ∧
      ∀ r off, retentionFwdFoot o final_state s_vo_h B H T BK BV DK DV STORE_FINAL_STATE i_v i_k i_bh (r, off) →
        F₁.mem r off = F₂.mem r off := by
  have hp0₂ : s₂.pids 0 = i_v := by rw [← hAg.pids, hp0]
  have hp1₂ : s₂.pids 1 = i_k := by rw [← hAg.pids, hp1]
  have hp2₂ : s₂.pids 2 = i_bh := by rw [← hAg.pids, hp2]
  obtain ⟨scV, hSc1⟩ := Option.isSome_iff_exists.mp hScale
  let P : RegionName → Nat → Prop :=
    fun r off => retentionFwdReadDom q k v initial_state s_qk_h s_vo_h T BK BV DK DV
      USE_INITIAL_STATE i_v i_k i_bh (r, off)
  let own : WriteFootprint :=
    retentionFwdFoot o final_state s_vo_h B H T BK BV DK DV STORE_FINAL_STATE i_v i_k i_bh
  let kBody := (forwardKernel q k v o initial_state final_state
    s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV
    USE_INITIAL_STATE STORE_FINAL_STATE).toAlgKernel.body
  let ihVal : Nat := i_bh % H
  let bbV : Tile .real [] :=
    Tile.bop NumericDType.real.sub .nil (Tile.scalar (some 1))
      (Tile.uop WithBot.realExp2
        (Tile.bop NumericDType.real.sub .nil (Tile.scalar (some (-5)))
          (Tile.bop NumericDType.real.mul .nil (Tile.natToReal (Tile.scalar ihVal)) (Tile.scalar (some 1.0)))))
  let pqAt (t : Nat) : Tile .ptr [BK] := ⟨fun i => (q, i_bh * s_qk_h + i_k * BK + i.1.val + t * DK)⟩
  let pkAt (t : Nat) : Tile .ptr [BK] := ⟨fun i => (k, i_bh * s_qk_h + i_k * BK + i.1.val + t * DK)⟩
  let pvAt (t : Nat) : Tile .ptr [BV] := ⟨fun i => (v, i_bh * s_vo_h + i_v * BV + i.1.val + t * DV)⟩
  let poAt (t : Nat) : Tile .ptr [BV] := ⟨fun i => (o, (i_bh + i_k * B * H) * s_vo_h + i_v * BV + i.1.val + t * DV)⟩
  let mkBK : Tile .bool [BK] := ⟨fun i => decide (i_k * BK + i.1.val < DK)⟩
  let mkBV : Tile .bool [BV] := ⟨fun i => decide (i_v * BV + i.1.val < DV)⟩
  let mkKV : Tile .bool [BV, BK] := ⟨fun i => decide (i_k * BK + i.2.1.val < DK) && decide (i_v * BV + i.1.val < DV)⟩
  let zKV : Tile .real [BV, BK] := ⟨fun _ => some 0⟩
  let zK : Tile .real [BK] := ⟨fun _ => some 0⟩
  let zV : Tile .real [BV] := ⟨fun _ => some 0⟩
  let pState (reg : RegionName) : Tile .ptr [BV, BK] :=
    ⟨fun i => (reg, i_bh * DK * DV + (i_k * BK + i.2.1.val) * DV + (i_v * BV + i.1.val))⟩
  let prep (s : BlockState) : BlockState :=
    s |>.setReg "i_v" .nat [] (Tile.scalar i_v)
      |>.setReg "i_k" .nat [] (Tile.scalar i_k)
      |>.setReg "i_bh" .nat [] (Tile.scalar i_bh)
      |>.setReg "i_h" .nat [] (Tile.scalar ihVal)
      |>.setReg "b_b" .real [] bbV
      |>.setReg "p_q" .ptr [BK] (pqAt 0)
      |>.setReg "p_k" .ptr [BK] (pkAt 0)
      |>.setReg "p_v" .ptr [BV] (pvAt 0)
      |>.setReg "p_o" .ptr [BV] (poAt 0)
      |>.setReg "mask_bk" .bool [BK] mkBK
      |>.setReg "mask_bv" .bool [BV] mkBV
      |>.setReg "mask_kv" .bool [BV, BK] mkKV
      |>.setReg "h" .real [BV, BK] zKV
  have hPre11 : ∀ s : BlockState, s.pids 0 = i_v → s.pids 1 = i_k → s.pids 2 = i_bh →
      stepStmts (kBody.take 11) s = some (prep s) := by
    intro s h0 h1 h2
    have hHne : H ≠ 0 := Nat.ne_of_gt hH
    change stepStmts [_, _, _, _, _, _, _, _, _, _, _] s = some (prep s)
    rw [stepStmts_cons_some (by
      rw [stepStmt_ifThen_true (by simp [evalOp])]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar i_v) (by simp [evalOp, h0]))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar i_k) (by simp [evalOp, h1]))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar i_bh) (by simp [evalOp, h2]))]
      exact stepStmts_nil_some _)]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar ihVal) (by
      simp [evalOp, Tile.bop, Tile.cop, IntegralDType.mod, ComparableDType.ne,
        Broadcast.leftIndex, Broadcast.rightIndex, TileShape.allIndices, hHne, ihVal]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := bbV) (by simp [evalOp, bbV]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := pqAt 0) (by
      simp [evalOp, Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [pqAt]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := pkAt 0) (by
      simp [evalOp, Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [pkAt]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := pvAt 0) (by
      simp [evalOp, Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [pvAt]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := poAt 0) (by
      simp [evalOp, Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [poAt]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := mkBK) (by
      simp [evalOp, Tile.bop, Tile.cop, NumericDType.mul, NumericDType.add, ComparableDType.lt,
        Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := mkBV) (by
      simp [evalOp, Tile.bop, Tile.cop, NumericDType.mul, NumericDType.add, ComparableDType.lt,
        Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := mkKV) (by
      have hmbkS : (((((((((((s.setReg "i_v" .nat [] (Tile.scalar i_v)).setReg "i_k" .nat [] (Tile.scalar i_k)).setReg "i_bh" .nat [] (Tile.scalar i_bh)).setReg "i_h" .nat [] (Tile.scalar ihVal)).setReg "b_b" .real [] bbV).setReg "p_q" .ptr [BK] (pqAt 0)).setReg "p_k" .ptr [BK] (pkAt 0)).setReg "p_v" .ptr [BV] (pvAt 0)).setReg "p_o" .ptr [BV] (poAt 0)).setReg "mask_bk" .bool [BK] mkBK).setReg "mask_bv" .bool [BV] mkBV).regs .bool [BK] "mask_bk" = some mkBK := by simp
      simp only [evalOp, evalOp_expandDim_zero, evalOp_expandDim_one, evalOp_expandDim_ofNat0,
        evalOp_expandDim_ofNat1, hmbkS, Bind.bind, Option.bind, pure, Pure.pure,
        BlockState.setReg_same, Option.some.injEq]
      apply tile_ext; intro i
      simp [Tile.bop, Tile.expandDim, dropInsertedIndex_mk0, dropInsertedIndex_mk1,
        dropInsertedIndex_ofNat0, dropInsertedIndex_ofNat1,
        Broadcast.leftIndex, Broadcast.rightIndex, mkBK, mkBV, mkKV]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := zKV) (by simp [evalOp]; rfl))]
    exact stepStmts_nil_some (prep s)
  have hAgP : (prep s₁).AgreeOn P (prep s₂) :=
    hAg |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
        |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
        |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
        |>.setReg _ _ _ _
  have hPStateEval : ∀ (reg : RegionName) (s : BlockState),
      s.regs .nat [] "i_bh" = some (Tile.scalar i_bh) →
      s.regs .nat [] "i_k" = some (Tile.scalar i_k) →
      s.regs .nat [] "i_v" = some (Tile.scalar i_v) →
      evalOp (.ptrAdd .scalarL (.ptrBase reg)
        (.add .nat Broadcast.nil.consR.consL
          (.add .nat .scalarL
            (.mul .nat .nil (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat DK)) (.constNat DV))
            (.mul .nat .scalarR
              (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_k") (.constNat BK))
                (.expandDim ⟨0, by simp⟩ (.arange BK)))
              (.constNat DV)))
          (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_v") (.constNat BV))
            (.expandDim ⟨1, by simp⟩ (.arange BV))))) s = some (pState reg) := by
    intro reg s hibh hik hiv
    simp only [evalOp, hibh, hik, hiv, Bind.bind, Option.bind, pure, Pure.pure]
    rw [evalOp_expandDim_arange_mk0, evalOp_expandDim_arange_mk1]
    simp only [Option.bind, Option.some.injEq]
    apply tile_ext; intro i
    simp [Tile.bop, Tile.ptrAdd, Tile.expandDim, Tile.vec, dropInsertedIndex_mk0,
      dropInsertedIndex_mk1, dropInsertedIndex_ofNat0, dropInsertedIndex_ofNat1,
      NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, pState]
  -- Optional initial state load (stmt 11)
  have hInitStep : ∃ h0 t₁ t₂,
      stepStmts ((kBody.drop 11).take 1) (prep s₁) = some t₁ ∧
      stepStmts ((kBody.drop 11).take 1) (prep s₂) = some t₂ ∧
      t₁.mem = s₁.mem ∧ t₂.mem = s₂.mem ∧ t₁.AgreeOn P t₂ ∧
      t₁.regs .nat [] "i_bh" = some (Tile.scalar i_bh) ∧
      t₁.regs .nat [] "i_k" = some (Tile.scalar i_k) ∧
      t₁.regs .nat [] "i_v" = some (Tile.scalar i_v) ∧
      t₁.regs .real [] "b_b" = some bbV ∧
      t₁.regs .real [] "scale" = some scV ∧
      t₁.regs .ptr [BK] "p_q" = some (pqAt 0) ∧
      t₁.regs .ptr [BK] "p_k" = some (pkAt 0) ∧
      t₁.regs .ptr [BV] "p_v" = some (pvAt 0) ∧
      t₁.regs .ptr [BV] "p_o" = some (poAt 0) ∧
      t₁.regs .bool [BK] "mask_bk" = some mkBK ∧
      t₁.regs .bool [BV] "mask_bv" = some mkBV ∧
      t₁.regs .bool [BV, BK] "mask_kv" = some mkKV ∧
      t₁.regs .real [BV, BK] "h" = some h0 := by
    cases hU : USE_INITIAL_STATE
    · refine ⟨zKV, prep s₁, prep s₂,
        by change stepStmts [_] _ = _; rw [stepStmts_cons_some (stepStmt_ifThen_false (by simp [evalOp, hU]))]; exact stepStmts_nil_some _,
        by change stepStmts [_] _ = _; rw [stepStmts_cons_some (stepStmt_ifThen_false (by simp [evalOp, hU]))]; exact stepStmts_nil_some _,
        rfl, rfl, hAgP, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
        simp [prep, hSc1]
    · let p1 := (prep s₁).setReg "p_init_s" .ptr [BV, BK] (pState initial_state)
      let p2 := (prep s₂).setReg "p_init_s" .ptr [BV, BK] (pState initial_state)
      obtain ⟨vi, hL1, hL2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BV, BK])
        (ptr := .ref .ptr [BV, BK] "p_init_s") (m := .ref .bool [BV, BK] "mask_kv")
        (oth := .broadcast (.const 0) [BV, BK]) (pad := .zero)
        (s₁ := p1) (s₂ := p2) (pv := pState initial_state) (mv := mkKV) (ov := zKV)
        (by simp [p1, evalOp]) (by simp [p2, evalOp])
        (by simp [p1, prep, evalOp]) (by simp [p2, prep, evalOp])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have ⟨hk, hv⟩ : i_k * BK + i.2.1.val < DK ∧ i_v * BV + i.1.val < DV := by
            simpa [mkKV, Bool.and_eq_true, decide_eq_true_eq] using hi
          exact hAgP.mem (Or.inr ⟨hU, rfl, i.1, i.2.1, hk, hv, rfl⟩))
      let h0 : Tile .real [BV, BK] := Tile.bop NumericDType.real.add Broadcast.nil.consSame.consSame zKV
        ⟨fun i => FloatDType.cast .real .real (vi.data i)⟩
      let t₁ := p1.setReg "h" .real [BV, BK] h0
      let t₂ := p2.setReg "h" .real [BV, BK] h0
      refine ⟨h0, t₁, t₂, ?_, ?_, rfl, rfl, (hAgP.setReg _ _ _ _).setReg _ _ _ _,
        ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · change stepStmts [_] _ = _
        rw [stepStmts_cons_some (by
          rw [stepStmt_ifThen_true (by simp [evalOp, hU])]
          exact stepStmts_cons_of (stepStmt_assign_some (hPStateEval initial_state (prep s₁) (by simp [prep]) (by simp [prep]) (by simp [prep])))
            (stepStmts_cons_of (stepStmt_assign_some (v := h0)
              (evalOp_add_of (evalOp_ref_of (by simp [p1, prep])) (evalOp_castFloat_of hL1)))
              (stepStmts_nil_some t₁)))]
        exact stepStmts_nil_some t₁
      · change stepStmts [_] _ = _
        rw [stepStmts_cons_some (by
          rw [stepStmt_ifThen_true (by simp [evalOp, hU])]
          exact stepStmts_cons_of (stepStmt_assign_some (hPStateEval initial_state (prep s₂) (by simp [prep]) (by simp [prep]) (by simp [prep])))
            (stepStmts_cons_of (stepStmt_assign_some (v := h0)
              (evalOp_add_of (evalOp_ref_of (by simp [p2, prep])) (evalOp_castFloat_of hL2)))
              (stepStmts_nil_some t₂)))]
        exact stepStmts_nil_some t₂
      all_goals simp [t₁, p1, prep, hSc1]
  obtain ⟨h0, t₁, t₂, hI1, hI2, htm1, htm2, hAgT, hTibh, hTik, hTiv, hTbb, hTsc,
    hTpq, hTpk, hTpv, hTpo, hTmbk, hTmbv, hTmkv, hTh⟩ := hInitStep
  -- Time loop (stmt 12)
  let loopBody : List Stmt :=
    [.assign .real [BK] "__veritile_load_0" (.load .real (.ptr (.ref .ptr [BK] "p_k")) (.maskOther (.ref .bool [BK] "mask_bk") (.broadcast (.const 0) [BK]))),
     .assign .real [BK] "_k" (.castFloat .real .real (.ref .real [BK] "__veritile_load_0")),
     .assign .real [BV] "__veritile_load_1" (.load .real (.ptr (.ref .ptr [BV] "p_v")) (.maskOther (.ref .bool [BV] "mask_bv") (.broadcast (.const 0) [BV]))),
     .assign .real [BV] "_v" (.castFloat .real .real (.ref .real [BV] "__veritile_load_1")),
     .assign .real [BK] "__veritile_load_2" (.load .real (.ptr (.ref .ptr [BK] "p_q")) (.maskOther (.ref .bool [BK] "mask_bk") (.broadcast (.const 0) [BK]))),
     .assign .real [BK] "_q" (.mul .real .scalarR (.castFloat .real .real (.ref .real [BK] "__veritile_load_2")) (.ref .real [] "scale")),
     .assign .real [BV, BK] "h" (.add .real Broadcast.nil.consSame.consSame (.mul .real .scalarL (.ref .real [] "b_b") (.ref .real [BV, BK] "h")) (.mul .real Broadcast.nil.consR.consL (.expandDim 0 (.ref .real [BK] "_k")) (.expandDim 1 (.ref .real [BV] "_v")))),
     .assign .real [BV, BK] "_o" (.mul .real Broadcast.nil.consSame.consR (.ref .real [BV, BK] "h") (.expandDim 0 (.ref .real [BK] "_q"))),
     .assign .real [BV] "_o" (.reduceSum 1 Bool.false (.ref .real [BV, BK] "_o")),
     .store .real [BV] (.ptr (.ref .ptr [BV] "p_o")) (.castFloat .real .real (.ref .real [BV] "_o")) (.mask (.ref .bool [BV] "mask_bv")),
     .assign .ptr [BK] "p_q" (.ptrAdd .scalarR (.ref .ptr [BK] "p_q") (.constNat DK)),
     .assign .ptr [BK] "p_k" (.ptrAdd .scalarR (.ref .ptr [BK] "p_k") (.constNat DK)),
     .assign .ptr [BV] "p_o" (.ptrAdd .scalarR (.ref .ptr [BV] "p_o") (.constNat DV)),
     .assign .ptr [BV] "p_v" (.ptrAdd .scalarR (.ref .ptr [BV] "p_v") (.constNat DV))]
  have hLoop : ∀ (rem cur : Nat), cur + rem = T →
      ∀ (u₁ u₂ : BlockState) (bh : Tile .real [BV, BK]) (Q : RegionName → Nat → Prop),
        (∀ r off, P r off → Q r off) → u₁.AgreeOn Q u₂ →
        u₁.regs .nat [] "i_bh" = some (Tile.scalar i_bh) →
        u₁.regs .nat [] "i_k" = some (Tile.scalar i_k) →
        u₁.regs .nat [] "i_v" = some (Tile.scalar i_v) →
        u₁.regs .real [] "b_b" = some bbV →
        u₁.regs .real [] "scale" = some scV →
        u₁.regs .ptr [BK] "p_q" = some (pqAt cur) →
        u₁.regs .ptr [BK] "p_k" = some (pkAt cur) →
        u₁.regs .ptr [BV] "p_v" = some (pvAt cur) →
        u₁.regs .ptr [BV] "p_o" = some (poAt cur) →
        u₁.regs .bool [BK] "mask_bk" = some mkBK →
        u₁.regs .bool [BV] "mask_bv" = some mkBV →
        u₁.regs .bool [BV, BK] "mask_kv" = some mkKV →
        u₁.regs .real [BV, BK] "h" = some bh →
        ∃ bh' v₁ v₂,
          stepForRangeAux "_" cur T 1 loopBody u₁ = some v₁ ∧
          stepForRangeAux "_" cur T 1 loopBody u₂ = some v₂ ∧
          BlockState.WriteWithin own u₁ v₁ ∧
          BlockState.WriteWithin own u₂ v₂ ∧
          v₁.AgreeOn (fun r off => Q r off ∨
            (r = o ∧ ∃ t : Fin T, cur ≤ t.val ∧ ∃ j : Fin BV, i_v * BV + j.val < DV ∧
              off = (i_bh + i_k * B * H) * s_vo_h + i_v * BV + j.val + t.val * DV)) v₂ ∧
          v₁.regs .nat [] "i_bh" = some (Tile.scalar i_bh) ∧
          v₁.regs .nat [] "i_k" = some (Tile.scalar i_k) ∧
          v₁.regs .nat [] "i_v" = some (Tile.scalar i_v) ∧
          v₁.regs .bool [BV, BK] "mask_kv" = some mkKV ∧
          v₁.regs .real [BV, BK] "h" = some bh' := by
    intro rem
    induction rem with
    | zero =>
      intro cur hcur u₁ u₂ bh Q _ hAgU hibh hik hiv _ _ _ _ _ _ _ _ hmkv hbh
      refine ⟨bh, u₁, u₂, stepForRangeAux_ge (by omega) (by omega), stepForRangeAux_ge (by omega) (by omega),
        fun _ _ _ => rfl, fun _ _ _ => rfl,
        agreeOn_mono hAgU (fun r off h => by rcases h with hQ | ⟨_, t, hle, _⟩; exact hQ; exfalso; omega),
        hibh, hik, hiv, hmkv, hbh⟩
    | succ rem ih =>
      intro cur hcur u₁ u₂ bh Q hPQ hAgU hibh hik hiv hbb hsc hpq hpk hpv hpo hmbk hmbv hmkv hbh
      have hlt : cur < T := by omega
      let a₁ := u₁.setReg "_" .nat [] (Tile.scalar cur)
      let a₂ := u₂.setReg "_" .nat [] (Tile.scalar cur)
      have hAgA : a₁.AgreeOn Q a₂ := hAgU.setReg _ _ _ _
      obtain ⟨vkRaw, hLk1, hLk2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BK])
        (ptr := .ref .ptr [BK] "p_k") (m := .ref .bool [BK] "mask_bk")
        (oth := .broadcast (.const 0) [BK]) (pad := .zero)
        (s₁ := a₁) (s₂ := a₂) (pv := pkAt cur) (mv := mkBK) (ov := zK)
        (by simp [a₁, evalOp, hpk]) (by simp [a₂, evalOp, ← hAgU.regs, hpk])
        (by simp [a₁, evalOp, hmbk]) (by simp [a₂, evalOp, ← hAgU.regs, hmbk])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have hj : i_k * BK + i.1.val < DK := by simpa [mkBK, decide_eq_true_eq] using hi
          exact hAgA.mem (hPQ _ _ (Or.inl (Or.inl ⟨Or.inr rfl, ⟨cur, hlt⟩, i.1, hj, rfl⟩))))
      let vk : Tile .real [BK] := ⟨fun i => FloatDType.cast .real .real (vkRaw.data i)⟩
      let b₁ := (a₁.setReg "__veritile_load_0" .real [BK] vkRaw).setReg "_k" .real [BK] vk
      let b₂ := (a₂.setReg "__veritile_load_0" .real [BK] vkRaw).setReg "_k" .real [BK] vk
      have hAgB : b₁.AgreeOn Q b₂ := (hAgA.setReg _ _ _ _).setReg _ _ _ _
      obtain ⟨vvRaw, hLv1, hLv2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BV])
        (ptr := .ref .ptr [BV] "p_v") (m := .ref .bool [BV] "mask_bv")
        (oth := .broadcast (.const 0) [BV]) (pad := .zero)
        (s₁ := b₁) (s₂ := b₂) (pv := pvAt cur) (mv := mkBV) (ov := zV)
        (by simp [b₁, a₁, evalOp, hpv]) (by simp [b₂, a₂, evalOp, ← hAgU.regs, hpv])
        (by simp [b₁, a₁, evalOp, hmbv]) (by simp [b₂, a₂, evalOp, ← hAgU.regs, hmbv])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have hj : i_v * BV + i.1.val < DV := by simpa [mkBV, decide_eq_true_eq] using hi
          exact hAgB.mem (hPQ _ _ (Or.inl (Or.inr ⟨rfl, ⟨cur, hlt⟩, i.1, hj, rfl⟩))))
      let vv : Tile .real [BV] := ⟨fun i => FloatDType.cast .real .real (vvRaw.data i)⟩
      let c₁ := (b₁.setReg "__veritile_load_1" .real [BV] vvRaw).setReg "_v" .real [BV] vv
      let c₂ := (b₂.setReg "__veritile_load_1" .real [BV] vvRaw).setReg "_v" .real [BV] vv
      have hAgC : c₁.AgreeOn Q c₂ := (hAgB.setReg _ _ _ _).setReg _ _ _ _
      obtain ⟨vqRaw, hLq1, hLq2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BK])
        (ptr := .ref .ptr [BK] "p_q") (m := .ref .bool [BK] "mask_bk")
        (oth := .broadcast (.const 0) [BK]) (pad := .zero)
        (s₁ := c₁) (s₂ := c₂) (pv := pqAt cur) (mv := mkBK) (ov := zK)
        (by simp [c₁, b₁, a₁, evalOp, hpq]) (by simp [c₂, b₂, a₂, evalOp, ← hAgU.regs, hpq])
        (by simp [c₁, b₁, a₁, evalOp, hmbk]) (by simp [c₂, b₂, a₂, evalOp, ← hAgU.regs, hmbk])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have hj : i_k * BK + i.1.val < DK := by simpa [mkBK, decide_eq_true_eq] using hi
          exact hAgC.mem (hPQ _ _ (Or.inl (Or.inl ⟨Or.inl rfl, ⟨cur, hlt⟩, i.1, hj, rfl⟩))))
      let vq : Tile .real [BK] := Tile.bop NumericDType.real.mul .scalarR
        ⟨fun i => FloatDType.cast .real .real (vqRaw.data i)⟩ scV
      let d₁ := (c₁.setReg "__veritile_load_2" .real [BK] vqRaw).setReg "_q" .real [BK] vq
      let d₂ := (c₂.setReg "__veritile_load_2" .real [BK] vqRaw).setReg "_q" .real [BK] vq
      have hAgD : d₁.AgreeOn Q d₂ := (hAgC.setReg _ _ _ _).setReg _ _ _ _
      have hPresD : RegsPresent
          [(.real, [BK], "_q"), (.real, [BV], "_v"), (.real, [BK], "_k"),
           (.real, [BV, BK], "h"), (.real, [], "b_b")] d₁ :=
        regsPresent_cons (by simp [d₁]) (regsPresent_cons (by simp [d₁, c₁])
          (regsPresent_cons (by simp [d₁, c₁, b₁]) (regsPresent_cons (by simp [d₁, c₁, b₁, a₁, hbh])
            (regsPresent_cons (by simp [d₁, c₁, b₁, a₁, hbb]) (regsPresent_nil d₁)))))
      obtain ⟨m₁, m₂, hMid1, hMid2, hmm1, hmm2, hAgM, hWantM, hKeepM⟩ :=
        stepStmts_checkPureBlockHas (retentionFwd_mid_pure BK BV) hPresD hAgD
      obtain ⟨bhNext, hBhM⟩ := Option.isSome_iff_exists.mp (hWantM .real [BV, BK] "h" (by simp))
      obtain ⟨voM, hVoM⟩ := Option.isSome_iff_exists.mp (hWantM .real [BV] "_o" (by simp))
      have hpoM : m₁.regs .ptr [BV] "p_o" = some (poAt cur) := by
        rw [hKeepM "p_o" (by simp)]; simp [d₁, c₁, b₁, a₁, hpo]
      have hmbvM : m₁.regs .bool [BV] "mask_bv" = some mkBV := by
        rw [hKeepM "mask_bv" (by simp)]; simp [d₁, c₁, b₁, a₁, hmbv]
      obtain ⟨w₁, w₂, hSt1, hSt2, hW1, hW2, hRegsW, hAgW⟩ := stepStmt_store_ptr_mask_agree (dt := .real) (sh := [BV])
        (ptr := .ref .ptr [BV] "p_o") (val := .castFloat .real .real (.ref .real [BV] "_o"))
        (m := .ref .bool [BV] "mask_bv") (s₁ := m₁) (s₂ := m₂)
        (pv := poAt cur) (vv := ⟨fun i => FloatDType.cast .real .real (voM.data i)⟩) (mv := mkBV)
        (own := own) hAgM
        (evalOp_castFloat_of (evalOp_ref_of hVoM))
        (evalOp_castFloat_of (evalOp_ref_of (by rw [← hAgM.regs]; exact hVoM)))
        (evalOp_ref_of hmbvM) (evalOp_ref_of (by rw [← hAgM.regs]; exact hmbvM))
        (evalOp_ref_of hpoM) (evalOp_ref_of (by rw [← hAgM.regs]; exact hpoM))
        (fun i hi => by
          have hj : i_v * BV + i.1.val < DV := by simpa [mkBV, decide_eq_true_eq] using hi
          exact Or.inl ⟨rfl, ⟨cur, hlt⟩, i.1, hj, rfl⟩)
      have hPtrK : ∀ (f : Nat → Tile .ptr [BK]) (base : Fin BK → Nat) (reg : RegionName),
          (∀ t, f t = ⟨fun i => (reg, base i.1 + t * DK)⟩) →
          Tile.ptrAdd .scalarR (f cur) (Tile.scalar DK) = f (cur + 1) := by
        intro f base reg hf; rw [hf cur, hf (cur + 1)]; apply tile_ext; intro i
        simp only [Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar]; congr 1; ring
      have hPtrV : ∀ (f : Nat → Tile .ptr [BV]) (base : Fin BV → Nat) (reg : RegionName),
          (∀ t, f t = ⟨fun i => (reg, base i.1 + t * DV)⟩) →
          Tile.ptrAdd .scalarR (f cur) (Tile.scalar DV) = f (cur + 1) := by
        intro f base reg hf; rw [hf cur, hf (cur + 1)]; apply tile_ext; intro i
        simp only [Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar]; congr 1; ring
      have hqS := hPtrK pqAt (fun j => i_bh * s_qk_h + i_k * BK + j.val) q (fun _ => rfl)
      have hkS := hPtrK pkAt (fun j => i_bh * s_qk_h + i_k * BK + j.val) k (fun _ => rfl)
      have hoS := hPtrV poAt (fun j => (i_bh + i_k * B * H) * s_vo_h + i_v * BV + j.val) o (fun _ => rfl)
      have hvS := hPtrV pvAt (fun j => i_bh * s_vo_h + i_v * BV + j.val) v (fun _ => rfl)
      let e₁ := (((w₁.setReg "p_q" .ptr [BK] (pqAt (cur + 1))).setReg "p_k" .ptr [BK] (pkAt (cur + 1))).setReg "p_o" .ptr [BV] (poAt (cur + 1))).setReg "p_v" .ptr [BV] (pvAt (cur + 1))
      let e₂ := (((w₂.setReg "p_q" .ptr [BK] (pqAt (cur + 1))).setReg "p_k" .ptr [BK] (pkAt (cur + 1))).setReg "p_o" .ptr [BV] (poAt (cur + 1))).setReg "p_v" .ptr [BV] (pvAt (cur + 1))
      have hpqW : w₁.regs .ptr [BK] "p_q" = some (pqAt cur) := by rw [hRegsW, hKeepM "p_q" (by simp)]; simp [d₁, c₁, b₁, a₁, hpq]
      have hpkW : w₁.regs .ptr [BK] "p_k" = some (pkAt cur) := by rw [hRegsW, hKeepM "p_k" (by simp)]; simp [d₁, c₁, b₁, a₁, hpk]
      have hpoW : w₁.regs .ptr [BV] "p_o" = some (poAt cur) := by rw [hRegsW]; exact hpoM
      have hpvW : w₁.regs .ptr [BV] "p_v" = some (pvAt cur) := by rw [hRegsW, hKeepM "p_v" (by simp)]; simp [d₁, c₁, b₁, a₁, hpv]
      have hBody1 : stepStmts loopBody a₁ = some e₁ := by
        have hPre6 : stepStmts (loopBody.take 6) a₁ = some d₁ := by
          dsimp only [loopBody, List.take]
          rw [stepStmts_cons_some (stepStmt_assign_some hLk1)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vk) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
          rw [stepStmts_cons_some (stepStmt_assign_some hLv1)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vv) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
          rw [stepStmts_cons_some (stepStmt_assign_some hLq1)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vq)
            (evalOp_mul_of (evalOp_castFloat_of (evalOp_ref_of (by simp)))
              (evalOp_ref_of (by simp [c₁, b₁, a₁, hsc]))))]
          exact stepStmts_nil_some d₁
        have hTail5 : stepStmts (loopBody.drop 9) m₁ = some e₁ := by
          dsimp only [loopBody, List.drop]
          rw [stepStmts_cons_some hSt1]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pqAt (cur + 1)) (by simp [evalOp, hpqW, hqS]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pkAt (cur + 1)) (by simp [evalOp, hpkW, hkS]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := poAt (cur + 1)) (by simp [evalOp, hpoW, hoS]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pvAt (cur + 1)) (by simp [evalOp, hpvW, hvS]))]
          exact stepStmts_nil_some e₁
        rw [list_split3 loopBody 6 9 (by decide)]
        exact stepStmts_append_some (stepStmts_append_some hPre6 hMid1) hTail5
      have hBody2 : stepStmts loopBody a₂ = some e₂ := by
        have hPre6 : stepStmts (loopBody.take 6) a₂ = some d₂ := by
          dsimp only [loopBody, List.take]
          rw [stepStmts_cons_some (stepStmt_assign_some hLk2)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vk) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
          rw [stepStmts_cons_some (stepStmt_assign_some hLv2)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vv) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
          rw [stepStmts_cons_some (stepStmt_assign_some hLq2)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vq)
            (evalOp_mul_of (evalOp_castFloat_of (evalOp_ref_of (by simp)))
              (evalOp_ref_of (by simp [c₂, b₂, a₂, ← hAgU.regs, hsc]))))]
          exact stepStmts_nil_some d₂
        have hTail5 : stepStmts (loopBody.drop 9) m₂ = some e₂ := by
          dsimp only [loopBody, List.drop]
          rw [stepStmts_cons_some hSt2]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pqAt (cur + 1)) (by simp [evalOp, ← hAgW.regs, hpqW, hqS]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pkAt (cur + 1)) (by simp [evalOp, ← hAgW.regs, hpkW, hkS]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := poAt (cur + 1)) (by simp [evalOp, ← hAgW.regs, hpoW, hoS]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pvAt (cur + 1)) (by simp [evalOp, ← hAgW.regs, hpvW, hvS]))]
          exact stepStmts_nil_some e₂
        rw [list_split3 loopBody 6 9 (by decide)]
        exact stepStmts_append_some (stepStmts_append_some hPre6 hMid2) hTail5
      let Q' : RegionName → Nat → Prop := fun r off =>
        Q r off ∨ ∃ i : TileIndex [BV], mkBV.data i = Bool.true ∧ (poAt cur).data i = (r, off)
      have hAgE : e₁.AgreeOn Q' e₂ := (((hAgW.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      obtain ⟨bh', v₁, v₂, hv1, hv2, hWv1, hWv2, hAgV, hvibh, hvik, hviv, hvmkv, hvbh⟩ :=
        ih (cur + 1) (by omega) e₁ e₂ bhNext Q' (fun r off hr => Or.inl (hPQ r off hr)) hAgE
          (by simp [e₁, hRegsW, hKeepM "i_bh" (by simp), d₁, c₁, b₁, a₁, hibh])
          (by simp [e₁, hRegsW, hKeepM "i_k" (by simp), d₁, c₁, b₁, a₁, hik])
          (by simp [e₁, hRegsW, hKeepM "i_v" (by simp), d₁, c₁, b₁, a₁, hiv])
          (by simp [e₁, hRegsW, hKeepM "b_b" (by simp), d₁, c₁, b₁, a₁, hbb])
          (by simp [e₁, hRegsW, hKeepM "scale" (by simp), d₁, c₁, b₁, a₁, hsc])
          (by simp [e₁]) (by simp [e₁]) (by simp [e₁]) (by simp [e₁])
          (by simp [e₁, hRegsW, hKeepM "mask_bk" (by simp), d₁, c₁, b₁, a₁, hmbk])
          (by simp [e₁, hRegsW, hmbvM])
          (by simp [e₁, hRegsW, hKeepM "mask_kv" (by simp), d₁, c₁, b₁, a₁, hmkv])
          (by simp [e₁, hRegsW, hBhM])
      refine ⟨bh', v₁, v₂, ?_, ?_, ?_, ?_, ?_, hvibh, hvik, hviv, hvmkv, hvbh⟩
      · rw [stepForRangeAux_lt (by omega) hlt, hBody1]; exact hv1
      · rw [stepForRangeAux_lt (by omega) hlt, hBody2]; exact hv2
      · intro r off hnot
        calc u₁.mem r off = m₁.mem r off := (congrFun (congrFun hmm1 r) off).symm
          _ = w₁.mem r off := hW1 r off hnot
          _ = v₁.mem r off := hWv1 r off hnot
      · intro r off hnot
        calc u₂.mem r off = m₂.mem r off := (congrFun (congrFun hmm2 r) off).symm
          _ = w₂.mem r off := hW2 r off hnot
          _ = v₂.mem r off := hWv2 r off hnot
      · refine agreeOn_mono hAgV fun r off h => ?_
        rcases h with hQ | ⟨hr, t, hle, j, hj, ho⟩
        · exact Or.inl (Or.inl hQ)
        · by_cases heq : t.val = cur
          · refine Or.inl (Or.inr ⟨(j, PUnit.unit), ?_, ?_⟩)
            · simpa [mkBV, decide_eq_true_eq] using hj
            · exact Prod.ext hr.symm (by rw [← heq]; exact ho.symm)
          · exact Or.inr ⟨hr, t, by omega, j, hj, ho⟩
  obtain ⟨bh', v₁, v₂, hv1, hv2, hWv1, hWv2, hAgV, hvibh, hvik, hviv, hvmkv, hvbh⟩ :=
    hLoop T 0 (Nat.zero_add T) t₁ t₂ h0 P (fun _ _ h => h) hAgT
      hTibh hTik hTiv hTbb hTsc hTpq hTpk hTpv hTpo hTmbk hTmbv hTmkv hTh
  -- Optional final state store (stmt 13)
  have hFinalStep : ∃ F₁ F₂,
      stepStmts (kBody.drop 13) v₁ = some F₁ ∧
      stepStmts (kBody.drop 13) v₂ = some F₂ ∧
      BlockState.WriteWithin own v₁ F₁ ∧
      BlockState.WriteWithin own v₂ F₂ ∧
      ∀ r off, own (r, off) → F₁.mem r off = F₂.mem r off := by
    cases hS : STORE_FINAL_STATE
    · refine ⟨v₁, v₂,
        by change stepStmts [_] _ = _; rw [stepStmts_cons_some (stepStmt_ifThen_false (by simp [evalOp, hS]))]; exact stepStmts_nil_some _,
        by change stepStmts [_] _ = _; rw [stepStmts_cons_some (stepStmt_ifThen_false (by simp [evalOp, hS]))]; exact stepStmts_nil_some _,
        fun _ _ _ => rfl, fun _ _ _ => rfl, fun r off ho => ?_⟩
      rcases ho with ⟨hr, t, j, hj, ho⟩ | ⟨hF, _⟩
      · exact hAgV.mem (Or.inr ⟨hr, t, Nat.zero_le _, j, hj, ho⟩)
      · cases hS.symm.trans hF
    · let w₁ := v₁.setReg "p_final_s" .ptr [BV, BK] (pState final_state)
      let w₂ := v₂.setReg "p_final_s" .ptr [BV, BK] (pState final_state)
      obtain ⟨F₁, F₂, hSt1, hSt2, hWF1, hWF2, _, hAgF⟩ := stepStmt_store_ptr_mask_agree (dt := .real) (sh := [BV, BK])
        (ptr := .ref .ptr [BV, BK] "p_final_s")
        (val := .castFloat .real .real (.ref .real [BV, BK] "h"))
        (m := .ref .bool [BV, BK] "mask_kv") (s₁ := w₁) (s₂ := w₂)
        (pv := pState final_state) (vv := ⟨fun i => FloatDType.cast .real .real (bh'.data i)⟩) (mv := mkKV)
        (own := own) (hAgV.setReg _ _ _ _)
        (evalOp_castFloat_of (evalOp_ref_of (by simp [w₁, hvbh])))
        (evalOp_castFloat_of (evalOp_ref_of (by simp [w₂, ← hAgV.regs, hvbh])))
        (by simp [w₁, evalOp, hvmkv]) (by simp [w₂, evalOp, ← hAgV.regs, hvmkv])
        (by simp [w₁, evalOp]) (by simp [w₂, evalOp])
        (fun i hi => by
          have ⟨hk, hv⟩ : i_k * BK + i.2.1.val < DK ∧ i_v * BV + i.1.val < DV := by
            simpa [mkKV, Bool.and_eq_true, decide_eq_true_eq] using hi
          exact Or.inr ⟨hS, rfl, i.1, i.2.1, hk, hv, rfl⟩)
      refine ⟨F₁, F₂, ?_, ?_, hWF1, hWF2, fun r off ho => ?_⟩
      · change stepStmts [_] _ = _
        rw [stepStmts_cons_some (by
          rw [stepStmt_ifThen_true (by simp [evalOp, hS])]
          exact stepStmts_cons_of (stepStmt_assign_some (hPStateEval final_state v₁ hvibh hvik hviv))
            (stepStmts_cons_of hSt1 (stepStmts_nil_some F₁)))]
        exact stepStmts_nil_some F₁
      · change stepStmts [_] _ = _
        rw [stepStmts_cons_some (by
          rw [stepStmt_ifThen_true (by simp [evalOp, hS])]
          exact stepStmts_cons_of (stepStmt_assign_some (hPStateEval final_state v₂ (by rw [← hAgV.regs]; exact hvibh) (by rw [← hAgV.regs]; exact hvik) (by rw [← hAgV.regs]; exact hviv)))
            (stepStmts_cons_of hSt2 (stepStmts_nil_some F₂)))]
        exact stepStmts_nil_some F₂
      · rcases ho with ⟨hr, t, j, hj, ho⟩ | ⟨_, hr, jv, jk, hjk, hjv, ho⟩
        · exact hAgF.mem (Or.inl (Or.inr ⟨hr, t, Nat.zero_le _, j, hj, ho⟩))
        · refine hAgF.mem (Or.inr ⟨(jv, jk, PUnit.unit), ?_, ?_⟩)
          · simp [mkKV, hjk, hjv]
          · exact Prod.ext hr.symm ho.symm
  obtain ⟨F₁, F₂, hF1, hF2, hWF1, hWF2, hEqF⟩ := hFinalStep
  have hSplit : kBody = kBody.take 11 ++ (kBody.drop 11).take 1 ++ (kBody.drop 12).take 1 ++ kBody.drop 13 :=
    list_split4 kBody 11 12 13 (by decide) (by decide)
  have hL1 : stepStmts ((kBody.drop 12).take 1) t₁ = some v₁ := by
    change stepStmts [.forRange "_" 0 T 1 loopBody] t₁ = some v₁
    rw [stepStmts_cons_some (by simp only [stepStmt]; exact hv1)]; exact stepStmts_nil_some v₁
  have hL2 : stepStmts ((kBody.drop 12).take 1) t₂ = some v₂ := by
    change stepStmts [.forRange "_" 0 T 1 loopBody] t₂ = some v₂
    rw [stepStmts_cons_some (by simp only [stepStmt]; exact hv2)]; exact stepStmts_nil_some v₂
  refine ⟨F₁, F₂, ?_, ?_, ?_, ?_, hEqF⟩
  · change stepStmts kBody s₁ = some F₁; rw [hSplit]
    exact stepStmts_append_some (stepStmts_append_some (stepStmts_append_some (hPre11 s₁ hp0 hp1 hp2) hI1) hL1) hF1
  · change stepStmts kBody s₂ = some F₂; rw [hSplit]
    exact stepStmts_append_some (stepStmts_append_some (stepStmts_append_some (hPre11 s₂ hp0₂ hp1₂ hp2₂) hI2) hL2) hF2
  · intro r off hnot; rw [← htm1, hWv1 r off hnot, hWF1 r off hnot]
  · intro r off hnot; rw [← htm2, hWv2 r off hnot, hWF2 r off hnot]

/-- Row 3 (`fused_recurrent_retention` forward): whole-grid structural contract on
`forwardKernel` under bounded `GBH ≤ B * H`, `0 < H`, `T * DV ≤ s_vo_h`, distinct output
buffers when `STORE_FINAL_STATE = Bool.true`, and runtime scalar register `"scale"` present. -/
theorem fused_recurrent_retention_fwd_structural
    (q k v o initial_state final_state : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV NV NK GBH : Nat)
    (USE_INITIAL_STATE STORE_FINAL_STATE : Bool)
    (hH : 0 < H) (hBH : GBH ≤ B * H) (hSvo : T * DV ≤ s_vo_h)
    (hOut : STORE_FINAL_STATE = Bool.true → o ≠ final_state)
    (s : BlockState) (hScale : (s.regs .real [] "scale").isSome = Bool.true) :
    GridStructural
      (forwardKernel q k v o initial_state final_state
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV
        USE_INITIAL_STATE STORE_FINAL_STATE).toAlgKernel
      ⟨[NV, NK, GBH]⟩
      (fun idx => retentionFwdFoot o final_state s_vo_h B H T BK BV DK DV STORE_FINAL_STATE
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => retentionFwdReadDom q k v initial_state s_qk_h s_vo_h T BK BV DK DV
        USE_INITIAL_STATE (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (retentionFwdAlloc o final_state NK B H s_vo_h DK DV) s := by
  refine GridStructural.ofProgram
    (fun idx => ProgramStructural.ofLockstep fun s₁ s₂ hAg hp _ hr _ =>
      retentionFwd_lockstep q k v o initial_state final_state
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV
        USE_INITIAL_STATE STORE_FINAL_STATE hH (idx.toPids 0) (idx.toPids 1) (idx.toPids 2)
        s₁ s₂ (by simpa [hr, BlockState.withGridIndex] using hScale) hAg
        (by simpa [BlockState.withGridIndex] using congrFun hp 0)
        (by simpa [BlockState.withGridIndex] using congrFun hp 1)
        (by simpa [BlockState.withGridIndex] using congrFun hp 2))
    (fun st idx F hEqRegs _ hE => writeWithin_ofLockstep
      (fun s₁ s₂ hAg hp _ hr _ =>
        retentionFwd_lockstep q k v o initial_state final_state
          s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV
          USE_INITIAL_STATE STORE_FINAL_STATE hH (idx.toPids 0) (idx.toPids 1) (idx.toPids 2)
          s₁ s₂ (by simpa [hr, hEqRegs, BlockState.withGridIndex] using hScale) hAg
          (by simpa [BlockState.withGridIndex] using congrFun hp 0)
          (by simpa [BlockState.withGridIndex] using congrFun hp 1)
          (by simpa [BlockState.withGridIndex] using congrFun hp 2)) hE)
    (fun i₁ i₂ hne ⟨r, off⟩ h₁ h₂ => by
      have hbh₁ : i₁.toPids 2 < B * H := Nat.lt_of_lt_of_le (grid3_pid2_lt i₁) hBH
      have hbh₂ : i₂.toPids 2 < B * H := Nat.lt_of_lt_of_le (grid3_pid2_lt i₂) hBH
      rcases h₁ with ⟨hr₁, t₁, j₁, hj₁, ho₁⟩ | ⟨hS₁, hr₁, jv₁, jk₁, hjk₁, hjv₁, ho₁⟩
      · rcases h₂ with ⟨hr₂, t₂, j₂, hj₂, ho₂⟩ | ⟨hS₂, hr₂, _⟩
        · have heq : (i₁.toPids 2 + i₁.toPids 1 * B * H) * s_vo_h + (t₁.val * DV + (i₁.toPids 0 * BV + j₁.val)) =
              (i₂.toPids 2 + i₂.toPids 1 * B * H) * s_vo_h + (t₂.val * DV + (i₂.toPids 0 * BV + j₂.val)) := by
            have := ho₁.symm.trans ho₂; nlinarith
          have ⟨hHead, hInner⟩ := stride2_inj (linear2_lt t₁.isLt hj₁ hSvo) (linear2_lt t₂.isLt hj₂ hSvo) heq
          have ⟨hik, hibh⟩ := stride2_inj hbh₁ hbh₂ (by nlinarith : i₁.toPids 1 * (B * H) + i₁.toPids 2 = i₂.toPids 1 * (B * H) + i₂.toPids 2)
          have ⟨_, hv⟩ := stride2_inj hj₁ hj₂ hInner
          have ⟨hiv, _⟩ := stride2_inj j₁.isLt j₂.isLt hv
          exact hne (grid3_ext hiv hik hibh)
        · exact hOut hS₂ (hr₁.symm.trans hr₂)
      · rcases h₂ with ⟨hr₂, _⟩ | ⟨_, hr₂, jv₂, jk₂, hjk₂, hjv₂, ho₂⟩
        · exact hOut hS₁ (hr₂.symm.trans hr₁)
        · have heq : (i₁.toPids 2 * DK + (i₁.toPids 1 * BK + jk₁.val)) * DV + (i₁.toPids 0 * BV + jv₁.val) =
              (i₂.toPids 2 * DK + (i₂.toPids 1 * BK + jk₂.val)) * DV + (i₂.toPids 0 * BV + jv₂.val) := by
            have := ho₁.symm.trans ho₂; nlinarith
          have ⟨hOut1, hv⟩ := stride2_inj hjv₁ hjv₂ heq
          have ⟨hibh, hk⟩ := stride2_inj hjk₁ hjk₂ hOut1
          have ⟨hiv, _⟩ := stride2_inj jv₁.isLt jv₂.isLt hv
          have ⟨hik, _⟩ := stride2_inj jk₁.isLt jk₂.isLt hk
          exact hne (grid3_ext hiv hik hibh))
    (fun idx a ha => fused_recurrent_retention_fwd_foot_inBounds o final_state s_vo_h B H T BK BV DK DV NV NK GBH
      STORE_FINAL_STATE hBH hSvo hOut idx a ha)

/-- Corollary for the `Surface.forward` entrypoint (definitionally `forwardKernel`). -/
theorem fused_recurrent_retention_forward_structural (dtype out_dtype : FloatDType)
    (q k v o initial_state final_state : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (BK BV DK DV NV NK GBH : Nat) (USE_INITIAL_STATE STORE_FINAL_STATE : Bool)
    (hH : 0 < H) (hBH : GBH ≤ B * H) (hSvo : T * DV ≤ s_vo_h)
    (hOut : STORE_FINAL_STATE = Bool.true → o ≠ final_state)
    (s : BlockState) (hScale : (s.regs .real [] "scale").isSome = Bool.true) :
    GridStructural
      (forward dtype out_dtype q k v o initial_state final_state
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale BK BV DK DV
        USE_INITIAL_STATE STORE_FINAL_STATE).toAlgKernel
      ⟨[NV, NK, GBH]⟩
      (fun idx => retentionFwdFoot o final_state s_vo_h B H T BK BV DK DV STORE_FINAL_STATE
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => retentionFwdReadDom q k v initial_state s_qk_h s_vo_h T BK BV DK DV
        USE_INITIAL_STATE (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (retentionFwdAlloc o final_state NK B H s_vo_h DK DV) s :=
  fused_recurrent_retention_fwd_structural q k v o initial_state final_state
    s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV NV NK GBH
    USE_INITIAL_STATE STORE_FINAL_STATE hH hBH hSvo hOut s hScale

/-- Active write footprint of program `(i_v, i_k, i_bh)` in `fused_recurrent_retention` backward. -/
def retentionBwdFoot (dq dk dv : RegionName)
    (s_qk_h s_vo_h B H T BK BV DK DV : Nat) (i_v i_k i_bh : Nat) : WriteFootprint :=
  fun a =>
    ((a.1 = dq ∨ a.1 = dk) ∧ ∃ t : Fin T, ∃ j : Fin BK, i_k * BK + j.val < DK ∧
      a.2 = (i_bh + i_v * B * H) * s_qk_h + i_k * BK + j.val + t.val * DK) ∨
    (a.1 = dv ∧ ∃ t : Fin T, ∃ j : Fin BV, i_v * BV + j.val < DV ∧
      a.2 = (i_bh + i_k * B * H) * s_vo_h + i_v * BV + j.val + t.val * DV)

/-- Tight per-program read domain of `fused_recurrent_retention` backward (balanced binary `Or`
tree across all 6 read regions `q`, `k`, `v`, `do_`, `initial_state`, `d_final_state`). -/
def retentionBwdReadDom (q k v do_ initial_state d_final_state : RegionName)
    (s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v s_qk_h s_vo_h H T BK BV DK DV : Nat)
    (USE_INITIAL_STATE USE_FINAL_GRAD : Bool) (i_v i_k i_bh : Nat) : WriteFootprint :=
  fun a =>
    (((a.1 = q ∨ a.1 = k) ∧ ∃ t : Fin T, ∃ j : Fin BK, i_k * BK + j.val < DK ∧
        a.2 = i_bh * s_qk_h + i_k * BK + j.val + t.val * DK) ∨
     ((a.1 = v ∧ ∃ t : Fin T, ∃ j : Fin BV, i_v * BV + j.val < DV ∧
        a.2 = i_bh * s_vo_h + i_v * BV + j.val + t.val * DV) ∨
      (a.1 = do_ ∧ ∃ t : Fin T, ∃ j : Fin BV, i_v * BV + j.val < DV ∧
        a.2 = (i_bh / H) * s_do_b + (i_bh % H) * s_do_h + (i_v * BV + j.val) * s_do_d + t.val * s_do_t))) ∨
    ((USE_INITIAL_STATE = Bool.true ∧ a.1 = initial_state ∧
        ∃ jk : Fin BK, ∃ jv : Fin BV, i_k * BK + jk.val < DK ∧ i_v * BV + jv.val < DV ∧
        a.2 = i_bh * DK * DV + (i_k * BK + jk.val) * DV + (i_v * BV + jv.val)) ∨
     (USE_FINAL_GRAD = Bool.true ∧ a.1 = d_final_state ∧
        ∃ jk : Fin BK, ∃ jv : Fin BV, i_k * BK + jk.val < DK ∧ i_v * BV + jv.val < DV ∧
        a.2 = (i_bh / H) * s_df_b + (i_bh % H) * s_df_h +
          (i_k * BK + jk.val) * s_df_k + (i_v * BV + jv.val) * s_df_v))

/-- Wrapper allocation extents for `fused_recurrent_retention` backward:
`dq`, `dk` have extent `NV * (B * H) * s_qk_h` and `dv` has extent `NK * (B * H) * s_vo_h`. -/
def retentionBwdAlloc (dq dk dv : RegionName)
    (NV NK B H s_qk_h s_vo_h : Nat) : RegionName → Nat :=
  fun r => if r = dq ∨ r = dk then NV * (B * H) * s_qk_h else if r = dv then NK * (B * H) * s_vo_h else 0

/-- Row 3 (`fused_recurrent_retention` backward): every written cell lies strictly below the
wrapper-allocated extent of `dq`, `dk`, or `dv`. -/
theorem fused_recurrent_retention_bwd_foot_inBounds (dq dk dv : RegionName)
    (s_qk_h s_vo_h B H T BK BV DK DV NV NK GBH : Nat)
    (hBH : GBH ≤ B * H) (hSqk : T * DK ≤ s_qk_h) (hSvo : T * DV ≤ s_vo_h)
    (hDistinct : dq ≠ dv ∧ dk ≠ dv)
    (idx : GridIndex ⟨[NV, NK, GBH]⟩) (a : MemCellAddr)
    (ha : retentionBwdFoot dq dk dv s_qk_h s_vo_h B H T BK BV DK DV
      (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    a.2 < retentionBwdAlloc dq dk dv NV NK B H s_qk_h s_vo_h a.1 := by
  have hiv : idx.toPids 0 < NV := grid3_pid0_lt idx
  have hik : idx.toPids 1 < NK := grid3_pid1_lt idx
  have hibh : idx.toPids 2 < B * H := Nat.lt_of_lt_of_le (grid3_pid2_lt idx) hBH
  rcases ha with ⟨hr, t, j, hlt, ho⟩ | ⟨hr, t, j, hlt, ho⟩
  · simp only [retentionBwdAlloc, if_pos hr, ho]
    have hHead : idx.toPids 0 * (B * H) + idx.toPids 2 < NV * (B * H) :=
      linear2_lt hiv hibh (Nat.le_refl _)
    have hInner : t.val * DK + (idx.toPids 1 * BK + j.val) < s_qk_h :=
      linear2_lt t.isLt hlt hSqk
    have hTot := linear2_lt hHead hInner (Nat.le_refl _)
    have hmul : (idx.toPids 0 * (B * H) + idx.toPids 2) * s_qk_h =
        (idx.toPids 2 + idx.toPids 0 * B * H) * s_qk_h := by ring
    omega
  · have hnot : ¬ (a.1 = dq ∨ a.1 = dk) := by
      rw [hr]; rintro (h | h); exact hDistinct.1 h.symm; exact hDistinct.2 h.symm
    simp only [retentionBwdAlloc, if_neg hnot]
    simp only [hr, ↓reduceIte, ho]
    have hHead : idx.toPids 1 * (B * H) + idx.toPids 2 < NK * (B * H) :=
      linear2_lt hik hibh (Nat.le_refl _)
    have hInner : t.val * DV + (idx.toPids 0 * BV + j.val) < s_vo_h :=
      linear2_lt t.isLt hlt hSvo
    have hTot := linear2_lt hHead hInner (Nat.le_refl _)
    have hmul : (idx.toPids 1 * (B * H) + idx.toPids 2) * s_vo_h =
        (idx.toPids 2 + idx.toPids 1 * B * H) * s_vo_h := by ring
    omega

private theorem retentionBwd_loop1_mid_pure (BK BV : Nat) :
    checkPureBlockHas ["i_bh", "i_h", "i_k", "i_v", "b_b", "p_q", "p_k", "p_v", "p_do", "p_dq",
        "mask_bk", "mask_bv", "scale"]
      [(.real, [BK, BV], "h"), (.real, [BK], "d_q")]
      [(.real, [BV], "_do"), (.real, [BV], "_v"), (.real, [BK], "_k"),
       (.real, [BK, BV], "h"), (.real, [], "b_b"), (.real, [], "scale")]
      [.assign .real [BK, BV] "h"
        (.add .real Broadcast.nil.consSame.consSame
          (.mul .real .scalarL (.ref .real [] "b_b") (.ref .real [BK, BV] "h"))
          (.mul .real Broadcast.nil.consL.consR (.expandDim 1 (.ref .real [BK] "_k"))
            (.expandDim 0 (.ref .real [BV] "_v")))),
       .assign .real [BK, BV] "_d_q"
        (.mul .real Broadcast.nil.consSame.consR (.ref .real [BK, BV] "h")
          (.expandDim 0 (.ref .real [BV] "_do"))),
       .assign .real [BK] "d_q"
        (.mul .real .scalarR (.reduceSum 1 Bool.false (.ref .real [BK, BV] "_d_q"))
          (.ref .real [] "scale"))] =
    Bool.true := by
  simp [checkPureBlockHas, checkPureBlock, opPureSafe, envLookup]

private theorem retentionBwd_loop2_mid_pure (BK BV : Nat) :
    checkPureBlockHas ["b_b", "p_do", "p_q", "p_k", "p_v", "p_dk", "p_dv",
        "mask_bk", "mask_bv", "scale"]
      [(.real, [BK, BV], "d_h"), (.real, [BK], "d_k"), (.real, [BV], "d_v")]
      [(.real, [BV], "_v"), (.real, [BK], "_k"), (.real, [BK], "_q"), (.real, [BV], "_do"),
       (.real, [BK, BV], "d_h"), (.real, [], "b_b")]
      [.assign .real [BK, BV] "d_h"
        (.add .real Broadcast.nil.consSame.consSame (.ref .real [BK, BV] "d_h")
          (.mul .real Broadcast.nil.consL.consR (.expandDim 1 (.ref .real [BK] "_q"))
            (.expandDim 0 (.ref .real [BV] "_do")))),
       .assign .real [BK] "d_k"
        (.reduceSum 1 Bool.false (.mul .real Broadcast.nil.consSame.consR (.ref .real [BK, BV] "d_h")
          (.expandDim 0 (.ref .real [BV] "_v")))),
       .assign .real [BV] "d_v"
        (.reduceSum 0 Bool.false (.mul .real Broadcast.nil.consR.consSame (.ref .real [BK, BV] "d_h")
          (.expandDim 1 (.ref .real [BK] "_k")))),
       .assign .real [BK, BV] "d_h"
        (.mul .real .scalarR (.ref .real [BK, BV] "d_h") (.ref .real [] "b_b"))] =
    Bool.true := by
  simp [checkPureBlockHas, checkPureBlock, opPureSafe, envLookup]

set_option maxHeartbeats 8000000 in
private theorem retentionBwd_lockstep (q k v do_ dq dk dv initial_state d_final_state : RegionName)
    (s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV : Nat)
    (USE_INITIAL_STATE USE_FINAL_GRAD : Bool) (hH : 0 < H) (hT : 0 < T)
    (i_v i_k i_bh : Nat) (s₁ s₂ : BlockState)
    (hScale : (s₁.regs .real [] "scale").isSome = Bool.true)
    (hAg : s₁.AgreeOn (fun r off => retentionBwdReadDom q k v do_ initial_state d_final_state
      s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v s_qk_h s_vo_h H T BK BV DK DV
      USE_INITIAL_STATE USE_FINAL_GRAD i_v i_k i_bh (r, off)) s₂)
    (hp0 : s₁.pids 0 = i_v) (hp1 : s₁.pids 1 = i_k) (hp2 : s₁.pids 2 = i_bh) :
    ∃ F₁ F₂,
      exec (backwardKernel q k v do_ dq dk dv initial_state d_final_state
        s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV
        USE_INITIAL_STATE USE_FINAL_GRAD).toAlgKernel s₁ = some F₁ ∧
      exec (backwardKernel q k v do_ dq dk dv initial_state d_final_state
        s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV
        USE_INITIAL_STATE USE_FINAL_GRAD).toAlgKernel s₂ = some F₂ ∧
      BlockState.WriteWithin (retentionBwdFoot dq dk dv s_qk_h s_vo_h B H T BK BV DK DV i_v i_k i_bh) s₁ F₁ ∧
      BlockState.WriteWithin (retentionBwdFoot dq dk dv s_qk_h s_vo_h B H T BK BV DK DV i_v i_k i_bh) s₂ F₂ ∧
      ∀ r off, retentionBwdFoot dq dk dv s_qk_h s_vo_h B H T BK BV DK DV i_v i_k i_bh (r, off) →
        F₁.mem r off = F₂.mem r off := by
  have hp0₂ : s₂.pids 0 = i_v := by rw [← hAg.pids, hp0]
  have hp1₂ : s₂.pids 1 = i_k := by rw [← hAg.pids, hp1]
  have hp2₂ : s₂.pids 2 = i_bh := by rw [← hAg.pids, hp2]
  have hHne : H ≠ 0 := Nat.ne_of_gt hH
  obtain ⟨scV, hSc1⟩ := Option.isSome_iff_exists.mp hScale
  let P : RegionName → Nat → Prop :=
    fun r off => retentionBwdReadDom q k v do_ initial_state d_final_state
      s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v s_qk_h s_vo_h H T BK BV DK DV
      USE_INITIAL_STATE USE_FINAL_GRAD i_v i_k i_bh (r, off)
  let own : WriteFootprint := retentionBwdFoot dq dk dv s_qk_h s_vo_h B H T BK BV DK DV i_v i_k i_bh
  let kBody := (backwardKernel q k v do_ dq dk dv initial_state d_final_state
    s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v
    s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV
    USE_INITIAL_STATE USE_FINAL_GRAD).toAlgKernel.body
  let ihVal : Nat := i_bh % H
  let bbV : Tile .real [] :=
    Tile.bop NumericDType.real.sub .nil (Tile.scalar (some 1))
      (Tile.uop WithBot.realExp2
        (Tile.bop NumericDType.real.sub .nil (Tile.scalar (some (-5)))
          (Tile.bop NumericDType.real.mul .nil (Tile.natToReal (Tile.scalar ihVal)) (Tile.scalar (some 1.0)))))
  let pqAt (t : Nat) : Tile .ptr [BK] := ⟨fun i => (q, i_bh * s_qk_h + i_k * BK + i.1.val + t * DK)⟩
  let pkAt (t : Nat) : Tile .ptr [BK] := ⟨fun i => (k, i_bh * s_qk_h + i_k * BK + i.1.val + t * DK)⟩
  let pvAt (t : Nat) : Tile .ptr [BV] := ⟨fun i => (v, i_bh * s_vo_h + i_v * BV + i.1.val + t * DV)⟩
  let pdoAt (t : Nat) : Tile .ptr [BV] :=
    ⟨fun i => (do_, (i_bh / H) * s_do_b + ihVal * s_do_h + (i_v * BV + i.1.val) * s_do_d + t * s_do_t)⟩
  let pdqAt (t : Nat) : Tile .ptr [BK] := ⟨fun i => (dq, (i_bh + i_v * B * H) * s_qk_h + i_k * BK + i.1.val + t * DK)⟩
  let pdkAt (t : Nat) : Tile .ptr [BK] := ⟨fun i => (dk, (i_bh + i_v * B * H) * s_qk_h + i_k * BK + i.1.val + t * DK)⟩
  let pdvAt (t : Nat) : Tile .ptr [BV] := ⟨fun i => (dv, (i_bh + i_k * B * H) * s_vo_h + i_v * BV + i.1.val + t * DV)⟩
  let mkBK : Tile .bool [BK] := ⟨fun i => decide (i_k * BK + i.1.val < DK)⟩
  let mkBV : Tile .bool [BV] := ⟨fun i => decide (i_v * BV + i.1.val < DV)⟩
  let mkKV : Tile .bool [BK, BV] := ⟨fun i => decide (i_k * BK + i.1.val < DK) && decide (i_v * BV + i.2.1.val < DV)⟩
  let zKV : Tile .real [BK, BV] := ⟨fun _ => some 0⟩
  let zK : Tile .real [BK] := ⟨fun _ => some 0⟩
  let zV : Tile .real [BV] := ⟨fun _ => some 0⟩
  let pInitV : Tile .ptr [BK, BV] :=
    ⟨fun i => (initial_state, i_bh * DK * DV + (i_k * BK + i.1.val) * DV + (i_v * BV + i.2.1.val))⟩
  let pDfV : Tile .ptr [BK, BV] :=
    ⟨fun i => (d_final_state, (i_bh / H) * s_df_b + ihVal * s_df_h + (i_k * BK + i.1.val) * s_df_k + (i_v * BV + i.2.1.val) * s_df_v)⟩
  let prep (s : BlockState) : BlockState :=
    s |>.setReg "i_v" .nat [] (Tile.scalar i_v)
      |>.setReg "i_k" .nat [] (Tile.scalar i_k)
      |>.setReg "i_bh" .nat [] (Tile.scalar i_bh)
      |>.setReg "i_h" .nat [] (Tile.scalar ihVal)
      |>.setReg "b_b" .real [] bbV
      |>.setReg "p_q" .ptr [BK] (pqAt 0)
      |>.setReg "p_k" .ptr [BK] (pkAt 0)
      |>.setReg "p_v" .ptr [BV] (pvAt 0)
      |>.setReg "p_do" .ptr [BV] (pdoAt 0)
      |>.setReg "p_dq" .ptr [BK] (pdqAt 0)
      |>.setReg "mask_bk" .bool [BK] mkBK
      |>.setReg "mask_bv" .bool [BV] mkBV
      |>.setReg "h" .real [BK, BV] zKV
  have hPre11 : ∀ s : BlockState, s.pids 0 = i_v → s.pids 1 = i_k → s.pids 2 = i_bh →
      stepStmts (kBody.take 11) s = some (prep s) := by
    intro s h0 h1 h2
    change stepStmts [_, _, _, _, _, _, _, _, _, _, _] s = some (prep s)
    rw [stepStmts_cons_some (by
      rw [stepStmt_ifThen_true (by simp [evalOp])]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar i_v) (by simp [evalOp, h0]))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar i_k) (by simp [evalOp, h1]))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar i_bh) (by simp [evalOp, h2]))]
      exact stepStmts_nil_some _)]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar ihVal) (by
      simp [evalOp, Tile.bop, Tile.cop, IntegralDType.mod, ComparableDType.ne,
        Broadcast.leftIndex, Broadcast.rightIndex, TileShape.allIndices, hHne, ihVal]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := bbV) (by simp [evalOp, bbV]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := pqAt 0) (by
      simp [evalOp, Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [pqAt]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := pkAt 0) (by
      simp [evalOp, Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [pkAt]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := pvAt 0) (by
      simp [evalOp, Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [pvAt]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := pdoAt 0) (by
      simp [evalOp, Tile.bop, Tile.cop, Tile.ptrAdd, IntegralDType.floorDiv, NumericDType.mul,
        NumericDType.add, ComparableDType.ne, Broadcast.leftIndex, Broadcast.rightIndex,
        TileShape.allIndices, hHne]; apply tile_ext; intro i; simp [pdoAt]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := pdqAt 0) (by
      simp [evalOp, Tile.bop, Tile.ptrAdd, NumericDType.mul, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [pdqAt]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := mkBK) (by
      simp [evalOp, Tile.bop, Tile.cop, NumericDType.mul, NumericDType.add, ComparableDType.lt,
        Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := mkBV) (by
      simp [evalOp, Tile.bop, Tile.cop, NumericDType.mul, NumericDType.add, ComparableDType.lt,
        Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := zKV) (by simp [evalOp]; rfl))]
    exact stepStmts_nil_some (prep s)
  have hAgP : (prep s₁).AgreeOn P (prep s₂) :=
    hAg |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
        |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
        |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
        |>.setReg _ _ _ _
  -- Optional initial state load (stmt 11)
  have hInitStep : ∃ h0 t₁ t₂,
      stepStmts ((kBody.drop 11).take 1) (prep s₁) = some t₁ ∧
      stepStmts ((kBody.drop 11).take 1) (prep s₂) = some t₂ ∧
      t₁.mem = s₁.mem ∧ t₂.mem = s₂.mem ∧ t₁.AgreeOn P t₂ ∧
      t₁.regs .nat [] "i_bh" = some (Tile.scalar i_bh) ∧
      t₁.regs .nat [] "i_h" = some (Tile.scalar ihVal) ∧
      t₁.regs .nat [] "i_k" = some (Tile.scalar i_k) ∧
      t₁.regs .nat [] "i_v" = some (Tile.scalar i_v) ∧
      t₁.regs .real [] "b_b" = some bbV ∧
      t₁.regs .real [] "scale" = some scV ∧
      t₁.regs .ptr [BK] "p_k" = some (pkAt 0) ∧
      t₁.regs .ptr [BV] "p_v" = some (pvAt 0) ∧
      t₁.regs .ptr [BV] "p_do" = some (pdoAt 0) ∧
      t₁.regs .ptr [BK] "p_dq" = some (pdqAt 0) ∧
      t₁.regs .bool [BK] "mask_bk" = some mkBK ∧
      t₁.regs .bool [BV] "mask_bv" = some mkBV ∧
      t₁.regs .real [BK, BV] "h" = some h0 := by
    cases hU : USE_INITIAL_STATE
    · refine ⟨zKV, prep s₁, prep s₂,
        by change stepStmts [_] _ = _; rw [stepStmts_cons_some (stepStmt_ifThen_false (by simp [evalOp, hU]))]; exact stepStmts_nil_some _,
        by change stepStmts [_] _ = _; rw [stepStmts_cons_some (stepStmt_ifThen_false (by simp [evalOp, hU]))]; exact stepStmts_nil_some _,
        rfl, rfl, hAgP, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
        simp [prep, hSc1]
    · let p1 := ((prep s₁).setReg "mask_kv" .bool [BK, BV] mkKV).setReg "p_init_s" .ptr [BK, BV] pInitV
      let p2 := ((prep s₂).setReg "mask_kv" .bool [BK, BV] mkKV).setReg "p_init_s" .ptr [BK, BV] pInitV
      have hAgP1 : p1.AgreeOn P p2 := (hAgP.setReg _ _ _ _).setReg _ _ _ _
      obtain ⟨vi, hL1, hL2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BK, BV])
        (ptr := .ref .ptr [BK, BV] "p_init_s") (m := .ref .bool [BK, BV] "mask_kv")
        (oth := .broadcast (.const 0) [BK, BV]) (pad := .zero)
        (s₁ := p1) (s₂ := p2) (pv := pInitV) (mv := mkKV) (ov := zKV)
        (by simp [p1, evalOp]) (by simp [p2, evalOp])
        (by simp [p1, evalOp]) (by simp [p2, evalOp])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have ⟨hk, hv⟩ : i_k * BK + i.1.val < DK ∧ i_v * BV + i.2.1.val < DV := by
            simpa [mkKV, Bool.and_eq_true, decide_eq_true_eq] using hi
          exact hAgP1.mem (Or.inr (Or.inl ⟨hU, rfl, i.1, i.2.1, hk, hv, rfl⟩)))
      let h0 : Tile .real [BK, BV] := Tile.bop NumericDType.real.add Broadcast.nil.consSame.consSame zKV
        ⟨fun i => FloatDType.cast .real .real (vi.data i)⟩
      let t₁ := p1.setReg "h" .real [BK, BV] h0
      let t₂ := p2.setReg "h" .real [BK, BV] h0
      have hpInitEval : ∀ s : BlockState,
          evalOp (.ptrAdd .scalarL (.ptrBase initial_state)
            (.add .nat Broadcast.nil.consL.consR
              (.add .nat .scalarL
                (.mul .nat .nil (.mul .nat .nil (.ref .nat [] "i_bh") (.constNat DK)) (.constNat DV))
                (.mul .nat .scalarR
                  (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_k") (.constNat BK))
                    (.expandDim ⟨1, by simp⟩ (.arange BK)))
                  (.constNat DV)))
              (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_v") (.constNat BV))
                (.expandDim ⟨0, by simp⟩ (.arange BV))))) ((prep s).setReg "mask_kv" .bool [BK, BV] mkKV) = some pInitV := by
        intro s
        have h1 : ((prep s).setReg "mask_kv" .bool [BK, BV] mkKV).regs .nat [] "i_bh" = some (Tile.scalar i_bh) := by simp [prep]
        have h2 : ((prep s).setReg "mask_kv" .bool [BK, BV] mkKV).regs .nat [] "i_k" = some (Tile.scalar i_k) := by simp [prep]
        have h3 : ((prep s).setReg "mask_kv" .bool [BK, BV] mkKV).regs .nat [] "i_v" = some (Tile.scalar i_v) := by simp [prep]
        simp only [evalOp, h1, h2, h3, Bind.bind, Option.bind, pure, Pure.pure]
        rw [evalOp_expandDim_arange_mk1, evalOp_expandDim_arange_mk0]
        simp only [Option.bind, Option.some.injEq]
        apply tile_ext; intro i
        simp [Tile.bop, Tile.ptrAdd, Tile.expandDim, Tile.vec, dropInsertedIndex_mk0,
          dropInsertedIndex_mk1, dropInsertedIndex_ofNat0, dropInsertedIndex_ofNat1,
          NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, pInitV]
      refine ⟨h0, t₁, t₂, ?_, ?_, rfl, rfl, ((hAgP.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _,
        ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · change stepStmts [_] _ = _
        rw [stepStmts_cons_some (by
          rw [stepStmt_ifThen_true (by simp [evalOp, hU])]
          exact stepStmts_cons_of (stepStmt_assign_some (v := mkKV) (by
            have h1 : (prep s₁).regs .bool [BK] "mask_bk" = some mkBK := by simp [prep]
            have h2 : (prep s₁).regs .bool [BV] "mask_bv" = some mkBV := by simp [prep]
            simp only [evalOp, evalOp_expandDim_zero, evalOp_expandDim_one, evalOp_expandDim_ofNat0,
              evalOp_expandDim_ofNat1, h1, h2, Bind.bind, Option.bind, pure, Pure.pure, Option.some.injEq]
            apply tile_ext; intro i
            simp [Tile.bop, Tile.expandDim, dropInsertedIndex_mk0, dropInsertedIndex_mk1,
          dropInsertedIndex_ofNat0, dropInsertedIndex_ofNat1,
          Broadcast.leftIndex, Broadcast.rightIndex, mkBK, mkBV, mkKV]; rfl))
            (stepStmts_cons_of (stepStmt_assign_some (hpInitEval s₁))
              (stepStmts_cons_of (stepStmt_assign_some (v := h0)
                (evalOp_add_of (evalOp_ref_of (by simp [p1, prep])) (evalOp_castFloat_of hL1)))
                (stepStmts_nil_some t₁))))]
        exact stepStmts_nil_some t₁
      · change stepStmts [_] _ = _
        rw [stepStmts_cons_some (by
          rw [stepStmt_ifThen_true (by simp [evalOp, hU])]
          exact stepStmts_cons_of (stepStmt_assign_some (v := mkKV) (by
            have h1 : (prep s₂).regs .bool [BK] "mask_bk" = some mkBK := by simp [prep]
            have h2 : (prep s₂).regs .bool [BV] "mask_bv" = some mkBV := by simp [prep]
            simp only [evalOp, evalOp_expandDim_zero, evalOp_expandDim_one, evalOp_expandDim_ofNat0,
              evalOp_expandDim_ofNat1, h1, h2, Bind.bind, Option.bind, pure, Pure.pure, Option.some.injEq]
            apply tile_ext; intro i
            simp [Tile.bop, Tile.expandDim, dropInsertedIndex_mk0, dropInsertedIndex_mk1,
          dropInsertedIndex_ofNat0, dropInsertedIndex_ofNat1,
          Broadcast.leftIndex, Broadcast.rightIndex, mkBK, mkBV, mkKV]; rfl))
            (stepStmts_cons_of (stepStmt_assign_some (hpInitEval s₂))
              (stepStmts_cons_of (stepStmt_assign_some (v := h0)
                (evalOp_add_of (evalOp_ref_of (by simp [p2, prep])) (evalOp_castFloat_of hL2)))
                (stepStmts_nil_some t₂))))]
        exact stepStmts_nil_some t₂
      all_goals simp [t₁, p1, prep, hSc1]
  obtain ⟨h0, t₁, t₂, hI1, hI2, htm1, htm2, hAgT, hTibh, hTih, hTik, hTiv, hTbb, hTsc,
    hTpk, hTpv, hTpdo, hTpdq, hTmbk, hTmbv, hTh⟩ := hInitStep
  -- Loop 1 (stmt 12): forward pass writing `dq`
  let loop1Body : List Stmt :=
    [.assign .real [BK] "__veritile_load_0" (.load .real (.ptr (.ref .ptr [BK] "p_k")) (.maskOther (.ref .bool [BK] "mask_bk") (.broadcast (.const 0) [BK]))),
     .assign .real [BK] "_k" (.castFloat .real .real (.ref .real [BK] "__veritile_load_0")),
     .assign .real [BV] "__veritile_load_1" (.load .real (.ptr (.ref .ptr [BV] "p_v")) (.maskOther (.ref .bool [BV] "mask_bv") (.broadcast (.const 0) [BV]))),
     .assign .real [BV] "_v" (.castFloat .real .real (.ref .real [BV] "__veritile_load_1")),
     .assign .real [BV] "__veritile_load_2" (.load .real (.ptr (.ref .ptr [BV] "p_do")) (.maskOther (.ref .bool [BV] "mask_bv") (.broadcast (.const 0) [BV]))),
     .assign .real [BV] "_do" (.castFloat .real .real (.ref .real [BV] "__veritile_load_2")),
     .assign .real [BK, BV] "h" (.add .real Broadcast.nil.consSame.consSame (.mul .real .scalarL (.ref .real [] "b_b") (.ref .real [BK, BV] "h")) (.mul .real Broadcast.nil.consL.consR (.expandDim 1 (.ref .real [BK] "_k")) (.expandDim 0 (.ref .real [BV] "_v")))),
     .assign .real [BK, BV] "_d_q" (.mul .real Broadcast.nil.consSame.consR (.ref .real [BK, BV] "h") (.expandDim 0 (.ref .real [BV] "_do"))),
     .assign .real [BK] "d_q" (.mul .real .scalarR (.reduceSum 1 Bool.false (.ref .real [BK, BV] "_d_q")) (.ref .real [] "scale")),
     .store .real [BK] (.ptr (.ref .ptr [BK] "p_dq")) (.castFloat .real .real (.ref .real [BK] "d_q")) (.mask (.ref .bool [BK] "mask_bk")),
     .assign .ptr [BK] "p_k" (.ptrAdd .scalarR (.ref .ptr [BK] "p_k") (.constNat DK)),
     .assign .ptr [BV] "p_do" (.ptrAdd .scalarR (.ref .ptr [BV] "p_do") (.constNat s_do_t)),
     .assign .ptr [BV] "p_v" (.ptrAdd .scalarR (.ref .ptr [BV] "p_v") (.constNat DV)),
     .assign .ptr [BK] "p_dq" (.ptrAdd .scalarR (.ref .ptr [BK] "p_dq") (.constNat DK))]
  have hLoop1 : ∀ (rem cur : Nat), cur + rem = T →
      ∀ (u₁ u₂ : BlockState) (bh : Tile .real [BK, BV]) (Q : RegionName → Nat → Prop),
        (∀ r off, P r off → Q r off) → u₁.AgreeOn Q u₂ →
        u₁.regs .nat [] "i_bh" = some (Tile.scalar i_bh) →
        u₁.regs .nat [] "i_h" = some (Tile.scalar ihVal) →
        u₁.regs .nat [] "i_k" = some (Tile.scalar i_k) →
        u₁.regs .nat [] "i_v" = some (Tile.scalar i_v) →
        u₁.regs .real [] "b_b" = some bbV →
        u₁.regs .real [] "scale" = some scV →
        u₁.regs .ptr [BK] "p_k" = some (pkAt cur) →
        u₁.regs .ptr [BV] "p_v" = some (pvAt cur) →
        u₁.regs .ptr [BV] "p_do" = some (pdoAt cur) →
        u₁.regs .ptr [BK] "p_dq" = some (pdqAt cur) →
        u₁.regs .bool [BK] "mask_bk" = some mkBK →
        u₁.regs .bool [BV] "mask_bv" = some mkBV →
        u₁.regs .real [BK, BV] "h" = some bh →
        ∃ v₁ v₂,
          stepForRangeAux "i" cur T 1 loop1Body u₁ = some v₁ ∧
          stepForRangeAux "i" cur T 1 loop1Body u₂ = some v₂ ∧
          BlockState.WriteWithin own u₁ v₁ ∧
          BlockState.WriteWithin own u₂ v₂ ∧
          v₁.AgreeOn (fun r off => Q r off ∨
            (r = dq ∧ ∃ t : Fin T, cur ≤ t.val ∧ ∃ j : Fin BK, i_k * BK + j.val < DK ∧
              off = (i_bh + i_v * B * H) * s_qk_h + i_k * BK + j.val + t.val * DK)) v₂ ∧
          v₁.regs .nat [] "i_bh" = some (Tile.scalar i_bh) ∧
          v₁.regs .nat [] "i_h" = some (Tile.scalar ihVal) ∧
          v₁.regs .nat [] "i_k" = some (Tile.scalar i_k) ∧
          v₁.regs .nat [] "i_v" = some (Tile.scalar i_v) ∧
          v₁.regs .real [] "b_b" = some bbV ∧
          v₁.regs .real [] "scale" = some scV ∧
          v₁.regs .bool [BK] "mask_bk" = some mkBK ∧
          v₁.regs .bool [BV] "mask_bv" = some mkBV := by
    intro rem
    induction rem with
    | zero =>
      intro cur hcur u₁ u₂ _ Q _ hAgU hibh hih hik hiv hbb hsc _ _ _ _ hmbk hmbv _
      refine ⟨u₁, u₂, stepForRangeAux_ge (by omega) (by omega), stepForRangeAux_ge (by omega) (by omega),
        fun _ _ _ => rfl, fun _ _ _ => rfl,
        agreeOn_mono hAgU (fun r off h => by rcases h with hQ | ⟨_, t, hle, _⟩; exact hQ; exfalso; omega),
        hibh, hih, hik, hiv, hbb, hsc, hmbk, hmbv⟩
    | succ rem ih =>
      intro cur hcur u₁ u₂ bh Q hPQ hAgU hibh hih hik hiv hbb hsc hpk hpv hpdo hpdq hmbk hmbv hbh
      have hlt : cur < T := by omega
      let a₁ := u₁.setReg "i" .nat [] (Tile.scalar cur)
      let a₂ := u₂.setReg "i" .nat [] (Tile.scalar cur)
      have hAgA : a₁.AgreeOn Q a₂ := hAgU.setReg _ _ _ _
      obtain ⟨vkRaw, hLk1, hLk2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BK])
        (ptr := .ref .ptr [BK] "p_k") (m := .ref .bool [BK] "mask_bk")
        (oth := .broadcast (.const 0) [BK]) (pad := .zero)
        (s₁ := a₁) (s₂ := a₂) (pv := pkAt cur) (mv := mkBK) (ov := zK)
        (by simp [a₁, evalOp, hpk]) (by simp [a₂, evalOp, ← hAgU.regs, hpk])
        (by simp [a₁, evalOp, hmbk]) (by simp [a₂, evalOp, ← hAgU.regs, hmbk])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have hj : i_k * BK + i.1.val < DK := by simpa [mkBK, decide_eq_true_eq] using hi
          exact hAgA.mem (hPQ _ _ (Or.inl (Or.inl ⟨Or.inr rfl, ⟨cur, hlt⟩, i.1, hj, rfl⟩))))
      let vk : Tile .real [BK] := ⟨fun i => FloatDType.cast .real .real (vkRaw.data i)⟩
      let b₁ := (a₁.setReg "__veritile_load_0" .real [BK] vkRaw).setReg "_k" .real [BK] vk
      let b₂ := (a₂.setReg "__veritile_load_0" .real [BK] vkRaw).setReg "_k" .real [BK] vk
      have hAgB : b₁.AgreeOn Q b₂ := (hAgA.setReg _ _ _ _).setReg _ _ _ _
      obtain ⟨vvRaw, hLv1, hLv2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BV])
        (ptr := .ref .ptr [BV] "p_v") (m := .ref .bool [BV] "mask_bv")
        (oth := .broadcast (.const 0) [BV]) (pad := .zero)
        (s₁ := b₁) (s₂ := b₂) (pv := pvAt cur) (mv := mkBV) (ov := zV)
        (by simp [b₁, a₁, evalOp, hpv]) (by simp [b₂, a₂, evalOp, ← hAgU.regs, hpv])
        (by simp [b₁, a₁, evalOp, hmbv]) (by simp [b₂, a₂, evalOp, ← hAgU.regs, hmbv])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have hj : i_v * BV + i.1.val < DV := by simpa [mkBV, decide_eq_true_eq] using hi
          exact hAgB.mem (hPQ _ _ (Or.inl (Or.inr (Or.inl ⟨rfl, ⟨cur, hlt⟩, i.1, hj, rfl⟩)))))
      let vv : Tile .real [BV] := ⟨fun i => FloatDType.cast .real .real (vvRaw.data i)⟩
      let c₁ := (b₁.setReg "__veritile_load_1" .real [BV] vvRaw).setReg "_v" .real [BV] vv
      let c₂ := (b₂.setReg "__veritile_load_1" .real [BV] vvRaw).setReg "_v" .real [BV] vv
      have hAgC : c₁.AgreeOn Q c₂ := (hAgB.setReg _ _ _ _).setReg _ _ _ _
      obtain ⟨vdoRaw, hLdo1, hLdo2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BV])
        (ptr := .ref .ptr [BV] "p_do") (m := .ref .bool [BV] "mask_bv")
        (oth := .broadcast (.const 0) [BV]) (pad := .zero)
        (s₁ := c₁) (s₂ := c₂) (pv := pdoAt cur) (mv := mkBV) (ov := zV)
        (by simp [c₁, b₁, a₁, evalOp, hpdo]) (by simp [c₂, b₂, a₂, evalOp, ← hAgU.regs, hpdo])
        (by simp [c₁, b₁, a₁, evalOp, hmbv]) (by simp [c₂, b₂, a₂, evalOp, ← hAgU.regs, hmbv])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have hj : i_v * BV + i.1.val < DV := by simpa [mkBV, decide_eq_true_eq] using hi
          exact hAgC.mem (hPQ _ _ (Or.inl (Or.inr (Or.inr ⟨rfl, ⟨cur, hlt⟩, i.1, hj, rfl⟩)))))
      let vdo : Tile .real [BV] := ⟨fun i => FloatDType.cast .real .real (vdoRaw.data i)⟩
      let d₁ := (c₁.setReg "__veritile_load_2" .real [BV] vdoRaw).setReg "_do" .real [BV] vdo
      let d₂ := (c₂.setReg "__veritile_load_2" .real [BV] vdoRaw).setReg "_do" .real [BV] vdo
      have hAgD : d₁.AgreeOn Q d₂ := (hAgC.setReg _ _ _ _).setReg _ _ _ _
      have hPresD : RegsPresent
          [(.real, [BV], "_do"), (.real, [BV], "_v"), (.real, [BK], "_k"),
           (.real, [BK, BV], "h"), (.real, [], "b_b"), (.real, [], "scale")] d₁ :=
        regsPresent_cons (by simp [d₁]) (regsPresent_cons (by simp [d₁, c₁])
          (regsPresent_cons (by simp [d₁, c₁, b₁]) (regsPresent_cons (by simp [d₁, c₁, b₁, a₁, hbh])
            (regsPresent_cons (by simp [d₁, c₁, b₁, a₁, hbb])
              (regsPresent_cons (by simp [d₁, c₁, b₁, a₁, hsc]) (regsPresent_nil d₁))))))
      obtain ⟨m₁, m₂, hMid1, hMid2, hmm1, hmm2, hAgM, hWantM, hKeepM⟩ :=
        stepStmts_checkPureBlockHas (retentionBwd_loop1_mid_pure BK BV) hPresD hAgD
      obtain ⟨bhNext, hBhM⟩ := Option.isSome_iff_exists.mp (hWantM .real [BK, BV] "h" (by simp))
      obtain ⟨vdqM, hVdqM⟩ := Option.isSome_iff_exists.mp (hWantM .real [BK] "d_q" (by simp))
      have hpdqM : m₁.regs .ptr [BK] "p_dq" = some (pdqAt cur) := by
        rw [hKeepM "p_dq" (by simp)]; simp [d₁, c₁, b₁, a₁, hpdq]
      have hmbkM : m₁.regs .bool [BK] "mask_bk" = some mkBK := by
        rw [hKeepM "mask_bk" (by simp)]; simp [d₁, c₁, b₁, a₁, hmbk]
      obtain ⟨w₁, w₂, hSt1, hSt2, hW1, hW2, hRegsW, hAgW⟩ := stepStmt_store_ptr_mask_agree (dt := .real) (sh := [BK])
        (ptr := .ref .ptr [BK] "p_dq") (val := .castFloat .real .real (.ref .real [BK] "d_q"))
        (m := .ref .bool [BK] "mask_bk") (s₁ := m₁) (s₂ := m₂)
        (pv := pdqAt cur) (vv := ⟨fun i => FloatDType.cast .real .real (vdqM.data i)⟩) (mv := mkBK)
        (own := own) hAgM
        (evalOp_castFloat_of (evalOp_ref_of hVdqM))
        (evalOp_castFloat_of (evalOp_ref_of (by rw [← hAgM.regs]; exact hVdqM)))
        (evalOp_ref_of hmbkM) (evalOp_ref_of (by rw [← hAgM.regs]; exact hmbkM))
        (evalOp_ref_of hpdqM) (evalOp_ref_of (by rw [← hAgM.regs]; exact hpdqM))
        (fun i hi => by
          have hj : i_k * BK + i.1.val < DK := by simpa [mkBK, decide_eq_true_eq] using hi
          exact Or.inl ⟨Or.inl rfl, ⟨cur, hlt⟩, i.1, hj, rfl⟩)
      have hStepPtr : ∀ {n : Nat} (f : Nat → Tile .ptr [n]) (reg : RegionName) (base : Fin n → Nat) (st : Nat),
          (∀ t, f t = ⟨fun i => (reg, base i.1 + t * st)⟩) →
          Tile.ptrAdd .scalarR (f cur) (Tile.scalar st) = f (cur + 1) := by
        intro n f reg base st hf; rw [hf cur, hf (cur + 1)]; apply tile_ext; intro i
        simp only [Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar]; congr 1; ring
      have hkS := hStepPtr pkAt k (fun j => i_bh * s_qk_h + i_k * BK + j.val) DK (fun _ => rfl)
      have hdoS := hStepPtr pdoAt do_ (fun j => (i_bh / H) * s_do_b + ihVal * s_do_h + (i_v * BV + j.val) * s_do_d) s_do_t (fun _ => rfl)
      have hvS := hStepPtr pvAt v (fun j => i_bh * s_vo_h + i_v * BV + j.val) DV (fun _ => rfl)
      have hdqS := hStepPtr pdqAt dq (fun j => (i_bh + i_v * B * H) * s_qk_h + i_k * BK + j.val) DK (fun _ => rfl)
      let e₁ := (((w₁.setReg "p_k" .ptr [BK] (pkAt (cur + 1))).setReg "p_do" .ptr [BV] (pdoAt (cur + 1))).setReg "p_v" .ptr [BV] (pvAt (cur + 1))).setReg "p_dq" .ptr [BK] (pdqAt (cur + 1))
      let e₂ := (((w₂.setReg "p_k" .ptr [BK] (pkAt (cur + 1))).setReg "p_do" .ptr [BV] (pdoAt (cur + 1))).setReg "p_v" .ptr [BV] (pvAt (cur + 1))).setReg "p_dq" .ptr [BK] (pdqAt (cur + 1))
      have hpkW : w₁.regs .ptr [BK] "p_k" = some (pkAt cur) := by rw [hRegsW, hKeepM "p_k" (by simp)]; simp [d₁, c₁, b₁, a₁, hpk]
      have hpdoW : w₁.regs .ptr [BV] "p_do" = some (pdoAt cur) := by rw [hRegsW, hKeepM "p_do" (by simp)]; simp [d₁, c₁, b₁, a₁, hpdo]
      have hpvW : w₁.regs .ptr [BV] "p_v" = some (pvAt cur) := by rw [hRegsW, hKeepM "p_v" (by simp)]; simp [d₁, c₁, b₁, a₁, hpv]
      have hpdqW : w₁.regs .ptr [BK] "p_dq" = some (pdqAt cur) := by rw [hRegsW]; exact hpdqM
      have hBody1 : stepStmts loop1Body a₁ = some e₁ := by
        have hPre6 : stepStmts (loop1Body.take 6) a₁ = some d₁ := by
          dsimp only [loop1Body, List.take]
          rw [stepStmts_cons_some (stepStmt_assign_some hLk1)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vk) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
          rw [stepStmts_cons_some (stepStmt_assign_some hLv1)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vv) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
          rw [stepStmts_cons_some (stepStmt_assign_some hLdo1)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vdo) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
          exact stepStmts_nil_some d₁
        have hTail5 : stepStmts (loop1Body.drop 9) m₁ = some e₁ := by
          dsimp only [loop1Body, List.drop]
          rw [stepStmts_cons_some hSt1]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pkAt (cur + 1)) (by simp [evalOp, hpkW, hkS]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pdoAt (cur + 1)) (by simp [evalOp, hpdoW, hdoS]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pvAt (cur + 1)) (by simp [evalOp, hpvW, hvS]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pdqAt (cur + 1)) (by simp [evalOp, hpdqW, hdqS]))]
          exact stepStmts_nil_some e₁
        rw [list_split3 loop1Body 6 9 (by decide)]
        exact stepStmts_append_some (stepStmts_append_some hPre6 hMid1) hTail5
      have hBody2 : stepStmts loop1Body a₂ = some e₂ := by
        have hPre6 : stepStmts (loop1Body.take 6) a₂ = some d₂ := by
          dsimp only [loop1Body, List.take]
          rw [stepStmts_cons_some (stepStmt_assign_some hLk2)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vk) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
          rw [stepStmts_cons_some (stepStmt_assign_some hLv2)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vv) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
          rw [stepStmts_cons_some (stepStmt_assign_some hLdo2)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vdo) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
          exact stepStmts_nil_some d₂
        have hTail5 : stepStmts (loop1Body.drop 9) m₂ = some e₂ := by
          dsimp only [loop1Body, List.drop]
          rw [stepStmts_cons_some hSt2]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pkAt (cur + 1)) (by simp [evalOp, ← hAgW.regs, hpkW, hkS]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pdoAt (cur + 1)) (by simp [evalOp, ← hAgW.regs, hpdoW, hdoS]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pvAt (cur + 1)) (by simp [evalOp, ← hAgW.regs, hpvW, hvS]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pdqAt (cur + 1)) (by simp [evalOp, ← hAgW.regs, hpdqW, hdqS]))]
          exact stepStmts_nil_some e₂
        rw [list_split3 loop1Body 6 9 (by decide)]
        exact stepStmts_append_some (stepStmts_append_some hPre6 hMid2) hTail5
      let Q' : RegionName → Nat → Prop := fun r off =>
        Q r off ∨ ∃ i : TileIndex [BK], mkBK.data i = Bool.true ∧ (pdqAt cur).data i = (r, off)
      have hAgE : e₁.AgreeOn Q' e₂ := (((hAgW.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      obtain ⟨v₁, v₂, hv1, hv2, hWv1, hWv2, hAgV, hvibh, hvih, hvik, hviv, hvbb, hvsc, hvmbk, hvmbv⟩ :=
        ih (cur + 1) (by omega) e₁ e₂ bhNext Q' (fun r off hr => Or.inl (hPQ r off hr)) hAgE
          (by simp [e₁, hRegsW, hKeepM "i_bh" (by simp), d₁, c₁, b₁, a₁, hibh])
          (by simp [e₁, hRegsW, hKeepM "i_h" (by simp), d₁, c₁, b₁, a₁, hih])
          (by simp [e₁, hRegsW, hKeepM "i_k" (by simp), d₁, c₁, b₁, a₁, hik])
          (by simp [e₁, hRegsW, hKeepM "i_v" (by simp), d₁, c₁, b₁, a₁, hiv])
          (by simp [e₁, hRegsW, hKeepM "b_b" (by simp), d₁, c₁, b₁, a₁, hbb])
          (by simp [e₁, hRegsW, hKeepM "scale" (by simp), d₁, c₁, b₁, a₁, hsc])
          (by simp [e₁]) (by simp [e₁]) (by simp [e₁]) (by simp [e₁])
          (by simp [e₁, hRegsW, hmbkM])
          (by simp [e₁, hRegsW, hKeepM "mask_bv" (by simp), d₁, c₁, b₁, a₁, hmbv])
          (by simp [e₁, hRegsW, hBhM])
      refine ⟨v₁, v₂, ?_, ?_, ?_, ?_, ?_, hvibh, hvih, hvik, hviv, hvbb, hvsc, hvmbk, hvmbv⟩
      · rw [stepForRangeAux_lt (by omega) hlt, hBody1]; exact hv1
      · rw [stepForRangeAux_lt (by omega) hlt, hBody2]; exact hv2
      · intro r off hnot
        calc u₁.mem r off = m₁.mem r off := (congrFun (congrFun hmm1 r) off).symm
          _ = w₁.mem r off := hW1 r off hnot
          _ = v₁.mem r off := hWv1 r off hnot
      · intro r off hnot
        calc u₂.mem r off = m₂.mem r off := (congrFun (congrFun hmm2 r) off).symm
          _ = w₂.mem r off := hW2 r off hnot
          _ = v₂.mem r off := hWv2 r off hnot
      · refine agreeOn_mono hAgV fun r off h => ?_
        rcases h with hQ | ⟨hr, t, hle, j, hj, ho⟩
        · exact Or.inl (Or.inl hQ)
        · by_cases heq : t.val = cur
          · refine Or.inl (Or.inr ⟨(j, PUnit.unit), ?_, ?_⟩)
            · simpa [mkBK, decide_eq_true_eq] using hj
            · exact Prod.ext hr.symm (by rw [← heq]; exact ho.symm)
          · exact Or.inr ⟨hr, t, by omega, j, hj, ho⟩
  obtain ⟨v₁, v₂, hv1, hv2, hWv1, hWv2, hAgV, hvibh, hvih, hvik, hviv, hvbb, hvsc, hvmbk, hvmbv⟩ :=
    hLoop1 T 0 (Nat.zero_add T) t₁ t₂ h0 P (fun _ _ h => h) hAgT
      hTibh hTih hTik hTiv hTbb hTsc hTpk hTpv hTpdo hTpdq hTmbk hTmbv hTh
  let P1 : RegionName → Nat → Prop := fun r off =>
    P r off ∨ (r = dq ∧ ∃ t : Fin T, 0 ≤ t.val ∧ ∃ j : Fin BK, i_k * BK + j.val < DK ∧
      off = (i_bh + i_v * B * H) * s_qk_h + i_k * BK + j.val + t.val * DK)
  -- Middle segment (stmts 13..20): debug_barrier + 6 pointer re-inits + `d_h = zeros`
  let mid (s : BlockState) : BlockState :=
    s |>.setReg "p_q" .ptr [BK] (pqAt (T - 1))
      |>.setReg "p_k" .ptr [BK] (pkAt (T - 1))
      |>.setReg "p_do" .ptr [BV] (pdoAt (T - 1))
      |>.setReg "p_v" .ptr [BV] (pvAt (T - 1))
      |>.setReg "p_dk" .ptr [BK] (pdkAt (T - 1))
      |>.setReg "p_dv" .ptr [BV] (pdvAt (T - 1))
      |>.setReg "d_h" .real [BK, BV] zKV
  have hMid8 : ∀ s : BlockState,
      s.regs .nat [] "i_bh" = some (Tile.scalar i_bh) →
      s.regs .nat [] "i_h" = some (Tile.scalar ihVal) →
      s.regs .nat [] "i_k" = some (Tile.scalar i_k) →
      s.regs .nat [] "i_v" = some (Tile.scalar i_v) →
      stepStmts ((kBody.drop 13).take 8) s = some (mid s) := by
    intro s hibh hih hik hiv
    have hTge : 1 ≤ T := hT
    change stepStmts [_, _, _, _, _, _, _, _] s = some (mid s)
    rw [stepStmts_cons_some (stepStmt_ifThen_false (by simp [evalOp]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := pqAt (T - 1)) (by
      simp [evalOp, hibh, hik, Tile.bop, Tile.cop, Tile.ptrAdd, NumericDType.mul, NumericDType.add,
        NumericDType.sub, ComparableDType.ge, Broadcast.leftIndex, Broadcast.rightIndex,
        TileShape.allIndices, hTge]; apply tile_ext; intro i; simp [pqAt]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := pkAt (T - 1)) (by
      simp [evalOp, hibh, hik, Tile.bop, Tile.cop, Tile.ptrAdd, NumericDType.mul, NumericDType.add,
        NumericDType.sub, ComparableDType.ge, Broadcast.leftIndex, Broadcast.rightIndex,
        TileShape.allIndices, hTge]; apply tile_ext; intro i; simp [pkAt]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := pdoAt (T - 1)) (by
      simp [evalOp, hibh, hih, hiv, Tile.bop, Tile.cop, Tile.ptrAdd, IntegralDType.floorDiv,
        NumericDType.mul, NumericDType.add, NumericDType.sub, ComparableDType.ge, ComparableDType.ne,
        Broadcast.leftIndex, Broadcast.rightIndex, TileShape.allIndices, hTge, hHne]
      apply tile_ext; intro i; simp [pdoAt]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := pvAt (T - 1)) (by
      simp [evalOp, hibh, hiv, Tile.bop, Tile.cop, Tile.ptrAdd, NumericDType.mul, NumericDType.add,
        NumericDType.sub, ComparableDType.ge, Broadcast.leftIndex, Broadcast.rightIndex,
        TileShape.allIndices, hTge]; apply tile_ext; intro i; simp [pvAt]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := pdkAt (T - 1)) (by
      simp [evalOp, hibh, hik, hiv, Tile.bop, Tile.cop, Tile.ptrAdd, NumericDType.mul, NumericDType.add,
        NumericDType.sub, ComparableDType.ge, Broadcast.leftIndex, Broadcast.rightIndex,
        TileShape.allIndices, hTge]; apply tile_ext; intro i; simp [pdkAt]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := pdvAt (T - 1)) (by
      simp [evalOp, hibh, hik, hiv, Tile.bop, Tile.cop, Tile.ptrAdd, NumericDType.mul, NumericDType.add,
        NumericDType.sub, ComparableDType.ge, Broadcast.leftIndex, Broadcast.rightIndex,
        TileShape.allIndices, hTge]; apply tile_ext; intro i; simp [pdvAt]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := zKV) (by simp [evalOp]; rfl))]
    exact stepStmts_nil_some (mid s)
  have hAgM0 : (mid v₁).AgreeOn P1 (mid v₂) :=
    hAgV |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
         |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
  -- Optional final gradient load (stmt 21)
  have hDfStep : ∃ dh0 r₁ r₂,
      stepStmts ((kBody.drop 21).take 1) (mid v₁) = some r₁ ∧
      stepStmts ((kBody.drop 21).take 1) (mid v₂) = some r₂ ∧
      r₁.mem = v₁.mem ∧ r₂.mem = v₂.mem ∧ r₁.AgreeOn P1 r₂ ∧
      r₁.regs .real [] "b_b" = some bbV ∧
      r₁.regs .real [] "scale" = some scV ∧
      r₁.regs .ptr [BK] "p_q" = some (pqAt (T - 1)) ∧
      r₁.regs .ptr [BK] "p_k" = some (pkAt (T - 1)) ∧
      r₁.regs .ptr [BV] "p_v" = some (pvAt (T - 1)) ∧
      r₁.regs .ptr [BV] "p_do" = some (pdoAt (T - 1)) ∧
      r₁.regs .ptr [BK] "p_dk" = some (pdkAt (T - 1)) ∧
      r₁.regs .ptr [BV] "p_dv" = some (pdvAt (T - 1)) ∧
      r₁.regs .bool [BK] "mask_bk" = some mkBK ∧
      r₁.regs .bool [BV] "mask_bv" = some mkBV ∧
      r₁.regs .real [BK, BV] "d_h" = some dh0 := by
    cases hFG : USE_FINAL_GRAD
    · refine ⟨zKV, mid v₁, mid v₂,
        by change stepStmts [_] _ = _; rw [stepStmts_cons_some (stepStmt_ifThen_false (by simp [evalOp, hFG]))]; exact stepStmts_nil_some _,
        by change stepStmts [_] _ = _; rw [stepStmts_cons_some (stepStmt_ifThen_false (by simp [evalOp, hFG]))]; exact stepStmts_nil_some _,
        rfl, rfl, hAgM0, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
        simp [mid, hvbb, hvsc, hvmbk, hvmbv]
    · let p1 := (mid v₁).setReg "p_df" .ptr [BK, BV] pDfV
      let p2 := (mid v₂).setReg "p_df" .ptr [BK, BV] pDfV
      have hMkDf : ∀ s : BlockState,
          s.regs .bool [BK] "mask_bk" = some mkBK → s.regs .bool [BV] "mask_bv" = some mkBV →
          evalOp (.boolAnd Broadcast.nil.consL.consR (.expandDim ⟨1, by simp⟩ (.ref .bool [BK] "mask_bk"))
            (.expandDim ⟨0, by simp⟩ (.ref .bool [BV] "mask_bv"))) s = some mkKV := by
        intro s h1 h2
        simp only [evalOp, evalOp_expandDim_zero, evalOp_expandDim_one, evalOp_expandDim_ofNat0,
          evalOp_expandDim_ofNat1, h1, h2, Bind.bind, Option.bind, pure, Pure.pure, Option.some.injEq]
        apply tile_ext; intro i
        simp [Tile.bop, Tile.expandDim, dropInsertedIndex_mk0, dropInsertedIndex_mk1,
          dropInsertedIndex_ofNat0, dropInsertedIndex_ofNat1,
          Broadcast.leftIndex, Broadcast.rightIndex, mkBK, mkBV, mkKV]; rfl
      obtain ⟨vdfRaw, hLdf1, hLdf2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BK, BV])
        (ptr := .ref .ptr [BK, BV] "p_df")
        (m := .boolAnd Broadcast.nil.consL.consR (.expandDim ⟨1, by simp⟩ (.ref .bool [BK] "mask_bk")) (.expandDim ⟨0, by simp⟩ (.ref .bool [BV] "mask_bv")))
        (oth := .broadcast (.const 0) [BK, BV]) (pad := .zero)
        (s₁ := p1) (s₂ := p2) (pv := pDfV) (mv := mkKV) (ov := zKV)
        (by simp [p1, evalOp]) (by simp [p2, evalOp])
        (hMkDf p1 (by simp [p1, mid, hvmbk]) (by simp [p1, mid, hvmbv]))
        (hMkDf p2 (by simp [p2, mid, ← hAgV.regs, hvmbk]) (by simp [p2, mid, ← hAgV.regs, hvmbv]))
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have ⟨hk, hv⟩ : i_k * BK + i.1.val < DK ∧ i_v * BV + i.2.1.val < DV := by
            simpa [mkKV, Bool.and_eq_true, decide_eq_true_eq] using hi
          exact hAgM0.mem (Or.inl (Or.inr (Or.inr ⟨hFG, rfl, i.1, i.2.1, hk, hv, rfl⟩))))
      let dh0 : Tile .real [BK, BV] := ⟨fun i => FloatDType.cast .real .real (vdfRaw.data i)⟩
      let r₁ := (p1.setReg "__veritile_load_3" .real [BK, BV] vdfRaw).setReg "d_h" .real [BK, BV] dh0
      let r₂ := (p2.setReg "__veritile_load_3" .real [BK, BV] vdfRaw).setReg "d_h" .real [BK, BV] dh0
      have hpDfEval : ∀ s : BlockState,
          s.regs .nat [] "i_bh" = some (Tile.scalar i_bh) →
          s.regs .nat [] "i_h" = some (Tile.scalar ihVal) →
          s.regs .nat [] "i_k" = some (Tile.scalar i_k) →
          s.regs .nat [] "i_v" = some (Tile.scalar i_v) →
          evalOp (.ptrAdd .scalarL (.ptrBase d_final_state)
            (.add .nat Broadcast.nil.consL.consR
              (.add .nat .scalarL
                (.add .nat .nil
                  (.mul .nat .nil (.floorDiv .nat .nil (.ref .nat [] "i_bh")
                    ((Op.ne .nat .nil (.constNat H) (.constNat 0)).natRequire (.constNat H))) (.constNat s_df_b))
                  (.mul .nat .nil (.ref .nat [] "i_h") (.constNat s_df_h)))
                (.mul .nat .scalarR
                  (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_k") (.constNat BK)) (.expandDim ⟨1, by simp⟩ (.arange BK)))
                  (.constNat s_df_k)))
              (.mul .nat .scalarR
                (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "i_v") (.constNat BV)) (.expandDim ⟨0, by simp⟩ (.arange BV)))
                (.constNat s_df_v)))) s = some pDfV := by
        intro s hibh hih hik hiv
        simp only [evalOp, hibh, hih, hik, hiv, Bind.bind, Option.bind,
          pure, Pure.pure, Tile.cop, Tile.scalar, ComparableDType.ne, Broadcast.leftIndex, Broadcast.rightIndex,
          TileShape.allIndices, List.all_cons, List.all_nil, Bool.and_true, decide_eq_true_eq]
        rw [if_pos hHne, evalOp_expandDim_arange_mk1, evalOp_expandDim_arange_mk0]
        simp only [Option.bind, Option.some.injEq]
        apply tile_ext; intro i
        simp [Tile.bop, Tile.ptrAdd, Tile.expandDim, Tile.vec, dropInsertedIndex_mk0,
          dropInsertedIndex_mk1, dropInsertedIndex_ofNat0, dropInsertedIndex_ofNat1,
          IntegralDType.floorDiv, NumericDType.mul, NumericDType.add,
          Broadcast.leftIndex, Broadcast.rightIndex, pDfV]
      refine ⟨dh0, r₁, r₂, ?_, ?_, rfl, rfl, ((hAgM0.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _,
        ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · change stepStmts [_] _ = _
        rw [stepStmts_cons_some (by
          rw [stepStmt_ifThen_true (by simp [evalOp, hFG])]
          exact stepStmts_cons_of (stepStmt_assign_some (hpDfEval (mid v₁) (by simp [mid, hvibh]) (by simp [mid, hvih]) (by simp [mid, hvik]) (by simp [mid, hviv])))
            (stepStmts_cons_of (stepStmt_assign_some hLdf1)
              (stepStmts_cons_of (stepStmt_assign_some (v := dh0) (evalOp_castFloat_of (evalOp_ref_of (by simp))))
                (stepStmts_nil_some r₁))))]
        exact stepStmts_nil_some r₁
      · change stepStmts [_] _ = _
        rw [stepStmts_cons_some (by
          rw [stepStmt_ifThen_true (by simp [evalOp, hFG])]
          exact stepStmts_cons_of (stepStmt_assign_some (hpDfEval (mid v₂) (by simp [mid, ← hAgV.regs, hvibh]) (by simp [mid, ← hAgV.regs, hvih]) (by simp [mid, ← hAgV.regs, hvik]) (by simp [mid, ← hAgV.regs, hviv])))
            (stepStmts_cons_of (stepStmt_assign_some hLdf2)
              (stepStmts_cons_of (stepStmt_assign_some (v := dh0) (evalOp_castFloat_of (evalOp_ref_of (by simp))))
                (stepStmts_nil_some r₂))))]
        exact stepStmts_nil_some r₂
      all_goals simp [r₁, p1, mid, hvbb, hvsc, hvmbk, hvmbv]
  obtain ⟨dh0, r₁, r₂, hDf1, hDf2, hrm1, hrm2, hAgR, hRbb, hRsc, hRpq, hRpk, hRpv, hRpdo,
    hRpdk, hRpdv, hRmbk, hRmbv, hRdh⟩ := hDfStep
  -- Loop 2 (stmt 22): reverse pass writing `dk` and `dv`
  let loop2Body : List Stmt :=
    [.assign .real [BV] "__veritile_load_4" (.load .real (.ptr (.ref .ptr [BV] "p_do")) (.maskOther (.ref .bool [BV] "mask_bv") (.broadcast (.const 0) [BV]))),
     .assign .real [BV] "_do" (.castFloat .real .real (.ref .real [BV] "__veritile_load_4")),
     .assign .real [BK] "__veritile_load_5" (.load .real (.ptr (.ref .ptr [BK] "p_q")) (.maskOther (.ref .bool [BK] "mask_bk") (.broadcast (.const 0) [BK]))),
     .assign .real [BK] "_q" (.mul .real .scalarR (.castFloat .real .real (.ref .real [BK] "__veritile_load_5")) (.ref .real [] "scale")),
     .assign .real [BK] "__veritile_load_6" (.load .real (.ptr (.ref .ptr [BK] "p_k")) (.maskOther (.ref .bool [BK] "mask_bk") (.broadcast (.const 0) [BK]))),
     .assign .real [BK] "_k" (.castFloat .real .real (.ref .real [BK] "__veritile_load_6")),
     .assign .real [BV] "__veritile_load_7" (.load .real (.ptr (.ref .ptr [BV] "p_v")) (.maskOther (.ref .bool [BV] "mask_bv") (.broadcast (.const 0) [BV]))),
     .assign .real [BV] "_v" (.castFloat .real .real (.ref .real [BV] "__veritile_load_7")),
     .assign .real [BK, BV] "d_h" (.add .real Broadcast.nil.consSame.consSame (.ref .real [BK, BV] "d_h") (.mul .real Broadcast.nil.consL.consR (.expandDim 1 (.ref .real [BK] "_q")) (.expandDim 0 (.ref .real [BV] "_do")))),
     .assign .real [BK] "d_k" (.reduceSum 1 Bool.false (.mul .real Broadcast.nil.consSame.consR (.ref .real [BK, BV] "d_h") (.expandDim 0 (.ref .real [BV] "_v")))),
     .assign .real [BV] "d_v" (.reduceSum 0 Bool.false (.mul .real Broadcast.nil.consR.consSame (.ref .real [BK, BV] "d_h") (.expandDim 1 (.ref .real [BK] "_k")))),
     .assign .real [BK, BV] "d_h" (.mul .real .scalarR (.ref .real [BK, BV] "d_h") (.ref .real [] "b_b")),
     .store .real [BK] (.ptr (.ref .ptr [BK] "p_dk")) (.castFloat .real .real (.ref .real [BK] "d_k")) (.mask (.ref .bool [BK] "mask_bk")),
     .store .real [BV] (.ptr (.ref .ptr [BV] "p_dv")) (.castFloat .real .real (.ref .real [BV] "d_v")) (.mask (.ref .bool [BV] "mask_bv")),
     .assign .ptr [BV] "p_do" (.ptrSub .scalarR (.ref .ptr [BV] "p_do") (.constNat s_do_t)),
     .assign .ptr [BK] "p_q" (.ptrSub .scalarR (.ref .ptr [BK] "p_q") (.constNat DK)),
     .assign .ptr [BK] "p_k" (.ptrSub .scalarR (.ref .ptr [BK] "p_k") (.constNat DK)),
     .assign .ptr [BV] "p_v" (.ptrSub .scalarR (.ref .ptr [BV] "p_v") (.constNat DV)),
     .assign .ptr [BK] "p_dk" (.ptrSub .scalarR (.ref .ptr [BK] "p_dk") (.constNat DK)),
     .assign .ptr [BV] "p_dv" (.ptrSub .scalarR (.ref .ptr [BV] "p_dv") (.constNat DV))]
  have hLoop2 : ∀ (rem cur : Nat), cur + rem = T →
      ∀ (u₁ u₂ : BlockState) (bdh : Tile .real [BK, BV]) (Q : RegionName → Nat → Prop),
        (∀ r off, P r off → Q r off) → u₁.AgreeOn Q u₂ →
        u₁.regs .real [] "b_b" = some bbV →
        u₁.regs .real [] "scale" = some scV →
        (0 < rem → u₁.regs .ptr [BK] "p_q" = some (pqAt (rem - 1))) →
        (0 < rem → u₁.regs .ptr [BK] "p_k" = some (pkAt (rem - 1))) →
        (0 < rem → u₁.regs .ptr [BV] "p_v" = some (pvAt (rem - 1))) →
        (0 < rem → u₁.regs .ptr [BV] "p_do" = some (pdoAt (rem - 1))) →
        (0 < rem → u₁.regs .ptr [BK] "p_dk" = some (pdkAt (rem - 1))) →
        (0 < rem → u₁.regs .ptr [BV] "p_dv" = some (pdvAt (rem - 1))) →
        u₁.regs .bool [BK] "mask_bk" = some mkBK →
        u₁.regs .bool [BV] "mask_bv" = some mkBV →
        u₁.regs .real [BK, BV] "d_h" = some bdh →
        ∃ f₁ f₂,
          stepForLoopAux "_" cur T loop2Body u₁ = some f₁ ∧
          stepForLoopAux "_" cur T loop2Body u₂ = some f₂ ∧
          BlockState.WriteWithin own u₁ f₁ ∧
          BlockState.WriteWithin own u₂ f₂ ∧
          f₁.AgreeOn (fun r off => Q r off ∨
            ((r = dk ∧ ∃ t : Fin T, t.val < rem ∧ ∃ j : Fin BK, i_k * BK + j.val < DK ∧
                off = (i_bh + i_v * B * H) * s_qk_h + i_k * BK + j.val + t.val * DK) ∨
             (r = dv ∧ ∃ t : Fin T, t.val < rem ∧ ∃ j : Fin BV, i_v * BV + j.val < DV ∧
                off = (i_bh + i_k * B * H) * s_vo_h + i_v * BV + j.val + t.val * DV))) f₂ := by
    intro rem
    induction rem with
    | zero =>
      intro cur hcur u₁ u₂ _ Q _ hAgU _ _ _ _ _ _ _ _ _ _ _
      refine ⟨u₁, u₂, stepForLoopAux_ge (by omega), stepForLoopAux_ge (by omega),
        fun _ _ _ => rfl, fun _ _ _ => rfl,
        agreeOn_mono hAgU (fun r off h => by
          rcases h with hQ | (⟨_, t, hlt, _⟩ | ⟨_, t, hlt, _⟩)
          · exact hQ
          · exfalso; omega
          · exfalso; omega)⟩
    | succ rem ih =>
      intro cur hcur u₁ u₂ bdh Q hPQ hAgU hbb hsc hpqG hpkG hpvG hpdoG hpdkG hpdvG hmbk hmbv hdh
      have hlt : cur < T := by omega
      have hremT : rem < T := by omega
      have hpq : u₁.regs .ptr [BK] "p_q" = some (pqAt rem) := by simpa using hpqG (Nat.zero_lt_succ rem)
      have hpk : u₁.regs .ptr [BK] "p_k" = some (pkAt rem) := by simpa using hpkG (Nat.zero_lt_succ rem)
      have hpv : u₁.regs .ptr [BV] "p_v" = some (pvAt rem) := by simpa using hpvG (Nat.zero_lt_succ rem)
      have hpdo : u₁.regs .ptr [BV] "p_do" = some (pdoAt rem) := by simpa using hpdoG (Nat.zero_lt_succ rem)
      have hpdk : u₁.regs .ptr [BK] "p_dk" = some (pdkAt rem) := by simpa using hpdkG (Nat.zero_lt_succ rem)
      have hpdv : u₁.regs .ptr [BV] "p_dv" = some (pdvAt rem) := by simpa using hpdvG (Nat.zero_lt_succ rem)
      let a₁ := u₁.setReg "_" .nat [] (Tile.scalar cur)
      let a₂ := u₂.setReg "_" .nat [] (Tile.scalar cur)
      have hAgA : a₁.AgreeOn Q a₂ := hAgU.setReg _ _ _ _
      obtain ⟨vdoRaw, hLdo1, hLdo2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BV])
        (ptr := .ref .ptr [BV] "p_do") (m := .ref .bool [BV] "mask_bv")
        (oth := .broadcast (.const 0) [BV]) (pad := .zero)
        (s₁ := a₁) (s₂ := a₂) (pv := pdoAt rem) (mv := mkBV) (ov := zV)
        (by simp [a₁, evalOp, hpdo]) (by simp [a₂, evalOp, ← hAgU.regs, hpdo])
        (by simp [a₁, evalOp, hmbv]) (by simp [a₂, evalOp, ← hAgU.regs, hmbv])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have hj : i_v * BV + i.1.val < DV := by simpa [mkBV, decide_eq_true_eq] using hi
          exact hAgA.mem (hPQ _ _ (Or.inl (Or.inr (Or.inr ⟨rfl, ⟨rem, hremT⟩, i.1, hj, rfl⟩)))))
      let vdo : Tile .real [BV] := ⟨fun i => FloatDType.cast .real .real (vdoRaw.data i)⟩
      let b₁ := (a₁.setReg "__veritile_load_4" .real [BV] vdoRaw).setReg "_do" .real [BV] vdo
      let b₂ := (a₂.setReg "__veritile_load_4" .real [BV] vdoRaw).setReg "_do" .real [BV] vdo
      have hAgB : b₁.AgreeOn Q b₂ := (hAgA.setReg _ _ _ _).setReg _ _ _ _
      obtain ⟨vqRaw, hLq1, hLq2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BK])
        (ptr := .ref .ptr [BK] "p_q") (m := .ref .bool [BK] "mask_bk")
        (oth := .broadcast (.const 0) [BK]) (pad := .zero)
        (s₁ := b₁) (s₂ := b₂) (pv := pqAt rem) (mv := mkBK) (ov := zK)
        (by simp [b₁, a₁, evalOp, hpq]) (by simp [b₂, a₂, evalOp, ← hAgU.regs, hpq])
        (by simp [b₁, a₁, evalOp, hmbk]) (by simp [b₂, a₂, evalOp, ← hAgU.regs, hmbk])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have hj : i_k * BK + i.1.val < DK := by simpa [mkBK, decide_eq_true_eq] using hi
          exact hAgB.mem (hPQ _ _ (Or.inl (Or.inl ⟨Or.inl rfl, ⟨rem, hremT⟩, i.1, hj, rfl⟩))))
      let vq : Tile .real [BK] := Tile.bop NumericDType.real.mul .scalarR
        ⟨fun i => FloatDType.cast .real .real (vqRaw.data i)⟩ scV
      let c₁ := (b₁.setReg "__veritile_load_5" .real [BK] vqRaw).setReg "_q" .real [BK] vq
      let c₂ := (b₂.setReg "__veritile_load_5" .real [BK] vqRaw).setReg "_q" .real [BK] vq
      have hAgC : c₁.AgreeOn Q c₂ := (hAgB.setReg _ _ _ _).setReg _ _ _ _
      obtain ⟨vkRaw, hLk1, hLk2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BK])
        (ptr := .ref .ptr [BK] "p_k") (m := .ref .bool [BK] "mask_bk")
        (oth := .broadcast (.const 0) [BK]) (pad := .zero)
        (s₁ := c₁) (s₂ := c₂) (pv := pkAt rem) (mv := mkBK) (ov := zK)
        (by simp [c₁, b₁, a₁, evalOp, hpk]) (by simp [c₂, b₂, a₂, evalOp, ← hAgU.regs, hpk])
        (by simp [c₁, b₁, a₁, evalOp, hmbk]) (by simp [c₂, b₂, a₂, evalOp, ← hAgU.regs, hmbk])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have hj : i_k * BK + i.1.val < DK := by simpa [mkBK, decide_eq_true_eq] using hi
          exact hAgC.mem (hPQ _ _ (Or.inl (Or.inl ⟨Or.inr rfl, ⟨rem, hremT⟩, i.1, hj, rfl⟩))))
      let vk : Tile .real [BK] := ⟨fun i => FloatDType.cast .real .real (vkRaw.data i)⟩
      let d₁ := (c₁.setReg "__veritile_load_6" .real [BK] vkRaw).setReg "_k" .real [BK] vk
      let d₂ := (c₂.setReg "__veritile_load_6" .real [BK] vkRaw).setReg "_k" .real [BK] vk
      have hAgD : d₁.AgreeOn Q d₂ := (hAgC.setReg _ _ _ _).setReg _ _ _ _
      obtain ⟨vvRaw, hLv1, hLv2⟩ := evalOp_load_ptr_maskOther_agree (dt := .real) (sh := [BV])
        (ptr := .ref .ptr [BV] "p_v") (m := .ref .bool [BV] "mask_bv")
        (oth := .broadcast (.const 0) [BV]) (pad := .zero)
        (s₁ := d₁) (s₂ := d₂) (pv := pvAt rem) (mv := mkBV) (ov := zV)
        (by simp [d₁, c₁, b₁, a₁, evalOp, hpv]) (by simp [d₂, c₂, b₂, a₂, evalOp, ← hAgU.regs, hpv])
        (by simp [d₁, c₁, b₁, a₁, evalOp, hmbv]) (by simp [d₂, c₂, b₂, a₂, evalOp, ← hAgU.regs, hmbv])
        (by simp [evalOp]; rfl) (by simp [evalOp]; rfl)
        (fun i hi => by
          have hj : i_v * BV + i.1.val < DV := by simpa [mkBV, decide_eq_true_eq] using hi
          exact hAgD.mem (hPQ _ _ (Or.inl (Or.inr (Or.inl ⟨rfl, ⟨rem, hremT⟩, i.1, hj, rfl⟩)))))
      let vv : Tile .real [BV] := ⟨fun i => FloatDType.cast .real .real (vvRaw.data i)⟩
      let e₁ := (d₁.setReg "__veritile_load_7" .real [BV] vvRaw).setReg "_v" .real [BV] vv
      let e₂ := (d₂.setReg "__veritile_load_7" .real [BV] vvRaw).setReg "_v" .real [BV] vv
      have hAgE : e₁.AgreeOn Q e₂ := (hAgD.setReg _ _ _ _).setReg _ _ _ _
      have hPresE : RegsPresent
          [(.real, [BV], "_v"), (.real, [BK], "_k"), (.real, [BK], "_q"), (.real, [BV], "_do"),
           (.real, [BK, BV], "d_h"), (.real, [], "b_b")] e₁ :=
        regsPresent_cons (by simp [e₁]) (regsPresent_cons (by simp [e₁, d₁])
          (regsPresent_cons (by simp [e₁, d₁, c₁]) (regsPresent_cons (by simp [e₁, d₁, c₁, b₁])
            (regsPresent_cons (by simp [e₁, d₁, c₁, b₁, a₁, hdh])
              (regsPresent_cons (by simp [e₁, d₁, c₁, b₁, a₁, hbb]) (regsPresent_nil e₁))))))
      obtain ⟨m₁, m₂, hMid1, hMid2, hmm1, hmm2, hAgM, hWantM, hKeepM⟩ :=
        stepStmts_checkPureBlockHas (retentionBwd_loop2_mid_pure BK BV) hPresE hAgE
      obtain ⟨dhNext, hDhM⟩ := Option.isSome_iff_exists.mp (hWantM .real [BK, BV] "d_h" (by simp))
      obtain ⟨vdkM, hVdkM⟩ := Option.isSome_iff_exists.mp (hWantM .real [BK] "d_k" (by simp))
      obtain ⟨vdvM, hVdvM⟩ := Option.isSome_iff_exists.mp (hWantM .real [BV] "d_v" (by simp))
      have hpdkM : m₁.regs .ptr [BK] "p_dk" = some (pdkAt rem) := by
        rw [hKeepM "p_dk" (by simp)]; simp [e₁, d₁, c₁, b₁, a₁, hpdk]
      have hpdvM : m₁.regs .ptr [BV] "p_dv" = some (pdvAt rem) := by
        rw [hKeepM "p_dv" (by simp)]; simp [e₁, d₁, c₁, b₁, a₁, hpdv]
      have hmbkM : m₁.regs .bool [BK] "mask_bk" = some mkBK := by
        rw [hKeepM "mask_bk" (by simp)]; simp [e₁, d₁, c₁, b₁, a₁, hmbk]
      have hmbvM : m₁.regs .bool [BV] "mask_bv" = some mkBV := by
        rw [hKeepM "mask_bv" (by simp)]; simp [e₁, d₁, c₁, b₁, a₁, hmbv]
      obtain ⟨w1₁, w1₂, hSt1_1, hSt1_2, hW1_1, hW1_2, hRegsW1, hAgW1⟩ :=
        stepStmt_store_ptr_mask_agree (dt := .real) (sh := [BK])
          (ptr := .ref .ptr [BK] "p_dk") (val := .castFloat .real .real (.ref .real [BK] "d_k"))
          (m := .ref .bool [BK] "mask_bk") (s₁ := m₁) (s₂ := m₂)
          (pv := pdkAt rem) (vv := ⟨fun i => FloatDType.cast .real .real (vdkM.data i)⟩) (mv := mkBK)
          (own := own) hAgM
          (evalOp_castFloat_of (evalOp_ref_of hVdkM))
          (evalOp_castFloat_of (evalOp_ref_of (by rw [← hAgM.regs]; exact hVdkM)))
          (evalOp_ref_of hmbkM) (evalOp_ref_of (by rw [← hAgM.regs]; exact hmbkM))
          (evalOp_ref_of hpdkM) (evalOp_ref_of (by rw [← hAgM.regs]; exact hpdkM))
          (fun i hi => by
            have hj : i_k * BK + i.1.val < DK := by simpa [mkBK, decide_eq_true_eq] using hi
            exact Or.inl ⟨Or.inr rfl, ⟨rem, hremT⟩, i.1, hj, rfl⟩)
      obtain ⟨w2₁, w2₂, hSt2_1, hSt2_2, hW2_1, hW2_2, hRegsW2, hAgW2⟩ :=
        stepStmt_store_ptr_mask_agree (dt := .real) (sh := [BV])
          (ptr := .ref .ptr [BV] "p_dv") (val := .castFloat .real .real (.ref .real [BV] "d_v"))
          (m := .ref .bool [BV] "mask_bv") (s₁ := w1₁) (s₂ := w1₂)
          (pv := pdvAt rem) (vv := ⟨fun i => FloatDType.cast .real .real (vdvM.data i)⟩) (mv := mkBV)
          (own := own) hAgW1
          (evalOp_castFloat_of (evalOp_ref_of (by rw [hRegsW1]; exact hVdvM)))
          (evalOp_castFloat_of (evalOp_ref_of (by rw [← hAgW1.regs, hRegsW1]; exact hVdvM)))
          (evalOp_ref_of (by rw [hRegsW1]; exact hmbvM))
          (evalOp_ref_of (by rw [← hAgW1.regs, hRegsW1]; exact hmbvM))
          (evalOp_ref_of (by rw [hRegsW1]; exact hpdvM))
          (evalOp_ref_of (by rw [← hAgW1.regs, hRegsW1]; exact hpdvM))
          (fun i hi => by
            have hj : i_v * BV + i.1.val < DV := by simpa [mkBV, decide_eq_true_eq] using hi
            exact Or.inr ⟨rfl, ⟨rem, hremT⟩, i.1, hj, rfl⟩)
      have hRegsW : w2₁.regs = m₁.regs := hRegsW2.trans hRegsW1
      let pdoNext := Tile.ptrSub .scalarR (pdoAt rem) (Tile.scalar s_do_t)
      let pqNext := Tile.ptrSub .scalarR (pqAt rem) (Tile.scalar DK)
      let pkNext := Tile.ptrSub .scalarR (pkAt rem) (Tile.scalar DK)
      let pvNext := Tile.ptrSub .scalarR (pvAt rem) (Tile.scalar DV)
      let pdkNext := Tile.ptrSub .scalarR (pdkAt rem) (Tile.scalar DK)
      let pdvNext := Tile.ptrSub .scalarR (pdvAt rem) (Tile.scalar DV)
      let g₁ := (((((w2₁.setReg "p_do" .ptr [BV] pdoNext).setReg "p_q" .ptr [BK] pqNext).setReg "p_k" .ptr [BK] pkNext).setReg "p_v" .ptr [BV] pvNext).setReg "p_dk" .ptr [BK] pdkNext).setReg "p_dv" .ptr [BV] pdvNext
      let g₂ := (((((w2₂.setReg "p_do" .ptr [BV] pdoNext).setReg "p_q" .ptr [BK] pqNext).setReg "p_k" .ptr [BK] pkNext).setReg "p_v" .ptr [BV] pvNext).setReg "p_dk" .ptr [BK] pdkNext).setReg "p_dv" .ptr [BV] pdvNext
      have hpdoW : w2₁.regs .ptr [BV] "p_do" = some (pdoAt rem) := by rw [hRegsW, hKeepM "p_do" (by simp)]; simp [e₁, d₁, c₁, b₁, a₁, hpdo]
      have hpqW : w2₁.regs .ptr [BK] "p_q" = some (pqAt rem) := by rw [hRegsW, hKeepM "p_q" (by simp)]; simp [e₁, d₁, c₁, b₁, a₁, hpq]
      have hpkW : w2₁.regs .ptr [BK] "p_k" = some (pkAt rem) := by rw [hRegsW, hKeepM "p_k" (by simp)]; simp [e₁, d₁, c₁, b₁, a₁, hpk]
      have hpvW : w2₁.regs .ptr [BV] "p_v" = some (pvAt rem) := by rw [hRegsW, hKeepM "p_v" (by simp)]; simp [e₁, d₁, c₁, b₁, a₁, hpv]
      have hpdkW : w2₁.regs .ptr [BK] "p_dk" = some (pdkAt rem) := by rw [hRegsW]; exact hpdkM
      have hpdvW : w2₁.regs .ptr [BV] "p_dv" = some (pdvAt rem) := by rw [hRegsW]; exact hpdvM
      have hBody1 : stepStmts loop2Body a₁ = some g₁ := by
        have hPre8 : stepStmts (loop2Body.take 8) a₁ = some e₁ := by
          dsimp only [loop2Body, List.take]
          rw [stepStmts_cons_some (stepStmt_assign_some hLdo1)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vdo) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
          rw [stepStmts_cons_some (stepStmt_assign_some hLq1)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vq)
            (evalOp_mul_of (evalOp_castFloat_of (evalOp_ref_of (by simp)))
              (evalOp_ref_of (by simp [b₁, a₁, hsc]))))]
          rw [stepStmts_cons_some (stepStmt_assign_some hLk1)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vk) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
          rw [stepStmts_cons_some (stepStmt_assign_some hLv1)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vv) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
          exact stepStmts_nil_some e₁
        have hTail8 : stepStmts (loop2Body.drop 12) m₁ = some g₁ := by
          dsimp only [loop2Body, List.drop]
          rw [stepStmts_cons_some hSt1_1, stepStmts_cons_some hSt2_1]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pdoNext) (by simp [evalOp, hpdoW, pdoNext]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pqNext) (by simp [evalOp, hpqW, pqNext]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pkNext) (by simp [evalOp, hpkW, pkNext]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pvNext) (by simp [evalOp, hpvW, pvNext]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pdkNext) (by simp [evalOp, hpdkW, pdkNext]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pdvNext) (by simp [evalOp, hpdvW, pdvNext]))]
          exact stepStmts_nil_some g₁
        rw [list_split3 loop2Body 8 12 (by decide)]
        exact stepStmts_append_some (stepStmts_append_some hPre8 hMid1) hTail8
      have hBody2 : stepStmts loop2Body a₂ = some g₂ := by
        have hPre8 : stepStmts (loop2Body.take 8) a₂ = some e₂ := by
          dsimp only [loop2Body, List.take]
          rw [stepStmts_cons_some (stepStmt_assign_some hLdo2)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vdo) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
          rw [stepStmts_cons_some (stepStmt_assign_some hLq2)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vq)
            (evalOp_mul_of (evalOp_castFloat_of (evalOp_ref_of (by simp)))
              (evalOp_ref_of (by simp [b₂, a₂, ← hAgU.regs, hsc]))))]
          rw [stepStmts_cons_some (stepStmt_assign_some hLk2)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vk) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
          rw [stepStmts_cons_some (stepStmt_assign_some hLv2)]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := vv) (evalOp_castFloat_of (evalOp_ref_of (by simp))))]
          exact stepStmts_nil_some e₂
        have hTail8 : stepStmts (loop2Body.drop 12) m₂ = some g₂ := by
          dsimp only [loop2Body, List.drop]
          rw [stepStmts_cons_some hSt1_2, stepStmts_cons_some hSt2_2]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pdoNext) (by simp [evalOp, ← hAgW2.regs, hpdoW, pdoNext]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pqNext) (by simp [evalOp, ← hAgW2.regs, hpqW, pqNext]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pkNext) (by simp [evalOp, ← hAgW2.regs, hpkW, pkNext]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pvNext) (by simp [evalOp, ← hAgW2.regs, hpvW, pvNext]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pdkNext) (by simp [evalOp, ← hAgW2.regs, hpdkW, pdkNext]))]
          rw [stepStmts_cons_some (stepStmt_assign_some (v := pdvNext) (by simp [evalOp, ← hAgW2.regs, hpdvW, pdvNext]))]
          exact stepStmts_nil_some g₂
        rw [list_split3 loop2Body 8 12 (by decide)]
        exact stepStmts_append_some (stepStmts_append_some hPre8 hMid2) hTail8
      have hSubPtr : ∀ {n : Nat} (f : Nat → Tile .ptr [n]) (reg : RegionName) (base : Fin n → Nat) (st : Nat),
          0 < rem → (∀ t, f t = ⟨fun i => (reg, base i.1 + t * st)⟩) →
          Tile.ptrSub .scalarR (f rem) (Tile.scalar st) = f (rem - 1) := by
        intro n f reg base st hpos hf
        rw [hf rem, hf (rem - 1)]; apply tile_ext; intro i
        simp only [Tile.ptrSub, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar]
        congr 1; cases rem with
        | zero => omega
        | succ r => simp only [Nat.add_sub_cancel]; rw [Nat.succ_mul]; omega
      let Q' : RegionName → Nat → Prop := fun r off =>
        (Q r off ∨ ∃ i : TileIndex [BK], mkBK.data i = Bool.true ∧ (pdkAt rem).data i = (r, off)) ∨
        ∃ i : TileIndex [BV], mkBV.data i = Bool.true ∧ (pdvAt rem).data i = (r, off)
      have hAgG : g₁.AgreeOn Q' g₂ :=
        (((((hAgW2.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _
      obtain ⟨f₁, f₂, hf1, hf2, hWf1, hWf2, hAgF⟩ :=
        ih (cur + 1) (by omega) g₁ g₂ dhNext Q' (fun r off hr => Or.inl (Or.inl (hPQ r off hr))) hAgG
          (by simp [g₁, hRegsW, hKeepM "b_b" (by simp), e₁, d₁, c₁, b₁, a₁, hbb])
          (by simp [g₁, hRegsW, hKeepM "scale" (by simp), e₁, d₁, c₁, b₁, a₁, hsc])
          (fun hpos => by simp [g₁, pqNext, hSubPtr pqAt q (fun j => i_bh * s_qk_h + i_k * BK + j.val) DK hpos (fun _ => rfl)])
          (fun hpos => by simp [g₁, pkNext, hSubPtr pkAt k (fun j => i_bh * s_qk_h + i_k * BK + j.val) DK hpos (fun _ => rfl)])
          (fun hpos => by simp [g₁, pvNext, hSubPtr pvAt v (fun j => i_bh * s_vo_h + i_v * BV + j.val) DV hpos (fun _ => rfl)])
          (fun hpos => by simp [g₁, pdoNext, hSubPtr pdoAt do_ (fun j => (i_bh / H) * s_do_b + ihVal * s_do_h + (i_v * BV + j.val) * s_do_d) s_do_t hpos (fun _ => rfl)])
          (fun hpos => by simp [g₁, pdkNext, hSubPtr pdkAt dk (fun j => (i_bh + i_v * B * H) * s_qk_h + i_k * BK + j.val) DK hpos (fun _ => rfl)])
          (fun hpos => by simp [g₁, pdvNext, hSubPtr pdvAt dv (fun j => (i_bh + i_k * B * H) * s_vo_h + i_v * BV + j.val) DV hpos (fun _ => rfl)])
          (by simp [g₁, hRegsW, hmbkM])
          (by simp [g₁, hRegsW, hmbvM])
          (by simp [g₁, hRegsW, hDhM])
      refine ⟨f₁, f₂, ?_, ?_, ?_, ?_, ?_⟩
      · rw [stepForLoopAux_lt hlt, hBody1]; exact hf1
      · rw [stepForLoopAux_lt hlt, hBody2]; exact hf2
      · intro r off hnot
        calc u₁.mem r off = m₁.mem r off := (congrFun (congrFun hmm1 r) off).symm
          _ = w1₁.mem r off := hW1_1 r off hnot
          _ = w2₁.mem r off := hW2_1 r off hnot
          _ = f₁.mem r off := hWf1 r off hnot
      · intro r off hnot
        calc u₂.mem r off = m₂.mem r off := (congrFun (congrFun hmm2 r) off).symm
          _ = w1₂.mem r off := hW1_2 r off hnot
          _ = w2₂.mem r off := hW2_2 r off hnot
          _ = f₂.mem r off := hWf2 r off hnot
      · refine agreeOn_mono hAgF fun r off h => ?_
        rcases h with hQ | (⟨hr, t, htl, j, hj, ho⟩ | ⟨hr, t, htl, j, hj, ho⟩)
        · exact Or.inl (Or.inl (Or.inl hQ))
        · by_cases heq : t.val = rem
          · refine Or.inl (Or.inl (Or.inr ⟨(j, PUnit.unit), ?_, ?_⟩))
            · simpa [mkBK, decide_eq_true_eq] using hj
            · exact Prod.ext hr.symm (by rw [← heq]; exact ho.symm)
          · exact Or.inr (Or.inl ⟨hr, t, by omega, j, hj, ho⟩)
        · by_cases heq : t.val = rem
          · refine Or.inl (Or.inr ⟨(j, PUnit.unit), ?_, ?_⟩)
            · simpa [mkBV, decide_eq_true_eq] using hj
            · exact Prod.ext hr.symm (by rw [← heq]; exact ho.symm)
          · exact Or.inr (Or.inr ⟨hr, t, by omega, j, hj, ho⟩)
  obtain ⟨F₁, F₂, hF1, hF2, hWF1, hWF2, hAgF⟩ :=
    hLoop2 T 0 (Nat.zero_add T) r₁ r₂ dh0 P1 (fun _ _ h => Or.inl h) hAgR
      hRbb hRsc (fun _ => hRpq) (fun _ => hRpk) (fun _ => hRpv) (fun _ => hRpdo)
      (fun _ => hRpdk) (fun _ => hRpdv) hRmbk hRmbv hRdh
  have hSplit : kBody =
      kBody.take 11 ++ (kBody.drop 11).take 1 ++ (kBody.drop 12).take 1 ++
      (kBody.drop 13).take 8 ++ (kBody.drop 21).take 1 ++ kBody.drop 22 :=
    list_split6 kBody 11 12 13 21 22 (by decide) (by decide) (by decide) (by decide)
  have hL1_1 : stepStmts ((kBody.drop 12).take 1) t₁ = some v₁ := by
    change stepStmts [.forRange "i" 0 T 1 loop1Body] t₁ = some v₁
    rw [stepStmts_cons_some (by simp only [stepStmt]; exact hv1)]; exact stepStmts_nil_some v₁
  have hL1_2 : stepStmts ((kBody.drop 12).take 1) t₂ = some v₂ := by
    change stepStmts [.forRange "i" 0 T 1 loop1Body] t₂ = some v₂
    rw [stepStmts_cons_some (by simp only [stepStmt]; exact hv2)]; exact stepStmts_nil_some v₂
  have hL2_1 : stepStmts (kBody.drop 22) r₁ = some F₁ := by
    change stepStmts [.forLoop "_" T loop2Body] r₁ = some F₁
    rw [stepStmts_cons_some (by simp only [stepStmt]; exact hF1)]; exact stepStmts_nil_some F₁
  have hL2_2 : stepStmts (kBody.drop 22) r₂ = some F₂ := by
    change stepStmts [.forLoop "_" T loop2Body] r₂ = some F₂
    rw [stepStmts_cons_some (by simp only [stepStmt]; exact hF2)]; exact stepStmts_nil_some F₂
  refine ⟨F₁, F₂, ?_, ?_, ?_, ?_, ?_⟩
  · change stepStmts kBody s₁ = some F₁; rw [hSplit]
    exact stepStmts_append_some (stepStmts_append_some (stepStmts_append_some (stepStmts_append_some
      (stepStmts_append_some (hPre11 s₁ hp0 hp1 hp2) hI1) hL1_1)
      (hMid8 v₁ hvibh hvih hvik hviv)) hDf1) hL2_1
  · change stepStmts kBody s₂ = some F₂; rw [hSplit]
    exact stepStmts_append_some (stepStmts_append_some (stepStmts_append_some (stepStmts_append_some
      (stepStmts_append_some (hPre11 s₂ hp0₂ hp1₂ hp2₂) hI2) hL1_2)
      (hMid8 v₂ (by rw [← hAgV.regs]; exact hvibh) (by rw [← hAgV.regs]; exact hvih)
        (by rw [← hAgV.regs]; exact hvik) (by rw [← hAgV.regs]; exact hviv))) hDf2) hL2_2
  · intro r off hnot; rw [← htm1, hWv1 r off hnot, ← hrm1, hWF1 r off hnot]
  · intro r off hnot; rw [← htm2, hWv2 r off hnot, ← hrm2, hWF2 r off hnot]
  · intro r off ho
    rcases ho with ⟨hr | hr, t, j, hj, ho⟩ | ⟨hr, t, j, hj, ho⟩
    · exact hAgF.mem (Or.inl (Or.inr ⟨hr, t, Nat.zero_le _, j, hj, ho⟩))
    · exact hAgF.mem (Or.inr (Or.inl ⟨hr, t, t.isLt, j, hj, ho⟩))
    · exact hAgF.mem (Or.inr (Or.inr ⟨hr, t, t.isLt, j, hj, ho⟩))

/-- Row 3 (`fused_recurrent_retention` backward): whole-grid structural contract on
`backwardKernel` under `0 < H`, `0 < T`, `GBH ≤ B * H`, `T * DK ≤ s_qk_h`, `T * DV ≤ s_vo_h`,
distinct `dv` region from `dq`/`dk`, and runtime scalar register `"scale"` present. -/
theorem fused_recurrent_retention_bwd_structural
    (q k v do_ dq dk dv initial_state d_final_state : RegionName)
    (s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV NV NK GBH : Nat)
    (USE_INITIAL_STATE USE_FINAL_GRAD : Bool)
    (hH : 0 < H) (hT : 0 < T) (hBH : GBH ≤ B * H)
    (hSqk : T * DK ≤ s_qk_h) (hSvo : T * DV ≤ s_vo_h)
    (hDistinct : dq ≠ dv ∧ dk ≠ dv)
    (s : BlockState) (hScale : (s.regs .real [] "scale").isSome = Bool.true) :
    GridStructural
      (backwardKernel q k v do_ dq dk dv initial_state d_final_state
        s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV
        USE_INITIAL_STATE USE_FINAL_GRAD).toAlgKernel
      ⟨[NV, NK, GBH]⟩
      (fun idx => retentionBwdFoot dq dk dv s_qk_h s_vo_h B H T BK BV DK DV
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => retentionBwdReadDom q k v do_ initial_state d_final_state
        s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v s_qk_h s_vo_h H T BK BV DK DV
        USE_INITIAL_STATE USE_FINAL_GRAD (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (retentionBwdAlloc dq dk dv NV NK B H s_qk_h s_vo_h) s := by
  refine GridStructural.ofProgram
    (fun idx => ProgramStructural.ofLockstep fun s₁ s₂ hAg hp _ hr _ =>
      retentionBwd_lockstep q k v do_ dq dk dv initial_state d_final_state
        s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV
        USE_INITIAL_STATE USE_FINAL_GRAD hH hT (idx.toPids 0) (idx.toPids 1) (idx.toPids 2)
        s₁ s₂ (by simpa [hr, BlockState.withGridIndex] using hScale) hAg
        (by simpa [BlockState.withGridIndex] using congrFun hp 0)
        (by simpa [BlockState.withGridIndex] using congrFun hp 1)
        (by simpa [BlockState.withGridIndex] using congrFun hp 2))
    (fun st idx F hEqRegs _ hE => writeWithin_ofLockstep
      (fun s₁ s₂ hAg hp _ hr _ =>
        retentionBwd_lockstep q k v do_ dq dk dv initial_state d_final_state
          s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v
          s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV
          USE_INITIAL_STATE USE_FINAL_GRAD hH hT (idx.toPids 0) (idx.toPids 1) (idx.toPids 2)
          s₁ s₂ (by simpa [hr, hEqRegs, BlockState.withGridIndex] using hScale) hAg
          (by simpa [BlockState.withGridIndex] using congrFun hp 0)
          (by simpa [BlockState.withGridIndex] using congrFun hp 1)
          (by simpa [BlockState.withGridIndex] using congrFun hp 2)) hE)
    (fun i₁ i₂ hne ⟨r, off⟩ h₁ h₂ => by
      have hbh₁ : i₁.toPids 2 < B * H := Nat.lt_of_lt_of_le (grid3_pid2_lt i₁) hBH
      have hbh₂ : i₂.toPids 2 < B * H := Nat.lt_of_lt_of_le (grid3_pid2_lt i₂) hBH
      rcases h₁ with ⟨hr₁, t₁, j₁, hj₁, ho₁⟩ | ⟨hr₁, t₁, j₁, hj₁, ho₁⟩
      · rcases h₂ with ⟨_, t₂, j₂, hj₂, ho₂⟩ | ⟨hr₂, _⟩
        · have heq : (i₁.toPids 2 + i₁.toPids 0 * B * H) * s_qk_h + (t₁.val * DK + (i₁.toPids 1 * BK + j₁.val)) =
              (i₂.toPids 2 + i₂.toPids 0 * B * H) * s_qk_h + (t₂.val * DK + (i₂.toPids 1 * BK + j₂.val)) := by
            have := ho₁.symm.trans ho₂; nlinarith
          have ⟨hHead, hInner⟩ := stride2_inj (linear2_lt t₁.isLt hj₁ hSqk) (linear2_lt t₂.isLt hj₂ hSqk) heq
          have ⟨hiv, hibh⟩ := stride2_inj hbh₁ hbh₂ (by nlinarith : i₁.toPids 0 * (B * H) + i₁.toPids 2 = i₂.toPids 0 * (B * H) + i₂.toPids 2)
          have ⟨_, hk⟩ := stride2_inj hj₁ hj₂ hInner
          have ⟨hik, _⟩ := stride2_inj j₁.isLt j₂.isLt hk
          exact hne (grid3_ext hiv hik hibh)
        · rcases hr₁ with h | h
          · exact hDistinct.1 (h.symm.trans hr₂)
          · exact hDistinct.2 (h.symm.trans hr₂)
      · rcases h₂ with ⟨hr₂, _⟩ | ⟨_, t₂, j₂, hj₂, ho₂⟩
        · rcases hr₂ with h | h
          · exact hDistinct.1 (h.symm.trans hr₁)
          · exact hDistinct.2 (h.symm.trans hr₁)
        · have heq : (i₁.toPids 2 + i₁.toPids 1 * B * H) * s_vo_h + (t₁.val * DV + (i₁.toPids 0 * BV + j₁.val)) =
              (i₂.toPids 2 + i₂.toPids 1 * B * H) * s_vo_h + (t₂.val * DV + (i₂.toPids 0 * BV + j₂.val)) := by
            have := ho₁.symm.trans ho₂; nlinarith
          have ⟨hHead, hInner⟩ := stride2_inj (linear2_lt t₁.isLt hj₁ hSvo) (linear2_lt t₂.isLt hj₂ hSvo) heq
          have ⟨hik, hibh⟩ := stride2_inj hbh₁ hbh₂ (by nlinarith : i₁.toPids 1 * (B * H) + i₁.toPids 2 = i₂.toPids 1 * (B * H) + i₂.toPids 2)
          have ⟨_, hv⟩ := stride2_inj hj₁ hj₂ hInner
          have ⟨hiv, _⟩ := stride2_inj j₁.isLt j₂.isLt hv
          exact hne (grid3_ext hiv hik hibh))
    (fun idx a ha => fused_recurrent_retention_bwd_foot_inBounds dq dk dv s_qk_h s_vo_h B H T BK BV DK DV NV NK GBH
      hBH hSqk hSvo hDistinct idx a ha)

/-- Corollary for the `Surface.backward` entrypoint (definitionally `backwardKernel`). -/
theorem fused_recurrent_retention_backward_structural (dtype out_dtype : FloatDType)
    (q k v do_ dq dk dv initial_state d_final_state : RegionName)
    (s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (BK BV DK DV NV NK GBH : Nat) (USE_INITIAL_STATE USE_FINAL_GRAD : Bool)
    (hH : 0 < H) (hT : 0 < T) (hBH : GBH ≤ B * H)
    (hSqk : T * DK ≤ s_qk_h) (hSvo : T * DV ≤ s_vo_h)
    (hDistinct : dq ≠ dv ∧ dk ≠ dv)
    (s : BlockState) (hScale : (s.regs .real [] "scale").isSome = Bool.true) :
    GridStructural
      (backward dtype out_dtype q k v do_ dq dk dv initial_state d_final_state
        s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v
        s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale BK BV DK DV
        USE_INITIAL_STATE USE_FINAL_GRAD).toAlgKernel
      ⟨[NV, NK, GBH]⟩
      (fun idx => retentionBwdFoot dq dk dv s_qk_h s_vo_h B H T BK BV DK DV
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => retentionBwdReadDom q k v do_ initial_state d_final_state
        s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v s_qk_h s_vo_h H T BK BV DK DV
        USE_INITIAL_STATE USE_FINAL_GRAD (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (retentionBwdAlloc dq dk dv NV NK B H s_qk_h s_vo_h) s :=
  fused_recurrent_retention_bwd_structural q k v do_ dq dk dv initial_state d_final_state
    s_do_b s_do_h s_do_t s_do_d s_df_b s_df_h s_df_k s_df_v
    s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T BK BV DK DV NV NK GBH
    USE_INITIAL_STATE USE_FINAL_GRAD hH hT hBH hSqk hSvo hDistinct s hScale

end FusedRecurrentRetentionRow

/-! ## Section 7 — Row 9: `triton_conv2d_fwd`

Covers `Conv2d.Pasted.originalKernel` across all `dtype : FloatDType`, `fp16 : Bool`, and
`tf32 : Bool`, together with corollaries for `Conv2d.KernelHalf.source`,
`Conv2d.KernelDefault.source`, and `Conv2d.KernelSource.kernel`. -/

section TritonConv2dFwdRow
open VeriTile.Bench.Repairs.Conv2d.Pasted

/-- Exact `toAlgorithm?` projection for `triton_conv2d_fwd` (`Pasted.originalKernel`) across
all floating-point element types and constexpr flags. -/
theorem triton_conv2d_fwd_toAlgorithm_ok (dtype : FloatDType)
    (input_pointer weight_pointer output_pointer : RegionName)
    (batch_dim in_feat_dim in_height in_width out_feat_dim out_height out_width
      input_batch_stride input_in_feat_stride input_height_stride input_width_stride
      weight_out_feat_stride weight_in_feat_stride weight_height_stride weight_width_stride
      output_batch_stride output_out_feat_stride output_height_stride output_width_stride
      kernel_height kernel_width stride_height stride_width groups : Nat)
    (padding_height padding_width : Int)
    (BLOCK_SIZE_BATCH_HEIGHT_WIDTH BLOCK_SIZE_IN_FEAT BLOCK_SIZE_OUT_FEAT : Nat)
    (fp16 tf32 : Bool) :
    (originalKernel dtype input_pointer weight_pointer output_pointer
      batch_dim in_feat_dim in_height in_width out_feat_dim out_height out_width
      input_batch_stride input_in_feat_stride input_height_stride input_width_stride
      weight_out_feat_stride weight_in_feat_stride weight_height_stride weight_width_stride
      output_batch_stride output_out_feat_stride output_height_stride output_width_stride
      kernel_height kernel_width stride_height stride_width groups
      padding_height padding_width
      BLOCK_SIZE_BATCH_HEIGHT_WIDTH BLOCK_SIZE_IN_FEAT BLOCK_SIZE_OUT_FEAT
      fp16 tf32).toAlgorithm? =
    Except.ok (originalKernel dtype input_pointer weight_pointer output_pointer
      batch_dim in_feat_dim in_height in_width out_feat_dim out_height out_width
      input_batch_stride input_in_feat_stride input_height_stride input_width_stride
      weight_out_feat_stride weight_in_feat_stride weight_height_stride weight_width_stride
      output_batch_stride output_out_feat_stride output_height_stride output_width_stride
      kernel_height kernel_width stride_height stride_width groups
      padding_height padding_width
      BLOCK_SIZE_BATCH_HEIGHT_WIDTH BLOCK_SIZE_IN_FEAT BLOCK_SIZE_OUT_FEAT
      fp16 tf32).toAlgKernel := by
  cases dtype <;> dsimp [originalKernel]

/-- Active write footprint of program `(bhw_pid, of_pid, group_pid)` in `triton_conv2d_fwd`. -/
def conv2dFoot (output_pointer : RegionName)
    (batch_dim out_feat_dim out_height out_width
      output_batch_stride output_out_feat_stride output_height_stride output_width_stride
      groups bbhw bof bhw_pid of_pid group_pid : Nat) : WriteFootprint :=
  fun a =>
    a.1 = output_pointer ∧
    ∃ i : Fin bbhw, ∃ j : Fin bof,
      let bhw := bhw_pid * bbhw + i.val
      let bh := bhw / out_width
      let b := bh / out_height
      let oh_o := bh % out_height
      let ow_o := bhw % out_width
      let of_o := of_pid * bof + j.val
      let ogd := out_feat_dim / groups
      b < batch_dim ∧ of_o < ogd ∧ oh_o < out_height ∧ ow_o < out_width ∧
      a.2 = output_batch_stride * b +
        output_out_feat_stride * (group_pid * ogd + of_o) +
        output_height_stride * oh_o +
        output_width_stride * ow_o

/-- Tight per-program read domain of `triton_conv2d_fwd`. -/
def conv2dReadDom (input_pointer weight_pointer : RegionName)
    (batch_dim in_feat_dim in_height in_width out_feat_dim out_height out_width
      input_batch_stride input_in_feat_stride input_height_stride input_width_stride
      weight_out_feat_stride weight_in_feat_stride weight_height_stride weight_width_stride
      kernel_height kernel_width stride_height stride_width groups : Nat)
    (padding_height padding_width : Int)
    (bbhw bof bhw_pid of_pid group_pid : Nat) : WriteFootprint :=
  fun a =>
    (a.1 = input_pointer ∧
      ∃ h : Fin kernel_height, ∃ w : Fin kernel_width,
      ∃ cf : Fin (in_feat_dim / groups), ∃ i : Fin bbhw,
        let bhw := bhw_pid * bbhw + i.val
        let bh := bhw / out_width
        let b := bh / out_height
        let oh_o := bh % out_height
        let ow_o := bhw % out_width
        let ih_o : Int := (h.val : Int) - padding_height + (stride_height : Int) * (oh_o : Int)
        let iw_o : Int := (w.val : Int) - padding_width + (stride_width : Int) * (ow_o : Int)
        b < batch_dim ∧ 0 ≤ ih_o ∧ ih_o < (in_height : Int) ∧ 0 ≤ iw_o ∧ iw_o < (in_width : Int) ∧
        a.2 = (input_batch_stride * b + input_in_feat_stride * group_pid * (in_feat_dim / groups)) +
          input_in_feat_stride * cf.val +
          ((input_height_stride : Int) * ih_o).toNat +
          ((input_width_stride : Int) * iw_o).toNat) ∨
    (a.1 = weight_pointer ∧
      ∃ h : Fin kernel_height, ∃ w : Fin kernel_width,
      ∃ cf : Fin (in_feat_dim / groups), ∃ j : Fin bof,
        let of_o := of_pid * bof + j.val
        let ogd := out_feat_dim / groups
        of_o < ogd ∧
        a.2 = (weight_out_feat_stride * of_o + weight_out_feat_stride * group_pid * ogd) +
          weight_in_feat_stride * cf.val +
          weight_height_stride * h.val +
          weight_width_stride * w.val)

/-- Wrapper allocation bound for `triton_conv2d_fwd` (`output_pointer` extent `batch_dim * output_batch_stride`). -/
def conv2dAlloc (output_pointer : RegionName) (batch_dim output_batch_stride : Nat) :
    RegionName → Nat :=
  fun r => if r = output_pointer then batch_dim * output_batch_stride else 0

/-- Row 9 (`triton_conv2d_fwd`): every written output cell lies strictly below
`batch_dim * output_batch_stride` under valid 4D output strides. -/
theorem triton_conv2d_fwd_foot_inBounds (output_pointer : RegionName)
    (batch_dim out_feat_dim out_height out_width
      output_batch_stride output_out_feat_stride output_height_stride output_width_stride
      groups bbhw bof G0 G1 : Nat)
    (hOws : 0 < output_width_stride)
    (hOhs : out_width * output_width_stride ≤ output_height_stride)
    (hOofs : out_height * output_height_stride ≤ output_out_feat_stride)
    (hOobs : groups * (out_feat_dim / groups) * output_out_feat_stride ≤ output_batch_stride)
    (idx : GridIndex ⟨[G0, G1, groups]⟩) (a : MemCellAddr)
    (ha : conv2dFoot output_pointer batch_dim out_feat_dim out_height out_width
      output_batch_stride output_out_feat_stride output_height_stride output_width_stride
      groups bbhw bof (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) a) :
    a.2 < conv2dAlloc output_pointer batch_dim output_batch_stride a.1 := by
  have hg : idx.toPids 2 < groups := grid3_pid2_lt idx
  rcases ha with ⟨hr, i, j, hb, hof, hoh, how, ho⟩
  simp only [conv2dAlloc, hr, ↓reduceIte, ho]
  have h1 : output_width_stride * ((idx.toPids 0 * bbhw + i.val) % out_width) < output_height_stride := by
    have hlt := linear2_lt how hOws (by nlinarith : out_width * output_width_stride ≤ output_height_stride)
    nlinarith
  have h2 : output_height_stride * ((idx.toPids 0 * bbhw + i.val) / out_width % out_height) +
      output_width_stride * ((idx.toPids 0 * bbhw + i.val) % out_width) < output_out_feat_stride := by
    have hlt := linear2_lt hoh h1 hOofs
    nlinarith
  have hF : idx.toPids 2 * (out_feat_dim / groups) + (idx.toPids 1 * bof + j.val) <
      groups * (out_feat_dim / groups) :=
    linear2_lt hg hof (Nat.le_refl _)
  have h3 : output_out_feat_stride * (idx.toPids 2 * (out_feat_dim / groups) + (idx.toPids 1 * bof + j.val)) +
      (output_height_stride * ((idx.toPids 0 * bbhw + i.val) / out_width % out_height) +
       output_width_stride * ((idx.toPids 0 * bbhw + i.val) % out_width)) < output_batch_stride := by
    have hlt := linear2_lt hF h2 hOobs
    nlinarith
  have h4 := linear2_lt hb h3 (Nat.le_refl _)
  nlinarith

set_option maxHeartbeats 800000 in
private theorem conv2d_lockstep (dtype : FloatDType)
    (in0 w out0 : RegionName)
    (bd ifd ih iw ofd oh ow ibs iifs ihs iws wofs wifs whs wws oobs oofs ohs ows
      kh kw sh sw gr : Nat)
    (ph pw : Int) (bbhw binf bof : Nat) (fp16 tf32 : Bool)
    (hOH : 0 < oh) (hOW : 0 < ow) (hBinf : 0 < binf)
    (bhw_pid of_pid g_pid : Nat) (s₁ s₂ : BlockState)
    (hAg : s₁.AgreeOn (fun r off => conv2dReadDom in0 w bd ifd ih iw ofd oh ow
      ibs iifs ihs iws wofs wifs whs wws kh kw sh sw gr ph pw bbhw bof bhw_pid of_pid g_pid (r, off)) s₂)
    (hp0 : s₁.pids 0 = bhw_pid) (hp1 : s₁.pids 1 = of_pid) (hp2 : s₁.pids 2 = g_pid) :
    ∃ F₁ F₂,
      exec (originalKernel dtype in0 w out0 bd ifd ih iw ofd oh ow
        ibs iifs ihs iws wofs wifs whs wws oobs oofs ohs ows kh kw sh sw gr ph pw
        bbhw binf bof fp16 tf32).toAlgKernel s₁ = some F₁ ∧
      exec (originalKernel dtype in0 w out0 bd ifd ih iw ofd oh ow
        ibs iifs ihs iws wofs wifs whs wws oobs oofs ohs ows kh kw sh sw gr ph pw
        bbhw binf bof fp16 tf32).toAlgKernel s₂ = some F₂ ∧
      BlockState.WriteWithin (conv2dFoot out0 bd ofd oh ow oobs oofs ohs ows gr bbhw bof bhw_pid of_pid g_pid) s₁ F₁ ∧
      BlockState.WriteWithin (conv2dFoot out0 bd ofd oh ow oobs oofs ohs ows gr bbhw bof bhw_pid of_pid g_pid) s₂ F₂ ∧
      ∀ r off, conv2dFoot out0 bd ofd oh ow oobs oofs ohs ows gr bbhw bof bhw_pid of_pid g_pid (r, off) →
        F₁.mem r off = F₂.mem r off := by
  have hp0₂ : s₂.pids 0 = bhw_pid := by rw [← hAg.pids, hp0]
  have hp1₂ : s₂.pids 1 = of_pid := by rw [← hAg.pids, hp1]
  have hp2₂ : s₂.pids 2 = g_pid := by rw [← hAg.pids, hp2]
  have hOHne : oh ≠ 0 := Nat.ne_of_gt hOH
  have hOWne : ow ≠ 0 := Nat.ne_of_gt hOW
  have hBinfNe : binf ≠ 0 := Nat.ne_of_gt hBinf
  let P : RegionName → Nat → Prop := fun r off => conv2dReadDom in0 w bd ifd ih iw ofd oh ow
    ibs iifs ihs iws wofs wifs whs wws kh kw sh sw gr ph pw bbhw bof bhw_pid of_pid g_pid (r, off)
  let own : WriteFootprint := conv2dFoot out0 bd ofd oh ow oobs oofs ohs ows gr bbhw bof bhw_pid of_pid g_pid
  let kBody := (originalKernel dtype in0 w out0 bd ifd ih iw ofd oh ow
    ibs iifs ihs iws wofs wifs whs wws oobs oofs ohs ows kh kw sh sw gr ph pw
    bbhw binf bof fp16 tf32).toAlgKernel.body
  have hBodyEq : kBody =
      [.assign .nat [] "batch_height_width_pid" (.programId 0),
       .assign .nat [] "out_feat_pid" (.programId 1),
       .assign .nat [] "group_pid" (.programId 2),
       .assign .nat [] "in_group_dim" (.floorDiv .nat .nil (.constNat ifd) (.constNat gr)),
       .assign .nat [] "out_group_dim" (.floorDiv .nat .nil (.constNat ofd) (.constNat gr)),
       .assign .nat [bbhw] "batch_height_width_offset"
         (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "batch_height_width_pid") (.constNat bbhw)) (.arange bbhw)),
       .assign .nat [bbhw] "batch_height_offset"
         (.floorDiv .nat .scalarR (.ref .nat [bbhw] "batch_height_width_offset")
           ((Op.ne .nat .nil (.constNat ow) (.constNat 0)).natRequire (.constNat ow))),
       .assign .nat [bbhw] "batch_offset"
         (.floorDiv .nat .scalarR (.ref .nat [bbhw] "batch_height_offset")
           ((Op.ne .nat .nil (.constNat oh) (.constNat 0)).natRequire (.constNat oh))),
       .assign .nat [bof] "output_feat_offset"
         (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "out_feat_pid") (.constNat bof)) (.arange bof)),
       .assign .nat [bbhw] "output_height_offset"
         (.mod .nat .scalarR (.ref .nat [bbhw] "batch_height_offset")
           ((Op.ne .nat .nil (.constNat oh) (.constNat 0)).natRequire (.constNat oh))),
       .assign .nat [bbhw] "output_width_offset"
         (.mod .nat .scalarR (.ref .nat [bbhw] "batch_height_width_offset")
           ((Op.ne .nat .nil (.constNat ow) (.constNat 0)).natRequire (.constNat ow))),
       .assign .ptr [bbhw, 1] "input_pointer"
         (.ptrAdd .scalarL (.ptrBase in0)
           (.expandDim 1 (.add .nat .scalarR
             (.mul .nat .scalarL (.constNat ibs) (.ref .nat [bbhw] "batch_offset"))
             (.mul .nat .nil (.mul .nat .nil (.constNat iifs) (.ref .nat [] "group_pid"))
               (.ref .nat [] "in_group_dim"))))),
       .assign .ptr [1, bof] "weight_pointer"
         (.ptrAdd .scalarL (.ptrBase w)
           (.expandDim 0 (.add .nat .scalarR
             (.mul .nat .scalarL (.constNat wofs) (.ref .nat [bof] "output_feat_offset"))
             (.mul .nat .nil (.mul .nat .nil (.constNat wofs) (.ref .nat [] "group_pid"))
               (.ref .nat [] "out_group_dim"))))),
       .assign .real [bbhw, bof] "accum" (.full [bbhw, bof] (.const 0)),
       .forLoop "h" kh
         [.forLoop "w" kw
           [.forRangeDyn "c" (.constNat 0) (.ref .nat [] "in_group_dim") (.constNat binf)
             [.assign .nat [binf] "input_feat_offset"
                (.add .nat .scalarL (.ref .nat [] "c") (.arange binf)),
              .assign .int [bbhw] "input_height_offset"
                (.add .int .scalarL (.sub .int .nil (.castNatToInt (.ref .nat [] "h")) (.constInt ph))
                  (.mul .int .scalarL (.constInt (sh : Int)) (.castNatToInt (.ref .nat [bbhw] "output_height_offset")))),
              .assign .int [bbhw] "input_width_offset"
                (.add .int .scalarL (.sub .int .nil (.castNatToInt (.ref .nat [] "w")) (.constInt pw))
                  (.mul .int .scalarL (.constInt (sw : Int)) (.castNatToInt (.ref .nat [bbhw] "output_width_offset")))),
              .assign .ptr [bbhw, binf] "curr_input_pointer"
                (.ptrAdd Broadcast.nil.consR.consSame
                  (.ptrAdd Broadcast.nil.consR.consSame
                    (.ptrAdd Broadcast.nil.consL.consR (.ref .ptr [bbhw, 1] "input_pointer")
                      (.expandDim 0 (.mul .nat .scalarL (.constNat iifs) (.ref .nat [binf] "input_feat_offset"))))
                    (.castIntToNat (.expandDim 1 (.mul .int .scalarL (.castNatToInt (.constNat ihs)) (.ref .int [bbhw] "input_height_offset")))))
                  (.castIntToNat (.expandDim 1 (.mul .int .scalarL (.castNatToInt (.constNat iws)) (.ref .int [bbhw] "input_width_offset"))))),
              .assign .ptr [binf, bof] "curr_weight_pointer"
                (.ptrAdd .scalarR
                  (.ptrAdd .scalarR
                    (.ptrAdd Broadcast.nil.consR.consL (.ref .ptr [1, bof] "weight_pointer")
                      (.expandDim 1 (.mul .nat .scalarL (.constNat wifs) (.ref .nat [binf] "input_feat_offset"))))
                    (.mul .nat .nil (.constNat whs) (.ref .nat [] "h")))
                  (.mul .nat .nil (.constNat wws) (.ref .nat [] "w"))),
              .assign .bool [bbhw, binf] "input_mask"
                (.boolAnd Broadcast.nil.consR.consSame
                  (.boolAnd Broadcast.nil.consR.consSame
                    (.boolAnd Broadcast.nil.consR.consSame
                      (.boolAnd Broadcast.nil.consR.consSame
                        (.boolAnd Broadcast.nil.consL.consR
                          (.expandDim 1 (.lt .nat .scalarR (.ref .nat [bbhw] "batch_offset") (.constNat bd)))
                          (.expandDim 0 (.lt .nat .scalarR (.ref .nat [binf] "input_feat_offset") (.ref .nat [] "in_group_dim"))))
                        (.expandDim 1 (.le .int .scalarL (.constInt 0) (.ref .int [bbhw] "input_height_offset"))))
                      (.expandDim 1 (.lt .int .scalarR (.ref .int [bbhw] "input_height_offset") (.castNatToInt (.constNat ih)))))
                    (.expandDim 1 (.le .int .scalarL (.constInt 0) (.ref .int [bbhw] "input_width_offset"))))
                  (.expandDim 1 (.lt .int .scalarR (.ref .int [bbhw] "input_width_offset") (.castNatToInt (.constNat iw))))),
              .assign .bool [binf, bof] "weight_mask"
                (.boolAnd Broadcast.nil.consL.consR
                  (.expandDim 1 (.lt .nat .scalarR (.ref .nat [binf] "input_feat_offset") (.ref .nat [] "in_group_dim")))
                  (.expandDim 0 (.lt .nat .scalarR (.ref .nat [bof] "output_feat_offset") (.ref .nat [] "out_group_dim")))),
              .assign dtype.toTileDType [bbhw, binf] "input_block"
                (.load dtype.toTileDType (.ptr (.ref .ptr [bbhw, binf] "curr_input_pointer"))
                  (.maskOther (.ref .bool [bbhw, binf] "input_mask") (.broadcast (.castFloat .real dtype (.const 0.0)) [bbhw, binf]))),
              .assign dtype.toTileDType [binf, bof] "weight_block"
                (.load dtype.toTileDType (.ptr (.ref .ptr [binf, bof] "curr_weight_pointer"))
                  (.maskOther (.ref .bool [binf, bof] "weight_mask") (.broadcast (.castFloat .real dtype (.const 0.0)) [binf, bof]))),
              .ifThenElse (.constBool fp16)
                [.assign .fp16 [bbhw, binf] "input_block"
                   (.castFloat dtype .fp16 (.withPrecision dtype .fp32 (.ref dtype.toTileDType [bbhw, binf] "input_block"))),
                 .assign .fp16 [binf, bof] "weight_block"
                   (.castFloat dtype .fp16 (.withPrecision dtype .fp32 (.ref dtype.toTileDType [binf, bof] "weight_block"))),
                 .assign .real [bbhw, bof] "accum"
                   (.add .real Broadcast.nil.consSame.consSame (.ref .real [bbhw, bof] "accum")
                     (.castFloat .fp32 .real (.dotTyped (batch := []) .fp16 .fp16 .fp32 (.ref .fp16 [bbhw, binf] "input_block") (.ref .fp16 [binf, bof] "weight_block") { allowTF32 := some tf32 })))]
                [.assign .real [bbhw, bof] "accum"
                   (.add .real Broadcast.nil.consSame.consSame (.ref .real [bbhw, bof] "accum")
                     (.castFloat .fp32 .real (.dotTyped (batch := []) dtype dtype .fp32 (.ref dtype.toTileDType [bbhw, binf] "input_block") (.ref dtype.toTileDType [binf, bof] "weight_block") { allowTF32 := some tf32 })))]]]],
       .assign .ptr [bbhw, bof] "output_pointer"
         (.ptrAdd .scalarL (.ptrBase out0)
           (.add .nat Broadcast.nil.consR.consSame
             (.add .nat Broadcast.nil.consR.consSame
               (.add .nat Broadcast.nil.consL.consR
                 (.expandDim 1 (.mul .nat .scalarL (.constNat oobs) (.ref .nat [bbhw] "batch_offset")))
                 (.expandDim 0 (.mul .nat .scalarL (.constNat oofs)
                   (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "group_pid") (.ref .nat [] "out_group_dim"))
                     (.ref .nat [bof] "output_feat_offset")))))
               (.expandDim 1 (.mul .nat .scalarL (.constNat ohs) (.ref .nat [bbhw] "output_height_offset"))))
             (.expandDim 1 (.mul .nat .scalarL (.constNat ows) (.ref .nat [bbhw] "output_width_offset"))))),
       .assign .bool [bbhw, bof] "output_mask"
         (.boolAnd Broadcast.nil.consR.consSame
           (.boolAnd Broadcast.nil.consR.consSame
             (.boolAnd Broadcast.nil.consL.consR
               (.expandDim 1 (.lt .nat .scalarR (.ref .nat [bbhw] "batch_offset") (.constNat bd)))
               (.expandDim 0 (.lt .nat .scalarR (.ref .nat [bof] "output_feat_offset") (.ref .nat [] "out_group_dim"))))
             (.expandDim 1 (.lt .nat .scalarR (.ref .nat [bbhw] "output_height_offset") (.constNat oh))))
           (.expandDim 1 (.lt .nat .scalarR (.ref .nat [bbhw] "output_width_offset") (.constNat ow)))),
       .store dtype.toTileDType [bbhw, bof] (.ptr (.ref .ptr [bbhw, bof] "output_pointer"))
         (.castFloat .real dtype (.withPrecision .real .fp32 (.ref .real [bbhw, bof] "accum")))
         (.mask (.ref .bool [bbhw, bof] "output_mask"))] := by
    cases dtype <;> rfl
  let igd := ifd / gr
  let ogd := ofd / gr
  let bhwV : Tile .nat [bbhw] := ⟨fun i => bhw_pid * bbhw + i.1.val⟩
  let bhV : Tile .nat [bbhw] := ⟨fun i => (bhw_pid * bbhw + i.1.val) / ow⟩
  let bV : Tile .nat [bbhw] := ⟨fun i => (bhw_pid * bbhw + i.1.val) / ow / oh⟩
  let ofV : Tile .nat [bof] := ⟨fun i => of_pid * bof + i.1.val⟩
  let ohV : Tile .nat [bbhw] := ⟨fun i => (bhw_pid * bbhw + i.1.val) / ow % oh⟩
  let owV : Tile .nat [bbhw] := ⟨fun i => (bhw_pid * bbhw + i.1.val) % ow⟩
  let inPtrV : Tile .ptr [bbhw, 1] :=
    ⟨fun i => (in0, ibs * bV.data (i.1, PUnit.unit) + iifs * g_pid * igd)⟩
  let wPtrV : Tile .ptr [1, bof] :=
    ⟨fun i => (w, wofs * ofV.data (i.2.1, PUnit.unit) + wofs * g_pid * ogd)⟩
  let zAcc : Tile .real [bbhw, bof] := ⟨fun _ => some 0⟩
  let prep (s : BlockState) : BlockState :=
    s |>.setReg "batch_height_width_pid" .nat [] (Tile.scalar bhw_pid)
      |>.setReg "out_feat_pid" .nat [] (Tile.scalar of_pid)
      |>.setReg "group_pid" .nat [] (Tile.scalar g_pid)
      |>.setReg "in_group_dim" .nat [] (Tile.scalar igd)
      |>.setReg "out_group_dim" .nat [] (Tile.scalar ogd)
      |>.setReg "batch_height_width_offset" .nat [bbhw] bhwV
      |>.setReg "batch_height_offset" .nat [bbhw] bhV
      |>.setReg "batch_offset" .nat [bbhw] bV
      |>.setReg "output_feat_offset" .nat [bof] ofV
      |>.setReg "output_height_offset" .nat [bbhw] ohV
      |>.setReg "output_width_offset" .nat [bbhw] owV
      |>.setReg "input_pointer" .ptr [bbhw, 1] inPtrV
      |>.setReg "weight_pointer" .ptr [1, bof] wPtrV
      |>.setReg "accum" .real [bbhw, bof] zAcc
  have hPre14 : ∀ s : BlockState, s.pids 0 = bhw_pid → s.pids 1 = of_pid → s.pids 2 = g_pid →
      stepStmts (kBody.take 14) s = some (prep s) := by
    intro s h0 h1 h2
    rw [hBodyEq]
    dsimp only [List.take]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar bhw_pid) (by simp [evalOp, h0]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar of_pid) (by simp [evalOp, h1]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar g_pid) (by simp [evalOp, h2]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar igd) (by simp [evalOp, Tile.bop, IntegralDType.floorDiv, Broadcast.leftIndex, Broadcast.rightIndex, igd]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar ogd) (by simp [evalOp, Tile.bop, IntegralDType.floorDiv, Broadcast.leftIndex, Broadcast.rightIndex, ogd]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := bhwV) (by simp [evalOp, Tile.bop, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := bhV) (by
      simp [evalOp, Tile.bop, Tile.cop, IntegralDType.floorDiv, ComparableDType.ne,
        Broadcast.leftIndex, Broadcast.rightIndex, TileShape.allIndices, hOWne, bhwV, bhV]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := bV) (by
      simp [evalOp, Tile.bop, Tile.cop, IntegralDType.floorDiv, ComparableDType.ne,
        Broadcast.leftIndex, Broadcast.rightIndex, TileShape.allIndices, hOHne, bhV, bV]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := ofV) (by simp [evalOp, Tile.bop, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := ohV) (by
      simp [evalOp, Tile.bop, Tile.cop, IntegralDType.mod, ComparableDType.ne,
        Broadcast.leftIndex, Broadcast.rightIndex, TileShape.allIndices, hOHne, bhV, ohV]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := owV) (by
      simp [evalOp, Tile.bop, Tile.cop, IntegralDType.mod, ComparableDType.ne,
        Broadcast.leftIndex, Broadcast.rightIndex, TileShape.allIndices, hOWne, bhwV, owV]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := inPtrV) (by
      simp [evalOp, evalOp_expandDim_ofNat0, evalOp_expandDim_ofNat1, Option.bind, Tile.bop, Tile.ptrAdd,
        Tile.expandDim, dropInsertedIndex_ofNat0, dropInsertedIndex_ofNat1, NumericDType.mul, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [inPtrV]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := wPtrV) (by
      simp [evalOp, evalOp_expandDim_ofNat0, evalOp_expandDim_ofNat1, Option.bind, Tile.bop, Tile.ptrAdd,
        Tile.expandDim, dropInsertedIndex_ofNat0, dropInsertedIndex_ofNat1, NumericDType.mul, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [wPtrV]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := zAcc) (by simp [evalOp]; rfl))]
    exact stepStmts_nil_some (prep s)
  have hAgP : (prep s₁).AgreeOn P (prep s₂) :=
    hAg |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
        |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
        |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
        |>.setReg _ _ _ _ |>.setReg _ _ _ _
  -- Outer loop-invariant register predicate
  let OuterRegs (u : BlockState) : Prop :=
    u.regs .nat [] "group_pid" = some (Tile.scalar g_pid) ∧
    u.regs .nat [] "in_group_dim" = some (Tile.scalar igd) ∧
    u.regs .nat [] "out_group_dim" = some (Tile.scalar ogd) ∧
    u.regs .nat [bbhw] "batch_offset" = some bV ∧
    u.regs .nat [bof] "output_feat_offset" = some ofV ∧
    u.regs .nat [bbhw] "output_height_offset" = some ohV ∧
    u.regs .nat [bbhw] "output_width_offset" = some owV ∧
    u.regs .ptr [bbhw, 1] "input_pointer" = some inPtrV ∧
    u.regs .ptr [1, bof] "weight_pointer" = some wPtrV ∧
    (u.regs .real [bbhw, bof] "accum").isSome = Bool.true
  let cBody : List Stmt :=
    [.assign .nat [binf] "input_feat_offset" (.add .nat .scalarL (.ref .nat [] "c") (.arange binf)),
     .assign .int [bbhw] "input_height_offset"
       (.add .int .scalarL (.sub .int .nil (.castNatToInt (.ref .nat [] "h")) (.constInt ph))
         (.mul .int .scalarL (.constInt (sh : Int)) (.castNatToInt (.ref .nat [bbhw] "output_height_offset")))),
     .assign .int [bbhw] "input_width_offset"
       (.add .int .scalarL (.sub .int .nil (.castNatToInt (.ref .nat [] "w")) (.constInt pw))
         (.mul .int .scalarL (.constInt (sw : Int)) (.castNatToInt (.ref .nat [bbhw] "output_width_offset")))),
     .assign .ptr [bbhw, binf] "curr_input_pointer"
       (.ptrAdd Broadcast.nil.consR.consSame
         (.ptrAdd Broadcast.nil.consR.consSame
           (.ptrAdd Broadcast.nil.consL.consR (.ref .ptr [bbhw, 1] "input_pointer")
             (.expandDim 0 (.mul .nat .scalarL (.constNat iifs) (.ref .nat [binf] "input_feat_offset"))))
           (.castIntToNat (.expandDim 1 (.mul .int .scalarL (.castNatToInt (.constNat ihs)) (.ref .int [bbhw] "input_height_offset")))))
         (.castIntToNat (.expandDim 1 (.mul .int .scalarL (.castNatToInt (.constNat iws)) (.ref .int [bbhw] "input_width_offset"))))),
     .assign .ptr [binf, bof] "curr_weight_pointer"
       (.ptrAdd .scalarR
         (.ptrAdd .scalarR
           (.ptrAdd Broadcast.nil.consR.consL (.ref .ptr [1, bof] "weight_pointer")
             (.expandDim 1 (.mul .nat .scalarL (.constNat wifs) (.ref .nat [binf] "input_feat_offset"))))
           (.mul .nat .nil (.constNat whs) (.ref .nat [] "h")))
         (.mul .nat .nil (.constNat wws) (.ref .nat [] "w"))),
     .assign .bool [bbhw, binf] "input_mask"
       (.boolAnd Broadcast.nil.consR.consSame
         (.boolAnd Broadcast.nil.consR.consSame
           (.boolAnd Broadcast.nil.consR.consSame
             (.boolAnd Broadcast.nil.consR.consSame
               (.boolAnd Broadcast.nil.consL.consR
                 (.expandDim 1 (.lt .nat .scalarR (.ref .nat [bbhw] "batch_offset") (.constNat bd)))
                 (.expandDim 0 (.lt .nat .scalarR (.ref .nat [binf] "input_feat_offset") (.ref .nat [] "in_group_dim"))))
               (.expandDim 1 (.le .int .scalarL (.constInt 0) (.ref .int [bbhw] "input_height_offset"))))
             (.expandDim 1 (.lt .int .scalarR (.ref .int [bbhw] "input_height_offset") (.castNatToInt (.constNat ih)))))
           (.expandDim 1 (.le .int .scalarL (.constInt 0) (.ref .int [bbhw] "input_width_offset"))))
         (.expandDim 1 (.lt .int .scalarR (.ref .int [bbhw] "input_width_offset") (.castNatToInt (.constNat iw))))),
     .assign .bool [binf, bof] "weight_mask"
       (.boolAnd Broadcast.nil.consL.consR
         (.expandDim 1 (.lt .nat .scalarR (.ref .nat [binf] "input_feat_offset") (.ref .nat [] "in_group_dim")))
         (.expandDim 0 (.lt .nat .scalarR (.ref .nat [bof] "output_feat_offset") (.ref .nat [] "out_group_dim")))),
     .assign dtype.toTileDType [bbhw, binf] "input_block"
       (.load dtype.toTileDType (.ptr (.ref .ptr [bbhw, binf] "curr_input_pointer"))
         (.maskOther (.ref .bool [bbhw, binf] "input_mask") (.broadcast (.castFloat .real dtype (.const 0.0)) [bbhw, binf]))),
     .assign dtype.toTileDType [binf, bof] "weight_block"
       (.load dtype.toTileDType (.ptr (.ref .ptr [binf, bof] "curr_weight_pointer"))
         (.maskOther (.ref .bool [binf, bof] "weight_mask") (.broadcast (.castFloat .real dtype (.const 0.0)) [binf, bof]))),
     .ifThenElse (.constBool fp16)
       [.assign .fp16 [bbhw, binf] "input_block"
          (.castFloat dtype .fp16 (.withPrecision dtype .fp32 (.ref dtype.toTileDType [bbhw, binf] "input_block"))),
        .assign .fp16 [binf, bof] "weight_block"
          (.castFloat dtype .fp16 (.withPrecision dtype .fp32 (.ref dtype.toTileDType [binf, bof] "weight_block"))),
        .assign .real [bbhw, bof] "accum"
          (.add .real Broadcast.nil.consSame.consSame (.ref .real [bbhw, bof] "accum")
            (.castFloat .fp32 .real (.dotTyped (batch := []) .fp16 .fp16 .fp32 (.ref .fp16 [bbhw, binf] "input_block") (.ref .fp16 [binf, bof] "weight_block") { allowTF32 := some tf32 })))]
       [.assign .real [bbhw, bof] "accum"
          (.add .real Broadcast.nil.consSame.consSame (.ref .real [bbhw, bof] "accum")
            (.castFloat .fp32 .real (.dotTyped (batch := []) dtype dtype .fp32 (.ref dtype.toTileDType [bbhw, binf] "input_block") (.ref dtype.toTileDType [binf, bof] "weight_block") { allowTF32 := some tf32 })))]]
  -- Single c-iteration step (read-only!)
  have hCStep : ∀ (hv : Fin kh) (wv : Fin kw) (cval : Nat) (u₁ u₂ : BlockState),
      u₁.AgreeOn P u₂ → OuterRegs u₁ →
      u₁.regs .nat [] "h" = some (Tile.scalar hv.val) →
      u₁.regs .nat [] "w" = some (Tile.scalar wv.val) →
      ∃ v₁ v₂,
        stepStmts cBody (u₁.setReg "c" .nat [] (Tile.scalar cval)) = some v₁ ∧
        stepStmts cBody (u₂.setReg "c" .nat [] (Tile.scalar cval)) = some v₂ ∧
        v₁.mem = u₁.mem ∧ v₂.mem = u₂.mem ∧ v₁.AgreeOn P v₂ ∧ OuterRegs v₁ ∧
        v₁.regs .nat [] "h" = some (Tile.scalar hv.val) ∧
        v₁.regs .nat [] "w" = some (Tile.scalar wv.val) := by
    intro hv wv cval u₁ u₂ hAgU hOut hh hw
    rcases hOut with ⟨hg, higd, hogd, hb, hof, hoh, how, hinp, hwp, hacc⟩
    obtain ⟨accV, hAcc1⟩ := Option.isSome_iff_exists.mp hacc
    let a₁ := u₁.setReg "c" .nat [] (Tile.scalar cval)
    let a₂ := u₂.setReg "c" .nat [] (Tile.scalar cval)
    let ifoV : Tile .nat [binf] := ⟨fun i => cval + i.1.val⟩
    let ihoV : Tile .int [bbhw] := ⟨fun i => (hv.val : Int) - ph + (sh : Int) * (ohV.data i : Int)⟩
    let iwoV : Tile .int [bbhw] := ⟨fun i => (wv.val : Int) - pw + (sw : Int) * (owV.data i : Int)⟩
    let cinPtrV : Tile .ptr [bbhw, binf] :=
      ⟨fun i => (in0, (ibs * bV.data (i.1, PUnit.unit) + iifs * g_pid * igd) +
        iifs * (cval + i.2.1.val) +
        ((ihs : Int) * ihoV.data (i.1, PUnit.unit)).toNat +
        ((iws : Int) * iwoV.data (i.1, PUnit.unit)).toNat)⟩
    let cwPtrV : Tile .ptr [binf, bof] :=
      ⟨fun i => (w, (wofs * ofV.data (i.2.1, PUnit.unit) + wofs * g_pid * ogd) +
        wifs * (cval + i.1.val) + whs * hv.val + wws * wv.val)⟩
    let inMaskV : Tile .bool [bbhw, binf] :=
      ⟨fun i =>
        ((((decide (bV.data (i.1, PUnit.unit) < bd) && decide (cval + i.2.1.val < igd)) &&
           decide ((0 : Int) ≤ ihoV.data (i.1, PUnit.unit))) &&
          decide (ihoV.data (i.1, PUnit.unit) < (ih : Int))) &&
         decide ((0 : Int) ≤ iwoV.data (i.1, PUnit.unit))) &&
        decide (iwoV.data (i.1, PUnit.unit) < (iw : Int))⟩
    let wMaskV : Tile .bool [binf, bof] :=
      ⟨fun i => decide (cval + i.1.val < igd) && decide (ofV.data (i.2.1, PUnit.unit) < ogd)⟩
    let mkMid (s : BlockState) : BlockState :=
      s |>.setReg "input_feat_offset" .nat [binf] ifoV
        |>.setReg "input_height_offset" .int [bbhw] ihoV
        |>.setReg "input_width_offset" .int [bbhw] iwoV
        |>.setReg "curr_input_pointer" .ptr [bbhw, binf] cinPtrV
        |>.setReg "curr_weight_pointer" .ptr [binf, bof] cwPtrV
        |>.setReg "input_mask" .bool [bbhw, binf] inMaskV
        |>.setReg "weight_mask" .bool [binf, bof] wMaskV
    have hPre7 : ∀ s : BlockState,
        s.regs .nat [] "c" = some (Tile.scalar cval) →
        s.regs .nat [] "h" = some (Tile.scalar hv.val) →
        s.regs .nat [] "w" = some (Tile.scalar wv.val) →
        s.regs .nat [] "in_group_dim" = some (Tile.scalar igd) →
        s.regs .nat [] "out_group_dim" = some (Tile.scalar ogd) →
        s.regs .nat [bbhw] "batch_offset" = some bV →
        s.regs .nat [bof] "output_feat_offset" = some ofV →
        s.regs .nat [bbhw] "output_height_offset" = some ohV →
        s.regs .nat [bbhw] "output_width_offset" = some owV →
        s.regs .ptr [bbhw, 1] "input_pointer" = some inPtrV →
        s.regs .ptr [1, bof] "weight_pointer" = some wPtrV →
        stepStmts (cBody.take 7) s = some (mkMid s) := by
      intro s hc hh' hw' higd' hogd' hb' hof' hoh' how' hinp' hwp'
      dsimp only [cBody, List.take]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := ifoV) (by
        simp [evalOp, hc, Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]; rfl))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := ihoV) (by
        simp [evalOp, hh', hoh', Tile.bop, NumericDType.add, NumericDType.sub, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [ihoV]))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := iwoV) (by
        simp [evalOp, hw', how', Tile.bop, NumericDType.add, NumericDType.sub, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex]; apply tile_ext; intro i; simp [iwoV]))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := cinPtrV) (by
        simp [evalOp, evalOp_expandDim_ofNat0, evalOp_expandDim_ofNat1, Option.bind, hinp', Tile.bop,
          Tile.ptrAdd, Tile.expandDim, dropInsertedIndex_ofNat0, dropInsertedIndex_ofNat1, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex]
        apply tile_ext; intro i; simp [cinPtrV, inPtrV, ifoV]))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := cwPtrV) (by
        simp [evalOp, evalOp_expandDim_ofNat0, evalOp_expandDim_ofNat1, Option.bind, hwp', hh', hw',
          Tile.bop, Tile.ptrAdd, Tile.expandDim, dropInsertedIndex_ofNat0, dropInsertedIndex_ofNat1, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex]
        apply tile_ext; intro i; simp [cwPtrV, wPtrV, ifoV]))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := inMaskV) (by
        simp [evalOp, evalOp_expandDim_ofNat0, evalOp_expandDim_ofNat1, Option.bind, hb', higd',
          Tile.bop, Tile.cop, Tile.expandDim, dropInsertedIndex_ofNat0, dropInsertedIndex_ofNat1, ComparableDType.lt,
          ComparableDType.le, Broadcast.leftIndex, Broadcast.rightIndex]
        apply tile_ext; intro i; simp [inMaskV, ifoV]))]
      rw [stepStmts_cons_some (stepStmt_assign_some (v := wMaskV) (by
        simp [evalOp, evalOp_expandDim_ofNat0, evalOp_expandDim_ofNat1, Option.bind, higd', hogd',
          hof', Tile.bop, Tile.cop, Tile.expandDim, dropInsertedIndex_ofNat0, dropInsertedIndex_ofNat1, ComparableDType.lt,
          Broadcast.leftIndex, Broadcast.rightIndex]
        apply tile_ext; intro i; simp [wMaskV, ifoV]))]
      exact stepStmts_nil_some (mkMid s)
    have hAgM : (mkMid a₁).AgreeOn P (mkMid a₂) :=
      (hAgU.setReg _ _ _ _) |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
        |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
    let zeroDT (sh : TileShape) : Tile dtype.toTileDType sh := ⟨fun _ => FloatDType.cast .real dtype (some 0.0)⟩
    have hZeval : ∀ (sh : TileShape) (s : BlockState),
        evalOp (.broadcast (.castFloat .real dtype (.const 0.0)) sh) s =
        some (zeroDT sh) := by
      intro sh s; simp [evalOp, zeroDT]
    obtain ⟨vIn, hLin1, hLin2⟩ := evalOp_load_ptr_maskOther_agree (dt := dtype.toTileDType) (sh := [bbhw, binf])
      (ptr := .ref .ptr [bbhw, binf] "curr_input_pointer")
      (m := .ref .bool [bbhw, binf] "input_mask")
      (oth := .broadcast (.castFloat .real dtype (.const 0.0)) [bbhw, binf]) (pad := .zero)
      (s₁ := mkMid a₁) (s₂ := mkMid a₂) (pv := cinPtrV) (mv := inMaskV) (ov := zeroDT [bbhw, binf])
      (by simp [mkMid, evalOp]) (by simp [mkMid, evalOp])
      (by simp [mkMid, evalOp]) (by simp [mkMid, evalOp])
      (hZeval _ _) (hZeval _ _)
      (fun i hi => by
        simp only [inMaskV, Bool.and_eq_true, decide_eq_true_eq] at hi
        rcases hi with ⟨⟨⟨⟨⟨hbL, hcfL⟩, hih0⟩, hihL⟩, hiw0⟩, hiwL⟩
        exact hAgM.mem (Or.inl ⟨rfl, hv, wv, ⟨cval + i.2.1.val, hcfL⟩, i.1, hbL, hih0, hihL, hiw0, hiwL, rfl⟩))
    let b₁ := (mkMid a₁).setReg "input_block" dtype.toTileDType [bbhw, binf] vIn
    let b₂ := (mkMid a₂).setReg "input_block" dtype.toTileDType [bbhw, binf] vIn
    have hAgB : b₁.AgreeOn P b₂ := hAgM.setReg _ _ _ _
    obtain ⟨vW, hLw1, hLw2⟩ := evalOp_load_ptr_maskOther_agree (dt := dtype.toTileDType) (sh := [binf, bof])
      (ptr := .ref .ptr [binf, bof] "curr_weight_pointer")
      (m := .ref .bool [binf, bof] "weight_mask")
      (oth := .broadcast (.castFloat .real dtype (.const 0.0)) [binf, bof]) (pad := .zero)
      (s₁ := b₁) (s₂ := b₂) (pv := cwPtrV) (mv := wMaskV) (ov := zeroDT [binf, bof])
      (by simp [b₁, mkMid, evalOp]) (by simp [b₂, mkMid, evalOp])
      (by simp [b₁, mkMid, evalOp]) (by simp [b₂, mkMid, evalOp])
      (hZeval _ _) (hZeval _ _)
      (fun i hi => by
        simp only [wMaskV, Bool.and_eq_true, decide_eq_true_eq] at hi
        exact hAgB.mem (Or.inr ⟨rfl, hv, wv, ⟨cval + i.1.val, hi.1⟩, i.2.1, hi.2, rfl⟩))
    let c₁ := b₁.setReg "weight_block" dtype.toTileDType [binf, bof] vW
    let c₂ := b₂.setReg "weight_block" dtype.toTileDType [binf, bof] vW
    have hAgC : c₁.AgreeOn P c₂ := hAgB.setReg _ _ _ _
    have hAccC1 : c₁.regs .real [bbhw, bof] "accum" = some accV := by
      simp [c₁, b₁, mkMid, a₁, hAcc1]
    have hAccC2 : c₂.regs .real [bbhw, bof] "accum" = some accV := by
      rw [← hAgC.regs]; exact hAccC1
    -- Step the `if fp16` branch (pure arithmetic updating only `input_block`, `weight_block`, `accum`)
    have hDotStep : ∃ v₁ v₂,
        stepStmts (cBody.drop 9) c₁ = some v₁ ∧
        stepStmts (cBody.drop 9) c₂ = some v₂ ∧
        v₁.mem = u₁.mem ∧ v₂.mem = u₂.mem ∧ v₁.AgreeOn P v₂ ∧ OuterRegs v₁ ∧
        v₁.regs .nat [] "h" = some (Tile.scalar hv.val) ∧
        v₁.regs .nat [] "w" = some (Tile.scalar wv.val) := by
      cases hFp : fp16
      · let dotV : Tile .fp32 [bbhw, bof] :=
          ⟨fun i => FloatDType.cast .real .fp32
            ((Tile.dot [] (M := bbhw) (K := binf) (N := bof)
              ⟨fun j => FloatDType.cast dtype .real (vIn.data j)⟩
              ⟨fun j => FloatDType.cast dtype .real (vW.data j)⟩).data i)⟩
        let accNext := Tile.bop NumericDType.real.add Broadcast.nil.consSame.consSame accV
          ⟨fun i => FloatDType.cast .fp32 .real (dotV.data i)⟩
        let v₁ := c₁.setReg "accum" .real [bbhw, bof] accNext
        let v₂ := c₂.setReg "accum" .real [bbhw, bof] accNext
        refine ⟨v₁, v₂, ?_, ?_, rfl, rfl, hAgC.setReg _ _ _ _, ?_, ?_, ?_⟩
        · dsimp only [cBody, List.drop]
          rw [stepStmts_cons_some (by
            rw [stepStmt_ifThenElse_false (by simp [evalOp, hFp])]
            rw [stepStmts_cons_some (stepStmt_assign_some (v := accNext)
              (evalOp_add_of (evalOp_ref_of hAccC1)
                (evalOp_castFloat_of (evalOp_dotTyped_of (evalOp_ref_of (by simp [c₁, b₁])) (evalOp_ref_of (by simp [c₁]))))))]
            exact stepStmts_nil_some v₁)]
          exact stepStmts_nil_some v₁
        · dsimp only [cBody, List.drop]
          rw [stepStmts_cons_some (by
            rw [stepStmt_ifThenElse_false (by simp [evalOp, hFp])]
            rw [stepStmts_cons_some (stepStmt_assign_some (v := accNext)
              (evalOp_add_of (evalOp_ref_of hAccC2)
                (evalOp_castFloat_of (evalOp_dotTyped_of (evalOp_ref_of (by simp [c₂, b₂])) (evalOp_ref_of (by simp [c₂]))))))]
            exact stepStmts_nil_some v₂)]
          exact stepStmts_nil_some v₂
        · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, by simp [v₁]⟩ <;>
            simp [v₁, c₁, b₁, mkMid, a₁, hg, higd, hogd, hb, hof, hoh, how, hinp, hwp]
        · simp [v₁, c₁, b₁, mkMid, a₁, hh]
        · simp [v₁, c₁, b₁, mkMid, a₁, hw]
      · let vIn16 : Tile .fp16 [bbhw, binf] := ⟨fun i => FloatDType.cast dtype .fp16 (vIn.data i)⟩
        let vW16 : Tile .fp16 [binf, bof] := ⟨fun i => FloatDType.cast dtype .fp16 (vW.data i)⟩
        let dotV : Tile .fp32 [bbhw, bof] :=
          ⟨fun i => FloatDType.cast .real .fp32
            ((Tile.dot [] (M := bbhw) (K := binf) (N := bof)
              ⟨fun j => FloatDType.cast .fp16 .real (vIn16.data j)⟩
              ⟨fun j => FloatDType.cast .fp16 .real (vW16.data j)⟩).data i)⟩
        let accNext := Tile.bop NumericDType.real.add Broadcast.nil.consSame.consSame accV
          ⟨fun i => FloatDType.cast .fp32 .real (dotV.data i)⟩
        let v₁ := ((c₁.setReg "input_block" .fp16 [bbhw, binf] vIn16).setReg "weight_block" .fp16 [binf, bof] vW16).setReg "accum" .real [bbhw, bof] accNext
        let v₂ := ((c₂.setReg "input_block" .fp16 [bbhw, binf] vIn16).setReg "weight_block" .fp16 [binf, bof] vW16).setReg "accum" .real [bbhw, bof] accNext
        refine ⟨v₁, v₂, ?_, ?_, rfl, rfl, ((hAgC.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _, ?_, ?_, ?_⟩
        · dsimp only [cBody, List.drop]
          rw [stepStmts_cons_some (by
            rw [stepStmt_ifThenElse_true (by simp [evalOp, hFp])]
            rw [stepStmts_cons_some (stepStmt_assign_some (v := vIn16)
              (evalOp_castFloat_of (evalOp_withPrecision_of (evalOp_ref_of (by simp [c₁, b₁])))))]
            rw [stepStmts_cons_some (stepStmt_assign_some (v := vW16)
              (evalOp_castFloat_of (evalOp_withPrecision_of (evalOp_ref_of (by simp [c₁])))))]
            rw [stepStmts_cons_some (stepStmt_assign_some (v := accNext)
              (evalOp_add_of (evalOp_ref_of (by simp [hAccC1]))
                (evalOp_castFloat_of (evalOp_dotTyped_of (evalOp_ref_of (by simp)) (evalOp_ref_of (by simp))))))]
            exact stepStmts_nil_some v₁)]
          exact stepStmts_nil_some v₁
        · dsimp only [cBody, List.drop]
          rw [stepStmts_cons_some (by
            rw [stepStmt_ifThenElse_true (by simp [evalOp, hFp])]
            rw [stepStmts_cons_some (stepStmt_assign_some (v := vIn16)
              (evalOp_castFloat_of (evalOp_withPrecision_of (evalOp_ref_of (by simp [c₂, b₂])))))]
            rw [stepStmts_cons_some (stepStmt_assign_some (v := vW16)
              (evalOp_castFloat_of (evalOp_withPrecision_of (evalOp_ref_of (by simp [c₂])))))]
            rw [stepStmts_cons_some (stepStmt_assign_some (v := accNext)
              (evalOp_add_of (evalOp_ref_of (by simp [hAccC2]))
                (evalOp_castFloat_of (evalOp_dotTyped_of (evalOp_ref_of (by simp)) (evalOp_ref_of (by simp))))))]
            exact stepStmts_nil_some v₂)]
          exact stepStmts_nil_some v₂
        · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, by simp [v₁]⟩ <;>
            simp [v₁, c₁, b₁, mkMid, a₁, hg, higd, hogd, hb, hof, hoh, how, hinp, hwp]
        · simp [v₁, c₁, b₁, mkMid, a₁, hh]
        · simp [v₁, c₁, b₁, mkMid, a₁, hw]
    obtain ⟨v₁, v₂, hD1, hD2, hvm1, hvm2, hAgV, hOutV, hhv, hwv⟩ := hDotStep
    have hPre7_1 : stepStmts (cBody.take 7) a₁ = some (mkMid a₁) :=
      hPre7 a₁ (by simp [a₁]) (by simp [a₁, hh]) (by simp [a₁, hw]) (by simp [a₁, higd])
        (by simp [a₁, hogd]) (by simp [a₁, hb]) (by simp [a₁, hof]) (by simp [a₁, hoh])
        (by simp [a₁, how]) (by simp [a₁, hinp]) (by simp [a₁, hwp])
    have hPre7_2 : stepStmts (cBody.take 7) a₂ = some (mkMid a₂) :=
      hPre7 a₂ (by simp [a₂]) (by simp [a₂, ← hAgU.regs, hh]) (by simp [a₂, ← hAgU.regs, hw])
        (by simp [a₂, ← hAgU.regs, higd]) (by simp [a₂, ← hAgU.regs, hogd])
        (by simp [a₂, ← hAgU.regs, hb]) (by simp [a₂, ← hAgU.regs, hof])
        (by simp [a₂, ← hAgU.regs, hoh]) (by simp [a₂, ← hAgU.regs, how])
        (by simp [a₂, ← hAgU.regs, hinp]) (by simp [a₂, ← hAgU.regs, hwp])
    have hLd1 : stepStmts ((cBody.drop 7).take 2) (mkMid a₁) = some c₁ := by
      dsimp only [cBody, List.drop, List.take]
      exact stepStmts_cons_of (stepStmt_assign_some hLin1) (stepStmts_cons_of (stepStmt_assign_some hLw1) (stepStmts_nil_some c₁))
    have hLd2 : stepStmts ((cBody.drop 7).take 2) (mkMid a₂) = some c₂ := by
      dsimp only [cBody, List.drop, List.take]
      exact stepStmts_cons_of (stepStmt_assign_some hLin2) (stepStmts_cons_of (stepStmt_assign_some hLw2) (stepStmts_nil_some c₂))
    refine ⟨v₁, v₂, ?_, ?_, hvm1, hvm2, hAgV, hOutV, hhv, hwv⟩
    · rw [list_split3 cBody 7 9 (by decide)]
      exact stepStmts_append_some (stepStmts_append_some hPre7_1 hLd1) hD1
    · rw [list_split3 cBody 7 9 (by decide)]
      exact stepStmts_append_some (stepStmts_append_some hPre7_2 hLd2) hD2
  -- Inner `c` forRangeAux (read-only!)
  have hCLoop : ∀ (fuel cur : Nat), igd - cur ≤ fuel →
      ∀ (hv : Fin kh) (wv : Fin kw) (u₁ u₂ : BlockState),
        u₁.AgreeOn P u₂ → OuterRegs u₁ →
        u₁.regs .nat [] "h" = some (Tile.scalar hv.val) →
        u₁.regs .nat [] "w" = some (Tile.scalar wv.val) →
        ∃ v₁ v₂,
          stepForRangeAux "c" cur igd binf cBody u₁ = some v₁ ∧
          stepForRangeAux "c" cur igd binf cBody u₂ = some v₂ ∧
          v₁.mem = u₁.mem ∧ v₂.mem = u₂.mem ∧ v₁.AgreeOn P v₂ ∧ OuterRegs v₁ ∧
          v₁.regs .nat [] "h" = some (Tile.scalar hv.val) ∧
          v₁.regs .nat [] "w" = some (Tile.scalar wv.val) := by
    intro fuel
    induction fuel with
    | zero =>
      intro cur hle _ _ u₁ u₂ hAgU hOut hh hw
      have hge : igd ≤ cur := by omega
      exact ⟨u₁, u₂, stepForRangeAux_ge hBinfNe hge, stepForRangeAux_ge hBinfNe hge, rfl, rfl, hAgU, hOut, hh, hw⟩
    | succ fuel ih =>
      intro cur hle hv wv u₁ u₂ hAgU hOut hh hw
      by_cases hlt : cur < igd
      · obtain ⟨m₁, m₂, hm1, hm2, hmm1, hmm2, hAgM, hOutM, hhm, hwm⟩ := hCStep hv wv cur u₁ u₂ hAgU hOut hh hw
        obtain ⟨v₁, v₂, hv1, hv2, hvm1, hvm2, hAgV, hOutV, hhv, hwv⟩ :=
          ih (cur + binf) (by omega) hv wv m₁ m₂ hAgM hOutM hhm hwm
        exact ⟨v₁, v₂, by rw [stepForRangeAux_lt hBinfNe hlt, hm1]; exact hv1,
          by rw [stepForRangeAux_lt hBinfNe hlt, hm2]; exact hv2,
          hvm1.trans hmm1, hvm2.trans hmm2, hAgV, hOutV, hhv, hwv⟩
      · exact ⟨u₁, u₂, stepForRangeAux_ge hBinfNe (Nat.le_of_not_lt hlt),
          stepForRangeAux_ge hBinfNe (Nat.le_of_not_lt hlt), rfl, rfl, hAgU, hOut, hh, hw⟩
  -- Middle `w` forLoop (read-only!)
  let wBody : List Stmt := [.forRangeDyn "c" (.constNat 0) (.ref .nat [] "in_group_dim") (.constNat binf) cBody]
  have hWLoop : ∀ (rem cur : Nat), cur + rem = kw →
      ∀ (hv : Fin kh) (u₁ u₂ : BlockState),
        u₁.AgreeOn P u₂ → OuterRegs u₁ →
        u₁.regs .nat [] "h" = some (Tile.scalar hv.val) →
        ∃ v₁ v₂,
          stepForLoopAux "w" cur kw wBody u₁ = some v₁ ∧
          stepForLoopAux "w" cur kw wBody u₂ = some v₂ ∧
          v₁.mem = u₁.mem ∧ v₂.mem = u₂.mem ∧ v₁.AgreeOn P v₂ ∧ OuterRegs v₁ ∧
          v₁.regs .nat [] "h" = some (Tile.scalar hv.val) := by
    intro rem
    induction rem with
    | zero =>
      intro cur hcur _ u₁ u₂ hAgU hOut hh
      exact ⟨u₁, u₂, stepForLoopAux_ge (by omega), stepForLoopAux_ge (by omega), rfl, rfl, hAgU, hOut, hh⟩
    | succ rem ih =>
      intro cur hcur hv u₁ u₂ hAgU hOut hh
      have hlt : cur < kw := by omega
      let a₁ := u₁.setReg "w" .nat [] (Tile.scalar cur)
      let a₂ := u₂.setReg "w" .nat [] (Tile.scalar cur)
      have hOutA : OuterRegs a₁ := by
        rcases hOut with ⟨hg, higd, hogd, hb, hof, hoh, how, hinp, hwp, hacc⟩
        refine ⟨by simp [a₁, hg], by simp [a₁, higd], by simp [a₁, hogd], by simp [a₁, hb],
          by simp [a₁, hof], by simp [a₁, hoh], by simp [a₁, how], by simp [a₁, hinp],
          by simp [a₁, hwp], by simp [a₁, hacc]⟩
      obtain ⟨m₁, m₂, hm1, hm2, hmm1, hmm2, hAgM, hOutM, hhm, _⟩ :=
        hCLoop igd 0 (Nat.le_refl _) hv ⟨cur, hlt⟩ a₁ a₂ (hAgU.setReg _ _ _ _) hOutA (by simp [a₁, hh]) (by simp [a₁])
      have hStepW1 : stepStmts wBody a₁ = some m₁ := by
        dsimp only [wBody]
        rw [stepStmts_cons_some (by simp [stepStmt, evalOp, hOutA.2.1]; exact hm1)]
        exact stepStmts_nil_some m₁
      have hStepW2 : stepStmts wBody a₂ = some m₂ := by
        dsimp only [wBody]
        have higd2 : a₂.regs .nat [] "in_group_dim" = some (Tile.scalar igd) := by
          rw [← (hAgU.setReg "w" .nat [] (Tile.scalar cur)).regs]; exact hOutA.2.1
        rw [stepStmts_cons_some (by simp [stepStmt, evalOp, higd2]; exact hm2)]
        exact stepStmts_nil_some m₂
      obtain ⟨v₁, v₂, hv1, hv2, hvm1, hvm2, hAgV, hOutV, hhv⟩ :=
        ih (cur + 1) (by omega) hv m₁ m₂ hAgM hOutM hhm
      exact ⟨v₁, v₂, by rw [stepForLoopAux_lt hlt, hStepW1]; exact hv1,
        by rw [stepForLoopAux_lt hlt, hStepW2]; exact hv2,
        hvm1.trans hmm1, hvm2.trans hmm2, hAgV, hOutV, hhv⟩
  -- Outer `h` forLoop (read-only!)
  let hBody : List Stmt := [.forLoop "w" kw wBody]
  have hHLoop : ∀ (rem cur : Nat), cur + rem = kh →
      ∀ (u₁ u₂ : BlockState),
        u₁.AgreeOn P u₂ → OuterRegs u₁ →
        ∃ v₁ v₂,
          stepForLoopAux "h" cur kh hBody u₁ = some v₁ ∧
          stepForLoopAux "h" cur kh hBody u₂ = some v₂ ∧
          v₁.mem = u₁.mem ∧ v₂.mem = u₂.mem ∧ v₁.AgreeOn P v₂ ∧ OuterRegs v₁ := by
    intro rem
    induction rem with
    | zero =>
      intro cur hcur u₁ u₂ hAgU hOut
      exact ⟨u₁, u₂, stepForLoopAux_ge (by omega), stepForLoopAux_ge (by omega), rfl, rfl, hAgU, hOut⟩
    | succ rem ih =>
      intro cur hcur u₁ u₂ hAgU hOut
      have hlt : cur < kh := by omega
      let a₁ := u₁.setReg "h" .nat [] (Tile.scalar cur)
      let a₂ := u₂.setReg "h" .nat [] (Tile.scalar cur)
      have hOutA : OuterRegs a₁ := by
        rcases hOut with ⟨hg, higd, hogd, hb, hof, hoh, how, hinp, hwp, hacc⟩
        refine ⟨by simp [a₁, hg], by simp [a₁, higd], by simp [a₁, hogd], by simp [a₁, hb],
          by simp [a₁, hof], by simp [a₁, hoh], by simp [a₁, how], by simp [a₁, hinp],
          by simp [a₁, hwp], by simp [a₁, hacc]⟩
      obtain ⟨m₁, m₂, hm1, hm2, hmm1, hmm2, hAgM, hOutM, _⟩ :=
        hWLoop kw 0 (Nat.zero_add kw) ⟨cur, hlt⟩ a₁ a₂ (hAgU.setReg _ _ _ _) hOutA (by simp [a₁])
      have hStepH1 : stepStmts hBody a₁ = some m₁ := by
        dsimp only [hBody]; rw [stepStmts_cons_some (by simp only [stepStmt]; exact hm1)]; exact stepStmts_nil_some m₁
      have hStepH2 : stepStmts hBody a₂ = some m₂ := by
        dsimp only [hBody]; rw [stepStmts_cons_some (by simp only [stepStmt]; exact hm2)]; exact stepStmts_nil_some m₂
      obtain ⟨v₁, v₂, hv1, hv2, hvm1, hvm2, hAgV, hOutV⟩ := ih (cur + 1) (by omega) m₁ m₂ hAgM hOutM
      exact ⟨v₁, v₂, by rw [stepForLoopAux_lt hlt, hStepH1]; exact hv1,
        by rw [stepForLoopAux_lt hlt, hStepH2]; exact hv2,
        hvm1.trans hmm1, hvm2.trans hmm2, hAgV, hOutV⟩
  have hOutPrep : OuterRegs (prep s₁) := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp [prep]
  obtain ⟨v₁, v₂, hv1, hv2, hvm1, hvm2, hAgV, hOutV⟩ := hHLoop kh 0 (Nat.zero_add kh) (prep s₁) (prep s₂) hAgP hOutPrep
  rcases hOutV with ⟨hvg, _, hvogd, hvb, hvof, hvoh, hvow, _, _, hvacc⟩
  obtain ⟨accFin, hAccFin⟩ := Option.isSome_iff_exists.mp hvacc
  -- Final output pointer, mask, and single masked store (stmts 15..17)
  let outPtrV : Tile .ptr [bbhw, bof] :=
    ⟨fun i => (out0, oobs * bV.data (i.1, PUnit.unit) +
      oofs * (g_pid * ogd + ofV.data (i.2.1, PUnit.unit)) +
      ohs * ohV.data (i.1, PUnit.unit) + ows * owV.data (i.1, PUnit.unit))⟩
  let outMaskV : Tile .bool [bbhw, bof] :=
    ⟨fun i =>
      ((decide (bV.data (i.1, PUnit.unit) < bd) && decide (ofV.data (i.2.1, PUnit.unit) < ogd)) &&
       decide (ohV.data (i.1, PUnit.unit) < oh)) &&
      decide (owV.data (i.1, PUnit.unit) < ow)⟩
  let w₁ := (v₁.setReg "output_pointer" .ptr [bbhw, bof] outPtrV).setReg "output_mask" .bool [bbhw, bof] outMaskV
  let w₂ := (v₂.setReg "output_pointer" .ptr [bbhw, bof] outPtrV).setReg "output_mask" .bool [bbhw, bof] outMaskV
  have hAgW : w₁.AgreeOn P w₂ := (hAgV.setReg _ _ _ _).setReg _ _ _ _
  obtain ⟨F₁, F₂, hSt1, hSt2, hWF1, hWF2, _, hAgF⟩ :=
    stepStmt_store_ptr_mask_agree (dt := dtype.toTileDType) (sh := [bbhw, bof])
      (ptr := .ref .ptr [bbhw, bof] "output_pointer")
      (val := .castFloat .real dtype (.withPrecision .real .fp32 (.ref .real [bbhw, bof] "accum")))
      (m := .ref .bool [bbhw, bof] "output_mask") (s₁ := w₁) (s₂ := w₂)
      (pv := outPtrV) (vv := ⟨fun i => FloatDType.cast .real dtype (accFin.data i)⟩) (mv := outMaskV)
      (own := own) hAgW
      (evalOp_castFloat_of (evalOp_withPrecision_of (evalOp_ref_of (by simp [w₁, hAccFin]))))
      (evalOp_castFloat_of (evalOp_withPrecision_of (evalOp_ref_of (by simp [w₂, ← hAgV.regs, hAccFin]))))
      (by simp [w₁, evalOp]) (by simp [w₂, evalOp])
      (by simp [w₁, evalOp]) (by simp [w₂, evalOp])
      (fun i hi => by
        simp only [outMaskV, Bool.and_eq_true, decide_eq_true_eq] at hi
        rcases hi with ⟨⟨⟨hbL, hofL⟩, hohL⟩, howL⟩
        exact ⟨rfl, i.1, i.2.1, hbL, hofL, hohL, howL, rfl⟩)
  have hOutPrep2 : ∀ s : BlockState,
      s.regs .nat [] "group_pid" = some (Tile.scalar g_pid) →
      s.regs .nat [] "out_group_dim" = some (Tile.scalar ogd) →
      s.regs .nat [bbhw] "batch_offset" = some bV →
      s.regs .nat [bof] "output_feat_offset" = some ofV →
      s.regs .nat [bbhw] "output_height_offset" = some ohV →
      s.regs .nat [bbhw] "output_width_offset" = some owV →
      stepStmts ((kBody.drop 15).take 2) s =
        some ((s.setReg "output_pointer" .ptr [bbhw, bof] outPtrV).setReg "output_mask" .bool [bbhw, bof] outMaskV) := by
    intro s hg' hogd' hb' hof' hoh' how'
    rw [hBodyEq]; dsimp only [List.drop, List.take]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := outPtrV) (by
      simp [evalOp, evalOp_expandDim_ofNat0, evalOp_expandDim_ofNat1, Option.bind, hg', hogd', hb',
        hof', hoh', how', Tile.bop, Tile.ptrAdd, Tile.expandDim, dropInsertedIndex_ofNat0, dropInsertedIndex_ofNat1,
        NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]
      apply tile_ext; intro i; simp [outPtrV]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := outMaskV) (by
      simp [evalOp, evalOp_expandDim_ofNat0, evalOp_expandDim_ofNat1, Option.bind, hogd', hb', hof',
        hoh', how', Tile.bop, Tile.cop, Tile.expandDim, dropInsertedIndex_ofNat0, dropInsertedIndex_ofNat1,
        ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
      apply tile_ext; intro i; simp [outMaskV]))]
    exact stepStmts_nil_some _
  have hSplit : kBody = kBody.take 14 ++ (kBody.drop 14).take 1 ++ (kBody.drop 15).take 2 ++ kBody.drop 17 :=
    list_split4 kBody 14 15 17 (by decide) (by decide)
  have hLoop1 : stepStmts ((kBody.drop 14).take 1) (prep s₁) = some v₁ := by
    rw [hBodyEq]; dsimp only [List.drop, List.take]
    rw [stepStmts_cons_some (by simp only [stepStmt]; exact hv1)]; exact stepStmts_nil_some v₁
  have hLoop2 : stepStmts ((kBody.drop 14).take 1) (prep s₂) = some v₂ := by
    rw [hBodyEq]; dsimp only [List.drop, List.take]
    rw [stepStmts_cons_some (by simp only [stepStmt]; exact hv2)]; exact stepStmts_nil_some v₂
  have hTail1 : stepStmts (kBody.drop 17) w₁ = some F₁ := by
    rw [hBodyEq]; dsimp only [List.drop]; exact stepStmts_cons_of hSt1 (stepStmts_nil_some F₁)
  have hTail2 : stepStmts (kBody.drop 17) w₂ = some F₂ := by
    rw [hBodyEq]; dsimp only [List.drop]; exact stepStmts_cons_of hSt2 (stepStmts_nil_some F₂)
  refine ⟨F₁, F₂, ?_, ?_, ?_, ?_, ?_⟩
  · change stepStmts kBody s₁ = some F₁; rw [hSplit]
    exact stepStmts_append_some (stepStmts_append_some (stepStmts_append_some (hPre14 s₁ hp0 hp1 hp2) hLoop1)
      (hOutPrep2 v₁ hvg hvogd hvb hvof hvoh hvow)) hTail1
  · change stepStmts kBody s₂ = some F₂; rw [hSplit]
    exact stepStmts_append_some (stepStmts_append_some (stepStmts_append_some (hPre14 s₂ hp0₂ hp1₂ hp2₂) hLoop2)
      (hOutPrep2 v₂ (by rw [← hAgV.regs]; exact hvg) (by rw [← hAgV.regs]; exact hvogd)
        (by rw [← hAgV.regs]; exact hvb) (by rw [← hAgV.regs]; exact hvof)
        (by rw [← hAgV.regs]; exact hvoh) (by rw [← hAgV.regs]; exact hvow))) hTail2
  · intro r off hnot
    calc s₁.mem r off = v₁.mem r off := (congrFun (congrFun hvm1 r) off).symm
      _ = F₁.mem r off := hWF1 r off hnot
  · intro r off hnot
    calc s₂.mem r off = v₂.mem r off := (congrFun (congrFun hvm2 r) off).symm
      _ = F₂.mem r off := hWF2 r off hnot
  · intro r off ⟨hr, i, j, hbL, hofL, hohL, howL, ho⟩
    refine hAgF.mem (Or.inr ⟨(i, j, PUnit.unit), ?_, ?_⟩)
    · simp [outMaskV, bV, ofV, ohV, owV, ogd, hbL, hofL, hohL, howL]
    · exact Prod.ext hr.symm ho.symm

/-- Row 9 (`triton_conv2d_fwd`): whole-grid structural contract on `Conv2d.Pasted.originalKernel`
across all `dtype : FloatDType`, `fp16 : Bool`, and `tf32 : Bool` under positive output spatial
dimensions, positive `BLOCK_SIZE_IN_FEAT`, and valid 4D output strides (zero self-premises). -/
theorem triton_conv2d_fwd_structural (dtype : FloatDType)
    (input_pointer weight_pointer output_pointer : RegionName)
    (batch_dim in_feat_dim in_height in_width out_feat_dim out_height out_width
      input_batch_stride input_in_feat_stride input_height_stride input_width_stride
      weight_out_feat_stride weight_in_feat_stride weight_height_stride weight_width_stride
      output_batch_stride output_out_feat_stride output_height_stride output_width_stride
      kernel_height kernel_width stride_height stride_width groups : Nat)
    (padding_height padding_width : Int)
    (BLOCK_SIZE_BATCH_HEIGHT_WIDTH BLOCK_SIZE_IN_FEAT BLOCK_SIZE_OUT_FEAT G0 G1 : Nat)
    (fp16 tf32 : Bool)
    (hOH : 0 < out_height) (hOW : 0 < out_width) (hBinf : 0 < BLOCK_SIZE_IN_FEAT)
    (hOws : 0 < output_width_stride)
    (hOhs : out_width * output_width_stride ≤ output_height_stride)
    (hOofs : out_height * output_height_stride ≤ output_out_feat_stride)
    (hOobs : groups * (out_feat_dim / groups) * output_out_feat_stride ≤ output_batch_stride)
    (s : BlockState) :
    GridStructural
      (originalKernel dtype input_pointer weight_pointer output_pointer
        batch_dim in_feat_dim in_height in_width out_feat_dim out_height out_width
        input_batch_stride input_in_feat_stride input_height_stride input_width_stride
        weight_out_feat_stride weight_in_feat_stride weight_height_stride weight_width_stride
        output_batch_stride output_out_feat_stride output_height_stride output_width_stride
        kernel_height kernel_width stride_height stride_width groups
        padding_height padding_width
        BLOCK_SIZE_BATCH_HEIGHT_WIDTH BLOCK_SIZE_IN_FEAT BLOCK_SIZE_OUT_FEAT
        fp16 tf32).toAlgKernel
      ⟨[G0, G1, groups]⟩
      (fun idx => conv2dFoot output_pointer batch_dim out_feat_dim out_height out_width
        output_batch_stride output_out_feat_stride output_height_stride output_width_stride
        groups BLOCK_SIZE_BATCH_HEIGHT_WIDTH BLOCK_SIZE_OUT_FEAT
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => conv2dReadDom input_pointer weight_pointer
        batch_dim in_feat_dim in_height in_width out_feat_dim out_height out_width
        input_batch_stride input_in_feat_stride input_height_stride input_width_stride
        weight_out_feat_stride weight_in_feat_stride weight_height_stride weight_width_stride
        kernel_height kernel_width stride_height stride_width groups padding_height padding_width
        BLOCK_SIZE_BATCH_HEIGHT_WIDTH BLOCK_SIZE_OUT_FEAT
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (conv2dAlloc output_pointer batch_dim output_batch_stride) s := by
  refine GridStructural.ofProgram
    (fun idx => ProgramStructural.ofLockstep fun s₁ s₂ hAg hp _ _ _ =>
      conv2d_lockstep dtype input_pointer weight_pointer output_pointer
        batch_dim in_feat_dim in_height in_width out_feat_dim out_height out_width
        input_batch_stride input_in_feat_stride input_height_stride input_width_stride
        weight_out_feat_stride weight_in_feat_stride weight_height_stride weight_width_stride
        output_batch_stride output_out_feat_stride output_height_stride output_width_stride
        kernel_height kernel_width stride_height stride_width groups padding_height padding_width
        BLOCK_SIZE_BATCH_HEIGHT_WIDTH BLOCK_SIZE_IN_FEAT BLOCK_SIZE_OUT_FEAT fp16 tf32
        hOH hOW hBinf (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) s₁ s₂ hAg
        (by simpa [BlockState.withGridIndex] using congrFun hp 0)
        (by simpa [BlockState.withGridIndex] using congrFun hp 1)
        (by simpa [BlockState.withGridIndex] using congrFun hp 2))
    (fun st idx F _ _ hE => writeWithin_ofLockstep
      (fun s₁ s₂ hAg hp _ _ _ =>
        conv2d_lockstep dtype input_pointer weight_pointer output_pointer
          batch_dim in_feat_dim in_height in_width out_feat_dim out_height out_width
          input_batch_stride input_in_feat_stride input_height_stride input_width_stride
          weight_out_feat_stride weight_in_feat_stride weight_height_stride weight_width_stride
          output_batch_stride output_out_feat_stride output_height_stride output_width_stride
          kernel_height kernel_width stride_height stride_width groups padding_height padding_width
          BLOCK_SIZE_BATCH_HEIGHT_WIDTH BLOCK_SIZE_IN_FEAT BLOCK_SIZE_OUT_FEAT fp16 tf32
          hOH hOW hBinf (idx.toPids 0) (idx.toPids 1) (idx.toPids 2) s₁ s₂ hAg
          (by simpa [BlockState.withGridIndex] using congrFun hp 0)
          (by simpa [BlockState.withGridIndex] using congrFun hp 1)
          (by simpa [BlockState.withGridIndex] using congrFun hp 2)) hE)
    (fun idx₁ idx₂ hne ⟨r, off⟩ ⟨_, i₁, j₁, _, hof₁, hoh₁, how₁, ho₁⟩ ⟨_, i₂, j₂, _, hof₂, hoh₂, how₂, ho₂⟩ => by
      have hg₁ : idx₁.toPids 2 < groups := grid3_pid2_lt idx₁
      have hg₂ : idx₂.toPids 2 < groups := grid3_pid2_lt idx₂
      set bhw₁ := idx₁.toPids 0 * BLOCK_SIZE_BATCH_HEIGHT_WIDTH + i₁.val
      set bhw₂ := idx₂.toPids 0 * BLOCK_SIZE_BATCH_HEIGHT_WIDTH + i₂.val
      set bh₁ := bhw₁ / out_width
      set bh₂ := bhw₂ / out_width
      set b₁ := bh₁ / out_height
      set b₂ := bh₂ / out_height
      set oh₁ := bh₁ % out_height
      set oh₂ := bh₂ % out_height
      set ow₁ := bhw₁ % out_width
      set ow₂ := bhw₂ % out_width
      set of₁ := idx₁.toPids 1 * BLOCK_SIZE_OUT_FEAT + j₁.val
      set of₂ := idx₂.toPids 1 * BLOCK_SIZE_OUT_FEAT + j₂.val
      set ogd := out_feat_dim / groups
      have hw₁_lt : ow₁ * output_width_stride < output_height_stride :=
        by have := linear2_lt how₁ hOws hOhs; nlinarith
      have hw₂_lt : ow₂ * output_width_stride < output_height_stride :=
        by have := linear2_lt how₂ hOws hOhs; nlinarith
      have hh₁_lt : oh₁ * output_height_stride + ow₁ * output_width_stride < output_out_feat_stride :=
        linear2_lt hoh₁ hw₁_lt hOofs
      have hh₂_lt : oh₂ * output_height_stride + ow₂ * output_width_stride < output_out_feat_stride :=
        linear2_lt hoh₂ hw₂_lt hOofs
      have hF₁_lt : idx₁.toPids 2 * ogd + of₁ < groups * ogd := linear2_lt hg₁ hof₁ (Nat.le_refl _)
      have hF₂_lt : idx₂.toPids 2 * ogd + of₂ < groups * ogd := linear2_lt hg₂ hof₂ (Nat.le_refl _)
      have hB₁_lt : (idx₁.toPids 2 * ogd + of₁) * output_out_feat_stride +
          (oh₁ * output_height_stride + ow₁ * output_width_stride) < output_batch_stride :=
        linear2_lt hF₁_lt hh₁_lt hOobs
      have hB₂_lt : (idx₂.toPids 2 * ogd + of₂) * output_out_feat_stride +
          (oh₂ * output_height_stride + ow₂ * output_width_stride) < output_batch_stride :=
        linear2_lt hF₂_lt hh₂_lt hOobs
      have heqB : b₁ * output_batch_stride +
            ((idx₁.toPids 2 * ogd + of₁) * output_out_feat_stride +
              (oh₁ * output_height_stride + ow₁ * output_width_stride)) =
          b₂ * output_batch_stride +
            ((idx₂.toPids 2 * ogd + of₂) * output_out_feat_stride +
              (oh₂ * output_height_stride + ow₂ * output_width_stride)) := by
        have := ho₁.symm.trans ho₂; nlinarith
      have ⟨hbeq, hremF⟩ := stride2_inj hB₁_lt hB₂_lt heqB
      have ⟨hFeq, hremH⟩ := stride2_inj hh₁_lt hh₂_lt hremF
      have ⟨hoheq, hremW⟩ := stride2_inj hw₁_lt hw₂_lt hremH
      have howeq : ow₁ = ow₂ := Nat.eq_of_mul_eq_mul_right hOws hremW
      have ⟨hgeq, hofeq⟩ := stride2_inj hof₁ hof₂ hFeq
      have ⟨hp1eq, _⟩ := stride2_inj j₁.isLt j₂.isLt hofeq
      have hbheq : bh₁ = bh₂ := by
        calc bh₁ = out_height * (bh₁ / out_height) + bh₁ % out_height := (Nat.div_add_mod bh₁ out_height).symm
          _ = out_height * b₂ + oh₂ := by rw [show bh₁ / out_height = b₂ from hbeq, show bh₁ % out_height = oh₂ from hoheq]
          _ = bh₂ := Nat.div_add_mod bh₂ out_height
      have hbhweq : bhw₁ = bhw₂ := by
        calc bhw₁ = out_width * (bhw₁ / out_width) + bhw₁ % out_width := (Nat.div_add_mod bhw₁ out_width).symm
          _ = out_width * bh₂ + ow₂ := by rw [show bhw₁ / out_width = bh₂ from hbheq, show bhw₁ % out_width = ow₂ from howeq]
          _ = bhw₂ := Nat.div_add_mod bhw₂ out_width
      have ⟨hp0eq, _⟩ := stride2_inj i₁.isLt i₂.isLt hbhweq
      exact hne (grid3_ext hp0eq hp1eq hgeq))
    (fun idx a ha => triton_conv2d_fwd_foot_inBounds output_pointer batch_dim out_feat_dim out_height out_width
      output_batch_stride output_out_feat_stride output_height_stride output_width_stride
      groups BLOCK_SIZE_BATCH_HEIGHT_WIDTH BLOCK_SIZE_OUT_FEAT G0 G1 hOws hOhs hOofs hOobs idx a ha)

/-- Corollary for `Conv2d.KernelHalf.source` (FP16 dot specialization). -/
theorem triton_conv2d_fwd_kernelHalf_structural (p : VeriTile.Bench.Repairs.Conv2d.KernelHalf.Parameters)
    (G0 G1 : Nat)
    (hOH : 0 < p.out_height) (hOW : 0 < p.out_width) (hBinf : 0 < p.BLOCK_SIZE_IN_FEAT)
    (hOws : 0 < p.output_width_stride)
    (hOhs : p.out_width * p.output_width_stride ≤ p.output_height_stride)
    (hOofs : p.out_height * p.output_height_stride ≤ p.output_out_feat_stride)
    (hOobs : p.groups * (p.out_feat_dim / p.groups) * p.output_out_feat_stride ≤ p.output_batch_stride)
    (s : BlockState) :
    GridStructural (VeriTile.Bench.Repairs.Conv2d.KernelHalf.source p).toAlgKernel
      ⟨[G0, G1, p.groups]⟩
      (fun idx => conv2dFoot p.Output p.batch_dim p.out_feat_dim p.out_height p.out_width
        p.output_batch_stride p.output_out_feat_stride p.output_height_stride p.output_width_stride
        p.groups p.BLOCK_SIZE_BATCH_HEIGHT_WIDTH p.BLOCK_SIZE_OUT_FEAT
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => conv2dReadDom p.Input p.Weight
        p.batch_dim p.in_feat_dim p.in_height p.in_width p.out_feat_dim p.out_height p.out_width
        p.input_batch_stride p.input_in_feat_stride p.input_height_stride p.input_width_stride
        p.weight_out_feat_stride p.weight_in_feat_stride p.weight_height_stride p.weight_width_stride
        p.kernel_height p.kernel_width p.stride_height p.stride_width p.groups
        (p.padding_height : Int) (p.padding_width : Int)
        p.BLOCK_SIZE_BATCH_HEIGHT_WIDTH p.BLOCK_SIZE_OUT_FEAT
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (conv2dAlloc p.Output p.batch_dim p.output_batch_stride) s :=
  triton_conv2d_fwd_structural .fp32 p.Input p.Weight p.Output
    p.batch_dim p.in_feat_dim p.in_height p.in_width p.out_feat_dim p.out_height p.out_width
    p.input_batch_stride p.input_in_feat_stride p.input_height_stride p.input_width_stride
    p.weight_out_feat_stride p.weight_in_feat_stride p.weight_height_stride p.weight_width_stride
    p.output_batch_stride p.output_out_feat_stride p.output_height_stride p.output_width_stride
    p.kernel_height p.kernel_width p.stride_height p.stride_width p.groups
    (p.padding_height : Int) (p.padding_width : Int)
    p.BLOCK_SIZE_BATCH_HEIGHT_WIDTH p.BLOCK_SIZE_IN_FEAT p.BLOCK_SIZE_OUT_FEAT G0 G1
    Bool.true p.tf32 hOH hOW hBinf hOws hOhs hOofs hOobs s

/-- Corollary for `Conv2d.KernelDefault.source` (FP32 dot specialization). -/
theorem triton_conv2d_fwd_kernelDefault_structural (p : VeriTile.Bench.Repairs.Conv2d.KernelDefault.Parameters)
    (G0 G1 : Nat)
    (hOH : 0 < p.out_height) (hOW : 0 < p.out_width) (hBinf : 0 < p.BLOCK_SIZE_IN_FEAT)
    (hOws : 0 < p.output_width_stride)
    (hOhs : p.out_width * p.output_width_stride ≤ p.output_height_stride)
    (hOofs : p.out_height * p.output_height_stride ≤ p.output_out_feat_stride)
    (hOobs : p.groups * (p.out_feat_dim / p.groups) * p.output_out_feat_stride ≤ p.output_batch_stride)
    (s : BlockState) :
    GridStructural (VeriTile.Bench.Repairs.Conv2d.KernelDefault.source p).toAlgKernel
      ⟨[G0, G1, p.groups]⟩
      (fun idx => conv2dFoot p.Output p.batch_dim p.out_feat_dim p.out_height p.out_width
        p.output_batch_stride p.output_out_feat_stride p.output_height_stride p.output_width_stride
        p.groups p.BLOCK_SIZE_BATCH_HEIGHT_WIDTH p.BLOCK_SIZE_OUT_FEAT
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => conv2dReadDom p.Input p.Weight
        p.batch_dim p.in_feat_dim p.in_height p.in_width p.out_feat_dim p.out_height p.out_width
        p.input_batch_stride p.input_in_feat_stride p.input_height_stride p.input_width_stride
        p.weight_out_feat_stride p.weight_in_feat_stride p.weight_height_stride p.weight_width_stride
        p.kernel_height p.kernel_width p.stride_height p.stride_width p.groups
        (p.padding_height : Int) (p.padding_width : Int)
        p.BLOCK_SIZE_BATCH_HEIGHT_WIDTH p.BLOCK_SIZE_OUT_FEAT
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (conv2dAlloc p.Output p.batch_dim p.output_batch_stride) s :=
  triton_conv2d_fwd_structural .fp32 p.Input p.Weight p.Output
    p.batch_dim p.in_feat_dim p.in_height p.in_width p.out_feat_dim p.out_height p.out_width
    p.input_batch_stride p.input_in_feat_stride p.input_height_stride p.input_width_stride
    p.weight_out_feat_stride p.weight_in_feat_stride p.weight_height_stride p.weight_width_stride
    p.output_batch_stride p.output_out_feat_stride p.output_height_stride p.output_width_stride
    p.kernel_height p.kernel_width p.stride_height p.stride_width p.groups
    (p.padding_height : Int) (p.padding_width : Int)
    p.BLOCK_SIZE_BATCH_HEIGHT_WIDTH p.BLOCK_SIZE_IN_FEAT p.BLOCK_SIZE_OUT_FEAT G0 G1
    Bool.false p.tf32 hOH hOW hBinf hOws hOhs hOofs hOobs s

/-- Corollary for `Conv2d.KernelSource.kernel` (selected FP16/FP32 source). -/
theorem triton_conv2d_fwd_kernelSource_structural (fp16 : Bool)
    (p : VeriTile.Bench.Repairs.Conv2d.KernelSource.Parameters) (G0 G1 : Nat)
    (hOH : 0 < p.out_height) (hOW : 0 < p.out_width) (hBinf : 0 < p.BLOCK_SIZE_IN_FEAT)
    (hOws : 0 < p.output_width_stride)
    (hOhs : p.out_width * p.output_width_stride ≤ p.output_height_stride)
    (hOofs : p.out_height * p.output_height_stride ≤ p.output_out_feat_stride)
    (hOobs : p.groups * (p.out_feat_dim / p.groups) * p.output_out_feat_stride ≤ p.output_batch_stride)
    (s : BlockState) :
    GridStructural (VeriTile.Bench.Repairs.Conv2d.KernelSource.kernel fp16 p).toAlgKernel
      ⟨[G0, G1, p.groups]⟩
      (fun idx => conv2dFoot p.Output p.batch_dim p.out_feat_dim p.out_height p.out_width
        p.output_batch_stride p.output_out_feat_stride p.output_height_stride p.output_width_stride
        p.groups p.BLOCK_SIZE_BATCH_HEIGHT_WIDTH p.BLOCK_SIZE_OUT_FEAT
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => conv2dReadDom p.Input p.Weight
        p.batch_dim p.in_feat_dim p.in_height p.in_width p.out_feat_dim p.out_height p.out_width
        p.input_batch_stride p.input_in_feat_stride p.input_height_stride p.input_width_stride
        p.weight_out_feat_stride p.weight_in_feat_stride p.weight_height_stride p.weight_width_stride
        p.kernel_height p.kernel_width p.stride_height p.stride_width p.groups
        (p.padding_height : Int) (p.padding_width : Int)
        p.BLOCK_SIZE_BATCH_HEIGHT_WIDTH p.BLOCK_SIZE_OUT_FEAT
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (conv2dAlloc p.Output p.batch_dim p.output_batch_stride) s := by
  cases fp16
  · exact triton_conv2d_fwd_kernelDefault_structural p G0 G1 hOH hOW hBinf hOws hOhs hOofs hOobs s
  · exact triton_conv2d_fwd_kernelHalf_structural p G0 G1 hOH hOW hBinf hOws hOhs hOofs hOobs s

end TritonConv2dFwdRow

/-! ### Reusable `FP.Structural` lockstep and pure-block helpers

Used by Row 5 (`isfinite_kernel`), Row 10 (`uniform_sampling`), and Row 6 (`kv_cache_filling`
policies 8 and 4) to prove opaque-FP structural contracts directly on `FP.Structural.OrdinaryRun`
with zero floating-point algebraic laws. -/

section FPStructuralHelpers

private structure FPStateAgreeOn {α : Type} (P : RegionName → Nat → Prop)
    (s₁ s₂ : FP.Structural.State α) : Prop where
  mem : ∀ {r o}, P r o → s₁.mem r o = s₂.mem r o
  regs : s₁.regs = s₂.regs
  pids : s₁.pids = s₂.pids
  numPids : s₁.numPids = s₂.numPids
  undef : s₁.undef = s₂.undef

private theorem FPStateAgreeOn.refl {α : Type} (P : RegionName → Nat → Prop)
    (s : FP.Structural.State α) : FPStateAgreeOn P s s :=
  ⟨fun _ => rfl, rfl, rfl, rfl, rfl⟩

private theorem FPStateAgreeOn.mono {α : Type} {P Q : RegionName → Nat → Prop}
    {s₁ s₂ : FP.Structural.State α} (h : FPStateAgreeOn P s₁ s₂)
    (himp : ∀ r o, Q r o → P r o) : FPStateAgreeOn Q s₁ s₂ :=
  ⟨fun hQ => h.mem (himp _ _ hQ), h.regs, h.pids, h.numPids, h.undef⟩

private theorem FPStateAgreeOn.setReg {α : Type} {P : RegionName → Nat → Prop}
    {s₁ s₂ : FP.Structural.State α} (h : FPStateAgreeOn P s₁ s₂)
    (n : RegName) (d : TileDType) (sh : TileShape) (v : FP.Structural.Values α d sh) :
    FPStateAgreeOn P (s₁.setReg n d sh v) (s₂.setReg n d sh v) :=
  ⟨fun hP => h.mem hP, by simp [FP.Structural.State.setReg, h.regs], h.pids, h.numPids, h.undef⟩

private theorem fp_foldl_write_regs {α ι : Type} (rFn : ι → RegionName) (oFn : ι → Nat)
    (vFn : ι → FP.Structural.Cell α) (act : ι → Bool) :
    ∀ (l : List ι) (s : FP.Structural.State α),
      (l.foldl (fun acc i => if act i then acc.write (rFn i) (oFn i) (vFn i) else acc) s).regs = s.regs
  | [], _ => rfl
  | hd :: tl, s => by
      rw [List.foldl_cons, fp_foldl_write_regs]
      split <;> rfl

private theorem fp_foldl_write_pids {α ι : Type} (rFn : ι → RegionName) (oFn : ι → Nat)
    (vFn : ι → FP.Structural.Cell α) (act : ι → Bool) :
    ∀ (l : List ι) (s : FP.Structural.State α),
      (l.foldl (fun acc i => if act i then acc.write (rFn i) (oFn i) (vFn i) else acc) s).pids = s.pids
  | [], _ => rfl
  | hd :: tl, s => by
      rw [List.foldl_cons, fp_foldl_write_pids]
      split <;> rfl

private theorem fp_foldl_write_numPids {α ι : Type} (rFn : ι → RegionName) (oFn : ι → Nat)
    (vFn : ι → FP.Structural.Cell α) (act : ι → Bool) :
    ∀ (l : List ι) (s : FP.Structural.State α),
      (l.foldl (fun acc i => if act i then acc.write (rFn i) (oFn i) (vFn i) else acc) s).numPids = s.numPids
  | [], _ => rfl
  | hd :: tl, s => by
      rw [List.foldl_cons, fp_foldl_write_numPids]
      split <;> rfl

private theorem fp_foldl_write_undef {α ι : Type} (rFn : ι → RegionName) (oFn : ι → Nat)
    (vFn : ι → FP.Structural.Cell α) (act : ι → Bool) :
    ∀ (l : List ι) (s : FP.Structural.State α),
      (l.foldl (fun acc i => if act i then acc.write (rFn i) (oFn i) (vFn i) else acc) s).undef = s.undef
  | [], _ => rfl
  | hd :: tl, s => by
      rw [List.foldl_cons, fp_foldl_write_undef]
      split <;> rfl

private theorem fp_foldl_write_frame {α ι : Type} (P : WriteFootprint)
    (rFn : ι → RegionName) (oFn : ι → Nat) (vFn : ι → FP.Structural.Cell α) (act : ι → Bool) :
    ∀ (l : List ι) (s : FP.Structural.State α),
      (∀ i ∈ l, act i = Bool.true → P (rFn i, oFn i)) →
      ∀ r o, ¬ P (r, o) →
        (l.foldl (fun acc i => if act i then acc.write (rFn i) (oFn i) (vFn i) else acc) s).mem r o = s.mem r o
  | [], _, _, _, _, _ => rfl
  | hd :: tl, s, hown, r, o, hnot => by
      rw [List.foldl_cons, fp_foldl_write_frame P rFn oFn vFn act tl _
        (fun i hi ha => hown i (List.mem_cons_of_mem _ hi) ha) r o hnot]
      by_cases ha : act hd = Bool.true
      · rw [if_pos ha]
        have hne : (r, o) ≠ (rFn hd, oFn hd) := fun heq => hnot (heq ▸ hown hd List.mem_cons_self ha)
        simp only [FP.Structural.State.write]
        rw [if_neg (fun ⟨h1, h2⟩ => hne (Prod.ext h1 h2))]
      · rw [if_neg ha]

private theorem fp_foldl_write_agree {α ι : Type} (rFn : ι → RegionName) (oFn : ι → Nat)
    (vFn : ι → FP.Structural.Cell α) (act : ι → Bool) (P : RegionName → Nat → Prop) :
    ∀ (l : List ι) (s₁ s₂ : FP.Structural.State α),
      (∀ r o, P r o → s₁.mem r o = s₂.mem r o) →
      ∀ r o, (P r o ∨ ∃ i ∈ l, act i = Bool.true ∧ rFn i = r ∧ oFn i = o) →
        (l.foldl (fun acc i => if act i then acc.write (rFn i) (oFn i) (vFn i) else acc) s₁).mem r o =
        (l.foldl (fun acc i => if act i then acc.write (rFn i) (oFn i) (vFn i) else acc) s₂).mem r o
  | [], s₁, s₂, hmem, r, o, h => by
      rcases h with hP | ⟨_, hm, _⟩
      · exact hmem r o hP
      · cases hm
  | hd :: tl, s₁, s₂, hmem, r, o, h => by
      rw [List.foldl_cons, List.foldl_cons]
      have hStep : ∀ r' o', (P r' o' ∨ (act hd = Bool.true ∧ rFn hd = r' ∧ oFn hd = o')) →
          (if act hd then s₁.write (rFn hd) (oFn hd) (vFn hd) else s₁).mem r' o' =
          (if act hd then s₂.write (rFn hd) (oFn hd) (vFn hd) else s₂).mem r' o' := by
        intro r' o' h'
        by_cases ha : act hd = Bool.true
        · simp only [ha, ↓reduceIte, FP.Structural.State.write]
          split
          · rfl
          · next hne =>
            rcases h' with hP | ⟨_, hr, ho⟩
            · exact hmem r' o' hP
            · exact absurd ⟨hr.symm, ho.symm⟩ hne
        · simp only [ha, Bool.false_eq_true, ↓reduceIte]
          rcases h' with hP | ⟨hact, _⟩
          · exact hmem r' o' hP
          · exact absurd hact ha
      refine fp_foldl_write_agree rFn oFn vFn act
        (fun r' o' => P r' o' ∨ (act hd = Bool.true ∧ rFn hd = r' ∧ oFn hd = o')) tl _ _ hStep r o ?_
      rcases h with hP | ⟨i, hi, ha, hr, ho⟩
      · exact Or.inl (Or.inl hP)
      · rcases List.mem_cons.mp hi with rfl | htl
        · exact Or.inl (Or.inr ⟨ha, hr, ho⟩)
        · exact Or.inr ⟨i, htl, ha, hr, ho⟩

private theorem fp_run_cons_some {α : Type} [Inhabited α] {M : FP.Structural.Algebra α}
    {st : ComputeStmt} {rest : List ComputeStmt} {s t : FP.Structural.State α}
    (h : FP.Structural.step M st s = some t) :
    FP.Structural.run M (st :: rest) s = FP.Structural.run M rest t := by
  simp [FP.Structural.run, h]

private theorem fp_run_cons_of {α : Type} [Inhabited α] {M : FP.Structural.Algebra α}
    {st : ComputeStmt} {rest : List ComputeStmt} {s t f : FP.Structural.State α}
    (h1 : FP.Structural.step M st s = some t) (h2 : FP.Structural.run M rest t = some f) :
    FP.Structural.run M (st :: rest) s = some f := by
  rw [fp_run_cons_some h1]; exact h2

private theorem fp_run_nil_some {α : Type} [Inhabited α] {M : FP.Structural.Algebra α}
    (s : FP.Structural.State α) : FP.Structural.run M [] s = some s := by
  simp [FP.Structural.run]

private theorem fp_run_append_some {α : Type} [Inhabited α] {M : FP.Structural.Algebra α}
    {l₁ l₂ : List ComputeStmt} {s m f : FP.Structural.State α}
    (h1 : FP.Structural.run M l₁ s = some m) (h2 : FP.Structural.run M l₂ m = some f) :
    FP.Structural.run M (l₁ ++ l₂) s = some f := by
  rw [FP.Structural.run_append, h1]; exact h2

private theorem fp_step_assign_some {α : Type} [Inhabited α] {M : FP.Structural.Algebra α}
    {d : TileDType} {sh : TileShape} {n : RegName} {e : ComputeExpr d sh}
    {s : FP.Structural.State α} {v : FP.Structural.Values α d sh}
    (h : FP.Structural.evalExpr M e s = some v) :
    FP.Structural.step M (.assign d sh n e) s = some (s.setReg n d sh v) := by
  simp [FP.Structural.step, h]

private theorem fp_store_region_mask_agree {α : Type} [Inhabited α] {M : FP.Structural.Algebra α}
    {dt : TileDType} {sh : TileShape} {reg : Region dt}
    {off : Op .nat sh} {val : ComputeExpr dt sh} {m : Op .bool sh}
    {P : RegionName → Nat → Prop} {own : WriteFootprint}
    {s₁ s₂ : FP.Structural.State α}
    {ov : FP.Structural.Values α .nat sh} {vv : FP.Structural.Values α dt sh}
    {mv : FP.Structural.Values α .bool sh}
    (hAg : FPStateAgreeOn P s₁ s₂)
    (hv1 : FP.Structural.evalExpr M val s₁ = some vv)
    (hv2 : FP.Structural.evalExpr M val s₂ = some vv)
    (ho1 : FP.Structural.evalOp M none off s₁ = some ov)
    (ho2 : FP.Structural.evalOp M none off s₂ = some ov)
    (hm1 : FP.Structural.evalOp M none m s₁ = some mv)
    (hm2 : FP.Structural.evalOp M none m s₂ = some mv)
    (hOwn : ∀ i, mv i = Bool.true → own (Region.cast reg, ov i)) :
    ∃ s₁' s₂',
      FP.Structural.step M (.store dt sh (.region reg off) val (.mask m)) s₁ = some s₁' ∧
      FP.Structural.step M (.store dt sh (.region reg off) val (.mask m)) s₂ = some s₂' ∧
      (∀ r o, ¬ own (r, o) → s₁'.mem r o = s₁.mem r o) ∧
      (∀ r o, ¬ own (r, o) → s₂'.mem r o = s₂.mem r o) ∧
      s₁'.regs = s₁.regs ∧
      FPStateAgreeOn (fun r o => P r o ∨ ∃ i : TileIndex sh, mv i = Bool.true ∧ Region.cast reg = r ∧ ov i = o) s₁' s₂' := by
  let f := fun (s : FP.Structural.State α) =>
    (TileShape.allIndices sh).foldl
      (fun t i => if mv i then t.write (Region.cast reg) (ov i) (.mk dt (vv i)) else t) s
  have h1 : FP.Structural.step M (.store dt sh (.region reg off) val (.mask m)) s₁ = some (f s₁) := by
    simp only [FP.Structural.step, FP.Structural.store, hv1, ho1, hm1, Option.map, bind, pure,
      Option.bind_some]; rfl
  have h2 : FP.Structural.step M (.store dt sh (.region reg off) val (.mask m)) s₂ = some (f s₂) := by
    simp only [FP.Structural.step, FP.Structural.store, hv2, ho2, hm2, Option.map, bind, pure,
      Option.bind_some]; rfl
  refine ⟨f s₁, f s₂, h1, h2,
    fp_foldl_write_frame own (fun _ => Region.cast reg) ov (fun i => .mk dt (vv i)) mv _ s₁ (fun i _ ha => hOwn i ha),
    fp_foldl_write_frame own (fun _ => Region.cast reg) ov (fun i => .mk dt (vv i)) mv _ s₂ (fun i _ ha => hOwn i ha),
    fp_foldl_write_regs (fun _ => Region.cast reg) ov (fun i => .mk dt (vv i)) mv _ s₁,
    ⟨fun {r o} hP => fp_foldl_write_agree (fun _ => Region.cast reg) ov (fun i => .mk dt (vv i)) mv P _ s₁ s₂
        (fun r' o' hr => hAg.mem hr) r o (by
          rcases hP with h | ⟨i, ha, hr, ho⟩
          · exact Or.inl h
          · exact Or.inr ⟨i, TileShape.mem_allIndices sh i, ha, hr, ho⟩),
     by rw [fp_foldl_write_regs, fp_foldl_write_regs]; exact hAg.regs,
     by rw [fp_foldl_write_pids, fp_foldl_write_pids]; exact hAg.pids,
     by rw [fp_foldl_write_numPids, fp_foldl_write_numPids]; exact hAg.numPids,
     by rw [fp_foldl_write_undef, fp_foldl_write_undef]; exact hAg.undef⟩⟩

private theorem fp_store_region_none_agree {α : Type} [Inhabited α] {M : FP.Structural.Algebra α}
    {dt : TileDType} {reg : Region dt}
    {off : Op .nat []} {val : ComputeExpr dt []}
    {P : RegionName → Nat → Prop} {own : WriteFootprint}
    {s₁ s₂ : FP.Structural.State α}
    {ov : FP.Structural.Values α .nat []} {vv : FP.Structural.Values α dt []}
    (hAg : FPStateAgreeOn P s₁ s₂)
    (hv1 : FP.Structural.evalExpr M val s₁ = some vv)
    (hv2 : FP.Structural.evalExpr M val s₂ = some vv)
    (ho1 : FP.Structural.evalOp M none off s₁ = some ov)
    (ho2 : FP.Structural.evalOp M none off s₂ = some ov)
    (hOwn : own (Region.cast reg, ov PUnit.unit)) :
    ∃ s₁' s₂',
      FP.Structural.step M (.store dt [] (.region reg off) val .none) s₁ = some s₁' ∧
      FP.Structural.step M (.store dt [] (.region reg off) val .none) s₂ = some s₂' ∧
      (∀ r o, ¬ own (r, o) → s₁'.mem r o = s₁.mem r o) ∧
      (∀ r o, ¬ own (r, o) → s₂'.mem r o = s₂.mem r o) ∧
      s₁'.regs = s₁.regs ∧
      FPStateAgreeOn (fun r o => P r o ∨ (Region.cast reg = r ∧ ov PUnit.unit = o)) s₁' s₂' := by
  let f := fun (s : FP.Structural.State α) => s.write (Region.cast reg) (ov PUnit.unit) (.mk dt (vv PUnit.unit))
  have h1 : FP.Structural.step M (.store dt [] (.region reg off) val .none) s₁ = some (f s₁) := by
    simp only [FP.Structural.step, FP.Structural.store, hv1, ho1, Option.map, bind, pure,
      Option.bind_some, TileShape.allIndices, List.foldl_cons, List.foldl_nil, ↓reduceIte]; rfl
  have h2 : FP.Structural.step M (.store dt [] (.region reg off) val .none) s₂ = some (f s₂) := by
    simp only [FP.Structural.step, FP.Structural.store, hv2, ho2, Option.map, bind, pure,
      Option.bind_some, TileShape.allIndices, List.foldl_cons, List.foldl_nil, ↓reduceIte]; rfl
  refine ⟨f s₁, f s₂, h1, h2,
    fun r o hnot => by
      dsimp only [f, FP.Structural.State.write]
      rw [if_neg (fun ⟨hr, ho⟩ => hnot (hr ▸ ho ▸ hOwn))],
    fun r o hnot => by
      dsimp only [f, FP.Structural.State.write]
      rw [if_neg (fun ⟨hr, ho⟩ => hnot (hr ▸ ho ▸ hOwn))],
    rfl,
    ⟨fun {r o} hP => by
      dsimp only [f, FP.Structural.State.write]
      split
      · rfl
      · next hne =>
        rcases hP with h | ⟨hr, ho⟩
        · exact hAg.mem h
        · exact absurd ⟨hr.symm, ho.symm⟩ hne,
     hAg.regs, hAg.pids, hAg.numPids, hAg.undef⟩⟩

private theorem fp_evalOp_load_region_none_agree {α : Type} [Inhabited α]
    {M : FP.Structural.Algebra α} {p : Option ComputeDType} {dt : TileDType} {sh : TileShape}
    {reg : Region dt} {off : Op .nat sh} {pad : PaddingOption}
    {s₁ s₂ : FP.Structural.State α} {ov : FP.Structural.Values α .nat sh}
    (ho1 : FP.Structural.evalOp M p off s₁ = some ov)
    (ho2 : FP.Structural.evalOp M p off s₂ = some ov)
    (hmem : ∀ i, s₁.mem (Region.cast reg) (ov i) = s₂.mem (Region.cast reg) (ov i)) :
    ∃ v, FP.Structural.evalOp M p (.load dt (.region reg off) .none pad) s₁ = some v ∧
         FP.Structural.evalOp M p (.load dt (.region reg off) .none pad) s₂ = some v := by
  let v : FP.Structural.Values α dt sh := fun i => (s₁.mem (Region.cast reg) (ov i)).read dt
  refine ⟨v, ?_, ?_⟩
  · simp [FP.Structural.evalOp, ho1, v]
  · simp only [FP.Structural.evalOp, ho2, Option.map, bind, pure, Option.bind_some, ↓reduceIte, Option.some.injEq]
    funext i; simp only [v, hmem i]

private theorem fp_evalOp_load_region_mask_agree {α : Type} [Inhabited α]
    {M : FP.Structural.Algebra α} {p : Option ComputeDType} {dt : TileDType} {sh : TileShape}
    {reg : Region dt} {off : Op .nat sh} {m : Op .bool sh} {pad : PaddingOption}
    {s₁ s₂ : FP.Structural.State α} {ov : FP.Structural.Values α .nat sh}
    {mv : FP.Structural.Values α .bool sh}
    (ho1 : FP.Structural.evalOp M p off s₁ = some ov)
    (ho2 : FP.Structural.evalOp M p off s₂ = some ov)
    (hm1 : FP.Structural.evalOp M p m s₁ = some mv)
    (hm2 : FP.Structural.evalOp M p m s₂ = some mv)
    (hundef : s₁.undef = s₂.undef)
    (hmem : ∀ i, mv i = Bool.true → s₁.mem (Region.cast reg) (ov i) = s₂.mem (Region.cast reg) (ov i)) :
    ∃ v, FP.Structural.evalOp M p (.load dt (.region reg off) (.mask m) pad) s₁ = some v ∧
         FP.Structural.evalOp M p (.load dt (.region reg off) (.mask m) pad) s₂ = some v := by
  let v : FP.Structural.Values α dt sh := fun i =>
    if mv i then (s₁.mem (Region.cast reg) (ov i)).read dt else s₁.undef dt (Region.cast reg) (ov i)
  refine ⟨v, ?_, ?_⟩
  · simp [FP.Structural.evalOp, ho1, hm1, v]
  · simp only [FP.Structural.evalOp, ho2, hm2, Option.map, bind, pure, Option.bind_some, Option.some.injEq]
    funext i; dsimp only [v]
    by_cases ha : mv i = Bool.true
    · simp only [ha, ↓reduceIte, hmem i ha]
    · simp only [ha, Bool.false_eq_true, ↓reduceIte, hundef]

private theorem fp_evalOp_load_region_maskOther_agree {α : Type} [Inhabited α]
    {M : FP.Structural.Algebra α} {p : Option ComputeDType} {dt : TileDType} {sh : TileShape}
    {reg : Region dt} {off : Op .nat sh} {m : Op .bool sh} {oth : Op dt sh} {pad : PaddingOption}
    {s₁ s₂ : FP.Structural.State α} {ov : FP.Structural.Values α .nat sh}
    {mv : FP.Structural.Values α .bool sh} {othv : FP.Structural.Values α dt sh}
    (ho1 : FP.Structural.evalOp M p off s₁ = some ov)
    (ho2 : FP.Structural.evalOp M p off s₂ = some ov)
    (hm1 : FP.Structural.evalOp M p m s₁ = some mv)
    (hm2 : FP.Structural.evalOp M p m s₂ = some mv)
    (hoth1 : FP.Structural.evalOp M p oth s₁ = some othv)
    (hoth2 : FP.Structural.evalOp M p oth s₂ = some othv)
    (hmem : ∀ i, mv i = Bool.true → s₁.mem (Region.cast reg) (ov i) = s₂.mem (Region.cast reg) (ov i)) :
    ∃ v, FP.Structural.evalOp M p (.load dt (.region reg off) (.maskOther m oth) pad) s₁ = some v ∧
         FP.Structural.evalOp M p (.load dt (.region reg off) (.maskOther m oth) pad) s₂ = some v := by
  let v : FP.Structural.Values α dt sh := fun i =>
    if mv i then (s₁.mem (Region.cast reg) (ov i)).read dt else othv i
  refine ⟨v, ?_, ?_⟩
  · simp [FP.Structural.evalOp, ho1, hm1, hoth1, v]
  · simp only [FP.Structural.evalOp, ho2, hm2, hoth2, Option.map, bind, pure, Option.bind_some, Option.some.injEq]
    funext i; dsimp only [v]
    by_cases ha : mv i = Bool.true
    · simp only [ha, ↓reduceIte, hmem i ha]
    · simp only [ha, Bool.false_eq_true, ↓reduceIte]

private theorem fp_grid1D_ofLockstep {α : Type} [Inhabited α] {M : FP.Structural.Algebra α}
    {ck : ComputeKernel} {G : Nat} {own readDom : Fin G → WriteFootprint}
    {s : FP.Structural.State α}
    (hLock : ∀ (p : Fin G) (s₁ s₂ : FP.Structural.State α),
      FPStateAgreeOn (fun r o => readDom p (r, o)) s₁ s₂ →
      s₁.pids 0 = p.val →
      s₁.mem = s.mem →
      ∃ F₁ F₂, FP.Structural.exec M ck s₁ = some F₁ ∧
        FP.Structural.exec M ck s₂ = some F₂ ∧
        (∀ r o, ¬ own p (r, o) → F₁.mem r o = s₁.mem r o) ∧
        (∀ r o, ¬ own p (r, o) → F₂.mem r o = s₂.mem r o) ∧
        ∀ r o, own p (r, o) → F₁.mem r o = F₂.mem r o) :
    ∀ p : Fin G, ∃ F,
      ((grid1DInvocations M ck G)[p.val]'(by rw [grid1DInvocations_length]; exact p.isLt)).run s = some F ∧
      (∀ r o, ¬ own p (r, o) → F.mem r o = s.mem r o) ∧
      (∀ m, (∀ r o, readDom p (r, o) → m r o = s.mem r o) →
        ∃ F', ((grid1DInvocations M ck G)[p.val]'(by rw [grid1DInvocations_length]; exact p.isLt)).run { s with mem := m } = some F' ∧
          ∀ r o, own p (r, o) → F'.mem r o = F.mem r o) := by
  intro p
  let inv := (grid1DInvocations M ck G)[p.val]'(by rw [grid1DInvocations_length]; exact p.isLt)
  have hInvEq : inv =
      { kernel := ck
        backend := M
        pids := fun ax => if ax = 0 then p.val else 0
        numPids := some (fun ax => if ax = 0 then G else 1) } := by
    simp [inv, grid1DInvocations]
  have hPid : (inv.initial s).pids 0 = p.val := by
    simp [hInvEq, FP.Structural.Invocation.initial, FP.Structural.bindRegisters]
  have hMem : (inv.initial s).mem = s.mem := FP.Structural.Invocation.initial_mem inv s
  obtain ⟨F, _, hE, _, hW, _, _⟩ := hLock p (inv.initial s) (inv.initial s) (FPStateAgreeOn.refl _ _) hPid hMem
  refine ⟨F, by change inv.run s = some F; simpa [FP.Structural.Invocation.run, hInvEq] using hE,
    fun r o hnot => by rw [← hMem]; exact hW r o hnot,
    fun m hAg => ?_⟩
  have hInitAg : FPStateAgreeOn (fun r o => readDom p (r, o)) (inv.initial s) (inv.initial { s with mem := m }) := by
    refine ⟨fun {r o} hr => ?_, ?_, ?_, ?_, ?_⟩
    · rw [FP.Structural.Invocation.initial_mem, FP.Structural.Invocation.initial_mem]
      exact (hAg r o hr).symm
    all_goals simp [hInvEq, FP.Structural.Invocation.initial, FP.Structural.bindRegisters]
  obtain ⟨F₁, F₂, hE₁, hE₂, _, _, hEq⟩ := hLock p (inv.initial s) (inv.initial { s with mem := m }) hInitAg hPid hMem
  have hF : F₁ = F := Option.some.inj (hE₁.symm.trans hE)
  subst hF
  exact ⟨F₂, by change inv.run { s with mem := m } = some F₂; simpa [FP.Structural.Invocation.run, hInvEq] using hE₂, fun r o ho => (hEq r o ho).symm⟩

/-- Opaque floating-point backend obligations for `kv_cache_filling` quantization policies 8 and 4
(zero floating-point algebraic laws; records only that the invoked opaque primitives are defined). -/
structure KvQuantBackend {α : Type} (M : FP.Structural.Algebra α) (BK BV : Nat) : Prop where
  hBK : 0 < BK
  hBV : 0 < BV
  hEq : (M.compareEq (some .fp32) .real).isSome = Bool.true
  hMin : (M.minimum (some .fp32) .real).isSome = Bool.true
  hRedMin : ∀ {sh : TileShape} (ax : Fin sh.length) (kd : Bool) (v : FP.Structural.Values α .real sh),
    0 < TileShape.axisDim sh ax → (M.reduceMin (some .fp32) ax kd v).isSome = Bool.true
  hF2N : ∃ conv, M.floatToNat (some .fp32) .real 8 = some conv ∧ ∀ x, (conv x).isSome = Bool.true

/-- Pure-expression checker for `FP.Structural.evalOp` under `KvQuantBackend` (computational
fragment used by `kv_cache_filling` policies 8 and 4; zero FP laws). `isFP32` records whether
the enclosing compute precision context is `some .fp32`. -/
private def fpOpPureSafe (posDims : List Nat) (isFP32 : Bool)
    (env : List (TileDType × TileShape × RegName)) :
    {d : TileDType} → {sh : TileShape} → Op d sh → Bool
  | _, _, .const _ => Bool.true
  | _, _, .constNat _ => Bool.true
  | _, _, .constInt _ => Bool.true
  | _, _, .constBool _ => Bool.true
  | d, sh, .ref _ _ n => envLookup d sh n env
  | _, _, .broadcast a _ => fpOpPureSafe posDims isFP32 env a
  | _, _, .withPrecision _ p a =>
      match p with | .fp32 => fpOpPureSafe posDims Bool.true env a | _ => Bool.false
  | _, _, .castFloat _ _ a => fpOpPureSafe posDims isFP32 env a
  | _, _, .negFloat _ a => fpOpPureSafe posDims isFP32 env a
  | _, _, .castNatToInt a => fpOpPureSafe posDims isFP32 env a
  | _, _, .add nd _ a b =>
      match nd with
      | .real | .nat => fpOpPureSafe posDims isFP32 env a && fpOpPureSafe posDims isFP32 env b
      | _ => Bool.false
  | _, _, .sub nd _ a b =>
      match nd with
      | .real => fpOpPureSafe posDims isFP32 env a && fpOpPureSafe posDims isFP32 env b
      | _ => Bool.false
  | _, _, .mul nd _ a b =>
      match nd with
      | .real | .nat => fpOpPureSafe posDims isFP32 env a && fpOpPureSafe posDims isFP32 env b
      | _ => Bool.false
  | _, _, .div nd _ a b =>
      match nd with
      | .real => fpOpPureSafe posDims isFP32 env a && fpOpPureSafe posDims isFP32 env b
      | _ => Bool.false
  | _, _, .mod idt _ a b =>
      match idt with
      | .nat => fpOpPureSafe posDims isFP32 env a && fpOpPureSafe posDims isFP32 env b
      | _ => Bool.false
  | _, _, .lt cd _ a b =>
      match cd with
      | .int => fpOpPureSafe posDims isFP32 env a && fpOpPureSafe posDims isFP32 env b
      | _ => Bool.false
  | _, _, .eq cd _ a b =>
      match cd with
      | .real => isFP32 && fpOpPureSafe posDims isFP32 env a && fpOpPureSafe posDims isFP32 env b
      | _ => Bool.false
  | _, _, .where c a b => fpOpPureSafe posDims isFP32 env c && fpOpPureSafe posDims isFP32 env a && fpOpPureSafe posDims isFP32 env b
  | _, _, .maximumFloat dt _ a b =>
      match dt with
      | .real => fpOpPureSafe posDims isFP32 env a && fpOpPureSafe posDims isFP32 env b
      | _ => Bool.false
  | _, _, .minimumFloat dt _ a b =>
      match dt with
      | .real => isFP32 && fpOpPureSafe posDims isFP32 env a && fpOpPureSafe posDims isFP32 env b
      | _ => Bool.false
  | _, _, .reduceMin (shape := inSh) ax _ a => isFP32 && posDims.any (fun x => x == TileShape.axisDim inSh ax) && fpOpPureSafe posDims isFP32 env a
  | _, _, .reduceMax (shape := inSh) ax _ a => posDims.any (fun x => x == TileShape.axisDim inSh ax) && fpOpPureSafe posDims isFP32 env a
  | _, _, .floatToNat prec src w a =>
      match prec, src, w with
      | some .fp32, .real, 8 => fpOpPureSafe posDims Bool.true env a
      | _, _, _ => Bool.false
  | _, _, _ => Bool.false

private def fpComputeOpPureSafe (posDims : List Nat) (env : List (TileDType × TileShape × RegName)) :
    {cd : ComputeDType} → {sh : TileShape} → ComputeOp cd sh → Bool
  | _, _, .alg cd e =>
      match cd with
      | .fp32 => fpOpPureSafe posDims Bool.true env e
      | _ => Bool.false
  | _, _, _ => Bool.false

private def fpExprPureSafe (posDims : List Nat) (env : List (TileDType × TileShape × RegName)) :
    {d : TileDType} → {sh : TileShape} → ComputeExpr d sh → Bool
  | _, _, .alg e => fpOpPureSafe posDims Bool.false env e
  | _, _, .compute c => fpComputeOpPureSafe posDims env c
  | _, _, .«opaque» _ => Bool.false
  | _, _, .llrint _ => Bool.false
  | _, _, .isFinite _ _ => Bool.false
  | _, _, .fma _ _ _ _ _ _ => Bool.false
  | _, _, .fmaTyped _ _ _ _ _ _ => Bool.false

private def FPRegsPresent {α : Type} (env : List (TileDType × TileShape × RegName))
    (s : FP.Structural.State α) : Prop :=
  ∀ d sh n, envLookup d sh n env = Bool.true → (s.regs d sh n).isSome = Bool.true

private theorem fpRegsPresent_cons {α : Type} {d : TileDType} {sh : TileShape} {n : RegName}
    {env : List (TileDType × TileShape × RegName)} {s : FP.Structural.State α}
    (h1 : (s.regs d sh n).isSome = Bool.true) (h2 : FPRegsPresent env s) :
    FPRegsPresent ((d, sh, n) :: env) s := by
  intro d' sh' n' hlk
  simp only [envLookup] at hlk
  by_cases hne : n = n'
  · subst hne
    simp only [beq_self_eq_true, ↓reduceIte, Bool.and_eq_true, beq_iff_eq] at hlk
    obtain ⟨rfl, rfl⟩ := hlk; exact h1
  · have hbeq : (n == n') = Bool.false := beq_false_of_ne hne
    simp only [hbeq, Bool.false_eq_true, ↓reduceIte] at hlk
    exact h2 d' sh' n' hlk

private theorem fpRegsPresent_nil {α : Type} (s : FP.Structural.State α) : FPRegsPresent [] s := by
  intro _ _ _ h; cases h

private theorem fp_evalOp_pureSafe_aux {α : Type} [Inhabited α] {M : FP.Structural.Algebra α}
    {BK BV : Nat} (hB : KvQuantBackend M BK BV) {posDims : List Nat} (hPos : ∀ d ∈ posDims, 0 < d)
    {env : List (TileDType × TileShape × RegName)} {s₁ s₂ : FP.Structural.State α}
    (hpres : FPRegsPresent env s₁) (hregs : s₁.regs = s₂.regs) :
    ∀ {d : TileDType} {sh : TileShape} (e : Op d sh) (isFP32 : Bool),
      fpOpPureSafe posDims isFP32 env e = Bool.true →
      (FP.Structural.evalOp M (cond isFP32 (some .fp32) none) e s₁).isSome = Bool.true ∧
      FP.Structural.evalOp M (cond isFP32 (some .fp32) none) e s₁ =
        FP.Structural.evalOp M (cond isFP32 (some .fp32) none) e s₂
  | _, _, .const _, _, _ => ⟨by simp [FP.Structural.evalOp], by simp [FP.Structural.evalOp]⟩
  | _, _, .constNat _, _, _ => ⟨by simp [FP.Structural.evalOp], by simp [FP.Structural.evalOp]⟩
  | _, _, .constInt _, _, _ => ⟨by simp [FP.Structural.evalOp], by simp [FP.Structural.evalOp]⟩
  | _, _, .constBool _, _, _ => ⟨by simp [FP.Structural.evalOp], by simp [FP.Structural.evalOp]⟩
  | _, _, .ref _ _ n, _, hs =>
      ⟨by simpa [FP.Structural.evalOp] using hpres _ _ n hs, by simp [FP.Structural.evalOp, hregs]⟩
  | _, _, .broadcast a _, isF, hs => by
      have ⟨h1, h2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a isF hs
      cases hv : FP.Structural.evalOp M (cond isF (some .fp32) none) a s₁ with
      | none => simp [hv] at h1
      | some va => simp [FP.Structural.evalOp, ← h2, hv]
  | _, _, .withPrecision _ p a, _, hs => by
      cases p with
      | fp64 => simp [fpOpPureSafe] at hs
      | fp32 =>
        have ⟨h1, h2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a Bool.true hs
        simpa [FP.Structural.evalOp] using And.intro h1 h2
  | _, _, .castFloat _ _ a, isF, hs => by
      have ⟨h1, h2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a isF hs
      cases hv : FP.Structural.evalOp M (cond isF (some .fp32) none) a s₁ with
      | none => simp [hv] at h1
      | some va => simp [FP.Structural.evalOp, ← h2, hv]
  | _, _, .negFloat _ a, isF, hs => by
      have ⟨h1, h2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a isF hs
      cases hv : FP.Structural.evalOp M (cond isF (some .fp32) none) a s₁ with
      | none => simp [hv] at h1
      | some va => simp [FP.Structural.evalOp, ← h2, hv]
  | _, _, .castNatToInt a, isF, hs => by
      have ⟨h1, h2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a isF hs
      cases hv : FP.Structural.evalOp M (cond isF (some .fp32) none) a s₁ with
      | none => simp [hv] at h1
      | some va => simp [FP.Structural.evalOp, ← h2, hv]
  | _, _, .add nd _ a b, isF, hs => by
      have hAB : fpOpPureSafe posDims isF env a = Bool.true ∧ fpOpPureSafe posDims isF env b = Bool.true := by
        cases nd <;> (try simp [fpOpPureSafe] at hs) <;> exact hs
      have ⟨ha1, ha2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a isF hAB.1
      have ⟨hb1, hb2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs b isF hAB.2
      cases hva : FP.Structural.evalOp M (cond isF (some .fp32) none) a s₁ with
      | none => simp [hva] at ha1
      | some va =>
        cases hvb : FP.Structural.evalOp M (cond isF (some .fp32) none) b s₁ with
        | none => simp [hvb] at hb1
        | some vb =>
          have ha2' := ha2.symm.trans hva; have hb2' := hb2.symm.trans hvb
          simp [FP.Structural.evalOp, hva, hvb, ha2', hb2']
  | _, _, .sub nd _ a b, isF, hs => by
      have hAB : fpOpPureSafe posDims isF env a = Bool.true ∧ fpOpPureSafe posDims isF env b = Bool.true := by
        cases nd <;> (try simp [fpOpPureSafe] at hs); exact hs
      have ⟨ha1, ha2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a isF hAB.1
      have ⟨hb1, hb2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs b isF hAB.2
      cases hva : FP.Structural.evalOp M (cond isF (some .fp32) none) a s₁ with
      | none => simp [hva] at ha1
      | some va =>
        cases hvb : FP.Structural.evalOp M (cond isF (some .fp32) none) b s₁ with
        | none => simp [hvb] at hb1
        | some vb =>
          have ha2' := ha2.symm.trans hva; have hb2' := hb2.symm.trans hvb
          simp [FP.Structural.evalOp, hva, hvb, ha2', hb2']
  | _, _, .mul nd _ a b, isF, hs => by
      have hAB : fpOpPureSafe posDims isF env a = Bool.true ∧ fpOpPureSafe posDims isF env b = Bool.true := by
        cases nd <;> (try simp [fpOpPureSafe] at hs) <;> exact hs
      have ⟨ha1, ha2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a isF hAB.1
      have ⟨hb1, hb2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs b isF hAB.2
      cases hva : FP.Structural.evalOp M (cond isF (some .fp32) none) a s₁ with
      | none => simp [hva] at ha1
      | some va =>
        cases hvb : FP.Structural.evalOp M (cond isF (some .fp32) none) b s₁ with
        | none => simp [hvb] at hb1
        | some vb =>
          have ha2' := ha2.symm.trans hva; have hb2' := hb2.symm.trans hvb
          simp [FP.Structural.evalOp, hva, hvb, ha2', hb2']
  | _, _, .div nd _ a b, isF, hs => by
      have hAB : fpOpPureSafe posDims isF env a = Bool.true ∧ fpOpPureSafe posDims isF env b = Bool.true := by
        cases nd <;> (try simp [fpOpPureSafe] at hs); exact hs
      have ⟨ha1, ha2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a isF hAB.1
      have ⟨hb1, hb2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs b isF hAB.2
      cases hva : FP.Structural.evalOp M (cond isF (some .fp32) none) a s₁ with
      | none => simp [hva] at ha1
      | some va =>
        cases hvb : FP.Structural.evalOp M (cond isF (some .fp32) none) b s₁ with
        | none => simp [hvb] at hb1
        | some vb =>
          have ha2' := ha2.symm.trans hva; have hb2' := hb2.symm.trans hvb
          simp [FP.Structural.evalOp, hva, hvb, ha2', hb2']
  | _, _, .mod idt _ a b, isF, hs => by
      have hAB : fpOpPureSafe posDims isF env a = Bool.true ∧ fpOpPureSafe posDims isF env b = Bool.true := by
        cases idt <;> (try simp [fpOpPureSafe] at hs); exact hs
      have ⟨ha1, ha2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a isF hAB.1
      have ⟨hb1, hb2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs b isF hAB.2
      cases idt with
      | int => simp [fpOpPureSafe] at hs
      | nat =>
        cases hva : FP.Structural.evalOp M (cond isF (some .fp32) none) a s₁ with
        | none => simp [hva] at ha1
        | some va =>
          cases hvb : FP.Structural.evalOp M (cond isF (some .fp32) none) b s₁ with
          | none => simp [hvb] at hb1
          | some vb =>
            have ha2' := ha2.symm.trans hva; have hb2' := hb2.symm.trans hvb
            simp [FP.Structural.evalOp, hva, hvb, ha2', hb2']
  | _, _, .lt cd _ a b, isF, hs => by
      have hAB : fpOpPureSafe posDims isF env a = Bool.true ∧ fpOpPureSafe posDims isF env b = Bool.true := by
        cases cd <;> (try simp [fpOpPureSafe] at hs); exact hs
      have ⟨ha1, ha2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a isF hAB.1
      have ⟨hb1, hb2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs b isF hAB.2
      cases cd with
      | int =>
        cases hva : FP.Structural.evalOp M (cond isF (some .fp32) none) a s₁ with
        | none => simp [hva] at ha1
        | some va =>
          cases hvb : FP.Structural.evalOp M (cond isF (some .fp32) none) b s₁ with
          | none => simp [hvb] at hb1
          | some vb =>
            have ha2' := ha2.symm.trans hva; have hb2' := hb2.symm.trans hvb
            simp [FP.Structural.evalOp, FP.Structural.numericLt, hva, hvb, ha2', hb2']
      | _ => simp [fpOpPureSafe] at hs
  | _, _, .eq cd _ a b, isF, hs => by
      have hAB : fpOpPureSafe posDims isF env a = Bool.true ∧ fpOpPureSafe posDims isF env b = Bool.true := by
        cases cd <;> cases isF <;> (try simp [fpOpPureSafe] at hs); exact hs
      have ⟨ha1, ha2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a isF hAB.1
      have ⟨hb1, hb2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs b isF hAB.2
      cases cd with
      | real =>
        cases isF
        · simp [fpOpPureSafe] at hs
        · obtain ⟨feq, hfeq⟩ := Option.isSome_iff_exists.mp hB.hEq
          dsimp only [cond] at ha1 ha2 hb1 hb2
          cases hva : FP.Structural.evalOp M (some .fp32) a s₁ with
          | none => simp [hva] at ha1
          | some va =>
            cases hvb : FP.Structural.evalOp M (some .fp32) b s₁ with
            | none => simp [hvb] at hb1
            | some vb =>
              have ha2' := ha2.symm.trans hva; have hb2' := hb2.symm.trans hvb
              dsimp only [cond]
              simp [FP.Structural.evalOp, FP.Structural.numericEq, hfeq, hva, hvb, ha2', hb2']
      | _ => simp [fpOpPureSafe] at hs
  | _, _, .where c a b, isF, hs => by
      simp only [fpOpPureSafe, Bool.and_eq_true] at hs
      have ⟨hc1, hc2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs c isF hs.1.1
      have ⟨ha1, ha2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a isF hs.1.2
      have ⟨hb1, hb2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs b isF hs.2
      cases hvc : FP.Structural.evalOp M (cond isF (some .fp32) none) c s₁ with
      | none => simp [hvc] at hc1
      | some vc =>
        cases hva : FP.Structural.evalOp M (cond isF (some .fp32) none) a s₁ with
        | none => simp [hva] at ha1
        | some va =>
          cases hvb : FP.Structural.evalOp M (cond isF (some .fp32) none) b s₁ with
          | none => simp [hvb] at hb1
          | some vb =>
            have hc2' := hc2.symm.trans hvc; have ha2' := ha2.symm.trans hva; have hb2' := hb2.symm.trans hvb
            simp [FP.Structural.evalOp, hvc, hva, hvb, hc2', ha2', hb2']
  | _, _, .maximumFloat dt _ a b, isF, hs => by
      have hAB : fpOpPureSafe posDims isF env a = Bool.true ∧ fpOpPureSafe posDims isF env b = Bool.true := by
        cases dt <;> (try simp [fpOpPureSafe] at hs); exact hs
      have ⟨ha1, ha2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a isF hAB.1
      have ⟨hb1, hb2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs b isF hAB.2
      cases dt with
      | real =>
        obtain ⟨va, hva⟩ := Option.isSome_iff_exists.mp ha1
        obtain ⟨vb, hvb⟩ := Option.isSome_iff_exists.mp hb1
        have ha2' := ha2.symm.trans hva; have hb2' := hb2.symm.trans hvb
        simp only [FP.Structural.evalOp, hva, hvb, ha2', hb2', bind, pure, Option.bind_some]; simp
      | _ => simp [fpOpPureSafe] at hs
  | _, _, .minimumFloat dt _ a b, isF, hs => by
      have hAB : fpOpPureSafe posDims isF env a = Bool.true ∧ fpOpPureSafe posDims isF env b = Bool.true := by
        cases dt <;> cases isF <;> (try simp [fpOpPureSafe] at hs); exact hs
      have ⟨ha1, ha2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a isF hAB.1
      have ⟨hb1, hb2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs b isF hAB.2
      cases dt with
      | real =>
        cases isF
        · simp [fpOpPureSafe] at hs
        · obtain ⟨fmin, hfmin⟩ := Option.isSome_iff_exists.mp hB.hMin
          dsimp only [cond] at ha1 ha2 hb1 hb2 ⊢
          obtain ⟨va, hva⟩ := Option.isSome_iff_exists.mp ha1
          obtain ⟨vb, hvb⟩ := Option.isSome_iff_exists.mp hb1
          have ha2' := ha2.symm.trans hva; have hb2' := hb2.symm.trans hvb
          simp only [FP.Structural.evalOp, hfmin, hva, hvb, ha2', hb2', bind, pure, Option.bind_some]; simp
      | _ => simp [fpOpPureSafe] at hs
  | _, _, .reduceMin (shape := inSh) ax kd a, isF, hs => by
      have hA : fpOpPureSafe posDims isF env a = Bool.true := by
        cases isF
        · simp [fpOpPureSafe] at hs
        · simp only [fpOpPureSafe, Bool.true_and, Bool.and_eq_true] at hs; exact hs.2
      have hdim : 0 < TileShape.axisDim inSh ax := by
        cases isF
        · simp [fpOpPureSafe] at hs
        · simp only [fpOpPureSafe, Bool.true_and, Bool.and_eq_true, List.any_eq_true, beq_iff_eq] at hs
          obtain ⟨⟨x, hxMem, hxEq⟩, _⟩ := hs
          rw [← hxEq]; exact hPos x hxMem
      have ⟨ha1, ha2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a isF hA
      cases isF
      · simp [fpOpPureSafe] at hs
      · dsimp only [cond] at ha1 ha2 ⊢
        cases hva : FP.Structural.evalOp M (some .fp32) a s₁ with
        | none => simp [hva] at ha1
        | some va =>
          have ha2' := ha2.symm.trans hva
          have hrm := hB.hRedMin ax kd va hdim
          simp [FP.Structural.evalOp, hva, ha2', hdim, hrm]
  | _, _, .reduceMax (shape := inSh) ax kd a, isF, hs => by
      simp only [fpOpPureSafe, Bool.and_eq_true, List.any_eq_true, beq_iff_eq] at hs
      obtain ⟨⟨x, hxMem, hxEq⟩, hsA⟩ := hs
      have hdim : 0 < TileShape.axisDim inSh ax := by rw [← hxEq]; exact hPos x hxMem
      have ⟨ha1, ha2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a isF hsA
      cases hva : FP.Structural.evalOp M (cond isF (some .fp32) none) a s₁ with
      | none => simp [hva] at ha1
      | some va =>
        have ha2' := ha2.symm.trans hva
        simp [FP.Structural.evalOp, hva, ha2', hdim]
  | _, _, .floatToNat prec src w a, _, hs => by
      have hA : fpOpPureSafe posDims Bool.true env a = Bool.true := by
        cases prec with
        | none => simp [fpOpPureSafe] at hs
        | some ip => cases ip with
          | fp64 => simp [fpOpPureSafe] at hs
          | fp32 => cases src with
            | real =>
              match w with
              | 8 => exact hs
              | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | _ + 9 => simp [fpOpPureSafe] at hs
            | _ => simp [fpOpPureSafe] at hs
      have ⟨ha1, ha2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a Bool.true hA
      cases prec with
      | none => simp [fpOpPureSafe] at hs
      | some ip => cases ip with
        | fp64 => simp [fpOpPureSafe] at hs
        | fp32 => cases src with
          | real =>
            match w with
            | 8 =>
              obtain ⟨conv, hconv, htot⟩ := hB.hF2N
              dsimp only [cond] at ha1 ha2 ⊢
              obtain ⟨va, hva⟩ := Option.isSome_iff_exists.mp ha1
              have ha2' := ha2.symm.trans hva
              have hcol : (FP.Structural.collectValues? (fun i => conv (FP.Structural.toFloat .real (va i)))).isSome = Bool.true := by
                simp only [FP.Structural.collectValues?]
                rw [dif_pos (fun i => htot _)]; rfl
              simp only [FP.Structural.evalOp, hconv, hva, ha2', bind, pure, Option.bind_some]; simp [hcol]
            | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | _ + 9 => simp [fpOpPureSafe] at hs
          | _ => simp [fpOpPureSafe] at hs
  | _, _, .constFloat _ _, _, hs | _, _, .programId _, _, hs | _, _, .numPrograms _, _, hs
  | _, _, .arange _, _, hs | _, _, .full _ _, _, hs | _, _, .castIntToNat _, _, hs
  | _, _, .expandDim _ _, _, hs | _, _, .reduceSum _ _ _, _, hs | _, _, .floorDiv _ _ _ _, _, hs
  | _, _, .exp2 _, _, hs | _, _, .pow _ _ _, _, hs
  | _, _, .natToReal _, _, hs | _, _, .intToReal _, _, hs | _, _, .dot _ _ _, _, hs
  | _, _, .dotTyped _ _ _ _ _ _, _, hs | _, _, .dotAcc _ _ _ _ _ _ _, _, hs
  | _, _, .negInf, _, hs | _, _, .rand _ _ _, _, hs | _, _, .randTensor _ _ _, _, hs
  | _, _, .philox4x32 _ _ _ _ _ _ _ _, _, hs | _, _, .uniform32 _, _, hs | _, _, .absFloat _ _, _, hs
  | _, _, .floatToInt _ _ _ _, _, hs | _, _, .castRealToInt8 _, _, hs
  | _, _, .decodeFloat8E5 _ _, _, hs | _, _, .divRN _ _ _, _, hs
  | _, _, .bitAnd _ _ _, _, hs | _, _, .bitOr _ _ _, _, hs
  | _, _, .bitXor _ _ _, _, hs | _, _, .shiftLeft _ _ _, _, hs | _, _, .shiftRight _ _ _, _, hs
  | _, _, .exp _, _, hs | _, _, .libdeviceExp _, _, hs | _, _, .libdeviceLog _, _, hs
  | _, _, .libdeviceExpm1 _, _, hs | _, _, .libdeviceTanh _, _, hs | _, _, .libdeviceLog1p _, _, hs
  | _, _, .log _, _, hs | _, _, .log2 _, _, hs | _, _, .sigmoid _, _, hs
  | _, _, .sqrt _, _, hs | _, _, .sqrtRN _, _, hs | _, _, .rsqrt _, _, hs
  | _, _, .libdeviceRsqrt _, _, hs | _, _, .tanh _, _, hs | _, _, .sin _, _, hs
  | _, _, .cos _, _, hs | _, _, .tan _, _, hs | _, _, .atan _, _, hs | _, _, .cosh _, _, hs
  | _, _, .sinh _, _, hs | _, _, .erf _, _, hs | _, _, .minPosInf _, _, hs
  | _, _, .le _ _ _ _, _, hs | _, _, .gt _ _ _ _, _, hs
  | _, _, .ge _ _ _ _, _, hs | _, _, .ne _ _ _ _, _, hs | _, _, .boolAnd _ _ _, _, hs | _, _, .boolOr _ _ _, _, hs
  | _, _, .boolNot _, _, hs | _, _, .max2 _ _ _, _, hs | _, _, .libdevicePowi _ _ _, _, hs
  | _, _, .ite _ _ _, _, hs | _, _, .natRequire _ _, _, hs | _, _, .intRequire _ _, _, hs
  | _, _, .reduceMaxNat _ _ _, _, hs | _, _, .reduceMaxInt _ _ _, _, hs
  | _, _, .reduceSumInt _ _ _, _, hs | _, _, .reduceSumBool _ _ _, _, hs
  | _, _, .reduceSumTyped _ _ _ _, _, hs | _, _, .reduceMaxTyped _ _ _ _, _, hs | _, _, .scan _ _ _ _, _, hs
  | _, _, .argMax _ _, _, hs | _, _, .argMaxInt _ _, _, hs | _, _, .indexedMaxValue _ _ _, _, hs
  | _, _, .argMaxTyped _ _ _ _, _, hs | _, _, .argMin _ _, _, hs | _, _, .sort _ _, _, hs
  | _, _, .dotInt _ _ _, _, hs | _, _, .transpose _, _, hs | _, _, .reshape _ _, _, hs
  | _, _, .remap _ _ _, _, hs | _, _, .join _ _, _, hs | _, _, .split _ _, _, hs
  | _, _, .ptrBase _, _, hs | _, _, .ptrAdd _ _ _, _, hs | _, _, .ptrSub _ _ _, _, hs
  | _, _, .makeBlockPtr _ _ _ _ _ _, _, hs | _, _, .makeBlockPtrDyn _ _ _ _ _ _, _, hs
  | _, _, .makeBlockPtrDynOffsets _ _ _ _ _ _, _, hs | _, _, .makeBlockPtrDynMetadata _ _ _ _ _ _, _, hs
  | _, _, .advanceBlockPtr _ _, _, hs | _, _, .advanceBlockPtrDyn _ _, _, hs
  | _, _, .load _ _ _ _, _, hs => by simp [fpOpPureSafe] at hs

private def fpCheckPureBlock (posDims : List Nat) (keep : List RegName)
    (env : List (TileDType × TileShape × RegName)) :
    List ComputeStmt → Option (List (TileDType × TileShape × RegName))
  | [] => some env
  | st :: rest =>
      match st with
      | .assign d sh n e =>
          if !keep.contains n && fpExprPureSafe posDims env e then
            fpCheckPureBlock posDims keep ((d, sh, n) :: env) rest
          else none
      | _ => none

private def fpCheckPureBlockHas (posDims : List Nat) (keep : List RegName)
    (want env : List (TileDType × TileShape × RegName)) (stmts : List ComputeStmt) : Bool :=
  match fpCheckPureBlock posDims keep env stmts with
  | none => Bool.false
  | some env' => want.all fun e => envLookup e.1 e.2.1 e.2.2 env'

private theorem fpCheckPureBlockHas_cons (posDims : List Nat) (keep : List RegName)
    (want env : List (TileDType × TileShape × RegName))
    (d : TileDType) (sh : TileShape) (n : RegName) (e : ComputeExpr d sh) (rest : List ComputeStmt)
    (h1 : (!keep.contains n && fpExprPureSafe posDims env e) = Bool.true)
    (h2 : fpCheckPureBlockHas posDims keep want ((d, sh, n) :: env) rest = Bool.true) :
    fpCheckPureBlockHas posDims keep want env (.assign d sh n e :: rest) = Bool.true := by
  simp only [fpCheckPureBlockHas, fpCheckPureBlock, h1, ↓reduceIte]
  exact h2

private theorem fpCheckPureBlockHas_nil (posDims : List Nat) (keep : List RegName)
    (want env : List (TileDType × TileShape × RegName))
    (h : want.all (fun e => envLookup e.1 e.2.1 e.2.2 env) = Bool.true) :
    fpCheckPureBlockHas posDims keep want env [] = Bool.true := by
  simp only [fpCheckPureBlockHas, fpCheckPureBlock, h]

private theorem fp_evalComputeOp_pureSafe {α : Type} [Inhabited α] {M : FP.Structural.Algebra α}
    {BK BV : Nat} (hB : KvQuantBackend M BK BV) {posDims : List Nat} (hPos : ∀ d ∈ posDims, 0 < d)
    {env : List (TileDType × TileShape × RegName)} {s₁ s₂ : FP.Structural.State α}
    (hpres : FPRegsPresent env s₁) (hregs : s₁.regs = s₂.regs)
    {cd : ComputeDType} {sh : TileShape} (c : ComputeOp cd sh)
    (hsafe : fpComputeOpPureSafe posDims env c = Bool.true) :
    ∃ v, FP.Structural.evalComputeOp M c s₁ = some v ∧ FP.Structural.evalComputeOp M c s₂ = some v := by
  cases c with
  | alg cd a =>
    cases cd with
    | fp32 =>
      have ⟨h1, h2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a Bool.true hsafe
      dsimp only [cond] at h1 h2
      obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp h1
      exact ⟨v, by simpa [FP.Structural.evalComputeOp] using hv,
          by simpa [FP.Structural.evalComputeOp] using h2.symm.trans hv⟩
    | _ => simp [fpComputeOpPureSafe] at hsafe
  | _ => simp [fpComputeOpPureSafe] at hsafe

private theorem fp_evalExpr_pureSafe {α : Type} [Inhabited α] {M : FP.Structural.Algebra α}
    {BK BV : Nat} (hB : KvQuantBackend M BK BV) {posDims : List Nat} (hPos : ∀ d ∈ posDims, 0 < d)
    {env : List (TileDType × TileShape × RegName)} {s₁ s₂ : FP.Structural.State α}
    (hpres : FPRegsPresent env s₁) (hregs : s₁.regs = s₂.regs)
    {d : TileDType} {sh : TileShape} (e : ComputeExpr d sh)
    (hsafe : fpExprPureSafe posDims env e = Bool.true) :
    ∃ v, FP.Structural.evalExpr M e s₁ = some v ∧ FP.Structural.evalExpr M e s₂ = some v := by
  cases e with
  | alg a =>
    have ⟨h1, h2⟩ := fp_evalOp_pureSafe_aux hB hPos hpres hregs a Bool.false hsafe
    cases hv : FP.Structural.evalOp M none a s₁ with
    | none => simp [hv] at h1
    | some v => exact ⟨v, by simpa [FP.Structural.evalExpr] using hv,
        by simpa [FP.Structural.evalExpr] using h2.symm.trans hv⟩
  | compute c =>
    obtain ⟨v, h1, h2⟩ := fp_evalComputeOp_pureSafe hB hPos hpres hregs c hsafe
    exact ⟨v, by simpa [FP.Structural.evalExpr] using h1, by simpa [FP.Structural.evalExpr] using h2⟩
  | _ => simp [fpExprPureSafe] at hsafe

private theorem fp_run_checkPureBlock {α : Type} [Inhabited α] {M : FP.Structural.Algebra α}
    {BK BV : Nat} (hB : KvQuantBackend M BK BV) {posDims : List Nat} (hPos : ∀ d ∈ posDims, 0 < d)
    {keep : List RegName} {P : RegionName → Nat → Prop} :
    ∀ (stmts : List ComputeStmt) (env env' : List (TileDType × TileShape × RegName))
      (s₁ s₂ : FP.Structural.State α),
      fpCheckPureBlock posDims keep env stmts = some env' →
      FPRegsPresent env s₁ → FPStateAgreeOn P s₁ s₂ →
      ∃ t₁ t₂,
        FP.Structural.run M stmts s₁ = some t₁ ∧
        FP.Structural.run M stmts s₂ = some t₂ ∧
        t₁.mem = s₁.mem ∧ t₂.mem = s₂.mem ∧
        FPStateAgreeOn P t₁ t₂ ∧
        FPRegsPresent env' t₁ ∧
        (∀ n ∈ keep, ∀ d sh, t₁.regs d sh n = s₁.regs d sh n) := by
  intro stmts
  induction stmts with
  | nil =>
    intro env env' s₁ s₂ hchk hpres hAg
    simp only [fpCheckPureBlock, Option.some.injEq] at hchk; subst hchk
    exact ⟨s₁, s₂, fp_run_nil_some s₁, fp_run_nil_some s₂, rfl, rfl, hAg, hpres, fun _ _ _ _ => rfl⟩
  | cons st rest ih =>
    intro env env' s₁ s₂ hchk hpres hAg
    cases st with
    | assign d sh n e =>
      simp only [fpCheckPureBlock] at hchk
      split at hchk
      · next hcond =>
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at hcond
        obtain ⟨v, hv1, hv2⟩ := fp_evalExpr_pureSafe hB hPos hpres hAg.regs e hcond.2
        have hpres' : FPRegsPresent ((d, sh, n) :: env) (s₁.setReg n d sh v) := by
          intro d' sh' n' hlk
          simp only [envLookup] at hlk
          by_cases heq : n = n'
          · subst heq
            simp only [beq_self_eq_true, ↓reduceIte, Bool.and_eq_true, beq_iff_eq] at hlk
            obtain ⟨rfl, rfl⟩ := hlk; simp
          · have hbeq : (n == n') = Bool.false := beq_false_of_ne heq
            simp only [hbeq, Bool.false_eq_true, ↓reduceIte] at hlk
            rw [FP.Structural.State.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm heq)]
            exact hpres d' sh' n' hlk
        obtain ⟨t₁, t₂, r1, r2, m1, m2, hAg', hpresFinal, hkeep⟩ :=
          ih ((d, sh, n) :: env) env' (s₁.setReg n d sh v) (s₂.setReg n d sh v) hchk hpres' (hAg.setReg n d sh v)
        refine ⟨t₁, t₂, fp_run_cons_of (fp_step_assign_some hv1) r1,
          fp_run_cons_of (fp_step_assign_some hv2) r2, m1, m2, hAg', hpresFinal, ?_⟩
        intro k hk dk shk
        have hne : k ≠ n := by rintro rfl; simp [hk] at hcond
        rw [hkeep k hk dk shk, FP.Structural.State.setReg_ne_name _ _ _ _ _ _ _ _ hne]
      · cases hchk
    | _ => cases hchk

private theorem fp_run_checkPureBlockHas {α : Type} [Inhabited α] {M : FP.Structural.Algebra α}
    {BK BV : Nat} (hB : KvQuantBackend M BK BV) {posDims : List Nat} (hPos : ∀ d ∈ posDims, 0 < d)
    {keep : List RegName} {want env : List (TileDType × TileShape × RegName)}
    {P : RegionName → Nat → Prop} {stmts : List ComputeStmt} {s₁ s₂ : FP.Structural.State α}
    (hchk : fpCheckPureBlockHas posDims keep want env stmts = Bool.true)
    (hpres : FPRegsPresent env s₁) (hAg : FPStateAgreeOn P s₁ s₂) :
    ∃ t₁ t₂,
      FP.Structural.run M stmts s₁ = some t₁ ∧
      FP.Structural.run M stmts s₂ = some t₂ ∧
      t₁.mem = s₁.mem ∧ t₂.mem = s₂.mem ∧
      FPStateAgreeOn P t₁ t₂ ∧
      (∀ d sh n, (d, sh, n) ∈ want → (t₁.regs d sh n).isSome = Bool.true) ∧
      (∀ n ∈ keep, ∀ d sh, t₁.regs d sh n = s₁.regs d sh n) := by
  unfold fpCheckPureBlockHas at hchk
  cases h : fpCheckPureBlock posDims keep env stmts with
  | none => simp [h] at hchk
  | some env' =>
    simp only [h, List.all_eq_true] at hchk
    obtain ⟨t₁, t₂, r1, r2, m1, m2, hAg', hpres', hkeep⟩ :=
      fp_run_checkPureBlock hB hPos stmts env env' s₁ s₂ h hpres hAg
    exact ⟨t₁, t₂, r1, r2, m1, m2, hAg',
      fun d sh n hm => hpres' d sh n (hchk (d, sh, n) hm), hkeep⟩

end FPStructuralHelpers

/-! ## Section 8 — Row 5: `isfinite_kernel`

Covers `IsfiniteKernel.sourceKernel` across both `.single` (`source32`) and `.double` (`source64`)
precisions (plus the unified `source` entrypoint). Records the exact `toAlgorithm?` refusal for
`libdevice finite classification` and proves the full opaque-FP structural contract directly on
`FP.Structural.OrdinaryRun` for arbitrary opaque `(α : Type) [Inhabited α]`,
`M : FP.Structural.Algebra α` supplying `M.isFinite precision.finite` (zero FP laws). -/

section IsfiniteKernelRow
open VeriTile.Bench.Repairs.IsfiniteKernel

/-- Exact `toAlgorithm?` non-erasure for `isfinite_kernel` (`libdevice finite classification`
requires compute-level semantics, so execution runs directly on `FP.Structural.OrdinaryRun`). -/
theorem isfinite_kernel_toAlgorithm_err (precision : Precision) (in0_ptr out0_ptr : RegionName)
    (in0_stride out0_stride : Int) (n BLOCK_SIZE : Nat) (inputOffset outputOffset : Int) :
    (sourceKernel precision in0_ptr out0_ptr in0_stride out0_stride n BLOCK_SIZE
      inputOffset outputOffset).toAlgorithm? =
    Except.error (.requiresComputeSemantics "libdevice finite classification") := by
  cases precision <;> rfl

/-- Active write footprint of program `pid` in `isfinite_kernel`: region `out0_ptr` at
`(outputOffset + (pid * BLOCK_SIZE + j) * out0_stride).toNat` for `pid * BLOCK_SIZE + j < n`. -/
def isfiniteFoot (out0_ptr : RegionName) (out0_stride : Int) (n BLOCK_SIZE : Nat)
    (outputOffset : Int) (pid : Nat) : WriteFootprint :=
  fun a => a.1 = out0_ptr ∧ ∃ j : Fin BLOCK_SIZE,
    pid * BLOCK_SIZE + j.val < n ∧
    a.2 = (outputOffset + ((pid * BLOCK_SIZE + j.val : Nat) : Int) * out0_stride).toNat

/-- Tight per-program read domain of `isfinite_kernel`: region `in0_ptr` at
`(inputOffset + (pid * BLOCK_SIZE + j) * in0_stride).toNat` for `pid * BLOCK_SIZE + j < n`. -/
def isfiniteReadDom (in0_ptr : RegionName) (in0_stride : Int) (n BLOCK_SIZE : Nat)
    (inputOffset : Int) (pid : Nat) : WriteFootprint :=
  fun a => a.1 = in0_ptr ∧ ∃ j : Fin BLOCK_SIZE,
    pid * BLOCK_SIZE + j.val < n ∧
    a.2 = (inputOffset + ((pid * BLOCK_SIZE + j.val : Nat) : Int) * in0_stride).toNat

/-- Wrapper allocation bound for `isfinite_kernel` (`out0_ptr` extent `outExtent`). -/
def isfiniteAlloc (out0_ptr : RegionName) (outExtent : Nat) : RegionName → Nat :=
  fun r => if r = out0_ptr then outExtent else 0

/-- Row 5 (`isfinite_kernel`): every written cell lies in `out0_ptr` strictly below `outExtent`. -/
theorem isfinite_kernel_foot_inBounds (out0_ptr : RegionName) (out0_stride : Int)
    (n BLOCK_SIZE G outExtent : Nat) (outputOffset : Int)
    (hOutBound : ∀ idx < n, (outputOffset + (idx : Int) * out0_stride).toNat < outExtent)
    (p : Fin G) (a : MemCellAddr)
    (ha : isfiniteFoot out0_ptr out0_stride n BLOCK_SIZE outputOffset p.val a) :
    a.2 < isfiniteAlloc out0_ptr outExtent a.1 := by
  rcases ha with ⟨hr, j, hlt, ho⟩
  simp only [isfiniteAlloc, hr, ↓reduceIte, ho]
  exact hOutBound (p.val * BLOCK_SIZE + j.val) hlt

private theorem isfinite_lockstep {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (precision : Precision) (in0_ptr out0_ptr : RegionName)
    (in0_stride out0_stride : Int) (n bs : Nat) (inputOffset outputOffset : Int)
    (hFin : (M.isFinite precision.finite).isSome = Bool.true)
    (pid : Nat) (s₁ s₂ : FP.Structural.State α)
    (hAg : FPStateAgreeOn (fun r o => isfiniteReadDom in0_ptr in0_stride n bs inputOffset pid (r, o)) s₁ s₂)
    (hp1 : s₁.pids 0 = pid) :
    ∃ F₁ F₂,
      FP.Structural.exec M (sourceKernel precision in0_ptr out0_ptr in0_stride out0_stride n bs inputOffset outputOffset) s₁ = some F₁ ∧
      FP.Structural.exec M (sourceKernel precision in0_ptr out0_ptr in0_stride out0_stride n bs inputOffset outputOffset) s₂ = some F₂ ∧
      (∀ r o, ¬ isfiniteFoot out0_ptr out0_stride n bs outputOffset pid (r, o) → F₁.mem r o = s₁.mem r o) ∧
      (∀ r o, ¬ isfiniteFoot out0_ptr out0_stride n bs outputOffset pid (r, o) → F₂.mem r o = s₂.mem r o) ∧
      ∀ r o, isfiniteFoot out0_ptr out0_stride n bs outputOffset pid (r, o) → F₁.mem r o = F₂.mem r o := by
  have hp2 : s₂.pids 0 = pid := by rw [← hAg.pids, hp1]
  obtain ⟨fFin, hfFin⟩ := Option.isSome_iff_exists.mp hFin
  let P : RegionName → Nat → Prop := fun r o => isfiniteReadDom in0_ptr in0_stride n bs inputOffset pid (r, o)
  let own : WriteFootprint := isfiniteFoot out0_ptr out0_stride n bs outputOffset pid
  let offV : FP.Structural.Values α .nat [bs] := fun i => pid * bs + i.1.val
  let maskV : FP.Structural.Values α .bool [bs] := fun i => decide (pid * bs + i.1.val < n)
  let idxV : FP.Structural.Values α .int [bs] := fun i => Int.ofNat (pid * bs + i.1.val)
  let inOffV : FP.Structural.Values α .nat [bs] := fun i => (inputOffset + ((pid * bs + i.1.val : Nat) : Int) * in0_stride).toNat
  let outOffV : FP.Structural.Values α .nat [bs] := fun i => (outputOffset + ((pid * bs + i.1.val : Nat) : Int) * out0_stride).toNat
  let prep (s : FP.Structural.State α) : FP.Structural.State α :=
    s |>.setReg "pid" .nat [] (fun _ => pid)
      |>.setReg "offsets" .nat [bs] offV
      |>.setReg "mask" .bool [bs] maskV
      |>.setReg "indices" .int [bs] idxV
  have hAgP : FPStateAgreeOn P (prep s₁) (prep s₂) :=
    hAg |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
  have hInOffEval : ∀ (p : Option ComputeDType) (s : FP.Structural.State α),
      FP.Structural.evalOp M p (.castIntToNat (.add .int .scalarL (.constInt inputOffset)
        (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt in0_stride)))) (prep s) = some inOffV := by
    intro p s
    simp only [FP.Structural.evalOp, prep, FP.Structural.State.setReg_same, bind, pure,
      Option.bind_some, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex,
      Broadcast.rightIndex, Option.some.injEq]
    funext i; dsimp only [inOffV, idxV]; simp only [Int.ofNat_eq_natCast]
  have hOutOffEval : ∀ (s : FP.Structural.State α),
      FP.Structural.evalOp M none (.castIntToNat (.add .int .scalarL (.constInt outputOffset)
        (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt out0_stride)))) s =
        if s.regs .int [bs] "indices" = some idxV then some outOffV else
        FP.Structural.evalOp M none (.castIntToNat (.add .int .scalarL (.constInt outputOffset)
          (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt out0_stride)))) s := by
    intro s
    split
    · next hidx =>
      simp only [FP.Structural.evalOp, hidx, bind, pure, Option.bind_some, FP.Structural.bop,
        FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, Option.some.injEq]
      funext i; dsimp only [outOffV, idxV]; simp only [Int.ofNat_eq_natCast]
    · rfl
  have hPre4 : ∀ (s : FP.Structural.State α), s.pids 0 = pid →
      FP.Structural.run M
        [.assign .nat [] "pid" (.alg (.programId 0)),
         .assign .nat [bs] "offsets" (.alg (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "pid") (.constNat bs)) (.arange bs))),
         .assign .bool [bs] "mask" (.alg (.lt .nat .scalarR (.ref .nat [bs] "offsets") (.constNat n))),
         .assign .int [bs] "indices" (.alg (.castNatToInt (.ref .nat [bs] "offsets")))] s = some (prep s) := by
    intro s hp
    rw [fp_run_cons_some (fp_step_assign_some (v := fun _ => pid) (by simp [FP.Structural.evalExpr, FP.Structural.evalOp, hp]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := offV) (by
      simp only [FP.Structural.evalExpr, FP.Structural.evalOp, FP.Structural.State.setReg_same,
        bind, pure, Option.bind_some, Option.some.injEq]
      funext i; rfl))]
    rw [fp_run_cons_some (fp_step_assign_some (v := maskV) (by
      simp only [FP.Structural.evalExpr, FP.Structural.evalOp, FP.Structural.State.setReg_same,
        FP.Structural.numericLt, FP.Structural.natLt, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex,
        bind, pure, Option.bind_some, Option.some.injEq]
      funext i; rfl))]
    rw [fp_run_cons_some (fp_step_assign_some (v := idxV) (by
      simp [FP.Structural.evalExpr, FP.Structural.evalOp, offV, idxV]))]
    exact fp_run_nil_some (prep s)
  cases precision with
  | single =>
      dsimp only [Precision.finite] at hfFin
      obtain ⟨vRaw, hL1, hL2⟩ := fp_evalOp_load_region_mask_agree (M := M) (p := some .fp32)
        (dt := .real) (sh := [bs]) (reg := in0_ptr) (pad := .zero)
        (m := .ref .bool [bs] "mask")
        (ov := inOffV) (mv := maskV)
        (hInOffEval (some .fp32) s₁) (hInOffEval (some .fp32) s₂)
        (by simp [FP.Structural.evalOp, prep]) (by simp [FP.Structural.evalOp, prep])
        hAgP.undef (fun i hi => by
          have hlt : pid * bs + i.1.val < n := by simpa [maskV, decide_eq_true_eq] using hi
          exact hAgP.mem ⟨rfl, i.1, hlt, rfl⟩)
      let vIn : FP.Structural.Values α .real [bs] := fun i =>
        FP.Structural.ofFloat .real (M.cast (some .fp32) .real .real (FP.Structural.toFloat .real (vRaw i)))
      let vOut : FP.Structural.Values α .bool [bs] := fun i =>
        fFin (FP.Structural.ofFloat .real (M.cast (some .fp32) .real .real (FP.Structural.toFloat .real (vIn i))))
      let vSt : FP.Structural.Values α .bool [bs] := fun i => decide ((if vOut i then (1 : Int) else 0) ≠ 0)
      let b₁ := ((prep s₁).setReg "in0" .real [bs] vIn).setReg "out0" .bool [bs] vOut
      let b₂ := ((prep s₂).setReg "in0" .real [bs] vIn).setReg "out0" .bool [bs] vOut
      have hAgB : FPStateAgreeOn P b₁ b₂ := (hAgP.setReg _ _ _ _).setReg _ _ _ _
      have hStVal : ∀ s : FP.Structural.State α, s.regs .bool [bs] "out0" = some vOut →
          FP.Structural.evalExpr M (.alg (.ne .int .scalarR (.boolToInt (.ref .bool [bs] "out0")) (.constInt 0))) s = some vSt := by
        intro s ho
        simp only [FP.Structural.evalExpr, FP.Structural.evalOp, FP.Structural.eval_boolToInt, ho,
          FP.Structural.numericEq, bind, pure, Option.bind_some, Option.some.injEq]
        funext i; dsimp only [FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, vSt]
        by_cases h : (if vOut i then (1 : Int) else 0) = 0 <;> simp [h]
      have hOutOff1 : FP.Structural.evalOp M none (.castIntToNat (.add .int .scalarL (.constInt outputOffset)
          (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt out0_stride)))) b₁ = some outOffV := by
        have := hOutOffEval b₁; rw [if_pos (by simp [b₁, prep])] at this; exact this
      have hOutOff2 : FP.Structural.evalOp M none (.castIntToNat (.add .int .scalarL (.constInt outputOffset)
          (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt out0_stride)))) b₂ = some outOffV := by
        have := hOutOffEval b₂; rw [if_pos (by simp [b₂, prep])] at this; exact this
      obtain ⟨F₁, F₂, hSt1, hSt2, hW1, hW2, _, hAgF⟩ := fp_store_region_mask_agree (M := M)
        (dt := .bool) (sh := [bs]) (reg := Region.cast out0_ptr) (m := .ref .bool [bs] "mask")
        (ov := outOffV) (vv := vSt) (mv := maskV) (own := own) hAgB
        (hStVal b₁ (by simp [b₁])) (hStVal b₂ (by simp [b₂])) hOutOff1 hOutOff2
        (by simp [FP.Structural.evalOp, b₁, prep]) (by simp [FP.Structural.evalOp, b₂, prep])
        (fun i hi => by
          have hlt : pid * bs + i.1.val < n := by simpa [maskV, decide_eq_true_eq] using hi
          exact ⟨rfl, i.1, hlt, rfl⟩)
      have hTail1 : FP.Structural.run M
          [.assign .real [bs] "in0" (.compute (.alg .fp32 (.castFloat .real .real (.load .real (.region in0_ptr (.castIntToNat (.add .int .scalarL (.constInt inputOffset) (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt in0_stride))))) (.mask (.ref .bool [bs] "mask")))))),
           .assign .bool [bs] "out0" (.isFinite .fp32 (.compute (.alg .fp32 (.castFloat .real .real (.ref .real [bs] "in0"))))),
           .store .bool [bs] (.region (Region.cast out0_ptr) (.castIntToNat (.add .int .scalarL (.constInt outputOffset) (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt out0_stride))))) (.alg (.ne .int .scalarR (.boolToInt (.ref .bool [bs] "out0")) (.constInt 0))) (.mask (.ref .bool [bs] "mask"))]
          (prep s₁) = some F₁ := by
        rw [fp_run_cons_some (fp_step_assign_some (v := vIn) (by
          change (FP.Structural.evalOp M (some .fp32) (.load .real (.region in0_ptr (.castIntToNat (.add .int .scalarL (.constInt inputOffset) (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt in0_stride))))) (.mask (.ref .bool [bs] "mask"))) (prep s₁)).bind
            (fun a => some (fun i => FP.Structural.ofFloat .real (M.cast (some .fp32) .real .real (FP.Structural.toFloat .real (a i))))) = some vIn
          rw [hL1]; rfl))]
        rw [fp_run_cons_some (fp_step_assign_some (v := vOut) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, hfFin, vOut]))]
        exact fp_run_cons_of hSt1 (fp_run_nil_some F₁)
      have hTail2 : FP.Structural.run M
          [.assign .real [bs] "in0" (.compute (.alg .fp32 (.castFloat .real .real (.load .real (.region in0_ptr (.castIntToNat (.add .int .scalarL (.constInt inputOffset) (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt in0_stride))))) (.mask (.ref .bool [bs] "mask")))))),
           .assign .bool [bs] "out0" (.isFinite .fp32 (.compute (.alg .fp32 (.castFloat .real .real (.ref .real [bs] "in0"))))),
           .store .bool [bs] (.region (Region.cast out0_ptr) (.castIntToNat (.add .int .scalarL (.constInt outputOffset) (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt out0_stride))))) (.alg (.ne .int .scalarR (.boolToInt (.ref .bool [bs] "out0")) (.constInt 0))) (.mask (.ref .bool [bs] "mask"))]
          (prep s₂) = some F₂ := by
        rw [fp_run_cons_some (fp_step_assign_some (v := vIn) (by
          change (FP.Structural.evalOp M (some .fp32) (.load .real (.region in0_ptr (.castIntToNat (.add .int .scalarL (.constInt inputOffset) (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt in0_stride))))) (.mask (.ref .bool [bs] "mask"))) (prep s₂)).bind
            (fun a => some (fun i => FP.Structural.ofFloat .real (M.cast (some .fp32) .real .real (FP.Structural.toFloat .real (a i))))) = some vIn
          rw [hL2]; rfl))]
        rw [fp_run_cons_some (fp_step_assign_some (v := vOut) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, hfFin, vOut]))]
        exact fp_run_cons_of hSt2 (fp_run_nil_some F₂)
      refine ⟨F₁, F₂,
        fp_run_append_some (hPre4 s₁ hp1) hTail1,
        fp_run_append_some (hPre4 s₂ hp2) hTail2,
        hW1, hW2, fun r o ⟨hr, j, hlt, ho⟩ =>
          hAgF.mem (Or.inr ⟨(j, PUnit.unit), by simpa [maskV, decide_eq_true_eq] using hlt, hr.symm, ho.symm⟩)⟩
  | double =>
      dsimp only [Precision.finite] at hfFin
      obtain ⟨vRaw, hL1, hL2⟩ := fp_evalOp_load_region_mask_agree (M := M) (p := some .fp64)
        (dt := .real) (sh := [bs]) (reg := in0_ptr) (pad := .zero)
        (m := .ref .bool [bs] "mask")
        (ov := inOffV) (mv := maskV)
        (hInOffEval (some .fp64) s₁) (hInOffEval (some .fp64) s₂)
        (by simp [FP.Structural.evalOp, prep]) (by simp [FP.Structural.evalOp, prep])
        hAgP.undef (fun i hi => by
          have hlt : pid * bs + i.1.val < n := by simpa [maskV, decide_eq_true_eq] using hi
          exact hAgP.mem ⟨rfl, i.1, hlt, rfl⟩)
      let vIn : FP.Structural.Values α .real [bs] := fun i =>
        FP.Structural.ofFloat .real (M.cast (some .fp64) .real .real (FP.Structural.toFloat .real (vRaw i)))
      let vOut : FP.Structural.Values α .bool [bs] := fun i => fFin (vIn i)
      let vSt : FP.Structural.Values α .bool [bs] := fun i => decide ((if vOut i then (1 : Int) else 0) ≠ 0)
      let b₁ := ((prep s₁).setReg "in0" .real [bs] vIn).setReg "out0" .bool [bs] vOut
      let b₂ := ((prep s₂).setReg "in0" .real [bs] vIn).setReg "out0" .bool [bs] vOut
      have hAgB : FPStateAgreeOn P b₁ b₂ := (hAgP.setReg _ _ _ _).setReg _ _ _ _
      have hStVal : ∀ s : FP.Structural.State α, s.regs .bool [bs] "out0" = some vOut →
          FP.Structural.evalExpr M (.alg (.ne .int .scalarR (.boolToInt (.ref .bool [bs] "out0")) (.constInt 0))) s = some vSt := by
        intro s ho
        simp only [FP.Structural.evalExpr, FP.Structural.evalOp, FP.Structural.eval_boolToInt, ho,
          FP.Structural.numericEq, bind, pure, Option.bind_some, Option.some.injEq]
        funext i; dsimp only [FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, vSt]
        by_cases h : (if vOut i then (1 : Int) else 0) = 0 <;> simp [h]
      have hOutOff1 : FP.Structural.evalOp M none (.castIntToNat (.add .int .scalarL (.constInt outputOffset)
          (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt out0_stride)))) b₁ = some outOffV := by
        have := hOutOffEval b₁; rw [if_pos (by simp [b₁, prep])] at this; exact this
      have hOutOff2 : FP.Structural.evalOp M none (.castIntToNat (.add .int .scalarL (.constInt outputOffset)
          (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt out0_stride)))) b₂ = some outOffV := by
        have := hOutOffEval b₂; rw [if_pos (by simp [b₂, prep])] at this; exact this
      obtain ⟨F₁, F₂, hSt1, hSt2, hW1, hW2, _, hAgF⟩ := fp_store_region_mask_agree (M := M)
        (dt := .bool) (sh := [bs]) (reg := Region.cast out0_ptr) (m := .ref .bool [bs] "mask")
        (ov := outOffV) (vv := vSt) (mv := maskV) (own := own) hAgB
        (hStVal b₁ (by simp [b₁])) (hStVal b₂ (by simp [b₂])) hOutOff1 hOutOff2
        (by simp [FP.Structural.evalOp, b₁, prep]) (by simp [FP.Structural.evalOp, b₂, prep])
        (fun i hi => by
          have hlt : pid * bs + i.1.val < n := by simpa [maskV, decide_eq_true_eq] using hi
          exact ⟨rfl, i.1, hlt, rfl⟩)
      have hTail1 : FP.Structural.run M
          [.assign .real [bs] "in0" (.compute (.alg .fp64 (.castFloat .real .real (.load .real (.region in0_ptr (.castIntToNat (.add .int .scalarL (.constInt inputOffset) (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt in0_stride))))) (.mask (.ref .bool [bs] "mask")))))),
           .assign .bool [bs] "out0" (.isFinite .fp64 (.compute (.alg .fp64 (.ref .real [bs] "in0")))),
           .store .bool [bs] (.region (Region.cast out0_ptr) (.castIntToNat (.add .int .scalarL (.constInt outputOffset) (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt out0_stride))))) (.alg (.ne .int .scalarR (.boolToInt (.ref .bool [bs] "out0")) (.constInt 0))) (.mask (.ref .bool [bs] "mask"))]
          (prep s₁) = some F₁ := by
        rw [fp_run_cons_some (fp_step_assign_some (v := vIn) (by
          change (FP.Structural.evalOp M (some .fp64) (.load .real (.region in0_ptr (.castIntToNat (.add .int .scalarL (.constInt inputOffset) (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt in0_stride))))) (.mask (.ref .bool [bs] "mask"))) (prep s₁)).bind
            (fun a => some (fun i => FP.Structural.ofFloat .real (M.cast (some .fp64) .real .real (FP.Structural.toFloat .real (a i))))) = some vIn
          rw [hL1]; rfl))]
        rw [fp_run_cons_some (fp_step_assign_some (v := vOut) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, hfFin, vOut]))]
        exact fp_run_cons_of hSt1 (fp_run_nil_some F₁)
      have hTail2 : FP.Structural.run M
          [.assign .real [bs] "in0" (.compute (.alg .fp64 (.castFloat .real .real (.load .real (.region in0_ptr (.castIntToNat (.add .int .scalarL (.constInt inputOffset) (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt in0_stride))))) (.mask (.ref .bool [bs] "mask")))))),
           .assign .bool [bs] "out0" (.isFinite .fp64 (.compute (.alg .fp64 (.ref .real [bs] "in0")))),
           .store .bool [bs] (.region (Region.cast out0_ptr) (.castIntToNat (.add .int .scalarL (.constInt outputOffset) (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt out0_stride))))) (.alg (.ne .int .scalarR (.boolToInt (.ref .bool [bs] "out0")) (.constInt 0))) (.mask (.ref .bool [bs] "mask"))]
          (prep s₂) = some F₂ := by
        rw [fp_run_cons_some (fp_step_assign_some (v := vIn) (by
          change (FP.Structural.evalOp M (some .fp64) (.load .real (.region in0_ptr (.castIntToNat (.add .int .scalarL (.constInt inputOffset) (.mul .int .scalarR (.ref .int [bs] "indices") (.constInt in0_stride))))) (.mask (.ref .bool [bs] "mask"))) (prep s₂)).bind
            (fun a => some (fun i => FP.Structural.ofFloat .real (M.cast (some .fp64) .real .real (FP.Structural.toFloat .real (a i))))) = some vIn
          rw [hL2]; rfl))]
        rw [fp_run_cons_some (fp_step_assign_some (v := vOut) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, hfFin, vOut]))]
        exact fp_run_cons_of hSt2 (fp_run_nil_some F₂)
      refine ⟨F₁, F₂,
        fp_run_append_some (hPre4 s₁ hp1) hTail1,
        fp_run_append_some (hPre4 s₂ hp2) hTail2,
        hW1, hW2, fun r o ⟨hr, j, hlt, ho⟩ =>
          hAgF.mem (Or.inr ⟨(j, PUnit.unit), by simpa [maskV, decide_eq_true_eq] using hlt, hr.symm, ho.symm⟩)⟩

/-- Row 5 (`isfinite_kernel`): opaque-FP whole-grid structural contract on `sourceKernel` across
both `.single` and `.double` precisions (non-zero signed output stride, non-negative output
addresses, zero FP laws, zero disjointness self-premises). -/
theorem isfinite_kernel_structural {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (precision : Precision) (in0_ptr out0_ptr : RegionName)
    (in0_stride out0_stride : Int) (n BLOCK_SIZE G outExtent : Nat)
    (inputOffset outputOffset : Int)
    (hFin : (M.isFinite precision.finite).isSome = Bool.true)
    (hOutStride : out0_stride ≠ 0)
    (hOutNonneg : ∀ idx < n, 0 ≤ outputOffset + (idx : Int) * out0_stride)
    (hOutBound : ∀ idx < n, (outputOffset + (idx : Int) * out0_stride).toNat < outExtent)
    (s : FP.Structural.State α) :
    GridStructuralFP M
      (sourceKernel precision in0_ptr out0_ptr in0_stride out0_stride n BLOCK_SIZE inputOffset outputOffset) G
      (fun p => isfiniteFoot out0_ptr out0_stride n BLOCK_SIZE outputOffset p.val)
      (fun p => isfiniteReadDom in0_ptr in0_stride n BLOCK_SIZE inputOffset p.val)
      (isfiniteAlloc out0_ptr outExtent) s := by
  refine GridStructuralFP.ofProgram
    (fp_grid1D_ofLockstep fun p s₁ s₂ hAg hp _ =>
      isfinite_lockstep M precision in0_ptr out0_ptr in0_stride out0_stride n BLOCK_SIZE
        inputOffset outputOffset hFin p.val s₁ s₂ hAg hp)
    (fun p₁ p₂ hne ⟨r, o⟩ ⟨_, j₁, hlt₁, ho₁⟩ ⟨_, j₂, hlt₂, ho₂⟩ => by
      have hnn₁ := hOutNonneg (p₁.val * BLOCK_SIZE + j₁.val) hlt₁
      have hnn₂ := hOutNonneg (p₂.val * BLOCK_SIZE + j₂.val) hlt₂
      have hint : outputOffset + ((p₁.val * BLOCK_SIZE + j₁.val : Nat) : Int) * out0_stride =
          outputOffset + ((p₂.val * BLOCK_SIZE + j₂.val : Nat) : Int) * out0_stride := by
        have hnat := ho₁.symm.trans ho₂
        have hcast : (((outputOffset + ((p₁.val * BLOCK_SIZE + j₁.val : Nat) : Int) * out0_stride).toNat : Nat) : Int) =
            (((outputOffset + ((p₂.val * BLOCK_SIZE + j₂.val : Nat) : Int) * out0_stride).toNat : Nat) : Int) :=
          congrArg Nat.cast hnat
        rwa [Int.toNat_of_nonneg hnn₁, Int.toNat_of_nonneg hnn₂] at hcast
      have hmul : ((p₁.val * BLOCK_SIZE + j₁.val : Nat) : Int) * out0_stride =
          ((p₂.val * BLOCK_SIZE + j₂.val : Nat) : Int) * out0_stride := by omega
      have hidxInt : ((p₁.val * BLOCK_SIZE + j₁.val : Nat) : Int) =
          ((p₂.val * BLOCK_SIZE + j₂.val : Nat) : Int) := Int.eq_of_mul_eq_mul_right hOutStride hmul
      have hidx : p₁.val * BLOCK_SIZE + j₁.val = p₂.val * BLOCK_SIZE + j₂.val := Int.ofNat.inj hidxInt
      have ⟨hp, _⟩ := stride2_inj j₁.isLt j₂.isLt hidx
      exact hne (Fin.ext hp))
    (fun p a ha => isfinite_kernel_foot_inBounds out0_ptr out0_stride n BLOCK_SIZE G outExtent
      outputOffset hOutBound p a ha)

/-- Corollary for `IsfiniteKernel.source32` (`precision = .single`). -/
theorem isfinite_kernel_source32_structural {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (input output : View) (n B G outExtent : Nat)
    (hFin : (M.isFinite .fp32).isSome = Bool.true)
    (hOutStride : output.byteStride ≠ 0)
    (hOutNonneg : ∀ idx < n, 0 ≤ output.pointer + (idx : Int) * output.byteStride)
    (hOutBound : ∀ idx < n, (output.pointer + (idx : Int) * output.byteStride).toNat < outExtent)
    (s : FP.Structural.State α) :
    GridStructuralFP M (source32 input output n B) G
      (fun p => isfiniteFoot "y" output.byteStride n B output.pointer p.val)
      (fun p => isfiniteReadDom "x" input.byteStride n B input.pointer p.val)
      (isfiniteAlloc "y" outExtent) s :=
  isfinite_kernel_structural M .single "x" "y" input.byteStride output.byteStride n B G outExtent
    input.pointer output.pointer hFin hOutStride hOutNonneg hOutBound s

/-- Corollary for `IsfiniteKernel.source64` (`precision = .double`). -/
theorem isfinite_kernel_source64_structural {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (input output : View) (n B G outExtent : Nat)
    (hFin : (M.isFinite .fp64).isSome = Bool.true)
    (hOutStride : output.byteStride ≠ 0)
    (hOutNonneg : ∀ idx < n, 0 ≤ output.pointer + (idx : Int) * output.byteStride)
    (hOutBound : ∀ idx < n, (output.pointer + (idx : Int) * output.byteStride).toNat < outExtent)
    (s : FP.Structural.State α) :
    GridStructuralFP M (source64 input output n B) G
      (fun p => isfiniteFoot "y" output.byteStride n B output.pointer p.val)
      (fun p => isfiniteReadDom "x" input.byteStride n B input.pointer p.val)
      (isfiniteAlloc "y" outExtent) s :=
  isfinite_kernel_structural M .double "x" "y" input.byteStride output.byteStride n B G outExtent
    input.pointer output.pointer hFin hOutStride hOutNonneg hOutBound s

/-- Corollary for `IsfiniteKernel.source` across both precisions. -/
theorem isfinite_kernel_source_structural {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (precision : Precision) (input output : View) (n B G outExtent : Nat)
    (hFin : (M.isFinite precision.finite).isSome = Bool.true)
    (hOutStride : output.byteStride ≠ 0)
    (hOutNonneg : ∀ idx < n, 0 ≤ output.pointer + (idx : Int) * output.byteStride)
    (hOutBound : ∀ idx < n, (output.pointer + (idx : Int) * output.byteStride).toNat < outExtent)
    (s : FP.Structural.State α) :
    GridStructuralFP M (source precision input output n B) G
      (fun p => isfiniteFoot "y" output.byteStride n B output.pointer p.val)
      (fun p => isfiniteReadDom "x" input.byteStride n B input.pointer p.val)
      (isfiniteAlloc "y" outExtent) s := by
  cases precision
  · exact isfinite_kernel_source32_structural M input output n B G outExtent hFin hOutStride hOutNonneg hOutBound s
  · exact isfinite_kernel_source64_structural M input output n B G outExtent hFin hOutStride hOutNonneg hOutBound s

end IsfiniteKernelRow

/-! ## Section 9 — Row 10: `uniform_sampling`

Covers `UniformSampling.runtimeKernel` (and its alias `UniformSampling.kernel`). Records the exact
`toAlgorithm?` refusal (`runtime bitcast` for the scalar FP32 bitcast ABI bindings) and proves
the full opaque-FP structural contract on `FP.Structural.OrdinaryRun` with an **empty** read
domain (`fun _ => False`), unconditionally disjoint 4-stripe output tiles, and in-bounds writes
`< N` for `0 < N`, valid `i64` Philox seed, and opaque `M.fma .fp32` (zero FP laws). -/

section UniformSamplingRow
open VeriTile.Bench.Repairs.UniformSampling

/-- Exact `toAlgorithm?` non-erasure for `uniform_sampling` (`runtime bitcast` for the scalar
`from_`/`to` `Float32Bits` bitcasts). -/
theorem uniform_sampling_toAlgorithm_err (out_ptr : RegionName) (N : Nat) (seed offset : Int)
    (lower upper : Float32Bits) (BLOCK : Nat) (hBlock : Random.ArangeSizeDomain BLOCK) :
    (runtimeKernel out_ptr N seed offset lower upper BLOCK hBlock).toAlgorithm? =
    Except.error (.requiresComputeSemantics "runtime bitcast") := by
  simp [runtimeKernel, ComputeKernel.toAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeOp.constOpToAlgorithm?,
    ComputeOp.constPayload?, Bind.bind, Except.bind]

/-- Active write footprint of program `pid` in `uniform_sampling`: 4 contiguous stripes of width
`BLK' = Random.i32ArangeSize BLOCK hBlock` clipped by `< N`. -/
def uniformFoot (out_ptr : RegionName) (N BLOCK : Nat) (hBlock : Random.ArangeSizeDomain BLOCK)
    (pid : Nat) : WriteFootprint :=
  let blk := Random.i32ArangeSize BLOCK hBlock
  fun a => a.1 = out_ptr ∧ ∃ k : Fin 4, ∃ j : Fin blk,
    (pid * 4 + k.val) * blk + j.val < N ∧ a.2 = (pid * 4 + k.val) * blk + j.val

/-- Tight per-program read domain of `uniform_sampling`: empty (reads zero memory cells). -/
def uniformReadDom : WriteFootprint := fun _ => False

/-- Wrapper allocation bound for `uniform_sampling` (`out_ptr` extent `N`). -/
def uniformAlloc (out_ptr : RegionName) (N : Nat) : RegionName → Nat :=
  fun r => if r = out_ptr then N else 0

/-- Row 10 (`uniform_sampling`): every written cell lies in `out_ptr` strictly below `N`. -/
theorem uniform_sampling_foot_inBounds (out_ptr : RegionName) (N BLOCK G : Nat)
    (hBlock : Random.ArangeSizeDomain BLOCK) (p : Fin G) (a : MemCellAddr)
    (ha : uniformFoot out_ptr N BLOCK hBlock p.val a) :
    a.2 < uniformAlloc out_ptr N a.1 := by
  rcases ha with ⟨hr, _, _, hlt, ho⟩
  simp only [uniformAlloc, hr, ↓reduceIte, ho]
  exact hlt

private theorem uniform_u32_inRange (n : Nat) (h : n < 2 ^ 32) :
    Random.Direct.WordType.u32.inRange (Int.ofNat n) = Bool.true := by
  simp only [Random.Direct.WordType.inRange, Random.IntegerType.inRange, decide_eq_true_eq]
  exact ⟨Int.natCast_nonneg n, Int.ofNat_lt.mpr h⟩

set_option maxHeartbeats 8000000 in
private theorem uniform_lockstep {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (out_ptr : RegionName) (N : Nat) (seed offset : Int)
    (lower upper : Float32Bits) (BLOCK : Nat) (hBlock : Random.ArangeSizeDomain BLOCK)
    (hN : 0 < N) (hSeed : Random.IntegerType.i64.inRange seed = Bool.true)
    (hFma : (M.fma .fp32).isSome = Bool.true)
    (pid : Nat) (s₁ s₂ : FP.Structural.State α)
    (hAg : FPStateAgreeOn (fun r o => uniformReadDom (r, o)) s₁ s₂)
    (hp1 : s₁.pids 0 = pid) :
    ∃ F₁ F₂,
      FP.Structural.exec M (runtimeKernel out_ptr N seed offset lower upper BLOCK hBlock) s₁ = some F₁ ∧
      FP.Structural.exec M (runtimeKernel out_ptr N seed offset lower upper BLOCK hBlock) s₂ = some F₂ ∧
      (∀ r o, ¬ uniformFoot out_ptr N BLOCK hBlock pid (r, o) → F₁.mem r o = s₁.mem r o) ∧
      (∀ r o, ¬ uniformFoot out_ptr N BLOCK hBlock pid (r, o) → F₂.mem r o = s₂.mem r o) ∧
      ∀ r o, uniformFoot out_ptr N BLOCK hBlock pid (r, o) → F₁.mem r o = F₂.mem r o := by
  have hp2 : s₂.pids 0 = pid := by rw [← hAg.pids, hp1]
  obtain ⟨fFma, hfFma⟩ := Option.isSome_iff_exists.mp hFma
  let blk := Random.i32ArangeSize BLOCK hBlock
  let own : WriteFootprint := uniformFoot out_ptr N BLOCK hBlock pid
  let kBody := (runtimeKernel out_ptr N seed offset lower upper BLOCK hBlock).surfaceBody
  have hNge : 1 ≤ N := hN
  -- Compute exact prefix states (14 statements + Philox block + 4 FMAs + 4 offsets = 23 statements before the 4 stores!)
  -- All 23 statements before the 4 stores are memory-independent and depend only on `s.pids 0 = pid`!
  let fromV : FP.Structural.Values α .real [] := fun _ => M.fp32Bits ⟨BitVec.ofNat 32 lower.bits.toNat⟩
  let toV : FP.Structural.Values α .real [] := fun _ => M.fp32Bits ⟨BitVec.ofNat 32 upper.bits.toNat⟩
  let laneV : FP.Structural.Values α .int [blk] := fun i => Int.ofNat i.1.val
  let i4V : FP.Structural.Values α .int [blk] := fun i => Int.ofNat pid * Int.ofNat blk + Int.ofNat i.1.val
  let c0Base : Nat := (((BitVec.ofInt 64 offset &&& BitVec.ofInt 64 4294967295).toInt) % (2 ^ 32 : Int)).toNat
  let c1Val : Nat := (((BitVec.ofInt 64 (offset >>> (32 : Nat)) &&& BitVec.ofInt 64 4294967295).toInt) % (2 ^ 32 : Int)).toNat
  let c0Vec : FP.Structural.Values α .nat [blk] := fun i => ((Int.ofNat c0Base + Int.ofNat ((i4V i % (2 ^ 32 : Int)).toNat)) % (2 ^ 32 : Int)).toNat
  let zeroVec : FP.Structural.Values α .nat [blk] := fun i => ((Int.ofNat (c0Vec i) * 0) % (2 ^ 32 : Int)).toNat
  -- Verify Philox profile validation holds unconditionally given `hSeed`
  let cfg : Random.Direct.Profile :=
    { seedType := .i64, c0Type := .u32, c1Type := .u32, c2Type := .u32, c3Type := .u32 }
  let plan : Random.Direct.Plan ⟨[blk], [], [blk], [blk]⟩ 10 ⟨[blk], [blk], [blk], [blk]⟩ :=
    Random.Direct.Plan.step Broadcast.scalarR Broadcast.nil.consSame
      (Random.Direct.Plan.step Broadcast.nil.consSame Broadcast.nil.consSame
        (Random.Direct.Plan.step Broadcast.nil.consSame Broadcast.nil.consSame
          (Random.Direct.Plan.step Broadcast.nil.consSame Broadcast.nil.consSame
            (Random.Direct.Plan.step Broadcast.nil.consSame Broadcast.nil.consSame
              (Random.Direct.Plan.step Broadcast.nil.consSame Broadcast.nil.consSame
                (Random.Direct.Plan.step Broadcast.nil.consSame Broadcast.nil.consSame
                  (Random.Direct.Plan.step Broadcast.nil.consSame Broadcast.nil.consSame
                    (Random.Direct.Plan.step Broadcast.nil.consSame Broadcast.nil.consSame
                      (Random.Direct.Plan.step Broadcast.nil.consSame Broadcast.nil.consSame
                        Random.Direct.Plan.done)))))))))
  let pIn : Random.Direct.Inputs ⟨[blk], [], [blk], [blk]⟩ :=
    ⟨fun i => Int.ofNat (c0Vec i), fun _ => Int.ofNat c1Val,
     fun i => Int.ofNat (zeroVec i), fun i => Int.ofNat (zeroVec i)⟩
  have hPValid : cfg.inputsValid seed pIn = Bool.true := by
    simp only [Random.Direct.Profile.inputsValid, cfg, pIn, hSeed, Bool.true_and,
      Bool.and_eq_true, List.all_eq_true]
    refine ⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩
    · intro i _; exact uniform_u32_inRange _ (unsigned_cast_lt 32 _)
    · intro _ _; exact uniform_u32_inRange _ (unsigned_cast_lt 32 _)
    · intro i _; exact uniform_u32_inRange _ (unsigned_cast_lt 32 _)
    · intro i _; exact uniform_u32_inRange _ (unsigned_cast_lt 32 _)
  let rNat (fld : Random.Direct.Field) : FP.Structural.Values α .nat [blk] :=
    match fld with
    | .c0 => fun i => ((Random.Direct.run plan pIn.words (Random.seedKey seed)).at .c0 i).toNat
    | .c1 => fun i => ((Random.Direct.run plan pIn.words (Random.seedKey seed)).at .c1 i).toNat
    | .c2 => fun i => ((Random.Direct.run plan pIn.words (Random.seedKey seed)).at .c2 i).toNat
    | .c3 => fun i => ((Random.Direct.run plan pIn.words (Random.seedKey seed)).at .c3 i).toNat
  have hUnifValid : ∀ fld, Random.Direct.uniformInputsValid (rNat fld) = Bool.true := by
    intro fld
    cases fld <;> simp only [Random.Direct.uniformInputsValid, rNat, List.all_eq_true, decide_eq_true_eq] <;>
      intro i _ <;> exact BitVec.isLt _
  let diffVal : FP.Structural.Values α .real [] := fun _ => M.binary (some .fp32) .real .sub (toV PUnit.unit) (fromV PUnit.unit)
  let rFP (fld : Random.Direct.Field) : FP.Structural.Values α .real [blk] :=
    fun i => fFma (M.fp32Bits ⟨(Random.uniform (BitVec.ofNat 32 (rNat fld i))).bits⟩) (diffVal PUnit.unit) (fromV PUnit.unit)
  let offK (k : Nat) : FP.Structural.Values α .int [blk] := fun i => Int.ofNat ((pid * 4 + k) * blk + i.1.val)
  let preState (s : FP.Structural.State α) : FP.Structural.State α :=
    s |>.setReg "from_" .real [] fromV
      |>.setReg "to" .real [] toV
      |>.setReg "philox_seed" .int [] (fun _ => seed)
      |>.setReg "philox_offset" .int [] (fun _ => offset)
      |>.setReg "BLOCK" .nat [] (fun _ => blk)
      |>.setReg "philox_seed" .int [] (fun _ => seed)
      |>.setReg "philox_offset" .int [] (fun _ => offset)
      |>.setReg "c0" .nat [] (fun _ => c0Base)
      |>.setReg "c1" .nat [] (fun _ => c1Val)
      |>.setReg "pid" .int [] (fun _ => Int.ofNat pid)
      |>.setReg "lane" .int [blk] laneV
      |>.setReg "i4" .int [blk] i4V
      |>.setReg "c0" .nat [blk] c0Vec
      |>.setReg "_O" .nat [blk] zeroVec
      |>.setReg "__veritile_direct_random_0" .int [] (fun _ => seed)
      |>.setReg "__veritile_direct_random_1" .int [blk] (fun i => Int.ofNat (c0Vec i))
      |>.setReg "__veritile_direct_random_2" .int [] (fun _ => Int.ofNat c1Val)
      |>.setReg "__veritile_direct_random_3" .int [blk] (fun i => Int.ofNat (zeroVec i))
      |>.setReg "__veritile_direct_random_4" .int [blk] (fun i => Int.ofNat (zeroVec i))
      |>.setReg "r0" .nat [blk] (rNat .c0)
      |>.setReg "r1" .nat [blk] (rNat .c1)
      |>.setReg "r2" .nat [blk] (rNat .c2)
      |>.setReg "r3" .nat [blk] (rNat .c3)
      |>.setReg "r0" .real [blk] (rFP .c0)
      |>.setReg "r1" .real [blk] (rFP .c1)
      |>.setReg "r2" .real [blk] (rFP .c2)
      |>.setReg "r3" .real [blk] (rFP .c3)
      |>.setReg "off_0" .int [blk] (offK 0)
      |>.setReg "off_1" .int [blk] (offK 1)
      |>.setReg "off_2" .int [blk] (offK 2)
      |>.setReg "off_3" .int [blk] (offK 3)
  have hPre23 : ∀ (s : FP.Structural.State α), s.pids 0 = pid →
      FP.Structural.run M (kBody.take 23) s = some (preState s) := by
    intro s hp
    change FP.Structural.run M [_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _] s = some (preState s)
    -- 0..6: from_, to, philox_seed, philox_offset, BLOCK, philox_seed, philox_offset
    rw [fp_run_cons_some (fp_step_assign_some (v := fromV) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, fromV]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := toV) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, toV]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := fun _ => seed) (by simp [FP.Structural.evalExpr, FP.Structural.evalOp]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := fun _ => offset) (by simp [FP.Structural.evalExpr, FP.Structural.evalOp]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := fun _ => blk) (by simp [FP.Structural.evalExpr, FP.Structural.evalOp, blk]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := fun _ => seed) (by simp [FP.Structural.evalExpr, FP.Structural.evalOp]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := fun _ => offset) (by simp [FP.Structural.evalExpr, FP.Structural.evalOp]))]
    -- 7..8: c0, c1
    rw [fp_run_cons_some (fp_step_assign_some (v := fun _ => c0Base) (by
      rw [FP.Structural.evalExpr, FP.Structural.eval_intToUnsigned, FP.Structural.eval_intBitAnd]
      simp only [FP.Structural.evalOp, FP.Structural.State.setReg_same, Broadcast.leftIndex, Broadcast.rightIndex,
        bind, pure, Option.bind_some, Option.some.injEq]; funext _; rfl))]
    rw [fp_run_cons_some (fp_step_assign_some (v := fun _ => c1Val) (by
      rw [FP.Structural.evalExpr, FP.Structural.eval_intToUnsigned, FP.Structural.eval_intBitAnd,
        FP.Structural.eval_intShiftRight]
      simp only [FP.Structural.evalOp, FP.Structural.State.setReg_same,
        FP.Structural.State.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : "philox_offset" ≠ "c0"),
        Broadcast.leftIndex, Broadcast.rightIndex, bind, pure, Option.bind_some, Option.some.injEq]
      funext _; rfl))]
    -- 9..13: pid, lane, i4, c0, _O
    rw [fp_run_cons_some (fp_step_assign_some (v := fun _ => Int.ofNat pid) (by simp [FP.Structural.evalExpr, FP.Structural.evalOp, hp]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := laneV) (by simp [FP.Structural.evalExpr, FP.Structural.evalOp, laneV, blk]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := i4V) (by
      simp only [FP.Structural.evalExpr, FP.Structural.evalOp, FP.Structural.State.setReg_same,
        FP.Structural.State.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : "pid" ≠ "lane"),
        FP.Structural.State.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : "BLOCK" ≠ "lane"),
        FP.Structural.State.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : "BLOCK" ≠ "pid"),
        FP.Structural.State.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : "BLOCK" ≠ "c1"),
        FP.Structural.State.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : "BLOCK" ≠ "c0"),
        FP.Structural.State.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : "BLOCK" ≠ "philox_offset"),
        FP.Structural.State.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : "BLOCK" ≠ "philox_seed"),
        bind, pure, Option.bind_some, Option.some.injEq, blk]
      funext i; rfl))]
    rw [fp_run_cons_some (fp_step_assign_some (v := c0Vec) (by
      rw [FP.Structural.evalExpr, FP.Structural.eval_intToUnsigned]
      simp [FP.Structural.evalOp, FP.Structural.bop, FP.Structural.numeric,
        FP.Structural.integralMod, Broadcast.leftIndex, Broadcast.rightIndex, c0Vec, blk]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := zeroVec) (by
      rw [FP.Structural.evalExpr, FP.Structural.eval_intToUnsigned]
      simp [FP.Structural.evalOp, FP.Structural.bop, FP.Structural.numeric,
        FP.Structural.integralMod, Broadcast.leftIndex, Broadcast.rightIndex, zeroVec, blk]))]
    -- 14: Philox ifThen(true) block
    rw [fp_run_cons_some (by
      simp only [FP.Structural.step, FP.Structural.evalOp, bind, Option.bind_some, ↓reduceIte]
      rw [fp_run_cons_some (fp_step_assign_some (v := fun _ => seed) (by simp [FP.Structural.evalExpr, FP.Structural.evalOp]))]
      rw [fp_run_cons_some (fp_step_assign_some (v := fun i => Int.ofNat (c0Vec i)) (by simp [FP.Structural.evalExpr, FP.Structural.evalOp, blk]))]
      rw [fp_run_cons_some (fp_step_assign_some (v := fun _ => Int.ofNat c1Val) (by simp [FP.Structural.evalExpr, FP.Structural.evalOp]))]
      rw [fp_run_cons_some (fp_step_assign_some (v := fun i => Int.ofNat (zeroVec i)) (by simp [FP.Structural.evalExpr, FP.Structural.evalOp, blk]))]
      rw [fp_run_cons_some (fp_step_assign_some (v := fun i => Int.ofNat (zeroVec i)) (by simp [FP.Structural.evalExpr, FP.Structural.evalOp, blk]))]
      rw [fp_run_cons_some (fp_step_assign_some (v := rNat .c0) (by
        simp [FP.Structural.evalExpr, FP.Structural.evalOp, blk]
        change Random.Direct.evalField cfg plan .c0 seed pIn = some (rNat .c0)
        simp [Random.Direct.evalField, hPValid, rNat]; rfl))]
      rw [fp_run_cons_some (fp_step_assign_some (v := rNat .c1) (by
        simp [FP.Structural.evalExpr, FP.Structural.evalOp, blk]
        change Random.Direct.evalField cfg plan .c1 seed pIn = some (rNat .c1)
        simp [Random.Direct.evalField, hPValid, rNat]; rfl))]
      rw [fp_run_cons_some (fp_step_assign_some (v := rNat .c2) (by
        simp [FP.Structural.evalExpr, FP.Structural.evalOp, blk]
        change Random.Direct.evalField cfg plan .c2 seed pIn = some (rNat .c2)
        simp [Random.Direct.evalField, hPValid, rNat]; rfl))]
      rw [fp_run_cons_some (fp_step_assign_some (v := rNat .c3) (by
        simp [FP.Structural.evalExpr, FP.Structural.evalOp, blk]
        change Random.Direct.evalField cfg plan .c3 seed pIn = some (rNat .c3)
        simp [Random.Direct.evalField, hPValid, rNat]; rfl))]
      exact fp_run_nil_some _)]
    -- 15..18: 4 FMAs (`r0..r3`)
    rw [fp_run_cons_some (fp_step_assign_some (v := rFP .c0) (by
      simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, hfFma,
        hUnifValid .c0, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex,
        Broadcast.rightIndex, diffVal, rFP, blk]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := rFP .c1) (by
      simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, hfFma,
        hUnifValid .c1, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex,
        Broadcast.rightIndex, diffVal, rFP, blk]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := rFP .c2) (by
      simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, hfFma,
        hUnifValid .c2, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex,
        Broadcast.rightIndex, diffVal, rFP, blk]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := rFP .c3) (by
      simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, hfFma,
        hUnifValid .c3, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex,
        Broadcast.rightIndex, diffVal, rFP, blk]))]
    -- 19..22: off_0..off_3
    rw [fp_run_cons_some (fp_step_assign_some (v := offK 0) (by
      simp [FP.Structural.evalExpr, FP.Structural.evalOp, blk]
      funext i; dsimp only [FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, laneV, offK, blk]
      simp only [Int.ofNat_eq_natCast]; push_cast; ring))]
    rw [fp_run_cons_some (fp_step_assign_some (v := offK 1) (by
      simp [FP.Structural.evalExpr, FP.Structural.evalOp, blk]
      funext i; dsimp only [FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, offK, blk]
      simp only [Int.ofNat_eq_natCast]; push_cast; ring))]
    rw [fp_run_cons_some (fp_step_assign_some (v := offK 2) (by
      simp [FP.Structural.evalExpr, FP.Structural.evalOp, blk]
      funext i; dsimp only [FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, offK, blk]
      simp only [Int.ofNat_eq_natCast]; push_cast; ring))]
    rw [fp_run_cons_some (fp_step_assign_some (v := offK 3) (by
      simp [FP.Structural.evalExpr, FP.Structural.evalOp, blk]
      funext i; dsimp only [FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, offK, blk]
      simp only [Int.ofNat_eq_natCast]; push_cast; ring))]
    exact fp_run_nil_some (preState s)
  -- Helper for each of the 4 clamped masked stores (`k = 0..3`)
  have hStoreK : ∀ (k : Fin 4) (offNm rNm : RegName) (fld : Random.Direct.Field)
      (Q : RegionName → Nat → Prop) (u₁ u₂ : FP.Structural.State α),
      FPStateAgreeOn Q u₁ u₂ →
      u₁.regs .int [blk] offNm = some (offK k.val) →
      u₁.regs .real [blk] rNm = some (rFP fld) →
      ∃ v₁ v₂,
        FP.Structural.step M
          (.store .real [blk]
            (.region out_ptr
              (.castIntToNat
                (.where
                  (.lt .int .scalarR (.ref .int [blk] offNm)
                    (.castNatToInt ((Op.ge .nat .nil (.constNat N) (.constNat 1)).natRequire (.sub .nat .nil (.constNat N) (.constNat 1)))))
                  (.ref .int [blk] offNm)
                  (.broadcast (.castNatToInt ((Op.ge .nat .nil (.constNat N) (.constNat 1)).natRequire (.sub .nat .nil (.constNat N) (.constNat 1)))) [blk]))))
            (.compute (.alg .fp32 (.ref .real [blk] rNm)))
            (.mask (.lt .int .scalarR (.ref .int [blk] offNm) (.castNatToInt (.constNat N))))) u₁ = some v₁ ∧
        FP.Structural.step M
          (.store .real [blk]
            (.region out_ptr
              (.castIntToNat
                (.where
                  (.lt .int .scalarR (.ref .int [blk] offNm)
                    (.castNatToInt ((Op.ge .nat .nil (.constNat N) (.constNat 1)).natRequire (.sub .nat .nil (.constNat N) (.constNat 1)))))
                  (.ref .int [blk] offNm)
                  (.broadcast (.castNatToInt ((Op.ge .nat .nil (.constNat N) (.constNat 1)).natRequire (.sub .nat .nil (.constNat N) (.constNat 1)))) [blk]))))
            (.compute (.alg .fp32 (.ref .real [blk] rNm)))
            (.mask (.lt .int .scalarR (.ref .int [blk] offNm) (.castNatToInt (.constNat N))))) u₂ = some v₂ ∧
        (∀ r o, ¬ own (r, o) → v₁.mem r o = u₁.mem r o) ∧
        (∀ r o, ¬ own (r, o) → v₂.mem r o = u₂.mem r o) ∧
        v₁.regs = u₁.regs ∧
        FPStateAgreeOn (fun r o => Q r o ∨
          (r = out_ptr ∧ ∃ j : Fin blk, (pid * 4 + k.val) * blk + j.val < N ∧
            o = (pid * 4 + k.val) * blk + j.val)) v₁ v₂ := by
    intro k offNm rNm fld Q u₁ u₂ hAgU hoff hr
    let ov : FP.Structural.Values α .nat [blk] := fun i =>
      if (pid * 4 + k.val) * blk + i.1.val < N - 1 then (pid * 4 + k.val) * blk + i.1.val else N - 1
    let mv : FP.Structural.Values α .bool [blk] := fun i => decide ((pid * 4 + k.val) * blk + i.1.val < N)
    have hOffEval : ∀ s : FP.Structural.State α, s.regs .int [blk] offNm = some (offK k.val) →
        FP.Structural.evalOp M none
          (.castIntToNat (.where (.lt .int .scalarR (.ref .int [blk] offNm)
            (.castNatToInt ((Op.ge .nat .nil (.constNat N) (.constNat 1)).natRequire (.sub .nat .nil (.constNat N) (.constNat 1)))))
            (.ref .int [blk] offNm)
            (.broadcast (.castNatToInt ((Op.ge .nat .nil (.constNat N) (.constNat 1)).natRequire (.sub .nat .nil (.constNat N) (.constNat 1)))) [blk]))) s = some ov := by
      intro s ho
      simp only [FP.Structural.evalOp, ho, FP.Structural.numericLe, FP.Structural.natLe,
        FP.Structural.numericLt, FP.Structural.numeric, FP.Structural.bop, Broadcast.leftIndex,
        Broadcast.rightIndex, TileShape.allIndices, List.all_cons, List.all_nil, Bool.and_true,
        decide_eq_true_eq, hNge, ↓reduceIte, bind, pure, Option.bind_some, Option.some.injEq]
      funext i; dsimp only [offK, ov]
      simp only [Int.ofNat_eq_natCast, Nat.cast_lt]
      split <;> simp only [Int.toNat_natCast]
    have hMaskEval : ∀ s : FP.Structural.State α, s.regs .int [blk] offNm = some (offK k.val) →
        FP.Structural.evalOp M none (.lt .int .scalarR (.ref .int [blk] offNm) (.castNatToInt (.constNat N))) s = some mv := by
      intro s ho
      simp only [FP.Structural.evalOp, ho, FP.Structural.numericLt,
        bind, pure, Option.bind_some, Option.some.injEq]
      funext i; dsimp only [FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, offK, mv]
      exact decide_eq_decide.mpr Int.ofNat_lt
    have hOvEq : ∀ i : TileIndex [blk], mv i = Bool.true → ov i = (pid * 4 + k.val) * blk + i.1.val := by
      intro i hi
      have hlt : (pid * 4 + k.val) * blk + i.1.val < N := by simpa [mv, decide_eq_true_eq] using hi
      dsimp only [ov]
      by_cases h1 : (pid * 4 + k.val) * blk + i.1.val < N - 1
      · rw [if_pos h1]
      · rw [if_neg h1]; exact (Nat.le_antisymm (Nat.le_sub_one_of_lt hlt) (Nat.not_lt.mp h1)).symm
    obtain ⟨v₁, v₂, hS1, hS2, hW1, hW2, hRegsV, hAgV⟩ := fp_store_region_mask_agree (M := M)
      (dt := .real) (sh := [blk]) (reg := out_ptr)
      (val := .compute (.alg .fp32 (.ref .real [blk] rNm)))
      (m := .lt .int .scalarR (.ref .int [blk] offNm) (.castNatToInt (.constNat N)))
      (ov := ov) (vv := rFP fld) (mv := mv) (own := own) hAgU
      (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, hr])
      (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, ← hAgU.regs, hr])
      (hOffEval u₁ hoff) (hOffEval u₂ (by rw [← hAgU.regs]; exact hoff))
      (hMaskEval u₁ hoff) (hMaskEval u₂ (by rw [← hAgU.regs]; exact hoff))
      (fun i hi => by
        have hlt : (pid * 4 + k.val) * blk + i.1.val < N := by simpa [mv, decide_eq_true_eq] using hi
        exact ⟨rfl, k, i.1, hlt, hOvEq i hi⟩)
    refine ⟨v₁, v₂, hS1, hS2, hW1, hW2, hRegsV, hAgV.mono fun r o h => ?_⟩
    rcases h with hQ | ⟨hr, j, hlt, ho⟩
    · exact Or.inl hQ
    · refine Or.inr ⟨(j, PUnit.unit), by simpa [mv, decide_eq_true_eq] using hlt, hr.symm, ?_⟩
      rw [hOvEq (j, PUnit.unit) (by simpa [mv, decide_eq_true_eq] using hlt)]; exact ho.symm
  have hAgPre : FPStateAgreeOn (fun r o => uniformReadDom (r, o)) (preState s₁) (preState s₂) := by
    dsimp only [preState]
    exact hAg
      |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
      |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
      |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
      |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
      |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
      |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
      |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
      |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
  obtain ⟨u0₁, u0₂, hs0₁, hs0₂, hw0₁, hw0₂, hr0, hAg0⟩ :=
    hStoreK ⟨0, by decide⟩ "off_0" "r0" .c0 _ (preState s₁) (preState s₂) hAgPre (by simp [preState]) (by simp [preState])
  obtain ⟨u1₁, u1₂, hs1₁, hs1₂, hw1₁, hw1₂, hr1, hAg1⟩ :=
    hStoreK ⟨1, by decide⟩ "off_1" "r1" .c1 _ u0₁ u0₂ hAg0 (by rw [hr0]; simp [preState]) (by rw [hr0]; simp [preState])
  obtain ⟨u2₁, u2₂, hs2₁, hs2₂, hw2₁, hw2₂, hr2, hAg2⟩ :=
    hStoreK ⟨2, by decide⟩ "off_2" "r2" .c2 _ u1₁ u1₂ hAg1 (by rw [hr1, hr0]; simp [preState]) (by rw [hr1, hr0]; simp [preState])
  obtain ⟨F₁, F₂, hs3₁, hs3₂, hw3₁, hw3₂, _, hAgF⟩ :=
    hStoreK ⟨3, by decide⟩ "off_3" "r3" .c3 _ u2₁ u2₂ hAg2 (by rw [hr2, hr1, hr0]; simp [preState]) (by rw [hr2, hr1, hr0]; simp [preState])
  have hTail1 : FP.Structural.run M (kBody.drop 23) (preState s₁) = some F₁ := by
    change FP.Structural.run M [_, _, _, _] (preState s₁) = some F₁
    exact fp_run_cons_of hs0₁ (fp_run_cons_of hs1₁ (fp_run_cons_of hs2₁ (fp_run_cons_of hs3₁ (fp_run_nil_some F₁))))
  have hTail2 : FP.Structural.run M (kBody.drop 23) (preState s₂) = some F₂ := by
    change FP.Structural.run M [_, _, _, _] (preState s₂) = some F₂
    exact fp_run_cons_of hs0₂ (fp_run_cons_of hs1₂ (fp_run_cons_of hs2₂ (fp_run_cons_of hs3₂ (fp_run_nil_some F₂))))
  have hSplit : kBody = kBody.take 23 ++ kBody.drop 23 := (List.take_append_drop 23 kBody).symm
  refine ⟨F₁, F₂,
    by change FP.Structural.run M kBody s₁ = some F₁; rw [hSplit]; exact fp_run_append_some (hPre23 s₁ hp1) hTail1,
    by change FP.Structural.run M kBody s₂ = some F₂; rw [hSplit]; exact fp_run_append_some (hPre23 s₂ hp2) hTail2,
    fun r o hnot => by rw [hw3₁ r o hnot, hw2₁ r o hnot, hw1₁ r o hnot, hw0₁ r o hnot]; rfl,
    fun r o hnot => by rw [hw3₂ r o hnot, hw2₂ r o hnot, hw1₂ r o hnot, hw0₂ r o hnot]; rfl,
    fun r o ⟨hr, k, j, hlt, ho⟩ => by
      fin_cases k
      · exact hAgF.mem (Or.inl (Or.inl (Or.inl (Or.inr ⟨hr, j, hlt, ho⟩))))
      · exact hAgF.mem (Or.inl (Or.inl (Or.inr ⟨hr, j, hlt, ho⟩)))
      · exact hAgF.mem (Or.inl (Or.inr ⟨hr, j, hlt, ho⟩))
      · exact hAgF.mem (Or.inr ⟨hr, j, hlt, ho⟩)⟩

/-- Row 10 (`uniform_sampling`): opaque-FP whole-grid structural contract on `runtimeKernel`
with empty read domain, unconditionally disjoint 4-stripe write footprints, and `< N` write bounds
under `0 < N`, valid `i64` Philox seed, and opaque `M.fma .fp32` (zero FP laws). -/
theorem uniform_sampling_structural {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (out_ptr : RegionName) (N : Nat) (seed offset : Int)
    (lower upper : Float32Bits) (BLOCK G : Nat) (hBlock : Random.ArangeSizeDomain BLOCK)
    (hN : 0 < N) (hSeed : Random.IntegerType.i64.inRange seed = Bool.true)
    (hFma : (M.fma .fp32).isSome = Bool.true) (s : FP.Structural.State α) :
    GridStructuralFP M (runtimeKernel out_ptr N seed offset lower upper BLOCK hBlock) G
      (fun p => uniformFoot out_ptr N BLOCK hBlock p.val)
      (fun _ => uniformReadDom)
      (uniformAlloc out_ptr N) s := by
  refine GridStructuralFP.ofProgram
    (fp_grid1D_ofLockstep fun p s₁ s₂ hAg hp _ =>
      uniform_lockstep M out_ptr N seed offset lower upper BLOCK hBlock hN hSeed hFma p.val s₁ s₂ hAg hp)
    (fun p₁ p₂ hne ⟨r, o⟩ ⟨_, k₁, j₁, _, ho₁⟩ ⟨_, k₂, j₂, _, ho₂⟩ => by
      have ⟨hstripe, _⟩ := stride2_inj j₁.isLt j₂.isLt (ho₁.symm.trans ho₂)
      have ⟨hp, _⟩ := stride2_inj k₁.isLt k₂.isLt hstripe
      exact hne (Fin.ext hp))
    (fun p a ha => uniform_sampling_foot_inBounds out_ptr N BLOCK G hBlock p a ha)

/-- Corollary for `UniformSampling.kernel` (definitionally `runtimeKernel`). -/
theorem uniform_sampling_kernel_structural {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (out_ptr : RegionName) (N : Nat) (seed offset : Int)
    (lower upper : Float32Bits) (BLOCK G : Nat) (hBlock : Random.ArangeSizeDomain BLOCK)
    (hN : 0 < N) (hSeed : Random.IntegerType.i64.inRange seed = Bool.true)
    (hFma : (M.fma .fp32).isSome = Bool.true) (s : FP.Structural.State α) :
    GridStructuralFP M (kernel out_ptr N seed offset lower upper BLOCK hBlock) G
      (fun p => uniformFoot out_ptr N BLOCK hBlock p.val)
      (fun _ => uniformReadDom)
      (uniformAlloc out_ptr N) s :=
  uniform_sampling_structural M out_ptr N seed offset lower upper BLOCK G hBlock hN hSeed hFma s

end UniformSamplingRow

/-! ## Section 10 — Row 6: `kv_cache_filling`

Covers ALL THREE original quantization policy kernels in `bench/tritonbench_g/kv_cache_filling/Kernels.lean`:
- Policy 0 (`original0Kernel`): `toAlgorithm? = Except.ok` + `GridStructuralIndirect` on
  `Kernel.GridLaunchedOrdinary`.
- Policy 8 (`original8Kernel`): `toAlgorithm? = Except.ok` + `GridStructuralIndirectFP` on
  `FP.Structural.OrdinaryRun` under `KvQuantBackend M BK BV` (zero FP laws).
- Policy 4 (`original4Kernel`): `toAlgorithm? = Except.ok` + `GridStructuralIndirectFP` on
  `FP.Structural.OrdinaryRun` under `KvQuantBackend M BK BV` (zero FP laws).

Cross-program write disjointness is derived arithmetically from the wrapper-enforced distinct
destination-slot metadata predicate (`KvCacheValidMeta0` / `KvCacheValidMetaFP`), matching
`kv_cache_filling.py`'s runtime validation (`two active tokens share a cache destination`).
Balanced binary `Or` trees are used over all 4 write regions and all 4 read regions. -/

section KvCacheFillingRow
open VeriTile.Bench.Repairs.KvCacheFilling

/-- Exact `toAlgorithm?` projection for `kv_cache_filling` policy 0 (`original0Kernel`). -/
theorem kv_cache_filling_p0_toAlgorithm_ok (K V KC VC KSZ VSZ SRC DST : RegionName)
    (DK DV CK CV BK BV : Nat) :
    (original0Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV).toAlgorithm? =
    Except.ok (original0Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV).toAlgKernel := by
  dsimp [original0Kernel]

/-- Exact `toAlgorithm?` projection for `kv_cache_filling` policy 8 (`original8Kernel`). -/
theorem kv_cache_filling_p8_toAlgorithm_ok (K V KC VC KSZ VSZ SRC DST : RegionName)
    (DK DV CK CV BK BV : Nat) :
    (original8Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV).toAlgorithm? =
    Except.ok (original8Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV).toAlgKernel := by
  dsimp [original8Kernel]

/-- Exact `toAlgorithm?` projection for `kv_cache_filling` policy 4 (`original4Kernel`). -/
theorem kv_cache_filling_p4_toAlgorithm_ok (K V KC VC KSZ VSZ SRC DST : RegionName)
    (DK DV CK CV BK BV : Nat) :
    (original4Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV).toAlgorithm? =
    Except.ok (original4Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV).toAlgKernel := by
  dsimp [original4Kernel]

/-! ### Policy 0 (`original0Kernel`, `GridStructuralIndirect` on `Kernel.GridLaunchedOrdinary`) -/

/-- Signed integer slot read directly from an algorithm-level memory `m` at `(reg, job)`. -/
def kvReadInt0 (m : RegionName → Nat → MemCell) (reg : RegionName) (job : Nat) : Int :=
  ((m reg job).readAs .int).getD 0

/-- Wrapper-enforced metadata validity for `kv_cache_filling` policy 0:
distinct output buffers `KC ≠ VC`, non-negative `SRC`/`DST` slot indices, `< totalSlots`
destination slots, and injective `DST` across active jobs `p₁ ≠ p₂ : Fin G`. -/
structure KvCacheValidMeta0 (SRC DST KC VC : RegionName) (G totalSlots : Nat)
    (m : RegionName → Nat → MemCell) : Prop where
  hDistinct : KC ≠ VC
  hSrcNonneg : ∀ p : Fin G, 0 ≤ kvReadInt0 m SRC p.val
  hDstNonneg : ∀ p : Fin G, 0 ≤ kvReadInt0 m DST p.val
  hDstLt : ∀ p : Fin G, (kvReadInt0 m DST p.val).toNat < totalSlots
  hDstInj : ∀ p₁ p₂ : Fin G, p₁ ≠ p₂ → (kvReadInt0 m DST p₁.val).toNat ≠ (kvReadInt0 m DST p₂.val).toNat

/-- Data-dependent write footprint of job `pid` in `kv_cache_filling` policy 0. -/
def kvP0Foot (DST KC VC : RegionName) (DK DV BK BV : Nat)
    (m : RegionName → Nat → MemCell) (pid : Nat) : WriteFootprint :=
  let dstZ := kvReadInt0 m DST pid
  fun a =>
    (a.1 = KC ∧ ∃ j : Fin BK, j.val < DK ∧ a.2 = (dstZ * (DK : Int) + (j.val : Int)).toNat) ∨
    (a.1 = VC ∧ ∃ j : Fin BV, j.val < DV ∧ a.2 = (dstZ * (DV : Int) + (j.val : Int)).toNat)

/-- Tight per-job read domain of `kv_cache_filling` policy 0 (balanced binary `Or` tree over
`SRC`, `DST`, `K`, `V`). -/
def kvP0ReadDom (SRC DST K V : RegionName) (DK DV BK BV : Nat)
    (m : RegionName → Nat → MemCell) (pid : Nat) : WriteFootprint :=
  let srcZ := kvReadInt0 m SRC pid
  fun a =>
    ((a.1 = SRC ∧ a.2 = pid) ∨ (a.1 = DST ∧ a.2 = pid)) ∨
    ((a.1 = K ∧ ∃ j : Fin BK, j.val < DK ∧ a.2 = (srcZ * (DK : Int) + (j.val : Int)).toNat) ∨
     (a.1 = V ∧ ∃ j : Fin BV, j.val < DV ∧ a.2 = (srcZ * (DV : Int) + (j.val : Int)).toNat))

/-- Wrapper allocation extents for `kv_cache_filling` policy 0 (`KC : [totalSlots, DK]`,
`VC : [totalSlots, DV]`). -/
def kvP0Alloc (KC VC : RegionName) (totalSlots DK DV : Nat) : RegionName → Nat :=
  fun r => if r = KC then totalSlots * DK else if r = VC then totalSlots * DV else 0

private theorem int_mul_add_toNat_of_nonneg {z : Int} (hz : 0 ≤ z) (D j : Nat) :
    (z * (D : Int) + (j : Int)).toNat = z.toNat * D + j := by
  have hEq : Int.ofNat z.toNat = z := Int.toNat_of_nonneg hz
  rw [← hEq]; simp only [Int.ofNat_eq_natCast]; rw [← Nat.cast_mul, ← Nat.cast_add]; rfl

/-- Row 6 (`kv_cache_filling` policy 0): every written cell lies strictly below `totalSlots * DK`
(in `KC`) or `totalSlots * DV` (in `VC`). -/
theorem kv_cache_filling_p0_foot_inBounds (SRC DST KC VC : RegionName)
    (DK DV BK BV G totalSlots : Nat) (m : RegionName → Nat → MemCell)
    (hMeta : KvCacheValidMeta0 SRC DST KC VC G totalSlots m)
    (idx : GridIndex ⟨[G]⟩) (a : MemCellAddr)
    (ha : kvP0Foot DST KC VC DK DV BK BV m (idx.toPids 0) a) :
    a.2 < kvP0Alloc KC VC totalSlots DK DV a.1 := by
  have hp : idx.toPids 0 < G := grid1_pid0_lt idx
  have hdstNn := hMeta.hDstNonneg ⟨idx.toPids 0, hp⟩
  have hdst := hMeta.hDstLt ⟨idx.toPids 0, hp⟩
  rcases ha with ⟨hr, j, hlt, ho⟩ | ⟨hr, j, hlt, ho⟩
  · simp only [kvP0Alloc, hr, ↓reduceIte, ho, int_mul_add_toNat_of_nonneg hdstNn]
    exact linear2_lt hdst hlt (Nat.le_refl _)
  · have hne : VC ≠ KC := hMeta.hDistinct.symm
    simp only [kvP0Alloc, hr, hne, ↓reduceIte, ho, int_mul_add_toNat_of_nonneg hdstNn]
    exact linear2_lt hdst hlt (Nat.le_refl _)

private theorem kvP0_lockstep (K V KC VC KSZ VSZ SRC DST : RegionName)
    (DK DV CK CV BK BV : Nat) (hDK : DK ≤ CK) (hDV : DV ≤ CV)
    (pid : Nat) (s₁ s₂ : BlockState)
    (hAg : s₁.AgreeOn (fun r o => kvP0ReadDom SRC DST K V DK DV BK BV s₁.mem pid (r, o)) s₂)
    (hp1 : s₁.pids 0 = pid) :
    ∃ F₁ F₂,
      exec (original0Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV).toAlgKernel s₁ = some F₁ ∧
      exec (original0Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV).toAlgKernel s₂ = some F₂ ∧
      BlockState.WriteWithin (kvP0Foot DST KC VC DK DV BK BV s₁.mem pid) s₁ F₁ ∧
      BlockState.WriteWithin (kvP0Foot DST KC VC DK DV BK BV s₁.mem pid) s₂ F₂ ∧
      ∀ r o, kvP0Foot DST KC VC DK DV BK BV s₁.mem pid (r, o) → F₁.mem r o = F₂.mem r o := by
  have hp2 : s₂.pids 0 = pid := by rw [← hAg.pids, hp1]
  let P : RegionName → Nat → Prop := fun r o => kvP0ReadDom SRC DST K V DK DV BK BV s₁.mem pid (r, o)
  let own : WriteFootprint := kvP0Foot DST KC VC DK DV BK BV s₁.mem pid
  let srcZ : Int := kvReadInt0 s₁.mem SRC pid
  let dstZ : Int := kvReadInt0 s₁.mem DST pid
  let ikV : Tile .int [BK] := ⟨fun i => Int.ofNat i.1.val⟩
  let ivV : Tile .int [BV] := ⟨fun i => Int.ofNat i.1.val⟩
  let sikV : Tile .int [BK] := ⟨fun i => if i.1.val < CK then Int.ofNat i.1.val else 0⟩
  let sivV : Tile .int [BV] := ⟨fun i => if i.1.val < CV then Int.ofNat i.1.val else 0⟩
  have hSrcMem : s₁.mem SRC pid = s₂.mem SRC pid := hAg.mem (Or.inl (Or.inl ⟨rfl, rfl⟩))
  have hDstMem : s₁.mem DST pid = s₂.mem DST pid := hAg.mem (Or.inl (Or.inr ⟨rfl, rfl⟩))
  have hReadSrc : ∀ s : BlockState, s.mem SRC pid = s₁.mem SRC pid → s.readMemValue .int SRC pid = srcZ := by
    intro s hm
    simp only [BlockState.readMemValue, BlockState.readMemTyped, hm, srcZ, kvReadInt0]
    cases (s₁.mem SRC pid).readAs .int <;> rfl
  have hReadDst : ∀ s : BlockState, s.mem DST pid = s₁.mem DST pid → s.readMemValue .int DST pid = dstZ := by
    intro s hm
    simp only [BlockState.readMemValue, BlockState.readMemTyped, hm, dstZ, kvReadInt0]
    cases (s₁.mem DST pid).readAs .int <;> rfl
  let prep (s : BlockState) : BlockState :=
    s |>.setReg "job" .int [] (Tile.scalar (Int.ofNat pid))
      |>.setReg "src" .int [] (Tile.scalar srcZ)
      |>.setReg "dst" .int [] (Tile.scalar dstZ)
      |>.setReg "ik" .int [BK] ikV
      |>.setReg "iv" .int [BV] ivV
      |>.setReg "safe_ik" .int [BK] sikV
      |>.setReg "safe_iv" .int [BV] sivV
  have hAgP : (prep s₁).AgreeOn P (prep s₂) :=
    hAg |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
        |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
  have hPre7 : ∀ s : BlockState, s.pids 0 = pid →
      s.mem SRC pid = s₁.mem SRC pid → s.mem DST pid = s₁.mem DST pid →
      stepStmts ((original0Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV).toAlgKernel.body.take 7) s = some (prep s) := by
    intro s hp hmS hmD
    change stepStmts [_, _, _, _, _, _, _] s = some (prep s)
    rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar (Int.ofNat pid)) (by simp [evalOp, hp]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar srcZ) (by
      simp only [evalOp, BlockState.setReg_same, Bind.bind, Option.bind, pure, Pure.pure, Option.some.injEq]
      apply tile_ext; intro _; exact hReadSrc s hmS))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := Tile.scalar dstZ) (by
      have hj : ((s.setReg "job" .int [] (Tile.scalar (Int.ofNat pid))).setReg "src" .int [] (Tile.scalar srcZ)).regs .int [] "job" =
          some (Tile.scalar (Int.ofNat pid)) := by simp
      simp only [evalOp, hj, Bind.bind, Option.bind, pure, Pure.pure, Option.some.injEq]
      apply tile_ext; intro _; exact hReadDst s hmD))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := ikV) (by simp [evalOp]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := ivV) (by simp [evalOp]; rfl))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := sikV) (by
      simp [evalOp, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, ikV]
      apply tile_ext; intro i; simp [Tile.select, sikV]))]
    rw [stepStmts_cons_some (stepStmt_assign_some (v := sivV) (by
      simp [evalOp, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, ivV]
      apply tile_ext; intro i; simp [Tile.select, sivV]))]
    exact stepStmts_nil_some (prep s)
  let mkK : Tile .bool [BK] := ⟨fun i => decide (i.1.val < DK)⟩
  let mkV : Tile .bool [BV] := ⟨fun i => decide (i.1.val < DV)⟩
  let kOffV : Tile .nat [BK] := ⟨fun i => (srcZ * (DK : Int) + if i.1.val < CK then (i.1.val : Int) else 0).toNat⟩
  let vOffV : Tile .nat [BV] := ⟨fun i => (srcZ * (DV : Int) + if i.1.val < CV then (i.1.val : Int) else 0).toNat⟩
  let kcOffV : Tile .nat [BK] := ⟨fun i => (dstZ * (DK : Int) + if i.1.val < CK then (i.1.val : Int) else 0).toNat⟩
  let vcOffV : Tile .nat [BV] := ⟨fun i => (dstZ * (DV : Int) + if i.1.val < CV then (i.1.val : Int) else 0).toNat⟩
  have hOffEval : ∀ {n : Nat} (regNm safeNm : RegName) (slotZ : Int) (D C : Nat)
      (sv : Tile .int [n]) (s : BlockState),
      sv = ⟨fun i => if i.1.val < C then Int.ofNat i.1.val else 0⟩ →
      s.regs .int [] regNm = some (Tile.scalar slotZ) →
      s.regs .int [n] safeNm = some sv →
      evalOp (.castIntToNat (.add .int .scalarL
        (.mul .int .nil (.ref .int [] regNm) (.castNatToInt (.constNat D)))
        (.ref .int [n] safeNm))) s =
      some ⟨fun i => (slotZ * (D : Int) + if i.1.val < C then (i.1.val : Int) else 0).toNat⟩ := by
    intro n regNm safeNm slotZ D C sv s hsv hr1 hr2
    simp only [evalOp, hr1, hr2, Bind.bind, Option.bind, pure, Pure.pure, Tile.bop,
      NumericDType.add, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, Option.some.injEq]
    apply tile_ext; intro i; rw [hsv]; dsimp only
    split <;> simp [Int.ofNat_eq_natCast]
  obtain ⟨vk, hLk1, hLk2⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [BK]) (r := K)
    (m := .lt .int .scalarR (.ref .int [BK] "ik") (.castNatToInt (.constNat DK)))
    (oth := .broadcast (.const 0.0) [BK])
    (ov := kOffV) (mv := mkK) (othv := ⟨fun _ => some 0.0⟩) (pad := .zero)
    (hOffEval "src" "safe_ik" srcZ DK CK sikV (prep s₁) rfl (by simp [prep]) (by simp [prep]))
    (hOffEval "src" "safe_ik" srcZ DK CK sikV (prep s₂) rfl (by simp [prep]) (by simp [prep]))
    (by simp [evalOp, prep, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, ikV, mkK])
    (by simp [evalOp, prep, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, ikV, mkK])
    (by simp [evalOp]) (by simp [evalOp])
    (fun i hi => by
      have hlt : i.1.val < DK := by simpa [mkK, decide_eq_true_eq] using hi
      have hck : i.1.val < CK := Nat.lt_of_lt_of_le hlt hDK
      exact hAgP.mem (Or.inr (Or.inl ⟨rfl, i.1, hlt, by simp [kOffV, hck, srcZ]⟩)))
  let b₁ := (prep s₁).setReg "k" .real [BK] vk
  let b₂ := (prep s₂).setReg "k" .real [BK] vk
  have hAgB : b₁.AgreeOn P b₂ := hAgP.setReg _ _ _ _
  obtain ⟨vv, hLv1, hLv2⟩ := evalOp_load_region_maskOther_agree (dt := .real) (sh := [BV]) (r := V)
    (m := .lt .int .scalarR (.ref .int [BV] "iv") (.castNatToInt (.constNat DV)))
    (oth := .broadcast (.const 0.0) [BV])
    (ov := vOffV) (mv := mkV) (othv := ⟨fun _ => some 0.0⟩) (pad := .zero)
    (hOffEval "src" "safe_iv" srcZ DV CV sivV b₁ rfl (by simp [b₁, prep]) (by simp [b₁, prep]))
    (hOffEval "src" "safe_iv" srcZ DV CV sivV b₂ rfl (by simp [b₂, prep]) (by simp [b₂, prep]))
    (by simp [evalOp, b₁, prep, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, ivV, mkV])
    (by simp [evalOp, b₂, prep, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, ivV, mkV])
    (by simp [evalOp]) (by simp [evalOp])
    (fun i hi => by
      have hlt : i.1.val < DV := by simpa [mkV, decide_eq_true_eq] using hi
      have hcv : i.1.val < CV := Nat.lt_of_lt_of_le hlt hDV
      exact hAgB.mem (Or.inr (Or.inr ⟨rfl, i.1, hlt, by simp [vOffV, hcv, srcZ]⟩)))
  let c₁ := b₁.setReg "v" .real [BV] vv
  let c₂ := b₂.setReg "v" .real [BV] vv
  have hAgC : c₁.AgreeOn P c₂ := hAgB.setReg _ _ _ _
  obtain ⟨d₁, d₂, hsK1, hsK2, hwK1, hwK2, hrD, hAgD⟩ := stepStmt_store_region_mask_agree (dt := .real) (sh := [BK])
    (reg := KC) (val := .ref .real [BK] "k")
    (m := .lt .int .scalarR (.ref .int [BK] "ik") (.castNatToInt (.constNat DK)))
    (ov := kcOffV) (vv := vk) (mv := mkK) (own := own) hAgC
    (by simp [evalOp, c₁, b₁]) (by simp [evalOp, c₂, b₂])
    (by simp [evalOp, c₁, b₁, prep, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, ikV, mkK])
    (by simp [evalOp, c₂, b₂, prep, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, ikV, mkK])
    (hOffEval "dst" "safe_ik" dstZ DK CK sikV c₁ rfl (by simp [c₁, b₁, prep]) (by simp [c₁, b₁, prep]))
    (hOffEval "dst" "safe_ik" dstZ DK CK sikV c₂ rfl (by simp [c₂, b₂, prep]) (by simp [c₂, b₂, prep]))
    (fun i hi => by
      have hlt : i.1.val < DK := by simpa [mkK, decide_eq_true_eq] using hi
      have hck : i.1.val < CK := Nat.lt_of_lt_of_le hlt hDK
      exact Or.inl ⟨rfl, i.1, hlt, by simp [kcOffV, hck, dstZ]⟩)
  have hrD2 : d₂.regs = c₂.regs := by rw [← hAgD.regs, hrD, hAgC.regs]
  obtain ⟨F₁, F₂, hsV1, hsV2, hwV1, hwV2, _, hAgF⟩ := stepStmt_store_region_mask_agree (dt := .real) (sh := [BV])
    (reg := VC) (val := .ref .real [BV] "v")
    (m := .lt .int .scalarR (.ref .int [BV] "iv") (.castNatToInt (.constNat DV)))
    (ov := vcOffV) (vv := vv) (mv := mkV) (own := own) hAgD
    (by simp [evalOp, hrD, c₁]) (by simp [evalOp, hrD2, c₂])
    (by simp [evalOp, hrD, c₁, b₁, prep, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, ivV, mkV])
    (by simp [evalOp, hrD2, c₂, b₂, prep, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, ivV, mkV])
    (hOffEval "dst" "safe_iv" dstZ DV CV sivV d₁ rfl (by simp [hrD, c₁, b₁, prep]) (by simp [hrD, c₁, b₁, prep]))
    (hOffEval "dst" "safe_iv" dstZ DV CV sivV d₂ rfl (by simp [hrD2, c₂, b₂, prep]) (by simp [hrD2, c₂, b₂, prep]))
    (fun i hi => by
      have hlt : i.1.val < DV := by simpa [mkV, decide_eq_true_eq] using hi
      have hcv : i.1.val < CV := Nat.lt_of_lt_of_le hlt hDV
      exact Or.inr ⟨rfl, i.1, hlt, by simp [vcOffV, hcv, dstZ]⟩)
  let kBody := (original0Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV).toAlgKernel.body
  have hTail1 : stepStmts (kBody.drop 7) (prep s₁) = some F₁ := by
    change stepStmts [_, _, _, _] (prep s₁) = some F₁
    exact stepStmts_cons_of (stepStmt_assign_some hLk1) (stepStmts_cons_of (stepStmt_assign_some hLv1)
      (stepStmts_cons_of hsK1 (stepStmts_cons_of hsV1 (stepStmts_nil_some F₁))))
  have hTail2 : stepStmts (kBody.drop 7) (prep s₂) = some F₂ := by
    change stepStmts [_, _, _, _] (prep s₂) = some F₂
    exact stepStmts_cons_of (stepStmt_assign_some hLk2) (stepStmts_cons_of (stepStmt_assign_some hLv2)
      (stepStmts_cons_of hsK2 (stepStmts_cons_of hsV2 (stepStmts_nil_some F₂))))
  have hSplit : kBody = kBody.take 7 ++ kBody.drop 7 := (List.take_append_drop 7 kBody).symm
  refine ⟨F₁, F₂,
    by change stepStmts kBody s₁ = some F₁; rw [hSplit]; exact stepStmts_append_some (hPre7 s₁ hp1 rfl rfl) hTail1,
    by change stepStmts kBody s₂ = some F₂; rw [hSplit]; exact stepStmts_append_some (hPre7 s₂ hp2 hSrcMem.symm hDstMem.symm) hTail2,
    fun r o hnot => (hwK1 r o hnot).trans (hwV1 r o hnot),
    fun r o hnot => (hwK2 r o hnot).trans (hwV2 r o hnot),
    fun r o ho => by
      rcases ho with ⟨hr, j, hlt, ho⟩ | ⟨hr, j, hlt, ho⟩
      · have hck : j.val < CK := Nat.lt_of_lt_of_le hlt hDK
        exact hAgF.mem (Or.inl (Or.inr ⟨(j, PUnit.unit), by simpa [mkK, decide_eq_true_eq] using hlt,
          hr.symm, by simp only [kcOffV, hck, ↓reduceIte, dstZ, Int.ofNat_eq_natCast]; exact ho.symm⟩))
      · have hcv : j.val < CV := Nat.lt_of_lt_of_le hlt hDV
        exact hAgF.mem (Or.inr ⟨(j, PUnit.unit), by simpa [mkV, decide_eq_true_eq] using hlt,
          hr.symm, by simp only [vcOffV, hcv, ↓reduceIte, dstZ, Int.ofNat_eq_natCast]; exact ho.symm⟩)⟩

/-- Row 6 (`kv_cache_filling` policy 0): whole-grid indirect structural contract on
`original0Kernel` under wrapper-verified distinct `DST` metadata (`KvCacheValidMeta0`,
zero self-premises). -/
theorem kv_cache_filling_p0_structural (K V KC VC KSZ VSZ SRC DST : RegionName)
    (DK DV CK CV BK BV G totalSlots : Nat) (hDK : DK ≤ CK) (hDV : DV ≤ CV)
    (s : BlockState) (hMeta : KvCacheValidMeta0 SRC DST KC VC G totalSlots s.mem) :
    GridStructuralIndirect (original0Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV).toAlgKernel
      ⟨[G]⟩
      (fun m idx => kvP0Foot DST KC VC DK DV BK BV m (idx.toPids 0))
      (fun idx => kvP0ReadDom SRC DST K V DK DV BK BV s.mem (idx.toPids 0))
      (kvP0Alloc KC VC totalSlots DK DV) s := by
  refine GridStructuralIndirect.ofProgram
    (fun idx => by
      obtain ⟨F, _, hE, _, hW, _, _⟩ := kvP0_lockstep K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV
        hDK hDV (idx.toPids 0) (s.withGridIndex idx) (s.withGridIndex idx)
        (BlockState.AgreeOn.refl _ _) (by simp [BlockState.withGridIndex])
      refine ⟨F, hE, hW, fun m hAg => ?_⟩
      have hAgree : (s.withGridIndex idx).AgreeOn
          (fun r o => kvP0ReadDom SRC DST K V DK DV BK BV (s.withGridIndex idx).mem (idx.toPids 0) (r, o))
          { s.withGridIndex idx with mem := m } :=
        ⟨fun r o hr => (hAg r o hr).symm, rfl, rfl, rfl, rfl⟩
      obtain ⟨F₁, F₂, hE₁, hE₂, _, _, hEq⟩ := kvP0_lockstep K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV
        hDK hDV (idx.toPids 0) (s.withGridIndex idx) { s.withGridIndex idx with mem := m }
        hAgree (by simp [BlockState.withGridIndex])
      have hF : F₁ = F := Option.some.inj (hE₁.symm.trans hE)
      subst hF
      exact ⟨F₂, hE₂, fun r o ho => (hEq r o ho).symm⟩)
    (fun st idx F _ _ hE => by
      obtain ⟨F₁, _, hE₁, _, hW, _, _⟩ := kvP0_lockstep K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV
        hDK hDV (idx.toPids 0) (st.withGridIndex idx) (st.withGridIndex idx)
        (BlockState.AgreeOn.refl _ _) (by simp [BlockState.withGridIndex])
      have hF : F = F₁ := Option.some.inj (hE.symm.trans hE₁)
      exact hF ▸ hW)
    (fun i₁ i₂ hne ⟨r, o⟩ h₁ h₂ => by
      have hp1 : i₁.toPids 0 < G := grid1_pid0_lt i₁
      have hp2 : i₂.toPids 0 < G := grid1_pid0_lt i₂
      have hnn1 := hMeta.hDstNonneg ⟨i₁.toPids 0, hp1⟩
      have hnn2 := hMeta.hDstNonneg ⟨i₂.toPids 0, hp2⟩
      have hneP : (⟨i₁.toPids 0, hp1⟩ : Fin G) ≠ ⟨i₂.toPids 0, hp2⟩ :=
        fun heq => hne (grid1_ext (congrArg Fin.val heq))
      rcases h₁ with ⟨hr₁, j₁, hlt₁, ho₁⟩ | ⟨hr₁, j₁, hlt₁, ho₁⟩
      · rcases h₂ with ⟨_, j₂, hlt₂, ho₂⟩ | ⟨hr₂, _⟩
        · rw [int_mul_add_toNat_of_nonneg hnn1] at ho₁
          rw [int_mul_add_toNat_of_nonneg hnn2] at ho₂
          have ⟨hd, _⟩ := stride2_inj hlt₁ hlt₂ (ho₁.symm.trans ho₂)
          exact hMeta.hDstInj ⟨i₁.toPids 0, hp1⟩ ⟨i₂.toPids 0, hp2⟩ hneP hd
        · exact hMeta.hDistinct (hr₁.symm.trans hr₂)
      · rcases h₂ with ⟨hr₂, _⟩ | ⟨_, j₂, hlt₂, ho₂⟩
        · exact hMeta.hDistinct (hr₂.symm.trans hr₁)
        · rw [int_mul_add_toNat_of_nonneg hnn1] at ho₁
          rw [int_mul_add_toNat_of_nonneg hnn2] at ho₂
          have ⟨hd, _⟩ := stride2_inj hlt₁ hlt₂ (ho₁.symm.trans ho₂)
          exact hMeta.hDstInj ⟨i₁.toPids 0, hp1⟩ ⟨i₂.toPids 0, hp2⟩ hneP hd)
    (fun idx a ha => kv_cache_filling_p0_foot_inBounds SRC DST KC VC DK DV BK BV G totalSlots s.mem hMeta idx a ha)

/-! ### Policies 8 and 4 (`original8Kernel` & `original4Kernel`, `GridStructuralIndirectFP`) -/

/-- Wrapper-enforced metadata validity for `kv_cache_filling` quantized policies 8 and 4:
pairwise distinct writable buffers (`KC`, `VC`, `KSZ`, `VSZ`), non-negative `SRC`/`DST`
slot indices, `< totalSlots` destination slots, and injective `DST` across `p₁ ≠ p₂ : Fin G`. -/
structure KvCacheValidMetaFP {α : Type} [Inhabited α] (SRC DST KC VC KSZ VSZ : RegionName)
    (G totalSlots : Nat) (m : RegionName → Nat → FP.Structural.Cell α) : Prop where
  hKcVc : KC ≠ VC
  hKcKsz : KC ≠ KSZ
  hKcVsz : KC ≠ VSZ
  hVcKsz : VC ≠ KSZ
  hVcVsz : VC ≠ VSZ
  hKszVsz : KSZ ≠ VSZ
  hSrcNonneg : ∀ p : Fin G, 0 ≤ (m SRC p.val).read .int
  hDstNonneg : ∀ p : Fin G, 0 ≤ (m DST p.val).read .int
  hDstLt : ∀ p : Fin G, ((m DST p.val).read .int).toNat < totalSlots
  hDstInj : ∀ p₁ p₂ : Fin G, p₁ ≠ p₂ →
    ((m DST p₁.val).read .int).toNat ≠ ((m DST p₂.val).read .int).toNat

/-- Shared data-dependent write footprint for `kv_cache_filling` policies 8 and 4 (balanced binary
`Or` tree over `KC`, `VC`, `KSZ`, `VSZ`). -/
def kvQuantFoot {α : Type} [Inhabited α] (DST KC VC KSZ VSZ : RegionName) (CK CV BK BV : Nat)
    (m : RegionName → Nat → FP.Structural.Cell α) (pid : Nat) : WriteFootprint :=
  let dstZ : Int := (m DST pid).read .int
  fun a =>
    ((a.1 = KC ∧ ∃ j : Fin BK, j.val < CK ∧ a.2 = (dstZ * (CK : Int) + (j.val : Int)).toNat) ∨
     (a.1 = VC ∧ ∃ j : Fin BV, j.val < CV ∧ a.2 = (dstZ * (CV : Int) + (j.val : Int)).toNat)) ∨
    ((a.1 = KSZ ∧ ∃ c : Fin 2, a.2 = (dstZ * 2 + (c.val : Int)).toNat) ∨
     (a.1 = VSZ ∧ ∃ c : Fin 2, a.2 = (dstZ * 2 + (c.val : Int)).toNat))

/-- Wrapper allocation extents for `kv_cache_filling` policies 8 and 4:
`KC : [totalSlots, CK]`, `VC : [totalSlots, CV]`, `KSZ, VSZ : [totalSlots, 2]`. -/
def kvQuantAlloc (KC VC KSZ VSZ : RegionName) (totalSlots CK CV : Nat) : RegionName → Nat :=
  fun r =>
    if r = KC then totalSlots * CK
    else if r = VC then totalSlots * CV
    else if r = KSZ ∨ r = VSZ then totalSlots * 2
    else 0

/-- Tight per-job read domain of `kv_cache_filling` policy 8 (balanced binary `Or` tree over
`SRC`, `DST`, `K`, `V`). -/
def kvP8ReadDom {α : Type} [Inhabited α] (SRC DST K V : RegionName) (DK DV BK BV : Nat)
    (m : RegionName → Nat → FP.Structural.Cell α) (pid : Nat) : WriteFootprint :=
  let srcZ : Int := (m SRC pid).read .int
  fun a =>
    ((a.1 = SRC ∧ a.2 = pid) ∨ (a.1 = DST ∧ a.2 = pid)) ∨
    ((a.1 = K ∧ (a.2 = (srcZ * (DK : Int)).toNat ∨
        ∃ j : Fin BK, j.val < DK ∧ a.2 = (srcZ * (DK : Int) + (j.val : Int)).toNat)) ∨
     (a.1 = V ∧ (a.2 = (srcZ * (DV : Int)).toNat ∨
        ∃ j : Fin BV, j.val < DV ∧ a.2 = (srcZ * (DV : Int) + (j.val : Int)).toNat)))

/-- Tight per-job read domain of `kv_cache_filling` policy 4 (balanced binary `Or` tree over
`SRC`, `DST`, `K`, `V`). -/
def kvP4ReadDom {α : Type} [Inhabited α] (SRC DST K V : RegionName) (DK DV CK CV BK BV : Nat)
    (m : RegionName → Nat → FP.Structural.Cell α) (pid : Nat) : WriteFootprint :=
  let srcZ : Int := (m SRC pid).read .int
  fun a =>
    ((a.1 = SRC ∧ a.2 = pid) ∨ (a.1 = DST ∧ a.2 = pid)) ∨
    ((a.1 = K ∧ ((a.2 = (srcZ * (DK : Int)).toNat ∨ a.2 = (srcZ * (DK : Int) + (CK : Int)).toNat) ∨
        (∃ j : Fin BK, j.val < CK ∧
          (a.2 = (srcZ * (DK : Int) + (j.val : Int)).toNat ∨
           a.2 = (srcZ * (DK : Int) + (CK : Int) + (j.val : Int)).toNat)))) ∨
     (a.1 = V ∧ ((a.2 = (srcZ * (DV : Int)).toNat ∨ a.2 = (srcZ * (DV : Int) + (CV : Int)).toNat) ∨
        (∃ j : Fin BV, j.val < CV ∧
          (a.2 = (srcZ * (DV : Int) + (j.val : Int)).toNat ∨
           a.2 = (srcZ * (DV : Int) + (CV : Int) + (j.val : Int)).toNat)))))

/-- Row 6 (`kv_cache_filling` policy 8): every written cell lies strictly below the wrapper-allocated
extents of `KC`, `VC`, `KSZ`, `VSZ`. -/
theorem kv_cache_filling_p8_foot_inBounds {α : Type} [Inhabited α]
    (SRC DST KC VC KSZ VSZ : RegionName) (CK CV BK BV G totalSlots : Nat)
    (m : RegionName → Nat → FP.Structural.Cell α)
    (hMeta : KvCacheValidMetaFP SRC DST KC VC KSZ VSZ G totalSlots m)
    (p : Fin G) (a : MemCellAddr)
    (ha : kvQuantFoot DST KC VC KSZ VSZ CK CV BK BV m p.val a) :
    a.2 < kvQuantAlloc KC VC KSZ VSZ totalSlots CK CV a.1 := by
  have hnn := hMeta.hDstNonneg p
  have hlt := hMeta.hDstLt p
  rcases ha with (⟨hr, j, hj, ho⟩ | ⟨hr, j, hj, ho⟩) | (⟨hr, c, ho⟩ | ⟨hr, c, ho⟩)
  · simp only [kvQuantAlloc, hr, ↓reduceIte, ho, int_mul_add_toNat_of_nonneg hnn]
    exact linear2_lt hlt hj (Nat.le_refl _)
  · simp only [kvQuantAlloc, hr, hMeta.hKcVc.symm, ↓reduceIte, ho, int_mul_add_toNat_of_nonneg hnn]
    exact linear2_lt hlt hj (Nat.le_refl _)
  · simp only [kvQuantAlloc, hr, hMeta.hKcKsz.symm, hMeta.hVcKsz.symm, true_or, ↓reduceIte, ho]
    have h2 : (((m DST p.val).read .int) * 2 + (c.val : Int)).toNat =
        ((m DST p.val).read .int).toNat * 2 + c.val := int_mul_add_toNat_of_nonneg hnn 2 c.val
    rw [h2]; exact linear2_lt hlt c.isLt (Nat.le_refl _)
  · simp only [kvQuantAlloc, hr, hMeta.hKcVsz.symm, hMeta.hVcVsz.symm, or_true, ↓reduceIte, ho]
    have h2 : (((m DST p.val).read .int) * 2 + (c.val : Int)).toNat =
        ((m DST p.val).read .int).toNat * 2 + c.val := int_mul_add_toNat_of_nonneg hnn 2 c.val
    rw [h2]; exact linear2_lt hlt c.isLt (Nat.le_refl _)

/-- Row 6 (`kv_cache_filling` policy 4): every written cell lies strictly below the wrapper-allocated
extents of `KC`, `VC`, `KSZ`, `VSZ`. -/
theorem kv_cache_filling_p4_foot_inBounds {α : Type} [Inhabited α]
    (SRC DST KC VC KSZ VSZ : RegionName) (CK CV BK BV G totalSlots : Nat)
    (m : RegionName → Nat → FP.Structural.Cell α)
    (hMeta : KvCacheValidMetaFP SRC DST KC VC KSZ VSZ G totalSlots m)
    (p : Fin G) (a : MemCellAddr)
    (ha : kvQuantFoot DST KC VC KSZ VSZ CK CV BK BV m p.val a) :
    a.2 < kvQuantAlloc KC VC KSZ VSZ totalSlots CK CV a.1 :=
  kv_cache_filling_p8_foot_inBounds SRC DST KC VC KSZ VSZ CK CV BK BV G totalSlots m hMeta p a ha

private theorem kvQuant_disjoint {α : Type} [Inhabited α]
    {SRC DST KC VC KSZ VSZ : RegionName} {CK CV BK BV G totalSlots : Nat}
    {m : RegionName → Nat → FP.Structural.Cell α}
    (hMeta : KvCacheValidMetaFP SRC DST KC VC KSZ VSZ G totalSlots m) :
    ∀ p₁ p₂ : Fin G, p₁ ≠ p₂ →
      WriteFootprint.disjoint (kvQuantFoot DST KC VC KSZ VSZ CK CV BK BV m p₁.val)
        (kvQuantFoot DST KC VC KSZ VSZ CK CV BK BV m p₂.val) := by
  intro p₁ p₂ hne ⟨r, o⟩ h₁ h₂
  have hnn1 := hMeta.hDstNonneg p₁
  have hnn2 := hMeta.hDstNonneg p₂
  rcases h₁ with (⟨hr₁, j₁, hj₁, ho₁⟩ | ⟨hr₁, j₁, hj₁, ho₁⟩) | (⟨hr₁, c₁, ho₁⟩ | ⟨hr₁, c₁, ho₁⟩)
  · rcases h₂ with (⟨_, j₂, hj₂, ho₂⟩ | ⟨hr₂, _⟩) | (⟨hr₂, _⟩ | ⟨hr₂, _⟩)
    · rw [int_mul_add_toNat_of_nonneg hnn1] at ho₁; rw [int_mul_add_toNat_of_nonneg hnn2] at ho₂
      exact hMeta.hDstInj p₁ p₂ hne (stride2_inj hj₁ hj₂ (ho₁.symm.trans ho₂)).1
    · exact hMeta.hKcVc (hr₁.symm.trans hr₂)
    · exact hMeta.hKcKsz (hr₁.symm.trans hr₂)
    · exact hMeta.hKcVsz (hr₁.symm.trans hr₂)
  · rcases h₂ with (⟨hr₂, _⟩ | ⟨_, j₂, hj₂, ho₂⟩) | (⟨hr₂, _⟩ | ⟨hr₂, _⟩)
    · exact hMeta.hKcVc (hr₂.symm.trans hr₁)
    · rw [int_mul_add_toNat_of_nonneg hnn1] at ho₁; rw [int_mul_add_toNat_of_nonneg hnn2] at ho₂
      exact hMeta.hDstInj p₁ p₂ hne (stride2_inj hj₁ hj₂ (ho₁.symm.trans ho₂)).1
    · exact hMeta.hVcKsz (hr₁.symm.trans hr₂)
    · exact hMeta.hVcVsz (hr₁.symm.trans hr₂)
  · rcases h₂ with (⟨hr₂, _⟩ | ⟨hr₂, _⟩) | (⟨_, c₂, ho₂⟩ | ⟨hr₂, _⟩)
    · exact hMeta.hKcKsz (hr₂.symm.trans hr₁)
    · exact hMeta.hVcKsz (hr₂.symm.trans hr₁)
    · rw [show (((m DST p₁.val).read .int) * 2 + (c₁.val : Int)).toNat = ((m DST p₁.val).read .int).toNat * 2 + c₁.val from int_mul_add_toNat_of_nonneg hnn1 2 c₁.val] at ho₁
      rw [show (((m DST p₂.val).read .int) * 2 + (c₂.val : Int)).toNat = ((m DST p₂.val).read .int).toNat * 2 + c₂.val from int_mul_add_toNat_of_nonneg hnn2 2 c₂.val] at ho₂
      exact hMeta.hDstInj p₁ p₂ hne (stride2_inj c₁.isLt c₂.isLt (ho₁.symm.trans ho₂)).1
    · exact hMeta.hKszVsz (hr₁.symm.trans hr₂)
  · rcases h₂ with (⟨hr₂, _⟩ | ⟨hr₂, _⟩) | (⟨hr₂, _⟩ | ⟨_, c₂, ho₂⟩)
    · exact hMeta.hKcVsz (hr₂.symm.trans hr₁)
    · exact hMeta.hVcVsz (hr₂.symm.trans hr₁)
    · exact hMeta.hKszVsz (hr₂.symm.trans hr₁)
    · rw [show (((m DST p₁.val).read .int) * 2 + (c₁.val : Int)).toNat = ((m DST p₁.val).read .int).toNat * 2 + c₁.val from int_mul_add_toNat_of_nonneg hnn1 2 c₁.val] at ho₁
      rw [show (((m DST p₂.val).read .int) * 2 + (c₂.val : Int)).toNat = ((m DST p₂.val).read .int).toNat * 2 + c₂.val from int_mul_add_toNat_of_nonneg hnn2 2 c₂.val] at ho₂
      exact hMeta.hDstInj p₁ p₂ hne (stride2_inj c₁.isLt c₂.isLt (ho₁.symm.trans ho₂)).1

/-- Shared 6-store epilogue lockstep for `kv_cache_filling` policies 8 and 4. -/
private theorem kvQuant_stores6_lockstep {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (DST KC VC KSZ VSZ : RegionName) (CK CV BK BV pid : Nat)
    (P : RegionName → Nat → Prop) (m0 : RegionName → Nat → FP.Structural.Cell α)
    (u₁ u₂ : FP.Structural.State α) (hAg : FPStateAgreeOn P u₁ u₂)
    (dstZ : Int) (hDstEq : dstZ = (m0 DST pid).read .int)
    (hDst : u₁.regs .int [] "dst" = some (fun _ => dstZ))
    (hIk : u₁.regs .int [BK] "ik" = some (fun i => Int.ofNat i.1.val))
    (hIv : u₁.regs .int [BV] "iv" = some (fun i => Int.ofNat i.1.val))
    (hSik : u₁.regs .int [BK] "safe_ik" = some (fun i => if i.1.val < CK then Int.ofNat i.1.val else 0))
    (hSiv : u₁.regs .int [BV] "safe_iv" = some (fun i => if i.1.val < CV then Int.ofNat i.1.val else 0))
    (hQk : (u₁.regs .nat [BK] "qk").isSome = Bool.true)
    (hQv : (u₁.regs .nat [BV] "qv").isSome = Bool.true)
    (hSk : (u₁.regs .real [] "sk").isSome = Bool.true)
    (hZk : (u₁.regs .real [] "zk").isSome = Bool.true)
    (hSv : (u₁.regs .real [] "sv").isSome = Bool.true)
    (hZv : (u₁.regs .real [] "zv").isSome = Bool.true) :
    let stores6 : List ComputeStmt :=
      [.store .nat [BK] (.region (Region.cast KC) (.castIntToNat (.add .int .scalarL (.mul .int .nil (.ref .int [] "dst") (.castNatToInt (.constNat CK))) (.ref .int [BK] "safe_ik")))) (.alg (.natToUnsigned 8 (.ref .nat [BK] "qk"))) (.mask (.lt .int .scalarR (.ref .int [BK] "ik") (.castNatToInt (.constNat CK)))),
       .store .nat [BV] (.region (Region.cast VC) (.castIntToNat (.add .int .scalarL (.mul .int .nil (.ref .int [] "dst") (.castNatToInt (.constNat CV))) (.ref .int [BV] "safe_iv")))) (.alg (.natToUnsigned 8 (.ref .nat [BV] "qv"))) (.mask (.lt .int .scalarR (.ref .int [BV] "iv") (.castNatToInt (.constNat CV)))),
       .store .real [] (.region KSZ (.castIntToNat (.mul .int .nil (.ref .int [] "dst") (.constInt 2)))) (.compute (.alg .fp32 (.ref .real [] "sk"))) .none,
       .store .real [] (.region KSZ (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "dst") (.constInt 2)) (.castNatToInt (.constNat 1))))) (.compute (.alg .fp32 (.ref .real [] "zk"))) .none,
       .store .real [] (.region VSZ (.castIntToNat (.mul .int .nil (.ref .int [] "dst") (.constInt 2)))) (.compute (.alg .fp32 (.ref .real [] "sv"))) .none,
       .store .real [] (.region VSZ (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "dst") (.constInt 2)) (.castNatToInt (.constNat 1))))) (.compute (.alg .fp32 (.ref .real [] "zv"))) .none]
    ∃ F₁ F₂,
      FP.Structural.run M stores6 u₁ = some F₁ ∧
      FP.Structural.run M stores6 u₂ = some F₂ ∧
      (∀ r o, ¬ kvQuantFoot DST KC VC KSZ VSZ CK CV BK BV m0 pid (r, o) → F₁.mem r o = u₁.mem r o) ∧
      (∀ r o, ¬ kvQuantFoot DST KC VC KSZ VSZ CK CV BK BV m0 pid (r, o) → F₂.mem r o = u₂.mem r o) ∧
      ∀ r o, kvQuantFoot DST KC VC KSZ VSZ CK CV BK BV m0 pid (r, o) → F₁.mem r o = F₂.mem r o := by
  intro stores6
  let own := kvQuantFoot DST KC VC KSZ VSZ CK CV BK BV m0 pid
  obtain ⟨vqk, hvqk⟩ := Option.isSome_iff_exists.mp hQk
  obtain ⟨vqv, hvqv⟩ := Option.isSome_iff_exists.mp hQv
  obtain ⟨vsk, hvsk⟩ := Option.isSome_iff_exists.mp hSk
  obtain ⟨vzk, hvzk⟩ := Option.isSome_iff_exists.mp hZk
  obtain ⟨vsv, hvsv⟩ := Option.isSome_iff_exists.mp hSv
  obtain ⟨vzv, hvzv⟩ := Option.isSome_iff_exists.mp hZv
  let kcOff : FP.Structural.Values α .nat [BK] := fun i => (dstZ * (CK : Int) + if i.1.val < CK then (i.1.val : Int) else 0).toNat
  let vcOff : FP.Structural.Values α .nat [BV] := fun i => (dstZ * (CV : Int) + if i.1.val < CV then (i.1.val : Int) else 0).toNat
  let mkK : FP.Structural.Values α .bool [BK] := fun i => decide (i.1.val < CK)
  let mkV : FP.Structural.Values α .bool [BV] := fun i => decide (i.1.val < CV)
  have hKcOff : ∀ s : FP.Structural.State α, s.regs = u₁.regs →
      FP.Structural.evalOp M none (.castIntToNat (.add .int .scalarL (.mul .int .nil (.ref .int [] "dst") (.castNatToInt (.constNat CK))) (.ref .int [BK] "safe_ik"))) s = some kcOff := by
    intro s hr
    simp only [FP.Structural.evalOp, hr, hDst, hSik, bind, pure, Option.bind_some, FP.Structural.bop,
      FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, Option.some.injEq]
    funext i; dsimp only [kcOff]; split <;> simp [Int.ofNat_eq_natCast]
  have hVcOff : ∀ s : FP.Structural.State α, s.regs = u₁.regs →
      FP.Structural.evalOp M none (.castIntToNat (.add .int .scalarL (.mul .int .nil (.ref .int [] "dst") (.castNatToInt (.constNat CV))) (.ref .int [BV] "safe_iv"))) s = some vcOff := by
    intro s hr
    simp only [FP.Structural.evalOp, hr, hDst, hSiv, bind, pure, Option.bind_some, FP.Structural.bop,
      FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, Option.some.injEq]
    funext i; dsimp only [vcOff]; split <;> simp [Int.ofNat_eq_natCast]
  have hSz0 : ∀ s : FP.Structural.State α, s.regs = u₁.regs →
      FP.Structural.evalOp M none (.castIntToNat (.mul .int .nil (.ref .int [] "dst") (.constInt 2))) s =
      some (fun _ => (dstZ * 2).toNat) := by
    intro s hr; simp [FP.Structural.evalOp, hr, hDst, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex]
  have hSz1 : ∀ s : FP.Structural.State α, s.regs = u₁.regs →
      FP.Structural.evalOp M none (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "dst") (.constInt 2)) (.castNatToInt (.constNat 1)))) s =
      some (fun _ => (dstZ * 2 + 1).toNat) := by
    intro s hr; simp [FP.Structural.evalOp, hr, hDst, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex]
  -- Store 1: KC
  let vqkU8 : FP.Structural.Values α .nat [BK] := fun i => vqk i % 256
  let vqvU8 : FP.Structural.Values α .nat [BV] := fun i => vqv i % 256
  obtain ⟨s1₁, s1₂, h1₁, h1₂, hw1₁, hw1₂, hr1, hAg1⟩ := fp_store_region_mask_agree (M := M)
    (dt := .nat) (sh := [BK]) (reg := Region.cast KC)
    (val := .alg (.natToUnsigned 8 (.ref .nat [BK] "qk")))
    (m := .lt .int .scalarR (.ref .int [BK] "ik") (.castNatToInt (.constNat CK)))
    (ov := kcOff) (vv := vqkU8) (mv := mkK) (own := own) hAg
    (by simp only [FP.Structural.evalExpr, FP.Structural.eval_natToUnsigned, FP.Structural.evalOp, hvqk,
          FP.Structural.bop, FP.Structural.integralMod, IntegerExpr.sameShape, Broadcast.leftIndex,
          Broadcast.rightIndex, bind, pure, Option.bind_some, Option.some.injEq]; funext i; rfl)
    (by simp only [FP.Structural.evalExpr, FP.Structural.eval_natToUnsigned, FP.Structural.evalOp, ← hAg.regs, hvqk,
          FP.Structural.bop, FP.Structural.integralMod, IntegerExpr.sameShape, Broadcast.leftIndex,
          Broadcast.rightIndex, bind, pure, Option.bind_some, Option.some.injEq]; funext i; rfl)
    (hKcOff u₁ rfl) (hKcOff u₂ hAg.regs.symm)
    (by simp only [FP.Structural.evalOp, hIk, FP.Structural.numericLt,
          bind, pure, Option.bind_some, Option.some.injEq]
        funext i; simp [mkK, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast])
    (by simp only [FP.Structural.evalOp, ← hAg.regs, hIk, FP.Structural.numericLt,
          bind, pure, Option.bind_some, Option.some.injEq]
        funext i; simp [mkK, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast])
    (fun i hi => by
      have hlt : i.1.val < CK := by simpa [mkK, decide_eq_true_eq] using hi
      exact Or.inl (Or.inl ⟨rfl, i.1, hlt, by simp [kcOff, hlt, hDstEq, Int.ofNat_eq_natCast]⟩))
  -- Store 2: VC
  obtain ⟨s2₁, s2₂, h2₁, h2₂, hw2₁, hw2₂, hr2, hAg2⟩ := fp_store_region_mask_agree (M := M)
    (dt := .nat) (sh := [BV]) (reg := Region.cast VC)
    (val := .alg (.natToUnsigned 8 (.ref .nat [BV] "qv")))
    (m := .lt .int .scalarR (.ref .int [BV] "iv") (.castNatToInt (.constNat CV)))
    (ov := vcOff) (vv := vqvU8) (mv := mkV) (own := own) hAg1
    (by simp only [FP.Structural.evalExpr, FP.Structural.eval_natToUnsigned, FP.Structural.evalOp, hr1, hvqv,
          FP.Structural.bop, FP.Structural.integralMod, IntegerExpr.sameShape, Broadcast.leftIndex,
          Broadcast.rightIndex, bind, pure, Option.bind_some, Option.some.injEq]; funext i; rfl)
    (by simp only [FP.Structural.evalExpr, FP.Structural.eval_natToUnsigned, FP.Structural.evalOp, ← hAg1.regs, hr1, hvqv,
          FP.Structural.bop, FP.Structural.integralMod, IntegerExpr.sameShape, Broadcast.leftIndex,
          Broadcast.rightIndex, bind, pure, Option.bind_some, Option.some.injEq]; funext i; rfl)
    (hVcOff s1₁ hr1) (hVcOff s1₂ (hAg1.regs.symm.trans hr1))
    (by simp only [FP.Structural.evalOp, hr1, hIv, FP.Structural.numericLt,
          bind, pure, Option.bind_some, Option.some.injEq]
        funext i; simp [mkV, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast])
    (by simp only [FP.Structural.evalOp, ← hAg1.regs, hr1, hIv, FP.Structural.numericLt,
          bind, pure, Option.bind_some, Option.some.injEq]
        funext i; simp [mkV, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast])
    (fun i hi => by
      have hlt : i.1.val < CV := by simpa [mkV, decide_eq_true_eq] using hi
      exact Or.inl (Or.inr ⟨rfl, i.1, hlt, by simp [vcOff, hlt, hDstEq, Int.ofNat_eq_natCast]⟩))
  have hr12 : s2₁.regs = u₁.regs := hr2.trans hr1
  -- Store 3: KSZ[dst*2]
  obtain ⟨s3₁, s3₂, h3₁, h3₂, hw3₁, hw3₂, hr3, hAg3⟩ := fp_store_region_none_agree (M := M)
    (dt := .real) (reg := KSZ) (val := .compute (.alg .fp32 (.ref .real [] "sk")))
    (ov := fun _ => (dstZ * 2).toNat) (vv := vsk) (own := own) hAg2
    (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, hr12, hvsk])
    (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, ← hAg2.regs, hr12, hvsk])
    (hSz0 s2₁ hr12) (hSz0 s2₂ (hAg2.regs.symm.trans hr12))
    (Or.inr (Or.inl ⟨rfl, ⟨0, by decide⟩, by simp [hDstEq]⟩))
  have hr13 : s3₁.regs = u₁.regs := hr3.trans hr12
  -- Store 4: KSZ[dst*2+1]
  obtain ⟨s4₁, s4₂, h4₁, h4₂, hw4₁, hw4₂, hr4, hAg4⟩ := fp_store_region_none_agree (M := M)
    (dt := .real) (reg := KSZ) (val := .compute (.alg .fp32 (.ref .real [] "zk")))
    (ov := fun _ => (dstZ * 2 + 1).toNat) (vv := vzk) (own := own) hAg3
    (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, hr13, hvzk])
    (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, ← hAg3.regs, hr13, hvzk])
    (hSz1 s3₁ hr13) (hSz1 s3₂ (hAg3.regs.symm.trans hr13))
    (Or.inr (Or.inl ⟨rfl, ⟨1, by decide⟩, by simp [hDstEq]⟩))
  have hr14 : s4₁.regs = u₁.regs := hr4.trans hr13
  -- Store 5: VSZ[dst*2]
  obtain ⟨s5₁, s5₂, h5₁, h5₂, hw5₁, hw5₂, hr5, hAg5⟩ := fp_store_region_none_agree (M := M)
    (dt := .real) (reg := VSZ) (val := .compute (.alg .fp32 (.ref .real [] "sv")))
    (ov := fun _ => (dstZ * 2).toNat) (vv := vsv) (own := own) hAg4
    (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, hr14, hvsv])
    (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, ← hAg4.regs, hr14, hvsv])
    (hSz0 s4₁ hr14) (hSz0 s4₂ (hAg4.regs.symm.trans hr14))
    (Or.inr (Or.inr ⟨rfl, ⟨0, by decide⟩, by simp [hDstEq]⟩))
  have hr15 : s5₁.regs = u₁.regs := hr5.trans hr14
  -- Store 6: VSZ[dst*2+1]
  obtain ⟨F₁, F₂, h6₁, h6₂, hw6₁, hw6₂, _, hAgF⟩ := fp_store_region_none_agree (M := M)
    (dt := .real) (reg := VSZ) (val := .compute (.alg .fp32 (.ref .real [] "zv")))
    (ov := fun _ => (dstZ * 2 + 1).toNat) (vv := vzv) (own := own) hAg5
    (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, hr15, hvzv])
    (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, ← hAg5.regs, hr15, hvzv])
    (hSz1 s5₁ hr15) (hSz1 s5₂ (hAg5.regs.symm.trans hr15))
    (Or.inr (Or.inr ⟨rfl, ⟨1, by decide⟩, by simp [hDstEq]⟩))
  refine ⟨F₁, F₂,
    fp_run_cons_of h1₁ (fp_run_cons_of h2₁ (fp_run_cons_of h3₁ (fp_run_cons_of h4₁ (fp_run_cons_of h5₁ (fp_run_cons_of h6₁ (fp_run_nil_some F₁)))))),
    fp_run_cons_of h1₂ (fp_run_cons_of h2₂ (fp_run_cons_of h3₂ (fp_run_cons_of h4₂ (fp_run_cons_of h5₂ (fp_run_cons_of h6₂ (fp_run_nil_some F₂)))))),
    fun r o hnot => by rw [hw6₁ r o hnot, hw5₁ r o hnot, hw4₁ r o hnot, hw3₁ r o hnot, hw2₁ r o hnot, hw1₁ r o hnot],
    fun r o hnot => by rw [hw6₂ r o hnot, hw5₂ r o hnot, hw4₂ r o hnot, hw3₂ r o hnot, hw2₂ r o hnot, hw1₂ r o hnot],
    fun r o ho => ?_⟩
  rcases ho with (⟨hr, j, hj, ho⟩ | ⟨hr, j, hj, ho⟩) | (⟨hr, c, ho⟩ | ⟨hr, c, ho⟩)
  · exact hAgF.mem (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inr ⟨(j, PUnit.unit), by simpa [mkK, decide_eq_true_eq] using hj, hr.symm, by simp only [kcOff, hj, ↓reduceIte, hDstEq, Int.ofNat_eq_natCast]; exact ho.symm⟩))))))
  · exact hAgF.mem (Or.inl (Or.inl (Or.inl (Or.inl (Or.inr ⟨(j, PUnit.unit), by simpa [mkV, decide_eq_true_eq] using hj, hr.symm, by simp only [vcOff, hj, ↓reduceIte, hDstEq, Int.ofNat_eq_natCast]; exact ho.symm⟩)))))
  · fin_cases c
    · exact hAgF.mem (Or.inl (Or.inl (Or.inl (Or.inr ⟨hr.symm, by simp only [hDstEq]; simpa using ho.symm⟩))))
    · exact hAgF.mem (Or.inl (Or.inl (Or.inr ⟨hr.symm, by simp only [hDstEq]; simpa using ho.symm⟩)))
  · fin_cases c
    · exact hAgF.mem (Or.inl (Or.inr ⟨hr.symm, by simp only [hDstEq]; simpa using ho.symm⟩))
    · exact hAgF.mem (Or.inr ⟨hr.symm, by simp only [hDstEq]; simpa using ho.symm⟩)

/-- Shared 7-statement prefix lockstep for `kv_cache_filling` policies 8 and 4 (`job`..`safe_iv`). -/
private theorem kvQuant_pre7_lockstep {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (SRC DST : RegionName) (CK CV BK BV pid : Nat)
    (srcZ dstZ : Int) (s : FP.Structural.State α)
    (hp : s.pids 0 = pid) (hSrc : (s.mem SRC pid).read .int = srcZ) (hDst : (s.mem DST pid).read .int = dstZ) :
    let pre7 : List ComputeStmt :=
      [.assign .int [] "job" (.alg (.castNatToInt (.programId 0))),
       .assign .int [] "src" (.alg (.load .int (.region (Region.cast SRC) (.castIntToNat (.ref .int [] "job"))) .none)),
       .assign .int [] "dst" (.alg (.load .int (.region (Region.cast DST) (.castIntToNat (.ref .int [] "job"))) .none)),
       .assign .int [BK] "ik" (.alg (.castNatToInt (.arange BK))),
       .assign .int [BV] "iv" (.alg (.castNatToInt (.arange BV))),
       .assign .int [BK] "safe_ik" (.alg (.where (.lt .int .scalarR (.ref .int [BK] "ik") (.castNatToInt (.constNat CK))) (.ref .int [BK] "ik") (.broadcast (.constInt 0) [BK]))),
       .assign .int [BV] "safe_iv" (.alg (.where (.lt .int .scalarR (.ref .int [BV] "iv") (.castNatToInt (.constNat CV))) (.ref .int [BV] "iv") (.broadcast (.constInt 0) [BV])))]
    FP.Structural.run M pre7 s = some
      (s |>.setReg "job" .int [] (fun _ => Int.ofNat pid)
         |>.setReg "src" .int [] (fun _ => srcZ)
         |>.setReg "dst" .int [] (fun _ => dstZ)
         |>.setReg "ik" .int [BK] (fun i => Int.ofNat i.1.val)
         |>.setReg "iv" .int [BV] (fun i => Int.ofNat i.1.val)
         |>.setReg "safe_ik" .int [BK] (fun i => if i.1.val < CK then Int.ofNat i.1.val else 0)
         |>.setReg "safe_iv" .int [BV] (fun i => if i.1.val < CV then Int.ofNat i.1.val else 0)) := by
  intro pre7
  dsimp only [pre7]
  rw [fp_run_cons_some (fp_step_assign_some (v := fun _ => Int.ofNat pid) (by simp [FP.Structural.evalExpr, FP.Structural.evalOp, hp]))]
  rw [fp_run_cons_some (fp_step_assign_some (v := fun _ => srcZ) (by
    simp only [FP.Structural.evalExpr, FP.Structural.evalOp, FP.Structural.State.setReg_same,
      Option.map, bind, pure, Option.bind_some, ↓reduceIte, Option.some.injEq]
    funext _; exact hSrc))]
  rw [fp_run_cons_some (fp_step_assign_some (v := fun _ => dstZ) (by
    simp only [FP.Structural.evalExpr, FP.Structural.evalOp,
      FP.Structural.State.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : "job" ≠ "src"),
      FP.Structural.State.setReg_same, Option.map, bind, pure, Option.bind_some, ↓reduceIte, Option.some.injEq]
    funext _; exact hDst))]
  rw [fp_run_cons_some (fp_step_assign_some (v := fun (i : TileIndex [BK]) => Int.ofNat i.1.val) (by simp [FP.Structural.evalExpr, FP.Structural.evalOp]))]
  rw [fp_run_cons_some (fp_step_assign_some (v := fun (i : TileIndex [BV]) => Int.ofNat i.1.val) (by simp [FP.Structural.evalExpr, FP.Structural.evalOp]))]
  rw [fp_run_cons_some (fp_step_assign_some (v := fun (i : TileIndex [BK]) => if i.1.val < CK then Int.ofNat i.1.val else 0) (by
    simp only [FP.Structural.evalExpr, FP.Structural.evalOp, FP.Structural.State.setReg_same,
      FP.Structural.State.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : "ik" ≠ "iv"), bind, pure, Option.bind_some,
      FP.Structural.numericLt, Option.some.injEq]
    funext i; simp [FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]))]
  rw [fp_run_cons_some (fp_step_assign_some (v := fun (i : TileIndex [BV]) => if i.1.val < CV then Int.ofNat i.1.val else 0) (by
    simp only [FP.Structural.evalExpr, FP.Structural.evalOp, FP.Structural.State.setReg_same,
      FP.Structural.State.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : "iv" ≠ "safe_ik"), bind, pure, Option.bind_some,
      FP.Structural.numericLt, Option.some.injEq]
    funext i; simp [FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast]))]
  exact fp_run_nil_some _

set_option maxHeartbeats 8000000 in
private theorem kvP8_mid_pure (K V KC VC KSZ VSZ SRC DST : RegionName) (DK DV CK CV BK BV : Nat) :
    fpCheckPureBlockHas [BK, BV] ["dst", "ik", "iv", "safe_ik", "safe_iv"]
      [(.nat, [BK], "qk"), (.nat, [BV], "qv"), (.real, [], "sk"), (.real, [], "zk"), (.real, [], "sv"), (.real, [], "zv")]
      [(.real, [BV], "v"), (.real, [BK], "k"), (.real, [], "v0"), (.real, [], "k0"),
       (.int, [BV], "iv"), (.int, [BK], "ik")]
      (((original8Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV).surfaceBody.drop 11).take 28) =
    Bool.true := by
  dsimp only [original8Kernel, ComputeKernel.surfaceBody, List.drop, List.take]
  repeat (apply fpCheckPureBlockHas_cons; · simp [fpExprPureSafe, fpComputeOpPureSafe, fpOpPureSafe, envLookup, TileShape.axisDim])
  apply fpCheckPureBlockHas_nil
  simp [envLookup]

set_option maxHeartbeats 8000000 in
private theorem kvP8_lockstep {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (K V KC VC KSZ VSZ SRC DST : RegionName) (DK DV CK CV BK BV : Nat)
    (hDK : DK ≤ CK) (hDV : DV ≤ CV) (hB : KvQuantBackend M BK BV)
    (pid : Nat) (s₁ s₂ : FP.Structural.State α)
    (hAg : FPStateAgreeOn (fun r o => kvP8ReadDom SRC DST K V DK DV BK BV s₁.mem pid (r, o)) s₁ s₂)
    (hp1 : s₁.pids 0 = pid) :
    ∃ F₁ F₂,
      FP.Structural.exec M (original8Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV) s₁ = some F₁ ∧
      FP.Structural.exec M (original8Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV) s₂ = some F₂ ∧
      (∀ r o, ¬ kvQuantFoot DST KC VC KSZ VSZ CK CV BK BV s₁.mem pid (r, o) → F₁.mem r o = s₁.mem r o) ∧
      (∀ r o, ¬ kvQuantFoot DST KC VC KSZ VSZ CK CV BK BV s₁.mem pid (r, o) → F₂.mem r o = s₂.mem r o) ∧
      ∀ r o, kvQuantFoot DST KC VC KSZ VSZ CK CV BK BV s₁.mem pid (r, o) → F₁.mem r o = F₂.mem r o := by
  have hp2 : s₂.pids 0 = pid := by rw [← hAg.pids, hp1]
  let P := fun r o => kvP8ReadDom SRC DST K V DK DV BK BV s₁.mem pid (r, o)
  let srcZ : Int := (s₁.mem SRC pid).read .int
  let dstZ : Int := (s₁.mem DST pid).read .int
  have hSrcMem : s₁.mem SRC pid = s₂.mem SRC pid := hAg.mem (Or.inl (Or.inl ⟨rfl, rfl⟩))
  have hDstMem : s₁.mem DST pid = s₂.mem DST pid := hAg.mem (Or.inl (Or.inr ⟨rfl, rfl⟩))
  let prep (s : FP.Structural.State α) : FP.Structural.State α :=
    s |>.setReg "job" .int [] (fun _ => Int.ofNat pid)
      |>.setReg "src" .int [] (fun _ => srcZ)
      |>.setReg "dst" .int [] (fun _ => dstZ)
      |>.setReg "ik" .int [BK] (fun i => Int.ofNat i.1.val)
      |>.setReg "iv" .int [BV] (fun i => Int.ofNat i.1.val)
      |>.setReg "safe_ik" .int [BK] (fun i => if i.1.val < CK then Int.ofNat i.1.val else 0)
      |>.setReg "safe_iv" .int [BV] (fun i => if i.1.val < CV then Int.ofNat i.1.val else 0)
  have hAgP : FPStateAgreeOn P (prep s₁) (prep s₂) :=
    hAg |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
        |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
  -- 4 loads: k0, v0, k, v (stmts 7..10)
  obtain ⟨vk0Raw, hLk0_1, hLk0_2⟩ := fp_evalOp_load_region_none_agree (M := M) (p := some .fp32)
    (dt := .real) (sh := []) (reg := K) (pad := .zero)
    (off := .castIntToNat (.mul .int .nil (.ref .int [] "src") (.castNatToInt (.constNat DK))))
    (ov := fun _ => (srcZ * (DK : Int)).toNat)
    (by simp [FP.Structural.evalOp, prep, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex])
    (by simp [FP.Structural.evalOp, prep, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex])
    (fun _ => hAgP.mem (Or.inr (Or.inl ⟨rfl, Or.inl rfl⟩)))
  let vk0 : FP.Structural.Values α .real [] := fun i => M.fp32Load (vk0Raw i)
  let a₁ := (prep s₁).setReg "k0" .real [] vk0; let a₂ := (prep s₂).setReg "k0" .real [] vk0
  have hAgA : FPStateAgreeOn P a₁ a₂ := hAgP.setReg _ _ _ _
  obtain ⟨vv0Raw, hLv0_1, hLv0_2⟩ := fp_evalOp_load_region_none_agree (M := M) (p := some .fp32)
    (dt := .real) (sh := []) (reg := V) (pad := .zero)
    (off := .castIntToNat (.mul .int .nil (.ref .int [] "src") (.castNatToInt (.constNat DV))))
    (ov := fun _ => (srcZ * (DV : Int)).toNat)
    (by simp [FP.Structural.evalOp, a₁, prep, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex])
    (by simp [FP.Structural.evalOp, a₂, prep, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex])
    (fun _ => hAgA.mem (Or.inr (Or.inr ⟨rfl, Or.inl rfl⟩)))
  let vv0 : FP.Structural.Values α .real [] := fun i => M.fp32Load (vv0Raw i)
  let b₁ := a₁.setReg "v0" .real [] vv0; let b₂ := a₂.setReg "v0" .real [] vv0
  have hAgB : FPStateAgreeOn P b₁ b₂ := hAgA.setReg _ _ _ _
  let kOff : FP.Structural.Values α .nat [BK] := fun i => (srcZ * (DK : Int) + if i.1.val < CK then (i.1.val : Int) else 0).toNat
  let vOff : FP.Structural.Values α .nat [BV] := fun i => (srcZ * (DV : Int) + if i.1.val < CV then (i.1.val : Int) else 0).toNat
  let mkK : FP.Structural.Values α .bool [BK] := fun i => decide (i.1.val < DK)
  let mkV : FP.Structural.Values α .bool [BV] := fun i => decide (i.1.val < DV)
  obtain ⟨vkRaw, hLk1, hLk2⟩ := fp_evalOp_load_region_maskOther_agree (M := M) (p := some .fp32)
    (dt := .real) (sh := [BK]) (reg := K) (pad := .zero) (s₁ := b₁) (s₂ := b₂)
    (off := .castIntToNat (.add .int .scalarL (.mul .int .nil (.ref .int [] "src") (.castNatToInt (.constNat DK))) (.ref .int [BK] "safe_ik")))
    (m := .lt .int .scalarR (.ref .int [BK] "ik") (.castNatToInt (.constNat DK)))
    (oth := .broadcast (.const 0.0) [BK]) (ov := kOff) (mv := mkK)
    (othv := fun _ => M.literal (some .fp32) .real 0.0)
    (by have h1 : b₁.regs .int [] "src" = some (fun _ => srcZ) := by simp [b₁, a₁, prep]
        have h2 : b₁.regs .int [BK] "safe_ik" = some (fun i => if i.1.val < CK then Int.ofNat i.1.val else 0) := by simp [b₁, a₁, prep]
        simp only [FP.Structural.evalOp, h1, h2, bind, pure, Option.bind_some,
          FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, Option.some.injEq]
        funext i; dsimp only [kOff]; split <;> simp [Int.ofNat_eq_natCast])
    (by have h1 : b₂.regs .int [] "src" = some (fun _ => srcZ) := by simp [b₂, a₂, prep]
        have h2 : b₂.regs .int [BK] "safe_ik" = some (fun i => if i.1.val < CK then Int.ofNat i.1.val else 0) := by simp [b₂, a₂, prep]
        simp only [FP.Structural.evalOp, h1, h2, bind, pure, Option.bind_some,
          FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, Option.some.injEq]
        funext i; dsimp only [kOff]; split <;> simp [Int.ofNat_eq_natCast])
    (by have h1 : b₁.regs .int [BK] "ik" = some (fun i => Int.ofNat i.1.val) := by simp [b₁, a₁, prep]
        simp only [FP.Structural.evalOp, h1, FP.Structural.numericLt,
          bind, pure, Option.bind_some, Option.some.injEq]
        funext i; simp [mkK, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast])
    (by have h1 : b₂.regs .int [BK] "ik" = some (fun i => Int.ofNat i.1.val) := by simp [b₂, a₂, prep]
        simp only [FP.Structural.evalOp, h1, FP.Structural.numericLt,
          bind, pure, Option.bind_some, Option.some.injEq]
        funext i; simp [mkK, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast])
    (by simp [FP.Structural.evalOp]) (by simp [FP.Structural.evalOp])
    (fun i hi => by
      have hlt : i.1.val < DK := by simpa [mkK, decide_eq_true_eq] using hi
      have hck : i.1.val < CK := Nat.lt_of_lt_of_le hlt hDK
      exact hAgB.mem (Or.inr (Or.inl ⟨rfl, Or.inr ⟨i.1, hlt, by simp [kOff, hck, srcZ, Int.ofNat_eq_natCast]⟩⟩)))
  let vk : FP.Structural.Values α .real [BK] := fun i => M.fp32Load (vkRaw i)
  let c₁ := b₁.setReg "k" .real [BK] vk; let c₂ := b₂.setReg "k" .real [BK] vk
  have hAgC : FPStateAgreeOn P c₁ c₂ := hAgB.setReg _ _ _ _
  obtain ⟨vvRaw, hLv1, hLv2⟩ := fp_evalOp_load_region_maskOther_agree (M := M) (p := some .fp32)
    (dt := .real) (sh := [BV]) (reg := V) (pad := .zero) (s₁ := c₁) (s₂ := c₂)
    (off := .castIntToNat (.add .int .scalarL (.mul .int .nil (.ref .int [] "src") (.castNatToInt (.constNat DV))) (.ref .int [BV] "safe_iv")))
    (m := .lt .int .scalarR (.ref .int [BV] "iv") (.castNatToInt (.constNat DV)))
    (oth := .broadcast (.const 0.0) [BV]) (ov := vOff) (mv := mkV)
    (othv := fun _ => M.literal (some .fp32) .real 0.0)
    (by have h1 : c₁.regs .int [] "src" = some (fun _ => srcZ) := by simp [c₁, b₁, a₁, prep]
        have h2 : c₁.regs .int [BV] "safe_iv" = some (fun i => if i.1.val < CV then Int.ofNat i.1.val else 0) := by simp [c₁, b₁, a₁, prep]
        simp only [FP.Structural.evalOp, h1, h2, bind, pure, Option.bind_some,
          FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, Option.some.injEq]
        funext i; dsimp only [vOff]; split <;> simp [Int.ofNat_eq_natCast])
    (by have h1 : c₂.regs .int [] "src" = some (fun _ => srcZ) := by simp [c₂, b₂, a₂, prep]
        have h2 : c₂.regs .int [BV] "safe_iv" = some (fun i => if i.1.val < CV then Int.ofNat i.1.val else 0) := by simp [c₂, b₂, a₂, prep]
        simp only [FP.Structural.evalOp, h1, h2, bind, pure, Option.bind_some,
          FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, Option.some.injEq]
        funext i; dsimp only [vOff]; split <;> simp [Int.ofNat_eq_natCast])
    (by have h1 : c₁.regs .int [BV] "iv" = some (fun i => Int.ofNat i.1.val) := by simp [c₁, b₁, a₁, prep]
        simp only [FP.Structural.evalOp, h1, FP.Structural.numericLt,
          bind, pure, Option.bind_some, Option.some.injEq]
        funext i; simp [mkV, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast])
    (by have h1 : c₂.regs .int [BV] "iv" = some (fun i => Int.ofNat i.1.val) := by simp [c₂, b₂, a₂, prep]
        simp only [FP.Structural.evalOp, h1, FP.Structural.numericLt,
          bind, pure, Option.bind_some, Option.some.injEq]
        funext i; simp [mkV, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast])
    (by simp [FP.Structural.evalOp]) (by simp [FP.Structural.evalOp])
    (fun i hi => by
      have hlt : i.1.val < DV := by simpa [mkV, decide_eq_true_eq] using hi
      have hcv : i.1.val < CV := Nat.lt_of_lt_of_le hlt hDV
      exact hAgC.mem (Or.inr (Or.inr ⟨rfl, Or.inr ⟨i.1, hlt, by simp [vOff, hcv, srcZ, Int.ofNat_eq_natCast]⟩⟩)))
  let vv : FP.Structural.Values α .real [BV] := fun i => M.fp32Load (vvRaw i)
  let d₁ := c₁.setReg "v" .real [BV] vv; let d₂ := c₂.setReg "v" .real [BV] vv
  have hAgD : FPStateAgreeOn P d₁ d₂ := hAgC.setReg _ _ _ _
  have hPresD : FPRegsPresent
      [(.real, [BV], "v"), (.real, [BK], "k"), (.real, [], "v0"), (.real, [], "k0"),
       (.int, [BV], "iv"), (.int, [BK], "ik")] d₁ :=
    fpRegsPresent_cons (by simp [d₁]) (fpRegsPresent_cons (by simp [d₁, c₁])
      (fpRegsPresent_cons (by simp [d₁, c₁, b₁]) (fpRegsPresent_cons (by simp [d₁, c₁, b₁, a₁])
        (fpRegsPresent_cons (by simp [d₁, c₁, b₁, a₁, prep])
          (fpRegsPresent_cons (by simp [d₁, c₁, b₁, a₁, prep]) (fpRegsPresent_nil d₁))))))
  have hPos : ∀ d ∈ ([BK, BV] : List Nat), 0 < d := by
    intro d hd; simp only [List.mem_cons, List.not_mem_nil, or_false] at hd
    rcases hd with rfl | rfl; exact hB.hBK; exact hB.hBV
  obtain ⟨m₁, m₂, hMid1, hMid2, hmm1, hmm2, hAgM, hWantM, hKeepM⟩ :=
    fp_run_checkPureBlockHas hB hPos (kvP8_mid_pure K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV) hPresD hAgD
  obtain ⟨F₁, F₂, hSt1, hSt2, hW1, hW2, hEqF⟩ :=
    kvQuant_stores6_lockstep M DST KC VC KSZ VSZ CK CV BK BV pid P s₁.mem m₁ m₂ hAgM dstZ rfl
      (by rw [hKeepM "dst" (by simp)]; simp [d₁, c₁, b₁, a₁, prep])
      (by rw [hKeepM "ik" (by simp)]; simp [d₁, c₁, b₁, a₁, prep])
      (by rw [hKeepM "iv" (by simp)]; simp [d₁, c₁, b₁, a₁, prep])
      (by rw [hKeepM "safe_ik" (by simp)]; simp [d₁, c₁, b₁, a₁, prep])
      (by rw [hKeepM "safe_iv" (by simp)]; simp [d₁, c₁, b₁, a₁, prep])
      (hWantM .nat [BK] "qk" (by simp)) (hWantM .nat [BV] "qv" (by simp))
      (hWantM .real [] "sk" (by simp)) (hWantM .real [] "zk" (by simp))
      (hWantM .real [] "sv" (by simp)) (hWantM .real [] "zv" (by simp))
  let kBody := (original8Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV).surfaceBody
  have hLd1 : FP.Structural.run M ((kBody.drop 7).take 4) (prep s₁) = some d₁ := by
    change FP.Structural.run M [_, _, _, _] (prep s₁) = some d₁
    rw [fp_run_cons_some (fp_step_assign_some (v := vk0) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLk0_1, vk0]))]
    change FP.Structural.run M [_, _, _] a₁ = some d₁
    rw [fp_run_cons_some (fp_step_assign_some (v := vv0) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLv0_1, vv0]))]
    change FP.Structural.run M [_, _] b₁ = some d₁
    rw [fp_run_cons_some (fp_step_assign_some (v := vk) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLk1, vk]))]
    change FP.Structural.run M [_] c₁ = some d₁
    rw [fp_run_cons_some (fp_step_assign_some (v := vv) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLv1, vv]))]
    exact fp_run_nil_some d₁
  have hLd2 : FP.Structural.run M ((kBody.drop 7).take 4) (prep s₂) = some d₂ := by
    change FP.Structural.run M [_, _, _, _] (prep s₂) = some d₂
    rw [fp_run_cons_some (fp_step_assign_some (v := vk0) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLk0_2, vk0]))]
    change FP.Structural.run M [_, _, _] a₂ = some d₂
    rw [fp_run_cons_some (fp_step_assign_some (v := vv0) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLv0_2, vv0]))]
    change FP.Structural.run M [_, _] b₂ = some d₂
    rw [fp_run_cons_some (fp_step_assign_some (v := vk) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLk2, vk]))]
    change FP.Structural.run M [_] c₂ = some d₂
    rw [fp_run_cons_some (fp_step_assign_some (v := vv) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLv2, vv]))]
    exact fp_run_nil_some d₂
  have hSplit : kBody = kBody.take 7 ++ (kBody.drop 7).take 4 ++ (kBody.drop 11).take 28 ++ kBody.drop 39 :=
    list_split4 kBody 7 11 39 (by decide) (by decide)
  refine ⟨F₁, F₂, ?_, ?_,
    fun r o hnot => by rw [hW1 r o hnot, hmm1]; rfl,
    fun r o hnot => by rw [hW2 r o hnot, hmm2]; rfl, hEqF⟩
  · change FP.Structural.run M kBody s₁ = some F₁; rw [hSplit]
    exact fp_run_append_some (fp_run_append_some (fp_run_append_some
      (kvQuant_pre7_lockstep M SRC DST CK CV BK BV pid srcZ dstZ s₁ hp1 rfl rfl) hLd1) hMid1) hSt1
  · change FP.Structural.run M kBody s₂ = some F₂; rw [hSplit]
    exact fp_run_append_some (fp_run_append_some (fp_run_append_some
      (kvQuant_pre7_lockstep M SRC DST CK CV BK BV pid srcZ dstZ s₂ hp2 (by rw [← hSrcMem]) (by rw [← hDstMem])) hLd2) hMid2) hSt2

/-- Row 6 (`kv_cache_filling` policy 8): opaque-FP whole-grid indirect structural contract on
`original8Kernel` under `KvCacheValidMetaFP` and `KvQuantBackend` (zero FP laws, zero self-premises). -/
theorem kv_cache_filling_p8_structural {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (K V KC VC KSZ VSZ SRC DST : RegionName) (DK DV CK CV BK BV G totalSlots : Nat)
    (hDK : DK ≤ CK) (hDV : DV ≤ CV) (hB : KvQuantBackend M BK BV)
    (s : FP.Structural.State α)
    (hMeta : KvCacheValidMetaFP SRC DST KC VC KSZ VSZ G totalSlots s.mem) :
    GridStructuralIndirectFP M (original8Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV) G
      (fun m p => kvQuantFoot DST KC VC KSZ VSZ CK CV BK BV m p.val)
      (fun p => kvP8ReadDom SRC DST K V DK DV BK BV s.mem p.val)
      (kvQuantAlloc KC VC KSZ VSZ totalSlots CK CV) s := by
  refine GridStructuralIndirectFP.ofProgram
    (fp_grid1D_ofLockstep fun p s₁ s₂ hAg hp hmem => by
      rw [← hmem] at hAg ⊢
      exact kvP8_lockstep M K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV hDK hDV hB p.val s₁ s₂ hAg hp)
    (kvQuant_disjoint hMeta)
    (fun p a ha => kv_cache_filling_p8_foot_inBounds SRC DST KC VC KSZ VSZ CK CV BK BV G totalSlots s.mem hMeta p a ha)

set_option maxHeartbeats 12000000 in
private theorem kvP4_mid_pure (K V KC VC KSZ VSZ SRC DST : RegionName) (DK DV CK CV BK BV : Nat) :
    fpCheckPureBlockHas [BK, BV] ["dst", "ik", "iv", "safe_ik", "safe_iv"]
      [(.nat, [BK], "qk"), (.nat, [BV], "qv"), (.real, [], "sk"), (.real, [], "zk"), (.real, [], "sv"), (.real, [], "zv")]
      [(.real, [BV], "v2"), (.real, [BV], "v1"), (.real, [BK], "k2"), (.real, [BK], "k1"),
       (.real, [], "v20"), (.real, [], "v10"), (.real, [], "k20"), (.real, [], "k10"),
       (.int, [BV], "iv"), (.int, [BK], "ik")]
      (((original4Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV).surfaceBody.drop 19).take 62) =
    Bool.true := by
  dsimp only [original4Kernel, ComputeKernel.surfaceBody, List.drop, List.take]
  repeat (apply fpCheckPureBlockHas_cons; · simp [fpExprPureSafe, fpComputeOpPureSafe, fpOpPureSafe, envLookup, TileShape.axisDim])
  apply fpCheckPureBlockHas_nil
  simp [envLookup]

set_option maxHeartbeats 12000000 in
private theorem kvP4_lockstep {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (K V KC VC KSZ VSZ SRC DST : RegionName) (DK DV CK CV BK BV : Nat)
    (hB : KvQuantBackend M BK BV) (pid : Nat) (s₁ s₂ : FP.Structural.State α)
    (hAg : FPStateAgreeOn (fun r o => kvP4ReadDom SRC DST K V DK DV CK CV BK BV s₁.mem pid (r, o)) s₁ s₂)
    (hp1 : s₁.pids 0 = pid) :
    ∃ F₁ F₂,
      FP.Structural.exec M (original4Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV) s₁ = some F₁ ∧
      FP.Structural.exec M (original4Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV) s₂ = some F₂ ∧
      (∀ r o, ¬ kvQuantFoot DST KC VC KSZ VSZ CK CV BK BV s₁.mem pid (r, o) → F₁.mem r o = s₁.mem r o) ∧
      (∀ r o, ¬ kvQuantFoot DST KC VC KSZ VSZ CK CV BK BV s₁.mem pid (r, o) → F₂.mem r o = s₂.mem r o) ∧
      ∀ r o, kvQuantFoot DST KC VC KSZ VSZ CK CV BK BV s₁.mem pid (r, o) → F₁.mem r o = F₂.mem r o := by
  have hp2 : s₂.pids 0 = pid := by rw [← hAg.pids, hp1]
  let P := fun r o => kvP4ReadDom SRC DST K V DK DV CK CV BK BV s₁.mem pid (r, o)
  let srcZ : Int := (s₁.mem SRC pid).read .int
  let dstZ : Int := (s₁.mem DST pid).read .int
  have hSrcMem : s₁.mem SRC pid = s₂.mem SRC pid := hAg.mem (Or.inl (Or.inl ⟨rfl, rfl⟩))
  have hDstMem : s₁.mem DST pid = s₂.mem DST pid := hAg.mem (Or.inl (Or.inr ⟨rfl, rfl⟩))
  let prep (s : FP.Structural.State α) : FP.Structural.State α :=
    s |>.setReg "job" .int [] (fun _ => Int.ofNat pid)
      |>.setReg "src" .int [] (fun _ => srcZ)
      |>.setReg "dst" .int [] (fun _ => dstZ)
      |>.setReg "ik" .int [BK] (fun i => Int.ofNat i.1.val)
      |>.setReg "iv" .int [BV] (fun i => Int.ofNat i.1.val)
      |>.setReg "safe_ik" .int [BK] (fun i => if i.1.val < CK then Int.ofNat i.1.val else 0)
      |>.setReg "safe_iv" .int [BV] (fun i => if i.1.val < CV then Int.ofNat i.1.val else 0)
  have hAgP : FPStateAgreeOn P (prep s₁) (prep s₂) :=
    hAg |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
        |>.setReg _ _ _ _ |>.setReg _ _ _ _ |>.setReg _ _ _ _
  -- 4 scalar padding loads: k10, k20, v10, v20 (stmts 7..10)
  obtain ⟨vk10Raw, hLk10_1, hLk10_2⟩ := fp_evalOp_load_region_none_agree (M := M) (p := some .fp32)
    (dt := .real) (sh := []) (reg := K) (pad := .zero)
    (off := .castIntToNat (.mul .int .nil (.ref .int [] "src") (.castNatToInt (.constNat DK))))
    (ov := fun _ => (srcZ * (DK : Int)).toNat)
    (by simp [FP.Structural.evalOp, prep, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex])
    (by simp [FP.Structural.evalOp, prep, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex])
    (fun _ => hAgP.mem (Or.inr (Or.inl ⟨rfl, Or.inl (Or.inl rfl)⟩)))
  let vk10 : FP.Structural.Values α .real [] := fun i => M.fp32Load (vk10Raw i)
  let a1₁ := (prep s₁).setReg "k10" .real [] vk10; let a1₂ := (prep s₂).setReg "k10" .real [] vk10
  have hAgA1 : FPStateAgreeOn P a1₁ a1₂ := hAgP.setReg _ _ _ _
  obtain ⟨vk20Raw, hLk20_1, hLk20_2⟩ := fp_evalOp_load_region_none_agree (M := M) (p := some .fp32)
    (dt := .real) (sh := []) (reg := K) (pad := .zero)
    (off := .castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "src") (.castNatToInt (.constNat DK))) (.castNatToInt (.constNat CK))))
    (ov := fun _ => (srcZ * (DK : Int) + (CK : Int)).toNat)
    (by simp [FP.Structural.evalOp, a1₁, prep, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex])
    (by simp [FP.Structural.evalOp, a1₂, prep, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex])
    (fun _ => hAgA1.mem (Or.inr (Or.inl ⟨rfl, Or.inl (Or.inr rfl)⟩)))
  let vk20 : FP.Structural.Values α .real [] := fun i => M.fp32Load (vk20Raw i)
  let a2₁ := a1₁.setReg "k20" .real [] vk20; let a2₂ := a1₂.setReg "k20" .real [] vk20
  have hAgA2 : FPStateAgreeOn P a2₁ a2₂ := hAgA1.setReg _ _ _ _
  obtain ⟨vv10Raw, hLv10_1, hLv10_2⟩ := fp_evalOp_load_region_none_agree (M := M) (p := some .fp32)
    (dt := .real) (sh := []) (reg := V) (pad := .zero)
    (off := .castIntToNat (.mul .int .nil (.ref .int [] "src") (.castNatToInt (.constNat DV))))
    (ov := fun _ => (srcZ * (DV : Int)).toNat)
    (by simp [FP.Structural.evalOp, a2₁, a1₁, prep, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex])
    (by simp [FP.Structural.evalOp, a2₂, a1₂, prep, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex])
    (fun _ => hAgA2.mem (Or.inr (Or.inr ⟨rfl, Or.inl (Or.inl rfl)⟩)))
  let vv10 : FP.Structural.Values α .real [] := fun i => M.fp32Load (vv10Raw i)
  let a3₁ := a2₁.setReg "v10" .real [] vv10; let a3₂ := a2₂.setReg "v10" .real [] vv10
  have hAgA3 : FPStateAgreeOn P a3₁ a3₂ := hAgA2.setReg _ _ _ _
  obtain ⟨vv20Raw, hLv20_1, hLv20_2⟩ := fp_evalOp_load_region_none_agree (M := M) (p := some .fp32)
    (dt := .real) (sh := []) (reg := V) (pad := .zero)
    (off := .castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] "src") (.castNatToInt (.constNat DV))) (.castNatToInt (.constNat CV))))
    (ov := fun _ => (srcZ * (DV : Int) + (CV : Int)).toNat)
    (by simp [FP.Structural.evalOp, a3₁, a2₁, a1₁, prep, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex])
    (by simp [FP.Structural.evalOp, a3₂, a2₂, a1₂, prep, FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex])
    (fun _ => hAgA3.mem (Or.inr (Or.inr ⟨rfl, Or.inl (Or.inr rfl)⟩)))
  let vv20 : FP.Structural.Values α .real [] := fun i => M.fp32Load (vv20Raw i)
  let a4₁ := a3₁.setReg "v20" .real [] vv20; let a4₂ := a3₂.setReg "v20" .real [] vv20
  have hAgA4 : FPStateAgreeOn P a4₁ a4₂ := hAgA3.setReg _ _ _ _
  -- 4 vector loads + casts: k1, k2, v1, v2 (stmts 11..18)
  let k1Off : FP.Structural.Values α .nat [BK] := fun i => (srcZ * (DK : Int) + if i.1.val < CK then (i.1.val : Int) else 0).toNat
  let k2Off : FP.Structural.Values α .nat [BK] := fun i => (srcZ * (DK : Int) + (CK : Int) + if i.1.val < CK then (i.1.val : Int) else 0).toNat
  let v1Off : FP.Structural.Values α .nat [BV] := fun i => (srcZ * (DV : Int) + if i.1.val < CV then (i.1.val : Int) else 0).toNat
  let v2Off : FP.Structural.Values α .nat [BV] := fun i => (srcZ * (DV : Int) + (CV : Int) + if i.1.val < CV then (i.1.val : Int) else 0).toNat
  let mkK : FP.Structural.Values α .bool [BK] := fun i => decide (i.1.val < CK)
  let mkV : FP.Structural.Values α .bool [BV] := fun i => decide (i.1.val < CV)
  let castR {sh : TileShape} (v : FP.Structural.Values α .real sh) : FP.Structural.Values α .real sh :=
    fun i => FP.Structural.ofFloat .real (M.cast (some .fp32) .real .real (FP.Structural.toFloat .real (v i)))
  obtain ⟨vk1Raw, hLk1_1, hLk1_2⟩ := fp_evalOp_load_region_maskOther_agree (M := M) (p := some .fp32)
    (dt := .real) (sh := [BK]) (reg := K) (pad := .zero) (s₁ := a4₁) (s₂ := a4₂)
    (off := .castIntToNat (.add .int .scalarL (.mul .int .nil (.ref .int [] "src") (.castNatToInt (.constNat DK))) (.ref .int [BK] "safe_ik")))
    (m := .lt .int .scalarR (.ref .int [BK] "ik") (.castNatToInt (.constNat CK)))
    (oth := .broadcast (.const 0.0) [BK]) (ov := k1Off) (mv := mkK)
    (othv := fun _ => M.literal (some .fp32) .real 0.0)
    (by have h1 : a4₁.regs .int [] "src" = some (fun _ => srcZ) := by simp [a4₁, a3₁, a2₁, a1₁, prep]
        have h2 : a4₁.regs .int [BK] "safe_ik" = some (fun i => if i.1.val < CK then Int.ofNat i.1.val else 0) := by simp [a4₁, a3₁, a2₁, a1₁, prep]
        simp only [FP.Structural.evalOp, h1, h2, bind, pure, Option.bind_some,
          FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, Option.some.injEq]
        funext i; dsimp only [k1Off]; split <;> simp [Int.ofNat_eq_natCast])
    (by have h1 : a4₂.regs .int [] "src" = some (fun _ => srcZ) := by simp [a4₂, a3₂, a2₂, a1₂, prep]
        have h2 : a4₂.regs .int [BK] "safe_ik" = some (fun i => if i.1.val < CK then Int.ofNat i.1.val else 0) := by simp [a4₂, a3₂, a2₂, a1₂, prep]
        simp only [FP.Structural.evalOp, h1, h2, bind, pure, Option.bind_some,
          FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, Option.some.injEq]
        funext i; dsimp only [k1Off]; split <;> simp [Int.ofNat_eq_natCast])
    (by have h1 : a4₁.regs .int [BK] "ik" = some (fun i => Int.ofNat i.1.val) := by simp [a4₁, a3₁, a2₁, a1₁, prep]
        simp only [FP.Structural.evalOp, h1, FP.Structural.numericLt,
          bind, pure, Option.bind_some, Option.some.injEq]
        funext i; simp [mkK, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast])
    (by have h1 : a4₂.regs .int [BK] "ik" = some (fun i => Int.ofNat i.1.val) := by simp [a4₂, a3₂, a2₂, a1₂, prep]
        simp only [FP.Structural.evalOp, h1, FP.Structural.numericLt,
          bind, pure, Option.bind_some, Option.some.injEq]
        funext i; simp [mkK, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast])
    (by simp [FP.Structural.evalOp]) (by simp [FP.Structural.evalOp])
    (fun i hi => by
      have hlt : i.1.val < CK := by simpa [mkK, decide_eq_true_eq] using hi
      exact hAgA4.mem (Or.inr (Or.inl ⟨rfl, Or.inr ⟨i.1, hlt, Or.inl (by simp [k1Off, hlt, srcZ, Int.ofNat_eq_natCast])⟩⟩)))
  let vk1L : FP.Structural.Values α .real [BK] := fun i => M.fp32Load (vk1Raw i)
  let b1₁ := (a4₁.setReg "__veritile_load_0" .real [BK] vk1L).setReg "k1" .real [BK] (castR vk1L)
  let b1₂ := (a4₂.setReg "__veritile_load_0" .real [BK] vk1L).setReg "k1" .real [BK] (castR vk1L)
  have hAgB1 : FPStateAgreeOn P b1₁ b1₂ := (hAgA4.setReg _ _ _ _).setReg _ _ _ _
  obtain ⟨vk2Raw, hLk2_1, hLk2_2⟩ := fp_evalOp_load_region_maskOther_agree (M := M) (p := some .fp32)
    (dt := .real) (sh := [BK]) (reg := K) (pad := .zero) (s₁ := b1₁) (s₂ := b1₂)
    (off := .castIntToNat (.add .int .scalarL (.add .int .nil (.mul .int .nil (.ref .int [] "src") (.castNatToInt (.constNat DK))) (.castNatToInt (.constNat CK))) (.ref .int [BK] "safe_ik")))
    (m := .lt .int .scalarR (.ref .int [BK] "ik") (.castNatToInt (.constNat CK)))
    (oth := .broadcast (.const 0.0) [BK]) (ov := k2Off) (mv := mkK)
    (othv := fun _ => M.literal (some .fp32) .real 0.0)
    (by have h1 : b1₁.regs .int [] "src" = some (fun _ => srcZ) := by simp [b1₁, a4₁, a3₁, a2₁, a1₁, prep]
        have h2 : b1₁.regs .int [BK] "safe_ik" = some (fun i => if i.1.val < CK then Int.ofNat i.1.val else 0) := by simp [b1₁, a4₁, a3₁, a2₁, a1₁, prep]
        simp only [FP.Structural.evalOp, h1, h2, bind, pure, Option.bind_some,
          FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, Option.some.injEq]
        funext i; dsimp only [k2Off]; split <;> simp [Int.ofNat_eq_natCast])
    (by have h1 : b1₂.regs .int [] "src" = some (fun _ => srcZ) := by simp [b1₂, a4₂, a3₂, a2₂, a1₂, prep]
        have h2 : b1₂.regs .int [BK] "safe_ik" = some (fun i => if i.1.val < CK then Int.ofNat i.1.val else 0) := by simp [b1₂, a4₂, a3₂, a2₂, a1₂, prep]
        simp only [FP.Structural.evalOp, h1, h2, bind, pure, Option.bind_some,
          FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, Option.some.injEq]
        funext i; dsimp only [k2Off]; split <;> simp [Int.ofNat_eq_natCast])
    (by have h1 : b1₁.regs .int [BK] "ik" = some (fun i => Int.ofNat i.1.val) := by simp [b1₁, a4₁, a3₁, a2₁, a1₁, prep]
        simp only [FP.Structural.evalOp, h1, FP.Structural.numericLt,
          bind, pure, Option.bind_some, Option.some.injEq]
        funext i; simp [mkK, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast])
    (by have h1 : b1₂.regs .int [BK] "ik" = some (fun i => Int.ofNat i.1.val) := by simp [b1₂, a4₂, a3₂, a2₂, a1₂, prep]
        simp only [FP.Structural.evalOp, h1, FP.Structural.numericLt,
          bind, pure, Option.bind_some, Option.some.injEq]
        funext i; simp [mkK, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast])
    (by simp [FP.Structural.evalOp]) (by simp [FP.Structural.evalOp])
    (fun i hi => by
      have hlt : i.1.val < CK := by simpa [mkK, decide_eq_true_eq] using hi
      exact hAgB1.mem (Or.inr (Or.inl ⟨rfl, Or.inr ⟨i.1, hlt, Or.inr (by simp [k2Off, hlt, srcZ, Int.ofNat_eq_natCast])⟩⟩)))
  let vk2L : FP.Structural.Values α .real [BK] := fun i => M.fp32Load (vk2Raw i)
  let b2₁ := (b1₁.setReg "__veritile_load_1" .real [BK] vk2L).setReg "k2" .real [BK] (castR vk2L)
  let b2₂ := (b1₂.setReg "__veritile_load_1" .real [BK] vk2L).setReg "k2" .real [BK] (castR vk2L)
  have hAgB2 : FPStateAgreeOn P b2₁ b2₂ := (hAgB1.setReg _ _ _ _).setReg _ _ _ _
  obtain ⟨vv1Raw, hLv1_1, hLv1_2⟩ := fp_evalOp_load_region_maskOther_agree (M := M) (p := some .fp32)
    (dt := .real) (sh := [BV]) (reg := V) (pad := .zero) (s₁ := b2₁) (s₂ := b2₂)
    (off := .castIntToNat (.add .int .scalarL (.mul .int .nil (.ref .int [] "src") (.castNatToInt (.constNat DV))) (.ref .int [BV] "safe_iv")))
    (m := .lt .int .scalarR (.ref .int [BV] "iv") (.castNatToInt (.constNat CV)))
    (oth := .broadcast (.const 0.0) [BV]) (ov := v1Off) (mv := mkV)
    (othv := fun _ => M.literal (some .fp32) .real 0.0)
    (by have h1 : b2₁.regs .int [] "src" = some (fun _ => srcZ) := by simp [b2₁, b1₁, a4₁, a3₁, a2₁, a1₁, prep]
        have h2 : b2₁.regs .int [BV] "safe_iv" = some (fun i => if i.1.val < CV then Int.ofNat i.1.val else 0) := by simp [b2₁, b1₁, a4₁, a3₁, a2₁, a1₁, prep]
        simp only [FP.Structural.evalOp, h1, h2, bind, pure, Option.bind_some,
          FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, Option.some.injEq]
        funext i; dsimp only [v1Off]; split <;> simp [Int.ofNat_eq_natCast])
    (by have h1 : b2₂.regs .int [] "src" = some (fun _ => srcZ) := by simp [b2₂, b1₂, a4₂, a3₂, a2₂, a1₂, prep]
        have h2 : b2₂.regs .int [BV] "safe_iv" = some (fun i => if i.1.val < CV then Int.ofNat i.1.val else 0) := by simp [b2₂, b1₂, a4₂, a3₂, a2₂, a1₂, prep]
        simp only [FP.Structural.evalOp, h1, h2, bind, pure, Option.bind_some,
          FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, Option.some.injEq]
        funext i; dsimp only [v1Off]; split <;> simp [Int.ofNat_eq_natCast])
    (by have h1 : b2₁.regs .int [BV] "iv" = some (fun i => Int.ofNat i.1.val) := by simp [b2₁, b1₁, a4₁, a3₁, a2₁, a1₁, prep]
        simp only [FP.Structural.evalOp, h1, FP.Structural.numericLt,
          bind, pure, Option.bind_some, Option.some.injEq]
        funext i; simp [mkV, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast])
    (by have h1 : b2₂.regs .int [BV] "iv" = some (fun i => Int.ofNat i.1.val) := by simp [b2₂, b1₂, a4₂, a3₂, a2₂, a1₂, prep]
        simp only [FP.Structural.evalOp, h1, FP.Structural.numericLt,
          bind, pure, Option.bind_some, Option.some.injEq]
        funext i; simp [mkV, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast])
    (by simp [FP.Structural.evalOp]) (by simp [FP.Structural.evalOp])
    (fun i hi => by
      have hlt : i.1.val < CV := by simpa [mkV, decide_eq_true_eq] using hi
      exact hAgB2.mem (Or.inr (Or.inr ⟨rfl, Or.inr ⟨i.1, hlt, Or.inl (by simp [v1Off, hlt, srcZ, Int.ofNat_eq_natCast])⟩⟩)))
  let vv1L : FP.Structural.Values α .real [BV] := fun i => M.fp32Load (vv1Raw i)
  let b3₁ := (b2₁.setReg "__veritile_load_2" .real [BV] vv1L).setReg "v1" .real [BV] (castR vv1L)
  let b3₂ := (b2₂.setReg "__veritile_load_2" .real [BV] vv1L).setReg "v1" .real [BV] (castR vv1L)
  have hAgB3 : FPStateAgreeOn P b3₁ b3₂ := (hAgB2.setReg _ _ _ _).setReg _ _ _ _
  obtain ⟨vv2Raw, hLv2_1, hLv2_2⟩ := fp_evalOp_load_region_maskOther_agree (M := M) (p := some .fp32)
    (dt := .real) (sh := [BV]) (reg := V) (pad := .zero) (s₁ := b3₁) (s₂ := b3₂)
    (off := .castIntToNat (.add .int .scalarL (.add .int .nil (.mul .int .nil (.ref .int [] "src") (.castNatToInt (.constNat DV))) (.castNatToInt (.constNat CV))) (.ref .int [BV] "safe_iv")))
    (m := .lt .int .scalarR (.ref .int [BV] "iv") (.castNatToInt (.constNat CV)))
    (oth := .broadcast (.const 0.0) [BV]) (ov := v2Off) (mv := mkV)
    (othv := fun _ => M.literal (some .fp32) .real 0.0)
    (by have h1 : b3₁.regs .int [] "src" = some (fun _ => srcZ) := by simp [b3₁, b2₁, b1₁, a4₁, a3₁, a2₁, a1₁, prep]
        have h2 : b3₁.regs .int [BV] "safe_iv" = some (fun i => if i.1.val < CV then Int.ofNat i.1.val else 0) := by simp [b3₁, b2₁, b1₁, a4₁, a3₁, a2₁, a1₁, prep]
        simp only [FP.Structural.evalOp, h1, h2, bind, pure, Option.bind_some,
          FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, Option.some.injEq]
        funext i; dsimp only [v2Off]; split <;> simp [Int.ofNat_eq_natCast])
    (by have h1 : b3₂.regs .int [] "src" = some (fun _ => srcZ) := by simp [b3₂, b2₂, b1₂, a4₂, a3₂, a2₂, a1₂, prep]
        have h2 : b3₂.regs .int [BV] "safe_iv" = some (fun i => if i.1.val < CV then Int.ofNat i.1.val else 0) := by simp [b3₂, b2₂, b1₂, a4₂, a3₂, a2₂, a1₂, prep]
        simp only [FP.Structural.evalOp, h1, h2, bind, pure, Option.bind_some,
          FP.Structural.bop, FP.Structural.numeric, Broadcast.leftIndex, Broadcast.rightIndex, Option.some.injEq]
        funext i; dsimp only [v2Off]; split <;> simp [Int.ofNat_eq_natCast])
    (by have h1 : b3₁.regs .int [BV] "iv" = some (fun i => Int.ofNat i.1.val) := by simp [b3₁, b2₁, b1₁, a4₁, a3₁, a2₁, a1₁, prep]
        simp only [FP.Structural.evalOp, h1, FP.Structural.numericLt,
          bind, pure, Option.bind_some, Option.some.injEq]
        funext i; simp [mkV, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast])
    (by have h1 : b3₂.regs .int [BV] "iv" = some (fun i => Int.ofNat i.1.val) := by simp [b3₂, b2₂, b1₂, a4₂, a3₂, a2₂, a1₂, prep]
        simp only [FP.Structural.evalOp, h1, FP.Structural.numericLt,
          bind, pure, Option.bind_some, Option.some.injEq]
        funext i; simp [mkV, FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, Int.ofNat_eq_natCast])
    (by simp [FP.Structural.evalOp]) (by simp [FP.Structural.evalOp])
    (fun i hi => by
      have hlt : i.1.val < CV := by simpa [mkV, decide_eq_true_eq] using hi
      exact hAgB3.mem (Or.inr (Or.inr ⟨rfl, Or.inr ⟨i.1, hlt, Or.inr (by simp [v2Off, hlt, srcZ, Int.ofNat_eq_natCast])⟩⟩)))
  let vv2L : FP.Structural.Values α .real [BV] := fun i => M.fp32Load (vv2Raw i)
  let d₁ := (b3₁.setReg "__veritile_load_3" .real [BV] vv2L).setReg "v2" .real [BV] (castR vv2L)
  let d₂ := (b3₂.setReg "__veritile_load_3" .real [BV] vv2L).setReg "v2" .real [BV] (castR vv2L)
  have hAgD : FPStateAgreeOn P d₁ d₂ := (hAgB3.setReg _ _ _ _).setReg _ _ _ _
  have hPresD : FPRegsPresent
      [(.real, [BV], "v2"), (.real, [BV], "v1"), (.real, [BK], "k2"), (.real, [BK], "k1"),
       (.real, [], "v20"), (.real, [], "v10"), (.real, [], "k20"), (.real, [], "k10"),
       (.int, [BV], "iv"), (.int, [BK], "ik")] d₁ :=
    fpRegsPresent_cons (by simp [d₁]) (fpRegsPresent_cons (by simp [d₁, b3₁])
      (fpRegsPresent_cons (by simp [d₁, b3₁, b2₁]) (fpRegsPresent_cons (by simp [d₁, b3₁, b2₁, b1₁])
        (fpRegsPresent_cons (by simp [d₁, b3₁, b2₁, b1₁, a4₁])
          (fpRegsPresent_cons (by simp [d₁, b3₁, b2₁, b1₁, a4₁, a3₁])
            (fpRegsPresent_cons (by simp [d₁, b3₁, b2₁, b1₁, a4₁, a3₁, a2₁])
              (fpRegsPresent_cons (by simp [d₁, b3₁, b2₁, b1₁, a4₁, a3₁, a2₁, a1₁])
                (fpRegsPresent_cons (by simp [d₁, b3₁, b2₁, b1₁, a4₁, a3₁, a2₁, a1₁, prep])
                  (fpRegsPresent_cons (by simp [d₁, b3₁, b2₁, b1₁, a4₁, a3₁, a2₁, a1₁, prep])
                    (fpRegsPresent_nil d₁))))))))))
  have hPos : ∀ d ∈ ([BK, BV] : List Nat), 0 < d := by
    intro d hd; simp only [List.mem_cons, List.not_mem_nil, or_false] at hd
    rcases hd with rfl | rfl; exact hB.hBK; exact hB.hBV
  obtain ⟨m₁, m₂, hMid1, hMid2, hmm1, hmm2, hAgM, hWantM, hKeepM⟩ :=
    fp_run_checkPureBlockHas hB hPos (kvP4_mid_pure K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV) hPresD hAgD
  obtain ⟨F₁, F₂, hSt1, hSt2, hW1, hW2, hEqF⟩ :=
    kvQuant_stores6_lockstep M DST KC VC KSZ VSZ CK CV BK BV pid P s₁.mem m₁ m₂ hAgM dstZ rfl
      (by rw [hKeepM "dst" (by simp)]; simp [d₁, b3₁, b2₁, b1₁, a4₁, a3₁, a2₁, a1₁, prep])
      (by rw [hKeepM "ik" (by simp)]; simp [d₁, b3₁, b2₁, b1₁, a4₁, a3₁, a2₁, a1₁, prep])
      (by rw [hKeepM "iv" (by simp)]; simp [d₁, b3₁, b2₁, b1₁, a4₁, a3₁, a2₁, a1₁, prep])
      (by rw [hKeepM "safe_ik" (by simp)]; simp [d₁, b3₁, b2₁, b1₁, a4₁, a3₁, a2₁, a1₁, prep])
      (by rw [hKeepM "safe_iv" (by simp)]; simp [d₁, b3₁, b2₁, b1₁, a4₁, a3₁, a2₁, a1₁, prep])
      (hWantM .nat [BK] "qk" (by simp)) (hWantM .nat [BV] "qv" (by simp))
      (hWantM .real [] "sk" (by simp)) (hWantM .real [] "zk" (by simp))
      (hWantM .real [] "sv" (by simp)) (hWantM .real [] "zv" (by simp))
  let kBody := (original4Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV).surfaceBody
  have hLd1 : FP.Structural.run M ((kBody.drop 7).take 12) (prep s₁) = some d₁ := by
    change FP.Structural.run M [_, _, _, _, _, _, _, _, _, _, _, _] (prep s₁) = some d₁
    rw [fp_run_cons_some (fp_step_assign_some (v := vk10) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLk10_1, vk10]))]
    change FP.Structural.run M [_, _, _, _, _, _, _, _, _, _, _] a1₁ = some d₁
    rw [fp_run_cons_some (fp_step_assign_some (v := vk20) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLk20_1, vk20]))]
    change FP.Structural.run M [_, _, _, _, _, _, _, _, _, _] a2₁ = some d₁
    rw [fp_run_cons_some (fp_step_assign_some (v := vv10) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLv10_1, vv10]))]
    change FP.Structural.run M [_, _, _, _, _, _, _, _, _] a3₁ = some d₁
    rw [fp_run_cons_some (fp_step_assign_some (v := vv20) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLv20_1, vv20]))]
    change FP.Structural.run M [_, _, _, _, _, _, _, _] a4₁ = some d₁
    rw [fp_run_cons_some (fp_step_assign_some (v := vk1L) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLk1_1, vk1L]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := castR vk1L) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, castR]))]
    change FP.Structural.run M [_, _, _, _, _, _] b1₁ = some d₁
    rw [fp_run_cons_some (fp_step_assign_some (v := vk2L) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLk2_1, vk2L]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := castR vk2L) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, castR]))]
    change FP.Structural.run M [_, _, _, _] b2₁ = some d₁
    rw [fp_run_cons_some (fp_step_assign_some (v := vv1L) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLv1_1, vv1L]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := castR vv1L) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, castR]))]
    change FP.Structural.run M [_, _] b3₁ = some d₁
    rw [fp_run_cons_some (fp_step_assign_some (v := vv2L) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLv2_1, vv2L]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := castR vv2L) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, castR]))]
    exact fp_run_nil_some d₁
  have hLd2 : FP.Structural.run M ((kBody.drop 7).take 12) (prep s₂) = some d₂ := by
    change FP.Structural.run M [_, _, _, _, _, _, _, _, _, _, _, _] (prep s₂) = some d₂
    rw [fp_run_cons_some (fp_step_assign_some (v := vk10) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLk10_2, vk10]))]
    change FP.Structural.run M [_, _, _, _, _, _, _, _, _, _, _] a1₂ = some d₂
    rw [fp_run_cons_some (fp_step_assign_some (v := vk20) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLk20_2, vk20]))]
    change FP.Structural.run M [_, _, _, _, _, _, _, _, _, _] a2₂ = some d₂
    rw [fp_run_cons_some (fp_step_assign_some (v := vv10) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLv10_2, vv10]))]
    change FP.Structural.run M [_, _, _, _, _, _, _, _, _] a3₂ = some d₂
    rw [fp_run_cons_some (fp_step_assign_some (v := vv20) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLv20_2, vv20]))]
    change FP.Structural.run M [_, _, _, _, _, _, _, _] a4₂ = some d₂
    rw [fp_run_cons_some (fp_step_assign_some (v := vk1L) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLk1_2, vk1L]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := castR vk1L) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, castR]))]
    change FP.Structural.run M [_, _, _, _, _, _] b1₂ = some d₂
    rw [fp_run_cons_some (fp_step_assign_some (v := vk2L) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLk2_2, vk2L]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := castR vk2L) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, castR]))]
    change FP.Structural.run M [_, _, _, _] b2₂ = some d₂
    rw [fp_run_cons_some (fp_step_assign_some (v := vv1L) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLv1_2, vv1L]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := castR vv1L) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, castR]))]
    change FP.Structural.run M [_, _] b3₂ = some d₂
    rw [fp_run_cons_some (fp_step_assign_some (v := vv2L) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, hLv2_2, vv2L]))]
    rw [fp_run_cons_some (fp_step_assign_some (v := castR vv2L) (by simp [FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp, castR]))]
    exact fp_run_nil_some d₂
  have hSplit : kBody = kBody.take 7 ++ (kBody.drop 7).take 12 ++ (kBody.drop 19).take 62 ++ kBody.drop 81 :=
    list_split4 kBody 7 19 81 (by decide) (by decide)
  refine ⟨F₁, F₂, ?_, ?_,
    fun r o hnot => by rw [hW1 r o hnot, hmm1]; rfl,
    fun r o hnot => by rw [hW2 r o hnot, hmm2]; rfl, hEqF⟩
  · change FP.Structural.run M kBody s₁ = some F₁; rw [hSplit]
    exact fp_run_append_some (fp_run_append_some (fp_run_append_some
      (kvQuant_pre7_lockstep M SRC DST CK CV BK BV pid srcZ dstZ s₁ hp1 rfl rfl) hLd1) hMid1) hSt1
  · change FP.Structural.run M kBody s₂ = some F₂; rw [hSplit]
    exact fp_run_append_some (fp_run_append_some (fp_run_append_some
      (kvQuant_pre7_lockstep M SRC DST CK CV BK BV pid srcZ dstZ s₂ hp2 (by rw [← hSrcMem]) (by rw [← hDstMem])) hLd2) hMid2) hSt2

/-- Row 6 (`kv_cache_filling` policy 4): opaque-FP whole-grid indirect structural contract on
`original4Kernel` under `KvCacheValidMetaFP` and `KvQuantBackend` (zero FP laws, zero self-premises). -/
theorem kv_cache_filling_p4_structural {α : Type} [Inhabited α] (M : FP.Structural.Algebra α)
    (K V KC VC KSZ VSZ SRC DST : RegionName) (DK DV CK CV BK BV G totalSlots : Nat)
    (hB : KvQuantBackend M BK BV) (s : FP.Structural.State α)
    (hMeta : KvCacheValidMetaFP SRC DST KC VC KSZ VSZ G totalSlots s.mem) :
    GridStructuralIndirectFP M (original4Kernel K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV) G
      (fun m p => kvQuantFoot DST KC VC KSZ VSZ CK CV BK BV m p.val)
      (fun p => kvP4ReadDom SRC DST K V DK DV CK CV BK BV s.mem p.val)
      (kvQuantAlloc KC VC KSZ VSZ totalSlots CK CV) s := by
  refine GridStructuralIndirectFP.ofProgram
    (fp_grid1D_ofLockstep fun p s₁ s₂ hAg hp hmem => by
      rw [← hmem] at hAg ⊢
      exact kvP4_lockstep M K V KC VC KSZ VSZ SRC DST DK DV CK CV BK BV hB p.val s₁ s₂ hAg hp)
    (kvQuant_disjoint hMeta)
    (fun p a ha => kv_cache_filling_p4_foot_inBounds SRC DST KC VC KSZ VSZ CK CV BK BV G totalSlots s.mem hMeta p a ha)

end KvCacheFillingRow

/-! ## Section 11 — Concrete Zero-Binder Non-Vacuity Witnesses & Axiom/Trust Audits

Every row in Batch 7 has concrete zero-binder witnesses discharging all premises (launch
existence, exterior frame, tight per-program read locality, merged read locality, and
wrapper-allocated in-bounds write containment). For compute-level opaque-FP rows (`isfinite_kernel`,
`uniform_sampling`, and `kv_cache_filling` policies 8 and 4), the witness instantiates `α := Unit`
with `unitFPAlgebra`, establishing that zero floating-point algebraic laws are required. -/

section Witnesses

/-- Lawless opaque-FP algebra on `Unit`, witnessing non-vacuity of all `FP.Structural`
contracts without any floating-point algebraic assumptions. -/
private def unitFPAlgebra : FP.Structural.Algebra Unit where
  literal := fun _ _ _ => ()
  negInf := ()
  binary := fun _ _ _ _ _ => ()
  fma := fun _ => some (fun _ _ _ => ())
  unary := fun _ _ _ => ()
  isFinite := fun _ => some (fun _ => Bool.true)
  compareEq := fun _ _ => some (fun _ _ => Bool.false)
  floatToNat := fun _ _ _ => some (fun _ => some 0)
  cast := fun _ _ _ _ => ()
  fromNat := fun _ _ => ()
  fromInt := fun _ _ => ()
  fp32Bits := fun _ => ()
  fp32Load := fun _ => ()
  reduceMin := fun _ _ _ _ _ => some (fun _ => ())
  reduceMax := fun _ _ _ _ _ => fun _ => ()
  reduceSum := fun _ _ _ _ _ => fun _ => ()
  minimum := fun _ _ => some (fun _ _ => ())

private def emptyBlockState : BlockState where
  mem := fun _ _ => MemCell.of .real (some 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0

private def unitFPState (mem : RegionName → Nat → FP.Structural.Cell Unit) : FP.Structural.State Unit where
  mem := mem
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => FP.Structural.defaultValue d

private theorem unitFPAlgebra_kvQuant (BK BV : Nat) (hBK : 0 < BK) (hBV : 0 < BV) :
    KvQuantBackend unitFPAlgebra BK BV :=
  ⟨hBK, hBV, rfl, rfl, fun _ _ _ _ => rfl, ⟨fun _ => some 0, rfl, fun _ => rfl⟩⟩

/-- Row 1 (`fifth_order_sph_harmonics` forward) concrete zero-binder witness. -/
theorem fifth_order_sph_harmonics_fwd_witness :
    GridStructural
      (VeriTile.Bench.Repairs.FifthOrderSphHarmonics.forwardPastedKernel "coord" "out" 4 12 44 0 11).toAlgKernel
      ⟨[1]⟩
      (fun idx => sphHarmFwdFoot "out" 4 44 0 11 (idx.toPids 0))
      (fun idx => sphHarmFwdReadDom "coord" 4 12 (idx.toPids 0))
      (sphHarmFwdAlloc "out" 44) emptyBlockState :=
  fifth_order_sph_harmonics_fwd_structural "coord" "out" 4 12 44 0 11 1 (by decide) emptyBlockState

/-- Row 1 (`fifth_order_sph_harmonics` backward) concrete zero-binder witness. -/
theorem fifth_order_sph_harmonics_bwd_witness :
    GridStructural
      (VeriTile.Bench.Repairs.FifthOrderSphHarmonics.backwardPastedKernel "coord" "cgrad" "sgrad" 4 12 44 0 11 11 1).toAlgKernel
      ⟨[1]⟩
      (fun idx => sphHarmBwdFoot "cgrad" 4 12 (idx.toPids 0))
      (fun idx => sphHarmBwdReadDom "coord" "cgrad" "sgrad" 4 12 44 0 11 11 1 (idx.toPids 0))
      (sphHarmBwdAlloc "cgrad" 12) emptyBlockState :=
  fifth_order_sph_harmonics_bwd_structural "coord" "cgrad" "sgrad" 4 12 44 0 11 11 1 1 emptyBlockState

/-- Row 2 (`fused_recurrent_hgrn` forward) concrete zero-binder witness. -/
theorem fused_recurrent_hgrn_fwd_witness :
    GridStructural
      (VeriTile.Bench.Repairs.FusedRecurrentHgrn.forwardKernel 2 4 4 Bool.true Bool.true).toAlgKernel
      ⟨[1, 2]⟩
      (fun idx => hgrnFwdFoot 2 4 4 Bool.true (idx.toPids 0) (idx.toPids 1))
      (fun idx => hgrnFwdReadDom 2 4 4 Bool.true (idx.toPids 0) (idx.toPids 1))
      (hgrnFwdAlloc 2 2 4) emptyBlockState :=
  fused_recurrent_hgrn_fwd_structural 2 4 4 1 2 2 Bool.true Bool.true (by decide) emptyBlockState

/-- Row 2 (`fused_recurrent_hgrn` backward) concrete zero-binder witness. -/
theorem fused_recurrent_hgrn_bwd_witness :
    GridStructural
      (VeriTile.Bench.Repairs.FusedRecurrentHgrn.backwardKernel 2 4 4 Bool.true Bool.true).toAlgKernel
      ⟨[1, 2]⟩
      (fun idx => hgrnBwdFoot 2 4 4 (idx.toPids 0) (idx.toPids 1))
      (fun idx => hgrnBwdReadDom 2 4 4 Bool.true Bool.true (idx.toPids 0) (idx.toPids 1))
      (hgrnBwdAlloc 2 2 4) emptyBlockState :=
  fused_recurrent_hgrn_bwd_structural 2 4 4 1 2 2 Bool.true Bool.true (by decide) emptyBlockState

/-- Row 3 (`fused_recurrent_retention` forward) concrete zero-binder witness. -/
theorem fused_recurrent_retention_fwd_witness :
    GridStructural
      (VeriTile.Bench.Repairs.FusedRecurrentRetention.Surface.forwardKernel
        "q" "k" "v" "o" "h0" "ht" 8 4 1 8 4 1 1 2 2 2 2 4 4 Bool.true Bool.true).toAlgKernel
      ⟨[2, 2, 2]⟩
      (fun idx => retentionFwdFoot "o" "ht" 8 1 2 2 2 2 4 4 Bool.true (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => retentionFwdReadDom "q" "k" "v" "h0" 8 8 2 2 2 4 4 Bool.true (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (retentionFwdAlloc "o" "ht" 2 1 2 8 4 4)
      (emptyBlockState.setReg "scale" .real [] (Tile.scalar (some 1))) :=
  fused_recurrent_retention_fwd_structural "q" "k" "v" "o" "h0" "ht"
    8 4 1 8 4 1 1 2 2 2 2 4 4 2 2 2 Bool.true Bool.true
    (by decide) (by decide) (by decide) (fun _ => by decide)
    (emptyBlockState.setReg "scale" .real [] (Tile.scalar (some 1))) (by simp)

/-- Row 3 (`fused_recurrent_retention` backward) concrete zero-binder witness. -/
theorem fused_recurrent_retention_bwd_witness :
    GridStructural
      (VeriTile.Bench.Repairs.FusedRecurrentRetention.Surface.backwardKernel
        "q" "k" "v" "do" "dq" "dk" "dv" "h0" "df"
        16 8 4 1 32 16 4 1 8 4 1 8 4 1 1 2 2 2 2 4 4 Bool.true Bool.true).toAlgKernel
      ⟨[2, 2, 2]⟩
      (fun idx => retentionBwdFoot "dq" "dk" "dv" 8 8 1 2 2 2 2 4 4 (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => retentionBwdReadDom "q" "k" "v" "do" "h0" "df"
        16 8 4 1 32 16 4 1 8 8 2 2 2 2 4 4 Bool.true Bool.true (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (retentionBwdAlloc "dq" "dk" "dv" 2 2 1 2 8 8)
      (emptyBlockState.setReg "scale" .real [] (Tile.scalar (some 1))) :=
  fused_recurrent_retention_bwd_structural "q" "k" "v" "do" "dq" "dk" "dv" "h0" "df"
    16 8 4 1 32 16 4 1 8 4 1 8 4 1 1 2 2 2 2 4 4 2 2 2 Bool.true Bool.true
    (by decide) (by decide) (by decide) (by decide) (by decide) ⟨by decide, by decide⟩
    (emptyBlockState.setReg "scale" .real [] (Tile.scalar (some 1))) (by simp)

/-- Row 4 (`index_select_bwd`) concrete zero-binder witness. -/
theorem index_select_bwd_witness :
    let p : VeriTile.Bench.Repairs.IndexSelectBwd.Launch :=
      { destination := "grad_src", incoming := "grad_out", count := 4, stride := 1, block := 4 }
    GridStructural (VeriTile.Bench.Repairs.IndexSelectBwd.sourceKernel p).toAlgKernel
      ⟨[1]⟩ (fun _ => indexSelectBwdFoot p) (fun _ => indexSelectBwdReadDom p)
      (indexSelectBwdAlloc p) emptyBlockState :=
  index_select_bwd_structural
    { destination := "grad_src", incoming := "grad_out", count := 4, stride := 1, block := 4 }
    (by decide) emptyBlockState

/-- Row 5 (`isfinite_kernel`, FP32 `source32`) concrete zero-binder witness. -/
theorem isfinite_kernel_32_witness :
    GridStructuralFP unitFPAlgebra
      (VeriTile.Bench.Repairs.IsfiniteKernel.source32 ⟨0, 1⟩ ⟨0, 1⟩ 8 4) 2
      (fun p => isfiniteFoot "y" 1 8 4 0 p.val)
      (fun p => isfiniteReadDom "x" 1 8 4 0 p.val)
      (isfiniteAlloc "y" 8) (unitFPState fun _ _ => .mk .nat 0) :=
  isfinite_kernel_source32_structural unitFPAlgebra ⟨0, 1⟩ ⟨0, 1⟩ 8 4 2 8
    rfl (by decide) (fun idx hlt => by dsimp; omega) (fun idx hlt => by dsimp; omega) (unitFPState fun _ _ => .mk .nat 0)

/-- Row 5 (`isfinite_kernel`, FP64 `source64`) concrete zero-binder witness. -/
theorem isfinite_kernel_64_witness :
    GridStructuralFP unitFPAlgebra
      (VeriTile.Bench.Repairs.IsfiniteKernel.source64 ⟨0, 1⟩ ⟨7, -1⟩ 8 4) 2
      (fun p => isfiniteFoot "y" (-1) 8 4 7 p.val)
      (fun p => isfiniteReadDom "x" 1 8 4 0 p.val)
      (isfiniteAlloc "y" 8) (unitFPState fun _ _ => .mk .nat 0) :=
  isfinite_kernel_source64_structural unitFPAlgebra ⟨0, 1⟩ ⟨7, -1⟩ 8 4 2 8
    rfl (by decide) (fun idx hlt => by dsimp; omega) (fun idx hlt => by dsimp; omega) (unitFPState fun _ _ => .mk .nat 0)

private def kvWitnessMem0 : RegionName → Nat → MemCell := fun r o =>
  if r = "SRC" then MemCell.of .int (Int.ofNat o)
  else if r = "DST" then MemCell.of .int (Int.ofNat (o + 1))
  else MemCell.of .real (some 0)

private theorem kvWitnessMeta0 :
    KvCacheValidMeta0 "SRC" "DST" "KC" "VC" 2 4 kvWitnessMem0 := by
  refine ⟨by decide, fun p => ?_, fun p => ?_, fun p => ?_, fun p₁ p₂ hne => ?_⟩
  · fin_cases p <;> simp [kvReadInt0, kvWitnessMem0, MemCell.of, MemCell.readAs]
  · fin_cases p <;> simp [kvReadInt0, kvWitnessMem0, MemCell.of, MemCell.readAs]
  · fin_cases p <;> simp [kvReadInt0, kvWitnessMem0, MemCell.of, MemCell.readAs]
  · fin_cases p₁ <;> fin_cases p₂ <;> simp_all [kvReadInt0, kvWitnessMem0, MemCell.of, MemCell.readAs]

/-- Row 6 (`kv_cache_filling` policy 0) concrete zero-binder witness. -/
theorem kv_cache_filling_p0_witness :
    GridStructuralIndirect
      (VeriTile.Bench.Repairs.KvCacheFilling.original0Kernel "K" "V" "KC" "VC" "KSZ" "VSZ" "SRC" "DST" 4 4 4 4 4 4).toAlgKernel
      ⟨[2]⟩
      (fun m idx => kvP0Foot "DST" "KC" "VC" 4 4 4 4 m (idx.toPids 0))
      (fun idx => kvP0ReadDom "SRC" "DST" "K" "V" 4 4 4 4 kvWitnessMem0 (idx.toPids 0))
      (kvP0Alloc "KC" "VC" 4 4 4) { emptyBlockState with mem := kvWitnessMem0 } :=
  kv_cache_filling_p0_structural "K" "V" "KC" "VC" "KSZ" "VSZ" "SRC" "DST"
    4 4 4 4 4 4 2 4 (by decide) (by decide) { emptyBlockState with mem := kvWitnessMem0 } kvWitnessMeta0

private def kvWitnessMemFP : RegionName → Nat → FP.Structural.Cell Unit := fun r o =>
  if r = "SRC" then .mk .int (Int.ofNat o)
  else if r = "DST" then .mk .int (Int.ofNat (o + 1))
  else .mk .real ()

private theorem kvWitnessMetaFP :
    KvCacheValidMetaFP "SRC" "DST" "KC" "VC" "KSZ" "VSZ" 2 4 kvWitnessMemFP := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide,
    fun p => ?_, fun p => ?_, fun p => ?_, fun p₁ p₂ hne => ?_⟩
  · fin_cases p <;> simp [kvWitnessMemFP]
  · fin_cases p <;> simp [kvWitnessMemFP]
  · fin_cases p <;> simp [kvWitnessMemFP]
  · fin_cases p₁ <;> fin_cases p₂ <;> simp_all [kvWitnessMemFP]

/-- Row 6 (`kv_cache_filling` policy 8) concrete zero-binder witness. -/
theorem kv_cache_filling_p8_witness :
    GridStructuralIndirectFP unitFPAlgebra
      (VeriTile.Bench.Repairs.KvCacheFilling.original8Kernel "K" "V" "KC" "VC" "KSZ" "VSZ" "SRC" "DST" 4 4 4 4 4 4) 2
      (fun m p => kvQuantFoot "DST" "KC" "VC" "KSZ" "VSZ" 4 4 4 4 m p.val)
      (fun p => kvP8ReadDom "SRC" "DST" "K" "V" 4 4 4 4 kvWitnessMemFP p.val)
      (kvQuantAlloc "KC" "VC" "KSZ" "VSZ" 4 4 4) (unitFPState kvWitnessMemFP) :=
  kv_cache_filling_p8_structural unitFPAlgebra "K" "V" "KC" "VC" "KSZ" "VSZ" "SRC" "DST"
    4 4 4 4 4 4 2 4 (by decide) (by decide) (unitFPAlgebra_kvQuant 4 4 (by decide) (by decide))
    (unitFPState kvWitnessMemFP) kvWitnessMetaFP

/-- Row 6 (`kv_cache_filling` policy 4) concrete zero-binder witness. -/
theorem kv_cache_filling_p4_witness :
    GridStructuralIndirectFP unitFPAlgebra
      (VeriTile.Bench.Repairs.KvCacheFilling.original4Kernel "K" "V" "KC" "VC" "KSZ" "VSZ" "SRC" "DST" 4 4 2 2 4 4) 2
      (fun m p => kvQuantFoot "DST" "KC" "VC" "KSZ" "VSZ" 2 2 4 4 m p.val)
      (fun p => kvP4ReadDom "SRC" "DST" "K" "V" 4 4 2 2 4 4 kvWitnessMemFP p.val)
      (kvQuantAlloc "KC" "VC" "KSZ" "VSZ" 4 2 2) (unitFPState kvWitnessMemFP) :=
  kv_cache_filling_p4_structural unitFPAlgebra "K" "V" "KC" "VC" "KSZ" "VSZ" "SRC" "DST"
    4 4 2 2 4 4 2 4 (unitFPAlgebra_kvQuant 4 4 (by decide) (by decide))
    (unitFPState kvWitnessMemFP) kvWitnessMetaFP

/-- Row 7 (`masked_add_cuda`, `.int32`) concrete zero-binder witness. -/
theorem masked_add_cuda_i32_witness :
    GridStructural (VeriTile.Bench.Repairs.MaskedAddCuda.sourceKernel .int32 "grad" "data" "mask" 8 1 4).toAlgKernel
      ⟨[2]⟩ (fun idx => maskedAddFoot "grad" 8 4 (idx.toPids 0))
      (fun idx => maskedAddReadDom "grad" "data" "mask" 8 4 (idx.toPids 0))
      (maskedAddAlloc "grad" 8) emptyBlockState :=
  masked_add_cuda_structural .int32 "grad" "data" "mask" 8 1 4 2 emptyBlockState

/-- Row 7 (`masked_add_cuda`, `.int64`) concrete zero-binder witness. -/
theorem masked_add_cuda_i64_witness :
    GridStructural (VeriTile.Bench.Repairs.MaskedAddCuda.sourceKernel .int64 "grad" "data" "mask" 8 1 4).toAlgKernel
      ⟨[2]⟩ (fun idx => maskedAddFoot "grad" 8 4 (idx.toPids 0))
      (fun idx => maskedAddReadDom "grad" "data" "mask" 8 4 (idx.toPids 0))
      (maskedAddAlloc "grad" 8) emptyBlockState :=
  masked_add_cuda_structural .int64 "grad" "data" "mask" 8 1 4 2 emptyBlockState

/-- Row 8 (`pow_scalar_tensor`, `oneTileKernel`) concrete zero-binder witness. -/
theorem pow_scalar_tensor_oneTile_witness :
    let c : VeriTile.Bench.Repairs.PowScalarTensor.Checked.Parameters :=
      { input := ⟨"in0", 0, 1⟩, output := ⟨"out0", 0, 1⟩, n := 8, base := 2, B := 4, tiles := 1, oneTile := Bool.true }
    GridStructural (VeriTile.Bench.Repairs.PowScalarTensor.Checked.oneTileKernel c).toAlgKernel
      ⟨[2]⟩
      (fun idx => powScalarFoot "out0" 0 1 8 1 4 2 Bool.true (idx.toPids 0))
      (fun idx => powScalarReadDom "in0" 0 1 8 1 4 2 Bool.true (idx.toPids 0))
      (powScalarAlloc "out0" 8) emptyBlockState :=
  pow_scalar_tensor_oneTile_structural
    { input := ⟨"in0", 0, 1⟩, output := ⟨"out0", 0, 1⟩, n := 8, base := 2, B := 4, tiles := 1, oneTile := Bool.true }
    2 8 (by decide) (fun idx hlt => by dsimp at hlt ⊢; omega) (fun idx hlt => by dsimp [powStridedAddr] at hlt ⊢; omega) emptyBlockState

/-- Row 8 (`pow_scalar_tensor`, `gridStrideKernel` with negative stride) concrete zero-binder witness. -/
theorem pow_scalar_tensor_gridStride_witness :
    let c : VeriTile.Bench.Repairs.PowScalarTensor.Checked.Parameters :=
      { input := ⟨"in0", 0, 1⟩, output := ⟨"out0", 7, -1⟩, n := 8, base := 2, B := 4, tiles := 1, oneTile := Bool.false }
    GridStructural (VeriTile.Bench.Repairs.PowScalarTensor.Checked.gridStrideKernel c).toAlgKernel
      ⟨[2]⟩
      (fun idx => powScalarFoot "out0" 7 (-1) 8 1 4 2 Bool.false (idx.toPids 0))
      (fun idx => powScalarReadDom "in0" 0 1 8 1 4 2 Bool.false (idx.toPids 0))
      (powScalarAlloc "out0" 8) emptyBlockState :=
  pow_scalar_tensor_gridStride_structural
    { input := ⟨"in0", 0, 1⟩, output := ⟨"out0", 7, -1⟩, n := 8, base := 2, B := 4, tiles := 1, oneTile := Bool.false }
    2 8 (by decide) (fun idx hlt => by dsimp at hlt ⊢; omega) (fun idx hlt => by dsimp [powStridedAddr] at hlt ⊢; omega) emptyBlockState

private def conv2dWitnessParams : VeriTile.Bench.Repairs.Conv2d.KernelSource.Parameters where
  Input := "in0"
  Weight := "w"
  Output := "out0"
  batch_dim := 1
  in_feat_dim := 2
  in_height := 2
  in_width := 2
  out_feat_dim := 2
  out_height := 2
  out_width := 2
  input_batch_stride := 8
  input_in_feat_stride := 4
  input_height_stride := 2
  input_width_stride := 1
  weight_out_feat_stride := 2
  weight_in_feat_stride := 1
  weight_height_stride := 1
  weight_width_stride := 1
  output_batch_stride := 8
  output_out_feat_stride := 4
  output_height_stride := 2
  output_width_stride := 1
  kernel_height := 1
  kernel_width := 1
  stride_height := 1
  stride_width := 1
  padding_height := 0
  padding_width := 0
  groups := 1
  BLOCK_SIZE_BATCH_HEIGHT_WIDTH := 4
  BLOCK_SIZE_IN_FEAT := 2
  BLOCK_SIZE_OUT_FEAT := 2
  tf32 := Bool.false

/-- Row 9 (`triton_conv2d_fwd`, `fp16 = true` / `KernelHalf.source`) concrete zero-binder witness. -/
theorem triton_conv2d_fwd_fp16_witness :
    GridStructural (VeriTile.Bench.Repairs.Conv2d.KernelSource.kernel Bool.true conv2dWitnessParams).toAlgKernel
      ⟨[1, 1, 1]⟩
      (fun idx => conv2dFoot "out0" 1 2 2 2 8 4 2 1 1 4 2 (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => conv2dReadDom "in0" "w" 1 2 2 2 2 2 2 8 4 2 1 2 1 1 1 1 1 1 1 1 0 0 4 2
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (conv2dAlloc "out0" 1 8) emptyBlockState :=
  triton_conv2d_fwd_kernelSource_structural Bool.true conv2dWitnessParams 1 1
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) emptyBlockState

/-- Row 9 (`triton_conv2d_fwd`, `fp16 = false` / `KernelDefault.source`) concrete zero-binder witness. -/
theorem triton_conv2d_fwd_fp32_witness :
    GridStructural (VeriTile.Bench.Repairs.Conv2d.KernelSource.kernel Bool.false conv2dWitnessParams).toAlgKernel
      ⟨[1, 1, 1]⟩
      (fun idx => conv2dFoot "out0" 1 2 2 2 8 4 2 1 1 4 2 (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (fun idx => conv2dReadDom "in0" "w" 1 2 2 2 2 2 2 8 4 2 1 2 1 1 1 1 1 1 1 1 0 0 4 2
        (idx.toPids 0) (idx.toPids 1) (idx.toPids 2))
      (conv2dAlloc "out0" 1 8) emptyBlockState :=
  triton_conv2d_fwd_kernelSource_structural Bool.false conv2dWitnessParams 1 1
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) emptyBlockState

private theorem uniformWitnessArange4 : VeriTile.Triton.Random.ArangeSizeDomain 4 :=
  ⟨by decide, by decide, 2, by decide⟩

/-- Row 10 (`uniform_sampling`) concrete zero-binder witness. -/
theorem uniform_sampling_witness :
    GridStructuralFP unitFPAlgebra
      (VeriTile.Bench.Repairs.UniformSampling.kernel "out0" 16 42 0 ⟨0⟩ ⟨0x3f800000⟩ 4 uniformWitnessArange4) 1
      (fun p => uniformFoot "out0" 16 4 uniformWitnessArange4 p.val)
      (fun _ => uniformReadDom)
      (uniformAlloc "out0" 16) (unitFPState fun _ _ => .mk .real ()) :=
  uniform_sampling_kernel_structural unitFPAlgebra "out0" 16 42 0 ⟨0⟩ ⟨0x3f800000⟩ 4 1 uniformWitnessArange4
    (by decide) (by decide) rfl (unitFPState fun _ _ => .mk .real ())

end Witnesses

/-! ## Axiom and Trust-Assumption Audits

Every public theorem and concrete zero-binder witness in this file is audited for both standard
Lean axioms (`#axiomsClean`) and zero custom trust assumptions (`#print_trust_assumptions`). -/

#axiomsClean GridStructural.ofProgram
#axiomsClean GridStructuralIndirect.ofProgram
#axiomsClean grid1DInvocations_length
#axiomsClean GridStructuralFP.ofProgram
#axiomsClean GridStructuralIndirectFP.ofProgram
#axiomsClean index_select_bwd_toAlgorithm_ok
#axiomsClean index_select_bwd_foot_inBounds
#axiomsClean index_select_bwd_structural
#axiomsClean index_select_bwd_adaptive_structural
#axiomsClean index_select_bwd_witness
#axiomsClean masked_add_cuda_toAlgorithm_ok
#axiomsClean masked_add_cuda_foot_inBounds
#axiomsClean masked_add_cuda_structural
#axiomsClean masked_add_cuda_i32_witness
#axiomsClean masked_add_cuda_i64_witness
#axiomsClean fused_recurrent_hgrn_fwd_toAlgorithm_ok
#axiomsClean fused_recurrent_hgrn_bwd_toAlgorithm_ok
#axiomsClean fused_recurrent_hgrn_fwd_foot_inBounds
#axiomsClean fused_recurrent_hgrn_fwd_structural
#axiomsClean fused_recurrent_hgrn_fwd_witness
#axiomsClean fused_recurrent_hgrn_bwd_foot_inBounds
#axiomsClean fused_recurrent_hgrn_bwd_structural
#axiomsClean fused_recurrent_hgrn_bwd_witness
#axiomsClean pow_scalar_tensor_toAlgorithm_ok
#axiomsClean pow_scalar_tensor_foot_inBounds
#axiomsClean pow_scalar_tensor_structural
#axiomsClean pow_scalar_tensor_oneTile_structural
#axiomsClean pow_scalar_tensor_gridStride_structural
#axiomsClean pow_scalar_tensor_oneTile_witness
#axiomsClean pow_scalar_tensor_gridStride_witness
#axiomsClean fifth_order_sph_harmonics_fwd_toAlgorithm_ok
#axiomsClean fifth_order_sph_harmonics_bwd_toAlgorithm_ok
#axiomsClean fifth_order_sph_harmonics_fwd_foot_inBounds
#axiomsClean fifth_order_sph_harmonics_fwd_structural
#axiomsClean fifth_order_sph_harmonics_fwd_witness
#axiomsClean fifth_order_sph_harmonics_bwd_foot_inBounds
#axiomsClean fifth_order_sph_harmonics_bwd_structural
#axiomsClean fifth_order_sph_harmonics_bwd_witness
#axiomsClean fused_recurrent_retention_fwd_toAlgorithm_ok
#axiomsClean fused_recurrent_retention_bwd_toAlgorithm_ok
#axiomsClean fused_recurrent_retention_fwd_foot_inBounds
#axiomsClean fused_recurrent_retention_fwd_structural
#axiomsClean fused_recurrent_retention_forward_structural
#axiomsClean fused_recurrent_retention_fwd_witness
#axiomsClean fused_recurrent_retention_bwd_foot_inBounds
#axiomsClean fused_recurrent_retention_bwd_structural
#axiomsClean fused_recurrent_retention_backward_structural
#axiomsClean fused_recurrent_retention_bwd_witness
#axiomsClean triton_conv2d_fwd_toAlgorithm_ok
#axiomsClean triton_conv2d_fwd_foot_inBounds
#axiomsClean triton_conv2d_fwd_structural
#axiomsClean triton_conv2d_fwd_kernelHalf_structural
#axiomsClean triton_conv2d_fwd_kernelDefault_structural
#axiomsClean triton_conv2d_fwd_kernelSource_structural
#axiomsClean triton_conv2d_fwd_fp16_witness
#axiomsClean triton_conv2d_fwd_fp32_witness
#axiomsClean isfinite_kernel_toAlgorithm_err
#axiomsClean isfinite_kernel_foot_inBounds
#axiomsClean isfinite_kernel_structural
#axiomsClean isfinite_kernel_source32_structural
#axiomsClean isfinite_kernel_source64_structural
#axiomsClean isfinite_kernel_source_structural
#axiomsClean isfinite_kernel_32_witness
#axiomsClean isfinite_kernel_64_witness
#axiomsClean uniform_sampling_toAlgorithm_err
#axiomsClean uniform_sampling_foot_inBounds
#axiomsClean uniform_sampling_structural
#axiomsClean uniform_sampling_kernel_structural
#axiomsClean uniform_sampling_witness
#axiomsClean kv_cache_filling_p0_toAlgorithm_ok
#axiomsClean kv_cache_filling_p8_toAlgorithm_ok
#axiomsClean kv_cache_filling_p4_toAlgorithm_ok
#axiomsClean kv_cache_filling_p0_foot_inBounds
#axiomsClean kv_cache_filling_p0_structural
#axiomsClean kv_cache_filling_p0_witness
#axiomsClean kv_cache_filling_p8_foot_inBounds
#axiomsClean kv_cache_filling_p8_structural
#axiomsClean kv_cache_filling_p8_witness
#axiomsClean kv_cache_filling_p4_foot_inBounds
#axiomsClean kv_cache_filling_p4_structural
#axiomsClean kv_cache_filling_p4_witness

/--
info: Trust assumptions used by GridStructural.ofProgram:
  none
-/
#guard_msgs in #print_trust_assumptions GridStructural.ofProgram

/--
info: Trust assumptions used by GridStructuralIndirect.ofProgram:
  none
-/
#guard_msgs in #print_trust_assumptions GridStructuralIndirect.ofProgram

/--
info: Trust assumptions used by grid1DInvocations_length:
  none
-/
#guard_msgs in #print_trust_assumptions grid1DInvocations_length

/--
info: Trust assumptions used by GridStructuralFP.ofProgram:
  none
-/
#guard_msgs in #print_trust_assumptions GridStructuralFP.ofProgram

/--
info: Trust assumptions used by GridStructuralIndirectFP.ofProgram:
  none
-/
#guard_msgs in #print_trust_assumptions GridStructuralIndirectFP.ofProgram

/--
info: Trust assumptions used by index_select_bwd_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions index_select_bwd_toAlgorithm_ok

/--
info: Trust assumptions used by index_select_bwd_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions index_select_bwd_foot_inBounds

/--
info: Trust assumptions used by index_select_bwd_structural:
  none
-/
#guard_msgs in #print_trust_assumptions index_select_bwd_structural

/--
info: Trust assumptions used by index_select_bwd_adaptive_structural:
  none
-/
#guard_msgs in #print_trust_assumptions index_select_bwd_adaptive_structural

/--
info: Trust assumptions used by index_select_bwd_witness:
  none
-/
#guard_msgs in #print_trust_assumptions index_select_bwd_witness

/--
info: Trust assumptions used by masked_add_cuda_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions masked_add_cuda_toAlgorithm_ok

/--
info: Trust assumptions used by masked_add_cuda_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions masked_add_cuda_foot_inBounds

/--
info: Trust assumptions used by masked_add_cuda_structural:
  none
-/
#guard_msgs in #print_trust_assumptions masked_add_cuda_structural

/--
info: Trust assumptions used by masked_add_cuda_i32_witness:
  none
-/
#guard_msgs in #print_trust_assumptions masked_add_cuda_i32_witness

/--
info: Trust assumptions used by masked_add_cuda_i64_witness:
  none
-/
#guard_msgs in #print_trust_assumptions masked_add_cuda_i64_witness

/--
info: Trust assumptions used by fused_recurrent_hgrn_fwd_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_hgrn_fwd_toAlgorithm_ok

/--
info: Trust assumptions used by fused_recurrent_hgrn_bwd_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_hgrn_bwd_toAlgorithm_ok

/--
info: Trust assumptions used by fused_recurrent_hgrn_fwd_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_hgrn_fwd_foot_inBounds

/--
info: Trust assumptions used by fused_recurrent_hgrn_fwd_structural:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_hgrn_fwd_structural

/--
info: Trust assumptions used by fused_recurrent_hgrn_fwd_witness:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_hgrn_fwd_witness

/--
info: Trust assumptions used by fused_recurrent_hgrn_bwd_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_hgrn_bwd_foot_inBounds

/--
info: Trust assumptions used by fused_recurrent_hgrn_bwd_structural:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_hgrn_bwd_structural

/--
info: Trust assumptions used by fused_recurrent_hgrn_bwd_witness:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_hgrn_bwd_witness

/--
info: Trust assumptions used by pow_scalar_tensor_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions pow_scalar_tensor_toAlgorithm_ok

/--
info: Trust assumptions used by pow_scalar_tensor_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions pow_scalar_tensor_foot_inBounds

/--
info: Trust assumptions used by pow_scalar_tensor_structural:
  none
-/
#guard_msgs in #print_trust_assumptions pow_scalar_tensor_structural

/--
info: Trust assumptions used by pow_scalar_tensor_oneTile_structural:
  none
-/
#guard_msgs in #print_trust_assumptions pow_scalar_tensor_oneTile_structural

/--
info: Trust assumptions used by pow_scalar_tensor_gridStride_structural:
  none
-/
#guard_msgs in #print_trust_assumptions pow_scalar_tensor_gridStride_structural

/--
info: Trust assumptions used by pow_scalar_tensor_oneTile_witness:
  none
-/
#guard_msgs in #print_trust_assumptions pow_scalar_tensor_oneTile_witness

/--
info: Trust assumptions used by pow_scalar_tensor_gridStride_witness:
  none
-/
#guard_msgs in #print_trust_assumptions pow_scalar_tensor_gridStride_witness

/--
info: Trust assumptions used by fifth_order_sph_harmonics_fwd_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions fifth_order_sph_harmonics_fwd_toAlgorithm_ok

/--
info: Trust assumptions used by fifth_order_sph_harmonics_bwd_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions fifth_order_sph_harmonics_bwd_toAlgorithm_ok

/--
info: Trust assumptions used by fifth_order_sph_harmonics_fwd_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions fifth_order_sph_harmonics_fwd_foot_inBounds

/--
info: Trust assumptions used by fifth_order_sph_harmonics_fwd_structural:
  none
-/
#guard_msgs in #print_trust_assumptions fifth_order_sph_harmonics_fwd_structural

/--
info: Trust assumptions used by fifth_order_sph_harmonics_fwd_witness:
  none
-/
#guard_msgs in #print_trust_assumptions fifth_order_sph_harmonics_fwd_witness

/--
info: Trust assumptions used by fifth_order_sph_harmonics_bwd_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions fifth_order_sph_harmonics_bwd_foot_inBounds

/--
info: Trust assumptions used by fifth_order_sph_harmonics_bwd_structural:
  none
-/
#guard_msgs in #print_trust_assumptions fifth_order_sph_harmonics_bwd_structural

/--
info: Trust assumptions used by fifth_order_sph_harmonics_bwd_witness:
  none
-/
#guard_msgs in #print_trust_assumptions fifth_order_sph_harmonics_bwd_witness

/--
info: Trust assumptions used by fused_recurrent_retention_fwd_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_retention_fwd_toAlgorithm_ok

/--
info: Trust assumptions used by fused_recurrent_retention_bwd_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_retention_bwd_toAlgorithm_ok

/--
info: Trust assumptions used by fused_recurrent_retention_fwd_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_retention_fwd_foot_inBounds

/--
info: Trust assumptions used by fused_recurrent_retention_fwd_structural:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_retention_fwd_structural

/--
info: Trust assumptions used by fused_recurrent_retention_forward_structural:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_retention_forward_structural

/--
info: Trust assumptions used by fused_recurrent_retention_fwd_witness:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_retention_fwd_witness

/--
info: Trust assumptions used by fused_recurrent_retention_bwd_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_retention_bwd_foot_inBounds

/--
info: Trust assumptions used by fused_recurrent_retention_bwd_structural:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_retention_bwd_structural

/--
info: Trust assumptions used by fused_recurrent_retention_backward_structural:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_retention_backward_structural

/--
info: Trust assumptions used by fused_recurrent_retention_bwd_witness:
  none
-/
#guard_msgs in #print_trust_assumptions fused_recurrent_retention_bwd_witness

/--
info: Trust assumptions used by triton_conv2d_fwd_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions triton_conv2d_fwd_toAlgorithm_ok

/--
info: Trust assumptions used by triton_conv2d_fwd_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions triton_conv2d_fwd_foot_inBounds

/--
info: Trust assumptions used by triton_conv2d_fwd_structural:
  none
-/
#guard_msgs in #print_trust_assumptions triton_conv2d_fwd_structural

/--
info: Trust assumptions used by triton_conv2d_fwd_kernelHalf_structural:
  none
-/
#guard_msgs in #print_trust_assumptions triton_conv2d_fwd_kernelHalf_structural

/--
info: Trust assumptions used by triton_conv2d_fwd_kernelDefault_structural:
  none
-/
#guard_msgs in #print_trust_assumptions triton_conv2d_fwd_kernelDefault_structural

/--
info: Trust assumptions used by triton_conv2d_fwd_kernelSource_structural:
  none
-/
#guard_msgs in #print_trust_assumptions triton_conv2d_fwd_kernelSource_structural

/--
info: Trust assumptions used by triton_conv2d_fwd_fp16_witness:
  none
-/
#guard_msgs in #print_trust_assumptions triton_conv2d_fwd_fp16_witness

/--
info: Trust assumptions used by triton_conv2d_fwd_fp32_witness:
  none
-/
#guard_msgs in #print_trust_assumptions triton_conv2d_fwd_fp32_witness

/--
info: Trust assumptions used by isfinite_kernel_toAlgorithm_err:
  none
-/
#guard_msgs in #print_trust_assumptions isfinite_kernel_toAlgorithm_err

/--
info: Trust assumptions used by isfinite_kernel_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions isfinite_kernel_foot_inBounds

/--
info: Trust assumptions used by isfinite_kernel_structural:
  none
-/
#guard_msgs in #print_trust_assumptions isfinite_kernel_structural

/--
info: Trust assumptions used by isfinite_kernel_source32_structural:
  none
-/
#guard_msgs in #print_trust_assumptions isfinite_kernel_source32_structural

/--
info: Trust assumptions used by isfinite_kernel_source64_structural:
  none
-/
#guard_msgs in #print_trust_assumptions isfinite_kernel_source64_structural

/--
info: Trust assumptions used by isfinite_kernel_source_structural:
  none
-/
#guard_msgs in #print_trust_assumptions isfinite_kernel_source_structural

/--
info: Trust assumptions used by isfinite_kernel_32_witness:
  none
-/
#guard_msgs in #print_trust_assumptions isfinite_kernel_32_witness

/--
info: Trust assumptions used by isfinite_kernel_64_witness:
  none
-/
#guard_msgs in #print_trust_assumptions isfinite_kernel_64_witness

/--
info: Trust assumptions used by uniform_sampling_toAlgorithm_err:
  none
-/
#guard_msgs in #print_trust_assumptions uniform_sampling_toAlgorithm_err

/--
info: Trust assumptions used by uniform_sampling_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions uniform_sampling_foot_inBounds

/--
info: Trust assumptions used by uniform_sampling_structural:
  none
-/
#guard_msgs in #print_trust_assumptions uniform_sampling_structural

/--
info: Trust assumptions used by uniform_sampling_kernel_structural:
  none
-/
#guard_msgs in #print_trust_assumptions uniform_sampling_kernel_structural

/--
info: Trust assumptions used by uniform_sampling_witness:
  none
-/
#guard_msgs in #print_trust_assumptions uniform_sampling_witness

/--
info: Trust assumptions used by kv_cache_filling_p0_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions kv_cache_filling_p0_toAlgorithm_ok

/--
info: Trust assumptions used by kv_cache_filling_p8_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions kv_cache_filling_p8_toAlgorithm_ok

/--
info: Trust assumptions used by kv_cache_filling_p4_toAlgorithm_ok:
  none
-/
#guard_msgs in #print_trust_assumptions kv_cache_filling_p4_toAlgorithm_ok

/--
info: Trust assumptions used by kv_cache_filling_p0_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions kv_cache_filling_p0_foot_inBounds

/--
info: Trust assumptions used by kv_cache_filling_p0_structural:
  none
-/
#guard_msgs in #print_trust_assumptions kv_cache_filling_p0_structural

/--
info: Trust assumptions used by kv_cache_filling_p0_witness:
  none
-/
#guard_msgs in #print_trust_assumptions kv_cache_filling_p0_witness

/--
info: Trust assumptions used by kv_cache_filling_p8_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions kv_cache_filling_p8_foot_inBounds

/--
info: Trust assumptions used by kv_cache_filling_p8_structural:
  none
-/
#guard_msgs in #print_trust_assumptions kv_cache_filling_p8_structural

/--
info: Trust assumptions used by kv_cache_filling_p8_witness:
  none
-/
#guard_msgs in #print_trust_assumptions kv_cache_filling_p8_witness

/--
info: Trust assumptions used by kv_cache_filling_p4_foot_inBounds:
  none
-/
#guard_msgs in #print_trust_assumptions kv_cache_filling_p4_foot_inBounds

/--
info: Trust assumptions used by kv_cache_filling_p4_structural:
  none
-/
#guard_msgs in #print_trust_assumptions kv_cache_filling_p4_structural

/--
info: Trust assumptions used by kv_cache_filling_p4_witness:
  none
-/
#guard_msgs in #print_trust_assumptions kv_cache_filling_p4_witness

end
end VeriTile.Bench.Equiv.Examples.StructuralMisc1
